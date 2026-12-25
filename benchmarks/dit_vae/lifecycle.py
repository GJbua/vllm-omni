# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Linux service-session isolation and between-deployment HBM checks."""

import os
import signal
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from .common import load, save, timestamp
from .memory import parse_smi


@contextmanager
def defer_interrupts():
    """Keep Ctrl+C/SIGTERM from splitting Popen registration or final cleanup."""
    pending = []
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for sig in previous:
            signal.signal(sig, lambda signum, frame: pending.append(signum))
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if pending:
        raise KeyboardInterrupt(f"Interrupted by signal {pending[0]}")


def live_members(session, directory):
    """Return {pid: pgid} for our private session, including orphaned groups.

    Known workers outside the session are reported but never signalled.
    Zombies hold no device context and cannot be killed by the launcher.
    """
    known = {int(p.stem.split("-")[1]) for p in directory.glob("worker-*.jsonl")}
    members = {}
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        pid = int(path.name)
        try:
            fields = (path / "stat").read_text(errors="replace").rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        if fields[0] in ("Z", "X"):
            continue
        if int(fields[3]) == session:
            members[pid] = int(fields[2])
        elif pid in known:
            members[pid] = None
    return members


def stop_server(proc, directory, state, *, grace=90, term=15, kill=10):
    """First signal the API leader. Only escalate within its own new session."""
    if proc.pid <= 1 or proc.pid == os.getsid(0):
        raise RuntimeError("Refusing to signal the launcher's own session")
    if proc.poll() is None:
        try:
            proc.terminate()
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass

    def remaining():
        state["returncode"] = proc.poll()
        if proc.returncode is not None and Path(f"/proc/{proc.pid}").exists():
            raise RuntimeError(f"Server PID {proc.pid} reused, refusing to signal")
        members = live_members(proc.pid, directory)
        state["remaining"] = members
        return members

    for sig, timeout in ((signal.SIGTERM, term), (signal.SIGKILL, kill)):
        members = remaining()
        if not members and proc.returncode is not None:
            return
        state.setdefault("escalations", []).append(dict(signal=sig.name, members=members))
        for pgid in set(members.values()) - {None}:
            try:
                # Check the session again immediately before signalling a group.
                if pgid > 1 and pgid != os.getpgrp() and pgid in remaining().values():
                    os.killpg(pgid, sig)
            except ProcessLookupError:
                pass
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            if not remaining() and proc.returncode is not None:
                return
            time.sleep(0.25)
    if remaining() or proc.returncode is None:
        raise RuntimeError(f"Service session {proc.pid} not released: {state['remaining']}")


def snapshot(path, devices, *, required):
    """Keep the original process table even on a failed or unsupported reading."""
    try:
        result = subprocess.run(["npu-smi", "info"], capture_output=True, timeout=10, text=True, errors="replace")
        path.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
        result.check_returncode()
        data = parse_smi(result.stdout)
        return {str(d): data[int(d)][0] for d in devices}
    except (OSError, subprocess.SubprocessError, KeyError, ValueError) as exc:
        with path.open("a", encoding="utf-8") as file:
            file.write(f"\n{exc}\n")
        if required:
            raise RuntimeError(f"Cannot verify device memory, see {path}") from exc
        return {}


def check_release(directory, state, *, timeout=30):
    """Read-only check. Never signal a PID loaded from disk during resume."""
    path = directory / "lifecycle.json"
    before = state["before_hbm_mib"]
    deadline = time.monotonic() + timeout
    try:
        while True:
            current = snapshot(directory / "after-stop.log", before, required=bool(before))
            state["after_hbm_mib"] = current
            state["remaining"] = live_members(state["server_pid"], directory)
            state["hbm_delta_mib"] = {d: current[d] - used for d, used in before.items()}
            if state["remaining"]:
                raise RuntimeError(f"Live service processes {state['remaining']}, see {path}")
            # Driver overhead and pre-existing allocations are not leaked weights.
            if all(delta <= 1024 for delta in state["hbm_delta_mib"].values()):
                state["status"] = "released"
                return
            if time.monotonic() >= deadline:
                raise RuntimeError(f"HBM still above pre-launch usage + 1024 MiB, ownership unknown, see {path}")
            time.sleep(1)
    finally:
        state["checked_at"] = timestamp()
        save(path, state)


def verify_previous_sessions(root):
    for path in root.glob("metadata/*/*/lifecycle.json"):
        state = load(path)
        if state["status"] != "released":
            check_release(path.parent, state)


@contextmanager
def managed_session(directory, command, env, log, roles, *, monitor):
    before = snapshot(directory / "before-start.log", roles, required=monitor)
    state = dict(status="running", before_hbm_mib=before if monitor else {}, roles=roles)
    proc = None
    try:
        with defer_interrupts():
            proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            state["server_pid"] = proc.pid
            save(directory / "lifecycle.json", state)
        yield proc
    except BaseException:
        with defer_interrupts():
            snapshot(directory / "on-error.log", roles, required=False)
        raise
    finally:
        if proc is not None:
            with defer_interrupts():
                state["status"] = "stopping"
                try:
                    stop_server(proc, directory, state)
                finally:
                    check_release(directory, state)
