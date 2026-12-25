# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded teardown of owned multiprocessing children. No device imports."""

import logging
import threading
import time

logger = logging.getLogger(__name__)


def reap_processes(processes, *, grace=10.0, terminate_timeout=5.0, kill_timeout=3.0):
    """Call after signalling shutdown. Each phase has one deadline for all children."""
    remaining = [p for p in processes if p.pid is not None]
    interrupt = None
    for action, timeout in ((None, grace), ("terminate", terminate_timeout), ("kill", kill_timeout)):
        if not remaining:
            break
        if action:
            for proc in remaining:
                try:
                    if proc.is_alive():
                        logger.warning("Escalating %s pid=%s to %s", proc.name, proc.pid, action)
                        getattr(proc, action)()
                except (KeyboardInterrupt, SystemExit) as exc:
                    interrupt = exc
                except Exception:
                    logger.exception("Failed to %s pid=%s", action, proc.pid)
        deadline = time.monotonic() + timeout
        for proc in remaining.copy():
            try:
                proc.join(max(0.0, deadline - time.monotonic()))
                if not proc.is_alive():
                    remaining.remove(proc)
                    logger.info("Reaped %s pid=%s exitcode=%s", proc.name, proc.pid, proc.exitcode)
            except (KeyboardInterrupt, SystemExit) as exc:
                interrupt = exc
            except Exception:
                logger.exception("Cannot confirm exit of pid=%s", proc.pid)
    if remaining:
        raise RuntimeError(f"Could not confirm process exit: {[(p.name, p.pid) for p in remaining]}")
    if interrupt is not None:
        raise interrupt


def close_queue(queue, *, flush=False):
    """Allow a producer to flush its final sentinel without hanging at interpreter exit."""
    if queue is None:
        return
    try:
        queue.close()
        if flush:
            waiter = threading.Thread(target=queue.join_thread, daemon=True)
            waiter.start()
            waiter.join(timeout=2)
            if not waiter.is_alive():
                return
            logger.warning("Queue feeder did not drain before shutdown")
    except Exception:
        logger.exception("Failed to close multiprocessing queue")
    try:
        queue.cancel_join_thread()
    except Exception:
        logger.exception("Failed to cancel queue join")
