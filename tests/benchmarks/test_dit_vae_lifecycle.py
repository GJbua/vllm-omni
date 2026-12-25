# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests. Linux process-group cases need only the Python stdlib."""

import importlib.util
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from benchmarks.dit_vae import lifecycle
from benchmarks.dit_vae.common import load, save

_PATH = Path(__file__).resolve().parents[2] / "vllm_omni/diffusion/process_lifecycle.py"
_SPEC = importlib.util.spec_from_file_location("process_lifecycle", _PATH)
workers = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(workers)


class TestShutdown(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def test_shared_deadlines_and_kill(self):
        first, second = Mock(pid=1), Mock(pid=2)
        first.is_alive.return_value = True
        first.terminate.side_effect = OSError("transient error")
        first.kill.side_effect = lambda: setattr(first.is_alive, "return_value", False)
        second.is_alive.return_value = False
        with patch.object(workers.time, "monotonic", side_effect=[0, 0, 9, 10, 10, 15, 15]):
            workers.reap_processes([first, second, Mock(pid=None)])
        second.join.assert_called_once_with(1)
        second.terminate.assert_not_called()
        first.kill.assert_called_once()
        self.assertEqual(first.join.call_count, 3)

    def test_interrupt_during_join_does_not_skip_other_children(self):
        a, b = Mock(pid=1), Mock(pid=2)
        a.join.side_effect = [KeyboardInterrupt(), None]
        a.is_alive.return_value = b.is_alive.return_value = False
        with self.assertRaises(KeyboardInterrupt):
            workers.reap_processes([a, b])
        b.join.assert_called_once()

    def test_still_alive_after_kill(self):
        proc = Mock(pid=91)
        with self.assertRaisesRegex(RuntimeError, "91"):
            workers.reap_processes([proc])
        proc.kill.assert_called_once()

    def test_cancel_feeder_even_after_close_error(self):
        q = Mock()
        q.close.side_effect = OSError("closed")
        workers.close_queue(q)
        q.cancel_join_thread.assert_called_once()
        q.join_thread.assert_not_called()

    def test_resume_rechecks_without_signalling(self):
        path = self.directory / "metadata/session/7d1v/lifecycle.json"
        path.parent.mkdir(parents=True)
        save(path, dict(status="running", before_hbm_mib={"0": 5000}, server_pid=42))
        with (
            patch.object(lifecycle, "live_members", side_effect=[{90: 42}, {}]),
            patch.object(lifecycle, "snapshot", return_value={"0": 5100}),
            patch.object(lifecycle.os, "killpg", create=True) as kill,
        ):
            with self.assertRaisesRegex(RuntimeError, "Live service"):
                lifecycle.verify_previous_sessions(self.directory)
            lifecycle.verify_previous_sessions(self.directory)
        kill.assert_not_called()
        self.assertEqual(load(path)["status"], "released")

    def test_hbm_still_high_blocks_switch(self):
        state = dict(status="stopping", before_hbm_mib={"0": 7000}, server_pid=50)
        with (
            patch.object(lifecycle, "live_members", return_value={}),
            patch.object(lifecycle, "snapshot", return_value={"0": 12000}),
        ):
            with self.assertRaisesRegex(RuntimeError, "ownership unknown"):
                lifecycle.check_release(self.directory, state, timeout=0)
        self.assertEqual(state["status"], "stopping")

    def test_ctrl_c_during_registration(self):
        with self.assertRaises(KeyboardInterrupt):
            with lifecycle.defer_interrupts():
                signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
                registered = True
        self.assertTrue(registered)

    def test_failed_release_prevents_next_deployment(self):
        state = self.directory / "lifecycle.json"
        with (
            patch.object(lifecycle.subprocess, "Popen", return_value=Mock(pid=100)) as launch,
            patch.object(lifecycle, "stop_server"),
            patch.object(lifecycle, "snapshot", return_value={"0": 200}),
            patch.object(lifecycle, "live_members", return_value={101: 100}),
        ):
            with self.assertRaisesRegex(RuntimeError, "Live service"):
                for mode in ("first", "second"):
                    with lifecycle.managed_session(self.directory, [mode], {}, None, {0: "dit"}, monitor=True):
                        pass
        launch.assert_called_once()
        self.assertEqual(load(state)["status"], "stopping")

    @unittest.skipUnless(sys.platform == "linux", "requires Linux sessions")
    def test_exceptions_close_real_service(self):
        cmd = [sys.executable, "-c", "import time; time.sleep(20)"]
        for error in (KeyboardInterrupt, TimeoutError, RuntimeError):
            with self.subTest(error=error), patch.object(lifecycle, "snapshot", return_value={"0": 100}) as take:
                with self.assertRaises(error):
                    with lifecycle.managed_session(
                        self.directory, cmd, os.environ, None, {0: "dit"}, monitor=True
                    ) as p:
                        raise error()
                self.assertIsNotNone(p.poll())
                self.assertEqual(load(self.directory / "lifecycle.json")["status"], "released")
                self.assertEqual(take.call_count, 3)

    @unittest.skipUnless(sys.platform == "linux", "requires Linux sessions")
    def test_parent_exit_stubborn_grandchild_and_unrelated_session(self):
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"], start_new_session=True)
        self.addCleanup(self._reap_test_child, unrelated)
        child = "import signal,time,os;signal.signal(signal.SIGTERM,signal.SIG_IGN);print(os.getpid(),flush=True);time.sleep(20)"
        leader = subprocess.Popen(
            [sys.executable, "-c", f"import subprocess,sys;subprocess.Popen([sys.executable,'-c',{child!r}])"],
            start_new_session=True,
            stdout=subprocess.PIPE,
        )
        self.addCleanup(self._reap_test_child, leader)
        pid = int(leader.stdout.readline())
        leader.wait(timeout=5)
        state = {}
        self.assertIn(pid, lifecycle.live_members(leader.pid, self.directory))
        lifecycle.stop_server(leader, self.directory, state, grace=1, term=0.1, kill=3)
        self.assertEqual([x["signal"] for x in state["escalations"]], ["SIGTERM", "SIGKILL"])
        self.assertEqual(state["remaining"], {})
        self.assertIsNone(unrelated.poll())

    @unittest.skipUnless(sys.platform == "linux", "requires Linux sessions")
    def test_normal_shutdown(self):
        proc = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(20)"], start_new_session=True)
        self.addCleanup(self._reap_test_child, proc)
        state = {}
        lifecycle.stop_server(proc, self.directory, state, grace=3)
        self.assertEqual(proc.returncode, -signal.SIGTERM)
        self.assertNotIn("escalations", state)

    @staticmethod
    def _reap_test_child(proc):
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=3)
        if proc.stdout:
            proc.stdout.close()


if __name__ == "__main__":
    unittest.main()
