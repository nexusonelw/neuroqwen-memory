"""
Launcher behaviour that has nothing to do with MLX: the single-instance lock, the
bootstrap HTTP server, headless detection and the windowed-build stream fix.

None of these load a model, so they run in well under a second. They cover the
parts that are easy to get subtly wrong and hard to notice:

  * a stale lock file left by a crash must not block the next launch;
  * a live sibling must be detected so a second copy of a multi-gigabyte model is
    never loaded;
  * the bootstrap server must answer on the real port and then give it up cleanly,
    or Uvicorn cannot bind.

Run: .venv/bin/python -m unittest tests.test_launcher -v
"""

from __future__ import annotations

import json
import os
import socket
import tempfile
import unittest
import urllib.request
from contextlib import closing
from pathlib import Path

from neuroqwen import launcher, runtime_paths


def free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class DataDirIsolated(unittest.TestCase):
    """Every test here gets a throwaway data dir; none touch the real one."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        runtime_paths.set_data_dir(self._tmp.name)

    def tearDown(self) -> None:
        runtime_paths.set_data_dir(None)
        self._tmp.cleanup()


class SingleInstanceTests(DataDirIsolated):
    def test_no_lock_means_free(self) -> None:
        inst = launcher.SingleInstance(port=free_port())
        self.assertIsNone(inst.existing_url())

    def test_stale_lock_does_not_block_startup(self) -> None:
        # A crash leaves a lock naming a PID that is gone and a port nobody holds.
        # Treating that as "already running" would wedge the app permanently.
        port = free_port()
        runtime_paths.lock_path().write_text(
            json.dumps({"pid": 999999, "host": "127.0.0.1", "port": port}), encoding="utf-8"
        )
        inst = launcher.SingleInstance(port=port)
        self.assertIsNone(inst.existing_url(), "a dead instance must not look alive")
        inst.acquire()
        self.assertTrue(runtime_paths.lock_path().is_file())
        written = json.loads(runtime_paths.lock_path().read_text(encoding="utf-8"))
        self.assertEqual(os.getpid(), written["pid"])

    def test_live_sibling_is_detected(self) -> None:
        port = free_port()
        boot = launcher.BootstrapServer("127.0.0.1", port)
        self.assertTrue(boot.start())
        try:
            runtime_paths.lock_path().write_text(
                json.dumps({"pid": 999999, "host": "127.0.0.1", "port": port}), encoding="utf-8"
            )
            inst = launcher.SingleInstance(port=port)
            self.assertEqual(f"http://127.0.0.1:{port}", inst.existing_url())
        finally:
            boot.stop()

    def test_own_lock_is_not_a_sibling(self) -> None:
        # Re-reading our own lock must not make us think we are a duplicate.
        port = free_port()
        inst = launcher.SingleInstance(port=port)
        inst.acquire()
        self.assertIsNone(inst.existing_url())

    def test_release_only_removes_our_own_lock(self) -> None:
        port = free_port()
        inst = launcher.SingleInstance(port=port)
        inst.acquire()
        # Another process took over the lock after us; releasing must leave it alone.
        runtime_paths.lock_path().write_text(
            json.dumps({"pid": 424242, "host": "127.0.0.1", "port": port}), encoding="utf-8"
        )
        inst.release()
        self.assertTrue(runtime_paths.lock_path().is_file(), "clobbered another process's lock")


class BootstrapServerTests(DataDirIsolated):
    def test_serves_progress_page_then_frees_the_port(self) -> None:
        port = free_port()
        boot = launcher.BootstrapServer("127.0.0.1", port)
        self.assertTrue(boot.start())
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                body = resp.read().decode("utf-8")
            self.assertIn("text/html", resp.headers["Content-Type"])
            self.assertIn("NeuroQwen", body)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as resp:
                status = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(status["booting"], "the page polls on `booting`")
            self.assertEqual(str(runtime_paths.data_dir()), status["data_dir"])
        finally:
            boot.stop()

        # stop() must wait for the listening socket to actually go away, otherwise
        # Uvicorn's bind races it and the launch fails with EADDRINUSE.
        self.assertFalse(launcher._port_is_live("127.0.0.1", port))
        rebind = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        # SO_REUSEADDR because that is what Uvicorn does. The just-closed client
        # connections sit in TIME_WAIT, so a bind without it fails on the OS's
        # terms rather than telling us anything about the handover.
        rebind.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        with closing(rebind):
            rebind.bind(("127.0.0.1", port))

    def test_start_reports_failure_on_a_busy_port(self) -> None:
        port = free_port()
        holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        holder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        holder.bind(("127.0.0.1", port))
        holder.listen(1)
        try:
            boot = launcher.BootstrapServer("127.0.0.1", port)
            self.assertFalse(boot.start(), "must report failure rather than raise")
        finally:
            holder.close()

    def test_stage_text_is_surfaced(self) -> None:
        port = free_port()
        boot = launcher.BootstrapServer("127.0.0.1", port)
        self.assertTrue(boot.start())
        try:
            boot.stage = "正在编译皮层突触场"
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as resp:
                self.assertEqual("正在编译皮层突触场", json.loads(resp.read().decode("utf-8"))["stage"])
        finally:
            boot.stop()


class ModeSelectionTests(unittest.TestCase):
    def test_desktop_detection_matches_platform(self) -> None:
        import sys

        if sys.platform == "darwin" or os.name == "nt":
            self.assertTrue(launcher.has_desktop_session())
        else:
            self.assertEqual(
                bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")),
                launcher.has_desktop_session(),
            )

    def test_tray_backend_probe_does_not_raise(self) -> None:
        self.assertIsInstance(launcher.tray_backend_available(), bool)


class WindowedBuildTests(DataDirIsolated):
    def test_log_config_is_file_based_and_never_touches_a_tty(self) -> None:
        # Uvicorn's default config calls sys.stdout.isatty(); in a --noconsole
        # Windows build stdout is None and startup dies before binding a port.
        config = launcher.uvicorn_log_config(runtime_paths.log_path())
        self.assertIsNotNone(config)
        assert config is not None
        self.assertEqual(
            {"file"}, set(config["handlers"]), "only a file handler may be configured"
        )
        self.assertEqual(
            str(runtime_paths.log_path()), config["handlers"]["file"]["filename"]
        )
        for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
            self.assertEqual(["file"], config["loggers"][name]["handlers"])

    def test_no_log_config_when_streams_are_fine(self) -> None:
        self.assertIsNone(launcher.uvicorn_log_config(None))

    def test_redirect_is_a_noop_with_real_streams(self) -> None:
        import sys

        if sys.stdout is None:  # pragma: no cover
            self.skipTest("running without stdout")
        self.assertIsNone(launcher.redirect_std_streams())


if __name__ == "__main__":
    unittest.main(verbosity=2)
