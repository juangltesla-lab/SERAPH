from __future__ import annotations

import http.server
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from app.desktop.app_desktop import build_seraph_tray_image
from app.desktop.installer import build_autostart_command, generate_seraph_ico, install_desktop_integration, write_vbs_launcher
from app.desktop.runtime import SeraphRuntimeSupervisor, SingleInstanceGuard
from app.desktop.workspace import WorkspaceLayoutManager, compute_split_bounds


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class SeraphDesktopAndRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.state_dir = self.root / "desktop_state"
        self.state_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_workspace_split_bounds_multiple_resolutions_and_state(self) -> None:
        for area in [(0, 0, 1366, 728), (0, 0, 1920, 1040), (1920, 0, 2560, 1400)]:
            b = compute_split_bounds(area, seraph_ratio=0.35)
            sx, sy, sw, sh = b["seraph"]
            ox, oy, ow, oh = b["obsidian"]
            self.assertEqual(sx, area[0])
            self.assertEqual(sy, area[1])
            self.assertEqual(oy, area[1])
            self.assertEqual(sh, area[3])
            self.assertEqual(oh, area[3])
            self.assertEqual(ox, sx + sw)
            self.assertEqual(sw + ow, area[2])
            self.assertAlmostEqual(sw / area[2], 0.35, delta=0.02)

        mgr = WorkspaceLayoutManager(state_dir=self.state_dir, seraph_ratio=0.35)
        with (
            mock.patch("app.desktop.workspace._find_obsidian_executable", return_value=None),
            mock.patch.object(mgr, "find_target_windows", return_value={"seraph": [], "obsidian": []}),
            mock.patch("os.startfile", side_effect=OSError("no obsidian"), create=True),
        ):
            res_obs = mgr.ensure_obsidian_open(vault_name="Inexistente", wait_window_s=0.5)
            self.assertFalse(res_obs["ok"])
            self.assertTrue(bool(res_obs.get("error")))

    def test_02_single_instance_guard_and_wakeup_signal(self) -> None:
        guard1 = SingleInstanceGuard(state_dir=self.state_dir, name="Local\\TestSeraphGuard_" + str(os.getpid()))
        self.assertTrue(guard1.acquire())
        try:
            guard2 = SingleInstanceGuard(state_dir=self.state_dir, name=guard1.mutex_name)
            self.assertFalse(guard2.acquire())
            guard2.signal_existing_instance()
            self.assertTrue(guard1.consume_wakeup_signal())
            self.assertFalse(guard1.consume_wakeup_signal())
        finally:
            guard1.release()

    def test_03_runtime_supervisor_persistent_and_crash_autorecovery(self) -> None:
        port = _free_port()
        mini_server_code = (
            "import http.server, sys\n"
            f"port = {port}\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "    def do_GET(self):\n"
            "        self.send_response(200)\n"
            "        self.end_headers()\n"
            "        self.wfile.write(b'OK')\n"
            "    def log_message(self, *a): pass\n"
            "http.server.ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()\n"
        )
        sup = SeraphRuntimeSupervisor(
            host="127.0.0.1",
            port=port,
            state_dir=self.state_dir,
            server_cmd=[sys.executable, "-u", "-c", mini_server_code],
            health_url=f"http://127.0.0.1:{port}/",
            health_interval_s=0.35,
            max_restarts=4,
        )
        try:
            self.assertTrue(sup.start(wait_ready_s=10.0))
            self.assertEqual(sup.status_state, "running")
            first_pid = sup._proc.pid if sup._proc else None
            self.assertIsNotNone(first_pid)

            # Simular caída inesperada del proceso backend -> debe autorecuperarse
            assert sup._proc is not None
            sup._proc.kill()
            sup._proc.wait(timeout=3.0)

            deadline = time.monotonic() + 10.0
            recovered = False
            while time.monotonic() < deadline:
                if sup.restart_count >= 1 and sup._proc is not None and sup._proc.pid != first_pid and sup.is_backend_healthy():
                    recovered = True
                    break
                time.sleep(0.2)
            self.assertTrue(recovered, f"El runtime no se autorecuperó tras caída: {sup.snapshot()}")
        finally:
            sup.stop_all()
            self.assertEqual(sup.status_state, "stopped")

    def test_04_startup_brief_query(self) -> None:
        port = _free_port()
        na_dir = self.state_dir.parent / "neural_archive"
        na_dir.mkdir(parents=True, exist_ok=True)
        (na_dir / "archive_token.key").write_text("test_token_1234567890abcdef", encoding="utf-8")

        class _BriefHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.headers.get("X-Seraph-Archive-Token") != "test_token_1234567890abcdef":
                    self.send_response(401)
                    self.end_headers()
                    return
                body = json.dumps({"ok": True, "summary_text": "Investigación activa: Proyecto Campo Phi (0/10 hitos)."}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), _BriefHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            sup = SeraphRuntimeSupervisor(host="127.0.0.1", port=port, state_dir=self.state_dir)
            brief = sup.fetch_startup_brief()
            self.assertIsNotNone(brief)
            assert brief is not None
            self.assertTrue(brief["ok"])
            self.assertIn("Campo Phi", brief["summary_text"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_05_tray_icon_ico_vbs_and_autostart_dry_run(self) -> None:
        img = build_seraph_tray_image(64)
        self.assertEqual(img.size, (64, 64))
        ico = generate_seraph_ico(self.state_dir / "seraph.ico")
        self.assertTrue(ico.is_file())
        self.assertGreater(ico.stat().st_size, 1000)

        vbs = write_vbs_launcher(Path.cwd(), mode="workspace", state_dir=self.state_dir)
        self.assertIn("--workspace", vbs.read_text(encoding="utf-8"))

        with mock.patch.dict(os.environ, {"SERAPH_HOME": str(self.root / "seraph_home")}):
            res = install_desktop_integration(repo_root=Path.cwd(), enable_autostart=True, dry_run=True)
            self.assertTrue(res["ok"])
            self.assertTrue(res["autostart"]["enabled"])
            self.assertIn("Launch_SERAPH_Autostart.vbs", res["autostart"]["command"])
            self.assertEqual(build_autostart_command(Path.cwd(), minimized=True, state_dir=self.state_dir).lower().split()[0], "wscript.exe")

    def test_06_ui_hide_keeps_runtime_alive_vs_explicit_shutdown(self) -> None:
        from app.desktop.app_desktop import SeraphDesktopApp

        app = SeraphDesktopApp(port=_free_port(), state_dir=self.state_dir)
        fake_win = mock.MagicMock()
        app._window = fake_win
        with mock.patch.object(app.runtime, "stop_all") as stop_mock:
            app.hide_window()
            fake_win.hide.assert_called_once()
            stop_mock.assert_not_called()

            app.request_explicit_shutdown()
            stop_mock.assert_called_once()
            fake_win.destroy.assert_called_once()

    def test_07_windows_shortcut_handles_spaces_in_path(self) -> None:
        if sys.platform != "win32":
            self.skipTest("Prueba específica de Windows .lnk")
        from app.desktop.installer import create_windows_shortcut

        lnk_path = self.root / "folder with spaces" / "Test Seraph.lnk"
        ico = generate_seraph_ico(self.state_dir / "test icon.ico")
        out = create_windows_shortcut(
            shortcut_path=lnk_path,
            target_path=Path(os.getenv("WINDIR") or r"C:\Windows") / "System32" / "wscript.exe",
            arguments='"C:\\Path With Spaces\\Launch.vbs"',
            working_dir=self.root,
            icon_path=ico,
            description="Prueba acceso directo SERAPH",
        )
        self.assertTrue(out.is_file())
        self.assertGreater(out.stat().st_size, 100)

    def test_08_configurable_ratio_and_maximize_restore_workspace(self) -> None:
        mgr = WorkspaceLayoutManager(state_dir=self.state_dir, seraph_ratio=0.35)
        r = mgr.set_split_ratio(0.42)
        self.assertAlmostEqual(r, 0.42, places=3)
        st1 = mgr.load_state()
        self.assertAlmostEqual(st1["seraph_ratio"], 0.42, places=3)

        with mock.patch.object(mgr, "find_target_windows", return_value={"seraph": [], "obsidian": []}):
            mx = mgr.maximize_obsidian()
            self.assertTrue(mx["ok"])
            self.assertTrue(mgr.load_state().get("obsidian_maximized"))

            rs = mgr.restore_workspace_layout()
            self.assertTrue(rs["ok"])
            self.assertFalse(mgr.load_state().get("obsidian_maximized"))
            self.assertAlmostEqual(mgr.load_state()["seraph_ratio"], 0.42, places=3)


if __name__ == "__main__":
    unittest.main()
