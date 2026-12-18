from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from app.cognitive.fast_router import fast_command_router
from app.desktop.app_desktop import SeraphDesktopApp
from app.desktop.workspace import WorkspaceLayoutManager
from app.neural_archive.tools import _confirmed_view, execute_archive_fast_command


class WorkspaceReopenTests(TestCase):
    def test_second_launch_respects_workspace_flag(self):
        for workspace in (False, True):
            with self.subTest(workspace=workspace), TemporaryDirectory() as tmp:
                app = SeraphDesktopApp(state_dir=Path(tmp), open_workspace=workspace)
                app.guard.acquire = Mock(return_value=False)
                app.guard.signal_existing_instance = Mock()
                app.arrange_workspace = Mock(return_value={"ok": True})
                self.assertEqual(app.run(), 0)
                app.guard.signal_existing_instance.assert_called_once()
                self.assertEqual(app.arrange_workspace.call_count, int(workspace))

    def test_only_requested_vault(self):
        other = {"title": "SERAPH - Otra - Obsidian 1.15"}
        correct = {"title": "Inicio - SERAPH - Archivo - Obsidian 1.15"}
        self.assertEqual(WorkspaceLayoutManager.vault_windows([other, correct], "SERAPH - Archivo"), [correct])

    def test_late_maximization_retries(self):
        with TemporaryDirectory() as tmp, patch("app.desktop.workspace.time.sleep"):
            mgr = WorkspaceLayoutManager(state_dir=Path(tmp))
            mgr.ensure_obsidian_open = Mock(return_value={"ok": True, "already_open": False})
            mgr.find_target_windows = Mock(return_value={"seraph": [{}]})
            mgr.apply_split_layout = Mock(side_effect=[
                {"ok": True, "placed": {"seraph": True, "obsidian": placed}}
                for placed in (True, False, True)
            ])
            self.assertTrue(mgr.open_workspace()["ok"])
            self.assertEqual(mgr.apply_split_layout.call_count, 3)

    def test_spoken_command_and_disconnected_plugin(self):
        cmd = fast_command_router.route("SERAPH, necesito que ahora puedes abrir Obsidian, por favor. Obsidian")
        self.assertTrue(cmd["open_desktop_workspace"])
        eng = Mock()
        eng.events.obsidian_connected = False
        eng.open_view.return_value = {"view_id": "ophanim", "event_seq": 4, "obsidian_connected": False}
        with patch("app.neural_archive.tools._open_desktop_workspace", return_value=None) as launch:
            result = execute_archive_fast_command(cmd, engine=eng)
        launch.assert_called_once_with(eng)
        self.assertFalse(result["ok"])
        self.assertFalse(result["result"]["confirmed"])

    def test_only_explicit_request(self):
        self.assertTrue(fast_command_router.route("Abre Obsidian")["open_desktop_workspace"])
        for phrase in ("No abras Obsidian", "¿Cómo puedo abrir Obsidian?"):
            self.assertFalse((fast_command_router.route(phrase) or {}).get("open_desktop_workspace"))

    def test_ack_requires_new_obsidian_context_for_requested_mode(self):
        eng = Mock()
        eng.events.obsidian_connected = True
        request = {"view_id": "ophanim", "event_seq": 539}
        for source, mode, expected in (("seraph", "ophanim", False), ("obsidian", "other", False),
                                       ("obsidian", "ophanim", True)):
            eng.events.replay_since.return_value = [
                {"source": source, "type": "workspace.context.changed", "payload": {"mode": mode}}
            ]
            self.assertEqual(_confirmed_view(eng, request, timeout=0), expected)
            eng.events.replay_since.assert_called_with(539)
