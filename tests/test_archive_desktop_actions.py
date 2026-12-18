import asyncio
from unittest import TestCase
from unittest.mock import Mock, patch
from tempfile import TemporaryDirectory
from pathlib import Path
from app.cognitive.fast_router import fast_command_router, request_steps
from app.neural_archive.tools import execute_archive_fast_command
from app.neural_archive.engine import NeuralArchiveEngine
from app.desktop.runtime import SeraphRuntimeSupervisor


class ArchiveActions(TestCase):
    def test_cold_view_queues_without_waiting_for_window_or_ack(self):
        eng = Mock()
        eng.events.obsidian_connected = False
        eng.open_view.return_value = {"obsidian_connected":False, "view_id":"timeline",
                                      "event_seq":90, "queued_for_reconnect":True}
        with patch("app.neural_archive.tools.get_neural_archive_engine",return_value=eng), \
                patch("app.neural_archive.tools._wake_workspace") as wake:
            out = execute_archive_fast_command(fast_command_router.route("Abre timeline en Obsidian"))
        wake.assert_called_once_with(eng)
        eng.events.replay_since.assert_not_called()
        self.assertTrue(out["ok"])
        self.assertFalse(out["result"]["confirmed"])
        self.assertIn("cola", out["reply"])

    def test_focus_selection_not_mistaken_for_frame(self):
        eng = Mock()
        eng.focus_node.return_value = {"ok":True,"obsidian_connected":True,"node_id":"node1",
                                      "event_seq":42,"title":"Física"}
        eng.events.replay_since.return_value = [
            {"type":"workspace.context.changed","source":"obsidian",
             "payload":{"focus_seq":42,"selected_id":"node1","focus_state":"selected"}},
            {"type":"workspace.context.changed","source":"obsidian",
             "payload":{"focus_seq":42,"selected_id":"other","focus_state":"rendered"}},
        ]
        out = execute_archive_fast_command(fast_command_router.route("Enfoca física en Ophanim"),engine=eng)
        self.assertTrue(out["result"]["selected"])
        self.assertFalse(out["result"]["confirmed"])

    def test_title_search_skips_embedding_model(self):
        eng = Mock()
        eng.indexer.search_fts.return_value = [{"title":"Teoría de control","note_id":"c"}]
        cmd = fast_command_router.route("Busca en Obsidian sobre teoría de control")
        result = execute_archive_fast_command(cmd,engine=eng)
        eng.search.assert_not_called()
        self.assertEqual(result["result"]["model_id"],"title-fts")

    def test_spoken_graph_request(self):
        cmd = fast_command_router.route("No, mejor, mejor muéstrame muéstrame, por favor, en en la representación de obsidiana de Offani nuestra metodología relacionado con teoría de control")
        self.assertEqual(cmd["tool_name"],"archive.locate")
        self.assertEqual(cmd["tool_args"]["topic"],"metodologia relacionado con teoria de control")

    def test_compound(self):
        parts = request_steps("Abre Obsidian y luego busca en Neural Archive sobre Fourier y enfoca el nodo de Física")
        commands = [fast_command_router.route(p) for p in parts]
        self.assertEqual([c["tool_name"] for c in commands], ["archive.open_view","archive.search","archive.focus_node"])
        self.assertEqual(commands[1]["tool_args"]["query"], "fourier")

    def test_local_actions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            vault = root / "vault"
            vault.mkdir()
            eng = NeuralArchiveEngine(vault, state_dir=root/"state")
            def run(text):
                command = fast_command_router.route(text)
                self.assertTrue(command, text)
                result = execute_archive_fast_command(command, engine=eng)
                self.assertTrue(result["ok"],result["reply"])
                return result
            run("Crea una nota en Obsidian llamada Óptica cuántica: Haz de luz")
            self.assertIn("Óptica cuántica",run("Busca en mi bóveda sobre óptica")["reply"])
            note = next(vault.rglob("*.md"))
            text = note.read_text(encoding="utf-8")
            self.assertIn("Haz de luz", text)
            seq = eng.events.current_seq
            note.write_text(text+"\nCambio desde Obsidian\n", encoding="utf-8")
            eng.notify_obsidian_vault_event("modify", note.relative_to(vault).as_posix())
            updates = [e for e in eng.events.replay_since(seq) if e["source"] == "obsidian"]
            self.assertEqual([e["type"] for e in updates], ["note.updated", "graph.updated"])
            self.assertTrue(updates[-1]["payload"]["updated_nodes"])
            self.assertIn("pendientes",run("Dame un resumen de Neural Archive")["reply"])
            self.assertFalse(run("Enfoca el nodo de física")["result"]["confirmed"])

    def test_view_without_scan(self):
        eng = Mock()
        eng.events.obsidian_connected=True
        eng.open_view.return_value={"event_seq": 9,"view_id":"timeline","obsidian_connected": True}
        eng.events.replay_since.return_value=[{"type":"workspace.context.changed","source":"obsidian","payload":{"mode":"timeline"}}]
        cmd=fast_command_router.route("Cambia al modo timeline en Obsidian")
        self.assertTrue(execute_archive_fast_command(cmd,engine=eng)["ok"])
        eng.sync_incremental.assert_not_called()

    def test_focus_specific_ack(self):
        eng = Mock()
        eng.focus_node.return_value = {"ok":True,"obsidian_connected":True,"event_seq":42,"title":"Física"}
        eng.events.replay_since.side_effect = [[{"type":"workspace.context.changed","source":"obsidian",
            "payload":{"focus_seq":n,"focus_state":"rendered"}}] for n in [40,42]]
        result=execute_archive_fast_command(fast_command_router.route("Enfoca física en Ophanim"),engine=eng)
        self.assertTrue(result["result"]["confirmed"])
        self.assertEqual(eng.events.replay_since.call_count,2)

    def test_registered_tools_require_specific_scene_ack(self):
        from app.neural_archive.tools import register_neural_archive_tools
        from app.tools import ToolRegistry, ToolSpec
        registry = ToolRegistry()
        register_neural_archive_tools(registry, ToolSpec)
        eng = Mock(spec=NeuralArchiveEngine)
        eng.events = Mock(obsidian_connected=True)
        eng.open_view.return_value = {"view_id":"graph","event_seq":1,"obsidian_connected":True}
        eng.focus_node.return_value = {"node_id":"n","title":"Nodo","ok":True,"event_seq":3,"obsidian_connected":True}
        def ack(**data):
            return [{"source":"obsidian","type":"workspace.context.changed","payload":data}]
        eng.events.replay_since.side_effect = [
            ack(mode="neural-brain", scene={"visible":True}),
            ack(view_seq=1,mode="neural-brain", scene={"visible":False}),
            ack(focus_seq=3,selected_id="n",focus_state="selected",scene={"visible":False}),
        ]
        async def request():
            ctx = {"archive_engine":eng}
            view = await registry._tools["archive.open_view"].handler({"view_id":"graph"},ctx)
            self.assertTrue(view["data"]["confirmed"])
            self.assertIn("segundo plano", view["summary"])
            focus = await registry._tools["archive.focus_node"].handler({"node_id":"n"},ctx)
            self.assertTrue(focus["data"]["selected"])
            self.assertFalse(focus["data"]["confirmed"])
            self.assertIn("segundo plano", focus["summary"])
        asyncio.run(request())

    def test_late_foreground_after_hidden_selection(self):
        from app.neural_archive.sync import ArchiveEventBus
        bus = ArchiveEventBus()
        bus.update_workspace_context({"mode":"ophanim","focus_seq":12,"focus_state":"selected",
            "scene":{"visible":False,"fps":0,"other":"ignore"}})
        bus.update_workspace_context({"mode":"ophanim","focus_seq":12,"focus_state":"rendered",
            "scene":{"visible":True,"fps":48}})
        bus.update_workspace_context({"mode":"timeline"})
        first, second, third = [item["payload"] for item in bus.replay_since(0)]
        self.assertEqual(first["scene"], {"visible":False,"fps":0})
        self.assertEqual(second["focus_state"], "rendered")
        self.assertNotIn("focus_seq", third)
        self.assertNotIn("scene", third)

    def test_no_duplicate_when_http_slow(self):
        with TemporaryDirectory() as tmp:
            sup=SeraphRuntimeSupervisor(state_dir=Path(tmp))
            with patch.object(sup,"is_backend_healthy",return_value=False), patch.object(sup,"_port_in_use",return_value=True), patch.object(sup,"_spawn_process") as spawn:
                sup._stop_event.wait=lambda timeout: sup._stop_event.set()
                sup._supervise_loop()
                spawn.assert_not_called()
