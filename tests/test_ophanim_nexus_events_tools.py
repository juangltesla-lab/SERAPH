from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from app.neural_archive.bootstrap_vault import normalize_and_seed_vault
from app.neural_archive.engine import NeuralArchiveEngine
from app.neural_archive.tools import execute_archive_fast_command, parse_archive_fast_command, register_neural_archive_tools
from app.tools import ToolRegistry, ToolSpec


class OphanimNexusEventsAndToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.vault = self.root / "vault"
        self.state = self.root / "state"
        self.backups = self.root / "backups"
        self.vault.mkdir(parents=True, exist_ok=True)
        phi_dir = self.vault / "05_Research" / "Project Phi"
        phi_dir.mkdir(parents=True, exist_ok=True)
        (phi_dir / "Overview.md").write_text(
            "---\ntitle: Campo Φ\nid: project-phi\ntype: research-project\ndomain: research\nstatus: active\n---\n\n# Campo Φ\n",
            encoding="utf-8",
        )
        self.engine = NeuralArchiveEngine(
            self.vault,
            state_dir=self.state,
            backup_dir=self.backups,
            start_watcher=False,
        )
        normalize_and_seed_vault(self.engine)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_canonical_events_dedup_replay_and_reopen_milestone(self) -> None:
        base_seq = self.engine.events.current_seq

        # 1) Búsqueda emite search.started + search.completed
        res_s = self.engine.search("equivalencia débil campo phi", limit=5)
        self.assertTrue(res_s["ok"])

        # 2) Nota + relación emiten note.created, entity.created, entity.linked, graph.updated
        n1 = self.engine.create_note(
            {"title": "Métrica de Schwarzschild", "type": "concept", "domain": "physics", "body": "Solución esférica de vacío."}
        )
        self.engine.link_entities(n1["note_id"], "phi-m006", "related_to", justification="Referencia relativista")

        # 3) Validar y reabrir hito
        self.engine.update_milestone(
            "phi-m000",
            status="validated",
            validated=True,
            human_reviewed=True,
            evidence=["Misner-Thorne-Wheeler cap. 1"],
            actor="user",
        )
        reop = self.engine.reopen_milestone("phi-m000", reason="Revisar límite post-newtoniano", actor="seraph")
        self.assertTrue(reop["reopened"])
        self.assertFalse(reop["validated"])

        # 4) Contexto bidireccional y enfoque 3D
        ctx = self.engine.update_workspace_context({"mode": "ophanim", "selected_id": n1["note_id"], "domain_filter": "physics"})
        self.assertEqual(ctx["selected_id"], n1["note_id"])
        foc = self.engine.focus_node("matemáticas")
        self.assertTrue(foc["ok"])
        self.assertEqual(foc["domain"], "mathematics")

        # 5) Replay desde base_seq contiene todos los tipos canónicos
        events = self.engine.get_recent_events(since_seq=base_seq, limit=100)["events"]
        types = {e["type"] for e in events}
        for req in (
            "search.started",
            "search.completed",
            "note.created",
            "entity.created",
            "entity.linked",
            "milestone.validated",
            "milestone.reopened",
            "project.updated",
            "graph.updated",
            "workspace.context.changed",
            "workspace.focus_requested",
        ):
            self.assertIn(req, types, f"Falta evento canónico {req}")

        # 6) Deduplicación anti-bucle por (type, entity_id, revision)
        ev1 = self.engine.events.publish("note.updated", {"note_id": n1["note_id"]}, entity_id=n1["note_id"], revision="rev_abc")
        ev2 = self.engine.events.publish("note.updated", {"note_id": n1["note_id"]}, entity_id=n1["note_id"], revision="rev_abc")
        self.assertFalse(ev1.get("deduplicated", False))
        self.assertTrue(ev2.get("deduplicated", False))

    def test_02_all_19_tools_and_natural_commands_and_diff_geometry_chain(self) -> None:
        reg = ToolRegistry()
        register_neural_archive_tools(reg, ToolSpec)
        expected_19 = {
            "archive.search",
            "archive.read_note",
            "archive.create_note",
            "archive.update_note",
            "archive.link_entities",
            "archive.find_related_concepts",
            "archive.get_project",
            "archive.get_project_tree",
            "archive.get_progress",
            "archive.create_milestone",
            "archive.update_milestone",
            "archive.reopen_milestone",
            "archive.record_session",
            "archive.register_contradiction",
            "archive.get_learning_dependencies",
            "archive.get_pending_tasks",
            "archive.focus_node",
            "archive.open_view",
            "archive.get_workspace_context",
        }
        registered = set(reg._tools.keys())
        self.assertTrue(expected_19.issubset(registered), f"Faltan herramientas: {expected_19 - registered}")

        # Cadena completa Sección 15 hasta Geometría diferencial
        deps = self.engine.get_learning_dependencies("comp-diff-geometry")
        self.assertTrue(deps["ok"])
        route_ids = [n["id"] for n in deps["ordered_route"]]
        self.assertEqual(
            route_ids,
            [
                "comp-linear-algebra",
                "comp-vector-spaces",
                "comp-linear-maps",
                "comp-multilinear-forms",
                "comp-tensor-calculus",
                "comp-diff-geometry",
            ],
        )

        # Comandos naturales nuevos
        cmd_focus = parse_archive_fast_command("Enfoca el cúmulo de matemáticas")
        self.assertIsNotNone(cmd_focus)
        assert cmd_focus is not None
        out_f = execute_archive_fast_command(cmd_focus, engine=self.engine)
        self.assertTrue(out_f["ok"])
        self.assertEqual(out_f["result"]["domain"], "mathematics")

        cmd_brain = parse_archive_fast_command("Abre el cerebro neuronal")
        self.assertIsNotNone(cmd_brain)
        assert cmd_brain is not None
        self.assertEqual(cmd_brain["tool_args"]["view_id"], "neural-brain")

        cmd_uni = parse_archive_fast_command("Abre el universo del conocimiento")
        self.assertIsNotNone(cmd_uni)
        assert cmd_uni is not None
        self.assertEqual(cmd_uni["tool_args"]["view_id"], "knowledge-universe")

    def test_03_obsidian_cors_ws_replay_and_bidirectional_context(self) -> None:
        from app.main import app as fastapi_app
        from app.neural_archive import api as na_api

        tok = self.engine.auth.token
        headers = {"X-Seraph-Archive-Token": tok, "Origin": "app://obsidian.md"}
        na_api.set_archive_router_engine(self.engine)
        try:
            client = TestClient(fastapi_app, base_url="http://127.0.0.1:8765")
            r_opt = client.options("/api/archive/dashboard", headers={"Origin": "app://obsidian.md/"})
            self.assertEqual(r_opt.status_code, 204)
            self.assertIn("app://obsidian.md", r_opt.headers.get("access-control-allow-origin", ""))

            r_diag = client.get("/api/archive/diagnostics", headers=headers)
            self.assertEqual(r_diag.status_code, 200)
            self.assertTrue(r_diag.json()["token_present"])

            # Probar WebSocket con replay since_seq y workspace_context bidireccional
            seq_before = self.engine.events.current_seq
            self.engine.focus_node("project-phi")
            with client.websocket_connect(
                f"/ws/archive?token={tok}&client=obsidian&since_seq={seq_before}",
                headers={"host": "127.0.0.1:8765"},
            ) as ws:
                hello = ws.receive_json()
                self.assertEqual(hello["type"], "hello")
                replayed = ws.receive_json()
                self.assertEqual(replayed["type"], "workspace.focus_requested")

                ws.send_json({"type": "workspace_context", "context": {"mode": "knowledge-universe", "selected_id": "project-phi"}})
                ws.send_json({"type": "ping"})
                got_pong = False
                for _ in range(5):
                    m = ws.receive_json()
                    if m.get("type") == "pong":
                        got_pong = True
                        break
                self.assertTrue(got_pong)

            ws_ctx = self.engine.get_workspace_context()
            self.assertEqual(ws_ctx["mode"], "knowledge-universe")
            self.assertEqual(ws_ctx["selected_id"], "project-phi")
        finally:
            na_api.set_archive_router_engine(None)


if __name__ == "__main__":
    unittest.main()
