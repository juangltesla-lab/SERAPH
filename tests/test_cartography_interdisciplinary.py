"""Pruebas de regresión para la Cartografía Interdisciplinaria, 12 Macro-Dominios, 10 Estados y Expansión Dinámica (Secciones 23–26)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app as fastapi_app
from app.neural_archive import api as na_api
from app.neural_archive.bootstrap_vault import normalize_and_seed_vault
from app.neural_archive.engine import NeuralArchiveEngine
from app.neural_archive.schema import LIFECYCLE_STATES, MACRO_DOMAIN_IDS
from app.neural_archive.tools import (
    execute_archive_fast_command,
    parse_archive_fast_command,
    register_neural_archive_tools,
)
from app.tools import ToolRegistry, ToolSpec


class TestInterdisciplinaryCartography(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.vault = self.root / "vault"
        self.state = self.root / "state"
        self.backups = self.root / "backups"
        phi_dir = self.vault / "05_Research" / "Project Phi"
        phi_dir.mkdir(parents=True, exist_ok=True)
        (phi_dir / "Overview.md").write_text(
            "---\ntitle: Campo Φ\nid: project-phi\ntype: research-project\ndomain: research\nstatus: exploratory\n---\n\n# Campo Φ\n",
            encoding="utf-8",
        )
        oq_dir = phi_dir / "Open Questions"
        oq_dir.mkdir(parents=True, exist_ok=True)
        (oq_dir / "Compatibilidad con la equivalencia débil.md").write_text(
            "---\ntitle: Compatibilidad con la equivalencia débil\nid: phi-q001\ntype: open-question\nproject: project-phi\nstatus: pending\n---\n\n# Compatibilidad\n",
            encoding="utf-8",
        )
        self.engine = NeuralArchiveEngine(
            self.vault,
            state_dir=self.state,
            backup_dir=self.backups,
            start_watcher=False,
        )
        self.seed_res = normalize_and_seed_vault(self.engine, include_cartography=True)

    def tearDown(self) -> None:
        na_api.set_archive_router_engine(None)
        self._tmp.cleanup()

    def test_01_twelve_macro_domains_multi_domain_membership_and_zero_broken_links(self) -> None:
        self.assertEqual(len(MACRO_DOMAIN_IDS), 12)
        self.assertEqual(len(LIFECYCLE_STATES), 10)
        self.assertEqual(self.seed_res["broken_links"], 0)

        # Idempotencia estricta
        second = normalize_and_seed_vault(self.engine, include_cartography=True)
        self.assertEqual(len(second["created_files"]), 0)
        self.assertEqual(len(second["updated_files"]), 0)

        # Multi-dominio sin duplicación documental (Sección 24): sim-orbits-nbody aparece en 6 dominios con un único .md
        md_matches = list(self.vault.rglob("*Órbitas*N Cuerpos*.md"))
        self.assertEqual(len(md_matches), 1)
        for dom in ("physics", "mathematics", "astronomy", "computing", "engineering", "projects"):
            notes = self.engine.indexer.list_notes(domain=dom, include_secondary_domains=True)
            ids = {n["note_id"] for n in notes}
            self.assertIn("sim-orbits-nbody", ids, f"sim-orbits-nbody debe pertenecer transversalmente a {dom}")

        # Dominio vacío (biblioteca) marcado explícitamente pendiente de desarrollo, cero nodos ficticios
        overview = self.engine.get_domain_overview()
        self.assertEqual(len(overview["domains"]), 12)
        self.assertTrue(overview["library_pending_development"])
        self.assertEqual(overview["library_documents_count"], 0)
        self.assertNotIn("global_knowledge_pct", overview)

    def test_02_epistemic_honesty_independent_states_and_anti_fabrication(self) -> None:
        # 1) Prohibido acreditar demonstrated-competency sin evidencias verificables
        with self.assertRaises(ValueError):
            self.engine.create_note(
                {
                    "title": "Gravedad Cuántica Dominada",
                    "type": "competency",
                    "domain": "physics",
                    "status": "demonstrated-competency",
                    "learning_state": "demonstrated-competency",
                    "validated": True,
                    "evidence": [],
                }
            )

        # 2) Neurociencia y Gravedad Cuántica son estrictamente exploratorias, no dominadas
        neuro = self.engine.indexer.get_note("disc-neuroscience")
        self.assertIsNotNone(neuro)
        assert neuro is not None
        self.assertEqual(neuro["learning_state"], "exploratory-interest")
        self.assertFalse(neuro["validated"])

        qg_comp = self.engine.indexer.get_note("comp-quantum-gravity")
        self.assertIsNotNone(qg_comp)
        assert qg_comp is not None
        self.assertEqual(qg_comp["learning_state"], "exploratory-interest")
        self.assertFalse(qg_comp["validated"])

        # 3) SPHEREx conserva parámetros históricos con advertencia no-universal y referencias observacionales
        sph = self.engine.indexer.get_note("project-astral-sentinels-spherex")
        self.assertIsNotNone(sph)
        assert sph is not None
        for token in ("102 canales", "64 dimensiones", "0.72", "IC 1805", "VV1343 Cas", "NGC 1027", "NO constantes universales"):
            self.assertIn(token, sph["body"])

        # 4) Banco holográfico distingue reflexión Pepper's Ghost de holografía física
        holo = self.engine.indexer.get_note("project-holographic-bench")
        self.assertIsNotNone(holo)
        assert holo is not None
        self.assertIn("Pepper's Ghost", holo["body"])
        self.assertIn("holografía física", holo["body"])

        # 5) Frey Láser está suspendido sin especificaciones inventadas ni completado
        frey = self.engine.indexer.get_note("project-frey-laser")
        self.assertIsNotNone(frey)
        assert frey is not None
        self.assertEqual(frey["project_state"], "suspended")

        # 6) Ninguna de las 27 competencias está falsamente validada sin evidencias
        ctree = self.engine.get_competency_tree()
        self.assertEqual(ctree["total_competencies"], 27)
        self.assertEqual(ctree["acquired_competencies"], 0)
        self.assertFalse(ctree["has_cycles"])

    def test_03_section_26_natural_commands_dynamic_expansion_and_events(self) -> None:
        base_seq = self.engine.events.current_seq

        # 1) Abrir nueva línea de investigación sobre gravedad cuántica
        c1 = parse_archive_fast_command("SERAPH, abre una nueva línea de investigación sobre gravedad cuántica.")
        self.assertIsNotNone(c1)
        assert c1 is not None
        r1 = execute_archive_fast_command(c1, engine=self.engine)
        self.assertTrue(r1["ok"], r1)
        self.assertEqual(r1["result"]["status"], "exploratory-interest")
        self.assertTrue((self.vault / r1["result"]["rel_path"]).is_file())

        # 2) Añadir demostración al árbol de cálculo tensorial
        c2 = parse_archive_fast_command("Añade esta demostración al árbol de cálculo tensorial.")
        self.assertIsNotNone(c2)
        assert c2 is not None
        r2 = execute_archive_fast_command(c2, engine=self.engine)
        self.assertTrue(r2["ok"], r2)
        self.assertIn("Cálculo tensorial", r2["reply"])

        # 3) Relacionar transformada de Laplace con control
        c3 = parse_archive_fast_command("Relaciona la transformada de Laplace con mis estudios de control.")
        self.assertIsNotNone(c3)
        assert c3 is not None
        r3 = execute_archive_fast_command(c3, engine=self.engine)
        self.assertTrue(r3["ok"], r3)
        self.assertEqual(r3["result"]["source_id"], "comp-fourier-laplace")
        self.assertEqual(r3["result"]["target_id"], "comp-control-theory")

        # 4) Registrar experimento de óptica
        c4 = parse_archive_fast_command("Registra este experimento de óptica.")
        self.assertIsNotNone(c4)
        assert c4 is not None
        r4 = execute_archive_fast_command(c4, engine=self.engine)
        self.assertTrue(r4["ok"], r4)
        self.assertEqual(r4["result"]["domain"], "photonics")

        # 5) Recuperar desarrollos de SPHEREx
        c5 = parse_archive_fast_command("Recupera nuestros desarrollos de SPHEREx.")
        self.assertIsNotNone(c5)
        assert c5 is not None
        r5 = execute_archive_fast_command(c5, engine=self.engine)
        self.assertTrue(r5["ok"], r5)
        self.assertIn("Astral Sentinels", r5["reply"])

        # 6) Qué matemáticas necesito dominar antes de estudiar teoría cuántica de campos
        c6 = parse_archive_fast_command("Muéstrame qué matemáticas necesito dominar antes de estudiar teoría cuántica de campos.")
        self.assertIsNotNone(c6)
        assert c6 is not None
        r6 = execute_archive_fast_command(c6, engine=self.engine)
        self.assertTrue(r6["ok"], r6)
        math_titles = [m["title"] for m in r6["result"]["math_prerequisites"]]
        self.assertIn("Álgebra lineal", math_titles)
        self.assertIn("Cálculo tensorial", math_titles)
        self.assertIn("Teoría de grupos y simetrías", math_titles)
        self.assertIn("Análisis complejo", math_titles)

        # 7) Registrar avances del banco holográfico
        c7 = parse_archive_fast_command("Registra los avances del banco holográfico.")
        self.assertIsNotNone(c7)
        assert c7 is not None
        r7 = execute_archive_fast_command(c7, engine=self.engine)
        self.assertTrue(r7["ok"], r7)
        self.assertIn("Banco Holográfico", r7["reply"])

        # 8) Investigaciones/proyectos suspendidos
        c8 = parse_archive_fast_command("Muéstrame las investigaciones que he dejado suspendidas.")
        self.assertIsNotNone(c8)
        assert c8 is not None
        r8 = execute_archive_fast_command(c8, engine=self.engine)
        self.assertTrue(r8["ok"], r8)
        self.assertIn("Frey Láser", r8["reply"])

        # 9) Actualizar árbol de competencias científicas
        c9 = parse_archive_fast_command("Actualiza mi árbol de competencias científicas.")
        self.assertIsNotNone(c9)
        assert c9 is not None
        r9 = execute_archive_fast_command(c9, engine=self.engine)
        self.assertTrue(r9["ok"], r9)
        self.assertEqual(r9["result"]["view_id"], "competency-tree")

        # 10) Priorización anti-dispersión
        c10 = parse_archive_fast_command("¿Qué debo priorizar para evitar dispersión?")
        self.assertIsNotNone(c10)
        assert c10 is not None
        r10 = execute_archive_fast_command(c10, engine=self.engine)
        self.assertTrue(r10["ok"], r10)
        self.assertTrue(len(r10["result"]["high_leverage_prerequisites"]) > 0)

        # Verificar eventos reales emitidos en el bus
        evs = self.engine.get_recent_events(since_seq=base_seq, limit=120)["events"]
        ev_types = {e["type"] for e in evs}
        for req in ("note.created", "note.updated", "entity.linked", "project.updated", "graph.updated", "open_view"):
            self.assertIn(req, ev_types)

    def test_04_twenty_three_tools_and_rest_endpoints_and_empty_domain_anchor(self) -> None:
        reg = ToolRegistry()
        register_neural_archive_tools(reg, ToolSpec)
        self.assertGreaterEqual(len(reg._tools), 23)
        for name in (
            "archive.create_research_line",
            "archive.list_by_state",
            "archive.get_domain_overview",
            "archive.prioritize_focus",
        ):
            self.assertIn(name, reg._tools)

        na_api.set_archive_router_engine(self.engine)
        headers = {"X-Seraph-Archive-Token": self.engine.auth.token}
        client = TestClient(fastapi_app, base_url="http://127.0.0.1:8765")

        r_dom = client.get("/api/archive/domains", headers=headers)
        self.assertEqual(r_dom.status_code, 200)
        self.assertEqual(len(r_dom.json()["domains"]), 12)

        r_foc = client.get("/api/archive/focus-guidance", headers=headers)
        self.assertEqual(r_foc.status_code, 200)
        self.assertIn("recommendation", r_foc.json())

        r_sus = client.get("/api/archive/states/suspended", headers=headers)
        self.assertEqual(r_sus.status_code, 200)
        self.assertGreaterEqual(r_sus.json()["count"], 1)

        r_new = client.post(
            "/api/archive/research-lines",
            json={"topic": "Óptica Cuántica Experimental", "domain": "photonics", "status": "exploratory-interest"},
            headers=headers,
        )
        self.assertEqual(r_new.status_code, 200, r_new.text)
        self.assertTrue(r_new.json()["ok"])


if __name__ == "__main__":
    unittest.main()
