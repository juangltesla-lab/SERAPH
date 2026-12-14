"""Suite integral de aceptación y regresión para las Secciones 27–33 de SERAPH.

Valida los 20 criterios obligatorios de la Sección 33:
 1. Creación de una rama científica nueva (create_domain / create_research_line).
 2. Expansión de la rama con conceptos, hipótesis, ecuaciones y dependencias (expand_branch + move/merge/split).
 3. Reformulación parcial de una investigación (invalidate_claim + find_consistent_frontier + reformulate_research).
 4. Retirada / archivado de una rama del grafo activo (propose_pruning + archive_branch).
 5. Preservación de fundamentos científicos generales (gravitación newtoniana, principio de equivalencia, análisis dimensional).
 6. Detección de elementos dependientes afectados diferenciando preserved-independent-basis vs pending-review vs insufficient-justification.
 7. Restauración de rama archivada (restore_branch) + rollback transaccional (rollback_transaction) + gate destructivo (delete_branch).
 8. Actualización visual y eventos en tiempo real en Ophanim (bus de eventos + WebSocket /ws/archive + eventos governor).
 9. Localización de archivos autorizados fuera de Obsidian (búsqueda por nombre/contenido Runge-Kutta, duplicados SHA-256, exclusión de secretos, reconciliación Digital Environment Map).
10. Descubrimiento real de capacidades Windows + ejecución segura de herramienta local sin fabricar apps ausentes.
11. Enumeración real de ventanas Win32 y protección contra cierre forzado de procesos críticos del SO.
12. Guardado y restauración de espacio de trabajo nombrado (save_workspace / restore_workspace).
13. Ejecución de script Python autorizado + flujo científico coordinado registrado en Neural Archive.
14. Monitorización real de RAM, CPU, disco, GPU y procesos top (Resource Governor).
15. Descarga controlada de motores pesados propios (release_unneeded_resources) + 6 perfiles operativos.
16. Disponibilidad del Runtime tras liberar recursos + bloqueo de REALTIME_PRIORITY_CLASS y procesos ajenos.
17. Recuperación ante errores (revisión obsoleta 409, fallo a mitad de transacción con rollback compensatorio automático).
18. Registro de auditoría completo (epistemic_history.jsonl + system_audit.jsonl).
19. Cumplimiento estricto de permisos en 5 niveles, modo solo lectura, pausa, emergencia, bloqueo de prompt injection (UntrustedOriginError) y aislamiento Droid.
20. Estabilidad del entorno Windows + registro de las 41 herramientas archive.* y 20 herramientas Desktop OS + API REST local autenticada.
"""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.neural_archive.api import router as archive_router, serve_archive_ws, set_archive_router_engine
from app.neural_archive.engine import NeuralArchiveEngine
from app.neural_archive.schema import EPISTEMIC_OUTCOMES, RELATION_TYPES
from app.neural_archive.tools import execute_archive_fast_command, parse_archive_fast_command
from app.neural_archive.vault_io import DestructiveConfirmationRequired, StaleNoteRevisionError
from app.system_agent import is_desktop_os_agent_enabled
from app.system_agent.agent import SeraphSystemAgent
from app.system_agent.api import set_system_agent_router_instance
from app.system_agent.permissions import (
    AuthorityLevel,
    PermissionDeniedError,
    PermissionManager,
    UntrustedOriginError,
)
from app.system_agent.resource_governor import OPERATIONAL_PROFILES
from app.tools import tool_registry


def _make_engine(tmp_root: Path) -> NeuralArchiveEngine:
    vault = tmp_root / "vault"
    state = tmp_root / "archive_state"
    vault.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)
    eng = NeuralArchiveEngine(vault_root=vault, state_dir=state, start_watcher=False)
    eng.sync_incremental()
    return eng


def _make_system_agent(tmp_root: Path, eng: NeuralArchiveEngine) -> tuple[SeraphSystemAgent, Path]:
    ws_dir = tmp_root / "authorized_workspace"
    sys_state = tmp_root / "sys_state"
    ws_dir.mkdir(parents=True, exist_ok=True)
    sys_state.mkdir(parents=True, exist_ok=True)
    agent = SeraphSystemAgent(archive_engine=eng, state_dir=sys_state, initial_roots=[ws_dir, eng.vault_root])
    return agent, ws_dir


def _seed_phi_epistemic_fixture(eng: NeuralArchiveEngine) -> dict[str, str]:
    """Crea una cadena epistemológica realista de prueba:
    - Fundamentos generales establecidos: Gravitación Newtoniana, Principio de Equivalencia, Análisis Dimensional.
    - Investigación piloto Campo Φ con hipótesis H1 -> deducción D1 -> ecuación E1 -> resultado R1.
    - Resultado R2 que depende de H1 PERO también tiene soporte independiente (`independently_supported_by` Gravitación Newtoniana).
    """
    f_grav = eng.create_note({
        "id": "concept-newton-grav",
        "title": "Gravitación Newtoniana",
        "type": "concept",
        "domain": "physics",
        "status": "validated",
        "epistemic_status": "established",
        "body": "Fundamento clásico de atracción gravitacional universal.",
    })
    f_eq = eng.create_note({
        "id": "concept-equiv-principle",
        "title": "Principio de Equivalencia",
        "type": "concept",
        "domain": "physics",
        "status": "validated",
        "epistemic_status": "established",
        "body": "Igualdad entre masa inercial y masa gravitacional pasiva en la caída libre.",
    })
    f_dim = eng.create_note({
        "id": "concept-dim-analysis",
        "title": "Análisis Dimensional",
        "type": "concept",
        "domain": "mathematics",
        "status": "validated",
        "epistemic_status": "established",
        "body": "Consistencia dimensional de ecuaciones físicas.",
    })
    proj = eng.create_note({
        "id": "project-phi-test",
        "title": "Investigación del Campo Φ (Piloto)",
        "type": "research-project",
        "domain": "research",
        "secondary_domains": ["physics"],
        "project": "project-phi-test",
        "status": "active-research",
        "epistemic_status": "hypothesis",
        "body": "Formulación exploratoria de acoplamiento gravitacional escalar.",
    })
    h1 = eng.create_note({
        "id": "hyp-phi-coupling",
        "title": "Hipótesis H1: Acoplamiento lineal de Φ a masa pasiva",
        "type": "hypothesis",
        "domain": "research",
        "project": "project-phi-test",
        "status": "exploratory",
        "epistemic_status": "hypothesis",
        "body": "Supone una corrección lineal f(Phi) = 1 + alpha * Phi.",
    })
    d1 = eng.create_note({
        "id": "ded-phi-force",
        "title": "Deducción D1: Aceleración efectiva modificada",
        "type": "deduction",
        "domain": "research",
        "project": "project-phi-test",
        "status": "in-progress",
        "epistemic_status": "deduction",
        "body": "Se deriva directamente de H1 bajo límite cuasiestático.",
    })
    r1 = eng.create_note({
        "id": "res-phi-orbit-shift",
        "title": "Resultado R1: Desviación orbital dependiente de composición",
        "type": "evidence",
        "domain": "research",
        "project": "project-phi-test",
        "status": "in-progress",
        "epistemic_status": "experimental-result",
        "body": "Predicción derivada únicamente de D1.",
    })
    r2 = eng.create_note({
        "id": "res-kepler-limit",
        "title": "Resultado R2: Límite kepleriano para campo homogéneo",
        "type": "evidence",
        "domain": "research",
        "project": "project-phi-test",
        "status": "validated",
        "epistemic_status": "deduction",
        "body": "Válido tanto en el límite de D1 como directamente desde Gravitación Newtoniana.",
    })

    # Relaciones epistemológicas reales
    eng.link_entities(proj["note_id"], f_grav["note_id"], "depends_on", verified=True)
    eng.link_entities(proj["note_id"], f_eq["note_id"], "depends_on", verified=True)
    eng.link_entities(proj["note_id"], f_dim["note_id"], "requires", verified=True)
    eng.link_entities(h1["note_id"], proj["note_id"], "belongs_to", verified=True)
    eng.link_entities(d1["note_id"], proj["note_id"], "belongs_to", verified=True)
    eng.link_entities(r1["note_id"], proj["note_id"], "belongs_to", verified=True)
    eng.link_entities(r2["note_id"], proj["note_id"], "belongs_to", verified=True)

    eng.link_entities(h1["note_id"], f_eq["note_id"], "assumes", verified=True)
    eng.link_entities(d1["note_id"], h1["note_id"], "derives_from", verified=True)
    eng.link_entities(r1["note_id"], d1["note_id"], "depends_on", verified=True)
    eng.link_entities(r2["note_id"], d1["note_id"], "depends_on", verified=True)
    eng.link_entities(r2["note_id"], f_grav["note_id"], "independently_supported_by", verified=True)
    return {
        "grav": f_grav["note_id"],
        "eq": f_eq["note_id"],
        "dim": f_dim["note_id"],
        "project": proj["note_id"],
        "h1": h1["note_id"],
        "d1": d1["note_id"],
        "r1": r1["note_id"],
        "r2": r2["note_id"],
    }


class TestSections27to33Acceptance(unittest.TestCase):
    """Pruebas reales y deterministas de los 20 criterios de aceptación de la Sección 33."""

    # =========================================================================
    # CRITERIOS 1 y 2: Creación de rama + expansión estructural + move/merge/split
    # =========================================================================
    def test_01_02_create_expand_move_merge_split_branches(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _make_engine(Path(td))

            # Criterio 1: Crear dominio / rama científica nueva (Electrodinámica Cuántica)
            dom = eng.authority.create_domain(
                "Electrodinámica Cuántica",
                parent_domain="physics",
                description="Línea de investigación en QED y fotónica cuántica.",
                secondary_domains=["mathematics"],
                status="exploratory-interest",
            )
            self.assertTrue(dom["ok"])
            branch_id = dom["note_id"]
            self.assertIsNotNone(eng.indexer.get_note(branch_id))

            # Criterio 2: Expandir rama con conceptos, hipótesis, ecuaciones y dependencias
            exp = eng.authority.expand_branch(
                branch_id,
                items=[
                    {
                        "id": "qed-concept-lagrangian",
                        "title": "Densidad Lagrangiana de QED",
                        "type": "concept",
                        "status": "in-progress",
                    },
                    {
                        "id": "qed-eq-dirac-maxwell",
                        "title": "Ecuación de Dirac acoplada a A_mu",
                        "type": "equation",
                        "status": "in-progress",
                        "relations": [{"target": "qed-concept-lagrangian", "relation": "derives_from"}],
                    },
                    {
                        "id": "qed-hyp-renorm",
                        "title": "Hipótesis de regularización dimensional en 1-loop",
                        "type": "hypothesis",
                        "status": "exploratory",
                        "relations": [{"target": "qed-eq-dirac-maxwell", "relation": "depends_on"}],
                    },
                ],
            )
            self.assertTrue(exp["ok"])
            self.assertEqual(len(exp["created_ids"]), 3)
            self.assertIsNotNone(eng.indexer.get_note("qed-eq-dirac-maxwell"))

            # Move branch (trasladar rama a fotónica preservando trazabilidad)
            mv = eng.authority.move_branch(branch_id, "02_Physics/Photonics/QED", target_domain="photonics")
            self.assertTrue(mv["ok"])
            moved_root = eng.indexer.get_note(branch_id)
            self.assertEqual(moved_root["domain"], "photonics")

            # Split branch en dos formulaciones independientes
            sp = eng.authority.split_branch(
                branch_id,
                [
                    {"title": "QED Covariante Perturbativa", "description": "Enfoque diagramático de Feynman"},
                    {"title": "QED en Cavidad Óptica", "description": "Acoplamiento luz-materia no perturbativo"},
                ],
            )
            self.assertTrue(sp["ok"])
            self.assertEqual(len(sp["created_branches"]), 2)
            b1_id = sp["created_branches"][0]["project_id"]
            b2_id = sp["created_branches"][1]["project_id"]

            # Merge branches relacionadas
            mg = eng.authority.merge_branches(b1_id, b2_id, archive_source=True)
            self.assertTrue(mg["ok"])
            src_after = eng.indexer.get_note(b1_id)
            self.assertEqual(src_after["status"], "archived")

    # =========================================================================
    # CRITERIOS 3, 4, 5, 6, 7: Epistemic Graph, Pruning Engine, Preservation, Restore & Rollback
    # =========================================================================
    def test_03_04_05_06_07_epistemic_pruning_foundation_preservation_and_restore(self) -> None:
        self.assertIn("independently_supported_by", RELATION_TYPES)
        self.assertIn("assumes", RELATION_TYPES)
        self.assertIn("invalidated_by", RELATION_TYPES)
        self.assertEqual(
            set(EPISTEMIC_OUTCOMES),
            {
                "valid",
                "invalidated",
                "pending-review",
                "insufficient-justification",
                "preserved-independent-basis",
                "reformulated",
            },
        )

        with tempfile.TemporaryDirectory() as td:
            eng = _make_engine(Path(td))
            ids = _seed_phi_epistemic_fixture(eng)

            # Criterio 6: Análisis de dependencias epistemológicas
            dep = eng.authority.analyze_dependencies(ids["h1"])
            self.assertTrue(dep["ok"])
            downstream_ids = {d["note_id"] for d in dep["downstream_dependents"]}
            self.assertIn(ids["d1"], downstream_ids)
            self.assertIn(ids["r1"], downstream_ids)
            self.assertIn(ids["r2"], downstream_ids)

            # Criterio 3 & 6: Invalidar H1 y revisar dependientes SIN declarar falso lo que tiene soporte independiente
            inv = eng.authority.invalidate_claim(
                ids["h1"],
                reason="Contradicción con restricciones de Eöt-Wash sobre universalidad de caída libre.",
            )
            self.assertTrue(inv["ok"])
            review_map = {item["note_id"]: item["outcome"] for item in inv["dependents_review"]["assessments"]}
            self.assertEqual(review_map[ids["r2"]], "preserved-independent-basis")
            self.assertIn(review_map[ids["d1"]], {"pending-review", "insufficient-justification"})
            self.assertIn(review_map[ids["r1"]], {"pending-review", "insufficient-justification"})

            # Verificar que R2 conserva base independiente en YAML/índice
            r2_note = eng.indexer.get_note(ids["r2"])
            self.assertEqual(r2_note["epistemic_outcome"], "preserved-independent-basis")

            # Criterio 3: Frontera consistente y reformulación parcial
            frontier = eng.authority.find_consistent_frontier(ids["project"])
            self.assertTrue(frontier["ok"])
            frontier_ids = {n["note_id"] for n in frontier["frontier"]}
            self.assertIn(ids["r2"], frontier_ids)
            self.assertNotIn(ids["h1"], frontier_ids)

            ref = eng.authority.reformulate_research(
                ids["project"],
                new_title="Investigación del Campo Φ — Formulación v2 Consistente",
                rationale="Reconstrucción a partir de frontera consistente sin acoplamiento lineal descartado.",
            )
            self.assertTrue(ref["ok"])
            self.assertIsNotNone(eng.indexer.get_note(ref["new_project_id"]))

            # Criterio 4 & 5: Poda cognitiva del Campo Φ conservando fundamentos científicos generales
            proposal = eng.authority.propose_pruning(
                ids["project"],
                reason="Descartar formulación original de Φ conservando fundamentos de gravitación.",
                keep_established_foundations=True,
            )
            self.assertTrue(proposal["ok"])
            prune_ids = {n["note_id"] for n in proposal["prune_candidates"]}
            preserved_ids = {n["note_id"] for n in proposal["preserved_foundations"]}

            self.assertIn(ids["project"], prune_ids)
            self.assertIn(ids["h1"], prune_ids)
            # Criterio 5: Gravitación newtoniana, Principio de equivalencia y Análisis dimensional NO se podan
            for foundation_id in (ids["grav"], ids["eq"], ids["dim"]):
                self.assertNotIn(foundation_id, prune_ids)
                self.assertIn(foundation_id, preserved_ids)

            arch = eng.authority.archive_branch(
                ids["project"],
                reason="Poda controlada de hipótesis Φ piloto.",
                keep_established_foundations=True,
            )
            self.assertTrue(arch["ok"])
            self.assertEqual(eng.indexer.get_note(ids["project"])["status"], "archived")
            self.assertEqual(eng.indexer.get_note(ids["h1"])["status"], "archived")
            # Fundamentos siguen activos en el grafo
            for foundation_id in (ids["grav"], ids["eq"], ids["dim"]):
                self.assertNotEqual(eng.indexer.get_note(foundation_id)["status"], "archived")

            # Criterio 7: Restauración completa de la rama archivada
            rest = eng.authority.restore_branch(ids["project"])
            self.assertTrue(rest["ok"])
            self.assertNotEqual(eng.indexer.get_note(ids["project"])["status"], "archived")
            self.assertNotEqual(eng.indexer.get_note(ids["h1"])["status"], "archived")

            # Criterio 7: Rollback explícito de una transacción estructural
            dom2 = eng.authority.create_domain("Rama Temporal Rollback", parent_domain="physics")
            self.assertIsNotNone(eng.indexer.get_note(dom2["note_id"]))
            rb = eng.authority.rollback_transaction(dom2["tx_id"])
            self.assertTrue(rb["ok"])
            self.assertIsNone(eng.indexer.get_note(dom2["note_id"]))

            # Criterio 7: Eliminación destructiva exige confirmación explícita (devuelve preview antes de borrar y bloquea apply sin confirmación)
            del_gate = eng.authority.delete_branch(ids["project"], reason="Prueba gate", confirm_destructive=False)
            self.assertFalse(del_gate["ok"])
            self.assertEqual(del_gate["status"], "confirmation_required")
            with self.assertRaises(DestructiveConfirmationRequired):
                eng.authority.apply_transaction(del_gate["tx_id"], confirm_destructive=False)

    # =========================================================================
    # CRITERIO 8: Eventos Ophanim 3D en tiempo real + WebSocket /ws/archive
    # =========================================================================
    def test_08_realtime_ophanim_and_governor_events(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _make_engine(Path(td))
            agent, _ = _make_system_agent(Path(td), eng)

            app = FastAPI()
            app.include_router(archive_router)
            app.websocket("/ws/archive")(serve_archive_ws)
            set_archive_router_engine(eng)
            set_system_agent_router_instance(agent)
            try:
                client = TestClient(app)
                tok = eng.auth.token
                with client.websocket_connect(f"/ws/archive?token={tok}&client=obsidian") as ws:
                    hello = ws.receive_json()
                    self.assertEqual(hello["type"], "hello")

                    # Disparar expansión de rama + cambio de perfil del Resource Governor
                    eng.authority.create_domain("Fotónica Integrada", parent_domain="photonics")
                    agent.governor.set_profile("performance")

                    seen_types: set[str] = set()
                    for _ in range(12):
                        msg = ws.receive_json()
                        seen_types.add(msg.get("type", ""))
                        if {"branch.expanded", "transaction.applied", "governor.profile_changed"}.issubset(seen_types):
                            break
                    self.assertIn("branch.expanded", seen_types)
                    self.assertIn("transaction.applied", seen_types)
                    self.assertIn("governor.profile_changed", seen_types)
            finally:
                set_archive_router_engine(None)
                set_system_agent_router_instance(None)

    # =========================================================================
    # CRITERIO 9: Archivos autorizados fuera de Obsidian + Digital Environment Map
    # =========================================================================
    def test_09_authorized_files_secret_exclusion_and_env_map_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _make_engine(Path(td))
            agent, ws_dir = _make_system_agent(Path(td), eng)

            # Crear archivos científicos autorizados + un duplicado + un secreto que DEBE ser excluido
            rk_file = ws_dir / "sim_orbita_rk4.py"
            rk_content = "# Integrador numérico Runge-Kutta de orden 4 para N cuerpos\ndef rk4_step(f, y, dt): return y\n"
            rk_file.write_text(rk_content, encoding="utf-8")
            dup_file = ws_dir / "copia_orbita_rk4.py"
            dup_file.write_text(rk_content, encoding="utf-8")
            paper_file = ws_dir / "notas_gravitacion.txt"
            paper_file.write_text("Campo escalar Phi y perturbaciones orbitales.", encoding="utf-8")
            secret_env = ws_dir / ".env"
            secret_env.write_text("GEMINI_API_KEY=super-secret-value\n", encoding="utf-8")

            idx = agent.files.index_authorized_roots()
            self.assertTrue(idx["ok"])
            self.assertGreaterEqual(idx["total_indexed"], 3)
            self.assertGreaterEqual(idx["skipped_secrets"], 1)

            # Búsqueda por contenido "Runge-Kutta"
            hits = agent.files.search_files("", content_pattern="Runge-Kutta")
            self.assertTrue(hits["ok"])
            hit_names = {f["name"] for f in hits["files"]}
            self.assertIn("sim_orbita_rk4.py", hit_names)
            self.assertNotIn(".env", hit_names)

            # Exclusión estricta de secretos al leer directamente
            with self.assertRaises(PermissionDeniedError):
                agent.files.read_authorized_file(secret_env)

            # Acceso fuera de ubicaciones autorizadas bloqueado
            outside = Path(td) / "unauthorized.txt"
            outside.write_text("privado", encoding="utf-8")
            with self.assertRaises(PermissionDeniedError):
                agent.files.read_authorized_file(outside)

            # Detección real de duplicados SHA-256
            dups = agent.files.find_duplicates(root=str(ws_dir))
            self.assertTrue(dups["ok"])
            self.assertGreaterEqual(dups["duplicate_groups_count"], 1)

            # Digital Environment Map: refrescar, mover un archivo y verificar reconciliación por SHA-256
            snap1 = agent.env_map.refresh_map(reindex_files=True)
            self.assertTrue(snap1["ok"])
            moved_dst = ws_dir / "subcarpeta" / "sim_orbita_rk4_movido.py"
            moved_dst.parent.mkdir(parents=True, exist_ok=True)
            # Eliminar duplicado para que el hash sea único y reconciliable inequívocamente
            dup_file.unlink()
            rk_file.replace(moved_dst)
            agent.files.index_authorized_roots()
            rec = agent.env_map.reconcile_tracked_files()
            self.assertTrue(rec["ok"])
            self.assertGreaterEqual(rec["relocated"], 1)

            # Eliminar un archivo rastreado y verificar incidencia honesta de archivo faltante
            paper_file.unlink()
            agent.files.index_authorized_roots()
            rec2 = agent.env_map.reconcile_tracked_files()
            self.assertGreaterEqual(rec2["missing"], 1)

            # Organización en dry_run
            org = agent.files.organize_folder(ws_dir, dry_run=True)
            self.assertTrue(org["ok"])
            self.assertTrue(org["dry_run"])

    # =========================================================================
    # CRITERIOS 10, 11, 12, 13: Capabilities reales, Win32 ventanas, Workspaces y Script coordinado
    # =========================================================================
    def test_10_11_12_13_capabilities_windows_workspaces_and_coordinated_script(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _make_engine(Path(td))
            agent, ws_dir = _make_system_agent(Path(td), eng)

            # Criterio 10: Descubrimiento real (Python siempre existe; una app inexistente NO se fabrica)
            caps = agent.apps.discover_capabilities()
            self.assertTrue(caps["ok"])
            self.assertTrue(caps["tools"]["python"]["available"])
            bad_launch = agent.apps.launch_app("nonexistent_scientific_tool_xyz_999")
            self.assertFalse(bad_launch["ok"])
            self.assertIn("no está instalada", bad_launch["error"].lower())

            # Criterio 11: Enumeración real de ventanas Win32 y protección contra cierre de procesos críticos
            wins = agent.apps.list_windows()
            self.assertTrue(wins["ok"])
            self.assertIsInstance(wins["windows"], list)

            # Probar bloqueo de cierre sobre proceso protegido explorer.exe si existe o simulado
            fake_wins = {"ok": True, "count": 1, "windows": [{"hwnd": 12345, "pid": 4, "process": "explorer.exe", "title": "Program Manager", "rect": {"x": 0, "y": 0, "width": 100, "height": 100}}]}
            with patch.object(agent.apps, "list_windows", return_value=fake_wins):
                with self.assertRaises(PermissionDeniedError):
                    agent.apps.control_window("Program Manager", "request_close")

            # Criterio 12: Guardar y restaurar espacio de trabajo nombrado
            saved = agent.apps.save_workspace("Investigacion_Campo_Phi", archive_project="project-phi", archive_mode="ophanim")
            self.assertTrue(saved["ok"])
            ws_list = agent.apps.list_workspaces()
            self.assertTrue(any(w["name"] == "Investigacion_Campo_Phi" for w in ws_list["workspaces"]))
            restored = agent.apps.restore_workspace("Investigacion_Campo_Phi")
            self.assertTrue(restored["ok"])

            # Criterio 13: Ejecutar script Python autorizado y flujo científico coordinado
            script_path = ws_dir / "eval_integral_phi.py"
            script_path.write_text(
                "import math\nval = sum(math.sin(i * 0.1) ** 2 for i in range(100)) * 0.1\nprint(f'INTEGRAL_VERIFIED={val:.6f}')\n",
                encoding="utf-8",
            )
            # Sin aprobación explícita (nivel 4 > nivel autónomo 3) debe exigir permiso
            with self.assertRaises(PermissionDeniedError):
                agent.apps.run_authorized_python_script(script_path, explicit_approval=False)

            # Con aprobación explícita ejecuta realmente y captura stdout
            run_res = agent.apps.run_authorized_python_script(script_path, explicit_approval=True)
            self.assertTrue(run_res["ok"])
            self.assertEqual(run_res["returncode"], 0)
            self.assertIn("INTEGRAL_VERIFIED=", run_res["stdout"])

            # Flujo coordinado completo: archive + env_map + ejecución + registro documental
            proj = eng.create_note({"id": "project-rk-demo", "title": "Simulación Orbital RK4", "type": "research", "domain": "physics"})
            coord = agent.coordinate_scientific_task(
                "Verificar integral numérica de prueba",
                query="Orbital",
                run_script=str(script_path),
                record_project=proj["note_id"],
                explicit_approval=True,
            )
            self.assertTrue(coord["ok"])
            self.assertEqual(coord["execution"]["returncode"], 0)
            self.assertTrue(any(step.get("step") == "archive_update" and step.get("ok") for step in coord["trace"]))

    # =========================================================================
    # CRITERIOS 14, 15, 16, 20: Resource Governor, 6 perfiles, descarga controlada, estabilidad OS
    # =========================================================================
    def test_14_15_16_resource_governor_telemetry_profiles_and_safe_priority(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _make_engine(Path(td))
            agent, _ = _make_system_agent(Path(td), eng)

            # Criterio 14: Telemetría real de RAM, CPU, disco, GPU y procesos top
            tel = agent.governor.get_telemetry(top_processes=6, include_gpu=True)
            self.assertTrue(tel["ok"])
            self.assertGreater(tel["memory"]["total_mb"], 0)
            self.assertGreaterEqual(tel["cpu"]["cores_logical"], 1)
            self.assertGreater(tel["disk"]["total_gb"], 0)
            self.assertIn("gpu", tel)
            self.assertGreaterEqual(len(tel["top_processes"]), 1)

            # Criterio 15: Cambio entre los 6 perfiles operativos
            self.assertEqual(set(OPERATIONAL_PROFILES.keys()), {"standby", "academic", "research", "engineering", "performance", "cinematic"})
            for prof in ("standby", "academic", "research", "engineering", "performance", "cinematic"):
                p_res = agent.governor.set_profile(prof)
                self.assertTrue(p_res["ok"])
                self.assertEqual(p_res["profile"], prof)

            # Criterio 15 & 16: Liberar recursos pesados propios manteniendo Runtime operativo
            rel = agent.governor.release_unneeded_resources()
            self.assertTrue(rel["ok"])
            self.assertTrue(rel["runtime_available"])
            # Verificar que el motor sigue respondiendo perfectamente tras descargar cachés
            tel_after = agent.governor.get_telemetry(top_processes=3, include_gpu=False)
            self.assertTrue(tel_after["ok"])

            # Criterio 16 & 20: Prohibición estricta de REALTIME_PRIORITY_CLASS y procesos externos
            with self.assertRaises(PermissionDeniedError):
                agent.governor.set_safe_priority("realtime")
            with self.assertRaises(PermissionDeniedError):
                agent.governor.set_safe_priority("normal", pid=4)

            # Prioridad segura requiere Nivel 4 (bloqueada sin permiso, permitida con concesión explícita)
            with self.assertRaises(PermissionDeniedError):
                agent.governor.set_safe_priority("normal")
            agent.permissions.grant_persistent("governor.set_priority")
            sp = agent.governor.set_safe_priority("normal")
            self.assertTrue(sp["ok"])
            self.assertEqual(sp["priority"], "normal")

    # =========================================================================
    # CRITERIOS 17 y 18: Recuperación ante errores (409 + rollback mid-tx) y auditoría completa
    # =========================================================================
    def test_17_18_error_recovery_stale_revision_and_audit_ledgers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _make_engine(Path(td))
            agent, ws_dir = _make_system_agent(Path(td), eng)

            # Revisión obsoleta (409)
            n = eng.create_note({"id": "note-rev-check", "title": "Nota Revisión", "type": "concept", "domain": "physics"})
            with self.assertRaises(StaleNoteRevisionError):
                eng.update_note(n["note_id"], {"body": "cambio"}, expected_revision=999)

            # Fallo real a mitad de transacción multiarchivo (después de escribir paso 1) debe hacer rollback compensatorio automático
            victim = eng.create_note({"id": "tx-victim", "title": "Victima Tx", "type": "concept", "domain": "physics"})
            preview = eng.authority.preview_transaction({
                "kind": "test_failure_recovery",
                "reason": "Transacción con fallo inducido en la segunda operación",
                "operations": [
                    {
                        "op": "create_file",
                        "rel_path": "02_Physics/TemporalTx.md",
                        "note_id": "tx-created-temp",
                        "meta": {"id": "tx-created-temp", "title": "Temporal", "type": "concept", "domain": "physics", "status": "draft"},
                        "body": "# Temporal\n",
                    },
                    {
                        "op": "update_file",
                        "rel_path": victim["rel_path"],
                        "note_id": victim["note_id"],
                        "meta": {"id": victim["note_id"], "title": "Victima Tx Editada", "type": "concept", "domain": "physics", "status": "draft"},
                        "body": "# Editado\n",
                    },
                ],
            })
            self.assertEqual(preview["atomicity_guarantee"], "compensated-multi-file-snapshot-rollback")
            orig_write = eng.vault_io.write_text_atomic
            call_count = {"n": 0}

            def _fail_on_second_write(*a, **kw):
                call_count["n"] += 1
                if call_count["n"] == 2:
                    raise RuntimeError("simulated_mid_transaction_io_error")
                return orig_write(*a, **kw)

            with patch.object(eng.vault_io, "write_text_atomic", side_effect=_fail_on_second_write):
                with self.assertRaises(RuntimeError):
                    eng.authority.apply_transaction(preview["tx_id"])

            # La primera nota creada antes del error DEBE haberse revertido limpiamente y registrado en el historial
            self.assertIsNone(eng.indexer.get_note("tx-created-temp"))
            self.assertFalse((eng.vault_root / "02_Physics/TemporalTx.md").exists())

            # Criterio 18: Historiales de auditoría reales (epistémico + sistema)
            hist = eng.authority.get_epistemic_history(limit=30)
            self.assertTrue(hist["ok"])
            self.assertGreaterEqual(hist["count"], 1)
            self.assertTrue(any("rolled_back_on_error" in str(e.get("action", "")) for e in hist["entries"]))

            agent.files.create_file(ws_dir / "audit_probe.txt", "verificacion auditoria")
            audit_rows = agent.permissions.get_audit_log(limit=30)
            self.assertGreaterEqual(len(audit_rows), 1)
            self.assertTrue(any(r.get("action") == "os.create_file" for r in audit_rows))

    # =========================================================================
    # CRITERIO 19: Seguridad estricta en 5 niveles, Prompt Injection Guard y Aislamiento Droid
    # =========================================================================
    def test_19_permissions_prompt_injection_and_droid_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _make_engine(Path(td))
            agent, ws_dir = _make_system_agent(Path(td), eng)

            # 1. Protección anti prompt-injection (Sección 32): documentos/web/tool_output NUNCA ejecutan acciones del SO
            for bad_origin in ("document", "web", "tool_output", "untrusted"):
                with self.assertRaises(UntrustedOriginError):
                    agent.files.create_file(ws_dir / "injected.txt", "malicioso", origin=bad_origin)
                with self.assertRaises(UntrustedOriginError):
                    agent.apps.launch_app("python", origin=bad_origin)

            # 2. Modo solo lectura bloquea escrituras
            agent.permissions.set_read_only(True)
            with self.assertRaises(PermissionDeniedError):
                agent.files.create_file(ws_dir / "blocked_ro.txt", "no escribir")
            agent.permissions.set_read_only(False)

            # 3. Parada de emergencia bloquea TODA operación mutante / Nivel 2+ del SO
            agent.permissions.trigger_emergency_stop(True)
            with self.assertRaises(PermissionDeniedError):
                agent.files.create_file(ws_dir / "blocked_em.txt", "emergencia")
            with self.assertRaises(PermissionDeniedError):
                agent.apps.launch_app("python")
            agent.permissions.trigger_emergency_stop(False)

            # 4. Revocación explícita + concesión persistente + aprobación one-shot
            agent.permissions.revoke_action("os.create_file")
            with self.assertRaises(PermissionDeniedError):
                agent.files.create_file(ws_dir / "revoked.txt", "bloqueado")
            agent.permissions.grant_persistent("os.create_file")
            ok_create = agent.files.create_file(ws_dir / "allowed.txt", "permitido")
            self.assertTrue(ok_create["ok"])

            # 5. Aislamiento del perfil Droid (nunca expone capa OS Windows)
            with patch.dict(os.environ, {"SERAPH_PROFILE": "droid"}):
                self.assertFalse(is_desktop_os_agent_enabled())
                self.assertIsNone(parse_archive_fast_command("¿Qué procesos están consumiendo más recursos?"))

    # =========================================================================
    # CRITERIO 20: Herramientas registradas + Fast Commands + REST API completa autenticada
    # =========================================================================
    def test_20_tools_fast_commands_and_authenticated_rest_api(self) -> None:
        # Verificar registro de las 41 herramientas archive.* y 20 herramientas Desktop OS
        all_tools = {t["name"]: t for t in tool_registry.list_tools()}
        archive_tools = [n for n in all_tools if n.startswith("archive.")]
        sys_tools = [n for n in all_tools if n.startswith(("os.", "envmap.", "governor.", "permissions."))]
        self.assertEqual(len(archive_tools), 45)
        self.assertEqual(len(sys_tools), 23)

        # Verificar fast-command routing para voz (Secciones 27.4, 28.6 y 30.4)
        with tempfile.TemporaryDirectory() as td:
            eng = _make_engine(Path(td))
            agent, ws_dir = _make_system_agent(Path(td), eng)

            cmd_prof = parse_archive_fast_command("SERAPH, activa el perfil rendimiento")
            self.assertIsNotNone(cmd_prof)
            self.assertEqual(cmd_prof["tool_name"], "governor.set_profile")

            cmd_tel = parse_archive_fast_command("SERAPH, dime qué procesos están consumiendo más recursos")
            self.assertIsNotNone(cmd_tel)
            self.assertEqual(cmd_tel["tool_name"], "governor.get_telemetry")

            cmd_prune = parse_archive_fast_command("Retira la formulación original de Phi, pero conserva todo lo que hemos aprendido sobre gravitación")
            self.assertIsNotNone(cmd_prune)
            self.assertEqual(cmd_prune["tool_name"], "archive.propose_pruning")

            # Verificar ejecución HTTP REST autenticada (401 sin token, 200 con token)
            app = FastAPI()
            app.include_router(archive_router)
            app.websocket("/ws/archive")(serve_archive_ws)
            set_archive_router_engine(eng)
            set_system_agent_router_instance(agent)
            try:
                client = TestClient(app)
                headers = {"X-Seraph-Archive-Token": eng.auth.token}

                # Sin token -> 401
                self.assertEqual(client.get("/api/system/capabilities").status_code, 401)
                self.assertEqual(client.get("/api/governor/telemetry").status_code, 401)

                # Con token -> 200 en endpoints clave de Secciones 27–31
                r_cap = client.get("/api/system/capabilities", headers=headers)
                self.assertEqual(r_cap.status_code, 200)
                self.assertTrue(r_cap.json()["ok"])

                r_tel = client.get("/api/governor/telemetry?include_gpu=false", headers=headers)
                self.assertEqual(r_tel.status_code, 200)
                self.assertGreater(r_tel.json()["memory"]["total_mb"], 0)

                r_prof = client.post("/api/governor/profile", json={"profile": "research"}, headers=headers)
                self.assertEqual(r_prof.status_code, 200)
                self.assertEqual(r_prof.json()["profile"], "research")

                r_dom = client.post("/api/archive/branches", json={"title": "Control Óptimo", "parent_domain": "engineering"}, headers=headers)
                self.assertEqual(r_dom.status_code, 200)
                self.assertTrue(r_dom.json()["ok"])

                r_perm = client.get("/api/permissions", headers=headers)
                self.assertEqual(r_perm.status_code, 200)
                self.assertEqual(r_perm.json()["policy"]["max_autonomous_level"], int(AuthorityLevel.L3_COGNITIVE_ADMIN))
            finally:
                set_archive_router_engine(None)
                set_system_agent_router_instance(None)


if __name__ == "__main__":
    unittest.main()
