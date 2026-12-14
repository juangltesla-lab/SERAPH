"""Suite de aceptación obligatoria (Casos A–G) para la Consolidación de la Arquitectura Ejecutiva Autónoma de SERAPH.

Valida las Secciones 1–12:
- Caso A: Continuidad contextual («¿Qué notas tenemos en teoría de control?», «Okay, ábrelas porfa», «Cualquiera», «Pero abrilo por favor abrilo», «El segundo», «No ese, el anterior», «Enfócalo»).
- Caso B: Documento inexistente («Abre Routh-Hurwitz_Estabilidad.md») — prohibido inventar o crear; bloqueo en `verify_executive_claims` y `detect_hallucinated_tool_or_empty_promise`.
- Caso C: Documento existente («Abre la nota Teoría de control en Obsidian») — enruta a `archive.open_note` (NO `archive.focus_node`) con ACK correlacionado real.
- Caso D: Acción compuesta («Abre Obsidian, busca mis apuntes sobre teoría de control, abre uno y después enfoca su nodo en Ophanim») — verificación paso a paso.
- Caso E: Windows («Abre el Bloc de notas», «Ahora minimízalo», «Vuelve a traerlo», «Ponlo al lado de Obsidian»).
- Caso F: Fallos (plugin desconectado, app inexistente, documento eliminado, ruta ambigua, permisos insuficientes, timeout, confirmación antigua / de otra solicitud).
- Caso G: Interrupción durante una operación conservando objetivo y continuidad con «continúa» (vs cancelación explícita).
"""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.cognitive.channel_guard import detect_hallucinated_tool_or_empty_promise
from app.cognitive.executive_engine import (
    ExecutiveCycleRunner,
    ExecutiveGoalState,
    ExecutiveOperationalState,
    is_executive_or_contextual_request,
    plan_executive_goal,
    verify_executive_claims,
)
from app.cognitive.fast_router import classify_teaching_intent, fast_command_router
from app.neural_archive.engine import NeuralArchiveEngine
from app.system_agent import is_desktop_os_agent_enabled
from app.system_agent.agent import SeraphSystemAgent
from app.system_agent.permissions import PermissionDeniedError, UntrustedOriginError
from app.tools import tool_registry


def _make_vault_with_control_notes(tmp: Path) -> NeuralArchiveEngine:
    vault = tmp / "vault"
    state = tmp / "state"
    vault.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)
    eng = NeuralArchiveEngine(vault_root=vault, state_dir=state, start_watcher=False)
    eng.create_note({
        "id": "note-control-theory",
        "title": "Teoría de control",
        "type": "concept",
        "domain": "engineering",
        "status": "in-progress",
        "body": "# Teoría de control\n\nSistemas realimentados, estabilidad BIBO y criterio de Nyquist.",
    })
    eng.create_note({
        "id": "note-control-pid",
        "title": "Control PID y respuesta en frecuencia",
        "type": "concept",
        "domain": "engineering",
        "status": "in-progress",
        "body": "# Control PID\n\nSintonización de controladores proporcional-integral-derivativo en teoría de control.",
    })
    eng.create_note({
        "id": "note-laplace",
        "title": "Transformada de Laplace en control",
        "type": "concept",
        "domain": "mathematics",
        "status": "validated",
        "body": "# Transformada de Laplace\n\nFunciones de transferencia y polos en el plano s para teoría de control.",
    })
    eng.sync_incremental()
    return eng


def _start_obsidian_responder(
    eng: NeuralArchiveEngine,
    *,
    ack_mode: str = "valid",
    delay_s: float = 0.04,
) -> tuple[threading.Event, threading.Thread, list[dict]]:
    """Simula el plugin de Obsidian conectado sobre el ArchiveEventBus real para probar ACKs correlacionados."""
    stop = threading.Event()
    observed: list[dict] = []
    # Simular 1 cliente Obsidian conectado en el bus
    loop = asyncio.new_event_loop()
    q = eng.events.subscribe(loop, is_obsidian=True)
    last_seq = eng.events.current_seq

    def _worker() -> None:
        nonlocal last_seq
        while not stop.is_set():
            events = eng.events.replay_since(last_seq)
            for ev in events:
                last_seq = max(last_seq, int(ev.get("seq") or 0))
                et = ev.get("type")
                pl = ev.get("payload") or {}
                if et == "note.open_requested":
                    observed.append(ev)
                    time.sleep(delay_s)
                    if ack_mode == "timeout":
                        continue
                    if ack_mode == "stale_wrong_req":
                        eng.events.record_note_open_ack({
                            "ok": True,
                            "request_id": "req-OLD-OTHER-REQUEST",
                            "action_id": "act-WRONG",
                            "vault_id": eng.vault_root.name,
                            "note_id": pl.get("note_id", ""),
                            "rel_path": pl.get("rel_path", ""),
                            "active_file": pl.get("rel_path", ""),
                            "active_leaf": "markdown:leaf-old",
                            "visible": True,
                        }, source="obsidian")
                        continue
                    if ack_mode == "wrong_active_file":
                        eng.events.record_note_open_ack({
                            "ok": True,
                            "request_id": pl.get("request_id", ""),
                            "action_id": pl.get("action_id", ""),
                            "vault_id": eng.vault_root.name,
                            "note_id": pl.get("note_id", ""),
                            "rel_path": pl.get("rel_path", ""),
                            "active_file": "00_Other/OtroDocumento.md",
                            "active_leaf": "markdown:leaf-2",
                            "visible": True,
                        }, source="obsidian")
                        continue
                    eng.events.record_note_open_ack({
                        "ok": True,
                        "request_id": pl.get("request_id", ""),
                        "action_id": pl.get("action_id", ""),
                        "vault_id": eng.vault_root.name,
                        "note_id": pl.get("note_id", ""),
                        "rel_path": pl.get("rel_path", ""),
                        "active_file": pl.get("rel_path", ""),
                        "active_leaf": "markdown:leaf-42",
                        "visible": True,
                    }, source="obsidian")
                elif et == "open_view":
                    observed.append(ev)
                    time.sleep(delay_s)
                    eng.events.update_workspace_context({
                        "mode": str(pl.get("view_id") or "ophanim"),
                        "view_seq": int(ev["seq"]),
                        "scene": {"visible": True, "running": True, "fps": 60},
                    }, source="obsidian")
                elif et == "workspace.focus_requested":
                    observed.append(ev)
                    time.sleep(delay_s)
                    eng.events.update_workspace_context({
                        "mode": str(pl.get("mode") or "ophanim"),
                        "selected_id": pl.get("node_id"),
                        "focus_seq": int(ev["seq"]),
                        "focus_state": "rendered",
                        "scene": {"visible": True, "running": True, "fps": 60},
                    }, source="obsidian")
                elif et == "active_note.requested":
                    observed.append(ev)
                    ctx_now = eng.events.get_workspace_context()
                    eng.events.record_active_note_report({
                        "request_id": pl.get("request_id", ""),
                        "vault_id": eng.vault_root.name,
                        "active_file": ctx_now.get("active_file", ""),
                        "active_leaf": ctx_now.get("active_leaf", "markdown:leaf-42"),
                        "visible": True,
                    }, source="obsidian")
            time.sleep(0.015)
        eng.events.unsubscribe(loop, q, is_obsidian=True)
        loop.close()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return stop, t, observed


class TestExecutiveAutonomousArchitecture(unittest.TestCase):
    """Pruebas obligatorias de la Sección 11 (Casos A–G) + Diagnóstico de Codex."""

    # =========================================================================
    # CASO A — Continuidad contextual y diagnóstico de Codex
    # =========================================================================
    def test_case_a_contextual_continuity_and_codex_repro(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _make_vault_with_control_notes(Path(td))
            stop, thr, observed = _start_obsidian_responder(eng)
            try:
                state = ExecutiveOperationalState()
                runner = ExecutiveCycleRunner(tool_registry, state)
                ctx = {"archive_engine": eng, "executive_state": state}

                # 1. «¿Qué notas tenemos en teoría de control?» -> ACTION (NO SHORT_ANSWER), con herramientas archive
                q1 = "¿Qué notas tenemos en teoría de control?"
                self.assertEqual(classify_teaching_intent(q1, executive_state=state), "ACTION")
                self.assertIn("archive", tool_registry.families_for_query(q1))
                g1 = plan_executive_goal(q1, state, request_id="req-a1")
                self.assertIsNotNone(g1)
                self.assertEqual(g1.actions[0].tool_name, "archive.search")
                r1 = asyncio.run(runner.execute_goal(g1, ctx))
                self.assertTrue(r1["ok"])
                self.assertGreaterEqual(len(state.last_search_results), 2)
                self.assertIsNotNone(state.pending_choice)

                # 2. «Okay, ábrelas porfa» -> ACTION, hereda familia `archive`, abre documentos reales con ACK
                q2 = "Okay, ábrelas porfa"
                fake_sess = type("S", (), {"executive": state})()
                self.assertEqual(classify_teaching_intent(q2, executive_state=state), "ACTION")
                self.assertIn("archive", tool_registry.families_for_query(q2, session=fake_sess))
                g2 = plan_executive_goal(q2, state, request_id="req-a2")
                self.assertIsNotNone(g2)
                self.assertGreaterEqual(len(g2.actions), 2)
                self.assertTrue(all(a.tool_name == "archive.open_note" for a in g2.actions))
                r2 = asyncio.run(runner.execute_goal(g2, ctx))
                self.assertTrue(r2["verified"])
                self.assertEqual(r2["status"], ExecutiveGoalState.VERIFIED.value)
                self.assertIsNotNone(state.active_document)

                # 3. «Cualquiera» con elección pendiente -> abre candidata real verificada
                state.pending_choice = {"kind": "note", "action_hint": "archive.open_note", "candidates": state.last_search_results}
                q3 = "Cualquiera"
                self.assertEqual(classify_teaching_intent(q3, executive_state=state), "ACTION")
                self.assertIn("archive", tool_registry.families_for_query(q3, session=fake_sess))
                g3 = plan_executive_goal(q3, state, request_id="req-a3")
                self.assertIsNotNone(g3)
                self.assertEqual(g3.actions[0].tool_name, "archive.open_note")
                r3 = asyncio.run(runner.execute_goal(g3, ctx))
                self.assertTrue(r3["verified"])

                # 4. «El segundo» y «No ese, el anterior»
                g_sec = plan_executive_goal("El segundo", state, request_id="req-a3b")
                self.assertIsNotNone(g_sec)
                r_sec = asyncio.run(runner.execute_goal(g_sec, ctx))
                self.assertTrue(r_sec["verified"])
                second_id = state.active_document["note_id"]

                g_prev = plan_executive_goal("No ese, el anterior", state, request_id="req-a3c")
                self.assertIsNotNone(g_prev)
                r_prev = asyncio.run(runner.execute_goal(g_prev, ctx))
                self.assertTrue(r_prev["verified"])
                self.assertNotEqual(state.active_document["note_id"], second_id)

                # 5. «Pero abrilo por favor abrilo» -> ejecuta/verifica apertura de la entidad anterior
                q4 = "Pero abrilo por favor abrilo"
                self.assertEqual(classify_teaching_intent(q4, executive_state=state), "ACTION")
                g4 = plan_executive_goal(q4, state, request_id="req-a4")
                self.assertIsNotNone(g4)
                self.assertEqual(g4.actions[0].tool_name, "archive.open_note")
                r4 = asyncio.run(runner.execute_goal(g4, ctx))
                self.assertTrue(r4["verified"])

                # 6. «Enfócalo» -> enfoca nodo en Ophanim
                g5 = plan_executive_goal("Enfócalo", state, request_id="req-a5")
                self.assertIsNotNone(g5)
                self.assertEqual(g5.actions[0].tool_name, "archive.focus_node")
                r5 = asyncio.run(runner.execute_goal(g5, ctx))
                self.assertTrue(r5["verified"])
            finally:
                stop.set()
                thr.join(timeout=2.0)

    # =========================================================================
    # CASO B — Documento inexistente + Integridad de respuestas (anti-alucinación)
    # =========================================================================
    def test_case_b_nonexistent_document_and_integrity_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _make_vault_with_control_notes(Path(td))
            state = ExecutiveOperationalState()
            runner = ExecutiveCycleRunner(tool_registry, state)
            ctx = {"archive_engine": eng, "executive_state": state}

            # «Abre Routh-Hurwitz_Estabilidad.md» -> NO existe, NO se crea, ofrece notas relacionadas reales
            goal = plan_executive_goal("Abre Routh-Hurwitz_Estabilidad.md", state, request_id="req-b1")
            self.assertIsNotNone(goal)
            self.assertEqual(goal.actions[0].tool_name, "archive.open_note")
            res = asyncio.run(runner.execute_goal(goal, ctx))
            self.assertFalse(res["ok"])
            self.assertEqual(res["status"], ExecutiveGoalState.FAILED.value)
            # Prohibido crearlo automáticamente
            self.assertEqual(list(eng.vault_root.rglob("*Routh*")), [])
            self.assertIn("no existe", res["reply"].lower())

            # Detector channel_guard debe rechazar AMBAS respuestas reportadas por Codex con 0 herramientas
            d1 = detect_hallucinated_tool_or_empty_promise("Voy a abrir la nota en Obsidian.", executed_tools_count=0)
            d2 = detect_hallucinated_tool_or_empty_promise("He abierto el archivo en tu editor principal.", executed_tools_count=0)
            self.assertTrue(d1["needs_autonomous_recovery"])
            self.assertTrue(d2["needs_autonomous_recovery"])

            # Verificador estructural bloquea invención documental y cruce de herramienta incorrecta
            v_inv = verify_executive_claims(
                "He abierto Routh-Hurwitz_Estabilidad.md en Obsidian para que revises estabilidad.",
                [],
                state,
                user_text="¿Qué notas tenemos en teoría de control?",
            )
            self.assertFalse(v_inv["ok"])
            kinds = {v["kind"] for v in v_inv["violations"]}
            self.assertIn("unverified_document_invention", kinds)
            self.assertIn("unverified_executive_claim", kinds)

            # Éxito de archive.search NO valida afirmar haber abierto el documento
            v_wrong_tool = verify_executive_claims(
                "He abierto la nota Teoría de control en Obsidian.",
                [{"tool": "archive.search", "ok": True, "summary": "Encontré 3 notas.", "data": {"results": []}}],
                state,
            )
            self.assertFalse(v_wrong_tool["ok"])

    # =========================================================================
    # CASO C — Documento existente en Obsidian (separado de focus_node)
    # =========================================================================
    def test_case_c_existing_document_opens_markdown_not_focus_node(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _make_vault_with_control_notes(Path(td))
            stop, thr, observed = _start_obsidian_responder(eng)
            try:
                # Confirmar también que fast_command_router ya NO enruta «Abre la nota ...» a archive.focus_node
                routed = fast_command_router.route("Abre la nota Teoría de control en Obsidian")
                self.assertIsNotNone(routed)
                self.assertEqual(routed["tool_name"], "archive.open_note")

                state = ExecutiveOperationalState()
                runner = ExecutiveCycleRunner(tool_registry, state)
                ctx = {"archive_engine": eng, "executive_state": state}

                goal = plan_executive_goal("Abre la nota Teoría de control en Obsidian", state, request_id="req-c1")
                res = asyncio.run(runner.execute_goal(goal, ctx))
                self.assertTrue(res["verified"])
                ev = res["evidences"][0]
                self.assertEqual(ev["tool_name"], "archive.open_note")
                self.assertEqual(ev["stage"], "visible")
                self.assertTrue(ev["active_file"].endswith(".md"))
                self.assertEqual(ev["active_leaf"], "markdown:leaf-42")
                self.assertEqual(state.active_document["note_id"], "note-control-theory")

                # Verificar archive.get_active_note devuelve el archivo activo real
                act_note = eng.get_active_note(refresh_timeout_s=0.5)
                self.assertTrue(act_note["live_confirmed"])
                self.assertEqual(act_note["active_file"], ev["active_file"])
            finally:
                stop.set()
                thr.join(timeout=2.0)

    # =========================================================================
    # CASO D — Acción compuesta multi-paso verificada paso a paso
    # =========================================================================
    def test_case_d_compound_obsidian_search_open_and_focus(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _make_vault_with_control_notes(Path(td))
            stop, thr, observed = _start_obsidian_responder(eng)
            try:
                state = ExecutiveOperationalState()
                runner = ExecutiveCycleRunner(tool_registry, state)
                ctx = {"archive_engine": eng, "executive_state": state}

                prompt = "Abre Obsidian, busca mis apuntes sobre teoría de control, abre uno y después enfoca su nodo en Ophanim"
                goal = plan_executive_goal(prompt, state, request_id="req-d1")
                self.assertIsNotNone(goal)
                self.assertEqual(
                    [a.tool_name for a in goal.actions],
                    ["archive.open_view", "archive.search", "archive.open_note", "archive.focus_node"],
                )
                res = asyncio.run(runner.execute_goal(goal, ctx))
                self.assertTrue(res["verified"])
                self.assertEqual(res["status"], ExecutiveGoalState.VERIFIED.value)
                self.assertEqual(len(res["evidences"]), 4)
                for ev in res["evidences"]:
                    self.assertTrue(ev["verified"], f"Step failed verification: {ev}")
                self.assertIsNotNone(state.active_document)
                self.assertEqual(state.ophanim_state["selected_id"], state.active_document["note_id"])
            finally:
                stop.set()
                thr.join(timeout=2.0)

    # =========================================================================
    # CASO E — Windows: abrir Bloc de notas, minimizar, traer de vuelta, lado a lado
    # =========================================================================
    def test_case_e_windows_notepad_lifecycle_and_side_by_side(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _make_vault_with_control_notes(Path(td))
            agent = SeraphSystemAgent(archive_engine=eng, state_dir=Path(td) / "sys", initial_roots=[Path(td)])
            state = ExecutiveOperationalState()
            runner = ExecutiveCycleRunner(tool_registry, state)
            ctx = {"archive_engine": eng, "system_agent": agent, "executive_state": state}

            # Mockear solo los primitives de SO para probar la secuencia ejecutiva completa sin abrir ventanas invasivas en CI
            # (la prueba real en vivo con Notepad real se ejecuta por separado sobre Windows)
            with patch.object(agent.apps, "launch_app", return_value={
                "ok": True, "verified": True, "window_verified": True, "visible": True, "stage": "visible",
                "app": "notepad", "pid": 9999, "hwnd": 77701, "process": "Notepad.exe",
                "window_title": "Sin título: Bloc de notas", "bounds": {"x": 100, "y": 100, "width": 700, "height": 500},
                "window_state": "normal",
            }) as m_launch, patch.object(agent.apps, "control_window", side_effect=[
                {"ok": True, "verified": True, "hwnd": 77701, "title": "Sin título: Bloc de notas", "process": "Notepad.exe", "action": "minimize", "window_state": "minimized", "is_foreground": False, "actual_bounds": {"x": -32000, "y": -32000, "width": 160, "height": 28}},
                {"ok": True, "verified": True, "hwnd": 77701, "title": "Sin título: Bloc de notas", "process": "Notepad.exe", "action": "focus", "window_state": "normal", "is_foreground": True, "actual_bounds": {"x": 100, "y": 100, "width": 700, "height": 500}},
            ]) as m_ctrl, patch.object(agent.apps, "arrange_side_by_side", return_value={
                "ok": True, "verified": True, "window_verified": True, "hwnd": 77701, "title": "Sin título: Bloc de notas",
                "process": "Notepad.exe", "window_state": "side_by_side",
                "left": {"ok": True, "verified": True, "hwnd": 77701, "title": "Sin título: Bloc de notas"},
                "right": {"ok": True, "verified": True, "hwnd": 88802, "title": "SERAPH Neural Archive - Obsidian"},
            }) as m_sbs:
                # 1. «Abre el Bloc de notas»
                g1 = plan_executive_goal("Abre el Bloc de notas", state, request_id="req-e1")
                self.assertIsNotNone(g1)
                self.assertEqual(g1.actions[0].tool_name, "os.launch_app")
                self.assertEqual(g1.actions[0].args["app_name"], "notepad")
                r1 = asyncio.run(runner.execute_goal(g1, ctx))
                self.assertTrue(r1["verified"])
                self.assertEqual(state.active_window["hwnd"], 77701)

                # 2. «Ahora minimízalo»
                g2 = plan_executive_goal("Ahora minimízalo", state, request_id="req-e2")
                self.assertIsNotNone(g2)
                self.assertEqual(g2.actions[0].tool_name, "os.control_window")
                self.assertEqual(g2.actions[0].args["action"], "minimize")
                r2 = asyncio.run(runner.execute_goal(g2, ctx))
                self.assertTrue(r2["verified"])
                self.assertEqual(state.active_window["state"], "minimized")

                # 3. «Vuelve a traerlo»
                g3 = plan_executive_goal("Vuelve a traerlo", state, request_id="req-e3")
                self.assertIsNotNone(g3)
                self.assertEqual(g3.actions[0].args["action"], "focus")
                r3 = asyncio.run(runner.execute_goal(g3, ctx))
                self.assertTrue(r3["verified"])
                self.assertEqual(state.active_window["state"], "normal")

                # 4. «Ponlo al lado de Obsidian»
                g4 = plan_executive_goal("Ponlo al lado de Obsidian", state, request_id="req-e4")
                self.assertIsNotNone(g4)
                self.assertEqual(g4.actions[0].tool_name, "os.arrange_side_by_side")
                self.assertEqual(g4.actions[0].args["right_target"], "obsidian")
                r4 = asyncio.run(runner.execute_goal(g4, ctx))
                self.assertTrue(r4["verified"])

                m_launch.assert_called_once()
                self.assertEqual(m_ctrl.call_count, 2)
                m_sbs.assert_called_once()

    # =========================================================================
    # CASO F — Todos los 7 modos de fallo
    # =========================================================================
    def test_case_f_all_failure_modes_handled_honestly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _make_vault_with_control_notes(Path(td))
            agent = SeraphSystemAgent(archive_engine=eng, state_dir=Path(td) / "sys", initial_roots=[Path(td)])

            # F1. Plugin desconectado -> QUEUED, confirmed=False, visible=False (JAMÁS VERIFIED)
            res_disc = eng.open_note("Teoría de control", request_id="req-f1", action_id="act-f1")
            self.assertFalse(res_disc["ok"])
            self.assertFalse(res_disc["confirmed"])
            self.assertFalse(res_disc["visible"])
            self.assertTrue(res_disc["queued_for_reconnect"])
            self.assertEqual(res_disc["status"], "QUEUED")

            # F2. Aplicación cerrada / no instalada -> error honesto
            res_app = agent.apps.launch_app("nonexistent_app_f2")
            self.assertFalse(res_app["ok"])
            self.assertFalse(res_app["window_verified"])

            # F3. Documento eliminado físicamente tras estar indexado
            n_del = eng.indexer.get_note("note-laplace")
            (eng.vault_root / n_del["rel_path"]).unlink()
            res_del = eng.open_note(note_id="note-laplace", request_id="req-f3", action_id="act-f3")
            self.assertFalse(res_del["ok"])
            self.assertEqual(res_del["status"], "not_found")

            # F4. Ruta / título ambiguo (dos notas con mismo título en carpetas distintas)
            eng.create_note({"id": "dup-a", "title": "Estabilidad Lineal", "type": "concept", "domain": "engineering", "body": "A"})
            eng.create_note({"id": "dup-b", "title": "Estabilidad Lineal", "type": "concept", "domain": "physics", "body": "B"})
            res_amb = eng.open_note("Estabilidad Lineal", request_id="req-f4", action_id="act-f4")
            self.assertFalse(res_amb["ok"])
            self.assertEqual(res_amb["status"], "ambiguous")
            self.assertEqual(len(res_amb["options"]), 2)

            # F5. Permisos insuficientes (solo lectura + prompt injection desde documento/web)
            agent.permissions.set_read_only(True)
            with self.assertRaises(PermissionDeniedError):
                agent.apps.launch_app("notepad")
            agent.permissions.set_read_only(False)
            with self.assertRaises(UntrustedOriginError):
                agent.apps.open_document(Path(td) / "vault", origin="web")

            # F6. Tiempo de espera agotado (plugin conectado pero no responde)
            stop_to, thr_to, _ = _start_obsidian_responder(eng, ack_mode="timeout")
            try:
                res_to = eng.open_note("Teoría de control", request_id="req-f6", action_id="act-f6", wait_ack_s=0.18)
                self.assertFalse(res_to["ok"])
                self.assertFalse(res_to["confirmed"])
                self.assertEqual(res_to["status"], "TIMEOUT")
            finally:
                stop_to.set()
                thr_to.join(timeout=2.0)

            # F7a. Confirmación antigua / perteneciente a otra solicitud (request_id distinto) -> RECHAZADA
            stop_st, thr_st, _ = _start_obsidian_responder(eng, ack_mode="stale_wrong_req")
            try:
                res_st = eng.open_note("Teoría de control", request_id="req-f7a", action_id="act-f7a", wait_ack_s=0.22)
                self.assertFalse(res_st["ok"])
                self.assertFalse(res_st["confirmed"])
                self.assertEqual(res_st["status"], "TIMEOUT")
            finally:
                stop_st.set()
                thr_st.join(timeout=2.0)

            # F7b. Confirmación con active_file diferente al solicitado -> RECHAZADA
            stop_wf, thr_wf, _ = _start_obsidian_responder(eng, ack_mode="wrong_active_file")
            try:
                res_wf = eng.open_note("Teoría de control", request_id="req-f7b", action_id="act-f7b", wait_ack_s=0.22)
                self.assertFalse(res_wf["ok"])
                self.assertFalse(res_wf["confirmed"])
            finally:
                stop_wf.set()
                thr_wf.join(timeout=2.0)

    # =========================================================================
    # CASO G — Interrupción, continuidad del objetivo y aislamiento Droid
    # =========================================================================
    def test_case_g_interruption_continuity_and_droid_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _make_vault_with_control_notes(Path(td))
            stop, thr, _ = _start_obsidian_responder(eng)
            try:
                state = ExecutiveOperationalState()
                runner = ExecutiveCycleRunner(tool_registry, state)
                ctx = {"archive_engine": eng, "executive_state": state}

                # Iniciar objetivo multi-paso y simular interrupción de voz tras el primer paso
                prompt = "Abre Obsidian, busca mis apuntes sobre teoría de control, abre uno y después enfoca su nodo en Ophanim"
                goal = plan_executive_goal(prompt, state, request_id="req-g1")
                calls = {"n": 0}

                def _interrupt_after_two() -> bool:
                    calls["n"] += 1
                    return calls["n"] >= 3  # deja completar open_view y search, interrumpe antes de open_note

                r_int = asyncio.run(runner.execute_goal(goal, ctx, is_cancelled=_interrupt_after_two))
                self.assertEqual(r_int["status"], ExecutiveGoalState.INTERRUPTED.value)
                self.assertIsNotNone(state.active_goal)
                self.assertGreaterEqual(len(state.last_search_results), 2)
                self.assertGreaterEqual(len(state.active_goal.pending_actions()), 1)

                # Detener audio vía mark_interrupted tampoco destruye el objetivo ni los resultados ya obtenidos
                state.mark_interrupted("stop_speech")
                self.assertIsNotNone(state.active_goal)
                self.assertGreaterEqual(len(state.last_search_results), 2)

                # Decir «continúa» retoma exactamente las acciones pendientes conservando resultados previos
                g_cont = plan_executive_goal("Continúa", state, request_id="req-g2")
                self.assertIsNotNone(g_cont)
                self.assertIn("archive.open_note", [a.tool_name for a in g_cont.actions])
                r_cont = asyncio.run(runner.execute_goal(g_cont, ctx))
                self.assertTrue(r_cont["verified"])
                self.assertIsNotNone(state.active_document)

                # Cancelación explícita SÍ pasa a CANCELLED
                cancelled = state.cancel_active_goal("usuario pidió cancelar")
                self.assertIsNotNone(cancelled)
                self.assertEqual(cancelled.status, ExecutiveGoalState.CANCELLED)

                # Aislamiento Droid preservado
                with patch.dict(os.environ, {"SERAPH_PROFILE": "droid"}):
                    self.assertFalse(is_desktop_os_agent_enabled())
            finally:
                stop.set()
                thr.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
