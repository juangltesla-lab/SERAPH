"""Regresión Commit 3 — Voz, herramientas, silencio y arbitraje de interrupciones.

Verifica por las entradas reales (`Session`, `ConferenceModeController`, `InterruptionManager`,
`CognitiveTaskManager`, `FastCommandRouter`, `tool_registry` y barge-in en `app.js`):
1. La misma decisión contextual se aplica a transcripción parcial (`partial`), final (`final`)
   y dictado (`dictation` / `finish_dictation`).
2. Secuencia real: «guarda silencio» -> conversación ajena ignorada en parcial, final y dictado
   -> «SERAPH, vuelve a hablar» restaura habla normal y confirma estado.
3. Barge-in automático conservado para cortar TTS; separación estricta entre:
   - detener audio (`stop_speech`),
   - continuar frase (`continue_speech`),
   - sustituir turno (`supersede_turn`),
   - cancelar tarea (`cancel_task`).
4. Toda orden dirigida de navegación, edición o configuración tiene acceso real a su herramienta
   en `tool_registry.declarations_for_query` y confirma el estado resultante vía `ui_ack`.
5. Toda tarea científica iniciada entrega resultado verificado o causa explícita de cancelación.
"""
from __future__ import annotations

import asyncio
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from app.cognitive.audio_filters import CumulativeTranscriptBuffer
from app.cognitive.conference_mode import ConferenceModeController
from app.cognitive.fast_router import fast_command_router
from app.cognitive.scientific_scene import ScientificSceneSessionStore
from app.cognitive.task_manager import CognitiveTaskManager, decompose_complex_request
from app.session import Session
from app.tools import tool_registry

ROOT = Path(__file__).resolve().parent.parent


def _make_test_session(*, ack_ok: bool = True, ack_detail: str = "ok") -> Session:
    s = Session.__new__(Session)
    s.turn = "voice-test-1"
    s.started = 0.0
    s.seq = 0
    s.active_language = "es"
    s.teaching_mode = False
    s.dictation_mode = False
    s.privacy_local_only = False
    s._audio_output_muted = False
    s._client_speaking = False
    s._speech_generation = 0
    s._audio_output_state = "IDLE"
    s._audio_input_state = "LISTENING"
    s._early_ack_task = None
    s._speech_lock = asyncio.Lock()
    s._user_mic_speaking = False
    s._pending_chronos_announcement = None
    from collections import deque
    s._voice_batches = deque()
    s._voice_worker = None
    s._pending_question = ""
    s._voice_source = "voice"
    s._audio_emitted_in_turn = False
    s._bg_chunk_tasks = []
    s._active_utterance_id = ""
    s.microphone = None
    s.job = None
    s.socket = None
    s.app_state = None
    s.math_studio_scene = None
    s.active_simulation = None
    s.active_scientific_topic = ""
    s._sci3d_store = ScientificSceneSessionStore()
    s.conference = ConferenceModeController()
    s.transcript_buffer = CumulativeTranscriptBuffer()
    s.sent_events: list[tuple[str, dict]] = []
    s.ui_acks: list[dict] = []

    async def fake_send(kind: str, **payload):
        s.sent_events.append((kind, payload))

    async def fake_send_ui_ack(payload: dict, *, timeout_s: float = 1.8):
        s.ui_acks.append(payload)
        return ack_ok, 4.0, ack_detail

    s.send = fake_send
    s.send_ui_with_ack = fake_send_ui_ack
    s.emit_state = AsyncMock()
    s.emit_system_notice = AsyncMock()
    s.emit_subsystem_states = AsyncMock()
    s.cancel_job = AsyncMock()
    s.reset = AsyncMock()
    s._speak_serialized = AsyncMock()
    s._schedule_pending_chronos_announcement = lambda: None
    s._wait_scene_visible = AsyncMock(return_value=(True, 2.0, {"stage": "SCENE_VISIBLE"}))
    s._run_synced_narration = AsyncMock()
    s.chronos = SimpleNamespace(status=lambda: {"active": False})
    s.hybrid = SimpleNamespace(route_turn=lambda *a, **k: None)
    s._sync_hybrid_app_state = lambda: None
    s.providers = SimpleNamespace(transcribe=AsyncMock(return_value=""))
    s.task_manager = CognitiveTaskManager(on_update=s._on_cognitive_task_update)
    return s


class TestVoiceToolsSilence(unittest.TestCase):
    def test_01_silence_third_party_talk_and_wake_across_partial_final_and_dictation(self) -> None:
        async def _run():
            sess = _make_test_session(ack_ok=True, ack_detail="silent_listening:true")
            sess._client_speaking = True
            gen_before = sess._speech_generation

            # 1) «guarda silencio» -> entra en SILENT_LISTENING, corta voz y confirma en UI
            cmd_sil = fast_command_router.route("guarda silencio")
            self.assertIsNotNone(cmd_sil)
            self.assertEqual(cmd_sil["action"], "silent_listening_mode")
            self.assertTrue(cmd_sil["enabled"])
            self.assertTrue(cmd_sil["requires_ack"])
            await sess.execute_fast_command(cmd_sil, "guarda silencio", speak=False, marks={})
            self.assertTrue(sess.conference.silent_listening)
            self.assertGreater(sess._speech_generation, gen_before)
            self.assertTrue(any(u.get("setting") == "silent_listening" and u.get("value") is True for u in sess.ui_acks))

            # 2) Conversación ajena evaluada en parcial, final y dictado -> IGNORADA de forma idéntica
            third_party = "oye Carlos pásame el cargador que ya vamos a empezar"
            dec_partial = sess.evaluate_contextual_utterance(third_party, phase="partial", input_source="voice", speak=True)
            self.assertEqual(dec_partial["action"], "ignore")
            self.assertEqual(sess.conference.ignored_count, 0)  # dry_run en parcial no muta contadores

            dec_final = sess.evaluate_contextual_utterance(third_party, phase="final", input_source="voice", speak=True)
            self.assertEqual(dec_final["action"], "ignore")
            self.assertEqual(sess.conference.ignored_count, 1)

            # También a través de la entrada real `finish_dictation`!
            sess.transcript_buffer.start_utterance("utt-dict-1")
            sess.transcript_buffer.append_segment("Carlos dime si ya llegó el café por favor", status="finalized")
            sess.respond = AsyncMock()
            await sess.control({"type": "finish_dictation"})
            await sess._voice_worker
            sess.respond.assert_not_called()
            self.assertEqual(sess.conference.ignored_count, 2)

            # 3) «SERAPH, vuelve a hablar» -> desactiva SILENT_LISTENING y confirma
            sess.ui_acks.clear()
            dec_wake = sess.evaluate_contextual_utterance("SERAPH, vuelve a hablar", phase="final", input_source="voice", speak=True)
            self.assertEqual(dec_wake["action"], "process")
            cmd_wake = fast_command_router.route("SERAPH, vuelve a hablar")
            self.assertIsNotNone(cmd_wake)
            self.assertEqual(cmd_wake["action"], "silent_listening_mode")
            self.assertFalse(cmd_wake["enabled"])
            await sess.execute_fast_command(cmd_wake, "SERAPH, vuelve a hablar", speak=False, marks={})
            self.assertFalse(sess.conference.silent_listening)
            self.assertTrue(any(u.get("setting") == "silent_listening" and u.get("value") is False for u in sess.ui_acks))

        asyncio.run(_run())

    def test_02_barge_in_and_four_way_action_separation(self) -> None:
        # El navegador mantiene el audio para que Silero pueda detectar incluso una interrupción suave.
        app_js = (ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
        mic = app_js.split("inputNode.port.onmessage =", 1)[1].split("stream.getAudioTracks()", 1)[0]
        self.assertNotIn("bargeInRunFrames", mic)
        self.assertIn("socket.send(data)", mic)
        self.assertNotIn('type: "mic_flush"', app_js)

        # 2) Verificar separación estricta de las 4 acciones en parcial, final y dictado
        sess = _make_test_session()
        task = sess.task_manager.register_task(decompose_complex_request("Formula el Hamiltoniano y simula 3 cuerpos"))
        task.state = "RUNNING"
        sess._client_speaking = True

        for ph in ("partial", "final", "dictation"):
            d_stop = sess.evaluate_contextual_utterance("deja de hablar, pero sigue calculando", phase=ph)
            self.assertEqual(d_stop["action"], "stop_speech", ph)
            self.assertTrue(d_stop["stop_speech"])
            self.assertFalse(d_stop["cancel_task"])
            self.assertFalse(d_stop["supersede_turn"])

            d_cont = sess.evaluate_contextual_utterance("continúa explicando", phase=ph)
            self.assertEqual(d_cont["action"], "continue_speech", ph)
            self.assertTrue(d_cont["continue_speech"])
            self.assertFalse(d_cont["stop_speech"])
            self.assertFalse(d_cont["cancel_task"])

            d_sup = sess.evaluate_contextual_utterance("¿qué unidades usa el sistema internacional?", phase=ph)
            self.assertEqual(d_sup["action"], "supersede_turn", ph)
            self.assertTrue(d_sup["supersede_turn"])
            self.assertTrue(d_sup["stop_speech"])
            self.assertFalse(d_sup["cancel_task"])

            d_cancel = sess.evaluate_contextual_utterance("cancela el cálculo", phase=ph)
            self.assertEqual(d_cancel["action"], "cancel_task", ph)
            self.assertTrue(d_cancel["cancel_task"])
            self.assertTrue(d_cancel["stop_speech"])
            self.assertTrue(bool(d_cancel.get("cancellation_reason")))

    def test_03_directed_navigation_edit_settings_tool_access_and_ack(self) -> None:
        sess = _make_test_session(ack_ok=True, ack_detail="module:sim")
        # Navegación dirigida -> acceso a herramientas de laboratorio/settings
        nav_tools = {d["name"] for d in (tool_registry.declarations_for_query("abre simulación", session=sess) or [])}
        self.assertIn("sci3d__open_laboratory", nav_tools)
        self.assertIn("settings__open_module", nav_tools)

        # Edición dirigida -> acceso a herramientas incrementales de escena
        edit_tools = {d["name"] for d in (tool_registry.declarations_for_query("añade una partícula y cambia a modo malla", session=sess) or [])}
        self.assertIn("scene__add_particle", edit_tools)
        self.assertIn("scene__change_representation", edit_tools)
        self.assertIn("scene__undo", edit_tools)

        # Configuración dirigida -> acceso a herramientas de configuración
        cfg_tools = {d["name"] for d in (tool_registry.declarations_for_query("guarda silencio y baja el volumen", session=sess) or [])}
        self.assertIn("settings__set_silent_listening", cfg_tools)
        self.assertIn("settings__set_volume", cfg_tools)

        # Confirmación real del estado resultante vía ui_ack (y rechazo honesto si falla ACK)
        async def _run_ack():
            cmd_vol = fast_command_router.route("sube el volumen")
            self.assertIsNotNone(cmd_vol)
            await sess.execute_fast_command(cmd_vol, "sube el volumen", speak=False, marks={})
            self.assertTrue(len(sess.ui_acks) >= 1)

            sess_fail = _make_test_session(ack_ok=False, ack_detail="timeout_ui_ack")
            await sess_fail.execute_fast_command(cmd_vol, "sube el volumen", speak=False, marks={})
            subs = [p.get("text", "") for k, p in sess_fail.sent_events if k == "subtitle"]
            self.assertTrue(any("no pude confirmar" in s.lower() for s in subs), subs)

        asyncio.run(_run_ack())

    def test_04_intervention_while_computing_delivers_result_or_explicit_cancellation_cause(self) -> None:
        async def _run():
            # Caso A: intervención de audio/conversación mientras calcula -> la tarea ENTREGA resultado completo
            sess_a = _make_test_session()
            sess_a._client_speaking = True
            task_a = sess_a.task_manager.register_task(decompose_complex_request("Formula el Hamiltoniano y simula 3 cuerpos"))
            delivered_a: list[dict] = []
            step_gate = asyncio.Event()

            async def exec_a(t, node):
                if node.order == 1:
                    step_gate.set()
                await asyncio.sleep(0.03)
                return {"ok": True, "summary": f"Verificado {node.subtask_id}"}

            async def done_a(t):
                delivered_a.append(t.to_public_dict())

            handle_a = await sess_a.task_manager.run_task_dag(task_a, exec_a, on_done=done_a)
            await asyncio.wait_for(step_gate.wait(), timeout=2.0)

            # Intervención 1: cortar solo voz -> audio se detiene, tarea NO se cancela
            ctx_stop = sess_a.evaluate_contextual_utterance("deja de hablar, pero sigue calculando", phase="final")
            handled = await sess_a._apply_contextual_action(ctx_stop)
            self.assertTrue(handled)
            self.assertFalse(sess_a._client_speaking)
            self.assertTrue(sess_a.task_manager.has_active_task())

            # Intervención 2: nueva pregunta breve (supersede_turn) -> NO cancela tarea
            ctx_q = sess_a.evaluate_contextual_utterance("¿qué hora es?", phase="final")
            self.assertEqual(ctx_q["action"], "supersede_turn")
            self.assertFalse(ctx_q["cancel_task"])
            await sess_a._apply_contextual_action(ctx_q)

            await asyncio.wait_for(handle_a, timeout=5.0)
            self.assertEqual(task_a.state, "COMPLETED")
            self.assertEqual(len(delivered_a), 1)
            self.assertEqual(delivered_a[0]["state"], "COMPLETED")
            self.assertEqual(delivered_a[0]["cancellation_reason"], "")

            # Caso B: orden explícita de cancelación mientras calcula -> causa explícita registrada y emitida
            sess_b = _make_test_session()
            task_b = sess_b.task_manager.register_task(decompose_complex_request("Deriva el Hamiltoniano del campo escalar"))
            started_b = asyncio.Event()

            async def exec_b(t, node):
                started_b.set()
                await asyncio.sleep(3.0)
                return {"ok": True, "summary": "nunca"}

            handle_b = await sess_b.task_manager.run_task_dag(task_b, exec_b)
            await asyncio.wait_for(started_b.wait(), timeout=2.0)

            ctx_cancel = sess_b.evaluate_contextual_utterance("cancela el cálculo", phase="final")
            self.assertEqual(ctx_cancel["action"], "cancel_task")
            await sess_b._apply_contextual_action(ctx_cancel)
            try:
                await asyncio.wait_for(handle_b, timeout=2.0)
            except asyncio.CancelledError:
                pass

            self.assertEqual(task_b.state, "CANCELLED")
            self.assertIn("cancela el cálculo", task_b.cancellation_reason.lower())
            pub_b = task_b.to_public_dict()
            self.assertEqual(pub_b["cancellation_reason"], task_b.cancellation_reason)
            cancelled_ev = [p for k, p in sess_b.sent_events if k == "task_cancelled"]
            self.assertEqual(len(cancelled_ev), 1)
            self.assertIn("cancela el cálculo", cancelled_ev[0]["reason"].lower())

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
