"""Pruebas de aceptación obligatorias A–L — Hotfix crítico de arquitectura cognitiva, voz y ejecución persistente.

Cubre:
- PRUEBA A: Conversación sencilla («Hey, ¿qué más?, ¿cómo estás?»), baja latencia, sin estructurador pedagógico.
- PRUEBA B: Solicitud extensa (60–90 s con pausas), segmentación limpia y transcripción acumulativa completa sin pérdidas.
- PRUEBA C: Ruido ambiental (lavadora, ventilador, tos, respiración, bostezo, golpe) vs habla humana articulada.
- PRUEBA D: Solicitud múltiple (Hamiltoniano + Hilbert + simulación + límite newtoniano) ejecutada completamente sin repetir órdenes.
- PRUEBA E: Micrófono desactivado durante tarea científica -> la tarea continúa hasta completarse.
- PRUEBA F: Voz desactivada/silenciada durante cálculo -> resultados siguen completándose y entregándose en interfaz.
- PRUEBA G: Interrupción contextual («Espera, añade también el límite newtoniano») -> modifica tarea conservando trabajo previo.
- PRUEBA H: Conversación concurrente durante simulación/tarea -> ambas conservan contexto sin interferencia.
- PRUEBA I: Ejecución automática de simulación (construcción, solver, laboratorio, SVG verificado).
- PRUEBA J: Fallo controlado de herramienta -> informe honesto, conservación de tarea y recuperación selectiva.
- PRUEBA K: Rigor científico campo Phi / gravitación y regresión científica.
- PRUEBA L: Identidad SERAPH, vínculo con Juan, memoria, expresividad y endpoints `/api/tasks`.
"""
from __future__ import annotations

import asyncio
import math
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.cognitive.audio_filters import (
    SAMPLE_RATE,
    CumulativeTranscriptBuffer,
    classify_audio_segment,
    detect_equation_uncertainty,
    merge_transcript_segments,
    reduce_stationary_noise,
    split_pcm_into_chunks,
)
from app.cognitive.interruption_manager import INTERRUPTION_INTENTS, interruption_manager
from app.cognitive.pedagogy import classify_pedagogy
from app.cognitive.personality import build_persona_prompt
from app.cognitive.realtime_engine import classify_cognitive_layer
from app.cognitive.simulations import create_simulation
from app.cognitive.task_manager import (
    PHI_GRAVITY_RIGOR_DIRECTIVE,
    CognitiveTaskManager,
    build_early_acknowledgment,
    decompose_complex_request,
    is_complex_multitask_request,
    is_phi_gravity_request,
)
from app.main import app
from app.session import Session
from app.storage import Profile
from app.tools import tool_registry
from app.voice import MAX_UTTERANCE_SECS, Microphone


def _to_pcm16(arr: np.ndarray) -> bytes:
    clipped = np.clip(arr, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def _make_human_speech(duration_s: float = 2.0, seed: int = 1) -> bytes:
    """Sintetiza habla humana estilizada: formantes armónicos 280–2400 Hz con modulación silábica ~4 Hz."""
    t = np.arange(int(SAMPLE_RATE * duration_s), dtype=np.float32) / SAMPLE_RATE
    # Envolvente silábica clara (pulsos de ~4 Hz + pausa breve en el medio)
    env = 0.5 * (1.0 + np.sin(2.0 * np.pi * 4.2 * t)) ** 2
    env[(t > 0.85) & (t < 1.02)] *= 0.08
    f0 = 145.0 + 18.0 * np.sin(2.0 * np.pi * 1.3 * t)
    phase = np.cumsum(2.0 * np.pi * f0 / SAMPLE_RATE)
    sig = (
        0.35 * np.sin(2.0 * phase)
        + 0.45 * np.sin(4.0 * phase)
        + 0.30 * np.sin(7.0 * phase)
        + 0.18 * np.sin(11.0 * phase)
    ) * env * 0.24
    return _to_pcm16(sig)


def _make_fan_or_washer_noise(duration_s: float = 2.5, seed: int = 7) -> bytes:
    """Ruido estacionario de ventilador/lavadora: retumbo grave (60–140 Hz) + banda ancha plana sin modulación silábica."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(SAMPLE_RATE * duration_s), dtype=np.float32) / SAMPLE_RATE
    rumble = 0.08 * np.sin(2 * np.pi * 60 * t) + 0.06 * np.sin(2 * np.pi * 115 * t)
    broadband = rng.normal(0.0, 0.045, size=len(t)).astype(np.float32)
    return _to_pcm16(rumble + broadband)


def _make_knock_or_thump(duration_s: float = 1.0) -> bytes:
    """Golpe breve impulsivo (~60 ms) rodeado de silencio."""
    n = int(SAMPLE_RATE * duration_s)
    sig = np.zeros(n, dtype=np.float32)
    start = int(SAMPLE_RATE * 0.3)
    burst_n = int(SAMPLE_RATE * 0.06)
    tb = np.arange(burst_n, dtype=np.float32) / SAMPLE_RATE
    sig[start : start + burst_n] = 0.45 * np.exp(-tb * 55.0) * np.sin(2 * np.pi * 180 * tb)
    return _to_pcm16(sig)


def _make_cough_or_breath(duration_s: float = 1.0, seed: int = 11) -> bytes:
    """Tos / respiración fuerte: banda ancha de alta ZCR sin formantes armónicos ni sílabas."""
    rng = np.random.default_rng(seed)
    n = int(SAMPLE_RATE * duration_s)
    sig = np.zeros(n, dtype=np.float32)
    s0, s1 = int(SAMPLE_RATE * 0.2), int(SAMPLE_RATE * 0.55)
    raw = rng.normal(0.0, 0.14, size=s1 - s0).astype(np.float32)
    # Filtro paso-alto simple (diferencia primera -> alta ZCR típica de respiración/tos)
    hp = np.diff(raw, prepend=0.0)
    sig[s0:s1] = hp
    return _to_pcm16(sig)


def _make_yawn(duration_s: float = 1.6, seed: int = 19) -> bytes:
    """Bostezo prolongado monótono: ruido respiratorio + tono grave casi constante sin modulación silábica."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(SAMPLE_RATE * duration_s), dtype=np.float32) / SAMPLE_RATE
    env = np.sin(np.pi * t / duration_s) ** 0.4
    breath = np.diff(rng.normal(0.0, 0.09, size=len(t)).astype(np.float32), prepend=0.0)
    moan = 0.06 * np.sin(2 * np.pi * 140 * t)
    return _to_pcm16((breath + moan) * env)


class _DummySocket:
    def __init__(self):
        self.sent: list[dict] = []

    async def send_json(self, payload: dict):
        self.sent.append(payload)


class _FastMockProviders:
    async def text_stream(self, question: str, context: str, history: list[dict], system_prompt: str = ""):
        q = question.lower()
        if "hamiltoniano" in q or "hilbert" in q or "campo" in q:
            yield (
                "### 1. Acción covariante y grados de libertad\n"
                "Partimos de la acción escalar-tensorial separando el campo escalar φ (espín 0) del tensor h_μν (espín 2).\n\n"
                "### 2. Hamiltoniano y espacio de Hilbert\n"
                "Derivamos los momentos canónicos π_φ y aclaramos que el espacio de estados acoplado no es automáticamente un espacio de Fock trivial.\n\n"
                "### 3. Límite newtoniano y limitaciones\n"
                "En r >> λ se recupera el potencial -GM/r; esto verifica consistencia clásica pero no demuestra la cuantización gravitacional."
            )
        else:
            yield "Todo bien por aquí, Juan. Listo para lo que necesites."


class TestHotfixPersistentArchitecture(unittest.IsolatedAsyncioTestCase):
    # ------------------------------------------------------------------
    # PRUEBA A — Conversación sencilla sin estructurador pedagógico
    # ------------------------------------------------------------------
    async def test_prueba_a_simple_greeting_no_pedagogy(self):
        q = "Hey, ¿qué más?, ¿cómo estás?"
        plan = classify_pedagogy(q)
        layer = classify_cognitive_layer(q, plan=plan)
        self.assertEqual(layer["layer"], "REALTIME_CONVERSATION")
        self.assertFalse(is_complex_multitask_request(q))

        with tempfile.TemporaryDirectory() as tmp:
            profile = Profile(Path(tmp) / "p.sqlite3")
            sock = _DummySocket()
            sess = Session(sock, _FastMockProviders(), profile)
            t0 = time.perf_counter()
            await sess.respond(text=q, speak=False)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            ans = [m for m in sock.sent if m.get("type") == "answer"]
            self.assertTrue(ans)
            self.assertFalse(ans[-1]["open_pedagogy"], "Un saludo sencillo NO debe abrir el estructurador pedagógico")
            self.assertLess(elapsed_ms, 800.0)
            await sess.close()

    # ------------------------------------------------------------------
    # PRUEBA B — Dictado extenso (60–90 s) sin pérdida de fragmentos
    # ------------------------------------------------------------------
    def test_prueba_b_long_75s_dictation_integrity(self):
        self.assertGreaterEqual(MAX_UTTERANCE_SECS, 180)
        # Construir audio de 75 s con pausas naturales cada 18 s
        speech_block = _make_human_speech(16.0)
        pause_block = b"\x00" * (SAMPLE_RATE * 2 * 2)
        long_pcm = (speech_block + pause_block) * 4 + _make_human_speech(3.0)
        self.assertGreaterEqual(len(long_pcm) / (SAMPLE_RATE * 2), 74.0)

        chunks = split_pcm_into_chunks(long_pcm, chunk_secs=24.0, overlap_secs=0.9)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0]["start_ms"], 0)
        self.assertGreaterEqual(chunks[-1]["end_ms"], 74000)

        # Verificar acumulación sin sobrescritura y fusión de solapamiento preservando hipótesis y matemáticas
        buf = CumulativeTranscriptBuffer()
        buf.dictation_mode = True
        s1 = buf.append_segment(
            "Consideremos la acción covariante del campo escalar phi acoplado a la métrica g_mu_nu",
            start_ms=0, end_ms=24000,
        )
        s2 = buf.append_segment(
            "acoplado a la métrica g_mu_nu y derivemos el Hamiltoniano canónico con restricciones gauge",
            start_ms=23200, end_ms=48000,
        )
        s3 = buf.append_segment(
            "con restricciones gauge para finalmente verificar el límite newtoniano mediante simulación numérica",
            start_ms=47200, end_ms=75000,
        )
        self.assertEqual(s1.segment_id, "seg-001")
        self.assertEqual(s2.segment_id, "seg-002")
        self.assertEqual(s3.segment_id, "seg-003")

        confirmed = buf.confirm_and_drain()
        self.assertEqual(confirmed["segment_count"], 3)
        full = confirmed["text"]
        self.assertIn("acción covariante del campo escalar phi", full)
        self.assertIn("Hamiltoniano canónico", full)
        self.assertIn("límite newtoniano mediante simulación numérica", full)
        # No debe duplicar la frase solapada
        self.assertEqual(full.count("acoplado a la métrica g_mu_nu"), 1)
        self.assertEqual(full.count("con restricciones gauge"), 1)

        # Detección de incertidumbre sobre ecuación incompleta
        unc = detect_equation_uncertainty("Calcula la integral de")
        self.assertTrue(unc["uncertain"])

    # ------------------------------------------------------------------
    # PRUEBA C — Ruido ambiental vs habla humana (0 falsas interrupciones)
    # ------------------------------------------------------------------
    def test_prueba_c_environmental_noise_and_nonverbal_filtering(self):
        cls_fan = classify_audio_segment(_make_fan_or_washer_noise(2.5))
        cls_knock = classify_audio_segment(_make_knock_or_thump(1.0))
        cls_cough = classify_audio_segment(_make_cough_or_breath(1.0))
        cls_yawn = classify_audio_segment(_make_yawn(1.6))
        cls_speech = classify_audio_segment(_make_human_speech(2.0))

        self.assertFalse(cls_fan.is_speech, f"Lavadora/ventilador falsamente aceptado: {cls_fan}")
        self.assertEqual(cls_fan.category, "BACKGROUND_NOISE")
        self.assertFalse(cls_knock.is_speech, f"Golpe falsamente aceptado: {cls_knock}")
        self.assertFalse(cls_cough.is_speech, f"Tos/respiración falsamente aceptada: {cls_cough}")
        self.assertFalse(cls_yawn.is_speech, f"Bostezo falsamente aceptado: {cls_yawn}")
        self.assertTrue(cls_speech.is_speech, f"Habla humana real rechazada: {cls_speech}")
        self.assertEqual(cls_speech.category, "HUMAN_SPEECH")

        # InterruptionManager debe ignorar ruido y sonidos no verbales con tarea activa
        d_noise = interruption_manager.classify(audio_classification=cls_fan, has_active_task=True, is_speaking=True)
        d_yawn = interruption_manager.classify(audio_classification=cls_yawn, has_active_task=True, is_speaking=True)
        d_filler = interruption_manager.classify(transcript="mmm", has_active_task=True, is_speaking=True)
        self.assertTrue(d_noise.ignore and d_noise.intent == "BACKGROUND_NOISE")
        self.assertTrue(d_yawn.ignore and d_yawn.intent == "NONVERBAL_SOUND")
        self.assertTrue(d_filler.ignore and d_filler.intent == "NONVERBAL_SOUND")

        # Sustracción espectral segura preserva longitud de audio
        raw_sp = _make_human_speech(1.0)
        denoised = reduce_stationary_noise(raw_sp)
        self.assertEqual(len(denoised), len(raw_sp))

    # ------------------------------------------------------------------
    # PRUEBA D & I — Solicitud múltiple persistente + ejecución automática de simulación
    # ------------------------------------------------------------------
    async def test_pruebas_d_and_i_multitask_dag_and_auto_simulation(self):
        prompt = (
            "Formula el Hamiltoniano del sistema del campo phi, analiza su espacio de Hilbert, "
            "realiza una simulación y estudia su compatibilidad con la mecánica newtoniana"
        )
        self.assertTrue(is_complex_multitask_request(prompt))
        self.assertTrue(is_phi_gravity_request(prompt))

        with tempfile.TemporaryDirectory() as tmp:
            profile = Profile(Path(tmp) / "p.sqlite3")
            sock = _DummySocket()
            sess = Session(sock, _FastMockProviders(), profile)

            t0 = time.perf_counter()
            await sess.respond(text=prompt, speak=False)
            early_ms = (time.perf_counter() - t0) * 1000.0
            # El reconocimiento temprano y el registro de la tarea deben ser inmediatos (< 500 ms)
            self.assertLess(early_ms, 500.0)
            self.assertTrue(sess.task_manager.active_task_id)

            # Esperar a que todas las subtareas del DAG terminen solas SIN repetir instrucciones
            task = sess.task_manager.get_task()
            for _ in range(100):
                if task.state in {"COMPLETED", "FAILED", "CANCELLED"}:
                    break
                await asyncio.sleep(0.05)

            self.assertEqual(task.state, "COMPLETED", f"Errores en DAG: {task.errors}")
            self.assertGreaterEqual(len(task.subtasks), 6)
            self.assertTrue(all(s.status == "COMPLETED" for s in task.subtasks))
            self.assertIn("physics.simulate_phi_gravity", task.tools_executed)
            # Verificar que la simulación se construyó, ejecutó y envió al laboratorio con SVG real
            self.assertIsNotNone(sess.active_simulation)
            self.assertEqual(sess.active_simulation["kind"], "phi_gravity_perturbation")
            self.assertIn("<svg", sess.active_simulation["svg"])
            self.assertTrue(
                any(m.get("type") == "ui_command" and m.get("action") == "simulation_loaded" and m.get("open_lab") for m in sock.sent)
            )
            await sess.close()

    # ------------------------------------------------------------------
    # PRUEBAS E, F, G, H — Desacoplamiento (mic_off, voice_mute, add_info, concurrent chat)
    # ------------------------------------------------------------------
    async def test_pruebas_e_f_g_h_decoupling_and_contextual_interruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = Profile(Path(tmp) / "p.sqlite3")
            sock = _DummySocket()
            sess = Session(sock, _FastMockProviders(), profile)

            # Registrar tarea persistente controlada con subtareas lentas para probar eventos en vuelo
            task = decompose_complex_request(
                "Formula el Hamiltoniano del campo phi y realiza una simulación",
                language="es",
            )
            sess.task_manager.register_task(task)
            step_gate = asyncio.Event()

            async def _slow_exec(t_obj, node):
                if node.order == 1:
                    return {"ok": True, "summary": "Hipótesis establecidas."}
                if node.order == 2:
                    await step_gate.wait()
                return {"ok": True, "summary": f"Completado {node.subtask_id}"}

            await sess.task_manager.run_task_dag(task, _slow_exec)
            await asyncio.sleep(0.08)

            # PRUEBA E: encender y apagar micrófono NO cancela la tarea científica
            await sess.control({"type": "mic_on"})
            await sess.control({"type": "mic_off"})
            self.assertEqual(sess.subsystem_states()["audio_input"], "MUTED")
            self.assertIn(task.state, {"RUNNING", "VERIFYING"})

            # PRUEBA F: silenciar voz («Deja de hablar, pero sigue calculando» y voice_mute) NO cancela la tarea
            await sess.control({"type": "voice_mute", "muted": True})
            self.assertEqual(sess.subsystem_states()["audio_output"], "MUTED")
            await sess.control({"type": "text", "seq": 10, "text": "Deja de hablar, pero sigue calculando", "speak": False})
            self.assertIn(task.state, {"RUNNING", "VERIFYING"})

            # PRUEBA G: interrupción contextual añade condición sin destruir el paso 1 ya completado
            await sess.control({"type": "text", "seq": 11, "text": "Espera, añade también el límite newtoniano", "speak": False})
            self.assertTrue(any("límite newtoniano" in c.lower() for c in task.added_conditions))
            self.assertEqual(task.subtasks[0].status, "COMPLETED", "No debe destruirse trabajo independiente previo")

            # PRUEBA H: pregunta casual concurrente responde sin cancelar la tarea científica
            await sess.control({"type": "text", "seq": 12, "text": "Hey, ¿qué más?, ¿cómo estás?", "speak": False})
            if sess.job:
                await sess.job
            self.assertIn(task.state, {"RUNNING", "VERIFYING"})
            self.assertTrue(any(m.get("type") == "answer" for m in sock.sent))

            # Liberar la tarea y comprobar finalización limpia
            step_gate.set()
            for _ in range(60):
                if task.state == "COMPLETED":
                    break
                await asyncio.sleep(0.04)
            self.assertEqual(task.state, "COMPLETED")
            await sess.close()

    # ------------------------------------------------------------------
    # PRUEBA J — Fallo controlado de herramienta y recuperación sin repetir todo
    # ------------------------------------------------------------------
    async def test_prueba_j_tool_failure_and_selective_recovery(self):
        mgr = CognitiveTaskManager()
        task = decompose_complex_request(
            "Formula el Hamiltoniano del campo phi y realiza una simulación",
            language="es",
        )
        mgr.register_task(task)
        fail_once = {"flag": True}
        executed_counts: dict[str, int] = {}

        async def _flaky_exec(t_obj, node):
            executed_counts[node.subtask_id] = executed_counts.get(node.subtask_id, 0) + 1
            if node.kind == "simulation" and fail_once["flag"]:
                fail_once["flag"] = False
                return {"ok": False, "error": "Fallo controlado de prueba en simulador numérico"}
            return {"ok": True, "summary": f"OK {node.subtask_id}"}

        h = await mgr.run_task_dag(task, _flaky_exec)
        await h
        self.assertEqual(task.state, "FAILED")
        self.assertTrue(any("Fallo controlado" in e for e in task.errors))
        completed_before_retry = [s.subtask_id for s in task.subtasks if s.status == "COMPLETED"]
        self.assertGreaterEqual(len(completed_before_retry), 3)

        # Recuperación selectiva: reintenta SOLO lo fallido/pendiente, SIN repetir las subtareas ya completadas
        first_id = completed_before_retry[0]
        count_first_before = executed_counts[first_id]
        ret = await mgr.retry_failed_subtasks(task.task_id, _flaky_exec)
        self.assertTrue(ret["ok"])
        for _ in range(60):
            if task.state == "COMPLETED":
                break
            await asyncio.sleep(0.03)
        self.assertEqual(task.state, "COMPLETED")
        self.assertEqual(executed_counts[first_id], count_first_before, "No debe recalcular subtareas ya verificadas")

    # ------------------------------------------------------------------
    # PRUEBAS K & L — Rigor científico Phi/gravitación, identidad y endpoints
    # ------------------------------------------------------------------
    def test_pruebas_k_and_l_scientific_rigor_identity_and_endpoints(self):
        # Rigor científico Sección 11
        self.assertIn("espín 0", PHI_GRAVITY_RIGOR_DIRECTIVE)
        self.assertIn("espín 2", PHI_GRAVITY_RIGOR_DIRECTIVE)
        self.assertIn("Fock", PHI_GRAVITY_RIGOR_DIRECTIVE)
        self.assertIn("JAMÁS demuestra la cuantización", PHI_GRAVITY_RIGOR_DIRECTIVE)

        # Simulador físico real de campo Phi + límite newtoniano
        sim = create_simulation("phi_gravity_perturbation", {"alpha": 0.25, "lambda_scale": 2.0})
        self.assertEqual(sim["kind"], "phi_gravity_perturbation")
        self.assertTrue(sim["metrics"]["newtonian_limit_recovered"])
        self.assertLess(sim["metrics"]["rk4_relative_energy_drift"], 1e-4)
        self.assertIn("NO demuestra cuantización", sim["svg"])

        # Herramienta registrada
        self.assertIn("physics.simulate_phi_gravity", {t["name"] for t in tool_registry.list_tools()})

        # Identidad SERAPH + Juan intacta y las 9 categorías de InterruptionManager presentes
        self.assertEqual(len(INTERRUPTION_INTENTS), 9)
        ack = build_early_acknowledgment("Formula el Hamiltoniano del campo phi y simula", has_simulation=True)
        self.assertIn("Juan", ack)
        prompt = build_persona_prompt(plan=classify_pedagogy("Hola SERAPH"))
        self.assertIn("SERAPH", prompt)
        self.assertIn("Juan", prompt)

        # Endpoint /api/tasks operativo
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            r = client.get("/api/tasks")
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertTrue(body["ok"])
            self.assertIn("audio_input", body["subsystems"])
            self.assertIn("cognitive", body["subsystems"])
            self.assertIn("tools", body["subsystems"])
            self.assertIn("audio_output", body["subsystems"])


if __name__ == "__main__":
    unittest.main()
