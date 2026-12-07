"""Suite integral de verificación Reachy-Hybrid (Pruebas A–J + Regresión Cognitiva + Smart Turn v3).

Verifica:
- Prueba A: High Five FSM NO dispara falsos positivos (palma estática, saludo lateral, alejamiento, baja confianza).
- Prueba B: High Five FSM dispara EXACTAMENTE una vez al acercamiento deliberado, entra en COOLDOWN,
  no repite si la mano se queda cerca, y requiere retirada real para rearmarse; exclusión mutua con palm_stop;
  límites de seguridad de actuadores.
- Prueba C & D: Motor multilingüe (es, en, fr, de, it, pt, ja) + mezcla de idiomas + comandos canónicos STOP
  independientes del idioma + conservación íntegra de la identidad SERAPH y vínculo con Juan en español, inglés y alemán.
- Prueba E: Barge-in bidireccional real (ducking suave + parada inmediata + cancelación generacional de paquetes).
- Pruebas F, G, H: Simulación gravitacional de 3 cuerpos mediante Runge-Kutta de cuarto orden (RK4) en segundo plano
  no bloqueante, pregunta casual/multilingüe concurrente sin bloqueo ni solapamiento, y continuidad científica compartida.
- Prueba I: Preservación total de la capa de razonamiento científico profundo (SymPy CAS, cálculo, física, rigor).
- Prueba J: Aislamiento real de fallos (desconexión de cámara y fallo del motor realtime no tumban el núcleo científico).
- Smart Turn v3 ONNX: inferencia real de fin de turno + conservación de opción configurable classroom_4s (4.0 s).
- Expresividad visual: los 10 estados explícitos + selector de micro-reacciones sin LLM.
- Endpoint `/api/cognitive/architecture` y `/api/cognitive/turn-profile`.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.cognitive.fast_router import fast_command_router
from app.cognitive.hybrid_orchestrator import HybridCognitiveOrchestrator, detect_hardware_profile
from app.cognitive.multilingual import (
    SUPPORTED_LANGUAGES,
    detect_language_code,
    detect_language_info,
    edge_voice_for_language,
    normalize_multilingual_intent,
)
from app.cognitive.pedagogy import classify_pedagogy
from app.cognitive.personality import build_persona_prompt
from app.cognitive.realtime_engine import classify_cognitive_layer, is_three_body_rk4_request
from app.cognitive.simulations import create_simulation
from app.cognitive.turn_detector import TURN_PROFILES, smart_turn_endpointer
from app.cognitive.visual_state import EXPRESSIVE_STATES, build_visual_state, select_micro_expression
from app.main import app
from app.session import Session
from app.storage import Profile
from app.tools import tool_registry
from app.voice import DEFAULT_SILENCE_SECS, Microphone

ROOT = Path(__file__).resolve().parents[1]


def _find_node_bin() -> str:
    found = shutil.which("node")
    if found:
        return found
    local_app = os.environ.get("LOCALAPPDATA", "")
    cand = Path(local_app) / "Seraph-PC" / "runtime-v1" / "js" / "node.exe"
    if cand.exists():
        return str(cand)
    raise RuntimeError("No se encontró ejecutable Node.js para probar gesture_controller.js")


def _make_speech_pcm16(duration_s: float = 1.4, tail_silence_s: float = 0.65, sr: int = 16000) -> bytes:
    """Genera PCM16 mono 16 kHz sintético (voz modulada + cola de silencio) para probar Smart Turn v3."""
    n_voice = int(sr * duration_s)
    n_sil = int(sr * tail_silence_s)
    samples = []
    for i in range(n_voice):
        t = i / sr
        env = 0.5 + 0.5 * math.sin(2 * math.pi * 3.2 * t)
        val = int(9000 * env * (0.65 * math.sin(2 * math.pi * 195 * t) + 0.35 * math.sin(2 * math.pi * 390 * t)))
        samples.append(max(-32767, min(32767, val)))
    samples.extend([0] * n_sil)
    return struct.pack(f"<{len(samples)}h", *samples)


class _DummySocket:
    def __init__(self):
        self.sent: list[dict] = []

    async def send_json(self, payload: dict):
        self.sent.append(payload)


class _FastMockProviders:
    """Mock sin `.http` para probar Session.respond de extremo a extremo sin consumir cuota externa."""

    async def text_stream(self, question: str, context: str, history: list[dict], system_prompt: str = ""):
        q = question.lower()
        if "english" in q or "how are you" in q or "tell me" in q:
            yield "All systems nominal, Juan. Ready to assist you in English."
        elif "deutsch" in q or "hallo" in q or "wie geht" in q:
            yield "Alles bereit, Juan. Ich antworte dir direkt auf Deutsch."
        else:
            yield "Todo listo, Juan. Los subsistemas científicos están estables."


class TestReachyHybridIntegration(unittest.IsolatedAsyncioTestCase):
    # ------------------------------------------------------------------
    # PRUEBAS A & B: High Five 6-State Approaching FSM + Exclusión + Seguridad
    # ------------------------------------------------------------------
    def test_pruebas_a_and_b_high_five_fsm_and_safety(self):
        node = _find_node_bin()
        script = r"""
globalThis.document = {
  hidden: false,
  createElement: () => ({ width: 0, height: 0, getContext: () => ({ drawImage() {} }) }),
  addEventListener() {},
  removeEventListener() {},
};
globalThis.window = globalThis;
import { createGestureController, HIGH_FIVE_FSM, ACTUATOR_SAFETY_LIMITS } from './app/static/gesture_controller.js';

function makeOpenHand(cx, cy, scale) {
  const pts = Array.from({ length: 21 }, () => ({ x: cx, y: cy, z: 0 }));
  pts[0]  = { x: cx, y: cy + 0.50 * scale, z: 0 };
  pts[5]  = { x: cx - 0.30 * scale, y: cy + 0.05 * scale, z: 0 };
  pts[9]  = { x: cx, y: cy, z: 0 };
  pts[13] = { x: cx + 0.22 * scale, y: cy + 0.04 * scale, z: 0 };
  pts[17] = { x: cx + 0.42 * scale, y: cy + 0.10 * scale, z: 0 };
  pts[6]  = { x: cx - 0.30 * scale, y: cy - 0.25 * scale, z: 0 };
  pts[8]  = { x: cx - 0.30 * scale, y: cy - 0.55 * scale, z: 0 };
  pts[10] = { x: cx, y: cy - 0.30 * scale, z: 0 };
  pts[12] = { x: cx, y: cy - 0.65 * scale, z: 0 };
  pts[14] = { x: cx + 0.22 * scale, y: cy - 0.28 * scale, z: 0 };
  pts[16] = { x: cx + 0.22 * scale, y: cy - 0.60 * scale, z: 0 };
  pts[18] = { x: cx + 0.42 * scale, y: cy - 0.22 * scale, z: 0 };
  pts[20] = { x: cx + 0.42 * scale, y: cy - 0.50 * scale, z: 0 };
  pts[4]  = { x: cx - 0.52 * scale, y: cy - 0.05 * scale, z: 0 };
  return pts;
}

let hfCount = 0;
let stopCount = 0;
const gc = createGestureController({
  isBusyForStop: () => true,
  onReflex: (ev) => {
    if (ev?.type === 'high_five') hfCount++;
    if (ev?.type === 'palm_stop') stopCount++;
  },
});
gc.configure({ manipulationEnabled: false, reflexEnabled: true });
await gc.setEnabled(true, { openCameraIfNeeded: false });
gc.setVisible(false);

// PRUEBA A1: Palma levantada estática durante 1.6 s -> 0 disparos High Five (y sí puede disparar palm_stop)
let t = 1000;
for (let i = 0; i < 16; i++, t += 100) {
  gc.processLandmarks(makeOpenHand(0.5, 0.5, 0.14), t, 'Right', 0.96);
}
const a1 = hfCount;
const stopDuringStatic = stopCount;

// Reset limpio sin mano
gc.processLandmarks(null, t + 200);
t += 600;

// PRUEBA A2: Saludo lateral repetido (x oscila, escala fija) -> 0 disparos
for (let i = 0; i < 18; i++, t += 60) {
  const x = 0.5 + 0.18 * Math.sin(i * 0.9);
  gc.processLandmarks(makeOpenHand(x, 0.5, 0.16), t, 'Right', 0.95);
}
const a2 = hfCount;

// PRUEBA A3: Mano alejándose (escala decrece 0.22 -> 0.10) -> 0 disparos
gc.processLandmarks(null, t + 100);
t += 400;
for (let i = 0; i < 10; i++, t += 70) {
  const s = 0.22 - i * 0.012;
  gc.processLandmarks(makeOpenHand(0.5, 0.5, s), t, 'Right', 0.95);
}
const a3 = hfCount;

// PRUEBA A4: Acercamiento rápido pero confianza baja (0.65 < 0.80) -> 0 disparos
gc.processLandmarks(null, t + 100);
t += 400;
for (let i = 0; i < 10; i++, t += 60) {
  const s = 0.11 + i * 0.016;
  gc.processLandmarks(makeOpenHand(0.5, 0.5, s), t, 'Right', 0.65);
}
const a4 = hfCount;

// PRUEBA B1: Acercamiento frontal deliberado (scale 0.11 -> 0.25 en ~480 ms, conf 0.96) -> EXACTAMENTE 1 disparo + COOLDOWN
gc.processLandmarks(null, t + 100);
t += 400;
const stopsBeforeApproach = stopCount;
for (let i = 0; i < 9; i++, t += 60) {
  const s = 0.11 + i * 0.018;
  gc.processLandmarks(makeOpenHand(0.5, 0.5, s), t, 'Right', 0.96);
}
const b1 = hfCount;
const stateAfterTrigger = gc.getState().highFiveFsm;
const stopDuringApproach = stopCount - stopsBeforeApproach;

// PRUEBA B2: Mantener la mano cerca durante 2.4 s (supera cooldown 1.5 s) SIN retirarla -> NO debe repetir
for (let i = 0; i < 24; i++, t += 100) {
  gc.processLandmarks(makeOpenHand(0.5, 0.5, 0.24), t, 'Right', 0.96);
}
const b2 = hfCount;

// PRUEBA B3: Retirada real (mano sale de cuadro -> IDLE, reaparece a distancia base 0.11 -> ARMED) -> nuevo acercamiento -> dispara 2ª vez
gc.processLandmarks(null, t + 100);
t += 250;
const stateAfterHide = gc.getState().highFiveFsm;
for (let i = 0; i < 4; i++, t += 70) {
  gc.processLandmarks(makeOpenHand(0.5, 0.5, 0.11), t, 'Right', 0.95);
}
const stateAfterWithdraw = gc.getState().highFiveFsm;
for (let i = 0; i < 9; i++, t += 60) {
  const s = 0.11 + i * 0.018;
  gc.processLandmarks(makeOpenHand(0.5, 0.5, s), t, 'Right', 0.96);
}
const b3 = hfCount;

const clamped = ACTUATOR_SAFETY_LIMITS.clampCommand({ velocityRadS: 9.5, forceRatio: 0.98, targetDeg: 135 });
gc.destroy();

console.log(JSON.stringify({
  states: Object.keys(HIGH_FIVE_FSM),
  a1, a2, a3, a4,
  stopDuringStatic,
  b1, stateAfterTrigger, stopDuringApproach,
  b2, stateAfterHide, stateAfterWithdraw, b3,
  clamped,
}));
"""
        proc = subprocess.run(
            [node, "--input-type=module", "-e", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"Node FSM check falló: {proc.stderr}")
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(res["a1"], 0, "Prueba A1: palma estática no debe disparar High Five")
        self.assertEqual(res["a2"], 0, "Prueba A2: saludo lateral no debe disparar High Five")
        self.assertEqual(res["a3"], 0, "Prueba A3: alejamiento no debe disparar High Five")
        self.assertEqual(res["a4"], 0, "Prueba A4: baja confianza no debe disparar High Five")
        self.assertGreaterEqual(res["stopDuringStatic"], 1, "palm_stop debe seguir funcionando en palma estática")
        self.assertEqual(res["b1"], 1, "Prueba B1: acercamiento deliberado debe disparar exactamente 1 vez")
        self.assertEqual(res["stateAfterTrigger"], "COOLDOWN")
        self.assertEqual(res["stopDuringApproach"], 0, "Exclusión mutua: palm_stop no debe interferir durante acercamiento")
        self.assertEqual(res["b2"], 1, "Prueba B2: mantener mano cerca no debe repetir sin retirada")
        self.assertEqual(res["stateAfterHide"], "IDLE", "Prueba B3: retirar la mano debe retornar a IDLE")
        self.assertEqual(res["stateAfterWithdraw"], "ARMED", "Prueba B3: palma a distancia base debe rearmarse en ARMED")
        self.assertEqual(res["b3"], 2, "Prueba B3: nuevo acercamiento tras retirada debe disparar 2ª vez")
        self.assertLessEqual(res["clamped"]["velocityRadS"], 2.2)
        self.assertLessEqual(res["clamped"]["forceRatio"], 0.45)
        self.assertLessEqual(res["clamped"]["targetDeg"], 65)

    # ------------------------------------------------------------------
    # PRUEBAS C & D: Multilingüe (7+ idiomas), mezcla, intents canónicos e identidad
    # ------------------------------------------------------------------
    def test_pruebas_c_and_d_multilingual_canonical_and_identity(self):
        self.assertEqual(set(SUPPORTED_LANGUAGES.keys()), {"es", "en", "fr", "de", "it", "pt", "ja"})

        samples = {
            "es": "¿Qué más SERAPH, cómo va todo hoy?",
            "en": "Hello SERAPH, how are you doing today?",
            "fr": "Bonjour SERAPH, comment ça va aujourd'hui ?",
            "de": "Hallo SERAPH, wie geht es dir heute?",
            "it": "Ciao SERAPH, come stai oggi?",
            "pt": "Olá SERAPH, tudo bem com você hoje?",
            "ja": "こんにちは SERAPH、元気ですか？",
        }
        for expected_code, text in samples.items():
            info = detect_language_info(text)
            self.assertEqual(info["code"], expected_code, f"Error detectando {expected_code} en: {text}")
            voice = edge_voice_for_language(expected_code)
            self.assertTrue(voice and "Neural" in voice, f"Falta voz neural Edge para {expected_code}")

        # Cambio explícito y mezcla de idiomas (Prueba D)
        sw_en = detect_language_info("Cambia a inglés, please explain gravity.")
        self.assertEqual(sw_en["code"], "en")
        sw_de = detect_language_info("Sprich Deutsch bitte, danke sehr.")
        self.assertEqual(sw_de["code"], "de")

        # Intents canónicos independientes del idioma (Sección 9)
        for stop_phrase in ("Detente", "Stop", "Arrête", "Stopp", "Fermati", "Pare", "止まって"):
            norm = normalize_multilingual_intent(stop_phrase)
            self.assertIsNotNone(norm, f"No normalizó STOP para '{stop_phrase}'")
            self.assertEqual(norm["canonical_intent"], "STOP")
            routed = fast_command_router.route(stop_phrase)
            self.assertIsNotNone(routed, f"FastRouter no enrutó '{stop_phrase}'")
            self.assertEqual(routed["action"], "hard_stop")

        # Identidad SERAPH + Juan preservada en español, inglés y alemán (Regresión cognitiva)
        for code in ("es", "en", "de", "fr", "it", "pt", "ja"):
            plan = classify_pedagogy(samples[code])
            plan.language = code
            prompt = build_persona_prompt(plan=plan)
            self.assertIn("SERAPH", prompt)
            self.assertIn("Juan", prompt)
            self.assertNotIn("Reachy", prompt)

    # ------------------------------------------------------------------
    # SMART TURN V3 ONNX + Opción 4.0 s preservada (Sección 6)
    # ------------------------------------------------------------------
    def test_smart_turn_v3_and_configurable_4s_preserved(self):
        self.assertEqual(DEFAULT_SILENCE_SECS, 4.0)
        self.assertIn("classroom_4s", TURN_PROFILES)
        self.assertIn("auto", TURN_PROFILES)

        pcm = _make_speech_pcm16(duration_s=1.2, tail_silence_s=0.65)
        # Warm-up + medición real
        r1 = smart_turn_endpointer.predict_end_of_turn(pcm, profile="auto", quiet_tail_s=0.64)
        r2 = smart_turn_endpointer.predict_end_of_turn(pcm, profile="auto", quiet_tail_s=0.64)
        self.assertIn("complete", r2)
        self.assertIn("latency_ms", r2)
        self.assertGreater(r2["latency_ms"], 0.0)
        # En perfil classroom_4s NO debe cortar a 0.64 s
        r_4s = smart_turn_endpointer.predict_end_of_turn(pcm, profile="classroom_4s", quiet_tail_s=0.64)
        self.assertFalse(r_4s["complete"])

        mic = Microphone(stop_secs=4.0, turn_profile="classroom_4s")
        self.assertEqual(mic.stop_secs, 4.0)
        self.assertEqual(mic.turn_profile, "classroom_4s")
        self.assertEqual(mic.set_turn_profile("fast_chat"), "fast_chat")

    # ------------------------------------------------------------------
    # PRUEBA E: Barge-in y prioridad absoluta de interrupción
    # ------------------------------------------------------------------
    async def test_prueba_e_barge_in_and_generation_cancellation(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = Profile(Path(tmp) / "test.sqlite3")
            sock = _DummySocket()
            sess = Session(sock, _FastMockProviders(), profile)

            # Verificar soporte de duck/unduck en player.js
            player_src = (ROOT / "app" / "static" / "player.js").read_text(encoding="utf-8")
            self.assertIn("function duck(", player_src)
            self.assertIn("function unduck(", player_src)
            app_src = (ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
            self.assertIn("output.duck?.(", app_src)
            self.assertIn("output.unduck?.(", app_src)

            # Verificar incremento de generación y detención limpia ante hard_stop
            gen_before = sess.generation
            await sess.respond(text="Detente", speak=False)
            self.assertGreater(sess.generation, gen_before)
            self.assertTrue(any(m.get("type") == "ui_command" and m.get("action") == "hard_stop" for m in sock.sent))
            await sess.close()

    # ------------------------------------------------------------------
    # PRUEBAS F, G, H: Simulación RK4 3 cuerpos concurrente + charla multilingüe + continuidad científica
    # ------------------------------------------------------------------
    async def test_pruebas_f_g_h_three_body_rk4_concurrent_and_context(self):
        # Prueba F: verificar cálculo físico real RK4 (3 cuerpos figura-8)
        sim = create_simulation("three_body_rk4", {"duration": 6.3259, "dt": 0.005})
        self.assertEqual(sim["kind"], "three_body_rk4")
        self.assertEqual(sim["metrics"]["bodies_count"], 3)
        self.assertEqual(len(sim["trajectories"]), 3)
        self.assertIn("relative_energy_drift", sim["metrics"])
        self.assertLess(sim["metrics"]["relative_energy_drift"], 1e-4, "RK4 debe conservar energía con deriva < 1e-4")
        self.assertIn("<svg", sim["svg"])
        self.assertTrue(is_three_body_rk4_request("Simula gravitacionalmente tres cuerpos mediante Runge-Kutta de cuarto orden"))

        # Pruebas G & H: lanzar RK4 en segundo plano y conversar en inglés/alemán sin bloqueo, compartiendo contexto
        with tempfile.TemporaryDirectory() as tmp:
            profile = Profile(Path(tmp) / "test.sqlite3")
            sock = _DummySocket()
            sess = Session(sock, _FastMockProviders(), profile)

            # 1) Lanzar simulación RK4 (debe responder de inmediato sin bloquear)
            t0 = time.perf_counter()
            await sess.respond(
                text="Simula gravitacionalmente tres cuerpos mediante Runge-Kutta de cuarto orden",
                speak=False,
            )
            ack_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(ack_ms, 1500.0, f"El acuse inmediato de RK4 tardó demasiado: {ack_ms:.1f} ms")
            self.assertTrue(any(m.get("type") == "answer" for m in sock.sent))

            # 2) Inmediatamente conversar en inglés y luego en alemán sin quedar bloqueado (Prueba G)
            await sess.respond(text="Hello SERAPH, how are you today?", speak=False)
            self.assertEqual(sess.active_language, "en")
            await sess.respond(text="Hallo SERAPH, wie geht es dir?", speak=False)
            self.assertEqual(sess.active_language, "de")

            # 3) Esperar finalización limpia del cálculo en segundo plano (Prueba H)
            for _ in range(80):
                if sess.hybrid.latest_scientific_results:
                    break
                await asyncio.sleep(0.05)

            self.assertTrue(sess.hybrid.latest_scientific_results, "La tarea RK4 debió completar y registrar su resultado")
            last_res = sess.hybrid.latest_scientific_results[-1]
            self.assertEqual(last_res["kind"], "three_body_rk4")
            self.assertTrue(any(m.get("type") == "science_task_completed" for m in sock.sent))
            # El contexto científico compartido debe exponer el resultado verificado a todas las capas
            shared_ctx = sess.hybrid.build_shared_science_context()
            self.assertIn("three_body_rk4", shared_ctx)
            self.assertIn("Runge-Kutta", shared_ctx)
            self.assertIn("ΔE/E₀", shared_ctx)
            await sess.close()

    # ------------------------------------------------------------------
    # PRUEBA I: Preservación del razonamiento científico profundo
    # ------------------------------------------------------------------
    def test_prueba_i_deep_scientific_cognition_preserved(self):
        sci_queries = [
            "Demuestra paso a paso que la derivada de sin(x) es cos(x)",
            "Resuelve la ecuación diferencial y'' + 4y = 0",
            "Analiza las ecuaciones de Maxwell en el vacío y deduce la ecuación de onda",
            "Simula gravitacionalmente tres cuerpos mediante Runge-Kutta de cuarto orden",
        ]
        for q in sci_queries:
            plan = classify_pedagogy(q)
            dec = classify_cognitive_layer(q, plan=plan)
            self.assertEqual(dec["layer"], "SCIENTIFIC_COGNITION", f"Consulta científica no escaló: {q}")

        casual_q = "Hola SERAPH, ¿qué tal estuvo tu día?"
        casual_dec = classify_cognitive_layer(casual_q, plan=classify_pedagogy(casual_q))
        self.assertEqual(casual_dec["layer"], "REALTIME_CONVERSATION")

        # Verificar herramienta registrada en ToolRegistry
        tool_names = {t["name"] for t in tool_registry.list_tools()}
        self.assertIn("physics.simulate_three_body_rk4", tool_names)

    # ------------------------------------------------------------------
    # PRUEBA J: Aislamiento de fallos (cámara y motor realtime)
    # ------------------------------------------------------------------
    async def test_prueba_j_fault_isolation_camera_and_realtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = Profile(Path(tmp) / "test.sqlite3")
            sock = _DummySocket()
            sess = Session(sock, _FastMockProviders(), profile)

            # Simular fallo de cámara física
            await sess.control({"type": "sensor_status", "camera_active": False, "camera_error": "NotFoundError: camera unplugged"})
            self.assertFalse(sess.hybrid.governor.subsystem_health["vision_camera"]["ok"])
            self.assertTrue(sess.hybrid.governor.can_use_scientific_core())

            # Simular fallo del motor realtime -> debe degradar limpiamente a SCIENTIFIC_COGNITION sin caer
            sess.hybrid.governor.mark_subsystem("realtime_engine", False, "Simulated WebSocket disconnect")
            dec = sess.hybrid.route_turn("Hola SERAPH, ¿cómo estás?")
            self.assertEqual(dec["layer"], "SCIENTIFIC_COGNITION")
            self.assertEqual(dec["reason"], "realtime_fault_isolated_fallback")

            # Y el núcleo científico sigue respondiendo y calculando RK4 sin errores
            sim = create_simulation("three_body_rk4", {"duration": 3.0, "dt": 0.01})
            self.assertEqual(sim["kind"], "three_body_rk4")
            await sess.close()

    # ------------------------------------------------------------------
    # EXPRESIVIDAD 10 ESTADOS + MICRO-REACCIONES SIN LLM + API ARCHITECTURE
    # ------------------------------------------------------------------
    def test_expressive_states_and_architecture_endpoint(self):
        expected_10 = {
            "IDLE", "LISTENING", "THINKING", "SPEAKING", "CURIOUS",
            "SURPRISED", "AMUSED", "HIGH_FIVE", "INTERRUPTED", "SCIENTIFIC_PROCESSING",
        }
        self.assertEqual(set(EXPRESSIVE_STATES), expected_10)
        for canonical_key, expected_state in EXPRESSIVE_STATES.items():
            vs = build_visual_state(canonical_key).to_dict()
            self.assertEqual(vs["state"], expected_state)
            self.assertEqual(len(vs["ring_weights"]), 9)

        # Micro-reacciones sin LLM
        self.assertEqual(select_micro_expression("¡Qué locura tan increíble!")["intent"], "sorpresa")
        self.assertEqual(select_micro_expression("jaja qué buen chiste")["intent"], "humor")
        self.assertEqual(select_micro_expression("¿Por qué ocurre ese fenómeno curioso?")["intent"], "curiosidad")
        self.assertEqual(select_micro_expression("", event_kind="high_five")["intent"], "high_five")
        self.assertEqual(select_micro_expression("", event_kind="interrupted")["intent"], "interrumpido")

        # Perfil de hardware compatible con portátil / RPi5
        hw = detect_hardware_profile()
        self.assertIn(hw["profile"], {"rpi5", "embedded", "balanced", "desktop"})

        # Endpoints FastAPI `/api/cognitive/architecture` y `/api/cognitive/turn-profile`
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            r = client.get("/api/cognitive/architecture")
            self.assertEqual(r.status_code, 200)
            data = r.json()
            self.assertTrue(data["ok"])
            self.assertIn("A_reflex", data["layers"])
            self.assertIn("B_realtime", data["layers"])
            self.assertIn("C_scientific", data["layers"])
            self.assertEqual(len(data["supported_languages"]), 7)
            self.assertEqual(len(data["expressive_states"]), 10)

            r2 = client.post("/api/cognitive/turn-profile", json={"profile": "classroom_4s"})
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["profile"], "classroom_4s")

            r3 = client.post("/api/cognitive/turn-profile", json={"profile": "auto"})
            self.assertEqual(r3.status_code, 200)
            self.assertEqual(r3.json()["profile"], "auto")


if __name__ == "__main__":
    unittest.main()
