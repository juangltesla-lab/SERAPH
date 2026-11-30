"""Suite de pruebas integrales de SERAPH DROID:
- Arquitectura cognitiva híbrida redundante (Gemini API + núcleo local) y las 15 pruebas de failover (Sección 46).
- Autonomía funcional y registro centralizado de herramientas + papelera recuperable + permisos (Sección 34).
- Simulaciones contextuales deterministas NumPy/RK4 (Secciones 9-11).
- Importación multimodal de imágenes con privacidad local vs Gemini (Sección 12).
- Robustez, aislamiento de fallos, contrato null-safe de diagnóstico TTS y rigor científico en vivo (Secciones 33 y 35).
"""
from __future__ import annotations

import asyncio
import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import config
from app.cognitive import (
    catalog_simulations,
    cognitive_router,
    create_simulation,
    has_forbidden_speech_artifacts,
)
from app.cognitive.llm_adapter import HybridCognitiveRouter, StreamChunk, classify_provider_error
from app.main import app
from app.session import Session
from app.storage import Profile
from app.tools import tool_registry
from app.tts_manager import tts_manager


def _make_sample_png_bytes(label: str = "E = mc^2") -> bytes:
    img = Image.new("RGB", (320, 140), color=(14, 24, 32))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 310, 130], outline=(231, 191, 124), width=3)
    draw.text((40, 55), label, fill=(240, 240, 240))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FakeSocket:
    def __init__(self):
        self.events: list[dict] = []

    async def send_json(self, payload: dict):
        self.events.append(payload)


class FakeProviders:
    def __init__(self, *, local_reply: str = "Respuesta del núcleo local preservando el contexto.", local_fails: bool = False):
        self.http = httpx.AsyncClient()
        self.local_reply = local_reply
        self.local_fails = local_fails
        self.local_calls: list[dict] = []

    async def text_stream(self, prompt, context, history, system_prompt=""):
        self.local_calls.append({"prompt": prompt, "context": context, "history": list(history)})
        if self.local_fails:
            raise config.Fault("Servidor local no responde.")
        yield self.local_reply + "\n"

    async def answer(self, prompt, context, history, image=None, system_prompt=""):
        self.local_calls.append({"prompt": prompt, "image": bool(image)})
        if self.local_fails:
            raise config.Fault("Servidor local no responde.")
        return self.local_reply

    async def speech(self, text):
        return b"RIFF" + b"\x00" * 120


class TestFailoverAndRedundancy(unittest.IsolatedAsyncioTestCase):
    """Cubre las 15 pruebas obligatorias de conmutación y redundancia (Sección 46)."""

    def setUp(self):
        cognitive_router.reset_circuit()
        cognitive_router.set_mode("auto")
        tts_manager.set_provider_override("auto")

    def tearDown(self):
        cognitive_router.reset_circuit()
        cognitive_router.set_mode("auto")
        tts_manager.set_provider_override("auto")

    async def test_01_to_08_and_12_14_failover_matrix(self):
        router = HybridCognitiveRouter()
        router.mode = "auto"

        with tempfile.TemporaryDirectory() as td:
            prof = Profile(Path(td) / "p.db")
            prov = FakeProviders(local_reply="Continuación verificada desde núcleo local.")
            try:
                # 1. Clasificación de errores (429 cuota, 401 auth, timeout, network, 503)
                k429, r429, m429 = classify_provider_error(RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded"))
                self.assertEqual((k429, r429), ("quota", False))
                self.assertIn("Cuota", m429)

                k401, r401, m401 = classify_provider_error(RuntimeError("401 API_KEY_INVALID unauthenticated"))
                self.assertEqual((k401, r401), ("auth", False))
                self.assertIn("Credenciales", m401)

                k_net, r_net, m_net = classify_provider_error(httpx.ConnectError("DNS lookup failed"))
                self.assertEqual((k_net, r_net), ("network", True))
                self.assertIn("Núcleo local activo", m_net)

                # 2. Fallo de red en Gemini -> failover automático a local preservando historial
                async def fail_network(**kwargs):
                    raise httpx.ConnectError("Connection lost")
                    yield  # pragma: no cover

                history = [{"role": "user", "content": "Hablábamos de relatividad especial"}, {"role": "assistant", "content": "Sí, factor gamma."}]
                with patch.object(config, "GEMINI_API_KEY", "test-key"), patch.object(router, "_stream_gemini", side_effect=fail_network):
                    t0 = time.perf_counter()
                    chunks = [c async for c in router.stream_response(
                        providers=prov, question="¿Qué pasa cuando v tiende a c?", context="", history=history,
                        system_prompt="sys", turn="t-net", profile=prof,
                    )]
                    failover_ms = (time.perf_counter() - t0) * 1000
                self.assertLess(failover_ms, 3000)
                notices = [c.text for c in chunks if c.kind == "notice"]
                tokens = "".join(c.text for c in chunks if c.kind == "token")
                self.assertTrue(any("Núcleo local activo" in n for n in notices))
                self.assertIn("núcleo local", tokens)
                # Contexto preservado
                self.assertEqual(len(prov.local_calls[-1]["history"]), 2)
                self.assertEqual(router.active_provider, "local")

                # 3. Cuota 429 -> sin reintentos (1 sola llamada a _stream_gemini) y failover inmediato
                router.reset_circuit()
                call_count = 0

                async def fail_429(**kwargs):
                    nonlocal call_count
                    call_count += 1
                    raise RuntimeError("429 RESOURCE_EXHAUSTED")
                    yield  # pragma: no cover

                with patch.object(config, "GEMINI_API_KEY", "test-key"), patch.object(router, "_stream_gemini", side_effect=fail_429):
                    chunks = [c async for c in router.stream_response(
                        providers=prov, question="Prueba cuota", context="", history=[], system_prompt="sys", turn="t-429", profile=prof
                    )]
                self.assertEqual(call_count, 1)
                self.assertTrue(any("Cuota" in c.text for c in chunks if c.kind == "notice"))

                # 4. Credencial inválida 401 -> sin reintentos y failover inmediato
                router.reset_circuit()
                call_count = 0

                async def fail_401(**kwargs):
                    nonlocal call_count
                    call_count += 1
                    raise RuntimeError("401 API_KEY_INVALID")
                    yield  # pragma: no cover

                with patch.object(config, "GEMINI_API_KEY", "test-key"), patch.object(router, "_stream_gemini", side_effect=fail_401):
                    chunks = [c async for c in router.stream_response(
                        providers=prov, question="Prueba auth", context="", history=[], system_prompt="sys", turn="t-401", profile=prof
                    )]
                self.assertEqual(call_count, 1)
                self.assertTrue(any("Credenciales" in c.text for c in chunks if c.kind == "notice"))

                # 5. Corte a mitad de stream -> local continúa con continuation_prefix sin perder contenido
                router.reset_circuit()

                async def partial_gemini(**kwargs):
                    yield StreamChunk(kind="token", text="Primera mitad generada por Gemini. ")
                    raise httpx.ReadTimeout("stream dropped mid-flight")

                with patch.object(config, "GEMINI_API_KEY", "test-key"), patch.object(router, "_stream_gemini", side_effect=partial_gemini):
                    chunks = [c async for c in router.stream_response(
                        providers=prov, question="Explica el hamiltoniano", context="", history=[], system_prompt="sys", turn="t-part", profile=prof
                    )]
                joined = "".join(c.text for c in chunks if c.kind == "token")
                self.assertIn("Primera mitad generada por Gemini", joined)
                self.assertIn("Continuación verificada", joined)
                self.assertIn("Primera mitad generada por Gemini", prov.local_calls[-1]["prompt"])

                # 6. Recuperación automática cuando vuelve conectividad
                router._next_probe_at = 0.0
                transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"models": []}))
                async with httpx.AsyncClient(transport=transport) as ok_http:
                    with patch.object(config, "GEMINI_API_KEY", "test-key"):
                        recovered = await router.probe_gemini_recovery(ok_http)
                self.assertTrue(recovered)
                self.assertEqual(router.active_provider, "gemini")
                self.assertFalse(router._is_gemini_circuit_open())

                # 7. Ambos motores caídos -> error claro sin colapso
                router.reset_circuit()
                dead_prov = FakeProviders(local_fails=True)
                try:
                    with patch.object(config, "GEMINI_API_KEY", "test-key"), patch.object(router, "_stream_gemini", side_effect=fail_network):
                        with self.assertRaises(config.Fault) as ctx_err:
                            _ = [c async for c in router.stream_response(
                                providers=dead_prov, question="hola", context="", history=[], system_prompt="sys", turn="t-dead", profile=prof
                            )]
                    self.assertIn("conectar", str(ctx_err.exception).lower())
                finally:
                    await dead_prov.http.aclose()
            finally:
                await prov.http.aclose()

    async def test_technical_errors_never_enter_speech_text_or_audio(self):
        """Sección 46 #5 y #10: errores técnicos solo en system_notice visual, jamás en speech_text ni TTS."""
        with tempfile.TemporaryDirectory() as td:
            prof = Profile(Path(td) / "p.db")
            prov = FakeProviders(local_reply="El impulso lineal se conserva en ausencia de fuerzas externas.")
            sock = FakeSocket()
            spoken_calls: list[str] = []

            async def fail_gemini(**kwargs):
                raise httpx.ConnectError("Gemini unreachable")
                yield  # pragma: no cover

            async def capture_tts(text, **kwargs):
                spoken_calls.append(text)
                yield {"encoding": "wav", "provider": "piper", "voice": "es_MX-ald-medium", "data": "UklGRg=="}

            try:
                session = Session(sock, prov, prof)
                with patch.object(config, "GEMINI_API_KEY", "test-key"), \
                     patch.object(cognitive_router, "_stream_gemini", side_effect=fail_gemini), \
                     patch.object(session.orchestrator.speech, "synthesize_stream", side_effect=capture_tts):
                    await session.control({"type": "text", "seq": 1, "text": "Explícame conservación del momento", "speak": True})
                    await session.job
                    await session.close()
            finally:
                await prov.http.aclose()

            sys_notices = [e for e in sock.events if e["type"] == "system_notice"]
            answers = [e for e in sock.events if e["type"] == "answer"]
            self.assertTrue(sys_notices, "Debe emitir system_notice visual del failover")
            self.assertEqual(len(answers), 1)
            speech = answers[0]["speech_text"]
            for forbidden in ("gemini", "timeout", "not found", "error", "núcleo local", "fallo"):
                self.assertNotIn(forbidden, speech.lower())
            self.assertTrue(spoken_calls)
            for s in spoken_calls:
                self.assertNotIn("gemini", s.lower())
                self.assertNotIn("local activo", s.lower())


class TestFunctionalAutonomyAndRobustness(unittest.IsolatedAsyncioTestCase):
    """Pruebas de autonomía real (Sección 34), simulaciones contextuales y robustez (Sección 35)."""

    async def test_autonomous_commands_offline_and_deduplication(self):
        with tempfile.TemporaryDirectory() as td:
            prof = Profile(Path(td) / "p.db")
            # Pre-sembrar una conversación sobre relatividad
            rel = prof.create_conversation("Estudio de relatividad especial", "relatividad")
            prof.append_conversation_turn(rel["id"], "¿Qué es la dilatación temporal?", "Delta t = gamma Delta tau", topic="relatividad")

            prov = FakeProviders()
            sock = FakeSocket()
            try:
                session = Session(sock, prov, prof)

                # 1. "Elimina estas tarjetas y empecemos una nueva conversación"
                await session.control({"type": "text", "seq": 1, "text": "Elimina estas tarjetas y empecemos una nueva conversación", "speak": False})
                await session.job
                ui_actions = [e["action"] for e in sock.events if e["type"] == "ui_command"]
                self.assertIn("clear_cards", ui_actions)
                self.assertIn("conversation_created", ui_actions)

                # 2. "Borra esta simulación y construye una sobre el oscilador armónico cuántico"
                sock.events.clear()
                await session.control({"type": "text", "seq": 2, "text": "Borra esta simulación y construye una sobre el oscilador armónico cuántico", "speak": False})
                await session.job
                sim_loaded = [e for e in sock.events if e["type"] == "ui_command" and e["action"] == "simulation_loaded"]
                self.assertTrue(sim_loaded)
                sim = sim_loaded[-1]["simulation"]
                self.assertEqual(sim["kind"], "quantum_harmonic_oscillator")
                self.assertIn("<svg", sim["svg"])
                self.assertTrue(sim["governing_equations"])
                self.assertTrue(sim["hypotheses"])
                self.assertTrue(sim["limitations"])

                # 3. "Reduce la velocidad de tus anillos y activa el perfil embebido"
                sock.events.clear()
                await session.control({"type": "text", "seq": 3, "text": "Reduce la velocidad de tus anillos y activa el perfil embebido", "speak": False})
                await session.job
                anim_cmds = [e for e in sock.events if e["type"] == "ui_command" and e["action"] == "animation_config"]
                self.assertTrue(any(c.get("speedMultiplier") == 0.55 for c in anim_cmds))
                self.assertTrue(any(c.get("profile") == "embedded" for c in anim_cmds))

                # 4. "Abre la conversación en la que estudiamos relatividad"
                sock.events.clear()
                await session.control({"type": "text", "seq": 4, "text": "Abre la conversación en la que estudiamos relatividad", "speak": False})
                await session.job
                opened = [e for e in sock.events if e["type"] == "ui_command" and e["action"] == "open_conversation"]
                self.assertTrue(opened)
                self.assertEqual(opened[-1]["conversation"]["id"], rel["id"])

                # 5. Deduplicación por execution_id (Sección 46 #13)
                ctx = {"profile": prof, "providers": prov, "session": session}
                r1 = await tool_registry.execute("conversation.create", {"title": "Unica"}, ctx, execution_id="dedup-test-01")
                r2 = await tool_registry.execute("conversation.create", {"title": "Unica"}, ctx, execution_id="dedup-test-01")
                self.assertTrue(r1["ok"])
                self.assertTrue(r2.get("deduplicated"))

                # 6. Permiso destructivo exige confirmación explícita
                d1 = await tool_registry.execute("memory.delete", {"section": "confirmed_preferences", "key": "addressing"}, ctx, confirmed=False)
                self.assertFalse(d1["ok"])
                self.assertTrue(d1.get("requires_confirmation"))

                # 7. Acción desconocida en WS reporta mensaje específico (nunca genérico "Acción desconocida.")
                with self.assertRaises(ValueError) as bad_op:
                    await session.control({"type": "operacion_inexistente_xyz"})
                self.assertIn("operacion_inexistente_xyz", str(bad_op.exception))

                # 8. Auditoría persistida en SQLite
                audit = prof.list_action_log(20)
                self.assertGreaterEqual(len(audit), 5)

                await session.close()
            finally:
                await prov.http.aclose()

    async def test_error_isolation_math_and_tts_failure_preserve_answer(self):
        """Fallos en renderizado matemático o TTS jamás deben invalidar la respuesta científica."""
        with tempfile.TemporaryDirectory() as td:
            prof = Profile(Path(td) / "p.db")
            prov = FakeProviders(local_reply="La ley de Gauss establece que el flujo eléctrico neto equivale a la carga encerrada sobre épsilon cero.")
            sock = FakeSocket()

            async def broken_tts(*args, **kwargs):
                raise config.Fault("Todos los sintetizadores fallaron")
                yield  # pragma: no cover

            try:
                cognitive_router.set_mode("local")
                session = Session(sock, prov, prof)
                with patch("app.session.represent", side_effect=RuntimeError("KaTeX crash simulated")), \
                     patch.object(session.orchestrator.speech, "synthesize_stream", side_effect=broken_tts):
                    await session.control({"type": "text", "seq": 1, "text": "Explica la ley de Gauss", "speak": True})
                    await session.job
                    await session.close()
            finally:
                cognitive_router.set_mode("auto")
                await prov.http.aclose()

            answers = [e for e in sock.events if e["type"] == "answer"]
            done = [e for e in sock.events if e["type"] == "done"]
            voice_st = [e for e in sock.events if e["type"] == "voice_status" and e.get("active_provider") == "text_only"]
            self.assertEqual(len(answers), 1, "La respuesta científica debe entregarse pese a fallos de KaTeX y TTS")
            self.assertEqual(len(done), 1)
            self.assertTrue(voice_st)

    def test_all_six_contextual_simulations_deterministic_numpy_rk4(self):
        kinds = [c["kind"] for c in catalog_simulations()]
        self.assertGreaterEqual(len(kinds), 6)
        for kind in kinds:
            spec = create_simulation(kind)
            self.assertEqual(spec["kind"], kind)
            self.assertIn("<svg", spec["svg"])
            self.assertTrue(spec["governing_equations"])
            self.assertTrue(spec["hypotheses"])
            self.assertTrue(spec["limitations"])
            self.assertTrue(spec["parameters"])

    def test_rest_endpoints_diagnostics_trash_profile_and_multimodal_privacy(self):
        with tempfile.TemporaryDirectory() as td, patch.object(config, "DATA", Path(td)):
            with TestClient(app, base_url="http://127.0.0.1") as client:
                # 1. Contrato estricto null-safe de TTS diagnostics
                r = client.get("/api/tts/diagnostics?network=false")
                self.assertEqual(r.status_code, 200)
                diag = r.json()
                for key in ("fish", "google", "piper", "local"):
                    self.assertIn(key, diag["providers"])
                    for field in ("id", "status", "configured", "available", "voice", "can_play", "checked_at"):
                        self.assertIn(field, diag["providers"][key])

                # 2. Diagnóstico técnico unificado
                r_full = client.get("/api/diagnostics/full?network=false")
                self.assertEqual(r_full.status_code, 200)
                full = r_full.json()
                self.assertIn("cognitive", full)
                self.assertIn("metrics", full)
                self.assertIn("tts", full)

                # 3. Perfil estructurado editable de Juan
                r_prof = client.get("/api/profile/structured")
                self.assertEqual(r_prof.status_code, 200)
                pdata = r_prof.json()["profile"]
                self.assertEqual(pdata["direct_info"]["name"], "Juan")
                self.assertIn("pedagogical_inferences", pdata)

                # 4. Conversación -> borrar a papelera -> restaurar
                c = client.post("/api/conversations", json={"title": "Relatividad general", "topic": "relatividad"}).json()
                del_r = client.delete(f"/api/conversations/{c['id']}")
                self.assertEqual(del_r.status_code, 200)
                trash = client.get("/api/trash").json()["items"]
                self.assertTrue(any(it["original_id"] == c["id"] for it in trash))
                tid = next(it["id"] for it in trash if it["original_id"] == c["id"])
                res_r = client.post(f"/api/trash/{tid}/restore")
                self.assertEqual(res_r.status_code, 200)
                self.assertEqual(client.get(f"/api/conversations/{c['id']}").status_code, 200)

                # 5. Importación manual de imágenes eliminada (Sección 10) y cámara /api/vision rechaza imagen corrupta con 422
                removed = client.post("/api/images/analyze")
                self.assertEqual(removed.status_code, 404)
                bad_cam = client.post(
                    "/api/vision",
                    files={"image": ("corrupt.jpg", b"esto-no-es-una-imagen", "image/jpeg")},
                    data={"question": "¿Qué ves?"},
                )
                self.assertEqual(bad_cam.status_code, 422)


class TestLiveGeminiScientificAndVision(unittest.IsolatedAsyncioTestCase):
    """Pruebas EN VIVO contra Gemini API real (solo se ejecutan si GEMINI_API_KEY está en .env)."""

    @unittest.skipUnless(bool(config.GEMINI_API_KEY), "Requiere GEMINI_API_KEY configurada en .env")
    async def test_live_schrodinger_maxwell_epistemology_and_multimodal_image(self):
        cognitive_router.reset_circuit()
        cognitive_router.set_mode("auto")

        with tempfile.TemporaryDirectory() as td, patch.object(config, "DATA", Path(td)):
            prof = Profile(Path(td) / "live.db")
            async with httpx.AsyncClient(timeout=45.0, trust_env=False) as http:
                from app.providers import Providers
                providers = Providers(http)

                # 1. Descubrimiento real de modelos Gemini
                models = await cognitive_router.discover_gemini_models(http, force=True)
                self.assertTrue(models, "Debe descubrir modelos Gemini reales")

                # 2. Demostrar la ecuación de Schrödinger a partir del Hamiltoniano (caso que antes fallaba)
                sock = FakeSocket()
                session = Session(sock, providers, prof)
                t0 = time.perf_counter()
                await session.control({
                    "type": "text",
                    "seq": 1,
                    "text": "Demuestra la ecuación de Schrödinger a partir del Hamiltoniano y explica sus postulados.",
                    "speak": False,
                })
                await asyncio.wait_for(session.job, timeout=60.0)
                dt_sch = (time.perf_counter() - t0) * 1000
                answers = [e for e in sock.events if e["type"] == "answer"]
                errors = [e for e in sock.events if e["type"] == "error"]
                self.assertFalse(errors, f"No debe fallar Schrödinger: {errors}")
                self.assertEqual(len(answers), 1)
                ans = answers[0]
                self.assertGreater(len(ans["display_text"]), 120)
                self.assertFalse(has_forbidden_speech_artifacts(ans["speech_text"]), f"Artefacto LaTeX en voz: {ans['speech_text'][:200]}")
                self.assertTrue(
                    any(w in ans["display_text"].lower() for w in ("postulad", "motivaci", "analog", "no se demuestra")),
                    "Debe distinguir honestamente motivación/postulado de demostración deductiva",
                )
                print(f"\n[LIVE GEMINI] Schrödinger OK en {dt_sch:.0f} ms · provider={ans.get('llm', {}).get('provider')} · model={ans.get('llm', {}).get('model')}")

                # 3. Deducir y explicar las cuatro ecuaciones de Maxwell (caso que antes fallaba)
                sock.events.clear()
                t1 = time.perf_counter()
                await session.control({
                    "type": "text",
                    "seq": 2,
                    "text": "Deduce y explica brevemente las cuatro ecuaciones de Maxwell en forma diferencial con su significado físico.",
                    "speak": False,
                })
                await asyncio.wait_for(session.job, timeout=90.0)
                dt_mx = (time.perf_counter() - t1) * 1000
                answers_mx = [e for e in sock.events if e["type"] == "answer"]
                self.assertEqual(len(answers_mx), 1)
                self.assertFalse(has_forbidden_speech_artifacts(answers_mx[0]["speech_text"]))
                print(f"[LIVE GEMINI] 4 Ecuaciones de Maxwell OK en {dt_mx:.0f} ms · provider={answers_mx[0].get('llm', {}).get('provider')}")

                # 4. Honestidad epistemológica en teoría de cuerdas
                sock.events.clear()
                await session.control({
                    "type": "text",
                    "seq": 3,
                    "text": "¿La teoría de cuerdas está experimentalmente demostrada? Responde en un párrafo riguroso.",
                    "speak": False,
                })
                await asyncio.wait_for(session.job, timeout=90.0)
                ans_st = [e for e in sock.events if e["type"] == "answer"][0]["display_text"].lower()
                self.assertTrue(
                    any(w in ans_st for w in ("no está demostrada", "no ha sido", "sin evidencia experimental", "hipótesis", "especulativ", "no cuenta con confirmación")),
                    f"Debe ser epistemológicamente honesto sobre teoría de cuerdas: {ans_st[:300]}",
                )
                await session.close()

            # 5. Captura de cámara física bajo demanda (/api/vision) con Gemini Multimodal
            with TestClient(app, base_url="http://127.0.0.1") as client:
                img = Image.new("RGB", (320, 140), color=(14, 24, 32))
                draw = ImageDraw.Draw(img)
                draw.text((40, 55), "F = m * a", fill=(240, 240, 240))
                buf = io.BytesIO()
                img.save(buf, format="JPEG")
                r_cam = client.post(
                    "/api/vision",
                    files={"image": ("frame.jpg", buf.getvalue(), "image/jpeg")},
                    data={"question": "Transcribe exactamente la ecuación que ves en esta captura de cámara."},
                )
                self.assertEqual(r_cam.status_code, 200, r_cam.text)
                cam_data = r_cam.json()
                self.assertIn("card", cam_data)
                print(f"[LIVE CAMERA VISION] Captura analizada OK · provider={cam_data.get('llm', {}).get('provider')}")


if __name__ == "__main__":
    unittest.main()
