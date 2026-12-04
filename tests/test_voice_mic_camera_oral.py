"""End-to-end verification of voice clarity, mic VAD/Whisper STT, camera vision scene-swap, and display-vs-oral separation."""
from __future__ import annotations

import asyncio
import base64
import io
import unittest
import wave
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.cognitive.channel_guard import MessageChannel
from app.cognitive.commands import detect_ambiguous_stt_request, parse_voice_command, suggest_astro_candidates
from app.cognitive.communication import extract_natural_narration_from_visual
from app.cognitive.usse import NarrationMode, usse
from app.main import app
from app.providers import Providers, _whisper_local, sanitize_stt_transcript
from app.tts_manager import synthesize_edge_tts, tts_manager
from app.voice import Microphone


def _mp3_to_16k_pcm(mp3_bytes: bytes, gain: float = 1.0) -> bytes:
    data, sr = sf.read(io.BytesIO(mp3_bytes), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if gain != 1.0:
        data = np.clip(data * gain, -1.0, 1.0)
    n16 = max(1, round(len(data) * 16000 / sr))
    arr16 = np.interp(np.linspace(0, 1, n16, endpoint=False), np.linspace(0, 1, len(data), endpoint=False), data)
    return np.clip(arr16 * 32767.0, -32768, 32767).astype("<i2").tobytes()


async def _run_through_vad(pcm: bytes) -> list[bytes]:
    mic = Microphone()
    lead_sil = b"\x00" * (16000 * 2 * 400 // 1000)
    tail_sil = b"\x00" * (16000 * 2 * 2200 // 1000)
    stream = lead_sil + pcm + tail_sil
    segments: list[bytes] = []
    for i in range(0, len(stream) - 1024 + 1, 1024):
        ev, seg = await mic.feed(stream[i:i + 1024])
        if ev == "end" and seg:
            segments.append(seg)
    await mic.vad.cleanup()
    return segments


def _make_scene_jpeg(kind: str) -> bytes:
    img = Image.new("RGB", (640, 480), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    if kind == "red_mug":
        # Escena A: taza roja grande sobre mesa azul
        draw.rectangle([0, 320, 640, 480], fill=(35, 90, 175))
        draw.rectangle([210, 130, 400, 340], fill=(210, 30, 30), outline=(120, 10, 10), width=6)
        draw.arc([375, 165, 455, 295], start=-90, end=90, fill=(210, 30, 30), width=18)
        draw.ellipse([210, 115, 400, 150], fill=(95, 50, 25), outline=(120, 10, 10), width=4)
    elif kind == "green_triangle_book":
        # Escena B: libro verde abierto + triángulo amarillo brillante sobre mesa madera
        draw.rectangle([0, 340, 640, 480], fill=(150, 105, 60))
        draw.polygon([(320, 70), (140, 350), (500, 350)], fill=(245, 210, 20), outline=(40, 40, 40), width=6)
        draw.rectangle([40, 220, 155, 360], fill=(25, 155, 65), outline=(10, 80, 30), width=5)
    elif kind == "black":
        img = Image.new("RGB", (640, 480), color=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


class TestVoiceMicCameraOral(unittest.IsolatedAsyncioTestCase):
    def test_01_display_vs_oral_markdown_symbols_and_links(self):
        md = (
            "## Nebulosa del Corazón\n"
            "- También se conoce como IC 1805\n"
            "- Temperatura mínima: −5 °C\n"
            "- Más datos en [SIMBAD](https://simbad.u-strasbg.fr/simbad/)\n"
        )
        narr = extract_natural_narration_from_visual(md, lang="es")
        res = usse.process(narr, channel=MessageChannel.SPEECH_CONTENT, provider="edge", lang="es", mode=NarrationMode.NATURAL, record_trace=False)
        self.assertTrue(res.passed, res.artifacts_detected)
        spoken = res.speech_text
        low = spoken.lower()
        self.assertIn("la nebulosa del corazón también se conoce como", low)
        self.assertIn("mil ochocientos cinco", low)
        self.assertIn("menos cinco grados celsius", low)
        self.assertIn("simbad", low)
        for forbidden in ("##", "#", "https://", "http://", "[", "]", "(", ")", "almohadilla", "barra", "−"):
            self.assertNotIn(forbidden, low, f"Símbolo prohibido {forbidden!r} en: {spoken!r}")

    def test_02_voice_test_command_and_ambiguity_confirmation(self):
        cmd = parse_voice_command("Prueba de voz")
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd["action"], "voice_test")
        self.assertIn("IC 1805", cmd["display_text"])
        self.assertIn("menos cinco grados Celsius", cmd["reply"])

        amb = detect_ambiguous_stt_request("realiza nebulosa")
        self.assertIsNotNone(amb)
        self.assertIn("?", amb)

        cands = suggest_astro_candidates("nebulosa de natal", limit=3)
        self.assertEqual(len(cands), 3)
        self.assertTrue(all("Nebulosa" in c for c in cands))

    async def test_03_edge_voice_vad_preroll_pause_and_whisper_stt(self):
        # 1. Sintetizar voz nativa masculina clara (es-CL-LorenzoNeural)
        mp3_hola = await synthesize_edge_tts("¿Cómo estás?", voice_name="es-CL-LorenzoNeural", lang="es")
        self.assertGreater(len(mp3_hola), 1000)

        # 2. Simular inicio suave (volumen moderado) a través del VAD real de SERAPH y verificar que NO pierde "¿Cómo"
        pcm_hola = _mp3_to_16k_pcm(mp3_hola, gain=0.45)
        segs_hola = await _run_through_vad(pcm_hola)
        self.assertEqual(len(segs_hola), 1, f"Se esperaba 1 turno para '¿Cómo estás?', obtuvo {len(segs_hola)}")

        if _whisper_local.available():
            async with httpx.AsyncClient() as http:
                prov = Providers(http)
                t_hola = await prov.transcribe(segs_hola[0])
                print(f"\n[STT LIVE] '¿Cómo estás?' (ganancia 0.45) -> {t_hola!r}")
                self.assertIn("cómo", t_hola.lower())
                self.assertIn("estás", t_hola.lower())

                # 3. Frase astronómica que antes Vosk deformaba
                mp3_neb = await synthesize_edge_tts("Busca la nebulosa del Corazón.", voice_name="es-CL-LorenzoNeural", lang="es")
                segs_neb = await _run_through_vad(_mp3_to_16k_pcm(mp3_neb, gain=0.7))
                self.assertEqual(len(segs_neb), 1)
                t_neb = await prov.transcribe(segs_neb[0])
                print(f"[STT LIVE] 'Busca la nebulosa del Corazón.' -> {t_neb!r}")
                self.assertIn("busca", t_neb.lower())
                self.assertIn("nebulosa", t_neb.lower())
                self.assertIn("corazón", t_neb.lower())

                # 4. Pausa breve real de 850 ms en medio de una frase -> NO debe partirse en 2 turnos (stop_secs=1.25)
                mp3_p1 = await synthesize_edge_tts("Explícame cómo calcular", voice_name="es-CL-LorenzoNeural", lang="es")
                mp3_p2 = await synthesize_edge_tts("la derivada de equis al cubo.", voice_name="es-CL-LorenzoNeural", lang="es")

                def _trim_silence(pcm_bytes: bytes, thr: int = 350) -> bytes:
                    arr = np.frombuffer(pcm_bytes, dtype=np.int16)
                    idx = np.where(np.abs(arr) > thr)[0]
                    if len(idx) == 0:
                        return pcm_bytes
                    a = max(0, int(idx[0]) - 800)
                    b = min(len(arr), int(idx[-1]) + 800)
                    return arr[a:b].tobytes()

                p1 = _trim_silence(_mp3_to_16k_pcm(mp3_p1))
                p2 = _trim_silence(_mp3_to_16k_pcm(mp3_p2))
                pause_850 = b"\x00" * (16000 * 2 * 850 // 1000)
                segs_pause = await _run_through_vad(p1 + pause_850 + p2)
                self.assertEqual(len(segs_pause), 1, f"Una pausa real de 850 ms no debe partir el turno (obtuvo {len(segs_pause)})")
                t_pause = await prov.transcribe(segs_pause[0])
                print(f"[STT LIVE PAUSE 850ms] -> {t_pause!r}")
                self.assertIn("derivada", t_pause.lower())

    def test_04_vision_error_guidance_and_scene_swap(self):
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            # 1. Imagen corrupta -> HTTP 422
            r_bad = client.post("/api/vision", files={"image": ("bad.jpg", b"not-jpeg", "image/jpeg")}, data={"question": "¿Qué ves ahora?"})
            self.assertEqual(r_bad.status_code, 422)

            # 2. Fotograma completamente negro -> HTTP 422 con acción concreta
            r_black = client.post("/api/vision", files={"image": ("black.jpg", _make_scene_jpeg("black"), "image/jpeg")}, data={"question": "¿Qué ves ahora?"})
            self.assertEqual(r_black.status_code, 422)
            self.assertIn("negro", r_black.json()["detail"].lower())

            # 3. Escena A (taza roja sobre mesa azul) -> sustituir por Escena B (triángulo amarillo + libro verde)
            r_a = client.post(
                "/api/vision",
                files={"image": ("scene_a.jpg", _make_scene_jpeg("red_mug"), "image/jpeg")},
                data={"question": "¿Qué ves ahora? Responde en una frase breve nombrando los colores y formas.", "speak": "true"},
            )
            self.assertEqual(r_a.status_code, 200, r_a.text[:200])
            da = r_a.json()
            txt_a = (da.get("speech_text") or "").lower()
            print(f"\n[VISION SCENE A] {da.get('speech_text')}")
            self.assertTrue(any(w in txt_a for w in ("rojo", "roja", "taza", "azul")), f"Escena A inesperada: {txt_a}")
            self.assertIsNotNone(da.get("audio"), "Debe devolver audio sintetizado cuando speak=true")

            r_b = client.post(
                "/api/vision",
                files={"image": ("scene_b.jpg", _make_scene_jpeg("green_triangle_book"), "image/jpeg")},
                data={"question": "¿Qué ves ahora? Responde en una frase breve nombrando los colores y formas.", "speak": "false"},
            )
            self.assertEqual(r_b.status_code, 200, r_b.text[:200])
            db = r_b.json()
            txt_b = (db.get("speech_text") or "").lower()
            print(f"[VISION SCENE B] {db.get('speech_text')}")
            self.assertTrue(any(w in txt_b for w in ("amarill", "triángulo", "triangulo", "verde")), f"Escena B inesperada: {txt_b}")
            self.assertNotEqual(txt_a, txt_b)

    async def test_05_gemini_audio_stt_seraph_vocative_and_hard_math(self):
        # 1. Normalización de vocativos de SERAPH (sin alterar el verbo «será»)
        self.assertEqual(sanitize_stt_transcript("Ok será de nuevo la cámara"), "Ok SERAPH de nuevo la cámara")
        self.assertEqual(sanitize_stt_transcript("Cera, bro, mi amigo"), "SERAPH, bro, mi amigo")
        self.assertEqual(sanitize_stt_transcript("Seraf, pon una función"), "SERAPH, pon una función")
        self.assertEqual(sanitize_stt_transcript("¿Será que podemos estudiar cálculo?"), "¿Será que podemos estudiar cálculo?")

        # 2. Audio real en español colombiano con frase compleja real del usuario a través de Providers.transcribe() (Gemini Audio LLM)
        hard_phrase = (
            "SERAPH, bro, mi amigo, vamos a trabajar con una función la que sea, que sea complicadita, "
            "que no sea la típica de equis al cuadrado ni de equis a la tres, pon la que quieras y analicemos varios puntos, "
            "analicemos cosas como concavidad, puntos de inflexión, tangente, haz los cálculos pero directos, "
            "no te centres tanto en teoría y en monólogos."
        )
        mp3 = await synthesize_edge_tts(hard_phrase, voice_name="es-CO-GonzaloNeural", lang="es")
        pcm = _mp3_to_16k_pcm(mp3, gain=0.8)
        async with httpx.AsyncClient() as http:
            prov = Providers(http)
            transcript = await prov.transcribe(pcm)
            print(f"\n[GEMINI AUDIO STT LIVE] -> {transcript!r}")
            low = transcript.lower()
            self.assertIn("seraph", low)
            self.assertIn("concavidad", low)
            self.assertIn("inflexión", low)
            self.assertIn("tangente", low)
            self.assertIn("función", low)
            self.assertNotIn("con cabidad", low)
            self.assertNotIn("tan cierto", low)

    async def test_06_single_prompt_calculus_lab_multitasking_and_slider_animation(self):
        import json
        import socket
        import tempfile
        import uvicorn
        from unittest.mock import patch
        from websockets.asyncio.client import connect
        from app import config

        prompt = (
            "SERAPH, bro, mi amigo, vamos a trabajar con una función la que sea, que sea complicadita, "
            "que no sea la típica de x al cuadrado ni de x a la 3, pon la que quieras y analicemos varios puntos, "
            "analicemos cosas como concavidad, puntos de inflexión, tangente, haz los cálculos pero directos, "
            "no te centres tanto en teoría y en monólogos."
        )
        with tempfile.TemporaryDirectory() as temp, socket.socket() as port:
            port.bind(("127.0.0.1", 0))
            address = f"127.0.0.1:{port.getsockname()[1]}"
            with patch.object(config, "DATA", Path(temp)):
                server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error", timeout_graceful_shutdown=2))
                srv_task = asyncio.create_task(server.serve(sockets=[port]))
                try:
                    async with asyncio.timeout(45):
                        while not server.started:
                            await asyncio.sleep(0.03)
                        async with connect(f"ws://{address}/ws") as ws:
                            self.assertEqual(json.loads(await ws.recv())["type"], "ready")
                            await ws.send(json.dumps({"type": "text", "seq": 1, "text": prompt, "speak": False}))
                            calc_events = []
                            answer_ev = None
                            while True:
                                ev = json.loads(await ws.recv())
                                if ev.get("type") == "ui_command" and ev.get("action") == "calculus_update":
                                    calc_events.append(ev)
                                if ev.get("type") == "answer":
                                    answer_ev = ev
                                if ev.get("type") == "done":
                                    break
                            self.assertGreaterEqual(len(calc_events), 1, "Debe emitir calculus_update abriendo el Laboratorio")
                            last_calc = calc_events[-1]
                            self.assertTrue(last_calc.get("open_lab", True), "Debe abrir el Laboratorio automáticamente")
                            st = last_calc["payload"]["state"]
                            print(f"\n[CALC LAB LIVE] expr={st['expr']!r} anim={st.get('animation')} tangent={st.get('show_tangent')} crit={st.get('show_critical')} inf={st.get('show_inflection')}")
                            self.assertTrue(st.get("show_critical"), "Debe resaltar puntos críticos")
                            self.assertTrue(st.get("show_inflection"), "Debe resaltar puntos de inflexión")
                            self.assertTrue(st.get("show_tangent"), "Debe activar la recta tangente")
                            self.assertTrue((st.get("animation") or {}).get("active"), "Debe iniciar animación automática del deslizador")
                            self.assertIsNotNone(answer_ev)
                            self.assertFalse(answer_ev.get("open_pedagogy"), "Debe permanecer en el Laboratorio, no en Tarjetas")
                            self.assertTrue((answer_ev.get("validation") or {}).get("verified"), "Debe tener verificación CAS real")
                            spoken = (answer_ev.get("speech_text") or "").lower()
                            print(f"[CALC LAB SPEECH] {answer_ev.get('speech_text')}")
                            self.assertNotIn("calculus.", spoken)
                            self.assertNotIn("appearance.", spoken)
                            self.assertNotIn("ejecutando motor numérico", spoken)
                finally:
                    server.should_exit = True
                    await srv_task

    async def test_07_pause_coalescing_preserves_first_half_and_cancels_overlap(self):
        from app.session import Session

        class _DummyWS:
            def __init__(self):
                self.sent = []

            async def send_json(self, msg):
                self.sent.append(msg)

        class _FakeMic:
            class _FakeVad:
                async def cleanup(self):
                    pass

            def __init__(self, seq):
                self._seq = list(seq)
                self.elapsed_vad = 10.0
                self.vad = self._FakeVad()

            async def feed(self, _data):
                return self._seq.pop(0) if self._seq else ("", b"")

            def discard(self):
                pass

            def flush(self):
                pass

        ws = _DummyWS()
        sess = Session(ws, None, None)
        dispatched_pcms = []

        async def fake_respond(*, text="", pcm=b"", speak=True):
            dispatched_pcms.append(pcm)
            await asyncio.sleep(5.0)  # simula transcripción/LLM en curso antes de hablar audio

        sess.respond = fake_respond  # type: ignore[assignment]
        part1 = b"\x01\x00" * 16000  # 1 s
        part2 = b"\x02\x00" * 16000  # 1 s
        sess.microphone = _FakeMic([
            ("start", b""),
            ("end", part1),
            ("start", b""),  # el usuario sigue hablando tras pausa mientras SERAPH aún no ha emitido audio
            ("end", part2),
        ])
        await sess.audio(b"\x00" * 1024)
        await sess.audio(b"\x00" * 1024)
        # Esperar 0.55 s para que part1 ya esté en vuelo (aún sin audio emitido)
        await asyncio.sleep(0.55)
        self.assertEqual(len(dispatched_pcms), 1)
        # Ahora el usuario continúa su idea antes de que SERAPH hable -> debe cancelar job previo y unir part1 + part2
        await sess.audio(b"\x00" * 1024)
        await sess.audio(b"\x00" * 1024)
        await asyncio.sleep(0.55)
        self.assertEqual(len(dispatched_pcms), 2)
        self.assertGreater(len(dispatched_pcms[-1]), len(part1) + len(part2), "El turno unido debe conservar part1 + silencio + part2")

        # Ahora simular que SERAPH SÍ empezó a hablar audio (_audio_emitted_in_turn=True) -> un nuevo start DEBE cancelar y NO mezclar part1+part2
        sess._audio_emitted_in_turn = True
        part3 = b"\x03\x00" * 8000
        sess.microphone = _FakeMic([("start", b""), ("end", part3)])
        await sess.audio(b"\x00" * 1024)
        self.assertIsNone(sess.job, "Barge-in mientras SERAPH habla debe cancelar el job anterior inmediatamente")
        await sess.audio(b"\x00" * 1024)
        await asyncio.sleep(0.55)
        self.assertEqual(dispatched_pcms[-1], part3, "Tras interrumpir habla activa, no debe concatenar audio del turno anterior")
        await sess.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
