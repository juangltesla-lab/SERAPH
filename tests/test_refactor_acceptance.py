"""Pruebas obligatorias de aceptación (Sección 16) de la refactorización cognitiva y laboratorio universal."""
from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import config
from app.blocks import build_semantic_cards, extract_viz_block, split_speech_segments
from app.cognitive import (
    compile_visualization_spec,
    detect_language,
    has_forbidden_speech_artifacts,
    infer_dynamic_viz_from_question,
    validate_speech_text,
)
from app.cognitive.pedagogy import classify_pedagogy
from app.cognitive.viz_engine import safe_eval_array
from app.main import app
from app.session import Session
from app.storage import Profile
from app.tts_manager import tts_manager


class FakeSocket:
    def __init__(self):
        self.events: list[dict] = []

    async def send_json(self, payload: dict):
        self.events.append(payload)


class ScriptedProviders:
    def __init__(self, reply: str):
        self.reply = reply

    async def text_stream(self, prompt, context, history, system_prompt=""):
        for chunk in [self.reply[i:i + 80] for i in range(0, len(self.reply), 80)]:
            yield chunk

    async def speech(self, text):
        return b"RIFF" + b"\x00" * 120


class TestRefactorAcceptance(unittest.IsolatedAsyncioTestCase):
    def test_01_natural_conversation_vision_mission_no_cards_no_cas(self):
        """Sección 16.1: «¿Cuál es nuestra visión y nuestra misión?» -> 0 tarjetas, sin CAS."""
        plan = classify_pedagogy("¿Cuál es nuestra visión y nuestra misión?")
        self.assertIn("discusion_proyecto", plan.intents)
        self.assertFalse(plan.needs_cards)
        self.assertFalse(plan.needs_cas)
        self.assertFalse(plan.needs_lab)
        self.assertTrue(plan.needs_project_context)
        self.assertEqual(build_semantic_cards("Nuestra misión es unir física teórica y robótica.", needs_cards=plan.needs_cards), [])

    def test_02_programming_zip_rar_verbal_regression(self):
        """Sección 16.2 y 15: programación .zip/.rar, variable N != 'norte', snake_case sin 'sub'."""
        plan = classify_pedagogy("Escribe un algoritmo en Python que cuente archivos terminados en .zip y .rar")
        self.assertIn("programacion", plan.intents)
        self.assertTrue(plan.is_code)
        self.assertFalse(plan.needs_cas)

        sample = (
            "Recorremos los N archivos del directorio usando `zip_count` y `rar_count` con la variable N y el índice `i`. "
            "Los archivos `.zip` y `.rar` se cuentan en complejidad O(N).\n\n"
            "```python\nfrom pathlib import Path\nfor i, p in enumerate(Path('.').iterdir()):\n    pass\n```"
        )
        spoken, rem = validate_speech_text(sample, context_mode="code", lang="es")
        self.assertEqual(rem, [])
        self.assertNotIn("norte", spoken.lower())
        self.assertNotIn("zip sub count", spoken.lower())
        self.assertIn("punto zip", spoken.lower())
        self.assertIn("punto rar", spoken.lower())
        self.assertIn("ene archivos", spoken.lower())
        self.assertIn("o de ene", spoken.lower())
        self.assertNotIn("```", spoken)
        self.assertNotIn("enumerate", spoken)

        cards = build_semantic_cards(sample, needs_cards=True, is_code=True)
        self.assertGreaterEqual(len(cards), 1)
        self.assertLessEqual(len(cards), 2)

    def test_03_vector_calculus_paraboloid_cylinder_semantic_cards_and_3d(self):
        """Sección 16.3: parametrizar intersección paraboloide + cilindro -> tarjetas agrupadas (nunca 45) + 3D."""
        q = "Parametriza la intersección entre el paraboloide z = x² + y² y el cilindro x² + y² = 4"
        plan = classify_pedagogy(q)
        self.assertTrue(plan.needs_cards)
        self.assertTrue(plan.needs_lab)

        viz = infer_dynamic_viz_from_question(q)
        self.assertIsNotNone(viz)
        self.assertEqual(viz["viz_type"], "scene_3d")
        self.assertEqual(len(viz["scene_3d"]["surfaces"]), 2)
        self.assertEqual(len(viz["scene_3d"]["curves"]), 1)
        self.assertEqual(len(viz["scene_3d"]["planes"]), 1)
        # Verificar que todos los puntos de la curva satisfacen x^2 + y^2 = 4 y z = 4
        for x, y, z in viz["scene_3d"]["curves"][0]["points"]:
            self.assertAlmostEqual(x * x + y * y, 4.0, places=2)
            self.assertAlmostEqual(z, 4.0, places=2)

        # Verificar que fragmentos cortos como "O bien:" se fusionan y NO crean 45 tarjetas
        md = (
            "### Planteamiento\nTenemos \\(S_1: z = x^2+y^2\\) y \\(S_2: x^2+y^2=4\\).\n\n"
            "### O bien\nO bien:\n\n"
            "### Parametrización\nUsando coordenadas cilíndricas \\(x = 2\\cos t, y = 2\\sin t, z = 4\\) con \\(t \\in [0, 2\\pi]\\).\n\n"
            "### Resultado\n\\[\\mathbf{r}(t) = (2\\cos t, 2\\sin t, 4)\\]"
        )
        cards = build_semantic_cards(md, needs_cards=True)
        self.assertGreaterEqual(len(cards), 2)
        self.assertLessEqual(len(cards), 4)
        self.assertFalse(any(c["content"].strip().lower() == "o bien:" for c in cards))

    def test_04_non_preprogrammed_sphere_plane_and_safe_ast_security(self):
        """Sección 16.4: intersección esfera + plano desplazado + evaluador AST bloquea código arbitrario."""
        viz = infer_dynamic_viz_from_question("Representa la intersección de una esfera x^2+y^2+z^2=9 y un plano desplazado z = 1.5")
        self.assertIsNotNone(viz)
        self.assertEqual(viz["viz_type"], "scene_3d")
        # Radio esperado sqrt(9 - 2.25) = sqrt(6.75) ≈ 2.598
        for x, y, z in viz["scene_3d"]["curves"][0]["points"]:
            self.assertAlmostEqual(x * x + y * y + z * z, 9.0, places=1)
            self.assertAlmostEqual(z, 1.5, places=2)

        # Compilación directa de un motor 1D y EDO RK4
        f1 = compile_visualization_spec({"engine": "function_1d", "title": "Sinc", "x_range": [-6, 6], "functions": [{"label": "sin(x)/x", "expr": "sin(x)/x"}]})
        self.assertIn("<svg", f1["svg"])
        ode = compile_visualization_spec({"engine": "ode_system", "title": "Oscilador", "t_range": [0, 5], "state_names": ["x", "v"], "y0": [1.0, 0.0], "rhs": ["v", "-x"]})
        self.assertIn("<svg", ode["svg"])

        # Seguridad AST: prohibido eval/exec/__import__
        with self.assertRaises(ValueError):
            safe_eval_array("__import__('os').system('echo hi')", {"x": 1.0})

    def test_05_multilingual_detection_and_voice_compatibility(self):
        """Sección 16.5: español, inglés y francés detectados correctamente y voz compatible."""
        self.assertEqual(detect_language("Explícame cómo funciona el efecto fotoeléctrico"), "es")
        self.assertEqual(detect_language("Explain how the photoelectric effect works in physics"), "en")
        self.assertEqual(detect_language("Bonjour SERAPH, peux-tu expliquer pourquoi le ciel est bleu ?"), "fr")
        self.assertEqual(tts_manager.google_voice_for_lang("es"), "es-US-Chirp3-HD-Charon")
        self.assertEqual(tts_manager.google_voice_for_lang("en"), "en-US-Chirp3-HD-Charon")
        self.assertEqual(tts_manager.google_voice_for_lang("fr"), "fr-FR-Chirp3-HD-Charon")

    async def test_06_07_midstream_fish_recovery_and_subtitle_segments(self):
        """Sección 16.6 y 16.7: fallo de Fish a mitad de explicación + subtítulos sincronizados por segmento."""
        long_reply = (
            "La primera ley de la termodinámica expresa la conservación de la energía en cualquier sistema físico. "
            "Cuando un gas absorbe calor, parte se convierte en energía interna y parte en trabajo mecánico. "
            "Este balance energético permite analizar motores térmicos, bombas de calor y procesos atmosféricos."
        )
        segs = split_speech_segments(long_reply, max_chars=120)
        self.assertGreaterEqual(len(segs), 2)

        with tempfile.TemporaryDirectory() as td:
            prof = Profile(Path(td) / "p.db")
            sock = FakeSocket()
            prov = ScriptedProviders(long_reply)
            session = Session(sock, prov, prof)

            call_idx = 0

            async def flaky_fish_then_piper(text, *, lang="es", **kwargs):
                nonlocal call_idx
                call_idx += 1
                if call_idx == 1:
                    # Simular fallo de Fish a mitad del primer segmento
                    f = config.Fault("Fish Audio interrumpido a mitad de stream")
                    f.mid_stream = True
                    raise f
                yield {
                    "encoding": "file",
                    "provider": "piper",
                    "voice": "es_MX-ald-medium",
                    "data": "UklGRg==",
                    "segment_id": f"seg-{call_idx}",
                    "segment_text": text,
                    "segment_order": call_idx,
                    "segment_total": 3,
                    "prev_segment_id": f"seg-{call_idx - 1}",
                    "next_segment_id": "",
                    "language": lang,
                }

            with patch.object(session.orchestrator.speech, "synthesize_stream", side_effect=flaky_fish_then_piper):
                # Enviar 2 segmentos a la cola para verificar que el fallo mid_stream en el 1 no mata el 2
                q = asyncio.Queue()
                q.put_nowait({"id": "s1", "spoken": segs[0], "brief": segs[0], "warning": ""})
                q.put_nowait({"id": "s2", "spoken": segs[1], "brief": segs[1], "warning": ""})
                q.put_nowait(None)
                await session.speak_steps(q, "resp1", True)
                await session.close()

            audios = [e for e in sock.events if e["type"] == "audio"]
            notices = [e for e in sock.events if e["type"] == "system_notice"]
            self.assertTrue(notices, "Debe notificar visualmente la recuperación tras corte de Fish")
            self.assertTrue(audios, "El segmento siguiente debe recuperarse y reproducirse en respaldo")
            self.assertIn("segment_text", audios[0])
            self.assertIn("segment_id", audios[0])
            self.assertIn("segment_order", audios[0])

    def test_08_manual_image_import_removed_camera_preserved(self):
        """Sección 10 y 16.8: importación manual de imágenes eliminada, cámara física preservada."""
        html = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("sheet-images", html)
        self.assertNotIn("btn-import-image", html)
        self.assertNotIn("drop-overlay", html)
        self.assertIn("sheet-camera", html)
        self.assertIn("photo-form", html)

        with tempfile.TemporaryDirectory() as td, patch.object(config, "DATA", Path(td)):
            with TestClient(app, base_url="http://127.0.0.1") as client:
                r_viz = client.post("/api/lab/visualize", json={"topic": "intersección de una esfera y un plano desplazado"})
                self.assertEqual(r_viz.status_code, 200)
                self.assertEqual(r_viz.json()["viz_type"], "scene_3d")


if __name__ == "__main__":
    unittest.main()
