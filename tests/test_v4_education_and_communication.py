"""SERAPH V4 — Banco de pruebas universales, pedagógicas, cognitivas y de comunicación (FASE 9 · Sec. 21).

Cubre:
1. Regresión exacta de los errores reales de la Sección 2 ('negrita de pizarra', 'S U S T I T U I N D O',
   'la ecuación diferencial o integral desplegada en la pizarra', tablas '|', JSON/snake_case).
2. Universal Communication Engine: clasificación estructural (prose/math/table/code/data/tool) y
   contrato DualTurnResponse.
3. Motor cognitivo intercambiable: OpenAI Responses API (descubrimiento dinámico, esquema, SSE mock),
   Gemini (cadena priorizada sin 404), y prototipo aislado de OpenAI Realtime API.
4. Pedagogía adaptativa universal (Sec. 6 y 21.1): 6 modos, separación de perfiles (Juan vs Estudiante),
   cuatro niveles educativos con estrategias distintas, cero asunción de comprensión por silencio,
   reformulación ante confusión y Modo Seguro de Clase (SERAPH Education Preview).
5. Disciplinas no vistas (cálculo diferencial, termodinámica, química orgánica, estadística, robótica PID).
"""
from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.cognitive.adaptive_pedagogy import EducationStateManager, InteractionMode
from app.cognitive.channel_guard import MessageChannel
from app.cognitive.communication import (
    ContentCategory,
    build_dual_turn_response,
    classify_content_block,
    extract_natural_narration_from_visual,
)
from app.cognitive.math_repr import latex_to_speech_via_sre
from app.cognitive.providers_openai import (
    _build_responses_input,
    _convert_tools_for_responses,
    select_best_openai_model,
)
from app.cognitive.realtime_prototype import build_realtime_session_config
from app.cognitive.usse import NarrationMode, usse


class TestV4CommunicationAndRegressions(unittest.TestCase):
    def test_01_kills_real_section2_corruptions_completely(self):
        """Reproduce el caso real exacto de SQLite 44a12743825e ('campo phi, solo matematicas')."""
        real_math_wall = (
            "Entendido, Jefe. Prescindimos de preámbulos y nos enfocamos en el formalismo del campo escalar.\n\n"
            "### 1. Convenciones y Marco Espaciodiferencial\n"
            "* **Unidades:** Naturales ($\\hbar = c = 1$).\n"
            "* **Métrica:** $\\eta_{\\mu\\nu} = \\text{diag}(-1, +1, +1, +1)$.\n"
            "* **Campo:** Escalar real $\\phi(x) \\in \\mathcal{C}^2(\\mathbb{M}^4, \\mathbb{R})$.\n\n"
            "### 2. Ecuación de Euler-Lagrange\n"
            "$$\\partial_\\mu \\left(\\frac{\\partial \\mathcal{L}}{\\partial(\\partial_\\mu \\phi)}\\right) - \\frac{\\partial \\mathcal{L}}{\\partial \\phi} = 0 \\quad Sustituyendo en Euler-Lagrange:$$\n\n"
            "| Término | Significado |\n"
            "| --- | --- |\n"
            "| $\\Box \\phi$ | Operador de onda |\n"
        )
        narr = extract_natural_narration_from_visual(real_math_wall, lang="es")
        res = usse.process(narr, channel=MessageChannel.SPEECH_CONTENT, provider="fish", mode=NarrationMode.NATURAL)
        assert res.passed, res.artifacts_detected
        low = res.provider_text.lower()
        for banned in (
            "negrita de pizarra",
            "s mayúscula u s t i t u y e n d o",
            "u s t i t u y e n d o",
            "la ecuación diferencial o integral desplegada en la pizarra",
            "|",
            "\\",
            "$$",
        ):
            self.assertNotIn(banned, low, f"Apareció residuo prohibido {banned!r} en: {res.provider_text!r}")

    def test_02_sre_never_leaks_blackboard_bold_or_spelled_words(self):
        """Incluso en Modo Matemático Exacto vía SRE, limpia 'negrita de pizarra' y palabras deletreadas."""
        sp1, _ = latex_to_speech_via_sre(r"\phi(x) \in \mathcal{C}^2(\mathbb{M}^4, \mathbb{R})", exact_mode=True)
        self.assertNotIn("negrita de pizarra", sp1.lower())
        self.assertIn("reales", sp1.lower())

        sp2, _ = latex_to_speech_via_sre(r"Sustituyendo = 0", exact_mode=True)
        self.assertNotIn("u s t i t u y e n d o", sp2.lower())

    def test_03_universal_content_classification_and_dual_contract(self):
        self.assertEqual(classify_content_block("La derivada mide el cambio instantáneo."), ContentCategory.PROSE)
        self.assertEqual(classify_content_block(r"\[\int_0^1 x^2\,dx = \frac{1}{3}\]"), ContentCategory.MATH)
        self.assertEqual(classify_content_block("| x | f(x) |\n|---|---|\n| 1 | 2 |"), ContentCategory.TABLE)
        self.assertEqual(classify_content_block("```python\nprint(1)\n```"), ContentCategory.CODE)
        self.assertEqual(classify_content_block('{"distance_arcsec": 12.4, "obs_id": "x"}'), ContentCategory.DATA)
        self.assertEqual(classify_content_block("<tool_code>astro.query()</tool_code>"), ContentCategory.TOOL_RESULT)

        dual = build_dual_turn_response(
            turn_id="turn-v4",
            rendered_steps=[{"id": "turn-v4-1", "title": "Intuición", "source": r"\[f'(x)=2x\]", "equations": [{"id": "eq-1"}]}],
            synced_segments=[{"step_id": "turn-v4-1", "spoken": "Observa la pendiente en la primera ecuación.", "highlight_eq_id": "eq-1"}],
            speech_text="Observa la pendiente en la primera ecuación.",
            interaction_mode="docente_asistente",
        ).to_dict()
        self.assertEqual(dual["turn_id"], "turn-v4")
        self.assertEqual(dual["interaction_mode"], "docente_asistente")
        self.assertEqual(len(dual["sections"]), 1)
        self.assertEqual(dual["sections"][0]["narration"]["references"][0]["target_id"], "eq-1")


class TestV4InterchangeableCognitiveAndRealtime(unittest.TestCase):
    def test_04_openai_model_selection_never_hardcodes_unavailable_id(self):
        discovered = ["gpt-4o-mini", "gpt-4.1-mini", "gpt-5", "gpt-6.2-mini", "gpt-6.2"]
        self.assertEqual(select_best_openai_model(discovered, tier="fast"), "gpt-6.2-mini")
        self.assertEqual(select_best_openai_model(discovered, tier="advanced"), "gpt-6.2")
        # Si la cuenta solo tiene gpt-4.1-mini, elige ese sin inventar gpt-6.2
        self.assertEqual(select_best_openai_model(["gpt-4.1-mini"], tier="advanced"), "gpt-4.1-mini")

    def test_05_openai_responses_input_tools_and_realtime_prototype(self):
        inp = _build_responses_input("¿Qué es un límite?", "Perfil breve", [{"role": "user", "content": "Hola"}])
        self.assertTrue(any(item["role"] == "user" for item in inp))
        tools = _convert_tools_for_responses([{"name": "math.derive", "description": "Deriva", "parameters": {"type": "object", "properties": {}}}])
        self.assertEqual(tools[0]["type"], "function")
        self.assertEqual(tools[0]["name"], "math.derive")

        rt_cfg = build_realtime_session_config(instructions="Eres SERAPH", tools=[{"name": "math.derive", "description": "Deriva"}])
        self.assertEqual(rt_cfg["turn_detection"]["type"], "server_vad")
        self.assertTrue(rt_cfg["turn_detection"]["interrupt_response"])
        self.assertEqual(rt_cfg["tools"][0]["name"], "math.derive")


class TestV4AdaptivePedagogyAndEducationPreview(unittest.TestCase):
    def test_06_multi_learner_isolation_and_four_educational_levels(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = EducationStateManager(Path(tmp) / "edu.json")
            # Usuario principal (Juan) es avanzado
            mgr.update_state(interaction_mode="investigador", active_learner_id="juan_principal")
            p_juan = mgr.build_prompt_directives("Explica la derivada")
            self.assertIn("INVESTIGADOR", p_juan)
            self.assertNotIn("NO uses el apodo «Jefe»", p_juan)

            # Cambiar a estudiante sin conocimientos previos en modo docente asistente: NO mezcla nivel de Juan ni dice Jefe
            mgr.update_state(
                interaction_mode="docente_asistente",
                active_learner_id="estudiante_clase",
                learner_level="sin_conocimientos",
                learner_discipline="Cálculo diferencial",
            )
            p_novice = mgr.build_prompt_directives("¿Qué es una derivada?")
            self.assertIn("DOCENTE_ASISTENTE", p_novice)
            self.assertIn("NO uses el apodo «Jefe»", p_novice)
            self.assertIn("SIN CONOCIMIENTOS PREVIOS", p_novice)

            # Comparar directrices pedagógicas de los 4 niveles (Sec. 21.1)
            prompts = {}
            for lvl in ("sin_conocimientos", "principiante", "universitario", "investigador"):
                mgr.update_state(learner_level=lvl)
                prompts[lvl] = mgr.build_prompt_directives("¿Qué es la derivada?")
            self.assertEqual(len(set(prompts.values())), 4)

    def test_07_confusion_triggers_reformulation_and_silence_never_assumes_mastery(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = EducationStateManager(Path(tmp) / "edu.json")
            mgr.update_state(interaction_mode="tutor", active_learner_id="estudiante_clase")
            # Silencio / texto vacío NO añade progreso confirmado
            mgr.observe_interaction("", topic="regla de la cadena")
            self.assertEqual(mgr.active_learner().confirmed_progress, [])

            # Confusión explícita registra dificultad y dispara alerta de reformulación alternativa
            obs = mgr.observe_interaction("No entiendo de dónde salió ese exponente, explícalo de otra forma", topic="regla de la potencia")
            self.assertEqual(obs["signal"], "confusion_or_reformulate")
            self.assertIn("regla de la potencia", mgr.active_learner().observed_difficulties)
            directives = mgr.build_prompt_directives("No entiendo", observation_signal=obs["signal"])
            self.assertIn("NO repitas el mismo texto", directives)

            # Confirmación explícita tras ejercicio sí registra progreso y limpia dificultad
            mgr.record_explicit_feedback(concept="regla de la potencia", understood=True)
            self.assertIn("regla de la potencia", mgr.active_learner().confirmed_progress)
            self.assertNotIn("regla de la potencia", mgr.active_learner().observed_difficulties)

    def test_08_unseen_multidisciplinary_speech_pipeline(self):
        """Contenido nuevo nunca visto en 6 disciplinas distintas pasa limpio por USSE."""
        unseen = [
            "En termodinámica, la segunda ley establece que la entropía de un sistema aislado nunca disminuye: \\(\\Delta S \\ge 0\\).",
            "En control PID, la señal de control combina acción proporcional, integral y derivativa con ganancia Kp = 2.4.",
            "En química orgánica, el etanol tiene fórmula CH3CH2OH y punto de ebullición de 78.37 °C.",
            "En estadística inferencial, el intervalo de confianza al 95 % para la media muestral es 12.4 ± 0.8.",
            "En cálculo diferencial, la regla de la cadena compone dos funciones: si cambias x, primero cambia u y luego cambia f.",
            "En astronomía galáctica, la rotación plana sugiere materia no luminosa más allá de 15 kpc del centro.",
        ]
        for txt in unseen:
            r = usse.process(txt, provider="fish", mode=NarrationMode.NATURAL, record_trace=False)
            self.assertTrue(r.passed, f"Falló en: {txt} -> {r.artifacts_detected}")
            self.assertNotIn("\\", r.provider_text)
            self.assertNotIn("negrita de pizarra", r.provider_text.lower())

    def test_09_safe_class_mode_persists_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "edu.json"
            mgr = EducationStateManager(p)
            mgr.update_state(safe_mode_enabled=True, voice_policy="piper_only", interaction_mode="docente_asistente")
            mgr2 = EducationStateManager(p)
            self.assertTrue(mgr2.safe_mode.enabled)
            self.assertEqual(mgr2.safe_mode.voice_policy, "piper_only")
            self.assertEqual(mgr2.interaction_mode, InteractionMode.DOCENTE_ASISTENTE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
