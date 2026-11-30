"""Pruebas de aceptación (Sección 15): lenguaje hablado sin delimitadores LaTeX,
pizarra científica compacta sincronizada, motores genéricos componibles,
separación de contexto conversacional/científico, contrato JSON del laboratorio
y rotación de modelos Gemini ante 429/404."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.blocks import build_semantic_cards, extract_dual_channels, parse_synced_speech_segments
from app.cognitive.llm_adapter import HybridCognitiveRouter
from app.cognitive.pedagogy import classify_pedagogy
from app.cognitive.verbal import (
    has_forbidden_speech_artifacts,
    reformulate_speech_segment,
    validate_speech_text,
)
from app.cognitive.viz_engine import (
    compile_visualization_spec,
    infer_dynamic_viz_from_question,
    is_conversational_modifier,
    update_dynamic_simulation,
)
from app.main import app
from app.tools import tool_registry


class TestSection15Acceptance(unittest.IsolatedAsyncioTestCase):
    def test_01_kerr_and_pre_tts_regression_zero_latex_dollars_or_asterisks(self):
        """Prueba 1 + Sección 2: Kerr, truncado '($r', moneda '$20', fracciones, derivadas,
        integrales, tensores, matrices, operadores cuánticos, programación y multilingüe."""
        cases = [
            # Caso exacto de la captura del usuario: '$' truncado + '*' bullet + título numerado
            'Si $a = M$, es un agujero negro de Kerr "extremal".\n3. Superficies Características\n*Horizonte de Eventos ($r',
            # Métrica de Kerr completa (en modo natural resume display largo sin leer delimitadores)
            r"La métrica de Kerr en Boyer-Lindquist es $$ds^2 = -\left(1-\frac{2Mr}{\Sigma}\right)dt^2 - \frac{4Mar\sin^2\theta}{\Sigma}dt d\phi + \frac{\Sigma}{\Delta}dr^2 + \Sigma d\theta^2$$ donde $a = J/M$.",
            # Derivadas, integrales, tensores, matrices y operadores cuánticos
            r"Tenemos $\frac{\partial \psi}{\partial t}$, $\int_0^\infty e^{-x^2}dx$, $g_{\mu\nu}dx^\mu dx^\nu$, $\begin{pmatrix}1 & 0\\0 & -1\end{pmatrix}$ y $\hat{H}|\psi\rangle = E|\psi\rangle$.",
            # Etiquetas internas y mensajes técnicos jamás deben pasar al TTS
            "[[PASO:2]] [[EQ:1]] Internal Server Error: Unexpected token 'I' en el servidor. Continuamos con la explicación.",
        ]
        for raw in cases:
            cleaned, rem = validate_speech_text(raw, lang="es", detailed=False)
            self.assertEqual(rem, [], f"Quedaron artefactos prohibidos en: {cleaned}")
            self.assertNotIn("$", cleaned)
            self.assertNotIn("*", cleaned)
            self.assertNotIn("\\", cleaned)
            self.assertNotIn("dólar", cleaned.lower())
            self.assertNotIn("internal server error", cleaned.lower())

        # Moneda real SÍ se conserva como moneda sin corromper palabras vecinas
        econ, rem_e = validate_speech_text("El curso cuesta $20 dólares y el libro $15.", lang="es")
        self.assertEqual(rem_e, [])
        self.assertIn("20 dólares", econ)
        self.assertIn("15 dólares", econ)
        self.assertNotIn("ye", econ.split())

        # Reformulación selectiva de segmento inválido
        seg_out, reformed = reformulate_speech_segment("Observa $\\frac{1}{2}$ *importante* ($r_+", lang="es")
        self.assertTrue(reformed)
        self.assertEqual(has_forbidden_speech_artifacts(seg_out), [])

        # Programación y multilingüe
        code_sp, rem_c = validate_speech_text("La variable `zip_count` cuenta archivos `.zip` en O(N).", context_mode="code", lang="es")
        self.assertEqual(rem_c, [])
        self.assertIn("zip count", code_sp)
        self.assertIn("punto zip", code_sp)
        self.assertNotIn("norte", code_sp.lower())

        en_sp, rem_en = validate_speech_text("The Hawking temperature $T_H$ scales as $1/M$.", lang="en")
        self.assertEqual(rem_en, [])
        self.assertNotIn("$", en_sp)

        fr_sp, rem_fr = validate_speech_text("La métrique de Kerr dépend de la masse $M$ et du spin $a$.", lang="fr")
        self.assertEqual(rem_fr, [])
        self.assertNotIn("$", fr_sp)

    def test_02_philosophical_conversation_opens_zero_cards(self):
        """Prueba 2: conversación filosófica no abre tarjetas ni laboratorio."""
        plan_kerr = classify_pedagogy("Explícame la métrica de Kerr de forma clara")
        self.assertTrue(plan_kerr.needs_cards)
        self.assertEqual(plan_kerr.discipline, "Relatividad")

        plan = classify_pedagogy("¿Crees que las matemáticas se descubren o se inventan?")
        self.assertFalse(plan.needs_cards)
        self.assertFalse(plan.needs_lab)
        cards = build_semantic_cards("Es una tensión clásica entre el platonismo matemático y el formalismo.", needs_cards=plan.needs_cards)
        self.assertEqual(cards, [])

    def test_03_dual_channel_and_voice_card_equation_sync(self):
        """Pruebas 3 y 4: extracción dual <<<VOZ>>> / <<<PIZARRA>>> y sincronización exacta segmento → tarjeta + ecuación."""
        raw = (
            "<<<VOZ>>>\n"
            "[[PASO:1]] [[EQ:1]] Partimos del triple producto vectorial para analizar su geometría.\n\n"
            "[[PASO:2]] [[EQ:2]] Al expandir por componentes obtenemos la identidad BAC menos CAB.\n"
            "<<<FIN_VOZ>>>\n"
            "<<<PIZARRA>>>\n"
            "### Planteamiento vectorial\n"
            "Consideramos tres vectores en \\(\\mathbb{R}^3\\):\n"
            "\\[\\mathbf{A} \\times (\\mathbf{B} \\times \\mathbf{C})\\]\n\n"
            "### Identidad BAC-CAB\n"
            "Desarrollando por el símbolo de Levi-Civita se obtiene:\n"
            "\\[\\mathbf{A} \\times (\\mathbf{B} \\times \\mathbf{C}) = \\mathbf{B}(\\mathbf{A}\\cdot\\mathbf{C}) - \\mathbf{C}(\\mathbf{A}\\cdot\\mathbf{B})\\]\n"
            "<<<FIN_PIZARRA>>>"
        )
        voz, pizarra = extract_dual_channels(raw)
        self.assertIsNotNone(voz)
        cards = build_semantic_cards(pizarra, needs_cards=True)
        self.assertEqual(len(cards), 2)
        steps = [
            {"id": "t1-1", "title": cards[0]["title"], "parts": [{"block": True, "eq_id": "t1-eq-1"}]},
            {"id": "t1-2", "title": cards[1]["title"], "parts": [{"block": True, "eq_id": "t1-eq-2"}]},
        ]
        synced = parse_synced_speech_segments(voz, steps)
        self.assertGreaterEqual(len(synced), 2)
        self.assertEqual(synced[0]["step_id"], "t1-1")
        self.assertEqual(synced[0]["highlight_eq_id"], "t1-eq-1")
        self.assertEqual(synced[-1]["step_id"], "t1-2")
        self.assertEqual(synced[-1]["highlight_eq_id"], "t1-eq-2")

    def test_04_conversational_modifier_separation_and_lab_json_contract(self):
        """Pruebas 8, 9 y 10: 'díselo de nuevo elaboradamente y poéticamente' NO es tema científico;
        errores internos del backend devuelven siempre JSON estructurado, jamás texto plano 500."""
        self.assertTrue(is_conversational_modifier("diselo de nuevo elaboradamente y poeticamente"))
        self.assertTrue(is_conversational_modifier("repítelo más corto"))
        self.assertFalse(is_conversational_modifier("radiación de Hawking en un agujero negro"))

        client = TestClient(app, base_url="http://127.0.0.1:8765")
        # 1. Instrucción conversacional rechazada limpiamente con JSON 422
        r_conv = client.post("/api/simulations", json={"topic": "diselo de nuevo elaboradamente y poeticamente"})
        self.assertEqual(r_conv.status_code, 422)
        self.assertIn("application/json", r_conv.headers.get("content-type", ""))
        body_conv = r_conv.json()
        self.assertFalse(body_conv["ok"])
        self.assertEqual(body_conv["error_code"], "non_scientific_topic")

        # 2. Error interno simulado en el backend devuelve JSON válido y recuperable (nunca HTML/texto plano)
        with patch("app.main._resolve_simulation", side_effect=RuntimeError("fallo simulado interno")):
            r_err = client.post("/api/simulations", json={"topic": "experimento de prueba"})
        self.assertEqual(r_err.status_code, 500)
        self.assertIn("application/json", r_err.headers.get("content-type", ""))
        body_err = r_err.json()
        self.assertFalse(body_err["ok"])
        self.assertTrue(body_err["recoverable"])

    def test_05_hawking_black_hole_interactive_model_and_parameter_update(self):
        """Prueba 7 + 9: modelo interactivo de temperatura de Hawking T_H(M) con actualización real de masa."""
        client = TestClient(app, base_url="http://127.0.0.1:8765")
        r = client.post("/api/simulations", json={"topic": "construye una simulacion de agujeros negros con radiacion Hawking"})
        self.assertEqual(r.status_code, 200)
        sim = r.json()
        self.assertEqual(sim["engine"], "hawking_black_hole")
        self.assertIn("svg", sim)
        self.assertIn("Horizonte", sim["svg"])
        self.assertIn("Modelo aproximado", sim["rigor_level"])
        # Actualizar masa a 5 M_sun por endpoint de parámetros -> T_H debe disminuir por factor 5
        r2 = client.post(
            f"/api/simulations/{sim['id']}/parameters",
            json={"kind": sim["kind"], "parameters": {"mass_solar": 5.0, "highlight_horizon": 1.0}},
        )
        self.assertEqual(r2.status_code, 200)
        sim2 = r2.json()
        self.assertIn("M = 5.00", sim2["summary"])
        self.assertNotEqual(sim["svg"], sim2["svg"])

    def test_06_non_preprogrammed_3d_surface_ode_fft_prob_and_particles(self):
        """Pruebas 6 y 8: intersección 3D no preprogramada, sistema dinámico EDO nuevo, FFT, probabilidad y partículas."""
        # Intersección de cono y plano 3D
        cone = infer_dynamic_viz_from_question("Representa la intersección de un cono y un plano inclinado")
        self.assertIsNotNone(cone)
        self.assertEqual(cone["viz_type"], "scene_3d")

        # Sistema dinámico nuevo (Van der Pol) con actualización interactiva de mu
        vdp = infer_dynamic_viz_from_question("Simula el oscilador de Van der Pol")
        self.assertIsNotNone(vdp)
        self.assertEqual(vdp["engine"], "ode_system")
        vdp2 = update_dynamic_simulation(vdp["id"], {"mu": 3.0})
        self.assertIsNotNone(vdp2)
        self.assertEqual(vdp2["parameters"][0]["value"], 3.0)

        # Motores genéricos adicionales: FFT, probabilidad, partículas
        fft_sim = infer_dynamic_viz_from_question("Muestra el espectro FFT de una señal con dos armónicos")
        self.assertIsNotNone(fft_sim)
        self.assertEqual(fft_sim["engine"], "frequency_analysis")

        prob_sim = infer_dynamic_viz_from_question("Grafica la distribución de Maxwell-Boltzmann")
        self.assertIsNotNone(prob_sim)
        self.assertEqual(prob_sim["engine"], "probability_distribution")

        orb_sim = infer_dynamic_viz_from_question("Simula una órbita de Kepler")
        self.assertIsNotNone(orb_sim)
        self.assertIn(orb_sim["engine"], {"particle_system", "nbody_gravity"})

        # Sistema dinámico arbitrario vía spec directo (AST seguro)
        custom_ode = compile_visualization_spec({
            "engine": "ode_system",
            "title": "Oscilador de Duffing",
            "state_names": ["x", "v"],
            "y0": [1.2, 0.0],
            "rhs": ["v", "-delta*v - alpha*x - beta*(x**3)"],
            "parameters": [
                {"key": "delta", "label": "δ", "value": 0.2, "min": 0.0, "max": 1.0, "step": 0.05},
                {"key": "alpha", "label": "α", "value": -1.0, "min": -2.0, "max": 2.0, "step": 0.1},
                {"key": "beta", "label": "β", "value": 1.0, "min": 0.1, "max": 3.0, "step": 0.1},
            ],
        })
        self.assertEqual(custom_ode["engine"], "ode_system")
        self.assertIn("<svg", custom_ode["svg"])

    async def test_07_verbal_lab_control_modifies_active_simulation(self):
        """Prueba 9 (Sección 13): 'Cambia la masa del agujero negro a 4' y 'Regresa a la demostración'."""
        plan1 = tool_registry.match_local_autonomous_plan("Cambia la masa del agujero negro a 4")
        self.assertIsNotNone(plan1)
        self.assertEqual(plan1[0][0], "simulation.update_parameters")
        self.assertEqual(plan1[0][1]["parameters"]["mass_solar"], 4.0)

        plan2 = tool_registry.match_local_autonomous_plan("Regresa a la demostración")
        self.assertIsNotNone(plan2)
        self.assertEqual(plan2[0], ("ui.set_mode", {"mode": "pedagogy"}))

        plan3 = tool_registry.match_local_autonomous_plan("Resalta el horizonte de eventos")
        self.assertIsNotNone(plan3)
        self.assertEqual(plan3[0][0], "simulation.update_parameters")
        self.assertEqual(plan3[0][1]["parameters"]["highlight_horizon"], 1.0)

    def test_08_gemini_per_model_cooldown_and_rotation(self):
        """Diagnóstico Gemini: 429 en gemini-2.5-flash y 404 en 2.5-flash-lite rotan a modelos sanos sin bloquear Gemini."""
        router = HybridCognitiveRouter()
        router._discovered_models = [
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-3-flash-preview",
            "gemini-flash-latest",
            "gemini-3.5-flash",
        ]
        router._note_model_failure("gemini-2.5-flash", "quota", "429 Too Many Requests retryDelay: 60s")
        router._note_model_failure("gemini-2.5-flash-lite", "not_found", "404 no longer available")
        chain = router.candidate_models("gemini-2.5-flash")
        self.assertNotIn("gemini-2.5-flash", chain)
        self.assertNotIn("gemini-2.5-flash-lite", chain)
        self.assertEqual(chain[0], "gemini-3-flash-preview")


if __name__ == "__main__":
    unittest.main()
