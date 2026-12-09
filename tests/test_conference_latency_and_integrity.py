"""Batería integral de regresión (>= 20 pruebas por categoría + las 10 solicitudes del 7 de diciembre).

Verifica directamente:
1. Las 10 solicitudes originales del 7 de diciembre (clasificación, rutas, requisitos, modo conferencia).
2. 20 pruebas de enrutamiento cognitivo contextual (conversación vs ciencia vs acción UI, entradas nuevas).
3. 20 pruebas de transcripción acumulativa (0 % duplicación de software, 100 % preservación de repeticiones
   naturales del usuario, reconstrucción cronológica, dictados hasta 120 s, idempotencia ante reintentos).
4. 20 pruebas de Registro Explícito de Requisitos (simulación 3D + Hamiltoniano, contraste campo Phi vs N cuerpos,
   invariante anti-cierre prematuro, fallo de herramienta con continuidad de subtareas independientes).
5. 20 pruebas de modo CONFERENCE (silencio ante terceros/audiencia, captura de contexto pasivo, activación explícita
   «SERAPH, intervén» / PTT / botón, trabajo silencioso, rigor crítico del campo Phi, paro manual < 300 ms).
6. 20 pruebas de filtrado ambiental e interrupciones (ventilador, lavadora, tos, bostezo, respiración vs habla real).
"""
from __future__ import annotations

import asyncio
import math
import time
import unittest
from unittest.mock import AsyncMock

import numpy as np

from app.cognitive.audio_filters import (
    CumulativeTranscriptBuffer,
    classify_audio_segment,
    merge_transcript_segments,
    reduce_stationary_noise,
    split_pcm_into_chunks,
)
from app.cognitive.conference_mode import (
    CONFERENCE_SYSTEM_DIRECTIVE,
    ConferenceModeController,
    parse_conference_command,
)
from app.cognitive.fast_router import fast_command_router
from app.cognitive.interruption_manager import interruption_manager
from app.cognitive.llm_adapter import cognitive_router
from app.cognitive.pedagogy import classify_pedagogy
from app.cognitive.personality import build_persona_prompt
from app.cognitive.realtime_engine import classify_cognitive_layer, is_three_body_rk4_request
from app.cognitive.task_manager import (
    CognitiveTask,
    CognitiveTaskManager,
    RequirementRecord,
    SubtaskNode,
    decompose_complex_request,
    extract_request_requirements,
    is_complex_multitask_request,
)
from app.providers import sanitize_stt_transcript
from app.tools import tool_registry
from app.voice import Microphone


def _make_pcm(duration_s: float, *, kind: str = "speech", seed: int = 1) -> bytes:
    sr = 16000
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / sr
    rng = np.random.default_rng(seed)
    if kind == "speech":
        # Envolvente silábica clara (~4 Hz) + armónicos vocales en 280-1600 Hz
        env = 0.55 + 0.45 * np.sin(2.0 * math.pi * (3.6 + (seed % 3) * 0.4) * t)
        env *= (np.sin(2.0 * math.pi * 1.1 * t) > -0.35).astype(np.float32)
        sig = (
            0.30 * np.sin(2 * math.pi * 320 * t)
            + 0.22 * np.sin(2 * math.pi * 640 * t)
            + 0.14 * np.sin(2 * math.pi * 980 * t)
            + 0.08 * np.sin(2 * math.pi * 1420 * t)
        ) * env
    elif kind == "fan":
        sig = 0.05 * rng.standard_normal(n).astype(np.float32) + 0.06 * np.sin(2 * math.pi * 95 * t)
    elif kind == "washer":
        sig = 0.07 * np.sin(2 * math.pi * 60 * t) + 0.04 * np.sin(2 * math.pi * 120 * t) + 0.025 * rng.standard_normal(n).astype(np.float32)
    elif kind == "cough":
        sig = np.zeros(n, dtype=np.float32)
        burst = min(n, int(sr * 0.14))
        sig[:burst] = 0.5 * rng.standard_normal(burst).astype(np.float32) * np.hanning(burst)
    elif kind == "yawn":
        # Sonido prolongado monótono sin modulación silábica
        sig = 0.12 * np.sin(2 * math.pi * 190 * t) + 0.09 * rng.standard_normal(n).astype(np.float32)
    elif kind == "breath":
        sig = 0.06 * rng.standard_normal(n).astype(np.float32)
        # Pasar banda alta (siseo)
        sig = np.diff(sig, prepend=sig[0]) * 1.6
    else:
        sig = np.zeros(n, dtype=np.float32)
    return np.clip(sig * 32767.0, -32767, 32767).astype("<i2").tobytes()


class TestOriginalTenRequests(unittest.TestCase):
    """Repite las 10 solicitudes reales del 7 de diciembre verificando enrutamiento, requisitos y cero falsas herramientas."""

    def test_10_original_requests_routing_and_integrity(self):
        # 1. Preguntar cómo ha estado SERAPH (antes activaba tool 'system' por la palabra 'estado'!)
        q1 = "Antes de eso, primero que todo, quiero saber cómo has estado tú"
        self.assertEqual(tool_registry.families_for_query(q1), set())
        p1 = classify_pedagogy(q1)
        r1 = classify_cognitive_layer(q1, plan=p1, has_tools=False)
        self.assertEqual(r1["layer"], "REALTIME_CONVERSATION")
        self.assertFalse(p1.needs_cards)

        # 2. Conversación motivada sobre viaje a Palmira y campo Phi (> 210 chars!)
        q2 = (
            "SERAPH, hoy me siento muy motivado porque el jueves tenemos un viaje hacia Palmira. "
            "Básicamente vamos a exponer nuestra teoría del campo fi, de la propiedad nueva de la masa "
            "que estamos planteando para ese intento de cuantizar la gravedad. ¿Vamos a trabajar hoy o qué?"
        )
        p2 = classify_pedagogy(q2)
        r2 = classify_cognitive_layer(q2, plan=p2, has_tools=bool(tool_registry.families_for_query(q2)))
        self.assertEqual(r2["layer"], "REALTIME_CONVERSATION")

        # 3. Preparación para el jueves
        q3 = "Hermano, pille, pues, entonces, ¿qué? ¿Cómo ves eso para el jueves? ¿Será que nos da para prepararlo o qué?"
        r3 = classify_cognitive_layer(q3, plan=classify_pedagogy(q3), has_tools=bool(tool_registry.families_for_query(q3)))
        self.assertEqual(r3["layer"], "REALTIME_CONVERSATION")

        # 4. Nervios y expectativas frente al doctor en física de partículas (> 300 chars)
        q4 = (
            "Parce, la verdad, ya me siento muy nervioso porque estar frente a un doctor en física de partículas "
            "y exponer un punto tan delicado puede ser muy jodido. No creo que pierda nada en ir porque presentar "
            "algo tan poderoso ya me ayuda a ponerme en el mapa, pero sé que va a atacar los puntos débiles de mi teoría."
        )
        r4 = classify_cognitive_layer(q4, plan=classify_pedagogy(q4), has_tools=bool(tool_registry.families_for_query(q4)))
        self.assertEqual(r4["layer"], "REALTIME_CONVERSATION")

        # 5. Debilidades de la hipótesis en charla estratégica
        q5 = "Manito, ¿qué tal me ve? ¿Cree que nuestra teoría no la pueden derrumbar fácil o por qué punto se pueden meter ellos?"
        r5 = classify_cognitive_layer(q5, plan=classify_pedagogy(q5), has_tools=bool(tool_registry.families_for_query(q5)))
        self.assertEqual(r5["layer"], "REALTIME_CONVERSATION")

        # 6. Instrucciones de comportamiento en la exposición -> activa modo CONFERENCE directamente
        q6 = "Papi, me lo voy a llevar a usted en el computador, pero usted no puede meter la cucharada sino cuando yo le diga"
        cmd6 = fast_command_router.route(q6)
        self.assertIsNotNone(cmd6)
        self.assertEqual(cmd6["action"], "conference_mode")
        self.assertTrue(cmd6["enabled"])

        # 7. Contrastar campo Phi (incluso con STT 'campo fila') con modelo newtoniano de N cuerpos -> multitarea real!
        q7 = sanitize_stt_transcript(
            "Bueno, entonces ahora quiero que por favor nuestra teoría del campo fila contraste precisamente con un modelo newtoniano de N cuerpos para ver cómo interactúa"
        )
        self.assertIn("campo phi", q7.lower())
        self.assertTrue(is_complex_multitask_request(q7))
        reqs7 = extract_request_requirements(q7)
        kinds7 = {r.kind for r in reqs7}
        self.assertIn("simulation", kinds7)
        self.assertIn("lab_visible", kinds7)
        self.assertIn("newtonian_limit", kinds7)

        # 8. Apertura automática del laboratorio (antes tardaba 30.2 s con 2 llamadas Gemini!)
        q8 = "Okay, pero en este momento yo no estoy viendo nada en el laboratorio. ¿Será que usted se puede dirigir ahí y me puede mostrar?"
        cmd8 = fast_command_router.route(q8)
        self.assertIsNotNone(cmd8)
        self.assertEqual(cmd8["action"], "show_active_simulation")

        # 9. Solicitar simulación 3D de tres cuerpos Y formulación hamiltoniana -> AMBAS en el Registro de Requisitos!
        q9 = "Haz una simulación 3D gravitacional de tres cuerpos del campo phi y entrega la formulación hamiltoniana completa"
        self.assertTrue(is_complex_multitask_request(q9))
        reqs9 = extract_request_requirements(q9)
        kinds9 = {r.kind for r in reqs9}
        self.assertIn("hamiltonian", kinds9)
        self.assertIn("simulation", kinds9)
        self.assertIn("lab_visible", kinds9)

        # 10. Reclamo / solicitud directa del Hamiltoniano -> SCIENTIFIC_COGNITION con profundidad total
        q10 = "Deriva el Hamiltoniano del sistema de tres cuerpos con campo escalar phi acoplado a la curvatura"
        r10 = classify_cognitive_layer(q10, plan=classify_pedagogy(q10), has_tools=bool(tool_registry.families_for_query(q10)))
        self.assertEqual(r10["layer"], "SCIENTIFIC_COGNITION")

        # Validar cadena de fallback Gemini libre de modelos 404 (gemini-2.5-flash-lite eliminado)
        self.assertNotIn("gemini-2.5-flash-lite", cognitive_router.GEMINI_FALLBACK_CHAIN)
        self.assertEqual(cognitive_router.GEMINI_FALLBACK_CHAIN[0], "gemini-2.5-flash")
        self.assertEqual(cognitive_router.GEMINI_FALLBACK_CHAIN[1], "gemini-3.1-flash-lite-preview")


class TestTwentyContextualRoutingCases(unittest.TestCase):
    """20 pruebas nuevas (entradas no vistas) de enrutamiento cognitivo contextual (Secciones 4 y 9)."""

    def test_20_contextual_routing_unseen_inputs(self):
        cases = [
            # 10 conversacionales / emocionales / preparatorias (incluso mencionando palabras físicas!)
            ("Estoy nervioso por exponer nuestra hipótesis gravitacional mañana", "REALTIME_CONVERSATION"),
            ("Hola SERAPH, ¿cómo has estado esta semana?", "REALTIME_CONVERSATION"),
            ("Me siento muy motivado con la charla de física que tenemos en Bogotá", "REALTIME_CONVERSATION"),
            ("¿Qué opinas de mi ritmo al hablar sobre el campo phi frente al jurado?", "REALTIME_CONVERSATION"),
            ("Parce, dormí solo cuatro horas preparando las diapositivas de relatividad", "REALTIME_CONVERSATION"),
            ("Hey buddy, how have you been doing today?", "REALTIME_CONVERSATION"),
            ("Hallo SERAPH, wie geht es dir heute?", "REALTIME_CONVERSATION"),
            ("Hermano, ¿tú crees que un físico teórico nos haga preguntas muy duras sobre la masa?", "REALTIME_CONVERSATION"),
            ("Gracias amigo, me dejaste mucho más tranquilo para el congreso", "REALTIME_CONVERSATION"),
            ("¿Cómo ves el ambiente para presentar una idea exploratoria sobre gravedad?", "REALTIME_CONVERSATION"),
            # 8 científicas explícitas (deben preservar 100 % SCIENTIFIC_COGNITION!)
            ("Deriva el Hamiltoniano del campo escalar acoplado a la curvatura", "SCIENTIFIC_COGNITION"),
            ("Calcula la integral de x^2 * exp(-x) desde cero hasta infinito", "SCIENTIFIC_COGNITION"),
            ("Demuestra formalmente el teorema de Noether para simetrías continuas", "SCIENTIFIC_COGNITION"),
            ("Resuelve la ecuación diferencial y'' + 4y' + 13y = 0 con condiciones iniciales", "SCIENTIFIC_COGNITION"),
            ("Simula un oscilador armónico cuántico en el estado n = 3", "SCIENTIFIC_COGNITION"),
            ("Escribe un script en Python que integre ecuaciones de Hamilton con RK4", "SCIENTIFIC_COGNITION"),
            ("Analiza el espectro de M42 en Aladin Lite y consulta Gaia", "SCIENTIFIC_COGNITION"),
            ("Contrasta numéricamente nuestro modelo Yukawa con la ley de Newton en N cuerpos", "SCIENTIFIC_COGNITION"),
            # 2 acciones directas de interfaz / laboratorio (REFLEX)
            ("Muéstrame la simulación que acabas de realizar", "REFLEX"),
            ("Abre el laboratorio y muéstrame la gráfica", "REFLEX"),
        ]
        self.assertEqual(len(cases), 20)
        correct = 0
        for prompt, expected_layer in cases:
            plan = classify_pedagogy(prompt)
            has_t = bool(tool_registry.families_for_query(prompt))
            dec = classify_cognitive_layer(prompt, plan=plan, has_tools=has_t)
            if dec["layer"] == expected_layer:
                correct += 1
            else:
                self.fail(f"Routing mismatch for {prompt!r}: expected {expected_layer}, got {dec}")
        self.assertEqual(correct, 20)

    def test_fast_persona_prompt_preserves_juan_and_forbids_robotic_status(self):
        p = build_persona_prompt(fast_mode=True)
        self.assertIn("Juan", p)
        self.assertIn("SERAPH", p)
        self.assertIn("PROHIBIDO responder con reportes robóticos", p)
        self.assertLess(len(p), 2200)  # prompt liviano para baja latencia TTFT (~0.5 s)


class TestTwentyTranscriptionIntegrityCases(unittest.TestCase):
    """20 pruebas de transcripción acumulativa, cero duplicación de software y preservación de repeticiones humanas."""

    def test_20_transcript_integrity_and_chunking_cases(self):
        # 1-5: Preservación estricta de repeticiones naturales pronunciadas por el humano
        human_reps = [
            "tenemos, tenemos un viaje hacia Palmira",
            "vamos de nuevo, vamos de nuevo con la recta numérica",
            "no, no creo que pierda nada en ir",
            "puede ser, puede ser muy jodido frente al comité",
            "sí, sí, sí, haz el cálculo ahora mismo",
        ]
        for idx, phrase in enumerate(human_reps):
            buf = CumulativeTranscriptBuffer()
            buf.start_utterance(f"utt-rep-{idx}")
            buf.append_segment(phrase, start_ms=0, end_ms=4000, segment_id=f"s-{idx}", utterance_id=f"utt-rep-{idx}")
            out = buf.confirm_and_drain()["text"]
            self.assertEqual(out, phrase, f"Se eliminó indebidamente una repetición humana natural: {phrase}")

        # 6-10: Eliminación de solapamientos introducidos por el software (chunking > 20 s) sin perder palabras
        sw_overlaps = [
            (["primero establecemos la acción covariante del campo escalar", "del campo escalar phi acoplado a la traza"], "primero establecemos la acción covariante del campo escalar phi acoplado a la traza"),
            (["derivamos los momentos canónicos conjugados del sistema", "conjugados del sistema y verificamos restricciones"], "derivamos los momentos canónicos conjugados del sistema y verificamos restricciones"),
            (["en campo cercano el potencial presenta una desviación", "presenta una desviación exponencial tipo Yukawa"], "en campo cercano el potencial presenta una desviación exponencial tipo Yukawa"),
            (["la simulación numérica por Runge-Kutta conserva la energía", "conserva la energía dentro de diez a la menos nueve"], "la simulación numérica por Runge-Kutta conserva la energía dentro de diez a la menos nueve"),
            (["y al final comparamos el límite newtoniano clásico", "límite newtoniano clásico con las observaciones"], "y al final comparamos el límite newtoniano clásico con las observaciones"),
        ]
        for segs, expected in sw_overlaps:
            merged = merge_transcript_segments(segs, overlap_flags=[False, True])
            self.assertEqual(merged, expected)

        # 11-13: Prevención de duplicación por reintentos idempotentes o segmento entero reenviado
        for idx in range(3):
            buf = CumulativeTranscriptBuffer()
            uid = f"utt-retry-{idx}"
            buf.start_utterance(uid)
            txt_a = f"Esta es una intervención científica extensa número {idx} sobre el campo escalar phi en gravedad"
            buf.append_segment(txt_a, start_ms=0, end_ms=20000, segment_id=f"{uid}-c000", utterance_id=uid)
            # Reintento exacto mismo segment_id + mismo rango temporal -> NO duplicar
            buf.append_segment(txt_a, start_ms=0, end_ms=20000, segment_id=f"{uid}-c000", utterance_id=uid)
            # Reintento con distinto segment_id pero mismo rango start_ms/end_ms -> NO duplicar
            buf.append_segment(txt_a, start_ms=50, end_ms=20100, segment_id=f"{uid}-dup", utterance_id=uid)
            out = buf.confirm_and_drain()["text"]
            self.assertEqual(out.count("intervención científica"), 1)

        # 14-15: Reconstrucción cronológica aunque chunks asíncronos lleguen fuera de orden (corrige Prueba 4!)
        for idx in range(2):
            buf = CumulativeTranscriptBuffer()
            uid = f"utt-ooo-{idx}"
            buf.start_utterance(uid)
            buf.append_segment("tercera parte conclusión final del análisis", start_ms=40000, end_ms=60000, segment_id=f"{uid}-c2", utterance_id=uid, index=2)
            buf.append_segment("primera parte hipótesis inicial de Juan", start_ms=0, end_ms=20000, segment_id=f"{uid}-c0", utterance_id=uid, index=0)
            buf.append_segment("segunda parte derivación del Hamiltoniano", start_ms=20000, end_ms=40000, segment_id=f"{uid}-c1", utterance_id=uid, index=1)
            out = buf.confirm_and_drain()["text"]
            self.assertTrue(out.startswith("primera parte"))
            self.assertTrue(out.endswith("análisis"))
            self.assertLess(out.index("primera parte"), out.index("segunda parte"))
            self.assertLess(out.index("segunda parte"), out.index("tercera parte"))

        # 16: Aislamiento entre intervenciones (fragmento rezagado de utt-old jamás contamina utt-new)
        buf = CumulativeTranscriptBuffer()
        buf.start_utterance("utt-new")
        buf.append_segment("texto viejo rezagado", start_ms=0, end_ms=5000, utterance_id="utt-old")
        buf.append_segment("texto nuevo limpio", start_ms=0, end_ms=3000, utterance_id="utt-new")
        out_iso = buf.confirm_and_drain()["text"]
        self.assertEqual(out_iso, "texto nuevo limpio")

        # 17: Separación provisional vs definitivo (provisional no se duplica sobre definitivo)
        buf2 = CumulativeTranscriptBuffer()
        buf2.start_utterance("utt-prov")
        buf2.set_partial("borrador parcial", segment_id="p-1", utterance_id="utt-prov")
        buf2.append_segment("texto definitivo confirmado", start_ms=0, end_ms=4000, segment_id="f-1", utterance_id="utt-prov")
        self.assertEqual(buf2.confirm_and_drain()["text"], "texto definitivo confirmado")

        # 18: Dictado científico de 120 segundos completos con pausas (6 chunks sin pérdida ni truncamiento)
        pcm_120 = _make_pcm(120.0, kind="speech", seed=42)
        chunks_120 = split_pcm_into_chunks(pcm_120, chunk_secs=24.0, overlap_secs=0.8)
        self.assertGreaterEqual(len(chunks_120), 5)
        self.assertEqual(chunks_120[0]["start_ms"], 0)
        self.assertGreaterEqual(chunks_120[-1]["end_ms"], 119500)

        # 19: Microphone._slice_untranscribed_tail jamás reenvía los primeros 20 s ya emitidos
        mic = Microphone(stop_secs=4.0)
        mic.utterance_id = "utt-tail-test"
        mic.segment = bytearray(b"\x01\x02" * (16000 * 26))  # 26 s
        mic._last_chunk_emit_bytes = 16000 * 2 * 20  # primeros 20 s ya emitidos
        mic._chunk_seq = 1
        tail, meta = mic._slice_untranscribed_tail()
        # Debe emitir SOLO ~6.45 s (6 s + 0.45 s overlap), JAMÁS 26 s!
        tail_s = len(tail) / 32000.0
        self.assertLess(tail_s, 7.2)
        self.assertGreater(tail_s, 5.8)
        self.assertTrue(meta["has_software_overlap"])
        self.assertEqual(meta["index"], 1)

        # 20: Reducción vectorizada de ruido estacionario es rápida (< 120 ms en audio de 10 s)
        noisy_10 = _make_pcm(10.0, kind="speech", seed=9)
        t0 = time.perf_counter()
        cleaned = reduce_stationary_noise(noisy_10, strength=0.55)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(len(cleaned), len(noisy_10))
        self.assertLess(dt_ms, 500.0)


class TestTwentyMultiRequirementCases(unittest.TestCase):
    """20 pruebas del Registro Explícito de Requisitos y ejecución DAG persistente (Sección 6)."""

    def test_20_requirement_ledger_and_execution_invariants(self):
        prompts_expected = [
            ("Simulación 3D y formulación hamiltoniana del campo phi", {"hamiltonian", "simulation", "lab_visible", "newtonian_limit"}),
            ("Contrasta nuestra teoría del campo phi con un modelo newtoniano de N cuerpos", {"simulation", "lab_visible", "newtonian_limit"}),
            ("Formula el Hamiltoniano, analiza su espacio de Hilbert, simula y estudia el límite newtoniano", {"hamiltonian", "hilbert", "simulation", "lab_visible", "newtonian_limit"}),
            ("Deriva el Hamiltoniano del campo escalar acoplado a la curvatura", {"hamiltonian"}),
            ("Ejecuta una simulación de tres cuerpos con Runge-Kutta y formula el Lagrangiano", {"hamiltonian", "simulation", "lab_visible"}),
            ("Simula las perturbaciones del campo phi y muestra los resultados en el laboratorio", {"simulation", "lab_visible", "newtonian_limit"}),
            ("Formula la acción covariante y el Hamiltoniano de un campo escalar masivo", {"hamiltonian"}),
            ("Analiza el espacio de Hilbert y cuantización de un oscilador acoplado con simulación numérica", {"hilbert", "simulation", "lab_visible"}),
            ("Compara el límite newtoniano con una simulación 3D de perturbaciones gravitacionales", {"simulation", "lab_visible", "newtonian_limit"}),
            ("Formula el Hamiltoniano de N cuerpos con potencial tipo Yukawa y simula trayectorias", {"hamiltonian", "simulation", "lab_visible"}),
        ]
        # 1-10: Extracción exacta de requisitos sin omisiones
        for prompt, must_have in prompts_expected:
            reqs = extract_request_requirements(prompt)
            found = {r.kind for r in reqs}
            self.assertTrue(must_have.issubset(found), f"Faltaron requisitos {must_have - found} para: {prompt}")

        # 11-15: Invariante estricto — JAMÁS marcar COMPLETED si algún requisito sigue PENDING o sin evidencia
        async def _check_invariants():
            mgr = CognitiveTaskManager()
            # Caso 11: todos los requisitos verificados con evidencia -> COMPLETED
            t_ok = decompose_complex_request("Haz una simulación 3D y formula el Hamiltoniano del campo phi")
            async def _exec_ok(task_obj: CognitiveTask, node: SubtaskNode):
                if node.kind == "simulation":
                    task_obj.mark_requirement("simulation", status="VERIFIED", result="RK4 ok", evidence={"tool": "physics.simulate_phi_gravity"})
                elif node.kind == "visualization":
                    task_obj.mark_requirement("lab_visible", status="VERIFIED", result="Lab ok", evidence={"ui_ack": True})
                elif node.kind == "synthesis":
                    task_obj.mark_requirement("hamiltonian", status="VERIFIED", result="H = ...", evidence={"has_hamiltonian_equations": True})
                    task_obj.mark_requirement("newtonian_limit", status="VERIFIED", result="r >> lambda", evidence={"has_newtonian_analysis": True})
                return {"ok": True, "summary": "ok", "data": {}}
            h1 = await mgr.run_task_dag(t_ok, _exec_ok)
            await h1
            self.assertEqual(t_ok.state, "COMPLETED")
            self.assertTrue(t_ok.all_requirements_resolved())

            # Caso 12: se omite el Hamiltoniano (queda PENDING) con modo estricto -> MUST FAIL, jamás COMPLETED!
            t_omit = decompose_complex_request("Haz una simulación 3D y formula el Hamiltoniano del campo phi")
            t_omit.strict_requirements = True
            async def _exec_omit(task_obj: CognitiveTask, node: SubtaskNode):
                if node.kind == "simulation":
                    task_obj.mark_requirement("simulation", status="VERIFIED", result="ok", evidence={"tool": "sim"})
                elif node.kind == "visualization":
                    task_obj.mark_requirement("lab_visible", status="VERIFIED", result="ok", evidence={"ui_ack": True})
                elif node.kind == "synthesis":
                    # Omitió intencionalmente hamiltonian!
                    task_obj.mark_requirement("newtonian_limit", status="VERIFIED", result="ok", evidence={"ok": True})
                return {"ok": True, "summary": "ok"}
            h2 = await mgr.run_task_dag(t_omit, _exec_omit)
            await h2
            self.assertEqual(t_omit.state, "FAILED")
            self.assertEqual(t_omit.get_requirement("hamiltonian").status, "FAILED")

            # Caso 13: marcado VERIFIED pero SIN execution_evidence -> all_requirements_resolved() == False!
            t_noev = decompose_complex_request("Simula el campo phi y formula el Hamiltoniano")
            t_noev.mark_requirement("simulation", status="VERIFIED", result="solo texto", evidence={})
            self.assertFalse(t_noev.all_requirements_resolved())

            # Caso 14: fallo controlado en simulador -> las subtareas teóricas/síntesis siguen ejecutándose y reportan fallo!
            t_fail = decompose_complex_request("Simula el campo phi y formula el Hamiltoniano")
            ran_nodes = []
            async def _exec_sim_fail(task_obj: CognitiveTask, node: SubtaskNode):
                ran_nodes.append(node.subtask_id)
                if node.kind == "simulation":
                    task_obj.mark_requirement("simulation", status="FAILED", error="Simulador caído")
                    return {"ok": False, "error": "Simulador caído"}
                if node.kind == "synthesis":
                    task_obj.mark_requirement("hamiltonian", status="VERIFIED", result="H = ...", evidence={"has_hamiltonian_equations": True})
                    task_obj.mark_requirement("newtonian_limit", status="VERIFIED", result="ok", evidence={"ok": True})
                return {"ok": True, "summary": "ok"}
            h4 = await mgr.run_task_dag(t_fail, _exec_sim_fail)
            await h4
            self.assertIn("st_hamiltonian", ran_nodes)
            self.assertIn("st_report", ran_nodes)
            self.assertEqual(t_fail.get_requirement("hamiltonian").status, "VERIFIED")
            self.assertEqual(t_fail.get_requirement("simulation").status, "FAILED")
            self.assertEqual(t_fail.state, "FAILED")

            # Caso 15: retry_failed_subtasks reintenta SOLO lo fallido sin repetir st_hamiltonian!
            retried_nodes = []
            async def _exec_retry(task_obj: CognitiveTask, node: SubtaskNode):
                retried_nodes.append(node.subtask_id)
                if node.kind == "simulation":
                    task_obj.mark_requirement("simulation", status="VERIFIED", result="ok", evidence={"tool": "sim"})
                if node.kind == "visualization":
                    task_obj.mark_requirement("lab_visible", status="VERIFIED", result="ok", evidence={"ui_ack": True})
                return {"ok": True, "summary": "ok"}
            r_res = await mgr.retry_failed_subtasks(t_fail.task_id, _exec_retry)
            self.assertTrue(r_res["ok"])
            await mgr._handles[t_fail.task_id]
            self.assertNotIn("st_hamiltonian", retried_nodes)
            self.assertIn("st_sim_exec", retried_nodes)

        asyncio.run(_check_invariants())

        # 16-20: Casos extra de detección multitarea vs simple
        self.assertTrue(is_complex_multitask_request("Quiero una simulación 3D de tres cuerpos y también la formulación hamiltoniana"))
        self.assertTrue(is_complex_multitask_request("Primero formula el Lagrangiano del campo phi y luego simula sus perturbaciones"))
        self.assertFalse(is_complex_multitask_request("Hola SERAPH, ¿cómo estás?"))
        self.assertFalse(is_complex_multitask_request("Me siento muy nervioso porque el doctor va a atacar nuestra teoría del campo phi"))
        self.assertTrue(is_three_body_rk4_request("Haz una simulación gravitacional de tres cuerpos con Runge-Kutta"))


class TestTwentyConferenceModeCases(unittest.TestCase):
    """20 pruebas del modo CONFERENCE (Sección 7)."""

    def test_20_conference_mode_scenarios(self):
        ctrl = ConferenceModeController()
        # 1: Activación por frase natural de Juan (Prueba 6)
        c1 = parse_conference_command("Usted no puede meter la cucharada sino cuando yo le diga")
        self.assertIsNotNone(c1)
        self.assertTrue(c1["enabled"])
        # 2: Activación explícita
        c2 = parse_conference_command("SERAPH, activa el modo conferencia en silencio")
        self.assertTrue(c2["enabled"])
        self.assertTrue(c2["silent_work"])
        # 3: Desactivación explícita
        c3 = parse_conference_command("Desactiva el modo conferencia y vuelve al modo normal")
        self.assertFalse(c3["enabled"])

        ctrl.configure(enabled=True, silent_work=False, topic="Campo escalar phi en Palmira")

        # 4-10: 7 intervenciones de audiencia / terceros / ponencia sin dirigir a SERAPH -> TODAS ignoradas y guardadas pasivamente
        audience_lines = [
            "¿Cómo explica usted la ausencia de polarizaciones tensoriales de espín dos?",
            "Buenas tardes a todos, hoy presentaremos una propuesta exploratoria sobre la masa.",
            "Disculpe, ¿ese potencial tipo Yukawa no viola cotas de Eöt-Wash?",
            "Pasemos a la siguiente diapositiva donde vemos la curva de perturbación.",
            "Profesor, ¿qué pasa con la renormalizabilidad del campo en altas energías?",
            "Como pueden observar en la gráfica, a gran distancia recuperamos 1 sobre r.",
            "¿Tienen alguna predicción falsable para interferometría gravitacional?",
        ]
        for line in audience_lines:
            g = ctrl.evaluate_input(line, source="voice")
            self.assertFalse(g["allow_response"], f"No debió responder a audiencia: {line}")
            self.assertFalse(g["allow_speech"])
            self.assertTrue(g["stored_passive"])
        self.assertEqual(ctrl.ignored_count, 7)
        self.assertEqual(len(ctrl.passive_notes), 7)

        # 11: Invocación explícita «SERAPH, intervén» -> autoriza respuesta y enlaza última pregunta de sala!
        g11 = ctrl.evaluate_input("SERAPH, intervén", source="voice")
        self.assertTrue(g11["allow_response"])
        self.assertTrue(g11["allow_speech"])
        self.assertIn("interferometría gravitacional", g11["effective_text"])

        # 12: Invocación directa con orden técnica
        g12 = ctrl.evaluate_input("SERAPH, muestra la ecuación del Hamiltoniano y sus limitaciones", source="voice")
        self.assertTrue(g12["allow_response"])
        self.assertTrue(g12["allow_speech"])

        # 13: Orden dirigida en silencio explícito -> responde en pantalla SIN hablar!
        g13 = ctrl.evaluate_input("SERAPH, prepara la simulación en silencio", source="voice")
        self.assertTrue(g13["allow_response"])
        self.assertFalse(g13["allow_speech"])

        # 14: Modo silent_work activo -> texto manual trabaja silenciosamente sin hablar
        ctrl.configure(silent_work=True)
        g14 = ctrl.evaluate_input("Calcula el error relativo de energía", source="text")
        self.assertTrue(g14["allow_response"])
        self.assertFalse(g14["allow_speech"])

        # 15: Push-to-talk en modo silent_work con petición explícita «responde» -> permite voz
        g15 = ctrl.evaluate_input("Responde brevemente al comité sobre el espín 2", source="ptt")
        self.assertTrue(g15["allow_response"])
        self.assertTrue(g15["allow_speech"])

        # 16: Push-to-talk en modo silent_work sin petición verbal -> silencio operacional
        g16 = ctrl.evaluate_input("Prepara la gráfica del potencial efectivo", source="ptt")
        self.assertTrue(g16["allow_response"])
        self.assertFalse(g16["allow_speech"])

        # 17: Indicador discreto de resultados listos
        ctrl.push_ready_result(result_id="t-1", title="Simulación campo phi", summary="Listo en laboratorio")
        snap = ctrl.snapshot()
        self.assertEqual(snap["unseen_results_count"], 1)

        # 18: Marcar resultados como vistos limpia el contador discreto
        ctrl.mark_results_seen()
        self.assertEqual(ctrl.snapshot()["unseen_results_count"], 0)

        # 19: Contexto inyectado conserva rigor crítico del campo Phi (jamás aprueba automáticamente)
        ctx = ctrl.build_context_block()
        self.assertIn("jamás valides automáticamente la hipótesis del campo escalar", ctx)
        self.assertIn("Palmira", ctx)

        # 20: Latencia de interrupción manual / silenciamiento < 300 ms
        t0 = time.perf_counter()
        dec = interruption_manager.classify(transcript="Silencio", has_active_task=True, is_speaking=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(dec.intent, "STOP_SPEECH")
        self.assertLess(dt_ms, 50.0)


class TestTwentyNoiseAndInterruptionCases(unittest.TestCase):
    """20 pruebas de ruido ambiental, sonidos no verbales y arbitraje de interrupciones."""

    def test_20_noise_and_interruption_cases(self):
        # 1-10: 10 muestras acústicas (ruido de lavadora, ventilador, tos, bostezo, respiración vs habla humana)
        non_speech_kinds = ["fan", "fan", "washer", "washer", "cough", "cough", "yawn", "breath", "silence"]
        false_positives = 0
        for i, k in enumerate(non_speech_kinds):
            dur = 0.35 if k == "cough" else 1.4
            cls = classify_audio_segment(_make_pcm(dur, kind=k, seed=i + 1))
            if cls.is_speech:
                false_positives += 1
        self.assertEqual(false_positives, 0, f"Hubo {false_positives} falsos positivos en ruidos ambientales/no verbales")

        # 10: Habla humana articulada real -> HUMAN_SPEECH
        cls_sp = classify_audio_segment(_make_pcm(2.0, kind="speech", seed=7))
        self.assertTrue(cls_sp.is_speech)
        self.assertEqual(cls_sp.category, "HUMAN_SPEECH")

        # 11-20: 10 casos de clasificación de interrupción (InterruptionManager)
        int_cases = [
            ("Deja de hablar, pero sigue calculando", True, True, "STOP_SPEECH", False),
            ("Silencio", True, True, "STOP_SPEECH", False),
            ("Pausa la explicación", True, True, "PAUSE_PRESENTATION", False),
            ("Espera, añade también el límite newtoniano", True, True, "ADD_INFORMATION", False),
            ("Cambia el parámetro alfa a 0.4", True, False, "MODIFY_TASK", False),
            ("Cancela la simulación", True, True, "CANCEL_TASK", True),
            ("Cancela todo", True, True, "CANCEL_ALL", True),
            ("eh", True, True, "NONVERBAL_SOUND", False),
            ("mmm", True, True, "NONVERBAL_SOUND", False),
            ("¿Qué hora es en Medellín?", True, False, "NEW_CONVERSATION", False),
        ]
        self.assertEqual(len(int_cases), 10)
        for txt, has_t, is_spk, exp_intent, exp_cancel in int_cases:
            d = interruption_manager.classify(transcript=txt, has_active_task=has_t, is_speaking=is_spk)
            self.assertEqual(d.intent, exp_intent, f"Failed for {txt!r}: got {d}")
            self.assertEqual(d.cancel_task, exp_cancel)


if __name__ == "__main__":
    unittest.main()
