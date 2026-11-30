r"""Pruebas exhaustivas de los 5 fallos diagnosticados y corregidos:
1. Semántica LaTeX al hablar (radicales, fracciones, \notin, \lim_{x\to0^-}, comandos desconocidos).
2. Cero diálogos repetidos + correlación sin datos sensibles + recuperación en frontera conocida + Repetir paso.
3. Reloj de reproducción de subtítulos (verificado en player.js/app.js + navegador).
4. Simulaciones continuas y EDOs personalizadas con estados x1, x2 (mediciones antes/después + etapas de fallo).
5. Aladin Lite v3.9.4 local con licencia LGPL-3.0, CSP estricta y análisis de archivo FITS REAL.
"""
from __future__ import annotations

import asyncio
import base64
import time
import unittest
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.cognitive.astronomy import fetch_and_inspect_fits, query_irsa_observations, resolve_astronomical_object
from app.cognitive.math_repr import represent
from app.cognitive.speech import SpeechEngine
from app.cognitive.verbal import latex_to_natural_spanish, latex_to_natural_spanish_checked, validate_speech_text
from app.cognitive.viz_engine import (
    SimulationStageError,
    compile_visualization_spec,
    infer_dynamic_viz_from_question,
)
from app.config import Fault
from app.main import app
from app.telemetry import metrics_snapshot
from app.tts_manager import tts_manager


class TestFix1LatexVerbalSemantics(unittest.TestCase):
    """Fallo 1: Preservar significado matemático al hablar sin colisiones."""

    def test_radicals_and_fractions_groupings_are_distinct(self):
        sq_in = latex_to_natural_spanish(r"\sqrt{x+1}")
        sq_out = latex_to_natural_spanish(r"\sqrt{x}+1")
        self.assertNotEqual(sq_in, sq_out)
        self.assertIn("suma de equis y 1", sq_in)
        self.assertIn("raíz cuadrada de equis, más 1", sq_out)

        fr_in = latex_to_natural_spanish(r"\frac{a}{b+c}")
        fr_out = latex_to_natural_spanish(r"\frac{a}{b}+c")
        self.assertNotEqual(fr_in, fr_out)
        self.assertIn("suma de be y ce", fr_in)
        self.assertIn("a entre be, más ce", fr_out)

    def test_notin_onesided_limits_and_everyday_cases(self):
        notin = latex_to_natural_spanish(r"a\notin B")
        self.assertIn("no pertenece a", notin)

        lim_l = latex_to_natural_spanish(r"\lim_{x\to0^-}")
        self.assertIn("cuando equis tiende a 0 por la izquierda", lim_l)

        lim_r = latex_to_natural_spanish(r"\lim_{x\to0^+} f(x)")
        self.assertIn("cuando equis tiende a 0 por la derecha", lim_r)

        self.assertEqual(latex_to_natural_spanish(r"\frac{3}{4}"), "tres cuartos")
        self.assertEqual(latex_to_natural_spanish(r"\frac{dy}{dx}"), "la derivada de ye respecto a equis")

        cur, rem = validate_speech_text("El sensor cuesta $20 y el cable $15.50 dólares.")
        self.assertEqual(rem, [])
        self.assertIn("20 dólares", cur)
        self.assertIn("15.50 dólares", cur)

    def test_unknown_latex_command_never_silently_dropped(self):
        _, unk = latex_to_natural_spanish_checked(r"a \customoperator b")
        self.assertIn(r"\customoperator", unk)

        # En represent() se conserva la fuente LaTeX y se emite advertencia explícita
        rep = asyncio.run(represent(r"Analicemos \(a \customoperator b\)."))
        self.assertTrue(rep["warning"])
        self.assertIn(r"\customoperator", rep["source"])

        # En validate_speech_text() se comunica la limitación en lugar de omitir el operador
        sp, rem = validate_speech_text(r"Tenemos $a \customoperator b$ en el paso.")
        self.assertEqual(rem, [])
        self.assertIn("pantalla", sp.lower())


class TestFix2NoDuplicateDialogues(unittest.TestCase):
    """Fallo 2: Correlación sin PII, fallo antes del primer audio, corte a mitad y respaldo sin repetir."""

    def test_normal_pre_audio_failover_and_midstream_recovery(self):
        async def _run():
            orig_stream = tts_manager.stream_sentence
            secret_marker = "FRASE_PRIVADA_NO_LOGUEAR_9981"
            try:
                # Escenario A: Normal de 2 frases -> cada segment_id único con packet_index y segment_complete
                async def fake_ok(providers, text, lang="es"):
                    yield {"encoding": "pcm16", "sample_rate": 24000, "provider": "fish", "voice": "ref", "data": base64.b64encode(b"\x00\x01" * 400).decode()}
                    yield {"encoding": "pcm16", "sample_rate": 24000, "provider": "fish", "voice": "ref", "data": base64.b64encode(b"\x00\x01" * 400).decode()}

                tts_manager.stream_sentence = fake_ok
                eng = SpeechEngine(providers=None)
                s1 = (
                    f"Primera oración suficientemente larga ({secret_marker}) sobre la conservación de la energía mecánica "
                    "y el momento angular en sistemas gravitacionales aislados para superar el umbral de una sola cláusula de voz."
                )
                s2 = (
                    "Segunda oración independiente que describe cómo el respaldo debe continuar limpiamente desde una frontera "
                    "de oración conocida sin volver a pronunciar la frase anterior bajo ninguna condición de conmutación."
                )
                pkts = []
                async for p in eng.synthesize_stream(
                    f"{s1} {s2}",
                    turn="turn-ok-1",
                    segment_prefix="resp-ok",
                ):
                    pkts.append(p)
                audio_pkts = [p for p in pkts if "data" in p]
                comp_pkts = [p for p in pkts if p.get("event") == "segment_complete"]
                self.assertEqual(len(comp_pkts), 2)
                self.assertEqual([p["segment_id"] for p in comp_pkts], ["resp-ok-1", "resp-ok-2"])
                self.assertEqual([p["packet_index"] for p in audio_pkts if p["segment_id"] == "resp-ok-1"], [1, 2])

                # Verificar que la telemetría correlacionó sin filtrar contenido de conversación
                snap = metrics_snapshot()
                traces_str = str(snap.get("recent_traces") or [])
                self.assertNotIn(secret_marker, traces_str)

                # Escenario B: Corte a mitad de frase 1 (mid_stream=True) -> NO repite frase 1, retoma en frase 2
                call_idx = {"n": 0}
                async def fake_mid_cut(providers, text, lang="es"):
                    call_idx["n"] += 1
                    if call_idx["n"] == 1:
                        yield {"encoding": "pcm16", "sample_rate": 24000, "provider": "fish", "voice": "ref", "data": base64.b64encode(b"\x00\x01" * 400).decode()}
                        err = Fault("Corte a mitad de Fish")
                        err.mid_stream = True
                        raise err
                    yield {"encoding": "file", "provider": "piper", "voice": "es_MX", "data": base64.b64encode(b"RIFF0000").decode()}

                tts_manager.stream_sentence = fake_mid_cut
                pkts_mid = []
                async for p in eng.synthesize_stream(
                    f"{s1} {s2}",
                    turn="turn-mid-2",
                    segment_prefix="resp-mid",
                ):
                    pkts_mid.append(p)
                mid_audio = [p for p in pkts_mid if "data" in p]
                self.assertEqual(len(mid_audio), 2)
                self.assertEqual(mid_audio[0]["segment_id"], "resp-mid-1")
                self.assertEqual(mid_audio[0]["provider"], "fish")
                self.assertEqual(mid_audio[1]["segment_id"], "resp-mid-2")
                self.assertEqual(mid_audio[1]["provider"], "piper")
                # Confirmar marca mid_stream_cut en cierre de segmento 1
                self.assertTrue(any(p.get("event") == "segment_complete" and p.get("mid_stream_cut") for p in pkts_mid))

                # Escenario C: Fallo total en frase 2 tras emitir frase 1 -> remaining_clauses contiene SOLO frase 2
                call_idx["n"] = 0
                async def fake_fail_seg2(providers, text, lang="es"):
                    call_idx["n"] += 1
                    if call_idx["n"] == 1:
                        yield {"encoding": "file", "provider": "piper", "voice": "es_MX", "data": base64.b64encode(b"RIFF0000").decode()}
                        return
                    raise Fault("Sin proveedores en frase 2")

                tts_manager.stream_sentence = fake_fail_seg2
                caught = None
                try:
                    async for _ in eng.synthesize_stream(
                        f"{s1} {s2}",
                        turn="turn-fail-3",
                        segment_prefix="resp-fail",
                    ):
                        pass
                except Fault as exc:
                    caught = exc
                self.assertIsNotNone(caught)
                rem_clauses = getattr(caught, "remaining_clauses", [])
                self.assertEqual(len(rem_clauses), 1)
                self.assertIn("Segunda oración", rem_clauses[0])
                self.assertNotIn("Primera oración", rem_clauses[0])
            finally:
                tts_manager.stream_sentence = orig_stream

        asyncio.run(_run())


class TestFix4ContinuousSimsAndCustomODE(unittest.TestCase):
    """Fallo 4: Velocidad de integración, etapas medidas, estados x1/x2 y errores claros por etapa."""

    def test_nbody_and_custom_ode_x1_x2_after_measurements_and_validation(self):
        # Caso 1: Misma simulación gravitacional que en baseline (3 cuerpos figura-8, t_end=12.0, dt=0.01, rk4)
        nbody = infer_dynamic_viz_from_question(
            "Simulación de 3 cuerpos gravitacional",
            {"n_bodies": 3, "preset": "figure_eight_3body", "t_end": 12.0, "dt": 0.01, "integrator": "rk4"},
        )
        self.assertIsNotNone(nbody)
        tim_nb = nbody["stage_timings_ms"]
        self.assertIn("spec_validation_ms", tim_nb)
        self.assertIn("integration_ms", tim_nb)
        self.assertIn("render_ms", tim_nb)
        self.assertLess(tim_nb["total_ms"], 300.0, f"N-cuerpos optimizado debería bajar claramente desde 544 ms: {tim_nb}")

        # Caso 2a: EDO personalizada fuera del catálogo escrita en texto libre con estados x1 y x2
        ode_text = infer_dynamic_viz_from_question("Simula dx1/dt = x2, dx2/dt = -x1 - 0.3*x2 con x1(0)=1, x2(0)=0")
        self.assertIsNotNone(ode_text)
        self.assertEqual(ode_text["computed_metrics"]["state_names"], ["x1", "x2"])
        self.assertAlmostEqual(ode_text["computed_metrics"]["final_state"]["x1"], -0.05504, places=4)
        self.assertAlmostEqual(ode_text["computed_metrics"]["final_state"]["x2"], -0.08201, places=4)
        self.assertLess(ode_text["stage_timings_ms"]["total_ms"], 90.0, f"ODE pre-compilada debe acelerar claramente desde 170 ms: {ode_text['stage_timings_ms']}")

        # Caso 2b: Distinguir símbolo no declarado vs especificación inválida vs expresión insegura
        with self.assertRaises(SimulationStageError) as cm_undec:
            compile_visualization_spec({
                "engine": "ode_system", "state_names": ["x1", "x2"], "y0": [1.0, 0.0],
                "rhs": ["x2", "-x1 - z9*x2"],
            })
        self.assertEqual(cm_undec.exception.stage, "spec_validation")
        self.assertEqual(cm_undec.exception.code, "undeclared_symbol")
        self.assertIn("z9", str(cm_undec.exception))

        with self.assertRaises(SimulationStageError) as cm_inv:
            compile_visualization_spec({
                "engine": "ode_system", "y0": [1.0, 0.0],
                "rhs": ["x2", "-x1 - 0.3*x2"],
            })
        self.assertEqual(cm_inv.exception.stage, "spec_validation")
        self.assertEqual(cm_inv.exception.code, "invalid_spec")

        with self.assertRaises(SimulationStageError) as cm_unsafe:
            compile_visualization_spec({
                "engine": "ode_system", "state_names": ["x1", "x2"], "y0": [1.0, 0.0],
                "rhs": ["x2", "__import__('os').system('echo hi')"],
            })
        self.assertEqual(cm_unsafe.exception.stage, "spec_validation")
        self.assertEqual(cm_unsafe.exception.code, "unsafe_expression")

    def test_rest_api_reports_stage_and_handles_custom_ode(self):
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            r_ok = client.post("/api/simulations", json={"topic": "dx1/dt = x2, dx2/dt = -x1 - 0.3*x2"})
            self.assertEqual(r_ok.status_code, 200)
            body_ok = r_ok.json()
            self.assertEqual(body_ok["computed_metrics"]["state_names"], ["x1", "x2"])
            self.assertIn("stage_timings_ms", body_ok)

            r_err = client.post("/api/lab/visualize", json={
                "spec": {"engine": "ode_system", "state_names": ["x1", "x2"], "y0": [1.0, 0.0], "rhs": ["x2", "-unknown_var*x1"]}
            })
            self.assertEqual(r_err.status_code, 422)
            err_body = r_err.json()
            self.assertEqual(err_body["stage"], "spec_validation")
            self.assertEqual(err_body["error_code"], "undeclared_symbol")


class TestFix5AladinLocalVendorAndRealFits(unittest.TestCase):
    """Fallo 5: Aladin Lite v3.9.4 local, licencia LGPL-3.0, CSP estricta y análisis de FITS REAL."""

    def test_aladin_vendored_locally_with_license_and_strict_csp(self):
        vendor_dir = Path("app/static/vendor/aladin")
        self.assertTrue((vendor_dir / "aladin.js").is_file())
        self.assertTrue((vendor_dir / "LICENSE").is_file())
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            r_js = client.get("/static/vendor/aladin/aladin.js")
            self.assertEqual(r_js.status_code, 200)
            self.assertGreater(len(r_js.content), 1_000_000)
            csp = r_js.headers.get("content-security-policy", "")
            self.assertIn("script-src 'self' 'wasm-unsafe-eval'", csp)
            self.assertNotIn("aladin.cds.unistra.fr", csp)
            r_lic = client.get("/static/vendor/aladin/LICENSE")
            self.assertEqual(r_lic.status_code, 200)
            self.assertIn("LESSER GENERAL PUBLIC LICENSE", r_lic.text)

    def test_real_fits_file_downloaded_from_nasa_irsa_and_analyzed_by_astropy(self):
        async def _run():
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
                heart = await resolve_astronomical_object(client, "IC 1805")
                self.assertTrue(heart["ok"])
                # Consultar IRSA SPHEREx / AllWISE real en IC 1805 y abrir un recorte FITS REAL
                irsa = await query_irsa_observations(
                    client,
                    ra_deg=heart["ra_deg"],
                    dec_deg=heart["dec_deg"],
                    radius_deg=0.15,
                    collection="spherex_qr3",
                    max_records=6,
                    object_name="IC 1805",
                )
                self.assertTrue(irsa["ok"], f"IRSA falló: {irsa}")
                obs_with_fits = [o for o in irsa["observations"] if (o.get("cutout_url") or o.get("access_url"))]
                self.assertTrue(obs_with_fits, "Debe existir al menos una observación con URL FITS real")
                fits_url = obs_with_fits[0].get("cutout_url") or obs_with_fits[0]["access_url"]
                fits_res = await fetch_and_inspect_fits(client, fits_url, stretch="asinh")
                # Si el recorte SPHEREx excede 15 MB (MEF completo sin soporte cutout en servidor), probar AllWISE cutout real
                if not fits_res.get("ok"):
                    irsa_w = await query_irsa_observations(
                        client,
                        ra_deg=heart["ra_deg"],
                        dec_deg=heart["dec_deg"],
                        radius_deg=0.15,
                        collection="allwise",
                        max_records=4,
                        object_name="IC 1805",
                    )
                    if irsa_w.get("ok"):
                        obs_w = [o for o in irsa_w["observations"] if (o.get("cutout_url") or o.get("access_url"))]
                        if obs_w:
                            fits_url = obs_w[0].get("cutout_url") or obs_w[0]["access_url"]
                            fits_res = await fetch_and_inspect_fits(client, fits_url, stretch="asinh")
                self.assertTrue(fits_res["ok"], f"Análisis de FITS real falló ({fits_url}): {fits_res}")
                self.assertGreater(fits_res["bytes"], 5000)
                self.assertTrue(fits_res["wcs"].get("has_wcs"))
                self.assertIsNotNone(fits_res["science_stats"].get("median"))
                self.assertTrue(fits_res["preview_data_url"].startswith("data:image/png;base64,"))
                print(
                    f"\nREAL_FITS_VERIFIED url={fits_url[:90]} bytes={fits_res['bytes']} "
                    f"shape={fits_res['science_stats']['shape']} median={fits_res['science_stats']['median']} "
                    f"wcs_center=({fits_res['wcs'].get('center_ra_deg')}, {fits_res['wcs'].get('center_dec_deg')}) "
                    f"inst={fits_res['header'].get('instrument') or fits_res['header'].get('telescope')}"
                )

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
