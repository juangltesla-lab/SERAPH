"""Pruebas integrales reales (Secciones 38-42):
- Ejecución real de recordatorios (60s y disparo real con delta_s, persistencia SQLite, cero HTML).
- Registro selectivo de herramientas por familia + metadatos enriquecidos.
- Integridad verbal y subtítulos (N cuerpos vs newtons vs norte, griegas sin duplicación, tensores).
- Consultas astronómicas EN VIVO (CDS Sesame, ESA Gaia DR3, NASA Exoplanet Archive, NASA/IPAC IRSA,
  Astropy FITS+WCS, NASA/JPL Horizons) + procedencia y FUTURE_INTEGRATIONS honestas.
- Búsqueda web externa EN VIVO + protección SSRF + detección X-Frame-Options/CSP.
- Gravitación relativista 1PN (EIH) vs Newton + payload de reproducción continua interpolada + p50/p95.
"""
from __future__ import annotations

import asyncio
import io
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
from fastapi.testclient import TestClient

from app.cognitive.astronomy import (
    FUTURE_INTEGRATIONS,
    _inspect_fits_bytes,
    fetch_and_inspect_fits,
    query_exoplanets,
    query_gaia_region,
    query_horizons_vectors,
    query_irsa_observations,
    resolve_astronomical_object,
)
from app.cognitive.event_engine import EventEngine
from app.cognitive.temporal import TemporalService
from app.cognitive.verbal import validate_speech_text
from app.cognitive.viz_engine import infer_dynamic_viz_from_question
from app.cognitive.web_access import inspect_public_url, validate_public_url, web_search_external
from app.main import app
from app.storage import Profile
from app.telemetry import metrics_snapshot, record
from app.tools import tool_registry


class TestActionExecutionAndReminders(unittest.TestCase):
    """Sección 38: Ejecución real de acciones, 60s reminder y cero HTML falso."""

    def test_exact_spanish_reminder_word_order_and_real_sqlite_execution(self):
        prompt = "SERAPH, dentro de un minuto recuérdame estudiar mecánica de fluidos"
        plan = tool_registry.match_local_autonomous_plan(prompt)
        self.assertIsNotNone(plan, "Debe enrutarse deterministamente sin caer en HTML")
        self.assertEqual(plan[0][0], "reminder.create")
        args = plan[0][1]
        self.assertIn("mecánica de fluidos", args["description"].lower())
        self.assertIn("minuto", args["when"].lower())

        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "seraph_test.db"
            prof = Profile(db_path)
            temp = TemporalService(prof)

            class DummySession:
                temporal = temp
                session_started_mono = 0.0

            res = asyncio.run(
                tool_registry.execute(
                    "reminder.create",
                    args,
                    {"profile": prof, "session": DummySession()},
                    execution_id="test-rem-60s",
                )
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["state"], "completed")
            self.assertNotIn("<html", res["summary"].lower())
            self.assertNotIn("<style", res["summary"].lower())
            ev = res["data"]
            self.assertEqual(ev["kind"], "reminder")
            self.assertIn("mecánica de fluidos", ev["description"].lower())

            # Persistencia tras reinicio de TemporalService
            temp2 = TemporalService(Profile(db_path))
            pending = temp2.list_events(status="pending")
            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0]["id"], ev["id"])

            # Modificar y cancelar realmente
            upd = temp2.update_event(ev["id"], description="Estudiar Navier-Stokes")
            self.assertEqual(upd["description"], "Estudiar Navier-Stokes")
            self.assertTrue(temp2.cancel_event(ev["id"]))
            self.assertEqual(len(temp2.list_events(status="pending")), 0)

    def test_real_scheduler_firing_with_delta_s(self):
        async def _run():
            with tempfile.TemporaryDirectory() as td:
                db_path = Path(td) / "seraph_fire.db"
                prof = Profile(db_path)
                temp = TemporalService(prof)
                eng = EventEngine(temp, prof)
                fired = []

                class DummySession:
                    async def handle_proactive_event(self, ev):
                        fired.append(ev)

                eng.register_session(DummySession())
                due_dt = temp.now_dt() + timedelta(seconds=1.1)
                ev = temp.create_event(
                    kind="reminder",
                    description="Estudiar mecánica de fluidos",
                    scheduled_at=due_dt.isoformat(),
                )
                eng.start()
                try:
                    for _ in range(25):
                        if fired:
                            break
                        await asyncio.sleep(0.25)
                finally:
                    await eng.stop()

                self.assertEqual(len(fired), 1, "El recordatorio debe dispararse realmente")
                payload = fired[0].payload
                self.assertIn("scheduled_at", payload)
                self.assertIn("fired_at", payload)
                self.assertIn("delta_s", payload)
                self.assertLessEqual(abs(payload["delta_s"]), 3.5)
                self.assertTrue(fired[0].speak)
                # Verificar auditoría en execution_history del evento en SQLite
                ev_after = temp.get_event(ev["id"])
                self.assertIsNotNone(ev_after)
                hist = ev_after.get("execution_history") or []
                self.assertTrue(any("delta_s" in h and "fired_at" in h for h in hist), f"Historial sin delta_s: {hist}")

        asyncio.run(_run())

    def test_selective_tool_family_discovery_and_metadata(self):
        all_tools = tool_registry.list_tools()
        self.assertGreaterEqual(len(all_tools), 65)
        for t in all_tools:
            self.assertIn("family", t)
            self.assertIn("timeout_s", t)
            self.assertIn("recoverable", t)
            self.assertIn("cancellable", t)

        astro_decls = tool_registry.declarations_for_query("Consulta Gaia DR3 alrededor de la Nebulosa del Corazón")
        self.assertIsNotNone(astro_decls)
        self.assertLess(len(astro_decls), 25, "El descubrimiento selectivo debe filtrar familias")
        names = {d["name"] for d in astro_decls}
        self.assertIn("astro__query_gaia", names)
        self.assertNotIn("conversation__delete", names)

        casual_decls = tool_registry.declarations_for_query("¿Por qué el cielo es azul al atardecer?")
        self.assertIsNone(casual_decls)


class TestVerbalAndSubtitleIntegrity(unittest.TestCase):
    """Sección 39: N contextual, griegas sin duplicación y tensores limpios."""

    def test_contextual_n_greek_and_tensors(self):
        s1, _ = validate_speech_text("Simulación de N cuerpos con N = 5 masas y fuerza de 10 N en latitud 45° N.")
        self.assertIn("ene cuerpos", s1.lower())
        self.assertIn("ene igual a 5", s1.lower())
        self.assertIn("10 newtons", s1.lower())
        self.assertIn("norte", s1.lower())

        s2, _ = validate_speech_text(r"El factor gamma ($\gamma$) y beta (β) aparecen con gamma gamma en $T^{\mu}_{\nu}$.")
        self.assertNotIn("gamma gamma", s2.lower())
        self.assertNotIn("beta beta", s2.lower())
        self.assertNotIn("$", s2)
        self.assertNotIn("\\", s2)
        self.assertIn("mu", s2.lower())
        self.assertIn("nu", s2.lower())


class TestLiveAstronomyIntegrations(unittest.TestCase):
    """Sección 40: Pruebas reales contra archivos oficiales de astronomía y Astropy."""

    def test_live_sesame_gaia_exoplanets_irsa_horizons_and_astropy(self):
        async def _run():
            async with httpx.AsyncClient(timeout=25.0) as client:
                # 1. CDS Sesame: Nebulosa del Corazón + Estrella de Barnard
                heart = await resolve_astronomical_object(client, "Nebulosa del Corazón")
                self.assertTrue(heart["ok"], f"Sesame falló para Heart Nebula: {heart}")
                self.assertAlmostEqual(heart["ra_deg"], 38.2, delta=1.5)
                self.assertAlmostEqual(heart["dec_deg"], 61.45, delta=1.5)
                self.assertEqual(heart["provenance"]["data_category"], "observational_catalog")

                barnard = await resolve_astronomical_object(client, "estrella de Barnard")
                self.assertTrue(barnard["ok"], f"Sesame falló para Barnard: {barnard}")
                self.assertAlmostEqual(barnard["ra_deg"], 269.45, delta=0.5)

                # 2. ESA Gaia DR3 TAP en vivo
                gaia = await query_gaia_region(
                    client,
                    ra_deg=barnard["ra_deg"],
                    dec_deg=barnard["dec_deg"],
                    radius_arcmin=3.0,
                    limit=8,
                    object_name=barnard["canonical_name"],
                )
                self.assertTrue(gaia["ok"], f"Gaia DR3 falló: {gaia}")
                self.assertGreater(gaia["count"], 0)
                self.assertIn("distance_reliable", gaia["sources"][0])
                self.assertEqual(gaia["provenance"]["mission"], "ESA Gaia")

                # 3. NASA Exoplanet Archive TAP en vivo (TRAPPIST-1)
                exo = await query_exoplanets(client, query="TRAPPIST-1", table="pscomppars", limit=10)
                self.assertTrue(exo["ok"], f"Exoplanet Archive falló: {exo}")
                self.assertGreaterEqual(exo["count"], 7)
                self.assertIn("pscomppars", exo["scientific_note"])

                # 4. NASA/IPAC IRSA SIA2 en vivo (SPHEREx / AllWISE / 2MASS en IC 1805)
                irsa = await query_irsa_observations(
                    client,
                    ra_deg=heart["ra_deg"],
                    dec_deg=heart["dec_deg"],
                    radius_deg=0.2,
                    collection="spherex_qr3",
                    max_records=6,
                    object_name=heart["canonical_name"],
                )
                self.assertTrue(irsa["ok"], f"IRSA SIA2 falló: {irsa}")
                self.assertGreater(irsa["count"], 0)
                self.assertEqual(irsa["provenance"]["data_category"], "observational_real")

                # 5. Astropy FITS + WCS real (generando FITS con WCS + HDU de varianza/máscara para verificar separación científica/visual)
                from astropy.io import fits
                hdr = fits.Header()
                hdr["OBJECT"] = "IC 1805"
                hdr["TELESCOP"] = "SPHEREx"
                hdr["INSTRUME"] = "LVF-D4"
                hdr["BUNIT"] = "MJy/sr"
                hdr["CTYPE1"] = "RA---TAN"
                hdr["CTYPE2"] = "DEC--TAN"
                hdr["CRPIX1"] = 16.0
                hdr["CRPIX2"] = 16.0
                hdr["CRVAL1"] = heart["ra_deg"]
                hdr["CRVAL2"] = heart["dec_deg"]
                hdr["CDELT1"] = -0.0017
                hdr["CDELT2"] = 0.0017
                sci = np.random.default_rng(7).normal(loc=12.5, scale=2.0, size=(32, 32)).astype(np.float32)
                var = np.full((32, 32), 0.25, dtype=np.float32)
                flags = np.zeros((32, 32), dtype=np.uint16)
                hdul = fits.HDUList([
                    fits.PrimaryHDU(data=sci, header=hdr),
                    fits.ImageHDU(data=var, name="VARIANCE"),
                    fits.ImageHDU(data=flags, name="FLAGS"),
                ])
                buf = io.BytesIO()
                hdul.writeto(buf)
                fits_res = _inspect_fits_bytes(buf.getvalue(), stretch="asinh", source_url="https://irsa.ipac.caltech.edu/test")
                self.assertTrue(fits_res["ok"])
                self.assertTrue(fits_res["has_quality_mask"])
                self.assertTrue(fits_res["has_uncertainty_hdu"])
                self.assertTrue(fits_res["wcs"]["has_wcs"])
                self.assertIsNotNone(fits_res["wcs"]["center_ra_deg"])
                self.assertTrue(fits_res["preview_data_url"].startswith("data:image/png;base64,"))
                self.assertEqual(fits_res["provenance"]["data_category"], "observational_processed_preview")

                # 6. NASA/JPL Horizons en vivo (Marte)
                hor = await query_horizons_vectors(client, body="Marte")
                self.assertTrue(hor["ok"], f"JPL Horizons falló: {hor}")
                r_au = hor["state_vector"]["r_au"]
                self.assertGreater(r_au, 1.3)
                self.assertLess(r_au, 1.75)
                self.assertEqual(hor["time_scale"], "TDB")

        asyncio.run(_run())
        self.assertTrue(all(item["status"] == "planned" for item in FUTURE_INTEGRATIONS))


class TestLiveWebAccessAndSecurity(unittest.TestCase):
    """Sección 41: Búsqueda web en vivo, protección SSRF e incompatibilidad de iframe."""

    def test_ssrf_blocks_internal_hosts(self):
        for bad in (
            "http://127.0.0.1:8765/api/metrics",
            "http://localhost:8765/",
            "http://169.254.169.254/latest/meta-data/",
            "http://192.168.1.1/",
            "file:///C:/Windows/win.ini",
        ):
            ok, _, err = validate_public_url(bad)
            self.assertFalse(ok, f"Debe bloquear SSRF para {bad}")
            self.assertTrue(err)

    def test_live_web_search_and_iframe_inspection(self):
        async def _run():
            async with httpx.AsyncClient(timeout=20.0) as client:
                s_res = await web_search_external(client, "Raspberry Pi 5 8GB official specifications")
                self.assertTrue(s_res["ok"], f"Búsqueda web falló: {s_res}")
                self.assertTrue(s_res.get("untrusted_external_content"))
                self.assertTrue(s_res.get("sources") or s_res.get("summary"))

                # Página que restringe iframe (Google / GitHub) -> debe detectar open_mode = external_browser
                p_blocked = await inspect_public_url(client, "https://github.com")
                self.assertTrue(p_blocked["ok"], f"Inspección GitHub falló: {p_blocked}")
                self.assertFalse(p_blocked["iframe_allowed"])
                self.assertEqual(p_blocked["open_mode"], "external_browser")
                self.assertTrue(p_blocked["untrusted_external_content"])

        asyncio.run(_run())


class TestRelativistic1PNPlaybackAndTelemetry(unittest.TestCase):
    """Sección 42: Comparación Newton vs 1PN EIH, reproducción continua y percentiles p50/p95."""

    def test_1pn_comparison_and_continuous_playback_payload(self):
        spec = infer_dynamic_viz_from_question(
            "Compara órbita de dos cuerpos Newton con corrección relativista 1PN",
            {"physics_model": "compare_newton_1pn", "c_light": 6.0, "n_bodies": 2, "preset": "two_body_kepler", "t_end": 12.0},
        )
        self.assertIsNotNone(spec)
        self.assertEqual(spec["kind"], "nbody_gravity")
        cm = spec["computed_metrics"]
        self.assertEqual(cm["physics_model"], "compare_newton_1pn")
        self.assertIsNotNone(cm["max_separation_newton_vs_1pn"])
        self.assertGreater(cm["max_separation_newton_vs_1pn"], 0.001, "Debe existir precesión/divergencia física medible 1PN vs Newton")

        pb = spec.get("playback")
        self.assertIsNotNone(pb)
        self.assertEqual(pb["kind"], "nbody_2d")
        self.assertGreaterEqual(len(pb["times"]), 50)
        self.assertEqual(len(pb["bodies"]), 2)
        self.assertIn("NO es relatividad numérica completa", " ".join(spec["limitations"]))

        # Enrutamiento autónomo en español para convertir a 1PN y comparar
        p_cmp = tool_registry.match_local_autonomous_plan("Compara Newton con física relativista 1PN")
        self.assertIsNotNone(p_cmp)
        self.assertEqual(p_cmp[0][0], "simulation.create")
        self.assertEqual(p_cmp[0][1]["parameters"]["physics_model"], "compare_newton_1pn")

        p_conv = tool_registry.match_local_autonomous_plan("Convierte esta simulación a física relativista 1PN")
        self.assertIsNotNone(p_conv)
        self.assertEqual(p_conv[0][0], "simulation.update_parameters")
        self.assertEqual(p_conv[0][1]["parameters"]["physics_model"], "eih_1pn")

    def test_telemetry_p50_p95_and_rest_astro_status(self):
        for v in (120.0, 150.0, 210.0, 340.0, 900.0):
            record("t-lat", "modelo_texto", v, "ok")
        snap = metrics_snapshot()
        self.assertIn("latency_summary", snap)
        self.assertIn("p50_ms", snap["stages"]["modelo_texto"])
        self.assertIn("p95_ms", snap["stages"]["modelo_texto"])

        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            st = client.get("/api/astro/status")
            self.assertEqual(st.status_code, 200)
            body = st.json()
            self.assertTrue(body["ok"])
            self.assertTrue(body["astropy_available"])
            self.assertEqual(len(body["spherex_detectors"]), 6)


if __name__ == "__main__":
    unittest.main()
