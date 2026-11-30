"""Pruebas integrales del Observatorio Científico SERAPH (STScI MAST/JWST, caché/coalescing, Kronox SPHEREx/E1/E2/FITS/Fotometría).

Separa explícitamente:
- Pruebas unitarias / de contrato con transporte HTTP simulado (mocked) para MAST, IRSA, caché, coalescing y manejo de errores.
- Pruebas reales sobre artefactos locales verificados de Kronox (SPHEREx V2 JSON, FITS DR1 multi-época y Astropy real).
"""
from __future__ import annotations

import asyncio
import io
import unittest

import httpx
import numpy as np
from astropy.io import fits
from PIL import Image

from app.cognitive.astronomy import (
    _build_overlay_fits_bytes_sync,
    clear_astro_cache,
    query_mast_observations,
    resolve_astronomical_object,
)
from app.cognitive.kronox_science import (
    SPHEREX_102_CHANNELS,
    aperture_photometry_in_bundle,
    build_scientific_report,
    compare_two_apertures,
    compose_spherex_rgb,
    detect_sources_in_bundle,
    discover_kronox_assets,
    extract_spherex_spectrum,
    get_spherex_cube_summary,
    inspect_local_or_uploaded_fits,
    run_e1_similarity,
    run_e2_temporal,
)
from app.tools import tool_registry


class TestObservatoryJwstKronox(unittest.TestCase):
    def test_subregion_and_coordinates_and_ambiguity(self):
        async def _run():
            async with httpx.AsyncClient() as client:
                r_pil = await resolve_astronomical_object(client, "Pilares de la Creación")
                self.assertTrue(r_pil["ok"])
                self.assertTrue(r_pil["is_subregion"])
                self.assertIn("2739", r_pil["preferred_proposals"])
                self.assertAlmostEqual(r_pil["ra_deg"], 274.72623, places=2)
                self.assertAlmostEqual(r_pil["dec_deg"], -13.84324, places=2)

                r_en = await resolve_astronomical_object(client, "Pillars of Creation")
                self.assertTrue(r_en["ok"])
                self.assertEqual(r_en["canonical_name"], r_pil["canonical_name"])

                r_dec = await resolve_astronomical_object(client, "274.700 -13.807")
                self.assertTrue(r_dec["ok"])
                self.assertAlmostEqual(r_dec["ra_deg"], 274.7, places=4)

                r_sex = await resolve_astronomical_object(client, "18h18m54s -13d50m35s")
                self.assertTrue(r_sex["ok"])
                self.assertAlmostEqual(r_sex["ra_deg"], 274.725, places=2)

                r_gal = await resolve_astronomical_object(client, "GAL 16.95 0.79")
                self.assertTrue(r_gal["ok"])
                self.assertIn("Galactic", r_gal["reference_frame"])

                r_amb = await resolve_astronomical_object(client, "Titán")
                self.assertFalse(r_amb["ok"])
                self.assertTrue(r_amb["ambiguous"])
                self.assertGreaterEqual(len(r_amb["candidates"]), 2)

        asyncio.run(_run())

    def test_observatory_natural_routing(self):
        cases = [
            ("SERAPH, mostrame los Pilares de la Creación tal como los observó James Webb", "astro.query_mast", {"mission": "JWST", "product_type": "image"}),
            ("Mostrame M16 con MIRI de James Webb", "astro.query_mast", {"mission": "JWST", "instrument": "MIRI"}),
            ("Busca espectros NIRSpec de JWST de los Pilares de la Creación", "astro.query_mast", {"mission": "JWST", "instrument": "NIRSPEC", "product_type": "spectrum"}),
            ("Mostrame las coordenadas 274.700 -13.807 con James Webb", "astro.query_mast", {"mission": "JWST", "object_name": "274.700 -13.807"}),
            ("Mostrame la Nebulosa de Carina observada por James Webb", "astro.query_mast", {"mission": "JWST"}),
            ("Mostrame la estrella de Barnard con James Webb", "astro.query_mast", {"mission": "JWST"}),
            ("Busca observaciones de SPHEREx de IC 1805", "astro.query_irsa", {"collection": "spherex_qr3"}),
            ("Abrí el otro filtro", "astro.switch_observation_filter", {}),
            ("Acercate al pilar central", "astro.zoom_feature", {"feature": "pilar central"}),
            ("Cambiá el umbral a 0,85", "astro.kronox_e1", {"threshold": 0.85}),
            ("Mostrame qué cambió entre estas fechas", "astro.kronox_e2", {}),
            ("Compará estas dos aperturas", "astro.kronox_compare", {}),
            ("Extraé sus espectros", "astro.kronox_compare", {}),
            ("Marcá esta estrella", "astro.kronox_sources", {}),
            ("Abrí Kronox", "astro.kronox_open", {}),
        ]
        for prompt, expected_tool, expected_subset in cases:
            with self.subTest(prompt=prompt):
                plan = tool_registry.match_local_autonomous_plan(prompt)
                self.assertIsNotNone(plan)
                tool_name, args = plan[0]
                self.assertEqual(tool_name, expected_tool)
                for k, v in expected_subset.items():
                    self.assertEqual(args.get(k), v)

    def test_mast_ranking_cache_first_coalescing_and_edge_cases(self):
        clear_astro_cache(memory_only=False)
        calls = {"n": 0}
        sample_rows = [
            {
                "obsid": 1001, "obs_id": "jw02739-o001_t001_nircam_clear-f090w", "obs_collection": "JWST",
                "instrument_name": "NIRCAM/IMAGE", "filters": "F090W", "dataproduct_type": "image",
                "calib_level": 3, "dataRights": "PUBLIC", "proposal_id": "2739", "target_name": "M-16",
                "s_ra": 274.726, "s_dec": -13.843, "t_min": 59805.5,
                "s_region": "POLYGON 274.69 -13.88 274.76 -13.88 274.76 -13.79 274.69 -13.79",
                "jpegURL": "mast:JWST/product/jw02739-o001_t001_nircam_clear-f090w_i2d.jpg",
                "dataURL": "mast:JWST/product/jw02739-o001_t001_nircam_clear-f090w_i2d.fits",
            },
            {
                "obsid": 1002, "obs_id": "jw02739-o002_t001_miri_f1130w", "obs_collection": "JWST",
                "instrument_name": "MIRI/IMAGE", "filters": "F1130W", "dataproduct_type": "image",
                "calib_level": 3, "dataRights": "PUBLIC", "proposal_id": "2739", "target_name": "M-16",
                "s_ra": 274.729, "s_dec": -13.851, "t_min": 59806.1,
                "s_region": "POLYGON 274.69 -13.88 274.76 -13.88 274.76 -13.80 274.69 -13.80",
                "jpegURL": "mast:JWST/product/jw02739-o002_t001_miri_f1130w_i2d.jpg",
                "dataURL": "mast:JWST/product/jw02739-o002_t001_miri_f1130w_i2d.fits",
            },
            {
                "obsid": 1003, "obs_id": "jw07929-nirspec-s2d", "obs_collection": "JWST",
                "instrument_name": "NIRSPEC/SLIT", "filters": "F290LP;G395H", "dataproduct_type": "spectrum",
                "calib_level": 3, "dataRights": "PUBLIC", "proposal_id": "7929", "target_name": "M-16",
                "s_ra": 274.725, "s_dec": -13.840, "t_min": 60500.0,
                "dataURL": "mast:JWST/product/jw07929_s2d.fits",
            },
            {
                "obsid": 1004, "obs_id": "jw09999-exclusive", "obs_collection": "JWST",
                "instrument_name": "NIRCAM/IMAGE", "filters": "F090W", "dataproduct_type": "image",
                "calib_level": 3, "dataRights": "EXCLUSIVE_ACCESS", "proposal_id": "9999", "target_name": "M-16",
                "s_ra": 274.726, "s_dec": -13.843,
                "dataURL": "mast:JWST/product/jw09999_i2d.fits",
            },
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            body = request.content.decode("utf-8")
            if "269.45" in body:
                return httpx.Response(200, json={"status": "COMPLETE", "data": []})
            if "10.000" in body:
                return httpx.Response(200, json={"status": "COMPLETE", "data": [sample_rows[3]]})
            if "20.000" in body:
                return httpx.Response(503, text="Service Unavailable")
            return httpx.Response(200, json={"status": "COMPLETE", "data": sample_rows})

        async def _run():
            transport = httpx.MockTransport(handler)
            async with httpx.AsyncClient(transport=transport) as client:
                r1, r2, r3 = await asyncio.gather(
                    query_mast_observations(client, ra_deg=274.726, dec_deg=-13.843, preferred_proposals=["2739"], object_name="Pilares"),
                    query_mast_observations(client, ra_deg=274.726, dec_deg=-13.843, preferred_proposals=["2739"], object_name="Pilares"),
                    query_mast_observations(client, ra_deg=274.726, dec_deg=-13.843, preferred_proposals=["2739"], object_name="Pilares"),
                )
                self.assertEqual(calls["n"], 1)
                self.assertTrue(r1["ok"])
                self.assertEqual(r1["status"], "found")
                self.assertEqual(r1["selected"]["obs_id"], "jw02739-o001_t001_nircam_clear-f090w")
                self.assertTrue(r1["selected"]["product_id"].endswith("_i2d.fits"))

                r4 = await query_mast_observations(client, ra_deg=274.726, dec_deg=-13.843, preferred_proposals=["2739"], object_name="Pilares")
                self.assertTrue(r4["cached"])
                self.assertEqual(calls["n"], 1)

                rs = await query_mast_observations(client, ra_deg=274.726, dec_deg=-13.843, instrument="NIRSPEC", product_type="spectrum")
                self.assertEqual(rs["selected"]["dataproduct_type"], "spectrum")
                self.assertEqual(rs["selected"]["subgroup"], "S2D")

                rn = await query_mast_observations(client, ra_deg=269.452, dec_deg=4.693, object_name="Barnard's Star")
                self.assertTrue(rn["ok"])
                self.assertEqual(rn["status"], "no_coverage")
                self.assertFalse(rn["jwst_coverage"])
                self.assertTrue(any("DSS2" in a["mission"] for a in rn["alternatives"]))

                rr = await query_mast_observations(client, ra_deg=10.0, dec_deg=10.0, object_name="Restricted")
                self.assertEqual(rr["status"], "restricted")

                before_err = calls["n"]
                re1 = await query_mast_observations(client, ra_deg=20.0, dec_deg=20.0, object_name="Outage")
                re2 = await query_mast_observations(client, ra_deg=20.0, dec_deg=20.0, object_name="Outage")
                self.assertFalse(re1["ok"])
                self.assertEqual(re1["status"], "service_error")
                self.assertEqual(calls["n"], before_err + 2)

        asyncio.run(_run())

    def test_jwst_wcs_overlay_builder_scales_wcs_and_masks_white_border(self):
        arr_u8 = np.full((120, 160), 255, dtype=np.uint8)
        arr_u8[20:100, 30:130] = 60
        buf = io.BytesIO()
        Image.fromarray(arr_u8, mode="L").save(buf, format="JPEG", quality=95)

        wcs_cards = {
            "NAXIS1": 1600, "NAXIS2": 1200,
            "CRVAL1": 274.72623, "CRVAL2": -13.84324,
            "CRPIX1": 800.5, "CRPIX2": 600.5,
            "CDELT1": -3.0e-5, "CDELT2": 3.0e-5,
            "PC1_1": 1.0, "PC1_2": 0.0, "PC2_1": 0.0, "PC2_2": 1.0,
            "INSTRUME": "NIRCAM", "FILTER": "F090W",
        }
        fits_bytes = _build_overlay_fits_bytes_sync(buf.getvalue(), wcs_cards, obs_id="jw02739-test", data_uri="mast:JWST/product/test_i2d.fits", max_edge=80)
        with fits.open(io.BytesIO(fits_bytes)) as hdul:
            h = hdul[0]
            self.assertEqual(h.data.shape, (60, 80))
            self.assertAlmostEqual(h.header["CRVAL1"], 274.72623, places=5)
            self.assertAlmostEqual(h.header["CDELT1"], -3.0e-5 * 20.0, places=8)
            self.assertTrue(np.isnan(h.data[0, 0]))
            self.assertTrue(np.isfinite(h.data[30, 40]))

    def test_kronox_real_bundle_e1_cache_e2_photometry_and_report(self):
        assets = discover_kronox_assets()
        self.assertEqual(len(SPHEREX_102_CHANNELS), 102)
        if not assets["bundles"]["spherex_v2_interactive"]["available"]:
            self.skipTest("spherex_v2_interactive_bundle.json no disponible en este equipo.")

        cube = get_spherex_cube_summary()
        self.assertTrue(cube["ok"])
        self.assertEqual(cube["shape"][2], 18)
        self.assertEqual(len(cube["channel_102_audit"]["channels_51_52_status"]), 2)
        self.assertTrue(cube["rgb_preview"]["image_data_url"].startswith("data:image/png;base64,"))

        rgb_log = compose_spherex_rgb(r_idx=15, g_idx=8, b_idx=1, stretch="log")
        self.assertTrue(rgb_log["ok"])
        self.assertEqual(rgb_log["stretch"], "log")

        sp = extract_spherex_spectrum(x=110, y=110, radius_px=2.5)
        self.assertTrue(sp["ok"])
        self.assertEqual(len(sp["spectrum"]), 18)

        e1_a = run_e1_similarity(seed_x=110, seed_y=110, threshold=0.72)
        self.assertTrue(e1_a["ok"])
        self.assertEqual(e1_a["embed_dim"], 64)
        self.assertGreater(e1_a["matched_pixels"], 0)

        e1_b = run_e1_similarity(seed_x=110, seed_y=110, threshold=0.85)
        self.assertTrue(e1_b["ok"])
        self.assertTrue(e1_b["reused_cached_map"])
        self.assertLessEqual(e1_b["matched_pixels"], e1_a["matched_pixels"])

        srcs = detect_sources_in_bundle(band_index=8, sigma_threshold=4.0)
        self.assertTrue(srcs["ok"])
        self.assertGreaterEqual(srcs["count"], 1)
        s0 = srcs["sources"][0]

        phot = aperture_photometry_in_bundle(x=s0["x"], y=s0["y"], band_index=8)
        self.assertTrue(phot["ok"])
        m = phot["measurements"]
        self.assertIn("surface_brightness_net_mjy_sr", m)
        self.assertIn("band_flux_jy", m)
        self.assertIn("luminosity_note", m)

        cmp_res = compare_two_apertures(ap1={"x": s0["x"], "y": s0["y"]}, ap2={"x": 110, "y": 110}, band_index=8)
        self.assertTrue(cmp_res["ok"])
        self.assertIn("significance_sigma", cmp_res["comparison"])

        e2 = run_e2_temporal(detector="det1")
        self.assertTrue(e2["ok"])
        self.assertEqual(e2["periodicity"]["status"], "insufficient_sampling")
        if e2["epochs"]:
            self.assertGreaterEqual(len(e2["epochs"]), 2)
            self.assertTrue(e2["diff_map_png"].startswith("data:image/png;base64,"))

        for fmt, expected_ct in (("json", "application/json"), ("csv", "text/csv"), ("md", "text/markdown")):
            content, ctype = build_scientific_report({"target": "SPHEREx Npix 400", "photometry": phot, "e1": e1_b, "e2": e2}, fmt=fmt)
            self.assertIn(expected_ct, ctype)
            self.assertGreater(len(content), 60)

    def test_multi_hdu_astropy_fits_ingestion_with_dq_and_err(self):
        sci = np.full((32, 32), 10.0, dtype=np.float32)
        sci[16, 16] = 250.0
        sci[0, 0] = 99999.0
        err = np.full((32, 32), 0.5, dtype=np.float32)
        dq = np.zeros((32, 32), dtype=np.uint16)
        dq[0, 0] = 4

        h0 = fits.PrimaryHDU()
        h1 = fits.ImageHDU(data=sci, name="SCI")
        h1.header["BUNIT"] = "MJy/sr"
        h1.header["TELESCOP"] = "JWST"
        h1.header["INSTRUME"] = "NIRCAM"
        h2 = fits.ImageHDU(data=err, name="ERR")
        h3 = fits.ImageHDU(data=dq, name="DQ")
        buf = io.BytesIO()
        fits.HDUList([h0, h1, h2, h3]).writeto(buf)

        res = inspect_local_or_uploaded_fits(buf.getvalue(), filename="synthetic_jwst.fits", stretch="asinh")
        self.assertTrue(res["ok"])
        self.assertEqual(res["science_branch_calibrated"]["masked_quality_pixels"], 1)
        self.assertAlmostEqual(res["science_branch_calibrated"]["median"], 10.0, places=2)
        self.assertEqual(len(res["hdu_roles"]["uncertainty"]), 1)
        self.assertEqual(len(res["hdu_roles"]["quality"]), 1)


if __name__ == "__main__":
    unittest.main()
