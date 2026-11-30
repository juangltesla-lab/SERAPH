"""Pruebas obligatorias de interacción bidireccional del observatorio, SIMBAD/ATNF, guardias ROI y limpieza [[EXPR:...]].

Separa explícitamente:
- Pruebas unitarias / de contrato (dobles HTTP para fallos de catálogo y ambigüedad, filtro de streaming [[EXPR:...]], aislamiento entre sesiones).
- Pruebas con red y datos reales (SIMBAD TAP + VizieR ATNF B/psr/psr sobre Púlsar del Cangrejo, M 101 y coordenadas desplazadas, más cubo SPHEREx V2 real).
"""
from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace

import httpx

from app.blocks import StreamingCueFilter, extract_dual_channels, strip_internal_cues
from app.cognitive.astronomy import clear_astro_cache, format_icrs_hms_dms, identify_objects_at_coordinates
from app.session import Session
from app.tools import tool_registry


class _DummySocket:
    def __init__(self):
        self.sent: list[dict] = []

    async def send_json(self, payload: dict):
        self.sent.append(payload)


class _DummyProfile:
    def log_action(self, *args, **kwargs):
        pass

    def read_personality_config(self):
        return {"address_style": "juan", "formality": 0.4, "humor": 0.5, "brevity": 0.5, "spontaneity": 0.5, "pedagogical_depth": 0.7}

    def read_learning(self):
        return {"confirmed": "", "difficulty": "", "pending": "", "revision": 0}

    def retrieve_relevant_context(self, q):
        return {}


class TestObservatoryBidirectionalAndCues(unittest.TestCase):
    # ------------------------------------------------------------------
    # F. Limpieza de [[EXPR:...]] en streaming dividido, tarjetas, código e interrupción
    # ------------------------------------------------------------------
    def test_strip_internal_cues_preserves_latex_markdown_and_code(self):
        raw = (
            "[[PASO:1]][[EXPR:curiosidad|0.8|equation]] Observá la ecuación:\n\n"
            r"\[\frac{a}{b+c} = \sqrt{x+1}\]"
            "\n\n```python\n# Ejemplo literal preservado\nmarker = '[[EXPR:debug|0.5|front]]'\n```\n"
            "[[EXPR:entusiasmo|0.9|card]] Resultado **confirmado**."
        )
        cleaned, cues = strip_internal_cues(raw)
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0]["intent"], "curiosidad")
        self.assertEqual(cues[1]["intent"], "entusiasmo")
        self.assertIn(r"\frac{a}{b+c}", cleaned)
        self.assertIn("Resultado **confirmado**.", cleaned)
        # Fuera de código no queda ninguna etiqueta [[EXPR]] ni [[PASO]]
        outside_code = cleaned.split("```")[0] + cleaned.split("```")[-1]
        self.assertNotIn("[[EXPR", outside_code)
        self.assertNotIn("[[PASO", outside_code)
        # Dentro del bloque de código intencional sí se preserva
        self.assertIn("[[EXPR:debug|0.5|front]]", cleaned)

        # extract_dual_channels también limpia el canal visible
        voz, pizarra = extract_dual_channels(f"<<<VOZ>>>[[EXPR:curiosidad|0.7|front]] Hola Juan.<<<FIN_VOZ>>><<<PIZARRA>>>{raw}<<<FIN_PIZARRA>>>")
        self.assertIsNotNone(voz)
        self.assertNotIn("[[EXPR", pizarra.split("```")[0])

    def test_streaming_cue_filter_across_split_chunks_and_interruption(self):
        flt = StreamingCueFilter()
        chunks = [
            "Hola Juan, [[EX",
            "PR:concentracion|0.85|equation]] miremos ",
            r"\[x^2 + 1\] y luego [[PA",
            "SO:2]] seguimos.",
        ]
        out = []
        all_cues = []
        for ch in chunks:
            t, c = flt.feed(ch)
            out.append(t)
            all_cues.extend(c)
        t_end, c_end = flt.flush()
        out.append(t_end)
        all_cues.extend(c_end)
        joined = "".join(out)
        self.assertNotIn("[[EXPR", joined)
        self.assertNotIn("[[PASO", joined)
        self.assertIn(r"\[x^2 + 1\]", joined)
        self.assertEqual(len(all_cues), 1)
        self.assertEqual(all_cues[0]["intent"], "concentracion")

        # Turno interrumpido a mitad de etiqueta [[EXPR:entus -> flush nunca filtra basura
        flt2 = StreamingCueFilter()
        a, _ = flt2.feed("Texto limpio [[EXPR:entus")
        b, _ = flt2.flush()
        self.assertEqual((a + b).strip(), "Texto limpio")

    # ------------------------------------------------------------------
    # A & D. Revisión monotónica, vista activa vs guardada y aislamiento entre pestañas
    # ------------------------------------------------------------------
    def test_session_viewport_revision_order_and_tab_isolation(self):
        dummy_prov = SimpleNamespace(http=None)
        s_tab1 = Session(_DummySocket(), dummy_prov, _DummyProfile())
        s_tab2 = Session(_DummySocket(), dummy_prov, _DummyProfile())

        # Tab 1 pan a 206.904375, +49.306250 (rev 5)
        ok5 = s_tab1.update_astro_viewport_state({
            "tab_id": "tab-1", "rev": 5, "view_active": True,
            "center": {"ra_deg": 206.904375, "dec_deg": 49.30625, "hms_dms": format_icrs_hms_dms(206.904375, 49.30625)},
            "fov_deg": 0.18, "base_survey": "P/DSS2/color",
            "science_layer": {"active": False, "status": "none", "obs_id": ""},
            "last_queried_object": "M 101",
        })
        self.assertTrue(ok5)
        # Actualización tardía con rev inferior (rev 3) debe descartarse
        ok3 = s_tab1.update_astro_viewport_state({
            "tab_id": "tab-1", "rev": 3, "center": {"ra_deg": 210.8024, "dec_deg": 54.3487},
        })
        self.assertFalse(ok3)
        self.assertAlmostEqual(s_tab1.astro_viewport_state["center"]["ra_deg"], 206.904375, places=5)

        # Tab 2 independiente NO debe heredar el estado de Tab 1
        self.assertIsNone(s_tab2.astro_viewport_state)

        # Herramienta astro.get_viewport_state devuelve exactamente la lectura de Tab 1 y rechaza en Tab 2
        async def _run():
            r1 = await tool_registry.execute("astro.get_viewport_state", {}, {"profile": _DummyProfile(), "providers": dummy_prov, "session": s_tab1})
            self.assertTrue(r1["ok"])
            self.assertIn("206.904375", r1["summary"])
            self.assertIn("13 h 47 min", r1["summary"])
            r2 = await tool_registry.execute("astro.get_viewport_state", {}, {"profile": _DummyProfile(), "providers": dummy_prov, "session": s_tab2})
            self.assertFalse(r2["ok"])

        asyncio.run(_run())

    # ------------------------------------------------------------------
    # C. Identificación de púlsar: red real (Crab + M 101) y contrato simulado (fallo + ambigüedad)
    # ------------------------------------------------------------------
    def test_identify_real_simbad_and_atnf_pulsar_vs_non_pulsar(self):
        clear_astro_cache(memory_only=True)

        async def _run():
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                # 1) Púlsar catalogado real: Crab Pulsar (PSR B0531+21 / J0534+2200)
                r_psr = await identify_objects_at_coordinates(client, ra_deg=83.633083, dec_deg=22.014500, fov_deg=0.05, check_pulsar=True)
                self.assertTrue(r_psr["ok"])
                self.assertEqual(r_psr["verdict"], "confirmed_pulsar")
                self.assertGreaterEqual(len(r_psr["pulsars_found"]), 1)

                # 2) Objeto brillante no-púlsar real: M 101
                r_m101 = await identify_objects_at_coordinates(client, ra_deg=210.802429, dec_deg=54.348750, fov_deg=0.1, check_pulsar=True)
                self.assertTrue(r_m101["ok"])
                self.assertNotEqual(r_m101["verdict"], "confirmed_pulsar")
                self.assertTrue(any("101" in c["main_id"] for c in r_m101["under_crosshair"] + r_m101["field_candidates"]))

                # 3) Coordenadas desplazadas exactas del caso reportado (13h 47m 37.05s, +49d 18m 22.5s)
                r_usr = await identify_objects_at_coordinates(client, ra_deg=206.904375, dec_deg=49.306250, fov_deg=0.15, check_pulsar=True)
                self.assertTrue(r_usr["ok"])
                self.assertNotEqual(r_usr["verdict"], "confirmed_pulsar")
                self.assertIn("DSS2", r_usr["dss2_caveat"])

        asyncio.run(_run())

    def test_identify_catalog_outage_and_ambiguous_candidates_mocked(self):
        clear_astro_cache(memory_only=True)

        def outage_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, text="Catalog down")

        def ambig_handler(request: httpx.Request) -> httpx.Response:
            if "sim-tap" in str(request.url):
                return httpx.Response(200, json={
                    "metadata": [{"name": "main_id"}, {"name": "otype"}, {"name": "ra"}, {"name": "dec"}, {"name": "sp_type"}, {"name": "sep_arcsec"}],
                    "data": [
                        ["HD 12345A", "*", 150.0002, 20.0001, "G2V", 1.2],
                        ["HD 12345B", "V*", 150.0005, 20.0003, "K0V", 2.1],
                    ],
                })
            return httpx.Response(200, text="# empty\n")

        async def _run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(outage_handler)) as c_err:
                re = await identify_objects_at_coordinates(c_err, ra_deg=111.0, dec_deg=11.0, allow_cache=False)
                self.assertFalse(re["ok"])
                self.assertEqual(re["verdict"], "catalog_error")

            async with httpx.AsyncClient(transport=httpx.MockTransport(ambig_handler)) as c_amb:
                ra = await identify_objects_at_coordinates(c_amb, ra_deg=150.0, dec_deg=20.0, allow_cache=False)
                self.assertTrue(ra["ok"])
                self.assertEqual(ra["verdict"], "ambiguous_candidates")
                self.assertEqual(len(ra["under_crosshair"]), 2)

        asyncio.run(_run())

    # ------------------------------------------------------------------
    # E. Guardias de dataset calibrado (rechazar flujo sobre DSS2) + cadena completa Kronox
    # ------------------------------------------------------------------
    def test_flux_and_spectrum_rejected_on_dss2_and_work_on_calibrated_kronox(self):
        dummy_prov = SimpleNamespace(http=None)
        sess = Session(_DummySocket(), dummy_prov, _DummyProfile())
        ctx = {"profile": _DummyProfile(), "providers": dummy_prov, "session": sess}

        # 1) Sobre DSS2 sin datos calibrados: rechaza medir flujo y explica qué producto hace falta
        sess.update_astro_viewport_state({
            "rev": 1, "view_active": True,
            "center": {"ra_deg": 206.904375, "dec_deg": 49.30625},
            "fov_deg": 0.2, "base_survey": "P/DSS2/color",
            "science_layer": {"active": False, "status": "none"},
        })

        async def _run():
            r_dss = await tool_registry.execute("astro.measure_flux", {}, ctx)
            self.assertFalse(r_dss["ok"])
            self.assertIn("DSS2", r_dss["summary"])
            self.assertIn("calibrad", r_dss["summary"].lower())

            # E1 sin semilla seleccionada NO debe usar [110, 110] en silencio
            r_e1_no_seed = await tool_registry.execute("astro.kronox_e1", {}, ctx)
            self.assertFalse(r_e1_no_seed["ok"])
            self.assertIn("semilla", r_e1_no_seed["summary"].lower())

            # 2) Abrir cubo SPHEREx calibrado, fijar apA y apB, medir flujo, espectro, comparar y exportar
            r_open = await tool_registry.execute("astro.kronox_open", {}, ctx)
            self.assertTrue(r_open["ok"])
            r_sel_a = await tool_registry.execute("astro.select_roi", {"x": 96, "y": 108, "slot": "apA"}, ctx)
            r_sel_b = await tool_registry.execute("astro.select_roi", {"x": 124, "y": 114, "slot": "apB"}, ctx)
            self.assertTrue(r_sel_a["ok"] and r_sel_b["ok"])

            r_flux = await tool_registry.execute("astro.measure_flux", {}, ctx)
            self.assertTrue(r_flux["ok"])
            self.assertIn("MJy/sr", r_flux["summary"])
            self.assertIn("mJy", r_flux["summary"])

            r_spec = await tool_registry.execute("astro.extract_spectrum", {}, ctx)
            self.assertTrue(r_spec["ok"])
            self.assertIn("MJy/sr", r_spec["summary"])

            r_cmp = await tool_registry.execute("astro.kronox_compare", {}, ctx)
            self.assertTrue(r_cmp["ok"])
            self.assertIn("A/B", r_cmp["summary"])

            r_exp = await tool_registry.execute("astro.export_report", {"format": "md"}, ctx)
            self.assertTrue(r_exp["ok"])
            self.assertGreater(r_exp["data"]["bytes"], 100)
            self.assertTrue(any(ev.get("action") == "download_astro_report" for ev in r_exp["ui_events"]))

        asyncio.run(_run())

    # ------------------------------------------------------------------
    # Enrutamiento natural de preguntas de seguimiento (texto y voz)
    # ------------------------------------------------------------------
    def test_followup_observatory_routing(self):
        cases = [
            ("hablo del laboratorio, mirá las coordenadas donde estoy", "astro.get_viewport_state"),
            ("mirá las coordenadas donde estoy", "astro.get_viewport_state"),
            ("¿en lo que estoy situado es un púlsar?", "astro.identify_at_position"),
            ("¿lo que está en la mira es un púlsar?", "astro.identify_at_position"),
            ("¿y aquí?", "astro.identify_at_position"),
            ("marcá el candidato", "astro.mark_candidate"),
            ("volvé a la selección anterior", "astro.restore_selection"),
            ("medí el flujo acá", "astro.measure_flux"),
            ("mostrame su espectro", "astro.extract_spectrum"),
            ("comparala con esta otra apertura", "astro.kronox_compare"),
            ("exportá el informe", "astro.export_report"),
        ]
        for q, expected in cases:
            with self.subTest(q=q):
                plan = tool_registry.match_local_autonomous_plan(q)
                self.assertIsNotNone(plan)
                self.assertEqual(plan[0][0], expected)


if __name__ == "__main__":
    unittest.main()
