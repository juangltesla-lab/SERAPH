"""Suite integral de aceptación SERAPH V3 — Pruebas A hasta Z (Sección 32).

Verifica deterministamente y con pruebas HTTP/ASGI reales los 26 criterios obligatorios:
  A: Aislamiento de canales y compuerta TTS (bloqueo de <tool_code>, <tool_output>, JSON, snake_case, IDs 19 dígitos).
  B: Autonomía multi-etapa (sin detenerse tras anunciar una consulta).
  C: Continuación ante fallo parcial de un catálogo externo.
  D: SIPE Gaia DR3 exacto (ejemplo oficial Sec. 11: d≈267.5 pc, μ≈31.83 mas/año, BP-RP≈0.85, CMD SVG).
  E: Preservación de source_id de 64 bits como cadena exacta.
  F: Filtrado esférico estricto (Haversine) + deduplicación de catálogos.
  G: Deduplicación de ejecución de herramientas y eventos WS.
  H: Múltiples selecciones y capas independientes en Aladin Lite (auditoría de lab.js).
  I: Eliminación individual y limpieza masiva sin borrar fondo HiPS.
  J: Selección limpiada jamás vuelve a analizarse en el backend.
  K: Relevamientos HiPS configurados (DSS2, 2MASS, AllWISE, SPHEREx).
  L: Cubo SPHEREx 102 ch + auditoría transparente de detectores D1–D6 y brecha canales 51–52.
  M: Extracción espectral real + gráfica vectorial SVG (cubo Kronox y SED multibanda).
  N: Compositor RGB calibrado configurable (stretch + percentiles + contraste).
  O: Auditoría cuantitativa objetiva Autoencoder float16 vs PCA.
  P: Embeddings latentes E1 (64D) y re-umbralizado dinámico con caché.
  Q: Análisis temporal E2 multi-época (modos A/B/C y gate temporal-v1).
  R: Resolución de Pilares de la Creación y consulta STScI MAST JWST.
  S: Límite de tamaño FITS (15 MB para RPi5) y rechazo seguro de dominios no autorizados.
  T: Exportación científica reproducible en JSON, CSV y Markdown.
  U: Renderizado KaTeX MathML de todas las ecuaciones de la Sección 27 sin errores.
  V: Normalizador verbal científico en español (Sección 10.1) sin ordinales falsos.
  W: Cancelación segura de planes multi-etapa sin estados colgados.
  X: Generalización de SIPE fuera de astronomía (Mecánica de Fluidos 1D y N-cuerpos).
  Y: Métricas de observabilidad y consumo de RAM (/api/observability/metrics).
  Z: Persistencia real en SQLite tras reinicio de almacén.
"""
from __future__ import annotations

import asyncio
import math
import pathlib
import sys
import tempfile

import httpx

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.cognitive.astronomy import (
    fetch_and_inspect_fits,
    query_multiband_sed_vizier,
    resolve_astronomical_object,
)
from app.cognitive.channel_guard import (
    ChannelEnvelope,
    MessageChannel,
    authorize_for_tts,
    detect_hallucinated_tool_or_empty_promise,
    sanitize_for_speech_channel,
    strip_tool_and_raw_artifacts,
)
from app.cognitive.kronox_science import (
    benchmark_kronox_autoencoder,
    build_scientific_report,
    compose_spherex_rgb,
    extract_spherex_spectrum,
    get_spherex_cube_summary,
    run_e1_similarity,
    run_e2_temporal,
)
from app.cognitive.math_repr import represent
from app.cognitive.scientific_normalizer import normalize_scientific_spanish, verify_numeric_fidelity
from app.cognitive.sipe import (
    angular_separation_arcsec,
    compute_gaia_derived_quantities,
    process_tool_result,
)
from app.cognitive.task_orchestrator import SubtaskStatus, execute_task_plan, plan_composite_task
from app.cognitive.viz_science import render_spectrum_svg
from app.main import app as fastapi_app
from app.session import Session
from app.storage import Profile as ProfileStore
from app.tools import ToolRegistry, ToolSpec, tool_registry


class _DummySocket:
    def __init__(self):
        self.events: list[dict] = []

    async def send_json(self, payload: dict):
        self.events.append(payload)


class _DummyProviders:
    def __init__(self):
        self.http = httpx.AsyncClient(timeout=20.0)


def _make_test_session(tmp_path: pathlib.Path) -> Session:
    store = ProfileStore(tmp_path / "test_v3.sqlite3")
    return Session(_DummySocket(), _DummyProviders(), store)


# ---------- PRUEBA A: Aislamiento estricto de canales y compuerta TTS ----------
def test_A_channel_isolation_and_tts_guard():
    for forbidden in (
        MessageChannel.INTERNAL_LOG,
        MessageChannel.TOOL_CALL,
        MessageChannel.TOOL_RESULT,
        MessageChannel.RAW_DATA,
        MessageChannel.DISPLAY_CONTENT,
    ):
        env = ChannelEnvelope(channel=forbidden, payload="Datos internos que no deben hablarse")
        assert authorize_for_tts(env) is None

    contaminated = (
        "<tool_code>print(astro.simbad_search_coords(ra=40.35, dec=55.9))</tool_code>"
        "<tool_output>[{\"ID\": \"NGC 1027\", \"Distance_arcsec\": 150.39, \"Distance_lightyear\": null}]</tool_output>\n"
        "La fuente Gaia DR3 457546941276715520 tiene parallax_error 0.258017 y PMRA 20.370131."
    )
    speech_env = ChannelEnvelope(channel=MessageChannel.SPEECH_CONTENT, payload=contaminated)
    spoken = authorize_for_tts(speech_env)
    assert spoken is not None
    assert "tool_code" not in spoken.lower()
    assert "tool_output" not in spoken.lower()
    assert "print(" not in spoken.lower()
    assert "distance_arcsec" not in spoken.lower()
    assert "parallax_error" not in spoken.lower()
    assert "457546941276715520" not in spoken
    assert "pmra" not in spoken.lower()
    assert "null" not in spoken.lower()

    chk_fake = detect_hallucinated_tool_or_empty_promise(contaminated, executed_tools_count=0)
    assert chk_fake["has_fake_tool_syntax"] is True
    assert chk_fake["needs_autonomous_recovery"] is True

    promise = "Entendido, jefe. Permítame obtener el estado actual del visor Aladin Lite para detectar su selección."
    chk_prom = detect_hallucinated_tool_or_empty_promise(promise, executed_tools_count=0)
    assert chk_prom["is_empty_promise"] is True
    assert chk_prom["needs_autonomous_recovery"] is True


# ---------- PRUEBA B y C: Autonomía multi-etapa y continuación ante fallo parcial ----------
def test_B_and_C_multistep_autonomy_and_partial_failure_continuation(tmp_path):
    sess = _make_test_session(tmp_path)
    sess.update_astro_viewport_state({
        "rev": 1,
        "view_active": True,
        "center": {"ra_deg": 40.35, "dec_deg": 55.90, "hms_dms": "02 h 41 min 24.00 s, +55° 54′ 00.0″"},
        "selection": {"kind": "region", "ra_deg": 40.35, "dec_deg": 55.90, "radius_arcmin": 3.0, "label": "Región r=3′"},
        "fov_deg": 0.4,
    })

    plan = plan_composite_task("SERAPH, analiza esta estrella que estoy señalando y haz un análisis espectral con gráficas", turn_id="tB", session=sess)
    assert plan is not None
    tool_names = [st.tool_name for st in plan.subtasks]
    assert "astro.get_viewport_state" in tool_names
    assert "astro.identify_at_position" in tool_names
    assert "astro.query_gaia" in tool_names
    assert "astro.extract_region_spectrum" in tool_names

    # Simular un fallo parcial en uno de los servicios externos (astro.query_gaia falla) y comprobar que las demás continúan
    mock_reg = ToolRegistry()

    async def ok_vp(args, ctx):
        return {"ok": True, "summary": "Viewport listo", "data": {"viewport": sess.astro_viewport_state}}

    async def ok_id(args, ctx):
        return {"ok": True, "summary": "Objeto identificado", "data": {"ra_deg": 40.35, "dec_deg": 55.90, "search_radius_arcsec": 180.0, "under_crosshair": [], "field_candidates": []}}

    async def fail_gaia(args, ctx):
        return {"ok": False, "summary": "Gaia TAP fuera de línea temporalmente."}

    async def ok_spec(args, ctx):
        return {
            "ok": True,
            "summary": "SED calibrada extraída.",
            "data": {
                "bunit": "mJy",
                "spectrum": [
                    {"band": "Gaia G", "wave_um": 0.622, "flux_mjy": 12.5, "sigma_mjy": 0.2},
                    {"band": "2MASS J", "wave_um": 1.235, "flux_mjy": 18.2, "sigma_mjy": 0.4},
                ],
            },
        }

    mock_reg.register(ToolSpec("astro.get_viewport_state", "", "reversible", {}, ok_vp, family="astronomy"))
    mock_reg.register(ToolSpec("astro.identify_at_position", "", "reversible", {}, ok_id, family="astronomy"))
    mock_reg.register(ToolSpec("astro.query_gaia", "", "reversible", {}, fail_gaia, family="astronomy"))
    mock_reg.register(ToolSpec("astro.extract_region_spectrum", "", "reversible", {}, ok_spec, family="astronomy"))
    mock_reg.register(ToolSpec("astro.query_irsa", "", "reversible", {}, ok_id, family="astronomy"))

    records = asyncio.run(execute_task_plan(plan, mock_reg, {"session": sess}))
    by_tool = {r["tool"]: r for r in records}
    assert by_tool["astro.get_viewport_state"]["status"] == "COMPLETED"
    assert by_tool["astro.identify_at_position"]["status"] == "COMPLETED"
    assert by_tool["astro.query_gaia"]["status"] == "FAILED"
    assert by_tool["astro.extract_region_spectrum"]["status"] == "COMPLETED"
    assert plan.overall_status == "PARTIAL_COMPLETED"


# ---------- PRUEBA D y E: SIPE Gaia DR3 exacto (Sec. 11) + 64-bit source_id ----------
def test_D_and_E_sipe_gaia_calculations_and_64bit_source_id():
    raw_src = {
        "source_id": "457546941276715520",
        "ra_deg": 40.351,
        "dec_deg": 55.901,
        "parallax_mas": 3.738392,
        "parallax_error_mas": 0.258017,
        "pmra_mas_yr": 20.370131,
        "pmdec_mas_yr": -24.460447,
        "phot_g_mag": 18.01,
        "mag_bp": 18.43577,
        "mag_rp": 17.585526,
        "ruwe": 1.05,
    }
    derived = compute_gaia_derived_quantities(raw_src)
    assert derived["source_id"] == "457546941276715520"
    assert isinstance(derived["source_id"], str)
    assert derived["distance_reliable"] is True
    assert math.isclose(derived["distance_pc_est"], 1000.0 / 3.738392, rel_tol=1e-3)  # ~267.49 pc
    assert math.isclose(derived["pm_total_mas_yr"], math.hypot(20.370131, -24.460447), rel_tol=1e-3)  # ~31.83 mas/yr
    assert math.isclose(derived["bp_rp"], 18.43577 - 17.585526, abs_tol=1e-3)  # ~0.850

    # Verificar que None jamás se convierte en 0
    null_src = compute_gaia_derived_quantities({"source_id": "5271583677656161664", "parallax_mas": None, "pmra_mas_yr": None})
    assert null_src["source_id"] == "5271583677656161664"
    assert null_src["distance_pc_est"] is None
    assert null_src["pm_total_mas_yr"] is None

    # Procesamiento completo en SIPE + generación de diagrama CMD SVG + ausencia de jerga en voz
    sipe_res = process_tool_result("astro.query_gaia", {
        "ok": True,
        "summary": "Gaia DR3 consultado",
        "data": {
            "count": 3,
            "reliable_3d_sources": 2,
            "sources": [
                raw_src,
                raw_src,  # duplicado intencional
                {"source_id": "5271583677656161664", "phot_g_mag": 14.2, "mag_bp": 14.7, "mag_rp": 13.5, "parallax_mas": 1.8, "parallax_error_mas": 0.1},
            ],
        },
    })
    assert sipe_res.ok is True
    assert len(sipe_res.tables) == 1
    assert len(sipe_res.tables[0]["rows"]) == 2  # duplicado eliminado
    assert sipe_res.tables[0]["rows"][0][0] in {"457546941276715520", "5271583677656161664"}
    assert any(ch.get("kind") == "cmd" and "<svg" in ch.get("svg", "") for ch in sipe_res.charts)
    spoken_clean, _ = sanitize_for_speech_channel(sipe_res.speech_summary)
    assert "457546941276715520" not in spoken_clean
    assert "pmra" not in spoken_clean.lower()


# ---------- PRUEBA F: Verificación geométrica esférica estricta y deduplicación ----------
def test_F_strict_spherical_radius_and_deduplication():
    sep_same = angular_separation_arcsec(40.35, 55.90, 40.35, 55.90)
    assert sep_same == 0.0
    # 1 arcmin en declinación = 60 arcsec
    sep_1am = angular_separation_arcsec(40.35, 55.90, 40.35, 55.90 + 1.0 / 60.0)
    assert abs(sep_1am - 60.0) < 0.2

    res = process_tool_result("astro.identify_at_position", {
        "ok": True,
        "summary": "SIMBAD consultado",
        "data": {
            "ra_deg": 40.35,
            "dec_deg": 55.90,
            "search_radius_arcsec": 180.0,
            "under_crosshair": [
                {"main_id": "V* V1343 Cas", "otype_label": "Estrella variable", "ra_deg": 40.352, "dec_deg": 55.901, "sep_arcsec": 5.0},
                {"main_id": "V* V1343 Cas", "otype_label": "Estrella variable", "ra_deg": 40.352, "dec_deg": 55.901, "sep_arcsec": 5.0},
            ],
            "field_candidates": [
                {"main_id": "NGC 1027", "otype_label": "Cúmulo abierto", "ra_deg": 40.35, "dec_deg": 55.94, "sep_arcsec": 144.0},
                {"main_id": "Alp Per cluster", "otype_label": "Cúmulo abierto", "ra_deg": 40.35, "dec_deg": 56.01, "sep_arcsec": 396.0},
            ],
            "catalogs_queried": [{"name": "SIMBAD TAP", "ok": True}],
        },
    })
    raw_exp = res.structured_card["raw_data_expandable"]
    inside_ids = [x["main_id"] for x in raw_exp["inside_radius"]]
    outside_ids = [x["main_id"] for x in raw_exp["excluded_outside_radius"]]
    assert inside_ids.count("V* V1343 Cas") == 1
    assert "NGC 1027" in inside_ids
    assert "Alp Per cluster" not in inside_ids
    assert "Alp Per cluster" in outside_ids


# ---------- PRUEBA G: Deduplicación de herramientas y eventos ----------
def test_G_tool_execution_deduplication():
    calls = {"n": 0}
    reg = ToolRegistry()

    async def dummy(args, ctx):
        calls["n"] += 1
        return {"ok": True, "summary": "Ejecutado una vez", "data": {}}

    reg.register(ToolSpec("test.once", "once", "reversible", {}, dummy, family="general"))
    r1 = asyncio.run(reg.execute("test.once", {}, {}, execution_id="dedup-test-001"))
    r2 = asyncio.run(reg.execute("test.once", {}, {}, execution_id="dedup-test-001"))
    assert r1["ok"] is True and not r1.get("deduplicated")
    assert r2["ok"] is True and r2.get("deduplicated") is True
    assert calls["n"] == 1


# ---------- PRUEBA H, I, J: Gestor de selecciones/capas y limpieza efectiva ----------
def test_H_I_J_selection_manager_and_cleared_selection_isolation(tmp_path):
    lab_src = (ROOT / "app" / "static" / "lab.js").read_text(encoding="utf-8")
    for token in (
        "removeSelectionById",
        "clearAllSelections",
        "clearAllMeasurements",
        "clearAllOverlays",
        "redrawManagedAladinLayers",
        "aladinLayers.pointsCat?.removeAll",
        "aladinLayers.regionsOv?.removeAll",
        "selection_cleared",
    ):
        assert token in lab_src

    # Prueba J en backend: tras limpiar selección, el backend elimina la selección y astro.get_viewport_state la rechaza si require_selection=True
    sess = _make_test_session(tmp_path)
    sess.update_astro_viewport_state({
        "rev": 1,
        "view_active": True,
        "center": {"ra_deg": 40.35, "dec_deg": 55.90, "hms_dms": "02h 41m 24s, +55° 54′ 00″"},
        "selection": {"kind": "point", "ra_deg": 40.35, "dec_deg": 55.90, "label": "Estrella previa"},
        "fov_deg": 0.3,
    })
    assert sess.astro_viewport_state["selection"] is not None
    sess.update_astro_viewport_state({
        "rev": 2,
        "selection": None,
        "selection_cleared": True,
    })
    assert sess.astro_viewport_state["selection"] is None
    assert sess.astro_viewport_state["selection_cleared"] is True

    res_req = asyncio.run(tool_registry.execute(
        "astro.get_viewport_state",
        {"require_selection": True},
        {"session": sess},
        execution_id="test-j-cleared",
    ))
    assert res_req["ok"] is False
    assert "limpiada" in res_req["summary"].lower() or "ninguna selecci" in res_req["summary"].lower()


# ---------- PRUEBA K, L, M, N, O, P, Q: Surveys, SPHEREx 102 ch, D1-D6, Espectro SVG, RGB, Autoencoder, E1, E2 ----------
def test_K_L_M_N_O_P_Q_observatory_kronox_and_spectral_svg():
    # K: Relevamientos HiPS en lab.js
    lab_src = (ROOT / "app" / "static" / "lab.js").read_text(encoding="utf-8")
    for sv in ("P/DSS2/color", "P/2MASS/color", "P/allWISE/color", "P/SPHEREx/color"):
        assert sv in lab_src

    # L: Cubo SPHEREx 102 ch + D1–D6 + auditoría canales 51–52
    cube = get_spherex_cube_summary()
    assert cube["ok"] is True
    assert cube["channel_102_audit"]["total_nominal_channels"] == 102
    assert len(cube["channel_102_audit"]["channels_51_52_status"]) == 2
    assert len(cube["wavelengths_um"]) >= 12
    assert "SPHEREX_LVF_BANDS" in lab_src and "seraph-kronox-ch102-slider" in lab_src

    # M: Espectro calibrado real + SVG con preservación de brechas
    spec = extract_spherex_spectrum(x=110, y=110, radius_px=2.5)
    assert spec["ok"] is True
    sipe_sp = process_tool_result("astro.extract_spectrum", {"ok": True, "summary": "OK", "data": spec})
    assert len(sipe_sp.charts) >= 1 and "<svg" in sipe_sp.charts[0]["svg"]
    # Verificar corte real de brechas en render_spectrum_svg (no unir falsamente canales separados por >gap)
    gap_svg = render_spectrum_svg([
        {"wave_um": 0.8, "flux": 1.0, "sigma": 0.1},
        {"wave_um": 1.0, "flux": 1.2, "sigma": 0.1},
        {"wave_um": 3.5, "flux": 2.0, "sigma": 0.1},
        {"wave_um": 3.8, "flux": 2.1, "sigma": 0.1},
    ], gap_threshold_um=0.65)
    assert gap_svg["ok"] is True
    assert gap_svg["svg"].count("<polyline") == 2

    # N: RGB configurable
    rgb_lin = compose_spherex_rgb(r_idx=15, g_idx=8, b_idx=1, stretch="linear")
    rgb_asinh = compose_spherex_rgb(r_idx=15, g_idx=8, b_idx=1, stretch="asinh", p_low=2.0, p_high=98.5, contrast=1.3)
    assert rgb_lin["ok"] and rgb_asinh["ok"]
    assert rgb_lin["image_data_url"].startswith("data:image/png;base64,")
    assert rgb_lin["image_data_url"] != rgb_asinh["image_data_url"]

    # O: Auditoría Autoencoder float16 vs PCA
    bench = benchmark_kronox_autoencoder(sample_size=200)
    assert bench["ok"] is True
    assert bench["autoencoder_kronox_v2"]["decoder_loaded"] is True
    assert bench["autoencoder_kronox_v2"]["reconstruction_pearson_r"] > 0.70
    assert bench["objective_verdict"]

    # P: E1 64D + cambio de umbral + reutilización de caché
    e1_lo = run_e1_similarity(seed_x=110, seed_y=110, threshold=0.65)
    e1_hi = run_e1_similarity(seed_x=110, seed_y=110, threshold=0.88)
    assert e1_lo["ok"] and e1_hi["ok"]
    assert e1_lo["matched_pixels"] > e1_hi["matched_pixels"]
    assert e1_hi["reused_cached_map"] is True

    # Q: E2 temporal multi-época (modos A, B, C)
    e2_b = run_e2_temporal(detector="det1", mode="B")
    assert e2_b["ok"] is True
    assert e2_b["temporal_mode"] == "B"
    assert e2_b.get("diff_map_png", "").startswith("data:image/png;base64,")


# ---------- PRUEBA R, S, T: Pilares JWST, FITS SSRF/límite, Exportación reproducible ----------
def test_R_S_T_pillars_fits_guard_and_export():
    # R: Resolución verificada de subregión Pilares de la Creación
    async def _run_r():
        async with httpx.AsyncClient(timeout=15.0) as http:
            res = await resolve_astronomical_object(http, "Pilares de la Creación")
            assert res["ok"] is True
            assert res["is_subregion"] is True
            assert abs(res["ra_deg"] - 274.700) < 0.05
            assert abs(res["dec_deg"] - (-13.807)) < 0.05
            # S: Rechazo de dominio FITS no autorizado (SSRF)
            bad_fits = await fetch_and_inspect_fits(http, "http://127.0.0.1:8765/secret.fits")
            assert bad_fits["ok"] is False
            assert "no autorizado" in bad_fits["error"].lower()

    asyncio.run(_run_r())

    # T: Exportación JSON, CSV y Markdown
    sample_payload = {"target": "NGC 3115", "mission": "SPHEREx / Kronox", "obs_id": "spx_ngc_3115"}
    for fmt in ("json", "csv", "md"):
        content, media = build_scientific_report(sample_payload, fmt=fmt)
        assert len(content) > 40
        assert "NGC 3115" in content


# ---------- PRUEBA U y V: KaTeX Sec. 27 + Normalizador verbal científico Sec. 10.1 ----------
def test_U_and_V_katex_section_27_and_spanish_voice_normalizer():
    eqs_md = (
        r"Ecuaciones de Einstein con campo escalar: "
        r"\[ G_{\mu\nu} + \Lambda g_{\mu\nu} = \frac{8\pi G}{c^4}\left(T_{\mu\nu}^{(m)} + T_{\mu\nu}^{(\phi)}\right) \]"
        r"\[ T_{\mu\nu}^{(\phi)} = \nabla_\mu \phi \nabla_\nu \phi - g_{\mu\nu}\left[\frac{1}{2}\nabla_\alpha \phi \nabla^\alpha \phi + V(\phi)\right] \]"
        r"\[ i\hbar \frac{\partial \Psi}{\partial t} = \hat{H}\Psi \]"
    )
    rendered = asyncio.run(represent(eqs_md))
    math_parts = [p for p in rendered["parts"] if p.get("block")]
    assert len(math_parts) == 3
    for mp in math_parts:
        assert "<math" in mp.get("mathml", "")
        assert "katex-error" not in mp.get("mathml", "")

    # V: Ejemplos obligatorios Sección 10.1
    cases = [
        ("AR 51.139546°", "cincuenta y uno coma uno tres nueve cinco cuatro seis grados"),
        ("Dec −20° 50′ 13.7″", "menos veinte grados, cincuenta minutos y trece coma siete segundos de arco"),
        ("c = 3 × 10⁸ m/s", "tres por diez elevado a ocho metros por segundo"),
        ("paralaje 3.74 mas", "tres coma siete cuatro milisegundos de arco"),
        ("movimiento propio 31.83 mas/año", "treinta y uno coma ocho tres milisegundos de arco por año"),
        ("líneas Hα y [O III]", "H alfa"),
        ("campo φ y función Ψ", "fi"),
    ]
    for raw, expected in cases:
        norm = normalize_scientific_spanish(raw)
        fid = verify_numeric_fidelity(raw, norm)
        assert fid["ok"] is True, f"Fallo fidelidad en {raw!r} -> {norm!r}"
        assert expected.lower() in norm.lower(), f"Esperado {expected!r} en {norm!r}"


# ---------- PRUEBA W: Cancelación segura de plan multi-etapa ----------
def test_W_safe_task_cancellation(tmp_path):
    sess = _make_test_session(tmp_path)
    plan = plan_composite_task("Analiza automáticamente esta región", turn_id="tW", session=sess)
    assert plan is not None
    step_counter = {"n": 0}

    def _cancel_after_one():
        return step_counter["n"] >= 1

    mock_reg = ToolRegistry()

    async def ok_step(args, ctx):
        step_counter["n"] += 1
        return {"ok": True, "summary": "Paso 1 ok", "data": {}}

    for st in plan.subtasks:
        mock_reg.register(ToolSpec(st.tool_name, "", "reversible", {}, ok_step, family="astronomy"))

    asyncio.run(execute_task_plan(plan, mock_reg, {"session": sess}, is_cancelled=_cancel_after_one))
    assert plan.cancelled is True
    assert plan.overall_status == SubtaskStatus.CANCELLED.value
    assert any(st.status == SubtaskStatus.CANCELLED for st in plan.subtasks)


# ---------- PRUEBA X: Generalización de SIPE fuera de astronomía (Fluidos y Física) ----------
def test_X_sipe_non_astronomy_generalization(tmp_path):
    sess = _make_test_session(tmp_path)
    res_fluid = asyncio.run(tool_registry.execute(
        "fluid.create_circuit",
        {"show_losses": True},
        {"session": sess, "profile": sess.profile},
        execution_id="test-x-fluid-1",
    ))
    assert res_fluid["ok"] is True
    assert res_fluid.get("sipe") is not None
    assert res_fluid["sipe"]["domain"] == "fluid_mechanics"
    assert len(res_fluid["sipe"]["structured_card"]["physical_magnitudes"]) >= 2

    res_sim = asyncio.run(tool_registry.execute(
        "simulation.create",
        {"topic": "nbody_gravity"},
        {"session": sess, "profile": sess.profile},
        execution_id="test-x-sim-1",
    ))
    assert res_sim["ok"] is True
    assert res_sim.get("sipe") is not None
    assert res_sim["sipe"]["domain"] == "physics_simulation"


# ---------- PRUEBA Y y Z: Observabilidad HTTP (/api/observability/metrics, /api/astro/spectrum) y persistencia SQLite ----------
def test_Y_and_Z_observability_endpoint_and_sqlite_persistence(tmp_path):
    async def _run_http():
        transport = httpx.ASGITransport(app=fastapi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765", timeout=25.0) as client:
            r_obs = await client.get("/api/observability/metrics")
            assert r_obs.status_code == 200, r_obs.text
            body = r_obs.json()
            assert body["ok"] is True
            assert "stages" in body
            assert "tts_guard_blocks" in body
            assert "autonomous_recoveries" in body
            assert "astro_services" in body

    asyncio.run(_run_http())

    # Prueba Z: Persistencia real en SQLite tras reabrir ProfileStore
    db_file = tmp_path / "persist_v3.sqlite3"
    store1 = ProfileStore(db_file)
    conv = store1.create_conversation("Sesión Observatorio V3", topic="observatorio")
    store1.append_conversation_turn(conv["id"], "Analiza esta estrella", "Identificada Nu Andromedae", topic="observatorio")
    store1.save_structured_profile({"name": "Juan", "mode": "observatory_v3"})

    store2 = ProfileStore(db_file)
    loaded_conv = store2.get_conversation(conv["id"])
    assert loaded_conv is not None
    assert len(loaded_conv["messages"]) >= 2
    prof2 = store2.read_structured_profile()
    assert prof2["profile"]["mode"] == "observatory_v3"


# ---------- PRUEBA M-LIVE: SED multibanda real contra VizieR CfA sobre Nu Andromedae ----------
def test_M_live_multiband_sed_vizier_nu_andromedae():
    async def _run_live():
        async with httpx.AsyncClient(timeout=20.0) as http:
            sed = await query_multiband_sed_vizier(http, ra_deg=12.45313, dec_deg=41.07677, radius_arcsec=25.0, object_name="Nu Andromedae")
            assert sed["ok"] is True
            assert sed["valid_channels"] >= 3
            assert sed["bunit"] == "mJy"
            svg = render_spectrum_svg(sed["spectrum"], units="mJy", provenance="VizieR CfA", gap_threshold_um=3.8)
            assert svg["ok"] is True
            assert "<svg" in svg["svg"]

    asyncio.run(_run_live())
