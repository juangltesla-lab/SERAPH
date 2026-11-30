"""Suite integral de pruebas de aceptación (Sección 25 · Pruebas 1 a 14 en PC).

Nota honesta (Prueba 15): La validación final sobre hardware físico Raspberry Pi 5 (ARM64)
queda explícitamente marcada como pendiente hasta ejecutarse en la Raspberry Pi 5 real.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.blocks import extract_complete_vocal_prefix, split_vocal_units
from app.cognitive.astronomy import (
    identify_objects_at_coordinates,
    query_irsa_observations,
    query_mast_observations,
    resolve_astronomical_object,
)
from app.cognitive.capabilities import build_capability_prompt_block, get_capability_snapshot
from app.cognitive.kronox_science import (
    analyze_kronox_region_auto,
    benchmark_kronox_autoencoder,
    compose_spherex_rgb,
    get_spherex_cube_summary,
    load_kronox_v2_bundle,
    run_e1_similarity,
    run_e2_temporal,
)
from app.cognitive.math_repr import represent
from app.cognitive.personality import build_persona_prompt
from app.cognitive.scientific_normalizer import normalize_scientific_spanish
from app.cognitive.task_orchestrator import SubtaskStatus, execute_task_plan, plan_composite_task
from app.tools import tool_registry


# ==============================================================================
# PRUEBA 1: Orquestador de tareas compuestas (estados + independencia de fallos)
# ==============================================================================

def test_01_composite_task_orchestrator():
    plan = plan_composite_task(
        "Abre el observatorio en M31, busca todos los píxeles con similitud coseno superior a 0.85 y dime qué hora es"
    )
    assert plan is not None
    assert plan.execution_id
    assert len(plan.subtasks) >= 2
    assert all(st.status == SubtaskStatus.PENDING for st in plan.subtasks)

    events = []

    class FakeRegistry:
        async def execute(self, tool_name: str, args: dict, ctx: dict, execution_id: str = ""):
            if tool_name == "astro.kronox_e1":
                return {"ok": False, "summary": "Fallo simulado independiente"}
            return {"ok": True, "summary": f"Ejecutado {tool_name}", "data": {"ra_deg": 10.6847, "dec_deg": 41.2687}}

    async def on_update(snapshot: dict):
        events.append(snapshot)

    records = asyncio.run(execute_task_plan(plan, FakeRegistry(), {}, on_status=on_update))
    assert len(records) >= 2
    assert len(events) >= 2
    statuses = {st.tool_name: st.status for st in plan.subtasks}
    # Fallo en una subtarea independiente NO debe bloquear ni abortar las demás
    assert statuses["astro.kronox_e1"] == SubtaskStatus.FAILED
    assert statuses["time.now"] == SubtaskStatus.COMPLETED
    assert statuses["astro.resolve_object"] == SubtaskStatus.COMPLETED


# ==============================================================================
# PRUEBA 2: Registro dinámico de capacidades y prohibición de falsas negaciones
# ==============================================================================

def test_02_dynamic_capabilities_and_identity():
    snap = get_capability_snapshot(tool_registry=tool_registry)
    assert snap["observatory"]["aladin_lite_integrated"] is True
    assert snap["observatory"]["aladin_version"] == "3.9.4"
    assert snap["scientific_libraries"]["numpy"] is True
    assert snap["scientific_libraries"]["astropy"] is True
    assert snap["scientific_libraries"]["sympy"] is True
    assert "astronomy" in snap["tools_by_family"]
    assert "fluids" in snap["tools_by_family"]

    block = build_capability_prompt_block(tool_registry=tool_registry)
    assert "Aladin Lite" in block
    prompt = build_persona_prompt(capability_context=block)
    assert "Jefe" in prompt
    assert "Aladin Lite" in prompt
    assert "nunca digas" in prompt.lower() or "jamás afirmes" in prompt.lower()


# ==============================================================================
# PRUEBA 3: Normalizador científico determinista en español (8 casos + segmentación)
# ==============================================================================

def test_03_spanish_scientific_normalizer_and_streaming_segmentation():
    cases = [
        ("12.45313°", ["doce", "cuatro cinco tres uno tres", "grados"], ["cuatro mil", "vigésimo", "decimosegundo"]),
        ("−20° 50′ 13.7″", ["menos veinte grados", "cincuenta minutos", "trece", "siete segundos de arco"], ["vigésimo", "treceavo"]),
        ("22 h 29 min 38.55 s", ["veintidós horas", "veintinueve minutos", "treinta y ocho coma cinco cinco segundos"], ["vigésimo"]),
        ("3 × 10⁸ m/s", ["tres por diez", "ocho", "metros por segundo"], ["10⁸"]),
        ("6.67430 × 10⁻¹¹", ["seis", "seis siete cuatro tres cero", "por diez", "menos once"], ["sesenta y siete mil"]),
        ("Hα, Hβ y [O III]", ["h alfa", "h beta", "oxígeno doblemente ionizado"], ["Hα", "Hβ"]),
        ("φ, Ψ, ℏ, ∇ y □", ["fi", "psi", "hache barra", "nabla", "alembertiano"], ["ℏ", "□"]),
        ("Gμν", ["ge sub mu nu"], ["μ", "ν"]),
    ]
    for raw, must_have, must_not in cases:
        out = normalize_scientific_spanish(raw)
        low = out.lower()
        for tok in must_have:
            assert tok in low, f"Falta '{tok}' en salida para {raw!r}: {out!r}"
        for bad in must_not:
            assert bad not in out, f"Artefacto prohibido '{bad}' en salida para {raw!r}: {out!r}"

    # Segmentación segura sin cortar en abreviaturas ni decimales
    s1 = "El Dr. Juan midió exactamente 12.45 grados de ascensión recta en la Fig. 2 del catálogo oficial. Ahora continuamos con el análisis espectral."
    prefix, rest = extract_complete_vocal_prefix(s1)
    assert "Dr. Juan" in (prefix or s1)
    assert "12.45" in (prefix or s1)
    assert not prefix.endswith("Dr.") and not prefix.endswith("Fig.") and not prefix.endswith("12.")
    units = split_vocal_units("El Prog. 2739 de James Webb observó 12.45° en la región central de M16 con NIRCam. Luego pasamos a revisar la calibración en MIRI.")
    assert all(not u.endswith(("Prog.", "Dr.", "Fig.")) for u in units)
    assert any("Prog. 2739" in u and "12.45°" in u for u in units)


# ==============================================================================
# PRUEBA 4: Renderizado KaTeX MathML (5 ecuaciones + pseudo-LaTeX + voz limpia)
# ==============================================================================

def test_04_katex_mathml_and_pseudo_latex():
    async def _run():
        eqs = [
            r"$$G_{\mu\nu} + \Lambda g_{\mu\nu} = \frac{8\pi G}{c^4} T_{\mu\nu}$$",
            r"$$T_{\mu\nu}^{(\phi)} = \partial_\mu \phi \partial_\nu \phi - g_{\mu\nu} \left( \frac{1}{2} g^{\alpha\beta} \partial_\alpha \phi \partial_\beta \phi + V(\phi) \right)$$",
            r"$$i\hbar \frac{\partial \Psi}{\partial t} = \left( -\frac{\hbar^2}{2m} \nabla^2 + V(r,t) \right) \Psi$$",
            r"$$S_\phi = \int d^4x \sqrt{-g} \left( -\frac{1}{2} g^{\mu\nu} \partial_\mu \phi \partial_\nu \phi - V(\phi) \right)$$",
            r"$$\Box \phi - \frac{dV}{d\phi} = 0$$",
        ]
        for eq in eqs:
            r = await represent(eq)
            assert not r.get("warning"), f"Warning inesperado en {eq}: {r.get('warning')}"
            assert len(r["equations"]) == 1
            assert "<math" in r["equations"][0]["mathml"]
            assert "mu ye nu" not in r["spoken"].lower()

        pseudo = await represent("El tensor T^(phi)_mu_nu usa g_mu_nu, partial_mu y phi^2.")
        assert not pseudo.get("warning")
        assert len(pseudo["equations"]) == 4
        assert all("<math" in e["mathml"] for e in pseudo["equations"])

    asyncio.run(_run())


# ==============================================================================
# PRUEBA 5: Sincronización de estado del observatorio (centro, FoV, survey, selección)
# ==============================================================================

def test_05_observatory_state_sync():
    class DummySession:
        astro_viewport_state = None
        active_astro_context = {}

        def update_astro_viewport_state(self, patch):
            cur = dict(self.astro_viewport_state or {})
            cur.update(patch)
            self.astro_viewport_state = cur
            return cur

    sess = DummySession()
    sess.update_astro_viewport_state({
        "view_active": True,
        "center": {"ra_deg": 12.45313, "dec_deg": 41.07677, "hms_dms": "00 h 49 min 48.75 s, +41° 04′ 36.4″"},
        "fov_deg": 0.42,
        "base_survey": "P/2MASS/color",
        "selection": {"ra_deg": 12.45313, "dec_deg": 41.07677, "label": "Estrella brillante"},
    })
    res = asyncio.run(tool_registry.execute("astro.get_viewport_state", {}, {"session": sess}))
    assert res["ok"] is True
    assert "12.45313" in res["summary"]
    assert "2MASS" in res["summary"] or "P/2MASS/color" in str(res["data"])


# ==============================================================================
# PRUEBA 6 & 7: Resolución universal y regresión Nu Andromedae (live CfA/VizieR)
# ==============================================================================

def test_06_and_07_universal_resolver_and_nu_andromedae_regression():
    async def _run():
        async with httpx.AsyncClient() as http:
            # 6. Resolver universal
            for q in ("M31", "NGC 3115", "Estrella de Barnard", "12.45313, +41.07677"):
                r = await resolve_astronomical_object(http, q, allow_cache=False)
                assert r["ok"] is True, f"Falló resolver para {q}: {r}"
                assert r["ra_deg"] is not None and r["dec_deg"] is not None

            # 7. Regresión Nu Andromedae (12.45313, +41.07677)
            ident = await identify_objects_at_coordinates(
                http, ra_deg=12.45313, dec_deg=41.07677, fov_deg=0.5, allow_cache=False
            )
            assert ident["ok"] is True
            top = ident["top_candidate"]
            assert top is not None
            joined = (top["main_id"] + " " + " ".join(top.get("aliases") or [])).lower()
            assert any(k in joined for k in ("nu and", "hd 4727", "hip 3881")), f"Candidato inesperado: {top}"
            assert top["position_relation"] == "under_crosshair"
            assert "primer plano" in (ident.get("foreground_star_caveat") or "").lower()

    asyncio.run(_run())


# ==============================================================================
# PRUEBA 8 & 9: Relevamientos IRSA HiPS reales y herramientas interactivas en lab.js
# ==============================================================================

def test_08_and_09_surveys_and_interactive_selection_in_lab_js():
    lab_js = (ROOT / "app" / "static" / "lab.js").read_text(encoding="utf-8")
    # 8. URLs verificadas NASA/IPAC IRSA HiPS (no alasky.cds.unistra.fr)
    assert "https://irsa.ipac.caltech.edu/data/hips/CDS/DSS2/color" in lab_js
    assert "https://irsa.ipac.caltech.edu/data/hips/CDS/2MASS/Color" in lab_js
    assert "https://irsa.ipac.caltech.edu/data/hips/CDS/AllWISE/RGB-W4-W2-W1" in lab_js
    assert "https://irsa.ipac.caltech.edu/data/hips/SPHEREx/spherex_allsky_cube" in lab_js
    assert "SURVEY_METADATA" in lab_js
    assert "updateSurveyButtonsUI" in lab_js
    # 9. Selección interactiva, región circular, medición angular, Gaia, pantalla completa
    for token in ("pick_point", "pick_region", "measure_dist", "greatCircleSepDeg", "+ Gaia DR3", "Identificar mira/selección", "Pantalla completa"):
        assert token in lab_js, f"Falta control interactivo '{token}' en lab.js"


# ==============================================================================
# PRUEBA 10 & 11: MAST (JWST) e IRSA (SPHEREx D1–D6 + 102 canales)
# ==============================================================================

def test_10_and_11_mast_jwst_and_irsa_spherex_live():
    async def _run():
        async with httpx.AsyncClient() as http:
            # 10. STScI MAST JWST Pilares de la Creación
            m = await query_mast_observations(
                http,
                ra_deg=274.72623,
                dec_deg=-13.84324,
                radius_deg=0.08,
                mission="JWST",
                preferred_proposals=["2739"],
                object_name="Pilares de la Creación",
                allow_cache=False,
            )
            assert m["ok"] is True and m["status"] == "found"
            assert m["image_count"] >= 1
            assert "product_summary" in m and "spectrum_availability_note" in m
            assert m["selected"]["proposal_id"] == "2739"

            # 11. NASA/IPAC IRSA SPHEREx IC 1805
            ir = await query_irsa_observations(
                http,
                ra_deg=38.21,
                dec_deg=61.47,
                radius_deg=0.25,
                collection="spherex_qr3",
                object_name="IC 1805",
                allow_cache=False,
            )
            assert ir["ok"] is True and ir["count"] >= 1
            assert set(ir["detector_coverage"].keys()) == {"D1", "D2", "D3", "D4", "D5", "D6"}
            assert "D1+D4" in ir["spherex_detector_pairs"]
            assert "mode_a" in ir["temporal_modes_supported"]

    asyncio.run(_run())


# ==============================================================================
# PRUEBA 12, 13 & 14: Kronox E1 (subespacios/modos), Autoencoder vs PCA, RGB, E2, Portabilidad
# ==============================================================================

def test_12_kronox_e1_subspaces_modes_and_auto_analysis():
    cube = get_spherex_cube_summary()
    assert cube["ok"] is True
    assert len(cube["channel_102_audit"]["channels_51_52_status"]) == 2

    # Similitud coseno > 0.85 en 64D y subespacio 32D SED
    e1_64 = run_e1_similarity(seed_x=110, seed_y=110, threshold=0.85, subspace="all", mode="similarity")
    assert e1_64["ok"] is True and e1_64["matched_pixels"] >= 1
    assert len(e1_64["similarity_histogram"]["counts"]) == 20
    assert len(e1_64["region_mean_spectrum"]) == 18
    assert len(e1_64["reference_positions"]) == 10

    e1_sed = run_e1_similarity(seed_x=110, seed_y=110, threshold=0.85, subspace="sed", mode="similarity")
    assert e1_sed["ok"] is True and e1_sed["embed_dim"] == 32

    # K-NN (k=5), Sorpresa y PCA RGB
    knn = run_e1_similarity(seed_x=110, seed_y=110, subspace="all", mode="knn", k_clusters=5)
    assert knn["ok"] is True and len(knn["classes"]) == 5

    surp = run_e1_similarity(seed_x=110, seed_y=110, subspace="all", mode="surprise")
    assert surp["ok"] is True and len(surp["top_anomalies"]) >= 1

    pca = run_e1_similarity(seed_x=110, seed_y=110, subspace="sed", mode="pca_rgb")
    assert pca["ok"] is True and len(pca["explained_variance_ratio_top3"]) == 3

    # Auto-análisis de región
    auto_r = analyze_kronox_region_auto(x=110, y=110, threshold=0.85)
    assert auto_r["ok"] is True and "similitud coseno" in auto_r["summary"].lower()


def test_13_autoencoder_benchmark_vs_pca_and_cosine():
    bm = benchmark_kronox_autoencoder(sample_size=300)
    assert bm["ok"] is True
    assert bm["autoencoder_kronox_v2"]["decoder_loaded"] is True
    assert bm["autoencoder_kronox_v2"]["reconstruction_pearson_r"] > 0.5
    assert "pca_8d" in bm["pca_linear_baseline"]
    assert bm["objective_verdict"]


def test_14_rgb_non_destructive_e2_temporal_and_portability():
    b = load_kronox_v2_bundle()
    spec_before = b["spectra"].copy()

    rgb = compose_spherex_rgb(r_idx=15, g_idx=8, b_idx=1, stretch="asinh", p_low=2.0, p_high=98.5, brightness=0.05, contrast=1.2)
    assert rgb["ok"] is True
    assert rgb["image_data_url"].startswith("data:image/png;base64,")
    assert len(rgb["histograms"]["r"]) == 32
    # Rama científica calibrada intacta bit a bit
    assert np.array_equal(b["spectra"], spec_before, equal_nan=True)

    # E2 Temporal Modos A/B/C + temporal-v1 gate real
    e2 = run_e2_temporal(detector="det1", mode="B")
    assert e2["ok"] is True
    assert e2["temporal_mode"] == "B"
    assert e2["temporal_v1_bundle"]["available"] is True
    assert e2["temporal_v1_bundle"]["temporal_meta"]["time_gate"] > 0.1

    # Portabilidad: archivos de despliegue RPi5 + .env.example sin secretos + diagnóstico OK
    for rel in (
        ".env.example",
        "README.md",
        "scripts/install_rpi5.sh",
        "scripts/start_seraph_rpi5.sh",
        "scripts/diagnose_seraph.py",
        "deploy/seraph.service",
        "deploy/seraph-kiosk.desktop",
    ):
        assert (ROOT / rel).is_file(), f"Falta archivo de portabilidad: {rel}"

    env_ex = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "AIza" not in env_ex  # Jamás claves reales en .env.example

    diag = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "diagnose_seraph.py")],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert diag.returncode == 0, f"diagnose_seraph.py falló: {diag.stdout} {diag.stderr}"
    parsed = json.loads(diag.stdout)
    assert parsed["katex_ok"] is True and parsed["aladin_vendored"] is True


if __name__ == "__main__":
    import time
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    failed = 0
    for name, fn in sorted(tests):
        t0 = time.perf_counter()
        try:
            fn()
            dt = (time.perf_counter() - t0) * 1000
            print(f"PASS {name} ({dt:.0f} ms)")
            passed += 1
        except Exception as exc:
            dt = (time.perf_counter() - t0) * 1000
            print(f"FAIL {name} ({dt:.0f} ms): {type(exc).__name__}: {exc}")
            failed += 1
    print(f"\nSUMMARY: {passed} passed, {failed} failed (total {passed + failed})")
    raise SystemExit(0 if failed == 0 else 1)

