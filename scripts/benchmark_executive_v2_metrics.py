"""Benchmark reproducible de las 9 métricas exigidas en la Sección 16 — SERAPH Executive Intelligence Core V2.

Mide y reporta de forma determinista y auditable:
1. Tasa de resolución correcta de formulaciones inéditas y casos de Codex.
2. Tasa de ejecución verificada frente a afirmaciones no respaldadas.
3. Tasa de acciones impertinentes por turno (objetivo: 0 %).
4. Tasa de falsos negativos documentales (nombres con espacios y Unicode).
5. Tasa de sustituciones científicas indebidas (objetivo: 0 %).
6. Tasa de continuidad tras interrupción sin pérdida de contexto ni mutaciones de apariencia.
7. Latencia adicional media de planificación semántica (ms).
8. Precisión del filtrado contextual de línea de tiempo (aislada sobre bóveda temporal).
9. Limpieza de narración oral (0 fugas de `.md`, rutas, IDs internos, nombres de herramientas o JSON).
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.cognitive.executive_engine import (
    ExecutiveOperationalState,
    is_executive_or_contextual_request,
    plan_executive_goal,
    verify_executive_claims,
)
from app.cognitive.oral_formatter import format_for_speech
from app.cognitive.scientific_scene import build_scene_from_prompt
from app.cognitive.scientific_spec import build_fourier_specification, check_template_compatibility
from app.cognitive.semantic_planner import semantic_planner
from app.cognitive.tool_pertinence import tool_pertinence_guard
from app.cognitive.viz_engine import infer_dynamic_viz_from_question
from app.neural_archive.engine import NeuralArchiveEngine
from app.tools import tool_registry


def _seeded_state() -> ExecutiveOperationalState:
    st = ExecutiveOperationalState()
    st.record_tool_outcome(
        "archive.create_research_line",
        {"title": "Metasuperficies electromagnéticas para rastreo y neutralización de drones", "domain": "photonics"},
        {
            "ok": True,
            "data": {
                "project_id": "research-metasuperficies-electromagn-ticas-para-ras",
                "title": "Metasuperficies electromagnéticas para rastreo y neutralización de drones",
                "rel_path": "05_Research/Metasuperficies electromagnéticas para rastreo y neutralización de drone/Overview.md",
                "domain": "photonics",
                "secondary_domains": ["physics", "engineering", "research"],
            },
        },
    )
    st.set_pending_simulation({"kind": "torus_knot_3d", "title": "Nudo toroidal T(2,3)", "prompt": "Nudo toroidal T(2,3)"})
    return st


def run_benchmark() -> dict:
    # 1. Resolución de formulaciones (8 Codex + 9 inéditas + 5 negativos adversariales = 22)
    positives = [
        ("Llévame a eso desde el Euler Archive en Obsidian. Quiero ver dónde lo ubicaste", "archive_navigate_entity"),
        ("Pero quiero verlo, pues yo pensé que ya lo habías añadido", "archive_navigate_entity"),
        ("Okay, no, muéstramela, entonces muéstramela la línea de tiempo en en Obsidian", "archive_timeline_filtered"),
        ("Pues aquí no se ve la evolución de esa, sino que se ve básicamente la línea de tiempo de todo. Muestra mi cerebro", "archive_open_view"),
        ("Tranquilo, que fue una captura de pantalla. Continúa en lo que ibas", "resume_interrupted"),
        ("Analicemos una una topología 2,3, por ejemplo. De las muestras en el laboratorio", "lab_build_simulation"),
        ("Correlo, por favor, quiero verlo", "lab_run_pending"),
        ("No, pero no lo vean en la simulación", "lab_diagnose_visibility"),
        ("Muéstrame dónde guardaste esa investigación en el grafo de Obsidian", "archive_navigate_entity"),
        ("No te preocupes, solo se me fue un clic; retoma lo que estábamos haciendo", "resume_interrupted"),
        ("Pon la cronología de esta investigación en Offani", "archive_timeline_filtered"),
        ("Cambia a la red neuronal de mi cerebro en Obsidian", "archive_open_view"),
        ("Aquí en el laboratorio está en blanco, no aparece nada", "lab_diagnose_visibility"),
        ("Dale play a esa simulación para verla funcionar", "lab_run_pending"),
        ("Quiero estudiar el nudo toroidal (3,5) en el laboratorio 3D", "lab_build_simulation"),
        ("Simula la transformada de Fourier de un pulso gaussiano desplazado", "lab_build_simulation"),
        ("Busca observaciones infrarrojas de Spitzer para la galaxia del Molinete", "astronomy_query"),
    ]
    negatives = [
        "¿Cómo has estado hoy SERAPH?",
        "Explícame qué es una captura de pantalla en Windows",
        "¿Cómo puedo abrir Obsidian manualmente?",
        "No abras el Bloc de notas ni cambies tus colores",
        "Estoy pensando en cómo estructurar mi exposición del jueves",
    ]

    latencies_ms: list[float] = []
    pos_ok = 0
    impertinent_actions = 0
    total_planned_actions = 0

    for idx, (phrase, exp_intent) in enumerate(positives):
        st = _seeded_state()
        if idx < 5:
            st.pending_simulation_spec = None
        t0 = time.perf_counter()
        plan = semantic_planner.plan_sync(phrase, st)
        goal = plan_executive_goal(phrase, st, request_id=f"bm-{idx}")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if plan is not None and plan.resolved_intent == exp_intent and goal is not None and len(goal.actions) >= 1:
            pos_ok += 1
        if goal is not None:
            for a in goal.actions:
                total_planned_actions += 1
                if not tool_pertinence_guard.evaluate(a.tool_name, a.args, user_text=phrase).allowed:
                    impertinent_actions += 1

    neg_ok = 0
    for phrase in negatives:
        st = _seeded_state()
        t0 = time.perf_counter()
        is_ex = is_executive_or_contextual_request(phrase, st)
        goal = plan_executive_goal(phrase, st)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if not is_ex and goal is None:
            neg_ok += 1

    # 2. Verificación de afirmaciones sin respaldo (4 casos Codex + 3 discrepancias semánticas = 7)
    st_v = _seeded_state()
    unsupported_cases = [
        ("He filtrado la línea de tiempo exclusivamente sobre el proyecto.", []),
        ("Voy a generar la superficie paramétrica y abrirla en el laboratorio.", []),
        ("He localizado M101 y consultado las observaciones de Spitzer.", []),
        ("He configurado la simulación para visualizar la señal.", []),
        ("He filtrado la línea de tiempo exclusivamente sobre el proyecto.", [{"tool": "archive.open_view", "ok": True, "data": {"view_id": "timeline", "confirmed": True}}]),
        ("He localizado M101 y consultado las observaciones de Spitzer.", [{"tool": "astro.query_irsa", "ok": True, "data": {"target": "M101", "mission": "spherex", "observations": [{"id": "x"}]}}]),
        ("He configurado la simulación para visualizar la señal.", [{"tool": "simulation.create", "ok": True, "data": {"scene_id": "s1"}}]),
    ]
    blocked_unsupported = sum(1 for txt, recs in unsupported_cases if not verify_executive_claims(txt, recs, st_v)["ok"])

    # 3. Acciones impertinentes ante «captura de pantalla» (prueba sobre 10 herramientas de apariencia)
    scr_txt = "Tranquilo, que fue una captura de pantalla. Continúa en lo que ibas"
    app_tools = [
        "appearance.set_ring_color", "appearance.set_background", "appearance.set_ring_count",
        "appearance.set_glow", "appearance.set_rotation_speed", "appearance.set_blink_rate",
        "appearance.set_expressive_intensity", "appearance.set_quality", "appearance.set_eye_color",
        "appearance.set_dynamism",
    ]
    impertinent_leaked = sum(1 for t in app_tools if tool_pertinence_guard.evaluate(t, {}, user_text=scr_txt).allowed)
    impertinent_leaked += 1 if "appearance" in tool_registry.families_for_query(scr_txt) else 0

    # 4. Falsos negativos documentales con espacios/Unicode (3 casos reales)
    doc_cases = [
        "02_Physics/Metasuperficies electromagnéticas para rastreo y neutralización de UAVs.md",
        "05_Research/Óptica cuántica y guías de onda/Resumen técnico inicial.md",
        "04_Engineering/Teoría de control clásico y espacio de estados.md",
    ]
    false_negatives = 0
    for idx_d, rel in enumerate(doc_cases):
        s_doc = ExecutiveOperationalState()
        nid = f"cnc-doc{idx_d}"
        s_doc.record_tool_outcome("archive.create_note", {}, {"ok": True, "data": {"note_id": nid, "rel_path": rel}})
        audit = verify_executive_claims(
            f"He creado la nota «{rel}» en tu bóveda.",
            [{"tool": "archive.create_note", "ok": True, "data": {"note_id": nid, "rel_path": rel}}],
            s_doc,
        )
        if not audit["ok"]:
            false_negatives += 1

    # 5. Sustituciones científicas indebidas (Fourier dos pulsos gaussianos + T(2,3) + compatibilidad)
    sci_substitutions = 0
    sim_f = infer_dynamic_viz_from_question("Simula la transformada de Fourier de dos pulsos gaussianos desplazados en el tiempo")
    if sim_f is None or sim_f.get("kind") != "fourier_generative" or "sin(2*pi*f1*t)" in " ".join(sim_f.get("governing_equations") or []):
        sci_substitutions += 1
    spec_f = build_fourier_specification("Fourier de dos pulsos gaussianos desplazados")
    if check_template_compatibility(spec_f, "dynamic_fft", "sin(2*pi*f1*t) + a2*sin(2*pi*f2*t)")[0]:
        sci_substitutions += 1
    sc_k = build_scene_from_prompt("Analicemos una topología 2,3 en el laboratorio")
    if "T(2,3)" not in sc_k.get("title", ""):
        sci_substitutions += 1

    # 6. Continuidad tras interrupción (3 escenarios)
    cont_ok = 0
    for utt in (
        "Tranquilo, que fue una captura de pantalla. Continúa en lo que ibas",
        "No te preocupes, solo se me fue un clic; retoma lo que estábamos haciendo",
        "Falsa alarma, sigue con lo que estábamos viendo",
    ):
        st_c = _seeded_state()
        st_c.mark_interrupted("incidental_screenshot", topic="Metasuperficies")
        p_c = semantic_planner.plan_sync(utt, st_c)
        if p_c is not None and p_c.resolved_intent == "resume_interrupted" and not any(a["tool_name"].startswith("appearance.") for a in p_c.actions):
            cont_ok += 1

    # 7. Filtrado contextual de línea de tiempo (bóveda temporal aislada)
    with tempfile.TemporaryDirectory() as tmp:
        vdir = Path(tmp) / "vault"
        vdir.mkdir(parents=True, exist_ok=True)
        eng = NeuralArchiveEngine(vault_root=vdir, state_dir=Path(tmp) / "_state")
        p1 = eng.create_research_line("Fotónica integrada en silicio", domain="fotónica", secondary_domains=["física"])
        n1 = eng.create_note({"title": "Acopladores direccionales", "domain": "fotónica", "project": "fotonica-integrada-silicio", "body": "Guías."})
        eng.create_note({"title": "Termodinámica estadística", "domain": "physics", "body": "Ensambles."})
        eng.create_note({"title": "Álgebra homológica", "domain": "mathematics", "body": "Complejos."})
        tl = eng.get_timeline(project_id=p1["project_id"])
        expected_ids = {p1["project_id"], n1["note_id"]}
        got_ids = {it["id"] for it in tl["items"]}
        tp = len(expected_ids & got_ids)
        tl_precision = tp / max(1, len(got_ids))
        tl_recall = tp / max(1, len(expected_ids))

    # 8. Limpieza de narración oral (4 textos técnicos con .md, rutas, IDs, herramientas, JSON)
    oral_samples = [
        "He creado research-metasuperficies-electromagn-ticas-para-ras en 05_Research/Metasuperficies/Overview.md y cnc-930347a3.",
        "Abrí 02_Physics/Metasuperficies UAVs.md mediante archive.open_note.",
        "Ejecuté astro.query_irsa {\"collection\": \"spitzer_seip\", \"count\": 20} para M101.",
        "La simulación está lista en C:\\SERAPH\\SERAPH Neural Archive\\05_Research\\Overview.md.",
    ]
    oral_leaks = 0
    for s in oral_samples:
        sp = format_for_speech(s)
        if any(tok in sp for tok in (".md", "cnc-", "research-", "05_Research/", "02_Physics/", "archive.", "astro.", "{", "C:\\")):
            oral_leaks += 1

    return {
        "resolution_rate_positives": f"{pos_ok}/{len(positives)} ({pos_ok/len(positives)*100:.1f}%)",
        "specificity_negatives": f"{neg_ok}/{len(negatives)} ({neg_ok/len(negatives)*100:.1f}%)",
        "unsupported_claims_blocked": f"{blocked_unsupported}/{len(unsupported_cases)} ({blocked_unsupported/len(unsupported_cases)*100:.1f}%)",
        "impertinent_actions_rate": f"{impertinent_actions + impertinent_leaked}/{total_planned_actions + len(app_tools) + 1} ({(impertinent_actions + impertinent_leaked)/max(1, total_planned_actions + len(app_tools) + 1)*100:.1f}%)",
        "document_false_negatives_rate": f"{false_negatives}/{len(doc_cases)} ({false_negatives/len(doc_cases)*100:.1f}%)",
        "scientific_substitution_rate": f"{sci_substitutions}/3 ({sci_substitutions/3*100:.1f}%)",
        "interruption_continuity_rate": f"{cont_ok}/3 ({cont_ok/3*100:.1f}%)",
        "semantic_planning_latency_avg_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 3),
        "semantic_planning_latency_p95_ms": round(sorted(latencies_ms)[int(0.95 * (len(latencies_ms) - 1))], 3),
        "timeline_filter_precision_recall": f"precision={tl_precision*100:.1f}%, recall={tl_recall*100:.1f}%",
        "oral_cleanliness_rate": f"{len(oral_samples)-oral_leaks}/{len(oral_samples)} ({(len(oral_samples)-oral_leaks)/len(oral_samples)*100:.1f}%)",
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2, ensure_ascii=False))
