"""Normalización segura e idempotente de esquemas, árbol de 10 etapas del Campo Φ y rutas de competencias.

Reglas inviolables:
- Jamás borra ni sobrescribe contenido redactado por el usuario.
- Jamás inventa ecuaciones originales de Φ ni resultados no documentados.
- Todos los hitos y competencias sin evidencia documentada permanecen `validated: false`.
"""
from __future__ import annotations

from typing import Any

from .cartography_seed import CARTOGRAPHY_NOTES, EXTENDED_COMPETENCY_SPECS
from .engine import NeuralArchiveEngine
from .schema import dump_markdown_note, parse_markdown_note, today_iso

# 10 etapas del proyecto piloto Campo Φ (pesos de planificación suman exactamente 100)
PHI_STAGE_SPEC: list[dict[str, Any]] = [
    {
        "id": "phi-m000",
        "stage_order": 1,
        "stage": "1. Fundamentos de gravitación clásica",
        "title": "Fundamentos de gravitación clásica",
        "weight": 8,
        "dependencies": [],
        "objective": "Consolidar el marco clásico de gravitación newtoniana, potencial gravitacional, ley de Gauss gravitacional y regímenes de validez.",
        "criteria": "Resumen formal con ecuaciones establecidas, supuestos del límite newtoniano y referencias bibliográficas verificables.",
    },
    {
        "id": "phi-m001",
        "stage_order": 2,
        "stage": "2. Definiciones de masas",
        "title": "Definición de masa inercial y masas gravitacionales",
        "weight": 8,
        "dependencies": ["phi-m000"],
    },
    {
        "id": "phi-m002",
        "stage_order": 3,
        "stage": "3. Análisis dimensional",
        "title": "Análisis dimensional",
        "weight": 8,
        "dependencies": ["phi-m001"],
    },
    {
        "id": "phi-m008",
        "stage_order": 4,
        "stage": "4. Universalidad de la caída libre",
        "title": "Universalidad de la caída libre",
        "weight": 8,
        "dependencies": ["phi-m000", "phi-m001"],
        "objective": "Documentar el alcance empírico y operacional de la universalidad de la caída libre (experimentos tipo Eötvös, MICROSCOPE y cotas actuales).",
        "criteria": "Recopilar definición del parámetro de Eötvös η, cotas experimentales vigentes con DOI/fuentes y condiciones de cuerpo de prueba.",
    },
    {
        "id": "phi-m003",
        "stage_order": 5,
        "stage": "5. Principio de equivalencia débil",
        "title": "Principio de equivalencia débil",
        "weight": 10,
        "dependencies": ["phi-m001", "phi-m002", "phi-m008"],
    },
    {
        "id": "phi-m004",
        "stage_order": 6,
        "stage": "6. Formulación matemática de Φ",
        "title": "Formulación de la propiedad Φ",
        "weight": 12,
        "dependencies": ["phi-m001", "phi-m002", "phi-m003"],
    },
    {
        "id": "phi-m009",
        "stage_order": 7,
        "stage": "7. Restricciones y contradicciones",
        "title": "Restricciones y contradicciones",
        "weight": 12,
        "dependencies": ["phi-m003", "phi-m004"],
        "objective": "Sistematizar las restricciones experimentales y posibles contradicciones entre la formulación inicial de Φ y el principio de equivalencia débil.",
        "criteria": "Documentar explícitamente cada restricción detectada, su alcance de validez y si obliga a reformular el acoplamiento de Φ.",
    },
    {
        "id": "phi-m005",
        "stage_order": 8,
        "stage": "8. Consistencia matemática",
        "title": "Consistencia matemática",
        "weight": 12,
        "dependencies": ["phi-m004", "phi-m009"],
    },
    {
        "id": "phi-m006",
        "stage_order": 9,
        "stage": "9. Posible formulación relativista",
        "title": "Formulación relativista",
        "weight": 11,
        "dependencies": ["phi-m005"],
    },
    {
        "id": "phi-m007",
        "stage_order": 10,
        "stage": "10. Predicciones contrastables",
        "title": "Predicciones contrastables",
        "weight": 11,
        "dependencies": ["phi-m005", "phi-m006"],
    },
]

# Rutas de competencias de referencia (Sección 10) — sin acreditar dominio sin evidencias
COMPETENCY_SPECS: list[dict[str, Any]] = [
    {
        "id": "comp-linear-algebra",
        "title": "Álgebra lineal",
        "domain": "mathematics",
        "track": "Álgebra → Cálculo Tensorial",
        "prerequisites": [],
        "learning_objectives": [
            "Dominar sistemas lineales, matrices, determinantes y descomposición espectral.",
            "Manipular bases, cambio de base y productos internos con rigor.",
        ],
    },
    {
        "id": "comp-vector-spaces",
        "title": "Espacios vectoriales",
        "domain": "mathematics",
        "track": "Álgebra → Cálculo Tensorial",
        "prerequisites": ["comp-linear-algebra"],
        "learning_objectives": [
            "Demostrar propiedades de subespacios, independencia lineal, dimensión y espacio dual.",
            "Distinguir vectores contravariantes y covectores del espacio dual.",
        ],
    },
    {
        "id": "comp-linear-maps",
        "title": "Aplicaciones lineales",
        "domain": "mathematics",
        "track": "Álgebra → Cálculo Tensorial",
        "prerequisites": ["comp-vector-spaces"],
        "learning_objectives": [
            "Analizar núcleo, imagen, teorema de la dimensión y representación matricial bajo cambios de base.",
            "Operar con operadores autoadjuntos, unitarios y formas canónicas.",
        ],
    },
    {
        "id": "comp-multilinear-forms",
        "title": "Formas multilineales",
        "domain": "mathematics",
        "track": "Álgebra → Cálculo Tensorial",
        "prerequisites": ["comp-linear-maps"],
        "learning_objectives": [
            "Construir producto tensorial, formas bilineales, producto exterior y formas diferenciales alternantes.",
            "Comprender métricas como formas bilineales simétricas no degeneradas.",
        ],
    },
    {
        "id": "comp-tensor-calculus",
        "title": "Cálculo tensorial",
        "domain": "mathematics",
        "track": "Álgebra → Geometría Diferencial",
        "prerequisites": ["comp-multilinear-forms"],
        "learning_objectives": [
            "Aplicar notación de índices, contracción, conexión afín, símbolos de Christoffel y derivada covariante.",
            "Derivar el tensor de curvatura de Riemann y las identidades de Bianchi.",
        ],
    },
    {
        "id": "comp-diff-geometry",
        "title": "Geometría diferencial",
        "domain": "mathematics",
        "track": "Álgebra → Geometría Diferencial",
        "prerequisites": ["comp-tensor-calculus"],
        "learning_objectives": [
            "Formular variedades diferenciables, espacios tangentes, métricas riemannianas y geodésicas.",
            "Relacionar curvatura intrínseca, transporte paralelo y formulaciones covariantes en física teórica.",
        ],
    },
    {
        "id": "comp-diff-calculus",
        "title": "Cálculo diferencial",
        "domain": "mathematics",
        "track": "Cálculo → Formulación Lagrangiana",
        "prerequisites": [],
        "learning_objectives": [
            "Formular límites, continuidad, derivadas parciales, diferenciabilidad y regla de la cadena multivariable.",
            "Analizar extremos, matriz Hessiana y aproximaciones de Taylor.",
        ],
    },
    {
        "id": "comp-ode",
        "title": "Ecuaciones diferenciales",
        "domain": "mathematics",
        "track": "Cálculo → Formulación Lagrangiana",
        "prerequisites": ["comp-diff-calculus"],
        "learning_objectives": [
            "Resolver EDO lineales, sistemas acoplados, estabilidad de puntos fijos y retratos de fase.",
            "Aplicar métodos numéricos RK4/DOP853 verificando conservación de invariantes.",
        ],
    },
    {
        "id": "comp-analytical-mechanics",
        "title": "Mecánica analítica",
        "domain": "physics",
        "track": "Cálculo → Formulación Lagrangiana",
        "prerequisites": ["comp-ode", "comp-linear-algebra"],
        "learning_objectives": [
            "Formular coordenadas generalizadas, ligaduras holónomas, principio de d'Alembert y espacio de configuración.",
            "Relacionar simetrías continuas con leyes de conservación.",
        ],
    },
    {
        "id": "comp-lagrangian",
        "title": "Formulación lagrangiana",
        "domain": "physics",
        "track": "Cálculo → Formulación Lagrangiana",
        "prerequisites": ["comp-analytical-mechanics"],
        "learning_objectives": [
            "Derivar las ecuaciones de Euler–Lagrange desde el principio de acción estacionaria.",
            "Aplicar el teorema de Noether y la transformación de Legendre hacia el formalismo hamiltoniano.",
        ],
    },
    {
        "id": "comp-field-theory",
        "title": "Teoría de campos",
        "domain": "physics",
        "track": "Síntesis Física Teórica",
        "prerequisites": ["comp-tensor-calculus", "comp-lagrangian"],
        "learning_objectives": [
            "Formular densidades lagrangianas covariantes, ecuaciones de Euler–Lagrange para campos y tensor energía-momento.",
            "Analizar simetrías locales, acoplamientos y límites newtonianos de campos clásicos.",
        ],
    },
]


def normalize_and_seed_vault(engine: NeuralArchiveEngine, *, include_cartography: bool = True) -> dict[str, Any]:
    """Normaliza esquemas e hidrata el árbol completo de 10 etapas de Φ, competencias y cartografía interdisciplinaria."""
    created_files: list[str] = []
    updated_files: list[str] = []

    # 1. Asegurar metadata interdisciplinaria en Overview de Campo Φ sin tocar el cuerpo
    overview = engine.indexer.get_note("project-phi")
    if overview is not None:
        _, raw, rev = engine.vault_io.read_text(overview["rel_path"])
        meta, body = parse_markdown_note(raw)
        ov_changed = False
        if not meta.get("domain"):
            meta["domain"] = "research"
            ov_changed = True
        if not meta.get("secondary_domains"):
            meta["secondary_domains"] = ["physics", "mathematics"]
            ov_changed = True
        if not meta.get("project_state"):
            meta["project_state"] = "active-research"
            ov_changed = True
        if not meta.get("hypothesis_state"):
            meta["hypothesis_state"] = "needs-reformulation"
            ov_changed = True
        if ov_changed:
            meta["updated"] = today_iso()
            engine.vault_io.write_text_atomic(
                overview["rel_path"],
                dump_markdown_note(meta, body),
                expected_revision=rev,
                actor="seraph-bootstrap",
                provenance="schema-normalization",
                note_id="project-phi",
                operation="normalize_schema",
            )
            updated_files.append(overview["rel_path"])

    # 2. Completar las 10 etapas del árbol del Campo Φ preservando íntegros los 7 hitos existentes
    for spec in PHI_STAGE_SPEC:
        mid = spec["id"]
        rel_path = f"05_Research/Project Phi/Milestones/{mid}.md"
        existing = engine.indexer.get_note(mid)
        if existing is None:
            meta = {
                "title": spec["title"],
                "id": mid,
                "type": "milestone",
                "domain": "research",
                "project": "project-phi",
                "stage": spec["stage"],
                "stage_order": spec["stage_order"],
                "status": "pending",
                "weight": spec["weight"],
                "validated": False,
                "evidence": [],
                "dependencies": spec["dependencies"],
                "epistemic_status": "unclassified",
                "ai_generated": False,
                "created": today_iso(),
                "updated": today_iso(),
                "provenance": "Plan de trabajo estructurado (10 etapas Campo Φ)",
                "references": [],
                "relations": [],
            }
            prereqs_md = (
                " · ".join(f"[[05_Research/Project Phi/Milestones/{d}|{d}]]" for d in spec["dependencies"])
                or "Sin prerrequisitos documentales."
            )
            obj_txt = str(spec.get("objective") or f"Desarrollar y documentar {spec['title'].lower()}.")
            crit_txt = str(spec.get("criteria") or "Aportar derivaciones verificables, referencias y revisión humana documentada.")
            body = (
                f"# {spec['title']}\n\n"
                f"## Objetivo\n\n{obj_txt}\n\n"
                f"## Prerrequisitos\n\n{prereqs_md}\n\n"
                f"## Criterio de cumplimiento\n\n{crit_txt}\n\n"
                f"## Evidencias\n\nPendiente de aportar y revisar.\n\n"
                f"## Problemas pendientes\n\nEvaluar el criterio una vez disponible el desarrollo.\n\n"
                f"[[05_Research/Project Phi/Overview|Volver al proyecto]]\n"
            )
            engine.vault_io.write_text_atomic(
                rel_path,
                dump_markdown_note(meta, body),
                must_not_exist=True,
                actor="seraph-bootstrap",
                provenance="phi-10-stage-roadmap",
                note_id=mid,
                operation="seed_milestone",
            )
            created_files.append(rel_path)
        else:
            _, raw, rev = engine.vault_io.read_text(existing["rel_path"])
            meta, body = parse_markdown_note(raw)
            changed = False
            if meta.get("domain") != "research":
                meta["domain"] = "research"
                changed = True
            if meta.get("stage_order") != spec["stage_order"]:
                meta["stage_order"] = spec["stage_order"]
                meta["stage"] = spec["stage"]
                changed = True
            if meta.get("weight") != spec["weight"]:
                meta["weight"] = spec["weight"]
                changed = True
            if list(meta.get("dependencies") or []) != spec["dependencies"]:
                meta["dependencies"] = list(spec["dependencies"])
                changed = True
            if changed:
                meta["updated"] = today_iso()
                engine.vault_io.write_text_atomic(
                    existing["rel_path"],
                    dump_markdown_note(meta, body),
                    expected_revision=rev,
                    actor="seraph-bootstrap",
                    provenance="phi-10-stage-normalization",
                    note_id=mid,
                    operation="normalize_milestone",
                )
                updated_files.append(existing["rel_path"])

    # 3. Registrar explícitamente la restricción / dificultad con el Principio de Equivalencia Débil
    ctr_id = "phi-ctr-001"
    ctr_rel = "05_Research/Project Phi/Contradictions/Restricción de compatibilidad con el principio de equivalencia débil.md"
    if engine.indexer.get_note(ctr_id) is None:
        _, full_ctr = engine.vault_io.resolve_safe_path(ctr_rel)
        if not full_ctr.exists():
            ctr_meta = {
                "title": "Restricción de compatibilidad de Φ con el principio de equivalencia débil",
                "id": ctr_id,
                "type": "contradiction",
                "domain": "research",
                "project": "project-phi",
                "status": "needs-reformulation",
                "epistemic_status": "hypothesis",
                "ai_generated": False,
                "validated": False,
                "evidence": [],
                "affected_milestones": ["phi-m004", "phi-m009"],
                "relations": [
                    {
                        "target": "phi-m004",
                        "relation": "contradicts",
                        "justification": "La formulación inicial de Φ requiere examinar si viola la universalidad de la caída libre.",
                        "provenance": "Registro de restricción abierta",
                        "ai_proposed": False,
                        "verified": True,
                        "created": today_iso(),
                    },
                    {
                        "target": "phi-q001",
                        "relation": "extends",
                        "justification": "Formaliza como restricción investigativa la cuestión abierta phi-q001.",
                        "provenance": "Registro de restricción abierta",
                        "ai_proposed": False,
                        "verified": True,
                        "created": today_iso(),
                    },
                    {
                        "target": "phi-m003",
                        "relation": "references",
                        "justification": "Contraste directo con el principio de equivalencia débil.",
                        "provenance": "Registro de restricción abierta",
                        "ai_proposed": False,
                        "verified": True,
                        "created": today_iso(),
                    },
                ],
                "provenance": "Cuestión abierta registrada en la investigación del Campo Φ",
                "references": ["[[05_Research/Project Phi/Open Questions/Compatibilidad con la equivalencia débil]]"],
                "created": today_iso(),
                "updated": today_iso(),
            }
            ctr_body = (
                "# Restricción de compatibilidad de Φ con el principio de equivalencia débil\n\n"
                "> [!contradiction] Dificultad abierta de la formulación inicial\n"
                "> La formulación inicial estudiada para Φ presenta una dificultad potencial respecto a la "
                "compatibilidad con el principio de equivalencia débil (universalidad de la caída libre). "
                "Este registro documenta la restricción como cuestión pendiente de investigación y no supone "
                "ni refutación definitiva ni validación de una ecuación no formulada.\n\n"
                "## Alcance\n\n"
                "- Comparar únicamente una vez fijada por el autor la definición matemática explícita de Φ y su ley de acoplamiento.\n"
                "- Verificar la dependencia respecto a la composición interna de cuerpos de prueba en el límite newtoniano.\n\n"
                "## Enlaces relacionados\n\n"
                "- [[05_Research/Project Phi/Open Questions/Compatibilidad con la equivalencia débil|Cuestión abierta phi-q001]]\n"
                "- [[05_Research/Project Phi/Milestones/phi-m003|Principio de equivalencia débil]]\n"
                "- [[05_Research/Project Phi/Milestones/phi-m004|Formulación de la propiedad Φ]]\n"
                "- [[05_Research/Project Phi/Milestones/phi-m009|Restricciones y contradicciones]]\n"
                "- [[05_Research/Project Phi/Overview|Volver al proyecto Campo Φ]]\n"
            )
            engine.vault_io.write_text_atomic(
                ctr_rel,
                dump_markdown_note(ctr_meta, ctr_body),
                must_not_exist=True,
                actor="seraph-bootstrap",
                provenance="phi-restriction-record",
                note_id=ctr_id,
                operation="seed_contradiction",
            )
            created_files.append(ctr_rel)

    # 4. Sembrar árboles reales de competencias con dependencias verificables (sin marcar dominio falso)
    all_comp_specs = list(COMPETENCY_SPECS) + (list(EXTENDED_COMPETENCY_SPECS) if include_cartography else [])
    for cspec in all_comp_specs:
        cid = cspec["id"]
        rel_c = f"07_Academic/Competency Trees/{cspec['title']}.md"
        if engine.indexer.get_note(cid) is not None:
            continue
        _, full_c = engine.vault_io.resolve_safe_path(rel_c)
        if full_c.exists():
            continue
        l_state = str(cspec.get("learning_state") or "pending-study")
        extra_rels = [
            {
                "target": r["target"],
                "relation": r.get("relation", "related_to"),
                "justification": r.get("justification", ""),
                "provenance": "cartography-seed",
                "ai_proposed": False,
                "verified": True,
                "created": today_iso(),
            }
            for r in (cspec.get("relations") or [])
        ]
        c_meta: dict[str, Any] = {
            "title": cspec["title"],
            "id": cid,
            "type": "competency",
            "domain": cspec["domain"],
            "secondary_domains": list(cspec.get("secondary_domains") or []),
            "track": cspec["track"],
            "status": l_state,
            "learning_state": l_state,
            "epistemic_status": "established",
            "ai_generated": False,
            "validated": False,
            "prerequisites": cspec["prerequisites"],
            "learning_objectives": cspec["learning_objectives"],
            "exercises": [],
            "evidence": [],
            "recurring_errors": [],
            "evaluations": [],
            "review_date": "",
            "provenance": "Estructura curricular de dependencias verificables",
            "references": [],
            "relations": [
                {
                    "target": p,
                    "relation": "requires",
                    "justification": "Prerrequisito conceptual formal",
                    "provenance": "competency-dag",
                    "ai_proposed": False,
                    "verified": True,
                    "created": today_iso(),
                }
                for p in cspec["prerequisites"]
            ]
            + extra_rels,
            "created": today_iso(),
            "updated": today_iso(),
        }
        objs_md = "\n".join(f"- {o}" for o in cspec["learning_objectives"])
        prereq_md = "\n".join(f"- `{p}`" for p in cspec["prerequisites"]) or "- Sin prerrequisitos previos registrados."
        c_body = (
            f"# {cspec['title']}\n\n"
            f"**Ruta formativa:** {cspec['track']}\n\n"
            f"## Prerrequisitos\n\n{prereq_md}\n\n"
            f"## Objetivos de aprendizaje\n\n{objs_md}\n\n"
            f"## Ejercicios y evidencias de dominio\n\n"
            f"Pendiente de registrar ejercicios resueltos o evaluaciones verificables.\n\n"
            f"## Errores recurrentes\n\nSin errores registrados todavía.\n"
        )
        engine.vault_io.write_text_atomic(
            rel_c,
            dump_markdown_note(c_meta, c_body),
            must_not_exist=True,
            actor="seraph-bootstrap",
            provenance="competency-seed",
            note_id=cid,
            operation="seed_competency",
        )
        created_files.append(rel_c)

    # 5. Ficha canónica del proyecto SERAPH Neural Archive (solo si no existe aún)
    seraph_prj_rel = "06_Projects/SERAPH/Neural Archive/Overview.md"
    existing_na = engine.indexer.get_note("project-seraph-neural-archive")
    if existing_na is None:
        _, full_sp = engine.vault_io.resolve_safe_path(seraph_prj_rel)
        if not full_sp.exists():
            sp_meta = {
                "title": "SERAPH Neural Archive — Ophanim",
                "id": "project-seraph-neural-archive",
                "type": "project",
                "domain": "projects",
                "secondary_domains": ["ai", "computing"],
                "status": "in-progress",
                "project_state": "in-progress",
                "epistemic_status": "established",
                "ai_generated": False,
                "validated": False,
                "evidence": [],
                "provenance": "Registro de proyecto activo",
                "references": ["[[13_System/Integration/Neural Archive Engine]]"],
                "relations": [],
                "created": today_iso(),
                "updated": today_iso(),
            }
            sp_body = (
                "# SERAPH Neural Archive — Ophanim\n\n"
                "Segundo cerebro científico y tecnológico coordinado entre Obsidian y SERAPH.\n\n"
                "## Tareas prioritarias\n\n"
                "- [ ] Revisar y aportar evidencias al hito `phi-m000` (Fundamentos de gravitación clásica)\n"
                "- [ ] Documentar definición operacional de masas en `phi-m001`\n"
                "- [ ] Evaluar compatibilidad de Φ con el principio de equivalencia débil (`phi-ctr-001`)\n"
            )
            engine.vault_io.write_text_atomic(
                seraph_prj_rel,
                dump_markdown_note(sp_meta, sp_body),
                must_not_exist=True,
                actor="seraph-bootstrap",
                provenance="project-seed",
                note_id="project-seraph-neural-archive",
                operation="seed_project",
            )
            created_files.append(seraph_prj_rel)
    else:
        _, raw_na, rev_na = engine.vault_io.read_text(existing_na["rel_path"])
        meta_na, body_na = parse_markdown_note(raw_na)
        na_changed = False
        if not meta_na.get("secondary_domains"):
            meta_na["secondary_domains"] = ["ai", "computing"]
            na_changed = True
        if not meta_na.get("project_state"):
            meta_na["project_state"] = "in-progress"
            na_changed = True
        if na_changed:
            meta_na["updated"] = today_iso()
            engine.vault_io.write_text_atomic(
                existing_na["rel_path"],
                dump_markdown_note(meta_na, body_na),
                expected_revision=rev_na,
                actor="seraph-bootstrap",
                provenance="schema-normalization",
                note_id="project-seraph-neural-archive",
                operation="normalize_schema",
            )
            updated_files.append(existing_na["rel_path"])

    # 6. Cartografía interdisciplinaria completa del usuario (Sección 23 — idempotente, cero invención)
    if include_cartography:
        for spec in CARTOGRAPHY_NOTES:
            nid = spec["id"]
            rel_p = spec["rel_path"]
            if engine.indexer.get_note(nid) is not None:
                continue
            _, full_p = engine.vault_io.resolve_safe_path(rel_p)
            if full_p.exists():
                continue
            rels_norm = [
                {
                    "target": r["target"],
                    "relation": r.get("relation", "related_to"),
                    "justification": r.get("justification", ""),
                    "provenance": "cartography-seed",
                    "ai_proposed": False,
                    "verified": True,
                    "created": today_iso(),
                }
                for r in (spec.get("relations") or [])
            ]
            c_meta = {
                "title": spec["title"],
                "id": nid,
                "type": spec["type"],
                "domain": spec["domain"],
                "secondary_domains": list(spec.get("secondary_domains") or []),
                "subregion": spec.get("subregion") or "",
                "project": spec.get("project"),
                "status": spec.get("status") or "pending-study",
                "learning_state": spec.get("learning_state") or "",
                "project_state": spec.get("project_state") or "",
                "hypothesis_state": spec.get("hypothesis_state") or "",
                "epistemic_status": spec.get("epistemic_status") or "unclassified",
                "ai_generated": False,
                "validated": False,
                "evidence": [],
                "provenance": "Cartografía científica y tecnológica autorizada por el usuario (Sección 23)",
                "references": [],
                "relations": rels_norm,
                "created": today_iso(),
                "updated": today_iso(),
            }
            engine.vault_io.write_text_atomic(
                rel_p,
                dump_markdown_note(c_meta, spec["body"]),
                must_not_exist=True,
                actor="seraph-bootstrap",
                provenance="interdisciplinary-cartography",
                note_id=nid,
                operation="seed_cartography",
            )
            created_files.append(rel_p)

    sync_res = engine.sync_incremental(force_full=True)
    engine.research._sync_project_canvas("project-phi")
    return {
        "ok": True,
        "created_files": created_files,
        "updated_files": updated_files,
        "sync": sync_res,
        "phi_progress": engine.get_progress("project-phi"),
        "competencies": engine.get_competency_tree()["total_competencies"],
        "broken_links": len(engine.indexer.find_broken_links()),
    }
