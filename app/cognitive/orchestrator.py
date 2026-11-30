"""Orquestador de las 9 capas cognitivas de SERAPH.

Produce el contrato de respuesta estructurada de doble canal:
`display_text`, `speech_text`, `equations`, `definitions`, `validation` y `visual_state`.
"""
from __future__ import annotations

import asyncio

from .. import config
from ..science import check_question
from .math_repr import enrich_definitions, represent
from .memory import MemoryEngine
from .pedagogy import PedagogyPlan, classify_pedagogy
from .reasoning import ReasoningEngine
from .schema import StructuredResponse, ValidationReport
from .speech import SpeechEngine
from .validation import audit_llm_response, solve_scientific_query
from .verbal import validate_speech_text
from .visual_state import build_visual_state


class CognitiveOrchestrator:
    """Coordina las 9 capas cognitivas sin duplicar modelos pesados."""

    def __init__(self, providers, profile):
        self.providers = providers
        self.memory = MemoryEngine(profile)
        self.reasoning = ReasoningEngine(providers, profile)
        self.speech = SpeechEngine(providers)

    async def inspect_scientific_solution(self, question: str, learning: dict | None = None) -> dict | None:
        if not config.ENABLE_CAS:
            return None
        # 1. Motor científico avanzado (Maxwell, EDO 2do orden, derivada parcial pedagógica, producto vectorial, análisis dimensional Pint)
        rich = await asyncio.to_thread(solve_scientific_query, question, learning)
        if rich is not None:
            return rich
        # 2. Motor CAS general existente en proceso cancelable (integrales, límites, derivadas, aritmética dictada, unidades)
        basic = await check_question(question)
        if basic is not None:
            plan = classify_pedagogy(question, learning)
            validation = ValidationReport(
                status=basic["status"],
                verified=basic["status"] == "verified",
                method="SymPy (proceso simbólico aislado)",
                algebraic_check={
                    "checked": True,
                    "valid": basic["status"] == "verified",
                    "detail": "Verificación simbólica en subproceso SymPy.",
                },
            ).to_dict()
            return {
                "status": basic["status"],
                "card_type": "ecuaciones" if plan.card_type == "general" else plan.card_type,
                "steps": basic["steps"],
                "definitions": [],
                "validation": validation,
                "visuals": [],
                "pedagogy": plan.to_dict(),
            }
        return None

    async def build_structured_response(
        self,
        *,
        question: str,
        steps: list[dict],
        definitions: list[dict],
        validation: dict,
        card_type: str,
        visuals: list[dict],
        pedagogy: dict,
        math_active: bool,
    ) -> StructuredResponse:
        display_text = "\n\n".join(step["source"] for step in steps)
        spoken_parts = [step.get("brief") or step.get("spoken") or "" for step in steps if not step.get("warning")]
        raw_speech = " ".join(p.strip() for p in spoken_parts if p.strip())
        speech_text, _ = validate_speech_text(raw_speech)
        equations = []
        for step in steps:
            equations.extend(step.get("equations") or [])
        enriched_defs = await enrich_definitions(definitions)

        visual_state = build_visual_state(
            "generacion",
            math_active=math_active,
            science_active=bool(validation.get("verified") or enriched_defs),
            pedagogy_active=bool(pedagogy),
        ).to_dict()

        return StructuredResponse(
            display_text=display_text,
            speech_text=speech_text,
            equations=equations,
            definitions=enriched_defs,
            validation=validation,
            visual_state=visual_state,
            card_type=card_type,
            visuals=visuals,
            steps=steps,
            pedagogy=pedagogy,
        )

    async def answer_direct(self, question: str, *, privacy_local_only: bool = False) -> StructuredResponse:
        """Ejecuta el pipeline completo de forma directa (útil para API REST y pruebas)."""
        from .llm_adapter import cognitive_router

        use_gemini, _ = cognitive_router.should_use_gemini(profile=self.memory.profile, privacy_local_only=privacy_local_only)
        context, learning = await self.memory.load_context(query=question, for_external_cloud=use_gemini)
        plan = classify_pedagogy(question, learning)
        solved = await self.inspect_scientific_solution(question, learning)
        rendered_steps = []
        if solved is not None:
            for idx, step in enumerate(solved["steps"], start=1):
                rendered = await represent(step["text"], spoken_override=step.get("spoken"))
                brief_text = step.get("brief") or rendered["spoken"]
                if step.get("brief"):
                    brief_text, _ = validate_speech_text(step["brief"])
                rendered_steps.append({
                    **rendered,
                    "id": f"direct-{idx}",
                    "role": step["role"],
                    "brief": brief_text,
                })
            return await self.build_structured_response(
                question=question,
                steps=rendered_steps,
                definitions=solved.get("definitions", []),
                validation=solved.get("validation", ValidationReport().to_dict()),
                card_type=solved.get("card_type", plan.card_type),
                visuals=solved.get("visuals", []),
                pedagogy=solved.get("pedagogy", plan.to_dict()),
                math_active=any(s.get("equations") for s in rendered_steps),
            )

        parts: list[str] = []
        async for chunk in self.reasoning.stream_events(
            question,
            context,
            self.memory.recent_history(),
            plan,
            privacy_local_only=privacy_local_only,
            turn="direct",
        ):
            if chunk.kind == "token" and chunk.text:
                parts.append(chunk.text)
        reply = "".join(parts).strip()
        if not reply and hasattr(self.providers, "answer"):
            system_prompt = self.reasoning.build_system_prompt(question, plan)
            reply = await self.providers.answer(question, context, self.memory.recent_history(), system_prompt=system_prompt)
        rendered = await represent(reply)
        rendered_steps.append({
            **rendered,
            "id": "direct-1",
            "role": "paso",
            "brief": rendered["spoken"],
        })
        audit = audit_llm_response(question, reply).to_dict()
        return await self.build_structured_response(
            question=question,
            steps=rendered_steps,
            definitions=[],
            validation=audit,
            card_type=plan.card_type,
            visuals=[],
            pedagogy=plan.to_dict(),
            math_active=bool(rendered["equations"]),
        )
