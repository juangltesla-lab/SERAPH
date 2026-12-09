"""Capa 1: Motor de razonamiento y generación híbrido (Gemini API + núcleo local)."""
from __future__ import annotations

import inspect
from typing import AsyncIterator

from .adaptive_pedagogy import education_manager
from .llm_adapter import StreamChunk, cognitive_router
from .pedagogy import PedagogyPlan
from .personality import build_persona_prompt, detect_debate_or_claim


class ReasoningEngine:
    """Adaptador modular sobre HybridCognitiveRouter conservando compatibilidad con mocks locales."""

    def __init__(self, providers, profile=None):
        self.providers = providers
        self.profile = profile

    def build_system_prompt(
        self,
        question: str,
        plan: PedagogyPlan,
        *,
        include_tools_note: bool = False,
        temporal_context: str = "",
        capability_context: str = "",
        fast_mode: bool = False,
        conference_directive: str = "",
    ) -> str:
        debate = False if fast_mode else detect_debate_or_claim(question)
        p_cfg = self.profile.read_personality_config() if (self.profile and hasattr(self.profile, "read_personality_config")) else None
        prompt = build_persona_prompt(
            level=plan.level,
            debate_mode=debate,
            depth_note=plan.epistemic_note,
            plan=plan,
            include_tools_note=(include_tools_note and not fast_mode),
            personality_config=p_cfg,
            temporal_context=temporal_context,
            capability_context="" if fast_mode else capability_context,
            fast_mode=fast_mode,
        )
        if conference_directive:
            prompt += "\n" + conference_directive
        if not fast_mode:
            obs = education_manager.observe_interaction(question, topic=plan.discipline)
            edu_directives = education_manager.build_prompt_directives(
                question, observation_signal=obs.get("signal", "neutral")
            )
            if edu_directives:
                prompt += "\n" + edu_directives
            if plan.discipline and plan.discipline not in {"general", "Ciencia e ingeniería"} and plan.needs_cards:
                prompt += f"\nDisciplina principal: {plan.discipline}."
        return prompt

    async def stream_events(
        self,
        question: str,
        context: str,
        history: list[dict],
        plan: PedagogyPlan,
        *,
        images: list[tuple[bytes, str]] | None = None,
        tool_declarations: list[dict] | None = None,
        privacy_local_only: bool = False,
        turn: str = "",
        temporal_context: str = "",
        capability_context: str = "",
        fast_mode: bool = False,
        conference_directive: str = "",
    ) -> AsyncIterator[StreamChunk]:
        system_prompt = self.build_system_prompt(
            question,
            plan,
            include_tools_note=bool(tool_declarations),
            temporal_context=temporal_context,
            capability_context=capability_context,
            fast_mode=fast_mode,
            conference_directive=conference_directive,
        )
        # Si es un proveedor mock de prueba unitaria (sin atributo .http real), usar su text_stream directamente
        if not hasattr(self.providers, "http"):
            sig = inspect.signature(self.providers.text_stream)
            if "system_prompt" in sig.parameters:
                it = self.providers.text_stream(question, context, history, system_prompt=system_prompt)
            else:
                it = self.providers.text_stream(question, context, history)
            async for tok in it:
                yield StreamChunk(kind="token", text=tok)
            yield StreamChunk(kind="meta", meta={"provider": "local", "model": "mock"})
            return

        async for chunk in cognitive_router.stream_response(
            providers=self.providers,
            question=question,
            context=context,
            history=history,
            system_prompt=system_prompt,
            images=images,
            tool_declarations=tool_declarations,
            privacy_local_only=privacy_local_only,
            turn=turn,
            profile=self.profile,
            fast_mode=fast_mode,
        ):
            yield chunk

    async def stream(
        self,
        question: str,
        context: str,
        history: list[dict],
        plan: PedagogyPlan,
    ) -> AsyncIterator[str]:
        async for chunk in self.stream_events(question, context, history, plan):
            if chunk.kind == "token" and chunk.text:
                yield chunk.text
