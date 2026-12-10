"""Motor cognitivo híbrido y redundante: Gemini API (principal) + núcleo local (respaldo).

Implementa:
- Adaptador común para Gemini (SDK oficial `google-genai`) y núcleo local (`llama.cpp` / OpenAI-compatible).
- Streaming real, cancelación limpia, interpretación multimodal de imágenes y llamadas a funciones.
- 4 modos operativos: `auto`, `local`, `gemini`, `advanced`.
- Failover automático con circuit breaker, reintentos limitados por tipo de error y continuación tras corte parcial.
- Recuperación adaptativa automática de Gemini en segundo plano.
- Medición de latencia (TTFT), tokens, costos estimados USD y presupuesto diario/mensual.
"""
from __future__ import annotations

import asyncio
import base64
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncIterator

import httpx

from .. import config
from ..config import Fault
from ..telemetry import record, set_runtime_state
from .providers_openai import (
    discover_openai_models,
    select_best_openai_model,
    stream_openai_responses,
)

# Costos estimados orientativos (USD por 1M tokens: entrada, salida)
MODEL_PRICING_PER_M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.075, 0.30),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-3-flash-preview": (0.15, 0.60),
    "gemini-3.1-pro-preview": (1.25, 10.00),
    "seraph-local": (0.0, 0.0),
}

COMPLEX_QUERY_RE = re.compile(
    r"\b(demuestra|demostraci[oó]n\s+formal|deduce\s+rigurosamente|teorema\s+de|"
    r"euler-lagrange|einstein-infeld-hoffmann|covarian[tc]|variedad\s+simpl[eé]ctica|"
    r"topolog[ií]a\s+algebraica|teor[ií]a\s+de\s+cuerdas|tensor\s+de\s+riemann|postnewtonian)\b",
    re.I,
)


def estimate_cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    for prefix, (p_in, p_out) in MODEL_PRICING_PER_M.items():
        if model.startswith(prefix):
            return round((tokens_in * p_in + tokens_out * p_out) / 1_000_000.0, 6)
    return 0.0


def classify_provider_error(exc: BaseException) -> tuple[str, bool, str]:
    """Clasifica el error en (kind, retryable, user_visual_notice)."""
    text = f"{type(exc).__name__}: {exc}".lower()
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None) or getattr(exc, "provider_status", None)

    if status in (401, 403) or any(k in text for k in ("api_key_invalid", "invalid api key", "permission_denied", "unauthenticated", "401", "403")):
        return "auth", False, "Credenciales de Gemini rechazadas. Núcleo local activo."
    if status == 429 or any(k in text for k in ("resource_exhausted", "quota", "rate limit", "429")):
        return "quota", False, "Cuota del proveedor alcanzada. Núcleo local activo."
    if status == 404 or "404" in text or "not found" in text or "no longer available" in text:
        return "not_found", False, "Modelo de Gemini no disponible para esta clave."
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)) or "timeout" in text or "deadline" in text:
        return "timeout", True, "Gemini agotó el tiempo de espera. Núcleo local activo."
    if isinstance(exc, httpx.RequestError) or any(k in text for k in ("connect", "dns", "network", "unreachable", "nodename", "getaddrinfo", "connection")):
        return "network", True, "Sin conexión con Gemini. Núcleo local activo."
    if status in (500, 502, 503, 504) or any(k in text for k in ("503", "500", "502", "504", "unavailable", "internal")):
        return "server", True, "Gemini temporalmente indisponible. Núcleo local activo."
    return "unknown", True, "Gemini no disponible. Núcleo local activo."


@dataclass
class StreamChunk:
    kind: str  # "token" | "tool_call" | "notice" | "meta"
    text: str = ""
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    level: str = "info"
    meta: dict[str, Any] = field(default_factory=dict)


class HybridCognitiveRouter:
    """Enrutador cognitivo redundante con estado compartido de SERAPH."""

    def __init__(self):
        self.mode: str = config.AI_MODE  # auto | local | gemini | openai | advanced
        self.fast_model: str = config.GEMINI_MODEL_FAST
        self.advanced_model: str = config.GEMINI_MODEL_ADVANCED
        self.openai_fast_model: str = config.OPENAI_MODEL_FAST
        self.openai_advanced_model: str = config.OPENAI_MODEL_ADVANCED
        self.privacy_send_profile: bool = config.AI_PRIVACY_SEND_PROFILE

        self._gemini_client = None
        self._discovered_models: list[str] = []
        self._discovered_openai_models: list[str] = []
        self._models_fetched_at: float = 0.0
        self._openai_models_fetched_at: float = 0.0
        self._openai_open_until: float = 0.0
        self._openai_last_error: str = ""

        # Circuit breaker de Gemini
        self._gemini_open_until: float = 0.0
        self._gemini_fail_count: int = 0
        self._gemini_last_error: str = ""
        self._gemini_last_error_kind: str = ""
        self._gemini_last_ok_at: str = ""
        self._recovery_backoff_s: float = 15.0
        self._next_probe_at: float = 0.0

        # Estado por modelo: la cuota de Gemini es POR MODELO, por lo que un 429 en
        # gemini-2.5-flash no implica que gemini-3-flash-preview esté agotado.
        self._model_cooldown_until: dict[str, float] = {}
        self._model_unavailable: set[str] = set()  # 404 / retirado para nuevos usuarios
        self.failover_log: list[dict] = []

        self.active_provider: str = "gemini" if (config.GEMINI_API_KEY and self.mode != "local") else "local"
        self.active_model: str = self.fast_model if self.active_provider == "gemini" else config.CHAT.model
        self.status_label: str = "gemini_active" if self.active_provider == "gemini" else "local_active"

    def _get_gemini_client(self):
        if not config.GEMINI_API_KEY:
            raise Fault("GEMINI_API_KEY no está configurada en .env.")
        if self._gemini_client is None:
            from google import genai
            from google.genai import types
            self._gemini_client = genai.Client(
                api_key=config.GEMINI_API_KEY,
                http_options=types.HttpOptions(api_version="v1beta"),
            )
        return self._gemini_client

    def set_mode(self, mode: str) -> dict:
        if mode not in {"auto", "local", "gemini", "openai", "advanced"}:
            raise Fault(f"Modo cognitivo inválido: {mode}. Opciones: auto, local, gemini, openai, advanced.")
        self.mode = mode
        if mode in {"auto", "gemini", "advanced"} and config.GEMINI_API_KEY:
            self.reset_circuit()
        if mode == "openai":
            self._openai_open_until = 0.0
            self._openai_last_error = ""
        self._sync_status()
        return self.status_snapshot()

    def set_models(self, *, fast_model: str | None = None, advanced_model: str | None = None) -> dict:
        if fast_model:
            self.fast_model = fast_model.strip()
        if advanced_model:
            self.advanced_model = advanced_model.strip()
        self._sync_status()
        return self.status_snapshot()

    def reset_circuit(self):
        self._gemini_open_until = 0.0
        self._gemini_fail_count = 0
        self._recovery_backoff_s = 15.0
        self._next_probe_at = 0.0
        self._gemini_last_error = ""
        self._gemini_last_error_kind = ""
        self._sync_status()

    def _is_gemini_circuit_open(self) -> bool:
        if self._gemini_open_until <= 0:
            return False
        now = time.monotonic()
        if now >= self._gemini_open_until:
            # Cooldown expirado: listo para reevaluar en siguiente solicitud o sondeo
            return False
        return True

    def _open_gemini_circuit(self, kind: str, detail: str):
        self._gemini_fail_count += 1
        self._gemini_last_error = detail[:220]
        self._gemini_last_error_kind = kind
        cooldown = config.AI_COOLDOWN_S if kind != "auth" else max(config.AI_COOLDOWN_S, 120.0)
        self._gemini_open_until = time.monotonic() + cooldown
        self._recovery_backoff_s = min(120.0, 15.0 * (2 ** min(self._gemini_fail_count - 1, 3)))
        self._next_probe_at = time.monotonic() + self._recovery_backoff_s
        self.active_provider = "local"
        self.active_model = config.CHAT.model
        self.status_label = "local_active"
        set_runtime_state(cognitive_provider="local", cognitive_model=self.active_model)

    def _mark_gemini_healthy(self, model_name: str):
        was_degraded = bool(self._gemini_open_until or self._gemini_fail_count)
        self._gemini_open_until = 0.0
        self._gemini_fail_count = 0
        self._gemini_last_error = ""
        self._gemini_last_error_kind = ""
        self._recovery_backoff_s = 15.0
        self._gemini_last_ok_at = datetime.now(timezone.utc).isoformat()
        self.active_provider = "gemini"
        self.active_model = model_name
        self.status_label = "gemini_active"
        set_runtime_state(cognitive_provider="gemini", cognitive_model=model_name)
        return was_degraded

    def _sync_status(self):
        if self.mode == "local":
            self.active_provider = "local"
            self.active_model = config.CHAT.model
            self.status_label = "local_active"
        elif self.mode == "openai" and config.OPENAI_API_KEY and time.monotonic() >= self._openai_open_until:
            self.active_provider = "openai"
            self.active_model = self.openai_fast_model
            self.status_label = "openai_active"
        elif not config.GEMINI_API_KEY and config.OPENAI_API_KEY and time.monotonic() >= self._openai_open_until:
            self.active_provider = "openai"
            self.active_model = self.openai_advanced_model if self.mode == "advanced" else self.openai_fast_model
            self.status_label = "openai_active"
        elif not config.GEMINI_API_KEY:
            self.active_provider = "local"
            self.active_model = config.CHAT.model
            self.status_label = "local_active"
        elif self._is_gemini_circuit_open():
            self.active_provider = "local"
            self.active_model = config.CHAT.model
            self.status_label = "recovering" if config.AI_AUTO_RECOVERY else "local_active"
        else:
            self.active_provider = "gemini"
            self.active_model = self.advanced_model if self.mode == "advanced" else self.fast_model
            self.status_label = "gemini_active"
        set_runtime_state(cognitive_provider=self.active_provider, cognitive_model=self.active_model)

    # Cadena verificada empíricamente (gemini-2.5-flash-lite eliminado por 404; gemini-3.1-flash-lite-preview ~0.44-0.71 s TTFT)
    GEMINI_FALLBACK_CHAIN = (
        "gemini-2.5-flash",
        "gemini-3.1-flash-lite-preview",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
        "gemini-2.5-pro",
        "gemini-3.1-pro-preview",
    )

    async def discover_openai_models_cached(self, http: httpx.AsyncClient, *, force: bool = False) -> list[str]:
        if not config.OPENAI_API_KEY:
            return []
        if not force and self._discovered_openai_models and (time.monotonic() - self._openai_models_fetched_at) < 600:
            return list(self._discovered_openai_models)
        models = await discover_openai_models(http, api_key=config.OPENAI_API_KEY)
        if models:
            self._discovered_openai_models = models
            self._openai_models_fetched_at = time.monotonic()
            self.openai_fast_model = select_best_openai_model(models, tier="fast", configured=self.openai_fast_model)
            self.openai_advanced_model = select_best_openai_model(models, tier="advanced", configured=self.openai_advanced_model)
        return list(self._discovered_openai_models)

    def should_use_openai(self, *, privacy_local_only: bool = False) -> tuple[bool, str]:
        if privacy_local_only or self.mode == "local" or self.mode == "gemini":
            return False, ""
        if not config.OPENAI_API_KEY:
            if self.mode == "openai":
                return False, "OPENAI_API_KEY no configurada en .env."
            return False, ""
        if time.monotonic() < self._openai_open_until:
            return False, "OpenAI en pausa temporal tras error reciente."
        if self.mode == "openai" or config.AI_PRIMARY_PROVIDER == "openai" or (not config.GEMINI_API_KEY):
            return True, ""
        return False, ""

    def _note_model_failure(self, model: str, kind: str, detail: str):
        now = time.monotonic()
        if kind == "not_found":
            self._model_unavailable.add(model)
        elif kind == "quota":
            m = re.search(r"retry(?:delay)?['\"]?\s*[:=]?\s*['\"]?(\d+(?:\.\d+)?)s", detail, re.I)
            per_day = bool(re.search(r"per\s*day|PerDay|daily", detail, re.I))
            delay = float(m.group(1)) if m else (900.0 if per_day else 60.0)
            self._model_cooldown_until[model] = now + max(10.0, min(delay, 3600.0))
        elif kind in {"timeout", "server"}:
            self._model_cooldown_until[model] = now + 120.0
        self.failover_log.append({
            "utc": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "kind": kind,
            "detail": detail[:160],
        })
        del self.failover_log[:-30]

    def candidate_models(self, primary: str) -> list[str]:
        """Orden de modelos Gemini a intentar, omitiendo los agotados (429) o retirados (404)."""
        now = time.monotonic()
        ordered: list[str] = []
        discovered = set(self._discovered_models)
        for m in (primary, self.fast_model, *self.GEMINI_FALLBACK_CHAIN):
            if not m or m in ordered:
                continue
            if m != primary and discovered and m not in discovered:
                continue
            if m in self._model_unavailable:
                continue
            if self._model_cooldown_until.get(m, 0.0) > now:
                continue
            ordered.append(m)
        return ordered[:5]

    def choose_gemini_model(self, question: str, *, has_images: bool = False) -> str:
        if self.mode == "advanced":
            return self.advanced_model
        if has_images:
            return self.fast_model
        if COMPLEX_QUERY_RE.search(question) and len(question) >= 24:
            return self.advanced_model if self.advanced_model else self.fast_model
        return self.fast_model

    def should_use_gemini(self, *, profile=None, privacy_local_only: bool = False) -> tuple[bool, str]:
        if privacy_local_only:
            return False, "Procesamiento local solicitado por privacidad."
        if self.mode == "local":
            return False, "Modo local activo."
        if not config.GEMINI_API_KEY:
            return False, "GEMINI_API_KEY no configurada. Núcleo local activo."
        if self._is_gemini_circuit_open():
            return False, "Gemini en pausa por recuperación automática. Núcleo local activo."
        if profile is not None:
            usage = profile.usage_summary()
            if usage["today"]["tokens_total"] >= config.AI_DAILY_TOKEN_LIMIT or usage["today"]["cost_usd"] >= config.AI_DAILY_COST_USD_LIMIT:
                return False, "Presupuesto diario de Gemini alcanzado. Núcleo local activo."
            if usage["month"]["tokens_total"] >= config.AI_MONTHLY_TOKEN_LIMIT or usage["month"]["cost_usd"] >= config.AI_MONTHLY_COST_USD_LIMIT:
                return False, "Presupuesto mensual de Gemini alcanzado. Núcleo local activo."
        return True, ""

    async def discover_gemini_models(self, http: httpx.AsyncClient, *, force: bool = False) -> list[str]:
        """Consulta el catálogo real disponible para GEMINI_API_KEY (con caché de 10 min)."""
        if not config.GEMINI_API_KEY:
            return []
        if not force and self._discovered_models and (time.monotonic() - self._models_fetched_at) < 600:
            return list(self._discovered_models)
        try:
            r = await http.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                headers={"x-goog-api-key": config.GEMINI_API_KEY},
                timeout=12.0,
            )
            if r.status_code == 200:
                models = [
                    m["name"].replace("models/", "")
                    for m in r.json().get("models", [])
                    if "generateContent" in m.get("supportedGenerationMethods", [])
                    and "gemini" in m.get("name", "").lower()
                    and "tts" not in m.get("name", "").lower()
                    and "image" not in m.get("name", "").lower()
                ]
                self._discovered_models = models
                self._models_fetched_at = time.monotonic()
                if models:
                    if self.fast_model not in models and "gemini-2.5-flash" in models:
                        self.fast_model = "gemini-2.5-flash"
                    if self.advanced_model not in models and "gemini-2.5-pro" in models:
                        self.advanced_model = "gemini-2.5-pro"
                return list(models)
        except Exception:
            pass
        return list(self._discovered_models)

    async def probe_gemini_recovery(self, http: httpx.AsyncClient) -> bool:
        """Comprobación ligera de recuperación cuando Gemini estaba degradado."""
        if not config.GEMINI_API_KEY or not config.AI_AUTO_RECOVERY:
            return False
        if not self._gemini_open_until and self._gemini_fail_count == 0:
            return True
        now = time.monotonic()
        if now < self._next_probe_at:
            return False
        self.status_label = "recovering"
        try:
            r = await http.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                headers={"x-goog-api-key": config.GEMINI_API_KEY},
                timeout=6.0,
            )
            if r.status_code == 200:
                self._mark_gemini_healthy(self.fast_model)
                return True
            kind, _, _ = classify_provider_error(Fault(f"HTTP {r.status_code}"))
            self._open_gemini_circuit(kind, f"HTTP {r.status_code}")
            return False
        except Exception as exc:
            kind, _, _ = classify_provider_error(exc)
            self._open_gemini_circuit(kind, str(exc))
            return False

    async def local_health(self, http: httpx.AsyncClient) -> dict:
        if config.CHAT.kind != "local":
            return {"available": bool(config.CHAT.key), "model": config.CHAT.model, "kind": config.CHAT.kind}
        try:
            r = await http.get(f"http://127.0.0.1:{config.LOCAL_PORT}/health", timeout=1.5)
            return {"available": r.status_code == 200, "model": config.CHAT.model, "kind": "local", "http_status": r.status_code}
        except Exception as exc:
            return {"available": False, "model": config.CHAT.model, "kind": "local", "detail": str(exc)[:120]}

    def _build_gemini_contents(
        self,
        question: str,
        context: str,
        history: list[dict],
        images: list[tuple[bytes, str]] | None = None,
        continuation_prefix: str = "",
    ):
        from google.genai import types

        contents = []
        if context:
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=f"[Contexto selectivo de memoria]\n{context}")]))
            contents.append(types.Content(role="model", parts=[types.Part.from_text(text="Contexto registrado.")]))
        for msg in history:
            role = "model" if msg.get("role") == "assistant" else "user"
            text_val = msg.get("content", "")
            if isinstance(text_val, str) and text_val.strip():
                contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text_val)]))

        user_parts = [types.Part.from_text(text=question)]
        if images:
            for raw_bytes, mime in images:
                user_parts.append(types.Part.from_bytes(data=raw_bytes, mime_type=mime))
        if continuation_prefix:
            user_parts.append(
                types.Part.from_text(
                    text="\n[Continúa coherentemente a partir de este fragmento ya entregado sin repetirlo]:\n" + continuation_prefix[-600:]
                )
            )
        contents.append(types.Content(role="user", parts=user_parts))
        return contents

    async def _stream_gemini(
        self,
        *,
        question: str,
        context: str,
        history: list[dict],
        system_prompt: str,
        model_name: str,
        images: list[tuple[bytes, str]] | None = None,
        tool_declarations: list[dict] | None = None,
        turn: str = "",
        profile=None,
        continuation_prefix: str = "",
        fast_mode: bool = False,
    ) -> AsyncIterator[StreamChunk]:
        from google.genai import types

        client = self._get_gemini_client()
        contents = self._build_gemini_contents(
            question, context, history, images=images, continuation_prefix=continuation_prefix
        )
        cfg_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": 0.62 if fast_mode else 0.6,
            "max_output_tokens": 960 if fast_mode else 6144,
        }
        # Optimización empírica verificada: thinking_budget=0 en conversación cotidiana reduce TTFT de 3.5-9 s a ~0.51 s
        # SIN reducir jamás el presupuesto de razonamiento en tareas científicas profundas.
        if fast_mode and "2.5" in model_name and not tool_declarations:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        if tool_declarations:
            decls = [
                types.FunctionDeclaration(
                    name=d["name"],
                    description=d["description"],
                    parameters_json_schema=d["parameters"],
                )
                for d in tool_declarations
            ]
            cfg_kwargs["tools"] = [types.Tool(function_declarations=decls)]

        gen_cfg = types.GenerateContentConfig(**cfg_kwargs)
        t0 = time.perf_counter()
        first_token = True
        tokens_in = 0
        tokens_out = 0
        seen_text = False
        seen_tools = False

        # Timeout acotado al primer fragmento para rotar en < 5.5 s (charla) o < 16 s (ciencia) si un modelo se congestiona
        first_chunk_timeout = 5.5 if fast_mode else min(16.0, config.AI_TIMEOUT_S)
        idle_timeout = 9.0 if fast_mode else max(18.0, config.AI_TIMEOUT_S * 0.6)
        async with asyncio.timeout(first_chunk_timeout):
            stream = await client.aio.models.generate_content_stream(
                model=model_name,
                contents=contents,
                config=gen_cfg,
            )
        iterator = stream.__aiter__()
        got_any = False
        accumulated_text = ""
        last_chunk_text = ""
        finish_reason = "UNKNOWN"
        while True:
            try:
                chunk = await asyncio.wait_for(
                    iterator.__anext__(), timeout=idle_timeout if got_any else first_chunk_timeout
                )
            except StopAsyncIteration:
                break
            got_any = True
            usage = getattr(chunk, "usage_metadata", None)
            if usage:
                tokens_in = getattr(usage, "prompt_token_count", 0) or tokens_in
                tokens_out = getattr(usage, "candidates_token_count", 0) or tokens_out
            cands = getattr(chunk, "candidates", None) or []
            if cands:
                fr = getattr(cands[0], "finish_reason", None)
                if fr:
                    finish_reason = str(getattr(fr, "name", fr))

            # Extraer function calls si el modelo decidió ejecutar herramientas
            fcs = getattr(chunk, "function_calls", None)
            if fcs:
                for fc in fcs:
                    seen_tools = True
                    yield StreamChunk(
                        kind="tool_call",
                        tool_name=fc.name,
                        tool_args=dict(fc.args or {}),
                    )

            # Extraer texto estrictamente incremental (protección contra respuestas acumulativas o duplicadas)
            txt = getattr(chunk, "text", None)
            if txt:
                delta = txt
                if accumulated_text and txt.startswith(accumulated_text):
                    delta = txt[len(accumulated_text):]
                elif len(txt) >= 24 and txt == last_chunk_text:
                    delta = ""
                if not delta:
                    continue
                accumulated_text += delta
                last_chunk_text = txt
                if first_token:
                    first_token = False
                    record(turn, "primer_token_gemini", (time.perf_counter() - t0) * 1000, "ok", model_name)
                seen_text = True
                yield StreamChunk(kind="token", text=delta)

        # Protección anti-corte abrupto (Sección 16): si Gemini terminó por MAX_TOKENS a mitad de frase,
        # ejecutar UNA continuación acotada para cerrar la idea limpiamente sin repetir lo anterior.
        tail_stripped = accumulated_text.rstrip()
        cut_mid_sentence = (
            "MAX_TOKENS" in finish_reason.upper()
            and seen_text
            and not seen_tools
            and bool(tail_stripped)
            and not tail_stripped.endswith((".", "!", "?", ":", "]", ")", ">>>"))
        )
        if cut_mid_sentence:
            try:
                cont_contents = self._build_gemini_contents(
                    question, context, history, images=images, continuation_prefix=accumulated_text[-700:]
                )
                cont_cfg_kw: dict[str, Any] = {
                    "system_instruction": system_prompt,
                    "temperature": 0.45,
                    "max_output_tokens": 512,
                }
                if "2.5" in model_name:
                    cont_cfg_kw["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                cont_stream = await client.aio.models.generate_content_stream(
                    model=model_name,
                    contents=cont_contents,
                    config=types.GenerateContentConfig(**cont_cfg_kw),
                )
                async for c_chunk in cont_stream:
                    c_txt = getattr(c_chunk, "text", None)
                    if c_txt:
                        accumulated_text += c_txt
                        yield StreamChunk(kind="token", text=c_txt)
                    c_cands = getattr(c_chunk, "candidates", None) or []
                    if c_cands and getattr(c_cands[0], "finish_reason", None):
                        fr2 = getattr(c_cands[0], "finish_reason", None)
                        finish_reason = f"MAX_TOKENS->CONTINUED:{getattr(fr2, 'name', fr2)}"
                record(turn, "modelo_gemini_continuacion", (time.perf_counter() - t0) * 1000, "ok", finish_reason)
            except Exception as cont_exc:
                record(turn, "modelo_gemini_continuacion", 0.0, "warn", str(cont_exc)[:80])

        if not seen_text and not seen_tools:
            raise Fault("Gemini devolvió una respuesta vacía.")

        cost = estimate_cost_usd(model_name, tokens_in, tokens_out)
        if profile is not None and (tokens_in or tokens_out):
            await asyncio.to_thread(profile.record_usage, "gemini", model_name, tokens_in, tokens_out, cost)
        record(turn, "modelo_gemini", (time.perf_counter() - t0) * 1000, "ok", f"{model_name} in={tokens_in} out={tokens_out} finish={finish_reason}")
        yield StreamChunk(
            kind="meta",
            meta={"provider": "gemini", "model": model_name, "tokens_in": tokens_in, "tokens_out": tokens_out, "cost_usd": cost, "finish_reason": finish_reason},
        )

    async def _stream_local(
        self,
        *,
        providers,
        question: str,
        context: str,
        history: list[dict],
        system_prompt: str,
        images: list[tuple[bytes, str]] | None = None,
        continuation_prefix: str = "",
        turn: str = "",
    ) -> AsyncIterator[StreamChunk]:
        t0 = time.perf_counter()
        first_token = True
        set_runtime_state(cognitive_provider="local", cognitive_model=config.CHAT.model)

        prompt_q = question
        if continuation_prefix:
            prompt_q = (
                f"{question}\n\n[Ya se entregó al usuario el siguiente inicio; continuá coherentemente sin repetirlo]:\n"
                f"{continuation_prefix[-500:]}"
            )

        if images:
            raw_bytes, mime = images[0]
            data_url = f"data:{mime};base64," + base64.b64encode(raw_bytes).decode("ascii")
            reply = await providers.answer(prompt_q, context, history, image=data_url, system_prompt=system_prompt)
            record(turn, "modelo_local_vision", (time.perf_counter() - t0) * 1000, "ok", config.VISION.model)
            yield StreamChunk(kind="token", text=reply)
            yield StreamChunk(kind="meta", meta={"provider": "local", "model": config.VISION.model, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0})
            return

        async for token in providers.text_stream(prompt_q, context, history, system_prompt=system_prompt):
            if first_token:
                first_token = False
                record(turn, "primer_token_local", (time.perf_counter() - t0) * 1000, "ok", config.CHAT.model)
            yield StreamChunk(kind="token", text=token)

        yield StreamChunk(kind="meta", meta={"provider": "local", "model": config.CHAT.model, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0})

    async def stream_response(
        self,
        *,
        providers,
        question: str,
        context: str,
        history: list[dict],
        system_prompt: str,
        images: list[tuple[bytes, str]] | None = None,
        tool_declarations: list[dict] | None = None,
        privacy_local_only: bool = False,
        turn: str = "",
        profile=None,
        fast_mode: bool = False,
    ) -> AsyncIterator[StreamChunk]:
        """Genera respuesta con motor cognitivo intercambiable (OpenAI Responses API / Gemini / núcleo local)."""
        delivered_buffer = ""

        # Ruta OpenAI Responses API (cuando es proveedor principal o seleccionado manualmente)
        use_openai, openai_skip = self.should_use_openai(privacy_local_only=privacy_local_only)
        if use_openai:
            if not self._discovered_openai_models:
                await self.discover_openai_models_cached(providers.http)
            oa_tier = "advanced" if (self.mode == "advanced" or (COMPLEX_QUERY_RE.search(question) and len(question) >= 24)) else "fast"
            oa_model = self.openai_advanced_model if oa_tier == "advanced" else self.openai_fast_model
            try:
                self.active_provider = "openai"
                self.active_model = oa_model
                self.status_label = "openai_active"
                set_runtime_state(cognitive_provider="openai", cognitive_model=oa_model)
                async for ev in stream_openai_responses(
                    providers.http,
                    question=question,
                    context=context,
                    history=history,
                    system_prompt=system_prompt,
                    model_name=oa_model,
                    images=images,
                    tool_declarations=tool_declarations,
                    turn=turn,
                    continuation_prefix=delivered_buffer,
                ):
                    if ev["kind"] == "token":
                        delivered_buffer += ev["text"]
                        yield StreamChunk(kind="token", text=ev["text"])
                    elif ev["kind"] == "tool_call":
                        yield StreamChunk(kind="tool_call", tool_name=ev["tool_name"], tool_args=ev["tool_args"])
                    elif ev["kind"] == "meta":
                        meta_d = ev["meta"]
                        if profile is not None and (meta_d.get("tokens_in") or meta_d.get("tokens_out")):
                            await asyncio.to_thread(
                                profile.record_usage,
                                "openai",
                                oa_model,
                                meta_d["tokens_in"],
                                meta_d["tokens_out"],
                                meta_d["cost_usd"],
                            )
                        yield StreamChunk(kind="meta", meta=meta_d)
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._openai_open_until = time.monotonic() + config.AI_COOLDOWN_S
                self._openai_last_error = str(exc)[:200]
                record(turn, "openai_fallo", 0.0, "error", f"{oa_model}: {str(exc)[:160]}")
                yield StreamChunk(kind="notice", level="warn", text="OpenAI temporalmente indisponible. Conmutando a proveedor alternativo.")
        elif openai_skip and self.mode == "openai":
            yield StreamChunk(kind="notice", level="warn", text=openai_skip)

        use_gemini, skip_reason = self.should_use_gemini(profile=profile, privacy_local_only=privacy_local_only)

        # Comprobar recuperación automática antes de caer a local si el circuito expiró
        if not use_gemini and self.mode != "local" and not privacy_local_only and config.GEMINI_API_KEY and config.AI_AUTO_RECOVERY:
            if await self.probe_gemini_recovery(providers.http):
                use_gemini = True
                yield StreamChunk(kind="notice", level="info", text="Conexión recuperada. Gemini disponible.")

        if use_gemini:
            primary = self.choose_gemini_model(question, has_images=bool(images))
            candidates = self.candidate_models(primary)
            last_notice = "Gemini no disponible. Núcleo local activo."
            last_kind = "unknown"
            last_detail = ""
            retried_same: set[str] = set()
            idx = 0
            while idx < len(candidates):
                model_name = candidates[idx]
                try:
                    async for item in self._stream_gemini(
                        question=question,
                        context=context,
                        history=history,
                        system_prompt=system_prompt,
                        model_name=model_name,
                        images=images,
                        tool_declarations=tool_declarations,
                        turn=turn,
                        profile=profile,
                        continuation_prefix=delivered_buffer,
                        fast_mode=fast_mode,
                    ):
                        if item.kind == "token":
                            delivered_buffer += item.text
                        yield item
                    was_degraded = self._mark_gemini_healthy(model_name)
                    if was_degraded:
                        yield StreamChunk(kind="notice", level="info", text="Conexión recuperada. Gemini disponible.")
                    return
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    kind, retryable, visual_msg = classify_provider_error(exc)
                    last_notice, last_kind, last_detail = visual_msg, kind, str(exc)
                    record(turn, "gemini_fallo", 0.0, "error", f"{model_name} · {kind}: {str(exc)[:160]}")
                    if kind == "auth":
                        break  # misma clave para todos los modelos: no tiene sentido rotar
                    # Si hay otro modelo candidato sano y este dio 503/timeout, rotar DE INMEDIATO
                    # (evita quemar 45+ s reintentando un modelo saturado).
                    if kind in {"server", "timeout"} and (idx + 1) < len(candidates):
                        self._note_model_failure(model_name, kind, str(exc))
                        idx += 1
                        record(turn, "gemini_rotacion", 0.0, "ok", f"{model_name} → {candidates[idx]}")
                        continue
                    if retryable and kind in {"network", "unknown"} and model_name not in retried_same:
                        retried_same.add(model_name)
                        await asyncio.sleep(0.35)
                        continue  # reintentar una sola vez ante error transitorio de red
                    self._note_model_failure(model_name, kind, str(exc))
                    idx += 1
                    if idx < len(candidates):
                        record(turn, "gemini_rotacion", 0.0, "ok", f"{model_name} → {candidates[idx]}")
            # Todos los modelos Gemini candidatos fallaron: abrir circuito breve y usar local
            self._open_gemini_circuit(last_kind, last_detail or "sin modelos Gemini disponibles")
            record(turn, "failover_local", 0.0, "ok", f"motivo={last_kind} intentados={','.join(candidates) or 'ninguno'}")

            # Failover al núcleo local si está habilitado
            if not config.AI_AUTO_FALLBACK or config.AI_FALLBACK_PROVIDER == "none":
                yield StreamChunk(kind="notice", level="warn", text=last_notice)
                raise Fault("El motor cognitivo principal no está disponible en este momento.")
            yield StreamChunk(kind="notice", level="warn", text=last_notice)
        elif skip_reason and self.mode != "local":
            yield StreamChunk(kind="notice", level="info", text=skip_reason)

        # Ejecutar núcleo local (o continuación desde fragmento parcial de Gemini)
        try:
            async for item in self._stream_local(
                providers=providers,
                question=question,
                context=context,
                history=history,
                system_prompt=system_prompt,
                images=images,
                continuation_prefix=delivered_buffer,
                turn=turn,
            ):
                yield item
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            record(turn, "local_fallo", 0.0, "error", str(exc)[:180])
            self.status_label = "unavailable"
            yield StreamChunk(kind="notice", level="warn", text="Núcleo local no responde en el puerto configurado.")
            if delivered_buffer:
                # Conservar el contenido ya entregado sin colapsar la sesión
                yield StreamChunk(kind="meta", meta={"provider": "partial", "model": "interrupted"})
                return
            raise Fault("No se pudo conectar ni con Gemini ni con el núcleo local. Revisá conectividad o iniciá llama-server.") from exc

    async def gemini_grounded_search(
        self,
        query: str,
        *,
        urls: list[str] | None = None,
        turn: str = "web-search",
        profile=None,
    ) -> dict[str, Any]:
        """Búsqueda web con Grounding oficial de Gemini (`google_search` + opcional `url_context`).

        Se ejecuta aislada de custom function_declarations para evitar incompatibilidades del SDK/API.
        Devuelve únicamente fuentes verificables extraídas de `grounding_metadata`.
        """
        if not config.GEMINI_API_KEY:
            return {"ok": False, "reason": "GEMINI_API_KEY no configurada", "sources": [], "text": ""}
        from google.genai import types

        client = self._get_gemini_client()
        tools_list: list[Any] = [types.Tool(google_search=types.GoogleSearch())]
        if urls and hasattr(types, "UrlContext"):
            try:
                tools_list.append(types.Tool(url_context=types.UrlContext()))
            except Exception:
                pass

        prompt = query.strip()
        if urls:
            prompt += "\n\nURLs de referencia pública a consultar:\n" + "\n".join(urls[:4])

        model_name = self.fast_model or "gemini-2.5-flash"
        t0 = time.perf_counter()
        try:
            async with asyncio.timeout(24.0):
                resp = await client.aio.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=(
                            "Responde de forma precisa, concisa y verificable en español con base únicamente en los "
                            "resultados reales de búsqueda. Nunca inventes precios, enlaces ni datos."
                        ),
                        tools=tools_list,
                        temperature=0.3,
                        max_output_tokens=1600,
                    ),
                )
        except Exception as exc:
            record(turn, "web_search", (time.perf_counter() - t0) * 1000, "error", str(exc)[:140])
            return {"ok": False, "reason": str(exc)[:180], "sources": [], "text": ""}

        text = (getattr(resp, "text", None) or "").strip()
        sources: list[dict[str, str]] = []
        seen_urls: set[str] = set()
        candidates = getattr(resp, "candidates", None) or []
        for cand in candidates:
            gm = getattr(cand, "grounding_metadata", None)
            if not gm:
                continue
            for ch in getattr(gm, "grounding_chunks", None) or []:
                web = getattr(ch, "web", None)
                if web:
                    u = (getattr(web, "uri", None) or "").strip()
                    t = (getattr(web, "title", None) or u).strip()
                    if u and u not in seen_urls:
                        seen_urls.add(u)
                        sources.append({"title": t, "url": u})

        usage = getattr(resp, "usage_metadata", None)
        if usage and profile is not None:
            ti = getattr(usage, "prompt_token_count", 0) or 0
            to = getattr(usage, "candidates_token_count", 0) or 0
            await asyncio.to_thread(profile.record_usage, "gemini", model_name, ti, to, estimate_cost_usd(model_name, ti, to))

        elapsed_ms = (time.perf_counter() - t0) * 1000
        record(turn, "web_search", elapsed_ms, "ok", f"gemini_grounding sources={len(sources)}")
        return {
            "ok": bool(text or sources),
            "provider": f"gemini_google_search ({model_name})",
            "text": text,
            "sources": sources[:10],
            "latency_ms": round(elapsed_ms, 1),
        }

    def status_snapshot(self, *, profile=None) -> dict:
        self._sync_status()
        usage = profile.usage_summary() if profile is not None else {}
        return {
            "mode": self.mode,
            "active_provider": self.active_provider,
            "active_model": self.active_model,
            "status": self.status_label,
            "gemini": {
                "configured": bool(config.GEMINI_API_KEY),
                "fast_model": self.fast_model,
                "advanced_model": self.advanced_model,
                "available": bool(config.GEMINI_API_KEY) and not self._is_gemini_circuit_open(),
                "circuit_open": self._is_gemini_circuit_open(),
                "fail_count": self._gemini_fail_count,
                "last_error": self._gemini_last_error,
                "last_error_kind": self._gemini_last_error_kind,
                "last_ok_at": self._gemini_last_ok_at,
                "discovered_models": list(self._discovered_models),
                "candidate_chain": self.candidate_models(self.fast_model),
                "models_cooling_down": {
                    m: round(t - time.monotonic(), 1)
                    for m, t in self._model_cooldown_until.items()
                    if t > time.monotonic()
                },
                "models_unavailable": sorted(self._model_unavailable),
                "failover_log": list(self.failover_log[-10:]),
            },
            "openai": {
                "configured": bool(config.OPENAI_API_KEY),
                "fast_model": self.openai_fast_model,
                "advanced_model": self.openai_advanced_model,
                "available": bool(config.OPENAI_API_KEY) and time.monotonic() >= self._openai_open_until,
                "last_error": self._openai_last_error,
                "discovered_models": list(self._discovered_openai_models[:20]),
            },
            "local": {
                "kind": config.CHAT.kind,
                "model": config.CHAT.model,
                "port": config.LOCAL_PORT,
            },
            "failover": {
                "primary": config.AI_PRIMARY_PROVIDER,
                "fallback": config.AI_FALLBACK_PROVIDER,
                "auto_fallback": config.AI_AUTO_FALLBACK,
                "auto_recovery": config.AI_AUTO_RECOVERY,
                "retry_limit": config.AI_RETRY_LIMIT,
                "streaming": config.AI_STREAMING_ENABLED,
                "error_notifications": config.AI_ERROR_NOTIFICATIONS,
            },
            "budget": {
                "daily_token_limit": config.AI_DAILY_TOKEN_LIMIT,
                "monthly_token_limit": config.AI_MONTHLY_TOKEN_LIMIT,
                "daily_cost_usd_limit": config.AI_DAILY_COST_USD_LIMIT,
                "monthly_cost_usd_limit": config.AI_MONTHLY_COST_USD_LIMIT,
                "usage": usage,
            },
            "privacy_send_profile": self.privacy_send_profile,
        }


cognitive_router = HybridCognitiveRouter()
