"""SERAPH V4 — Adaptador oficial de OpenAI (Responses API + Audio TTS + Descubrimiento de modelos).

Cumple Sección 4.1 y Sección 12:
- Utiliza exclusivamente la API oficial de OpenAI (`/v1/responses`, `/v1/models`, `/v1/audio/speech`).
- No depende de suscripciones de ChatGPT; usa únicamente `OPENAI_API_KEY` en variables de entorno.
- Descubre dinámicamente los modelos realmente habilitados en la cuenta (`/v1/models`) sin
  hardcodear identificadores inexistentes.
- Soporta streaming incremental, contexto, historial, imágenes multimodales, function calling,
  cancelación limpia y contabilidad de tokens/coste.
"""
from __future__ import annotations

import base64
import json
import time
from typing import Any, AsyncIterator

import httpx

from .. import config
from ..config import Fault
from ..telemetry import record

OPENAI_API_BASE = "https://api.openai.com/v1"

# Precios orientativos por 1M tokens (entrada, salida) — referencia para presupuesto
OPENAI_PRICING_PER_M: dict[str, tuple[float, float]] = {
    "gpt-5": (1.25, 10.0),
    "gpt-5-mini": (0.25, 2.0),
    "gpt-4.1": (2.0, 8.0),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.0),
    "gpt-4o-mini": (0.15, 0.60),
    "o4-mini": (1.10, 4.40),
}


def estimate_openai_cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    m = (model or "").lower()
    for prefix, (p_in, p_out) in OPENAI_PRICING_PER_M.items():
        if m.startswith(prefix):
            return round((tokens_in * p_in + tokens_out * p_out) / 1_000_000.0, 6)
    return 0.0


async def discover_openai_models(http: httpx.AsyncClient, *, api_key: str | None = None) -> list[str]:
    """Consulta `/v1/models` para listar los modelos realmente habilitados para esta cuenta."""
    key = (api_key or config.OPENAI_API_KEY or "").strip()
    if not key:
        return []
    try:
        r = await http.get(
            f"{OPENAI_API_BASE}/models",
            headers={"Authorization": f"Bearer {key}"},
            timeout=12.0,
        )
        if r.status_code != 200:
            return []
        ids = sorted(
            str(item.get("id", ""))
            for item in r.json().get("data", [])
            if isinstance(item, dict) and item.get("id")
        )
        return ids
    except Exception:
        return []


def select_best_openai_model(discovered: list[str], *, tier: str = "fast", configured: str = "") -> str:
    """Selecciona un modelo real de OpenAI según la lista descubierta (jamás inventa un ID inexistente)."""
    if configured and (not discovered or configured in discovered):
        return configured
    if not discovered:
        return configured or ("gpt-4.1-mini" if tier == "fast" else "gpt-4.1")

    disc_set = set(discovered)
    preferred = (
        ("gpt-6.2-mini", "gpt-5-mini", "gpt-4.1-mini", "gpt-4o-mini", "gpt-4.1", "gpt-4o")
        if tier == "fast"
        else ("gpt-6.2", "gpt-5", "gpt-4.1", "o4-mini", "gpt-4o", "gpt-4.1-mini")
    )
    for cand in preferred:
        if cand in disc_set:
            return cand
    # Cualquier modelo GPT/o-series conversacional descubierto
    for m in discovered:
        low = m.lower()
        if any(low.startswith(p) for p in ("gpt-6", "gpt-5", "gpt-4.1", "gpt-4o", "o4", "o3")) and "audio" not in low and "realtime" not in low and "tts" not in low:
            return m
    return configured or discovered[0]


def _build_responses_input(
    question: str,
    context: str,
    history: list[dict],
    *,
    images: list[tuple[bytes, str]] | None = None,
    continuation_prefix: str = "",
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if context:
        items.append({
            "role": "user",
            "content": [{"type": "input_text", "text": f"[Contexto selectivo de memoria]\n{context}"}],
        })
        items.append({
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Contexto registrado."}],
        })
    for msg in history:
        role = "assistant" if msg.get("role") == "assistant" else "user"
        txt = (msg.get("content") or "").strip()
        if not txt:
            continue
        ctype = "output_text" if role == "assistant" else "input_text"
        items.append({"role": role, "content": [{"type": ctype, "text": txt}]})

    user_content: list[dict[str, Any]] = [{"type": "input_text", "text": question}]
    if images:
        for raw_bytes, mime in images:
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            user_content.append({
                "type": "input_image",
                "image_url": f"data:{mime};base64,{b64}",
            })
    if continuation_prefix:
        user_content.append({
            "type": "input_text",
            "text": "\n[Continúa coherentemente a partir de este fragmento ya entregado sin repetirlo]:\n" + continuation_prefix[-600:],
        })
    items.append({"role": "user", "content": user_content})
    return items


def _convert_tools_for_responses(tool_declarations: list[dict] | None) -> list[dict[str, Any]]:
    if not tool_declarations:
        return []
    tools: list[dict[str, Any]] = []
    for d in tool_declarations:
        tools.append({
            "type": "function",
            "name": d["name"],
            "description": d.get("description", ""),
            "parameters": d.get("parameters", {"type": "object", "properties": {}}),
        })
    return tools


async def stream_openai_responses(
    http: httpx.AsyncClient,
    *,
    question: str,
    context: str,
    history: list[dict],
    system_prompt: str,
    model_name: str,
    api_key: str | None = None,
    images: list[tuple[bytes, str]] | None = None,
    tool_declarations: list[dict] | None = None,
    turn: str = "",
    continuation_prefix: str = "",
) -> AsyncIterator[dict[str, Any]]:
    """Streaming nativo sobre OpenAI Responses API (`/v1/responses`) con SSE y function calling."""
    key = (api_key or config.OPENAI_API_KEY or "").strip()
    if not key:
        raise Fault("OPENAI_API_KEY no está configurada en .env.")

    payload: dict[str, Any] = {
        "model": model_name,
        "instructions": system_prompt,
        "input": _build_responses_input(
            question, context, history, images=images, continuation_prefix=continuation_prefix
        ),
        "stream": True,
        "store": False,
        "max_output_tokens": 4096,
    }
    tools = _convert_tools_for_responses(tool_declarations)
    if tools:
        payload["tools"] = tools

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    t0 = time.perf_counter()
    first_token = True
    seen_text = False
    seen_tools = False
    tokens_in = 0
    tokens_out = 0
    pending_calls: dict[str, dict[str, str]] = {}

    async with http.stream(
        "POST",
        f"{OPENAI_API_BASE}/responses",
        headers=headers,
        json=payload,
        timeout=config.AI_TIMEOUT_S,
    ) as resp:
        if resp.status_code != 200:
            body_txt = (await resp.aread()).decode("utf-8", errors="ignore")[:240]
            fault = Fault(f"OpenAI Responses API HTTP {resp.status_code}: {body_txt}")
            fault.provider_status = resp.status_code
            raise fault

        async for raw_line in resp.aiter_lines():
            if not raw_line or not raw_line.startswith("data:"):
                continue
            data_str = raw_line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                ev = json.loads(data_str)
            except ValueError:
                continue
            ev_type = str(ev.get("type") or "")

            if ev_type == "response.output_text.delta":
                delta = str(ev.get("delta") or "")
                if delta:
                    if first_token:
                        first_token = False
                        record(turn, "primer_token_openai", (time.perf_counter() - t0) * 1000, "ok", model_name)
                    seen_text = True
                    yield {"kind": "token", "text": delta}

            elif ev_type == "response.output_item.added":
                item = ev.get("item") or {}
                if item.get("type") == "function_call":
                    item_id = str(item.get("id") or item.get("call_id") or "")
                    pending_calls[item_id] = {
                        "name": str(item.get("name") or ""),
                        "arguments": str(item.get("arguments") or ""),
                    }

            elif ev_type == "response.function_call_arguments.delta":
                item_id = str(ev.get("item_id") or "")
                if item_id in pending_calls:
                    pending_calls[item_id]["arguments"] += str(ev.get("delta") or "")

            elif ev_type == "response.function_call_arguments.done":
                item_id = str(ev.get("item_id") or "")
                info = pending_calls.pop(item_id, None)
                name = (info or {}).get("name") or str(ev.get("name") or "")
                raw_args = str(ev.get("arguments") or (info or {}).get("arguments") or "{}")
                if name:
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    except ValueError:
                        parsed_args = {}
                    seen_tools = True
                    yield {"kind": "tool_call", "tool_name": name, "tool_args": parsed_args}

            elif ev_type == "response.completed":
                usage = (ev.get("response") or {}).get("usage") or {}
                tokens_in = int(usage.get("input_tokens") or tokens_in)
                tokens_out = int(usage.get("output_tokens") or tokens_out)

            elif ev_type == "error":
                msg = str((ev.get("error") or {}).get("message") or ev.get("message") or "Error en stream OpenAI")
                raise Fault(f"OpenAI Responses API error: {msg}")

    if not seen_text and not seen_tools:
        raise Fault("OpenAI Responses API devolvió una respuesta vacía.")

    cost = estimate_openai_cost_usd(model_name, tokens_in, tokens_out)
    record(turn, "modelo_openai", (time.perf_counter() - t0) * 1000, "ok", f"{model_name} in={tokens_in} out={tokens_out}")
    yield {
        "kind": "meta",
        "meta": {
            "provider": "openai",
            "model": model_name,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": cost,
        },
    }


async def synthesize_openai_tts(
    http: httpx.AsyncClient,
    text: str,
    *,
    voice: str | None = None,
    model: str | None = None,
    lang: str = "es",
    api_key: str | None = None,
) -> bytes:
    """Sintetiza WAV PCM16 limpio con OpenAI Audio Speech API (`/v1/audio/speech`)."""
    key = (api_key or config.OPENAI_API_KEY or "").strip()
    if not key:
        raise Fault("OPENAI_API_KEY no está configurada para OpenAI TTS.")
    chosen_model = (model or config.OPENAI_TTS_MODEL or "gpt-4o-mini-tts").strip()
    chosen_voice = (voice or config.OPENAI_TTS_VOICE or "onyx").strip()
    payload: dict[str, Any] = {
        "model": chosen_model,
        "voice": chosen_voice,
        "input": text,
        "response_format": "wav",
    }
    if "gpt-4o-mini-tts" in chosen_model:
        payload["instructions"] = (
            "Habla en español latinoamericano claro, articulado, natural y pedagógico, con tono masculino sereno y excelente inteligibilidad científica."
            if lang == "es"
            else "Speak clearly, naturally, and intelligibly with a calm, articulate voice."
        )
    try:
        resp = await http.post(
            f"{OPENAI_API_BASE}/audio/speech",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=payload,
            timeout=config.TTS_TIMEOUT,
        )
    except httpx.TimeoutException as exc:
        fault = Fault("OpenAI TTS agotó el tiempo de espera.")
        fault.provider_status = 504
        raise fault from exc
    except httpx.RequestError as exc:
        fault = Fault("Sin conectividad con OpenAI TTS.")
        fault.provider_status = 503
        raise fault from exc

    if resp.status_code != 200:
        fault = Fault(f"OpenAI TTS devolvió HTTP {resp.status_code}.")
        fault.provider_status = resp.status_code
        raise fault
    if len(resp.content) < 64:
        raise Fault("OpenAI TTS devolvió audio vacío.")
    return resp.content
