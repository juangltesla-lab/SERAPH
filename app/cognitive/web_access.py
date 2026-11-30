"""Módulo seguro de búsqueda en internet y navegación web controlada para SERAPH DROID (Secciones 27-29).

Garantías de seguridad y rigor:
- Protección SSRF estricta: bloquea localhost, redes privadas RFC1918/link-local/IPv6 locales,
  esquemas no HTTP(S) y acceso a servicios internos o archivos locales.
- Límite de descarga (1.5 MB) y tiempos máximos estrictos para Raspberry Pi 5.
- Búsqueda primaria mediante Gemini Grounding oficial (`google_search` + `url_context`),
  con adaptador alternativo público (DuckDuckGo HTML / Wikipedia) cuando Gemini no esté disponible.
- Inspección de cabeceras `X-Frame-Options` y `Content-Security-Policy` para decidir honestamente
  si una página pública admite visor integrado seguro o debe abrirse en navegador externo controlado.
- Todo contenido externo se etiqueta como `untrusted_external_content: true` y jamás puede alterar
  la personalidad, permisos o configuración interna de SERAPH.
"""
from __future__ import annotations

import html
import ipaddress
import re
import socket
import time
import urllib.parse
from datetime import datetime, timezone
from typing import Any

import httpx

from ..telemetry import record
from .llm_adapter import cognitive_router

MAX_PAGE_BYTES = 1_500_000
BLOCKED_HOSTS = {"localhost", "localhost.localdomain", "metadata.google.internal", "169.254.169.254"}


def validate_public_url(url: str) -> tuple[bool, str, str]:
    """Valida que la URL sea estrictamente HTTP/HTTPS pública (protección anti-SSRF)."""
    raw = (url or "").strip()
    if not raw:
        return False, "", "URL vacía."
    # Si trae esquema explícito distinto de http/https (ej. file://, ftp://, gopher://, javascript:), rechazar de inmediato
    m_scheme = re.match(r"^([a-zA-Z][a-zA-Z0-9+.-]*):", raw)
    if m_scheme:
        if m_scheme.group(1).lower() not in {"http", "https"}:
            return False, "", f"Esquema no permitido: {m_scheme.group(1)}."
    else:
        raw = "https://" + raw
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in {"http", "https"}:
        return False, "", f"Esquema no permitido: {parsed.scheme}."
    host = (parsed.hostname or "").strip().lower()
    if not host or host in BLOCKED_HOSTS or host.endswith(".local") or host.endswith(".internal"):
        return False, "", f"Acceso bloqueado a host local o interno: {host}."
    # Bloquear direcciones IP privadas/loopback/link-local
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False, "", f"Dirección IP privada o reservada bloqueada: {host}."
    except ValueError:
        # Resolver DNS para impedir bypass SSRF por dominio apuntando a 127.0.0.1 o 10.x
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
            for info in infos[:4]:
                addr = info[4][0]
                ip = ipaddress.ip_address(addr)
                if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                    return False, "", f"El host {host} resuelve a una dirección interna protegida ({addr})."
        except OSError:
            pass
    return True, raw, ""


def _strip_html_to_text(raw_html: str) -> tuple[str, str]:
    """Extrae título y texto limpio de una página HTML pública sin ejecutar scripts."""
    title_m = re.search(r"<title[^>]*>([\s\S]*?)</title>", raw_html, re.I)
    title = html.unescape(re.sub(r"\s+", " ", title_m.group(1))).strip() if title_m else ""
    cleaned = re.sub(r"<(?:script|style|noscript|svg)[^>]*>[\s\S]*?</(?:script|style|noscript|svg)>", " ", raw_html, flags=re.I)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return title[:180], cleaned[:3500]


def _check_iframe_compatibility(headers: httpx.Headers) -> tuple[bool, str]:
    xfo = (headers.get("x-frame-options") or "").strip().lower()
    if xfo in {"deny", "sameorigin"} or xfo.startswith("allow-from"):
        return False, f"X-Frame-Options: {xfo.upper()}"
    csp = (headers.get("content-security-policy") or "").lower()
    if "frame-ancestors" in csp:
        m = re.search(r"frame-ancestors\s+([^;]+)", csp)
        if m:
            rule = m.group(1).strip()
            if "'none'" in rule or "'self'" in rule or ("*" not in rule and "http://127.0.0.1" not in rule):
                return False, f"CSP frame-ancestors ({rule[:60]})"
    return True, "Compatible con visor interno con sandbox."


async def _fallback_duckduckgo_search(http: httpx.AsyncClient, query: str, *, max_results: int = 6) -> list[dict[str, str]]:
    """Adaptador alternativo ligero de búsqueda pública (DuckDuckGo HTML) cuando Gemini Grounding no está disponible."""
    results: list[dict[str, str]] = []
    try:
        resp = await http.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={"User-Agent": "SERAPH-Scientific-Agent/1.0"},
            timeout=12.0,
            follow_redirects=True,
        )
        if resp.status_code != 200:
            return []
        for m in re.finditer(
            r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>([\s\S]*?)</a>',
            resp.text,
            re.I,
        ):
            raw_href = html.unescape(m.group(1))
            title = html.unescape(re.sub(r"<[^>]+>", "", m.group(2))).strip()
            # Extraer URL real del parámetro uddg si existe
            qs = urllib.parse.parse_qs(urllib.parse.urlsplit(raw_href).query)
            final_url = qs.get("uddg", [raw_href])[0]
            ok, safe_url, _ = validate_public_url(final_url)
            if ok and title:
                results.append({"title": title[:160], "url": safe_url})
            if len(results) >= max_results:
                break
    except Exception:
        pass
    return results


async def web_search_external(
    http: httpx.AsyncClient,
    query: str,
    *,
    urls: list[str] | None = None,
    profile=None,
    turn: str = "web-search",
) -> dict[str, Any]:
    """Busca información pública verificable en internet con fuentes citables."""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "error": "Indica una consulta de búsqueda."}

    safe_urls: list[str] = []
    for u in (urls or [])[:4]:
        ok, norm_u, _ = validate_public_url(u)
        if ok:
            safe_urls.append(norm_u)

    t0 = time.perf_counter()
    queried_at = datetime.now(timezone.utc).isoformat()

    # 1. Intentar Gemini Grounding oficial (google_search + url_context)
    gem = await cognitive_router.gemini_grounded_search(q, urls=safe_urls or None, turn=turn, profile=profile)
    if gem.get("ok") and (gem.get("sources") or gem.get("text")):
        sources = gem.get("sources") or []
        if not sources:
            # Complementar con enlaces verificables si Gemini respondió texto sin chunks web
            sources = await _fallback_duckduckgo_search(http, q, max_results=5)
        return {
            "ok": True,
            "query": q,
            "provider": gem.get("provider", "gemini_google_search"),
            "summary": gem.get("text", ""),
            "sources": sources,
            "queried_at": queried_at,
            "untrusted_external_content": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    # 2. Adaptador alternativo público (DuckDuckGo HTML)
    ddg_sources = await _fallback_duckduckgo_search(http, q, max_results=6)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    if ddg_sources:
        record(turn, "web_search", elapsed_ms, "ok", f"ddg_fallback n={len(ddg_sources)}")
        titles = "; ".join(f"{s['title']}" for s in ddg_sources[:4])
        return {
            "ok": True,
            "query": q,
            "provider": "duckduckgo_html_fallback",
            "summary": f"Encontré {len(ddg_sources)} fuentes públicas verificables para «{q}»: {titles}.",
            "sources": ddg_sources,
            "queried_at": queried_at,
            "untrusted_external_content": True,
            "latency_ms": elapsed_ms,
        }

    record(turn, "web_search", elapsed_ms, "error", "no_results")
    return {
        "ok": False,
        "query": q,
        "error": f"No fue posible recuperar resultados verificables para «{q}» ({gem.get('reason', 'sin conectividad')}).",
        "sources": [],
        "queried_at": queried_at,
    }


async def inspect_public_url(http: httpx.AsyncClient, url: str) -> dict[str, Any]:
    """Consulta de forma segura una página web pública y verifica compatibilidad con iframe vs navegador externo."""
    ok, safe_url, reason = validate_public_url(url)
    if not ok:
        return {"ok": False, "url": url, "error": reason, "blocked_security": True}

    t0 = time.perf_counter()
    try:
        chunks = bytearray()
        async with http.stream(
            "GET",
            safe_url,
            headers={"User-Agent": "SERAPH-Scientific-Agent/1.0", "Accept": "text/html,application/json,text/plain"},
            timeout=12.0,
            follow_redirects=True,
        ) as resp:
            # Validar también la URL final tras redirecciones (protección SSRF post-redirect)
            final_url = str(resp.url)
            ok_final, _, err_final = validate_public_url(final_url)
            if not ok_final:
                return {"ok": False, "url": final_url, "error": err_final, "blocked_security": True}

            iframe_ok, iframe_reason = _check_iframe_compatibility(resp.headers)
            ctype = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
            async for ch in resp.aiter_bytes(32768):
                chunks.extend(ch)
                if len(chunks) >= MAX_PAGE_BYTES:
                    break
            status_code = resp.status_code

        raw_text = chunks.decode("utf-8", errors="ignore")
        title, excerpt = _strip_html_to_text(raw_text) if "html" in ctype else (final_url, raw_text[:2000])
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        record("web", "web_fetch", elapsed_ms, "ok", f"status={status_code} iframe={iframe_ok}")
        return {
            "ok": 200 <= status_code < 400,
            "url": final_url,
            "http_status": status_code,
            "content_type": ctype,
            "title": title or final_url,
            "excerpt": excerpt[:1200],
            "iframe_allowed": iframe_ok,
            "iframe_reason": iframe_reason,
            "open_mode": "internal_iframe" if iframe_ok else "external_browser",
            "untrusted_external_content": True,
            "queried_at": datetime.now(timezone.utc).isoformat(),
            "latency_ms": elapsed_ms,
        }
    except Exception as exc:
        record("web", "web_fetch", (time.perf_counter() - t0) * 1000, "error", str(exc)[:140])
        return {
            "ok": False,
            "url": safe_url,
            "iframe_allowed": False,
            "open_mode": "external_browser",
            "error": f"No se pudo leer la página pública: {str(exc)[:140]}",
        }
