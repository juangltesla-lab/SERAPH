"""Capa 5: Motor universal de representación matemática (KaTeX + Speech Rule Engine).

Arquitectura (FASE 3 · Secciones 4 y 5):
- Canal visual: MathML exacto generado por KaTeX (se conserva intacto para pantalla).
- Canal semántico hablado: `LaTeX -> MathML (KaTeX) -> Árbol Semántico SRE (speech-rule-engine)`
  en español, seguido de un post-procesador semántico universal que:
  1. Limpia artefactos mecánicos de MathSpeak/ClearSpeak (`empezar fracción`, `línea base`,
     `normal mayúscula`, `modificando superior ... con circunflejo`).
  2. Preserva la semántica matemática real en los 13 dominios universales (aritmética, álgebra,
     cálculo, álgebra lineal, cálculo vectorial, cálculo tensorial, cuántica bra-ket, teoría de campos,
     probabilidad/estadística, ingeniería, química, astronomía y Unicode).
  3. Soporta **Modo Natural** (resumen semántico claro para ecuaciones complejas) y
     **Modo Matemático Exacto** (lectura completa de cada término, índice, signo y fracción).
- Worker Node.js persistente (`node app/math.cjs --worker`) + caché LRU en memoria para
  baja latencia tanto en PC como en Raspberry Pi 5 (< 15 ms por fórmula tras el arranque).
"""
from __future__ import annotations

import asyncio
import atexit
import json
import re
import subprocess
import sys
import threading
from collections import OrderedDict
from typing import Any

from ..config import ROOT, Fault
from .verbal import has_forbidden_speech_artifacts, latex_to_natural_spanish_checked, validate_speech_text

# Los bloques de código y el código en línea se mantienen literales.
TOKENS = re.compile(
    r"(\x60{3}[\s\S]*?\x60{3}|\x60[^\x60\n]*\x60|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|"
    r"(?<!\\)\$\$[\s\S]*?(?<!\\)\$\$|(?<![\\$])\$(?![\s$])[^$\n]*?(?<![\s\\])\$(?!\d))"
)
RAW_TEX = re.compile(r"\\(?:[A-Za-z]+|[()[\]])|[_^]\{|\$\$|(?<!\\)\$(?=[A-Za-z\\({])")
DERIVATIVE_LINE = re.compile(r"d/d([xyzt])\(([0-9xyzt +*/^²³-]+)\)\s*=\s*([0-9xyzt +*/^²³-]+)")

# Reparador de pseudo-LaTeX sin delimitar (ej. T^(phi)_mu_nu, g_mu_nu, partial_mu, phi^2) fuera de código
_PSEUDO_LATEX_PATTERNS = (
    (re.compile(r"(?<![\\A-Za-z0-9_])T\^\((?:\\?phi|φ)\)_\\?mu_?\\?nu\b"), lambda _m: r"\(T_{\mu\nu}^{(\phi)}\)"),
    (re.compile(r"(?<![\\A-Za-z0-9_])T_\\?mu_?\\?nu\^\((?:\\?phi|φ)\)"), lambda _m: r"\(T_{\mu\nu}^{(\phi)}\)"),
    (re.compile(r"(?<![\\A-Za-z0-9_])([GgRT])_\\?mu_?\\?nu\b"), lambda m: rf"\({m.group(1)}_{{\mu\nu}}\)"),
    (re.compile(r"(?<![\\A-Za-z0-9_])([GgRT])\^\\?mu_?\\?nu\b"), lambda m: rf"\({m.group(1)}^{{\mu\nu}}\)"),
    (re.compile(r"(?<![\\A-Za-z0-9_])partial_([a-z]|mu|nu|alpha|beta|gamma|lambda|sigma)\b"), lambda m: rf"\(\partial_{{{'\\' + m.group(1) if len(m.group(1)) > 1 else m.group(1)}}}\)" ),
    (re.compile(r"(?<![\\A-Za-z0-9_])nabla_([a-z]|mu|nu|alpha|beta|gamma|lambda|sigma)\b"), lambda m: rf"\(\nabla_{{{'\\' + m.group(1) if len(m.group(1)) > 1 else m.group(1)}}}\)" ),
    (re.compile(r"(?<![\\A-Za-z0-9_])(phi|psi|theta|lambda|omega|sigma|rho|alpha|beta|gamma)\^([0-9n+-]+)\b"), lambda m: rf"\(\\{m.group(1)}^{{{m.group(2)}}}\)"),
)


def _win_no_window_kwargs() -> dict[str, Any]:
    """Oculta por completo ventanas auxiliares de consola en Windows sin suprimir stderr/diagnóstico."""
    if sys.platform != "win32":
        return {}
    kwargs: dict[str, Any] = {
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
    }
    si_cls = getattr(subprocess, "STARTUPINFO", None)
    if si_cls is not None:
        si = si_cls()
        si.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 0x00000001)
        si.wShowWindow = getattr(subprocess, "SW_HIDE", 0)
        kwargs["startupinfo"] = si
    return kwargs


class _PersistentMathWorker:
    """Worker persistente de Node (KaTeX + SRE) con caché LRU y reinicio automático ante fallo."""

    def __init__(self, max_cache: int = 512):
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._req_id = 0
        self._cache: OrderedDict[tuple[str, bool, str], dict] = OrderedDict()
        self._max_cache = max_cache
        self._last_stderr: str = ""
        atexit.register(self.close)

    def _ensure_proc(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._proc = subprocess.Popen(
            ["node", str(ROOT / "app/math.cjs"), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            **_win_no_window_kwargs(),
        )
        return self._proc

    def prewarm(self) -> bool:
        """Arranca el worker silencioso en segundo plano antes del primer turno."""
        with self._lock:
            try:
                proc = self._ensure_proc()
                return proc.poll() is None
            except Exception as exc:
                self._last_stderr = f"{type(exc).__name__}: {exc}"
                return False

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def render_batch(self, formulas: list[dict], *, locale: str = "es") -> list[dict]:
        if not formulas:
            return []
        loc = (locale or "es").lower()[:2]
        out: list[dict | None] = [None] * len(formulas)
        missing_idx: list[int] = []
        missing_payload: list[dict] = []

        with self._lock:
            for idx, f in enumerate(formulas):
                key = (str(f.get("latex", "")), bool(f.get("block", False)), loc)
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    out[idx] = dict(cached)
                else:
                    missing_idx.append(idx)
                    missing_payload.append({"latex": key[0], "block": key[1], "locale": loc})

            if not missing_payload:
                return [item for item in out if item is not None]

            results = self._call_worker_locked(missing_payload)
            for idx, payload, res in zip(missing_idx, missing_payload, results, strict=True):
                key = (payload["latex"], payload["block"], payload["locale"])
                self._cache[key] = dict(res)
                if len(self._cache) > self._max_cache:
                    self._cache.popitem(last=False)
                out[idx] = res
            return [item for item in out if item is not None]

    def _call_worker_locked(self, payload: list[dict]) -> list[dict]:
        for attempt in range(2):
            try:
                proc = self._ensure_proc()
                assert proc.stdin is not None and proc.stdout is not None
                self._req_id += 1
                req = json.dumps({"id": self._req_id, "formulas": payload}, ensure_ascii=False)
                proc.stdin.write(req + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise OSError("math_worker_eof")
                parsed = json.loads(line)
                results = parsed.get("results")
                if not isinstance(results, list) or len(results) != len(payload):
                    raise ValueError("math_worker_length_mismatch")
                return results
            except Exception:
                self.close()
                if attempt == 1:
                    # Respaldo de un solo disparo en modo batch si el worker persistente falló
                    return _render_batch_oneshot(payload)
        return _render_batch_oneshot(payload)


def _render_batch_oneshot(payload: list[dict]) -> list[dict]:
    try:
        run = subprocess.run(
            ["node", str(ROOT / "app/math.cjs")],
            input=json.dumps(payload, ensure_ascii=False),
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=20,
            check=True,
            **_win_no_window_kwargs(),
        )
        return json.loads(run.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise Fault("No se pudo iniciar el renderizador matemático KaTeX/SRE. Revisá Node y las dependencias npm.") from exc


_MATH_WORKER = _PersistentMathWorker()


def prewarm_math_worker() -> bool:
    """Precalienta el worker persistente de KaTeX/SRE sin consola visible."""
    return _MATH_WORKER.prewarm()


def render_mathml_batch(formulas: list[dict], *, locale: str = "es") -> list[dict]:
    """Ejecuta KaTeX + SRE sobre un lote de fórmulas con caché LRU y worker persistente."""
    return _MATH_WORKER.render_batch(formulas, locale=locale)


def _clean_sre_spanish(sre_text: str, raw_latex: str = "") -> str:
    """Post-procesador semántico universal para la salida española de Speech Rule Engine (SRE).

    Convierte construcciones literales de ClearSpeak/MathSpeak en español científico fluido
    y natural sin destruir la estructura semántica ni perder signos, fracciones o índices.
    """
    s = (sre_text or "").strip()
    if not s:
        return ""
    lat = (raw_latex or "").strip()

    # 1. Contexto específico de notaciones mal leídas literalmente por SRE ClearSpeak ES:
    #    - Operador d'Alembertiano (\Box / \dalembert): SRE dice "cuadrado phi"
    if re.search(r"\\(?:Box|square|dalembert|dAlembert)\b", lat):
        s = re.sub(r"(?<!\bal\s)\bcuadrado\b", "operador de Alembert de", s, count=2)
    #    - Equilibrio químico reversible (\rightleftharpoons): SRE dice "arpón derecho arriba de arpón izquierdo"
    s = re.sub(r"\barp[oó]n\s+derecho\s+arriba\s+de\s+arp[oó]n\s+izquierdo\b", "en equilibrio reversible con", s, flags=re.I)
    s = re.sub(r"\bflecha\s+(?:hacia\s+la\s+)?derecha\b", "produce" if re.search(r"\\mathrm\{[A-Z][a-z]?\d", lat) else "tiende a", s, flags=re.I)
    #    - Notación bra-ket de Dirac: SRE dice "corchete agudo izquierdo psi empezar valor absoluto ... finalizar valor absoluto phi corchete agudo derecho"
    if re.search(r"\\(?:langle|ket|bra|braket)\b", lat):
        s = re.sub(
            r"\bcorchete\s+agudo\s+izquierdo\s+(.+?)\s+empezar\s+valor\s+absoluto\s+(.+?)\s+finalizar\s+valor\s+absoluto\s+(.+?)\s+corchete\s+agudo\s+derecho\b",
            r"valor esperado de \2 entre los estados \1 y \3",
            s,
            flags=re.I,
        )
        s = re.sub(
            r"\bcorchete\s+agudo\s+izquierdo\s+(.+?)\s+barra\s+vertical\s+(.+?)\s+corchete\s+agudo\s+derecho\b",
            r"producto interno entre el estado \1 y el estado \2",
            s,
            flags=re.I,
        )
        s = re.sub(r"\bbarra\s+vertical\s+([^,.;]+?)\s+corchete\s+agudo\s+derecho\b", r"estado ket \1", s, flags=re.I)
        s = re.sub(r"\bcorchete\s+agudo\s+izquierdo\s+([^,.;]+?)\s+barra\s+vertical\b", r"estado bra \1", s, flags=re.I)
    #    - Probabilidad condicional P(A|B): SRE lee "|" como "divide a"
    if re.search(r"\bP\s*\([^)]*\|[^)]*\)", lat):
        s = re.sub(r"\bdivide\s+a\b", "dado", s, flags=re.I)

    # 2. Acentos y modificadores superiores en SRE ("modificando superior H con circunflejo" -> "operador H", "con ⃗" -> "vector F")
    s = re.sub(r"\bmodificando\s+superior\s+(?:normal\s+)?(?:may[uú]scula\s+)?([A-Za-zÁÉÍÓÚáéíóú]+)\s+con\s+circunflejo\b", r"el operador \1", s, flags=re.I)
    s = re.sub(r"\bmodificando\s+superior\s+(?:normal\s+)?(?:may[uú]scula\s+)?([A-Za-zÁÉÍÓÚáéíóú]+)\s+con\s+(?:flecha\s+derecha|⃗|vector)\b", r"el vector \1", s, flags=re.I)
    s = re.sub(r"\bmodificando\s+superior\s+(?:normal\s+)?(?:may[uú]scula\s+)?([A-Za-zÁÉÍÓÚáéíóú]+)\s+con\s+tilde\b", r"\1 tilde", s, flags=re.I)
    s = re.sub(r"\bmodificando\s+superior\s+(?:normal\s+)?(?:may[uú]scula\s+)?([A-Za-zÁÉÍÓÚáéíóú]+)\s+con\s+(?:barra|macr[oó]n)\b", r"\1 conjugado", s, flags=re.I)
    s = re.sub(r"\bmodificando\s+superior\s+(?:normal\s+)?(?:may[uú]scula\s+)?([A-Za-zÁÉÍÓÚáéíóú]+)\s+con\s+punto\b", r"derivada temporal de \1", s, flags=re.I)
    s = re.sub(r"\bmodificando\s+superior\s+(?:normal\s+)?(?:may[uú]scula\s+)?([A-Za-zÁÉÍÓÚáéíóú]+)\s+con\s+di[eé]resis\b", r"segunda derivada temporal de \1", s, flags=re.I)
    # Limpiar caracteres combinantes Unicode sueltos que SRE deja en el texto (ej. flecha combinante U+20D7)
    s = s.replace("\u20d7", "vector").replace("\u0302", "").replace("\u0303", "").replace("\u0304", "")

    # 2b. Eliminar TODA tipografía de accesibilidad de SRE ("negrita de pizarra", "cursiva", "fraktur", etc.)
    s = re.sub(r"\bnegrita\s+de\s+pizarra\s+(?:may[uú]scula\s+)?R\b", "los números reales", s, flags=re.I)
    s = re.sub(r"\bnegrita\s+de\s+pizarra\s+(?:may[uú]scula\s+)?C\b", "los números complejos", s, flags=re.I)
    s = re.sub(r"\bnegrita\s+de\s+pizarra\s+(?:may[uú]scula\s+)?Z\b", "los números enteros", s, flags=re.I)
    s = re.sub(r"\bnegrita\s+de\s+pizarra\s+(?:may[uú]scula\s+)?N\b", "los números naturales", s, flags=re.I)
    s = re.sub(r"\bnegrita\s+de\s+pizarra\s+(?:may[uú]scula\s+)?Q\b", "los números racionales", s, flags=re.I)
    s = re.sub(r"\bnegrita\s+de\s+pizarra\s+(?:may[uú]scula\s+)?M\b", "el espacio de Minkowski", s, flags=re.I)
    s = re.sub(r"\bnegrita\s+de\s+pizarra\s+(?:may[uú]scula\s+)?([A-Za-z])\b", r"el espacio \1", s, flags=re.I)
    s = re.sub(r"\b(?:negrita\s+de\s+pizarra|negrita|cursiva|fraktur|sans\s+serif|monoespaciado|caligr[aá]fica)\b", "", s, flags=re.I)

    # 2c. Reagrupar palabras deletreadas por SRE cuando apareció texto normal sin \text{} en modo matemático
    #     Ej.: "S mayúscula u s t i t u y e n d o" -> "Sustituyendo"
    def _collapse_spelled_word(m: re.Match) -> str:
        raw = m.group(0)
        raw = re.sub(r"\b([A-Z])\s+may[uú]scula\b", r"\1", raw)
        letters = re.findall(r"[A-Za-zÁÉÍÓÚáéíóúÑñ]", raw)
        return "".join(letters)

    s = re.sub(
        r"(?:[A-Z]\s+may[uú]scula|[A-Za-z])(?:\s+[a-z]){3,}\b",
        _collapse_spelled_word,
        s,
    )

    # 3. Limpiar marcadores estructurales verbosos de ClearSpeak/MathSpeak sin alterar el orden matemático
    s = re.sub(r"\b(?:empezar\s+)+fracci[oó]n\b", "la fracción de", s, flags=re.I)
    s = re.sub(r"\b(?:finalizar\s+)+fracci[oó]n\b", "", s, flags=re.I)
    s = re.sub(r"\b(?:empezar\s+)+ra[ií]z\s+cuadrada\b", "la raíz cuadrada de", s, flags=re.I)
    s = re.sub(r"\b(?:finalizar\s+)+ra[ií]z\s+cuadrada\b", "", s, flags=re.I)
    s = re.sub(r"\b(?:empezar\s+)+ra[ií]z\b", "la raíz", s, flags=re.I)
    s = re.sub(r"\b(?:finalizar\s+)+ra[ií]z\b", "", s, flags=re.I)
    s = re.sub(r"\b(?:empezar\s+)+valor\s+absoluto\s+(.+?)\s+(?:finalizar\s+)+valor\s+absoluto\b", r"valor absoluto de \1", s, flags=re.I)
    s = re.sub(r"\bentre\s+entre\b", "entre", s, flags=re.I)
    s = re.sub(r"\bl[ií]nea\s+base\b", ",", s, flags=re.I)
    s = re.sub(r"\bfinalizar\s+[ií]ndices\b", ",", s, flags=re.I)
    s = re.sub(r"\bbajo[ií]ndice\b", "sobre", s, flags=re.I)
    s = re.sub(r"\bsobre[ií]ndice\b", "hasta", s, flags=re.I)
    s = re.sub(r"\bnormal\s+(?=may[uú]scula|[A-Za-z]|h\s+barra)", "", s, flags=re.I)
    s = re.sub(r"\bscript\s+may[uú]scula\s+L\b", "la densidad lagrangiana ele", s)
    s = re.sub(r"\bscript\s+", "", s, flags=re.I)
    s = re.sub(r"\b(?:par[eé]ntesis|corchete|llave)\s+(?:izquierd[oa]|derech[oa])\b", ",", s, flags=re.I)
    s = re.sub(r"\bempezar\s+matriz\b", "la matriz de", s, flags=re.I)
    s = re.sub(r"\bfinalizar\s+matriz\b", "", s, flags=re.I)

    # 3b. Derivada explícita tipo d/dx(expr) = ... que SRE lee literalmente como "d dividido d x, expr, igual ..."
    _var_spoken = {"x": "equis", "y": "ye", "z": "zeta", "t": "te"}
    def _deriv_div_repl(m: re.Match) -> str:
        var = _var_spoken.get(m.group(1), m.group(1))
        expr = re.sub(r"\bx\b", "equis", m.group(2).strip())
        return f"La derivada de {expr} respecto de {var}"
    s = re.sub(r"\bd\s+(?:dividido|entre)\s+d\s+([xyzt])\s*,?\s*([^,=]+?)(?=,?\s*igual|$)", _deriv_div_repl, s, flags=re.I)

    # 4. Estandarizar griegas y notación física en español latinoamericano (SRE ES usa "mi/ni" para mu/nu!)
    s = re.sub(r"\bh\s+barra\b", "hache barra", s, flags=re.I)
    s = re.sub(r"\bphi\b", "fi", s, flags=re.I)
    s = re.sub(r"\bpsi\b", "psí", s, flags=re.I)
    s = re.sub(r"\brho\b", "ro", s, flags=re.I)
    s = re.sub(r"\btheta\b", "teta", s, flags=re.I)
    s = re.sub(r"\bkappa\b", "kapa", s, flags=re.I)
    s = re.sub(r"\blambda\b", "lamda", s, flags=re.I)
    s = re.sub(r"\bxi\b", "ksi", s, flags=re.I)
    # Solo reemplazar "mi"/"ni" por "mu"/"nu" si la fórmula LaTeX realmente contenía \mu o \nu
    if r"\mu" in lat:
        s = re.sub(r"\bmi\b", "mu", s)
    if r"\nu" in lat:
        s = re.sub(r"\bni\b", "nu", s)

    # 5. Derivadas naturales ("la fracción de diferencial parcial Psi entre diferencial parcial t" -> "la derivada parcial de psí respecto a t")
    s = re.sub(
        r"\bla\s+fracci[oó]n\s+de\s+diferencial\s+parcial\s+([^,.;]+?)\s+entre\s+diferencial\s+parcial\s+([^,.;]+?)(?=[,.;]|$|\s+igual|\s+m[aá]s|\s+menos)",
        r"la derivada parcial de \1 respecto a \2",
        s,
        flags=re.I,
    )
    s = re.sub(
        r"\bla\s+fracci[oó]n\s+de\s+d\s+([^,.;]+?)\s+entre\s+d\s+([^,.;]+?)(?=[,.;]|$|\s+igual|\s+m[aá]s|\s+menos)",
        r"la derivada de \1 respecto a \2",
        s,
        flags=re.I,
    )
    s = re.sub(r"\bsub[ií]ndice\b", "con subíndice", s, flags=re.I)
    s = re.sub(r"\bsuper[ií]ndice\b", "elevado a", s, flags=re.I)
    s = re.sub(r"\bmay[uú]scula\s+([A-Za-zÁÉÍÓÚáéíóú]+)\b", r"\1 mayúscula", s)
    s = re.sub(r"\bdiferencial\s+parcial\b", "derivada parcial", s, flags=re.I)
    s = re.sub(r"\boperador\s+de\s+Alembert\s+de\s+de\b", "operador de Alembert de", s, flags=re.I)
    s = re.sub(r"\bde\s+de\b", "de", s, flags=re.I)

    # 5b. Legibilidad acústica de variables aisladas, funciones, derivadas y signos (evita "f, x," y "ele3" en TTS)
    s = re.sub(r"\bf\s+dos\s+prima\s*,\s*x\s*,", "efe segunda de equis", s, flags=re.I)
    s = re.sub(r"\bf\s+prima\s*,\s*x\s*,", "efe prima de equis", s, flags=re.I)
    s = re.sub(r"\b([fgh])\s*,\s*x\s*,", lambda m: f"{ {'f': 'efe', 'g': 'ge', 'h': 'hache'}[m.group(1).lower()] } de equis", s, flags=re.I)
    s = re.sub(r"\bl[ií]mite\s+sobre\s+", "límite cuando ", s, flags=re.I)
    s = re.sub(r"\bigual\s+0\b", "igual a cero", s, flags=re.I)
    s = re.sub(r"\bigual\s+(?!a\b)", "igual a ", s, flags=re.I)
    s = re.sub(r"\bel\s+operador\s+H\b", "el operador hache aplicado a", s)
    s = re.sub(r"\brespecto\s+a\s+t\b", "respecto al tiempo te", s)
    s = re.sub(r"\bde\s+V\s+may[uú]scula\b", "del potencial ve mayúscula", s)
    s = re.sub(r"\bEschrodinger\b", "Shródinger", s)

    # 6. Limpieza final de puntuación redundante (comas seguidas o al inicio)
    s = re.sub(r"\s*,\s*,+", ", ", s)
    s = re.sub(r"^\s*,\s*", "", s)
    s = re.sub(r"\s*,\s*$", "", s)
    s = re.sub(r"\s+([,.;:])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def summarize_complex_equation_natural(latex: str, complexity: dict | None = None, *, lang: str = "es") -> str:
    """Modo Natural (Sección 7): resume el significado estructural de una ecuación compleja
    sin recitar 40 índices crudos ni repetir la frase genérica 'la expresión completa que tienes en pantalla'."""
    lat = (latex or "").strip()
    cat = (complexity or {}).get("category", "algebra")
    if lang != "es":
        if cat == "tensor":
            return "the tensor equation shown on the board"
        if cat == "quantum":
            return "the quantum operator relation displayed on the board"
        if cat == "linear_algebra":
            return "the matrix relation shown on the board"
        if cat == "calculus":
            return "the differential or integral relation displayed on the board"
        return "the mathematical relation shown on the board"

    # Detección estructural genuina basada en los símbolos presentes (NO hardcodeo de 1 sola disciplina)
    if re.search(r"\\int\s*d\^4x|S\s*=\s*\\int", lat):
        return "la funcional de acción del sistema que integra la densidad lagrangiana sobre el espacio-tiempo"
    if re.search(r"G_\{?\\mu\\nu\}?.*=.*8\\pi\s*G", lat):
        return "la ecuación de campo gravitacional que relaciona la curvatura del espacio-tiempo con el tensor de energía y momento"
    if re.search(r"R\^\\rho_\{?[^}]*\\sigma\\mu\\nu\}?", lat):
        return "la definición del tensor de curvatura de Ríman en términos de los símbolos de Cristófel y sus derivadas"
    if re.search(r"T_\{?\\mu\\nu\}?.*=", lat):
        return "la expresión del tensor de energía y momento en función de las derivadas y el potencial del campo"
    if re.search(r"\\(?:Box|dalembert)\s*\\phi", lat):
        return "la ecuación de evolución del campo escalar fi mediante el operador de Alembert"
    if re.search(r"i\s*\\hbar\s*\\frac\{\\partial", lat):
        return "la ecuación de evolución temporal de Eschrodinger para la función de onda"
    if re.search(r"\\mathcal\{L\}\s*=", lat):
        return "la densidad lagrangiana que combina el término cinético y el potencial del campo"
    if re.search(r"\\begin\{(?:p|b|v|V)?matrix\}", lat):
        return "la expresión matricial desplegada en la pizarra"
    if re.search(r"\\iiint|\\iint|\\oint", lat):
        return "la relación integral multidimensional que conecta el volumen con su frontera"
    if re.search(r"\\langle[\s\S]*\\rangle|\\ket\b|\\bra\b", lat):
        return "la expresión cuántica en notación de Dirác mostrada en la pizarra"
    if re.search(r"\\rightleftharpoons|\\xrightarrow", lat):
        return "la reacción química balanceada mostrada en la pizarra"
    if cat == "tensor":
        return "la relación tensorial con índices covariantes y contravariantes que aparece en la pizarra"
    if cat == "calculus":
        return "la ecuación diferencial o integral desplegada en la pizarra"
    if cat == "linear_algebra":
        return "la relación matricial o vectorial desplegada en la pizarra"
    if cat == "quantum":
        return "la relación de operadores y estados cuánticos desplegada en la pizarra"
    return "la relación matemática desarrollada en la pizarra"


def latex_to_speech_via_sre(
    latex: str,
    *,
    block: bool = False,
    locale: str = "es",
    exact_mode: bool = True,
) -> tuple[str, dict]:
    """Convierte una fórmula LaTeX a habla española usando KaTeX -> MathML -> SRE.

    Retorna `(speech_text, metadata)` donde `metadata` incluye `sre_ok`, `complexity`, `mathml` y `mode`.
    """
    clean_lat = (latex or "").strip()
    if not clean_lat:
        return "", {"sre_ok": False, "valid": False, "complexity": {}, "mode": "empty"}
    rendered = render_mathml_batch([{"latex": clean_lat, "block": block}], locale=locale)[0]
    complexity = rendered.get("complexity") or {}
    valid = bool(rendered.get("valid"))
    sre_raw = str(rendered.get("speech") or "").strip()
    sre_ok = bool(rendered.get("sre_ok") and sre_raw)

    # En Modo Natural, las ecuaciones largas/complejas se resumen semánticamente (Sección 7)
    if not exact_mode and (complexity.get("is_complex") or (block and len(clean_lat) >= 58)):
        natural = summarize_complex_equation_natural(clean_lat, complexity, lang=locale)
        return natural, {
            "valid": valid,
            "sre_ok": sre_ok,
            "sre_raw": sre_raw,
            "complexity": complexity,
            "mathml": rendered.get("mathml", ""),
            "mode": "natural_summary",
        }

    # Modo Matemático Exacto (o expresiones cortas/medianas en Modo Natural)
    if sre_ok and locale == "es":
        cleaned = _clean_sre_spanish(sre_raw, clean_lat)
        if cleaned and not has_forbidden_speech_artifacts(cleaned):
            return cleaned, {
                "valid": valid,
                "sre_ok": True,
                "sre_raw": sre_raw,
                "complexity": complexity,
                "mathml": rendered.get("mathml", ""),
                "mode": "sre_exact",
            }
    elif sre_ok and locale in {"en", "fr"}:
        return sre_raw, {
            "valid": valid,
            "sre_ok": True,
            "sre_raw": sre_raw,
            "complexity": complexity,
            "mathml": rendered.get("mathml", ""),
            "mode": "sre_exact",
        }

    # Respaldo determinístico verificado si SRE no estuvo disponible o falló
    if locale == "es":
        fb_speech, unknown = latex_to_natural_spanish_checked(clean_lat)
        if fb_speech and not unknown:
            return fb_speech, {
                "valid": valid,
                "sre_ok": False,
                "sre_raw": sre_raw,
                "complexity": complexity,
                "mathml": rendered.get("mathml", ""),
                "mode": "deterministic_fallback",
            }

    return summarize_complex_equation_natural(clean_lat, complexity, lang=locale), {
        "valid": valid,
        "sre_ok": False,
        "sre_raw": sre_raw,
        "complexity": complexity,
        "mathml": rendered.get("mathml", ""),
        "mode": "safe_semantic_fallback",
    }


def _auto_wrap_pseudo_latex(source: str) -> str:
    """Convierte notaciones tipo programación (T^(phi)_mu_nu, g_mu_nu, partial_mu, phi^2) en LaTeX delimitado, respetando código y math existente."""
    if not source:
        return source
    out_chunks: list[str] = []
    for chunk in TOKENS.split(source):
        if not chunk:
            continue
        if TOKENS.fullmatch(chunk):
            out_chunks.append(chunk)
            continue
        repaired = chunk
        for pat, rep in _PSEUDO_LATEX_PATTERNS:
            repaired = pat.sub(rep, repaired)
        out_chunks.append(repaired)
    return "".join(out_chunks)


async def enrich_definitions(definitions: list[dict]) -> list[dict]:
    """Renderiza símbolos y unidades matemáticas de cada definición con KaTeX MathML."""
    if not definitions:
        return []
    formulas = []
    indices = []
    for idx, item in enumerate(definitions):
        sym = (item.get("symbol") or "").strip()
        if sym:
            formulas.append({"latex": sym, "block": False})
            indices.append((idx, "symbol_mathml"))
    if not formulas:
        return definitions
    try:
        rendered = await asyncio.to_thread(render_mathml_batch, formulas)
        enriched = [dict(d) for d in definitions]
        for (idx, field_name), res in zip(indices, rendered, strict=True):
            if res.get("valid") and res.get("mathml"):
                enriched[idx][field_name] = res["mathml"]
        return enriched
    except Fault:
        return definitions


async def represent(
    source: str,
    *,
    spoken_override: str | None = None,
    lang: str = "es",
    detailed: bool = False,
) -> dict:
    """Construye la representación visual (KaTeX MathML + equations) y verbal semántica (SRE)."""
    source = _auto_wrap_pseudo_latex(source)
    parts: list[dict] = []
    formulas: list[dict] = []
    for chunk in TOKENS.split(source):
        if not chunk:
            continue
        bare = DERIVATIVE_LINE.fullmatch(chunk.strip())
        if bare:
            latex = bare[0].replace("²", "^{2}").replace("³", "^{3}")
            item = {"source": chunk, "latex": latex, "block": False}
            parts.append(item)
            formulas.append(item)
            continue
        if not TOKENS.fullmatch(chunk) or chunk.startswith(chr(96)):
            parts.append({"text": chunk})
            continue
        block = chunk.startswith((r"\[", "$$"))
        trim = 1 if chunk.startswith("$") and not block else 2
        item = {"source": chunk, "latex": chunk[trim:-trim], "block": block}
        parts.append(item)
        formulas.append(item)

    warning = ""
    equations: list[dict] = []
    block_eq_counter = 0
    if formulas:
        try:
            rendered_list = await asyncio.to_thread(render_mathml_batch, formulas, locale=lang)
            for item, rendered in zip(formulas, rendered_list, strict=True):
                item["mathml"] = rendered.get("mathml", "")
                complexity = rendered.get("complexity") or {}
                item["complexity"] = complexity
                if item.get("block"):
                    block_eq_counter += 1
                    item["eq_id"] = f"eq-{block_eq_counter}"
                if not rendered.get("valid"):
                    item["speech"] = ""
                    warning = "Una fórmula no admite lectura fiable. Revisá su fuente LaTeX."
                else:
                    sre_raw = str(rendered.get("speech") or "").strip()
                    sre_ok = bool(rendered.get("sre_ok") and sre_raw)
                    # Generar lectura exacta (SRE) y lectura natural para cada ecuación
                    if sre_ok and lang == "es":
                        exact_speech = _clean_sre_spanish(sre_raw, item["latex"])
                    elif sre_ok:
                        exact_speech = sre_raw
                    else:
                        exact_speech, unknown_cmds = latex_to_natural_spanish_checked(item["latex"])
                        if unknown_cmds:
                            exact_speech = ""

                    if exact_speech:
                        exact_speech, remaining = validate_speech_text(exact_speech, lang=lang, detailed=True)
                        if remaining:
                            exact_speech = ""

                    natural_speech = (
                        summarize_complex_equation_natural(item["latex"], complexity, lang=lang)
                        if (complexity.get("is_complex") or (item["block"] and len(item["latex"]) >= 58))
                        else exact_speech
                    )
                    chosen_speech = exact_speech if detailed else (natural_speech or exact_speech)

                    if not chosen_speech:
                        chosen_speech = summarize_complex_equation_natural(item["latex"], complexity, lang=lang)

                    item["speech"] = chosen_speech
                    item["speech_exact"] = exact_speech or chosen_speech
                    item["speech_natural"] = natural_speech or chosen_speech
                    item["sre_ok"] = sre_ok
                    equations.append({
                        "id": item.get("eq_id", ""),
                        "latex": item["latex"],
                        "mathml": item["mathml"],
                        "spoken": chosen_speech,
                        "spoken_exact": item["speech_exact"],
                        "spoken_natural": item["speech_natural"],
                        "sre_ok": sre_ok,
                        "complexity": complexity,
                        "block": item["block"],
                    })
        except Fault as exc:
            warning = str(exc)

    if any(RAW_TEX.search(part.get("text", "")) for part in parts):
        warning = "La notación matemática quedó sin delimitar o validar. Revisá la fuente antes de leerla en voz alta."

    if warning:
        spoken = ""
    elif spoken_override:
        spoken, remaining = validate_speech_text(spoken_override, lang=lang, detailed=detailed)
        if remaining:
            warning = "El canal verbal contenía residuos de formato matemático."
            spoken = ""
    else:
        raw_spoken = " ".join(p.get("text", p.get("speech", "")).strip() for p in parts).strip()
        spoken, remaining = validate_speech_text(raw_spoken, lang=lang, detailed=detailed)
        if remaining or has_forbidden_speech_artifacts(spoken):
            warning = "El canal verbal contenía residuos de formato matemático."
            spoken = ""

    return {
        "source": source,
        "parts": parts,
        "spoken": spoken,
        "speech_text": spoken,
        "equations": equations,
        "warning": warning,
    }
