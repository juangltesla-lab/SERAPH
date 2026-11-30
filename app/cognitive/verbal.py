"""Capa 6: Motor de interpretación y expresión verbal en español natural.

Separa completamente el canal visual (LaTeX/Markdown) del canal verbal.
Traduce expresiones matemáticas (fracciones simples/anidadas, derivadas,
parciales, integrales, operadores vectoriales, límites, sumatorias, matrices,
tensores, notación de Dirac, subíndices, exponentes y notación científica)
a español natural hablado por un humano, y valida estrictamente que ningún
comando LaTeX ni marcador de MathSpeak llegue jamás al sintetizador de voz.
"""
from __future__ import annotations

import re
import unicodedata

GREEK = {
    "alpha": "alfa", "beta": "beta", "gamma": "gamma", "Gamma": "gamma mayúscula",
    "delta": "delta", "Delta": "delta", "epsilon": "épsilon", "varepsilon": "épsilon",
    "zeta": "zeta", "eta": "eta", "theta": "teta", "vartheta": "teta", "Theta": "teta mayúscula",
    "iota": "iota", "kappa": "kapa", "lambda": "lambda", "Lambda": "lambda mayúscula",
    "mu": "mu", "nu": "nu", "xi": "xi", "Xi": "xi mayúscula",
    "pi": "pi", "Pi": "pi mayúscula", "rho": "ro", "varrho": "ro",
    "sigma": "sigma", "Sigma": "sigma mayúscula", "tau": "tau",
    "upsilon": "ípsilon", "phi": "fi", "varphi": "fi", "Phi": "fi mayúscula",
    "chi": "ji", "psi": "psi", "Psi": "psi mayúscula",
    "omega": "omega", "Omega": "omega mayúscula",
    "infty": "infinito", "hbar": "hache barra", "ell": "ele",
}

VAR_SPOKEN = {
    "x": "equis",
    "y": "ye",
    "z": "zeta",
    "t": "te",
    "u": "u",
    "v": "ve",
    "w": "doble ve",
    "n": "ene",
    "m": "eme",
    "k": "ka",
    "i": "i",
    "j": "jota",
    "r": "erre",
    "s": "ese",
    "f": "efe",
    "g": "ge",
    "h": "hache",
    "a": "a",
    "b": "be",
    "c": "ce",
    "p": "pe",
    "q": "cu",
    "E": "E",
    "B": "B",
    "F": "efe",
    "G": "ge",
    "H": "hache",
    "V": "ve",
    "S": "ese",
    "C": "ce",
    "D": "de",
    "T": "te",
}

FUNC_NAMES = {
    "sin": "seno", "sen": "seno", "cos": "coseno", "tan": "tangente", "tg": "tangente",
    "cot": "cotangente", "sec": "secante", "csc": "cosecante",
    "arcsin": "arcoseno", "arccos": "arcocoseno", "arctan": "arcotangente",
    "sinh": "seno hiperbólico", "cosh": "coseno hiperbólico", "tanh": "tangente hiperbólica",
    "ln": "logaritmo natural", "log": "logaritmo", "exp": "exponencial",
    "det": "determinante", "tr": "traza", "dim": "dimensión", "ker": "núcleo",
    "max": "máximo", "min": "mínimo", "sup": "supremo", "inf": "ínfimo",
    "arg": "argumento", "Re": "parte real", "Im": "parte imaginaria",
}

SIMPLE_FRACTIONS = {
    ("1", "2"): "un medio",
    ("1", "3"): "un tercio",
    ("1", "4"): "un cuarto",
    ("1", "5"): "un quinto",
    ("2", "3"): "dos tercios",
    ("3", "4"): "tres cuartos",
}

UNIT_SPOKEN = {
    "m/s": "metros por segundo",
    "m/s^2": "metros por segundo al cuadrado",
    "m/s^{2}": "metros por segundo al cuadrado",
    "km/h": "kilómetros por hora",
    "kg": "kilogramos",
    "N": "newtons",
    "J": "julios",
    "W": "vatios",
    "Pa": "pascales",
    "Hz": "hercios",
    "F/m": "faradios por metro",
    "H/m": "henrios por metro",
    "N/A^2": "newtons por amperio al cuadrado",
    "C": "culombios",
    "V/m": "voltios por metro",
    "T": "teslas",
    "m": "metros",
    "s": "segundos",
}

# Patrones estrictamente prohibidos en el canal verbal (LaTeX, MathSpeak, Markdown crudo, errores técnicos)
FORBIDDEN_SPEECH_PATTERNS = (
    re.compile(r"\bempezar\s+fracci[oó]n\b", re.I),
    re.compile(r"\bfinalizar\s+fracci[oó]n\b", re.I),
    re.compile(r"\bempezar\s+ra[ií]z\b", re.I),
    re.compile(r"\bfinalizar\s+ra[ií]z\b", re.I),
    re.compile(r"\bl[ií]nea\s+base\b", re.I),
    re.compile(r"\bdiagonal\s+inversa\b", re.I),
    re.compile(r"\bbarra\s+invertida\b", re.I),
    re.compile(r"\bgu[ií]on\s+bajo\b", re.I),
    re.compile(r"\b(?:frac|sqrt|dfrac|tfrac|partial|nabla|cdot|times|mathbf|mathrm|mathbb|vec|left|right|langle|rangle|oint|iint|iiint|begin|end)\b", re.I),
    re.compile(r"\\[A-Za-z()[\]{}]"),
    re.compile(r"\$\$|\\\(|\\\)|\\\[|\\\]"),
    # Cualquier signo '$' que NO sea una cantidad monetaria real (ej. $r_+, $\Delta, $x$)
    re.compile(r"\$(?!\s*\d[\d.,]*(?:\s*(?:d[oó]lares?|pesos?|usd|cop|eur|mil|millones?|[.,;!?)]|$)))", re.I),
    re.compile(r"[_^{}]"),
    re.compile(r"`{1,3}|\*\*"),
    re.compile(r"(?m)^\s*\*\s+|\s\*\s|\*(?=[A-Za-zÁÉÍÓÚáéíóúÑñ(])"),
    re.compile(r"\[\[(?:PASO|STEP|EQ|CODE|LAB|HIGHLIGHT|EXPR):[^\]]*\]\]", re.I),
    re.compile(r"<<<(?:VOZ|FIN_VOZ|PIZARRA|FIN_PIZARRA)>>>", re.I),
    re.compile(r"\b(?:Internal Server Error|Traceback \(most recent call|Unexpected token|HTTP\s+50\d|ValueError:|TypeError:)\b", re.I),
)

# Cantidades monetarias reales: "$20", "$15.50", "$1,200", "$ 50" (pero NO "$2x$", "$2Mr$", "$2\pi$")
CURRENCY_RE = re.compile(
    r"(?<!\\)\$\s*(\d+(?:[.,]\d+)?)(?![\dA-Za-z\\^_/*+=])(\s*(?:d[oó]lares?|dolares?|pesos?|usd|cop|eur|mil|millones?))?",
    re.I,
)


def _read_group(text: str, pos: int) -> tuple[str, int]:
    """Lee un argumento LaTeX en pos: bloque {...} balanceado o un solo token."""
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    if pos >= n:
        return "", pos
    if text[pos] == "{":
        depth = 0
        start = pos + 1
        i = pos
        while i < n:
            ch = text[i]
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i], i + 1
            i += 1
        return text[start:], n
    if text[pos] == "\\":
        m = re.match(r"\\[A-Za-z]+|\\.", text[pos:])
        if m:
            return m.group(0), pos + len(m.group(0))
    return text[pos], pos + 1


def _strip_formatting(expr: str) -> str:
    r"""Elimina envoltorios puramente visuales (\left, \right, \mathbf, \vec, espacios TeX) conservando semántica."""
    s = expr.strip()
    s = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg)\s*", "", s)
    s = re.sub(r"\\(?:,|;|:|!|quad|qquad|enspace)\b", " ", s)
    s = re.sub(r"\\(?:,|;|:|!)", " ", s)
    # Desenvolver comandos de estilo con un argumento: \mathbf{E} -> E
    for cmd in ("mathbf", "boldsymbol", "vec", "overrightarrow", "mathrm", "text", "operatorname", "mathcal", "mathbb", "mathsf", "mathit"):
        pattern = "\\" + cmd
        while pattern in s:
            idx = s.find(pattern)
            # Asegurar frontera de nombre de comando
            after = idx + len(pattern)
            if after < len(s) and s[after].isalpha():
                break
            arg, end = _read_group(s, after)
            if cmd == "mathbb" and arg.strip() == "R":
                rep = " los números reales "
            elif cmd == "mathbb" and arg.strip() == "C":
                rep = " los números complejos "
            elif cmd == "mathbb" and arg.strip() == "N":
                rep = " los números naturales "
            elif cmd == "mathbb" and arg.strip() == "Z":
                rep = " los números enteros "
            elif cmd == "mathrm" and arg.strip() in UNIT_SPOKEN:
                rep = " " + UNIT_SPOKEN[arg.strip()] + " "
            else:
                rep = arg
            s = s[:idx] + rep + s[end:]
    return s


def _speak_symbol(sym: str, solo: bool = False) -> str:
    s = sym.strip()
    if not s:
        return ""
    if s in GREEK:
        return GREEK[s]
    if s.startswith("\\") and s[1:] in GREEK:
        return GREEK[s[1:]]
    if len(s) == 1 and s in VAR_SPOKEN:
        return VAR_SPOKEN[s]
    if solo and len(s) == 1 and s.isalpha():
        return s
    return s


def _speak_ordinal(n_text: str) -> str:
    mapping = {
        "2": "segunda",
        "3": "tercera",
        "4": "cuarta",
        "n": "enésima",
    }
    return mapping.get(n_text.strip(), f"de orden {latex_to_natural_spanish(n_text)}")


def _speak_exponent(exp_latex: str) -> str:
    clean = exp_latex.strip()
    if clean == "2":
        return "al cuadrado"
    if clean == "3":
        return "al cubo"
    if clean == "-1":
        return "a la menos uno"
    if clean == "-2":
        return "a la menos dos"
    spoken_exp = latex_to_natural_spanish(clean)
    if len(spoken_exp.split()) <= 3:
        return f"a la {spoken_exp}"
    return f"elevado a {spoken_exp}"


def _speak_subscript(sub_latex: str) -> str:
    clean = sub_latex.strip()
    if clean in ("0", "cero"):
        return "sub cero"
    if clean == r"\pm":
        return "sub más menos"
    if clean in ("+", "plus"):
        return "sub más"
    if clean in ("-", "minus"):
        return "sub menos"
    if clean in ("max", r"\max"):
        return "sub máximo"
    if clean in ("min", r"\min"):
        return "sub mínimo"
    if clean in ("eff", "ef"):
        return "efectivo"
    spoken_sub = latex_to_natural_spanish(clean)
    return f"sub {spoken_sub}"


def _speak_matrix(kind: str, body: str) -> str:
    rows = [r.strip() for r in re.split(r"\\\\", body.strip()) if r.strip()]
    parsed_rows = [[c.strip() for c in r.split("&")] for r in rows]
    n_rows = len(parsed_rows)
    n_cols = max((len(r) for r in parsed_rows), default=0)
    ordinals = ["primera", "segunda", "tercera", "cuarta", "quinta"]
    label = "el determinante" if kind in ("vmatrix", "Vmatrix") else "la matriz"
    if n_rows == n_cols and n_rows > 0:
        header = f"{label} de {n_rows} por {n_cols}"
    else:
        header = f"{label} de {n_rows} filas por {n_cols} columnas"
    if n_rows <= 3 and n_cols <= 3:
        row_phrases = []
        for idx, row in enumerate(parsed_rows):
            ord_name = ordinals[idx] if idx < len(ordinals) else f"fila {idx + 1}"
            entries = ", ".join(latex_to_natural_spanish(cell) for cell in row)
            row_phrases.append(f"{ord_name} fila: {entries}")
        return header + " con " + "; ".join(row_phrases)
    return header


def _handle_derivative_fraction(num: str, den: str) -> str | None:
    """Detecta derivadas ordinarias y parciales en \frac{num}{den}."""
    n = _strip_formatting(num).strip()
    d = _strip_formatting(den).strip()

    # Derivada parcial de orden superior: \partial^2 f / \partial t^2  o  \partial^2 f / \partial x \partial y
    m_pn = re.fullmatch(r"\\partial\s*\^\s*\{?([0-9n])\}?\s*(.*)", n)
    if m_pn and r"\partial" in d:
        order = _speak_ordinal(m_pn.group(1))
        func = m_pn.group(2).strip()
        # Parcial repetida \partial t^2
        m_den_rep = re.fullmatch(r"\\partial\s*([A-Za-z]|\\[A-Za-z]+)\s*\^\s*\{?([0-9n])\}?", d)
        if m_den_rep:
            var = _speak_symbol(m_den_rep.group(1), solo=True)
            if func:
                return f"la {order} derivada parcial de {latex_to_natural_spanish(func)} respecto a {var}"
            return f"la {order} derivada parcial respecto a {var}"
        # Parcial mixta \partial x \partial y
        vars_found = re.findall(r"\\partial\s*([A-Za-z]|\\[A-Za-z]+)", d)
        if len(vars_found) >= 2:
            v_list = " y a ".join(_speak_symbol(v, solo=True) for v in vars_found)
            if func:
                return f"la derivada parcial mixta de {latex_to_natural_spanish(func)} respecto a {v_list}"
            return f"la derivada parcial mixta respecto a {v_list}"

    # Primera derivada parcial: \partial f / \partial x
    m_p1_num = re.fullmatch(r"\\partial\s*(.*)", n)
    m_p1_den = re.fullmatch(r"\\partial\s*([A-Za-z]|\\[A-Za-z]+)", d)
    if m_p1_num and m_p1_den:
        func = m_p1_num.group(1).strip()
        var = _speak_symbol(m_p1_den.group(1), solo=True)
        if func:
            return f"la derivada parcial de {latex_to_natural_spanish(func)} respecto a {var}"
        return f"la derivada parcial respecto a {var}"

    # Derivada ordinaria de orden superior: d^2 y / d x^2
    m_dn = re.fullmatch(r"d\s*\^\s*\{?([0-9n])\}?\s*(.*)", n)
    m_dn_den = re.fullmatch(r"d\s*([A-Za-z]|\\[A-Za-z]+)\s*\^\s*\{?([0-9n])\}?", d)
    if m_dn and m_dn_den:
        order = _speak_ordinal(m_dn.group(1))
        func = m_dn.group(2).strip()
        var = _speak_symbol(m_dn_den.group(1), solo=True)
        if func:
            return f"la {order} derivada de {latex_to_natural_spanish(func)} respecto a {var}"
        return f"la {order} derivada respecto a {var}"

    # Primera derivada ordinaria: d y / d x  o  d / d x
    m_d1_num = re.fullmatch(r"d\s*([A-Za-z]?(?:\\?[A-Za-z]*))", n)
    m_d1_den = re.fullmatch(r"d\s*([A-Za-z]|\\[A-Za-z]+)", d)
    if m_d1_num and m_d1_den:
        func = m_d1_num.group(1).strip()
        var = _speak_symbol(m_d1_den.group(1), solo=True)
        if func:
            return f"la derivada de {latex_to_natural_spanish(func)} respecto a {var}"
        return f"la derivada respecto a {var}"

    return None


# Comandos puramente tipográficos que pueden omitirse sin alterar el significado matemático
PURE_FORMAT_COMMANDS = {
    "displaystyle", "textstyle", "scriptstyle", "scriptscriptstyle",
    "limits", "nolimits", "nonumber", "notag", "allowbreak", "cr", "newline",
    "qquad", "quad", "enspace", "thinspace", "medspace", "thickspace",
    "phantom", "hphantom", "vphantom", "hspace", "vspace", "kern", "mkern",
    "color", "textcolor", "boxed", "tag", "label", "rm", "bf", "it", "sf", "tt",
    "tiny", "small", "normalsize", "large", "Large", "huge", "Huge",
    "left", "right", "big", "Big", "bigg", "Bigg", "middle", "strut",
}


def _split_top_level_additive(expr: str) -> list[tuple[str, str]]:
    """Divide una expresión LaTeX en términos aditivos al nivel superior (respetando llaves y paréntesis).
    Devuelve [(signo, termino), ...] donde signo es '', '+' o '-'."""
    s = expr.strip()
    if not s:
        return []
    terms: list[tuple[str, str]] = []
    depth_brace = 0
    depth_paren = 0
    cur_sign = ""
    start = 0
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
        elif ch in "([":
            depth_paren += 1
        elif ch in ")]":
            depth_paren = max(0, depth_paren - 1)
        elif depth_brace == 0 and depth_paren == 0 and ch in ("+", "-", "−"):
            piece = s[start:i].strip()
            if piece:
                terms.append((cur_sign, piece))
                cur_sign = "-" if ch in ("-", "−") else "+"
                start = i + 1
            elif not terms and start == i:
                # Signo unario inicial (-x + 1)
                cur_sign = "-" if ch in ("-", "−") else "+"
                start = i + 1
        i += 1
    tail = s[start:].strip()
    if tail:
        terms.append((cur_sign, tail))
    return terms


def _speak_grouped_expr(expr: str, unknown_out: list[str] | None = None) -> tuple[str, bool]:
    """Verbaliza una subexpresión preservando agrupación semántica cuando contiene sumas o restas.
    Devuelve (texto, es_compuesta)."""
    s = _strip_formatting(expr).strip()
    terms = _split_top_level_additive(s)
    if len(terms) == 2 and terms[0][0] == "":
        a_sp = _latex_to_spanish_impl(terms[0][1], unknown_out)
        b_sp = _latex_to_spanish_impl(terms[1][1], unknown_out)
        if terms[1][0] == "+":
            return f"la suma de {a_sp} y {b_sp}", True
        if terms[1][0] == "-":
            return f"la diferencia entre {a_sp} y {b_sp}", True
    if len(terms) >= 3:
        full_sp = _latex_to_spanish_impl(s, unknown_out)
        return f"la expresión {full_sp}", True
    return _latex_to_spanish_impl(s, unknown_out), False


def _speak_limit_subscript(lower: str, unknown_out: list[str] | None = None) -> str:
    """Verbaliza el subíndice de un límite, distinguiendo límites laterales 0^- y 0^+."""
    raw = _strip_formatting(lower).strip()
    # Detectar flecha (\to, \rightarrow, ->)
    m = re.match(r"^(.*?)\s*(?:\\to|\\rightarrow|->)\s*(.+)$", raw)
    if not m:
        return _latex_to_spanish_impl(raw, unknown_out)
    lhs = m.group(1).strip()
    rhs = m.group(2).strip()
    side = ""
    # Límite lateral por izquierda o derecha: 0^-, 0^{-}, a^+, a^{+} (pero NO -\infty ni +\infty)
    m_side = re.match(r"^(.+?)\s*\^\s*\{?\s*([+-])\s*\}?$", rhs)
    if m_side:
        rhs = m_side.group(1).strip()
        side = " por la izquierda" if m_side.group(2) == "-" else " por la derecha"
    lhs_sp = _latex_to_spanish_impl(lhs, unknown_out)
    rhs_sp = _latex_to_spanish_impl(rhs, unknown_out)
    return f"{lhs_sp} tiende a {rhs_sp}{side}"


def _speak_fraction(num: str, den: str, unknown_out: list[str] | None = None) -> str:
    deriv = _handle_derivative_fraction(num, den)
    if deriv:
        return deriv
    num_s = num.strip()
    den_s = den.strip()
    if (num_s, den_s) in SIMPLE_FRACTIONS:
        return SIMPLE_FRACTIONS[(num_s, den_s)]
    nested = (r"\frac" in num_s or r"\frac" in den_s or r"\dfrac" in num_s or r"\dfrac" in den_s)
    sp_num_grp, num_comp = _speak_grouped_expr(num_s, unknown_out)
    sp_den_grp, den_comp = _speak_grouped_expr(den_s, unknown_out)
    if nested:
        return f"el cociente entre {sp_num_grp}, y {sp_den_grp}"
    if num_comp and den_comp:
        return f"el cociente de {sp_num_grp} entre {sp_den_grp}"
    if den_comp:
        return f"{sp_num_grp} dividido entre {sp_den_grp}"
    if num_comp:
        return f"{sp_num_grp}, dividido entre {sp_den_grp}"
    if len(sp_num_grp.split()) <= 2 and len(sp_den_grp.split()) <= 3:
        return f"{sp_num_grp} entre {sp_den_grp}"
    return f"{sp_num_grp} dividido entre {sp_den_grp}"


def _preprocess_special_constructs(s: str) -> str:
    """Preprocesa notación de Dirac, operadores vectoriales, matrices y derivadas con prima/punto."""
    # Matrices y determinantes
    def repl_env(match: re.Match) -> str:
        return " " + _speak_matrix(match.group(1), match.group(2)) + " "

    s = re.sub(
        r"\\begin\{(pmatrix|bmatrix|Bmatrix|vmatrix|Vmatrix|matrix)\}([\s\S]*?)\\end\{\1\}",
        repl_env,
        s,
    )

    # Notación de Dirac: <phi|A|psi>, <phi|psi>, |psi>, <phi|
    s = re.sub(
        r"\\langle\s*([^|<>]+?)\s*\|\s*([^|<>]+?)\s*\|\s*([^|<>]+?)\s*\\rangle",
        lambda m: (
            f" el elemento de matriz de {latex_to_natural_spanish(m.group(2))} "
            f"entre el bra {latex_to_natural_spanish(m.group(1))} y el ket {latex_to_natural_spanish(m.group(3))} "
        ),
        s,
    )
    s = re.sub(
        r"\\langle\s*([^|<>]+?)\s*\|\s*([^|<>]+?)\s*\\rangle",
        lambda m: (
            f" el producto interno entre el bra {latex_to_natural_spanish(m.group(1))} "
            f"y el ket {latex_to_natural_spanish(m.group(2))} "
        ),
        s,
    )
    s = re.sub(
        r"\|\s*([^|<>\\]+|\\[A-Za-z]+(?:\s*[_^]\{?[^{}\s]+\}?)?)\s*\\rangle",
        lambda m: f" el ket {latex_to_natural_spanish(m.group(1))} ",
        s,
    )
    s = re.sub(
        r"\\langle\s*([^|<>]+?)\s*\|",
        lambda m: f" el bra {latex_to_natural_spanish(m.group(1))} ",
        s,
    )
    s = re.sub(r"\\ket\{([^{}]+)\}", lambda m: f" el ket {latex_to_natural_spanish(m.group(1))} ", s)
    s = re.sub(r"\\bra\{([^{}]+)\}", lambda m: f" el bra {latex_to_natural_spanish(m.group(1))} ", s)

    # Valor absoluto |expr|
    s = re.sub(r"\|([^|]+)\|", lambda m: f" valor absoluto de {latex_to_natural_spanish(m.group(1))} ", s)

    # Operadores vectoriales con \nabla y \Box
    s = re.sub(r"\\nabla\s*\^\s*2\s*", " el laplaciano de ", s)
    s = re.sub(r"\\nabla\s*\\cdot\s*", " la divergencia de ", s)
    s = re.sub(r"\\nabla\s*\\times\s*", " el rotacional de ", s)
    s = re.sub(r"\\nabla(?:\s+|(?=\())", " el gradiente de ", s)
    s = re.sub(r"\\Box\s*", " el dalembertiano de ", s)

    # Notación de derivada d/dx(expr) = rhs
    m_deriv_eq = re.fullmatch(
        r"(?:d/d([xyzt])|\\frac\{d\}\{d([xyzt])\})\s*\(([^()=]+)\)\s*=\s*([^=]+)",
        s.strip(),
    )
    if m_deriv_eq:
        var = m_deriv_eq.group(1) or m_deriv_eq.group(2)
        return (
            f"La derivada de {latex_to_natural_spanish(m_deriv_eq.group(3))}, "
            f"respecto de {_speak_symbol(var, solo=True)}, es {latex_to_natural_spanish(m_deriv_eq.group(4))}"
        )

    # Notación de derivada con primas: y'', y'
    s = re.sub(
        r"\b([A-Za-z])'''",
        lambda m: f"la tercera derivada de {_speak_symbol(m.group(1), solo=True)}",
        s,
    )
    s = re.sub(
        r"\b([A-Za-z])''",
        lambda m: f"la segunda derivada de {_speak_symbol(m.group(1), solo=True)}",
        s,
    )
    s = re.sub(
        r"\b([A-Za-z])'(?!\w)",
        lambda m: f"la derivada de {_speak_symbol(m.group(1), solo=True)}",
        s,
    )

    # Notación científica: 2.998 \times 10^{8}
    s = re.sub(
        r"(\d+(?:[.,]\d+)?)\s*\\times\s*10\s*\^\s*\{?\s*([+-]?\d+)\s*\}?",
        lambda m: f" {m.group(1).replace('.', ' punto ')} por diez a la {'menos ' + m.group(2)[1:] if m.group(2).startswith('-') else m.group(2).lstrip('+')} ",
        s,
    )

    # Tensores mixtos y con doble índice griego: T^{\mu}_{\nu}, T^{\mu\nu}, g_{\mu\nu}
    s = re.sub(
        r"\b([A-Za-z])\s*\^\s*\{\\([a-zA-Z]+)\}\s*_\s*\{\\([a-zA-Z]+)\}",
        lambda m: (
            f" el tensor {m.group(1)} con índice contravariante {GREEK.get(m.group(2), m.group(2))} "
            f"y covariante {GREEK.get(m.group(3), m.group(3))} "
        ),
        s,
    )
    s = re.sub(
        r"\b([A-Za-z])\s*_\s*\{\\([a-zA-Z]+)\}\s*\^\s*\{\\([a-zA-Z]+)\}",
        lambda m: (
            f" el tensor {m.group(1)} con índice covariante {GREEK.get(m.group(2), m.group(2))} "
            f"y contravariante {GREEK.get(m.group(3), m.group(3))} "
        ),
        s,
    )
    s = re.sub(
        r"\b([A-Za-z])\s*\^\s*\{\\([a-zA-Z]+)\s*\\([a-zA-Z]+)\}",
        lambda m: (
            f" el tensor {m.group(1)} con índices contravariantes "
            f"{GREEK.get(m.group(2), m.group(2))} y {GREEK.get(m.group(3), m.group(3))} "
        ),
        s,
    )
    s = re.sub(
        r"\b([A-Za-z])\s*_\s*\{\\([a-zA-Z]+)\s*\\([a-zA-Z]+)\}",
        lambda m: (
            f" el tensor {m.group(1)} con índices covariantes "
            f"{GREEK.get(m.group(2), m.group(2))} y {GREEK.get(m.group(3), m.group(3))} "
        ),
        s,
    )

    return s


def latex_to_natural_spanish_checked(latex: str) -> tuple[str, list[str]]:
    """Traduce LaTeX a español natural preservando agrupación y reportando comandos no interpretables."""
    unknown: list[str] = []
    spoken = _latex_to_spanish_impl(latex, unknown)
    # Preservar orden y unicidad de comandos desconocidos
    dedup = list(dict.fromkeys(unknown))
    return spoken, dedup


def latex_to_natural_spanish(latex: str) -> str:
    """Traduce una expresión LaTeX arbitraria a español natural fluido."""
    spoken, _ = latex_to_natural_spanish_checked(latex)
    return spoken


def _peek_next_nonspace(text: str, pos: int) -> str:
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    return text[pos] if pos < n else ""


def _latex_to_spanish_impl(latex: str, unknown_out: list[str] | None = None) -> str:
    if not latex or not latex.strip():
        return ""
    s = _strip_formatting(latex)
    s = _preprocess_special_constructs(s)

    out: list[str] = []
    i = 0
    n = len(s)

    while i < n:
        ch = s[i]

        if ch.isspace():
            i += 1
            continue

        if ch == "\\":
            m = re.match(r"\\([A-Za-z]+)", s[i:])
            if not m:
                i += 2 if i + 1 < n else 1
                continue
            cmd = m.group(1)
            i += len(m.group(0))

            if cmd in ("frac", "dfrac", "tfrac"):
                num, i = _read_group(s, i)
                den, i = _read_group(s, i)
                frac_sp = _speak_fraction(num, den, unknown_out)
                nxt = _peek_next_nonspace(s, i)
                if nxt in ("+", "-", "−"):
                    frac_sp += ","
                out.append(frac_sp)
                continue

            if cmd == "sqrt":
                # Raíz n-ésima opcional \sqrt[n]{x}
                idx_root = ""
                while i < n and s[i].isspace():
                    i += 1
                if i < n and s[i] == "[":
                    end_br = s.find("]", i)
                    if end_br != -1:
                        idx_root = s[i + 1:end_br].strip()
                        i = end_br + 1
                rad, i = _read_group(s, i)
                sp_rad, rad_comp = _speak_grouped_expr(rad, unknown_out)
                if idx_root == "3":
                    phrase = f"la raíz cúbica de {sp_rad}"
                elif idx_root:
                    phrase = f"la raíz de índice {_latex_to_spanish_impl(idx_root, unknown_out)} de {sp_rad}"
                else:
                    phrase = f"la raíz cuadrada de {sp_rad}"
                nxt = _peek_next_nonspace(s, i)
                if nxt in ("+", "-", "−"):
                    phrase += ","
                out.append(phrase)
                continue

            if cmd in ("hat", "tilde", "bar", "overline"):
                arg, i = _read_group(s, i)
                if cmd == "hat":
                    out.append(f"el operador {_latex_to_spanish_impl(arg, unknown_out)}")
                else:
                    out.append(_latex_to_spanish_impl(arg, unknown_out))
                continue

            if cmd in ("dot", "ddot"):
                arg, i = _read_group(s, i)
                order = "primera" if cmd == "dot" else "segunda"
                out.append(f"la {order} derivada temporal de {_latex_to_spanish_impl(arg, unknown_out)}")
                continue

            if cmd in ("int", "iint", "iiint", "oint"):
                kind_map = {
                    "int": "la integral",
                    "iint": "la integral doble",
                    "iiint": "la integral triple",
                    "oint": "la integral de contorno cerrado",
                }
                phrase = kind_map[cmd]
                lower = ""
                upper = ""
                for _ in range(2):
                    while i < n and s[i].isspace():
                        i += 1
                    if i < n and s[i] == "_":
                        lower, i = _read_group(s, i + 1)
                    elif i < n and s[i] == "^":
                        upper, i = _read_group(s, i + 1)
                if lower and upper:
                    phrase += f" desde {_latex_to_spanish_impl(lower, unknown_out)} hasta {_latex_to_spanish_impl(upper, unknown_out)} de"
                elif lower:
                    phrase += f" sobre {_latex_to_spanish_impl(lower, unknown_out)} de"
                else:
                    phrase += " de"
                out.append(phrase)
                continue

            if cmd in ("sum", "prod"):
                label = "la sumatoria" if cmd == "sum" else "la productoria"
                lower = ""
                upper = ""
                for _ in range(2):
                    while i < n and s[i].isspace():
                        i += 1
                    if i < n and s[i] == "_":
                        lower, i = _read_group(s, i + 1)
                    elif i < n and s[i] == "^":
                        upper, i = _read_group(s, i + 1)
                if lower and upper:
                    out.append(f"{label} desde {_latex_to_spanish_impl(lower, unknown_out)} hasta {_latex_to_spanish_impl(upper, unknown_out)} de")
                elif lower:
                    out.append(f"{label} sobre {_latex_to_spanish_impl(lower, unknown_out)} de")
                else:
                    out.append(f"{label} de")
                continue

            if cmd == "lim":
                lower = ""
                while i < n and s[i].isspace():
                    i += 1
                if i < n and s[i] == "_":
                    lower, i = _read_group(s, i + 1)
                has_body = bool(s[i:].strip())
                suffix = " de" if has_body else ""
                if lower:
                    out.append(f"el límite cuando {_speak_limit_subscript(lower, unknown_out)}{suffix}")
                else:
                    out.append(f"el límite{suffix}")
                continue

            if cmd in FUNC_NAMES:
                out.append(FUNC_NAMES[cmd] + " de")
                continue

            if cmd in GREEK:
                out.append(GREEK[cmd])
                continue

            ops = {
                "cdot": "por",
                "times": "cruz",
                "pm": "más o menos",
                "mp": "menos o más",
                "ne": "distinto de",
                "neq": "distinto de",
                "le": "menor o igual que",
                "leq": "menor o igual que",
                "ge": "mayor o igual que",
                "geq": "mayor o igual que",
                "ll": "mucho menor que",
                "gg": "mucho mayor que",
                "approx": "aproximadamente igual a",
                "simeq": "aproximadamente igual a",
                "sim": "similar a",
                "cong": "congruente con",
                "equiv": "equivalente a",
                "propto": "proporcional a",
                "to": "tiende a",
                "rightarrow": "tiende a",
                "leftarrow": "desde",
                "leftrightarrow": "en correspondencia con",
                "mapsto": "se asigna a",
                "Rightarrow": "implica que",
                "Longrightarrow": "implica que",
                "implies": "implica que",
                "iff": "si y solo si",
                "Longleftrightarrow": "si y solo si",
                "in": "pertenece a",
                "notin": "no pertenece a",
                "ni": "contiene a",
                "subset": "es subconjunto de",
                "subseteq": "es subconjunto o igual a",
                "supset": "contiene a",
                "supseteq": "contiene o es igual a",
                "cup": "unión",
                "cap": "intersección",
                "setminus": "menos",
                "emptyset": "el conjunto vacío",
                "varnothing": "el conjunto vacío",
                "forall": "para todo",
                "exists": "existe",
                "nexists": "no existe",
                "neg": "no",
                "lnot": "no",
                "land": "y",
                "wedge": "y",
                "lor": "o",
                "vee": "o",
                "perp": "perpendicular a",
                "parallel": "paralelo a",
                "circ": "compuesto con",
                "oplus": "suma directa",
                "otimes": "producto tensorial",
                "dagger": "daga",
                "ast": "estrella",
                "star": "estrella",
                "partial": "derivada parcial",
                "nabla": "gradiente",
                "ldots": "y así sucesivamente",
                "cdots": "y así sucesivamente",
                "dots": "y así sucesivamente",
            }
            if cmd in ops:
                out.append(ops[cmd])
                continue

            if cmd in PURE_FORMAT_COMMANDS:
                continue

            # Comando matemático desconocido: jamás descartarlo silenciosamente cambiando el significado
            if unknown_out is not None:
                unknown_out.append("\\" + cmd)
            continue

        if ch == "^":
            exp, i = _read_group(s, i + 1)
            out.append(_speak_exponent(exp))
            continue

        if ch == "_":
            sub, i = _read_group(s, i + 1)
            out.append(_speak_subscript(sub))
            continue

        if ch == "{":
            grp, i = _read_group(s, i)
            sp = latex_to_natural_spanish(grp)
            if sp:
                out.append(sp)
            continue

        if ch == "}":
            i += 1
            continue

        # Diferenciales dx, dy, dt, du al final de integrales
        m_diff = re.match(r"d([xyztuvrsS])\b", s[i:])
        if m_diff and any("integral" in tok for tok in out):
            out.append(f"respecto a {_speak_symbol(m_diff.group(1), solo=True)}")
            i += len(m_diff.group(0))
            continue

        # Números decimales o enteros
        m_num = re.match(r"\d+(?:\.\d+)?", s[i:])
        if m_num:
            num_tok = m_num.group(0)
            out.append(num_tok.replace(".", " punto ") if "." in num_tok else num_tok)
            i += len(num_tok)
            continue

        # Palabras completas en español o letras variables
        m_word = re.match(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+", s[i:])
        if m_word:
            word = m_word.group(0)
            i += len(word)
            if len(word) == 1:
                # Preservar conjunciones/preposiciones en español introducidas por preprocesadores (ej. "mu y nu", "tiende a")
                if word in ("y", "o", "a", "e") and out and len(out[-1]) > 1 and out[-1].isalpha():
                    out.append(word)
                else:
                    out.append(_speak_symbol(word, solo=True))
            elif word.lower() in FUNC_NAMES:
                out.append(FUNC_NAMES[word.lower()] + " de")
            else:
                out.append(word)
            continue

        sym_ops = {
            "+": "más",
            "-": "menos",
            "−": "menos",
            "=": "igual a",
            "<": "menor que",
            ">": "mayor que",
            "*": "por",
            "·": "por",
            "×": "por",
            "/": "dividido entre",
            "÷": "dividido entre",
            ",": ",",
            ";": ";",
            ":": ":",
            ".": ".",
            "(": "",
            ")": "",
            "[": "",
            "]": "",
            "²": "al cuadrado",
            "³": "al cubo",
            "π": "pi",
        }
        if ch in sym_ops:
            if sym_ops[ch]:
                out.append(sym_ops[ch])
            i += 1
            continue

        i += 1

    text = " ".join(tok for tok in out if tok)
    # Limpieza de puntuación y repeticiones ("de de", "seno de de")
    text = re.sub(r"\bde\s+de\b", "de", text)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def has_forbidden_speech_artifacts(text: str) -> list[str]:
    """Devuelve la lista de patrones prohibidos detectados en speech_text."""
    hits: list[str] = []
    for pattern in FORBIDDEN_SPEECH_PATTERNS:
        m = pattern.search(text)
        if m:
            hits.append(m.group(0))
    return hits


def _verbalize_inline_code(code_token: str, *, context_mode: str = "general", lang: str = "es") -> str:
    """Convierte un fragmento de código en línea (`zip_count`, `.zip`, `N`, `i`) a habla natural sin LaTeX."""
    tok = code_token.strip()
    if not tok:
        return ""
    # Extensiones de archivo (.zip, .rar, .py, .json, .csv)
    if re.fullmatch(r"\.[A-Za-z0-9]{1,6}", tok):
        ext = tok[1:]
        return f"punto {ext}" if lang == "es" else (f"dot {ext}" if lang == "en" else f"point {ext}")
    # Si contiene comandos LaTeX explícitos (\frac, \sqrt, etc.) o símbolos matemáticos Unicode y NO es código, verbalizar matemáticamente
    if context_mode != "code" and ("\\" in tok or any(ch in tok for ch in "∇∂□◻∫∑∏√∞±≈≠≤≥ℏαβγδεζηθλμνξπρστφϕψωΦΨΩΛΣΓΔ")):
        u_map = {
            "∇": " nabla ", "∂": " derivada parcial ", "□": " operador de Alembert ", "◻": " operador de Alembert ",
            "∫": " integral ", "∑": " sumatoria ", "∏": " productoria ", "√": " raíz cuadrada de ",
            "∞": " infinito ", "±": " más o menos ", "≈": " aproximadamente igual a ", "≠": " distinto de ",
            "≤": " menor o igual que ", "≥": " mayor o igual que ", "ℏ": " hache barra ",
            "α": " alfa ", "β": " beta ", "γ": " gamma ", "δ": " delta ", "ε": " épsilon ",
            "ζ": " zeta ", "η": " eta ", "θ": " teta ", "λ": " lamda ", "μ": " mu ", "ν": " nu ",
            "ξ": " ksi ", "π": " pi ", "ρ": " ro ", "σ": " sigma ", "τ": " tau ", "φ": " fi ", "ϕ": " fi ",
            "ψ": " psí ", "ω": " omega ", "Φ": " fi mayúscula ", "Ψ": " psí mayúscula ", "Ω": " omega mayúscula ",
            "Λ": " lamda mayúscula ", "Σ": " sigma mayúscula ", "Γ": " gamma mayúscula ", "Δ": " delta mayúscula ",
        }
        if "\\" in tok:
            return latex_to_natural_spanish(tok)
        sp = tok
        for sym, word in u_map.items():
            if sym in sp:
                sp = sp.replace(sym, word)
        sp = sp.replace("^", " elevado a ").replace("_", " sub ").replace("*", " por ").replace("/", " entre ").replace("=", " igual a ")
        sp = re.sub(r"[{}[\]<>`]", " ", sp)
        return re.sub(r"\s{2,}", " ", sp).strip()
    # Variable sola en programación (evitar que N se lea 'norte' o i como unidad imaginaria)
    if len(tok) == 1 and tok.isalpha():
        if lang == "es":
            code_letters = {"N": "ene", "n": "ene", "i": "i", "j": "jota", "k": "ka", "x": "equis", "y": "ye", "z": "zeta"}
            return code_letters.get(tok, tok)
        return tok
    # Identificadores snake_case / rutas / llamadas de función (os.listdir, zip_count, Path.glob)
    spoken = tok.replace("_", " ").replace("->", " hacia ").replace("==", " igual a ").replace("!=", " distinto de ")
    spoken = re.sub(r"\(\)", "", spoken)
    spoken = re.sub(r"\.", " punto " if lang == "es" else (" dot " if lang == "en" else " point "), spoken)
    spoken = re.sub(r"[{}[\]<>`]", " ", spoken)
    return re.sub(r"\s{2,}", " ", spoken).strip()


def _normalize_scientific_and_contextual_prose(text: str, *, lang: str = "es") -> str:
    """Normalización lingüística contextual (Secciones 7-8):
    - Distingue la variable científica/matemática 'N' ('ene cuerpos', 'ene igual a cinco')
      de la unidad física ('10 N' -> '10 newtons') y del punto cardinal geográfico ('45° N', 'latitud N' -> 'norte').
    - Elimina duplicaciones accidentales de letras griegas producidas por paréntesis redundantes
      ('gamma (\\gamma)' -> 'gamma', 'beta (beta)' -> 'beta') sin alterar repeticiones legítimas.
    - Verbaliza extensiones de archivo (.zip -> 'punto zip') y notación asintótica O(N).
    """
    if lang != "es":
        # En inglés y francés, evitar igualmente duplicaciones accidentales de letras griegas
        greek_alt = r"alpha|beta|gamma|delta|epsilon|theta|lambda|mu|nu|sigma|omega|phi|psi|rho|tau|kappa|zeta|eta|xi"
        s = re.sub(rf"\b({greek_alt})\s*\(\s*\1\s*\)", r"\1", text, flags=re.I)
        s = re.sub(rf"\b({greek_alt})\s+\1\b", r"\1", s, flags=re.I)
        return s

    s = text
    # 1. Contexto geográfico explícito: preservar 'norte' solo si hay indicios cardinales/coordenadas
    s = re.sub(r"(\d+(?:[.,]\d+)?\s*°\s*)N\b", r"\1norte", s)
    s = re.sub(r"\b(latitud|rumbo|direcci[oó]n|hemisferio|polo|coordenada)\s+N\b", r"\1 norte", s, flags=re.I)

    # 2. Unidad física Newtons: número seguido de N (ej. "10 N", "5.5 N")
    s = re.sub(r"(?<=\d)\s+N\b(?![\w-])", " newtons", s)

    # 3. Variable matemática / física / computacional N -> 'ene'
    s = re.sub(r"\bN\s*=\s*(-?\d+(?:[.,]\d+)?)", r"ene igual a \1", s)
    s = re.sub(r"\bN\s*[-–—]\s*(cuerpos?|part[ií]culas?|dimensiones?|masas?|nodos?|elementos?|estados?)\b", r"ene \1", s)
    s = re.sub(r"\bN\s+(cuerpos?|part[ií]culas?|dimensiones?|masas?|archivos|elementos|pasos|iteraciones|veces|nodos|datos|variables|objetos|planetas|estrellas|ecuaciones|t[eé]rminos|canales)\b", r"ene \1", s)
    s = re.sub(r"\b(sistema\s+de|problema\s+de|modelo\s+de|orden|dimensi[oó]n|variable|par[aá]metro|valor|contador|tama[ñn]o|l[ií]mite|cantidad|n[uú]mero|para|hasta|entre|con|de|donde|si|cuando)\s+N\b", r"\1 ene", s, flags=re.I)
    s = re.sub(r"\bN\s+(es\s+igual\s+a|igual\s+a|mayor\s+que|menor\s+que|tiende\s+a)\b", r"ene \1", s, flags=re.I)
    s = re.sub(r"\bO\(\s*N\s*\)", "o de ene", s)
    s = re.sub(r"\bO\(\s*N\s*log\s*N\s*\)", "o de ene logaritmo de ene", s)

    # 4. Extensiones de archivo en prosa (.zip, .fits, .py, .json, .csv)
    s = re.sub(r"(?<!\w)\.([A-Za-z0-9]{2,5})\b", r"punto \1", s)

    # 5. Eliminar duplicaciones accidentales de letras griegas / símbolos (ej. "gamma (gamma)" o "gamma gamma")
    greek_es = r"alfa|beta|gamma|delta|[eé]psilon|zeta|eta|teta|iota|kapa|lambda|mu|nu|xi|pi|ro|sigma|tau|[ií]psilon|fi|ji|psi|omega|hache barra"
    s = re.sub(rf"\b({greek_es})\s*\(\s*\1\s*\)", r"\1", s, flags=re.I)
    s = re.sub(rf"\b({greek_es})(?:\s*,\s*|\s+)\1\b", r"\1", s, flags=re.I)
    return s


def _normalize_programming_prose(text: str, *, lang: str = "es") -> str:
    """Compatibilidad hacia atrás con el normalizador contextual generalizado."""
    return _normalize_scientific_and_contextual_prose(text, lang=lang)


def _protect_currency(text: str, lang: str = "es") -> tuple[str, list[str]]:
    """Convierte montos monetarios reales ($20, $15.50) a texto hablado antes de detectar LaTeX $...$."""
    saved: list[str] = []

    def repl(m: re.Match) -> str:
        num = m.group(1)
        unit = (m.group(2) or "").strip()
        if unit:
            spoken = f"{num} {unit}"
        else:
            spoken = f"{num} dólares" if lang == "es" else (f"{num} dollars" if lang == "en" else f"{num} dollars")
        token = f"CURTOKEN{len(saved)}END"
        saved.append(spoken)
        return token

    return CURRENCY_RE.sub(repl, text), saved


def _restore_currency(text: str, saved: list[str]) -> str:
    for idx, val in enumerate(saved):
        text = text.replace(f"CURTOKEN{idx}END", val)
    return text


def _spoken_for_math_checked(latex_body: str, *, detailed: bool, lang: str, is_display: bool = False) -> str:
    """Convierte LaTeX a voz verificando que no existan comandos desconocidos que alteren el significado."""
    clean_body = (latex_body or "").strip()
    if not clean_body:
        return ""
    if is_display and not detailed and len(clean_body) >= 58:
        if lang == "en":
            return "the mathematical relation displayed on the board"
        if lang == "fr":
            return "la relation mathématique affichée au tableau"
        return "la relación matemática desarrollada en la pizarra"
    if lang == "es":
        spoken, unknown = latex_to_natural_spanish_checked(clean_body)
        if unknown:
            return "la expresión simbólica desplegada en pantalla"
        return spoken
    return re.sub(r"\\[A-Za-z]+|[{}^_]", " ", clean_body).strip()


def _spoken_for_display_math(latex_body: str, *, detailed: bool, lang: str) -> str:
    """Para ecuaciones largas en bloque (ej. métrica de Kerr), evita recitar 40 símbolos en modo natural."""
    return _spoken_for_math_checked(latex_body, detailed=detailed, lang=lang, is_display=True)


def validate_speech_text(
    text: str,
    *,
    context_mode: str = "general",
    lang: str = "es",
    detailed: bool = False,
) -> tuple[str, list[str]]:
    """Valida y reformula speech_text antes de enviarlo al sintetizador.

    - Distingue moneda real ($20) de delimitadores LaTeX ($r_+$, $$...$$).
    - Elimina etiquetas internas de sincronización, Markdown crudo (*, #, ```), y errores técnicos.
    - En modo natural (`detailed=False`), evita recitar ecuaciones tensoriales gigantes símbolo a símbolo.
    - Garantiza cero delimitadores LaTeX ($ sueltos incluidos), comandos TeX ni asteriscos en el canal verbal.
    """
    repaired = unicodedata.normalize("NFC", text or "").strip()
    if not repaired:
        return "", []
    # Eliminar guiones suaves/invisibles y recomponer palabras divididas por salto de línea ("defin-\ní" -> "definí")
    repaired = repaired.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "")
    repaired = re.sub(r"([A-Za-zÀ-ÖØ-öø-ÿ])-\s*[\r\n]+\s*([a-zà-öø-ÿ])", r"\1\2", repaired)

    # 1. Retirar etiquetas internas de canal/sincronización y bloques visuales del laboratorio
    repaired = re.sub(r"<<<(?:VOZ|FIN_VOZ|PIZARRA|FIN_PIZARRA)>>>", " ", repaired, flags=re.I)
    repaired = re.sub(r"\[\[(?:PASO|STEP|EQ|CODE|LAB|HIGHLIGHT|EXPR):[^\]]*\]\]", " ", repaired, flags=re.I)
    repaired = re.sub(r"```seraph-viz[\s\S]*?```", " ", repaired, flags=re.I)
    repaired = re.sub(r"```seraph-viz[\s\S]*$", " ", repaired, flags=re.I)
    # Retirar mensajes técnicos internos si llegaran a filtrarse
    repaired = re.sub(
        r"(?:Internal Server Error|Traceback \(most recent call last\)[\s\S]*$|Unexpected token '[^']*'[^\n]*|HTTP\s+50\d[^\n]*)",
        " ",
        repaired,
        flags=re.I,
    )

    # 2. Retirar bloques de código cercados (el código permanece íntegro en la tarjeta visual)
    has_only_code = bool(re.fullmatch(r"\s*```[\s\S]*?```\s*", repaired))
    if has_only_code:
        repaired = (
            "Tienes el código completo en pantalla." if lang == "es"
            else ("The complete code is shown on screen." if lang == "en" else "Le code complet est affiché à l'écran.")
        )
    else:
        repaired = re.sub(r"```[\s\S]*?```", " ", repaired)
        # Bloque de código sin cerrar en un segmento parcial
        repaired = re.sub(r"```[A-Za-z0-9_+-]*[\s\S]*$", " ", repaired)

    # 3. Código en línea (`...`): contextual, jamás pasar identificadores snake_case por LaTeX
    repaired = re.sub(
        r"`([^`]+)`",
        lambda m: " " + _verbalize_inline_code(m.group(1), context_mode=context_mode, lang=lang) + " ",
        repaired,
    )
    repaired = repaired.replace("`", " ")

    # 4. Proteger cantidades monetarias reales ($20, $15.50) ANTES de interpretar LaTeX $...$
    repaired, saved_currency = _protect_currency(repaired, lang=lang)

    # 5. Traducir bloques matemáticos LaTeX emparejados a lenguaje natural
    repaired = re.sub(
        r"\\\[([\s\S]*?)\\\]",
        lambda m: " " + _spoken_for_display_math(m.group(1), detailed=detailed, lang=lang) + " ",
        repaired,
    )
    repaired = re.sub(
        r"\$\$([\s\S]*?)\$\$",
        lambda m: " " + _spoken_for_display_math(m.group(1), detailed=detailed, lang=lang) + " ",
        repaired,
    )
    if lang == "es":
        repaired = re.sub(r"\\\(([\s\S]*?)\\\)", lambda m: " " + _spoken_for_math_checked(m.group(1), detailed=detailed, lang=lang) + " ", repaired)
        repaired = re.sub(r"(?<!\\)\$([^$\n]+?)\$", lambda m: " " + _spoken_for_math_checked(m.group(1), detailed=detailed, lang=lang) + " ", repaired)
    else:
        repaired = re.sub(
            r"\\\(([\s\S]*?)\\\)|(?<!\\)\$([^$\n]+?)\$",
            lambda m: " " + re.sub(r"\\[A-Za-z]+|[{}^_]", " ", next(g for g in m.groups() if g is not None)) + " ",
            repaired,
        )

    # 6. Reparar cualquier delimitador LaTeX huérfano/sin cerrar (causa raíz de "dólares" en streaming)
    if "$" in repaired or r"\(" in repaired or r"\[" in repaired:
        def _clean_dangling_dollar(m: re.Match) -> str:
            inner = m.group(1).strip()
            if not inner:
                return " "
            if lang == "es" and context_mode != "code":
                return " " + latex_to_natural_spanish(inner) + " "
            return " " + re.sub(r"\\[A-Za-z]+|[{}^_]", " ", inner) + " "

        repaired = re.sub(r"\$\$?", " $ ", repaired)
        # Convertir únicamente tokens matemáticos reales tras '$' suelto (jamás partir palabras acentuadas ES/FR)
        repaired = re.sub(r"\$\s*([A-Za-z0-9\\_^{}+-]{1,40})(?![A-Za-zÀ-ÖØ-öø-ÿ])", _clean_dangling_dollar, repaired)
        repaired = repaired.replace("$", " ")
        repaired = repaired.replace(r"\(", " ").replace(r"\)", " ").replace(r"\[", " ").replace(r"\]", " ")

    # 7. Limpiar encabezados, listas, asteriscos y énfasis Markdown sin destruir el significado
    repaired = re.sub(r"(?m)^\s*#{1,6}\s+", "", repaired)
    repaired = re.sub(r"(?m)^\s*[-*•]\s+", "", repaired)
    repaired = re.sub(r"(?m)^\s*>\s?", "", repaired)
    repaired = re.sub(r"\*\*([^*]+)\*\*", r"\1", repaired)
    repaired = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)", r"\1", repaired)
    # Asterisco suelto restante (ej. "*Horizonte de Eventos" de un bullet truncado)
    repaired = re.sub(r"(?:^|(?<=[\s(\[:]))\*(?=[A-Za-zÁÉÍÓÚáéíóúÑñ0-9(])", "", repaired)
    repaired = re.sub(r"(?<!\w)\*(?!\w)", " ", repaired)
    # Quitar numeración mecánica de títulos de apartado al inicio de línea (ej. "3. Superficies Características\n")
    repaired = re.sub(r"(?m)^\s*\d+\.\s+(?=[A-ZÁÉÍÓÚÑ][^\n]{2,65}$)", "", repaired)
    # Quitar separadores horizontales Markdown (---, ***)
    repaired = re.sub(r"(?m)^\s*[-_*]{3,}\s*$", " ", repaired)

    # 8. Normalización lingüística contextual para ciencia, matemáticas, símbolos griegos y programación
    repaired = _normalize_scientific_and_contextual_prose(repaired, lang=lang)
    if lang == "es" and context_mode != "code":
        from .scientific_normalizer import normalize_scientific_spanish
        repaired = normalize_scientific_spanish(repaired, context=context_mode)

    # 9. Reformulación selectiva si persiste algún artefacto prohibido
    if has_forbidden_speech_artifacts(repaired):
        repaired = re.sub(r"\b(?:empezar|finalizar)\s+(?:fracci[oó]n|ra[ií]z(?:\s+cuadrada)?)\b", "", repaired, flags=re.I)
        repaired = re.sub(r"\b(?:l[ií]nea\s+base|diagonal\s+inversa|barra\s+invertida|gu[ií]on\s+bajo)\b", "", repaired, flags=re.I)
        if lang == "es" and context_mode != "code" and re.search(r"\\[A-Za-z]+|[_^{}]", repaired):
            repaired = re.sub(
                r"(?:\\[A-Za-z]+(?:\{[^{}]*\})*|[A-Za-z0-9]+(?:[_^](?:\{[^{}]*\}|[A-Za-z0-9+-]))+)",
                lambda m: " " + latex_to_natural_spanish(m.group(0)) + " ",
                repaired,
            )
        repaired = re.sub(r"\b(?:d?frac|tfrac)\b", "fracción" if lang == "es" else "fraction", repaired, flags=re.I)
        repaired = re.sub(r"\bsqrt\b", "raíz cuadrada" if lang == "es" else "square root", repaired, flags=re.I)
        repaired = re.sub(r"\\[A-Za-z]+", " ", repaired)
        repaired = re.sub(r"[\\{}^_*$`]+", " ", repaired)

    # 10. Restaurar cantidades monetarias protegidas
    repaired = _restore_currency(repaired, saved_currency)
    # Limpiar paréntesis vacíos o espacios redundantes
    repaired = re.sub(r"\(\s*\)", "", repaired)
    repaired = re.sub(r"\s+([,.;:!?])", r"\1", repaired)
    repaired = re.sub(r"\s{2,}", " ", repaired).strip()
    remaining = has_forbidden_speech_artifacts(repaired)
    return repaired, remaining


def reformulate_speech_segment(
    segment: str,
    *,
    context_mode: str = "general",
    lang: str = "es",
    detailed: bool = False,
) -> tuple[str, bool]:
    """Valida un segmento individual antes de TTS; si detecta artefactos prohibidos, reformula solo ese segmento.

    Retorna `(texto_limpio, fue_reformulado)`.
    """
    raw = (segment or "").strip()
    if not raw:
        return "", False
    cleaned, remaining = validate_speech_text(raw, context_mode=context_mode, lang=lang, detailed=detailed)
    reformed = cleaned != raw
    if remaining:
        # Última red de seguridad: limpiar explícitamente los artefactos remanentes sin perder la idea del segmento
        safe = re.sub(r"\\[A-Za-z()[\]{}]+", " ", cleaned)
        safe = re.sub(r"[$*`\\{}^_]+", " ", safe)
        safe = re.sub(r"\b(?:d?frac|tfrac|sqrt|partial|nabla|cdot|times|mathbf|mathrm|mathbb|vec|left|right|langle|rangle|oint|iint|iiint|begin|end)\b", " ", safe, flags=re.I)
        safe = re.sub(r"\s+([,.;:!?])", r"\1", safe)
        safe = re.sub(r"\s{2,}", " ", safe).strip()
        return safe, True
    return cleaned, reformed
