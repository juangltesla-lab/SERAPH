/**
 * Renderizador unificado y seguro de Markdown + KaTeX MathML + SVG.
 * Garantiza cero delimitadores Markdown crudos (**, ##, `) y cero LaTeX sin renderizar
 * en títulos, definiciones, símbolos, ecuaciones, tablas, demostraciones y tarjetas guardadas.
 */

const _LATEX_UNICODE_MAP = [
  [/\\alpha(?![a-zA-Z])/g, "α"], [/\\beta(?![a-zA-Z])/g, "β"], [/\\gamma(?![a-zA-Z])/g, "γ"], [/\\Gamma(?![a-zA-Z])/g, "Γ"],
  [/\\delta(?![a-zA-Z])/g, "δ"], [/\\Delta(?![a-zA-Z])/g, "Δ"], [/\\varepsilon(?![a-zA-Z])|\\epsilon(?![a-zA-Z])/g, "ε"],
  [/\\zeta(?![a-zA-Z])/g, "ζ"], [/\\eta(?![a-zA-Z])/g, "η"], [/\\vartheta(?![a-zA-Z])|\\theta(?![a-zA-Z])/g, "θ"], [/\\Theta(?![a-zA-Z])/g, "Θ"],
  [/\\kappa(?![a-zA-Z])/g, "κ"], [/\\lambda(?![a-zA-Z])/g, "λ"], [/\\Lambda(?![a-zA-Z])/g, "Λ"], [/\\mu(?![a-zA-Z])/g, "μ"],
  [/\\nu(?![a-zA-Z])/g, "ν"], [/\\xi(?![a-zA-Z])/g, "ξ"], [/\\pi(?![a-zA-Z])/g, "π"], [/\\Pi(?![a-zA-Z])/g, "Π"],
  [/\\rho(?![a-zA-Z])/g, "ρ"], [/\\sigma(?![a-zA-Z])/g, "σ"], [/\\Sigma(?![a-zA-Z])/g, "Σ"], [/\\tau(?![a-zA-Z])/g, "τ"],
  [/\\varphi(?![a-zA-Z])|\\phi(?![a-zA-Z])/g, "φ"], [/\\Phi(?![a-zA-Z])/g, "Φ"], [/\\chi(?![a-zA-Z])/g, "χ"],
  [/\\psi(?![a-zA-Z])/g, "ψ"], [/\\Psi(?![a-zA-Z])/g, "Ψ"], [/\\omega(?![a-zA-Z])/g, "ω"], [/\\Omega(?![a-zA-Z])/g, "Ω"],
  [/\\partial(?![a-zA-Z])/g, "∂"], [/\\nabla(?![a-zA-Z])/g, "∇"], [/\\infty(?![a-zA-Z])/g, "∞"], [/\\hbar(?![a-zA-Z])/g, "ℏ"],
  [/\\cdot(?![a-zA-Z])/g, "·"], [/\\times(?![a-zA-Z])/g, "×"], [/\\pm(?![a-zA-Z])/g, "±"], [/\\mp(?![a-zA-Z])/g, "∓"],
  [/\\leq(?![a-zA-Z])|\\le(?![a-zA-Z])/g, "≤"], [/\\geq(?![a-zA-Z])|\\ge(?![a-zA-Z])/g, "≥"], [/\\neq(?![a-zA-Z])|\\ne(?![a-zA-Z])/g, "≠"],
  [/\\approx(?![a-zA-Z])/g, "≈"], [/\\equiv(?![a-zA-Z])/g, "≡"], [/\\propto(?![a-zA-Z])/g, "∝"],
  [/\\to(?![a-zA-Z])|\\rightarrow(?![a-zA-Z])/g, "→"], [/\\Rightarrow(?![a-zA-Z])/g, "⇒"], [/\\Leftrightarrow(?![a-zA-Z])/g, "⇔"],
  [/\\in(?![a-zA-Z])/g, "∈"], [/\\forall(?![a-zA-Z])/g, "∀"], [/\\exists(?![a-zA-Z])/g, "∃"],
  [/\\int(?![a-zA-Z])/g, "∫"], [/\\iint(?![a-zA-Z])/g, "∬"], [/\\iiint(?![a-zA-Z])/g, "∭"], [/\\oint(?![a-zA-Z])/g, "∮"],
  [/\\sum(?![a-zA-Z])/g, "∑"], [/\\prod(?![a-zA-Z])/g, "∏"], [/\\sqrt(?![a-zA-Z])/g, "√"],
  [/\\quad(?![a-zA-Z])|\\qquad(?![a-zA-Z])|\\;|\\,|\\:/g, " "],
];

export function formatReadableMathFallback(rawLatex) {
  let s = String(rawLatex || "").trim();
  // Quitar delimitadores externos $$, $, \[, \], \(, \)
  s = s.replace(/^(\$\$|\\\[|\\\()/, "").replace(/(\$\$|\\\]|\\\))$/, "").trim();
  if (s.startsWith("$") && s.endsWith("$") && s.length >= 2) s = s.slice(1, -1).trim();
  // Entornos multilínea / matrices legibles sin comandos crudos
  s = s.replace(/\\begin\{(?:p|b|v|V)?matrix\}/g, "[ ").replace(/\\end\{(?:p|b|v|V)?matrix\}/g, " ]");
  s = s.replace(/\\begin\{(?:aligned|align\*?|equation\*?|cases)\}/g, "").replace(/\\end\{(?:aligned|align\*?|equation\*?|cases)\}/g, "");
  s = s.replace(/\\\\(?![a-zA-Z])/g, " ; ").replace(/&/g, " ");
  // Envoltorios de fuente/texto/tamaño
  s = s.replace(/\\(?:left|right|big|Big|bigg|Bigg)\b/g, "");
  s = s.replace(/\\(?:mathcal|mathbf|mathrm|mathbb|text|operatorname|hat|bar|tilde|vec|dot|ddot)\{([^{}]+)\}/g, "$1");
  // Fracciones simples y anidadas (hasta 3 pasadas)
  for (let pass = 0; pass < 3; pass++) {
    s = s.replace(/\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}/g, "($1)/($2)");
  }
  for (const [rx, uni] of _LATEX_UNICODE_MAP) s = s.replace(rx, uni);
  // Limpiar llaves sobrantes y comandos residuales
  s = s.replace(/\\([a-zA-Z]+)/g, "$1");
  s = s.replace(/[{}]/g, "");
  return s.replace(/\s{2,}/g, " ").trim();
}

const _INLINE_LATEX_RE = /(\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|\$\$[\s\S]*?\$\$|\$(?![\s$])[^$\n]+?(?<![\s\\])\$|\\(?:d|t)?frac\{[^{}]+\}\{[^{}]+\}|\\sqrt\{[^{}]+\}|\\(?:alpha|beta|gamma|Gamma|delta|Delta|varepsilon|epsilon|theta|Theta|lambda|Lambda|mu|nu|pi|Pi|rho|sigma|Sigma|tau|varphi|phi|Phi|psi|Psi|omega|Omega|partial|nabla|infty|hbar|cdot|times|pm|leq|le|geq|ge|neq|ne|approx|equiv|to|rightarrow|Rightarrow|int|sum|prod)\b)/g;

/**
 * Limpia delimitadores Markdown/LaTeX para contextos de texto plano estricto (<option>, title="", badges).
 * Garantiza cero `$`, `$$`, `\(`, `\[`, `\frac` o `**` crudos en títulos o etiquetas planas.
 */
export function sanitizePlainCardText(raw) {
  let s = String(raw ?? "").trim();
  if (!s) return "";
  s = s.replace(_INLINE_LATEX_RE, (tok) => formatReadableMathFallback(tok));
  s = s.replace(/\*\*([^*\n]+?)\*\*/g, "$1");
  s = s.replace(/(?<!\*)\*([^*\n]+?)\*(?!\*)/g, "$1");
  s = s.replace(/`([^`\n]+?)`/g, "$1");
  s = s.replace(/^#{1,6}\s+/gm, "");
  s = s.replace(/\*\*/g, "");
  return s.replace(/\s{2,}/g, " ").trim();
}

export function appendSafeMathML(container, mathml, fallbackText = "") {
  if (mathml) {
    const xml = new DOMParser().parseFromString(mathml, "application/xml");
    const root = xml.documentElement;
    if (root && root.localName === "math" && root.namespaceURI === "http://www.w3.org/1998/Math/MathML") {
      container.append(document.importNode(root, true));
      return true;
    }
  }
  if (fallbackText) {
    const clean = formatReadableMathFallback(fallbackText);
    const span = document.createElement("span");
    span.className = "math-readable-fallback";
    // Renderizar superíndices y subíndices en HTML real (sin ^ ni _ crudos)
    const tokenRe = /(\^[A-Za-z0-9α-ωΑ-Ω+\-]+|_[A-Za-z0-9α-ωΑ-Ω+\-]+)/g;
    let last = 0;
    for (const m of clean.matchAll(tokenRe)) {
      if (m.index > last) span.append(document.createTextNode(clean.slice(last, m.index)));
      const tok = m[0];
      const tag = tok.startsWith("^") ? "sup" : "sub";
      const elSub = document.createElement(tag);
      elSub.textContent = tok.slice(1);
      span.append(elSub);
      last = m.index + tok.length;
    }
    if (last < clean.length) span.append(document.createTextNode(clean.slice(last)));
    container.append(span);
  }
  return false;
}

export function appendSafeSvg(container, svgText) {
  if (!svgText) return false;
  const normalized = svgText.includes("xmlns=")
    ? svgText
    : svgText.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"');
  const doc = new DOMParser().parseFromString(normalized, "image/svg+xml");
  const root = doc.documentElement;
  if (root && root.localName === "svg" && root.namespaceURI === "http://www.w3.org/2000/svg") {
    for (const bad of root.querySelectorAll("script, foreignObject")) bad.remove();
    container.append(document.importNode(root, true));
    return true;
  }
  return false;
}

export function appendInlineMarkdown(parent, text) {
  // Tokenizar LaTeX residual (\(...\), \[...\], $$...$$, $...$, \frac, griegas), enlaces, negrita, cursiva y código
  const pattern = /(\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|\$\$[\s\S]*?\$\$|\$(?![\s$])[^$\n]+?(?<![\s\\])\$|\\(?:d|t)?frac\{[^{}]+\}\{[^{}]+\}|\\sqrt\{[^{}]+\}|\\(?:alpha|beta|gamma|Gamma|delta|Delta|varepsilon|epsilon|theta|Theta|lambda|Lambda|mu|nu|pi|Pi|rho|sigma|Sigma|tau|varphi|phi|Phi|psi|Psi|omega|Omega|partial|nabla|infty|hbar|cdot|times|pm|leq|le|geq|ge|neq|ne|approx|equiv|to|rightarrow|Rightarrow|int|sum|prod)\b|\[[^\]\n]+\]\(https?:\/\/[^\s)]+\)|\*\*[^*\n]+?\*\*|`[^`\n]+?`|\*[^*\n]+?\*)/g;
  const cleanSrc = String(text ?? "");
  let last = 0;
  for (const match of cleanSrc.matchAll(pattern)) {
    if (match.index > last) {
      parent.append(document.createTextNode(cleanSrc.slice(last, match.index).replace(/\*\*/g, "")));
    }
    const token = match[0];
    if (
      token.startsWith("\\(") || token.startsWith("\\[") || token.startsWith("$$") ||
      (token.startsWith("$") && token.endsWith("$")) || token.startsWith("\\")
    ) {
      const mSpan = document.createElement("span");
      mSpan.className = "math-inline";
      appendSafeMathML(mSpan, "", token);
      parent.append(mSpan);
    } else if (token.startsWith("[") && token.includes("](") && token.endsWith(")")) {
      const mLink = token.match(/^\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)$/);
      if (mLink) {
        try {
          const parsedUrl = new URL(mLink[2]);
          if (parsedUrl.protocol === "http:" || parsedUrl.protocol === "https:") {
            const a = document.createElement("a");
            a.className = "md-link";
            a.href = parsedUrl.href;
            a.target = "_blank";
            a.rel = "noopener noreferrer";
            a.textContent = sanitizePlainCardText(mLink[1]);
            parent.append(a);
          } else {
            parent.append(document.createTextNode(sanitizePlainCardText(mLink[1])));
          }
        } catch {
          parent.append(document.createTextNode(sanitizePlainCardText(mLink[1])));
        }
      } else {
        parent.append(document.createTextNode(token));
      }
    } else if (token.startsWith("**") && token.endsWith("**")) {
      const strong = document.createElement("strong");
      appendInlineMarkdown(strong, token.slice(2, -2));
      parent.append(strong);
    } else if (token.startsWith("`") && token.endsWith("`")) {
      const code = document.createElement("code");
      code.className = "inline-code";
      code.textContent = token.slice(1, -1);
      parent.append(code);
    } else if (token.startsWith("*") && token.endsWith("*")) {
      const em = document.createElement("em");
      appendInlineMarkdown(em, token.slice(1, -1));
      parent.append(em);
    }
    last = match.index + token.length;
  }
  if (last < cleanSrc.length) {
    parent.append(document.createTextNode(cleanSrc.slice(last).replace(/\*\*/g, "")));
  }
}

function renderMarkdownSegment(container, rawText) {
  const lines = rawText.replace(/\r\n/g, "\n").split("\n");
  let listEl = null;
  let listTag = null;
  let tableRows = [];

  const flushList = () => {
    if (listEl) {
      container.append(listEl);
      listEl = null;
      listTag = null;
    }
  };

  const flushTable = () => {
    if (!tableRows.length) return;
    const wrap = document.createElement("div");
    wrap.className = "md-table-wrap";
    const table = document.createElement("table");
    table.className = "md-table";
    tableRows.forEach((cells, rIdx) => {
      if (rIdx === 1 && cells.every((c) => /^:?-{2,}:?$/.test(c.trim()))) return;
      const tr = document.createElement("tr");
      cells.forEach((cell) => {
        const td = document.createElement(rIdx === 0 ? "th" : "td");
        appendInlineMarkdown(td, cell.trim());
        tr.append(td);
      });
      table.append(tr);
    });
    wrap.append(table);
    container.append(wrap);
    tableRows = [];
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const trimmed = line.trim();
    if (!trimmed) {
      flushList();
      flushTable();
      continue;
    }

    // Tabla Markdown
    if (trimmed.startsWith("|") && trimmed.endsWith("|") && trimmed.includes("|")) {
      flushList();
      const cells = trimmed.slice(1, -1).split("|");
      tableRows.push(cells);
      continue;
    }
    flushTable();

    // Encabezado Markdown (# .. ######)
    const hMatch = trimmed.match(/^(#{1,6})\s+(.+)$/);
    if (hMatch) {
      flushList();
      const h = document.createElement("h4");
      h.className = "md-heading";
      appendInlineMarkdown(h, hMatch[2]);
      container.append(h);
      continue;
    }

    // Lista con viñetas
    const ulMatch = trimmed.match(/^[-•*]\s+(.+)$/);
    if (ulMatch) {
      if (listTag !== "ul") {
        flushList();
        listEl = document.createElement("ul");
        listEl.className = "md-list";
        listTag = "ul";
      }
      const li = document.createElement("li");
      appendInlineMarkdown(li, ulMatch[1]);
      listEl.append(li);
      continue;
    }

    // Lista numerada
    const olMatch = trimmed.match(/^\d+[.)]\s+(.+)$/);
    if (olMatch) {
      if (listTag !== "ol") {
        flushList();
        listEl = document.createElement("ol");
        listEl.className = "md-list";
        listTag = "ol";
      }
      const li = document.createElement("li");
      appendInlineMarkdown(li, olMatch[1]);
      listEl.append(li);
      continue;
    }

    flushList();
    const p = document.createElement("p");
    p.className = "md-para";
    appendInlineMarkdown(p, trimmed);
    container.append(p);
  }
  flushList();
  flushTable();
}

const CODE_KEYWORDS = new Set([
  "def", "class", "return", "if", "elif", "else", "for", "while", "in", "import", "from", "as",
  "try", "except", "finally", "with", "yield", "async", "await", "pass", "break", "continue",
  "True", "False", "None", "and", "or", "not", "is", "lambda", "const", "let", "var", "function",
  "export", "default", "new", "int", "float", "double", "void", "struct", "public", "private",
]);

function renderHighlightedCode(codeEl, rawCode) {
  const tokenRe = /(#[^\n]*|\/\/[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b)/g;
  const lines = rawCode.split("\n");
  lines.forEach((lineText, idx) => {
    const lineSpan = document.createElement("span");
    lineSpan.className = "code-line";
    lineSpan.dataset.line = String(idx + 1);
    let last = 0;
    for (const m of lineText.matchAll(tokenRe)) {
      if (m.index > last) lineSpan.append(document.createTextNode(lineText.slice(last, m.index)));
      const tok = m[0];
      const span = document.createElement("span");
      if (tok.startsWith("#") || tok.startsWith("//")) span.className = "tok-com";
      else if (tok.startsWith('"') || tok.startsWith("'")) span.className = "tok-str";
      else if (/^\d/.test(tok)) span.className = "tok-num";
      else if (CODE_KEYWORDS.has(tok)) span.className = "tok-kw";
      else {
        lineSpan.append(document.createTextNode(tok));
        last = m.index + tok.length;
        continue;
      }
      span.textContent = tok;
      lineSpan.append(span);
      last = m.index + tok.length;
    }
    if (last < lineText.length) lineSpan.append(document.createTextNode(lineText.slice(last)));
    if (idx < lines.length - 1) lineSpan.append(document.createTextNode("\n"));
    codeEl.append(lineSpan);
  });
}

function buildCodeBlockWidget(fencedText) {
  const langMatch = fencedText.match(/^```([a-zA-Z0-9_+-]*)\n?/);
  const lang = (langMatch && langMatch[1]) ? langMatch[1] : "código";
  const body = fencedText.replace(/^```[a-zA-Z0-9_+-]*\n?/, "").replace(/\n?```$/, "");

  const wrap = document.createElement("div");
  wrap.className = "code-card";
  const head = document.createElement("div");
  head.className = "code-card-head";
  const badge = document.createElement("span");
  badge.className = "code-lang";
  badge.textContent = lang;
  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "code-copy-btn";
  copyBtn.textContent = "Copiar";
  copyBtn.onclick = async () => {
    try {
      await navigator.clipboard.writeText(body);
      copyBtn.textContent = "Copiado ✓";
      setTimeout(() => { copyBtn.textContent = "Copiar"; }, 1800);
    } catch {
      copyBtn.textContent = "Error";
    }
  };
  head.append(badge, copyBtn);

  const pre = document.createElement("pre");
  pre.className = "code-block";
  const codeEl = document.createElement("code");
  renderHighlightedCode(codeEl, body);
  pre.append(codeEl);
  wrap.append(head, pre);
  return wrap;
}

/**
 * Renderiza un paso/respuesta con partes mixtas de texto Markdown, código y fórmulas MathML.
 * Evita recortar ecuaciones pequeñas con contenedores de scroll y añade botón "Ampliar" para bloques largos.
 */
export function renderRichMath(target, result, { onExpandEquation } = {}) {
  const body = document.createElement("div");
  body.className = "rich-body";
  const parts = result.parts || [];

  let currentInlineHost = null;
  let openItalic = false;
  let openBold = false;

  const isBlockStart = (s) => /^(\s*[-•*]\s+|\s*#{1,6}\s+|\s*\d+[.)]\s+|\s*\|)/.test(s);

  const ensureInlineHost = () => {
    if (!currentInlineHost) {
      currentInlineHost = document.createElement("p");
      currentInlineHost.className = "md-para";
      body.append(currentInlineHost);
    }
    return currentInlineHost;
  };

  const appendStyledInline = (host, rawStr) => {
    let s = rawStr;
    // Manejar negrita (**...**) que cruza fórmulas matemáticas en línea (p. ej. "**El escalar \(R\)**")
    if (!openBold) {
      const idxB = s.indexOf("**");
      if (idxB >= 0 && s.indexOf("**", idxB + 2) < 0) {
        const before = s.slice(0, idxB);
        if (before) appendInlineMarkdown(host, before);
        s = s.slice(idxB + 2);
        openBold = true;
      }
    }
    if (openBold) {
      const closeB = s.indexOf("**");
      if (closeB >= 0) {
        const strong = document.createElement("strong");
        appendInlineMarkdown(strong, s.slice(0, closeB));
        host.append(strong);
        openBold = false;
        const rest = s.slice(closeB + 2);
        if (rest) appendInlineMarkdown(host, rest);
      } else {
        const strong = document.createElement("strong");
        appendInlineMarkdown(strong, s);
        host.append(strong);
      }
      return;
    }
    // Manejar cursiva (*...*) que cruza fórmulas matemáticas en línea (p. ej. "*Aquí ... \(A\) ... \(t^2\).*")
    if (!openItalic && /^\*(?!\*)([^*\n]+)$/.test(s.trimStart())) {
      const idx = s.indexOf("*");
      const before = s.slice(0, idx);
      if (before) appendInlineMarkdown(host, before);
      s = s.slice(idx + 1);
      openItalic = true;
    }
    if (openItalic) {
      const closeIdx = s.search(/(?<!\*)\*(?!\*)/);
      if (closeIdx >= 0) {
        const em = document.createElement("em");
        appendInlineMarkdown(em, s.slice(0, closeIdx));
        host.append(em);
        openItalic = false;
        const rest = s.slice(closeIdx + 1);
        if (rest) appendInlineMarkdown(host, rest);
      } else {
        const em = document.createElement("em");
        appendInlineMarkdown(em, s);
        host.append(em);
      }
      return;
    }
    appendInlineMarkdown(host, s);
  };

  for (const part of parts) {
    if (part.text !== undefined) {
      const txt = part.text;
      if (txt.startsWith("```") && txt.endsWith("```")) {
        currentInlineHost = null;
        openItalic = false;
        body.append(buildCodeBlockWidget(txt));
        continue;
      }
      // Soportar bloques desplegables seguros <details><summary>...</summary>...</details> para álgebra auxiliar
      const detMatch = txt.match(/<details>\s*<summary>([\s\S]*?)<\/summary>([\s\S]*?)<\/details>/i);
      if (detMatch) {
        currentInlineHost = null;
        openItalic = false;
        const before = txt.slice(0, detMatch.index).trim();
        if (before) renderMarkdownSegment(body, before);
        const det = document.createElement("details");
        det.className = "algebra-drawer";
        const sum = document.createElement("summary");
        sum.textContent = detMatch[1].trim() || "Desarrollo algebraico auxiliar";
        det.append(sum);
        const inner = document.createElement("div");
        inner.className = "algebra-drawer-body";
        renderMarkdownSegment(inner, detMatch[2].trim());
        det.append(inner);
        body.append(det);
        const after = txt.slice(detMatch.index + detMatch[0].length).trim();
        if (after) renderMarkdownSegment(body, after);
        continue;
      }
      // Si contiene saltos de línea, encabezados, listas reales (con espacio tras -, *, •) o tablas, renderizar por bloques
      if (txt.includes("\n") || isBlockStart(txt)) {
        const blocks = txt.split(/\n{2,}/);
        blocks.forEach((blk, idx) => {
          const isTrailingInline = idx === blocks.length - 1 && !txt.endsWith("\n") && !isBlockStart(blk.trim());
          if (idx === 0 && currentInlineHost && !isBlockStart(blk.trim())) {
            appendStyledInline(currentInlineHost, blk);
            if (blocks.length > 1) {
              currentInlineHost = null;
              openItalic = false;
            }
          } else if (isTrailingInline && !blk.includes("\n")) {
            currentInlineHost = document.createElement("p");
            currentInlineHost.className = "md-para";
            openItalic = false;
            appendStyledInline(currentInlineHost, blk);
            body.append(currentInlineHost);
          } else {
            currentInlineHost = null;
            openItalic = false;
            renderMarkdownSegment(body, blk);
          }
        });
      } else {
        appendStyledInline(ensureInlineHost(), txt);
      }
      continue;
    }

    // Fórmula matemática (bloque o en línea) con ID estable y scroll horizontal localizado (jamás recortada a 800×480)
    if (part.block) {
      currentInlineHost = null;
      openItalic = false;
      const eqWrap = document.createElement("div");
      eqWrap.className = "math-display-wrap";
      if (part.eq_id) eqWrap.dataset.eqId = part.eq_id;
      if (part.latex) eqWrap.dataset.latex = part.latex;
      const viewport = document.createElement("div");
      viewport.className = "math-scroll-viewport";
      const eqSpan = document.createElement("div");
      eqSpan.className = "math-block";
      appendSafeMathML(eqSpan, part.mathml, part.source);
      viewport.append(eqSpan);
      eqWrap.append(viewport);

      const eqTools = document.createElement("div");
      eqTools.className = "eq-tools";
      const zoomBtn = document.createElement("button");
      zoomBtn.type = "button";
      zoomBtn.className = "eq-expand-btn";
      zoomBtn.textContent = "Zoom";
      zoomBtn.onclick = () => {
        const zoomed = eqWrap.classList.toggle("is-zoomed");
        zoomBtn.textContent = zoomed ? "Normal" : "Zoom";
      };
      eqTools.append(zoomBtn);
      if (onExpandEquation && (part.latex || "").length > 26) {
        const expandBtn = document.createElement("button");
        expandBtn.type = "button";
        expandBtn.className = "eq-expand-btn";
        expandBtn.textContent = "Ampliar";
        expandBtn.onclick = () => onExpandEquation(part);
        eqTools.append(expandBtn);
      }
      eqWrap.append(eqTools);
      body.append(eqWrap);
    } else {
      const span = document.createElement("span");
      span.className = "math-inline";
      appendSafeMathML(span, part.mathml, part.source);
      ensureInlineHost().append(span);
    }
  }

  target.append(body);

  if (result.warning) {
    const msg = document.createElement("small");
    msg.className = "error";
    msg.textContent = result.warning;
    target.append(msg);
  }
}

const _universalMathCache = new Map();

export async function renderUniversalMath(container, latex, { block = false, fallbackText = "" } = {}) {
  const lx = String(latex || "").trim();
  if (!lx) return false;
  if (_universalMathCache.has(lx)) {
    return appendSafeMathML(container, _universalMathCache.get(lx), fallbackText || lx);
  }
  try {
    const resp = await fetch("/api/math/render", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ formulas: [{ latex: lx, block }] }),
    });
    if (resp.ok) {
      const data = await resp.json();
      const first = data?.results?.[0];
      if (first?.valid && first?.mathml) {
        _universalMathCache.set(lx, first.mathml);
        return appendSafeMathML(container, first.mathml, fallbackText || lx);
      }
    }
  } catch {}
  return appendSafeMathML(container, "", fallbackText || lx);
}

/**
 * Renderizador universal con tipos explícitos (`text` | `math` | `code` | `pseudocode`)
 * para evitar cualquier LaTeX crudo en historial, memoria, definiciones, tarjetas y laboratorio.
 */
export async function renderUniversalContent(container, rawText, { contentType = "auto" } = {}) {
  const txt = String(rawText || "");
  if (!txt.trim()) return;
  if (contentType === "code" || contentType === "pseudocode") {
    const fence = txt.startsWith("```") ? txt : `\`\`\`${contentType === "pseudocode" ? "pseudocódigo" : "código"}\n${txt}\n\`\`\``;
    container.append(buildCodeBlockWidget(fence));
    return;
  }
  if (contentType === "math") {
    const wrap = document.createElement("div");
    wrap.className = "math-scroll-viewport";
    await renderUniversalMath(wrap, txt, { block: true, fallbackText: txt });
    container.append(wrap);
    return;
  }
  // Detectar fórmulas LaTeX inline/bloque y entornos multilínea (\begin{aligned}, \begin{pmatrix}, etc.)
  const mathTokenRe = /(\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|\$\$[\s\S]*?\$\$|\\begin\{(?:aligned|align\*?|pmatrix|bmatrix|vmatrix|matrix|cases|equation\*?)\}[\s\S]*?\\end\{(?:aligned|align\*?|pmatrix|bmatrix|vmatrix|matrix|cases|equation\*?)\}|\$(?![\s$])[^$\n]+?(?<![\s\\])\$)/g;
  if (!mathTokenRe.test(txt)) {
    renderMarkdownSegment(container, txt);
    return;
  }
  mathTokenRe.lastIndex = 0;
  const parts = [];
  const formulas = [];
  let last = 0;
  for (const m of txt.matchAll(mathTokenRe)) {
    if (m.index > last) parts.push({ text: txt.slice(last, m.index) });
    const tok = m[0];
    const isEnv = tok.startsWith("\\begin{");
    const block = isEnv || tok.startsWith("\\[") || tok.startsWith("$$");
    const lx = isEnv ? tok : tok.slice(tok.startsWith("$") && !block ? 1 : 2, -(tok.startsWith("$") && !block ? 1 : 2));
    const item = { source: tok, latex: lx, block, mathml: _universalMathCache.get(lx) || "" };
    parts.push(item);
    if (!item.mathml) formulas.push(item);
    last = m.index + tok.length;
  }
  if (last < txt.length) parts.push({ text: txt.slice(last) });

  if (formulas.length) {
    try {
      const resp = await fetch("/api/math/render", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({ formulas: formulas.map((f) => ({ latex: f.latex, block: f.block })) }),
      });
      if (resp.ok) {
        const data = await resp.json();
        (data?.results || []).forEach((res, idx) => {
          if (res?.valid && res?.mathml) {
            formulas[idx].mathml = res.mathml;
            _universalMathCache.set(formulas[idx].latex, res.mathml);
          }
        });
      }
    } catch {}
  }
  renderRichMath(container, { parts });
}

export function renderDefinitionSymbol(container, def) {
  if (def.symbol_mathml) {
    const span = document.createElement("span");
    span.className = "def-symbol-math";
    if (appendSafeMathML(span, def.symbol_mathml)) {
      container.append(span);
      return;
    }
  }
  // Limpiar cualquier backslash visual si no llegó MathML (fallback legible)
  const clean = (def.symbol || "")
    .replace(/\\mathbf\{([^}]+)\}/g, "$1")
    .replace(/\\vec\{([^}]+)\}/g, "$1")
    .replace(/\\mu_0/g, "μ₀")
    .replace(/\\varepsilon_0/g, "ε₀")
    .replace(/\\partial/g, "∂")
    .replace(/\\theta/g, "θ")
    .replace(/\\times/g, "×");
  const code = document.createElement("span");
  code.className = "def-symbol-text";
  code.textContent = clean;
  container.append(code);
}
