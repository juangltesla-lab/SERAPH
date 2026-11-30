/**
 * SERAPH — Motor de renderizado matemático KaTeX + interpretación semántica Speech Rule Engine (SRE).
 *
 * Modos de ejecución:
 * - Batch stdin/stdout (compatibilidad): `node app/math.cjs` recibe JSON array de `{latex, block, locale}`.
 * - Worker persistente NDJSON (baja latencia para PC y Raspberry Pi 5): `node app/math.cjs --worker`
 *   recibe una línea JSON `{"id": ..., "formulas": [...]}` y responde una línea JSON `{"id": ..., "results": [...]}`.
 *
 * Devuelve por cada fórmula:
 * - `mathml`: MathML exacto generado por KaTeX (preserva la presentación visual).
 * - `valid`: booleano de parseo KaTeX.
 * - `speech`: lectura semántica generada por Speech Rule Engine (SRE) en el idioma solicitado (default `es`).
 * - `sre_ok`: booleano indicando si SRE generó la lectura semántica.
 * - `complexity`: métricas estructurales del árbol MathML para elegir entre Modo Natural y Modo Matemático Exacto.
 */
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const readline = require("node:readline");

function loadNodePkg(pkgName) {
  try {
    return require(pkgName);
  } catch {}
  const candidates = [
    path.join(process.env.LOCALAPPDATA || "", "Seraph-PC", "runtime-v1", "js", "node_modules", pkgName),
    path.join(os.homedir(), ".local", "share", "seraph", "js", "node_modules", pkgName),
    path.join(__dirname, "..", "node_modules", pkgName),
  ];
  for (const c of candidates) {
    if (c && fs.existsSync(c)) {
      return require(c);
    }
  }
  return null;
}

const katex = loadNodePkg("katex");
if (!katex) {
  throw new Error("katex_not_found");
}
const sre = loadNodePkg("speech-rule-engine");

let currentLocale = "";
let sreAvailable = false;

async function ensureSre(locale = "es") {
  if (!sre) return false;
  const target = ["es", "en", "fr"].includes(locale) ? locale : "es";
  if (sreAvailable && currentLocale === target) return true;
  try {
    await sre.setupEngine({
      locale: target,
      domain: "clearspeak",
      style: "default",
      modality: "speech",
    });
    await sre.engineReady();
    currentLocale = target;
    sreAvailable = true;
    return true;
  } catch {
    sreAvailable = false;
    return false;
  }
}

function renderMathML(latex, displayMode = false) {
  const rendered = katex.renderToString(latex, {
    displayMode,
    output: "mathml",
    trust: false,
    strict: "ignore",
    maxExpand: 800,
    macros: {
      "\\dalembert": "\\Box",
      "\\dAlembert": "\\Box",
      "\\ket": "\\left|#1\\right\\rangle",
      "\\bra": "\\left\\langle#1\\right|",
      "\\braket": "\\left\\langle#1\\middle|#2\\right\\rangle",
      "\\abs": "\\left|#1\\right|",
      "\\norm": "\\left\\|#1\\right\\|",
      "\\dd": "\\mathrm{d}",
    },
  });
  const m = rendered.match(/<math\b[\s\S]*<\/math>/);
  return m ? m[0] : "";
}

function analyzeComplexity(latex, mml) {
  const s = String(latex || "");
  const nodeCount = (mml.match(/<m[a-z]+[\s>]/g) || []).length;
  const fracCount = (mml.match(/<mfrac\b/g) || []).length;
  const scriptCount = (mml.match(/<m(?:sub|sup|subsup)\b/g) || []).length;
  const matrixCount = (mml.match(/<mtable\b/g) || []).length;
  const hasIntegral = /\\(?:i{1,3}nt|oint|oiint)/.test(s) || /[∫∬∭∮]/.test(mml);
  const hasDerivative = /\\partial|\\frac\s*\{\s*d\b|\\nabla|\\Box|\\dalembert/.test(s);
  const hasTensor = /[A-Za-z\\]\s*(?:_\{[^}]{2,}\}\s*\^|\^\{[^}]+\}\s*_|_\{?(?:\\mu|\\nu|\\alpha|\\beta|\\gamma|\\rho|\\sigma|\\lambda){2,})/.test(s);
  const hasBraket = /\\langle[\s\S]*\\rangle|\\ket\b|\\bra\b|\\braket\b/.test(s);
  const hasSumProd = /\\(?:sum|prod|lim)\b/.test(s);
  const hasChem = /\\rightleftharpoons|\\xrightarrow|\\ce\{|\\mathrm\{[A-Z][a-z]?\d/.test(s);
  const score = nodeCount + fracCount * 4 + scriptCount * 2 + matrixCount * 10 + (hasIntegral ? 5 : 0) + (hasTensor ? 6 : 0);
  let category = "algebra";
  if (hasChem) category = "chemistry";
  else if (hasBraket) category = "quantum";
  else if (hasTensor) category = "tensor";
  else if (matrixCount > 0) category = "linear_algebra";
  else if (hasIntegral || hasDerivative) category = "calculus";
  else if (hasSumProd) category = "analysis";
  return {
    node_count: nodeCount,
    frac_count: fracCount,
    script_count: scriptCount,
    matrix_count: matrixCount,
    score,
    category,
    is_complex: score >= 34 || matrixCount > 0 || (fracCount >= 2 && scriptCount >= 4),
  };
}

async function processFormulas(formulas) {
  const out = [];
  for (const item of formulas || []) {
    const latex = String(item?.latex ?? "");
    const block = Boolean(item?.block);
    const locale = String(item?.locale || "es").toLowerCase().slice(0, 2);
    try {
      const tree = renderMathML(latex, block);
      const valid = Boolean(tree);
      let speech = "";
      let sreOk = false;
      const complexity = valid ? analyzeComplexity(latex, tree) : { score: 0, category: "invalid", is_complex: false };
      if (valid && (await ensureSre(locale))) {
        try {
          // Limpiar <annotation> de KaTeX para que SRE procese solo el árbol MathML limpio
          const cleanMml = tree.replace(/<annotation\b[\s\S]*?<\/annotation>/g, "");
          speech = String(sre.toSpeech(cleanMml) || "").trim();
          sreOk = Boolean(speech);
        } catch {
          speech = "";
          sreOk = false;
        }
      }
      out.push({
        mathml: tree,
        valid,
        speech,
        sre_ok: sreOk,
        complexity,
      });
    } catch {
      out.push({
        mathml: "",
        valid: false,
        speech: "",
        sre_ok: false,
        complexity: { score: 0, category: "invalid", is_complex: false },
      });
    }
  }
  return out;
}

async function runWorker() {
  await ensureSre("es");
  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    let req;
    try {
      req = JSON.parse(trimmed);
    } catch {
      process.stdout.write(JSON.stringify({ id: null, error: "invalid_json", results: [] }) + "\n");
      continue;
    }
    const results = await processFormulas(req.formulas || []);
    process.stdout.write(JSON.stringify({ id: req.id ?? null, results }) + "\n");
  }
}

async function runBatch() {
  const raw = fs.readFileSync(0, "utf8");
  const formulas = JSON.parse(raw);
  const results = await processFormulas(formulas);
  process.stdout.write(JSON.stringify(results));
}

const isWorker = process.argv.includes("--worker");
(isWorker ? runWorker() : runBatch()).catch((err) => {
  process.stderr.write(String(err?.stack || err) + "\n");
  process.exitCode = 1;
});
