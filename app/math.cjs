const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

function loadKatex() {
  try {
    return require("katex");
  } catch {}
  const candidates = [
    path.join(process.env.LOCALAPPDATA || "", "Seraph-PC", "runtime-v1", "js", "node_modules", "katex"),
    path.join(os.homedir(), ".local", "share", "seraph", "js", "node_modules", "katex"),
    path.join(__dirname, "..", "node_modules", "katex"),
  ];
  for (const c of candidates) {
    if (c && fs.existsSync(c)) {
      return require(c);
    }
  }
  throw new Error("katex_not_found");
}

const katex = loadKatex();

function mathml(latex, displayMode = false) {
  const rendered = katex.renderToString(latex, {
    displayMode,
    output: "mathml",
    trust: false,
    strict: "ignore",
    maxExpand: 800,
  });
  return rendered.match(/<math\b[\s\S]*<\/math>/)[0];
}

function convert() {
  const formulas = JSON.parse(fs.readFileSync(0, "utf8"));
  const result = formulas.map(({ latex, block }) => {
    try {
      const tree = mathml(latex, Boolean(block));
      return { mathml: tree, valid: Boolean(tree), speech: "" };
    } catch {
      return { mathml: "", valid: false, speech: "" };
    }
  });
  process.stdout.write(JSON.stringify(result));
}

try {
  convert();
} catch {
  process.exitCode = 1;
}
