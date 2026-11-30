const fs = require("node:fs");
const katex = require("katex");

function mathml(latex, displayMode = false) {
  const rendered = katex.renderToString(latex, {
    displayMode,
    output: "mathml",
    trust: false,
    strict: "error",
    maxExpand: 600,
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
