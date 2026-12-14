import esbuild from "esbuild";
import fs from "fs";
import path from "path";
import process from "process";

const prod = process.argv[2] === "production";
const outDir = path.resolve("dist");
fs.mkdirSync(outDir, { recursive: true });

const context = await esbuild.context({
  entryPoints: ["src/main.ts"],
  bundle: true,
  external: [
    "obsidian",
    "electron",
    "@codemirror/autocomplete",
    "@codemirror/collab",
    "@codemirror/commands",
    "@codemirror/language",
    "@codemirror/lint",
    "@codemirror/search",
    "@codemirror/state",
    "@codemirror/view",
    "@lezer/common",
    "@lezer/highlight",
    "@lezer/lr",
    "fs",
    "path",
    "os"
  ],
  format: "cjs",
  target: "es2020",
  logLevel: "info",
  sourcemap: prod ? false : "inline",
  treeShaking: true,
  outfile: path.join(outDir, "main.js"),
});

if (prod) {
  await context.rebuild();
  fs.copyFileSync("manifest.json", path.join(outDir, "manifest.json"));
  fs.copyFileSync("styles.css", path.join(outDir, "styles.css"));
  process.exit(0);
} else {
  await context.watch();
}
