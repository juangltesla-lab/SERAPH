from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = ROOT / "obsidian-plugin" / "seraph-ophanim"
VAULT_DIR = Path(r"C:\SERAPH\SERAPH Neural Archive")
INSTALLED_PLUGIN_DIR = VAULT_DIR / ".obsidian" / "plugins" / "seraph-ophanim"


class ObsidianPluginOphanimTests(unittest.TestCase):
    def test_01_typescript_typecheck_and_production_bundle(self) -> None:
        tc = subprocess.run(
            ["npm.cmd", "run", "typecheck"],
            cwd=str(PLUGIN_DIR),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(tc.returncode, 0, msg=tc.stdout + "\n" + tc.stderr)

        bd = subprocess.run(
            ["npm.cmd", "run", "build"],
            cwd=str(PLUGIN_DIR),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(bd.returncode, 0, msg=bd.stdout + "\n" + bd.stderr)
        dist = PLUGIN_DIR / "dist"
        for req in ("main.js", "manifest.json", "styles.css"):
            self.assertTrue((dist / req).exists(), f"Falta artefacto compilado: {req}")
        self.assertGreater((dist / "main.js").stat().st_size, 15000)

    def test_02_vault_installation_contains_only_compiled_artifacts(self) -> None:
        if not VAULT_DIR.exists():
            self.skipTest("Bóveda local no presente")
        self.assertTrue(INSTALLED_PLUGIN_DIR.exists())
        allowed = {"main.js", "manifest.json", "styles.css", "data.json"}
        actual = {p.name for p in INSTALLED_PLUGIN_DIR.iterdir()}
        self.assertTrue({"main.js", "manifest.json", "styles.css"}.issubset(actual))
        self.assertTrue(actual.issubset(allowed), f"Archivos extra en plugin compilado: {actual - allowed}")

        manifest = json.loads((INSTALLED_PLUGIN_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["id"], "seraph-ophanim")

        comm_file = VAULT_DIR / ".obsidian" / "community-plugins.json"
        self.assertTrue(comm_file.exists())
        enabled = json.loads(comm_file.read_text(encoding="utf-8"))
        self.assertIn("seraph-ophanim", enabled)

    def test_03_visual_palette_five_modes_and_offline_autonomy(self) -> None:
        types_src = (PLUGIN_DIR / "src" / "types.ts").read_text(encoding="utf-8")
        canvas_src = (PLUGIN_DIR / "src" / "ophanimCanvas.ts").read_text(encoding="utf-8")
        css_src = (PLUGIN_DIR / "styles.css").read_text(encoding="utf-8")
        palette_haystack = types_src + "\n" + canvas_src + "\n" + css_src
        view_src = (PLUGIN_DIR / "src" / "ophanimView.ts").read_text(encoding="utf-8")
        main_src = (PLUGIN_DIR / "src" / "main.ts").read_text(encoding="utf-8")
        reader_src = (PLUGIN_DIR / "src" / "vaultReader.ts").read_text(encoding="utf-8")

        required_colors = [
            "#080910",
            "#141421",
            "#8B5CF6",
            "#60A5FA",
            "#A78BFA",
            "#2DD4BF",
            "#FBBF24",
            "#818CF8",
            "#F472B6",
            "#94A3B8",
            "#E9D5FF",
        ]
        for color in required_colors:
            self.assertIn(color, palette_haystack, f"Falta color oficial {color}")

        for mode in ("ophanim", "graph", "research-tree", "competency-tree", "timeline"):
            self.assertIn(mode, view_src)
            self.assertIn(mode, canvas_src)

        self.assertIn("SERAPH EYE", canvas_src)
        self.assertIn("LocalVaultReader", reader_src)
        self.assertIn("vault.on(\"create\"", main_src)
        self.assertIn("vault.on(\"modify\"", main_src)
        self.assertIn("vault.on(\"delete\"", main_src)
        self.assertIn("vault.on(\"rename\"", main_src)
        # Autonomía offline: fallback a vaultReader cuando SERAPH no responde
        self.assertIn("vaultReader.getDashboardSummary()", view_src)
        self.assertIn("vaultReader.getResearchTree(", view_src)
        self.assertIn("vaultReader.getCompetencyTree()", view_src)


if __name__ == "__main__":
    unittest.main()
