from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = ROOT / "obsidian-plugin" / "seraph-ophanim"
VAULT_DIR = Path(r"C:\SERAPH\SERAPH Neural Archive")
INSTALLED_PLUGIN_DIR = VAULT_DIR / ".obsidian" / "plugins" / "seraph-ophanim"


class ObsidianPluginOphanimTests(unittest.TestCase):
    def test_01_typescript_typecheck_and_threejs_bundle(self) -> None:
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
        # Bundle 3D con Three.js + OrbitControls + ShaderMaterial
        bundle = (dist / "main.js").read_text(encoding="utf-8")
        self.assertGreater(len(bundle), 200_000)
        self.assertIn("WebGLRenderer", bundle)
        self.assertIn("InstancedMesh", bundle)
        self.assertIn("OrbitControls", bundle)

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

    def test_03_cognitive_nexus_3d_palette_six_modes_lod_and_autonomy(self) -> None:
        types_src = (PLUGIN_DIR / "src" / "types.ts").read_text(encoding="utf-8")
        layouts_src = (PLUGIN_DIR / "src" / "layouts3d.ts").read_text(encoding="utf-8")
        scene_src = (PLUGIN_DIR / "src" / "ophanim3d.ts").read_text(encoding="utf-8")
        css_src = (PLUGIN_DIR / "styles.css").read_text(encoding="utf-8")
        view_src = (PLUGIN_DIR / "src" / "ophanimView.ts").read_text(encoding="utf-8")
        main_src = (PLUGIN_DIR / "src" / "main.ts").read_text(encoding="utf-8")
        reader_src = (PLUGIN_DIR / "src" / "vaultReader.ts").read_text(encoding="utf-8")

        palette_haystack = (types_src + "\n" + scene_src + "\n" + css_src).upper()
        required_colors = [
            "#05060D",
            "#0C1020",
            "#E9D5FF",
            "#A855F7",
            "#6366F1",
            "#38BDF8",
            "#A78BFA",
            "#2DD4BF",
            "#FBBF24",
            "#F472B6",
            "#94A3B8",
            "#22C55E",
            "#EF4444",
        ]
        for color in required_colors:
            self.assertIn(color, palette_haystack, f"Falta color oficial {color}")

        for mode in ("ophanim", "neural-brain", "knowledge-universe", "research-tree", "competency-tree", "timeline"):
            self.assertIn(mode, view_src)
            self.assertIn(mode, layouts_src.lower())

        for quality in ("eco", "balanced", "cinematic"):
            self.assertIn(quality, scene_src)
            self.assertIn(quality, view_src)

        self.assertIn("EYE_FRAGMENT_SHADER", scene_src)
        self.assertIn("InstancedMesh", scene_src)
        self.assertIn("QuadraticBezierCurve3", scene_src)
        self.assertIn("triggerActivityPulse", scene_src)
        self.assertIn("applyIncrementalDelta", scene_src)
        self.assertIn("getGestureBridge", scene_src)
        self.assertIn("LocalVaultReader", reader_src)
        self.assertIn('vault.on("create"', main_src)
        self.assertIn('vault.on("modify"', main_src)
        self.assertIn('vault.on("delete"', main_src)
        self.assertIn('vault.on("rename"', main_src)
        # Autonomía offline: fallback a vaultReader cuando SERAPH no responde
        self.assertIn("vaultReader.getDashboardSummary()", view_src)
        self.assertIn("vaultReader.getResearchTree(", view_src)
        self.assertIn("vaultReader.getCompetencyTree()", view_src)

        # Secciones 24 y 25: 12 macro-dominios, filamentos transversales, anclajes vacíos y 10 estados independientes
        for md in (
            "physics",
            "mathematics",
            "astronomy",
            "research-projects",
            "engineering",
            "electronics",
            "computing",
            "ai",
            "photonics",
            "emerging-tech",
            "academic",
            "library-memory",
        ):
            self.assertIn(f'"{md}"', types_src, f"Falta macro-dominio {md} en types.ts")
        for st in (
            "exploratory-interest",
            "pending-study",
            "in-training",
            "in-application",
            "active-research",
            "demonstrated-competency",
            "blocked",
            "suspended",
            "completed",
            "discarded",
        ):
            self.assertIn(st, types_src, f"Falta estado independiente {st} en types.ts")
        self.assertIn("crossDomain", layouts_src)
        self.assertIn("pendingDevelopment", layouts_src)
        self.assertIn("secondary_domains", reader_src)
        self.assertIn("setStateFilter", scene_src)
        self.assertIn("12 Macro-Dominios Cognitivos", view_src)


if __name__ == "__main__":
    unittest.main()
