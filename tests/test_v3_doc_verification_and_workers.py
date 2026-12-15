"""Pruebas V3 Commit 1 (Secciones 7, 8 y 14):
- Verificación documental exacta sin falsos positivos por Overview.md repetidos.
- Validación y recuperación autónoma de enumeraciones YAML (epistemic_status="exploratory").
- Bloqueo de confirmaciones tras herramienta fallida (regresión turno b2c26ee3c7ba).
- Workers auxiliares de Node.js sin consola visible en Windows.
"""
from __future__ import annotations

import asyncio
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from app.cognitive.executive_engine import (
    ExecutiveOperationalState,
    _exists_in_archive_index,
    _is_md_in_verified_set,
    resolve_archive_document_identity,
    verify_executive_claims,
)
from app.cognitive.math_repr import _win_no_window_kwargs, render_mathml_batch
from app.neural_archive.engine import NeuralArchiveEngine
from app.neural_archive.schema import VALID_ENUM_SPEC, normalize_and_coerce_note_metadata
from app.neural_archive.tools import register_neural_archive_tools
from app.tools import ToolRegistry, ToolSpec


class TestV3ExactDocumentVerification(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.vault_dir = Path(self._tmp.name) / "vault"
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir = Path(self._tmp.name) / "_state"
        self.eng = NeuralArchiveEngine(
            vault_root=self.vault_dir,
            state_dir=self.state_dir,
            start_watcher=False,
        )
        # Crear varios Overview.md reales en distintas carpetas (como los 13 de la bóveda real)
        for idx in range(4):
            self.eng.create_research_line(
                f"Linea Prueba {idx}",
                domain="physics",
                description=f"Investigación base {idx}",
            )
        # Crear nota real con espacios y acentos (regresión V2 Sección 1.2)
        self.uav_res = self.eng.create_note(
            {
                "title": "Control Adaptativo de UAVs",
                "type": "concept",
                "domain": "engineering",
                "rel_path": "04_Engineering/Control/Control Adaptativo de UAVs.md",
                "body": "# Control Adaptativo de UAVs\n\nEstabilidad de Lyapunov.",
            }
        )
        # Crear nota de transcripción automática que menciona sensores fotónicos
        self.transcript_res = self.eng.create_note(
            {
                "title": "Sensores Cristales Fotónicos Sesión",
                "type": "study-session",
                "domain": "cognitive-memory",
                "rel_path": "09_Memory/Session Summaries/Sensores_Cristales_Fotonicos_Temperatura.md",
                "provenance": "auto-transcript",
                "body": "# Transcripción\n\nDiscusión sobre sensores de temperatura.",
            }
        )

    def tearDown(self) -> None:
        try:
            self.eng.shutdown()
        except Exception:
            pass
        self._tmp.cleanup()

    def test_nonexistent_full_path_overview_not_validated_by_other_overviews(self) -> None:
        fake_path = "05_Research/Photonics/Sensores_Cristales_Fotonicos_Temperatura/Overview.md"
        self.assertFalse(_exists_in_archive_index(fake_path, self.eng))
        res = resolve_archive_document_identity(fake_path, self.eng)
        self.assertEqual(res["status"], "not_found")
        self.assertEqual(res["reason"], "full_path_not_in_index")

        # La verificación ejecutiva debe rechazar la invención de esa ruta inexistente
        audit = verify_executive_claims(
            f"He creado la nota en `{fake_path}`.",
            [],
            ExecutiveOperationalState(),
            archive_engine=self.eng,
        )
        self.assertFalse(audit["ok"])
        kinds = {v["kind"] for v in audit["violations"]}
        self.assertIn("unverified_document_invention", kinds)

    def test_exact_existing_overview_passes_and_bare_overview_is_ambiguous(self) -> None:
        real_path = "05_Research/Linea Prueba 0/Overview.md"
        self.assertTrue(_exists_in_archive_index(real_path, self.eng))
        res_exact = resolve_archive_document_identity(real_path, self.eng)
        self.assertEqual(res_exact["status"], "verified")
        self.assertEqual(res_exact["method"], "exact_rel_path")

        # Basename genérico repetido "Overview.md" debe reportar ambigüedad con alternativas
        res_bare = resolve_archive_document_identity("Overview.md", self.eng)
        self.assertEqual(res_bare["status"], "ambiguous")
        self.assertGreaterEqual(len(res_bare["alternatives"]), 4)
        self.assertFalse(_exists_in_archive_index("Overview.md", self.eng))

    def test_unicode_spaces_and_transcript_exclusion(self) -> None:
        # Nota con espacios y Unicode sigue siendo válida
        self.assertTrue(_exists_in_archive_index("04_Engineering/Control/Control Adaptativo de UAVs.md", self.eng))
        self.assertTrue(_is_md_in_verified_set("UAVs.md", {"04_engineering/control/control adaptativo de uavs.md"}))
        # Una ruta completa inexistente nunca pasa en _is_md_in_verified_set aunque el basename coincida
        self.assertFalse(
            _is_md_in_verified_set(
                "05_Research/Photonics/Otro/Overview.md",
                {"05_research/linea prueba 0/overview.md"},
            )
        )
        # Transcripción automática no debe validarse como proyecto científico
        tr_path = "09_Memory/Session Summaries/Sensores_Cristales_Fotonicos_Temperatura.md"
        self.assertFalse(_exists_in_archive_index(tr_path, self.eng))
        res_sci = resolve_archive_document_identity(tr_path, self.eng, require_scientific_project=True)
        self.assertEqual(res_sci["status"], "not_found")


class TestV3SchemaRecoveryAndFailedToolGuard(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.vault_dir = Path(self._tmp.name) / "vault"
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir = Path(self._tmp.name) / "_state"
        self.eng = NeuralArchiveEngine(
            vault_root=self.vault_dir,
            state_dir=self.state_dir,
            start_watcher=False,
        )

    def tearDown(self) -> None:
        try:
            self.eng.shutdown()
        except Exception:
            pass
        self._tmp.cleanup()

    def test_epistemic_status_exploratory_normalized_cleanly(self) -> None:
        norm, changes = normalize_and_coerce_note_metadata({"epistemic_status": "exploratory", "status": "exploratorio"})
        self.assertEqual(norm["epistemic_status"], "hypothesis")
        self.assertEqual(norm["hypothesis_state"], "exploratory")
        self.assertEqual(norm["status"], "exploratory-interest")
        self.assertGreaterEqual(len(changes), 2)

        # Creación real en disco con epistemic_status="exploratory" no falla
        created = self.eng.create_note(
            {
                "title": "Sensores Ópticos de Temperatura con Cristales Fotónicos",
                "type": "research-project",
                "domain": "photonics",
                "epistemic_status": "exploratory",
                "status": "exploratory-interest",
                "body": "# Sensores Ópticos\n\nModulación de banda prohibida por efecto termo-óptico.",
            }
        )
        self.assertTrue(created["file_exists_on_disk"])
        self.assertTrue(created["indexed"])
        self.assertTrue(created["content_verified"])
        self.assertEqual(created["domain"], "photonics")
        self.assertTrue(created["enum_normalizations"])

    def test_invalid_enum_returns_structured_valid_enums(self) -> None:
        reg = ToolRegistry()
        register_neural_archive_tools(reg, ToolSpec)
        res = asyncio.run(
            reg.execute(
                "archive.create_note",
                {
                    "title": "Nota Prueba Enum Invalido",
                    "domain": "photonics",
                    "epistemic_status": "completely-bogus-enum-xyz",
                },
                {"archive_engine": self.eng},
            )
        )
        self.assertFalse(res["ok"])
        self.assertTrue(res["data"].get("schema_validation_error"))
        self.assertIn("epistemic_status", res["data"].get("valid_enums", {}))
        self.assertEqual(
            tuple(res["data"]["valid_enums"]["epistemic_status"]),
            VALID_ENUM_SPEC["epistemic_status"],
        )

    def test_regression_b2c26ee3c7ba_failed_open_note_cannot_claim_opening(self) -> None:
        records = [
            {
                "tool": "archive.open_note",
                "ok": False,
                "summary": "Nota no encontrada en el índice.",
                "data": {"ok": False, "error": "note_not_found"},
            }
        ]
        audit = verify_executive_claims(
            "Abriendo nota en Obsidian ahora mismo.",
            records,
            ExecutiveOperationalState(),
            user_text="Ábrela en Obsidian",
            archive_engine=self.eng,
        )
        self.assertFalse(audit["ok"])
        self.assertTrue(any(v["kind"] == "failed_tool_claimed_as_success" for v in audit["violations"]))
        self.assertIn("No pude completar", audit["corrected_text"])

    def test_failed_project_registration_cannot_be_confirmed(self) -> None:
        records = [
            {
                "tool": "archive.create_note",
                "ok": False,
                "summary": "epistemic_status inválido",
                "data": {"ok": False, "error": "epistemic_status no válido"},
            }
        ]
        audit = verify_executive_claims(
            "He registrado el proyecto de sensores fotónicos en tu bóveda.",
            records,
            ExecutiveOperationalState(),
            archive_engine=self.eng,
        )
        self.assertFalse(audit["ok"])
        self.assertTrue(any(v["kind"] == "failed_tool_claimed_as_success" for v in audit["violations"]))


class TestV3HiddenNodeWorkerWindows(unittest.TestCase):
    def test_win_no_window_kwargs_hides_console_on_windows(self) -> None:
        kwargs = _win_no_window_kwargs()
        if sys.platform == "win32":
            self.assertEqual(kwargs.get("creationflags"), getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
            si = kwargs.get("startupinfo")
            self.assertIsNotNone(si)
            self.assertTrue(bool(si.dwFlags & subprocess.STARTF_USESHOWWINDOW))
            self.assertEqual(si.wShowWindow, getattr(subprocess, "SW_HIDE", 0))
        else:
            self.assertEqual(kwargs, {})

    def test_node_math_worker_renders_cleanly_hidden(self) -> None:
        out = render_mathml_batch([{"latex": r"E = mc^2", "block": False}], locale="es")
        self.assertEqual(len(out), 1)
        self.assertIn("math", out[0].get("mathml", "").lower())


if __name__ == "__main__":
    unittest.main()
