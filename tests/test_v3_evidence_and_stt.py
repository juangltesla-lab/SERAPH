"""Pruebas V3 Commit 5 (Secciones 10 y 13):
- Resumen estructurado de evidencias previas a la respuesta (9 campos obligatorios).
- Reconciliación contextual de STT sin llamadas LLM extra y preservando números/ecuaciones y raw_transcript.
"""
from __future__ import annotations

import unittest

from app.cognitive.executive_engine import (
    ExecutiveOperationalState,
    build_execution_evidence_brief,
)
from app.cognitive.stt_reconciler import reconcile_stt_transcript


class TestV3EvidenceLedgerAndSttReconciliation(unittest.TestCase):
    def test_evidence_brief_contains_all_nine_fields_and_exposes_recovery_schema(self) -> None:
        st = ExecutiveOperationalState()
        st.sync_canonical_lab_artifact(
            {
                "id": "sim-f1",
                "kind": "fourier_generative",
                "version": 1,
                "parameters": [
                    {"key": "K_modes", "label": "K", "value": 24, "min": 1, "max": 120, "step": 1},
                    {"key": "sigma1", "label": "sigma1", "value": 0.35, "min": 0.08, "max": 1.5, "step": 0.02},
                ],
            },
            visibility=True,
        )
        records = [
            {
                "tool": "simulation.update_parameters",
                "args": {"parameters": {"components_min": 5}},
                "ok": False,
                "frontend_confirmations": [],
                "summary": "Parámetros desconocidos rechazados (components_min).",
                "data": {
                    "ok": False,
                    "error": "unknown_parameters",
                    "unknown_keys": ["components_min"],
                    "valid_keys": ["K_modes", "sigma1"],
                    "allowed_ops": ["set", "double", "sweep"],
                },
            }
        ]
        brief = build_execution_evidence_brief("Reduce componentes a cinco", records, st)
        self.assertTrue(brief["has_unrecovered_failure"])
        self.assertEqual(len(brief["entries"]), 1)
        e0 = brief["entries"][0]
        for k in (
            "requested", "attempted", "tool", "sent_params",
            "state_changed", "state_unchanged", "frontend_confirmed",
            "pending", "failed",
        ):
            self.assertIn(k, e0)
        self.assertEqual(e0["failed"], "unknown_parameters")
        self.assertIn("K_modes", e0["recovery_schema"]["valid_keys"])
        self.assertIn("FALLÓ (ok=False)", brief["prompt_block"])
        self.assertIn("esquema_válido_para_recuperar", brief["prompt_block"])

    def test_stt_reconciles_all_section_13_real_corruptions_preserving_raw_and_numbers(self) -> None:
        st = ExecutiveOperationalState()
        st.active_project = {"note_id": "research-fotonica", "title": "Sensores Fotónicos"}
        st._recent_domain = "archive"

        # 1. «Llámeme a la nebulosa nebulosa del corazón» -> «Llévame a la nebulosa del corazón» + IC 1805
        r1 = reconcile_stt_transcript("Llámeme a la nebulosa nebulosa del corazón", exec_state=st, input_source="voice")
        self.assertEqual(r1.raw_transcript, "Llámeme a la nebulosa nebulosa del corazón")
        self.assertEqual(r1.reconciled_text, "Llévame a la nebulosa del corazón")
        self.assertTrue(r1.changed)
        self.assertTrue(any(s.get("canonical") == "IC 1805" for s in r1.semantic_interpretations))

        # 2. «Neurosal» -> «Neural Archive»
        r2 = reconcile_stt_transcript("Abre Neurosal por favor", exec_state=st, input_source="voice")
        self.assertEqual(r2.reconciled_text, "Abre Neural Archive por favor")
        self.assertEqual(r2.raw_transcript, "Abre Neurosal por favor")

        # 3. «Cerebro enfocado en esa misma investigación» -> interpreta vínculo a neural-brain + proyecto activo sin mutilar el texto
        r3 = reconcile_stt_transcript("Cerebro enfocado en esa misma investigación", exec_state=st, input_source="voice")
        self.assertFalse(r3.changed)
        self.assertTrue(any(s.get("kind") == "ophanim_brain_reference" and s.get("resolved_project_id") == "research-fotonica" for s in r3.semantic_interpretations))

        # 4. «Establezcas sus fundamentos físicos...» -> corrige inflexión verbal sin alterar conceptos científicos
        r4 = reconcile_stt_transcript("Establezcas sus fundamentos físicos y fórmulas", exec_state=st, input_source="voice")
        self.assertEqual(r4.reconciled_text, "Establece sus fundamentos físicos y fórmulas")

        # 5. Protección estricta de números y ecuaciones: jamás altera dígitos ni constantes
        r5 = reconcile_stt_transcript(
            "Ajusta sigma1 a 0.35 y K a 100 con frecuencia 2.5 Hz",
            exec_state=st,
            alternatives=[
                "Ajusta sigma1 a 0.35 y K a 100 con frecuencia 2.5 Hz",
                "Ajusta sigma1 a 0.70 y K a 50 con frecuencia 2.5 Hz",
            ],
            input_source="voice",
        )
        self.assertEqual(r5.reconciled_text, "Ajusta sigma1 a 0.35 y K a 100 con frecuencia 2.5 Hz")
        self.assertTrue(r5.protected_tokens_preserved)
        self.assertIsNone(r5.selected_alternative_index)


if __name__ == "__main__":
    unittest.main()
