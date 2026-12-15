"""Pruebas V3 Commit 4 (Secciones 11 y 12):
- Caché caliente vectorial de Neural Archive (< 50 ms en consultas calientes vs ~5500 ms previos).
- Carga paralela y selectiva de memoria con caché incremental TTL y presupuesto de timeout RAG.
- Navegación astronómica no bloqueante (IC 1805 / timeout MAST no bloquea Aladin ni miente sobre centrado).
"""
from __future__ import annotations

import asyncio
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from app.cognitive.memory import MemoryEngine
from app.neural_archive.engine import NeuralArchiveEngine
from app.storage import Profile
from app.tools import tool_registry


class TestV3LatencyOptimizationAndObservatory(unittest.TestCase):
    def test_hot_vector_cache_eliminates_repeated_sync_latency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vdir = Path(tmp) / "vault"
            vdir.mkdir(parents=True, exist_ok=True)
            eng = NeuralArchiveEngine(vault_root=vdir, state_dir=Path(tmp) / "_state", start_watcher=False)
            try:
                for i in range(15):
                    eng.create_note({
                        "title": f"Nota Fotónica y Fourier {i}",
                        "type": "concept",
                        "domain": "photonics",
                        "body": f"# Nota {i}\n\nCristales fotónicos, espectro de Fourier y respuesta termo-óptica.",
                    })
                warm = eng.embeddings.warmup_hot_cache()
                self.assertTrue(warm["ok"])
                self.assertGreaterEqual(warm["vectors_cached"], 15)

                t0 = time.perf_counter()
                h1 = eng.embeddings.semantic_search("cristales fotónicos temperatura", top_k=5, fast_interactive=True)
                ms1 = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                h2 = eng.embeddings.semantic_search("espectro de fourier pulsos", top_k=5, fast_interactive=True)
                ms2 = (time.perf_counter() - t1) * 1000.0

                self.assertTrue(h1)
                self.assertTrue(h2)
                self.assertLess(ms1, 250.0, f"Búsqueda caliente 1 demasiado lenta: {ms1:.1f} ms")
                self.assertLess(ms2, 150.0, f"Búsqueda caliente 2 demasiado lenta: {ms2:.1f} ms")
            finally:
                if hasattr(eng, "stop_watcher"):
                    eng.stop_watcher()

    def test_memory_engine_parallel_cache_and_selective_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prof = Profile(Path(tmp) / "perfil.sqlite3")
            mem = MemoryEngine(prof, cache_ttl_s=15.0)

            # 1) Saludo trivial -> salta RAG del archivo completamente
            ctx_hi, _ = asyncio.run(mem.load_context("Hola SERAPH", for_external_cloud=False))
            self.assertTrue(mem.last_load_metrics.get("rag_skipped"))
            self.assertEqual(mem.last_load_metrics.get("rag_ms"), 0.0)

            # 2) Segunda llamada idéntica -> cache_hit instantáneo (< 5 ms)
            t0 = time.perf_counter()
            ctx_hi2, _ = asyncio.run(mem.load_context("Hola SERAPH", for_external_cloud=False))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(ctx_hi, ctx_hi2)
            self.assertTrue(mem.last_load_metrics.get("cache_hit"))
            self.assertLess(elapsed_ms, 25.0)

            # 3) RAG lento que excede el presupuesto interactivo (0.2s) jamás bloquea load_context
            def _slow_rag(*_a, **_kw):
                time.sleep(0.8)
                return "tarde"

            async def _measure_timeout_inside_loop() -> float:
                t1 = time.perf_counter()
                await mem.load_context(
                    "Analiza los sensores de temperatura en cristales fotónicos",
                    for_external_cloud=False,
                    include_archive_rag=True,
                    rag_timeout_s=0.18,
                )
                return (time.perf_counter() - t1) * 1000.0

            with patch("app.cognitive.memory._load_archive_rag_block", side_effect=_slow_rag):
                dt_ms = asyncio.run(_measure_timeout_inside_loop())
                self.assertTrue(mem.last_load_metrics.get("rag_timed_out"))
                self.assertLess(dt_ms, 380.0)

    def test_non_blocking_observatory_ic1805_with_slow_mast_never_blocks_aladin(self) -> None:
        dispatched: list[dict] = []
        sent_bg: list[dict] = []

        class _FakeAstroSession:
            turn = "test-ic1805"
            active_astro_context = None

            async def _dispatch_ui_events(self, events):
                dispatched.extend(events)
                out = []
                for ev in events:
                    if ev.get("action") == "aladin_command":
                        out.append({"action": "aladin_command", "ok": True, "ms": 24.0, "detail": "02h 32m 42s +61d 27m 00s"})
                return out

            async def send(self, typ, **kwargs):
                sent_bg.append({"type": typ, **kwargs})

        async def _fake_resolve(_http, _q, **_kw):
            return {
                "ok": True,
                "canonical_name": "IC 1805",
                "object_type": "HII region (Heart Nebula)",
                "ra_deg": 38.175,
                "dec_deg": 61.45,
                "recommended_fov_deg": 1.2,
            }

        async def _slow_mast(_http, **_kw):
            await asyncio.sleep(1.2)
            return {"ok": False, "error": "ReadTimeout en STScI MAST"}

        async def _run():
            sess = _FakeAstroSession()
            with patch("app.tools.resolve_astronomical_object", side_effect=_fake_resolve), \
                 patch("app.tools.query_mast_observations", side_effect=_slow_mast):
                t0 = time.perf_counter()
                res = await tool_registry.execute(
                    "astro.query_mast",
                    {"object_name": "IC 1805", "mission": "JWST", "interactive_timeout_s": 0.5},
                    {"session": sess, "skip_pertinence_guard": True},
                )
                elapsed = time.perf_counter() - t0
                # Debe responder de inmediato tras centrar Aladin (< 1.0 s), SIN esperar el timeout lento de MAST
                self.assertTrue(res["ok"], res)
                self.assertLess(elapsed, 1.05)
                self.assertTrue(res["data"]["aladin_centered"])
                self.assertEqual(res["data"]["navigation_status"], "centered_confirmed")
                self.assertEqual(res["data"]["mast_status"], "loading_background")
                self.assertTrue(any(e.get("action") == "aladin_command" and e.get("command") == "goto" for e in dispatched))
                # Esperar a que termine la tarea en segundo plano y comprobar actualización progresiva
                await asyncio.sleep(1.0)
                self.assertTrue(any(m.get("action") == "astro_view" and m.get("view") == "mast" for m in sent_bg))

        asyncio.run(_run())

    def test_astro_resolve_distinguishes_coordinates_only_vs_centered_confirmed(self) -> None:
        async def _fake_resolve(_http, _q, **_kw):
            return {"ok": True, "canonical_name": "IC 1805", "object_type": "HII", "ra_deg": 38.175, "dec_deg": 61.45}

        class _UnconfirmedSession:
            async def _dispatch_ui_events(self, events):
                return [{"action": "aladin_command", "ok": False, "ms": 4000.0, "detail": "timeout"}]

        with patch("app.tools.resolve_astronomical_object", side_effect=_fake_resolve):
            res = asyncio.run(
                tool_registry.execute(
                    "astro.resolve_object",
                    {"query": "IC 1805"},
                    {"session": _UnconfirmedSession(), "skip_pertinence_guard": True},
                )
            )
            self.assertTrue(res["ok"])
            self.assertFalse(res["data"]["aladin_centered"])
            self.assertEqual(res["data"]["navigation_status"], "coordinates_resolved_only")
            self.assertIn("pendiente de confirmación", res["summary"].lower())


if __name__ == "__main__":
    unittest.main()
