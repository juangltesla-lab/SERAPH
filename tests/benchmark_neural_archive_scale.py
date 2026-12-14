"""Benchmark aislado de escalabilidad de SERAPH Neural Archive (100, 1.000, 5.000 y 10.000 nodos).

Todos los datos sintéticos se crean en directorios temporales aislados fuera de la bóveda real.
Mide:
- Tiempo de indexación inicial (ms).
- Tiempo de actualización incremental de 1 nota (ms).
- Latencia de búsqueda FTS5 e híbrida (ms).
- Tiempo de construcción de snapshot del grafo (ms).
- Uso de memoria RSS (MB).
"""
from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import psutil

from app.neural_archive.indexer import ArchiveIndexer
from app.neural_archive.vault_io import SafeVaultIO

DOMAINS = ["physics", "mathematics", "engineering", "research", "projects", "academic", "library", "cognitive-memory"]
FOLDERS = [
    "02_Physics",
    "03_Mathematics",
    "04_Engineering",
    "05_Research",
    "06_Projects",
    "07_Academic",
    "08_Library",
    "09_Cognitive Memory",
]


def run_scale_point(n_nodes: int) -> dict[str, float | int]:
    proc = psutil.Process(os.getpid())
    gc.collect()
    rss_start = proc.memory_info().rss / (1024 * 1024)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        vault = root / "synth_vault"
        state = root / "state"
        backups = root / "backups"
        for f in FOLDERS:
            (vault / f).mkdir(parents=True, exist_ok=True)

        # Generar N archivos sintéticos realistas con YAML y relaciones
        t_gen0 = time.perf_counter()
        for i in range(n_nodes):
            d_idx = i % len(DOMAINS)
            dom = DOMAINS[d_idx]
            folder = FOLDERS[d_idx]
            prev_id = f"syn-{i - 1:05d}" if i > 0 else ""
            rel_yaml = f"relations:\n  - target: {prev_id}\n    relation: related_to\n    verified: true\n" if prev_id else "relations: []\n"
            content = (
                f"---\n"
                f"id: syn-{i:05d}\n"
                f"title: Concepto Sintético {dom} {i}\n"
                f"type: concept\n"
                f"domain: {dom}\n"
                f"status: active\n"
                f"epistemic_status: established\n"
                f"validated: false\n"
                f"created: 2026-12-14\n"
                f"updated: 2026-12-14\n"
                f"{rel_yaml}"
                f"---\n\n"
                f"# Concepto Sintético {dom} {i}\n\n"
                f"Descripción sintética para pruebas de carga del motor documental en dominio {dom} con hamiltoniano y tensor {i}.\n"
            )
            (vault / folder / f"syn_{i:05d}.md").write_text(content, encoding="utf-8")
        gen_ms = (time.perf_counter() - t_gen0) * 1000.0

        vio = SafeVaultIO(vault, state_dir=state, backup_dir=backups)
        idx = ArchiveIndexer(vio)

        # 1) Indexación inicial completa
        t0 = time.perf_counter()
        sync_init = idx.sync_incremental(force_full=True)
        index_ms = (time.perf_counter() - t0) * 1000.0

        # 2) Actualización incremental de 1 nota
        target_f = vault / FOLDERS[0] / "syn_00000.md"
        time.sleep(0.02)
        target_f.write_text(target_f.read_text(encoding="utf-8") + "\nEdición incremental de prueba.\n", encoding="utf-8")
        t1 = time.perf_counter()
        sync_inc = idx.sync_incremental(force_full=False)
        inc_ms = (time.perf_counter() - t1) * 1000.0

        # 3) Búsqueda FTS5
        t2 = time.perf_counter()
        hits = idx.search_fts("hamiltoniano tensor physics", limit=15)
        fts_ms = (time.perf_counter() - t2) * 1000.0

        # 4) Snapshot del grafo completo
        t3 = time.perf_counter()
        graph = idx.get_graph_snapshot(include_templates=False, include_index_boiler=False)
        graph_ms = (time.perf_counter() - t3) * 1000.0

        rss_end = proc.memory_info().rss / (1024 * 1024)

    return {
        "nodes": n_nodes,
        "indexed_notes": int(sync_init["total_notes"]),
        "relations": int(sync_init["total_relations"]),
        "gen_ms": round(gen_ms, 1),
        "full_index_ms": round(index_ms, 1),
        "incremental_1note_ms": round(inc_ms, 2),
        "incremental_updated": int(sync_inc["updated"]),
        "fts_query_ms": round(fts_ms, 2),
        "fts_hits": len(hits),
        "graph_snapshot_ms": round(graph_ms, 2),
        "graph_nodes": int(graph["node_count"]),
        "rss_mb": round(rss_end, 1),
        "rss_delta_mb": round(rss_end - rss_start, 1),
    }


def main() -> None:
    results = []
    for n in (100, 1000, 5000, 10000):
        res = run_scale_point(n)
        results.append(res)
        print(f"SCALE_{n}:", json.dumps(res, ensure_ascii=False), flush=True)
    print("BENCHMARK_COMPLETE:", json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
