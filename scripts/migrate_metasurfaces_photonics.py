"""Migración respaldada, auditable y reversible para Neural Archive (Sección 6).

Corrige exclusivamente los dos registros inconsistentes detectados en la bóveda real:
1. `research-metasuperficies-electromagn-ticas-para-ras`
   (`05_Research/Metasuperficies electromagnéticas para rastreo y neutralización de drone/Overview.md`)
2. `cnc-930347a3`
   (`02_Physics/Metasuperficies electromagnéticas para rastreo y neutralización de UAVs.md`)

Acciones:
- Crea copia de seguridad íntegra con manifiesto SHA-256 en
  `C:\\SERAPH\\SERAPH_Neural_Archive_Backups\\migration_metasurfaces_20261214\\`.
- Actualiza `domain: photonics` y `secondary_domains: [physics, engineering, research]` en ambos.
- Vincula canónicamente `cnc-930347a3` mediante `project: research-metasuperficies-electromagn-ticas-para-ras`
  y relación indexada verificada `belongs_to`.
- Reindexa la bóveda y verifica aristas y cronología filtrada.
- Soporta `--rollback <backup_dir>` para restaurar byte a byte ambos archivos.

PROHIBIDO invocar este script dentro de pruebas unitarias automatizadas.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.neural_archive import NeuralArchiveEngine, get_neural_archive_engine

PROJECT_ID = "research-metasuperficies-electromagn-ticas-para-ras"
NOTE_ID = "cnc-930347a3"
DEFAULT_BACKUP_DIR = Path(r"C:\SERAPH\SERAPH_Neural_Archive_Backups\migration_metasurfaces_20261214")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def apply_migration(vault_root: Path | None = None, backup_dir: Path = DEFAULT_BACKUP_DIR) -> dict:
    eng = NeuralArchiveEngine(vault_root=vault_root) if vault_root is not None else get_neural_archive_engine()
    eng.sync_incremental()

    proj = eng.indexer.get_note(PROJECT_ID)
    note = eng.indexer.get_note(NOTE_ID)
    if proj is None or note is None:
        raise RuntimeError(f"Registros esperados no hallados en bóveda: proj={proj is not None}, note={note is not None}")

    _, proj_disk = eng.vault_io.resolve_safe_path(proj["rel_path"])
    _, note_disk = eng.vault_io.resolve_safe_path(note["rel_path"])

    # 1. Respaldo íntegro antes de modificar un solo byte
    backup_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "vault_root": str(eng.vault_root),
        "files": [],
    }
    for label, rel, full in (
        ("project_overview", proj["rel_path"], proj_disk),
        ("concept_note", note["rel_path"], note_disk),
    ):
        dst = backup_dir / f"{label}.md.bak"
        if not dst.exists():
            shutil.copy2(full, dst)
        manifest["files"].append({
            "label": label,
            "rel_path": rel,
            "abs_path": str(full),
            "backup_file": str(dst),
            "sha256_before": _sha256(full),
        })
    (backup_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Actualizar dominio primario a photonics conservando dominios secundarios pertinentes
    eng.update_note(
        PROJECT_ID,
        {
            "domain": "photonics",
            "secondary_domains": ["physics", "engineering", "research"],
            "provenance": "Migración verificada Sección 6: Fotónica primario + Física/Ingeniería secundarios",
        },
        actor="seraph-migration",
    )

    eng.update_note(
        NOTE_ID,
        {
            "domain": "photonics",
            "secondary_domains": ["physics", "engineering", "research"],
            "project": PROJECT_ID,
            "provenance": "Migración verificada Sección 6: enlace canónico a investigación de Metasuperficies en Fotónica",
        },
        actor="seraph-migration",
    )

    # 3. Garantizar relación explícita verificada `belongs_to`
    eng.link_entities(
        NOTE_ID,
        PROJECT_ID,
        "belongs_to",
        justification="Nota técnica de metasuperficies vinculada canónicamente a su línea de investigación en Fotónica.",
        ai_proposed=False,
        verified=True,
        actor="seraph-migration",
    )

    eng.sync_incremental(force_full=True)

    # 4. Verificación estricta posterior
    proj_after = eng.indexer.get_note(PROJECT_ID)
    note_after = eng.indexer.get_note(NOTE_ID)
    graph = eng.indexer.get_graph_snapshot(include_templates=False, include_index_boiler=False, max_nodes=1500)
    matching_edges = [
        e for e in graph["edges"]
        if e["source"] == NOTE_ID and e["target"] == PROJECT_ID and e["relation"] == "belongs_to"
    ]
    tl = eng.get_timeline(project_id=PROJECT_ID)

    report = {
        "ok": bool(
            proj_after
            and note_after
            and proj_after["domain"] == "photonics"
            and note_after["domain"] == "photonics"
            and note_after["project"] == PROJECT_ID
            and len(matching_edges) >= 1
            and tl["count"] == 2
        ),
        "backup_dir": str(backup_dir),
        "project_after": {
            "note_id": proj_after["note_id"] if proj_after else "",
            "domain": proj_after["domain"] if proj_after else "",
            "secondary_domains": proj_after.get("secondary_domains") if proj_after else [],
        },
        "note_after": {
            "note_id": note_after["note_id"] if note_after else "",
            "domain": note_after["domain"] if note_after else "",
            "secondary_domains": note_after.get("secondary_domains") if note_after else [],
            "project": note_after["project"] if note_after else "",
        },
        "belongs_to_edges": len(matching_edges),
        "filtered_timeline_count": tl["count"],
        "filtered_timeline_ids": [it["id"] for it in tl["items"]],
    }
    return report


def rollback_migration(backup_dir: Path = DEFAULT_BACKUP_DIR) -> dict:
    manifest_path = backup_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifiesto de respaldo no encontrado: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    restored = []
    for entry in manifest.get("files", []):
        src = Path(entry["backup_file"])
        dst = Path(entry["abs_path"])
        shutil.copy2(src, dst)
        restored.append({"rel_path": entry["rel_path"], "sha256": _sha256(dst)})
    eng = NeuralArchiveEngine(vault_root=Path(manifest["vault_root"]))
    eng.sync_incremental(force_full=True)
    return {"ok": True, "restored": restored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Migración reversible de Metasuperficies → Fotónica (Sección 6)")
    parser.add_argument("--apply", action="store_true", help="Aplica la migración con respaldo previo")
    parser.add_argument("--rollback", type=str, default="", help="Restaura desde el directorio de respaldo indicado")
    parser.add_argument("--backup-dir", type=str, default=str(DEFAULT_BACKUP_DIR))
    args = parser.parse_args()
    if args.rollback:
        print(json.dumps(rollback_migration(Path(args.rollback)), indent=2, ensure_ascii=False))
    elif args.apply:
        print(json.dumps(apply_migration(backup_dir=Path(args.backup_dir)), indent=2, ensure_ascii=False))
    else:
        parser.print_help()
