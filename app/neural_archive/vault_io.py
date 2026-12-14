"""Acceso seguro, atómico y concurrente a la bóveda de Obsidian (sin dependencias de Windows).

Implementa Sección 15 (Seguridad e integridad documental):
- Cárcel estricta de rutas reales (`resolve_safe_path`) bloqueando escapes, rutas absolutas,
  enlaces simbólicos fuera de la raíz y rutas internas sensibles.
- Revisiones por hash SHA-256 + detección de revisiones obsoletas (`StaleNoteRevisionError`).
- Escritura atómica mediante archivo temporal contiguo + `fsync` + `os.replace`.
- Claves de idempotencia para evitar escrituras duplicadas.
- Respaldo versionado fuera de la bóveda antes de modificaciones destructivas y restauración.
- Bitácora persistente de operaciones en JSONL fuera de la bóveda (sin secretos).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class PathSecurityError(ValueError):
    """Se lanza cuando una ruta intenta escapar de la raíz autorizada de la bóveda."""


class StaleNoteRevisionError(ValueError):
    """Se lanza cuando la revisión esperada no coincide con la revisión actual en disco."""

    def __init__(
        self,
        message: str,
        *,
        rel_path: str,
        expected_revision: str,
        actual_revision: str,
        note_id: str = "",
    ):
        super().__init__(message)
        self.rel_path = rel_path
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision
        self.note_id = note_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "status": "stale_revision",
            "error": str(self),
            "note_id": self.note_id,
            "rel_path": self.rel_path,
            "expected_revision": self.expected_revision,
            "actual_revision": self.actual_revision,
        }


class DestructiveConfirmationRequired(PermissionError):
    """Se lanza cuando se intenta una operación destructiva sin confirmación explícita."""

    def __init__(self, message: str, *, rel_path: str, action: str):
        super().__init__(message)
        self.rel_path = rel_path
        self.action = action


def compute_content_revision(content: str | bytes) -> str:
    data = content.encode("utf-8") if isinstance(content, str) else content
    return hashlib.sha256(data).hexdigest()[:16]


def _normalize_rel_input(rel_path: str) -> str:
    raw = str(rel_path or "").strip()
    if not raw:
        raise PathSecurityError("La ruta relativa no puede estar vacía.")
    if "\x00" in raw:
        raise PathSecurityError("La ruta contiene caracteres nulos no permitidos.")
    # Bloquear rutas absolutas POSIX o Windows (C:\, \\server\share, /etc/...)
    if raw.startswith(("/", "\\")) or (len(raw) >= 2 and raw[1] == ":"):
        raise PathSecurityError(f"Ruta absoluta rechazada (solo rutas relativas a la bóveda): '{raw}'.")
    parts = [p for p in raw.replace("\\", "/").split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        raise PathSecurityError(f"Escape de directorio ('..') rechazado: '{raw}'.")
    return "/".join(parts)


class SafeVaultIO:
    """Capa de acceso atómico y auditado a archivos dentro de una única raíz de bóveda."""

    # Prefijos prohibidos para operaciones documentales regulares
    PROTECTED_PREFIXES = (".obsidian/", ".git/", ".trash/")

    def __init__(
        self,
        vault_root: Path,
        *,
        state_dir: Path,
        backup_dir: Path | None = None,
    ):
        self.vault_root = Path(vault_root).resolve()
        if not self.vault_root.exists() or not self.vault_root.is_dir():
            raise FileNotFoundError(f"La raíz de la bóveda no existe o no es un directorio: {self.vault_root}")
        self.state_dir = Path(state_dir).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.backup_dir = Path(backup_dir).resolve() if backup_dir else (self.state_dir / "backups")
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        self.ops_log_path = self.state_dir / "operations.jsonl"

        self._lock_guard = threading.Lock()
        self._path_locks: dict[str, threading.RLock] = {}
        self._idempotency: dict[str, dict[str, Any]] = {}

    def _lock_for(self, norm_rel: str) -> threading.RLock:
        key = norm_rel.lower()
        with self._lock_guard:
            lk = self._path_locks.get(key)
            if lk is None:
                lk = threading.RLock()
                self._path_locks[key] = lk
            return lk

    def resolve_safe_path(self, rel_path: str, *, allow_internal: bool = False) -> tuple[str, Path]:
        """Valida ruta relativa, resuelve enlaces simbólicos/uniones y exige pertenencia a `vault_root`."""
        norm_rel = _normalize_rel_input(rel_path)
        if not allow_internal:
            low = norm_rel.lower()
            for pref in self.PROTECTED_PREFIXES:
                if low == pref.rstrip("/") or low.startswith(pref):
                    raise PathSecurityError(f"Acceso documental denegado a ruta protegida: '{norm_rel}'.")

        candidate = self.vault_root.joinpath(*norm_rel.split("/"))
        # Verificar todos los padres existentes contra symlinks/uniones que apunten fuera de la bóveda
        check = candidate
        while True:
            if check.exists() or check.is_symlink():
                real_check = check.resolve()
                try:
                    real_check.relative_to(self.vault_root)
                except ValueError as exc:
                    raise PathSecurityError(
                        f"La ruta '{norm_rel}' resuelve fuera de la bóveda autorizada ({real_check})."
                    ) from exc
                break
            parent = check.parent
            if parent == check:
                break
            check = parent

        real_full = candidate.resolve(strict=False)
        try:
            real_full.relative_to(self.vault_root)
        except ValueError as exc:
            raise PathSecurityError(
                f"Destino final '{real_full}' fuera de la raíz autorizada '{self.vault_root}'."
            ) from exc
        return norm_rel, real_full

    def read_text(self, rel_path: str) -> tuple[str, str, str]:
        """Lee archivo UTF-8 y retorna `(norm_rel, content, revision_sha16)`."""
        norm_rel, full = self.resolve_safe_path(rel_path)
        if not full.is_file():
            raise FileNotFoundError(f"Archivo no encontrado en la bóveda: '{norm_rel}'.")
        data = full.read_bytes()
        text = data.decode("utf-8")
        return norm_rel, text, compute_content_revision(data)

    def create_backup_snapshot(self, rel_path: str, *, reason: str = "manual") -> str:
        """Guarda copia versionada fuera de la bóveda preservando la ruta relativa."""
        norm_rel, full = self.resolve_safe_path(rel_path)
        if not full.is_file():
            raise FileNotFoundError(f"No se puede respaldar un archivo inexistente: '{norm_rel}'.")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        snap_id = f"{stamp}_{uuid.uuid4().hex[:6]}"
        dest = self.backup_dir / "files" / snap_id / Path(*norm_rel.split("/"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(full, dest)
        meta_file = dest.parent / (dest.name + ".meta.json")
        meta_file.write_text(
            json.dumps(
                {
                    "snapshot_id": snap_id,
                    "rel_path": norm_rel,
                    "reason": reason,
                    "revision": compute_content_revision(full.read_bytes()),
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return str(dest)

    def create_full_vault_backup(self, *, label: str = "checkpoint") -> dict[str, Any]:
        """Crea un respaldo completo verificable fuera de la bóveda."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest_dir = self.backup_dir / "full" / f"{stamp}_{label}_{uuid.uuid4().hex[:4]}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        for root, _dirs, files in os.walk(self.vault_root):
            rel_root = Path(root).relative_to(self.vault_root)
            out_root = dest_dir / rel_root
            out_root.mkdir(parents=True, exist_ok=True)
            for fname in files:
                if fname.startswith(".seraph_tmp_"):
                    continue
                src_f = Path(root) / fname
                shutil.copy2(src_f, out_root / fname)
                copied += 1
        return {
            "ok": True,
            "backup_dir": str(dest_dir),
            "files_copied": copied,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }

    def restore_from_snapshot(self, snapshot_path: str, rel_path: str, *, actor: str = "user") -> dict[str, Any]:
        """Restaura un archivo desde una copia de seguridad ubicada dentro de `backup_dir`."""
        snap = Path(snapshot_path).resolve()
        try:
            snap.relative_to(self.backup_dir)
        except ValueError as exc:
            raise PathSecurityError("La ruta del respaldo no pertenece al directorio de copias autorizado.") from exc
        if not snap.is_file():
            raise FileNotFoundError(f"Respaldo no encontrado: {snap}")
        content = snap.read_text(encoding="utf-8")
        return self.write_text_atomic(
            rel_path,
            content,
            actor=actor,
            provenance=f"restore:{snap.name}",
            operation="restore",
            backup_before_overwrite=True,
        )

    def write_text_atomic(
        self,
        rel_path: str,
        content: str,
        *,
        expected_revision: str | None = None,
        must_not_exist: bool = False,
        idempotency_key: str | None = None,
        actor: str = "seraph",
        provenance: str = "neural-archive-engine",
        note_id: str = "",
        operation: str = "write",
        backup_before_overwrite: bool = True,
    ) -> dict[str, Any]:
        """Escribe UTF-8 de forma atómica verificando revisión esperada e idempotencia."""
        if idempotency_key:
            with self._lock_guard:
                cached = self._idempotency.get(idempotency_key)
                if cached is not None:
                    return {**cached, "idempotent_replay": True}

        norm_rel, full = self.resolve_safe_path(rel_path)
        lock = self._lock_for(norm_rel)
        with lock:
            existed = full.is_file()
            if must_not_exist and existed:
                raise FileExistsError(f"El archivo ya existe en la bóveda: '{norm_rel}'.")

            prev_rev = ""
            backup_path = ""
            if existed:
                prev_bytes = full.read_bytes()
                prev_rev = compute_content_revision(prev_bytes)
                if expected_revision is not None and expected_revision != prev_rev:
                    raise StaleNoteRevisionError(
                        f"Conflicto de revisión en '{norm_rel}': esperada '{expected_revision}', actual '{prev_rev}'.",
                        rel_path=norm_rel,
                        expected_revision=expected_revision,
                        actual_revision=prev_rev,
                        note_id=note_id,
                    )
                if backup_before_overwrite:
                    backup_path = self.create_backup_snapshot(norm_rel, reason=operation)
            elif expected_revision:
                raise StaleNoteRevisionError(
                    f"Se esperaba revisión '{expected_revision}', pero '{norm_rel}' no existe.",
                    rel_path=norm_rel,
                    expected_revision=expected_revision,
                    actual_revision="",
                    note_id=note_id,
                )

            payload = content.encode("utf-8")
            new_rev = compute_content_revision(payload)
            full.parent.mkdir(parents=True, exist_ok=True)

            # Escritura atómica a archivo temporal contiguo + fsync + replace
            tmp_path = full.parent / f".seraph_tmp_{uuid.uuid4().hex[:10]}"
            try:
                with open(tmp_path, "wb") as fh:
                    fh.write(payload)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, full)
            except Exception:
                try:
                    if tmp_path.exists():
                        tmp_path.unlink()
                except OSError:
                    pass
                raise

            op_id = f"op-{uuid.uuid4().hex[:10]}"
            record = {
                "ok": True,
                "op_id": op_id,
                "operation": operation,
                "rel_path": norm_rel,
                "note_id": note_id,
                "actor": actor,
                "provenance": provenance,
                "prev_revision": prev_rev,
                "revision": new_rev,
                "backup_path": backup_path,
                "ts_utc": datetime.now(timezone.utc).isoformat(),
                "idempotent_replay": False,
            }
            self._append_op_log(record)
            if idempotency_key:
                with self._lock_guard:
                    self._idempotency[idempotency_key] = dict(record)
            return record

    def delete_file_safe(
        self,
        rel_path: str,
        *,
        confirm_destructive: bool = False,
        expected_revision: str | None = None,
        actor: str = "user",
        provenance: str = "explicit-delete",
    ) -> dict[str, Any]:
        """Elimina un archivo SOLO con confirmación explícita y respaldo previo fuera de la bóveda."""
        norm_rel, full = self.resolve_safe_path(rel_path)
        if not confirm_destructive:
            raise DestructiveConfirmationRequired(
                f"Operación destructiva rechazada sin confirmación explícita (`confirm_destructive=True`): eliminar '{norm_rel}'.",
                rel_path=norm_rel,
                action="delete",
            )
        lock = self._lock_for(norm_rel)
        with lock:
            if not full.is_file():
                raise FileNotFoundError(f"Archivo no encontrado: '{norm_rel}'.")
            prev_rev = compute_content_revision(full.read_bytes())
            if expected_revision is not None and expected_revision != prev_rev:
                raise StaleNoteRevisionError(
                    f"Conflicto de revisión al eliminar '{norm_rel}'.",
                    rel_path=norm_rel,
                    expected_revision=expected_revision,
                    actual_revision=prev_rev,
                )
            backup_path = self.create_backup_snapshot(norm_rel, reason="delete")
            full.unlink()
            record = {
                "ok": True,
                "op_id": f"op-{uuid.uuid4().hex[:10]}",
                "operation": "delete",
                "rel_path": norm_rel,
                "note_id": "",
                "actor": actor,
                "provenance": provenance,
                "prev_revision": prev_rev,
                "revision": "",
                "backup_path": backup_path,
                "ts_utc": datetime.now(timezone.utc).isoformat(),
            }
            self._append_op_log(record)
            return record

    def list_vault_files(self, *, extensions: tuple[str, ...] = (".md", ".canvas", ".base")) -> list[dict[str, Any]]:
        """Enumera archivos canónicos dentro de la bóveda excluyendo `.obsidian` y temporales."""
        out: list[dict[str, Any]] = []
        for root, dirs, files in os.walk(self.vault_root):
            # Podar directorios internos
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            rel_root = Path(root).relative_to(self.vault_root)
            for fname in files:
                if fname.startswith("."):
                    continue
                low = fname.lower()
                if extensions and not any(low.endswith(ext) for ext in extensions):
                    continue
                full = Path(root) / fname
                try:
                    st = full.stat()
                except OSError:
                    continue
                rel = (rel_root / fname).as_posix() if str(rel_root) != "." else fname
                out.append(
                    {
                        "rel_path": rel,
                        "ext": full.suffix.lower(),
                        "size": st.st_size,
                        "mtime_ns": st.st_mtime_ns,
                    }
                )
        out.sort(key=lambda x: x["rel_path"].lower())
        return out

    def recent_operations(self, limit: int = 30) -> list[dict[str, Any]]:
        if not self.ops_log_path.is_file():
            return []
        lines = self.ops_log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        items: list[dict[str, Any]] = []
        for ln in lines[-max(1, min(200, limit)) :]:
            try:
                items.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
        items.reverse()
        return items

    def _append_op_log(self, entry: dict[str, Any]) -> None:
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with self._lock_guard:
            with open(self.ops_log_path, "a", encoding="utf-8") as fh:
                fh.write(line)
