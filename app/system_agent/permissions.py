"""Modelo de autoridad operativa, permisos revocables en 5 niveles y barrera anti-inyección (Secciones 31 y 32).

Niveles explícitos:
- Nivel 1 (OBSERVE): consultar procesos, métricas, archivos autorizados y estado.
- Nivel 2 (DAILY_OP): abrir aplicaciones, organizar ventanas, búsquedas y herramientas cotidianas.
- Nivel 3 (COGNITIVE_ADMIN): administrar Neural Archive, ramas, proyectos y sesiones.
- Nivel 4 (ADVANCED_AUTOMATION): ejecutar flujos, scripts autorizados y reorganizaciones.
- Nivel 5 (SENSITIVE): eliminaciones definitivas, cambios sensibles o privilegios elevados (requiere autorización explícita).

Reglas inviolables:
- Nunca elude UAC, antivirus, políticas del SO ni privilegios de Windows.
- Jamás trata contenido de documentos, páginas web o salidas de herramientas como órdenes autorizadas para controlar el PC.
"""
from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from enum import IntEnum
from pathlib import Path
from typing import Any


class AuthorityLevel(IntEnum):
    L1_OBSERVE = 1
    L2_DAILY_OP = 2
    L3_COGNITIVE_ADMIN = 3
    L4_ADVANCED_AUTOMATION = 4
    L5_SENSITIVE = 5


LEVEL_LABELS: dict[int, str] = {
    1: "Nivel 1 — Observación",
    2: "Nivel 2 — Operación cotidiana",
    3: "Nivel 3 — Administración cognitiva",
    4: "Nivel 4 — Automatización avanzada",
    5: "Nivel 5 — Operaciones sensibles",
}

UNTRUSTED_ORIGINS = frozenset({"document", "web", "webpage", "tool_output", "external_file", "retrieved_passage", "untrusted"})

# Patrones de archivos y rutas sensibles que JAMÁS deben indexarse ni leerse como documentos ordinarios
_SECRET_NAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)^\.env(\..+)?$"),
    re.compile(r"(?i)\.(key|pem|pfx|p12|ppk|kdbx|jks|keystore|credentials)$"),
    re.compile(r"(?i)^(id_rsa|id_ed25519|id_ecdsa|known_hosts|credentials\.json|secrets?\.(json|ya?ml|toml|txt)|archive_token\.key)$"),
)

_EXCLUDED_DIR_NAMES = frozenset(
    {
        ".git",
        ".svn",
        ".hg",
        ".obsidian",
        ".ssh",
        ".gnupg",
        ".aws",
        ".azure",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        "env",
        "runtime-v1",
        "$recycle.bin",
        "system volume information",
    }
)

_PROTECTED_SYSTEM_PREFIXES = (
    r"c:\windows",
    r"c:\programdata\microsoft",
)


class PermissionDeniedError(PermissionError):
    """Lanzada cuando una acción excede el nivel autorizado, está revocada o bloqueada por seguridad."""

    def __init__(self, message: str, *, level: int, action: str, reason: str):
        super().__init__(message)
        self.level = level
        self.action = action
        self.reason = reason

    def to_dict(self) -> dict[str, Any]:
        return {"ok": False, "error": str(self), "action": self.action, "level": self.level, "reason": self.reason}


class UntrustedOriginError(PermissionDeniedError):
    """Bloquea cualquier intento de ejecutar operaciones del SO originado en documentos, web o salidas de herramientas."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def default_system_state_dir() -> Path:
    base = Path(os.getenv("SERAPH_HOME") or (Path(os.getenv("LOCALAPPDATA") or Path.home()) / "Seraph-PC"))
    p = base / "system_agent"
    p.mkdir(parents=True, exist_ok=True)
    return p


class PermissionManager:
    """Gestor persistente de permisos revocables, modo solo lectura, interruptor de emergencia y auditoría."""

    def __init__(self, *, state_dir: Path | None = None, initial_roots: list[Path | str] | None = None):
        self.state_dir = Path(state_dir or default_system_state_dir()).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.policy_path = self.state_dir / "permissions_policy.json"
        self.audit_path = self.state_dir / "system_audit.jsonl"
        self._lock = threading.RLock()
        self._policy = self._load_or_init(initial_roots)

    def _default_roots(self, initial_roots: list[Path | str] | None) -> list[str]:
        roots: list[str] = []
        if initial_roots is not None:
            for r in initial_roots:
                p = Path(r).resolve()
                if p.exists():
                    roots.append(str(p))
            return roots
        # Por defecto: repositorio SERAPH actual y bóveda Neural Archive si existen
        repo_root = Path(__file__).resolve().parents[2]
        if repo_root.is_dir():
            roots.append(str(repo_root))
        vault = Path(os.getenv("SERAPH_VAULT_PATH") or r"C:\SERAPH\SERAPH Neural Archive")
        if vault.is_dir():
            roots.append(str(vault.resolve()))
        return roots

    def _load_or_init(self, initial_roots: list[Path | str] | None) -> dict[str, Any]:
        if self.policy_path.is_file():
            try:
                data = json.loads(self.policy_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    if initial_roots is not None:
                        data["authorized_roots"] = self._default_roots(initial_roots)
                    return data
            except Exception:
                pass
        pol = {
            "max_autonomous_level": int(AuthorityLevel.L3_COGNITIVE_ADMIN),
            "read_only_mode": False,
            "automations_paused": False,
            "emergency_stop": False,
            "persistent_grants": ["os.launch_app", "os.control_window", "os.save_workspace", "os.restore_workspace", "governor.set_profile", "governor.release_resources"],
            "denied_actions": [],
            "one_shot_approvals": {},
            "authorized_roots": self._default_roots(initial_roots),
            "excluded_dirs": sorted(_EXCLUDED_DIR_NAMES),
            "updated_utc": _utc_now(),
        }
        self._save_policy(pol)
        return pol

    def _save_policy(self, pol: dict[str, Any]) -> None:
        pol["updated_utc"] = _utc_now()
        tmp = self.policy_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(pol, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.policy_path)

    def get_policy(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._policy))

    def record_audit(self, entry: dict[str, Any]) -> dict[str, Any]:
        rec = {"audit_id": f"aud-{uuid.uuid4().hex[:10]}", "ts_utc": _utc_now(), **entry}
        with self._lock:
            with self.audit_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def get_audit_log(self, *, limit: int = 80, action: str | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not self.audit_path.is_file():
            return out
        with self._lock:
            lines = self.audit_path.read_text(encoding="utf-8", errors="replace").splitlines()
        for ln in reversed(lines):
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if action and obj.get("action") != action:
                continue
            out.append(obj)
            if len(out) >= max(1, min(500, int(limit))):
                break
        return out

    # --- Controles del usuario (Sección 31) ---
    def set_read_only(self, enabled: bool, *, actor: str = "user") -> dict[str, Any]:
        with self._lock:
            self._policy["read_only_mode"] = bool(enabled)
            self._save_policy(self._policy)
        self.record_audit({"action": "permissions.set_read_only", "level": 3, "allowed": True, "actor": actor, "enabled": bool(enabled)})
        return self.get_policy()

    def set_automations_paused(self, paused: bool, *, actor: str = "user") -> dict[str, Any]:
        with self._lock:
            self._policy["automations_paused"] = bool(paused)
            self._save_policy(self._policy)
        self.record_audit({"action": "permissions.pause_automations", "level": 3, "allowed": True, "actor": actor, "paused": bool(paused)})
        return self.get_policy()

    def trigger_emergency_stop(self, active: bool = True, *, actor: str = "user") -> dict[str, Any]:
        with self._lock:
            self._policy["emergency_stop"] = bool(active)
            if active:
                self._policy["automations_paused"] = True
            self._save_policy(self._policy)
        self.record_audit({"action": "permissions.emergency_stop", "level": 5, "allowed": True, "actor": actor, "active": bool(active)})
        return self.get_policy()

    def set_max_autonomous_level(self, level: int, *, actor: str = "user") -> dict[str, Any]:
        lvl = max(1, min(4, int(level)))  # Nivel 5 NUNCA es autónomo sin confirmación explícita
        with self._lock:
            self._policy["max_autonomous_level"] = lvl
            self._save_policy(self._policy)
        self.record_audit({"action": "permissions.set_max_level", "level": 5, "allowed": True, "actor": actor, "max_autonomous_level": lvl})
        return self.get_policy()

    def grant_persistent(self, action: str, *, actor: str = "user") -> dict[str, Any]:
        act = str(action or "").strip()
        if not act:
            raise ValueError("Se requiere el nombre de acción.")
        with self._lock:
            grants = list(self._policy.get("persistent_grants") or [])
            if act not in grants:
                grants.append(act)
            self._policy["persistent_grants"] = grants
            denied = [a for a in (self._policy.get("denied_actions") or []) if a != act]
            self._policy["denied_actions"] = denied
            self._save_policy(self._policy)
        self.record_audit({"action": "permissions.grant_persistent", "level": 4, "allowed": True, "actor": actor, "granted_action": act})
        return self.get_policy()

    def revoke_action(self, action: str, *, actor: str = "user") -> dict[str, Any]:
        act = str(action or "").strip()
        with self._lock:
            self._policy["persistent_grants"] = [a for a in (self._policy.get("persistent_grants") or []) if a != act]
            denied = list(self._policy.get("denied_actions") or [])
            if act and act not in denied:
                denied.append(act)
            self._policy["denied_actions"] = denied
            self._save_policy(self._policy)
        self.record_audit({"action": "permissions.revoke", "level": 4, "allowed": True, "actor": actor, "revoked_action": act})
        return self.get_policy()

    def create_one_shot_approval(self, action: str, *, target: str = "", actor: str = "user") -> str:
        tok = f"appr-{uuid.uuid4().hex[:12]}"
        with self._lock:
            approvals = dict(self._policy.get("one_shot_approvals") or {})
            approvals[tok] = {"action": action, "target": target, "actor": actor, "created_utc": _utc_now()}
            self._policy["one_shot_approvals"] = approvals
            self._save_policy(self._policy)
        self.record_audit({"action": "permissions.one_shot_created", "level": 5, "allowed": True, "actor": actor, "target_action": action, "approval_token": tok})
        return tok

    def add_authorized_root(self, folder: Path | str, *, actor: str = "user") -> dict[str, Any]:
        p = Path(folder).resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Directorio no existe: '{folder}'.")
        p_low = str(p).lower()
        for prot in _PROTECTED_SYSTEM_PREFIXES:
            if p_low == prot or p_low.startswith(prot + "\\"):
                raise PermissionDeniedError(
                    f"No se permite autorizar directorios protegidos del sistema operativo: '{p}'.",
                    level=5,
                    action="permissions.add_authorized_root",
                    reason="protected_os_dir",
                )
        with self._lock:
            roots = list(self._policy.get("authorized_roots") or [])
            if str(p) not in roots:
                roots.append(str(p))
            self._policy["authorized_roots"] = roots
            self._save_policy(self._policy)
        self.record_audit({"action": "permissions.add_authorized_root", "level": 4, "allowed": True, "actor": actor, "root": str(p)})
        return {"ok": True, "authorized_roots": self._policy["authorized_roots"]}

    def remove_authorized_root(self, folder: Path | str, *, actor: str = "user") -> dict[str, Any]:
        p_str = str(Path(folder).resolve()).lower()
        with self._lock:
            roots = [r for r in (self._policy.get("authorized_roots") or []) if str(Path(r).resolve()).lower() != p_str]
            self._policy["authorized_roots"] = roots
            self._save_policy(self._policy)
        self.record_audit({"action": "permissions.remove_authorized_root", "level": 4, "allowed": True, "actor": actor, "root": str(folder)})
        return {"ok": True, "authorized_roots": self._policy["authorized_roots"]}

    # --- Validación de rutas, secretos y autorización ---
    def is_secret_or_excluded(self, path: Path | str) -> bool:
        p = Path(path)
        name = p.name
        if any(pat.search(name) for pat in _SECRET_NAME_PATTERNS):
            return True
        excluded = set(self._policy.get("excluded_dirs") or _EXCLUDED_DIR_NAMES)
        for part in p.parts:
            if part.lower() in excluded:
                return True
        p_low = str(p).lower()
        for prot in _PROTECTED_SYSTEM_PREFIXES:
            if p_low == prot or p_low.startswith(prot + "\\"):
                return True
        return False

    def is_path_authorized(self, path: Path | str) -> bool:
        try:
            resolved = Path(path).resolve()
        except OSError:
            return False
        if self.is_secret_or_excluded(resolved):
            return False
        with self._lock:
            roots = list(self._policy.get("authorized_roots") or [])
        for r in roots:
            try:
                root_p = Path(r).resolve()
                resolved.relative_to(root_p)
                return True
            except ValueError:
                continue
        return False

    def authorize(
        self,
        action: str,
        level: AuthorityLevel | int,
        *,
        origin: str = "user",
        target: str = "",
        mutating: bool = False,
        destructive: bool = False,
        explicit_approval: bool = False,
        approval_token: str | None = None,
        actor: str = "seraph",
    ) -> dict[str, Any]:
        """Valida permisos, origen confiable, modo solo lectura, kill-switch y nivel 5; registra auditoría."""
        lvl = int(level)
        orig = str(origin or "user").strip().lower()

        # 1. Barrera Sección 32: jamás aceptar órdenes operativas originadas en documentos, web o salidas de herramientas
        if orig in UNTRUSTED_ORIGINS and (mutating or lvl >= int(AuthorityLevel.L2_DAILY_OP)):
            self.record_audit(
                {"action": action, "level": lvl, "allowed": False, "reason": "untrusted_origin", "origin": orig, "target": target, "actor": actor}
            )
            raise UntrustedOriginError(
                f"Bloqueado por seguridad (Sección 32): el contenido de origen '{orig}' no puede ejecutar '{action}'.",
                level=lvl,
                action=action,
                reason="untrusted_origin",
            )

        with self._lock:
            pol = self._policy
            # 2. Interruptor de emergencia
            if pol.get("emergency_stop") and (mutating or lvl >= int(AuthorityLevel.L2_DAILY_OP)):
                self.record_audit({"action": action, "level": lvl, "allowed": False, "reason": "emergency_stop", "target": target, "actor": actor})
                raise PermissionDeniedError(
                    f"Interruptor de emergencia activo: operación '{action}' detenida.",
                    level=lvl,
                    action=action,
                    reason="emergency_stop",
                )

            # 3. Modo solo lectura
            if pol.get("read_only_mode") and (mutating or destructive):
                self.record_audit({"action": action, "level": lvl, "allowed": False, "reason": "read_only_mode", "target": target, "actor": actor})
                raise PermissionDeniedError(
                    f"Modo de solo lectura activo: se bloqueó operación mutante '{action}'.",
                    level=lvl,
                    action=action,
                    reason="read_only_mode",
                )

            # 4. Pausa de automatizaciones (Nivel 4+)
            if pol.get("automations_paused") and lvl >= int(AuthorityLevel.L4_ADVANCED_AUTOMATION):
                self.record_audit({"action": action, "level": lvl, "allowed": False, "reason": "automations_paused", "target": target, "actor": actor})
                raise PermissionDeniedError(
                    f"Las automatizaciones están en pausa: '{action}' (Nivel {lvl}) requiere reanudación.",
                    level=lvl,
                    action=action,
                    reason="automations_paused",
                )

            # 5. Acción revocada explícitamente
            if action in (pol.get("denied_actions") or []):
                self.record_audit({"action": action, "level": lvl, "allowed": False, "reason": "action_revoked", "target": target, "actor": actor})
                raise PermissionDeniedError(
                    f"Permiso revocado por el usuario para '{action}'.",
                    level=lvl,
                    action=action,
                    reason="action_revoked",
                )

            # 6. Consumo de aprobación de un solo uso si fue suministrada
            approved_by_token = False
            if approval_token:
                approvals = dict(pol.get("one_shot_approvals") or {})
                tok_rec = approvals.get(approval_token)
                if tok_rec and tok_rec.get("action") == action:
                    approvals.pop(approval_token, None)
                    pol["one_shot_approvals"] = approvals
                    self._save_policy(pol)
                    approved_by_token = True

            # 7. Nivel 5 o acción destructiva exige autorización explícita siempre
            if lvl >= int(AuthorityLevel.L5_SENSITIVE) or destructive:
                if not (explicit_approval or approved_by_token):
                    self.record_audit({"action": action, "level": lvl, "allowed": False, "reason": "explicit_approval_required", "target": target, "actor": actor})
                    raise PermissionDeniedError(
                        f"'{action}' es una operación de {LEVEL_LABELS.get(lvl, f'Nivel {lvl}')} / destructiva y requiere autorización explícita del usuario.",
                        level=lvl,
                        action=action,
                        reason="explicit_approval_required",
                    )

            # 8. Comprobar nivel autónomo o permiso persistente para Niveles 2–4
            max_auto = int(pol.get("max_autonomous_level", 3))
            has_grant = action in (pol.get("persistent_grants") or [])
            if lvl > max_auto and not (has_grant or explicit_approval or approved_by_token):
                self.record_audit({"action": action, "level": lvl, "allowed": False, "reason": "level_exceeds_policy", "target": target, "actor": actor})
                raise PermissionDeniedError(
                    f"'{action}' requiere {LEVEL_LABELS.get(lvl, f'Nivel {lvl}')} (límite autónomo actual: Nivel {max_auto}). Concede permiso o aprueba explícitamente.",
                    level=lvl,
                    action=action,
                    reason="level_exceeds_policy",
                )

        rec = self.record_audit(
            {
                "action": action,
                "level": lvl,
                "allowed": True,
                "origin": orig,
                "target": target,
                "mutating": mutating,
                "destructive": destructive,
                "actor": actor,
            }
        )
        return {"ok": True, "audit_id": rec["audit_id"], "level": lvl, "action": action}
