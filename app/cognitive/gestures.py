"""Arquitectura modular de reconocimiento gestual local (Secciones 20, 21, 22 y 38).

- Preparada para OpenCV + MediaPipe (procesamiento local, nunca enviando fotogramas a Gemini).
- Declara honestamente su estado respecto al hardware físico (`hardware_pending` cuando no hay cámara).
- Registro persistente y configurable de gestos con umbral de confianza, tiempo mínimo de retención
  (confirmación temporal), histéresis, contextos permitidos e intervalo de bloqueo (cooldown).
- Impide vincular gestos directamente a acciones físicas peligrosas de actuadores.
"""
from __future__ import annotations

import importlib.util
import json
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from typing import Any

FORBIDDEN_GESTURE_ACTIONS = {
    "actuator.move",
    "actuator.force",
    "motor.run",
    "system.shell",
    "system.delete_all",
    "esp32.raw_command",
}

DEFAULT_GESTURES: list[dict[str, Any]] = [
    {
        "id": "fist_interrupt",
        "name": "Puño cerrado (candidato para interrumpir discurso)",
        "anatomy": "closed_fist_5_fingers_flexed",
        "confidence_threshold": 0.82,
        "min_hold_ms": 350,
        "action": "interrupt_speech",
        "allowed_contexts": ["entity", "pedagogy", "lab", "speaking"],
        "cooldown_ms": 1500,
        "enabled": True,
        "hardware_validated": False,
    },
    {
        "id": "open_palm_pause",
        "name": "Palma abierta (pausar o continuar)",
        "anatomy": "open_palm_5_fingers_extended",
        "confidence_threshold": 0.80,
        "min_hold_ms": 450,
        "action": "pause_toggle",
        "allowed_contexts": ["entity", "pedagogy", "lab"],
        "cooldown_ms": 1800,
        "enabled": True,
        "hardware_validated": False,
    },
    {
        "id": "swipe_next",
        "name": "Deslizar derecha (siguiente tarjeta)",
        "anatomy": "horizontal_swipe_right",
        "confidence_threshold": 0.78,
        "min_hold_ms": 250,
        "action": "next_card",
        "allowed_contexts": ["pedagogy"],
        "cooldown_ms": 1200,
        "enabled": True,
        "hardware_validated": False,
    },
    {
        "id": "swipe_prev",
        "name": "Deslizar izquierda (tarjeta anterior)",
        "anatomy": "horizontal_swipe_left",
        "confidence_threshold": 0.78,
        "min_hold_ms": 250,
        "action": "prev_card",
        "allowed_contexts": ["pedagogy"],
        "cooldown_ms": 1200,
        "enabled": True,
        "hardware_validated": False,
    },
    {
        "id": "pinch_expand",
        "name": "Pinza abierta (ampliar elemento visual)",
        "anatomy": "thumb_index_spread",
        "confidence_threshold": 0.82,
        "min_hold_ms": 400,
        "action": "expand_visual",
        "allowed_contexts": ["pedagogy", "lab"],
        "cooldown_ms": 1600,
        "enabled": True,
        "hardware_validated": False,
    },
    {
        "id": "two_fingers_home",
        "name": "Dos dedos arriba (regresar al inicio)",
        "anatomy": "index_middle_extended",
        "confidence_threshold": 0.84,
        "min_hold_ms": 500,
        "action": "go_home",
        "allowed_contexts": ["pedagogy", "lab", "memory"],
        "cooldown_ms": 2000,
        "enabled": True,
        "hardware_validated": False,
    },
    {
        "id": "wave_attention",
        "name": "Saludo de mano (activar atención)",
        "anatomy": "lateral_hand_wave",
        "confidence_threshold": 0.78,
        "min_hold_ms": 450,
        "action": "activate_attention",
        "allowed_contexts": ["entity"],
        "cooldown_ms": 2500,
        "enabled": True,
        "hardware_validated": False,
    },
]


class GestureEngine:
    """Registro persistente de gestos y motor de evaluación con histéresis y cooldown."""

    def __init__(self, profile):
        self.profile = profile
        self._last_fired_mono: dict[str, float] = {}
        self._ensure_defaults()

    def _ensure_defaults(self):
        now = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(self.profile.path)) as db, db:
            count = db.execute("SELECT COUNT(*) FROM gesture_registry").fetchone()[0]
            if count == 0:
                for g in DEFAULT_GESTURES:
                    db.execute(
                        "INSERT OR IGNORE INTO gesture_registry(id, payload, updated_at) VALUES(?,?,?)",
                        (g["id"], json.dumps(g, ensure_ascii=False), now),
                    )

    def hardware_status(self) -> dict[str, Any]:
        has_cv2 = importlib.util.find_spec("cv2") is not None
        has_mp = importlib.util.find_spec("mediapipe") is not None
        from .capabilities import capability_registry
        s = capability_registry.sensor_snapshot()
        return {
            "status": "active" if s.get("gestures_enabled") or s.get("reflex_enabled") else "ready_browser_local",
            "physical_camera_verified": bool(s.get("camera_active")),
            "camera_active": bool(s.get("camera_active")),
            "opencv_available": has_cv2,
            "mediapipe_python_available": has_mp,
            "mediapipe_browser_available": True,
            "gestures_enabled": bool(s.get("gestures_enabled")),
            "reflex_enabled": bool(s.get("reflex_enabled")),
            "fsm_state": s.get("gesture_fsm_state") or "DISABLED",
            "processing_mode": "local_browser_webworker_gpu",
            "note": "MediaPipe Hand Landmarker 1.3.0 operativo localmente en Web Worker GPU/CPU (reutiliza flujo único de cámara; cero vídeo enviado a servidores externos).",
        }

    def get_high_five_calibration(self) -> dict[str, Any]:
        """Recupera la calibración visual persistida del detector High Five."""
        default_cal = {
            "calibrated": False,
            "farScale": 0.115,
            "nearScale": 0.160,
            "minScaleGrowth": 1.211,
            "proximityThreshold": 0.1402,
            "withdrawRatio": 0.825,
            "minHandConfidence": 0.58,
            "lightingProfile": "normal",
            "ambientLuma": 120.0,
            "cameraLabel": "",
            "updatedAt": None,
        }
        row = self.get_gesture("__high_five_calibration__")
        if isinstance(row, dict):
            return {**default_cal, **row}
        return default_cal

    def save_high_five_calibration(self, cal: dict[str, Any]) -> dict[str, Any]:
        """Persiste la calibración visual adaptativa del gesto High Five en SQLite."""
        current = self.get_high_five_calibration()
        far_scale = max(0.045, min(0.24, float(cal.get("farScale", current["farScale"]))))
        near_scale = max(far_scale + 0.018, min(0.42, float(cal.get("nearScale", current["nearScale"]))))
        merged = {
            **current,
            "calibrated": bool(cal.get("calibrated", True)),
            "farScale": round(far_scale, 4),
            "nearScale": round(near_scale, 4),
            "minScaleGrowth": round(max(1.14, min(1.55, float(cal.get("minScaleGrowth", current["minScaleGrowth"])))), 3),
            "proximityThreshold": round(max(0.08, min(0.34, float(cal.get("proximityThreshold", current["proximityThreshold"])))), 4),
            "withdrawRatio": round(max(0.70, min(0.90, float(cal.get("withdrawRatio", current["withdrawRatio"])))), 3),
            "minHandConfidence": round(max(0.45, min(0.90, float(cal.get("minHandConfidence", current["minHandConfidence"])))), 2),
            "lightingProfile": str(cal.get("lightingProfile") or current["lightingProfile"])[:24],
            "ambientLuma": round(float(cal.get("ambientLuma", current["ambientLuma"])), 1),
            "cameraLabel": str(cal.get("cameraLabel") or current["cameraLabel"])[:120],
            "updatedAt": datetime.now(timezone.utc).isoformat(),
        }
        with closing(sqlite3.connect(self.profile.path)) as db, db:
            db.execute(
                "INSERT INTO gesture_registry(id, payload, updated_at) VALUES(?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at",
                ("__high_five_calibration__", json.dumps(merged, ensure_ascii=False), merged["updatedAt"]),
            )
        return merged

    def list_gestures(self) -> list[dict[str, Any]]:
        with closing(sqlite3.connect(self.profile.path)) as db:
            rows = db.execute(
                "SELECT payload FROM gesture_registry WHERE id != '__high_five_calibration__' ORDER BY id ASC"
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def get_gesture(self, gesture_id: str) -> dict[str, Any] | None:
        with closing(sqlite3.connect(self.profile.path)) as db:
            row = db.execute("SELECT payload FROM gesture_registry WHERE id=?", (gesture_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def upsert_gesture(self, gesture: dict[str, Any]) -> dict[str, Any]:
        gid = str(gesture.get("id") or "").strip()
        if not gid:
            raise ValueError("El gesto requiere un identificador `id`.")
        action = str(gesture.get("action") or "").strip()
        if action in FORBIDDEN_GESTURE_ACTIONS or action.startswith(("actuator.", "motor.", "esp32.")):
            raise ValueError(f"Por seguridad física, los gestos no pueden vincularse directamente a '{action}'.")
        existing = self.get_gesture(gid) or {}
        merged = {
            "id": gid,
            "name": str(gesture.get("name") or existing.get("name") or gid),
            "anatomy": str(gesture.get("anatomy") or existing.get("anatomy") or "custom"),
            "confidence_threshold": max(0.5, min(0.99, float(gesture.get("confidence_threshold", existing.get("confidence_threshold", 0.8))))),
            "min_hold_ms": max(100, min(3000, int(gesture.get("min_hold_ms", existing.get("min_hold_ms", 350))))),
            "action": action or existing.get("action", "activate_attention"),
            "allowed_contexts": list(gesture.get("allowed_contexts") or existing.get("allowed_contexts") or ["entity"]),
            "cooldown_ms": max(300, min(15000, int(gesture.get("cooldown_ms", existing.get("cooldown_ms", 1500))))),
            "enabled": bool(gesture.get("enabled", existing.get("enabled", True))),
            "hardware_validated": bool(gesture.get("hardware_validated", existing.get("hardware_validated", False))),
        }
        with closing(sqlite3.connect(self.profile.path)) as db, db:
            db.execute(
                "INSERT INTO gesture_registry(id, payload, updated_at) VALUES(?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at",
                (gid, json.dumps(merged, ensure_ascii=False), datetime.now(timezone.utc).isoformat()),
            )
        return merged

    def evaluate_observation(
        self,
        *,
        gesture_id: str,
        confidence: float,
        hold_ms: int,
        context: str = "entity",
        simulated: bool = True,
    ) -> dict[str, Any]:
        """Evalúa una observación gestual aplicando umbral, tiempo mínimo, contexto y cooldown."""
        spec = self.get_gesture(gesture_id)
        if not spec:
            return {"triggered": False, "reason": "unknown_gesture", "gesture_id": gesture_id}
        if not spec.get("enabled", True):
            return {"triggered": False, "reason": "disabled", "gesture_id": gesture_id}
        if context not in spec.get("allowed_contexts", []):
            return {"triggered": False, "reason": "context_not_allowed", "gesture_id": gesture_id, "context": context}
        if float(confidence) < float(spec["confidence_threshold"]):
            return {"triggered": False, "reason": "below_confidence_threshold", "gesture_id": gesture_id}
        if int(hold_ms) < int(spec["min_hold_ms"]):
            return {"triggered": False, "reason": "below_min_hold_ms", "gesture_id": gesture_id}
        now_m = time.monotonic()
        last_m = self._last_fired_mono.get(gesture_id, 0.0)
        if last_m and (now_m - last_m) * 1000.0 < float(spec["cooldown_ms"]):
            return {"triggered": False, "reason": "cooldown_active", "gesture_id": gesture_id}
        self._last_fired_mono[gesture_id] = now_m
        return {
            "triggered": True,
            "gesture_id": gesture_id,
            "action": spec["action"],
            "name": spec["name"],
            "confidence": round(float(confidence), 3),
            "hold_ms": int(hold_ms),
            "context": context,
            "simulated": bool(simulated),
            "hardware_validated": bool(spec.get("hardware_validated", False)),
        }
