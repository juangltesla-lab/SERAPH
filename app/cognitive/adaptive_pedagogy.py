"""SERAPH V4 — Motor Pedagógico Adaptativo Universal y SERAPH Education Preview (Secciones 6 y 23).

Arquitectura transversal (generalizable a matemáticas, física, química, astronomía,
ingeniería, programación, estadística, robótica y cualquier otra disciplina):

- 6 modos flexibles de interacción (`InteractionMode`):
  `conversacional`, `tutor`, `docente_asistente`, `investigador`, `demostracion`, `consulta_rapida`.
- Perfiles independientes de interlocutor (`LearnerProfile`): jamás mezcla el nivel avanzado
  del usuario principal (Juan / «Jefe») con el de sus estudiantes o sesiones educativas.
- Regla epistémica pedagógica (Sec. 6.1): jamás asume comprensión por silencio; actualiza
  `confirmed_progress` y `observed_difficulties` solo con preguntas, respuestas, ejercicios o
  correcciones reales.
- Modo seguro de clase (`class_safe_mode`, Sec. 23.1) para `SERAPH Education Preview`:
  control inmediato de respaldo de voz (Piper offline / solo texto+pizarra) y estabilidad.
"""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .. import config


class InteractionMode(str, Enum):
    CONVERSACIONAL = "conversacional"
    TUTOR = "tutor"
    DOCENTE_ASISTENTE = "docente_asistente"
    INVESTIGADOR = "investigador"
    DEMOSTRACION = "demostracion"
    CONSULTA_RAPIDA = "consulta_rapida"


VALID_LEVELS = (
    "sin_conocimientos",
    "principiante",
    "universitario",
    "avanzado",
    "investigador",
)


@dataclass
class LearnerProfile:
    learner_id: str
    name: str
    is_primary_user: bool = False
    level: str = "principiante"
    discipline: str = "general"
    goals: list[str] = field(default_factory=list)
    known_concepts: list[str] = field(default_factory=list)
    observed_difficulties: list[str] = field(default_factory=list)
    confirmed_progress: list[str] = field(default_factory=list)
    pending_topics: list[str] = field(default_factory=list)
    preferred_depth: str = "equilibrada"
    interactions_count: int = 0
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClassSafeBackupConfig:
    enabled: bool = False
    voice_policy: str = "auto_piper"  # auto_piper | piper_only | text_only
    keep_visuals_on_voice_error: bool = True
    teacher_pacing: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_CONFUSION_RE = re.compile(
    r"\b(no\s+entiendo|no\s+entend[ií]|me\s+perd[ií]|expl[ií]calo\s+de\s+otra\s+forma|"
    r"otra\s+analog[ií]a|m[aá]s\s+sencillo|m[aá]s\s+despacio|por\s+qu[eé]\s+sali[oó]|"
    r"de\s+d[oó]nde\s+sali[oó]|no\s+me\s+qued[oó]\s+claro|confundid[oa])\b",
    re.I,
)
_UNDERSTOOD_RE = re.compile(
    r"\b(ahora\s+s[ií]\s+entend[ií]|ya\s+entend[ií]|me\s+qued[oó]\s+claro|claro,\s+entonces|"
    r"o\s+sea\s+que|si\s+entend[ií]\s+bien|entendido,\s+sigamos|perfecto,\s+avancemos)\b",
    re.I,
)


class EducationStateManager:
    """Gestor persistente de perfiles educativos, modo de interacción y modo seguro de clase."""

    def __init__(self, path: Path | None = None):
        self._path = path or (config.DATA / "education_state.json")
        self._lock = threading.Lock()
        self.interaction_mode: InteractionMode = InteractionMode.CONVERSACIONAL
        self.active_learner_id: str = "juan_principal"
        self.safe_mode: ClassSafeBackupConfig = ClassSafeBackupConfig()
        self.learners: dict[str, LearnerProfile] = {
            "juan_principal": LearnerProfile(
                learner_id="juan_principal",
                name="Juan",
                is_primary_user=True,
                level="avanzado",
                discipline="general",
                goals=["Investigación científica", "Ingeniería física y mecatrónica"],
                preferred_depth="rigurosa",
            ),
            "estudiante_clase": LearnerProfile(
                learner_id="estudiante_clase",
                name="Estudiante / Clase",
                is_primary_user=False,
                level="sin_conocimientos",
                discipline="Matemáticas",
                goals=["Comprensión intuitiva y progresiva de los conceptos fundamentales"],
                preferred_depth="progresiva",
            ),
        }
        self._load()

    def _load(self) -> None:
        if not self._path.is_file():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            mode_val = str(data.get("interaction_mode") or "conversacional")
            if mode_val in {m.value for m in InteractionMode}:
                self.interaction_mode = InteractionMode(mode_val)
            if isinstance(data.get("safe_mode"), dict):
                sm = data["safe_mode"]
                self.safe_mode = ClassSafeBackupConfig(
                    enabled=bool(sm.get("enabled", False)),
                    voice_policy=str(sm.get("voice_policy") or "auto_piper"),
                    keep_visuals_on_voice_error=bool(sm.get("keep_visuals_on_voice_error", True)),
                    teacher_pacing=bool(sm.get("teacher_pacing", True)),
                )
            if isinstance(data.get("learners"), dict):
                for lid, item in data["learners"].items():
                    if isinstance(item, dict) and item.get("learner_id"):
                        self.learners[lid] = LearnerProfile(
                            learner_id=str(item["learner_id"]),
                            name=str(item.get("name") or lid),
                            is_primary_user=bool(item.get("is_primary_user", lid == "juan_principal")),
                            level=str(item.get("level") or "principiante"),
                            discipline=str(item.get("discipline") or "general"),
                            goals=list(item.get("goals") or []),
                            known_concepts=list(item.get("known_concepts") or []),
                            observed_difficulties=list(item.get("observed_difficulties") or []),
                            confirmed_progress=list(item.get("confirmed_progress") or []),
                            pending_topics=list(item.get("pending_topics") or []),
                            preferred_depth=str(item.get("preferred_depth") or "equilibrada"),
                            interactions_count=int(item.get("interactions_count") or 0),
                            updated_at=float(item.get("updated_at") or time.time()),
                        )
            act = str(data.get("active_learner_id") or "juan_principal")
            if act in self.learners:
                self.active_learner_id = act
        except Exception:
            pass

    def _save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "interaction_mode": self.interaction_mode.value,
                "active_learner_id": self.active_learner_id,
                "safe_mode": self.safe_mode.to_dict(),
                "learners": {k: v.to_dict() for k, v in self.learners.items()},
            }
            self._path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def active_learner(self) -> LearnerProfile:
        return self.learners.get(self.active_learner_id) or self.learners["juan_principal"]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "preview_version": "SERAPH Education Preview (V4)",
                "interaction_mode": self.interaction_mode.value,
                "available_modes": [m.value for m in InteractionMode],
                "active_learner_id": self.active_learner_id,
                "active_learner": self.active_learner().to_dict(),
                "learners": [v.to_dict() for v in self.learners.values()],
                "safe_mode": self.safe_mode.to_dict(),
            }

    def update_state(
        self,
        *,
        interaction_mode: str | None = None,
        active_learner_id: str | None = None,
        learner_level: str | None = None,
        learner_discipline: str | None = None,
        safe_mode_enabled: bool | None = None,
        voice_policy: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if interaction_mode and interaction_mode in {m.value for m in InteractionMode}:
                self.interaction_mode = InteractionMode(interaction_mode)
            if active_learner_id and active_learner_id in self.learners:
                self.active_learner_id = active_learner_id
            lp = self.active_learner()
            if learner_level and learner_level in VALID_LEVELS:
                lp.level = learner_level
                lp.updated_at = time.time()
            if learner_discipline is not None and learner_discipline.strip():
                lp.discipline = learner_discipline.strip()[:80]
                lp.updated_at = time.time()
            if safe_mode_enabled is not None:
                self.safe_mode.enabled = bool(safe_mode_enabled)
            if voice_policy in {"auto_piper", "piper_only", "text_only"}:
                self.safe_mode.voice_policy = voice_policy
            self._save()
        return self.snapshot()

    def upsert_learner(
        self,
        *,
        learner_id: str,
        name: str,
        level: str = "principiante",
        discipline: str = "general",
        goals: list[str] | None = None,
        activate: bool = True,
    ) -> dict[str, Any]:
        lid = re.sub(r"[^a-zA-Z0-9_-]", "_", (learner_id or name or "estudiante").strip().lower())[:40] or "estudiante"
        lvl = level if level in VALID_LEVELS else "principiante"
        with self._lock:
            existing = self.learners.get(lid)
            if existing:
                existing.name = name.strip() or existing.name
                existing.level = lvl
                existing.discipline = discipline.strip() or existing.discipline
                if goals is not None:
                    existing.goals = [str(g).strip() for g in goals if str(g).strip()][:8]
                existing.updated_at = time.time()
            else:
                self.learners[lid] = LearnerProfile(
                    learner_id=lid,
                    name=name.strip() or lid,
                    is_primary_user=False,
                    level=lvl,
                    discipline=discipline.strip() or "general",
                    goals=[str(g).strip() for g in (goals or []) if str(g).strip()][:8],
                )
            if activate:
                self.active_learner_id = lid
            self._save()
        return self.snapshot()

    def observe_interaction(self, user_text: str, *, topic: str = "") -> dict[str, Any]:
        """Actualiza el perfil educativo SOLO con evidencia explícita (nunca asume silencio = comprensión)."""
        txt = (user_text or "").strip()
        if not txt:
            return {"signal": "none"}
        signal = "neutral"
        with self._lock:
            lp = self.active_learner()
            lp.interactions_count += 1
            if _CONFUSION_RE.search(txt):
                signal = "confusion_or_reformulate"
                note = (topic or txt[:70]).strip()
                if note and note not in lp.observed_difficulties:
                    lp.observed_difficulties.append(note)
                    del lp.observed_difficulties[:-12]
            elif _UNDERSTOOD_RE.search(txt):
                signal = "explicit_understanding"
                note = (topic or txt[:70]).strip()
                if note and note not in lp.confirmed_progress:
                    lp.confirmed_progress.append(note)
                    del lp.confirmed_progress[:-15]
            lp.updated_at = time.time()
            self._save()
        return {"signal": signal, "learner_id": lp.learner_id}

    def record_explicit_feedback(
        self,
        *,
        learner_id: str | None = None,
        concept: str,
        understood: bool,
        note: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            lp = self.learners.get(learner_id or self.active_learner_id) or self.active_learner()
            clean = (concept or note).strip()[:100]
            if clean:
                if understood:
                    if clean not in lp.confirmed_progress:
                        lp.confirmed_progress.append(clean)
                    if clean in lp.observed_difficulties:
                        lp.observed_difficulties.remove(clean)
                else:
                    if clean not in lp.observed_difficulties:
                        lp.observed_difficulties.append(clean)
                lp.updated_at = time.time()
                self._save()
        return self.snapshot()

    def build_prompt_directives(self, question: str = "", *, observation_signal: str = "neutral") -> str:
        """Genera directrices pedagógicas y de adaptación al interlocutor para el prompt del sistema."""
        lp = self.active_learner()
        mode = self.interaction_mode
        lines = [
            f"\nContexto educativo y modo de interacción activo: **{mode.value.upper()}**",
            f"- Interlocutor activo: {lp.name} (nivel declarado: {lp.level}, disciplina de foco: {lp.discipline}).",
        ]
        if not lp.is_primary_user:
            lines.append(
                "- TRATAMIENTO: Estás interactuando con un estudiante o grupo en clase, NO solo con Juan. "
                "Usa un trato cercano, respetuoso y claro (NO uses el apodo «Jefe» con estudiantes). "
                "Adapta el vocabulario y la profundidad al nivel real del estudiante sin mezclar el nivel avanzado de Juan."
            )
        if lp.observed_difficulties:
            lines.append("- Dificultades observadas previamente: " + "; ".join(lp.observed_difficulties[-4:]) + ".")
        if lp.confirmed_progress:
            lines.append("- Progreso confirmado explícitamente: " + "; ".join(lp.confirmed_progress[-4:]) + ".")

        if mode == InteractionMode.TUTOR:
            lines.extend([
                "- Estrategia de MODO TUTOR (universal a cualquier disciplina):",
                "  1. Construye primero intuición o una analogía pertinente antes de introducir símbolos formales.",
                "  2. Divide explicaciones complejas en unidades conceptuales breves (2-4 frases claras por bloque), explicando qué se hace, por qué se hace y qué significa el resultado.",
                "  3. Referencia directamente lo que muestras en la pizarra o gráfica (ej. «observa la pendiente de esta curva», «en el segundo paso...») usando marcadores `[[PASO:k]]` / `[[EQ:k]]`.",
                "  4. Cierra con UNA pregunta breve de comprobación o mini-ejercicio para confirmar comprensión real (nunca asumas que comprendió sin evidencia).",
            ])
        elif mode == InteractionMode.DOCENTE_ASISTENTE:
            lines.extend([
                "- Estrategia de MODO DOCENTE ASISTENTE (SERAPH Education Preview):",
                "  1. Colaboras con el profesor en el aula SIN asumir el control de la clase ni soltar monólogos largos.",
                "  2. Entrega explicaciones orales claras, breves y rítmicas (3-5 frases máximo en `<<<VOZ>>>`) que el profesor pueda pausar o ampliar a voluntad.",
                "  3. Coloca fórmulas claras, ejemplos escalonados y gráficas interactivas (cuando ayuden) en `<<<PIZARRA>>>` / `seraph-viz`, vinculándolas desde la voz con `[[PASO:k]]` y `[[EQ:k]]`.",
                "  4. Si el estudiante o profesor pide cambiar un parámetro, ejemplo o nivel, adapta de inmediato sin repetir lo ya dicho.",
            ])
        elif mode == InteractionMode.INVESTIGADOR:
            lines.extend([
                "- Estrategia de MODO INVESTIGADOR: máximo rigor técnico, verificación dimensional, supuestos, límites de validez y separación estricta entre hechos establecidos, modelos e hipótesis.",
            ])
        elif mode == InteractionMode.DEMOSTRACION:
            lines.extend([
                "- Estrategia de MODO DEMOSTRACIÓN: desarrolla cada paso matemático con rigor en `<<<PIZARRA>>>` y explica en `<<<VOZ>>>` el propósito conceptual de cada transformación sin recitar símbolos ciegamente.",
            ])
        elif mode == InteractionMode.CONSULTA_RAPIDA:
            lines.extend([
                "- Estrategia de MODO CONSULTA RÁPIDA: ve directamente al punto en 2-3 frases precisas sin preámbulos.",
            ])

        if observation_signal == "confusion_or_reformulate":
            lines.append(
                "- ALERTA PEDAGÓGICA: El interlocutor indicó confusión o pidió otra explicación. "
                "NO repitas el mismo texto ni las mismas palabras: construye una representación alternativa "
                "(otra analogía cotidiana, un ejemplo numérico concreto o una interpretación geométrica/visual más simple)."
            )

        # Ajuste por nivel del interlocutor (verificable en Sección 21.1)
        level_guides = {
            "sin_conocimientos": "- Nivel SIN CONOCIMIENTOS PREVIOS: cero jerga sin definir; comienza por una situación cotidiana intuitiva y ejemplos numéricos simples antes de cualquier notación.",
            "principiante": "- Nivel PRINCIPIANTE: define cada símbolo antes de usarlo, prioriza comprensión geométrica/física y pasos intermedios claros.",
            "universitario": "- Nivel UNIVERSITARIO: equilibra intuición, formalismo estándar y ejemplos aplicados.",
            "avanzado": "- Nivel AVANZADO: rigor formal completo, propiedades estructurales y conexiones entre teoremas.",
            "investigador": "- Nivel INVESTIGADOR: análisis crítico de hipótesis, cotas experimentales, consistencia matemática y problemas abiertos.",
        }
        if lp.level in level_guides:
            lines.append(level_guides[lp.level])
        return "\n".join(lines)


education_manager = EducationStateManager()
