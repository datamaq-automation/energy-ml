"""src/domain/salud/events.py — Eventos de dominio emitidos al finalizar cada tarea."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Tarea(str, Enum):
    """Las tres tareas del Issue #6, en orden de ejecución."""

    A = "A — Limpieza de faltantes, K-means (k=2..6) y perfilado clínico"
    B = "B — Split estratificado y modelos supervisados (baseline, logística, árbol)"
    C = "C — Costo asimétrico, umbral óptimo p* (CV en train) y análisis de Glucose"


@dataclass(frozen=True)
class TareaCompletada:
    """Registra el cierre de una tarea con un resumen verificable."""

    tarea: Tarea
    resumen: str
