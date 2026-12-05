"""src/domain/mantenimiento/events.py — Hechos del análisis: una tarea terminó."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Tarea(Enum):
    """Tareas del issue #4."""

    A = "A"
    B = "B"
    C = "C"


@dataclass(frozen=True)
class TareaCompletada:
    """Una tarea terminó y dejó un resumen."""

    tarea: Tarea
    resumen: str
