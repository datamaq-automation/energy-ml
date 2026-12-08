"""src/domain/mantenimiento/events.py — Eventos de dominio emitidos al cerrar cada tarea."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Tarea(str, Enum):
    """Las tres tareas del issue #4, en el orden en que se ejecutan."""

    A = "A — KMeans y perfiles de mantenimiento"
    B = "B — Clasificación supervisada de fallas"
    C = "C — Optimización de umbral y costo de errores"


@dataclass(frozen=True)
class TareaCompletada:
    """Una tarea terminó; `resumen` dice en una línea qué se obtuvo."""

    tarea: Tarea
    resumen: str
