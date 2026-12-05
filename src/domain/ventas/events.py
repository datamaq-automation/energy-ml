"""src/domain/ventas/events.py — Eventos de dominio emitidos al cerrar cada tarea."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Tarea(str, Enum):
    """Las tres tareas del issue #2, en el orden en que se ejecutan."""

    A = "A — Agrupar series con K-means"
    B = "B — Pronosticar y comparar métodos"
    C = "C — Error por grupo"


@dataclass(frozen=True)
class TareaCompletada:
    """Una tarea terminó; `resumen` dice en una línea qué se obtuvo."""

    tarea: Tarea
    resumen: str
