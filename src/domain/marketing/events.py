"""src/domain/marketing/events.py — Eventos de dominio emitidos al cerrar cada tarea."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Tarea(str, Enum):
    """Las tres tareas del issue #3, en el orden en que se ejecutan."""

    A = "A — Segmentación K-means del perfil del cliente (sin etiqueta)"
    B = "B — Clasificación con línea base, regresión logística y árbol"
    C = "C — Simulación económica de la campaña"


@dataclass(frozen=True)
class TareaCompletada:
    """Una tarea terminó; `resumen` dice en una línea qué se obtuvo."""

    tarea: Tarea
    resumen: str
