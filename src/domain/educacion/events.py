"""src/domain/educacion/events.py — Eventos de dominio emitidos en la priorización educativa."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class FasePriorizacion(str, Enum):
    """Fases del proceso de priorización territorial educativa."""

    CARGA = "Carga de instituciones y registros"
    CALCULO = "Cálculo de puntajes de vulnerabilidad"
    ASIGNACION = "Asignación de niveles de prioridad"
    REPORTE = "Generación de reporte territorial"


@dataclass(frozen=True)
class PriorizacionCompletada:
    """Evento emitido al finalizar una fase del proceso de priorización."""

    fase: FasePriorizacion
    resumen: str
