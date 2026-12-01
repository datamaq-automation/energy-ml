"""src/domain/educacion/value_objects.py — Vocabulario y estructuras inmutables para priorización educativa."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class NivelPrioridad(str, Enum):
    """Nivel de prioridad territorial asignado a una institución."""

    BAJA = "Baja"
    MEDIA = "Media"
    ALTA = "Alta"
    CRITICA = "Crítica"


@dataclass(frozen=True)
class IndicadorEducativo:
    """Indicador cuantitativo de vulnerabilidad o rendimiento escolar."""

    nombre: str
    valor: float
    peso: float


@dataclass(frozen=True)
class PuntajePrioridad:
    """Resultado del cálculo de priorización para una institución."""

    puntaje_total: float
    nivel: NivelPrioridad
    cantidad_indicadores: int


@dataclass(frozen=True)
class FiltroTerritorial:
    """Criterios de filtrado para el análisis de priorización regional."""

    departamento: str
    nivel_socioeconomico: str
    matricula_minima: int
