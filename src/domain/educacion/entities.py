"""src/domain/educacion/entities.py — Entidad Institución Educativa con identidad territorial."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.domain.educacion.events import FasePriorizacion, PriorizacionCompletada
from src.domain.educacion.services import (
    calcular_puntaje_vulnerabilidad,
    determinar_nivel_prioridad,
)
from src.domain.educacion.value_objects import IndicadorEducativo, NivelPrioridad


@dataclass
class Escuela:
    """Institución educativa evaluada en el proceso de priorización (identificada por CUE)."""

    cue: str
    nombre: str
    departamento: str
    matricula: int
    indicadores: list[IndicadorEducativo] = field(default_factory=list)
    puntaje_total: float = 0.0
    nivel_prioridad: NivelPrioridad = NivelPrioridad.BAJA
    eventos: list[PriorizacionCompletada] = field(default_factory=list)

    def registrar_indicadores(self, indicadores: list[IndicadorEducativo]) -> None:
        """Asocia indicadores de vulnerabilidad a la escuela."""
        self.indicadores = indicadores
        self.eventos.append(
            PriorizacionCompletada(
                FasePriorizacion.CARGA,
                f"Escuela {self.cue}: {len(indicadores)} indicadores registrados",
            )
        )

    def evaluar_prioridad(self) -> None:
        """Calcula el puntaje de vulnerabilidad y asigna el nivel de prioridad."""
        self.puntaje_total = calcular_puntaje_vulnerabilidad(self.indicadores)
        self.nivel_prioridad = determinar_nivel_prioridad(self.puntaje_total)
        self.eventos.append(
            PriorizacionCompletada(
                FasePriorizacion.ASIGNACION,
                f"Escuela {self.cue}: puntaje {self.puntaje_total:.2f}, prioridad {self.nivel_prioridad.value}",
            )
        )
