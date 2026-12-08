"""src/domain/mantenimiento/entities.py — Informe de fallas de máquinas (entidad con identidad)."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.domain.mantenimiento.events import Tarea, TareaCompletada
from src.domain.mantenimiento.exceptions import SinResultadosError
from src.domain.mantenimiento.value_objects import (
    ClusterMetric,
    ClusterProfile,
    SupervisedModelMetrics,
    ThresholdCost,
)


@dataclass
class InformeMantenimiento:
    """Resultados de las Tareas A, B y C; se identifica por `id` (una corrida del análisis)."""

    id: str
    registros: int
    metricas_k: list[ClusterMetric] = field(default_factory=list)
    perfiles: list[ClusterProfile] = field(default_factory=list)
    modelos: list[SupervisedModelMetrics] = field(default_factory=list)
    costos_umbral: list[ThresholdCost] = field(default_factory=list)
    eventos: list[TareaCompletada] = field(default_factory=list)

    def registrar_agrupamiento(
        self, metricas_k: list[ClusterMetric], perfiles: list[ClusterProfile]
    ) -> None:
        """Tarea A: diagnóstico de k y perfil de cada grupo."""
        self.metricas_k = metricas_k
        self.perfiles = perfiles
        self.eventos.append(TareaCompletada(Tarea.A, f"{len(perfiles)} grupos perfilados"))

    def registrar_clasificacion(self, modelos: list[SupervisedModelMetrics]) -> None:
        """Tarea B: métricas por modelo."""
        self.modelos = modelos
        self.eventos.append(
            TareaCompletada(
                Tarea.B, f"{len(modelos)} modelos; mejor = {self.mejor_modelo.model_name}"
            )
        )

    def registrar_costos(self, costos: list[ThresholdCost]) -> None:
        """Tarea C: costo total por modelo y umbral."""
        self.costos_umbral = costos
        mejor = self.umbral_optimo
        self.eventos.append(
            TareaCompletada(
                Tarea.C,
                f"Umbral óptimo={mejor.threshold:.2f} | costo=${mejor.total_cost}",
            )
        )

    @property
    def mejor_modelo(self) -> SupervisedModelMetrics:
        """El modelo con mayor F1 en la clase de falla."""
        if not self.modelos:
            raise SinResultadosError("La Tarea B todavía no registró modelos.")
        return max(self.modelos, key=lambda m: m.f1)

    @property
    def umbral_optimo(self) -> ThresholdCost:
        """El umbral que minimiza el costo total sobre el conjunto de prueba."""
        if not self.costos_umbral:
            raise SinResultadosError("La Tarea C todavía no registró costos.")
        return min(self.costos_umbral, key=lambda c: c.total_cost)
