"""src/domain/mantenimiento/entities.py — Informe de fallas de máquinas (entidad con identidad)."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.domain.mantenimiento.events import Tarea, TareaCompletada
from src.domain.mantenimiento.exceptions import SinResultadosError
from src.domain.mantenimiento.value_objects import (
    ClusterProfile,
    CostResult,
    KMetrics,
    ModelMetrics,
)


@dataclass
class InformeMantenimiento:
    """Resultados de las Tareas A, B y C; se identifica por `id` (una corrida del análisis)."""

    id: str
    maquinas: int
    metricas_k: list[KMetrics] = field(default_factory=list)
    perfiles: list[ClusterProfile] = field(default_factory=list)
    modelos: dict[str, ModelMetrics] = field(default_factory=dict)
    costos: dict[str, CostResult] = field(default_factory=dict)
    eventos: list[TareaCompletada] = field(default_factory=list)

    def registrar_agrupamiento(
        self, metricas_k: list[KMetrics], perfiles: list[ClusterProfile]
    ) -> None:
        """Tarea A: diagnóstico de k y perfil de cada grupo."""
        self.metricas_k = metricas_k
        self.perfiles = perfiles
        self.eventos.append(TareaCompletada(Tarea.A, f"{len(perfiles)} grupos perfilados"))

    def registrar_clasificacion(self, modelos: dict[str, ModelMetrics]) -> None:
        """Tarea B: métricas de la línea base y de los modelos."""
        self.modelos = modelos
        self.eventos.append(TareaCompletada(Tarea.B, f"{len(modelos)} modelos evaluados"))

    def registrar_costos(self, costos: dict[str, CostResult]) -> None:
        """Tarea C: costo de errores y umbral óptimo por modelo."""
        self.costos = costos
        self.eventos.append(TareaCompletada(Tarea.C, f"mejor modelo = {self.mejor_modelo}"))

    @property
    def mejor_modelo(self) -> str:
        """El modelo (sin contar la línea base) con menor costo total."""
        candidatos = {nombre: r for nombre, r in self.costos.items() if nombre != "baseline"}
        if not candidatos:
            raise SinResultadosError("La Tarea C todavía no registró costos.")
        return min(candidatos, key=lambda nombre: candidatos[nombre].best_cost)
