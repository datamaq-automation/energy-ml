"""src/domain/salud/entities.py — Entidad raíz del análisis clínico de diabetes."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.domain.salud.events import Tarea, TareaCompletada
from src.domain.salud.exceptions import SinResultadosError
from src.domain.salud.value_objects import (
    ClusterMetric,
    ClusterProfile,
    SupervisedModelMetrics,
    TablaFaltantesColumna,
)


@dataclass
class InformeDiabetes:
    """Resultados de una corrida del análisis clínico (Tareas A, B y C)."""

    id: str
    pacientes: int
    faltantes: list[TablaFaltantesColumna] = field(default_factory=list)
    metricas_k: list[ClusterMetric] = field(default_factory=list)
    best_k: int = 2
    perfiles: list[ClusterProfile] = field(default_factory=list)
    modelos: list[SupervisedModelMetrics] = field(default_factory=list)
    eventos: list[TareaCompletada] = field(default_factory=list)

    def registrar_agrupamiento(
        self,
        faltantes: list[TablaFaltantesColumna],
        metricas_k: list[ClusterMetric],
        best_k: int,
        perfiles: list[ClusterProfile],
    ) -> None:
        """Registra diagnóstico de faltantes y resultados de K-means (Tarea A)."""
        self.faltantes = faltantes
        self.metricas_k = metricas_k
        self.best_k = best_k
        self.perfiles = perfiles
        self.eventos.append(
            TareaCompletada(
                Tarea.A,
                f"k={best_k} elegido; {len(perfiles)} perfiles clínicos generados",
            )
        )

    def registrar_clasificacion(self, modelos: list[SupervisedModelMetrics]) -> None:
        """Registra métricas supervisadas (Tarea B) y costos asimétricos (Tarea C)."""
        self.modelos = modelos
        mejor = self.mejor_modelo
        umbral = mejor.cost_scenarios[0].umbral_optimo if mejor.cost_scenarios else 0.5
        self.eventos.append(
            TareaCompletada(
                Tarea.B,
                f"{len(modelos)} modelos evaluados; mejor PR-AUC={mejor.pr_auc:.4f}",
            )
        )
        self.eventos.append(
            TareaCompletada(
                Tarea.C,
                f"umbral fijo p*={umbral:.3f} evaluado en {mejor.model_name}",
            )
        )

    @property
    def mejor_modelo(self) -> SupervisedModelMetrics:
        """Devuelve el modelo supervisado con mayor PR-AUC sobre clase 1."""
        if not self.modelos:
            raise SinResultadosError("La Tarea B todavía no registró modelos supervisados.")
        return max(self.modelos, key=lambda m: (m.pr_auc, m.f1))
