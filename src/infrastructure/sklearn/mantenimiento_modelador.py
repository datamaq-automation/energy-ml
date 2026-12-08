"""src/infrastructure/sklearn/mantenimiento_modelador.py — Implementa ModeladorFallas con sklearn."""

from __future__ import annotations

import pandas as pd

from src.domain.mantenimiento.value_objects import (
    ClusterMetric,
    ClusterProfile,
    SupervisedModelMetrics,
    ThresholdCost,
)
from src.infrastructure.graficos.mantenimiento import (
    save_confusion_matrix,
    save_cost_by_threshold,
    save_elbow_silhouette,
)
from src.infrastructure.sklearn.mantenimiento_clustering import run_task_a_clustering
from src.infrastructure.sklearn.mantenimiento_supervisado import (
    run_task_b_supervised,
    run_task_c_threshold,
)


class ModeladorFallasSklearn:
    """Motor de las Tareas A, B y C sobre la tabla de telemetría."""

    def __init__(self) -> None:
        self._artifacts: dict[str, object] = {}

    def contar_filas(self, datos: pd.DataFrame) -> int:
        """Cantidad de registros de telemetría cargados."""
        return len(datos)

    def agrupar(
        self, datos: pd.DataFrame, best_k: int
    ) -> tuple[list[ClusterMetric], list[ClusterProfile]]:
        """Tarea A: KMeans para k en 2..6 y perfiles de mantenimiento."""
        return run_task_a_clustering(datos, best_k=best_k)

    def clasificar(self, datos: pd.DataFrame) -> list[SupervisedModelMetrics]:
        """Tarea B: baseline, LogReg y RF con métricas."""
        results, self._artifacts = run_task_b_supervised(datos)
        return results

    def optimizar_umbral(self, datos: pd.DataFrame) -> list[ThresholdCost]:
        """Tarea C: costo total por modelo y umbral."""
        return run_task_c_threshold(self._artifacts)

    def graficar_codo(self, metricas: list[ClusterMetric], best_k: int, destino: str) -> str:
        """Guarda gráfico de codo y silueta."""
        return save_elbow_silhouette(metricas, best_k, destino)

    def graficar_matriz(self, modelo: SupervisedModelMetrics, destino: str) -> str:
        """Guarda matriz de confusión del mejor modelo."""
        return save_confusion_matrix(modelo, destino)

    def graficar_costo_por_umbral(self, costos: list[ThresholdCost], destino: str) -> str:
        """Guarda gráfico de costo vs umbral."""
        return save_cost_by_threshold(costos, destino)
