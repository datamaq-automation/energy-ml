"""src/infrastructure/sklearn/salud_modelador.py — Adaptador sklearn para el dominio salud."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.domain.salud.value_objects import (
    ClusterMetric,
    ClusterProfile,
    SupervisedModelMetrics,
    TablaFaltantesColumna,
)
from src.infrastructure.graficos.salud import (
    save_confusion_matrix_plot,
    save_elbow_and_silhouette_plot,
)
from src.infrastructure.sklearn.salud_pipeline import (
    build_missing_table,
    run_task_a_clustering,
)
from src.infrastructure.sklearn.salud_supervisado import run_task_b_and_c_supervised


class ModeladorDiabetesSklearn:
    """Implementa ModeladorDiabetes usando pandas, scikit-learn y matplotlib."""

    def contar_filas(self, datos: pd.DataFrame) -> int:
        """Devuelve el total de pacientes cargados."""
        return len(datos)

    def diagnosticar_faltantes(self, datos: pd.DataFrame) -> list[TablaFaltantesColumna]:
        """Calcula la tabla de faltantes antes y después de imputar con la mediana."""
        return build_missing_table(datos)

    def agrupar(
        self, datos: pd.DataFrame, k_values: tuple[int, ...], best_k: int | None
    ) -> tuple[list[ClusterMetric], int, list[ClusterProfile]]:
        """Ejecuta K-means sobre predictores imputados y escalados sin usar Outcome."""
        return run_task_a_clustering(datos, k_values=k_values, best_k=best_k)

    def clasificar(
        self,
        datos: pd.DataFrame,
        cost_scenarios: tuple[tuple[str, float, float], ...],
        cv_folds: int,
    ) -> list[SupervisedModelMetrics]:
        """Ejecuta Tareas B y C sin data leakage (split antes de transformar y CV en train)."""
        return run_task_b_and_c_supervised(datos, cost_scenarios=cost_scenarios, cv_folds=cv_folds)

    def graficar_codo_silueta(
        self, metricas: list[ClusterMetric], best_k: int, destino: str
    ) -> str:
        """Genera el gráfico de codo y silueta en la carpeta destino."""
        ruta = Path(destino) / "salud_elbow_silhouette.png"
        save_elbow_and_silhouette_plot(metricas, best_k=best_k, output_path=ruta)
        return str(ruta)

    def graficar_matriz_confusion(self, modelo: SupervisedModelMetrics, destino: str) -> str:
        """Genera la matriz de confusión del mejor modelo con su umbral p*."""
        ruta = Path(destino) / "salud_confusion_matrix.png"
        save_confusion_matrix_plot(modelo, output_path=ruta)
        return str(ruta)
