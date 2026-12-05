"""src/infrastructure/sklearn/mantenimiento_modelador.py — Implementa el puerto ModeladorFallas con scikit-learn."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.domain.mantenimiento.repositories import ModeladorFallas
from src.domain.mantenimiento.value_objects import (
    NUMERIC_FEATURES,
    ClusterProfile,
    CostResult,
    ErrorCosts,
    KMetrics,
    ModelMetrics,
)
from src.infrastructure.sklearn.mantenimiento_agrupamiento import (
    compute_k_metrics,
    profile_clusters,
    scale_telemetry,
)
from src.infrastructure.sklearn.mantenimiento_costos import DEFAULT_THRESHOLD, analyze_costs
from src.infrastructure.sklearn.mantenimiento_datos import (
    split_features_target,
    split_train_test,
)
from src.infrastructure.sklearn.mantenimiento_graficos import (
    save_confusion_matrix,
    save_k_charts,
)
from src.infrastructure.sklearn.mantenimiento_modelos import train_and_evaluate_all

Particion = tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]


def _particionar(datos: pd.DataFrame) -> Particion:
    """Split 80/20 estratificado de la tabla de máquinas."""
    return split_train_test(*split_features_target(datos))


class ModeladorFallasSklearn(ModeladorFallas[pd.DataFrame]):
    """Motor de las Tareas A, B y C sobre un DataFrame de pandas."""

    def contar_filas(self, datos: pd.DataFrame) -> int:
        """Cantidad de máquinas cargadas."""
        return len(datos)

    def agrupar(
        self, datos: pd.DataFrame, best_k: int
    ) -> tuple[list[KMetrics], list[ClusterProfile]]:
        """Tarea A: métricas de k y perfil de los grupos de `best_k`."""
        escalados = scale_telemetry(datos)
        perfiles = profile_clusters(datos, escalados, best_k)
        grupos = [
            ClusterProfile(
                cluster_id=int(grupo),
                size=int(fila["size"]),
                failure_rate=float(fila["failure_rate"]),
                means={columna: float(fila[columna]) for columna in NUMERIC_FEATURES},
            )
            for grupo, fila in perfiles.iterrows()
        ]
        return compute_k_metrics(escalados), grupos

    def clasificar(self, datos: pd.DataFrame) -> dict[str, ModelMetrics]:
        """Tarea B: línea base, regresión logística y bosque aleatorio."""
        return train_and_evaluate_all(*_particionar(datos))

    def analizar_costos(self, datos: pd.DataFrame, costos: ErrorCosts) -> dict[str, CostResult]:
        """Tarea C: costo de errores y umbral óptimo por modelo."""
        return analyze_costs(*_particionar(datos), costs=costos)

    def graficar_codo(self, metricas: list[KMetrics], destino: str) -> str:
        """Guarda el gráfico de codo y silueta; devuelve la ruta."""
        ruta = Path(destino) / "codo_silueta.png"
        save_k_charts(metricas, ruta)
        return str(ruta)

    def graficar_matriz(self, datos: pd.DataFrame, costos: ErrorCosts, destino: str) -> str:
        """Guarda la matriz de confusión del mejor modelo con su umbral óptimo."""
        y_test = _particionar(datos)[3]
        resultados = self.analizar_costos(datos, costos)
        nombre = min(
            (n for n in resultados if n != "baseline"), key=lambda n: resultados[n].best_cost
        )
        mejor = resultados[nombre]
        fallas = int(y_test.sum())
        ruta = Path(destino) / f"matriz_confusion_{nombre}.png"
        save_confusion_matrix(
            tn=len(y_test) - fallas - mejor.false_positives,
            fp=mejor.false_positives,
            fn=mejor.false_negatives,
            tp=fallas - mejor.false_negatives,
            threshold=mejor.best_threshold or DEFAULT_THRESHOLD,
            path=ruta,
        )
        return str(ruta)
