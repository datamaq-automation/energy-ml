"""src/domain/mantenimiento/repositories.py — Puertos: de dónde sale la telemetría y quién modela.

El dominio no conoce pandas: la tabla de telemetría es un tipo opaco
que solo el adaptador concreto sabe manejar.
"""

from __future__ import annotations

from typing import Protocol, TypeVar

from src.domain.mantenimiento.value_objects import (
    ClusterMetric,
    ClusterProfile,
    SupervisedModelMetrics,
    ThresholdCost,
)

DatosCo = TypeVar("DatosCo", covariant=True)
DatosContra = TypeVar("DatosContra", contravariant=True)


class RepositorioTelemetria(Protocol[DatosCo]):
    """Fuente de telemetría ya limpia de columnas con fuga de datos."""

    def cargar(self) -> DatosCo:
        """Devuelve la tabla de telemetría con la columna Type codificada."""
        ...


class ModeladorFallas(Protocol[DatosContra]):
    """Motor de aprendizaje automático para las Tareas A, B y C."""

    def contar_filas(self, datos: DatosContra) -> int:
        """Cantidad de registros de telemetría cargados."""
        ...

    def agrupar(
        self, datos: DatosContra, best_k: int
    ) -> tuple[list[ClusterMetric], list[ClusterProfile]]:
        """Tarea A: KMeans para varios k y perfil de mantenimiento de los grupos de best_k."""
        ...

    def clasificar(self, datos: DatosContra) -> list[SupervisedModelMetrics]:
        """Tarea B: línea base, LogisticRegression y RandomForest; métricas por modelo."""
        ...

    def optimizar_umbral(self, datos: DatosContra) -> list[ThresholdCost]:
        """Tarea C: costo total por modelo y umbral sobre el conjunto de prueba."""
        ...

    def graficar_codo(self, metricas: list[ClusterMetric], best_k: int, destino: str) -> str:
        """Guarda el gráfico de codo y silueta; devuelve la ruta."""
        ...

    def graficar_matriz(self, modelo: SupervisedModelMetrics, destino: str) -> str:
        """Guarda la matriz de confusión del modelo; devuelve la ruta."""
        ...

    def graficar_costo_por_umbral(self, costos: list[ThresholdCost], destino: str) -> str:
        """Guarda el gráfico de costo vs umbral; devuelve la ruta."""
        ...
