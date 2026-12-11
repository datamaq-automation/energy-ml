"""src/domain/mantenimiento/repositories.py — Puertos: de dónde salen las máquinas y quién modela.

El dominio no conoce pandas: la tabla de máquinas es un tipo opaco
que solo el adaptador concreto sabe manejar.
"""

from __future__ import annotations

from typing import Protocol, TypeVar

from src.domain.mantenimiento.value_objects import (
    ClusterProfile,
    CostResult,
    ErrorCosts,
    KMetrics,
    ModelMetrics,
)

DatosCo = TypeVar("DatosCo", covariant=True)
DatosContra = TypeVar("DatosContra", contravariant=True)


class RepositorioMaquinas(Protocol[DatosCo]):
    """Fuente de telemetría de máquinas, ya sin columnas con fuga de datos."""

    def cargar(self) -> DatosCo:
        """Devuelve la tabla de máquinas con la etiqueta de falla."""
        ...


class ModeladorFallas(Protocol[DatosContra]):
    """Motor de aprendizaje automático para las Tareas A, B y C."""

    def contar_filas(self, datos: DatosContra) -> int:
        """Cantidad de máquinas cargadas."""
        ...

    def agrupar(
        self, datos: DatosContra, best_k: int
    ) -> tuple[list[KMetrics], list[ClusterProfile]]:
        """Tarea A: K-means para varios k y perfil de los grupos de `best_k`."""
        ...

    def clasificar(self, datos: DatosContra) -> dict[str, ModelMetrics]:
        """Tarea B: métricas de la línea base, la regresión logística y el bosque."""
        ...

    def analizar_costos(self, datos: DatosContra, costos: ErrorCosts) -> dict[str, CostResult]:
        """Tarea C: costo de errores y umbral óptimo por modelo."""
        ...

    def graficar_codo(self, metricas: list[KMetrics], destino: str) -> str:
        """Guarda el gráfico de codo y silueta; devuelve la ruta."""
        ...

    def graficar_matriz(self, datos: DatosContra, costos: ErrorCosts, destino: str) -> str:
        """Guarda la matriz de confusión del mejor modelo; devuelve la ruta."""
        ...
