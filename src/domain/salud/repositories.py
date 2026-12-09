"""src/domain/salud/repositories.py — Puertos del dominio salud sin dependencia de pandas/sklearn."""

from __future__ import annotations

from typing import Protocol, TypeVar

from src.domain.salud.value_objects import (
    ClusterMetric,
    ClusterProfile,
    SupervisedModelMetrics,
    TablaFaltantesColumna,
)

DatosCo = TypeVar("DatosCo", covariant=True)
DatosContra = TypeVar("DatosContra", contravariant=True)


class RepositorioPacientes(Protocol[DatosCo]):
    """Fuente de registros clínicos con ceros imposibles ya convertidos a NaN."""

    def cargar(self) -> DatosCo:
        """Carga los datos clínicos limpios de ceros inválidos."""
        ...


class ModeladorDiabetes(Protocol[DatosContra]):
    """Motor de ML para ejecutar las Tareas A, B y C y generar gráficos."""

    def contar_filas(self, datos: DatosContra) -> int:
        """Cantidad de pacientes en el dataset cargado."""
        ...

    def diagnosticar_faltantes(self, datos: DatosContra) -> list[TablaFaltantesColumna]:
        """Calcula faltantes antes y después de imputar con la mediana (sin usar Outcome)."""
        ...

    def agrupar(
        self, datos: DatosContra, k_values: tuple[int, ...], best_k: int | None
    ) -> tuple[list[ClusterMetric], int, list[ClusterProfile]]:
        """Ejecuta K-means para k en k_values y perfila los clusters del mejor k."""
        ...

    def clasificar(
        self,
        datos: DatosContra,
        cost_scenarios: tuple[tuple[str, float, float], ...],
        cv_folds: int,
    ) -> list[SupervisedModelMetrics]:
        """Ejecuta Tareas B y C: split estratificado, modelos, CV umbral p* y eval en test."""
        ...

    def graficar_codo_silueta(
        self, metricas: list[ClusterMetric], best_k: int, destino: str
    ) -> str:
        """Guarda los gráficos de codo y silueta y devuelve la ruta generada."""
        ...

    def graficar_matriz_confusion(self, modelo: SupervisedModelMetrics, destino: str) -> str:
        """Guarda la matriz de confusión del mejor modelo con su umbral p*."""
        ...
