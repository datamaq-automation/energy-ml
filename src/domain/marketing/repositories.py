"""src/domain/marketing/repositories.py — Puertos (Protocol) del dominio marketing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from src.domain.marketing.value_objects import (
    ClassificationMetrics,
    ElbowSilhouettePoint,
    SegmentProfile,
)


class MarketingDatasetPort(Protocol):
    """Puerto para asegurar disponibilidad local y leer registros crudos."""

    def ensure_dataset(self, csv_path: str, download_if_missing: bool) -> str:
        """Verifica existencia del CSV o lo descarga de la fuente oficial."""
        ...

    def load_raw_records(self, csv_path: str) -> list[dict[str, str]]:
        """Lee los registros del CSV como lista de diccionarios."""
        ...


class MarketingSegmentationPort(Protocol):
    """Puerto para ejecutar la Tarea A de segmentación no supervisada."""

    def run_segmentation(
        self,
        records: Sequence[dict[str, str]],
        k_values: Sequence[int],
        random_state: int,
    ) -> tuple[list[ElbowSilhouettePoint], int, list[SegmentProfile]]:
        """Ejecuta K-means en el rango pedido y retorna perfiles de segmentos."""
        ...


class MarketingClassificationPort(Protocol):
    """Puerto para ejecutar la Tarea B de clasificación supervisada."""

    def evaluate_models(
        self,
        records: Sequence[dict[str, str]],
        test_size: float,
        random_state: int,
        tree_depths: Sequence[int],
    ) -> tuple[list[ClassificationMetrics], str, list[tuple[int, float]]]:
        """Entrena línea base, regresión logística y árbol; retorna probs de test."""
        ...
