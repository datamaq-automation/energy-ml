"""src/domain/mantenimiento/services.py — Reglas puras: anti-fuga de datos y costo total de errores."""

from __future__ import annotations

from collections.abc import Iterable

from src.domain.mantenimiento.exceptions import FugaDeDatosError
from src.domain.mantenimiento.value_objects import FORBIDDEN_COLUMNS, ErrorCosts


def validate_no_data_leakage(feature_columns: Iterable[str]) -> None:
    """Falla si alguna columna prohibida (modo de falla, etiqueta o id) entra como entrada."""
    leaked = sorted(set(feature_columns) & set(FORBIDDEN_COLUMNS))
    if leaked:
        raise FugaDeDatosError(leaked)


def total_cost(false_negatives: int, false_positives: int, costs: ErrorCosts) -> float:
    """Costo total = FN * costo de falla no detectada + FP * costo de revisión innecesaria."""
    return false_negatives * costs.false_negative + false_positives * costs.false_positive
