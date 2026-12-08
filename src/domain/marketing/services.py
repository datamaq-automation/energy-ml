"""src/domain/marketing/services.py — Reglas puras de validación y selección."""

from __future__ import annotations

from collections.abc import Sequence

from src.domain.marketing.exceptions import (
    DataLeakageError,
    InvalidDatasetSchemaError,
    InvalidSplitConfigurationError,
)
from src.domain.marketing.value_objects import (
    ALLOWED_INPUT_COLUMNS,
    FORBIDDEN_INPUT_COLUMNS,
    ClassificationMetrics,
    ElbowSilhouettePoint,
)


def validate_feature_columns(columns: Sequence[str]) -> None:
    """Verifica ausencia de fuga de datos y presencia de columnas requeridas."""
    col_set = set(columns)
    leaked = sorted(col_set & FORBIDDEN_INPUT_COLUMNS)
    if leaked:
        raise DataLeakageError(leaked)
    missing = sorted(set(ALLOWED_INPUT_COLUMNS) - col_set)
    if missing:
        raise InvalidDatasetSchemaError(missing)


def validate_split_ratio(test_size: float) -> None:
    """Valida que la proporción de test sea estrictamente mayor a 0 y menor a 1."""
    if not 0.0 < test_size < 1.0:
        raise InvalidSplitConfigurationError(test_size)


def select_best_k(points: Sequence[ElbowSilhouettePoint]) -> int:
    """Elige el k con mayor puntaje de silueta (desempate por menor k)."""
    best = max(points, key=lambda p: (round(p.silhouette, 6), -p.k))
    return best.k


def select_best_classifier(metrics: Sequence[ClassificationMetrics]) -> ClassificationMetrics:
    """Elige el mejor modelo entrenado por F1 sobre 'yes' (desempate por recall)."""
    candidates = [m for m in metrics if not m.model_name.lower().startswith("baseline")]
    pool = candidates if candidates else list(metrics)
    return max(pool, key=lambda m: (round(m.f1_yes, 6), round(m.recall_yes, 6)))


def compute_campaign_rates(model_acceptances: int, total_yes: int) -> tuple[float, float]:
    """Calcula proporción capturada y proporción perdida respecto del total de 'yes'."""
    if total_yes <= 0:
        return 0.0, 0.0
    capture_rate = model_acceptances / total_yes
    lost_rate = max(0.0, 1.0 - capture_rate)
    return capture_rate, lost_rate
