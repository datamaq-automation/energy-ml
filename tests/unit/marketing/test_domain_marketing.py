"""tests/unit/marketing/test_domain_marketing.py — Pruebas unitarias del dominio marketing."""

from __future__ import annotations

import pytest

from src.domain.marketing.exceptions import DataLeakageError, InvalidSplitConfigurationError
from src.domain.marketing.services import (
    compute_campaign_rates,
    select_best_classifier,
    select_best_k,
    validate_feature_columns,
    validate_split_ratio,
)
from src.domain.marketing.value_objects import (
    ALLOWED_INPUT_COLUMNS,
    ClassificationMetrics,
    ConfusionCounts,
    ElbowSilhouettePoint,
)


def test_validate_feature_columns_rejects_duration_and_y() -> None:
    """Verifica que las columnas prohibidas disparen DataLeakageError."""
    with pytest.raises(DataLeakageError):
        validate_feature_columns([*ALLOWED_INPUT_COLUMNS, "duration"])
    with pytest.raises(DataLeakageError):
        validate_feature_columns([*ALLOWED_INPUT_COLUMNS, "y"])


def test_validate_split_ratio_rejects_invalid_bounds() -> None:
    """Verifica validación de test_size fuera de (0, 1)."""
    validate_split_ratio(0.2)
    with pytest.raises(InvalidSplitConfigurationError):
        validate_split_ratio(1.0)


def test_select_best_k_and_classifier_and_campaign_rates() -> None:
    """Verifica selección por silueta, F1 y cálculo de pérdida de campaña."""
    points = [
        ElbowSilhouettePoint(k=2, inertia=100.0, silhouette=0.28),
        ElbowSilhouettePoint(k=3, inertia=75.0, silhouette=0.34),
    ]
    assert select_best_k(points) == 3

    baseline = ClassificationMetrics(
        model_name="Baseline (siempre no)",
        accuracy=0.88,
        precision_yes=0.0,
        recall_yes=0.0,
        f1_yes=0.0,
        confusion=ConfusionCounts(tn=88, fp=0, fn=12, tp=0),
    )
    logistic = ClassificationMetrics(
        model_name="LogisticRegression",
        accuracy=0.80,
        precision_yes=0.35,
        recall_yes=0.62,
        f1_yes=0.45,
        confusion=ConfusionCounts(tn=70, fp=18, fn=5, tp=7),
    )
    best = select_best_classifier([baseline, logistic])
    assert best.model_name == "LogisticRegression"

    capture, lost = compute_campaign_rates(model_acceptances=60, total_yes=100)
    assert capture == pytest.approx(0.6)
    assert lost == pytest.approx(0.4)
