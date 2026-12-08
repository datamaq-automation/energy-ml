"""src/domain/mantenimiento/value_objects.py — Vocabulario y resultados inmutables del caso de fallas."""

from __future__ import annotations

from dataclasses import dataclass

TARGET_COLUMN: str = "Machine failure"

FORBIDDEN_COLUMNS: tuple[str, ...] = (
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
    "UDI",
    "Product ID",
)

TELEMETRY_FEATURES: tuple[str, ...] = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)

CATEGORICAL_FEATURES: tuple[str, ...] = ("Type",)

COST_FALSE_NEGATIVE: int = 1000
COST_FALSE_POSITIVE: int = 100


@dataclass(frozen=True)
class ClusterMetric:
    """Métricas de evaluación de KMeans para un valor dado de k."""

    k: int
    inertia: float
    silhouette: float


@dataclass(frozen=True)
class ClusterProfile:
    """Perfil operativo y proporción de fallas (post-hoc) de un cluster."""

    cluster_id: int
    sample_count: int
    air_temp_mean: float
    process_temp_mean: float
    rotational_speed_mean: float
    torque_mean: float
    tool_wear_mean: float
    failure_rate: float
    business_description: str


@dataclass(frozen=True)
class SupervisedModelMetrics:
    """Métricas de clasificación supervisada sobre el conjunto de evaluación (test)."""

    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]


@dataclass(frozen=True)
class ThresholdCost:
    """Costo total de un modelo en un umbral dado."""

    model_name: str
    threshold: float
    false_positives: int
    false_negatives: int
    total_cost: int
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]
