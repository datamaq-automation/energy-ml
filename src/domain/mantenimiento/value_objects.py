"""src/domain/mantenimiento/value_objects.py — Columnas del dataset AI4I 2020 y supuesto de costos de errores."""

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

NUMERIC_FEATURES: tuple[str, ...] = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)

CATEGORICAL_FEATURES: tuple[str, ...] = ("Type",)


@dataclass(frozen=True)
class ErrorCosts:
    """Costo hipotético de cada error: falla no detectada (FN) y revisión innecesaria (FP)."""

    false_negative: float
    false_positive: float

    def __post_init__(self) -> None:
        if self.false_negative < 0 or self.false_positive < 0:
            raise ValueError("Los costos no pueden ser negativos")


DEFAULT_COSTS: ErrorCosts = ErrorCosts(false_negative=100.0, false_positive=10.0)


@dataclass(frozen=True)
class KMetrics:
    """Inercia (para el codo) y silueta de un valor de k."""

    k: int
    inertia: float
    silhouette: float


@dataclass(frozen=True)
class ClusterProfile:
    """Tamaño, tasa de fallas y promedio de telemetría de un grupo de máquinas."""

    cluster_id: int
    size: int
    failure_rate: float
    means: dict[str, float]


@dataclass(frozen=True)
class ModelMetrics:
    """Métricas sobre la clase 'falla' (1) y la matriz de confusión."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int


@dataclass(frozen=True)
class CostResult:
    """Costo en test con el umbral 0,5 y con el umbral elegido en validación."""

    cost_at_default: float
    best_threshold: float | None
    best_cost: float
    false_negatives: int
    false_positives: int
