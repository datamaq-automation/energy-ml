"""src/domain/marketing/value_objects.py — Constantes y objetos de valor inmutables."""

from __future__ import annotations

from dataclasses import dataclass

RANDOM_SEED: int = 42
TEST_SPLIT_RATIO: float = 0.2
TARGET_COLUMN: str = "y"
POSITIVE_LABEL: str = "yes"
NEGATIVE_LABEL: str = "no"
FORBIDDEN_INPUT_COLUMNS: frozenset[str] = frozenset({"duration", "y"})
PROFILE_NUMERIC_COLUMNS: tuple[str, ...] = ("age", "balance")
PROFILE_CATEGORICAL_COLUMNS: tuple[str, ...] = ("job", "education")
MODEL_NUMERIC_COLUMNS: tuple[str, ...] = (
    "age",
    "balance",
    "day",
    "campaign",
    "pdays",
    "previous",
)
MODEL_CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
)
ALLOWED_INPUT_COLUMNS: tuple[str, ...] = MODEL_NUMERIC_COLUMNS + MODEL_CATEGORICAL_COLUMNS
KMEANS_K_RANGE: tuple[int, ...] = (2, 3, 4, 5, 6)
TREE_DEPTH_RANGE: tuple[int, ...] = (3, 4, 5, 6)
CAMPAIGN_TOP_FRACTIONS: tuple[float, ...] = (0.2, 0.4, 1.0)


@dataclass(frozen=True)
class ElbowSilhouettePoint:
    """Métricas de ajuste para un valor k de K-means."""

    k: int
    inertia: float
    silhouette: float


@dataclass(frozen=True)
class SegmentProfile:
    """Perfil de un segmento no supervisado y su tasa posterior de aceptación."""

    cluster_id: int
    size: int
    share: float
    acceptance_rate: float
    description: str


@dataclass(frozen=True)
class ConfusionCounts:
    """Matriz de confusión binaria sobre la clase positiva (yes)."""

    tn: int
    fp: int
    fn: int
    tp: int


@dataclass(frozen=True)
class ClassificationMetrics:
    """Métricas de clasificación sobre la clase positiva (yes)."""

    model_name: str
    accuracy: float
    precision_yes: float
    recall_yes: float
    f1_yes: float
    confusion: ConfusionCounts
    note: str = ""


@dataclass(frozen=True)
class CampaignLiftPoint:
    """Resultado de simulación de llamada al porcentaje superior de clientes."""

    fraction: float
    contacted_clients: int
    model_acceptances: int
    random_acceptances: float
    capture_rate: float
    lost_acceptances_rate: float
