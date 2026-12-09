"""src/domain/salud/value_objects.py — Vocabulario clínico y resultados inmutables de salud."""

from __future__ import annotations

from dataclasses import dataclass

TARGET_COLUMN: str = "Outcome"

COLUMNAS_PIMA: tuple[str, ...] = (
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
)

PREDICTORES_CLINICOS: tuple[str, ...] = (
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
)

COLUMNAS_CEROS_FALTANTES: tuple[str, ...] = (
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
)

ESCANER_COSTOS_DEFAULT: tuple[tuple[str, float, float], ...] = (
    ("Principal (C_FN=10, C_FP=1)", 10.0, 1.0),
    ("Comparativo (C_FN=5, C_FP=1)", 5.0, 1.0),
)


@dataclass(frozen=True)
class TablaFaltantesColumna:
    """Conteo y proporción de faltantes antes y después de imputar con la mediana."""

    columna: str
    es_cero_faltante: bool
    faltantes_antes: int
    porcentaje_antes: float
    faltantes_despues: int
    porcentaje_despues: float
    mediana_imputada: float


@dataclass(frozen=True)
class ClusterMetric:
    """Métricas de evaluación de K-Means para un valor dado de k."""

    k: int
    inertia: float
    silhouette: float


@dataclass(frozen=True)
class ClusterProfile:
    """Perfil clínico de un cluster y proporción de Outcome calculada post-hoc."""

    cluster_id: int
    patient_count: int
    pregnancies_mean: float
    glucose_mean: float
    blood_pressure_mean: float
    skin_thickness_mean: float
    insulin_mean: float
    bmi_mean: float
    dpf_mean: float
    age_mean: float
    diabetes_rate: float
    clinical_description: str


@dataclass(frozen=True)
class EscenarioCosto:
    """Evaluación única sobre test con umbral p* fijado por CV dentro de train."""

    nombre: str
    costo_fn: float
    costo_fp: float
    umbral_optimo: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]
    costo_total_test: float
    costo_por_paciente_test: float
    costo_umbral_05_test: float


@dataclass(frozen=True)
class SupervisedModelMetrics:
    """Métricas de clasificación sobre clase 1 (diabetes) en test (p=0.5 y costos)."""

    model_name: str
    includes_glucose: bool
    selected_depth: int | None
    accuracy: float
    pr_auc: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]
    cost_scenarios: tuple[EscenarioCosto, ...] = ()
