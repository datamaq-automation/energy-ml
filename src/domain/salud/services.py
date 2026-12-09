"""src/domain/salud/services.py — Reglas puras del caso clínico: anti-fuga, validación y costos."""

from __future__ import annotations

from src.domain.salud.exceptions import CerosClinicosInvalidosError, FugaDeDatosError
from src.domain.salud.value_objects import (
    COLUMNAS_CEROS_FALTANTES,
    TARGET_COLUMN,
    ClusterMetric,
)


def validate_no_data_leakage(feature_columns: list[str] | tuple[str, ...]) -> None:
    """Verifica que Outcome no aparezca entre las columnas de entrada X."""
    target_lower = TARGET_COLUMN.lower().strip()
    leaked = [col for col in feature_columns if col.lower().strip() == target_lower]
    if leaked:
        raise FugaDeDatosError(leaked)


def validate_no_clinical_zeros(zero_counts: dict[str, int]) -> None:
    """Exige que ninguna de las 5 columnas clínicas contenga ceros tras la limpieza."""
    invalid = {
        col: zero_counts[col] for col in COLUMNAS_CEROS_FALTANTES if zero_counts.get(col, 0) > 0
    }
    if invalid:
        raise CerosClinicosInvalidosError(invalid)


def describe_cluster_clinical_profile(
    glucose_mean: float,
    bmi_mean: float,
    age_mean: float,
    insulin_mean: float,
    pregnancies_mean: float,
) -> str:
    """Describe un grupo en lenguaje clínico sin utilizar la variable Outcome."""
    etiquetas: list[str] = []
    if glucose_mean >= 140.0:
        etiquetas.append("glucemia elevada")
    elif glucose_mean < 105.0:
        etiquetas.append("glucemia basal baja/normal")
    else:
        etiquetas.append("glucemia intermedia")

    if bmi_mean >= 35.0:
        etiquetas.append("BMI en rango de obesidad grado II+")
    elif bmi_mean >= 30.0:
        etiquetas.append("BMI en rango de obesidad")
    else:
        etiquetas.append("BMI moderado")

    if insulin_mean >= 180.0:
        etiquetas.append("insulina elevada")

    if age_mean >= 40.0 or pregnancies_mean >= 5.0:
        etiquetas.append("mayor edad y paridad")
    elif age_mean < 30.0:
        etiquetas.append("adultas jóvenes")

    return ", ".join(etiquetas).capitalize()


def select_best_k(metricas: list[ClusterMetric]) -> int:
    """Elige el número de grupos k con mayor coeficiente de silueta."""
    if not metricas:
        return 2
    mejor = max(metricas, key=lambda m: (m.silhouette, -m.k))
    return mejor.k


def compute_asymmetric_cost(fn: int, fp: int, costo_fn: float, costo_fp: float) -> float:
    """Calcula el costo total asimétrico de falsos negativos y falsos positivos."""
    return float(fn) * costo_fn + float(fp) * costo_fp


def find_optimal_threshold(
    y_true: list[int],
    y_proba: list[float],
    costo_fn: float,
    costo_fp: float,
    candidates: list[float] | None = None,
) -> tuple[float, float]:
    """Busca el umbral p* que minimiza el costo asimétrico sobre probabilidades dadas."""
    if len(y_true) != len(y_proba) or not y_true:
        raise ValueError("y_true e y_proba deben tener la misma longitud no vacía.")

    grid = candidates or [round(0.05 + 0.005 * i, 3) for i in range(181)]
    best_threshold = 0.5
    best_cost = float("inf")

    for threshold in grid:
        fn = sum(1 for yt, yp in zip(y_true, y_proba, strict=True) if yt == 1 and yp < threshold)
        fp = sum(1 for yt, yp in zip(y_true, y_proba, strict=True) if yt == 0 and yp >= threshold)
        cost = compute_asymmetric_cost(fn=fn, fp=fp, costo_fn=costo_fn, costo_fp=costo_fp)
        if cost < best_cost or (
            cost == best_cost and abs(threshold - 0.5) < abs(best_threshold - 0.5)
        ):
            best_cost = cost
            best_threshold = threshold

    return best_threshold, best_cost
