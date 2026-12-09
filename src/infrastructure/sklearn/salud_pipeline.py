"""src/infrastructure/sklearn/salud_pipeline.py — Limpieza sin fuga y Tarea A (K-means)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.domain.salud.services import (
    describe_cluster_clinical_profile,
    select_best_k,
    validate_no_clinical_zeros,
    validate_no_data_leakage,
)
from src.domain.salud.value_objects import (
    COLUMNAS_CEROS_FALTANTES,
    PREDICTORES_CLINICOS,
    TARGET_COLUMN,
    ClusterMetric,
    ClusterProfile,
    TablaFaltantesColumna,
)

RANDOM_STATE: int = 42


def _validate_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extrae solo predictores clínicos y valida ausencia de fuga y ceros inválidos."""
    x_df = df[list(PREDICTORES_CLINICOS)].copy()
    validate_no_data_leakage(list(x_df.columns))
    zero_counts = {col: int((x_df[col] == 0).sum()) for col in COLUMNAS_CEROS_FALTANTES}
    validate_no_clinical_zeros(zero_counts)
    return x_df


def build_missing_table(df: pd.DataFrame) -> list[TablaFaltantesColumna]:
    """Construye la tabla de faltantes antes y después de imputar con la mediana."""
    x_df = _validate_clinical_features(df)
    imputer = SimpleImputer(strategy="median")
    x_imputed_arr = imputer.fit_transform(x_df)
    x_imputed = pd.DataFrame(x_imputed_arr, columns=x_df.columns, index=x_df.index)

    n_rows = len(x_df)
    ceros_set = set(COLUMNAS_CEROS_FALTANTES)
    tabla: list[TablaFaltantesColumna] = []
    for idx, col in enumerate(PREDICTORES_CLINICOS):
        antes = int(x_df[col].isna().sum())
        despues = int(x_imputed[col].isna().sum())
        tabla.append(
            TablaFaltantesColumna(
                columna=col,
                es_cero_faltante=col in ceros_set,
                faltantes_antes=antes,
                porcentaje_antes=round((antes / n_rows) * 100.0, 2) if n_rows else 0.0,
                faltantes_despues=despues,
                porcentaje_despues=round((despues / n_rows) * 100.0, 2) if n_rows else 0.0,
                mediana_imputada=round(float(imputer.statistics_[idx]), 4),
            )
        )
    return tabla


def _build_cluster_profiles(
    x_imputed: pd.DataFrame, outcome: pd.Series, labels: np.ndarray
) -> list[ClusterProfile]:
    """Calcula medias clínicas por cluster y tasa de Outcome solo post-hoc."""
    work = x_imputed.copy()
    work["cluster"] = labels
    work[TARGET_COLUMN] = outcome.to_numpy()
    profiles: list[ClusterProfile] = []

    for cid, grp in work.groupby("cluster"):
        preg = float(grp["Pregnancies"].mean())
        gluc = float(grp["Glucose"].mean())
        bp = float(grp["BloodPressure"].mean())
        skin = float(grp["SkinThickness"].mean())
        ins = float(grp["Insulin"].mean())
        bmi = float(grp["BMI"].mean())
        dpf = float(grp["DiabetesPedigreeFunction"].mean())
        age = float(grp["Age"].mean())
        rate = float(grp[TARGET_COLUMN].mean())

        profiles.append(
            ClusterProfile(
                cluster_id=int(cid),
                patient_count=int(len(grp)),
                pregnancies_mean=round(preg, 2),
                glucose_mean=round(gluc, 2),
                blood_pressure_mean=round(bp, 2),
                skin_thickness_mean=round(skin, 2),
                insulin_mean=round(ins, 2),
                bmi_mean=round(bmi, 2),
                dpf_mean=round(dpf, 3),
                age_mean=round(age, 2),
                diabetes_rate=round(rate, 4),
                clinical_description=describe_cluster_clinical_profile(
                    glucose_mean=gluc,
                    bmi_mean=bmi,
                    age_mean=age,
                    insulin_mean=ins,
                    pregnancies_mean=preg,
                ),
            )
        )
    return profiles


def run_task_a_clustering(
    df: pd.DataFrame,
    k_values: tuple[int, ...] = (2, 3, 4, 5, 6),
    best_k: int | None = None,
) -> tuple[list[ClusterMetric], int, list[ClusterProfile]]:
    """Ejecuta Tarea A: imputación por mediana, StandardScaler y K-means (k=2..6)."""
    x_df = _validate_clinical_features(df)
    imputer = SimpleImputer(strategy="median")
    x_imputed_arr = imputer.fit_transform(x_df)
    x_imputed = pd.DataFrame(x_imputed_arr, columns=x_df.columns, index=x_df.index)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_imputed)

    metrics: list[ClusterMetric] = []
    labels_by_k: dict[int, np.ndarray] = {}
    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = kmeans.fit_predict(x_scaled)
        sil = float(silhouette_score(x_scaled, labels))
        metrics.append(
            ClusterMetric(k=k, inertia=round(float(kmeans.inertia_), 2), silhouette=round(sil, 4))
        )
        labels_by_k[k] = labels

    chosen_k = best_k if best_k is not None else select_best_k(metrics)
    if chosen_k not in labels_by_k:
        kmeans = KMeans(n_clusters=chosen_k, random_state=RANDOM_STATE, n_init=10)
        labels_by_k[chosen_k] = kmeans.fit_predict(x_scaled)

    profiles = _build_cluster_profiles(x_imputed, df[TARGET_COLUMN], labels_by_k[chosen_k])
    return metrics, chosen_k, profiles
