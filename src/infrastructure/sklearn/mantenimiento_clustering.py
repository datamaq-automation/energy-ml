"""src/infrastructure/sklearn/mantenimiento_clustering.py — Tarea A: KMeans, codo y silueta."""

from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.domain.mantenimiento.services import describe_cluster_maintenance_profile
from src.domain.mantenimiento.value_objects import (
    TARGET_COLUMN,
    TELEMETRY_FEATURES,
    ClusterMetric,
    ClusterProfile,
)


def run_task_a_clustering(
    df: pd.DataFrame, best_k: int
) -> tuple[list[ClusterMetric], list[ClusterProfile]]:
    """KMeans para k en 2..6, perfiles de negocio del k elegido."""
    num_cols = list(TELEMETRY_FEATURES)
    x_cluster = df[num_cols].copy()
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_cluster)

    metrics: list[ClusterMetric] = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(x_scaled)
        sil = float(silhouette_score(x_scaled, labels))
        metrics.append(ClusterMetric(k=k, inertia=float(km.inertia_), silhouette=sil))

    km_best = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    df_work = df.copy()
    df_work["cluster"] = km_best.fit_predict(x_scaled)

    profiles: list[ClusterProfile] = []
    for cid in range(best_k):
        mask = df_work["cluster"] == cid
        subset = df_work[mask]
        air_m = float(subset["Air temperature [K]"].mean())
        proc_m = float(subset["Process temperature [K]"].mean())
        rpm_m = float(subset["Rotational speed [rpm]"].mean())
        torq_m = float(subset["Torque [Nm]"].mean())
        wear_m = float(subset["Tool wear [min]"].mean())
        fail_rate = float(subset[TARGET_COLUMN].mean()) if TARGET_COLUMN in subset.columns else 0.0
        desc = describe_cluster_maintenance_profile(torq_m, rpm_m, wear_m, air_m, proc_m)
        profiles.append(
            ClusterProfile(
                cluster_id=cid,
                sample_count=int(mask.sum()),
                air_temp_mean=round(air_m, 2),
                process_temp_mean=round(proc_m, 2),
                rotational_speed_mean=round(rpm_m, 2),
                torque_mean=round(torq_m, 2),
                tool_wear_mean=round(wear_m, 2),
                failure_rate=round(fail_rate, 4),
                business_description=desc,
            )
        )
    return metrics, profiles
