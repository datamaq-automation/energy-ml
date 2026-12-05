"""src/application/mantenimiento/dtos/analizar_fallas_response.py — Salida del caso de uso."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class KMetricsDTO(BaseModel):
    """Inercia y silueta de un valor de k."""

    model_config = ConfigDict(frozen=True)

    k: int
    inertia: float
    silhouette: float


class PerfilGrupoDTO(BaseModel):
    """Un grupo de máquinas: tamaño, tasa de fallas y telemetría promedio."""

    model_config = ConfigDict(frozen=True)

    cluster_id: int
    size: int
    failure_rate: float
    means: dict[str, float]


class MetricasModeloDTO(BaseModel):
    """Métricas de un modelo sobre la clase 'falla' y su matriz de confusión [[TN, FP], [FN, TP]]."""

    model_config = ConfigDict(frozen=True)

    nombre: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]


class CostoModeloDTO(BaseModel):
    """Costo total de un modelo con umbral 0,5 y con el umbral óptimo."""

    model_config = ConfigDict(frozen=True)

    nombre: str
    cost_at_default: float
    best_threshold: float | None
    best_cost: float
    false_negatives: int
    false_positives: int


class AnalizarFallasResponse(BaseModel):
    """Resultado completo de las Tareas A, B y C."""

    model_config = ConfigDict(frozen=True)

    id_informe: str
    maquinas: int
    metricas_k: list[KMetricsDTO]
    perfiles: list[PerfilGrupoDTO]
    modelos: list[MetricasModeloDTO]
    costos: list[CostoModeloDTO]
    mejor_modelo: str
    graficos: list[str]
    eventos: list[str]
