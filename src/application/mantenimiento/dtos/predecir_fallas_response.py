"""src/application/mantenimiento/dtos/predecir_fallas_response.py — Salida del caso de uso."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class PerfilGrupoDTO(BaseModel):
    """Un grupo de la Tarea A con su lectura de mantenimiento."""

    model_config = ConfigDict(frozen=True)

    cluster_id: int
    sample_count: int
    business_description: str
    failure_rate: float


class MetricasModeloDTO(BaseModel):
    """Métricas de un modelo de la Tarea B sobre test."""

    model_config = ConfigDict(frozen=True)

    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]


class CostoUmbralDTO(BaseModel):
    """Costo total de un modelo en un umbral dado (Tarea C)."""

    model_config = ConfigDict(frozen=True)

    model_name: str
    threshold: float
    false_positives: int
    false_negatives: int
    total_cost: int


class PredecirFallasResponse(BaseModel):
    """Resultados de las Tareas A, B y C listos para presentar."""

    model_config = ConfigDict(frozen=True)

    id_informe: str
    registros: int
    ks_evaluados: list[int]
    perfiles: list[PerfilGrupoDTO]
    modelos: list[MetricasModeloDTO]
    costos_umbral: list[CostoUmbralDTO]
    umbral_optimo: float
    costo_optimo: int
    graficos: list[str]
    eventos: list[str]
