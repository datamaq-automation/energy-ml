"""src/application/marketing/dtos/marketing_response.py — DTOs de salida del caso de uso."""

from __future__ import annotations

from pydantic import BaseModel


class ElbowPointDto(BaseModel):
    """DTO para un punto de evaluación de k en K-means."""

    k: int
    inertia: float
    silhouette: float


class SegmentDto(BaseModel):
    """DTO con la descripción y tasa de aceptación de cada segmento."""

    cluster_id: int
    size: int
    share: float
    acceptance_rate: float
    description: str


class ConfusionCountsDto(BaseModel):
    """DTO de la matriz de confusión sobre la clase positiva."""

    tn: int
    fp: int
    fn: int
    tp: int


class ModelMetricsDto(BaseModel):
    """DTO de métricas por modelo evaluado en Tarea B."""

    model_name: str
    accuracy: float
    precision_yes: float
    recall_yes: float
    f1_yes: float
    confusion: ConfusionCountsDto
    note: str = ""


class CampaignPointDto(BaseModel):
    """DTO con resultados de simulación de campaña por porcentaje de llamados."""

    fraction: float
    contacted_clients: int
    model_acceptances: int
    random_acceptances: float
    capture_rate: float
    lost_acceptances_rate: float


class RunMarketingStudyResponse(BaseModel):
    """Respuesta consolidada del flujo completo de marketing."""

    study_id: str
    total_rows: int
    positive_rows: int
    overall_acceptance_rate: float
    chosen_k: int
    elbow_points: list[ElbowPointDto]
    segments: list[SegmentDto]
    model_metrics: list[ModelMetricsDto]
    best_model_name: str
    campaign_points: list[CampaignPointDto]
    events_count: int
