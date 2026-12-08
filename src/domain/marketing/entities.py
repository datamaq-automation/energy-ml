"""src/domain/marketing/entities.py — Entidad agregada del estudio de marketing."""

from __future__ import annotations

from dataclasses import dataclass

from src.domain.marketing.events import MarketingEvent
from src.domain.marketing.value_objects import (
    CampaignLiftPoint,
    ClassificationMetrics,
    ElbowSilhouettePoint,
    SegmentProfile,
)


@dataclass(frozen=True)
class MarketingStudy:
    """Resultado consolidado de las tareas A, B y C para una corrida."""

    study_id: str
    total_rows: int
    positive_rows: int
    chosen_k: int
    elbow_points: tuple[ElbowSilhouettePoint, ...]
    segments: tuple[SegmentProfile, ...]
    model_metrics: tuple[ClassificationMetrics, ...]
    best_model_name: str
    campaign_points: tuple[CampaignLiftPoint, ...]
    domain_events: tuple[MarketingEvent, ...]

    def overall_acceptance_rate(self) -> float:
        """Devuelve la tasa global de aceptación del conjunto analizado."""
        if self.total_rows == 0:
            return 0.0
        return self.positive_rows / self.total_rows

    def best_model_metrics(self) -> ClassificationMetrics:
        """Obtiene las métricas correspondientes al modelo seleccionado."""
        for item in self.model_metrics:
            if item.model_name == self.best_model_name:
                return item
        return self.model_metrics[-1]
