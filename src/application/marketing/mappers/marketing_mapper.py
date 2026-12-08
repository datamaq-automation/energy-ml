"""src/application/marketing/mappers/marketing_mapper.py — Mapper entidad a DTO."""

from __future__ import annotations

from src.application.marketing.dtos.marketing_response import (
    CampaignPointDto,
    ConfusionCountsDto,
    ElbowPointDto,
    ModelMetricsDto,
    RunMarketingStudyResponse,
    SegmentDto,
)
from src.domain.marketing.entities import MarketingStudy


def map_study_to_response(study: MarketingStudy) -> RunMarketingStudyResponse:
    """Convierte la entidad MarketingStudy al DTO RunMarketingStudyResponse."""
    return RunMarketingStudyResponse(
        study_id=study.study_id,
        total_rows=study.total_rows,
        positive_rows=study.positive_rows,
        overall_acceptance_rate=study.overall_acceptance_rate(),
        chosen_k=study.chosen_k,
        elbow_points=[
            ElbowPointDto(k=p.k, inertia=p.inertia, silhouette=p.silhouette)
            for p in study.elbow_points
        ],
        segments=[
            SegmentDto(
                cluster_id=s.cluster_id,
                size=s.size,
                share=s.share,
                acceptance_rate=s.acceptance_rate,
                description=s.description,
            )
            for s in study.segments
        ],
        model_metrics=[
            ModelMetricsDto(
                model_name=m.model_name,
                accuracy=m.accuracy,
                precision_yes=m.precision_yes,
                recall_yes=m.recall_yes,
                f1_yes=m.f1_yes,
                confusion=ConfusionCountsDto(
                    tn=m.confusion.tn,
                    fp=m.confusion.fp,
                    fn=m.confusion.fn,
                    tp=m.confusion.tp,
                ),
                note=m.note,
            )
            for m in study.model_metrics
        ],
        best_model_name=study.best_model_name,
        campaign_points=[
            CampaignPointDto(
                fraction=c.fraction,
                contacted_clients=c.contacted_clients,
                model_acceptances=c.model_acceptances,
                random_acceptances=c.random_acceptances,
                capture_rate=c.capture_rate,
                lost_acceptances_rate=c.lost_acceptances_rate,
            )
            for c in study.campaign_points
        ],
        events_count=len(study.domain_events),
    )
