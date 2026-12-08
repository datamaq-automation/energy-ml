"""src/application/marketing/use_cases/run_marketing_study.py — Caso de uso principal."""

from __future__ import annotations

from collections.abc import Sequence

from src.application.marketing.dtos.marketing_request import RunMarketingStudyRequest
from src.application.marketing.dtos.marketing_response import RunMarketingStudyResponse
from src.application.marketing.mappers.marketing_mapper import map_study_to_response
from src.domain.marketing.entities import MarketingStudy
from src.domain.marketing.events import build_marketing_event
from src.domain.marketing.repositories import (
    MarketingClassificationPort,
    MarketingDatasetPort,
    MarketingSegmentationPort,
)
from src.domain.marketing.services import (
    compute_campaign_rates,
    validate_feature_columns,
    validate_split_ratio,
)
from src.domain.marketing.value_objects import (
    CAMPAIGN_TOP_FRACTIONS,
    KMEANS_K_RANGE,
    POSITIVE_LABEL,
    TARGET_COLUMN,
    TREE_DEPTH_RANGE,
    CampaignLiftPoint,
)


def simulate_campaign_lift(
    scored_test: Sequence[tuple[int, float]],
    fractions: Sequence[float],
) -> list[CampaignLiftPoint]:
    """Ordena clientes de test por probabilidad y simula cortes top vs azar."""
    ordered = sorted(scored_test, key=lambda pair: pair[1], reverse=True)
    total_clients = len(ordered)
    total_yes = sum(label for label, _ in ordered)
    points: list[CampaignLiftPoint] = []
    for fraction in fractions:
        cutoff = max(1, round(total_clients * fraction)) if total_clients > 0 else 0
        model_yes = sum(label for label, _ in ordered[:cutoff])
        random_yes = total_yes * fraction
        capture_rate, lost_rate = compute_campaign_rates(model_yes, total_yes)
        points.append(
            CampaignLiftPoint(
                fraction=fraction,
                contacted_clients=cutoff,
                model_acceptances=model_yes,
                random_acceptances=random_yes,
                capture_rate=capture_rate,
                lost_acceptances_rate=lost_rate,
            )
        )
    return points


class RunMarketingStudyUseCase:
    """Orquesta las tareas A (clustering), B (clasificación) y C (campaña)."""

    def __init__(
        self,
        dataset_port: MarketingDatasetPort,
        segmentation_port: MarketingSegmentationPort,
        classification_port: MarketingClassificationPort,
    ) -> None:
        self._dataset_port = dataset_port
        self._segmentation_port = segmentation_port
        self._classification_port = classification_port

    def execute(self, request: RunMarketingStudyRequest) -> RunMarketingStudyResponse:
        """Ejecuta el estudio completo validando reglas anti-fuga."""
        validate_split_ratio(request.test_size)
        csv_path = self._dataset_port.ensure_dataset(
            request.dataset_path,
            request.download_if_missing,
        )
        records = self._dataset_port.load_raw_records(csv_path)
        if records:
            feature_cols = [c for c in records[0] if c not in {"duration", TARGET_COLUMN}]
            validate_feature_columns(feature_cols)
        elbow_points, chosen_k, segments = self._segmentation_port.run_segmentation(
            records=records,
            k_values=KMEANS_K_RANGE,
            random_state=request.random_state,
        )
        ev_a = build_marketing_event("TareaA", f"Segmentación completada con k={chosen_k}")
        model_metrics, best_name, scored_test = self._classification_port.evaluate_models(
            records=records,
            test_size=request.test_size,
            random_state=request.random_state,
            tree_depths=TREE_DEPTH_RANGE,
        )
        ev_b = build_marketing_event("TareaB", f"Mejor modelo clasificador: {best_name}")
        campaign_points = simulate_campaign_lift(scored_test, CAMPAIGN_TOP_FRACTIONS)
        ev_c = build_marketing_event("TareaC", "Simulación de campaña 20/40/100% finalizada")
        positive_rows = sum(1 for row in records if row.get(TARGET_COLUMN) == POSITIVE_LABEL)
        study = MarketingStudy(
            study_id=f"marketing-seed-{request.random_state}",
            total_rows=len(records),
            positive_rows=positive_rows,
            chosen_k=chosen_k,
            elbow_points=tuple(elbow_points),
            segments=tuple(segments),
            model_metrics=tuple(model_metrics),
            best_model_name=best_name,
            campaign_points=tuple(campaign_points),
            domain_events=(ev_a, ev_b, ev_c),
        )
        return map_study_to_response(study)
