"""src/adapters/marketing/controllers/marketing_controller.py — Controlador de marketing."""

from __future__ import annotations

from src.adapters.marketing.gateways.marketing_ml_gateway import MarketingMlGateway
from src.adapters.marketing.presenters.marketing_presenter import (
    format_markdown_report,
    format_study_summary,
)
from src.application.marketing.dtos.marketing_request import RunMarketingStudyRequest
from src.application.marketing.use_cases.run_marketing_study import RunMarketingStudyUseCase


class MarketingController:
    """Coordina la ejecución del estudio de marketing desde adaptadores."""

    def __init__(self, use_case: RunMarketingStudyUseCase | None = None) -> None:
        if use_case is None:
            gateway = MarketingMlGateway()
            use_case = RunMarketingStudyUseCase(
                dataset_port=gateway,
                segmentation_port=gateway,
                classification_port=gateway,
            )
        self._use_case = use_case

    def run(self, request: RunMarketingStudyRequest) -> dict[str, object]:
        """Ejecuta el caso de uso y devuelve el resumen serializado."""
        response = self._use_case.execute(request)
        return format_study_summary(response)

    def run_markdown(self, request: RunMarketingStudyRequest) -> str:
        """Ejecuta el caso de uso y devuelve el informe formateado en Markdown."""
        response = self._use_case.execute(request)
        return format_markdown_report(response)
