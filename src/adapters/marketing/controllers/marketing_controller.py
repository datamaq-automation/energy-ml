"""src/adapters/marketing/controllers/marketing_controller.py — Controlador de marketing."""

from __future__ import annotations

from src.adapters.marketing.presenters.marketing_presenter import MarketingPresenter
from src.application.marketing.dtos.marketing_request import RunMarketingStudyRequest
from src.application.marketing.dtos.marketing_response import RunMarketingStudyResponse
from src.application.marketing.use_cases.run_marketing_study import RunMarketingStudyUseCase


class MarketingController:
    """Coordina la petición, el caso de uso y el formateo de salida."""

    def __init__(
        self,
        use_case: RunMarketingStudyUseCase,
        presenter: MarketingPresenter,
    ) -> None:
        self._use_case = use_case
        self._presenter = presenter

    def run(self, request: RunMarketingStudyRequest) -> tuple[RunMarketingStudyResponse, str]:
        """Ejecuta el estudio completo y devuelve respuesta estructurada e informe."""
        response = self._use_case.execute(request)
        markdown_report = self._presenter.render_markdown(response)
        return response, markdown_report
