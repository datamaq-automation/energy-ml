"""src/infrastructure/cli/run_marketing.py — Entrypoint ejecutable con un comando."""

from __future__ import annotations

from pathlib import Path

from src.adapters.marketing.controllers.marketing_controller import MarketingController
from src.adapters.marketing.gateways.uci_marketing_gateway import UciMarketingGateway
from src.adapters.marketing.presenters.marketing_presenter import MarketingPresenter
from src.application.marketing.dtos.marketing_request import RunMarketingStudyRequest
from src.application.marketing.use_cases.run_marketing_study import RunMarketingStudyUseCase
from src.infrastructure.graficos.marketing_charts import save_marketing_charts
from src.infrastructure.settings.logger import logger
from src.infrastructure.sklearn.marketing_models import (
    SklearnMarketingClassification,
    SklearnMarketingSegmentation,
)


def run_marketing_pipeline(request: RunMarketingStudyRequest | None = None) -> Path:
    """Construye dependencias, corre Tareas A/B/C, guarda gráficos e informe."""
    req = request or RunMarketingStudyRequest()
    controller = MarketingController(
        use_case=RunMarketingStudyUseCase(
            dataset_port=UciMarketingGateway(),
            segmentation_port=SklearnMarketingSegmentation(),
            classification_port=SklearnMarketingClassification(),
        ),
        presenter=MarketingPresenter(),
    )
    response, markdown_report = controller.run(req)
    chart_paths = save_marketing_charts(response, req.output_dir)
    report_file = Path(req.report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(markdown_report, encoding="utf-8")
    logger.info("Informe generado en: %s", report_file)
    logger.info("Gráficos generados: %s", ", ".join(chart_paths))
    return report_file


def main() -> None:
    """Punto de entrada CLI sin print() directo."""
    run_marketing_pipeline()


if __name__ == "__main__":
    main()
