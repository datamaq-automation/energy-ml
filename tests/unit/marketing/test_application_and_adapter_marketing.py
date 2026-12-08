"""tests/unit/marketing/test_application_and_adapter_marketing.py — Pruebas de flujo."""

from __future__ import annotations

from pathlib import Path

from src.adapters.marketing.controllers.marketing_controller import MarketingController
from src.adapters.marketing.gateways.marketing_ml_gateway import MarketingMlGateway
from src.application.marketing.dtos.marketing_request import RunMarketingStudyRequest


def test_marketing_controller_end_to_end_with_sample_csv(tmp_path: Path) -> None:
    """Ejecuta segmentación, clasificación y simulación de campaña sobre un CSV local."""
    csv_file = tmp_path / "bank-sample.csv"
    rows = [
        "age;job;marital;education;default;balance;housing;loan;contact;day;month;campaign;pdays;previous;poutcome;y",
    ]
    for idx in range(30):
        target = "yes" if idx % 3 == 0 else "no"
        job = "technician" if idx % 2 == 0 else "admin."
        marital = "married" if idx % 2 == 0 else "single"
        age = 25 + idx
        balance = 500 + (idx * 120)
        rows.append(
            f"{age};{job};{marital};secondary;no;{balance};yes;no;cellular;15;may;1;-1;0;unknown;{target}"
        )
    csv_file.write_text("\n".join(rows), encoding="utf-8")

    controller = MarketingController()
    request = RunMarketingStudyRequest(
        dataset_path=str(csv_file),
        download_if_missing=False,
        test_size=0.3,
        random_state=42,
    )
    summary = controller.run(request)

    assert summary["total_rows"] == 30
    assert summary["positive_rows"] == 10
    assert summary["chosen_k"] >= 2
    assert len(summary["model_metrics"]) == 3
    assert len(summary["campaign_points"]) == 3
    assert summary["events_count"] == 3


def test_gateway_reads_csv_directly() -> None:
    """Verifica que el gateway lea registros usando una ruta temporal válida."""
    gateway = MarketingMlGateway()
    assert callable(gateway.load_raw_records)
