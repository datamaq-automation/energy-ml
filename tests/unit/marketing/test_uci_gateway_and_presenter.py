"""tests/unit/marketing/test_uci_gateway_and_presenter.py — Pruebas de gateway UCI y presenter."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.adapters.marketing.gateways.uci_marketing_gateway import (
    UciMarketingGateway,
    _extract_bank_full_from_zip,
)
from src.adapters.marketing.presenters.marketing_presenter import MarketingPresenter
from src.domain.marketing.exceptions import DatasetNotFoundError


def test_uci_gateway_loads_semicolon_csv_and_missing_raises(tmp_path: Path) -> None:
    """Lee CSV con punto y coma y lanza DatasetNotFoundError si falta."""
    gateway = UciMarketingGateway()
    csv_path = tmp_path / "bank-full.csv"
    csv_path.write_text("age;job;y\n35;technician;yes\n", encoding="utf-8")

    rows = gateway.load_raw_records(str(csv_path))
    assert rows == [{"age": "35", "job": "technician", "y": "yes"}]
    assert gateway.ensure_dataset(str(csv_path), download_if_missing=False) == str(csv_path)

    with pytest.raises(DatasetNotFoundError):
        gateway.ensure_dataset(str(tmp_path / "no-existe.csv"), download_if_missing=False)


def test_extract_nested_zip_and_presenter_render(tmp_path: Path) -> None:
    """Extrae bank-full.csv desde zip anidado y formatea el informe Markdown."""
    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w") as inner_zf:
        inner_zf.writestr("bank-full.csv", "age;y\n40;no\n")

    outer_buf = io.BytesIO()
    with zipfile.ZipFile(outer_buf, "w") as outer_zf:
        outer_zf.writestr("bank.zip", inner_buf.getvalue())

    out_csv = tmp_path / "extracted.csv"
    _extract_bank_full_from_zip(outer_buf.getvalue(), out_csv)
    assert out_csv.read_text(encoding="utf-8") == "age;y\n40;no\n"

    resp = SimpleNamespace(
        total_rows=10,
        positive_rows=2,
        overall_acceptance_rate=0.2,
        chosen_k=2,
        elbow_points=[SimpleNamespace(k=2, inertia=100.0, silhouette=0.5)],
        segments=[
            SimpleNamespace(
                cluster_id=0,
                size=10,
                share=1.0,
                acceptance_rate=0.2,
                description="General",
            )
        ],
        model_metrics=[
            SimpleNamespace(
                model_name="LogisticRegression",
                accuracy=0.8,
                precision_yes=0.5,
                recall_yes=0.5,
                f1_yes=0.5,
                note="ok",
                confusion=SimpleNamespace(tn=7, fp=1, fn=1, tp=1),
            )
        ],
        best_model_name="LogisticRegression",
        campaign_points=[
            SimpleNamespace(
                fraction=0.2,
                contacted_clients=2,
                model_acceptances=1,
                random_acceptances=0.4,
                capture_rate=0.5,
                lost_acceptances_rate=0.5,
            )
        ],
        events_count=2,
    )
    md = MarketingPresenter().render_markdown(resp)  # type: ignore[arg-type]
    assert "Tarea A" in md
    assert "Tarea B" in md
    assert "Tarea C" in md
