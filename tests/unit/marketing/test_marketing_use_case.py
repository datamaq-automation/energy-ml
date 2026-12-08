"""tests/unit/marketing/test_marketing_use_case.py — Tests de aplicación e integración."""

from __future__ import annotations

from pathlib import Path

from src.application.marketing.dtos.marketing_request import RunMarketingStudyRequest
from src.domain.marketing.value_objects import ALLOWED_INPUT_COLUMNS
from src.infrastructure.cli.run_marketing import run_marketing_pipeline
from src.infrastructure.sklearn.marketing_models import SklearnMarketingClassification


def _synthetic_records(count: int = 80) -> list[dict[str, str]]:
    """Genera registros sintéticos con estructura exacta de bank-full.csv."""
    rows: list[dict[str, str]] = []
    for idx in range(count):
        is_yes = idx % 5 == 0
        rows.append(
            {
                "age": str(25 + (idx % 35)),
                "job": "technician" if is_yes else "blue-collar",
                "marital": "single" if is_yes else "married",
                "education": "tertiary" if is_yes else "secondary",
                "default": "no",
                "balance": str(3200 if is_yes else 250 + idx),
                "housing": "no" if is_yes else "yes",
                "loan": "no",
                "contact": "cellular",
                "day": str((idx % 28) + 1),
                "month": "may",
                "duration": "999",
                "campaign": str(1 if is_yes else 4),
                "pdays": str(12 if is_yes else -1),
                "previous": str(2 if is_yes else 0),
                "poutcome": "success" if is_yes else "unknown",
                "y": "yes" if is_yes else "no",
            }
        )
    return rows


def test_classification_excludes_duration_and_beats_baseline() -> None:
    """Verifica ausencia de duration/y en entrada y mejora de recall sobre baseline."""
    records = _synthetic_records(100)
    assert "duration" not in ALLOWED_INPUT_COLUMNS
    assert "y" not in ALLOWED_INPUT_COLUMNS

    clf = SklearnMarketingClassification()
    metrics, best_name, scored_test = clf.evaluate_models(
        records=records,
        test_size=0.2,
        random_state=42,
        tree_depths=(3, 4, 5, 6),
    )
    baseline = next(m for m in metrics if m.model_name.startswith("Baseline"))
    chosen = next(m for m in metrics if m.model_name == best_name)
    assert baseline.recall_yes == 0.0
    assert chosen.recall_yes > baseline.recall_yes
    assert len(scored_test) == 20


def test_end_to_end_pipeline_with_local_csv(tmp_path: Path) -> None:
    """Ejecuta el pipeline completo sobre un CSV temporal y verifica entregables."""
    csv_file = tmp_path / "bank-full.csv"
    records = _synthetic_records(80)
    headers = list(records[0].keys())
    lines = [";".join(headers)]
    lines.extend(";".join(row[h] for h in headers) for row in records)
    csv_file.write_text("\n".join(lines), encoding="utf-8")

    out_dir = tmp_path / "outputs"
    report_path = tmp_path / "informe.md"
    req = RunMarketingStudyRequest(
        dataset_path=str(csv_file),
        download_if_missing=False,
        output_dir=str(out_dir),
        report_path=str(report_path),
    )
    generated = run_marketing_pipeline(req)
    assert generated.is_file()
    content = generated.read_text(encoding="utf-8")
    assert "Tarea A" in content and "Tarea B" in content and "Tarea C" in content
    assert (out_dir / "curva_aceptaciones_acumuladas.png").is_file()
    assert (out_dir / "codo_y_silueta_kmeans.png").is_file()
