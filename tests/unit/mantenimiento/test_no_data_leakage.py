"""tests/unit/mantenimiento/test_no_data_leakage.py — Verifica anti-fuga con datos reales."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.domain.mantenimiento.value_objects import FORBIDDEN_COLUMNS, TARGET_COLUMN

CSV_PATH = Path("datos/mantenimiento/ai4i2020.csv")
SKIP_MSG = "Dataset ai4i2020.csv no disponible localmente"


@pytest.fixture()
def loaded_data() -> tuple[object, object]:
    """Carga y splitea los datos reales; salta si no existe el CSV."""
    if not CSV_PATH.exists():
        pytest.skip(SKIP_MSG)
    import pandas as pd

    from src.infrastructure.sklearn.mantenimiento_pipeline import split_and_preprocess

    df = pd.read_csv(CSV_PATH)
    drop_cols = [c for c in FORBIDDEN_COLUMNS if c != TARGET_COLUMN and c in df.columns]
    cleaned = df.drop(columns=drop_cols)
    x_train, x_test, y_train, y_test, _, _ = split_and_preprocess(cleaned)
    return x_train, x_test, y_train, y_test


def test_no_forbidden_columns_in_x_train(loaded_data: tuple[object, ...]) -> None:
    x_train = loaded_data[0]
    forbidden = {c.lower() for c in FORBIDDEN_COLUMNS}
    present = {c for c in x_train.columns if c.lower() in forbidden}  # type: ignore[union-attr]
    assert not present, f"Columnas prohibidas en X_train: {present}"


def test_no_forbidden_columns_in_x_test(loaded_data: tuple[object, ...]) -> None:
    x_test = loaded_data[1]
    forbidden = {c.lower() for c in FORBIDDEN_COLUMNS}
    present = {c for c in x_test.columns if c.lower() in forbidden}  # type: ignore[union-attr]
    assert not present, f"Columnas prohibidas en X_test: {present}"


def test_stratified_split_preserves_proportions(loaded_data: tuple[object, ...]) -> None:
    y_train = loaded_data[2]
    y_test = loaded_data[3]
    train_rate = float(y_train.mean())  # type: ignore[union-attr]
    test_rate = float(y_test.mean())  # type: ignore[union-attr]
    assert abs(train_rate - test_rate) < 0.02, (
        f"Split no estratificado: train={train_rate:.4f}, test={test_rate:.4f}"
    )


def test_models_beat_baseline_recall(loaded_data: tuple[object, ...]) -> None:
    if not CSV_PATH.exists():
        pytest.skip(SKIP_MSG)
    import pandas as pd

    from src.infrastructure.sklearn.mantenimiento_supervisado import run_task_b_supervised

    df = pd.read_csv(CSV_PATH)
    drop_cols = [c for c in FORBIDDEN_COLUMNS if c != TARGET_COLUMN and c in df.columns]
    cleaned = df.drop(columns=drop_cols)
    results, _ = run_task_b_supervised(cleaned)
    baseline_recall = results[0].recall
    for model in results[1:]:
        assert model.recall > baseline_recall, (
            f"{model.model_name} recall ({model.recall}) no supera baseline ({baseline_recall})"
        )
