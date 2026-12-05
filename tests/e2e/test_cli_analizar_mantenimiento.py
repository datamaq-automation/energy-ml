"""tests/e2e/test_cli_analizar_mantenimiento.py — CLI de mantenimiento de punta a punta con datos sintéticos."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.infrastructure.cli.analizar_mantenimiento import main


def _escribir_csv(destino: Path) -> Path:
    rng = np.random.default_rng(42)
    n = 400
    torque = rng.normal(40, 5, n)
    pd.DataFrame(
        {
            "UDI": range(n),
            "Product ID": [f"P{i}" for i in range(n)],
            "Type": ["L", "M", "H", "L"] * 100,
            "Air temperature [K]": rng.normal(300, 2, n),
            "Process temperature [K]": rng.normal(310, 2, n),
            "Rotational speed [rpm]": rng.normal(1500, 100, n),
            "Torque [Nm]": torque,
            "Tool wear [min]": rng.integers(0, 250, n),
            "Machine failure": (torque > 45).astype(int),
            "TWF": 0,
            "HDF": 0,
            "PWF": 0,
            "OSF": 0,
            "RNF": 0,
        }
    ).to_csv(destino, index=False)
    return destino


def test_cli_genera_los_graficos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv = _escribir_csv(tmp_path / "ai4i2020.csv")
    salida = tmp_path / "graficos"
    argv = ["analizar_mantenimiento", "--csv", str(csv), "--output-dir", str(salida)]
    monkeypatch.setattr(sys, "argv", argv)

    main()

    assert (salida / "codo_silueta.png").exists()
    assert list(salida.glob("matriz_confusion_*.png"))


def test_cli_sin_dataset_ni_descarga_no_genera_nada(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = ["analizar_mantenimiento", "--csv", str(tmp_path / "no_existe.csv")]
    monkeypatch.setattr(sys, "argv", [*argv, "--output-dir", str(tmp_path / "graficos")])

    main()

    assert not (tmp_path / "graficos").exists()
