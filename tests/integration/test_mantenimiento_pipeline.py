"""tests/integration/test_mantenimiento_pipeline.py — Gateway, caso de uso y scikit-learn de punta a punta."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.adapters.mantenimiento.gateways.maquinas_csv_gateway import MaquinasCsvGateway
from src.application.mantenimiento.dtos.analizar_fallas_request import AnalizarFallasRequest
from src.application.mantenimiento.use_cases.analizar_fallas import AnalizarFallasUseCase
from src.infrastructure.sklearn.mantenimiento_modelador import ModeladorFallasSklearn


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


def test_pipeline_completo_con_datos_sinteticos(tmp_path: Path) -> None:
    csv = _escribir_csv(tmp_path / "ai4i2020.csv")
    caso_de_uso = AnalizarFallasUseCase(MaquinasCsvGateway(csv), ModeladorFallasSklearn())

    respuesta = caso_de_uso.execute(
        AnalizarFallasRequest(id_informe="integracion", destino_graficos=str(tmp_path / "graficos"))
    )

    assert respuesta.maquinas == 400
    assert [m.nombre for m in respuesta.modelos] == ["baseline", "logistic", "forest"]
    assert respuesta.mejor_modelo in {"logistic", "forest"}
    assert all(Path(ruta).exists() for ruta in respuesta.graficos)
