"""tests/unit/mantenimiento/test_gateway.py — El gateway deja solo variables permitidas y la etiqueta."""

from pathlib import Path

import pandas as pd

from src.adapters.mantenimiento.gateways.maquinas_csv_gateway import MaquinasCsvGateway
from src.domain.mantenimiento.value_objects import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)


def test_gateway_deja_solo_columnas_permitidas_y_etiqueta(tmp_path: Path) -> None:
    csv = tmp_path / "ai4i2020.csv"
    pd.DataFrame(
        {
            "UDI": [1, 2],
            "Product ID": ["a", "b"],
            "Type": ["L", "M"],
            "Air temperature [K]": [300.0, 301.0],
            "Process temperature [K]": [310.0, 311.0],
            "Rotational speed [rpm]": [1500, 1600],
            "Torque [Nm]": [40.0, 41.0],
            "Tool wear [min]": [0, 10],
            "Machine failure": [0, 1],
            "TWF": [0, 0],
            "HDF": [0, 1],
            "PWF": [0, 0],
            "OSF": [0, 0],
            "RNF": [0, 0],
        }
    ).to_csv(csv, index=False)

    datos = MaquinasCsvGateway(csv).cargar()

    assert set(datos.columns) == {*CATEGORICAL_FEATURES, *NUMERIC_FEATURES, TARGET_COLUMN}
