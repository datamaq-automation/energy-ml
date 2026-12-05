"""src/adapters/mantenimiento/gateways/maquinas_csv_gateway.py — Telemetría AI4I 2020 (UCI, CC BY 4.0) desde un CSV local.

Implementa el puerto RepositorioMaquinas: lee el CSV y deja solo las columnas permitidas
más la etiqueta. El dataset no se versiona: `download_dataset` lo regenera desde UCI.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from src.domain.mantenimiento.repositories import RepositorioMaquinas
from src.domain.mantenimiento.services import validate_no_data_leakage
from src.domain.mantenimiento.value_objects import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)

DEFAULT_CSV_PATH: Path = Path("datos/mantenimiento/ai4i2020.csv")
DATASET_URL: str = (
    "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
)
TIMEOUT_SECONDS: int = 60


def load_machines(csv_path: Path) -> pd.DataFrame:
    """Lee el CSV y deja las variables permitidas más la etiqueta (sin modos de falla ni ids)."""
    features = [*CATEGORICAL_FEATURES, *NUMERIC_FEATURES]
    validate_no_data_leakage(features)
    return pd.read_csv(csv_path)[[*features, TARGET_COLUMN]].copy()


def download_dataset(url: str = DATASET_URL, destination: Path = DEFAULT_CSV_PATH) -> Path:
    """Descarga el zip, extrae su único CSV y lo guarda en destination."""
    with urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
    if len(csv_names) != 1:
        raise ValueError(f"Se esperaba un único CSV en el zip, hay: {csv_names}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(archive.read(csv_names[0]))
    return destination


class MaquinasCsvGateway(RepositorioMaquinas[pd.DataFrame]):
    """Fuente de máquinas desde un CSV local."""

    def __init__(self, csv_path: Path = DEFAULT_CSV_PATH) -> None:
        self._csv_path = csv_path

    def cargar(self) -> pd.DataFrame:
        """Devuelve la telemetría permitida y la etiqueta de falla."""
        return load_machines(self._csv_path)
