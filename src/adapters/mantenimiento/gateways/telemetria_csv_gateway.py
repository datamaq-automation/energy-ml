"""src/adapters/mantenimiento/gateways/telemetria_csv_gateway.py — Telemetría del AI4I 2020 dataset.

Implementa el puerto RepositorioTelemetria: lee el CSV, elimina las columnas
que no existen al momento de predecir y valida contra fuga de datos.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.domain.mantenimiento.services import validate_no_data_leakage
from src.domain.mantenimiento.value_objects import FORBIDDEN_COLUMNS, TARGET_COLUMN


def load_and_prepare_telemetry(csv_path: Path) -> pd.DataFrame:
    """Carga el CSV de telemetría y elimina columnas prohibidas (excepto la etiqueta)."""
    df = pd.read_csv(csv_path)
    drop_cols = [c for c in FORBIDDEN_COLUMNS if c != TARGET_COLUMN and c in df.columns]
    cleaned = df.drop(columns=drop_cols)
    feature_cols = [c for c in cleaned.columns if c != TARGET_COLUMN]
    validate_no_data_leakage(feature_cols)
    return cleaned


class TelemetriaCsvGateway:
    """Fuente de telemetría desde un CSV local (el dataset UCI no se versiona)."""

    def __init__(self, csv_path: Path) -> None:
        self._csv_path = csv_path

    def cargar(self) -> pd.DataFrame:
        """Devuelve la telemetría sin columnas con fuga de datos."""
        return load_and_prepare_telemetry(self._csv_path)
