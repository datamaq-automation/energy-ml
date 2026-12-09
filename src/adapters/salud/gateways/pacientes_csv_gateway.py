"""src/adapters/salud/gateways/pacientes_csv_gateway.py — Carga y limpieza inicial de pima.csv."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.domain.salud.services import validate_no_clinical_zeros, validate_no_data_leakage
from src.domain.salud.value_objects import (
    COLUMNAS_CEROS_FALTANTES,
    COLUMNAS_PIMA,
    PREDICTORES_CLINICOS,
    TARGET_COLUMN,
)


def load_and_clean_pima(csv_path: Path) -> pd.DataFrame:
    """Carga pima.csv (con o sin cabecera) y convierte ceros inválidos a NaN."""
    raw = pd.read_csv(csv_path, header=None, nrows=1)
    first_cell = str(raw.iloc[0, 0]).strip()
    if first_cell == COLUMNAS_PIMA[0]:
        df = pd.read_csv(csv_path)
    else:
        df = pd.read_csv(csv_path, header=None, names=list(COLUMNAS_PIMA))

    if tuple(df.columns) != COLUMNAS_PIMA:
        raise ValueError(
            f"Esquema inesperado en {csv_path}: {list(df.columns)}. Esperado: {list(COLUMNAS_PIMA)}"
        )

    cleaned = df.copy()
    for col in COLUMNAS_CEROS_FALTANTES:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").replace(0, np.nan)

    zero_counts = {col: int((cleaned[col] == 0).sum()) for col in COLUMNAS_CEROS_FALTANTES}
    validate_no_clinical_zeros(zero_counts)
    validate_no_data_leakage(list(PREDICTORES_CLINICOS))
    if TARGET_COLUMN not in cleaned.columns:
        raise ValueError(f"Falta la columna objetivo {TARGET_COLUMN}.")
    return cleaned


class PacientesCsvGateway:
    """Implementación CSV del puerto RepositorioPacientes."""

    def __init__(self, csv_path: Path) -> None:
        self._csv_path = csv_path

    def cargar(self) -> pd.DataFrame:
        """Lee y limpia los registros clínicos convirtiendo ceros imposibles en NaN."""
        return load_and_clean_pima(self._csv_path)
