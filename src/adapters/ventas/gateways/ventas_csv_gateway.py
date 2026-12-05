"""src/adapters/ventas/gateways/ventas_csv_gateway.py — Lee las ventas diarias desde un CSV (date, store, item, sales).

Implementa el puerto FuenteVentas.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.domain.ventas.exceptions import DatosInvalidosError
from src.domain.ventas.value_objects import COLUMNAS_VENTAS

DEFAULT_DATA = Path("datos/ventas/demanda.csv")


class VentasCsvGateway:
    """Valida las columnas del CSV y entrega las ventas listas para agrupar y pronosticar."""

    def __init__(self, csv_path: Path = DEFAULT_DATA) -> None:
        self._csv_path = csv_path

    def cargar(self) -> pd.DataFrame:
        """Devuelve la tabla de ventas con la fecha convertida y ordenada por serie y día."""
        ventas = pd.read_csv(self._csv_path)
        faltan = [c for c in COLUMNAS_VENTAS if c not in ventas.columns]
        if faltan:
            raise DatosInvalidosError(f"Al CSV {self._csv_path} le faltan las columnas {faltan}.")
        ventas["date"] = pd.to_datetime(ventas["date"])
        return ventas.sort_values(["store", "item", "date"]).reset_index(drop=True)
