"""src/adapters/marketing/gateways/bank_marketing_uci_gateway.py — Dataset Bank Marketing (UCI #222).

Implementa el puerto RepositorioClientes: lee datos/marketing/bank-full.csv o,
si no está, lo saca del zip de UCI (que trae otro zip adentro, bank.zip). Si
tampoco hay zip, lo descarga. Licencia del dataset: CC BY 4.0.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from src.domain.marketing.exceptions import ColumnasFaltantesError
from src.domain.marketing.value_objects import COLUMNA_ETIQUETA, COLUMNAS_FEATURES

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
CSV_FILENAME = "bank-full.csv"
ZIP_FILENAME = "bank_marketing.zip"
ZIP_INTERNO = "bank.zip"
DEFAULT_DATA_DIR = Path("datos/marketing")


def download_dataset(destino: Path = DEFAULT_DATA_DIR) -> Path:
    """Descarga el zip de UCI dentro de `destino` y devuelve su ruta."""
    destino.mkdir(parents=True, exist_ok=True)
    ruta_zip = destino / ZIP_FILENAME
    with urlopen(UCI_ZIP_URL, timeout=60) as respuesta:
        ruta_zip.write_bytes(respuesta.read())
    return ruta_zip


def leer_desde_zip(ruta_zip: Path) -> pd.DataFrame:
    """Lee bank-full.csv del zip de UCI, esté directo o dentro de bank.zip."""
    with zipfile.ZipFile(ruta_zip) as externo:
        nombres = externo.namelist()
        if CSV_FILENAME in nombres:
            with externo.open(CSV_FILENAME) as archivo:
                return pd.read_csv(archivo, sep=";")
        if ZIP_INTERNO not in nombres:
            raise FileNotFoundError(f"{ruta_zip} no contiene {CSV_FILENAME} ni {ZIP_INTERNO}.")
        interno_bytes = io.BytesIO(externo.read(ZIP_INTERNO))
    with zipfile.ZipFile(interno_bytes) as interno, interno.open(CSV_FILENAME) as archivo:
        return pd.read_csv(archivo, sep=";")


def validar_columnas(df: pd.DataFrame, origen: Path) -> pd.DataFrame:
    """Exige las features permitidas y la etiqueta."""
    faltantes = [c for c in [*COLUMNAS_FEATURES, COLUMNA_ETIQUETA] if c not in df.columns]
    if faltantes:
        raise ColumnasFaltantesError(
            f"{origen} no tiene las columnas esperadas: {faltantes}", faltantes
        )
    return df


class BankMarketingUciGateway:
    """Fuente de clientes: CSV local, el zip de UCI o una descarga si no hay ninguno."""

    def __init__(self, carpeta: Path = DEFAULT_DATA_DIR, descargar_si_falta: bool = True) -> None:
        self._carpeta = carpeta
        self._descargar_si_falta = descargar_si_falta

    def cargar(self) -> pd.DataFrame:
        """Devuelve la tabla cruda de clientes (separador ';')."""
        ruta_csv = self._carpeta / CSV_FILENAME
        if ruta_csv.exists():
            return validar_columnas(pd.read_csv(ruta_csv, sep=";"), ruta_csv)
        ruta_zip = self._carpeta / ZIP_FILENAME
        if not ruta_zip.exists():
            if not self._descargar_si_falta:
                raise FileNotFoundError(
                    f"No se encontró {ruta_csv} ni {ruta_zip}. Descargá el dataset 222 de UCI."
                )
            ruta_zip = download_dataset(self._carpeta)
        return validar_columnas(leer_desde_zip(ruta_zip), ruta_zip)
