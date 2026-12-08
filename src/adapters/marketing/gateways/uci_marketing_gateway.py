"""src/adapters/marketing/gateways/uci_marketing_gateway.py — Gateway CSV y descarga UCI 222."""

from __future__ import annotations

import csv
import io
import logging
import urllib.request
import zipfile
from pathlib import Path

from src.domain.marketing.exceptions import DatasetNotFoundError

UCI_BANK_MARKETING_ZIP_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
logger = logging.getLogger(__name__)


def _extract_bank_full_from_zip(zip_bytes: bytes, target_path: Path) -> None:
    """Extrae bank-full.csv desde el ZIP de UCI (soporta ZIP anidado bank.zip)."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as outer_zip:
        names = outer_zip.namelist()
        direct = [n for n in names if n.endswith("bank-full.csv")]
        if direct:
            target_path.write_bytes(outer_zip.read(direct[0]))
            return
        nested = [n for n in names if n.endswith("bank.zip")]
        if nested:
            inner_bytes = outer_zip.read(nested[0])
            with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner_zip:
                inner_direct = [n for n in inner_zip.namelist() if n.endswith("bank-full.csv")]
                if inner_direct:
                    target_path.write_bytes(inner_zip.read(inner_direct[0]))
                    return
    raise DatasetNotFoundError(str(target_path))


class UciMarketingGateway:
    """Adaptador de lectura local y descarga reproducible desde UCI Repository."""

    def ensure_dataset(self, csv_path: str, download_if_missing: bool) -> str:
        """Devuelve la ruta al CSV si existe, o lo descarga de UCI si está habilitado."""
        target = Path(csv_path)
        if target.is_file():
            return str(target)
        if not download_if_missing:
            raise DatasetNotFoundError(csv_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Descargando Bank Marketing (UCI 222) desde %s",
            UCI_BANK_MARKETING_ZIP_URL,
        )
        with urllib.request.urlopen(UCI_BANK_MARKETING_ZIP_URL, timeout=60) as resp:
            zip_bytes = resp.read()
        _extract_bank_full_from_zip(zip_bytes, target)
        logger.info("Dataset guardado en %s", target)
        return str(target)

    def load_raw_records(self, csv_path: str) -> list[dict[str, str]]:
        """Lee el CSV separado por punto y coma sin alterar tipos de negocio."""
        path = Path(csv_path)
        if not path.is_file():
            raise DatasetNotFoundError(csv_path)
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=";")
            return [dict(row) for row in reader]
