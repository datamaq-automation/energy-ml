"""src/domain/marketing/exceptions.py — Excepciones de negocio del dominio marketing."""

from __future__ import annotations


class MarketingDomainError(ValueError):
    """Error base de reglas de negocio para el caso de marketing."""


class DataLeakageError(MarketingDomainError):
    """Se dispara cuando una variable prohibida entra como feature."""

    def __init__(self, forbidden_found: list[str]) -> None:
        cols = ", ".join(sorted(forbidden_found))
        super().__init__(f"Fuga de datos detectada en variables de entrada: {cols}")


class DatasetNotFoundError(MarketingDomainError):
    """Se dispara cuando no existe el CSV esperado en la ruta configurada."""

    def __init__(self, csv_path: str) -> None:
        super().__init__(f"No se encontró el dataset de marketing en: {csv_path}")


class InvalidDatasetSchemaError(MarketingDomainError):
    """Se dispara cuando faltan columnas requeridas en el dataset."""

    def __init__(self, missing_columns: list[str]) -> None:
        cols = ", ".join(sorted(missing_columns))
        super().__init__(f"Faltan columnas obligatorias en el dataset: {cols}")


class InvalidSplitConfigurationError(MarketingDomainError):
    """Se dispara cuando los parámetros de partición train/test son inválidos."""

    def __init__(self, test_size: float) -> None:
        super().__init__(f"test_size debe estar entre 0 y 1, recibido: {test_size}")
