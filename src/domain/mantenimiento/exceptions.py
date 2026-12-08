"""src/domain/mantenimiento/exceptions.py — Errores de negocio del caso de fallas de máquinas.

Heredan de ValueError: quien ya capturaba ValueError sigue funcionando.
"""

from __future__ import annotations


class ErrorMantenimiento(ValueError):
    """Raíz de los errores del bounded context mantenimiento."""


class FugaDeDatosError(ErrorMantenimiento):
    """Una variable que solo se conoce después de la falla entró como feature."""

    def __init__(self, columnas: list[str]) -> None:
        self.columnas = columnas
        super().__init__(f"Data leakage detectado: las columnas {columnas} están prohibidas en X.")


class SinResultadosError(ErrorMantenimiento):
    """Se pidió un resultado de una tarea que todavía no se ejecutó."""


class DatasetNoEncontradoError(ErrorMantenimiento):
    """El archivo CSV de telemetría no se encontró en la ruta esperada."""
