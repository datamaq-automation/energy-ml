"""src/domain/marketing/exceptions.py — Errores de negocio del caso de campaña bancaria.

Heredan de ValueError: quien ya capturaba ValueError sigue funcionando.
"""

from __future__ import annotations


class ErrorMarketing(ValueError):
    """Raíz de los errores del bounded context marketing."""


class ColumnasFaltantesError(ErrorMarketing):
    """La tabla no trae las columnas que necesita el paso siguiente."""

    def __init__(self, mensaje: str, columnas: list[str]) -> None:
        self.columnas = columnas
        super().__init__(mensaje)


class FugaDeDatosError(ErrorMarketing):
    """Una feature solo se conoce después de llamar al cliente o es la etiqueta."""

    def __init__(self, columnas: list[str]) -> None:
        self.columnas = columnas
        super().__init__(f"Fuga de datos: {columnas} no pueden usarse como entrada.")


class SinDiagnosticosError(ErrorMarketing):
    """No hay diagnósticos de K-means para elegir k."""


class SinCandidatosError(ErrorMarketing):
    """No hay modelos candidatos o puntos de campaña para elegir."""
