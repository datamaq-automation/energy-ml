"""src/domain/salud/exceptions.py — Errores de negocio del caso clínico Pima Indians Diabetes.

Heredan de ValueError para mantener compatibilidad con validadores estándar.
"""

from __future__ import annotations


class ErrorSalud(ValueError):
    """Raíz de los errores del bounded context salud."""


class FugaDeDatosError(ErrorSalud):
    """Se detectó la variable objetivo (Outcome) u otra columna prohibida en X."""

    def __init__(self, columnas: list[str]) -> None:
        self.columnas = columnas
        super().__init__(f"Data leakage detectado: las columnas {columnas} no pueden entrar en X.")


class CerosClinicosInvalidosError(ErrorSalud):
    """Quedaron ceros imposibles en columnas clínicas tras la limpieza de faltantes."""

    def __init__(self, columnas_con_ceros: dict[str, int]) -> None:
        self.columnas_con_ceros = columnas_con_ceros
        super().__init__(
            f"Ceros clínicos inválidos tras limpiar faltantes (0 -> NaN): {columnas_con_ceros}."
        )


class SinResultadosError(ErrorSalud):
    """Se solicitó un resultado de una tarea que aún no fue ejecutada."""
