"""src/domain/educacion/exceptions.py — Errores de negocio de la priorización territorial educativa.

Heredan de ValueError: quien ya capturaba ValueError sigue funcionando.
"""

from __future__ import annotations


class ErrorEducacion(ValueError):
    """Raíz de los errores del bounded context educación."""


class IndicadorEducativoInvalidoError(ErrorEducacion):
    """El indicador educativo no cumple con los rangos o formato esperados."""

    def __init__(self, indicador: str, valor: float) -> None:
        self.indicador = indicador
        self.valor = valor
        super().__init__(f"Indicador educativo inválido '{indicador}' con valor {valor}.")


class EscuelaNoEncontradaError(ErrorEducacion):
    """La escuela solicitada no existe en el registro territorial."""

    def __init__(self, cue: str) -> None:
        self.cue = cue
        super().__init__(f"No se encontró la escuela con CUE '{cue}'.")


class CriterioPriorizacionInvalidoError(ErrorEducacion):
    """Los pesos o parámetros para la priorización territorial no son válidos."""
