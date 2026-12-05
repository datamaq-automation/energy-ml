"""src/domain/ventas/exceptions.py — Errores de negocio del pronóstico de ventas.

Heredan de ValueError: quien ya capturaba ValueError sigue funcionando.
"""

from __future__ import annotations


class ErrorVentas(ValueError):
    """Raíz de los errores del bounded context ventas."""


class DatosInvalidosError(ErrorVentas):
    """El CSV de ventas no tiene las columnas date, store, item y sales."""


class FugaDeDatosError(ErrorVentas):
    """Una pista usa la venta del mismo día que se quiere pronosticar."""

    def __init__(self, pistas: list[str]) -> None:
        self.pistas = pistas
        super().__init__(f"Fuga de datos: las pistas {pistas} no se conocen al pronosticar.")


class KFueraDeRangoError(ErrorVentas):
    """Se eligió una cantidad de grupos que no está entre las evaluadas."""

    def __init__(self, k: int, valores_k: tuple[int, ...]) -> None:
        self.k = k
        super().__init__(f"k={k} no está entre los valores evaluados {valores_k}.")


class LargosInvalidosError(ErrorVentas):
    """Las ventas reales y las pronosticadas no se pueden comparar fila por fila."""


class SinResultadosError(ErrorVentas):
    """Se pidió un resultado de una tarea que todavía no se ejecutó."""
