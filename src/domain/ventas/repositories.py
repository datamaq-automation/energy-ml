"""src/domain/ventas/repositories.py — Puertos: de dónde salen las ventas, quién agrupa y quién pronostica.

El dominio no conoce pandas: la tabla de ventas es un tipo opaco que solo
el adaptador concreto sabe manejar.
"""

from __future__ import annotations

from typing import Protocol, TypeVar

from src.domain.ventas.value_objects import Agrupamiento, Pronosticos

DatosCo = TypeVar("DatosCo", covariant=True)
DatosContra = TypeVar("DatosContra", contravariant=True)


class FuenteVentas(Protocol[DatosCo]):
    """Entrega la tabla de ventas diarias (columnas date, store, item, sales)."""

    def cargar(self) -> DatosCo:
        """Devuelve las ventas con la fecha convertida y ordenadas por serie y día."""
        ...


class AgrupadorSeries(Protocol[DatosContra]):
    """Agrupa las series (tienda, producto) según su perfil de ventas (Tarea A)."""

    def agrupar(
        self, ventas: DatosContra, valores_k: tuple[int, ...], k_elegido: int
    ) -> Agrupamiento:
        """Evalúa codo y silueta para cada k y asigna grupos con el k elegido."""
        ...


class PronosticadorVentas(Protocol[DatosContra]):
    """Aprende con el pasado y pronostica el examen con cada método (Tarea B)."""

    def pronosticar(
        self, ventas: DatosContra, pistas: tuple[str, ...], fecha_corte: str
    ) -> Pronosticos:
        """Aprende con las fechas anteriores al corte y pronostica las posteriores."""
        ...
