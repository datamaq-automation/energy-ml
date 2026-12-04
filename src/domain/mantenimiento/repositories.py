"""src/domain/mantenimiento/repositories.py — Análisis de mantenimiento predictivo."""

from typing import Protocol, TypeVar

from src.domain.mantenimiento.value_objects import Agrupamiento, ResultadoModelo

DatosCo = TypeVar("DatosCo", covariant=True)
DatosContra = TypeVar("DatosContra", contravariant=True)


class RepositorioTelemetria(Protocol[DatosCo]):
    def cargar(self) -> DatosCo:
        """Lee y valida la telemetría."""


class AnalizadorTelemetria(Protocol[DatosContra]):
    def agrupar(self, datos: DatosContra) -> Agrupamiento:
        """Describe grupos sin usar la etiqueta para agrupar."""

    def evaluar(self, datos: DatosContra) -> list[ResultadoModelo]:
        """Compara clasificadores y sus costos."""
