"""src/domain/educacion/repositories.py — Puertos: repositorios y evaluador territorial educativo.

El dominio no conoce pandas: los datos crudos son un tipo opaco que solo
el adaptador concreto sabe manejar.
"""

from __future__ import annotations

from typing import Protocol, TypeVar

from src.domain.educacion.entities import Escuela
from src.domain.educacion.value_objects import FiltroTerritorial, PuntajePrioridad

DatosCo = TypeVar("DatosCo", covariant=True)
DatosContra = TypeVar("DatosContra", contravariant=True)


class RepositorioEscuelas(Protocol[DatosCo]):
    """Puerto para la persistencia y recuperación de instituciones educativas."""

    def cargar(self) -> DatosCo:
        """Devuelve los registros crudos de escuelas validados."""
        ...

    def guardar(self, escuelas: list[Escuela]) -> list[str]:
        """Persiste el resultado de la priorización territorial; devuelve rutas o IDs."""
        ...


class EvaluadorTerritorialEducativo(Protocol[DatosContra]):
    """Motor de análisis y priorización territorial para fundaciones educativas."""

    def extraer_escuelas(self, datos: DatosContra, filtro: FiltroTerritorial) -> list[Escuela]:
        """Extrae y mapea instituciones educativas aplicando filtros territoriales."""
        ...

    def evaluar_departamento(self, datos: DatosContra, departamento: str) -> list[PuntajePrioridad]:
        """Calcula puntajes y prioridades para todas las escuelas de un departamento."""
        ...
