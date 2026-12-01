"""src/domain/educacion/services.py — Reglas puras de cálculo para la priorización territorial educativa."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TypeVar

from src.domain.educacion.exceptions import CriterioPriorizacionInvalidoError, IndicadorEducativoInvalidoError
from src.domain.educacion.value_objects import IndicadorEducativo, NivelPrioridad

T = TypeVar("T")


def calcular_puntaje_vulnerabilidad(indicadores: Iterable[IndicadorEducativo]) -> float:
    """Calcula el puntaje ponderado de vulnerabilidad educativa."""
    lista = list(indicadores)
    if not lista:
        raise CriterioPriorizacionInvalidoError("No se puede calcular puntaje sin indicadores.")
    
    suma_ponderada = 0.0
    suma_pesos = 0.0
    for ind in lista:
        if ind.valor < 0.0 or ind.peso < 0.0:
            raise IndicadorEducativoInvalidoError(ind.nombre, ind.valor)
        suma_ponderada += ind.valor * ind.peso
        suma_pesos += ind.peso

    if suma_pesos <= 0.0:
        raise CriterioPriorizacionInvalidoError("La suma de pesos de los indicadores debe ser mayor a cero.")
    
    return suma_ponderada / suma_pesos


def determinar_nivel_prioridad(puntaje: float) -> NivelPrioridad:
    """Determina el nivel de prioridad territorial según el puntaje de vulnerabilidad."""
    if puntaje < 0.0:
        raise IndicadorEducativoInvalidoError("puntaje_total", puntaje)
    if puntaje >= 75.0:
        return NivelPrioridad.CRITICA
    if puntaje >= 50.0:
        return NivelPrioridad.ALTA
    if puntaje >= 25.0:
        return NivelPrioridad.MEDIA
    return NivelPrioridad.BAJA


def ordenar_escuelas_prioritarias(escuelas: Iterable[T]) -> list[T]:
    """Ordena una colección de escuelas por puntaje de vulnerabilidad de mayor a menor."""
    return sorted(list(escuelas), key=lambda e: getattr(e, "puntaje_total", 0.0), reverse=True)
