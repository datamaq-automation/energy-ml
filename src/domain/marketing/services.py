"""src/domain/marketing/services.py — Reglas puras del caso de campaña bancaria."""

from __future__ import annotations

import math
from collections.abc import Iterable

from src.domain.marketing.exceptions import (
    FugaDeDatosError,
    SinCandidatosError,
    SinDiagnosticosError,
)
from src.domain.marketing.value_objects import (
    COLUMNAS_PROHIBIDAS,
    MODELOS_NO_CANDIDATOS,
    Z_95,
    ComparacionTasa,
    DiagnosticoK,
    MetricasModelo,
    PuntoCampana,
)


def verificar_sin_fuga(features: Iterable[str]) -> None:
    """Rechaza features que solo se conocen después de la llamada o que son la etiqueta."""
    filtradas = [columna for columna in features if columna in COLUMNAS_PROHIBIDAS]
    if filtradas:
        raise FugaDeDatosError(filtradas)


def intervalo_wilson(exitos: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """IC de Wilson para una proporción: se porta mejor que el normal con tasas bajas."""
    if total <= 0:
        return 0.0, 0.0
    p = exitos / total
    denominador = 1.0 + z**2 / total
    centro = (p + z**2 / (2 * total)) / denominador
    mitad = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominador
    return max(0.0, centro - mitad), min(1.0, centro + mitad)


def comparar_con_tasa(
    ic_inferior: float, ic_superior: float, tasa_general: float
) -> ComparacionTasa:
    """Solo hay diferencia clara si el IC del segmento no incluye la tasa general."""
    if ic_inferior > tasa_general:
        return ComparacionTasa.MAYOR
    if ic_superior < tasa_general:
        return ComparacionTasa.MENOR
    return ComparacionTasa.SIN_DIFERENCIA


def elegir_mejor_k(diagnosticos: Iterable[DiagnosticoK]) -> int:
    """k con mayor coeficiente de silueta (el codo se interpreta en el gráfico)."""
    lista = list(diagnosticos)
    if not lista:
        raise SinDiagnosticosError("No hay resultados de diagnóstico para elegir k.")
    return max(lista, key=lambda diagnostico: diagnostico.silueta).k


def elegir_mejor_modelo(metricas: Iterable[MetricasModelo]) -> MetricasModelo:
    """Modelo con mayor PR-AUC: con clases desbalanceadas importa cómo ordena a los clientes."""
    candidatos = [m for m in metricas if m.modelo not in MODELOS_NO_CANDIDATOS]
    if not candidatos:
        raise SinCandidatosError("No hay modelos candidatos para elegir.")
    return max(candidatos, key=lambda metrica: metrica.pr_auc)


def beneficio_neto(aceptaciones: float, llamadas: int, costo: float, beneficio: float) -> float:
    """Beneficio de una campaña: B × aceptaciones − C × llamadas."""
    return beneficio * aceptaciones - costo * llamadas


def elegir_porcentaje(puntos: Iterable[PuntoCampana]) -> PuntoCampana:
    """Punto de la curva con mayor beneficio del modelo (ante empate, el que llama a menos)."""
    lista = sorted(puntos, key=lambda punto: punto.porcentaje)
    if not lista:
        raise SinCandidatosError("No hay puntos de campaña para elegir un porcentaje.")
    return max(lista, key=lambda punto: punto.beneficio_modelo)


def punto_en(puntos: Iterable[PuntoCampana], porcentaje: float) -> PuntoCampana:
    """Punto de la curva para un porcentaje dado (el más cercano si no está exacto)."""
    lista = list(puntos)
    if not lista:
        raise SinCandidatosError("La curva de campaña está vacía.")
    return min(lista, key=lambda punto: abs(punto.porcentaje - porcentaje))
