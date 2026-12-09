"""src/domain/medioambiente/services.py — Reglas puras del caso de episodios de CO."""

from __future__ import annotations

from collections.abc import Iterable

from src.domain.medioambiente.exceptions import (
    FugaDeDatosError,
    PliegoSinClasesSuficientesError,
    SinDiagnosticosError,
)
from src.domain.medioambiente.value_objects import (
    COLUMNAS_PROHIBIDAS,
    MAX_LAG_HORAS,
    MIN_POSITIVOS_PLIEGO,
    UMBRAL_CAMBIO,
    DiagnosticoK,
    MetricasModelo,
)


def elegir_mejor_k(diagnosticos: Iterable[DiagnosticoK]) -> int:
    """k con mayor coeficiente de silueta (el codo se interpreta en el gráfico)."""
    lista = list(diagnosticos)
    if not lista:
        raise SinDiagnosticosError("No hay resultados de diagnóstico para elegir k.")
    return max(lista, key=lambda diagnostico: diagnostico.silueta).k


def elegir_mejor_modelo(metricas: Iterable[MetricasModelo]) -> MetricasModelo:
    """Modelo con mayor F1 de la clase 'episodio' (ante empate, el primero listado)."""
    lista = list(metricas)
    if not lista:
        raise ValueError("No hay métricas para elegir un modelo.")
    return max(lista, key=lambda metrica: metrica.f1)


def verificar_sin_fuga(features: Iterable[str]) -> None:
    """Rechaza features que salen de la misma hora a predecir o que generan la etiqueta."""
    filtradas = [columna for columna in features if columna in COLUMNAS_PROHIBIDAS]
    if filtradas:
        raise FugaDeDatosError(filtradas)


def desvio_estandarizado(media_train: float, media_test: float, desvio_train: float) -> float:
    """Desplazamiento de la media de test medido en desvíos estándar de train."""
    if desvio_train > 0:
        return (media_test - media_train) / desvio_train
    return 0.0


def hay_cambio(desvio: float, umbral: float = UMBRAL_CAMBIO) -> bool:
    """Cambio de distribución tipo invierno → verano: |desvío| supera el umbral."""
    return bool(abs(desvio) > umbral)


def calcular_gap_lags(max_lag: int = MAX_LAG_HORAS) -> int:
    """Gap mínimo entre train y validación del CV alineado al mayor rezago temporal."""
    return max(0, max_lag)


def validar_pliegues_cv(
    conteos_pliegues: Iterable[tuple[int, int, int, int]],
    min_positivos: int = MIN_POSITIVOS_PLIEGO,
) -> None:
    """Verifica que cada pliego tenga ambas clases y un mínimo de episodios positivos."""
    for indice, (n_train, pos_train, n_val, pos_val) in enumerate(conteos_pliegues, start=1):
        neg_train = n_train - pos_train
        neg_val = n_val - pos_val
        if pos_train < min_positivos or pos_val < min_positivos or neg_train < 1 or neg_val < 1:
            raise PliegoSinClasesSuficientesError(
                f"Pliego {indice} sin clases suficientes: "
                f"train(pos={pos_train}, neg={neg_train}), val(pos={pos_val}, neg={neg_val})."
            )
