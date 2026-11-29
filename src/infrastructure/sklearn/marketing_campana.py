"""src/infrastructure/sklearn/marketing_campana.py — Tarea C: aceptaciones y beneficio por % llamado.

Se ordena a los clientes por probabilidad predicha y se compara con llamar al
azar (promedio de órdenes aleatorios con semilla fija) sobre el mismo conjunto.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

from src.domain.marketing.services import beneficio_neto
from src.domain.marketing.value_objects import (
    PORCENTAJES_LLAMADOS,
    REGRESION_LOGISTICA,
    SEMILLA,
    SIMULACIONES_AZAR,
    PuntoCampana,
)
from src.infrastructure.sklearn.marketing_supervisado import (
    pipeline_arbol,
    pipeline_logistica,
    validacion_cruzada,
)

PREFIJO_ARBOL = "arbol_d"


def fabrica_modelo(nombre: str) -> Pipeline:
    """Pipeline sin entrenar para un modelo candidato ('regresion_logistica' o 'arbol_dN')."""
    if nombre == REGRESION_LOGISTICA:
        return pipeline_logistica()
    if nombre.startswith(PREFIJO_ARBOL):
        return pipeline_arbol(int(nombre.removeprefix(PREFIJO_ARBOL)))
    raise ValueError(f"Modelo desconocido para la campaña: {nombre}")


def probabilidades_fuera_de_muestra(
    nombre: str, x_train: pd.DataFrame, y_train: pd.Series
) -> np.ndarray:
    """P(yes) de cada cliente de train predicha por un modelo que no lo vio (5 particiones)."""
    predicciones = cross_val_predict(
        fabrica_modelo(nombre),
        x_train,
        y_train,
        cv=validacion_cruzada(),
        method="predict_proba",
    )
    return np.asarray(predicciones)[:, 1]


def aceptaciones_azar(y: np.ndarray, simulaciones: int) -> np.ndarray:
    """Aceptaciones acumuladas promedio al llamar en orden aleatorio."""
    generador = np.random.default_rng(SEMILLA)
    return np.mean([np.cumsum(generador.permutation(y)) for _ in range(simulaciones)], axis=0)


def curva_campana(
    y_true: np.ndarray,
    probabilidad: np.ndarray,
    costo: float,
    beneficio: float,
    simulaciones: int = SIMULACIONES_AZAR,
) -> list[PuntoCampana]:
    """Para cada % llamado: aceptaciones, captura y beneficio del modelo y del azar."""
    y = np.asarray(y_true, dtype=int)
    if len(y) == 0 or len(y) != len(probabilidad):
        raise ValueError("y_true y probabilidad deben tener la misma longitud y no estar vacíos.")
    total_si = max(int(y.sum()), 1)
    modelo = np.cumsum(y[np.argsort(-np.asarray(probabilidad), kind="mergesort")])
    azar = aceptaciones_azar(y, simulaciones)
    puntos: list[PuntoCampana] = []
    for porcentaje in PORCENTAJES_LLAMADOS:
        llamadas = max(1, min(len(y), int(np.ceil(porcentaje * len(y)))))
        acept_modelo = float(modelo[llamadas - 1])
        acept_azar = float(azar[llamadas - 1])
        puntos.append(
            PuntoCampana(
                porcentaje=porcentaje,
                llamadas=llamadas,
                aceptaciones_modelo=acept_modelo,
                captura_modelo=acept_modelo / total_si,
                beneficio_modelo=beneficio_neto(acept_modelo, llamadas, costo, beneficio),
                aceptaciones_azar=acept_azar,
                beneficio_azar=beneficio_neto(acept_azar, llamadas, costo, beneficio),
            )
        )
    return puntos
