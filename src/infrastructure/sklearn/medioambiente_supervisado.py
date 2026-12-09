"""src/infrastructure/sklearn/medioambiente_supervisado.py — Tarea B y CV interno: modelos supervisados."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, TimeSeriesSplit
from sklearn.tree import DecisionTreeClassifier

from src.domain.medioambiente.exceptions import ColumnasFaltantesError
from src.domain.medioambiente.services import calcular_gap_lags, validar_pliegues_cv
from src.domain.medioambiente.value_objects import (
    COLUMNA_ETIQUETA,
    COLUMNAS_FEATURES,
    MAX_LAG_HORAS,
    MIN_POSITIVOS_PLIEGO,
    N_SPLITS_CV,
    PROFUNDIDADES_ARBOL,
    SEMILLA,
    EstrategiaCV,
)
from src.infrastructure.settings.logger import logger
from src.infrastructure.sklearn.medioambiente_preparacion import crear_transformador


def separar_xy(particion: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Features (COLUMNAS_FEATURES) y etiqueta (`episodio`) de una partición."""
    requeridas = [*COLUMNAS_FEATURES, COLUMNA_ETIQUETA]
    ausentes = [c for c in requeridas if c not in particion.columns]
    if ausentes:
        raise ColumnasFaltantesError(f"Faltan columnas en la partición: {ausentes}", ausentes)
    return particion[COLUMNAS_FEATURES].copy(), particion[COLUMNA_ETIQUETA].copy()


def ajustar_transformacion(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Ajusta imputador + escalador SOLO con train y transforma ambas particiones.

    El test nunca entra en el `fit`: su distribución no puede contaminar
    la imputación ni la escala (regla: split antes de transformar).
    """
    x_train, _ = separar_xy(train)
    x_test, _ = separar_xy(test)
    transformador = crear_transformador().fit(x_train)
    return transformador.transform(x_train), transformador.transform(x_test)


def metricas_episodio(y_verdadero: pd.Series, y_predicho: np.ndarray) -> dict[str, float]:
    """Accuracy global + precisión, recall y F1 de la clase 'episodio' (positivo = 1)."""
    return {
        "accuracy": float(accuracy_score(y_verdadero, y_predicho)),
        "precision": float(precision_score(y_verdadero, y_predicho, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_verdadero, y_predicho, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_verdadero, y_predicho, pos_label=1, zero_division=0)),
    }


def linea_base(y_verdadero: pd.Series) -> dict[str, float]:
    """Clasificador tonto que siempre predice 'sin episodio' (0)."""
    siempre_cero = np.zeros(len(y_verdadero), dtype="int8")
    return metricas_episodio(y_verdadero, siempre_cero)


def matriz_confusion(y_verdadero: pd.Series, y_predicho: np.ndarray) -> np.ndarray:
    """Matriz 2x2 [[TN, FP], [FN, TP]] sobre las clases 0 y 1."""
    return confusion_matrix(y_verdadero, y_predicho, labels=[0, 1])


def crear_cv_arbol(
    estrategia_cv: EstrategiaCV = EstrategiaCV.TEMPORAL,
    n_splits: int = N_SPLITS_CV,
    max_lag: int = MAX_LAG_HORAS,
) -> TimeSeriesSplit | StratifiedKFold:
    """Construye el validador cruzado interno: TimeSeriesSplit (por defecto) o StratifiedKFold."""
    if estrategia_cv is EstrategiaCV.TEMPORAL:
        return TimeSeriesSplit(n_splits=n_splits, gap=calcular_gap_lags(max_lag))
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEMILLA)


def _validar_pliegues_cv(
    cv: TimeSeriesSplit | StratifiedKFold,
    x_train: np.ndarray,
    y_train: pd.Series,
    min_positivos: int,
) -> None:
    """Comprueba que cada pliego del CV tenga ambas clases y episodios positivos mínimos."""
    y_arr = y_train.to_numpy()
    conteos = [
        (len(idx_tr), int(y_arr[idx_tr].sum()), len(idx_va), int(y_arr[idx_va].sum()))
        for idx_tr, idx_va in cv.split(x_train, y_arr)
    ]
    validar_pliegues_cv(conteos, min_positivos=min_positivos)


def entrenar_modelos(
    x_train: np.ndarray,
    y_train: pd.Series,
    estrategia_cv: EstrategiaCV = EstrategiaCV.TEMPORAL,
    min_positivos_pliego: int = MIN_POSITIVOS_PLIEGO,
) -> dict[str, BaseEstimator]:
    """Regresión logística balanceada + árbol con CV (max_depth 3..6, F1).

    La profundidad del árbol se elige con GridSearchCV SOLO sobre train
    (semilla 42), optimizando F1 de la clase 'episodio'. Por defecto usa
    TimeSeriesSplit con gap alineado a los rezagos (t-1/t-2); conserva
    StratifiedKFold como opción comparativa explícita.
    """
    cv = crear_cv_arbol(estrategia_cv)
    _validar_pliegues_cv(cv, x_train, y_train, min_positivos_pliego)
    logistic = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEMILLA)
    arbol = GridSearchCV(
        estimator=DecisionTreeClassifier(random_state=SEMILLA),
        param_grid={"max_depth": PROFUNDIDADES_ARBOL},
        scoring="f1",
        cv=cv,
    )
    logistic.fit(x_train, y_train)
    arbol.fit(x_train, y_train)
    logger.info(
        "Modelos entrenados (CV=%s): logística balanceada + árbol (mejor max_depth=%s, F1 CV=%.3f)",
        estrategia_cv.value,
        arbol.best_params_["max_depth"],
        arbol.best_score_,
    )
    return {"regresion_logistica": logistic, "arbol": arbol}


def predecir_particion(
    train: pd.DataFrame,
    test: pd.DataFrame,
    estrategia_cv: EstrategiaCV = EstrategiaCV.TEMPORAL,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Tarea B/C sobre cualquier partición: tabla de métricas + predicciones en test.

    Incluye la línea base (siempre 'sin episodio'), la regresión logística
    balanceada y el árbol con CV. Transformación ajustada solo en train.
    """
    x_train_t, x_test_t = ajustar_transformacion(train, test)
    _, y_train = separar_xy(train)
    _, y_test = separar_xy(test)
    modelos = entrenar_modelos(x_train_t, y_train, estrategia_cv=estrategia_cv)
    predicciones: dict[str, np.ndarray] = {
        "linea_base": np.zeros(len(y_test), dtype="int8"),
        **{nombre: modelo.predict(x_test_t) for nombre, modelo in modelos.items()},
    }
    filas = [
        {"modelo": nombre, **metricas_episodio(y_test, prediccion)}
        for nombre, prediccion in predicciones.items()
    ]
    tabla = pd.DataFrame(filas)
    logger.info(
        "Evaluación sobre test (%d filas): F1 episodio = %s",
        len(y_test),
        {f["modelo"]: round(f["f1"], 3) for f in filas},
    )
    return tabla, predicciones
