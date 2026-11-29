"""src/infrastructure/sklearn/marketing_supervisado.py — Tarea B: modelos y métricas sobre "yes".

`class_weight="balanced"` infla las probabilidades de "yes": no cambia el orden
de los clientes, pero sí el beneficio esperado. Por eso se agrega una versión
calibrada (sigmoid, CV sobre train) para comparar.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.domain.marketing.value_objects import (
    LINEA_BASE,
    PROFUNDIDADES_ARBOL,
    REGRESION_CALIBRADA,
    REGRESION_LOGISTICA,
    SEMILLA,
    MatrizConfusion,
    MetricasModelo,
)
from src.infrastructure.sklearn.marketing_preparacion import preprocesador_clasificacion

UMBRAL = 0.5


def validacion_cruzada() -> StratifiedKFold:
    """5 particiones estratificadas con semilla fija."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)


def pipeline_logistica() -> Pipeline:
    """Regresión logística balanceada con numéricas escaladas."""
    clasificador = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEMILLA)
    return Pipeline([("prep", preprocesador_clasificacion(escalar=True)), ("clf", clasificador)])


def pipeline_arbol(profundidad: int) -> Pipeline:
    """Árbol de decisión balanceado (no necesita escalar)."""
    clasificador = DecisionTreeClassifier(
        max_depth=profundidad, class_weight="balanced", random_state=SEMILLA
    )
    return Pipeline([("prep", preprocesador_clasificacion(escalar=False)), ("clf", clasificador)])


def nombre_arbol(profundidad: int) -> str:
    """Nombre del árbol con su profundidad, p. ej. 'arbol_d6'."""
    return f"arbol_d{profundidad}"


def ajustar_arbol(x_train: pd.DataFrame, y_train: pd.Series) -> tuple[Pipeline, int]:
    """Elige max_depth entre 3 y 6 por PR-AUC con validación cruzada sobre train."""
    busqueda = GridSearchCV(
        pipeline_arbol(PROFUNDIDADES_ARBOL[0]),
        param_grid={"clf__max_depth": PROFUNDIDADES_ARBOL},
        scoring="average_precision",
        cv=validacion_cruzada(),
    )
    busqueda.fit(x_train, y_train)
    return busqueda.best_estimator_, int(busqueda.best_params_["clf__max_depth"])


def entrenar_modelos(x_train: pd.DataFrame, y_train: pd.Series) -> dict[str, Any]:
    """Regresión logística, árbol (profundidad por CV) y regresión calibrada."""
    arbol, profundidad = ajustar_arbol(x_train, y_train)
    calibrada = CalibratedClassifierCV(
        pipeline_logistica(), method="sigmoid", cv=validacion_cruzada()
    )
    return {
        REGRESION_LOGISTICA: pipeline_logistica().fit(x_train, y_train),
        nombre_arbol(profundidad): arbol,
        REGRESION_CALIBRADA: calibrada.fit(x_train, y_train),
    }


def metricas_clase_si(nombre: str, y_true: np.ndarray, probabilidad: np.ndarray) -> MetricasModelo:
    """Precisión, recall, F1 (umbral 0,5), PR-AUC y Brier sobre la clase 'yes'."""
    prediccion = (probabilidad >= UMBRAL).astype(int)
    matriz = confusion_matrix(y_true, prediccion, labels=[0, 1])
    return MetricasModelo(
        modelo=nombre,
        accuracy=float(accuracy_score(y_true, prediccion)),
        precision=float(precision_score(y_true, prediccion, zero_division=0.0)),
        recall=float(recall_score(y_true, prediccion, zero_division=0.0)),
        f1=float(f1_score(y_true, prediccion, zero_division=0.0)),
        pr_auc=float(average_precision_score(y_true, probabilidad)),
        brier=float(brier_score_loss(y_true, probabilidad)),
        matriz=MatrizConfusion(
            int(matriz[0, 0]), int(matriz[0, 1]), int(matriz[1, 0]), int(matriz[1, 1])
        ),
    )


def probabilidades_test(
    modelos: dict[str, Any], x_test: pd.DataFrame, tasa_train: float
) -> dict[str, np.ndarray]:
    """P(yes) de cada modelo; la línea base ("siempre no") usa la tasa de train para todos."""
    probabilidades = {LINEA_BASE: np.full(len(x_test), tasa_train)}
    for nombre, modelo in modelos.items():
        probabilidades[nombre] = np.asarray(modelo.predict_proba(x_test))[:, 1]
    return probabilidades


def tabla_calibracion(y_true: np.ndarray, probabilidad: np.ndarray) -> pd.DataFrame:
    """Probabilidad media predicha frente a tasa observada, en 10 bins por cuantiles."""
    observada, predicha = calibration_curve(y_true, probabilidad, n_bins=10, strategy="quantile")
    return pd.DataFrame({"predicha": predicha, "observada": observada})
