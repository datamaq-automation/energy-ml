"""src/infrastructure/sklearn/mantenimiento_clasificacion.py — Análisis de mantenimiento predictivo."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline

from src.domain.mantenimiento.services import costo_errores, umbral_minimo
from src.domain.mantenimiento.value_objects import (
    ENTRADAS,
    ETIQUETA,
    SEMILLA,
    Evaluacion,
    ResultadoModelo,
)
from src.infrastructure.sklearn.mantenimiento_preprocesamiento import preparar_telemetria


def evaluar(datos: pd.DataFrame) -> list[ResultadoModelo]:
    x = datos.loc[:, list(ENTRADAS)]
    y = datos[ETIQUETA]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, stratify=y, random_state=SEMILLA
    )
    base = _medir(y_test, np.zeros(len(y_test), dtype=int))
    resultados = [ResultadoModelo("Siempre sin falla", base, None, None, base)]
    modelos = {
        "Regresión logística": LogisticRegression(class_weight="balanced", random_state=SEMILLA),
        "Bosque aleatorio": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=SEMILLA
        ),
    }
    for nombre, clasificador in modelos.items():
        pipeline = make_pipeline(preparar_telemetria(), clasificador)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
        validacion = cross_val_predict(pipeline, x_train, y_train, cv=cv, method="predict_proba")[
            :, 1
        ]
        umbral, costo_validacion = umbral_minimo(y_train.tolist(), validacion.tolist())
        pipeline.fit(x_train, y_train)
        probabilidades = pipeline.predict_proba(x_test)[:, 1]
        referencia = _medir(y_test, pipeline.predict(x_test))
        ajustado = _medir(y_test, probabilidades >= umbral)
        resultados.append(ResultadoModelo(nombre, referencia, umbral, costo_validacion, ajustado))
    return resultados


def _medir(y: pd.Series, prediccion: NDArray) -> Evaluacion:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, prediccion, average="binary", pos_label=1, zero_division=0
    )
    tn, fp, fn, tp = map(int, confusion_matrix(y, prediccion, labels=[0, 1]).ravel())
    return Evaluacion(
        float(precision), float(recall), float(f1), ((tn, fp), (fn, tp)), costo_errores(fn, fp)
    )
