"""src/infrastructure/sklearn/marketing_preparacion.py — Etiqueta, features, split y preprocesadores.

El split estratificado se hace antes de cualquier transformación; los
preprocesadores viven dentro de los Pipeline, así que se ajustan solo con train.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.domain.marketing.services import verificar_sin_fuga
from src.domain.marketing.value_objects import (
    COLUMNA_ETIQUETA,
    COLUMNAS_CATEGORICAS,
    COLUMNAS_FEATURES,
    COLUMNAS_NUMERICAS,
    PROPORCION_TEST,
    SEGMENTO_CATEGORICAS,
    SEGMENTO_NUMERICAS,
    SEMILLA,
)

MAPEO_ETIQUETA = {"yes": 1, "no": 0, "1": 1, "0": 0}


def codificar_etiqueta(crudo: pd.DataFrame) -> pd.Series:
    """Convierte `y` a 0/1. Funciona con dtype object, str (pandas 3) o numérico."""
    y_crudo = crudo[COLUMNA_ETIQUETA]
    if pd.api.types.is_numeric_dtype(y_crudo):
        y = y_crudo.astype(int)
    else:
        y = y_crudo.astype(str).str.strip().str.lower().map(MAPEO_ETIQUETA)
    if y.isna().any():
        raise ValueError("No se pudieron mapear todos los valores de 'y' a binario (0/1).")
    return y.astype(int).rename(COLUMNA_ETIQUETA)


def seleccionar_features(crudo: pd.DataFrame) -> pd.DataFrame:
    """Solo las variables permitidas: nunca duration ni y."""
    verificar_sin_fuga(COLUMNAS_FEATURES)
    return crudo.loc[:, COLUMNAS_FEATURES].copy()


def separar_train_test(
    crudo: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split 80/20 estratificado por y (semilla fija), antes de transformar."""
    x_train, x_test, y_train, y_test = train_test_split(
        seleccionar_features(crudo),
        codificar_etiqueta(crudo),
        test_size=PROPORCION_TEST,
        random_state=SEMILLA,
        stratify=codificar_etiqueta(crudo),
    )
    return x_train, x_test, y_train, y_test


def preprocesador_clasificacion(escalar: bool) -> ColumnTransformer:
    """One-hot para categóricas; StandardScaler para numéricas si el modelo lo necesita."""
    numericas: StandardScaler | str = StandardScaler() if escalar else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", numericas, COLUMNAS_NUMERICAS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                COLUMNAS_CATEGORICAS,
            ),
        ],
        remainder="drop",
    )


def preprocesador_segmentos() -> ColumnTransformer:
    """Edad y saldo escalados; empleo y educación en one-hot (Tarea A)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), SEGMENTO_NUMERICAS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                SEGMENTO_CATEGORICAS,
            ),
        ],
        remainder="drop",
    )
