"""src/infrastructure/sklearn/mantenimiento_preprocesamiento.py — Análisis de mantenimiento predictivo."""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.domain.mantenimiento.value_objects import NUMERICAS


def preparar_telemetria() -> ColumnTransformer:
    """Escala las medidas y representa Type con indicadores por categoría."""
    return ColumnTransformer(
        [
            ("medidas", StandardScaler(), list(NUMERICAS)),
            ("tipo", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Type"]),
        ]
    )
