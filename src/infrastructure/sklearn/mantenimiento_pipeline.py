"""src/infrastructure/sklearn/mantenimiento_pipeline.py — Descarga, carga y preprocesamiento AI4I 2020.

Dataset: AI4I 2020 Predictive Maintenance (UCI ML Repository, dataset 601).
Licencia: CC BY 4.0 — https://archive.ics.uci.edu/dataset/601
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.domain.mantenimiento.services import validate_no_data_leakage
from src.domain.mantenimiento.value_objects import (
    CATEGORICAL_FEATURES,
    TARGET_COLUMN,
    TELEMETRY_FEATURES,
)
from src.infrastructure.settings.logger import logger

DATASET_URL: str = (
    "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
)
CSV_FILENAME: str = "ai4i2020.csv"


def ensure_dataset(datos_dir: Path) -> Path:
    """Descarga y descomprime el dataset si no existe localmente."""
    csv_path = datos_dir / CSV_FILENAME
    if csv_path.exists():
        logger.info("Dataset encontrado en %s", csv_path)
        return csv_path

    datos_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Descargando dataset desde UCI: %s", DATASET_URL)

    import io
    import urllib.request
    import zipfile

    response = urllib.request.urlopen(DATASET_URL)  # noqa: S310
    with zipfile.ZipFile(io.BytesIO(response.read())) as zf:
        for name in zf.namelist():
            if name.endswith(".csv"):
                data = zf.read(name)
                csv_path.write_bytes(data)
                logger.info("Dataset guardado en %s (%d bytes)", csv_path, len(data))
                return csv_path

    msg = "No se encontró un CSV dentro del ZIP descargado."
    raise FileNotFoundError(msg)


def split_and_preprocess(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler, OneHotEncoder]:
    """Split 80/20 estratificado → scaler y encoder ajustados solo en train."""
    feature_cols = list(TELEMETRY_FEATURES) + list(CATEGORICAL_FEATURES)
    validate_no_data_leakage(feature_cols)

    x_raw = df[feature_cols].copy()
    y = df[TARGET_COLUMN].copy()

    x_train_raw, x_test_raw, y_train, y_test = train_test_split(
        x_raw, y, test_size=0.20, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    num_cols = list(TELEMETRY_FEATURES)
    x_train_scaled = x_train_raw.copy()
    x_test_scaled = x_test_raw.copy()
    x_train_scaled[num_cols] = scaler.fit_transform(x_train_raw[num_cols])
    x_test_scaled[num_cols] = scaler.transform(x_test_raw[num_cols])

    encoder = OneHotEncoder(sparse_output=False, drop="first", handle_unknown="infrequent_if_exist")
    cat_cols = list(CATEGORICAL_FEATURES)
    encoded_train = encoder.fit_transform(x_train_scaled[cat_cols])
    encoded_test = encoder.transform(x_test_scaled[cat_cols])

    enc_names = list(encoder.get_feature_names_out(cat_cols))
    x_train_final = pd.concat(
        [
            x_train_scaled[num_cols].reset_index(drop=True),
            pd.DataFrame(encoded_train, columns=enc_names),
        ],
        axis=1,
    )
    x_test_final = pd.concat(
        [
            x_test_scaled[num_cols].reset_index(drop=True),
            pd.DataFrame(encoded_test, columns=enc_names),
        ],
        axis=1,
    )
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    return x_train_final, x_test_final, y_train, y_test, scaler, encoder
