"""src/adapters/marketing/gateways/marketing_ml_gateway.py — Gateway de datos y ML."""

from __future__ import annotations

import csv
import zipfile
from collections.abc import Sequence
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.domain.marketing.exceptions import DatasetNotFoundError
from src.domain.marketing.services import select_best_classifier, select_best_k
from src.domain.marketing.value_objects import (
    MODEL_CATEGORICAL_COLUMNS,
    MODEL_NUMERIC_COLUMNS,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    TARGET_COLUMN,
    ClassificationMetrics,
    ConfusionCounts,
    ElbowSilhouettePoint,
    SegmentProfile,
)

UCI_BANK_MARKETING_ZIP_URL: str = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"


class MarketingMlGateway:
    """Implementa carga CSV/UCI 222, segmentación K-means y clasificación."""

    def ensure_dataset(self, csv_path: str, download_if_missing: bool) -> str:
        """Asegura que el CSV exista localmente o lo descarga desde UCI (222)."""
        target = Path(csv_path)
        if target.exists():
            return str(target)
        if not download_if_missing:
            raise DatasetNotFoundError(csv_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        zip_target = target.parent / "bank-marketing.zip"
        urlretrieve(UCI_BANK_MARKETING_ZIP_URL, zip_target)
        with zipfile.ZipFile(zip_target, "r") as archive:
            archive.extractall(target.parent)
            nested_zip = target.parent / "bank.zip"
            if nested_zip.exists():
                with zipfile.ZipFile(nested_zip, "r") as inner:
                    inner.extractall(target.parent)
        if not target.exists():
            raise DatasetNotFoundError(csv_path)
        return str(target)

    def load_raw_records(self, csv_path: str) -> list[dict[str, str]]:
        """Lee el CSV (separado por punto y coma o coma) como diccionarios."""
        path = Path(csv_path)
        if not path.exists():
            raise DatasetNotFoundError(csv_path)
        with path.open("r", encoding="utf-8", newline="") as handle:
            sample = handle.read(2048)
            handle.seek(0)
            delimiter = ";" if sample.count(";") >= sample.count(",") else ","
            reader = csv.DictReader(handle, delimiter=delimiter)
            return [dict(row) for row in reader]

    def run_segmentation(
        self,
        records: Sequence[dict[str, str]],
        k_values: Sequence[int],
        random_state: int,
    ) -> tuple[list[ElbowSilhouettePoint], int, list[SegmentProfile]]:
        """Ejecuta K-means sobre variables numéricas y categóricas permitidas."""
        if not records:
            return [], 2, []
        raw_matrix, labels_yes = self._build_feature_matrix(records)
        prep = self._build_preprocessor()
        matrix = prep.fit_transform(raw_matrix)
        points: list[ElbowSilhouettePoint] = []
        models_by_k: dict[int, KMeans] = {}
        n_samples = len(records)
        for k in k_values:
            if k >= n_samples:
                continue
            km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
            cluster_ids = km.fit_predict(matrix)
            sil = float(silhouette_score(matrix, cluster_ids)) if len(set(cluster_ids)) > 1 else 0.0
            points.append(
                ElbowSilhouettePoint(
                    k=k,
                    inertia=float(km.inertia_),
                    silhouette=sil,
                )
            )
            models_by_k[k] = km
        chosen_k = select_best_k(points) if points else 2
        best_km = models_by_k.get(chosen_k)
        if best_km is None:
            return points, chosen_k, []
        assigned = best_km.predict(matrix)
        profiles: list[SegmentProfile] = []
        for cid in sorted({int(x) for x in assigned}):
            indices = [idx for idx, val in enumerate(assigned) if int(val) == cid]
            size = len(indices)
            yes_count = sum(labels_yes[idx] for idx in indices)
            profiles.append(
                SegmentProfile(
                    cluster_id=cid,
                    size=size,
                    share=size / n_samples,
                    acceptance_rate=(yes_count / size) if size > 0 else 0.0,
                    description=f"Segmento {cid} ({size} clientes)",
                )
            )
        return points, chosen_k, profiles

    def evaluate_models(
        self,
        records: Sequence[dict[str, str]],
        test_size: float,
        random_state: int,
        tree_depths: Sequence[int],
    ) -> tuple[list[ClassificationMetrics], str, list[tuple[int, float]]]:
        """Entrena baseline, regresión logística y árbol sin fuga de datos."""
        raw_matrix, labels_yes = self._build_feature_matrix(records)
        stratify_arg = labels_yes if len(set(labels_yes)) > 1 else None
        x_train, x_test, y_train, y_test = train_test_split(
            raw_matrix,
            labels_yes,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_arg,
        )
        metrics_list: list[ClassificationMetrics] = []
        baseline = DummyClassifier(strategy="most_frequent")
        baseline.fit(x_train, y_train)
        metrics_list.append(
            self._build_metrics("Baseline (mayoría)", y_test, baseline.predict(x_test))
        )
        logreg = Pipeline(
            [
                ("prep", self._build_preprocessor()),
                ("clf", LogisticRegression(max_iter=500, random_state=random_state)),
            ]
        )
        logreg.fit(x_train, y_train)
        metrics_list.append(
            self._build_metrics("LogisticRegression", y_test, logreg.predict(x_test))
        )
        best_depth = tree_depths[0] if tree_depths else 4
        tree = Pipeline(
            [
                ("prep", self._build_preprocessor()),
                (
                    "clf",
                    DecisionTreeClassifier(
                        max_depth=best_depth,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        tree.fit(x_train, y_train)
        metrics_list.append(
            self._build_metrics(
                f"DecisionTree(depth={best_depth})",
                y_test,
                tree.predict(x_test),
            )
        )
        winner = select_best_classifier(metrics_list)
        probs = logreg.predict_proba(x_test)[:, 1]
        scored_test = [
            (int(true_y), float(prob)) for true_y, prob in zip(y_test, probs, strict=True)
        ]
        return metrics_list, winner.model_name, scored_test

    def _build_preprocessor(self) -> ColumnTransformer:
        """Crea preprocesador numérico y categórico sobre columnas permitidas."""
        num_cols = list(MODEL_NUMERIC_COLUMNS)
        cat_cols = list(MODEL_CATEGORICAL_COLUMNS)
        n_num = len(num_cols)
        num_pipe = Pipeline([("scaler", StandardScaler())])
        cat_pipe = Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore"))])
        return ColumnTransformer(
            transformers=[
                ("num", num_pipe, list(range(n_num))),
                ("cat", cat_pipe, list(range(n_num, n_num + len(cat_cols)))),
            ],
            remainder="drop",
        )

    def _build_feature_matrix(
        self,
        records: Sequence[dict[str, str]],
    ) -> tuple[np.ndarray, list[int]]:
        """Construye matriz limpia sin duration ni y junto al target binario."""
        rows: list[list[object]] = []
        targets: list[int] = []
        for row in records:
            clean_row: list[object] = []
            for col in MODEL_NUMERIC_COLUMNS:
                raw_val = row.get(col, "0")
                try:
                    clean_row.append(float(raw_val))
                except ValueError:
                    clean_row.append(0.0)
            for col in MODEL_CATEGORICAL_COLUMNS:
                clean_row.append(row.get(col, "unknown"))
            rows.append(clean_row)
            label = row.get(TARGET_COLUMN, NEGATIVE_LABEL).strip().lower()
            targets.append(1 if label == POSITIVE_LABEL else 0)
        return np.array(rows, dtype=object), targets

    def _build_metrics(
        self,
        model_name: str,
        y_true: Sequence[int],
        y_pred: Sequence[int],
    ) -> ClassificationMetrics:
        """Calcula métricas sobre la clase positiva (yes = 1)."""
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        return ClassificationMetrics(
            model_name=model_name,
            accuracy=float(accuracy_score(y_true, y_pred)),
            precision_yes=float(precision_score(y_true, y_pred, zero_division=0)),
            recall_yes=float(recall_score(y_true, y_pred, zero_division=0)),
            f1_yes=float(f1_score(y_true, y_pred, zero_division=0)),
            confusion=ConfusionCounts(
                tn=int(tn),
                fp=int(fp),
                fn=int(fn),
                tp=int(tp),
            ),
        )
