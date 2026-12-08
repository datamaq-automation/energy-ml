"""src/infrastructure/sklearn/mantenimiento_supervisado.py — Tareas B y C: clasificación y umbrales."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.domain.mantenimiento.value_objects import (
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    SupervisedModelMetrics,
    ThresholdCost,
)
from src.infrastructure.sklearn.mantenimiento_pipeline import split_and_preprocess


def _metrics_from(name: str, y_true: pd.Series, y_pred: np.ndarray) -> SupervisedModelMetrics:
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return SupervisedModelMetrics(
        model_name=name,
        accuracy=round(float(accuracy_score(y_true, y_pred)), 4),
        precision=round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        recall=round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        f1=round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        confusion_matrix=((int(tn), int(fp)), (int(fn), int(tp))),
    )


def run_task_b_supervised(
    df: pd.DataFrame,
) -> tuple[list[SupervisedModelMetrics], dict[str, object]]:
    """Entrena baseline, LogReg y RF; devuelve métricas y artefactos para Tarea C."""
    x_train, x_test, y_train, y_test, scaler, encoder = split_and_preprocess(df)

    baseline = DummyClassifier(strategy="most_frequent", random_state=42)
    baseline.fit(x_train, y_train)
    results = [_metrics_from("Baseline (siempre 0)", y_test, baseline.predict(x_test))]

    lr = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)
    lr.fit(x_train, y_train)
    results.append(_metrics_from("LogisticRegression", y_test, lr.predict(x_test)))

    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
    rf.fit(x_train, y_train)
    results.append(_metrics_from("RandomForest", y_test, rf.predict(x_test)))

    artifacts = {"lr": lr, "rf": rf, "x_test": x_test, "y_test": y_test}
    return results, artifacts


def run_task_c_threshold(artifacts: dict[str, object]) -> list[ThresholdCost]:
    """Evalúa umbrales de 0.10 a 0.90 para LR y RF; calcula costo total."""
    x_test: pd.DataFrame = artifacts["x_test"]  # type: ignore[assignment]
    y_test: pd.Series = artifacts["y_test"]  # type: ignore[assignment]
    thresholds = np.arange(0.10, 0.91, 0.10)
    costs: list[ThresholdCost] = []

    for name, model in [("LogisticRegression", artifacts["lr"]), ("RandomForest", artifacts["rf"])]:
        probas = model.predict_proba(x_test)[:, 1]  # type: ignore[union-attr]
        for thr in thresholds:
            preds = (probas >= thr).astype(int)
            cm = confusion_matrix(y_test, preds)
            tn, fp, fn, tp = cm.ravel()
            total = int(fn) * COST_FALSE_NEGATIVE + int(fp) * COST_FALSE_POSITIVE
            costs.append(
                ThresholdCost(
                    model_name=name,
                    threshold=round(float(thr), 2),
                    false_positives=int(fp),
                    false_negatives=int(fn),
                    total_cost=total,
                    confusion_matrix=((int(tn), int(fp)), (int(fn), int(tp))),
                )
            )
    return costs
