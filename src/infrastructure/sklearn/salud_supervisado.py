"""src/infrastructure/sklearn/salud_supervisado.py — Tareas B y C sin data leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.domain.salud.services import (
    compute_asymmetric_cost,
    find_optimal_threshold,
    validate_no_clinical_zeros,
    validate_no_data_leakage,
)
from src.domain.salud.value_objects import (
    COLUMNAS_CEROS_FALTANTES,
    PREDICTORES_CLINICOS,
    TARGET_COLUMN,
    EscenarioCosto,
    SupervisedModelMetrics,
)

RANDOM_STATE: int = 42


def split_train_test_stratified(
    df: pd.DataFrame, feature_cols: tuple[str, ...]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Separa 80/20 estratificado por Outcome ANTES de imputar o escalar."""
    validate_no_data_leakage(list(feature_cols))
    zero_counts = {
        col: int((df[col] == 0).sum()) for col in COLUMNAS_CEROS_FALTANTES if col in feature_cols
    }
    validate_no_clinical_zeros(zero_counts)
    x_df = df[list(feature_cols)].copy()
    y_series = df[TARGET_COLUMN].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x_df, y_series, test_size=0.20, stratify=y_series, random_state=RANDOM_STATE
    )
    return x_train, x_test, y_train, y_test


def _build_pipeline(estimator: BaseEstimator) -> Pipeline:
    """Construye Pipeline con imputación por mediana y escalado ajustables solo en train."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", estimator),
        ]
    )


def _select_best_tree_depth(x_train: pd.DataFrame, y_train: pd.Series, cv: StratifiedKFold) -> int:
    """Elige max_depth en {3, 4, 5} mediante CV estratificada dentro de train."""
    best_depth = 3
    best_score = -1.0
    for depth in (3, 4, 5):
        pipe = _build_pipeline(DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE))
        score = float(
            cross_val_score(pipe, x_train, y_train, cv=cv, scoring="average_precision").mean()
        )
        if score > best_score:
            best_score = score
            best_depth = depth
    return best_depth


def _binary_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[float, float, float, float, tuple[tuple[int, int], tuple[int, int]]]:
    """Calcula accuracy, precision, recall, f1 (clase 1) y matriz de confusión."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_tuple = ((int(cm[0, 0]), int(cm[0, 1])), (int(cm[1, 0]), int(cm[1, 1])))
    return (
        round(float(accuracy_score(y_true, y_pred)), 4),
        round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        cm_tuple,
    )


def _evaluate_baseline(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cost_scenarios: tuple[tuple[str, float, float], ...],
) -> SupervisedModelMetrics:
    """Evalúa la línea base que siempre predice clase mayoritaria (0 = sin diabetes)."""
    dummy = DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)
    dummy.fit(x_train, y_train)
    y_test_arr = y_test.to_numpy()
    y_pred = dummy.predict(x_test)
    y_proba = dummy.predict_proba(x_test)[:, 1]
    pr_auc = round(float(average_precision_score(y_test_arr, y_proba)), 4)
    acc, prec, rec, f1, cm = _binary_metrics(y_test_arr, y_pred)
    fn_base, fp_base = cm[1][0], cm[0][1]

    escenarios = tuple(
        EscenarioCosto(
            nombre=nombre,
            costo_fn=c_fn,
            costo_fp=c_fp,
            umbral_optimo=0.5,
            accuracy=acc,
            precision=prec,
            recall=rec,
            f1=f1,
            confusion_matrix=cm,
            costo_total_test=round(compute_asymmetric_cost(fn_base, fp_base, c_fn, c_fp), 2),
            costo_por_paciente_test=round(
                compute_asymmetric_cost(fn_base, fp_base, c_fn, c_fp) / len(y_test_arr), 4
            ),
            costo_umbral_05_test=round(compute_asymmetric_cost(fn_base, fp_base, c_fn, c_fp), 2),
        )
        for nombre, c_fn, c_fp in cost_scenarios
    )
    return SupervisedModelMetrics(
        model_name="Baseline (siempre sin diabetes)",
        includes_glucose=True,
        selected_depth=None,
        accuracy=acc,
        pr_auc=pr_auc,
        precision=prec,
        recall=rec,
        f1=f1,
        confusion_matrix=cm,
        cost_scenarios=escenarios,
    )


def _evaluate_cost_scenario(
    nombre: str,
    c_fn: float,
    c_fp: float,
    y_train_list: list[int],
    oof_list: list[float],
    y_test_arr: np.ndarray,
    test_probs: np.ndarray,
    costo_05: float,
) -> EscenarioCosto:
    """Fija p* con OOF de train y evalúa una única vez sobre test."""
    p_star, _ = find_optimal_threshold(y_train_list, oof_list, costo_fn=c_fn, costo_fp=c_fp)
    y_pred_p = (test_probs >= p_star).astype(int)
    acc_p, prec_p, rec_p, f1_p, cm_p = _binary_metrics(y_test_arr, y_pred_p)
    cost_p = compute_asymmetric_cost(cm_p[1][0], cm_p[0][1], c_fn, c_fp)
    return EscenarioCosto(
        nombre=nombre,
        costo_fn=c_fn,
        costo_fp=c_fp,
        umbral_optimo=p_star,
        accuracy=acc_p,
        precision=prec_p,
        recall=rec_p,
        f1=f1_p,
        confusion_matrix=cm_p,
        costo_total_test=round(cost_p, 2),
        costo_por_paciente_test=round(cost_p / len(y_test_arr), 4),
        costo_umbral_05_test=round(costo_05, 2),
    )


def _evaluate_model_with_cv_threshold(
    model_name: str,
    estimator: BaseEstimator,
    includes_glucose: bool,
    selected_depth: int | None,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv: StratifiedKFold,
    cost_scenarios: tuple[tuple[str, float, float], ...],
) -> SupervisedModelMetrics:
    """Calibra p* con OOF en train y evalúa el modelo fijo una única vez sobre test."""
    pipe_cv = _build_pipeline(clone(estimator))
    oof_probs = cross_val_predict(pipe_cv, x_train, y_train, cv=cv, method="predict_proba")[:, 1]
    y_train_list = [int(v) for v in y_train.to_numpy()]
    oof_list = [float(v) for v in oof_probs]

    pipe_final = _build_pipeline(clone(estimator))
    pipe_final.fit(x_train, y_train)
    y_test_arr = y_test.to_numpy()
    test_probs = pipe_final.predict_proba(x_test)[:, 1]
    pr_auc = round(float(average_precision_score(y_test_arr, test_probs)), 4)

    y_pred_05 = (test_probs >= 0.5).astype(int)
    acc_05, prec_05, rec_05, f1_05, cm_05 = _binary_metrics(y_test_arr, y_pred_05)

    escenarios = tuple(
        _evaluate_cost_scenario(
            nombre,
            c_fn,
            c_fp,
            y_train_list,
            oof_list,
            y_test_arr,
            test_probs,
            compute_asymmetric_cost(cm_05[1][0], cm_05[0][1], c_fn, c_fp),
        )
        for nombre, c_fn, c_fp in cost_scenarios
    )

    return SupervisedModelMetrics(
        model_name=model_name,
        includes_glucose=includes_glucose,
        selected_depth=selected_depth,
        accuracy=acc_05,
        pr_auc=pr_auc,
        precision=prec_05,
        recall=rec_05,
        f1=f1_05,
        confusion_matrix=cm_05,
        cost_scenarios=escenarios,
    )


def run_task_b_and_c_supervised(
    df: pd.DataFrame,
    cost_scenarios: tuple[tuple[str, float, float], ...],
    cv_folds: int = 5,
) -> list[SupervisedModelMetrics]:
    """Ejecuta Tareas B y C comparando modelos con Glucose y sin Glucose."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    x_tr_full, x_te_full, y_tr, y_te = split_train_test_stratified(df, PREDICTORES_CLINICOS)

    resultados: list[SupervisedModelMetrics] = [
        _evaluate_baseline(x_tr_full, x_te_full, y_tr, y_te, cost_scenarios)
    ]

    sin_glucosa = tuple(col for col in PREDICTORES_CLINICOS if col != "Glucose")
    variantes = (
        ("con Glucose", True, x_tr_full, x_te_full),
        (
            "sin Glucose",
            False,
            x_tr_full[list(sin_glucosa)].copy(),
            x_te_full[list(sin_glucosa)].copy(),
        ),
    )

    for sufijo, has_gluc, x_tr, x_te in variantes:
        logreg = LogisticRegression(
            class_weight="balanced", random_state=RANDOM_STATE, max_iter=1000
        )
        resultados.append(
            _evaluate_model_with_cv_threshold(
                f"LogisticRegression ({sufijo})",
                logreg,
                has_gluc,
                None,
                x_tr,
                x_te,
                y_tr,
                y_te,
                cv,
                cost_scenarios,
            )
        )
        best_depth = _select_best_tree_depth(x_tr, y_tr, cv)
        tree = DecisionTreeClassifier(max_depth=best_depth, random_state=RANDOM_STATE)
        resultados.append(
            _evaluate_model_with_cv_threshold(
                f"DecisionTreeClassifier ({sufijo})",
                tree,
                has_gluc,
                best_depth,
                x_tr,
                x_te,
                y_tr,
                y_te,
                cv,
                cost_scenarios,
            )
        )

    return resultados
