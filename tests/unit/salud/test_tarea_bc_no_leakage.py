"""tests/unit/salud/test_tarea_bc_no_leakage.py — Pruebas de Tarea B, Tarea C y cero fuga."""

from __future__ import annotations

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.adapters.salud.gateways.pacientes_csv_gateway import load_and_clean_pima
from src.domain.salud.services import find_optimal_threshold
from src.domain.salud.value_objects import (
    COLUMNAS_CEROS_FALTANTES,
    ESCANER_COSTOS_DEFAULT,
    PREDICTORES_CLINICOS,
    TARGET_COLUMN,
)
from src.infrastructure.sklearn.salud_supervisado import (
    RANDOM_STATE,
    _evaluate_model_with_cv_threshold,
    run_task_b_and_c_supervised,
    split_train_test_stratified,
)

RUTA_PIMA = Path("datos/salud/pima.csv")


def test_split_estratificado_antes_de_imputar_y_sin_outcome_en_x() -> None:
    """Verifica split 80/20 estratificado, ausencia de Outcome en X y NaN intactos."""
    df = load_and_clean_pima(RUTA_PIMA)
    x_train, x_test, y_train, y_test = split_train_test_stratified(df, PREDICTORES_CLINICOS)

    assert len(x_train) == 614
    assert len(x_test) == 154
    assert TARGET_COLUMN not in x_train.columns
    assert TARGET_COLUMN not in x_test.columns
    assert abs(float(y_train.mean()) - float(y_test.mean())) < 0.01

    for col in COLUMNAS_CEROS_FALTANTES:
        assert int((x_train[col] == 0).sum()) == 0
        assert int((x_test[col] == 0).sum()) == 0
    assert int(x_train["Insulin"].isna().sum()) > 0
    assert int(x_test["Insulin"].isna().sum()) > 0


def test_umbral_optimo_asimetrico_baja_cuando_fn_es_mas_costoso() -> None:
    """A mayor costo de falso negativo (C_FN=10 vs C_FN=5 vs 1), el umbral p* baja o no sube."""
    y_true = [1, 1, 1, 0, 0, 0, 0, 0]
    y_proba = [0.22, 0.41, 0.78, 0.12, 0.28, 0.36, 0.55, 0.70]

    p_10, _ = find_optimal_threshold(y_true, y_proba, costo_fn=10.0, costo_fp=1.0)
    p_5, _ = find_optimal_threshold(y_true, y_proba, costo_fn=5.0, costo_fp=1.0)
    p_1, _ = find_optimal_threshold(y_true, y_proba, costo_fn=1.0, costo_fp=1.0)

    assert p_10 <= p_5 <= p_1
    assert p_10 < 0.5


def test_umbral_y_profundidad_no_dependen_de_test_cero_leakage() -> None:
    """Alterar predictores y etiquetas de test no altera p* ni max_depth elegidos en train."""
    df_orig = load_and_clean_pima(RUTA_PIMA)
    x_tr, x_te, y_tr, y_te = split_train_test_stratified(df_orig, PREDICTORES_CLINICOS)
    test_idx = x_te.index

    df_x_test_alterado = df_orig.copy()
    df_x_test_alterado.loc[test_idx, "Glucose"] = 250.0
    df_x_test_alterado.loc[test_idx, "BMI"] = 60.0

    res_orig = run_task_b_and_c_supervised(df_orig, ESCANER_COSTOS_DEFAULT, cv_folds=5)
    res_alt = run_task_b_and_c_supervised(df_x_test_alterado, ESCANER_COSTOS_DEFAULT, cv_folds=5)

    for m_orig, m_alt in zip(res_orig, res_alt, strict=True):
        assert m_orig.selected_depth == m_alt.selected_depth
        assert [e.umbral_optimo for e in m_orig.cost_scenarios] == [
            e.umbral_optimo for e in m_alt.cost_scenarios
        ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    logreg = LogisticRegression(class_weight="balanced", random_state=RANDOM_STATE, max_iter=1000)
    ev_orig = _evaluate_model_with_cv_threshold(
        "LogReg", logreg, True, None, x_tr, x_te, y_tr, y_te, cv, ESCANER_COSTOS_DEFAULT
    )
    ev_y_alt = _evaluate_model_with_cv_threshold(
        "LogReg",
        logreg,
        True,
        None,
        x_tr,
        x_te.assign(Glucose=300.0),
        y_tr,
        1 - y_te,
        cv,
        ESCANER_COSTOS_DEFAULT,
    )
    assert [e.umbral_optimo for e in ev_orig.cost_scenarios] == [
        e.umbral_optimo for e in ev_y_alt.cost_scenarios
    ]


def test_modelos_supervisados_comparan_con_y_sin_glucose() -> None:
    """Comprueba la presencia de los 5 modelos, sus métricas clase 1 y efecto de Glucose."""
    df = load_and_clean_pima(RUTA_PIMA)
    resultados = run_task_b_and_c_supervised(df, ESCANER_COSTOS_DEFAULT, cv_folds=5)
    por_nombre = {m.model_name: m for m in resultados}

    esperados = {
        "Baseline (siempre sin diabetes)",
        "LogisticRegression (con Glucose)",
        "DecisionTreeClassifier (con Glucose)",
        "LogisticRegression (sin Glucose)",
        "DecisionTreeClassifier (sin Glucose)",
    }
    assert set(por_nombre) == esperados
    assert por_nombre["Baseline (siempre sin diabetes)"].recall == 0.0
    assert (
        por_nombre["LogisticRegression (con Glucose)"].pr_auc
        > por_nombre["LogisticRegression (sin Glucose)"].pr_auc
    )
    for m in resultados:
        assert 0.0 <= m.pr_auc <= 1.0
        assert 0.0 <= m.precision <= 1.0
        assert 0.0 <= m.recall <= 1.0
        assert 0.0 <= m.f1 <= 1.0
        assert len(m.cost_scenarios) == 2
