"""src/infrastructure/sklearn/marketing_models.py — Modelos sklearn de marketing."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.domain.marketing.services import (
    select_best_classifier,
    select_best_k,
    validate_feature_columns,
)
from src.domain.marketing.value_objects import (
    ALLOWED_INPUT_COLUMNS,
    MODEL_CATEGORICAL_COLUMNS,
    MODEL_NUMERIC_COLUMNS,
    POSITIVE_LABEL,
    PROFILE_CATEGORICAL_COLUMNS,
    PROFILE_NUMERIC_COLUMNS,
    TARGET_COLUMN,
    ClassificationMetrics,
    ConfusionCounts,
    ElbowSilhouettePoint,
    SegmentProfile,
)


def _describe_segments(
    df: pd.DataFrame,
    labels: Sequence[int],
    chosen_k: int,
) -> list[SegmentProfile]:
    """Describe segmentos en lenguaje de marketing y mide aceptación posterior."""
    enriched = df.copy()
    enriched["cluster"] = list(labels)
    enriched["accepted"] = (enriched[TARGET_COLUMN] == POSITIVE_LABEL).astype(int)
    total = len(enriched)
    profiles: list[SegmentProfile] = []
    for cid in range(chosen_k):
        sub = enriched[enriched["cluster"] == cid]
        mean_age = float(sub["age"].mean())
        mean_balance = float(sub["balance"].mean())
        top_job = str(sub["job"].mode().iloc[0])
        top_edu = str(sub["education"].mode().iloc[0])
        age_tag = "jóvenes" if mean_age < 36 else ("mediana edad" if mean_age < 50 else "mayores")
        bal_tag = (
            "saldo bajo"
            if mean_balance < 800
            else ("saldo medio" if mean_balance < 2500 else "saldo alto")
        )
        desc = (
            f"Clientes {age_tag} ({mean_age:.1f} años), {bal_tag} (€{mean_balance:,.0f}), "
            f"ocupación '{top_job}', educación '{top_edu}'"
        )
        profiles.append(
            SegmentProfile(
                cluster_id=cid,
                size=len(sub),
                share=len(sub) / total if total else 0.0,
                acceptance_rate=float(sub["accepted"].mean()) if len(sub) else 0.0,
                description=desc,
            )
        )
    return profiles


class SklearnMarketingSegmentation:
    """Implementa la Tarea A (K-means sobre perfil sin etiqueta)."""

    def run_segmentation(
        self,
        records: Sequence[dict[str, str]],
        k_values: Sequence[int],
        random_state: int,
    ) -> tuple[list[ElbowSilhouettePoint], int, list[SegmentProfile]]:
        df = pd.DataFrame(records)
        for col in PROFILE_NUMERIC_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), list(PROFILE_NUMERIC_COLUMNS)),
                ("cat", OneHotEncoder(handle_unknown="ignore"), list(PROFILE_CATEGORICAL_COLUMNS)),
            ]
        )
        matrix = preprocessor.fit_transform(
            df[list(PROFILE_NUMERIC_COLUMNS + PROFILE_CATEGORICAL_COLUMNS)]
        )
        sample_size = min(5000, len(df)) if len(df) > 5000 else None
        points: list[ElbowSilhouettePoint] = []
        models_by_k: dict[int, KMeans] = {}
        for k in k_values:
            km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
            labels = km.fit_predict(matrix)
            sil = float(
                silhouette_score(matrix, labels, sample_size=sample_size, random_state=random_state)
            )
            points.append(ElbowSilhouettePoint(k=k, inertia=float(km.inertia_), silhouette=sil))
            models_by_k[k] = km
        chosen_k = select_best_k(points)
        chosen_labels = models_by_k[chosen_k].labels_
        profiles = _describe_segments(df, chosen_labels, chosen_k)
        return points, chosen_k, profiles


def _compute_binary_metrics(
    name: str,
    y_true: Sequence[int],
    y_pred: Sequence[int],
    note: str = "",
) -> ClassificationMetrics:
    """Calcula métricas sobre la clase positiva ('yes' = 1)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return ClassificationMetrics(
        model_name=name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision_yes=float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        recall_yes=float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        f1_yes=float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        confusion=ConfusionCounts(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)),
        note=note,
    )


def _select_tree_depth_cv(
    x_train: object,
    y_train: Sequence[int],
    depths: Sequence[int],
    random_state: int,
) -> int:
    """Elige max_depth mediante validación cruzada únicamente sobre train."""
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    best_depth = depths[0]
    best_score = -1.0
    for depth in depths:
        clf = DecisionTreeClassifier(
            max_depth=depth,
            class_weight="balanced",
            random_state=random_state,
        )
        score = float(cross_val_score(clf, x_train, y_train, cv=cv, scoring="f1").mean())
        if score > best_score:
            best_score = score
            best_depth = depth
    return best_depth


class SklearnMarketingClassification:
    """Implementa la Tarea B (split estratificado antes de transformar + 3 modelos)."""

    def evaluate_models(
        self,
        records: Sequence[dict[str, str]],
        test_size: float,
        random_state: int,
        tree_depths: Sequence[int],
    ) -> tuple[list[ClassificationMetrics], str, list[tuple[int, float]]]:
        df = pd.DataFrame(records)
        x_raw = df[list(ALLOWED_INPUT_COLUMNS)].copy()
        validate_feature_columns(list(x_raw.columns))
        for col in MODEL_NUMERIC_COLUMNS:
            x_raw[col] = pd.to_numeric(x_raw[col], errors="coerce").fillna(0.0)
        y_bin = (df[TARGET_COLUMN] == POSITIVE_LABEL).astype(int)
        x_train, x_test, y_train, y_test = train_test_split(
            x_raw,
            y_bin,
            test_size=test_size,
            stratify=y_bin,
            random_state=random_state,
        )
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), list(MODEL_NUMERIC_COLUMNS)),
                ("cat", OneHotEncoder(handle_unknown="ignore"), list(MODEL_CATEGORICAL_COLUMNS)),
            ]
        )
        x_train_t = preprocessor.fit_transform(x_train)
        x_test_t = preprocessor.transform(x_test)
        y_test_list = [int(v) for v in y_test]
        baseline_pred = [0] * len(y_test_list)
        m_base = _compute_binary_metrics(
            "Baseline (siempre no)", y_test_list, baseline_pred, "Regla simple"
        )
        logreg = LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=random_state
        )
        logreg.fit(x_train_t, y_train)
        m_log = _compute_binary_metrics(
            "LogisticRegression", y_test_list, logreg.predict(x_test_t), "class_weight=balanced"
        )
        probs_log = [float(p) for p in logreg.predict_proba(x_test_t)[:, 1]]
        best_depth = _select_tree_depth_cv(x_train_t, y_train, tree_depths, random_state)
        tree = DecisionTreeClassifier(
            max_depth=best_depth, class_weight="balanced", random_state=random_state
        )
        tree.fit(x_train_t, y_train)
        m_tree = _compute_binary_metrics(
            "DecisionTreeClassifier",
            y_test_list,
            tree.predict(x_test_t),
            f"max_depth={best_depth} (CV train)",
        )
        probs_tree = [float(p) for p in tree.predict_proba(x_test_t)[:, 1]]
        metrics = [m_base, m_log, m_tree]
        best = select_best_classifier(metrics)
        chosen_probs = probs_log if best.model_name == "LogisticRegression" else probs_tree
        scored_test = list(zip(y_test_list, chosen_probs, strict=True))
        return metrics, best.model_name, scored_test
