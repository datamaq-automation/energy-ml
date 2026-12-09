"""src/infrastructure/graficos/salud.py — Gráficos de Tarea A y matriz de confusión (Tarea B/C)."""

from __future__ import annotations

from pathlib import Path

from src.domain.salud.value_objects import ClusterMetric, SupervisedModelMetrics
from src.infrastructure.settings.logger import logger


def save_elbow_and_silhouette_plot(
    metricas: list[ClusterMetric], best_k: int, output_path: Path
) -> Path:
    """Guarda en output_path los gráficos lado a lado de codo (inercia) y silueta."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ks = [m.k for m in metricas]
    inertias = [m.inertia for m in metricas]
    silhouettes = [m.silhouette for m in metricas]

    fig, (ax_elbow, ax_sil) = plt.subplots(1, 2, figsize=(11, 4.4))

    ax_elbow.plot(ks, inertias, marker="o", linewidth=2, color="#1f77b4")
    ax_elbow.axvline(best_k, color="#d62728", linestyle="--", label=f"k elegido = {best_k}")
    ax_elbow.set_title("Método del codo (Inercia K-means)")
    ax_elbow.set_xlabel("k (número de clusters)")
    ax_elbow.set_ylabel("Inercia")
    ax_elbow.set_xticks(ks)
    ax_elbow.grid(alpha=0.3)
    ax_elbow.legend()

    ax_sil.plot(ks, silhouettes, marker="s", linewidth=2, color="#2ca02c")
    ax_sil.axvline(best_k, color="#d62728", linestyle="--", label=f"k elegido = {best_k}")
    ax_sil.set_title("Coeficiente de silueta")
    ax_sil.set_xlabel("k (número de clusters)")
    ax_sil.set_ylabel("Silueta media")
    ax_sil.set_xticks(ks)
    ax_sil.grid(alpha=0.3)
    ax_sil.legend()

    fig.suptitle("Tarea A — Diagnóstico K-means (Pima Indians Diabetes, sin Outcome)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)

    logger.info("Gráfico codo/silueta guardado en %s", output_path)
    return output_path


def _draw_matrix(
    ax: object,
    cm: tuple[tuple[int, int], tuple[int, int]],
    title: str,
) -> None:
    """Dibuja una matriz de confusión 2x2 con conteos por celda."""
    import numpy as np

    matrix = np.array(cm)
    ax.imshow(matrix, cmap="Blues")  # type: ignore[attr-defined]
    ax.set_title(title)  # type: ignore[attr-defined]
    ax.set_xticks([0, 1], labels=["Pred: No (0)", "Pred: Diabetes (1)"])  # type: ignore[attr-defined]
    ax.set_yticks([0, 1], labels=["Real: No (0)", "Real: Diabetes (1)"])  # type: ignore[attr-defined]
    umbral_color = matrix.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if matrix[i, j] > umbral_color else "black"
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color, fontsize=13)  # type: ignore[attr-defined]


def save_confusion_matrix_plot(modelo: SupervisedModelMetrics, output_path: Path) -> Path:
    """Guarda la matriz de confusión del mejor modelo con p=0.50 y con umbral óptimo p*."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    principal = modelo.cost_scenarios[0] if modelo.cost_scenarios else None

    if principal is None:
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        _draw_matrix(ax, modelo.confusion_matrix, f"{modelo.model_name} (p=0.50)")
    else:
        fig, (ax_def, ax_opt) = plt.subplots(1, 2, figsize=(11.5, 4.6))
        _draw_matrix(
            ax_def,
            modelo.confusion_matrix,
            f"Umbral estándar p = 0.50\nRecall={modelo.recall:.2f} | Costo={principal.costo_umbral_05_test:.0f}",
        )
        _draw_matrix(
            ax_opt,
            principal.confusion_matrix,
            f"Umbral óptimo p* = {principal.umbral_optimo:.3f} "
            f"(C_FN={principal.costo_fn:.0f}, C_FP={principal.costo_fp:.0f})\n"
            f"Recall={principal.recall:.2f} | Costo={principal.costo_total_test:.0f}",
        )
        fig.suptitle(f"Mejor modelo (test): {modelo.model_name} — PR-AUC={modelo.pr_auc:.4f}")

    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)

    logger.info("Matriz de confusión guardada en %s", output_path)
    return output_path
