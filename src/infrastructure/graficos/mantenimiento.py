"""src/infrastructure/graficos/mantenimiento.py — Gráficos de las Tareas A, B y C de mantenimiento."""

from __future__ import annotations

from pathlib import Path

from src.domain.mantenimiento.value_objects import (
    ClusterMetric,
    SupervisedModelMetrics,
    ThresholdCost,
)
from src.infrastructure.settings.logger import logger


def _ensure_agg() -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)


def save_elbow_silhouette(metrics: list[ClusterMetric], best_k: int, destino: str) -> str:
    """Guarda gráfico combinado de codo y silueta."""
    _ensure_agg()
    from matplotlib import pyplot as plt

    dest = Path(destino)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "codo_silueta.png"

    ks = [m.k for m in metrics]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(ks, [m.inertia for m in metrics], marker="o")
    ax1.axvline(best_k, color="red", linestyle="--", label=f"k={best_k}")
    ax1.set_xlabel("k")
    ax1.set_ylabel("Inercia")
    ax1.set_title("Método del codo")
    ax1.legend()

    ax2.plot(ks, [m.silhouette for m in metrics], marker="s", color="green")
    ax2.axvline(best_k, color="red", linestyle="--", label=f"k={best_k}")
    ax2.set_xlabel("k")
    ax2.set_ylabel("Coeficiente de silueta")
    ax2.set_title("Silueta por k")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.info("Gráfico codo/silueta guardado en %s", path)
    return str(path)


def save_confusion_matrix(modelo: SupervisedModelMetrics, destino: str) -> str:
    """Guarda la matriz de confusión del modelo."""
    _ensure_agg()
    from matplotlib import pyplot as plt

    dest = Path(destino)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "matriz_confusion.png"

    cm = modelo.confusion_matrix
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow([[cm[0][0], cm[0][1]], [cm[1][0], cm[1][1]]], cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: 0", "Pred: 1"])
    ax.set_yticklabels(["Real: 0", "Real: 1"])
    ax.set_title(f"Matriz de confusión — {modelo.model_name}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.info("Matriz de confusión guardada en %s", path)
    return str(path)


def save_cost_by_threshold(costs: list[ThresholdCost], destino: str) -> str:
    """Guarda gráfico de costo total vs umbral por modelo."""
    _ensure_agg()
    from matplotlib import pyplot as plt

    dest = Path(destino)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "costo_por_umbral.png"

    models = sorted({c.model_name for c in costs})
    fig, ax = plt.subplots(figsize=(8, 4))
    for name in models:
        subset = [c for c in costs if c.model_name == name]
        ax.plot(
            [c.threshold for c in subset], [c.total_cost for c in subset], marker="o", label=name
        )

    best = min(costs, key=lambda c: c.total_cost)
    ax.axvline(best.threshold, color="red", linestyle="--", label=f"Óptimo={best.threshold:.2f}")
    ax.set_xlabel("Umbral de probabilidad")
    ax.set_ylabel("Costo total ($)")
    ax.set_title("Costo de errores por umbral (FN=$1000, FP=$100)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.info("Gráfico de costo por umbral guardado en %s", path)
    return str(path)
