"""src/infrastructure/graficos/marketing_charts.py — Gráficos de evaluación de marketing."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.application.marketing.dtos.marketing_response import RunMarketingStudyResponse


def save_marketing_charts(response: RunMarketingStudyResponse, output_dir: str) -> list[str]:
    """Genera curva de aceptaciones acumuladas y gráfico de codo/silueta."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    curve_path = out / "curva_aceptaciones_acumuladas.png"
    x_pct = [0.0] + [p.fraction * 100.0 for p in response.campaign_points]
    total_yes = max(1, response.campaign_points[-1].model_acceptances)
    y_model = [0.0] + [p.model_acceptances / total_yes * 100.0 for p in response.campaign_points]
    y_random = [0.0] + [p.fraction * 100.0 for p in response.campaign_points]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(
        x_pct,
        y_model,
        marker="o",
        linewidth=2,
        label=f"Modelo ({response.best_model_name})",
    )
    ax.plot(x_pct, y_random, linestyle="--", linewidth=1.5, label="Llamada al azar")
    ax.set_title("Aceptaciones acumuladas vs. % de clientes llamados")
    ax.set_xlabel("Porcentaje de clientes llamados (%)")
    ax.set_ylabel("Aceptaciones capturadas (%)")
    ax.set_xticks([0, 20, 40, 100])
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(curve_path, dpi=150)
    plt.close(fig)
    generated.append(str(curve_path))

    elbow_path = out / "codo_y_silueta_kmeans.png"
    ks = [p.k for p in response.elbow_points]
    inertias = [p.inertia for p in response.elbow_points]
    silhouettes = [p.silhouette for p in response.elbow_points]

    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.8))
    ax1.plot(ks, inertias, marker="o")
    ax1.set_title("Método del Codo (Inercia)")
    ax1.set_xlabel("k")
    ax1.set_ylabel("Inercia")
    ax1.grid(alpha=0.3)
    ax2.plot(ks, silhouettes, marker="s", color="tab:green")
    ax2.set_title("Puntaje de Silueta")
    ax2.set_xlabel("k")
    ax2.set_ylabel("Silueta")
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(elbow_path, dpi=150)
    plt.close(fig2)
    generated.append(str(elbow_path))

    return generated
