"""src/adapters/marketing/presenters/marketing_presenter.py — Presentación de resultados."""

from __future__ import annotations

from src.application.marketing.dtos.marketing_response import RunMarketingStudyResponse


def format_study_summary(response: RunMarketingStudyResponse) -> dict[str, object]:
    """Serializa el DTO de respuesta a un diccionario listo para API o CLI."""
    return response.model_dump()


def format_markdown_report(response: RunMarketingStudyResponse) -> str:
    """Genera un informe legible con segmentación, modelos y simulación de campaña."""
    lines: list[str] = [
        f"# Estudio Bank Marketing ({response.study_id})",
        "",
        f"- Filas totales: {response.total_rows}",
        f"- Aceptaciones positivas (yes): {response.positive_rows}",
        f"- Tasa global de aceptación: {response.overall_acceptance_rate:.2%}",
        f"- Mejor k (K-means): {response.chosen_k}",
        f"- Mejor clasificador: {response.best_model_name}",
        "",
        "## Segmentos",
    ]
    for seg in response.segments:
        lines.append(
            f"- Cluster {seg.cluster_id}: {seg.size} clientes ({seg.share:.1%}), "
            f"aceptación {seg.acceptance_rate:.2%} — {seg.description}"
        )
    lines.append("")
    lines.append("## Simulación de campaña (Top vs Azar)")
    for pt in response.campaign_points:
        lines.append(
            f"- Corte {pt.fraction:.0%} ({pt.contacted_clients} clientes): "
            f"modelo={pt.model_acceptances} vs azar={pt.random_acceptances:.2f} "
            f"(captura={pt.capture_rate:.1%}, perdidos={pt.lost_acceptances_rate:.1%})"
        )
    return "\n".join(lines)
