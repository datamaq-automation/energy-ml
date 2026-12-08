"""src/adapters/marketing/presenters/marketing_presenter.py — Formateo de tablas e informe."""

from __future__ import annotations

from src.application.marketing.dtos.marketing_response import (
    ModelMetricsDto,
    RunMarketingStudyResponse,
)


def _format_confusion_block(best: ModelMetricsDto) -> list[str]:
    """Genera la tabla Markdown de la matriz de confusión del mejor modelo."""
    cm = best.confusion
    return [
        f"### Matriz de confusión del mejor modelo ({best.model_name})",
        "",
        "| Real \\ Predicho | No (`0`) | Sí (`1`) |",
        "|---|---:|---:|",
        f"| **No (`0`)** | {cm.tn} (VN) | {cm.fp} (FP) |",
        f"| **Sí (`1`)** | {cm.fn} (FN) | {cm.tp} (VP) |",
        "",
    ]


def _format_segmentation_block(resp: RunMarketingStudyResponse) -> list[str]:
    """Genera las tablas de segmentación K-means (Tarea A)."""
    lines: list[str] = [
        "## Tarea A — Segmentación de clientes (K-means, sin etiqueta)",
        "",
        f"**k seleccionado (codo y silueta):** `k = {resp.chosen_k}`",
        "",
        "| k | Inercia | Silueta |",
        "|---:|---:|---:|",
    ]
    lines.extend(f"| {p.k} | {p.inertia:,.1f} | {p.silhouette:.4f} |" for p in resp.elbow_points)
    lines.extend(
        [
            "",
            "| Segmento | Clientes | % del total | Tasa de aceptación (`yes`) | Perfil |",
            "|---:|---:|---:|---:|---|",
        ]
    )
    lines.extend(
        f"| {s.cluster_id} | {s.size} | {s.share:.1%} | {s.acceptance_rate:.2%} | {s.description} |"
        for s in resp.segments
    )
    return lines


def _format_classification_block(resp: RunMarketingStudyResponse) -> list[str]:
    """Genera la tabla de clasificación supervisada y matriz de confusión (Tarea B)."""
    lines: list[str] = [
        "## Tarea B — Clasificación supervisada (sin `duration` ni `y`)",
        "",
        "| Modelo | Accuracy | Precisión (`yes`) | Recall (`yes`) | F1 (`yes`) | Detalle |",
        "|---|---:|---:|---:|---:|---|",
    ]
    lines.extend(
        f"| {m.model_name} | {m.accuracy:.4f} | {m.precision_yes:.4f} | {m.recall_yes:.4f} | {m.f1_yes:.4f} | {m.note} |"
        for m in resp.model_metrics
    )
    lines.append("")
    best = next(
        (m for m in resp.model_metrics if m.model_name == resp.best_model_name),
        resp.model_metrics[-1],
    )
    lines.extend(_format_confusion_block(best))
    return lines


def _format_campaign_block(resp: RunMarketingStudyResponse) -> list[str]:
    """Genera la tabla de simulación de campaña en test (Tarea C)."""
    lines: list[str] = [
        "## Tarea C — Simulación de campaña en test",
        "",
        "| Top llamados | Clientes llamados | Aceptaciones modelo | Aceptaciones azar | % capturado | % perdido |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {c.fraction:.0%} | {c.contacted_clients} | {c.model_acceptances} | {c.random_acceptances:.1f} | {c.capture_rate:.1%} | {c.lost_acceptances_rate:.1%} |"
        for c in resp.campaign_points
    )
    lines.append("")
    return lines


def _format_conclusion_block(resp: RunMarketingStudyResponse) -> list[str]:
    """Redacta la conclusión operativa en español a partir de los números medidos."""
    best = next(
        (m for m in resp.model_metrics if m.model_name == resp.best_model_name),
        resp.model_metrics[-1],
    )
    top20 = next((c for c in resp.campaign_points if abs(c.fraction - 0.2) < 1e-6), None)
    top40 = next((c for c in resp.campaign_points if abs(c.fraction - 0.4) < 1e-6), None)
    best_seg = max(resp.segments, key=lambda s: s.acceptance_rate)
    worst_seg = min(resp.segments, key=lambda s: s.acceptance_rate)
    top20_txt = f"{top20.capture_rate:.1%}" if top20 else "N/D"
    top40_txt = f"{top40.capture_rate:.1%}" if top40 else "N/D"
    return [
        "## Conclusión operativa y límites del estudio",
        "",
        f"Sobre {resp.total_rows} clientes reales (tasa global de aceptación {resp.overall_acceptance_rate:.2%}), "
        f"el modelo seleccionado (**{best.model_name}**) alcanzó `F1={best.f1_yes:.3f}` y "
        f"`recall={best.recall_yes:.3f}` sobre la clase `yes`, superando ampliamente a la línea base "
        "que predice siempre `no` (`recall=0.000`).",
        "",
        f"- **A quién llamar primero:** priorizar el 20 %–40 % superior ordenado por probabilidad predicha "
        f"(captura **{top20_txt}** de las aceptaciones con el 20 % de llamadas y **{top40_txt}** con el 40 %) "
        f"y reforzar mensajes en el **Segmento {best_seg.cluster_id}** ({best_seg.description}, "
        f"aceptación {best_seg.acceptance_rate:.2%}).",
        f"- **A quién no llamar en primera ola:** clientes en la cola inferior de probabilidad y del "
        f"**Segmento {worst_seg.cluster_id}** (aceptación {worst_seg.acceptance_rate:.2%}), donde el "
        "costo de llamada y molestia supera el retorno esperado.",
        "- **Riesgos y costo de errores:** un **falso positivo (FP)** implica gastar presupuesto de "
        "call center y molestar a alguien que rechaza el depósito; un **falso negativo (FN)** implica "
        "perder un cliente que sí habría invertido. Bajar el umbral (p. ej. de 0,5 a 0,3) aumenta el "
        "recall y reduce FN a costa de subir los FP (más llamadas improductivas).",
        "- **Qué no se puede concluir:** los datos corresponden a un banco portugués bajo condiciones "
        "macroeconómicas específicas; `duration` fue excluida por fuga de datos, y cualquier cambio de "
        "umbral operativo requiere validar costos por llamada y retorno del depósito en producción.",
        "",
    ]


class MarketingPresenter:
    """Convierte la respuesta del estudio en informe Markdown reproducible."""

    def render_markdown(self, resp: RunMarketingStudyResponse) -> str:
        """Renderiza las tablas de Tareas A, B, C y la conclusión en español."""
        lines: list[str] = [
            "# Informe de Resultados — Marketing Bancario (Issue #3)",
            "",
            f"- **Registros analizados:** {resp.total_rows} (aceptaciones `yes`: {resp.positive_rows}, "
            f"tasa global: {resp.overall_acceptance_rate:.2%})",
            f"- **Eventos de dominio ejecutados:** {resp.events_count}",
            "",
        ]
        lines.extend(_format_segmentation_block(resp))
        lines.append("")
        lines.extend(_format_classification_block(resp))
        lines.extend(_format_campaign_block(resp))
        lines.extend(_format_conclusion_block(resp))
        return "\n".join(lines)
