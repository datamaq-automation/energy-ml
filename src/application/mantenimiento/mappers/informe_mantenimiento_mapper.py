"""src/application/mantenimiento/mappers/informe_mantenimiento_mapper.py — Entidad → DTO de respuesta."""

from __future__ import annotations

from src.application.mantenimiento.dtos.analizar_fallas_response import (
    AnalizarFallasResponse,
    CostoModeloDTO,
    KMetricsDTO,
    MetricasModeloDTO,
    PerfilGrupoDTO,
)
from src.domain.mantenimiento.entities import InformeMantenimiento


class InformeMantenimientoMapper:
    """Traduce el informe del dominio al contrato de salida de la aplicación."""

    @staticmethod
    def a_response(informe: InformeMantenimiento, graficos: list[str]) -> AnalizarFallasResponse:
        """Arma la respuesta con métricas, costos y el mejor modelo."""
        return AnalizarFallasResponse(
            id_informe=informe.id,
            maquinas=informe.maquinas,
            metricas_k=[
                KMetricsDTO(k=m.k, inertia=m.inertia, silhouette=m.silhouette)
                for m in informe.metricas_k
            ],
            perfiles=[
                PerfilGrupoDTO(
                    cluster_id=p.cluster_id,
                    size=p.size,
                    failure_rate=p.failure_rate,
                    means=dict(p.means),
                )
                for p in informe.perfiles
            ],
            modelos=[
                MetricasModeloDTO(
                    nombre=nombre,
                    accuracy=m.accuracy,
                    precision=m.precision,
                    recall=m.recall,
                    f1=m.f1,
                    confusion_matrix=[
                        [m.true_negatives, m.false_positives],
                        [m.false_negatives, m.true_positives],
                    ],
                )
                for nombre, m in informe.modelos.items()
            ],
            costos=[
                CostoModeloDTO(
                    nombre=nombre,
                    cost_at_default=c.cost_at_default,
                    best_threshold=c.best_threshold,
                    best_cost=c.best_cost,
                    false_negatives=c.false_negatives,
                    false_positives=c.false_positives,
                )
                for nombre, c in informe.costos.items()
            ],
            mejor_modelo=informe.mejor_modelo,
            graficos=graficos,
            eventos=[f"Tarea {e.tarea.value}: {e.resumen}" for e in informe.eventos],
        )
