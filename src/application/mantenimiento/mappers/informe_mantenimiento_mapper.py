"""src/application/mantenimiento/mappers/informe_mantenimiento_mapper.py — Entidad → DTO de respuesta."""

from __future__ import annotations

from src.application.mantenimiento.dtos.predecir_fallas_response import (
    CostoUmbralDTO,
    MetricasModeloDTO,
    PerfilGrupoDTO,
    PredecirFallasResponse,
)
from src.domain.mantenimiento.entities import InformeMantenimiento


class InformeMantenimientoMapper:
    """Traduce el informe del dominio al contrato de salida de la aplicación."""

    @staticmethod
    def a_response(informe: InformeMantenimiento, graficos: list[str]) -> PredecirFallasResponse:
        """Arma la respuesta con los perfiles, modelos y costos de umbral."""
        optimo = informe.umbral_optimo
        return PredecirFallasResponse(
            id_informe=informe.id,
            registros=informe.registros,
            ks_evaluados=[metrica.k for metrica in informe.metricas_k],
            perfiles=[
                PerfilGrupoDTO(
                    cluster_id=p.cluster_id,
                    sample_count=p.sample_count,
                    business_description=p.business_description,
                    failure_rate=p.failure_rate,
                )
                for p in informe.perfiles
            ],
            modelos=[
                MetricasModeloDTO(
                    model_name=m.model_name,
                    accuracy=m.accuracy,
                    precision=m.precision,
                    recall=m.recall,
                    f1=m.f1,
                    confusion_matrix=[list(fila) for fila in m.confusion_matrix],
                )
                for m in informe.modelos
            ],
            costos_umbral=[
                CostoUmbralDTO(
                    model_name=c.model_name,
                    threshold=c.threshold,
                    false_positives=c.false_positives,
                    false_negatives=c.false_negatives,
                    total_cost=c.total_cost,
                )
                for c in informe.costos_umbral
            ],
            umbral_optimo=optimo.threshold,
            costo_optimo=optimo.total_cost,
            graficos=graficos,
            eventos=[f"Tarea {e.tarea.value}: {e.resumen}" for e in informe.eventos],
        )
