"""src/application/salud/mappers/informe_diabetes_mapper.py — Entidad InformeDiabetes -> Response."""

from __future__ import annotations

from dataclasses import asdict

from src.application.salud.dtos.analizar_diabetes_response import (
    AnalizarDiabetesResponse,
    EscenarioCostoDTO,
    FaltantesColumnaDTO,
    MetricaKDTO,
    ModeloSupervisadoDTO,
    PerfilClinicoDTO,
)
from src.domain.salud.entities import InformeDiabetes
from src.domain.salud.value_objects import SupervisedModelMetrics


def _map_model(modelo: SupervisedModelMetrics) -> ModeloSupervisadoDTO:
    """Convierte un SupervisedModelMetrics del dominio en DTO serializable."""
    return ModeloSupervisadoDTO(
        model_name=modelo.model_name,
        includes_glucose=modelo.includes_glucose,
        selected_depth=modelo.selected_depth,
        accuracy=modelo.accuracy,
        pr_auc=modelo.pr_auc,
        precision=modelo.precision,
        recall=modelo.recall,
        f1=modelo.f1,
        confusion_matrix=[list(fila) for fila in modelo.confusion_matrix],
        cost_scenarios=[
            EscenarioCostoDTO(
                nombre=esc.nombre,
                costo_fn=esc.costo_fn,
                costo_fp=esc.costo_fp,
                umbral_optimo=esc.umbral_optimo,
                accuracy=esc.accuracy,
                precision=esc.precision,
                recall=esc.recall,
                f1=esc.f1,
                confusion_matrix=[list(fila) for fila in esc.confusion_matrix],
                costo_total_test=esc.costo_total_test,
                costo_por_paciente_test=esc.costo_por_paciente_test,
                costo_umbral_05_test=esc.costo_umbral_05_test,
            )
            for esc in modelo.cost_scenarios
        ],
    )


class InformeDiabetesMapper:
    """Convierte la entidad de dominio InformeDiabetes en un DTO de respuesta."""

    @staticmethod
    def a_response(informe: InformeDiabetes, graficos: list[str]) -> AnalizarDiabetesResponse:
        """Mapea faltantes, métricas K-means, perfiles, modelos supervisados y eventos."""
        return AnalizarDiabetesResponse(
            id_informe=informe.id,
            pacientes=informe.pacientes,
            best_k=informe.best_k,
            faltantes=[FaltantesColumnaDTO(**asdict(f)) for f in informe.faltantes],
            metricas_k=[MetricaKDTO(**asdict(m)) for m in informe.metricas_k],
            perfiles=[PerfilClinicoDTO(**asdict(p)) for p in informe.perfiles],
            modelos=[_map_model(m) for m in informe.modelos],
            graficos=graficos,
            eventos=[f"Tarea {e.tarea.value}: {e.resumen}" for e in informe.eventos],
        )
