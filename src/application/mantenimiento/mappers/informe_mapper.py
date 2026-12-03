"""src/application/mantenimiento/mappers/informe_mapper.py — Análisis de mantenimiento predictivo."""

from src.application.mantenimiento.dtos.analizar_response import AnalizarMantenimientoResponse
from src.domain.mantenimiento.entities import InformeMantenimiento
from src.domain.mantenimiento.value_objects import COSTO_FN, COSTO_FP


def a_respuesta(informe: InformeMantenimiento) -> AnalizarMantenimientoResponse:
    return AnalizarMantenimientoResponse(
        id_informe=informe.id,
        agrupamiento=informe.agrupamiento,
        modelos=informe.modelos,
        costo_falso_negativo=COSTO_FN,
        costo_falso_positivo=COSTO_FP,
        etapas=[f"Tarea {evento.tarea}. {evento.detalle}" for evento in informe.eventos()],
    )
