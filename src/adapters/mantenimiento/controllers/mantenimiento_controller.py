"""src/adapters/mantenimiento/controllers/mantenimiento_controller.py — Análisis de mantenimiento predictivo."""

from datetime import datetime
from typing import TypeVar

from src.adapters.mantenimiento.presenters.mantenimiento_presenter import presentar
from src.application.mantenimiento.dtos.analizar_request import AnalizarMantenimientoRequest
from src.application.mantenimiento.dtos.analizar_response import AnalizarMantenimientoResponse
from src.application.mantenimiento.use_cases.analizar import AnalizarMantenimientoUseCase

Datos = TypeVar("Datos")


def ejecutar(
    caso_de_uso: AnalizarMantenimientoUseCase[Datos], origen: str, ahora: datetime
) -> tuple[AnalizarMantenimientoResponse, list[str]]:
    request = AnalizarMantenimientoRequest(id_informe=f"{origen}-{ahora.isoformat()}")
    respuesta = caso_de_uso.execute(request)
    return respuesta, presentar(respuesta)
