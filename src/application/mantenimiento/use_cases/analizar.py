"""src/application/mantenimiento/use_cases/analizar.py — Análisis de mantenimiento predictivo."""

from typing import Generic, TypeVar

from src.application.mantenimiento.dtos.analizar_request import AnalizarMantenimientoRequest
from src.application.mantenimiento.dtos.analizar_response import AnalizarMantenimientoResponse
from src.application.mantenimiento.mappers.informe_mapper import a_respuesta
from src.domain.mantenimiento.entities import InformeMantenimiento
from src.domain.mantenimiento.repositories import AnalizadorTelemetria, RepositorioTelemetria

Datos = TypeVar("Datos")


class AnalizarMantenimientoUseCase(Generic[Datos]):
    def __init__(
        self, repositorio: RepositorioTelemetria[Datos], analizador: AnalizadorTelemetria[Datos]
    ) -> None:
        self._repositorio = repositorio
        self._analizador = analizador

    def execute(self, request: AnalizarMantenimientoRequest) -> AnalizarMantenimientoResponse:
        datos = self._repositorio.cargar()
        agrupamiento = self._analizador.agrupar(datos)
        modelos = self._analizador.evaluar(datos)
        return a_respuesta(InformeMantenimiento(request.id_informe, agrupamiento, modelos))
