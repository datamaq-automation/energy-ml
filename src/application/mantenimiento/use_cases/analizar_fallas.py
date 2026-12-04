"""src/application/mantenimiento/use_cases/analizar_fallas.py — Tareas A, B y C de mantenimiento."""

from __future__ import annotations

from typing import Generic, TypeVar

from src.application.mantenimiento.dtos.analizar_fallas_request import AnalizarFallasRequest
from src.application.mantenimiento.dtos.analizar_fallas_response import AnalizarFallasResponse
from src.application.mantenimiento.mappers.informe_mantenimiento_mapper import (
    InformeMantenimientoMapper,
)
from src.domain.mantenimiento.entities import InformeMantenimiento
from src.domain.mantenimiento.repositories import ModeladorFallas, RepositorioMaquinas
from src.domain.mantenimiento.value_objects import ErrorCosts

Datos = TypeVar("Datos")


class AnalizarFallasUseCase(Generic[Datos]):
    """Orquesta A (agrupar), B (clasificar) y C (costos y umbral) sin conocer sklearn."""

    def __init__(
        self, repositorio: RepositorioMaquinas[Datos], modelador: ModeladorFallas[Datos]
    ) -> None:
        self._repositorio = repositorio
        self._modelador = modelador

    def execute(self, request: AnalizarFallasRequest) -> AnalizarFallasResponse:
        """Corre las tres tareas, guarda los gráficos y devuelve el informe."""
        maquinas = self._repositorio.cargar()
        informe = InformeMantenimiento(
            id=request.id_informe, maquinas=self._modelador.contar_filas(maquinas)
        )

        metricas_k, perfiles = self._modelador.agrupar(maquinas, best_k=request.best_k)
        informe.registrar_agrupamiento(metricas_k, perfiles)

        informe.registrar_clasificacion(self._modelador.clasificar(maquinas))

        costos = ErrorCosts(
            false_negative=request.costo_falla_no_detectada,
            false_positive=request.costo_revision_innecesaria,
        )
        informe.registrar_costos(self._modelador.analizar_costos(maquinas, costos))

        destino = request.destino_graficos
        graficos = [
            self._modelador.graficar_codo(metricas_k, destino),
            self._modelador.graficar_matriz(maquinas, costos, destino),
        ]
        return InformeMantenimientoMapper.a_response(informe, graficos)
