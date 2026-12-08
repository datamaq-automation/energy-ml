"""src/application/mantenimiento/use_cases/predecir_fallas.py — Tareas A, B y C de mantenimiento."""

from __future__ import annotations

from typing import Generic, TypeVar

from src.application.mantenimiento.dtos.predecir_fallas_request import PredecirFallasRequest
from src.application.mantenimiento.dtos.predecir_fallas_response import PredecirFallasResponse
from src.application.mantenimiento.mappers.informe_mantenimiento_mapper import (
    InformeMantenimientoMapper,
)
from src.domain.mantenimiento.entities import InformeMantenimiento
from src.domain.mantenimiento.repositories import ModeladorFallas, RepositorioTelemetria

Datos = TypeVar("Datos")


class PredecirFallasUseCase(Generic[Datos]):
    """Orquesta A (agrupar y perfilar), B (clasificar) y C (optimizar umbral)."""

    def __init__(
        self,
        repositorio: RepositorioTelemetria[Datos],
        modelador: ModeladorFallas[Datos],
    ) -> None:
        self._repositorio = repositorio
        self._modelador = modelador

    def execute(self, request: PredecirFallasRequest) -> PredecirFallasResponse:
        """Corre las tres tareas, guarda los gráficos y devuelve el informe."""
        telemetria = self._repositorio.cargar()
        informe = InformeMantenimiento(
            id=request.id_informe, registros=self._modelador.contar_filas(telemetria)
        )

        metricas_k, perfiles = self._modelador.agrupar(telemetria, best_k=request.best_k)
        informe.registrar_agrupamiento(metricas_k, perfiles)
        destino = request.destino_graficos
        graficos = [
            self._modelador.graficar_codo(metricas_k, request.best_k, destino),
        ]

        modelos = self._modelador.clasificar(telemetria)
        informe.registrar_clasificacion(modelos)
        graficos.append(self._modelador.graficar_matriz(informe.mejor_modelo, destino))

        costos = self._modelador.optimizar_umbral(telemetria)
        informe.registrar_costos(costos)
        graficos.append(self._modelador.graficar_costo_por_umbral(costos, destino))

        return InformeMantenimientoMapper.a_response(informe, graficos)
