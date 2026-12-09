"""src/application/salud/use_cases/analizar_diabetes.py — Caso de uso del análisis de salud."""

from __future__ import annotations

from typing import Generic, TypeVar

from src.application.salud.dtos.analizar_diabetes_request import AnalizarDiabetesRequest
from src.application.salud.dtos.analizar_diabetes_response import AnalizarDiabetesResponse
from src.application.salud.mappers.informe_diabetes_mapper import InformeDiabetesMapper
from src.domain.salud.entities import InformeDiabetes
from src.domain.salud.repositories import ModeladorDiabetes, RepositorioPacientes

Datos = TypeVar("Datos")


class AnalizarDiabetesUseCase(Generic[Datos]):
    """Orquesta limpieza sin fuga y Tareas A, B y C sobre Pima Indians Diabetes."""

    def __init__(
        self,
        repositorio: RepositorioPacientes[Datos],
        modelador: ModeladorDiabetes[Datos],
    ) -> None:
        self._repositorio = repositorio
        self._modelador = modelador

    def execute(self, request: AnalizarDiabetesRequest) -> AnalizarDiabetesResponse:
        """Ejecuta las tres tareas, guarda ambos gráficos y devuelve el informe completo."""
        pacientes = self._repositorio.cargar()
        informe = InformeDiabetes(
            id=request.id_informe,
            pacientes=self._modelador.contar_filas(pacientes),
        )
        faltantes = self._modelador.diagnosticar_faltantes(pacientes)
        metricas_k, best_k, perfiles = self._modelador.agrupar(
            pacientes,
            k_values=request.k_values,
            best_k=request.best_k,
        )
        informe.registrar_agrupamiento(faltantes, metricas_k, best_k, perfiles)
        ruta_codo = self._modelador.graficar_codo_silueta(
            metricas_k, best_k, request.destino_graficos
        )

        modelos = self._modelador.clasificar(
            pacientes,
            cost_scenarios=request.cost_scenarios,
            cv_folds=request.cv_folds,
        )
        informe.registrar_clasificacion(modelos)
        ruta_matriz = self._modelador.graficar_matriz_confusion(
            informe.mejor_modelo, request.destino_graficos
        )
        return InformeDiabetesMapper.a_response(informe, [ruta_codo, ruta_matriz])
