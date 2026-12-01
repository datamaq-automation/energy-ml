"""src/application/educacion/use_cases/priorizar_escuelas.py — Orquestación de la priorización territorial educativa."""

from __future__ import annotations

from typing import Generic, TypeVar

from src.application.educacion.dtos.priorizar_escuelas_request import PriorizarEscuelasRequest
from src.application.educacion.dtos.priorizar_escuelas_response import PriorizarEscuelasResponse
from src.application.educacion.mappers.informe_escuelas_mapper import InformeEscuelasMapper
from src.domain.educacion.repositories import EvaluadorTerritorialEducativo, RepositorioEscuelas
from src.domain.educacion.services import ordenar_escuelas_prioritarias
from src.domain.educacion.value_objects import FiltroTerritorial

Datos = TypeVar("Datos")


class PriorizarEscuelasUseCase(Generic[Datos]):
    """Orquesta la carga, filtrado, evaluación y ordenamiento de escuelas prioritarias."""

    def __init__(
        self,
        repositorio: RepositorioEscuelas[Datos],
        evaluador: EvaluadorTerritorialEducativo[Datos],
    ) -> None:
        self._repositorio = repositorio
        self._evaluador = evaluador

    def execute(self, request: PriorizarEscuelasRequest) -> PriorizarEscuelasResponse:
        """Ejecuta el pipeline de priorización educativa y devuelve la respuesta mapeada."""
        datos = self._repositorio.cargar()
        filtro = FiltroTerritorial(
            departamento=request.departamento,
            nivel_socioeconomico=request.nivel_socioeconomico,
            matricula_minima=request.matricula_minima,
        )
        escuelas_extraidas = self._evaluador.extraer_escuelas(datos, filtro)
        for escuela in escuelas_extraidas:
            escuela.evaluar_prioridad()

        escuelas_ordenadas = ordenar_escuelas_prioritarias(escuelas_extraidas)
        archivos: list[str] = []
        if request.guardar_resultados:
            archivos = self._repositorio.guardar(escuelas_ordenadas)

        return InformeEscuelasMapper.a_response(
            id_informe=request.id_informe,
            departamento=request.departamento,
            escuelas=escuelas_ordenadas,
            archivos=archivos,
        )
