"""src/adapters/educacion/controllers/escuelas_controller.py — Entrada → caso de uso de escuelas."""

from __future__ import annotations

from typing import Any

from src.adapters.educacion.presenters.escuelas_presenter import EscuelasPresenter
from src.application.educacion.dtos.priorizar_escuelas_request import PriorizarEscuelasRequest
from src.application.educacion.dtos.priorizar_escuelas_response import PriorizarEscuelasResponse
from src.application.educacion.use_cases.priorizar_escuelas import PriorizarEscuelasUseCase


class EscuelasController:
    """Arma el request desde valores primitivos, ejecuta el caso de uso y presenta el resultado."""

    def __init__(
        self, caso_de_uso: PriorizarEscuelasUseCase[Any], presentador: EscuelasPresenter
    ) -> None:
        self._caso_de_uso = caso_de_uso
        self._presentador = presentador

    def priorizar(
        self,
        id_informe: str,
        departamento: str,
        nivel_socioeconomico: str,
        matricula_minima: int,
        guardar_resultados: bool,
    ) -> tuple[PriorizarEscuelasResponse, list[str]]:
        """Ejecuta la priorización de escuelas y devuelve la respuesta y líneas presentadas."""
        request = PriorizarEscuelasRequest(
            id_informe=id_informe,
            departamento=departamento,
            nivel_socioeconomico=nivel_socioeconomico,
            matricula_minima=matricula_minima,
            guardar_resultados=guardar_resultados,
        )
        respuesta = self._caso_de_uso.execute(request)
        return respuesta, self._presentador.presentar(respuesta)
