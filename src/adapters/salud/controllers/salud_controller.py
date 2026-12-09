"""src/adapters/salud/controllers/salud_controller.py — Entrada -> caso de uso -> presentador."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from src.adapters.salud.presenters.salud_presenter import SaludPresenter
from src.application.salud.dtos.analizar_diabetes_request import AnalizarDiabetesRequest
from src.application.salud.dtos.analizar_diabetes_response import AnalizarDiabetesResponse
from src.application.salud.use_cases.analizar_diabetes import AnalizarDiabetesUseCase
from src.domain.salud.value_objects import ESCANER_COSTOS_DEFAULT


class SaludController:
    """Arma el request de análisis clínico, ejecuta el caso de uso y formatea la salida."""

    def __init__(
        self, caso_de_uso: AnalizarDiabetesUseCase[Any], presentador: SaludPresenter
    ) -> None:
        self._caso_de_uso = caso_de_uso
        self._presentador = presentador

    def analizar(
        self,
        destino_graficos: str,
        ahora: datetime,
        best_k: int | None = None,
        k_values: tuple[int, ...] = (2, 3, 4, 5, 6),
        cv_folds: int = 5,
        cost_scenarios: tuple[tuple[str, float, float], ...] = ESCANER_COSTOS_DEFAULT,
    ) -> tuple[AnalizarDiabetesResponse, list[str]]:
        """Ejecuta el análisis clínico con identificador temporal y devuelve respuesta + líneas."""
        request = AnalizarDiabetesRequest(
            id_informe=f"salud-{ahora:%Y%m%dT%H%M%S}",
            k_values=k_values,
            best_k=best_k,
            cv_folds=cv_folds,
            cost_scenarios=cost_scenarios,
            destino_graficos=destino_graficos,
        )
        respuesta = self._caso_de_uso.execute(request)
        return respuesta, self._presentador.presentar(respuesta)
