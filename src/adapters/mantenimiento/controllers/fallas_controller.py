"""src/adapters/mantenimiento/controllers/fallas_controller.py — Entrada → caso de uso."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from src.adapters.mantenimiento.presenters.fallas_presenter import FallasPresenter
from src.application.mantenimiento.dtos.predecir_fallas_request import PredecirFallasRequest
from src.application.mantenimiento.dtos.predecir_fallas_response import PredecirFallasResponse
from src.application.mantenimiento.use_cases.predecir_fallas import PredecirFallasUseCase


class FallasController:
    """Arma el request desde valores primitivos, ejecuta el caso de uso y presenta el resultado."""

    def __init__(
        self, caso_de_uso: PredecirFallasUseCase[Any], presentador: FallasPresenter
    ) -> None:
        self._caso_de_uso = caso_de_uso
        self._presentador = presentador

    def analizar(
        self, best_k: int, destino_graficos: str, ahora: datetime
    ) -> tuple[PredecirFallasResponse, list[str]]:
        """Identifica la corrida por fecha y hora; devuelve la respuesta y líneas de reporte."""
        request = PredecirFallasRequest(
            id_informe=f"mantenimiento-{ahora:%Y%m%dT%H%M%S}",
            best_k=best_k,
            destino_graficos=destino_graficos,
        )
        respuesta = self._caso_de_uso.execute(request)
        return respuesta, self._presentador.presentar(respuesta)
