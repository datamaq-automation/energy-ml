"""src/adapters/marketing/controllers/campana_controller.py — Entrada → caso de uso."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from src.adapters.marketing.presenters.campana_presenter import CampanaPresenter
from src.application.marketing.dtos.analizar_campana_request import AnalizarCampanaRequest
from src.application.marketing.dtos.analizar_campana_response import AnalizarCampanaResponse
from src.application.marketing.use_cases.analizar_campana import AnalizarCampanaUseCase


class CampanaController:
    """Arma el request desde valores primitivos, ejecuta el caso de uso y presenta el resultado."""

    def __init__(
        self, caso_de_uso: AnalizarCampanaUseCase[Any], presentador: CampanaPresenter
    ) -> None:
        self._caso_de_uso = caso_de_uso
        self._presentador = presentador

    def analizar(
        self, destino_graficos: str, ahora: datetime
    ) -> tuple[AnalizarCampanaResponse, list[str]]:
        """Identifica la corrida por fecha y hora; devuelve la respuesta y sus líneas de reporte."""
        request = AnalizarCampanaRequest(
            id_informe=f"campana-banco-{ahora:%Y%m%dT%H%M%S}",
            destino_graficos=destino_graficos,
        )
        respuesta = self._caso_de_uso.execute(request)
        return respuesta, self._presentador.presentar(respuesta)
