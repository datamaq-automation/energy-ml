"""src/adapters/ventas/controllers/ventas_controller.py — Entrada → caso de uso."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from src.adapters.ventas.presenters.ventas_presenter import VentasPresenter
from src.application.ventas.dtos.analizar_ventas_request import AnalizarVentasRequest
from src.application.ventas.dtos.analizar_ventas_response import AnalizarVentasResponse
from src.application.ventas.use_cases.analizar_ventas import AnalizarVentasUseCase


class VentasController:
    """Arma el request desde valores primitivos, ejecuta el caso de uso y presenta el resultado."""

    def __init__(
        self, caso_de_uso: AnalizarVentasUseCase[Any], presentador: VentasPresenter
    ) -> None:
        self._caso_de_uso = caso_de_uso
        self._presentador = presentador

    def analizar(self, k_elegido: int, ahora: datetime) -> tuple[AnalizarVentasResponse, list[str]]:
        """Identifica la corrida por fecha y hora; devuelve la respuesta y sus líneas de reporte."""
        request = AnalizarVentasRequest(
            id_informe=f"ventas-{ahora:%Y%m%dT%H%M%S}", k_elegido=k_elegido
        )
        respuesta = self._caso_de_uso.execute(request)
        return respuesta, self._presentador.presentar(respuesta)
