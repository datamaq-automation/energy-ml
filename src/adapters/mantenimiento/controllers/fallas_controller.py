"""src/adapters/mantenimiento/controllers/fallas_controller.py — Entrada → caso de uso."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from src.adapters.mantenimiento.presenters.fallas_presenter import FallasPresenter
from src.application.mantenimiento.dtos.analizar_fallas_request import AnalizarFallasRequest
from src.application.mantenimiento.dtos.analizar_fallas_response import AnalizarFallasResponse
from src.application.mantenimiento.use_cases.analizar_fallas import AnalizarFallasUseCase


class FallasController:
    """Arma el request desde valores primitivos, ejecuta el caso de uso y presenta el resultado."""

    def __init__(
        self, caso_de_uso: AnalizarFallasUseCase[Any], presentador: FallasPresenter
    ) -> None:
        self._caso_de_uso = caso_de_uso
        self._presentador = presentador

    def analizar(
        self,
        best_k: int,
        costo_falla: float,
        costo_revision: float,
        destino_graficos: str,
        ahora: datetime,
    ) -> tuple[AnalizarFallasResponse, list[str]]:
        """Identifica la corrida por fecha y hora; devuelve la respuesta y sus líneas de reporte."""
        request = AnalizarFallasRequest(
            id_informe=f"fallas-{ahora:%Y%m%dT%H%M%S}",
            best_k=best_k,
            costo_falla_no_detectada=costo_falla,
            costo_revision_innecesaria=costo_revision,
            destino_graficos=destino_graficos,
        )
        respuesta = self._caso_de_uso.execute(request)
        return respuesta, self._presentador.presentar(respuesta)
