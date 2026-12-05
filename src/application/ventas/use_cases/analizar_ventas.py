"""src/application/ventas/use_cases/analizar_ventas.py — Tareas A, B y C del pronóstico de ventas."""

from __future__ import annotations

from typing import Generic, TypeVar

from src.application.ventas.dtos.analizar_ventas_request import AnalizarVentasRequest
from src.application.ventas.dtos.analizar_ventas_response import AnalizarVentasResponse
from src.application.ventas.mappers.informe_ventas_mapper import InformeVentasMapper
from src.domain.ventas.entities import InformeVentas
from src.domain.ventas.repositories import AgrupadorSeries, FuenteVentas, PronosticadorVentas
from src.domain.ventas.services import validar_k, validar_sin_fuga

Datos = TypeVar("Datos")


class AnalizarVentasUseCase(Generic[Datos]):
    """Primero agrupa (A); con esos grupos pronostica (B) y mide el error por grupo (C)."""

    def __init__(
        self,
        fuente: FuenteVentas[Datos],
        agrupador: AgrupadorSeries[Datos],
        pronosticador: PronosticadorVentas[Datos],
    ) -> None:
        self._fuente = fuente
        self._agrupador = agrupador
        self._pronosticador = pronosticador

    def execute(self, request: AnalizarVentasRequest) -> AnalizarVentasResponse:
        """Verifica k y que no haya fuga, corre las tres tareas y devuelve el informe."""
        validar_k(request.k_elegido, request.valores_k)
        validar_sin_fuga(request.pistas)
        ventas = self._fuente.cargar()
        informe = InformeVentas(id=request.id_informe)
        informe.registrar_agrupamiento(
            self._agrupador.agrupar(ventas, request.valores_k, request.k_elegido)
        )
        informe.registrar_pronosticos(
            self._pronosticador.pronosticar(ventas, request.pistas, request.fecha_corte)
        )
        return InformeVentasMapper.a_response(informe)
