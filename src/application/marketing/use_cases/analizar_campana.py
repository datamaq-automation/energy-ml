"""src/application/marketing/use_cases/analizar_campana.py — Tareas A, B y C en orden."""

from __future__ import annotations

from typing import Generic, TypeVar

from src.application.marketing.dtos.analizar_campana_request import AnalizarCampanaRequest
from src.application.marketing.dtos.analizar_campana_response import AnalizarCampanaResponse
from src.application.marketing.mappers.informe_campana_mapper import InformeCampanaMapper
from src.domain.marketing.entities import InformeCampana
from src.domain.marketing.repositories import ModeladorCampana, RepositorioClientes
from src.domain.marketing.services import elegir_mejor_k, elegir_porcentaje, verificar_sin_fuga
from src.domain.marketing.value_objects import COLUMNAS_FEATURES, EscenarioCampana

Datos = TypeVar("Datos")


class AnalizarCampanaUseCase(Generic[Datos]):
    """Orquesta A (segmentar), B (clasificar) y C (simular la campaña con costos)."""

    def __init__(
        self, repositorio: RepositorioClientes[Datos], modelador: ModeladorCampana[Datos]
    ) -> None:
        self._repositorio = repositorio
        self._modelador = modelador

    def execute(self, request: AnalizarCampanaRequest) -> AnalizarCampanaResponse:
        """Corre las tres tareas y devuelve el informe listo para presentar."""
        verificar_sin_fuga(COLUMNAS_FEATURES)
        crudo = self._repositorio.cargar()
        informe = InformeCampana(
            id=request.id_informe,
            clientes=self._modelador.contar_filas(crudo),
            tasa_general=self._modelador.tasa_general(crudo),
        )

        diagnosticos = self._modelador.diagnosticar_k(crudo)
        segmentos = self._modelador.perfilar_segmentos(crudo, k=elegir_mejor_k(diagnosticos))
        informe.registrar_segmentacion(diagnosticos, segmentos)

        informe.registrar_metricas(self._modelador.evaluar_modelos(crudo))
        modelo = informe.mejor_modelo.modelo
        informe.registrar_escenarios(
            [
                self._simular(crudo, modelo, request.costo_llamada, beneficio)
                for beneficio in request.beneficios_aceptacion
            ]
        )

        graficos = self._modelador.graficar(
            crudo, diagnosticos, informe.escenarios, modelo, request.destino_graficos
        )
        return InformeCampanaMapper.a_response(informe, graficos)

    def _simular(
        self, crudo: Datos, modelo: str, costo: float, beneficio: float
    ) -> EscenarioCampana:
        """Elige el % con la curva de validación (train) y reporta la curva de test."""
        validacion = self._modelador.curva_validacion(crudo, modelo, costo, beneficio)
        test = self._modelador.curva_test(crudo, modelo, costo, beneficio)
        return EscenarioCampana(
            beneficio_aceptacion=beneficio,
            costo_llamada=costo,
            porcentaje_elegido=elegir_porcentaje(validacion).porcentaje,
            puntos=tuple(test),
        )
