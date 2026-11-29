"""src/application/marketing/mappers/informe_campana_mapper.py — Entidad → DTO de respuesta."""

from __future__ import annotations

from src.application.marketing.dtos.analizar_campana_response import (
    AnalizarCampanaResponse,
    DiagnosticoKDTO,
    EscenarioDTO,
    MetricasModeloDTO,
    PuntoCampanaDTO,
    SegmentoDTO,
)
from src.domain.marketing.entities import InformeCampana
from src.domain.marketing.value_objects import (
    EscenarioCampana,
    MatrizConfusion,
    MetricasModelo,
    PerfilSegmento,
)


class InformeCampanaMapper:
    """Traduce el informe del dominio al contrato de salida de la aplicación."""

    @staticmethod
    def a_response(informe: InformeCampana, graficos: list[str]) -> AnalizarCampanaResponse:
        """Arma la respuesta; la matriz es la del mejor modelo."""
        mejor = informe.mejor_modelo
        return AnalizarCampanaResponse(
            id_informe=informe.id,
            clientes=informe.clientes,
            tasa_general=informe.tasa_general,
            mejor_k=informe.mejor_k,
            diagnosticos=[DiagnosticoKDTO(**vars(d)) for d in informe.diagnosticos],
            segmentos=[InformeCampanaMapper._segmento(s) for s in informe.segmentos],
            metricas=[InformeCampanaMapper._metricas(m) for m in informe.metricas],
            mejor_modelo=mejor.modelo,
            matriz_confusion=InformeCampanaMapper._matriz(mejor.matriz),
            escenarios=[InformeCampanaMapper._escenario(informe, e) for e in informe.escenarios],
            graficos=graficos,
            eventos=[f"Tarea {e.tarea.value}: {e.resumen}" for e in informe.eventos],
        )

    @staticmethod
    def _segmento(perfil: PerfilSegmento) -> SegmentoDTO:
        datos = vars(perfil) | {"comparacion": perfil.comparacion.value}
        return SegmentoDTO(**datos)

    @staticmethod
    def _metricas(metricas: MetricasModelo) -> MetricasModeloDTO:
        datos = {clave: valor for clave, valor in vars(metricas).items() if clave != "matriz"}
        return MetricasModeloDTO(**datos)

    @staticmethod
    def _escenario(informe: InformeCampana, escenario: EscenarioCampana) -> EscenarioDTO:
        return EscenarioDTO(
            beneficio_aceptacion=escenario.beneficio_aceptacion,
            costo_llamada=escenario.costo_llamada,
            porcentaje_elegido=escenario.porcentaje_elegido,
            beneficio_test=informe.beneficio_test(escenario),
            puntos=[PuntoCampanaDTO(**vars(p)) for p in escenario.puntos],
        )

    @staticmethod
    def _matriz(matriz: MatrizConfusion) -> list[list[int]]:
        """Formato [[TN, FP], [FN, TP]]."""
        return [
            [matriz.verdaderos_negativos, matriz.falsos_positivos],
            [matriz.falsos_negativos, matriz.verdaderos_positivos],
        ]
