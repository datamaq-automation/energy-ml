"""src/application/ventas/mappers/informe_ventas_mapper.py — Entidad → DTO de respuesta."""

from __future__ import annotations

from src.application.ventas.dtos.analizar_ventas_response import (
    AnalizarVentasResponse,
    ErrorGrupoDTO,
    ErrorMetodoDTO,
    MetricaGruposDTO,
    PerfilGrupoDTO,
    PronosticosDTO,
)
from src.domain.ventas.entities import InformeVentas


class InformeVentasMapper:
    """Traduce el informe del dominio al contrato de salida de la aplicación."""

    @staticmethod
    def a_response(informe: InformeVentas) -> AnalizarVentasResponse:
        """Arma la respuesta con los resultados de las tres tareas."""
        grupos = informe.grupos
        pronostico = informe.pronostico
        return AnalizarVentasResponse(
            id_informe=informe.id,
            metricas=[MetricaGruposDTO(**vars(m)) for m in grupos.metricas],
            perfiles=[PerfilGrupoDTO(**vars(p)) for p in grupos.perfiles],
            grupo_por_serie=dict(grupos.grupo_por_serie),
            pronosticos=PronosticosDTO(
                series=list(pronostico.series),
                fechas=list(pronostico.fechas),
                reales=list(pronostico.reales),
                por_metodo={m: list(v) for m, v in pronostico.por_metodo.items()},
            ),
            por_metodo=[ErrorMetodoDTO(**vars(e)) for e in informe.por_metodo],
            por_grupo=[
                ErrorGrupoDTO(**vars(e), error_relativo=e.error_relativo) for e in informe.por_grupo
            ],
            eventos=[f"Tarea {e.tarea.value}: {e.resumen}" for e in informe.eventos],
        )
