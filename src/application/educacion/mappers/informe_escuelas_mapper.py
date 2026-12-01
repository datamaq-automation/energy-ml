"""src/application/educacion/mappers/informe_escuelas_mapper.py — Entidades de escuelas → DTO de respuesta."""

from __future__ import annotations

from src.application.educacion.dtos.priorizar_escuelas_response import (
    EscuelaPrioritariaDTO,
    IndicadorEducativoDTO,
    PriorizarEscuelasResponse,
)
from src.domain.educacion.entities import Escuela


class InformeEscuelasMapper:
    """Traduce las entidades de escuelas del dominio al contrato de salida de la aplicación."""

    @staticmethod
    def a_response(
        id_informe: str,
        departamento: str,
        escuelas: list[Escuela],
        archivos: list[str],
    ) -> PriorizarEscuelasResponse:
        """Construye el DTO de respuesta a partir de las escuelas evaluadas."""
        escuelas_dto = [
            EscuelaPrioritariaDTO(
                cue=escuela.cue,
                nombre=escuela.nombre,
                departamento=escuela.departamento,
                matricula=escuela.matricula,
                puntaje_total=escuela.puntaje_total,
                nivel_prioridad=escuela.nivel_prioridad.value,
                indicadores=[
                    IndicadorEducativoDTO(
                        nombre=ind.nombre,
                        valor=ind.valor,
                        peso=ind.peso,
                    )
                    for ind in escuela.indicadores
                ],
            )
            for escuela in escuelas
        ]
        eventos: list[str] = []
        for escuela in escuelas:
            for evento in escuela.eventos:
                eventos.append(f"{evento.fase.value}: {evento.resumen}")

        return PriorizarEscuelasResponse(
            id_informe=id_informe,
            total_escuelas=len(escuelas),
            departamento=departamento,
            escuelas=escuelas_dto,
            archivos=archivos,
            eventos=eventos,
        )
