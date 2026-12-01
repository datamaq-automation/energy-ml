"""src/adapters/educacion/presenters/escuelas_presenter.py — Presentación textual del informe de escuelas."""

from __future__ import annotations

from src.application.educacion.dtos.priorizar_escuelas_response import PriorizarEscuelasResponse


class EscuelasPresenter:
    """Formatea la respuesta de priorización de escuelas en líneas de texto para CLI o consola."""

    @staticmethod
    def presentar(respuesta: PriorizarEscuelasResponse) -> list[str]:
        """Genera líneas descriptivas a partir del DTO de respuesta."""
        lineas = [
            f"Informe Educativo: {respuesta.id_informe}",
            f"Departamento: {respuesta.departamento}",
            f"Total escuelas priorizadas: {respuesta.total_escuelas}",
        ]
        for esc in respuesta.escuelas:
            lineas.append(
                f" - [{esc.cue}] {esc.nombre}: puntaje={esc.puntaje_total:.2f}, prioridad={esc.nivel_prioridad}"
            )
        return lineas
