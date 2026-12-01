"""src/application/educacion/dtos/priorizar_escuelas_request.py — Entrada del caso de uso de priorización educativa."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class PriorizarEscuelasRequest(BaseModel):
    """Parámetros para la ejecución del caso de uso de priorización de escuelas."""

    model_config = ConfigDict(frozen=True)

    id_informe: str = Field(min_length=1, description="Identidad de la corrida del análisis de escuelas.")
    departamento: str = Field(default="Tigre", description="Departamento geográfico a priorizar.")
    nivel_socioeconomico: str = Field(default="Todos", description="Nivel socioeconómico de filtrado.")
    matricula_minima: int = Field(default=0, ge=0, description="Matrícula mínima requerida.")
    guardar_resultados: bool = Field(default=True, description="Si se deben persistir los resultados.")
