"""src/application/educacion/dtos/priorizar_escuelas_response.py — Salida del caso de uso de priorización educativa."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class IndicadorEducativoDTO(BaseModel):
    """Representación DTO de un indicador educativo de vulnerabilidad."""

    model_config = ConfigDict(frozen=True)

    nombre: str
    valor: float
    peso: float


class EscuelaPrioritariaDTO(BaseModel):
    """DTO de una institución educativa priorizada."""

    model_config = ConfigDict(frozen=True)

    cue: str
    nombre: str
    departamento: str
    matricula: int
    puntaje_total: float
    nivel_prioridad: str
    indicadores: list[IndicadorEducativoDTO]


class PriorizarEscuelasResponse(BaseModel):
    """Resultados de la priorización territorial educativa listos para presentar."""

    model_config = ConfigDict(frozen=True)

    id_informe: str
    total_escuelas: int
    departamento: str
    escuelas: list[EscuelaPrioritariaDTO]
    archivos: list[str]
    eventos: list[str]
