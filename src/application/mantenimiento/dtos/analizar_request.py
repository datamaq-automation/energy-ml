"""src/application/mantenimiento/dtos/analizar_request.py — Análisis de mantenimiento predictivo."""

from pydantic import BaseModel, ConfigDict, Field


class AnalizarMantenimientoRequest(BaseModel):
    """Identifica una corrida del análisis."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    id_informe: str = Field(
        min_length=1,
        examples=["ai4i2020.csv-2026-01-01T12:00:00+00:00"],
        description="Origen e instante de la corrida de mantenimiento.",
    )
