"""src/application/marketing/dtos/analizar_campana_request.py — Entrada del caso de uso."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from src.domain.marketing.value_objects import COSTO_LLAMADA, ESCENARIOS_BENEFICIO


class AnalizarCampanaRequest(BaseModel):
    """Qué corrida identificar, supuestos económicos y dónde guardar los gráficos."""

    model_config = ConfigDict(frozen=True)

    id_informe: str = Field(min_length=1, description="Identidad de la corrida del análisis.")
    destino_graficos: str = Field(
        default="docs/marketing/imagenes",
        description="Carpeta donde se guardan los gráficos.",
    )
    costo_llamada: float = Field(default=COSTO_LLAMADA, gt=0, description="Costo de cada llamada.")
    beneficios_aceptacion: tuple[float, ...] = Field(
        default=ESCENARIOS_BENEFICIO,
        min_length=1,
        description="Beneficio supuesto por aceptación; un escenario por valor.",
    )
