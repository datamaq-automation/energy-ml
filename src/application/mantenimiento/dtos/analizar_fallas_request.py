"""src/application/mantenimiento/dtos/analizar_fallas_request.py — Entrada del caso de uso."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class AnalizarFallasRequest(BaseModel):
    """Parámetros de la corrida: k a perfilar, costos hipotéticos de los errores y destino de gráficos."""

    model_config = ConfigDict(frozen=True)

    id_informe: str = Field(min_length=1, description="Identidad de la corrida del análisis.")
    best_k: int = Field(default=3, ge=2, description="k elegido para perfilar en la Tarea A.")
    costo_falla_no_detectada: float = Field(default=100.0, ge=0, description="Costo de un FN.")
    costo_revision_innecesaria: float = Field(default=10.0, ge=0, description="Costo de un FP.")
    destino_graficos: str = Field(
        default="data/output/mantenimiento", description="Carpeta de gráficos."
    )
