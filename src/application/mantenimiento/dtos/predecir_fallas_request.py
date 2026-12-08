"""src/application/mantenimiento/dtos/predecir_fallas_request.py — Entrada del caso de uso."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class PredecirFallasRequest(BaseModel):
    """Parámetros de la corrida: k a perfilar, costos de error y directorio de gráficos."""

    model_config = ConfigDict(frozen=True)

    id_informe: str = Field(min_length=1, description="Identidad de la corrida del análisis.")
    best_k: int = Field(default=3, ge=2, description="k elegido para perfilar en la Tarea A.")
    fn_cost: int = Field(
        default=1000, ge=1, description="Costo de un falso negativo (falla no detectada)."
    )
    fp_cost: int = Field(
        default=100, ge=1, description="Costo de un falso positivo (revisión innecesaria)."
    )
    destino_graficos: str = Field(default="data/output", description="Carpeta de los gráficos.")
