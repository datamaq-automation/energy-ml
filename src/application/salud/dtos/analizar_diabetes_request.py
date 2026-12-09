"""src/application/salud/dtos/analizar_diabetes_request.py — Contrato de entrada del análisis."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from src.domain.salud.value_objects import ESCANER_COSTOS_DEFAULT


class AnalizarDiabetesRequest(BaseModel):
    """Parámetros para correr el análisis completo de diabetes (Tareas A, B y C)."""

    model_config = ConfigDict(frozen=True)

    id_informe: str = Field(min_length=1, description="Identificador único de la corrida.")
    k_values: tuple[int, ...] = Field(
        default=(2, 3, 4, 5, 6),
        description="Rango de k evaluado con K-means en la Tarea A.",
    )
    best_k: int | None = Field(
        default=None,
        ge=2,
        description="Valor de k elegido manualmente; si es None, se elige por silueta.",
    )
    cv_folds: int = Field(
        default=5,
        ge=2,
        description="Cantidad de folds estratificados dentro de train para CV.",
    )
    cost_scenarios: tuple[tuple[str, float, float], ...] = Field(
        default=ESCANER_COSTOS_DEFAULT,
        description="Escenarios de costo asimétrico (nombre, C_FN, C_FP).",
    )
    destino_graficos: str = Field(
        default="data/output",
        description="Carpeta donde se guardan los gráficos generados.",
    )
