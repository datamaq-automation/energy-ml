"""src/application/ventas/dtos/analizar_ventas_request.py — Entrada del caso de uso."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from src.domain.ventas.value_objects import FECHA_CORTE, K_ELEGIDO, PISTAS, VALORES_K


class AnalizarVentasRequest(BaseModel):
    """Parámetros de la corrida: k a usar, k evaluados, pistas y fecha de corte del examen."""

    model_config = ConfigDict(frozen=True)

    id_informe: str = Field(min_length=1, description="Identidad de la corrida del análisis.")
    k_elegido: int = Field(default=K_ELEGIDO, description="Cantidad de grupos (Tarea A).")
    valores_k: tuple[int, ...] = Field(default=VALORES_K, description="k evaluados (codo).")
    pistas: tuple[str, ...] = Field(default=PISTAS, description="Pistas del pronóstico.")
    fecha_corte: str = Field(default=FECHA_CORTE, description="Primer día del examen.")
