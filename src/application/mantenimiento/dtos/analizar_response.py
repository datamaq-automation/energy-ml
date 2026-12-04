"""src/application/mantenimiento/dtos/analizar_response.py — Análisis de mantenimiento predictivo."""

from pydantic import BaseModel, ConfigDict

from src.domain.mantenimiento.value_objects import Agrupamiento, ResultadoModelo


class AnalizarMantenimientoResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    id_informe: str
    agrupamiento: Agrupamiento
    modelos: list[ResultadoModelo]
    costo_falso_negativo: int
    costo_falso_positivo: int
    etapas: list[str]
