"""src/application/ventas/dtos/analizar_ventas_response.py — Salida del caso de uso."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class MetricaGruposDTO(BaseModel):
    """Inercia (codo) y silueta para un k de la Tarea A."""

    model_config = ConfigDict(frozen=True)

    k: int
    inercia: float
    silueta: float


class PerfilGrupoDTO(BaseModel):
    """Un grupo de la Tarea A: cuántas series tiene y cuánto venden por día."""

    model_config = ConfigDict(frozen=True)

    grupo: int
    cantidad_series: int
    venta_media: float


class PronosticosDTO(BaseModel):
    """Ventas reales del examen y el pronóstico de cada método, fila por fila (Tarea B)."""

    model_config = ConfigDict(frozen=True)

    series: list[tuple[int, int]]
    fechas: list[str]
    reales: list[float]
    por_metodo: dict[str, list[float]]


class ErrorMetodoDTO(BaseModel):
    """MAE y RMSE de un método en todo el examen (Tarea B)."""

    model_config = ConfigDict(frozen=True)

    metodo: str
    mae: float
    rmse: float


class ErrorGrupoDTO(BaseModel):
    """MAE de un método dentro de un grupo de series (Tarea C)."""

    model_config = ConfigDict(frozen=True)

    grupo: int
    metodo: str
    mae: float
    venta_media: float
    error_relativo: float


class AnalizarVentasResponse(BaseModel):
    """Resultados de las Tareas A, B y C listos para presentar y graficar."""

    model_config = ConfigDict(frozen=True)

    id_informe: str
    metricas: list[MetricaGruposDTO]
    perfiles: list[PerfilGrupoDTO]
    grupo_por_serie: dict[tuple[int, int], int]
    pronosticos: PronosticosDTO
    por_metodo: list[ErrorMetodoDTO]
    por_grupo: list[ErrorGrupoDTO]
    eventos: list[str]
