"""src/domain/ventas/value_objects.py — Vocabulario y resultados inmutables del pronóstico de ventas."""

from __future__ import annotations

from dataclasses import dataclass

COLUMNAS_VENTAS: tuple[str, ...] = ("date", "store", "item", "sales")
OBJETIVO: str = "sales"

# Pistas del pronóstico: solo información que ya se conoce el día anterior.
PISTAS: tuple[str, ...] = ("ayer", "semana_pasada", "dia", "mes")
COLUMNAS_PROHIBIDAS: tuple[str, ...] = (OBJETIVO,)

# Split temporal: se aprende con 2013-2016 y se evalúa con 2017.
FECHA_CORTE: str = "2017-01-01"

VALORES_K: tuple[int, ...] = (2, 3, 4, 5, 6)
K_ELEGIDO: int = 3

METODOS: tuple[str, ...] = ("ayer", "lineal", "bosque")

Serie = tuple[int, int]  # (tienda, producto)


@dataclass(frozen=True)
class MetricaGrupos:
    """Inercia (codo) y silueta de K-means para una cantidad de grupos k."""

    k: int
    inercia: float
    silueta: float


@dataclass(frozen=True)
class PerfilGrupo:
    """Resumen de un grupo de series: cuántas son y cuánto venden por día."""

    grupo: int
    cantidad_series: int
    venta_media: float


@dataclass(frozen=True)
class Agrupamiento:
    """Resultado de la Tarea A: métricas por k, perfiles y grupo de cada serie."""

    metricas: tuple[MetricaGrupos, ...]
    perfiles: tuple[PerfilGrupo, ...]
    grupo_por_serie: dict[Serie, int]


@dataclass(frozen=True)
class Pronosticos:
    """Ventas reales del examen y el pronóstico de cada método, fila por fila."""

    series: tuple[Serie, ...]
    fechas: tuple[str, ...]
    reales: tuple[float, ...]
    por_metodo: dict[str, tuple[float, ...]]


@dataclass(frozen=True)
class ErrorMetodo:
    """Error de un método en el examen (Tarea B)."""

    metodo: str
    mae: float
    rmse: float


@dataclass(frozen=True)
class ErrorGrupo:
    """Error de un método dentro de un grupo de series (Tarea C)."""

    grupo: int
    metodo: str
    mae: float
    venta_media: float

    @property
    def error_relativo(self) -> float:
        """MAE dividido la venta media del grupo (0.10 = se equivoca un 10%)."""
        return self.mae / self.venta_media if self.venta_media else 0.0
