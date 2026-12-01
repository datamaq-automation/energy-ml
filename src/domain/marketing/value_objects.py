"""src/domain/marketing/value_objects.py — Vocabulario y resultados inmutables del caso de campaña."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

COLUMNA_ETIQUETA = "y"
# Nunca entran como entrada: duration se conoce recién al terminar la llamada; y es la etiqueta.
COLUMNAS_PROHIBIDAS = ("duration", "y")

# Variables permitidas por el issue #3: se conocen antes de llamar al cliente.
COLUMNAS_NUMERICAS: list[str] = ["age", "balance", "day", "campaign", "pdays"]
COLUMNAS_CATEGORICAS: list[str] = [
    "job",
    "marital",
    "education",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
]
COLUMNAS_FEATURES: list[str] = COLUMNAS_NUMERICAS + COLUMNAS_CATEGORICAS

# Tarea A: perfil del cliente (sin etiqueta).
SEGMENTO_NUMERICAS: list[str] = ["age", "balance"]
SEGMENTO_CATEGORICAS: list[str] = ["job", "education"]
K_MIN = 2
K_MAX = 6
MUESTRA_SILUETA = 5000
Z_95 = 1.96

# Tarea B.
SEMILLA = 42
PROPORCION_TEST = 0.2
PROFUNDIDADES_ARBOL = [3, 4, 5, 6]
LINEA_BASE = "linea_base"
REGRESION_LOGISTICA = "regresion_logistica"
REGRESION_CALIBRADA = "regresion_logistica_calibrada"
# Ni la línea base ni la versión calibrada compiten: la calibración no cambia el orden.
MODELOS_NO_CANDIDATOS = (LINEA_BASE, REGRESION_CALIBRADA)

# Tarea C. Supuestos de clase, no datos del banco (u.m. = unidades monetarias).
COSTO_LLAMADA = 5.0
BENEFICIO_ACEPTACION = 60.0
ESCENARIOS_BENEFICIO = (30.0, BENEFICIO_ACEPTACION, 120.0)
PORCENTAJES_LLAMADOS: tuple[float, ...] = tuple(round(paso / 20, 2) for paso in range(1, 21))
PORCENTAJES_REPORTE = (0.2, 0.4, 1.0)
SIMULACIONES_AZAR = 100


class ComparacionTasa(str, Enum):
    """Cómo se ubica la tasa de un segmento frente a la tasa general, según su IC 95 %."""

    MAYOR = "mayor"
    MENOR = "menor"
    SIN_DIFERENCIA = "sin diferencia clara"


@dataclass(frozen=True)
class DiagnosticoK:
    """Inercia (codo) y silueta de K-means para un valor de k."""

    k: int
    inercia: float
    silueta: float


@dataclass(frozen=True)
class PerfilSegmento:
    """Perfil de un segmento, su tamaño y su tasa de aceptación con IC 95 % (Wilson)."""

    segmento: int
    clientes: int
    proporcion: float
    aceptaciones: int
    tasa: float
    ic_inferior: float
    ic_superior: float
    comparacion: ComparacionTasa
    edad_mediana: float
    saldo_mediano: float
    empleo_principal: str
    educacion_principal: str


@dataclass(frozen=True)
class MatrizConfusion:
    """Matriz 2x2 sobre las clases 0 (no acepta) y 1 (acepta), con umbral 0,5."""

    verdaderos_negativos: int
    falsos_positivos: int
    falsos_negativos: int
    verdaderos_positivos: int


@dataclass(frozen=True)
class MetricasModelo:
    """Métricas de la clase "yes" de un modelo sobre test."""

    modelo: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    pr_auc: float
    brier: float
    matriz: MatrizConfusion


@dataclass(frozen=True)
class PuntoCampana:
    """Resultado de llamar al `porcentaje` superior según el modelo, frente a llamar al azar."""

    porcentaje: float
    llamadas: int
    aceptaciones_modelo: float
    captura_modelo: float
    beneficio_modelo: float
    aceptaciones_azar: float
    beneficio_azar: float


@dataclass(frozen=True)
class EscenarioCampana:
    """Curva de test para un beneficio supuesto y el porcentaje elegido sin mirar test."""

    beneficio_aceptacion: float
    costo_llamada: float
    porcentaje_elegido: float
    puntos: tuple[PuntoCampana, ...]
