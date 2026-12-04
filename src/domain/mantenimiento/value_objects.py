"""src/domain/mantenimiento/value_objects.py — Análisis de mantenimiento predictivo."""

from dataclasses import dataclass

NUMERICAS = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)
ENTRADAS = ("Type", *NUMERICAS)
ETIQUETA = "Machine failure"
SEMILLA = 42
COSTO_FN = 10
COSTO_FP = 1


@dataclass(frozen=True)
class Candidato:
    k: int
    inercia: float
    silueta: float


@dataclass(frozen=True)
class Grupo:
    numero: int
    filas: int
    fallas: float
    medias: dict[str, float]
    tipos: dict[str, float]


@dataclass(frozen=True)
class Agrupamiento:
    candidatos: list[Candidato]
    k_codo: int
    k_silueta: int
    grupos: list[Grupo]


@dataclass(frozen=True)
class Evaluacion:
    precision: float
    recall: float
    f1: float
    matriz: tuple[tuple[int, int], tuple[int, int]]
    costo: int


@dataclass(frozen=True)
class ResultadoModelo:
    nombre: str
    referencia: Evaluacion
    umbral: float | None
    costo_validacion: int | None
    ajustado: Evaluacion
