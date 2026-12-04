"""src/domain/mantenimiento/value_objects.py — Columnas del dataset AI4I 2020 y supuesto de costos de errores."""

from __future__ import annotations

from dataclasses import dataclass

TARGET_COLUMN: str = "Machine failure"

FORBIDDEN_COLUMNS: tuple[str, ...] = (
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
    "UDI",
    "Product ID",
)

NUMERIC_FEATURES: tuple[str, ...] = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)

CATEGORICAL_FEATURES: tuple[str, ...] = ("Type",)


@dataclass(frozen=True)
class ErrorCosts:
    """Costo hipotético de cada error: falla no detectada (FN) y revisión innecesaria (FP)."""

    false_negative: float
    false_positive: float

    def __post_init__(self) -> None:
        if self.false_negative < 0 or self.false_positive < 0:
            raise ValueError("Los costos no pueden ser negativos")


DEFAULT_COSTS: ErrorCosts = ErrorCosts(false_negative=100.0, false_positive=10.0)
