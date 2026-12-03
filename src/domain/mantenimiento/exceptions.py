"""src/domain/mantenimiento/exceptions.py — Análisis de mantenimiento predictivo."""


class DatosInvalidosError(ValueError):
    """El CSV no permite realizar el análisis."""

    @classmethod
    def columnas_faltantes(cls, columnas: set[str]) -> "DatosInvalidosError":
        return cls(f"Faltan columnas requeridas: {', '.join(sorted(columnas))}.")

    @classmethod
    def valores_invalidos(cls, columna: str) -> "DatosInvalidosError":
        return cls(f"Hay valores inválidos o vacíos en {columna}.")

    @classmethod
    def muestra_insuficiente(cls) -> "DatosInvalidosError":
        return cls("Se necesitan al menos 10 filas de cada clase para el análisis.")
