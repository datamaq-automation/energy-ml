"""src/domain/ventas/services.py — Reglas puras: sin fuga de datos, k válido y errores MAE/RMSE."""

from __future__ import annotations

from collections import defaultdict

from src.domain.ventas.exceptions import (
    FugaDeDatosError,
    KFueraDeRangoError,
    LargosInvalidosError,
    SinResultadosError,
)
from src.domain.ventas.value_objects import (
    COLUMNAS_PROHIBIDAS,
    ErrorGrupo,
    ErrorMetodo,
    Pronosticos,
    Serie,
)


def validar_sin_fuga(pistas: tuple[str, ...] | list[str]) -> None:
    """Falla si alguna pista usa la venta del mismo día que se quiere pronosticar."""
    filtradas = [p for p in pistas if p in COLUMNAS_PROHIBIDAS]
    if filtradas:
        raise FugaDeDatosError(filtradas)


def validar_k(k_elegido: int, valores_k: tuple[int, ...]) -> None:
    """Falla si el k elegido no está entre los que se evalúan con codo y silueta."""
    if k_elegido not in valores_k:
        raise KFueraDeRangoError(k_elegido, valores_k)


def calcular_mae(reales: tuple[float, ...], predichos: tuple[float, ...]) -> float:
    """Error absoluto medio: en promedio, cuántas unidades se equivoca."""
    _validar_largos(reales, predichos)
    return sum(abs(r - p) for r, p in zip(reales, predichos, strict=True)) / len(reales)


def calcular_rmse(reales: tuple[float, ...], predichos: tuple[float, ...]) -> float:
    """Raíz del error cuadrático medio: castiga más los errores grandes."""
    _validar_largos(reales, predichos)
    suma = sum((r - p) ** 2 for r, p in zip(reales, predichos, strict=True))
    return (suma / len(reales)) ** 0.5


def _validar_largos(reales: tuple[float, ...], predichos: tuple[float, ...]) -> None:
    """Exige dos listas no vacías y del mismo largo."""
    if not reales or len(reales) != len(predichos):
        raise LargosInvalidosError("Se necesitan reales y predichos no vacíos y del mismo largo.")


def errores_por_metodo(pronosticos: Pronosticos) -> list[ErrorMetodo]:
    """Tarea B: MAE y RMSE de cada método sobre todo el examen."""
    return [
        ErrorMetodo(
            metodo=metodo,
            mae=calcular_mae(pronosticos.reales, predichos),
            rmse=calcular_rmse(pronosticos.reales, predichos),
        )
        for metodo, predichos in pronosticos.por_metodo.items()
    ]


def errores_por_grupo(
    pronosticos: Pronosticos, grupo_por_serie: dict[Serie, int]
) -> list[ErrorGrupo]:
    """Tarea C: MAE de cada método separado por el grupo (Tarea A) de cada serie."""
    filas_por_grupo: dict[int, list[int]] = defaultdict(list)
    for fila, serie in enumerate(pronosticos.series):
        filas_por_grupo[grupo_por_serie[serie]].append(fila)

    errores: list[ErrorGrupo] = []
    for grupo in sorted(filas_por_grupo):
        filas = filas_por_grupo[grupo]
        reales = tuple(pronosticos.reales[f] for f in filas)
        for metodo, predichos in pronosticos.por_metodo.items():
            errores.append(
                ErrorGrupo(
                    grupo=grupo,
                    metodo=metodo,
                    mae=calcular_mae(reales, tuple(predichos[f] for f in filas)),
                    venta_media=sum(reales) / len(reales),
                )
            )
    return errores


def elegir_mejor_metodo(errores: list[ErrorMetodo]) -> ErrorMetodo:
    """Método con menor MAE en todo el examen (ante empate, el primero listado)."""
    if not errores:
        raise SinResultadosError("No hay errores por método para comparar.")
    return min(errores, key=lambda error: error.mae)
