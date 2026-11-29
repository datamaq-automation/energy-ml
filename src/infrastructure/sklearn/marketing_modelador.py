"""src/infrastructure/sklearn/marketing_modelador.py — Implementa ModeladorCampana con pandas + sklearn.

Traduce las tablas de pandas a los value objects del dominio; el caso de uso
nunca ve un DataFrame. El split y los modelos entrenados se guardan por tabla
para no reentrenar en cada escenario económico.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.domain.marketing.value_objects import (
    REGRESION_CALIBRADA,
    REGRESION_LOGISTICA,
    DiagnosticoK,
    EscenarioCampana,
    MetricasModelo,
    PerfilSegmento,
    PuntoCampana,
)
from src.infrastructure.graficos.marketing import guardar_todos
from src.infrastructure.sklearn.marketing_campana import (
    curva_campana,
    probabilidades_fuera_de_muestra,
)
from src.infrastructure.sklearn.marketing_preparacion import (
    codificar_etiqueta,
    separar_train_test,
)
from src.infrastructure.sklearn.marketing_segmentacion import diagnosticar_k, perfilar_segmentos
from src.infrastructure.sklearn.marketing_supervisado import (
    entrenar_modelos,
    metricas_clase_si,
    probabilidades_test,
    tabla_calibracion,
)


@dataclass
class _Corrida:
    """Split, P(yes) de test por modelo y P(yes) fuera de muestra de train por modelo."""

    x_train: pd.DataFrame
    y_train: pd.Series
    y_test: np.ndarray
    probabilidades: dict[str, np.ndarray]
    fuera_de_muestra: dict[str, np.ndarray] = field(default_factory=dict)


class ModeladorCampanaSklearn:
    """Motor de las Tareas A, B y C sobre la tabla Bank Marketing."""

    def __init__(self) -> None:
        self._corridas: dict[int, _Corrida] = {}

    def contar_filas(self, crudo: pd.DataFrame) -> int:
        """Cantidad de clientes cargados."""
        return len(crudo)

    def tasa_general(self, crudo: pd.DataFrame) -> float:
        """Proporción de clientes que aceptaron."""
        return float(codificar_etiqueta(crudo).mean())

    def diagnosticar_k(self, crudo: pd.DataFrame) -> list[DiagnosticoK]:
        """Inercia y silueta de K-means para k en [K_MIN, K_MAX]."""
        return diagnosticar_k(crudo)

    def perfilar_segmentos(self, crudo: pd.DataFrame, k: int) -> list[PerfilSegmento]:
        """Segmenta con k grupos; tamaño, tasa con IC y perfil de cada uno."""
        return perfilar_segmentos(crudo, k)

    def evaluar_modelos(self, crudo: pd.DataFrame) -> list[MetricasModelo]:
        """Métricas sobre test de la línea base y de cada modelo entrenado con train."""
        corrida = self._corrida(crudo)
        return [
            metricas_clase_si(nombre, corrida.y_test, probabilidad)
            for nombre, probabilidad in corrida.probabilidades.items()
        ]

    def curva_validacion(
        self, crudo: pd.DataFrame, modelo: str, costo: float, beneficio: float
    ) -> list[PuntoCampana]:
        """Curva con P(yes) fuera de muestra de train: sirve para elegir el % sin mirar test."""
        corrida = self._corrida(crudo)
        if modelo not in corrida.fuera_de_muestra:
            corrida.fuera_de_muestra[modelo] = probabilidades_fuera_de_muestra(
                modelo, corrida.x_train, corrida.y_train
            )
        y_train = np.asarray(corrida.y_train, dtype=int)
        return curva_campana(y_train, corrida.fuera_de_muestra[modelo], costo, beneficio, 1)

    def curva_test(
        self, crudo: pd.DataFrame, modelo: str, costo: float, beneficio: float
    ) -> list[PuntoCampana]:
        """Curva sobre test, frente a llamar al azar."""
        corrida = self._corrida(crudo)
        return curva_campana(corrida.y_test, corrida.probabilidades[modelo], costo, beneficio)

    def graficar(
        self,
        crudo: pd.DataFrame,
        diagnosticos: list[DiagnosticoK],
        escenarios: list[EscenarioCampana],
        modelo: str,
        destino: str,
    ) -> list[str]:
        """Codo/silueta, matriz de confusión, calibración y curvas de campaña."""
        corrida = self._corrida(crudo)
        metricas = metricas_clase_si(modelo, corrida.y_test, corrida.probabilidades[modelo])
        m = metricas.matriz
        matriz = np.array(
            [
                [m.verdaderos_negativos, m.falsos_positivos],
                [m.falsos_negativos, m.verdaderos_positivos],
            ]
        )
        calibracion = {
            nombre: tabla_calibracion(corrida.y_test, corrida.probabilidades[nombre])
            for nombre in dict.fromkeys([REGRESION_LOGISTICA, REGRESION_CALIBRADA, modelo])
        }
        return guardar_todos(diagnosticos, escenarios, matriz, modelo, calibracion, Path(destino))

    def _corrida(self, crudo: pd.DataFrame) -> _Corrida:
        """Split estratificado y modelos entrenados con train, una sola vez por tabla."""
        clave = id(crudo)
        if clave not in self._corridas:
            x_train, x_test, y_train, y_test = separar_train_test(crudo)
            modelos: dict[str, Any] = entrenar_modelos(x_train, y_train)
            self._corridas[clave] = _Corrida(
                x_train=x_train,
                y_train=y_train,
                y_test=np.asarray(y_test, dtype=int),
                probabilidades=probabilidades_test(modelos, x_test, float(y_train.mean())),
            )
        return self._corridas[clave]
