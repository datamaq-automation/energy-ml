"""tests/unit/mantenimiento/test_caso_de_uso.py — Caso de uso, controlador y presentador con dobles."""

from __future__ import annotations

from datetime import datetime

import pytest

from src.adapters.mantenimiento.controllers.fallas_controller import FallasController
from src.adapters.mantenimiento.gateways.telemetria_csv_gateway import TelemetriaCsvGateway
from src.adapters.mantenimiento.presenters.fallas_presenter import FallasPresenter
from src.application.mantenimiento.use_cases.predecir_fallas import PredecirFallasUseCase
from src.domain.mantenimiento.entities import InformeMantenimiento
from src.domain.mantenimiento.exceptions import FugaDeDatosError, SinResultadosError
from src.domain.mantenimiento.repositories import ModeladorFallas, RepositorioTelemetria
from src.domain.mantenimiento.services import validate_no_data_leakage
from src.domain.mantenimiento.value_objects import (
    ClusterMetric,
    ClusterProfile,
    SupervisedModelMetrics,
    ThresholdCost,
)

MATRIZ = ((180, 5), (2, 13))


class RepositorioFalso(RepositorioTelemetria):
    def cargar(self) -> list[int]:
        return [0, 1, 1, 0]


class ModeladorFalso(ModeladorFallas):
    def __init__(self) -> None:
        self.graficados: list[str] = []

    def contar_filas(self, datos: list[int]) -> int:
        return len(datos)

    def agrupar(
        self, datos: list[int], best_k: int
    ) -> tuple[list[ClusterMetric], list[ClusterProfile]]:
        metricas = [ClusterMetric(k, 100.0 / k, 0.3) for k in (2, 3)]
        perfil = ClusterProfile(0, 4, 300.0, 310.0, 1500.0, 40.0, 100.0, 0.5, "normal")
        return metricas, [perfil]

    def clasificar(self, datos: list[int]) -> list[SupervisedModelMetrics]:
        return [
            SupervisedModelMetrics("Baseline (siempre 0)", 0.97, 0.0, 0.0, 0.0, MATRIZ),
            SupervisedModelMetrics("LogisticRegression", 0.90, 0.72, 0.87, 0.79, MATRIZ),
            SupervisedModelMetrics("RandomForest", 0.93, 0.80, 0.90, 0.85, MATRIZ),
        ]

    def optimizar_umbral(self, datos: list[int]) -> list[ThresholdCost]:
        return [
            ThresholdCost("RandomForest", 0.3, 10, 1, 2000, MATRIZ),
            ThresholdCost("RandomForest", 0.5, 5, 2, 2500, MATRIZ),
        ]

    def graficar_codo(self, metricas: list[ClusterMetric], best_k: int, destino: str) -> str:
        self.graficados.append(f"codo-k{best_k}")
        return f"{destino}/codo_silueta.png"

    def graficar_matriz(self, modelo: SupervisedModelMetrics, destino: str) -> str:
        self.graficados.append(modelo.model_name)
        return f"{destino}/matriz.png"

    def graficar_costo_por_umbral(self, costos: list[ThresholdCost], destino: str) -> str:
        self.graficados.append("costo_umbral")
        return f"{destino}/costo_umbral.png"


def test_controlador_corre_las_tres_tareas_en_orden() -> None:
    modelador = ModeladorFalso()
    controlador = FallasController(
        PredecirFallasUseCase(RepositorioFalso(), modelador), FallasPresenter()
    )

    respuesta, lineas = controlador.analizar(3, "salida", datetime(2026, 11, 25, 9, 0))

    assert respuesta.id_informe == "mantenimiento-20261125T090000"
    assert respuesta.registros == 4
    assert respuesta.ks_evaluados == [2, 3]
    assert respuesta.graficos == [
        "salida/codo_silueta.png",
        "salida/matriz.png",
        "salida/costo_umbral.png",
    ]
    assert respuesta.modelos[-1].recall > 0.0
    assert respuesta.umbral_optimo == 0.3
    assert respuesta.costo_optimo == 2000
    assert [e.split(" — ")[0] for e in respuesta.eventos] == ["Tarea A", "Tarea B", "Tarea C"]


def test_reglas_de_dominio() -> None:
    with pytest.raises(FugaDeDatosError, match="Data leakage detectado"):
        validate_no_data_leakage(["Torque [Nm]", "TWF"])
    with pytest.raises(SinResultadosError):
        _ = InformeMantenimiento(id="vacío", registros=0).mejor_modelo


def test_columnas_prohibidas_no_pasan_validacion() -> None:
    prohibidas = ["TWF", "HDF", "PWF", "OSF", "RNF", "UDI", "Product ID", "Machine failure"]
    for col in prohibidas:
        with pytest.raises(FugaDeDatosError):
            validate_no_data_leakage([col])


def test_columnas_permitidas_pasan_validacion() -> None:
    permitidas = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Type",
    ]
    validate_no_data_leakage(permitidas)


def test_gateway_esta_registrado() -> None:
    assert TelemetriaCsvGateway is not None


def test_cli_importable() -> None:
    from src.infrastructure.cli.analizar_mantenimiento import main as cli_main

    assert callable(cli_main)
