"""tests/unit/mantenimiento/test_caso_de_uso.py — Caso de uso de mantenimiento con dobles."""

from __future__ import annotations

from datetime import datetime

import pytest
from pydantic import ValidationError

from src.adapters.mantenimiento.controllers.fallas_controller import FallasController
from src.adapters.mantenimiento.presenters.fallas_presenter import FallasPresenter
from src.application.mantenimiento.dtos.analizar_fallas_request import AnalizarFallasRequest
from src.application.mantenimiento.use_cases.analizar_fallas import AnalizarFallasUseCase
from src.domain.mantenimiento.repositories import ModeladorFallas, RepositorioMaquinas
from src.domain.mantenimiento.value_objects import (
    ClusterProfile,
    CostResult,
    ErrorCosts,
    KMetrics,
    ModelMetrics,
)


class RepositorioFalso(RepositorioMaquinas):
    def cargar(self) -> list[int]:
        return [0, 1, 0, 0]


class ModeladorFalso(ModeladorFallas):
    def __init__(self) -> None:
        self.costos_usados: list[ErrorCosts] = []

    def contar_filas(self, datos: list[int]) -> int:
        return len(datos)

    def agrupar(self, datos: list[int], best_k: int) -> tuple[list[KMetrics], list[ClusterProfile]]:
        metricas = [KMetrics(2, 100.0, 0.30), KMetrics(3, 80.0, 0.35)]
        return metricas, [ClusterProfile(0, 4, 0.25, {"Torque [Nm]": 40.0})]

    def clasificar(self, datos: list[int]) -> dict[str, ModelMetrics]:
        return {
            "baseline": ModelMetrics(0.75, 0.0, 0.0, 0.0, 3, 0, 1, 0),
            "forest": ModelMetrics(1.0, 1.0, 1.0, 1.0, 3, 0, 0, 1),
        }

    def analizar_costos(self, datos: list[int], costos: ErrorCosts) -> dict[str, CostResult]:
        self.costos_usados.append(costos)
        return {
            "baseline": CostResult(100.0, None, 100.0, 1, 0),
            "forest": CostResult(10.0, 0.24, 0.0, 0, 0),
        }

    def graficar_codo(self, metricas: list[KMetrics], destino: str) -> str:
        return f"{destino}/codo.png"

    def graficar_matriz(self, datos: list[int], costos: ErrorCosts, destino: str) -> str:
        return f"{destino}/matriz.png"


def test_caso_de_uso_corre_las_tres_tareas_en_orden() -> None:
    modelador = ModeladorFalso()
    respuesta = AnalizarFallasUseCase(RepositorioFalso(), modelador).execute(
        AnalizarFallasRequest(id_informe="corrida-1", best_k=3, destino_graficos="salida")
    )

    assert respuesta.id_informe == "corrida-1"
    assert respuesta.maquinas == 4
    assert [m.k for m in respuesta.metricas_k] == [2, 3]
    assert respuesta.mejor_modelo == "forest"
    assert respuesta.modelos[-1].confusion_matrix == [[3, 0], [0, 1]]
    assert respuesta.graficos == ["salida/codo.png", "salida/matriz.png"]
    assert modelador.costos_usados == [ErrorCosts(100.0, 10.0)]
    assert [e.split(":")[0] for e in respuesta.eventos] == ["Tarea A", "Tarea B", "Tarea C"]


def test_request_rechaza_id_vacio() -> None:
    with pytest.raises(ValidationError):
        AnalizarFallasRequest(id_informe="")


def test_controlador_arma_el_request_y_presenta() -> None:
    controlador = FallasController(
        AnalizarFallasUseCase(RepositorioFalso(), ModeladorFalso()), FallasPresenter()
    )
    respuesta, lineas = controlador.analizar(3, 100.0, 10.0, "salida", datetime(2026, 12, 4, 9, 0))
    assert respuesta.id_informe == "fallas-20261204T090000"
    assert "Mejor modelo: forest" in lineas
