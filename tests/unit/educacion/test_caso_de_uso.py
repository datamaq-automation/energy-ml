"""tests/unit/educacion/test_caso_de_uso.py — Pruebas unitarias para el caso de uso y adaptadores de educación."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.adapters.educacion.controllers.escuelas_controller import EscuelasController
from src.adapters.educacion.gateways.escuelas_csv_gateway import EscuelasCsvGateway
from src.adapters.educacion.presenters.escuelas_presenter import EscuelasPresenter
from src.application.educacion.dtos.priorizar_escuelas_request import PriorizarEscuelasRequest
from src.application.educacion.use_cases.priorizar_escuelas import PriorizarEscuelasUseCase
from src.domain.educacion.entities import Escuela
from src.domain.educacion.repositories import EvaluadorTerritorialEducativo
from src.domain.educacion.value_objects import FiltroTerritorial, IndicadorEducativo


class EvaluadorFalso(EvaluadorTerritorialEducativo[Path]):
    def extraer_escuelas(self, datos: Path, filtro: FiltroTerritorial) -> list[Escuela]:
        return [
            Escuela(
                cue="999999990",
                nombre="Escuela Test",
                departamento=filtro.departamento,
                matricula=200,
                indicadores=[IndicadorEducativo(nombre="Deserción", valor=60.0, peso=1.0)],
            )
        ]

    def evaluar_departamento(self, datos: Path, departamento: str) -> list[Any]:
        return []


def test_priorizar_escuelas_use_case() -> None:
    gateway = EscuelasCsvGateway(Path("data/educacion.csv"))
    evaluador = EvaluadorFalso()
    use_case = PriorizarEscuelasUseCase(gateway, evaluador)
    controller = EscuelasController(use_case, EscuelasPresenter())

    response, lines = controller.priorizar(
        id_informe="educacion-001",
        departamento="Tigre",
        nivel_socioeconomico="Medio",
        matricula_minima=50,
        guardar_resultados=True,
    )

    assert response.id_informe == "educacion-001"
    assert response.total_escuelas == 1
    assert response.departamento == "Tigre"
    assert response.escuelas[0].cue == "999999990"
    assert response.escuelas[0].puntaje_total == 60.0
    assert response.escuelas[0].nivel_prioridad == "Alta"
    assert len(lines) >= 3
