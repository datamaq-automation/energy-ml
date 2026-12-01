"""tests/integration/test_educacion_evaluador.py — Pruebas de integración para EducacionEvaluadorSklearn."""

from __future__ import annotations

import pandas as pd
import pytest

from src.domain.educacion.value_objects import FiltroTerritorial
from src.infrastructure.sklearn.educacion_evaluador import EducacionEvaluadorSklearn


def test_educacion_evaluador_sklearn() -> None:
    data = pd.DataFrame(
        {
            "cue": ["123456780", "876543210", "111111110"],
            "nombre": ["Escuela A", "Escuela B", "Escuela C"],
            "departamento": ["Tigre", "Tigre", "San Fernando"],
            "matricula": [120, 80, 200],
            "nivel_socioeconomico": ["Bajo", "Medio", "Bajo"],
            "desercion": [15.5, 5.0, 20.0],
            "repitencia": [10.0, 2.0, 12.0],
        }
    )

    evaluador = EducacionEvaluadorSklearn()
    filtro = FiltroTerritorial(departamento="Tigre", nivel_socioeconomico="Todos", matricula_minima=50)

    escuelas = evaluador.extraer_escuelas(data, filtro)
    assert len(escuelas) == 2
    assert escuelas[0].cue == "123456780"
    assert escuelas[0].nombre == "Escuela A"
    assert len(escuelas[0].indicadores) == 2
    assert escuelas[0].puntaje_total > 0.0

    puntajes = evaluador.evaluar_departamento(data, "Tigre")
    assert len(puntajes) == 2
    assert puntajes[0].puntaje_total == escuelas[0].puntaje_total
