"""tests/unit/mantenimiento/test_entidad.py — Informe, eventos y errores del dominio de mantenimiento."""

import pytest

from src.domain.mantenimiento.entities import InformeMantenimiento
from src.domain.mantenimiento.events import Tarea
from src.domain.mantenimiento.exceptions import FugaDeDatosError, SinResultadosError
from src.domain.mantenimiento.services import validate_no_data_leakage
from src.domain.mantenimiento.value_objects import (
    ClusterProfile,
    CostResult,
    KMetrics,
    ModelMetrics,
)


def _costos() -> dict[str, CostResult]:
    return {
        "baseline": CostResult(6800.0, None, 6800.0, 68, 0),
        "logistic": CostResult(4590.0, 0.69, 3220.0, 17, 152),
        "forest": CostResult(2580.0, 0.24, 1650.0, 9, 75),
    }


def test_informe_registra_las_tres_tareas_en_orden() -> None:
    informe = InformeMantenimiento(id="corrida-1", maquinas=10)
    informe.registrar_agrupamiento(
        [KMetrics(2, 10.0, 0.3)], [ClusterProfile(0, 10, 0.05, {"Torque [Nm]": 40.0})]
    )
    informe.registrar_clasificacion({"forest": ModelMetrics(0.9, 0.7, 0.6, 0.65, 90, 5, 2, 3)})
    informe.registrar_costos(_costos())
    assert [evento.tarea for evento in informe.eventos] == [Tarea.A, Tarea.B, Tarea.C]


def test_mejor_modelo_ignora_la_linea_base() -> None:
    informe = InformeMantenimiento(id="corrida-2", maquinas=10)
    informe.registrar_costos(_costos())
    assert informe.mejor_modelo == "forest"


def test_mejor_modelo_sin_costos_falla() -> None:
    with pytest.raises(SinResultadosError):
        _ = InformeMantenimiento(id="vacío", maquinas=0).mejor_modelo


def test_fuga_de_datos_es_un_value_error_con_las_columnas() -> None:
    with pytest.raises(FugaDeDatosError) as error:
        validate_no_data_leakage(["Torque [Nm]", "TWF"])
    assert isinstance(error.value, ValueError)
    assert error.value.columnas == ["TWF"]
