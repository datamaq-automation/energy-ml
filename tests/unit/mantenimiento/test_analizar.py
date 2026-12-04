"""tests/unit/mantenimiento/test_analizar.py — Análisis de mantenimiento predictivo."""

from pathlib import Path

import pandas as pd
import pytest

from src.adapters.mantenimiento.gateways.telemetria_csv import TelemetriaCsvGateway
from src.application.mantenimiento.dtos.analizar_request import AnalizarMantenimientoRequest
from src.application.mantenimiento.use_cases.analizar import AnalizarMantenimientoUseCase
from src.domain.mantenimiento.exceptions import DatosInvalidosError
from src.domain.mantenimiento.services import costo_errores, umbral_minimo
from src.domain.mantenimiento.value_objects import ENTRADAS, ETIQUETA, NUMERICAS
from src.infrastructure.cli.analizar_mantenimiento import AnalizadorSklearn
from src.infrastructure.sklearn.mantenimiento_grupos import agrupar


def _datos() -> pd.DataFrame:
    filas = range(60)
    datos = pd.DataFrame(
        {columna: [i * (j + 1) for i in filas] for j, columna in enumerate(NUMERICAS)}
    )
    datos["Type"] = ["L", "M", "H"] * 20
    datos[ETIQUETA] = [int(i >= 45) for i in filas]
    for columna in ("UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"):
        datos[columna] = datos[ETIQUETA]
    return datos


def test_analiza_csv_y_excluye_columnas_prohibidas(tmp_path: Path) -> None:
    ruta = tmp_path / "ai4i2020.csv"
    _datos().to_csv(ruta, index=False)
    repositorio = TelemetriaCsvGateway(ruta)
    assert set(repositorio.cargar()) == {*ENTRADAS, ETIQUETA}

    caso = AnalizarMantenimientoUseCase(repositorio, AnalizadorSklearn())
    resultado = caso.execute(AnalizarMantenimientoRequest(id_informe="prueba"))
    assert [c.k for c in resultado.agrupamiento.candidatos] == list(range(2, 7))
    assert sum(g.filas for g in resultado.agrupamiento.grupos) == 60
    base, logistica, bosque = resultado.modelos
    assert base.referencia.matriz == ((9, 0), (3, 0))
    assert base.referencia.costo == 30
    assert base.umbral is None
    for modelo in (logistica, bosque):
        assert modelo.umbral is not None
        (_, fp), (fn, _) = modelo.ajustado.matriz
        assert modelo.ajustado.costo == costo_errores(fn, fp)


def test_etiqueta_solo_se_usa_para_describir_grupos() -> None:
    datos = _datos()
    original = agrupar(datos)
    invertido = agrupar(datos.assign(**{ETIQUETA: 1 - datos[ETIQUETA]}))
    assert original.candidatos == invertido.candidatos
    for antes, despues in zip(original.grupos, invertido.grupos, strict=True):
        assert antes.medias == despues.medias
        assert antes.fallas + despues.fallas == pytest.approx(1)


def test_gateway_rechaza_etiqueta_invalida(tmp_path: Path) -> None:
    ruta = tmp_path / "ai4i2020.csv"
    datos = _datos()
    datos.loc[0, ETIQUETA] = 2
    datos.to_csv(ruta, index=False)
    with pytest.raises(DatosInvalidosError, match="Machine failure"):
        TelemetriaCsvGateway(ruta).cargar()


def test_umbral_considera_costos_y_puntajes_empatados() -> None:
    assert umbral_minimo([1, 0, 0], [0.25, 0.25, 0.1]) == (0.25, 1)
    umbral, costo = umbral_minimo([0], [1.0])
    assert umbral > 1
    assert costo == 0
