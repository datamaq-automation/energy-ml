"""tests/unit/marketing/test_pipeline_sklearn.py — Gateway, modelador sklearn y CLI con datos sintéticos."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.adapters.marketing.gateways.bank_marketing_uci_gateway import BankMarketingUciGateway
from src.domain.marketing.exceptions import ColumnasFaltantesError
from src.domain.marketing.value_objects import COLUMNAS_PROHIBIDAS, PORCENTAJES_LLAMADOS
from src.infrastructure.cli.analizar_marketing import ejecutar_tareas
from src.infrastructure.sklearn.marketing_campana import curva_campana, fabrica_modelo
from src.infrastructure.sklearn.marketing_preparacion import (
    codificar_etiqueta,
    separar_train_test,
)


def _clientes(n: int = 400, semilla: int = 42) -> pd.DataFrame:
    """Tabla con las columnas de Bank Marketing y una etiqueta que depende del saldo."""
    rng = np.random.default_rng(semilla)
    saldo = rng.normal(1200, 900, size=n)
    exito_previo = rng.random(n) < 0.1
    logit = -2.2 + 0.0007 * saldo + 1.5 * exito_previo
    y = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "yes", "no")
    return pd.DataFrame(
        {
            "age": rng.integers(20, 70, n),
            "job": rng.choice(["admin.", "technician", "management", "blue-collar"], n),
            "marital": rng.choice(["married", "single"], n),
            "education": rng.choice(["primary", "secondary", "tertiary"], n),
            "default": "no",
            "balance": saldo,
            "housing": rng.choice(["yes", "no"], n),
            "loan": rng.choice(["yes", "no"], n),
            "contact": rng.choice(["cellular", "unknown"], n),
            "day": rng.integers(1, 29, n),
            "month": rng.choice(["may", "jun", "oct"], n),
            "duration": rng.integers(30, 900, n),
            "campaign": rng.integers(1, 6, n),
            "pdays": -1,
            "previous": 0,
            "poutcome": np.where(exito_previo, "success", "unknown"),
            "y": y,
        }
    )


def test_split_estratificado_sin_fuga() -> None:
    crudo = _clientes()
    x_train, x_test, y_train, y_test = separar_train_test(crudo)
    assert len(x_test) == 80
    for prohibida in COLUMNAS_PROHIBIDAS:
        assert prohibida not in x_train.columns and prohibida not in x_test.columns
    assert abs(y_test.mean() - y_train.mean()) < 0.02
    assert codificar_etiqueta(
        pd.DataFrame({"y": pd.Series([" YES", "no"], dtype="string")})
    ).tolist() == [1, 0]
    with pytest.raises(ValueError):
        codificar_etiqueta(pd.DataFrame({"y": ["yes", "tal vez"]}))


def test_curva_campana_contra_azar() -> None:
    y = np.array([1, 1, 1] + [0] * 17)
    probabilidad = np.linspace(1, 0, 20)
    puntos = curva_campana(y, probabilidad, costo=2.0, beneficio=20.0)
    assert [p.porcentaje for p in puntos] == list(PORCENTAJES_LLAMADOS)
    top15 = next(p for p in puntos if p.porcentaje == 0.15)
    assert (top15.llamadas, top15.aceptaciones_modelo, top15.captura_modelo) == (3, 3.0, 1.0)
    assert top15.beneficio_modelo == pytest.approx(54.0)
    assert top15.beneficio_modelo > top15.beneficio_azar
    todos = puntos[-1]
    assert todos.beneficio_modelo == pytest.approx(todos.beneficio_azar)
    with pytest.raises(ValueError, match="misma longitud"):
        curva_campana(np.array([1, 0]), np.array([0.5]), 1.0, 1.0)
    with pytest.raises(ValueError, match="desconocido"):
        fabrica_modelo("bosque")


def test_gateway_lee_el_zip_anidado_de_uci(tmp_path: Path) -> None:
    csv = _clientes(50).to_csv(sep=";", index=False)
    interno = tmp_path / "bank.zip"
    with zipfile.ZipFile(interno, "w") as archivo:
        archivo.writestr("bank-full.csv", csv)
    with zipfile.ZipFile(tmp_path / "bank_marketing.zip", "w") as archivo:
        archivo.write(interno, "bank.zip")
    assert len(BankMarketingUciGateway(tmp_path, descargar_si_falta=False).cargar()) == 50

    (tmp_path / "bank-full.csv").write_text("age;y\n30;no\n", encoding="utf-8")
    with pytest.raises(ColumnasFaltantesError):
        BankMarketingUciGateway(tmp_path, descargar_si_falta=False).cargar()


def test_cli_corre_las_tres_tareas_con_datos_sinteticos(tmp_path: Path) -> None:
    _clientes(600).to_csv(tmp_path / "bank-full.csv", sep=";", index=False)
    respuesta = ejecutar_tareas(destino_imagenes=tmp_path / "img", carpeta_datos=tmp_path)

    assert respuesta.clientes == 600
    assert 2 <= respuesta.mejor_k <= 6
    assert sum(s.clientes for s in respuesta.segmentos) == 600
    modelos = [m.modelo for m in respuesta.metricas]
    assert modelos[0] == "linea_base" and "regresion_logistica" in modelos
    linea_base, mejor = (
        respuesta.metricas[0],
        next(m for m in respuesta.metricas if m.modelo == respuesta.mejor_modelo),
    )
    assert mejor.recall > linea_base.recall
    assert mejor.pr_auc > linea_base.pr_auc
    assert len(respuesta.escenarios) == 3
    assert all(Path(ruta).exists() for ruta in respuesta.graficos)
