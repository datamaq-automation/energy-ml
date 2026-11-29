"""tests/unit/marketing/test_reglas_de_dominio.py — Reglas puras del caso de campaña."""

from __future__ import annotations

import pytest

from src.domain.marketing.exceptions import (
    FugaDeDatosError,
    SinCandidatosError,
    SinDiagnosticosError,
)
from src.domain.marketing.services import (
    beneficio_neto,
    comparar_con_tasa,
    elegir_mejor_k,
    elegir_mejor_modelo,
    elegir_porcentaje,
    intervalo_wilson,
    punto_en,
    verificar_sin_fuga,
)
from src.domain.marketing.value_objects import (
    COLUMNAS_FEATURES,
    ComparacionTasa,
    MatrizConfusion,
    MetricasModelo,
    PuntoCampana,
)

MATRIZ = MatrizConfusion(1, 1, 1, 1)


def test_features_permitidas_no_tienen_fuga() -> None:
    verificar_sin_fuga(COLUMNAS_FEATURES)
    assert "duration" not in COLUMNAS_FEATURES
    with pytest.raises(FugaDeDatosError, match="duration"):
        verificar_sin_fuga(["age", "duration"])


def test_intervalo_wilson_valor_conocido() -> None:
    inferior, superior = intervalo_wilson(12, 40)
    assert inferior == pytest.approx(0.1806, abs=1e-3)
    assert superior == pytest.approx(0.4540, abs=1e-3)
    assert intervalo_wilson(0, 0) == (0.0, 0.0)
    assert intervalo_wilson(0, 10)[0] == 0.0


def test_comparacion_solo_si_el_intervalo_excluye_la_tasa() -> None:
    assert comparar_con_tasa(0.13, 0.17, 0.117) is ComparacionTasa.MAYOR
    assert comparar_con_tasa(0.05, 0.10, 0.117) is ComparacionTasa.MENOR
    assert comparar_con_tasa(0.11, 0.12, 0.117) is ComparacionTasa.SIN_DIFERENCIA


def test_mejor_modelo_por_pr_auc_sin_linea_base_ni_calibrada() -> None:
    metricas = [
        MetricasModelo("linea_base", 0.9, 0, 0, 0, 0.9, 0.1, MATRIZ),
        MetricasModelo("regresion_logistica_calibrada", 0.9, 0.6, 0.2, 0.3, 0.8, 0.1, MATRIZ),
        MetricasModelo("arbol_d4", 0.8, 0.3, 0.5, 0.45, 0.30, 0.2, MATRIZ),
        MetricasModelo("regresion_logistica", 0.7, 0.2, 0.6, 0.35, 0.40, 0.2, MATRIZ),
    ]
    assert elegir_mejor_modelo(metricas).modelo == "regresion_logistica"
    with pytest.raises(SinCandidatosError):
        elegir_mejor_modelo(metricas[:2])


def test_mejor_k_y_porcentaje() -> None:
    with pytest.raises(SinDiagnosticosError):
        elegir_mejor_k([])
    puntos = [
        PuntoCampana(0.2, 20, 8, 0.4, 380.0, 2, 20.0),
        PuntoCampana(0.4, 40, 12, 0.6, 520.0, 4, 40.0),
        PuntoCampana(0.6, 60, 14, 0.7, 520.0, 6, 60.0),
    ]
    # Ante empate de beneficio, gana el que llama a menos gente.
    assert elegir_porcentaje(puntos).porcentaje == 0.4
    assert punto_en(puntos, 0.6).llamadas == 60
    assert beneficio_neto(aceptaciones=10, llamadas=100, costo=5, beneficio=60) == 100
    with pytest.raises(SinCandidatosError):
        elegir_porcentaje([])
