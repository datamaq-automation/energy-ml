"""tests/unit/salud/test_tarea_a.py — Pruebas de limpieza sin fuga y Tarea A (K-means)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from src.adapters.salud.controllers.salud_controller import SaludController
from src.adapters.salud.gateways.pacientes_csv_gateway import (
    PacientesCsvGateway,
    load_and_clean_pima,
)
from src.adapters.salud.presenters.salud_presenter import SaludPresenter
from src.application.salud.use_cases.analizar_diabetes import AnalizarDiabetesUseCase
from src.domain.salud.exceptions import CerosClinicosInvalidosError, FugaDeDatosError
from src.domain.salud.services import (
    compute_asymmetric_cost,
    validate_no_clinical_zeros,
    validate_no_data_leakage,
)
from src.domain.salud.value_objects import (
    COLUMNAS_CEROS_FALTANTES,
    COLUMNAS_PIMA,
    ClusterMetric,
    ClusterProfile,
    SupervisedModelMetrics,
    TablaFaltantesColumna,
)
from src.infrastructure.cli.analizar_salud import main as analizar_salud_main
from src.infrastructure.sklearn.salud_modelador import ModeladorDiabetesSklearn
from src.infrastructure.sklearn.salud_pipeline import (
    build_missing_table,
    run_task_a_clustering,
)

RUTA_PIMA = Path("datos/salud/pima.csv")


def test_regla_anti_fuga_rechaza_outcome_en_x() -> None:
    """Verifica que incluir Outcome en las columnas predictoras lance FugaDeDatosError."""
    with pytest.raises(FugaDeDatosError):
        validate_no_data_leakage(["Pregnancies", "Glucose", "Outcome"])


def test_regla_ceros_clinicos_rechaza_ceros_residuales() -> None:
    """Verifica que queden bloqueados los ceros en cualquiera de las 5 columnas."""
    with pytest.raises(CerosClinicosInvalidosError):
        validate_no_clinical_zeros({"Glucose": 0, "Insulin": 3})


def test_calculo_costo_asimetrico_basico() -> None:
    """Comprueba la fórmula de costo asimétrico del dominio."""
    assert compute_asymmetric_cost(fn=4, fp=7, costo_fn=10.0, costo_fp=1.0) == 47.0


def test_carga_limpia_pima_sin_ceros_en_cinco_columnas() -> None:
    """Verifica 768 filas, columnas esperadas y cero presencia de 0 en las 5 columnas."""
    df = load_and_clean_pima(RUTA_PIMA)
    assert len(df) == 768
    assert tuple(df.columns) == COLUMNAS_PIMA
    for col in COLUMNAS_CEROS_FALTANTES:
        assert int((df[col] == 0).sum()) == 0
        assert int(df[col].isna().sum()) > 0
    assert int((df["Pregnancies"] == 0).sum()) > 0


def test_tabla_faltantes_llega_a_cero_tras_imputar() -> None:
    """La tabla de faltantes reporta NaN antes y 0 faltantes después de imputar mediana."""
    df = load_and_clean_pima(RUTA_PIMA)
    tabla = build_missing_table(df)
    por_col = {fila.columna: fila for fila in tabla}
    assert por_col["Insulin"].faltantes_antes == 374
    assert por_col["Insulin"].faltantes_despues == 0
    assert por_col["Glucose"].faltantes_antes == 5
    assert por_col["Glucose"].faltantes_despues == 0
    assert por_col["Pregnancies"].faltantes_antes == 0


def test_clustering_tarea_a_ignora_outcome_al_agrupar(tmp_path: Path) -> None:
    """Cambiar Outcome no altera inercia, silueta ni tamaños de cluster en K-means."""
    df = PacientesCsvGateway(RUTA_PIMA).cargar()
    df_invertido = df.copy()
    df_invertido["Outcome"] = 1 - df_invertido["Outcome"]

    metricas_orig, k_orig, perfiles_orig = run_task_a_clustering(df, k_values=(2, 3, 4, 5, 6))
    metricas_inv, k_inv, perfiles_inv = run_task_a_clustering(
        df_invertido, k_values=(2, 3, 4, 5, 6)
    )

    assert [m.k for m in metricas_orig] == [2, 3, 4, 5, 6]
    assert k_orig == k_inv
    assert metricas_orig == metricas_inv
    assert [p.patient_count for p in perfiles_orig] == [p.patient_count for p in perfiles_inv]

    modelador = ModeladorDiabetesSklearn()
    ruta_img = Path(modelador.graficar_codo_silueta(metricas_orig, k_orig, str(tmp_path)))
    assert ruta_img.is_file()


def test_caso_de_uso_y_controlador_con_dobles(tmp_path: Path) -> None:
    """Prueba el caso de uso y presentador con dobles sin tocar disco ni sklearn."""

    class RepoDoble:
        def cargar(self) -> list[dict[str, float]]:
            return [{"Glucose": 110.0, "Outcome": 0.0}]

    class ModeladorDoble:
        def contar_filas(self, datos: list[dict[str, float]]) -> int:
            return len(datos)

        def diagnosticar_faltantes(
            self, datos: list[dict[str, float]]
        ) -> list[TablaFaltantesColumna]:
            return [
                TablaFaltantesColumna(
                    columna="Glucose",
                    es_cero_faltante=True,
                    faltantes_antes=0,
                    porcentaje_antes=0.0,
                    faltantes_despues=0,
                    porcentaje_despues=0.0,
                    mediana_imputada=110.0,
                )
            ]

        def agrupar(
            self, datos: list[dict[str, float]], k_values: tuple[int, ...], best_k: int | None
        ) -> tuple[list[ClusterMetric], int, list[ClusterProfile]]:
            return (
                [ClusterMetric(k=2, inertia=10.0, silhouette=0.45)],
                2,
                [
                    ClusterProfile(
                        cluster_id=0,
                        patient_count=1,
                        pregnancies_mean=1.0,
                        glucose_mean=110.0,
                        blood_pressure_mean=70.0,
                        skin_thickness_mean=25.0,
                        insulin_mean=100.0,
                        bmi_mean=28.0,
                        dpf_mean=0.3,
                        age_mean=30.0,
                        diabetes_rate=0.0,
                        clinical_description="Glucemia intermedia",
                    )
                ],
            )

        def graficar_codo_silueta(
            self, metricas: list[ClusterMetric], best_k: int, destino: str
        ) -> str:
            return str(Path(destino) / "codo.png")

        def clasificar(
            self,
            datos: list[dict[str, float]],
            cost_scenarios: tuple[tuple[str, float, float], ...],
            cv_folds: int,
        ) -> list[SupervisedModelMetrics]:
            return [
                SupervisedModelMetrics(
                    model_name="LogReg",
                    includes_glucose=True,
                    selected_depth=None,
                    accuracy=0.75,
                    pr_auc=0.72,
                    precision=0.65,
                    recall=0.70,
                    f1=0.67,
                    confusion_matrix=((80, 20), (16, 38)),
                )
            ]

        def graficar_matriz_confusion(self, modelo: SupervisedModelMetrics, destino: str) -> str:
            return str(Path(destino) / "matriz.png")

    use_case = AnalizarDiabetesUseCase(RepoDoble(), ModeladorDoble())
    ctrl = SaludController(use_case, SaludPresenter())
    resp, lineas = ctrl.analizar(str(tmp_path), datetime(2026, 10, 5, 12, 0, 0))
    assert resp.best_k == 2
    assert len(resp.modelos) == 1
    assert any("NO es diagnóstico médico" in linea for linea in lineas)


def test_cli_analizar_salud_genera_grafico(tmp_path: Path) -> None:
    """Verifica el flujo completo desde el CLI hasta la generación de ambos gráficos."""
    argv = ["analizar_salud", "--csv", str(RUTA_PIMA), "--output-dir", str(tmp_path)]
    with patch("sys.argv", argv):
        analizar_salud_main()
    assert (tmp_path / "salud_elbow_silhouette.png").is_file()
    assert (tmp_path / "salud_confusion_matrix.png").is_file()
