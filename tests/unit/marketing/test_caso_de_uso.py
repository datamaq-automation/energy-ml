"""tests/unit/marketing/test_caso_de_uso.py — Caso de uso, controlador y presentador con dobles."""

from __future__ import annotations

from datetime import datetime

from src.adapters.marketing.controllers.campana_controller import CampanaController
from src.adapters.marketing.presenters.campana_presenter import CampanaPresenter
from src.application.marketing.use_cases.analizar_campana import AnalizarCampanaUseCase
from src.domain.marketing.repositories import ModeladorCampana, RepositorioClientes
from src.domain.marketing.value_objects import (
    PORCENTAJES_LLAMADOS,
    ComparacionTasa,
    DiagnosticoK,
    EscenarioCampana,
    MatrizConfusion,
    MetricasModelo,
    PerfilSegmento,
    PuntoCampana,
)

MATRIZ = MatrizConfusion(60, 10, 4, 6)


def _curva(costo: float, beneficio: float, mejor: float) -> list[PuntoCampana]:
    """Curva cuyo máximo de beneficio está en el porcentaje `mejor`."""
    puntos = []
    for porcentaje in PORCENTAJES_LLAMADOS:
        llamadas = int(porcentaje * 100)
        aceptaciones = 10 - 10 * (porcentaje - mejor) ** 2
        # El beneficio del modelo es máximo en `mejor`; el azar no importa acá.
        puntos.append(
            PuntoCampana(
                porcentaje, llamadas, aceptaciones, aceptaciones / 10, aceptaciones, 0.0, 0.0
            )
        )
    return puntos


class RepositorioFalso(RepositorioClientes):
    def cargar(self) -> list[int]:
        return [0, 1, 0, 0]


class ModeladorFalso(ModeladorCampana):
    def __init__(self) -> None:
        self.modelo_graficado = ""

    def contar_filas(self, crudo: list[int]) -> int:
        return len(crudo)

    def tasa_general(self, crudo: list[int]) -> float:
        return sum(crudo) / len(crudo)

    def diagnosticar_k(self, crudo: list[int]) -> list[DiagnosticoK]:
        return [DiagnosticoK(2, 10.0, 0.20), DiagnosticoK(3, 8.0, 0.30), DiagnosticoK(4, 7.0, 0.25)]

    def perfilar_segmentos(self, crudo: list[int], k: int) -> list[PerfilSegmento]:
        return [
            PerfilSegmento(
                s,
                10,
                1 / k,
                2,
                0.2,
                0.1,
                0.4,
                ComparacionTasa.SIN_DIFERENCIA,
                40.0,
                500.0,
                "admin. (30%)",
                "secondary (50%)",
            )
            for s in range(k)
        ]

    def evaluar_modelos(self, crudo: list[int]) -> list[MetricasModelo]:
        return [
            MetricasModelo("linea_base", 0.88, 0.0, 0.0, 0.0, 0.12, 0.10, MATRIZ),
            MetricasModelo("regresion_logistica", 0.75, 0.27, 0.63, 0.38, 0.41, 0.18, MATRIZ),
            MetricasModelo("arbol_d6", 0.82, 0.34, 0.55, 0.42, 0.35, 0.19, MATRIZ),
            MetricasModelo(
                "regresion_logistica_calibrada", 0.89, 0.66, 0.19, 0.29, 0.41, 0.08, MATRIZ
            ),
        ]

    def curva_validacion(
        self, crudo: list[int], modelo: str, costo: float, beneficio: float
    ) -> list[PuntoCampana]:
        return _curva(costo, beneficio, mejor=0.4)

    def curva_test(
        self, crudo: list[int], modelo: str, costo: float, beneficio: float
    ) -> list[PuntoCampana]:
        return _curva(costo, beneficio, mejor=0.5)

    def graficar(
        self,
        crudo: list[int],
        diagnosticos: list[DiagnosticoK],
        escenarios: list[EscenarioCampana],
        modelo: str,
        destino: str,
    ) -> list[str]:
        self.modelo_graficado = modelo
        return [f"{destino}/campana.png"]


def test_controlador_corre_las_tres_tareas_en_orden() -> None:
    modelador = ModeladorFalso()
    controlador = CampanaController(
        AnalizarCampanaUseCase(RepositorioFalso(), modelador), CampanaPresenter()
    )

    respuesta, lineas = controlador.analizar("graficos", datetime(2026, 11, 27, 10, 30))

    assert respuesta.id_informe == "campana-banco-20261127T103000"
    assert respuesta.clientes == 4
    assert respuesta.tasa_general == 0.25
    assert respuesta.mejor_k == 3
    assert len(respuesta.segmentos) == 3
    # Gana por PR-AUC, no por F1 (el árbol tiene mejor F1).
    assert respuesta.mejor_modelo == "regresion_logistica"
    assert modelador.modelo_graficado == "regresion_logistica"
    assert respuesta.matriz_confusion == [[60, 10], [4, 6]]
    assert [e.beneficio_aceptacion for e in respuesta.escenarios] == [30.0, 60.0, 120.0]
    # El % se elige con la curva de validación (0,4), no con la de test (0,5).
    assert {e.porcentaje_elegido for e in respuesta.escenarios} == {0.4}
    assert [e.split(":")[0] for e in respuesta.eventos] == [
        "Tarea A — Segmentación K-means del perfil del cliente (sin etiqueta)",
        "Tarea B — Clasificación con línea base, regresión logística y árbol",
        "Tarea C — Simulación económica de la campaña",
    ]
    assert any("Mejor k por silueta: 3" in linea for linea in lineas)
    assert any("% elegido con train = 40%" in linea for linea in lineas)
