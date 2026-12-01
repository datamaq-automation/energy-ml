"""src/infrastructure/graficos/marketing.py — Gráficos de las Tareas A, B y C del caso de campaña."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.domain.marketing.value_objects import (
    BENEFICIO_ACEPTACION,
    DiagnosticoK,
    EscenarioCampana,
)
from src.infrastructure.settings.logger import logger

COLOR_MODELO = "#257de0"
COLOR_ALTERNATIVO = "#f47230"
COLOR_TERCERO = "#00b894"
COLOR_AZAR = "#8a8a8a"
COLOR_TEXTO = "#3d3d3d"
COLORES_SERIES = (COLOR_ALTERNATIVO, COLOR_MODELO, COLOR_TERCERO)


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    return plt


def _estilo(eje: Any, titulo: str) -> None:
    """Ejes livianos, grilla recesiva y título a la izquierda."""
    for lado in ("top", "right"):
        eje.spines[lado].set_visible(False)
    eje.grid(True, color="#e6e6e6", linewidth=0.8)
    eje.set_axisbelow(True)
    eje.set_title(titulo, loc="left", color=COLOR_TEXTO)


def _guardar(figura: Any, ruta: Path) -> str:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    figura.tight_layout()
    figura.savefig(str(ruta), dpi=150, bbox_inches="tight")
    _pyplot().close(figura)
    return str(ruta)


def graficar_codo_silueta(diagnosticos: list[DiagnosticoK], destino: Path) -> str:
    """Inercia (codo) y silueta por k, en dos paneles."""
    plt = _pyplot()
    figura, (eje_codo, eje_silueta) = plt.subplots(1, 2, figsize=(10, 3.8))
    ks = [d.k for d in diagnosticos]
    eje_codo.plot(ks, [d.inercia for d in diagnosticos], marker="o", color=COLOR_MODELO, lw=2)
    eje_silueta.plot(ks, [d.silueta for d in diagnosticos], marker="o", color=COLOR_MODELO, lw=2)
    _estilo(eje_codo, "Codo: inercia")
    _estilo(eje_silueta, "Silueta")
    for eje in (eje_codo, eje_silueta):
        eje.set_xlabel("k (cantidad de segmentos)")
        eje.set_xticks(ks)
    return _guardar(figura, destino / "kmeans_codo_silueta.png")


def graficar_matriz(matriz: np.ndarray, modelo: str, destino: Path) -> str:
    """Matriz de confusión del mejor modelo (umbral 0,5)."""
    plt = _pyplot()
    figura, eje = plt.subplots(figsize=(4.5, 4))
    eje.imshow(matriz, cmap="Blues")
    eje.set_xticks([0, 1], ["no", "yes"])
    eje.set_yticks([0, 1], ["no", "yes"])
    eje.set_xlabel("Predicho")
    eje.set_ylabel("Real")
    for fila in range(2):
        for columna in range(2):
            valor = int(matriz[fila, columna])
            color = "white" if valor > matriz.max() / 2 else COLOR_TEXTO
            eje.text(columna, fila, f"{valor:,}", ha="center", va="center", color=color)
    eje.set_title(f"Matriz de confusión: {modelo}", loc="left", color=COLOR_TEXTO, fontsize=10)
    return _guardar(figura, destino / "matriz_confusion.png")


def graficar_calibracion(tablas: dict[str, pd.DataFrame], destino: Path) -> str:
    """Probabilidad predicha frente a tasa observada de 'yes' en test."""
    plt = _pyplot()
    figura, eje = plt.subplots(figsize=(5.5, 5))
    eje.plot([0, 1], [0, 1], color=COLOR_AZAR, ls="--", lw=1, label="Calibración perfecta")
    for (nombre, tabla), color in zip(tablas.items(), COLORES_SERIES, strict=False):
        eje.plot(
            tabla["predicha"], tabla["observada"], marker="o", ms=5, lw=2, color=color, label=nombre
        )
    eje.set_xlim(0, 1)
    eje.set_ylim(0, 1)
    eje.set_xlabel("Probabilidad predicha (promedio del bin)")
    eje.set_ylabel('Tasa observada de "yes"')
    eje.legend(frameon=False, fontsize=8)
    _estilo(eje, "Curva de calibración (test)")
    return _guardar(figura, destino / "calibracion.png")


def graficar_campana(escenarios: list[EscenarioCampana], destino: Path) -> str:
    """Aceptaciones acumuladas y beneficio neto por % llamado, modelo frente a azar."""
    plt = _pyplot()
    figura, (eje_acept, eje_benef) = plt.subplots(1, 2, figsize=(12, 4.8))
    base = next(
        (e for e in escenarios if e.beneficio_aceptacion == BENEFICIO_ACEPTACION), escenarios[0]
    )
    x = [0.0] + [p.porcentaje * 100 for p in base.puntos]
    total = max(base.puntos[-1].aceptaciones_modelo, 1.0)
    eje_acept.plot(
        x,
        [0.0] + [p.captura_modelo * 100 for p in base.puntos],
        color=COLOR_MODELO,
        lw=2,
        label="Modelo",
    )
    eje_acept.plot(
        x,
        [0.0] + [p.aceptaciones_azar / total * 100 for p in base.puntos],
        color=COLOR_AZAR,
        lw=2,
        ls="--",
        label="Al azar",
    )
    eje_acept.set_xlabel("% de clientes llamados")
    eje_acept.set_ylabel("% del total de aceptaciones")
    eje_acept.legend(frameon=False)
    _estilo(eje_acept, "Aceptaciones acumuladas")
    _curvas_beneficio(eje_benef, escenarios, base)
    return _guardar(figura, destino / "campana_aceptaciones_beneficio.png")


def _curvas_beneficio(eje: Any, escenarios: list[EscenarioCampana], base: EscenarioCampana) -> None:
    for escenario, color in zip(escenarios, COLORES_SERIES, strict=False):
        x = [p.porcentaje * 100 for p in escenario.puntos]
        etiqueta = f"B = {escenario.beneficio_aceptacion:.0f}"
        eje.plot(
            x,
            [p.beneficio_modelo / 1000 for p in escenario.puntos],
            color=color,
            lw=2,
            label=f"Modelo, {etiqueta}",
        )
        eje.plot(
            x,
            [p.beneficio_azar / 1000 for p in escenario.puntos],
            color=color,
            lw=1.5,
            ls="--",
            alpha=0.8,
            label=f"Azar, {etiqueta}",
        )
    eje.axhline(0, color=COLOR_TEXTO, lw=0.8)
    eje.axvline(base.porcentaje_elegido * 100, color=COLOR_TEXTO, lw=0.8, ls=":")
    eje.annotate(
        f"% elegido en train (B = {base.beneficio_aceptacion:.0f}): {base.porcentaje_elegido:.0%}",
        (base.porcentaje_elegido * 100, eje.get_ylim()[0]),
        xytext=(4, 6),
        textcoords="offset points",
        fontsize=9,
        color=COLOR_TEXTO,
    )
    eje.set_xlabel("% de clientes llamados")
    eje.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    _estilo(eje, f"Beneficio neto (miles de u.m., C = {base.costo_llamada:.0f})")


def guardar_todos(
    diagnosticos: list[DiagnosticoK],
    escenarios: list[EscenarioCampana],
    matriz: np.ndarray,
    modelo: str,
    calibracion: dict[str, pd.DataFrame],
    destino: Path,
) -> list[str]:
    """Genera los cuatro gráficos del caso y devuelve sus rutas."""
    rutas = [
        graficar_codo_silueta(diagnosticos, destino),
        graficar_matriz(matriz, modelo, destino),
        graficar_calibracion(calibracion, destino),
        graficar_campana(escenarios, destino),
    ]
    logger.info("Gráficos de marketing guardados en %s", destino)
    return rutas
