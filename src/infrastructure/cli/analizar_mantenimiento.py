"""src/infrastructure/cli/analizar_mantenimiento.py — CLI para ejecutar las Tareas A, B y C de mantenimiento."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from src.adapters.mantenimiento.controllers.fallas_controller import FallasController
from src.adapters.mantenimiento.gateways.maquinas_csv_gateway import (
    DEFAULT_CSV_PATH,
    MaquinasCsvGateway,
    download_dataset,
)
from src.adapters.mantenimiento.presenters.fallas_presenter import FallasPresenter
from src.application.mantenimiento.use_cases.analizar_fallas import AnalizarFallasUseCase
from src.infrastructure.settings.logger import logger
from src.infrastructure.sklearn.mantenimiento_modelador import ModeladorFallasSklearn


def parse_args() -> argparse.Namespace:
    """Lee argumentos de línea de comandos para el análisis de mantenimiento."""
    parser = argparse.ArgumentParser(
        description="Ejecuta el agrupamiento (Tarea A), la clasificación (Tarea B) y el costo de errores (Tarea C)."
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH, help="Ruta al CSV AI4I 2020.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/output/mantenimiento"),
        help="Directorio donde se guardarán los gráficos.",
    )
    parser.add_argument("--best-k", type=int, default=3, help="k a perfilar en la Tarea A.")
    parser.add_argument(
        "--costo-falla", type=float, default=100.0, help="Costo de una falla no detectada."
    )
    parser.add_argument(
        "--costo-revision", type=float, default=10.0, help="Costo de una revisión innecesaria."
    )
    parser.add_argument(
        "--descargar", action="store_true", help="Descarga el dataset desde UCI si no existe."
    )
    return parser.parse_args()


def main() -> None:
    """Punto de entrada principal del análisis de fallas de máquinas."""
    args = parse_args()
    if not args.csv.exists():
        if not args.descargar:
            logger.error("No se encontró el dataset en %s (usá --descargar para bajarlo)", args.csv)
            return
        logger.info("Descargando AI4I 2020 desde UCI (CC BY 4.0)...")
        download_dataset(destination=args.csv)

    controlador = FallasController(
        AnalizarFallasUseCase(MaquinasCsvGateway(args.csv), ModeladorFallasSklearn()),
        FallasPresenter(),
    )
    _, lineas = controlador.analizar(
        best_k=args.best_k,
        costo_falla=args.costo_falla,
        costo_revision=args.costo_revision,
        destino_graficos=str(args.output_dir),
        ahora=datetime.now(),
    )
    for linea in lineas:
        logger.info("%s", linea)


if __name__ == "__main__":
    main()
