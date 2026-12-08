"""src/infrastructure/cli/analizar_mantenimiento.py — CLI para las Tareas A, B y C de mantenimiento."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from src.adapters.mantenimiento.controllers.fallas_controller import FallasController
from src.adapters.mantenimiento.gateways.telemetria_csv_gateway import TelemetriaCsvGateway
from src.adapters.mantenimiento.presenters.fallas_presenter import FallasPresenter
from src.application.mantenimiento.use_cases.predecir_fallas import PredecirFallasUseCase
from src.infrastructure.settings.logger import logger
from src.infrastructure.sklearn.mantenimiento_modelador import ModeladorFallasSklearn
from src.infrastructure.sklearn.mantenimiento_pipeline import ensure_dataset


def parse_args() -> argparse.Namespace:
    """Lee argumentos de línea de comandos para el análisis de mantenimiento."""
    parser = argparse.ArgumentParser(
        description="Predecir fallas de máquinas a partir de telemetría (AI4I 2020)."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("datos/mantenimiento/ai4i2020.csv"),
        help="Ruta al CSV de telemetría.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/output/mantenimiento"),
        help="Directorio donde se guardarán los gráficos.",
    )
    parser.add_argument(
        "--best-k", type=int, default=3, help="Número de clusters k para la Tarea A."
    )
    parser.add_argument(
        "--download", action="store_true", help="Descarga el dataset desde UCI si no existe."
    )
    return parser.parse_args()


def main() -> None:
    """Punto de entrada principal del análisis de fallas de mantenimiento."""
    args = parse_args()
    csv_path: Path = args.csv

    if args.download or not csv_path.exists():
        csv_path = ensure_dataset(csv_path.parent)

    if not csv_path.exists():
        logger.error("No se encontró el dataset en %s", csv_path)
        return

    logger.info("Iniciando análisis de mantenimiento desde %s", csv_path)
    controlador = FallasController(
        PredecirFallasUseCase(TelemetriaCsvGateway(csv_path), ModeladorFallasSklearn()),
        FallasPresenter(),
    )
    _, lineas = controlador.analizar(
        best_k=args.best_k,
        destino_graficos=str(args.output_dir),
        ahora=datetime.now(),
    )
    for linea in lineas:
        logger.info("%s", linea)


if __name__ == "__main__":
    main()
