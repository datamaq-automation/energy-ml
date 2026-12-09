"""src/infrastructure/cli/analizar_salud.py — CLI para ejecutar el análisis clínico de salud."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from src.adapters.salud.controllers.salud_controller import SaludController
from src.adapters.salud.gateways.pacientes_csv_gateway import PacientesCsvGateway
from src.adapters.salud.presenters.salud_presenter import SaludPresenter
from src.application.salud.use_cases.analizar_diabetes import AnalizarDiabetesUseCase
from src.infrastructure.settings.logger import logger
from src.infrastructure.sklearn.salud_modelador import ModeladorDiabetesSklearn


def parse_args() -> argparse.Namespace:
    """Lee argumentos de línea de comandos para el análisis de diabetes (Issue #6)."""
    parser = argparse.ArgumentParser(
        description="Ejecuta Tareas A, B y C sobre pima.csv sin data leakage."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("datos/salud/pima.csv"),
        help="Ruta relativa al archivo pima.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/output"),
        help="Directorio donde se guardarán los gráficos.",
    )
    parser.add_argument(
        "--best-k",
        type=int,
        default=None,
        help="Valor manual de k para perfilar (por defecto se elige por silueta).",
    )
    return parser.parse_args()


def main() -> None:
    """Punto de entrada del CLI clínico de salud (uso educativo, no diagnóstico)."""
    args = parse_args()
    if not args.csv.exists():
        logger.error("No se encontró el dataset en %s", args.csv)
        return

    controlador = SaludController(
        AnalizarDiabetesUseCase(PacientesCsvGateway(args.csv), ModeladorDiabetesSklearn()),
        SaludPresenter(),
    )
    _, lineas = controlador.analizar(
        destino_graficos=str(args.output_dir),
        ahora=datetime.now(),
        best_k=args.best_k,
    )
    for linea in lineas:
        logger.info("%s", linea)


if __name__ == "__main__":
    main()
