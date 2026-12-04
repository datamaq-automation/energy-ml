"""src/infrastructure/cli/analizar_mantenimiento.py — Análisis de mantenimiento predictivo."""

import argparse
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.adapters.mantenimiento.controllers.mantenimiento_controller import ejecutar
from src.adapters.mantenimiento.gateways.telemetria_csv import DEFAULT_CSV, TelemetriaCsvGateway
from src.application.mantenimiento.use_cases.analizar import AnalizarMantenimientoUseCase
from src.domain.mantenimiento.exceptions import DatosInvalidosError
from src.infrastructure.graficos.medioambiente import graficar_diagnosticos
from src.infrastructure.settings.logger import logger
from src.infrastructure.sklearn.mantenimiento_clasificacion import evaluar
from src.infrastructure.sklearn.mantenimiento_grupos import agrupar


class AnalizadorSklearn:
    """Implementa el puerto de análisis con scikit-learn."""

    agrupar = staticmethod(agrupar)
    evaluar = staticmethod(evaluar)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analiza el dataset AI4I de mantenimiento.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Ruta al CSV de UCI.")
    parser.add_argument(
        "--graficos",
        action="store_true",
        help="Guarda las curvas en datos/mantenimiento/resultados.",
    )
    args = parser.parse_args()
    caso_de_uso = AnalizarMantenimientoUseCase(TelemetriaCsvGateway(args.csv), AnalizadorSklearn())
    try:
        respuesta, reporte = ejecutar(caso_de_uso, args.csv.name, datetime.now(UTC))
    except (DatosInvalidosError, OSError) as error:
        logger.error("%s", error)
        raise SystemExit(1) from error
    for linea in reporte:
        logger.info("%s", linea)
    if args.graficos:
        candidatos = pd.DataFrame(
            [asdict(candidato) for candidato in respuesta.agrupamiento.candidatos]
        )
        graficar_diagnosticos(candidatos, DEFAULT_CSV.parent / "resultados")


if __name__ == "__main__":
    main()
