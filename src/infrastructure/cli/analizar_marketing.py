"""src/infrastructure/cli/analizar_marketing.py — Ejecuta las Tareas A, B y C del issue #3 en orden.

Uso: python -m src.infrastructure.cli.analizar_marketing
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from src.adapters.marketing.controllers.campana_controller import CampanaController
from src.adapters.marketing.gateways.bank_marketing_uci_gateway import (
    DEFAULT_DATA_DIR,
    BankMarketingUciGateway,
)
from src.adapters.marketing.presenters.campana_presenter import CampanaPresenter
from src.application.marketing.dtos.analizar_campana_response import AnalizarCampanaResponse
from src.application.marketing.use_cases.analizar_campana import AnalizarCampanaUseCase
from src.infrastructure.settings.logger import logger
from src.infrastructure.sklearn.marketing_modelador import ModeladorCampanaSklearn

DESTINO_IMAGENES = Path("docs/marketing/imagenes")


def ejecutar_tareas(
    destino_imagenes: Path = DESTINO_IMAGENES, carpeta_datos: Path = DEFAULT_DATA_DIR
) -> AnalizarCampanaResponse:
    """Arma las dependencias, corre A → B → C y registra el reporte en el log."""
    controlador = CampanaController(
        AnalizarCampanaUseCase(BankMarketingUciGateway(carpeta_datos), ModeladorCampanaSklearn()),
        CampanaPresenter(),
    )
    respuesta, lineas = controlador.analizar(str(destino_imagenes), datetime.now())
    for linea in lineas:
        logger.info("%s", linea)
    return respuesta


def main() -> None:
    """Punto de entrada de `python -m src.infrastructure.cli.analizar_marketing`."""
    ejecutar_tareas()


if __name__ == "__main__":
    main()
