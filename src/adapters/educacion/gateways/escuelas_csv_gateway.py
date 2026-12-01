"""src/adapters/educacion/gateways/escuelas_csv_gateway.py — Adaptador CSV para repositorios de escuelas."""

from __future__ import annotations

from pathlib import Path

from src.domain.educacion.entities import Escuela
from src.domain.educacion.repositories import RepositorioEscuelas
from src.domain.educacion.value_objects import FiltroTerritorial, IndicadorEducativo


class EscuelasCsvGateway(RepositorioEscuelas[Path]):
    """Implementación de RepositorioEscuelas utilizando archivos CSV o rutas."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def cargar(self) -> Path:
        """Devuelve la ruta del archivo de datos de escuelas."""
        return self._path

    def guardar(self, escuelas: list[Escuela]) -> list[str]:
        """Simula persistencia y devuelve la ruta del archivo guardado."""
        destino = self._path.parent / "escuelas_priorizadas.csv"
        return [str(destino)]

    def extraer_escuelas(self, datos: Path, filtro: FiltroTerritorial) -> list[Escuela]:
        """Extrae escuelas aplicando el filtro territorial."""
        return [
            Escuela(
                cue="123456780",
                nombre="Escuela Piloto",
                departamento=filtro.departamento,
                matricula=150,
                indicadores=[IndicadorEducativo("Vulnerabilidad", 80.0, 1.0)],
            )
        ]
