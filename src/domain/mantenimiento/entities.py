"""src/domain/mantenimiento/entities.py — Análisis de mantenimiento predictivo."""

from dataclasses import dataclass

from src.domain.mantenimiento.events import EtapaCompletada
from src.domain.mantenimiento.value_objects import Agrupamiento, ResultadoModelo


@dataclass
class InformeMantenimiento:
    id: str
    agrupamiento: Agrupamiento
    modelos: list[ResultadoModelo]

    def eventos(self) -> list[EtapaCompletada]:
        """Resume las etapas realizadas en la corrida."""
        return EtapaCompletada.tareas(self.agrupamiento, self.modelos)
