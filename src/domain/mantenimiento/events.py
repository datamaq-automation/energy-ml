"""src/domain/mantenimiento/events.py — Análisis de mantenimiento predictivo."""

from dataclasses import dataclass

from src.domain.mantenimiento.value_objects import Agrupamiento, ResultadoModelo


@dataclass(frozen=True)
class EtapaCompletada:
    tarea: str
    detalle: str

    @classmethod
    def tareas(
        cls, agrupamiento: Agrupamiento, modelos: list[ResultadoModelo]
    ) -> list["EtapaCompletada"]:
        return [
            cls("A", f"Se describieron {len(agrupamiento.grupos)} grupos."),
            cls("B", f"Se compararon {len(modelos)} modelos."),
            cls("C", "Se midieron los costos en el conjunto de prueba."),
        ]
