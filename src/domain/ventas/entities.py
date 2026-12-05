"""src/domain/ventas/entities.py — Informe del pronóstico de ventas (entidad con identidad)."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.domain.ventas.events import Tarea, TareaCompletada
from src.domain.ventas.exceptions import SinResultadosError
from src.domain.ventas.services import (
    elegir_mejor_metodo,
    errores_por_grupo,
    errores_por_metodo,
)
from src.domain.ventas.value_objects import (
    Agrupamiento,
    ErrorGrupo,
    ErrorMetodo,
    Pronosticos,
)


@dataclass
class InformeVentas:
    """Resultados de las Tareas A, B y C; se identifica por `id` (una corrida del análisis)."""

    id: str
    agrupamiento: Agrupamiento | None = None
    pronosticos: Pronosticos | None = None
    por_metodo: list[ErrorMetodo] = field(default_factory=list)
    por_grupo: list[ErrorGrupo] = field(default_factory=list)
    eventos: list[TareaCompletada] = field(default_factory=list)

    def registrar_agrupamiento(self, agrupamiento: Agrupamiento) -> None:
        """Tarea A: métricas por k, perfiles y grupo de cada serie."""
        self.agrupamiento = agrupamiento
        self.eventos.append(
            TareaCompletada(
                Tarea.A,
                f"{len(agrupamiento.grupo_por_serie)} series en "
                f"{len(agrupamiento.perfiles)} grupos",
            )
        )

    def registrar_pronosticos(self, pronosticos: Pronosticos) -> None:
        """Tareas B y C: error de cada método en total y separado por grupo."""
        grupos = self.grupos.grupo_por_serie
        self.pronosticos = pronosticos
        self.por_metodo = errores_por_metodo(pronosticos)
        self.por_grupo = errores_por_grupo(pronosticos, grupos)
        mejor = elegir_mejor_metodo(self.por_metodo)
        self.eventos.append(TareaCompletada(Tarea.B, f"menor MAE: {mejor.metodo}"))
        self.eventos.append(
            TareaCompletada(Tarea.C, f"{len(set(grupos.values()))} grupos comparados")
        )

    @property
    def grupos(self) -> Agrupamiento:
        """Agrupamiento de la Tarea A; falla si todavía no se registró."""
        if self.agrupamiento is None:
            raise SinResultadosError("La Tarea A todavía no registró el agrupamiento.")
        return self.agrupamiento

    @property
    def pronostico(self) -> Pronosticos:
        """Pronósticos de la Tarea B; falla si todavía no se registraron."""
        if self.pronosticos is None:
            raise SinResultadosError("La Tarea B todavía no registró pronósticos.")
        return self.pronosticos
