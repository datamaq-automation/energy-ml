"""src/domain/marketing/entities.py — Informe de la campaña (entidad con identidad)."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.domain.marketing.events import Tarea, TareaCompletada
from src.domain.marketing.services import elegir_mejor_k, elegir_mejor_modelo, punto_en
from src.domain.marketing.value_objects import (
    BENEFICIO_ACEPTACION,
    DiagnosticoK,
    EscenarioCampana,
    MetricasModelo,
    PerfilSegmento,
)


@dataclass
class InformeCampana:
    """Resultados de las Tareas A, B y C; se identifica por `id` (una corrida del análisis)."""

    id: str
    clientes: int
    tasa_general: float
    diagnosticos: list[DiagnosticoK] = field(default_factory=list)
    segmentos: list[PerfilSegmento] = field(default_factory=list)
    metricas: list[MetricasModelo] = field(default_factory=list)
    escenarios: list[EscenarioCampana] = field(default_factory=list)
    eventos: list[TareaCompletada] = field(default_factory=list)

    def registrar_segmentacion(
        self, diagnosticos: list[DiagnosticoK], segmentos: list[PerfilSegmento]
    ) -> None:
        """Tarea A: guarda el diagnóstico de k y el perfil de cada segmento."""
        self.diagnosticos = diagnosticos
        self.segmentos = segmentos
        self.eventos.append(TareaCompletada(Tarea.A, f"mejor k por silueta = {self.mejor_k}"))

    def registrar_metricas(self, metricas: list[MetricasModelo]) -> None:
        """Tarea B: guarda las métricas de test de cada modelo."""
        self.metricas = metricas
        mejor = self.mejor_modelo
        self.eventos.append(
            TareaCompletada(Tarea.B, f"mejor modelo = {mejor.modelo} (PR-AUC {mejor.pr_auc:.3f})")
        )

    def registrar_escenarios(self, escenarios: list[EscenarioCampana]) -> None:
        """Tarea C: guarda la simulación económica de cada beneficio supuesto."""
        self.escenarios = escenarios
        base = self.escenario_base
        self.eventos.append(
            TareaCompletada(
                Tarea.C,
                f"llamar al {base.porcentaje_elegido:.0%} superior "
                f"(B = {base.beneficio_aceptacion:.0f}, C = {base.costo_llamada:.0f})",
            )
        )

    @property
    def mejor_k(self) -> int:
        """k elegido por silueta."""
        return elegir_mejor_k(self.diagnosticos)

    @property
    def mejor_modelo(self) -> MetricasModelo:
        """Modelo candidato con mayor PR-AUC."""
        return elegir_mejor_modelo(self.metricas)

    @property
    def escenario_base(self) -> EscenarioCampana:
        """Escenario con el beneficio supuesto principal (o el primero si no está)."""
        for escenario in self.escenarios:
            if escenario.beneficio_aceptacion == BENEFICIO_ACEPTACION:
                return escenario
        return self.escenarios[0]

    def beneficio_test(self, escenario: EscenarioCampana) -> float:
        """Beneficio en test al llamar al porcentaje elegido con train."""
        return punto_en(escenario.puntos, escenario.porcentaje_elegido).beneficio_modelo
