"""src/adapters/marketing/presenters/campana_presenter.py — Respuesta → líneas de reporte."""

from __future__ import annotations

from src.application.marketing.dtos.analizar_campana_response import (
    AnalizarCampanaResponse,
    EscenarioDTO,
)
from src.domain.marketing.value_objects import PORCENTAJES_REPORTE

SEPARADOR = "=" * 72


class CampanaPresenter:
    """Formatea los resultados de las Tareas A, B y C como texto para consola o log."""

    def presentar(self, respuesta: AnalizarCampanaResponse) -> list[str]:
        """Devuelve una línea por dato relevante, en el orden A → B → C."""
        lineas = [
            SEPARADOR,
            f"Informe {respuesta.id_informe}: {respuesta.clientes} clientes, "
            f"tasa de aceptación {respuesta.tasa_general:.1%}",
        ]
        lineas += self._tarea_a(respuesta)
        lineas += self._tarea_b(respuesta)
        lineas.append("TAREA C — Simulación de campaña (test)")
        for escenario in respuesta.escenarios:
            lineas += self._escenario(escenario)
        lineas += respuesta.eventos
        lineas.append(f"Gráficos: {', '.join(respuesta.graficos)}")
        return lineas

    @staticmethod
    def _tarea_a(respuesta: AnalizarCampanaResponse) -> list[str]:
        lineas = ["TAREA A — Segmentación K-means (edad, saldo, empleo, educación)"]
        lineas += [
            f"  k={d.k}  inercia={d.inercia:.0f}  silueta={d.silueta:.3f}"
            for d in respuesta.diagnosticos
        ]
        lineas.append(f"Mejor k por silueta: {respuesta.mejor_k}")
        lineas += [
            f"  segmento {s.segmento}: n={s.clientes} ({s.proporcion:.0%}), edad {s.edad_mediana:.0f}, "
            f"saldo {s.saldo_mediano:.0f}, {s.empleo_principal}, {s.educacion_principal}, "
            f"tasa {s.tasa:.1%} [{s.ic_inferior:.1%}; {s.ic_superior:.1%}] → {s.comparacion}"
            for s in respuesta.segmentos
        ]
        return lineas

    @staticmethod
    def _tarea_b(respuesta: AnalizarCampanaResponse) -> list[str]:
        lineas = ["TAREA B — Métricas sobre test (clase 'yes', umbral 0,5)"]
        lineas += [
            f"  {m.modelo:<31} acc={m.accuracy:.3f} prec={m.precision:.3f} rec={m.recall:.3f} "
            f"f1={m.f1:.3f} pr_auc={m.pr_auc:.3f} brier={m.brier:.3f}"
            for m in respuesta.metricas
        ]
        lineas.append(
            f"Matriz de confusión de {respuesta.mejor_modelo} [[TN, FP], [FN, TP]]: "
            f"{respuesta.matriz_confusion}"
        )
        return lineas

    @staticmethod
    def _escenario(escenario: EscenarioDTO) -> list[str]:
        lineas = [
            f"  B = {escenario.beneficio_aceptacion:.0f}, C = {escenario.costo_llamada:.0f}: "
            f"% elegido con train = {escenario.porcentaje_elegido:.0%}, "
            f"beneficio en test = {escenario.beneficio_test:,.0f}"
        ]
        reportar = set(PORCENTAJES_REPORTE) | {escenario.porcentaje_elegido}
        lineas += [
            f"    {p.porcentaje:>4.0%}: llamadas={p.llamadas} aceptaciones={p.aceptaciones_modelo:.0f} "
            f"({p.captura_modelo:.0%}) beneficio={p.beneficio_modelo:,.0f} "
            f"| azar: aceptaciones={p.aceptaciones_azar:.0f} beneficio={p.beneficio_azar:,.0f}"
            for p in escenario.puntos
            if p.porcentaje in reportar
        ]
        return lineas
