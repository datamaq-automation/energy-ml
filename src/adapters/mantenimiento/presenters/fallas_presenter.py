"""src/adapters/mantenimiento/presenters/fallas_presenter.py — Respuesta → líneas de reporte."""

from __future__ import annotations

from src.application.mantenimiento.dtos.analizar_fallas_response import AnalizarFallasResponse


class FallasPresenter:
    """Convierte la respuesta del caso de uso en líneas legibles para el reporte."""

    def presentar(self, respuesta: AnalizarFallasResponse) -> list[str]:
        """Una línea por k, por grupo, por modelo y por costo, más el mejor modelo y los gráficos."""
        lineas = [f"Máquinas analizadas: {respuesta.maquinas}"]
        lineas.extend(
            f"Tarea A [k={m.k}]: inercia={m.inertia:.0f}, silueta={m.silhouette:.3f}"
            for m in respuesta.metricas_k
        )
        lineas.extend(
            f"Tarea A [grupo {p.cluster_id}]: {p.size} máquinas, {p.failure_rate:.1%} de fallas"
            for p in respuesta.perfiles
        )
        lineas.extend(
            f"Tarea B [{m.nombre}]: precisión={m.precision:.3f}, recall={m.recall:.3f}, F1={m.f1:.3f}"
            for m in respuesta.modelos
        )
        for c in respuesta.costos:
            umbral = "n/a" if c.best_threshold is None else f"{c.best_threshold:.2f}"
            lineas.append(
                f"Tarea C [{c.nombre}]: costo con umbral 0,5 = {c.cost_at_default:.0f}; "
                f"óptimo = {c.best_cost:.0f} con umbral {umbral} "
                f"({c.false_negatives} fallas no detectadas, {c.false_positives} falsas alarmas)"
            )
        lineas.append(f"Mejor modelo: {respuesta.mejor_modelo}")
        lineas.extend(f"Gráfico: {ruta}" for ruta in respuesta.graficos)
        return lineas
