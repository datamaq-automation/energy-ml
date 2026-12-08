"""src/adapters/mantenimiento/presenters/fallas_presenter.py — Respuesta → líneas de reporte."""

from __future__ import annotations

from src.application.mantenimiento.dtos.predecir_fallas_response import PredecirFallasResponse


class FallasPresenter:
    """Formatea los resultados de las Tareas A, B y C como texto para consola o log."""

    def presentar(self, respuesta: PredecirFallasResponse) -> list[str]:
        """Devuelve una línea por grupo, modelo, umbral óptimo y gráficos."""
        lineas = [f"Informe {respuesta.id_informe}: {respuesta.registros} registros"]
        lineas += [
            f"Cluster {p.cluster_id} ({p.sample_count} registros): {p.business_description} "
            f"| fallas={p.failure_rate * 100:.1f}%"
            for p in respuesta.perfiles
        ]
        lineas += [
            f"{m.model_name} -> Acc={m.accuracy:.4f} | Prec={m.precision:.4f} "
            f"| Rec={m.recall:.4f} | F1={m.f1:.4f} | CM={m.confusion_matrix}"
            for m in respuesta.modelos
        ]
        lineas.append(
            f"Umbral óptimo: {respuesta.umbral_optimo:.2f} "
            f"| Costo mínimo: ${respuesta.costo_optimo}"
        )
        lineas += respuesta.eventos
        lineas.append(f"Gráficos: {', '.join(respuesta.graficos)}")
        return lineas
