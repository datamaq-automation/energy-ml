"""src/adapters/ventas/presenters/ventas_presenter.py — Respuesta → líneas de reporte."""

from __future__ import annotations

from src.application.ventas.dtos.analizar_ventas_response import AnalizarVentasResponse

NOMBRES_METODOS: dict[str, str] = {
    "ayer": "Igual que ayer",
    "lineal": "Regresión lineal",
    "bosque": "Bosque aleatorio",
}


class VentasPresenter:
    """Formatea los resultados de las Tareas A, B y C como texto para consola o log."""

    def presentar(self, respuesta: AnalizarVentasResponse) -> list[str]:
        """Codo y silueta por k, perfil de cada grupo y error de cada método (total y por grupo)."""
        lineas = [
            f"k={m.k}: inercia={m.inercia:.0f} | silueta={m.silueta:.3f}"
            for m in respuesta.metricas
        ]
        lineas += [
            f"Grupo {p.grupo}: {p.cantidad_series} series, vende {p.venta_media:.0f} unidades/día"
            for p in respuesta.perfiles
        ]
        lineas += [
            f"{_nombre(e.metodo)} -> MAE={e.mae:.1f} | RMSE={e.rmse:.1f}"
            for e in respuesta.por_metodo
        ]
        lineas += [
            f"Grupo {e.grupo} | {_nombre(e.metodo)} -> "
            f"MAE={e.mae:.1f} ({e.error_relativo:.0%} de {e.venta_media:.0f} unidades/día)"
            for e in respuesta.por_grupo
        ]
        lineas += respuesta.eventos
        return lineas


def _nombre(metodo: str) -> str:
    """Nombre legible del método; si no se conoce, el código tal cual."""
    return NOMBRES_METODOS.get(metodo, metodo)
