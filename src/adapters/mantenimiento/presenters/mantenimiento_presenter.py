"""src/adapters/mantenimiento/presenters/mantenimiento_presenter.py — Análisis de mantenimiento predictivo."""

from src.application.mantenimiento.dtos.analizar_response import AnalizarMantenimientoResponse
from src.domain.mantenimiento.value_objects import ResultadoModelo


def presentar(respuesta: AnalizarMantenimientoResponse) -> list[str]:
    agrupamiento = respuesta.agrupamiento
    lineas = [f"Informe {respuesta.id_informe}"]
    lineas.extend(
        f"k={c.k} | inercia={c.inercia:.1f} | silueta={c.silueta:.3f}"
        for c in agrupamiento.candidatos
    )
    lineas.append(f"Codo k={agrupamiento.k_codo} | Mayor silueta k={agrupamiento.k_silueta}")
    for grupo in agrupamiento.grupos:
        medias = ", ".join(f"{nombre}={media:.2f}" for nombre, media in grupo.medias.items())
        tipos = ", ".join(f"{tipo}={fraccion:.1%}" for tipo, fraccion in grupo.tipos.items())
        lineas.append(
            f"Grupo {grupo.numero} | n={grupo.filas}, fallas={grupo.fallas:.2%}"
            f" | Medias: {medias} | Tipos: {tipos}"
        )
    lineas.append(
        "Prueba del 20 %. Matriz [[sin falla correctos, falsas alarmas], [fallas omitidas, fallas detectadas]]."
    )
    lineas.append(
        f"Costos hipotéticos | Falla omitida={respuesta.costo_falso_negativo}"
        f" | Falsa alarma={respuesta.costo_falso_positivo}"
    )
    for modelo in respuesta.modelos:
        lineas.extend(_modelo(modelo))
    return [*lineas, *respuesta.etapas]


def _modelo(modelo: ResultadoModelo) -> list[str]:
    referencia = modelo.referencia
    lineas = [
        f"{modelo.nombre} | precisión={referencia.precision:.3f} recall={referencia.recall:.3f}"
        f" F1={referencia.f1:.3f} matriz={referencia.matriz} costo={referencia.costo}"
    ]
    if modelo.umbral is not None:
        lineas.append(
            f"  Umbral elegido={modelo.umbral} costo en validación={modelo.costo_validacion}"
            f" | matriz en prueba={modelo.ajustado.matriz} costo en prueba={modelo.ajustado.costo}"
        )
    return lineas
