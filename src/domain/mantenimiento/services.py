"""src/domain/mantenimiento/services.py — Análisis de mantenimiento predictivo."""

from itertools import groupby

from src.domain.mantenimiento.value_objects import COSTO_FN, COSTO_FP, Candidato


def costo_errores(falsos_negativos: int, falsos_positivos: int) -> int:
    return COSTO_FN * falsos_negativos + COSTO_FP * falsos_positivos


def umbral_minimo(etiquetas: list[int], probabilidades: list[float]) -> tuple[float, int]:
    """Evalúa cada decisión posible. En empate conserva el umbral mayor."""
    pares = sorted(zip(probabilidades, etiquetas, strict=True), reverse=True)
    costo = costo_errores(sum(etiquetas), 0)
    mejor = (1.000001, costo)  # Un umbral mayor que 1 desactiva todas las alarmas.
    for umbral, registros in groupby(pares, key=lambda par: par[0]):
        for _, etiqueta in registros:
            costo += COSTO_FP if etiqueta == 0 else -COSTO_FN
        if costo < mejor[1]:
            mejor = (umbral, costo)
    return mejor


def elegir_codo(candidatos: list[Candidato]) -> int:
    """Mayor distancia por debajo de la recta entre los extremos de la curva."""
    primero, ultimo = candidatos[0], candidatos[-1]

    def distancia(candidato: Candidato) -> float:
        avance = (candidato.k - primero.k) / (ultimo.k - primero.k)
        recta = primero.inercia + avance * (ultimo.inercia - primero.inercia)
        return recta - candidato.inercia

    return max(candidatos, key=distancia).k
