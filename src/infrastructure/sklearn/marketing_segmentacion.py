"""src/infrastructure/sklearn/marketing_segmentacion.py — Tarea A: K-means sobre el perfil del cliente.

La etiqueta no entra al modelo: solo se usa después, para interpretar cada segmento.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline

from src.domain.marketing.services import comparar_con_tasa, intervalo_wilson
from src.domain.marketing.value_objects import (
    K_MAX,
    K_MIN,
    MUESTRA_SILUETA,
    SEMILLA,
    DiagnosticoK,
    PerfilSegmento,
)
from src.infrastructure.sklearn.marketing_preparacion import (
    codificar_etiqueta,
    preprocesador_segmentos,
)


def diagnosticar_k(crudo: pd.DataFrame) -> list[DiagnosticoK]:
    """Inercia (codo) y silueta para k en [K_MIN, K_MAX]. La silueta usa una muestra."""
    matriz = preprocesador_segmentos().fit_transform(crudo)
    muestra = MUESTRA_SILUETA if len(crudo) > MUESTRA_SILUETA else None
    diagnosticos: list[DiagnosticoK] = []
    for k in range(K_MIN, K_MAX + 1):
        modelo = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA)
        etiquetas = modelo.fit_predict(matriz)
        silueta = silhouette_score(matriz, etiquetas, sample_size=muestra, random_state=SEMILLA)
        diagnosticos.append(DiagnosticoK(k, float(modelo.inertia_ or 0.0), float(silueta)))
    return diagnosticos


def asignar_segmentos(crudo: pd.DataFrame, k: int) -> np.ndarray:
    """Segmento de cada cliente con k grupos."""
    pipeline = Pipeline(
        steps=[
            ("prep", preprocesador_segmentos()),
            ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=SEMILLA)),
        ]
    )
    return np.asarray(pipeline.fit_predict(crudo), dtype=int)


def _proporcion_principal(columna: pd.Series) -> str:
    """Valor más frecuente y su proporción, p. ej. 'management (33%)'."""
    proporciones = columna.value_counts(normalize=True)
    return f"{proporciones.index[0]} ({proporciones.iloc[0]:.0%})"


def perfilar_segmentos(crudo: pd.DataFrame, k: int) -> list[PerfilSegmento]:
    """Tamaño, tasa de aceptación con IC de Wilson y perfil de cada segmento."""
    segmentos = asignar_segmentos(crudo, k)
    y = codificar_etiqueta(crudo).to_numpy()
    tasa_general = float(y.mean())
    perfiles: list[PerfilSegmento] = []
    for segmento in sorted(np.unique(segmentos)):
        mascara = segmentos == segmento
        grupo = crudo.loc[mascara]
        clientes = int(mascara.sum())
        aceptaciones = int(y[mascara].sum())
        inferior, superior = intervalo_wilson(aceptaciones, clientes)
        perfiles.append(
            PerfilSegmento(
                segmento=int(segmento),
                clientes=clientes,
                proporcion=clientes / len(crudo),
                aceptaciones=aceptaciones,
                tasa=aceptaciones / clientes,
                ic_inferior=inferior,
                ic_superior=superior,
                comparacion=comparar_con_tasa(inferior, superior, tasa_general),
                edad_mediana=float(grupo["age"].median()),
                saldo_mediano=float(grupo["balance"].median()),
                empleo_principal=_proporcion_principal(grupo["job"]),
                educacion_principal=_proporcion_principal(grupo["education"]),
            )
        )
    return perfiles
