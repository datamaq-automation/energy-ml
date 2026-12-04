"""src/infrastructure/sklearn/mantenimiento_grupos.py — Análisis de mantenimiento predictivo."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.domain.mantenimiento.exceptions import DatosInvalidosError
from src.domain.mantenimiento.services import elegir_codo
from src.domain.mantenimiento.value_objects import (
    ENTRADAS,
    ETIQUETA,
    NUMERICAS,
    SEMILLA,
    Agrupamiento,
    Candidato,
    Grupo,
)
from src.infrastructure.sklearn.mantenimiento_preprocesamiento import preparar_telemetria


def agrupar(datos: pd.DataFrame) -> Agrupamiento:
    x = preparar_telemetria().fit_transform(datos.loc[:, list(ENTRADAS)])
    if len(np.unique(x, axis=0)) < 6:
        raise DatosInvalidosError("K-means necesita al menos seis filas de telemetría distintas.")
    candidatos = []
    asignaciones = {}
    for k in range(2, 7):
        modelo = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA)
        grupos = modelo.fit_predict(x)
        silueta = silhouette_score(x, grupos)
        candidatos.append(Candidato(k, float(modelo.inertia_), float(silueta)))
        asignaciones[k] = grupos

    k_codo = elegir_codo(candidatos)
    k_silueta = max(candidatos, key=lambda candidato: candidato.silueta).k
    grupos = [
        _perfil(numero, datos.loc[asignaciones[k_silueta] == numero]) for numero in range(k_silueta)
    ]
    return Agrupamiento(candidatos, k_codo, k_silueta, grupos)


def _perfil(numero: int, filas: pd.DataFrame) -> Grupo:
    """Describe las medidas originales y consulta las fallas una vez formados los grupos."""
    return Grupo(
        numero=numero,
        filas=len(filas),
        fallas=float(filas[ETIQUETA].mean()),
        medias={columna: float(filas[columna].mean()) for columna in NUMERICAS},
        tipos={
            str(tipo): float(fraccion)
            for tipo, fraccion in filas["Type"].value_counts(normalize=True).items()
        },
    )
