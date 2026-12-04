"""src/adapters/mantenimiento/gateways/telemetria_csv.py — Análisis de mantenimiento predictivo."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.domain.mantenimiento.exceptions import DatosInvalidosError
from src.domain.mantenimiento.value_objects import ENTRADAS, ETIQUETA, NUMERICAS

DEFAULT_CSV = Path("datos/mantenimiento/ai4i2020.csv")


class TelemetriaCsvGateway:
    def __init__(self, ruta: Path) -> None:
        self._ruta = ruta

    def cargar(self) -> pd.DataFrame:
        requeridas = {*ENTRADAS, ETIQUETA}
        datos = pd.read_csv(self._ruta, usecols=requeridas.__contains__)
        if faltantes := requeridas.difference(datos.columns):
            raise DatosInvalidosError.columnas_faltantes(faltantes)
        if not datos["Type"].isin(["L", "M", "H"]).all():
            raise DatosInvalidosError.valores_invalidos("Type")
        for columna in (*NUMERICAS, ETIQUETA):
            valores = pd.to_numeric(datos[columna], errors="coerce")
            if not np.isfinite(valores).all():
                raise DatosInvalidosError.valores_invalidos(columna)
            datos[columna] = valores
        if not datos[ETIQUETA].isin([0, 1]).all():
            raise DatosInvalidosError.valores_invalidos(ETIQUETA)
        conteos = datos[ETIQUETA].value_counts()
        if min(conteos.get(0, 0), conteos.get(1, 0)) < 10:
            raise DatosInvalidosError.muestra_insuficiente()
        datos[ETIQUETA] = datos[ETIQUETA].astype(int)
        return datos
