"""src/infrastructure/sklearn/educacion_evaluador.py — Evaluador territorial educativo usando pandas y scikit-learn."""

from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.domain.educacion.entities import Escuela
from src.domain.educacion.value_objects import FiltroTerritorial, IndicadorEducativo, PuntajePrioridad
from src.infrastructure.settings.logger import logger


class EducacionEvaluadorSklearn:
    """Implementa EvaluadorTerritorialEducativo con procesamiento tabular (pandas) y sklearn (StandardScaler)."""

    def extraer_escuelas(self, datos: pd.DataFrame, filtro: FiltroTerritorial) -> list[Escuela]:
        """Extrae, filtra y transforma un DataFrame de escuelas en entidades Escuela con indicadores normalizados."""
        if datos is None or datos.empty:
            logger.warning("DataFrame de escuelas vacío o nulo recibido en extraer_escuelas.")
            return []

        df = self._filtrar_dataframe(datos, filtro)
        if df.empty:
            return []

        cols_ind = self._obtener_columnas_indicadores(df)
        if cols_ind:
            escuelas = self._construir_escuelas_con_scaler(df, cols_ind, filtro.departamento)
        else:
            escuelas = self._construir_escuelas_base(df, filtro.departamento)

        logger.info("Extraídas %d escuelas con sklearn StandardScaler para departamento %s", len(escuelas), filtro.departamento)
        return escuelas

    def evaluar_departamento(self, datos: pd.DataFrame, departamento: str) -> list[PuntajePrioridad]:
        """Calcula puntajes y prioridades para todas las escuelas de un departamento."""
        if datos is None or datos.empty:
            return []

        df = datos.copy()
        if "departamento" in df.columns and departamento and departamento.lower() != "todos":
            df = df[df["departamento"].str.lower() == departamento.lower()]

        filtro = FiltroTerritorial(departamento=departamento, nivel_socioeconomico="Todos", matricula_minima=0)
        escuelas = self.extraer_escuelas(df, filtro)

        puntajes: list[PuntajePrioridad] = [
            PuntajePrioridad(
                puntaje_total=e.puntaje_total,
                nivel=e.nivel_prioridad,
                cantidad_indicadores=len(e.indicadores),
            )
            for e in escuelas
        ]

        logger.info("Evaluado departamento %s: %d puntajes de prioridad calculados", departamento, len(puntajes))
        return puntajes

    def _filtrar_dataframe(self, datos: pd.DataFrame, filtro: FiltroTerritorial) -> pd.DataFrame:
        """Aplica filtros territoriales, socioeconómicos y de matrícula al DataFrame."""
        df = datos.copy()
        if "departamento" in df.columns and filtro.departamento and filtro.departamento.lower() != "todos":
            df = df[df["departamento"].str.lower() == filtro.departamento.lower()]

        if "nivel_socioeconomico" in df.columns and filtro.nivel_socioeconomico and filtro.nivel_socioeconomico.lower() != "todos":
            df = df[df["nivel_socioeconomico"].str.lower() == filtro.nivel_socioeconomico.lower()]

        if "matricula" in df.columns:
            df = df[df["matricula"] >= filtro.matricula_minima]
        return df

    def _obtener_columnas_indicadores(self, df: pd.DataFrame) -> list[str]:
        """Identifica las columnas numéricas relevantes para indicadores de vulnerabilidad."""
        posibles = ["desercion", "repitencia", "sobreedad", "vulnerabilidad", "indice_vulnerabilidad"]
        cols_ind = [c for c in posibles if c in df.columns]
        if not cols_ind:
            excluir = {"cue", "matricula", "codigo"}
            cols_ind = [c for c in df.select_dtypes(include="number").columns if c.lower() not in excluir]
        return cols_ind

    def _construir_escuelas_con_scaler(self, df: pd.DataFrame, cols_ind: list[str], depto_default: str) -> list[Escuela]:
        """Construye entidades Escuela escalando los indicadores mediante StandardScaler."""
        scaler = StandardScaler()
        scaled_matrix = scaler.fit_transform(df[cols_ind].fillna(0.0))
        escuelas: list[Escuela] = []

        for idx, (_, row) in enumerate(df.iterrows()):
            cue = str(row.get("cue", row.get("CUE", f"CUE-{idx:05d}")))
            nombre = str(row.get("nombre", row.get("Nombre", f"Escuela {idx}")))
            depto = str(row.get("departamento", row.get("Departamento", depto_default)))
            mat = int(row.get("matricula", row.get("Matricula", 100)))

            indicadores: list[IndicadorEducativo] = []
            for c_idx, col_name in enumerate(cols_ind):
                val_original = float(row[col_name]) if pd.notna(row[col_name]) else 0.0
                val_escalado = float(scaled_matrix[idx, c_idx])
                valor_ind = max(0.0, min(100.0, abs(val_escalado) * 25.0 + val_original if val_original <= 100 else val_original))
                indicadores.append(IndicadorEducativo(nombre=col_name, valor=valor_ind, peso=1.0))

            if not indicadores:
                indicadores.append(IndicadorEducativo(nombre="vulnerabilidad_general", valor=50.0, peso=1.0))

            escuela = Escuela(cue=cue, nombre=nombre, departamento=depto, matricula=mat, indicadores=indicadores)
            escuela.evaluar_prioridad()
            escuelas.append(escuela)

        return escuelas

    def _construir_escuelas_base(self, df: pd.DataFrame, depto_default: str) -> list[Escuela]:
        """Construye entidades Escuela con indicador base cuando no hay columnas numéricas."""
        escuelas: list[Escuela] = []
        for idx, (_, row) in enumerate(df.iterrows()):
            cue = str(row.get("cue", row.get("CUE", f"CUE-{idx:05d}")))
            nombre = str(row.get("nombre", row.get("Nombre", f"Escuela {idx}")))
            depto = str(row.get("departamento", row.get("Departamento", depto_default)))
            mat = int(row.get("matricula", row.get("Matricula", 100)))

            indicadores = [IndicadorEducativo(nombre="vulnerabilidad_base", valor=50.0, peso=1.0)]
            escuela = Escuela(cue=cue, nombre=nombre, departamento=depto, matricula=mat, indicadores=indicadores)
            escuela.evaluar_prioridad()
            escuelas.append(escuela)
        return escuelas
