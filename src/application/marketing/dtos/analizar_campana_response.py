"""src/application/marketing/dtos/analizar_campana_response.py — Salida del caso de uso."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class DiagnosticoKDTO(BaseModel):
    """Una fila del diagnóstico de K-means."""

    model_config = ConfigDict(frozen=True)

    k: int
    inercia: float
    silueta: float


class SegmentoDTO(BaseModel):
    """Perfil, tamaño y tasa de aceptación (IC 95 %) de un segmento."""

    model_config = ConfigDict(frozen=True)

    segmento: int
    clientes: int
    proporcion: float
    aceptaciones: int
    tasa: float
    ic_inferior: float
    ic_superior: float
    comparacion: str
    edad_mediana: float
    saldo_mediano: float
    empleo_principal: str
    educacion_principal: str


class MetricasModeloDTO(BaseModel):
    """Métricas de la clase "yes" de un modelo sobre test."""

    model_config = ConfigDict(frozen=True)

    modelo: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    pr_auc: float
    brier: float


class PuntoCampanaDTO(BaseModel):
    """Llamar al porcentaje superior según el modelo, frente a llamar al azar."""

    model_config = ConfigDict(frozen=True)

    porcentaje: float
    llamadas: int
    aceptaciones_modelo: float
    captura_modelo: float
    beneficio_modelo: float
    aceptaciones_azar: float
    beneficio_azar: float


class EscenarioDTO(BaseModel):
    """Un beneficio supuesto, el % elegido con train y su resultado en test."""

    model_config = ConfigDict(frozen=True)

    beneficio_aceptacion: float
    costo_llamada: float
    porcentaje_elegido: float
    beneficio_test: float
    puntos: list[PuntoCampanaDTO]


class AnalizarCampanaResponse(BaseModel):
    """Resultados de las Tareas A, B y C listos para presentar."""

    model_config = ConfigDict(frozen=True)

    id_informe: str
    clientes: int
    tasa_general: float
    mejor_k: int
    diagnosticos: list[DiagnosticoKDTO]
    segmentos: list[SegmentoDTO]
    metricas: list[MetricasModeloDTO]
    mejor_modelo: str
    matriz_confusion: list[list[int]]
    escenarios: list[EscenarioDTO]
    graficos: list[str]
    eventos: list[str]
