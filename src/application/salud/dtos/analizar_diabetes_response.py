"""src/application/salud/dtos/analizar_diabetes_response.py — Contrato de salida de salud."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class FaltantesColumnaDTO(BaseModel):
    """Resumen de faltantes antes y después de imputar por columna."""

    model_config = ConfigDict(frozen=True)

    columna: str
    es_cero_faltante: bool
    faltantes_antes: int
    porcentaje_antes: float
    faltantes_despues: int
    porcentaje_despues: float
    mediana_imputada: float


class MetricaKDTO(BaseModel):
    """Inercia y silueta de K-means para un k evaluado."""

    model_config = ConfigDict(frozen=True)

    k: int
    inertia: float
    silhouette: float


class PerfilClinicoDTO(BaseModel):
    """Perfil clínico de un cluster y su tasa post-hoc de diabetes."""

    model_config = ConfigDict(frozen=True)

    cluster_id: int
    patient_count: int
    pregnancies_mean: float
    glucose_mean: float
    blood_pressure_mean: float
    skin_thickness_mean: float
    insulin_mean: float
    bmi_mean: float
    dpf_mean: float
    age_mean: float
    diabetes_rate: float
    clinical_description: str


class EscenarioCostoDTO(BaseModel):
    """Resultado en test con umbral p* calibrado únicamente en train."""

    model_config = ConfigDict(frozen=True)

    nombre: str
    costo_fn: float
    costo_fp: float
    umbral_optimo: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]
    costo_total_test: float
    costo_por_paciente_test: float
    costo_umbral_05_test: float


class ModeloSupervisadoDTO(BaseModel):
    """Métricas de clasificación sobre clase 1 (diabetes) en test."""

    model_config = ConfigDict(frozen=True)

    model_name: str
    includes_glucose: bool
    selected_depth: int | None
    accuracy: float
    pr_auc: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]
    cost_scenarios: list[EscenarioCostoDTO]


class AnalizarDiabetesResponse(BaseModel):
    """Resultados de limpieza y Tareas A, B y C listos para presentar."""

    model_config = ConfigDict(frozen=True)

    id_informe: str
    pacientes: int
    best_k: int
    faltantes: list[FaltantesColumnaDTO]
    metricas_k: list[MetricaKDTO]
    perfiles: list[PerfilClinicoDTO]
    modelos: list[ModeloSupervisadoDTO]
    graficos: list[str]
    eventos: list[str]
