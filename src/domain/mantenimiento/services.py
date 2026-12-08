"""src/domain/mantenimiento/services.py — Reglas puras: anti-fuga y lectura de negocio de los clusters."""

from __future__ import annotations

from src.domain.mantenimiento.exceptions import FugaDeDatosError
from src.domain.mantenimiento.value_objects import FORBIDDEN_COLUMNS


def validate_no_data_leakage(feature_columns: list[str] | tuple[str, ...]) -> None:
    """Verifica que ninguna variable prohibida (fuga de datos) esté presente en X."""
    forbidden_set = {col.lower().strip() for col in FORBIDDEN_COLUMNS}
    leaked = [col for col in feature_columns if col.lower().strip() in forbidden_set]
    if leaked:
        raise FugaDeDatosError(leaked)


def describe_cluster_maintenance_profile(
    torque_mean: float,
    rotational_speed_mean: float,
    tool_wear_mean: float,
    air_temp_mean: float,
    process_temp_mean: float,
) -> str:
    """Genera una descripción en lenguaje de mantenimiento industrial según los centroides."""
    if torque_mean >= 50.0 and rotational_speed_mean < 1400:
        perfil = "Torque alto con velocidad baja: condición de sobrecarga mecánica"
    elif tool_wear_mean >= 180.0:
        perfil = "Desgaste avanzado de herramienta: riesgo de falla por fatiga"
    elif air_temp_mean >= 303.0 or process_temp_mean >= 312.0:
        perfil = "Temperaturas elevadas: riesgo de sobrecalentamiento"
    elif rotational_speed_mean >= 2000:
        perfil = "Alta velocidad rotacional: posible vibración excesiva"
    else:
        perfil = "Operación normal: parámetros dentro de rangos estándar"
    return perfil
