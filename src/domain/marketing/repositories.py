"""src/domain/marketing/repositories.py — Puertos: de dónde salen los datos y quién modela.

El dominio no conoce pandas: la tabla de clientes es un tipo opaco (`Datos`)
que solo el adaptador concreto sabe manejar.
"""

from __future__ import annotations

from typing import Protocol, TypeVar

from src.domain.marketing.value_objects import (
    DiagnosticoK,
    EscenarioCampana,
    MetricasModelo,
    PerfilSegmento,
    PuntoCampana,
)

DatosClientes = TypeVar("DatosClientes", covariant=True)
Datos = TypeVar("Datos")


class RepositorioClientes(Protocol[DatosClientes]):
    """Fuente de la tabla Bank Marketing (UCI #222)."""

    def cargar(self) -> DatosClientes:
        """Devuelve la tabla cruda de clientes, con la etiqueta `y`."""
        ...


class ModeladorCampana(Protocol[Datos]):
    """Motor de aprendizaje automático para las Tareas A, B y C."""

    def contar_filas(self, crudo: Datos) -> int:
        """Cantidad de clientes cargados."""
        ...

    def tasa_general(self, crudo: Datos) -> float:
        """Proporción de clientes que aceptaron la oferta."""
        ...

    def diagnosticar_k(self, crudo: Datos) -> list[DiagnosticoK]:
        """Tarea A: inercia y silueta de K-means para cada k candidato."""
        ...

    def perfilar_segmentos(self, crudo: Datos, k: int) -> list[PerfilSegmento]:
        """Tarea A: segmenta con k grupos y describe cada uno (la etiqueta solo interpreta)."""
        ...

    def evaluar_modelos(self, crudo: Datos) -> list[MetricasModelo]:
        """Tarea B: split estratificado, entrena con train y mide sobre test."""
        ...

    def curva_validacion(
        self, crudo: Datos, modelo: str, costo: float, beneficio: float
    ) -> list[PuntoCampana]:
        """Tarea C: curva con probabilidades fuera de muestra de train (para elegir el %)."""
        ...

    def curva_test(
        self, crudo: Datos, modelo: str, costo: float, beneficio: float
    ) -> list[PuntoCampana]:
        """Tarea C: curva sobre test, frente a llamar al azar."""
        ...

    def graficar(
        self,
        crudo: Datos,
        diagnosticos: list[DiagnosticoK],
        escenarios: list[EscenarioCampana],
        modelo: str,
        destino: str,
    ) -> list[str]:
        """Guarda codo/silueta, matriz, calibración y curvas de campaña; devuelve las rutas."""
        ...
