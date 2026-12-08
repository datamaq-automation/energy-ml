"""src/application/marketing/dtos/marketing_request.py — DTO de entrada del caso de uso."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.domain.marketing.value_objects import RANDOM_SEED, TEST_SPLIT_RATIO


class RunMarketingStudyRequest(BaseModel):
    """Parámetros de ejecución para las tareas A, B y C de marketing."""

    dataset_path: str = Field(default="datos/marketing/bank-full.csv")
    download_if_missing: bool = Field(default=True)
    test_size: float = Field(default=TEST_SPLIT_RATIO)
    random_state: int = Field(default=RANDOM_SEED)
    output_dir: str = Field(default="datos/marketing/outputs")
    report_path: str = Field(default="datos/marketing/informe_marketing.md")
