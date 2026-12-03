"""tests/integration/test_lifespan_ssh.py — El lifespan sincroniza el VPS solo en modo SSH."""

import asyncio
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi import FastAPI

import src.infrastructure.mediciones_factory as fabrica
from src.infrastructure.fastapi import lifespan as lifespan_mod
from src.infrastructure.settings.config import Settings, get_settings
from src.infrastructure.ssh.medicion_repository import SshMedicionRepository


def _ejecutar_lifespan(app: FastAPI) -> None:
    async def _ciclo() -> None:
        async with lifespan_mod.lifespan(app):
            pass

    asyncio.run(_ciclo())


def _preparar(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fuente: str,
    get_mediciones: Callable[[Settings], object],
) -> None:
    """Aísla el lifespan: settings con la fuente pedida, sin entrenar modelos reales."""
    settings = get_settings().model_copy(
        update={"MEDICIONES_SOURCE": fuente, "MODELOS_DIR": tmp_path / "modelos"}
    )
    monkeypatch.setattr(lifespan_mod, "get_settings", lambda: settings)
    monkeypatch.setattr(lifespan_mod, "cargar_modelos", lambda _dir: {})
    monkeypatch.setattr(fabrica, "get_mediciones", get_mediciones)


def test_lifespan_ssh_sincroniza_una_vez(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repo = SshMedicionRepository(tmp_path / "cache")
    llamadas: list[str] = []
    monkeypatch.setattr(repo, "sincronizar", lambda: llamadas.append("sincronizar"))
    _preparar(monkeypatch, tmp_path, "ssh", lambda _settings: repo)

    _ejecutar_lifespan(FastAPI())

    assert llamadas == ["sincronizar"]


def test_lifespan_local_no_consulta_el_vps(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def _no_debe_llamarse(_settings: Settings) -> object:
        raise AssertionError("en modo local no se debe consultar el repositorio VPS")

    _preparar(monkeypatch, tmp_path, "local", _no_debe_llamarse)

    _ejecutar_lifespan(FastAPI())
