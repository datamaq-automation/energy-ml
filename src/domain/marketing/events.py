"""src/domain/marketing/events.py — Eventos de dominio del flujo de marketing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class MarketingEvent:
    """Evento inmutable emitido al completar una etapa del análisis."""

    event_name: str
    occurred_at: datetime
    detail: str


def build_marketing_event(event_name: str, detail: str) -> MarketingEvent:
    """Construye un evento de dominio con marca temporal UTC."""
    return MarketingEvent(
        event_name=event_name,
        occurred_at=datetime.now(tz=timezone.utc),
        detail=detail,
    )
