from dataclasses import dataclass
from typing import Any

import httpx

from app.core.config import Settings


@dataclass
class TariffPrecalcResult:
    supported: bool
    payload: dict[str, Any] | None = None


class TariffEngineClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def precalc(self, session_id: str, context: dict[str, Any]) -> TariffPrecalcResult:
        if not self.settings.tariff_engine_enabled or not self.settings.tariff_engine_base_url:
            return TariffPrecalcResult(supported=False)

        headers = {}
        if self.settings.tariff_engine_api_key:
            headers['Authorization'] = f'Bearer {self.settings.tariff_engine_api_key}'

        async with httpx.AsyncClient(timeout=self.settings.tariff_engine_timeout_sec) as client:
            response = await client.post(
                f"{self.settings.tariff_engine_base_url.rstrip('/')}/internal/precalc",
                json={'session_id': session_id, 'context': context},
                headers=headers,
            )
            response.raise_for_status()
            return TariffPrecalcResult(supported=True, payload=response.json())
