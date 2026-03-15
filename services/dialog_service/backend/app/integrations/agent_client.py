import time
from dataclasses import dataclass

import httpx

from app.core.config import Settings


@dataclass
class AgentReply:
    text: str
    latency_ms: int


class AgentClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def ask(self, text: str, session_id: str) -> AgentReply:
        if not self.settings.yandex_api_key or not self.settings.yandex_agent_id:
            return AgentReply(text='YANDEX_AGENT_ID/YANDEX_API_KEY не настроены. Проверьте env.', latency_ms=0)

        payload = {
            'modelUri': f'gpt://{self.settings.yandex_folder_id}/yandexgpt-lite',
            'completionOptions': {'stream': False, 'temperature': 0.2, 'maxTokens': '1000'},
            'messages': [{'role': 'user', 'text': text}],
        }
        headers = {
            'Authorization': f'Api-Key {self.settings.yandex_api_key}',
            'x-folder-id': self.settings.yandex_folder_id,
        }
        url = f"{self.settings.yandex_base_url.rstrip('/')}/completion"
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        latency = int((time.perf_counter() - t0) * 1000)
        text_resp = data.get('result', {}).get('alternatives', [{}])[0].get('message', {}).get('text', '')
        if not text_resp:
            text_resp = 'Агент вернул пустой ответ.'
        return AgentReply(text=text_resp, latency_ms=latency)
