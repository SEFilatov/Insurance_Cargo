from functools import lru_cache

from app.core.config import get_settings
from app.integrations.agent_client import AgentClient
from app.integrations.object_storage_client import ObjectStorageClient
from app.integrations.tariff_engine_client import TariffEngineClient
from app.services.chat_service import ChatService
from app.storage.factory import build_storage


@lru_cache
def get_chat_service() -> ChatService:
    settings = get_settings()
    storage = build_storage(settings)
    return ChatService(
        storage=storage,
        agent=AgentClient(settings),
        tariff=TariffEngineClient(settings),
        object_storage=ObjectStorageClient(settings),
    )
