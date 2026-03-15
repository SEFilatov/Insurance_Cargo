import logging

from app.core.config import Settings
from app.storage.base import Storage
from app.storage.sqlite_storage import SQLiteStorage
from app.storage.ydb_storage import YDBStorage

logger = logging.getLogger(__name__)


def build_storage(settings: Settings) -> Storage:
    if settings.storage_backend.lower() == 'ydb' and settings.ydb_endpoint and settings.ydb_database:
        try:
            storage = YDBStorage(settings.ydb_endpoint, settings.ydb_database)
            storage.init()
            return storage
        except Exception as exc:
            logger.warning('YDB init failed, fallback to SQLite: %s', exc)
    storage = SQLiteStorage(settings.sqlite_path)
    storage.init()
    return storage
