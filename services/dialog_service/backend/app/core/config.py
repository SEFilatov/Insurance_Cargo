from functools import lru_cache
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')

    app_env: str = Field(default='local', alias='APP_ENV')
    app_name: str = Field(default='dialog-mvp', alias='APP_NAME')
    port: int = Field(default=8080, alias='PORT')
    log_level: str = Field(default='INFO', alias='LOG_LEVEL')
    app_secret_key: str = Field(default='change-me', alias='APP_SECRET_KEY')
    cors_allowed_origins: str = Field(default='*', alias='CORS_ALLOWED_ORIGINS')

    yandex_api_key: str = Field(default='', alias='YANDEX_API_KEY')
    yandex_folder_id: str = Field(default='', alias='YANDEX_FOLDER_ID')
    yandex_agent_id: str = Field(default='', alias='YANDEX_AGENT_ID')
    yandex_base_url: str = Field(default='https://llm.api.cloud.yandex.net/v1', alias='YANDEX_BASE_URL')

    storage_backend: str = Field(default='sqlite', alias='STORAGE_BACKEND')
    sqlite_path: str = Field(default='dialog_service.db', alias='SQLITE_PATH')

    ydb_endpoint: str = Field(default='', alias='YDB_ENDPOINT')
    ydb_database: str = Field(default='', alias='YDB_DATABASE')

    s3_endpoint: str = Field(default='', alias='S3_ENDPOINT')
    s3_bucket: str = Field(default='', alias='S3_BUCKET')
    s3_access_key: str = Field(default='', alias='S3_ACCESS_KEY')
    s3_secret_key: str = Field(default='', alias='S3_SECRET_KEY')

    tariff_engine_enabled: bool = Field(default=False, alias='TARIFF_ENGINE_ENABLED')
    tariff_engine_base_url: str = Field(default='', alias='TARIFF_ENGINE_BASE_URL')
    tariff_engine_timeout_sec: float = Field(default=2.0, alias='TARIFF_ENGINE_TIMEOUT_SEC')
    tariff_engine_api_key: str = Field(default='', alias='TARIFF_ENGINE_API_KEY')

    frontend_public_api_base: str = Field(default='/api', alias='FRONTEND_PUBLIC_API_BASE')

    @property
    def cors_origins(self) -> List[str]:
        raw = self.cors_allowed_origins.strip()
        if raw == '*':
            return ['*']
        return [origin.strip() for origin in raw.split(',') if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
