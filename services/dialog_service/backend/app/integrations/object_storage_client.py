import json
from typing import Any

import boto3

from app.core.config import Settings


class ObjectStorageClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def upload_json(self, key: str, payload: dict[str, Any]) -> str:
        if not all([self.settings.s3_endpoint, self.settings.s3_bucket, self.settings.s3_access_key, self.settings.s3_secret_key]):
            return ''
        session = boto3.session.Session()
        client = session.client(
            service_name='s3',
            endpoint_url=self.settings.s3_endpoint,
            aws_access_key_id=self.settings.s3_access_key,
            aws_secret_access_key=self.settings.s3_secret_key,
        )
        client.put_object(Bucket=self.settings.s3_bucket, Key=key, Body=json.dumps(payload, ensure_ascii=False).encode('utf-8'))
        return f"{self.settings.s3_endpoint}/{self.settings.s3_bucket}/{key}"
