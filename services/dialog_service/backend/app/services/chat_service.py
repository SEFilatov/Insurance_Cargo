import logging
import re
import uuid
from datetime import datetime, timezone

from fastapi import HTTPException

from app.core.logging import log_event
from app.integrations.agent_client import AgentClient
from app.integrations.object_storage_client import ObjectStorageClient
from app.integrations.tariff_engine_client import TariffEngineClient
from app.schemas.api import ChatSendRequest, MessageFeedbackRequest, SessionCloseRequest, SessionStartRequest
from app.storage.base import Storage
from app.storage.models import ExportRecord, FeedbackRecord, MessageRecord, SessionRecord

logger = logging.getLogger(__name__)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


TRANSPORT_KEYWORDS = {
    'автомобильный': ('auto', 'Авто'),
    'железнодорожный': ('rail', 'Ж/Д'),
    'авиационный': ('air', 'Авиа'),
    'морской': ('sea', 'Море'),
}


def detect_transport_chips(text: str) -> list[dict[str, str]]:
    lowered = text.lower()
    chips = []
    for keyword, (key, label) in TRANSPORT_KEYWORDS.items():
        if re.search(rf'\\b{keyword}\\w*', lowered):
            chips.append({'key': key, 'label': label})
    return chips


class ChatService:
    def __init__(self, storage: Storage, agent: AgentClient, tariff: TariffEngineClient, object_storage: ObjectStorageClient) -> None:
        self.storage = storage
        self.agent = agent
        self.tariff = tariff
        self.object_storage = object_storage

    async def start_session(self, payload: SessionStartRequest) -> SessionRecord:
        session = SessionRecord(
            id=str(uuid.uuid4()),
            user_label=payload.user_label,
            role_label=payload.role_label,
            started_at=utcnow(),
            closed_at=None,
            status='active',
        )
        self.storage.create_session(session)
        log_event(logger, 'session_started', session_id=session.id, user_label=session.user_label, status='ok')
        return session

    async def send_message(self, payload: ChatSendRequest) -> tuple[MessageRecord, MessageRecord]:
        session = self.storage.get_session(payload.session_id)
        if not session:
            raise HTTPException(status_code=404, detail='Session not found')

        user_message = MessageRecord(
            id=str(uuid.uuid4()),
            session_id=payload.session_id,
            role='user',
            text=payload.text,
            latency_ms=None,
            created_at=utcnow(),
        )
        self.storage.create_message(user_message)
        log_event(logger, 'user_message_received', session_id=payload.session_id, message_id=user_message.id, status='ok')

        log_event(logger, 'agent_request_started', session_id=payload.session_id, message_id=user_message.id, status='started')
        agent_reply = await self.agent.ask(payload.text, payload.session_id)

        assistant_message = MessageRecord(
            id=str(uuid.uuid4()),
            session_id=payload.session_id,
            role='assistant',
            text=agent_reply.text,
            latency_ms=agent_reply.latency_ms,
            created_at=utcnow(),
        )
        self.storage.create_message(assistant_message)

        log_event(
            logger,
            'agent_response_received',
            session_id=payload.session_id,
            message_id=assistant_message.id,
            latency_ms=agent_reply.latency_ms,
            details={'transport_chips': detect_transport_chips(agent_reply.text)},
            status='ok',
        )

        if self.tariff.settings.tariff_engine_enabled:
            await self.tariff.precalc(payload.session_id, {'assistant_message_id': assistant_message.id})

        return user_message, assistant_message

    async def save_feedback(self, payload: MessageFeedbackRequest) -> FeedbackRecord:
        feedback = FeedbackRecord(
            id=str(uuid.uuid4()),
            message_id=payload.message_id,
            rating=payload.rating,
            comment=payload.comment,
            created_at=utcnow(),
        )
        self.storage.save_feedback(feedback)
        log_event(logger, 'feedback_saved', message_id=payload.message_id, status='ok')
        return feedback

    async def close_session(self, payload: SessionCloseRequest) -> datetime:
        closed_at = utcnow()
        self.storage.close_session(payload.session_id, closed_at.isoformat())
        log_event(logger, 'session_closed', session_id=payload.session_id, status='ok')
        return closed_at

    async def export_session(self, session_id: str) -> ExportRecord:
        session = self.storage.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail='Session not found')
        messages = self.storage.list_messages(session_id)
        feedback = self.storage.list_feedback(session_id)
        payload = {
            'session': session.__dict__,
            'messages': [m.__dict__ for m in messages],
            'feedback': [f.__dict__ for f in feedback],
        }
        key = f'transcripts/{session_id}-{int(utcnow().timestamp())}.json'
        self.object_storage.upload_json(key, payload)
        export = ExportRecord(id=str(uuid.uuid4()), session_id=session_id, object_key=key, created_at=utcnow())
        self.storage.save_export(export)
        log_event(logger, 'session_exported', session_id=session_id, status='ok', details={'object_key': key})
        return export
