from fastapi import APIRouter, Depends, Query

from app.core.config import Settings, get_settings
from app.schemas.api import (
    ChatSendRequest,
    ChatSendResponse,
    HealthResponse,
    MessageFeedbackRequest,
    SessionCloseRequest,
    SessionCloseResponse,
    SessionDetailResponse,
    SessionExportResponse,
    SessionItem,
    SessionListResponse,
    MessageItem,
    FeedbackItem,
    SessionStartRequest,
    SessionStartResponse,
)
from app.services.chat_service import ChatService
from app.deps import get_chat_service

router = APIRouter(prefix='/api')


@router.get('/health', response_model=HealthResponse)
async def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    return HealthResponse(status='ok', app=settings.app_name)


@router.post('/session/start', response_model=SessionStartResponse)
async def start_session(payload: SessionStartRequest, service: ChatService = Depends(get_chat_service)) -> SessionStartResponse:
    session = await service.start_session(payload)
    return SessionStartResponse(session_id=session.id, started_at=session.started_at)


@router.post('/chat/send', response_model=ChatSendResponse)
async def send_chat(payload: ChatSendRequest, service: ChatService = Depends(get_chat_service)) -> ChatSendResponse:
    user_msg, assistant_msg = await service.send_message(payload)
    return ChatSendResponse(
        session_id=payload.session_id,
        user_message_id=user_msg.id,
        assistant_message_id=assistant_msg.id,
        assistant_text=assistant_msg.text,
        latency_ms=assistant_msg.latency_ms or 0,
        created_at=assistant_msg.created_at,
    )


@router.post('/message/feedback')
async def save_feedback(payload: MessageFeedbackRequest, service: ChatService = Depends(get_chat_service)) -> dict[str, str]:
    feedback = await service.save_feedback(payload)
    return {'feedback_id': feedback.id}


@router.post('/session/close', response_model=SessionCloseResponse)
async def close_session(payload: SessionCloseRequest, service: ChatService = Depends(get_chat_service)) -> SessionCloseResponse:
    closed_at = await service.close_session(payload)
    return SessionCloseResponse(session_id=payload.session_id, closed_at=closed_at)


@router.get('/session/{session_id}', response_model=SessionDetailResponse)
async def get_session(session_id: str, service: ChatService = Depends(get_chat_service)) -> SessionDetailResponse:
    session = service.storage.get_session(session_id)
    if not session:
        from fastapi import HTTPException

        raise HTTPException(status_code=404, detail='Session not found')

    messages = service.storage.list_messages(session_id)
    feedback = service.storage.list_feedback(session_id)
    return SessionDetailResponse(
        session=SessionItem(**session.__dict__),
        messages=[MessageItem(**m.__dict__) for m in messages],
        feedback=[FeedbackItem(**f.__dict__) for f in feedback],
    )


@router.get('/admin/sessions', response_model=SessionListResponse)
async def admin_sessions(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    status: str | None = Query(default=None),
    service: ChatService = Depends(get_chat_service),
) -> SessionListResponse:
    sessions = service.storage.list_sessions(limit=limit, offset=offset, status=status)
    return SessionListResponse(items=[SessionItem(**item.__dict__) for item in sessions], total=len(sessions))


@router.get('/admin/session/{session_id}/export', response_model=SessionExportResponse)
async def export_session(session_id: str, service: ChatService = Depends(get_chat_service)) -> SessionExportResponse:
    export = await service.export_session(session_id)
    return SessionExportResponse(session_id=export.session_id, object_key=export.object_key, exported_at=export.created_at)
