from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class SessionStartRequest(BaseModel):
    user_label: str = Field(min_length=1, max_length=100)
    role_label: Optional[str] = Field(default=None, max_length=100)


class SessionStartResponse(BaseModel):
    session_id: str
    started_at: datetime


class ChatSendRequest(BaseModel):
    session_id: str
    text: str = Field(min_length=1, max_length=5000)


class ChatSendResponse(BaseModel):
    session_id: str
    user_message_id: str
    assistant_message_id: str
    assistant_text: str
    latency_ms: int
    created_at: datetime


class MessageFeedbackRequest(BaseModel):
    message_id: str
    rating: Literal['like', 'dislike']
    comment: Optional[str] = Field(default=None, max_length=1000)


class SessionCloseRequest(BaseModel):
    session_id: str


class SessionCloseResponse(BaseModel):
    session_id: str
    closed_at: datetime


class SessionItem(BaseModel):
    id: str
    user_label: str
    role_label: Optional[str]
    started_at: datetime
    closed_at: Optional[datetime]
    status: str


class MessageItem(BaseModel):
    id: str
    session_id: str
    role: str
    text: str
    latency_ms: Optional[int]
    created_at: datetime


class FeedbackItem(BaseModel):
    id: str
    message_id: str
    rating: str
    comment: Optional[str]
    created_at: datetime


class SessionDetailResponse(BaseModel):
    session: SessionItem
    messages: list[MessageItem]
    feedback: list[FeedbackItem]


class SessionListResponse(BaseModel):
    items: list[SessionItem]
    total: int


class SessionExportResponse(BaseModel):
    session_id: str
    object_key: str
    exported_at: datetime
    download_url: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    app: str


class ChatTransportChip(BaseModel):
    key: str
    label: str
