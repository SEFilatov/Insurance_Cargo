from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class SessionRecord:
    id: str
    user_label: str
    role_label: Optional[str]
    started_at: datetime
    closed_at: Optional[datetime]
    status: str


@dataclass
class MessageRecord:
    id: str
    session_id: str
    role: str
    text: str
    latency_ms: Optional[int]
    created_at: datetime


@dataclass
class FeedbackRecord:
    id: str
    message_id: str
    rating: str
    comment: Optional[str]
    created_at: datetime


@dataclass
class ExportRecord:
    id: str
    session_id: str
    object_key: str
    created_at: datetime
