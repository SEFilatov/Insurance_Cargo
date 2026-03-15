from abc import ABC, abstractmethod
from typing import Optional

from app.storage.models import ExportRecord, FeedbackRecord, MessageRecord, SessionRecord


class Storage(ABC):
    @abstractmethod
    def init(self) -> None:
        ...

    @abstractmethod
    def create_session(self, session: SessionRecord) -> None:
        ...

    @abstractmethod
    def get_session(self, session_id: str) -> Optional[SessionRecord]:
        ...

    @abstractmethod
    def list_sessions(self, limit: int, offset: int, status: Optional[str]) -> list[SessionRecord]:
        ...

    @abstractmethod
    def close_session(self, session_id: str, closed_at_iso: str) -> None:
        ...

    @abstractmethod
    def create_message(self, message: MessageRecord) -> None:
        ...

    @abstractmethod
    def list_messages(self, session_id: str) -> list[MessageRecord]:
        ...

    @abstractmethod
    def save_feedback(self, feedback: FeedbackRecord) -> None:
        ...

    @abstractmethod
    def list_feedback(self, session_id: str) -> list[FeedbackRecord]:
        ...

    @abstractmethod
    def save_export(self, export: ExportRecord) -> None:
        ...
