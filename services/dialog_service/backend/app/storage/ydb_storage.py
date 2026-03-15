from app.storage.base import Storage


class YDBStorage(Storage):
    """Placeholder adapter for YDB.

    Current MVP keeps SQLite default for local development.
    This adapter exists to keep integration boundary stable for production wiring.
    """

    def __init__(self, endpoint: str, database: str) -> None:
        self.endpoint = endpoint
        self.database = database

    def init(self) -> None:
        raise NotImplementedError('YDB adapter should be wired with table API in production environment')

    def create_session(self, session):
        raise NotImplementedError

    def get_session(self, session_id: str):
        raise NotImplementedError

    def list_sessions(self, limit: int, offset: int, status: str | None):
        raise NotImplementedError

    def close_session(self, session_id: str, closed_at_iso: str) -> None:
        raise NotImplementedError

    def create_message(self, message):
        raise NotImplementedError

    def list_messages(self, session_id: str):
        raise NotImplementedError

    def save_feedback(self, feedback):
        raise NotImplementedError

    def list_feedback(self, session_id: str):
        raise NotImplementedError

    def save_export(self, export):
        raise NotImplementedError
