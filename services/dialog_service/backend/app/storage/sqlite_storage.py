import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

from app.storage.base import Storage
from app.storage.models import ExportRecord, FeedbackRecord, MessageRecord, SessionRecord


class SQLiteStorage(Storage):
    def __init__(self, db_path: str) -> None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                  id TEXT PRIMARY KEY,
                  user_label TEXT NOT NULL,
                  role_label TEXT,
                  started_at TEXT NOT NULL,
                  closed_at TEXT,
                  status TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                  id TEXT PRIMARY KEY,
                  session_id TEXT NOT NULL,
                  role TEXT NOT NULL,
                  text TEXT NOT NULL,
                  latency_ms INTEGER,
                  created_at TEXT NOT NULL,
                  FOREIGN KEY(session_id) REFERENCES sessions(id)
                );
                CREATE TABLE IF NOT EXISTS feedback (
                  id TEXT PRIMARY KEY,
                  message_id TEXT NOT NULL,
                  rating TEXT NOT NULL,
                  comment TEXT,
                  created_at TEXT NOT NULL,
                  FOREIGN KEY(message_id) REFERENCES messages(id)
                );
                CREATE TABLE IF NOT EXISTS session_exports (
                  id TEXT PRIMARY KEY,
                  session_id TEXT NOT NULL,
                  object_key TEXT NOT NULL,
                  created_at TEXT NOT NULL,
                  FOREIGN KEY(session_id) REFERENCES sessions(id)
                );
                """
            )

    def create_session(self, session: SessionRecord) -> None:
        with self._conn() as conn:
            conn.execute(
                'INSERT INTO sessions(id, user_label, role_label, started_at, closed_at, status) VALUES (?, ?, ?, ?, ?, ?)',
                (session.id, session.user_label, session.role_label, session.started_at.isoformat(), session.closed_at, session.status),
            )

    def get_session(self, session_id: str) -> Optional[SessionRecord]:
        with self._conn() as conn:
            row = conn.execute('SELECT * FROM sessions WHERE id = ?', (session_id,)).fetchone()
        if not row:
            return None
        return SessionRecord(
            id=row['id'],
            user_label=row['user_label'],
            role_label=row['role_label'],
            started_at=datetime.fromisoformat(row['started_at']),
            closed_at=datetime.fromisoformat(row['closed_at']) if row['closed_at'] else None,
            status=row['status'],
        )

    def list_sessions(self, limit: int, offset: int, status: Optional[str]) -> list[SessionRecord]:
        query = 'SELECT * FROM sessions'
        params: list[object] = []
        if status:
            query += ' WHERE status = ?'
            params.append(status)
        query += ' ORDER BY started_at DESC LIMIT ? OFFSET ?'
        params.extend([limit, offset])
        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            SessionRecord(
                id=row['id'],
                user_label=row['user_label'],
                role_label=row['role_label'],
                started_at=datetime.fromisoformat(row['started_at']),
                closed_at=datetime.fromisoformat(row['closed_at']) if row['closed_at'] else None,
                status=row['status'],
            )
            for row in rows
        ]

    def close_session(self, session_id: str, closed_at_iso: str) -> None:
        with self._conn() as conn:
            conn.execute('UPDATE sessions SET status = ?, closed_at = ? WHERE id = ?', ('closed', closed_at_iso, session_id))

    def create_message(self, message: MessageRecord) -> None:
        with self._conn() as conn:
            conn.execute(
                'INSERT INTO messages(id, session_id, role, text, latency_ms, created_at) VALUES (?, ?, ?, ?, ?, ?)',
                (message.id, message.session_id, message.role, message.text, message.latency_ms, message.created_at.isoformat()),
            )

    def list_messages(self, session_id: str) -> list[MessageRecord]:
        with self._conn() as conn:
            rows = conn.execute('SELECT * FROM messages WHERE session_id = ? ORDER BY created_at ASC', (session_id,)).fetchall()
        return [
            MessageRecord(
                id=row['id'],
                session_id=row['session_id'],
                role=row['role'],
                text=row['text'],
                latency_ms=row['latency_ms'],
                created_at=datetime.fromisoformat(row['created_at']),
            )
            for row in rows
        ]

    def save_feedback(self, feedback: FeedbackRecord) -> None:
        with self._conn() as conn:
            conn.execute(
                'INSERT INTO feedback(id, message_id, rating, comment, created_at) VALUES (?, ?, ?, ?, ?)',
                (feedback.id, feedback.message_id, feedback.rating, feedback.comment, feedback.created_at.isoformat()),
            )

    def list_feedback(self, session_id: str) -> list[FeedbackRecord]:
        with self._conn() as conn:
            rows = conn.execute(
                '''
                SELECT f.* FROM feedback f
                INNER JOIN messages m ON m.id = f.message_id
                WHERE m.session_id = ?
                ORDER BY f.created_at ASC
                ''',
                (session_id,),
            ).fetchall()
        return [
            FeedbackRecord(
                id=row['id'],
                message_id=row['message_id'],
                rating=row['rating'],
                comment=row['comment'],
                created_at=datetime.fromisoformat(row['created_at']),
            )
            for row in rows
        ]

    def save_export(self, export: ExportRecord) -> None:
        with self._conn() as conn:
            conn.execute(
                'INSERT INTO session_exports(id, session_id, object_key, created_at) VALUES (?, ?, ?, ?)',
                (export.id, export.session_id, export.object_key, export.created_at.isoformat()),
            )
