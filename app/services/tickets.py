"""工单存储（SQLite）。写操作只能在 Agent 人工确认通过后被调用。"""
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.config import settings

PRIORITIES = ("low", "normal", "high")


def _connect() -> sqlite3.Connection:
    path = Path(settings.tickets_db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False, timeout=15)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                priority TEXT NOT NULL DEFAULT 'normal',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def create_ticket(
    title: str,
    description: str = "",
    priority: str = "normal",
    session_id: str = "",
) -> dict:
    """创建一张工单；参数不合法抛 ValueError（调用方转成工具错误信息）。"""
    title = (title or "").strip()
    if not title:
        raise ValueError("title 不能为空")
    if priority not in PRIORITIES:
        raise ValueError("priority 只能是 low / normal / high")

    ticket = {
        "id": "tk-" + uuid.uuid4().hex[:8],
        "session_id": session_id,
        "title": title,
        "description": (description or "").strip(),
        "priority": priority,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    init_db()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO tickets (id, session_id, title, description, priority, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                ticket["id"],
                ticket["session_id"],
                ticket["title"],
                ticket["description"],
                ticket["priority"],
                ticket["created_at"],
            ),
        )
        conn.commit()
    return ticket


def list_tickets(session_id: str | None = None) -> list[dict]:
    """查工单；传 session_id 就只看该会话的。"""
    init_db()
    with _connect() as conn:
        if session_id:
            rows = conn.execute(
                "SELECT * FROM tickets WHERE session_id = ? ORDER BY created_at", (session_id,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM tickets ORDER BY created_at").fetchall()
    return [dict(r) for r in rows]
