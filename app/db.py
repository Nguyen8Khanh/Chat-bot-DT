"""Thread-safe SQLite persistence layer for knowledge items and chat history."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.db_migrations import run_migrations


from app.core.text_sanitizer import sanitize_plain_text
def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _py_lower(value: Any) -> Any:
    return value.lower() if isinstance(value, str) else value


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class Database:
    """Thread-safe SQLite wrapper using WAL mode and explicit locking."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._is_memory = db_path == ":memory:"
        self._lock = threading.Lock()
        self._memory_conn: sqlite3.Connection | None = None

        if not self._is_memory:
            path = Path(db_path)
            if path.parent and str(path.parent) != ".":
                path.parent.mkdir(parents=True, exist_ok=True)

        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._is_memory:
            if self._memory_conn is None:
                conn = sqlite3.connect(":memory:", check_same_thread=False)
                conn.row_factory = sqlite3.Row
                conn.create_function("PY_LOWER", 1, _py_lower)
                conn.execute("PRAGMA foreign_keys = ON;")
                self._memory_conn = conn
            return self._memory_conn

        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.create_function("PY_LOWER", 1, _py_lower)
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _close_conn(self, conn: sqlite3.Connection) -> None:
        if not self._is_memory:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                if not self._is_memory:
                    for attempt in range(8):
                        try:
                            cur_mode = conn.execute("PRAGMA journal_mode;").fetchone()
                            if cur_mode and str(cur_mode[0]).lower() == "wal":
                                break
                            conn.execute("PRAGMA journal_mode = WAL;")
                            break
                        except sqlite3.OperationalError as exc:
                            if "locked" not in str(exc).lower() or attempt == 7:
                                raise
                            time.sleep(0.05 * (attempt + 1))
                conn.execute("PRAGMA synchronous = NORMAL;")
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS knowledge_items (
                        id TEXT PRIMARY KEY,
                        team_id TEXT NOT NULL,
                        title TEXT NOT NULL,
                        content TEXT NOT NULL,
                        item_type TEXT NOT NULL DEFAULT 'prompt',
                        category TEXT NOT NULL DEFAULT '',
                        tags TEXT NOT NULL DEFAULT '[]',
                        source TEXT NOT NULL DEFAULT 'manual',
                        is_active INTEGER NOT NULL DEFAULT 1,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_knowledge_items_team_type_active
                        ON knowledge_items (team_id, item_type, is_active);

                    CREATE TABLE IF NOT EXISTS chat_messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        team_id TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        conversation_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_chat_messages_team_user_conv_id
                        ON chat_messages (team_id, user_id, conversation_id, id);

                    CREATE TABLE IF NOT EXISTS support_escalations (
                        id TEXT PRIMARY KEY,
                        team_id TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        conversation_id TEXT NOT NULL,
                        channel TEXT NOT NULL DEFAULT 'API',
                        reason TEXT NOT NULL,
                        customer_message TEXT NOT NULL,
                        summary TEXT NOT NULL DEFAULT '',
                        status TEXT NOT NULL DEFAULT 'Chờ xử lý',
                        sheet_synced INTEGER NOT NULL DEFAULT 0,
                        sheet_error TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_support_escalations_lookup
                        ON support_escalations (team_id, user_id, conversation_id, created_at DESC);
                    """
                )
                conn.commit()
                run_migrations(conn, self.db_path)
            finally:
                self._close_conn(conn)

    def close(self) -> None:
        """Close persistent in-memory connection if open."""
        with self._lock:
            if self._memory_conn is not None:
                self._memory_conn.close()
                self._memory_conn = None

    @staticmethod
    def _row_to_knowledge(row: sqlite3.Row) -> dict[str, Any]:
        raw_tags = row["tags"]
        try:
            tags = json.loads(raw_tags) if raw_tags else []
            if not isinstance(tags, list):
                tags = []
        except json.JSONDecodeError:
            tags = []

        return {
            "id": row["id"],
            "team_id": row["team_id"],
            "title": row["title"],
            "content": row["content"],
            "item_type": row["item_type"],
            "category": row["category"],
            "tags": [str(tag) for tag in tags],
            "source": row["source"],
            "is_active": bool(row["is_active"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "team_id": row["team_id"],
            "user_id": row["user_id"],
            "conversation_id": row["conversation_id"],
            "role": row["role"],
            "content": row["content"],
            "created_at": row["created_at"],
        }

    @staticmethod
    def _row_to_escalation(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "team_id": row["team_id"],
            "user_id": row["user_id"],
            "conversation_id": row["conversation_id"],
            "channel": row["channel"],
            "reason": row["reason"],
            "customer_message": row["customer_message"],
            "summary": row["summary"],
            "status": row["status"],
            "sheet_synced": bool(row["sheet_synced"]),
            "sheet_error": row["sheet_error"],
            "created_at": row["created_at"],
        }

    def create_knowledge_item(
        self,
        *,
        team_id: str,
        title: str,
        content: str,
        item_type: str = "prompt",
        category: str = "",
        tags: list[str] | None = None,
        source: str = "manual",
        is_active: bool = True,
        item_id: str | None = None,
    ) -> dict[str, Any]:
        """Insert a new team-scoped knowledge item."""
        record_id = item_id or str(uuid.uuid4())
        now = utc_now_iso()
        tags_json = json.dumps(tags or [], ensure_ascii=False)
        active_int = 1 if is_active else 0

        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO knowledge_items (
                        id, team_id, title, content, item_type,
                        category, tags, source, is_active, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record_id,
                        team_id,
                        title,
                        content,
                        item_type,
                        category,
                        tags_json,
                        source,
                        active_int,
                        now,
                        now,
                    ),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM knowledge_items WHERE id = ? AND team_id = ?",
                    (record_id, team_id),
                ).fetchone()
                return self._row_to_knowledge(row)
            finally:
                self._close_conn(conn)

    def get_knowledge_item(self, team_id: str, item_id: str) -> dict[str, Any] | None:
        """Fetch a single knowledge item belonging to ``team_id``."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM knowledge_items WHERE id = ? AND team_id = ?",
                    (item_id, team_id),
                ).fetchone()
                return self._row_to_knowledge(row) if row is not None else None
            finally:
                self._close_conn(conn)

    def list_knowledge_items(
        self,
        team_id: str,
        *,
        item_type: str | None = None,
        search: str | None = None,
        is_active: bool | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[int, list[dict[str, Any]]]:
        """List knowledge items for a team with optional filtering and pagination."""
        clauses = ["team_id = ?"]
        params: list[Any] = [team_id]

        if item_type is not None:
            clauses.append("item_type = ?")
            params.append(item_type)

        if is_active is not None:
            clauses.append("is_active = ?")
            params.append(1 if is_active else 0)

        if search is not None and search.strip():
            pattern = f"%{_escape_like(search.strip().lower())}%"
            clauses.append(
                "(PY_LOWER(title) LIKE ? ESCAPE '\\' "
                "OR PY_LOWER(content) LIKE ? ESCAPE '\\' "
                "OR PY_LOWER(category) LIKE ? ESCAPE '\\')"
            )
            params.extend([pattern, pattern, pattern])

        where_sql = " AND ".join(clauses)

        with self._lock:
            conn = self._connect()
            try:
                total_row = conn.execute(
                    f"SELECT COUNT(*) AS cnt FROM knowledge_items WHERE {where_sql}",
                    params,
                ).fetchone()
                total = int(total_row["cnt"]) if total_row is not None else 0

                rows = conn.execute(
                    f"""
                    SELECT * FROM knowledge_items
                    WHERE {where_sql}
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ? OFFSET ?
                    """,
                    [*params, limit, offset],
                ).fetchall()
                return total, [self._row_to_knowledge(r) for r in rows]
            finally:
                self._close_conn(conn)

    def update_knowledge_item(
        self,
        team_id: str,
        item_id: str,
        *,
        title: str | None = None,
        content: str | None = None,
        item_type: str | None = None,
        category: str | None = None,
        tags: list[str] | None = None,
        source: str | None = None,
        is_active: bool | None = None,
    ) -> dict[str, Any] | None:
        """Update fields on an existing team-scoped knowledge item."""
        updates: list[str] = []
        params: list[Any] = []

        if title is not None:
            updates.append("title = ?")
            params.append(title)
        if content is not None:
            updates.append("content = ?")
            params.append(content)
        if item_type is not None:
            updates.append("item_type = ?")
            params.append(item_type)
        if category is not None:
            updates.append("category = ?")
            params.append(category)
        if tags is not None:
            updates.append("tags = ?")
            params.append(json.dumps(tags, ensure_ascii=False))
        if source is not None:
            updates.append("source = ?")
            params.append(source)
        if is_active is not None:
            updates.append("is_active = ?")
            params.append(1 if is_active else 0)

        with self._lock:
            conn = self._connect()
            try:
                existing = conn.execute(
                    "SELECT * FROM knowledge_items WHERE id = ? AND team_id = ?",
                    (item_id, team_id),
                ).fetchone()
                if existing is None:
                    return None

                if updates:
                    updates.append("updated_at = ?")
                    params.append(utc_now_iso())
                    params.extend([item_id, team_id])
                    conn.execute(
                        f"UPDATE knowledge_items SET {', '.join(updates)} WHERE id = ? AND team_id = ?",
                        params,
                    )
                    conn.commit()
                    existing = conn.execute(
                        "SELECT * FROM knowledge_items WHERE id = ? AND team_id = ?",
                        (item_id, team_id),
                    ).fetchone()

                return self._row_to_knowledge(existing)
            finally:
                self._close_conn(conn)

    def delete_knowledge_item(self, team_id: str, item_id: str) -> bool:
        """Delete a team-scoped knowledge item."""
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "DELETE FROM knowledge_items WHERE id = ? AND team_id = ?",
                    (item_id, team_id),
                )
                conn.commit()
                return cur.rowcount > 0
            finally:
                self._close_conn(conn)

    def count_knowledge_items(self, team_id: str) -> int:
        """Count total knowledge items for a team."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM knowledge_items WHERE team_id = ?",
                    (team_id,),
                ).fetchone()
                return int(row["cnt"]) if row is not None else 0
            finally:
                self._close_conn(conn)

    def get_active_indexable_items(self, team_id: str) -> list[dict[str, Any]]:
        """Return all active non-prompt knowledge items for vector indexing."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT * FROM knowledge_items
                    WHERE team_id = ? AND is_active = 1 AND item_type != 'prompt'
                    ORDER BY created_at ASC, rowid ASC
                    """,
                    (team_id,),
                ).fetchall()
                return [self._row_to_knowledge(r) for r in rows]
            finally:
                self._close_conn(conn)

    def get_active_prompts(self, team_id: str) -> list[dict[str, Any]]:
        """Return all active prompt items for a team in creation order."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT * FROM knowledge_items
                    WHERE team_id = ? AND is_active = 1 AND item_type = 'prompt'
                    ORDER BY created_at ASC, rowid ASC
                    """,
                    (team_id,),
                ).fetchall()
                return [self._row_to_knowledge(r) for r in rows]
            finally:
                self._close_conn(conn)

    def append_message(
        self,
        *,
        team_id: str,
        user_id: str,
        conversation_id: str,
        role: str,
        content: str,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Append a chat message to conversation history."""
        if role == "assistant":
            content = sanitize_plain_text(content)
        ts = created_at or utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO chat_messages (
                        team_id, user_id, conversation_id, role, content, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (team_id, user_id, conversation_id, role, content, ts),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM chat_messages WHERE id = ?",
                    (cur.lastrowid,),
                ).fetchone()
                return self._row_to_message(row)
            finally:
                self._close_conn(conn)

    def get_recent_messages(
        self,
        team_id: str,
        user_id: str,
        conversation_id: str,
        limit: int = 20,
        *,
        max_age_hours: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return up to ``limit`` most recent messages in chronological order."""
        if limit <= 0:
            return []

        clauses = ["team_id = ?", "user_id = ?", "conversation_id = ?"]
        params: list[Any] = [team_id, user_id, conversation_id]
        if max_age_hours is not None and max_age_hours > 0:
            cutoff_iso = (
                datetime.now(timezone.utc) - timedelta(hours=max_age_hours)
            ).isoformat()
            clauses.append("created_at >= ?")
            params.append(cutoff_iso)

        where_sql = " AND ".join(clauses)
        params.append(limit)

        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"""
                    SELECT * FROM (
                        SELECT * FROM chat_messages
                        WHERE {where_sql}
                        ORDER BY id DESC
                        LIMIT ?
                    )
                    ORDER BY id ASC
                    """,
                    params,
                ).fetchall()
                return [self._row_to_message(r) for r in rows]
            finally:
                self._close_conn(conn)

    def has_any_messages(
        self,
        team_id: str,
        user_id: str,
        conversation_id: str,
    ) -> bool:
        """Return True if any message exists for the conversation (ignoring TTL)."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT 1 FROM chat_messages
                    WHERE team_id = ? AND user_id = ? AND conversation_id = ?
                    LIMIT 1
                    """,
                    (team_id, user_id, conversation_id),
                ).fetchone()
                return row is not None
            finally:
                self._close_conn(conn)

    def clear_conversation(
        self,
        team_id: str,
        user_id: str,
        conversation_id: str,
    ) -> int:
        """Delete all messages for a team-scoped user conversation."""
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    DELETE FROM chat_messages
                    WHERE team_id = ? AND user_id = ? AND conversation_id = ?
                    """,
                    (team_id, user_id, conversation_id),
                )
                conn.commit()
                return cur.rowcount
            finally:
                self._close_conn(conn)

    def get_team_state(self, team_id: str) -> dict[str, Any]:
        """Return or initialize versioned state (knowledge_version, active_index_version) for a team."""
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO team_state (
                        team_id, knowledge_version, active_index_version, updated_at
                    ) VALUES (?, 1, 0, ?)
                    """,
                    (team_id, now),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM team_state WHERE team_id = ?",
                    (team_id,),
                ).fetchone()
                return {
                    "team_id": row["team_id"],
                    "knowledge_version": int(row["knowledge_version"]),
                    "active_index_version": int(row["active_index_version"]),
                    "updated_at": row["updated_at"],
                }
            finally:
                self._close_conn(conn)

    def bump_knowledge_version(self, team_id: str) -> int:
        """Atomically increment knowledge_version for a team and return the new version."""
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO team_state (
                        team_id, knowledge_version, active_index_version, updated_at
                    ) VALUES (?, 2, 0, ?)
                    ON CONFLICT(team_id) DO UPDATE SET
                        knowledge_version = team_state.knowledge_version + 1,
                        updated_at = excluded.updated_at
                    """,
                    (team_id, now),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT knowledge_version FROM team_state WHERE team_id = ?",
                    (team_id,),
                ).fetchone()
                return int(row["knowledge_version"]) if row is not None else 1
            finally:
                self._close_conn(conn)

    def set_active_index_version(self, team_id: str, index_version: int) -> None:
        """Persist the active FAISS index version for a team."""
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO team_state (
                        team_id, knowledge_version, active_index_version, updated_at
                    ) VALUES (?, 1, ?, ?)
                    ON CONFLICT(team_id) DO UPDATE SET
                        active_index_version = excluded.active_index_version,
                        updated_at = excluded.updated_at
                    """,
                    (team_id, int(index_version), now),
                )
                conn.commit()
            finally:
                self._close_conn(conn)

    def get_tool_execution(self, idempotency_key: str) -> dict[str, Any] | None:
        """Fetch a persisted tool execution record by idempotency key."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM tool_executions WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                return dict(row) if row is not None else None
            finally:
                self._close_conn(conn)

    def claim_tool_execution(
        self,
        idempotency_key: str,
        *,
        team_id: str,
        conversation_id: str,
        tool_name: str,
        lease_owner: str | None = None,
        lease_seconds: float = 60.0,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Atomically claim a tool execution slot with unique owner token & lease expiry recovery.

        Returns ``(True, current_row)`` if this caller won the claim (including retrying
        a prior ``'failed'`` attempt or recovering an expired ``'running'`` lease),
        or ``(False, existing_row)`` when already ``'completed'`` or actively ``'running'``
        under a valid lease.
        """
        owner_token = (lease_owner or "").strip() or uuid.uuid4().hex
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        lease_exp = (now_dt + timedelta(seconds=max(1.0, float(lease_seconds)))).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO tool_executions (
                        idempotency_key, team_id, conversation_id, tool_name,
                        status, result_json, error_text, lease_owner, lease_expires_at,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'running', NULL, NULL, ?, ?, ?, ?)
                    """,
                    (idempotency_key, team_id, conversation_id, tool_name, owner_token, lease_exp, now, now),
                )
                if cur.rowcount == 1:
                    new_row = conn.execute(
                        "SELECT * FROM tool_executions WHERE idempotency_key = ?",
                        (idempotency_key,),
                    ).fetchone()
                    conn.commit()
                    return True, dict(new_row) if new_row is not None else {"lease_owner": owner_token}

                row = conn.execute(
                    "SELECT * FROM tool_executions WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if row is not None and row["status"] == "failed":
                    conn.execute(
                        """
                        UPDATE tool_executions
                        SET status = 'running', error_text = NULL, lease_owner = ?, lease_expires_at = ?, updated_at = ?
                        WHERE idempotency_key = ? AND status = 'failed'
                        """,
                        (owner_token, lease_exp, now, idempotency_key),
                    )
                    updated_row = conn.execute(
                        "SELECT * FROM tool_executions WHERE idempotency_key = ?",
                        (idempotency_key,),
                    ).fetchone()
                    conn.commit()
                    return True, dict(updated_row) if updated_row is not None else {"lease_owner": owner_token}

                if row is not None and row["status"] == "running":
                    existing_exp = row["lease_expires_at"]
                    if not existing_exp or str(existing_exp) <= now:
                        reclaimed = conn.execute(
                            """
                            UPDATE tool_executions
                            SET lease_owner = ?, lease_expires_at = ?, updated_at = ?
                            WHERE idempotency_key = ? AND status = 'running'
                              AND (lease_expires_at IS NULL OR lease_expires_at <= ?)
                            """,
                            (owner_token, lease_exp, now, idempotency_key, now),
                        )
                        if reclaimed.rowcount == 1:
                            reclaimed_row = conn.execute(
                                "SELECT * FROM tool_executions WHERE idempotency_key = ?",
                                (idempotency_key,),
                            ).fetchone()
                            conn.commit()
                            return True, dict(reclaimed_row) if reclaimed_row is not None else {"lease_owner": owner_token}

                conn.commit()
                return False, dict(row) if row is not None else None
            except Exception:
                conn.rollback()
                raise
            finally:
                self._close_conn(conn)

    def heartbeat_tool_execution(
        self,
        idempotency_key: str,
        *,
        lease_owner: str,
        lease_seconds: float = 60.0,
    ) -> bool:
        """Extend lease expiry ONLY if the caller still owns the active 'running' lease."""
        if not lease_owner:
            return False
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        lease_exp = (now_dt + timedelta(seconds=max(1.0, float(lease_seconds)))).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    UPDATE tool_executions
                    SET lease_expires_at = ?, updated_at = ?
                    WHERE idempotency_key = ? AND status = 'running' AND lease_owner = ?
                    """,
                    (lease_exp, now, idempotency_key, lease_owner),
                )
                conn.commit()
                return cur.rowcount == 1
            finally:
                self._close_conn(conn)

    def complete_tool_execution(
        self,
        idempotency_key: str,
        *,
        status: str,
        result_json: str | None = None,
        error_text: str | None = None,
        lease_owner: str | None = None,
    ) -> bool:
        """Persist final status/output with owner fencing when lease_owner is provided."""
        now = utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                if lease_owner is not None:
                    cur = conn.execute(
                        """
                        UPDATE tool_executions
                        SET status = ?, result_json = ?, error_text = ?,
                            lease_owner = NULL, lease_expires_at = NULL, updated_at = ?
                        WHERE idempotency_key = ? AND status = 'running' AND lease_owner = ?
                        """,
                        (status, result_json, error_text, now, idempotency_key, lease_owner),
                    )
                else:
                    cur = conn.execute(
                        """
                        UPDATE tool_executions
                        SET status = ?, result_json = ?, error_text = ?,
                            lease_owner = NULL, lease_expires_at = NULL, updated_at = ?
                        WHERE idempotency_key = ? AND status = 'running'
                        """,
                        (status, result_json, error_text, now, idempotency_key),
                    )
                conn.commit()
                return cur.rowcount == 1
            finally:
                self._close_conn(conn)

    def create_support_escalation(
        self,
        *,
        team_id: str,
        user_id: str,
        conversation_id: str,
        channel: str,
        reason: str,
        customer_message: str,
        summary: str = "",
        status: str = "Chờ xử lý",
        sheet_synced: bool = False,
        sheet_error: str = "",
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Insert a support escalation record and return the normalized row."""
        record_id = str(uuid.uuid4())
        ts = created_at or utc_now_iso()
        synced_int = 1 if sheet_synced else 0
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO support_escalations (
                        id, team_id, user_id, conversation_id, channel, reason,
                        customer_message, summary, status, sheet_synced, sheet_error, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record_id,
                        team_id,
                        user_id,
                        conversation_id,
                        channel,
                        reason,
                        customer_message,
                        summary,
                        status,
                        synced_int,
                        sheet_error,
                        ts,
                    ),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM support_escalations WHERE id = ?",
                    (record_id,),
                ).fetchone()
                return self._row_to_escalation(row)
            finally:
                self._close_conn(conn)

    def has_recent_escalation(
        self,
        team_id: str,
        user_id: str,
        conversation_id: str,
        *,
        since_iso: str,
        only_sheet_synced: bool = False,
    ) -> bool:
        """Return True if an escalation exists for the conversation since ``since_iso``."""
        clauses = [
            "team_id = ?",
            "user_id = ?",
            "conversation_id = ?",
            "created_at >= ?",
        ]
        if only_sheet_synced:
            clauses.append("sheet_synced = 1")

        where_sql = " AND ".join(clauses)

        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    f"SELECT 1 FROM support_escalations WHERE {where_sql} LIMIT 1",
                    (team_id, user_id, conversation_id, since_iso),
                ).fetchone()
                return row is not None
            finally:
                self._close_conn(conn)

    def list_support_escalations(
        self,
        team_id: str,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List support escalations for a team ordered newest first."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT * FROM support_escalations
                    WHERE team_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ? OFFSET ?
                    """,
                    (team_id, limit, offset),
                ).fetchall()
                return [self._row_to_escalation(r) for r in rows]
            finally:
                self._close_conn(conn)
