"""Versioned, idempotent, multi-process-safe SQLite schema migrations."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import time
from typing import Callable, Iterator


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _migration_file_lock(db_path: str, timeout_seconds: float = 15.0) -> Iterator[None]:
    """Coordinate concurrent processes attempting startup migrations on the same SQLite file."""
    if db_path == ":memory:":
        yield
        return

    lock_path = Path(f"{db_path}.migrate.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_seconds

    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            break
        except FileExistsError:
            # Recover stale lock left behind by a crashed process.
            try:
                age = time.time() - lock_path.stat().st_mtime
                if age > timeout_seconds * 2:
                    lock_path.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for DB migration lock: {lock_path}")
            time.sleep(0.05)

    try:
        os.write(fd, str(os.getpid()).encode("ascii", errors="ignore"))
        yield
    finally:
        try:
            os.close(fd)
        finally:
            lock_path.unlink(missing_ok=True)


def _migration_001_enterprise_tables(conn: sqlite3.Connection) -> None:
    """Create non-destructive enterprise tables and query-driven indexes."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS team_state (
            team_id TEXT PRIMARY KEY,
            knowledge_version INTEGER NOT NULL DEFAULT 1,
            active_index_version INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS order_drafts (
            team_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'open',
            updated_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            PRIMARY KEY (team_id, user_id, conversation_id)
        );

        CREATE INDEX IF NOT EXISTS idx_order_drafts_team_status_exp
            ON order_drafts (team_id, status, expires_at);

        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY,
            team_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            idempotency_key TEXT NOT NULL UNIQUE,
            customer_name TEXT NOT NULL,
            phone_number TEXT NOT NULL,
            address TEXT NOT NULL,
            product_name TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            total_amount TEXT NOT NULL,
            payment_method TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'confirmed',
            sync_status TEXT NOT NULL DEFAULT 'pending',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_orders_team_created
            ON orders (team_id, created_at);

        CREATE TABLE IF NOT EXISTS order_outbox (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id TEXT NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
            team_id TEXT NOT NULL,
            destination TEXT NOT NULL,
            event_type TEXT NOT NULL,
            idempotency_key TEXT NOT NULL UNIQUE,
            payload_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            attempt_count INTEGER NOT NULL DEFAULT 0,
            max_attempts INTEGER NOT NULL DEFAULT 5,
            next_retry_at TEXT,
            lease_owner TEXT,
            lease_expires_at TEXT,
            last_error TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            delivered_at TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_outbox_retry
            ON order_outbox (status, next_retry_at);

        CREATE INDEX IF NOT EXISTS idx_outbox_order_dest
            ON order_outbox (team_id, order_id, destination);

        CREATE TABLE IF NOT EXISTS tool_executions (
            idempotency_key TEXT PRIMARY KEY,
            team_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            status TEXT NOT NULL,
            result_json TEXT,
            error_text TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_tool_exec_team_conv
            ON tool_executions (team_id, conversation_id);

        CREATE TABLE IF NOT EXISTS messenger_queue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            team_id TEXT NOT NULL,
            sender_id TEXT NOT NULL,
            mid TEXT NOT NULL,
            meta_timestamp INTEGER NOT NULL,
            received_at TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            is_late_arrival INTEGER NOT NULL DEFAULT 0,
            attempt_count INTEGER NOT NULL DEFAULT 0,
            max_attempts INTEGER NOT NULL DEFAULT 3,
            next_retry_at TEXT,
            lease_owner TEXT,
            lease_expires_at TEXT,
            last_error TEXT,
            created_at TEXT NOT NULL,
            processed_at TEXT,
            UNIQUE (team_id, mid)
        );

        CREATE INDEX IF NOT EXISTS idx_queue_sender_status
            ON messenger_queue (team_id, sender_id, status, meta_timestamp, id);

        CREATE INDEX IF NOT EXISTS idx_queue_retry
            ON messenger_queue (status, next_retry_at);

        CREATE TABLE IF NOT EXISTS chat_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT NOT NULL,
            team_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            fallback_used INTEGER NOT NULL DEFAULT 0,
            error_type TEXT,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            total_tokens INTEGER,
            latency_ms REAL NOT NULL,
            cache_hit TEXT NOT NULL DEFAULT 'none',
            order_status TEXT,
            estimated_cost REAL,
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_metrics_team_created
            ON chat_metrics (team_id, created_at);

        CREATE TABLE IF NOT EXISTS team_api_keys (
            id TEXT PRIMARY KEY,
            team_id TEXT NOT NULL,
            key_prefix TEXT NOT NULL,
            key_hash TEXT NOT NULL UNIQUE,
            label TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            last_used_at TEXT,
            revoked_at TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_api_keys_team_revoked
            ON team_api_keys (team_id, revoked_at);
        """
    )


def _migration_002_consultation_knowledge_tables(conn: sqlite3.Connection) -> None:
    """Create Stage 1 structured product catalog, pricing, promotion, and conflict tables."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS product_catalog (
            id TEXT PRIMARY KEY,
            team_id TEXT NOT NULL,
            sku TEXT,
            barcode TEXT NOT NULL DEFAULT '',
            name TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT '',
            product_kind TEXT NOT NULL DEFAULT 'finished_product',
            product_line TEXT NOT NULL DEFAULT '',
            spec_unit TEXT NOT NULL DEFAULT '',
            description TEXT NOT NULL DEFAULT '',
            source_ref TEXT NOT NULL DEFAULT '',
            verification_status TEXT NOT NULL DEFAULT 'verified',
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE (team_id, sku)
        );

        CREATE INDEX IF NOT EXISTS idx_product_catalog_team_kind
            ON product_catalog (team_id, product_kind, category, is_active);

        CREATE TABLE IF NOT EXISTS product_attributes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            team_id TEXT NOT NULL,
            product_id TEXT NOT NULL REFERENCES product_catalog(id) ON DELETE CASCADE,
            attr_key TEXT NOT NULL,
            attr_value TEXT NOT NULL,
            source_ref TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            UNIQUE (team_id, product_id, attr_key, attr_value)
        );

        CREATE INDEX IF NOT EXISTS idx_product_attrs_team_prod
            ON product_attributes (team_id, product_id, attr_key);

        CREATE TABLE IF NOT EXISTS product_aliases (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            team_id TEXT NOT NULL,
            product_id TEXT NOT NULL REFERENCES product_catalog(id) ON DELETE CASCADE,
            alias_text TEXT NOT NULL,
            alias_ascii TEXT NOT NULL,
            source_ref TEXT NOT NULL DEFAULT '',
            UNIQUE (team_id, product_id, alias_ascii)
        );

        CREATE INDEX IF NOT EXISTS idx_product_aliases_team_ascii
            ON product_aliases (team_id, alias_ascii);

        CREATE TABLE IF NOT EXISTS price_rules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            team_id TEXT NOT NULL,
            product_id TEXT NOT NULL REFERENCES product_catalog(id) ON DELETE CASCADE,
            price_type TEXT NOT NULL,
            spec_unit TEXT NOT NULL DEFAULT '',
            amount_vnd INTEGER NOT NULL,
            currency TEXT NOT NULL DEFAULT 'VND',
            vat_included INTEGER NOT NULL DEFAULT 1,
            valid_from TEXT,
            valid_to TEXT,
            source_ref TEXT NOT NULL DEFAULT '',
            verification_status TEXT NOT NULL DEFAULT 'verified',
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE (team_id, product_id, price_type, spec_unit)
        );

        CREATE INDEX IF NOT EXISTS idx_price_rules_team_prod
            ON price_rules (team_id, product_id, is_active);

        CREATE TABLE IF NOT EXISTS promotions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            team_id TEXT NOT NULL,
            title TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            product_id TEXT REFERENCES product_catalog(id) ON DELETE SET NULL,
            conditions TEXT NOT NULL DEFAULT '',
            valid_from TEXT,
            valid_to TEXT,
            source_ref TEXT NOT NULL DEFAULT '',
            verification_status TEXT NOT NULL DEFAULT 'verified',
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE (team_id, title, source_ref)
        );

        CREATE INDEX IF NOT EXISTS idx_promotions_team_active_dates
            ON promotions (team_id, is_active, valid_from, valid_to);

        CREATE TABLE IF NOT EXISTS knowledge_conflicts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            team_id TEXT NOT NULL,
            entity_type TEXT NOT NULL,
            entity_ref TEXT NOT NULL,
            conflict_reason TEXT NOT NULL,
            source_a TEXT NOT NULL,
            value_a TEXT NOT NULL,
            source_b TEXT NOT NULL,
            value_b TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending_verification',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE (team_id, entity_type, entity_ref, conflict_reason)
        );

        CREATE INDEX IF NOT EXISTS idx_knowledge_conflicts_team_status
            ON knowledge_conflicts (team_id, status);
        """
    )


def _migration_003_conversation_contexts(conn: sqlite3.Connection) -> None:
    """Create Stage 3 structured conversation_contexts table isolated by team & user."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS conversation_contexts (
            team_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            current_intent TEXT NOT NULL DEFAULT '',
            current_topic TEXT NOT NULL DEFAULT '',
            mentioned_products_json TEXT NOT NULL DEFAULT '[]',
            selected_product_id TEXT NOT NULL DEFAULT '',
            pending_questions_json TEXT NOT NULL DEFAULT '[]',
            summary TEXT NOT NULL DEFAULT '',
            last_interaction_state TEXT NOT NULL DEFAULT 'idle',
            updated_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            PRIMARY KEY (team_id, user_id, conversation_id)
        );

        CREATE INDEX IF NOT EXISTS idx_conv_ctx_team_exp
            ON conversation_contexts (team_id, expires_at);
        """
    )


def _migration_004_handoff_requests(conn: sqlite3.Connection) -> None:
    """Create Stage 5 human handoff_requests table isolated by team & conversation."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS handoff_requests (
            id TEXT PRIMARY KEY,
            team_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            idempotency_key TEXT NOT NULL UNIQUE,
            customer_need TEXT NOT NULL,
            related_products_json TEXT NOT NULL DEFAULT '[]',
            summary TEXT NOT NULL,
            confirmed_info_json TEXT NOT NULL DEFAULT '[]',
            open_questions_json TEXT NOT NULL DEFAULT '[]',
            reason TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending_agent',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_handoff_team_status_created
            ON handoff_requests (team_id, status, created_at);

        CREATE INDEX IF NOT EXISTS idx_handoff_team_user_conv
            ON handoff_requests (team_id, user_id, conversation_id);
        """
    )


def _migration_005_tool_execution_lease(conn: sqlite3.Connection) -> None:
    cols = {
        str(row[1])
        for row in conn.execute("PRAGMA table_info(tool_executions)").fetchall()
    }
    if "lease_owner" not in cols:
        conn.execute("ALTER TABLE tool_executions ADD COLUMN lease_owner TEXT")
    if "lease_expires_at" not in cols:
        conn.execute("ALTER TABLE tool_executions ADD COLUMN lease_expires_at TEXT")
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_tool_exec_status_lease
            ON tool_executions (status, lease_expires_at)
        """
    )


def _migration_006_orders_draft_order_id(conn: sqlite3.Connection) -> None:
    cols = {
        str(row[1])
        for row in conn.execute("PRAGMA table_info(orders)").fetchall()
    }
    if "draft_order_id" not in cols:
        conn.execute("ALTER TABLE orders ADD COLUMN draft_order_id TEXT")
    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_orders_team_draft
            ON orders (team_id, draft_order_id)
            WHERE draft_order_id IS NOT NULL AND draft_order_id != ''
        """
    )


def _migration_007_handoff_takeover_and_events(conn: sqlite3.Connection) -> None:
    """Add staff takeover metadata columns to handoff_requests and handoff_events audit table."""
    existing_cols = {
        str(row[1])
        for row in conn.execute("PRAGMA table_info(handoff_requests)").fetchall()
    }
    for col_name, col_def in (
        ("accepted_by", "TEXT"),
        ("accepted_at", "TEXT"),
        ("closed_by", "TEXT"),
        ("closed_at", "TEXT"),
        ("close_reason", "TEXT"),
    ):
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE handoff_requests ADD COLUMN {col_name} {col_def}")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS handoff_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            team_id TEXT NOT NULL,
            handoff_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            actor_role TEXT NOT NULL,
            actor_id TEXT NOT NULL DEFAULT '',
            detail TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_handoff_events_team_ho
            ON handoff_events (team_id, handoff_id, id)
        """
    )


def _migration_008_widget_configs(conn: sqlite3.Connection) -> None:
    """Create embeddable web widget configurations table and indexes."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS widget_configs (
            id TEXT PRIMARY KEY,
            team_id TEXT NOT NULL,
            widget_key TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL DEFAULT 'Default Widget',
            is_active INTEGER NOT NULL DEFAULT 1,
            allowed_origins_json TEXT NOT NULL DEFAULT '[]',
            title TEXT NOT NULL DEFAULT 'Siêu Thị DT',
            subtitle TEXT NOT NULL DEFAULT 'Trợ lý AI hỗ trợ 24/7',
            primary_color TEXT NOT NULL DEFAULT '#0F766E',
            position TEXT NOT NULL DEFAULT 'bottom-right',
            avatar_url TEXT NOT NULL DEFAULT '',
            welcome_message TEXT NOT NULL DEFAULT '',
            teaser_text TEXT NOT NULL DEFAULT 'Cần tư vấn sản phẩm? Nhắn em ngay nhé!',
            placeholder TEXT NOT NULL DEFAULT 'Nhập câu hỏi của bạn...',
            quick_replies_json TEXT NOT NULL DEFAULT '[]',
            support_contacts_json TEXT NOT NULL DEFAULT '{}',
            show_sources INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_widget_configs_team_created
            ON widget_configs (team_id, created_at);

        CREATE INDEX IF NOT EXISTS idx_widget_configs_key
            ON widget_configs (widget_key);
        """
    )


def _migration_009_stage2_session_state_and_metrics(conn: sqlite3.Connection) -> None:
    """Create Stage 2 session_states table (TTL 45m) and add observability columns to chat_metrics."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS session_states (
            team_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            turn_count INTEGER NOT NULL DEFAULT 0,
            active_skus_json TEXT NOT NULL DEFAULT '[]',
            recent_skus_json TEXT NOT NULL DEFAULT '[]',
            customer_segment TEXT NOT NULL DEFAULT 'unknown',
            quoted_facts_json TEXT NOT NULL DEFAULT '[]',
            last_disclaimers_json TEXT NOT NULL DEFAULT '[]',
            updated_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            PRIMARY KEY (team_id, session_id)
        );

        CREATE INDEX IF NOT EXISTS idx_session_states_team_exp
            ON session_states (team_id, expires_at);
        """
    )
    existing_cols = {
        str(row[1]) for row in conn.execute("PRAGMA table_info(chat_metrics)").fetchall()
    }
    extra_cols = [
        ("calls_per_turn", "INTEGER NOT NULL DEFAULT 1"),
        ("system_prompt_tokens", "INTEGER"),
        ("reasoning_tokens", "INTEGER"),
        ("finish_reason", "TEXT"),
    ]
    for col_name, col_def in extra_cols:
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE chat_metrics ADD COLUMN {col_name} {col_def}")


def _migration_010_ensure_handoff_takeover_and_events(conn: sqlite3.Connection) -> None:
    """Idempotently repair DBs that recorded version 007 as widget_configs before it moved to 008."""
    _migration_007_handoff_takeover_and_events(conn)


MIGRATIONS: list[tuple[str, str, Callable[[sqlite3.Connection], None]]] = [
    ("001", "initial_enterprise_tables", _migration_001_enterprise_tables),
    ("002", "consultation_knowledge_tables", _migration_002_consultation_knowledge_tables),
    ("003", "conversation_contexts", _migration_003_conversation_contexts),
    ("004", "handoff_requests", _migration_004_handoff_requests),
    ("005", "tool_execution_lease", _migration_005_tool_execution_lease),
    ("006", "orders_draft_order_id", _migration_006_orders_draft_order_id),
    ("007", "handoff_takeover_and_events", _migration_007_handoff_takeover_and_events),
    ("008", "widget_configs", _migration_008_widget_configs),
    ("009", "stage2_session_state_and_metrics", _migration_009_stage2_session_state_and_metrics),
    ("010", "ensure_handoff_takeover_and_events", _migration_010_ensure_handoff_takeover_and_events),
]


def run_migrations(conn: sqlite3.Connection, db_path: str) -> list[str]:
    """Run all unapplied migrations safely and idempotently. Returns newly applied versions."""
    applied_now: list[str] = []
    with _migration_file_lock(db_path):
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TEXT NOT NULL
            );
            """
        )
        conn.commit()

        existing = {
            str(row[0])
            for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
        }

        for version, name, fn in MIGRATIONS:
            if version in existing:
                continue
            conn.execute("BEGIN IMMEDIATE")
            try:
                # Re-check inside transaction for safety.
                already = conn.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = ?",
                    (version,),
                ).fetchone()
                if already is None:
                    fn(conn)
                    conn.execute(
                        "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                        (version, name, _utc_now_iso()),
                    )
                    applied_now.append(version)
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    return applied_now
