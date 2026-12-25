from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import shutil
import sqlite3
from pathlib import Path

import pytest

from app.config import Settings
from app.db import Database
from app.db_migrations import (
    _migration_001_enterprise_tables,
    _migration_002_consultation_knowledge_tables,
    _migration_003_conversation_contexts,
    _migration_004_handoff_requests,
    _migration_005_tool_execution_lease,
    _migration_006_orders_draft_order_id,
    _migration_008_widget_configs,
    _migration_009_stage2_session_state_and_metrics,
)
from app.services.consultation.handoff_service import HandoffService
from app.services.providers import (
    GoogleSheetOrderSink,
    GroqLLMProvider,
    HuggingFaceEmbeddingProvider,
    OfflineVNAddressValidatorProvider,
    OpenAICompatibleLLMProvider,
    WebhookOrderSink,
)


def _init_db_in_worker(db_path: str) -> list[str]:
    db = Database(db_path)
    try:
        with db._connect() as conn:
            rows = conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
            return [str(r["version"]) for r in rows]
    finally:
        db.close()


def test_db_path_and_database_url_compatibility(tmp_path: Path) -> None:
    default_settings = Settings(_env_file=None)
    assert default_settings.db_path == "storage/chatbot.db"

    target = tmp_path / "custom.db"
    via_url = Settings(_env_file=None, database_url=f"sqlite:///{target}")
    assert Path(via_url.db_path).resolve() == target.resolve()

    same_both = Settings(
        _env_file=None,
        db_path=str(target),
        database_url=f"sqlite:///{target}",
    )
    assert Path(same_both.db_path).resolve() == target.resolve()

    with pytest.raises(ValueError, match="Conflicting DB_PATH and DATABASE_URL"):
        Settings(
            _env_file=None,
            db_path=str(tmp_path / "a.db"),
            database_url=f"sqlite:///{tmp_path / 'b.db'}",
        )

    with pytest.raises(ValueError, match="Unsupported DATABASE_URL scheme"):
        Settings(_env_file=None, database_url="postgresql://user:pass@localhost/db")


def test_test_sync_flags_blocked_in_production() -> None:
    with pytest.raises(ValueError, match="MESSENGER_SYNC_DRAIN_IN_TEST"):
        Settings(_env_file=None, app_env="production", messenger_sync_drain_in_test=True)

    with pytest.raises(ValueError, match="ORDER_SYNC_DISPATCH_IN_TEST"):
        Settings(_env_file=None, app_env="production", order_sync_dispatch_in_test=True)

    ok_test = Settings(
        _env_file=None,
        app_env="test",
        messenger_sync_drain_in_test=True,
        order_sync_dispatch_in_test=True,
    )
    assert ok_test.messenger_sync_drain_in_test is True
    assert ok_test.order_sync_dispatch_in_test is True


def test_migrations_idempotent_foreign_keys_and_existing_data_preserved(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy_copy.db"
    real_db = Path("storage/chatbot.db")
    if real_db.exists():
        shutil.copy2(real_db, db_file)
        with sqlite3.connect(db_file) as raw_conn:
            orig_knowledge = raw_conn.execute("SELECT COUNT(*) FROM knowledge_items").fetchone()[0]
            orig_messages = raw_conn.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0]
    else:
        with sqlite3.connect(db_file) as raw_conn:
            raw_conn.executescript(
                """
                CREATE TABLE knowledge_items (
                    id TEXT PRIMARY KEY, team_id TEXT NOT NULL, title TEXT NOT NULL,
                    content TEXT NOT NULL, item_type TEXT NOT NULL DEFAULT 'prompt',
                    category TEXT NOT NULL DEFAULT '', tags TEXT NOT NULL DEFAULT '[]',
                    source TEXT NOT NULL DEFAULT 'manual', is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, team_id TEXT NOT NULL,
                    user_id TEXT NOT NULL, conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL
                );
                INSERT INTO knowledge_items VALUES ('k1', 'dtfood', 'T1', 'C1', 'faq', '', '[]', 'manual', 1, '2026-01-01', '2026-01-01');
                INSERT INTO chat_messages (team_id, user_id, conversation_id, role, content, created_at)
                    VALUES ('dtfood', 'u1', 'c1', 'user', 'hi', '2026-01-01');
                """
            )
            orig_knowledge = 1
            orig_messages = 1

    # Run migration twice to verify idempotency.
    db1 = Database(str(db_file))
    db1.close()
    db2 = Database(str(db_file))
    try:
        conn = db2._connect()
        try:
            fk = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
            assert fk == 1

            assert conn.execute("SELECT COUNT(*) FROM knowledge_items").fetchone()[0] == orig_knowledge
            assert conn.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0] == orig_messages

            versions = [r[0] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()]
            assert versions == ["001", "002", "003", "004", "005", "006", "007", "008", "009", "010"]

            tables = {
                r[0]
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            for expected in {
                "schema_migrations",
                "team_state",
                "order_drafts",
                "orders",
                "order_outbox",
                "tool_executions",
                "messenger_queue",
                "chat_metrics",
                "team_api_keys",
                "handoff_events",
                "widget_configs",
                "session_states",
            }:
                assert expected in tables

            # Foreign key check on order_outbox -> orders
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO order_outbox (
                        order_id, team_id, destination, event_type, idempotency_key,
                        payload_json, status, created_at, updated_at
                    ) VALUES ('missing-order', 'dtfood', 'google_sheet', 'order_created', 'k1', '{}', 'pending', '2026-01-01', '2026-01-01')
                    """
                )
        finally:
            db2._close_conn(conn)
    finally:
        db2.close()


def test_concurrent_multiprocess_migrations(tmp_path: Path) -> None:
    db_file = str(tmp_path / "concurrent.db")
    with ProcessPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_init_db_in_worker, db_file)
        f2 = pool.submit(_init_db_in_worker, db_file)
        assert f1.result(timeout=20) == ["001", "002", "003", "004", "005", "006", "007", "008", "009", "010"]
        assert f2.result(timeout=20) == ["001", "002", "003", "004", "005", "006", "007", "008", "009", "010"]


def test_migration_010_repairs_legacy_007_widget_configs_collision(tmp_path: Path) -> None:
    db_file = tmp_path / "collided_007.db"
    with sqlite3.connect(db_file) as raw_conn:
        raw_conn.executescript(
            """
            CREATE TABLE knowledge_items (
                id TEXT PRIMARY KEY, team_id TEXT NOT NULL, title TEXT NOT NULL,
                content TEXT NOT NULL, item_type TEXT NOT NULL DEFAULT 'prompt',
                category TEXT NOT NULL DEFAULT '', tags TEXT NOT NULL DEFAULT '[]',
                source TEXT NOT NULL DEFAULT 'manual', is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT, team_id TEXT NOT NULL,
                user_id TEXT NOT NULL, conversation_id TEXT NOT NULL,
                role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE support_escalations (
                id TEXT PRIMARY KEY, team_id TEXT NOT NULL, user_id TEXT NOT NULL,
                conversation_id TEXT NOT NULL, channel TEXT NOT NULL DEFAULT 'API',
                reason TEXT NOT NULL, customer_message TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'Chờ xử lý',
                sheet_synced INTEGER NOT NULL DEFAULT 0, sheet_error TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE TABLE schema_migrations (
                version TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TEXT NOT NULL
            );
            """
        )
        for version, name, fn in (
            ("001", "initial_enterprise_tables", _migration_001_enterprise_tables),
            ("002", "consultation_knowledge_tables", _migration_002_consultation_knowledge_tables),
            ("003", "conversation_contexts", _migration_003_conversation_contexts),
            ("004", "handoff_requests", _migration_004_handoff_requests),
            ("005", "tool_execution_lease", _migration_005_tool_execution_lease),
            ("006", "orders_draft_order_id", _migration_006_orders_draft_order_id),
            ("007", "widget_configs", _migration_008_widget_configs),
            ("008", "widget_configs", _migration_008_widget_configs),
            ("009", "stage2_session_state_and_metrics", _migration_009_stage2_session_state_and_metrics),
        ):
            fn(raw_conn)
            raw_conn.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (version, name, "2026-12-20T00:00:00+00:00"),
            )
        raw_conn.commit()

        tables_before = {
            r[0]
            for r in raw_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        ho_cols_before = {
            str(r[1])
            for r in raw_conn.execute("PRAGMA table_info(handoff_requests)").fetchall()
        }
        assert "handoff_events" not in tables_before
        assert "accepted_by" not in ho_cols_before

    db = Database(str(db_file))
    try:
        conn = db._connect()
        try:
            versions = [
                r[0]
                for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
            ]
            assert "010" in versions

            tables_after = {
                r[0]
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            assert "handoff_events" in tables_after

            ho_cols_after = {
                str(r[1])
                for r in conn.execute("PRAGMA table_info(handoff_requests)").fetchall()
            }
            for col in ("accepted_by", "accepted_at", "closed_by", "closed_at", "close_reason"):
                assert col in ho_cols_after
        finally:
            db._close_conn(conn)

        service = HandoffService(db)
        ho = service.create_handoff(
            team_id="dtfood",
            user_id="wuser_test",
            conversation_id="wconv_test",
            customer_need="Cho mình gặp nhân viên hỗ trợ",
            reason="human_request",
        )
        assert ho["id"].startswith("HO-")

        listed = service.list_handoffs("dtfood")
        assert any(item["id"] == ho["id"] for item in listed)

        events = service.list_events("dtfood", ho["id"])
        assert any(evt["event_type"] == "created" for evt in events)
    finally:
        db.close()


def test_provider_capability_contracts() -> None:
    groq = GroqLLMProvider(api_key="k", model="qwen/qwen3.8-27b")
    assert groq.capabilities.provider_name == "groq"
    assert groq.capabilities.supports_tool_calling is True

    oai = OpenAICompatibleLLMProvider(base_url="http://localhost:8000/v1", api_key="", model="local-4b", supports_tool_calling=False)
    assert oai.capabilities.supports_tool_calling is False

    e5 = HuggingFaceEmbeddingProvider(model_name="intfloat/multilingual-e5-small")
    assert e5.capabilities.query_prefix == "query: "
    assert e5.capabilities.document_prefix == "passage: "

    minilm = HuggingFaceEmbeddingProvider(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    assert minilm.capabilities.query_prefix == ""
    assert minilm.capabilities.document_prefix == ""

    addr = OfflineVNAddressValidatorProvider()
    assert addr.capabilities.supports_format_validation is True
    assert addr.capabilities.supports_normalization is True
    assert addr.capabilities.supports_geocoding is False
    assert addr.capabilities.supports_serviceability is False
    res = addr.validate("123 Lê Lợi, Phường Bến Nghé, Quận 1, TP HCM")
    assert res.is_valid is True

    gs = GoogleSheetOrderSink(sheet_id="s1", credentials_path="credentials.json")
    assert gs.capabilities.supports_idempotency is True
    assert gs.capabilities.supports_lookup is True

    wh = WebhookOrderSink(webhook_url="https://example.com/hook")
    assert wh.capabilities.supports_idempotency is True
    assert wh.capabilities.supports_lookup is False
