from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

from app.db import Database
from app.services.cache import SemanticAnswerCache
from app.services.consultation import BRAND_DISPLAY_NAME, BRAND_SAMPLE_GREETING, KnowledgeCatalogService
from app.services.rag_service import RAGService
from tests.conftest import FakeDeterministicEmbeddings


def test_brand_greeting_uses_dt_food_without_unverified_legal_name() -> None:
    assert BRAND_DISPLAY_NAME == "DT Food"
    assert "DT Food" in BRAND_SAMPLE_GREETING
    assert "TNHH" not in BRAND_SAMPLE_GREETING
    assert "Cổ phần" not in BRAND_SAMPLE_GREETING


def test_product_classification_raw_vs_finished_and_jar_vs_bowl(tmp_path: Path) -> None:
    db = Database(str(tmp_path / "cat.db"))
    try:
        cat = KnowledgeCatalogService(db=db)
        p_raw = cat.upsert_product(
            team_id="dtfood",
            name="Yến tổ thô Khánh Hòa",
            sku=None,
            product_kind="raw_material",
            spec_unit="hộp 100g",
            source_ref="manual:raw",
        )
        p_jar = cat.upsert_product(
            team_id="dtfood",
            name="DTNest Đường phèn 70ml",
            sku="DT-YDP70",
            product_kind="finished_product",
            spec_unit="hũ 70ml",
            attributes={"package_form": "hũ"},
            aliases=["yến chưng hũ 70ml"],
            source_ref="manual:jar",
        )
        p_bowl = cat.upsert_product(
            team_id="dtfood",
            name="DTNest Yến tươi thố 800g",
            sku="DT-YT800",
            product_kind="finished_product",
            spec_unit="thố 800g",
            attributes={"package_form": "thố"},
            aliases=["yến tươi thố 800g"],
            source_ref="manual:bowl",
        )
        assert p_raw != p_jar != p_bowl

        raw_items = cat.search_products("dtfood", product_kind="raw_material")
        assert [r["name"] for r in raw_items] == ["Yến tổ thô Khánh Hòa"]

        jars = cat.search_products("dtfood", package_form="hũ")
        assert [r["sku"] for r in jars] == ["DT-YDP70"]

        bowls = cat.search_products("dtfood", package_form="thố")
        assert [r["sku"] for r in bowls] == ["DT-YT800"]
    finally:
        db.close()


def test_price_by_spec_and_promotion_validity_filtering(tmp_path: Path) -> None:
    db = Database(str(tmp_path / "promo.db"))
    try:
        cat = KnowledgeCatalogService(db=db)
        pid = cat.upsert_product(
            team_id="dtfood",
            name="DTNest Yến tươi thố 800g",
            sku="DT-YT800",
            spec_unit="thố 800g",
            source_ref="doc:test",
        )
        cat.upsert_price_rule(
            team_id="dtfood",
            product_id=pid,
            price_type="retail_vat",
            spec_unit="thố",
            amount_vnd=1_200_000,
            valid_from="2026-12-01",
            valid_to="2026-12-31",
            source_ref="doc:test#price",
        )
        cat.upsert_price_rule(
            team_id="dtfood",
            product_id=pid,
            price_type="case_vat",
            spec_unit="18 Thố/Thùng",
            amount_vnd=21_600_000,
            valid_from="2026-12-01",
            valid_to="2026-12-31",
            source_ref="doc:test#case",
        )
        cat.upsert_promotion(
            team_id="dtfood",
            title="CTKM T12/2026 - DT-YT800",
            description="Mua 3 tặng 1 cùng mã",
            product_id=pid,
            conditions="Mua 3 tặng 1 cùng mã",
            valid_from="2026-12-01",
            valid_to="2026-12-31",
            source_ref="doc:test#promo12",
        )
        cat.upsert_promotion(
            team_id="dtfood",
            title="CTKM Hết Hạn T10/2026",
            description="Giảm 20%",
            product_id=pid,
            valid_from="2026-10-01",
            valid_to="2026-10-31",
            source_ref="doc:test#promo10",
        )

        detail_dec = cat.get_product_detail("dtfood", pid, as_of_date="2026-12-16")
        assert detail_dec is not None
        assert detail_dec["source_ref"] == "doc:test"
        assert {p["price_type"]: p["amount_vnd"] for p in detail_dec["prices"]} == {
            "retail_vat": 1_200_000,
            "case_vat": 21_600_000,
        }
        assert [p["title"] for p in detail_dec["active_promotions"]] == ["CTKM T12/2026 - DT-YT800"]

        # After 2026-12-31, December promo is expired and excluded automatically
        assert cat.get_active_promotions("dtfood", product_id=pid, as_of_date="2027-01-05") == []
    finally:
        db.close()


def test_team_isolation_and_cache_invalidation_on_catalog_change(tmp_path: Path) -> None:
    db = Database(str(tmp_path / "iso.db"))
    try:
        emb = FakeDeterministicEmbeddings(dimension=64)
        rag = RAGService(db=db, faiss_dir=str(tmp_path / "faiss"), embedding_model="mini", embeddings=emb)
        sem = SemanticAnswerCache(embed_fn=emb.embed_query, enabled=True)
        cat = KnowledgeCatalogService(db=db, rag_service=rag, semantic_cache=sem)

        pid_a = cat.upsert_product(team_id="dtfood", name="Yến A", sku="SKU-A", source_ref="src:a")
        pid_b = cat.upsert_product(team_id="team_b", name="Cà phê B", sku="SKU-B", source_ref="src:b")

        assert len(cat.search_products("dtfood")) == 1
        assert cat.get_product_detail("team_b", pid_a) is None
        assert cat.delete_product("team_b", pid_a) is False

        sem.store(team_id="dtfood", knowledge_version=1, index_version=0, question="Yến A là gì?", answer="Sản phẩm A của DT Food.")
        sem.store(team_id="team_b", knowledge_version=1, index_version=0, question="Cà phê B là gì?", answer="Sản phẩm B của Team B.")

        kv_before = db.get_team_state("dtfood")["knowledge_version"]
        cat.upsert_product(team_id="dtfood", name="Yến A Mới", sku="SKU-A", source_ref="src:a2")
        kv_after = db.get_team_state("dtfood")["knowledge_version"]
        assert kv_after > kv_before
        assert sem.lookup(team_id="dtfood", knowledge_version=1, index_version=0, question="Yến A là gì?") is None
        assert sem.lookup(team_id="team_b", knowledge_version=1, index_version=0, question="Cà phê B là gì?") == "Sản phẩm B của Team B."
        assert cat.get_product_detail("team_b", pid_b) is not None
    finally:
        db.close()


def test_import_idempotency_conflict_detection_and_legacy_preservation(tmp_path: Path) -> None:
    copy_db = tmp_path / "chatbot_copy.db"
    real_db = Path("storage/chatbot.db")
    if real_db.exists():
        shutil.copy2(real_db, copy_db)
        with sqlite3.connect(copy_db) as rc:
            orig_items = rc.execute("SELECT COUNT(*) FROM knowledge_items").fetchone()[0]
    else:
        db_seed = Database(str(copy_db))
        db_seed.create_knowledge_item(
            team_id="dtfood",
            title="Tổng hợp tài liệu thông tin",
            content=(
                "Công ty Cổ phần DT FOOD (cũng ghi Công ty TNHH DT Food)\n"
                "Sản phẩm & Mã SKU: DTNest Yến tươi thố 800g (DT-YT800 | 8936150492261) | Thành phần chính chi tiết: Yến tươi 20%\n"
                "STT: 26 | Mã hàng: DT-YT800 | Mã Barcode: 8938548844386 | Tên sản phẩm: DTNest - Yến tươi thố 800g | Quy cách: 18 Thố/Thùng | Giá thùng VAT (VNĐ): 21,600,000 | Giá bán lẻ (VNĐ): 1,200,000 | Khuyến mãi T12/2026: Mua 3 tặng 1 cùng mã\n"
                "DT-YS70 chưa có trong bảng CTKM T12/2026"
            ),
            item_type="document",
            source="import:Tổng hợp tài liệu thông tin.docx",
        )
        db_seed.close()
        orig_items = 1

    db = Database(str(copy_db))
    try:
        cat = KnowledgeCatalogService(db=db)
        s1 = cat.import_from_knowledge_items("dtfood")
        s2 = cat.import_from_knowledge_items("dtfood")
        assert s1["products_processed"] == s2["products_processed"]
        assert s1["prices_processed"] == s2["prices_processed"]
        assert s1["promotions_processed"] == s2["promotions_processed"]
        assert s1["promotions_processed"] > 0

        conflicts = cat.list_conflicts("dtfood", status="pending_verification")
        assert len(conflicts) >= 3
        reasons = {c["entity_ref"] for c in conflicts}
        assert {"legal_entity_name", "DT-YT800", "DT-YS70"}.issubset(reasons)

        # Legacy knowledge_items preserved intact
        with db._connect() as conn:
            assert conn.execute("SELECT COUNT(*) FROM knowledge_items").fetchone()[0] == orig_items
    finally:
        db.close()
