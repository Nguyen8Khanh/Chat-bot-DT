from __future__ import annotations

import shutil
from pathlib import Path

from app.db import Database
from app.services.consultation import KnowledgeCatalogService, ProductUnderstandingService


def _setup_catalog(tmp_path: Path) -> tuple[Database, KnowledgeCatalogService, ProductUnderstandingService]:
    db_file = tmp_path / "stage2.db"
    real_db = Path("storage/chatbot.db")
    if real_db.exists():
        shutil.copy2(real_db, db_file)
        db = Database(str(db_file))
        cat = KnowledgeCatalogService(db=db)
        cat.import_from_knowledge_items("dtfood")
    else:
        db = Database(str(db_file))
        cat = KnowledgeCatalogService(db=db)
        cat.upsert_product(
            team_id="dtfood", name="DTNest - Yến tươi thố 800g", sku="DT-YT800",
            product_kind="finished_product", product_line="DTNest", spec_unit="18 Thố/Thùng",
            description="Sợi yến tươi nguyên chất 20%", attributes={"package_form": "thố"},
            aliases=["Yến tươi thố 800g", "thố"], source_ref="doc#1",
        )
        cat.upsert_product(
            team_id="dtfood", name="DTNest - Yến chưng đường phèn 70ml", sku="DT-YDP70",
            product_kind="finished_product", product_line="DTNest", spec_unit="60 Hũ/Thùng",
            description="Sợi yến tươi 6g hũ 70ml", attributes={"package_form": "hũ"},
            aliases=["DTNest Đường phèn 70ml", "hũ"], source_ref="doc#1",
        )
        cat.upsert_product(
            team_id="dtfood", name="DTNest - Lốc Yến chưng đường phèn (6 hũ)", sku="DT-YDP70L6",
            product_kind="finished_product", product_line="DTNest", spec_unit="20 Log/Thùng",
            description="Lốc 6 hũ 70ml", attributes={"package_form": "lốc"},
            aliases=["Lốc Yến chưng đường phèn"], source_ref="doc#1",
        )
        cat.upsert_product(
            team_id="dtfood", name="KhaNest - Yến chưng đường phèn 70ml", sku="KN-YDP70",
            product_kind="finished_product", product_line="KhaNest", spec_unit="90 Hũ/Thùng",
            description="Sợi yến tươi 3,6g hũ 70ml", attributes={"package_form": "hũ"},
            aliases=["KhaNest Đường phèn 70ml", "hũ"], source_ref="doc#1",
        )
        cat.upsert_product(
            team_id="dtfood", name="DTNest TPBS Sữa yến trẻ em 70ml", sku="DT-STK70",
            product_kind="finished_product", product_line="DTNest", spec_unit="60 Hũ/Thùng",
            description="Sợi yến tươi 6g bột sữa 7% trẻ em", attributes={"package_form": "hũ"},
            aliases=["sữa yến", "DT-STK70"], source_ref="doc#1",
        )
        cat.upsert_product(
            team_id="dtfood", name="DTNest Đường phèn Nhân sâm 70ml", sku="DT-YS70",
            product_kind="finished_product", product_line="DTNest", spec_unit="60 Hũ/Thùng",
            description="Yến chưng nhân sâm 70ml", attributes={"package_form": "hũ"},
            aliases=["yến nhân sâm"], source_ref="doc#1",
        )
        cat.record_conflict(
            team_id="dtfood", entity_type="product", entity_ref="DT-YT800",
            conflict_reason="Barcode mismatch", source_a="MUC_II", value_a="1", source_b="MUC_III", value_b="2",
        )
        cat.record_conflict(
            team_id="dtfood", entity_type="promotion", entity_ref="DT-YS70",
            conflict_reason="Missing CTKM", source_a="MUC_II", value_a="DT-YS70", source_b="MUC_III", value_b="none",
        )
    pu = ProductUnderstandingService(db=db, catalog=cat)
    return db, cat, pu


def test_real_world_fresh_nest_and_bowl_scenario(tmp_path: Path) -> None:
    db, _, pu = _setup_catalog(tmp_path)
    try:
        # Turn 1: "Có bán yến tươi không?" -> asks clarification (raw vs finished)
        r1 = pu.understand(team_id="dtfood", query="Có bán yến tươi không?")
        assert r1.status == "ambiguous"
        assert r1.needs_clarification is True
        assert r1.clarification_question and "nguyên liệu" in r1.clarification_question

        # Turn 2: "Ý là yến tươi thô ấy." -> never concludes not sold; raw_material not in verified catalog
        r2 = pu.understand(team_id="dtfood", query="Ý là yến tươi thô ấy.")
        assert r2.status == "not_found_in_verified_catalog"
        assert "never_conclude_not_sold" in r2.notes
        assert "raw_material_not_in_verified_catalog" in r2.notes

        # Turn 3: "Ủa chớ có thố mà." -> resolves to thố 800g finished product, NEVER conflates with raw nest!
        r3 = pu.understand(team_id="dtfood", query="Ủa chớ có thố mà.")
        assert r3.status == "matched"
        assert r3.matched_product is not None
        assert r3.matched_product.sku == "DT-YT800"
        assert r3.matched_product.product_kind == "finished_product"
        assert "finished_product_distinct_from_raw" in r3.notes
    finally:
        db.close()


def test_20_product_understanding_scenarios(tmp_path: Path) -> None:
    db, cat, pu = _setup_catalog(tmp_path)
    try:
        # 1. Yến tươi -> ambiguous
        assert pu.understand(team_id="dtfood", query="yến tươi").needs_clarification is True

        # 2. Yến tươi thô -> raw_material not found in verified catalog
        r_raw = pu.understand(team_id="dtfood", query="yến tươi thô")
        assert r_raw.entities.product_kind_hint == "raw_material"
        assert r_raw.status == "not_found_in_verified_catalog"

        # 3. Yến đã chưng -> finished_product candidates, asks clarification
        r_chung = pu.understand(team_id="dtfood", query="yến đã chưng")
        assert r_chung.entities.product_kind_hint == "finished_product"
        assert r_chung.status == "ambiguous" and len(r_chung.candidates) >= 2

        # 4 & 5. Loại thố / thố 800g -> DT-YT800
        assert pu.understand(team_id="dtfood", query="loại thố").matched_product.sku == "DT-YT800"
        assert pu.understand(team_id="dtfood", query="thố 800g").matched_product.sku == "DT-YT800"

        # 6. Hũ 70ml -> multiple 70ml jars -> disambiguates
        r_hu = pu.understand(team_id="dtfood", query="hũ 70ml")
        assert r_hu.status == "ambiguous" and r_hu.needs_clarification is True

        # 7. Sản phẩm dành cho trẻ em -> matches kids lines
        r_kids = pu.understand(team_id="dtfood", query="sản phẩm dành cho trẻ em")
        assert r_kids.entities.target_audience == "trẻ em"
        assert len(r_kids.candidates) >= 1

        # 8. Sản phẩm cao cấp hơn (with KhaNest context)
        r_up = pu.understand(
            team_id="dtfood",
            query="có loại cao cấp hơn không",
            conversation_context={"mentioned_products": [], "selected_product_id": ""},
        )
        assert len(r_up.candidates) >= 1
        assert all(c.product_line in {"DTNest", "Chè Yến"} for c in r_up.candidates)

        # 9 & 10. "loại lúc nãy" / "sản phẩm đó giá bao nhiêu" with and without context
        r_no_ctx = pu.understand(team_id="dtfood", query="loại lúc nãy")
        assert r_no_ctx.status == "missing_context" and r_no_ctx.needs_clarification is True

        bowl_id = pu.understand(team_id="dtfood", query="thố 800g").matched_product.product_id
        r_with_ctx = pu.understand(
            team_id="dtfood",
            query="sản phẩm đó giá bao nhiêu",
            conversation_context={"selected_product_id": bowl_id, "mentioned_products": [bowl_id]},
        )
        assert r_with_ctx.status == "matched"
        assert r_with_ctx.matched_product.product_id == bowl_id

        # 11. Light typo ("dương phèn" / "thố 800g")
        r_typo = pu.understand(team_id="dtfood", query="yến chưng dường phèn nhân sâm 70ml")
        assert r_typo.candidates and any(c.sku == "DT-YS70" for c in r_typo.candidates)

        # 12. Unaccented Vietnamese ("tho 800g", "sua yen")
        assert pu.understand(team_id="dtfood", query="tho 800g").matched_product.sku == "DT-YT800"
        r_unacc = pu.understand(team_id="dtfood", query="sua yen")
        assert any(c.sku == "DT-STK70" for c in r_unacc.candidates)

        # 13. Informal name ("đông trùng" / "tứ vị")
        r_inf = pu.understand(team_id="dtfood", query="sữa yến cho bé")
        assert any(c.sku == "DT-STK70" for c in r_inf.candidates)

        # 14. Non-existent spec + strict ml vs g separation (70g != 70ml, 500ml does not exist)
        assert pu.understand(team_id="dtfood", query="hũ 500ml").status == "not_found_in_verified_catalog"
        assert pu.understand(team_id="dtfood", query="yến 70g").status == "not_found_in_verified_catalog"

        # 15. Product not in catalog
        assert pu.understand(team_id="dtfood", query="mì tôm yến").status == "not_found_in_verified_catalog"

        # 16 & 17. Same alias / same line different specs (hũ vs lốc)
        r_line = pu.understand(team_id="dtfood", query="DTNest đường phèn")
        assert r_line.status == "ambiguous" and len(r_line.candidates) >= 2

        # 18. Product with pending verification / conflict
        r_conf = pu.understand(team_id="dtfood", query="DT-YT800")
        assert r_conf.verification_status == "pending_verification"
        assert len(r_conf.pending_conflicts) >= 1

        # 19. Two customers with isolated product contexts
        jar_id = pu.understand(team_id="dtfood", query="DT-YDP70").matched_product.product_id
        c1 = pu.understand(team_id="dtfood", query="loại này", conversation_context={"selected_product_id": bowl_id})
        c2 = pu.understand(team_id="dtfood", query="loại này", conversation_context={"selected_product_id": jar_id})
        assert c1.matched_product.sku == "DT-YT800"
        assert c2.matched_product.sku == "DT-YDP70"

        # 20. Topic shift mid-conversation (user previously looked at bowl_id, now asks for KhaNest)
        r_shift = pu.understand(
            team_id="dtfood",
            query="KhaNest đường phèn 70ml",
            conversation_context={"selected_product_id": bowl_id},
        )
        assert r_shift.candidates and all("KhaNest" in c.product_line for c in r_shift.candidates)
    finally:
        db.close()
