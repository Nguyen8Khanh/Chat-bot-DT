"""Unit, Property-Based/Invariant, and Regression tests for PromotionCalculator, PriceCalculator,
ToolRegistry, OrderDraftService slot-locking, short replies, and rural address validation.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from langchain_core.tools import tool

from app.db import Database
from app.services.consultation.promotion_engine import (
    OrderLineItem,
    PriceCalculator,
    PromotionCalculator,
    PromotionRule,
    is_target_total_quantity_query,
)
from app.services.orders.order_draft import OrderDraftService
from app.services.tool_registry import ToolRegistry
from app.services.validators import validate_address


def _buy3_get1_rule(*, end_date: str = "2099-12-31", status: str = "active", verification_status: str = "verified") -> PromotionRule:
    return PromotionRule(
        promotion_id="PROMO-B3G1",
        promotion_name="Mua 3 tặng 1 Yến tươi thố 800g",
        description="Áp dụng lặp lại theo từng nhóm 3 thố",
        promotion_type="buy_x_get_y",
        applicable_products=("DT-YT800", "Yến tươi thố 800g"),
        start_date="2025-01-01",
        end_date=end_date,
        gift_product="Yến tươi thố 800g",
        gift_quantity=1,
        minimum_quantity=3,
        repeatable=True,
        stackable=False,
        status=status,
        verification_status=verification_status,
    )


@pytest.mark.parametrize(
    ("purchased", "expected_gift", "expected_total"),
    [
        (1, 0, 1),
        (2, 0, 2),
        (3, 1, 4),
        (4, 1, 5),
        (5, 1, 6),
        (6, 2, 8),
        (7, 2, 9),
        (8, 2, 10),
        (9, 3, 12),
        (10, 3, 13),
    ],
)
def test_buy_7_items_calculates_correct_gifts(purchased: int, expected_gift: int, expected_total: int) -> None:
    rule = _buy3_get1_rule()
    bd = PriceCalculator.calculate(
        items=[OrderLineItem("DT-YT800", "Yến tươi thố 800g", 1_200_000, purchased)],
        promotions=[rule],
        as_of_date="2026-06-01",
    )
    assert bd.purchased_quantity == purchased
    assert bd.gift_quantity == expected_gift
    assert bd.total_delivered_quantity == expected_total
    assert bd.billable_quantity == purchased
    assert bd.total_payable_vnd == purchased * 1_200_000


def test_retail_item_is_not_lost_and_total_amount_includes_all_paid_items() -> None:
    rule = _buy3_get1_rule()
    bd = PriceCalculator.calculate(
        items=[OrderLineItem("DT-YT800", "Yến tươi thố 800g", 1_200_000, 7)],
        promotions=[rule],
        as_of_date="2026-06-01",
    )
    # 7 purchased (2 groups of 3 + 1 retail) -> 2 gifts, 9 delivered, 7 paid
    assert bd.purchased_quantity == 7
    assert bd.gift_quantity == 2
    assert bd.total_delivered_quantity == 9
    assert bd.subtotal_vnd == 8_400_000
    assert bd.total_payable_vnd == 8_400_000


def test_promotion_types_and_eligibility_constraints() -> None:
    # Percent discount, fixed discount, free shipping, max gift cap, invoice threshold, customer segment, excluded
    pct_rule = PromotionRule(
        promotion_id="P-PCT",
        promotion_name="Giảm 10%",
        description="Giảm 10% cho đơn từ 2 sản phẩm",
        promotion_type="percent_discount",
        applicable_products=("*",),
        discount_value=10.0,
        minimum_quantity=2,
        start_date="2025-01-01",
        end_date="2099-12-31",
    )
    bd_pct = PriceCalculator.calculate(
        items=[OrderLineItem("SP1", "Yến hũ 70ml", 100_000, 2)],
        promotions=[pct_rule],
        as_of_date="2026-06-01",
    )
    assert bd_pct.discount_vnd == 20_000
    assert bd_pct.total_payable_vnd == 180_000

    # Ineligible (qty=1 < min=2)
    bd_ineligible = PriceCalculator.calculate(
        items=[OrderLineItem("SP1", "Yến hũ 70ml", 100_000, 1)],
        promotions=[pct_rule],
        as_of_date="2026-06-01",
    )
    assert bd_ineligible.discount_vnd == 0
    assert bd_ineligible.applied_promotion_ids == ()

    # Expired promotion
    expired = _buy3_get1_rule(end_date=(date.today() - timedelta(days=1)).isoformat())
    ok, reason, _ = PromotionCalculator.evaluate_rule(
        expired,
        items=[OrderLineItem("DT-YT800", "Yến tươi thố 800g", 1_200_000, 3)],
    )
    assert not ok
    assert "hết hạn" in reason.lower()

    # Max gift quantity cap & customer tier & free shipping stackable
    capped = PromotionRule(
        promotion_id="P-CAP",
        promotion_name="Mua 3 tặng 1 tối đa 2",
        description="Cap 2",
        promotion_type="buy_x_get_y",
        applicable_products=("DT-YT800",),
        minimum_quantity=3,
        gift_quantity=1,
        max_gift_quantity=2,
        start_date="2025-01-01",
        end_date="2099-12-31",
    )
    free_ship = PromotionRule(
        promotion_id="P-SHIP",
        promotion_name="Freeship đơn từ 500k",
        description="Freeship",
        promotion_type="free_shipping",
        applicable_products=("*",),
        minimum_order_amount_vnd=500_000,
        stackable=True,
        start_date="2025-01-01",
        end_date="2099-12-31",
    )
    bd_cap = PriceCalculator.calculate(
        items=[OrderLineItem("DT-YT800", "Yến tươi thố 800g", 1_200_000, 9)],
        promotions=[capped, free_ship],
        shipping_fee_vnd=35_000,
        as_of_date="2026-06-01",
    )
    assert bd_cap.gift_quantity == 2
    assert bd_cap.free_shipping_applied is True
    assert bd_cap.shipping_fee_vnd == 0
    assert bd_cap.total_payable_vnd == 9 * 1_200_000


def test_promotion_comparison_uses_verified_rules() -> None:
    b3g1 = _buy3_get1_rule()
    pct10 = PromotionRule(
        promotion_id="P-10PCT",
        promotion_name="Giảm 10%",
        description="Giảm 10%",
        promotion_type="percent_discount",
        applicable_products=("DT-YT800",),
        discount_value=10.0,
        minimum_quantity=1,
        start_date="2025-01-01",
        end_date="2099-12-31",
    )
    unverified = _buy3_get1_rule(verification_status="pending_verification")
    options = PriceCalculator.compare_promotions(
        items=[OrderLineItem("DT-YT800", "Yến tươi thố 800g", 1_200_000, 3)],
        promotions=[pct10, b3g1, unverified],
        as_of_date="2026-06-01",
    )
    assert len(options) == 2
    assert options[0].promotion_id == "PROMO-B3G1"  # 1.200.000đ gift > 360.000đ discount
    assert all(o.promotion_id == "PROMO-B3G1" or o.promotion_id == "P-10PCT" for o in options)


@pytest.mark.parametrize("qty", [1, 2, 3, 5, 7, 12, 25, 50])
def test_property_invariants_price_and_promotion(qty: int) -> None:
    rule = _buy3_get1_rule()
    bd1 = PriceCalculator.calculate(
        items=[OrderLineItem("DT-YT800", "Yến tươi thố 800g", 1_200_000, qty)],
        promotions=[rule],
        shipping_fee_vnd=30_000,
        as_of_date="2026-06-01",
    )
    bd2 = PriceCalculator.calculate(
        items=[OrderLineItem("DT-YT800", "Yến tươi thố 800g", 1_200_000, qty)],
        promotions=[rule],
        shipping_fee_vnd=30_000,
        as_of_date="2026-06-01",
    )
    assert bd1 == bd2
    assert bd1.purchased_quantity >= 0
    assert bd1.gift_quantity >= 0
    assert bd1.total_payable_vnd >= 0
    assert bd1.total_delivered_quantity == bd1.purchased_quantity + bd1.gift_quantity


def test_unregistered_tool_is_rejected_by_registry() -> None:
    @tool
    def create_order_in_sheet(customer_name: str) -> str:
        """Dummy."""
        return customer_name

    reg = ToolRegistry([create_order_in_sheet])
    res_bad = reg.execute("create_order_in sheet", {"customer_name": "Lê Hải"})
    assert not res_bad.ok
    assert res_bad.error_code == "tool_use_failed"

    res_ok = reg.execute("create_order_in_sheet", {"customer_name": "Lê Hải"})
    assert res_ok.ok
    assert res_ok.output == "Lê Hải"


def test_draft_slot_preservation_and_short_replies(tmp_path) -> None:
    db = Database(str(tmp_path / "draft.db"))
    try:
        svc = OrderDraftService(db)
        svc.merge_slots(
            "dtfood",
            "u1",
            "c1",
            {
                "product_id": "DT-YT800",
                "product_name": "Yến tươi thố 800g",
                "quantity": 7,
                "gift_quantity": 2,
                "unit_price": 1_200_000,
                "subtotal": 8_400_000,
                "total_amount": 8_400_000,
                "customer_name": "Lê Hải",
            },
        )
        # Updating address/phone/name must NOT overwrite product/quantity/price
        svc.merge_slots(
            "dtfood",
            "u1",
            "c1",
            {
                "product_name": "DTNest Đường phèn Tứ vị 70ml",
                "quantity": 1,
                "unit_price": 120_000,
                "phone": "0399181878",
                "address_components": {
                    "hamlet": "Thôn Tân Sơn",
                    "ward": "Xã Tân Định",
                    "province": "Khánh Hòa",
                },
            },
            explicit_product_change=False,
        )
        d = svc.get_draft("dtfood", "u1", "c1")
        assert d is not None
        p = d["payload"]
        assert p["product_name"] == "Yến tươi thố 800g"
        assert p["quantity"] == 7
        assert p["unit_price"] == 1_200_000
        assert p["customer_name"] == "Lê Hải"
        assert p["phone"] == "0399181878"

        # Short replies "00", "ờ số nhà đó", "DT8 nha không có số nhà"
        for short_txt in ("00", "ờ số nhà đó", "DT8 nha không có số nhà"):
            sr = OrderDraftService.resolve_short_reply(short_txt, draft_payload=p, pending_field="house_number")
            assert sr["matched"] is True
            svc.merge_slots("dtfood", "u1", "c1", sr["patch"])
            p = svc.get_draft("dtfood", "u1", "c1")["payload"]
            assert p["product_name"] == "Yến tươi thố 800g"
            assert p["quantity"] == 7

        assert p["address_components"]["road_hint"] == "DT8"
        assert p["address_components"]["no_house_number"] is True
        assert "Thôn Tân Sơn" in p["address"]
        assert "Khánh Hòa" in p["address"]

        summary = OrderDraftService.build_structured_summary(p)
        assert "Yến tươi thố 800g" in summary
        assert "7" in summary
        assert "8,400,000đ" in summary
    finally:
        db.close()


def test_rural_address_validation_cases() -> None:
    # A: Full rural address without house number
    r_a = validate_address("Thôn Tân Sơn, xã Tân Định, Khánh Hòa")
    assert r_a.is_valid is True
    assert r_a.area_resolved is True
    assert r_a.deliverable is True

    # B: Road hint DT8 without house number
    r_b = validate_address("DT8, thôn Tân Sơn, xã Tân Định, Khánh Hòa")
    assert r_b.is_valid is True
    assert r_b.deliverable is True

    # C: Hamlet only -> asks ward/district/province, NOT house number
    r_c = validate_address("Tôi ở thôn Tân Sơn")
    assert r_c.is_valid is False
    assert r_c.needs_clarification is True
    assert "xã" in (r_c.error or "").lower()
    assert "bắt buộc số nhà" not in (r_c.error or "").lower()

    # D: Explicitly no house number with rural address
    r_d = validate_address("Thôn Tân Sơn, xã Tân Định, Khánh Hòa, nhà tôi không có số nhà")
    assert r_d.is_valid is True
    assert r_d.no_house_number is True

    # E: Landmark reference with rural address
    r_e = validate_address("Thôn Tân Sơn, xã Tân Định, Khánh Hòa, gần trường tiểu học, cách chợ 200 mét")
    assert r_e.is_valid is True
    assert "gan truong tieu hoc" in r_e.delivery_note


def test_reverse_promotion_query_detection_and_target_total_math() -> None:
    assert is_target_total_quantity_query("tôi chỉ cần 12 thố thố thôi thì cần mua bao nhiêu thố") is True
    assert is_target_total_quantity_query("muốn nhận đủ 10 thố thì phải mua mấy thố?") is True
    assert is_target_total_quantity_query("12 thố bao nhiêu") is False
    assert is_target_total_quantity_query("mua 7 thố thì tổng nhận được mấy thố?") is False

    rule = _buy3_get1_rule()
    expected = {
        4: (3, 1, 4, 3_600_000),
        5: (4, 1, 5, 4_800_000),
        7: (6, 2, 8, 7_200_000),
        8: (6, 2, 8, 7_200_000),
        10: (8, 2, 10, 9_600_000),
        12: (9, 3, 12, 10_800_000),
    }
    for target, (exp_paid, exp_gift, exp_deliv, exp_total) in expected.items():
        bd = PriceCalculator.calculate_for_target_total(
            product_id="DT-YT800",
            product_name="DTNest - Yến tươi thố 800g",
            unit_price_vnd=1_200_000,
            target_total_quantity=target,
            promotions=[rule],
            as_of_date="2026-06-01",
        )
        assert bd.purchased_quantity == exp_paid
        assert bd.gift_quantity == exp_gift
        assert bd.total_delivered_quantity == exp_deliv
        assert bd.total_payable_vnd == exp_total

