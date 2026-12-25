from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from app.services.validators import (
    build_validation_tool,
    validate_address,
    validate_phone_number,
)


def test_offline_catalog_exists_and_is_compact() -> None:
    catalog_path = Path(__file__).resolve().parent.parent / "app" / "data" / "vn_admin_divisions.json.gz"
    assert catalog_path.is_file()
    assert catalog_path.stat().st_size < 100_000


def test_validate_phone_number_carriers_and_rejections() -> None:
    # Valid Vietnamese carrier numbers and +84 / 84 formats
    r1 = validate_phone_number("0399650178")
    assert r1.is_valid and r1.normalized == "0399650178" and r1.carrier == "Viettel"

    r2 = validate_phone_number("0918456723")
    assert r2.is_valid and r2.normalized == "0918456723" and r2.carrier == "Vinaphone"

    r3 = validate_phone_number("0704589123")
    assert r3.is_valid and r3.normalized == "0704589123" and r3.carrier == "Mobifone"

    r4 = validate_phone_number("+84 399 650 178")
    assert r4.is_valid and r4.normalized == "0399650178" and r4.carrier == "Viettel"

    r5 = validate_phone_number("84905123456")
    assert r5.is_valid and r5.normalized == "0905123456" and r5.carrier == "Mobifone"

    # Invalid prefixes (012x, 041x, 029x)
    for bad_prefix in ["0123456789", "0412345678", "0299123456"]:
        res = validate_phone_number(bad_prefix)
        assert not res.is_valid
        assert res.error

    # Wrong length
    short_res = validate_phone_number("091234567")
    assert not short_res.is_valid and "9 chữ số" in (short_res.error or "")

    long_res = validate_phone_number("09123456789")
    assert not long_res.is_valid and "11 chữ số" in (long_res.error or "")

    # Fake / repeated / sequential digits
    for fake in ["0987654321", "0000000000", "0900000000"]:
        res = validate_phone_number(fake)
        assert not res.is_valid
        assert res.error


def test_validate_address_v1_v2_aliases_and_rejections() -> None:
    # Valid classic 3-tier VN addresses
    valid_v1 = [
        "12 Lê Lợi, Phường 1, Tuy Hòa, Phú Yên",
        "KCN Đắc Lộc, xã Vĩnh Phương, TP. Nha Trang, tỉnh Khánh Hòa",
        "123 Nguyễn Huệ, Q1, TP.HCM",
        "Ngõ 45 Cầu Giấy, P. Dịch Vọng, Q. Cầu Giấy, HN",
        "Thôn Lương Hòa, xã Vĩnh Lương, Nha Trang, Khánh Hòa",
    ]
    for addr in valid_v1:
        res = validate_address(addr)
        assert res.is_valid, f"Expected valid for {addr!r}, got error: {res.error}"
        assert res.province

    # Valid 2025 2-tier merged ward
    res_v2 = validate_address("Số 10 Nguyễn Thị Minh Khai, Phường Bắc Nha Trang, Khánh Hòa")
    assert res_v2.is_valid, f"Expected valid for v2 address, got: {res_v2.error}"
    assert "Khánh Hòa" in res_v2.province

    # Street name containing another province must still resolve to Huế
    res_street = validate_address("45 Đường Hà Nội, Phường Vĩnh Ninh, Thành phố Huế, Thừa Thiên Huế")
    assert res_street.is_valid, f"Expected valid for Hue street address, got: {res_street.error}"
    assert "Huế" in res_street.province

    # Invalid / fake / mismatched / incomplete addresses
    invalid_cases = [
        "số 65 Bò, tỉnh Nhật Bản, Việt Nam",
        "123 Lê Lợi, Quận 1, Hà Nội",
        "123 Lê Lợi, Xã Vĩnh Phương, TP.HCM",
        "123 Lê Lợi, Phường Dịch Vọng, Hoàn Kiếm, Hà Nội",
        "Phú Yên",
        "Việt Nam",
        "Phường 1, Tuy Hòa, Phú Yên",
        "123 Lê Lợi, Khánh Hòa",
    ]
    for addr in invalid_cases:
        res = validate_address(addr)
        assert not res.is_valid, f"Expected INVALID for {addr!r}, got valid: {res}"
        assert res.error

    # Valid complete international address
    intl = validate_address("123 Main St, San Jose, CA 95112, USA")
    assert intl.is_valid and intl.is_international


def test_validate_order_info_tool_and_chat_service_binding(
    make_settings, fake_embeddings, fake_llm
) -> None:
    tool = build_validation_tool()

    ok_out = tool.invoke(
        {
            "phone_number": "+84 399 650 178",
            "address": "123 Nguyễn Huệ, Q1, TP.HCM",
        }
    )
    assert ok_out.startswith("HỢP LỆ:")
    assert "0399650178" in ok_out
    assert "Viettel" in ok_out

    err_out = tool.invoke(
        {
            "phone_number": "0123456789",
            "address": "123 Lê Lợi, Quận 1, Hà Nội",
        }
    )
    assert err_out.startswith("LỖI:")
    assert "012" in err_out
    assert "Hà Nội" in err_out

    # ChatService binds validate_order_info even when Google Sheet integration is disabled
    app = create_app(
        settings=make_settings(
            enable_google_sheet=False,
            llm_use_tool_calling=True,
            llm_single_pass_info_rag=False,
        ),
        embeddings=fake_embeddings,
        llm=fake_llm,
    )
    with TestClient(app) as c:
        resp = c.post(
            "/v1/chat",
            json={
                "user_id": "u_val",
                "conversation_id": "c_val",
                "question": "Hạt điều giá bao nhiêu?",
            },
        )
        assert resp.status_code == 200
        assert "validate_order_info" in fake_llm.bound_tool_names
