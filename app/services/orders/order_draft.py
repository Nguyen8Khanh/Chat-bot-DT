"""SQLite-backed per-conversation order draft persistence."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from app.db import Database, utc_now_iso
from app.services.rag_service import strip_vietnamese_accents

_PRODUCT_LOCKED_FIELDS = frozenset({"product_id", "product_name", "quantity", "unit_price"})
_COMPUTED_TOTAL_FIELDS = frozenset({"gift_quantity", "total_quantity", "subtotal", "discount", "shipping_fee", "total_amount"})


class OrderDraftService:
    """Stores and updates in-progress order slots across conversation turns."""

    def __init__(self, db: Database, *, default_ttl_hours: float = 6.0) -> None:
        self.db = db
        self.default_ttl_hours = max(0.5, float(default_ttl_hours))

    def get_draft(
        self,
        team_id: str,
        user_id: str,
        conversation_id: str,
    ) -> dict[str, Any] | None:
        """Return active, non-expired open draft payload or None."""
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                row = conn.execute(
                    """
                    SELECT * FROM order_drafts
                    WHERE team_id = ? AND user_id = ? AND conversation_id = ?
                      AND status = 'open' AND expires_at > ?
                    """,
                    (team_id, user_id, conversation_id, now),
                ).fetchone()
                if row is None:
                    return None
                try:
                    payload = json.loads(row["payload_json"])
                except json.JSONDecodeError:
                    payload = {}
                return {
                    "team_id": row["team_id"],
                    "user_id": row["user_id"],
                    "conversation_id": row["conversation_id"],
                    "payload": payload if isinstance(payload, dict) else {},
                    "status": row["status"],
                    "updated_at": row["updated_at"],
                    "expires_at": row["expires_at"],
                }
            finally:
                self.db._close_conn(conn)

    def upsert_draft(
        self,
        team_id: str,
        user_id: str,
        conversation_id: str,
        patch: dict[str, Any],
        *,
        ttl_hours: float | None = None,
        clear_fields: set[str] | frozenset[str] | None = None,
    ) -> dict[str, Any]:
        """Merge non-empty fields into an open order draft."""
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        exp = (now_dt + timedelta(hours=ttl_hours or self.default_ttl_hours)).isoformat()

        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                existing = conn.execute(
                    """
                    SELECT payload_json, status, expires_at FROM order_drafts
                    WHERE team_id = ? AND user_id = ? AND conversation_id = ?
                    """,
                    (team_id, user_id, conversation_id),
                ).fetchone()

                merged: dict[str, Any] = {}
                if existing is not None and existing["status"] == "open" and existing["expires_at"] > now:
                    try:
                        prev = json.loads(existing["payload_json"])
                        if isinstance(prev, dict):
                            merged.update(prev)
                    except json.JSONDecodeError:
                        pass

                if clear_fields:
                    for key in clear_fields:
                        merged.pop(key, None)

                for k, v in patch.items():
                    if v is not None and str(v).strip() != "":
                        merged[k] = v

                payload_json = json.dumps(merged, ensure_ascii=False)
                conn.execute(
                    """
                    INSERT INTO order_drafts (
                        team_id, user_id, conversation_id, payload_json, status, updated_at, expires_at
                    ) VALUES (?, ?, ?, ?, 'open', ?, ?)
                    ON CONFLICT(team_id, user_id, conversation_id) DO UPDATE SET
                        payload_json = excluded.payload_json,
                        status = 'open',
                        updated_at = excluded.updated_at,
                        expires_at = excluded.expires_at
                    """,
                    (team_id, user_id, conversation_id, payload_json, now, exp),
                )
                conn.commit()
                return {
                    "team_id": team_id,
                    "user_id": user_id,
                    "conversation_id": conversation_id,
                    "payload": merged,
                    "status": "open",
                    "updated_at": now,
                    "expires_at": exp,
                }
            except Exception:
                conn.rollback()
                raise
            finally:
                self.db._close_conn(conn)

    def close_draft(
        self,
        team_id: str,
        user_id: str,
        conversation_id: str,
        *,
        status: str = "cancelled",
        draft_order_id: str | None = None,
    ) -> bool:
        """Close an open draft (optionally scoped strictly to draft_order_id)."""
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                if draft_order_id:
                    row = conn.execute(
                        """
                        SELECT payload_json FROM order_drafts
                        WHERE team_id = ? AND user_id = ? AND conversation_id = ? AND status = 'open'
                        """,
                        (team_id, user_id, conversation_id),
                    ).fetchone()
                    if row is None:
                        return False
                    try:
                        p = json.loads(row["payload_json"])
                    except json.JSONDecodeError:
                        p = {}
                    existing_did = str((p or {}).get("draft_order_id", "") or "").strip()
                    if existing_did and existing_did != draft_order_id.strip():
                        return False
                cur = conn.execute(
                    """
                    UPDATE order_drafts
                    SET status = ?, updated_at = ?
                    WHERE team_id = ? AND user_id = ? AND conversation_id = ? AND status = 'open'
                    """,
                    (status, now, team_id, user_id, conversation_id),
                )
                conn.commit()
                return cur.rowcount > 0
            finally:
                self.db._close_conn(conn)

    def cleanup_expired_drafts(self) -> int:
        """Delete expired order drafts."""
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                cur = conn.execute(
                    "DELETE FROM order_drafts WHERE expires_at <= ?",
                    (now,),
                )
                conn.commit()
                return cur.rowcount
            finally:
                self.db._close_conn(conn)

    def merge_slots(
        self,
        team_id: str,
        user_id: str,
        conversation_id: str,
        patch: dict[str, Any],
        *,
        explicit_product_change: bool = False,
        allow_recalculated_totals: bool = False,
        ttl_hours: float | None = None,
    ) -> dict[str, Any]:
        """Safely merge slots into open draft; locks product/qty/price & protects computed totals."""
        existing = self.get_draft(team_id, user_id, conversation_id)
        prev_payload = dict((existing or {}).get("payload") or {})

        safe_patch: dict[str, Any] = {}
        if "draft_order_id" not in prev_payload and "draft_order_id" not in patch:
            safe_patch["draft_order_id"] = f"DRF-{uuid.uuid4().hex[:8].upper()}"
        if "conversation_id" not in prev_payload:
            safe_patch["conversation_id"] = conversation_id
        if "customer_id" not in prev_payload:
            safe_patch["customer_id"] = user_id
        if "order_status" not in prev_payload and "order_status" not in patch:
            safe_patch["order_status"] = "draft"
        if "confirmation_status" not in prev_payload and "confirmation_status" not in patch:
            safe_patch["confirmation_status"] = "pending_confirmation"
        if "phone" in patch and "phone_number" not in patch:
            safe_patch["phone_number"] = patch["phone"]
        if "phone_number" in patch and "phone" not in patch:
            safe_patch["phone"] = patch["phone_number"]

        product_field_changed = False
        for key, val in patch.items():
            if val is None:
                continue
            if isinstance(val, str) and not val.strip():
                continue
            if key in _PRODUCT_LOCKED_FIELDS and prev_payload.get(key) not in (None, "", 0) and not explicit_product_change:
                continue
            if key in _COMPUTED_TOTAL_FIELDS and prev_payload.get(key) is not None and not (explicit_product_change or allow_recalculated_totals):
                continue
            if explicit_product_change and key in _PRODUCT_LOCKED_FIELDS and prev_payload.get(key) != val:
                product_field_changed = True
            safe_patch[key] = val

        if "address_components" in patch and isinstance(patch["address_components"], dict):
            merged_comp = self.merge_address_components(
                prev_payload.get("address_components") if isinstance(prev_payload.get("address_components"), dict) else {},
                patch["address_components"],
            )
            safe_patch["address_components"] = merged_comp
            if not safe_patch.get("address"):
                prev_addr = str(prev_payload.get("address", "") or "").strip()
                road_hint = str(patch["address_components"].get("road_hint", "") or "").strip()
                if prev_addr and road_hint:
                    road_label = f"Đường {road_hint}" if not road_hint.lower().startswith(("đường", "duong")) else road_hint
                    if road_hint.lower() not in prev_addr.lower():
                        safe_patch["address"] = f"{road_label}, {prev_addr}"
                else:
                    built = self.format_address_from_components(merged_comp)
                    if built:
                        safe_patch["address"] = built

        fields_to_clear: set[str] | None = None
        if product_field_changed:
            fields_to_clear = {
                k for k in (_COMPUTED_TOTAL_FIELDS | {"promotion_id"}) if k not in safe_patch
            }
            sku_or_name_changed = (
                ("product_name" in safe_patch and prev_payload.get("product_name") != safe_patch["product_name"])
                or ("product_id" in safe_patch and prev_payload.get("product_id") != safe_patch["product_id"])
            )
            if sku_or_name_changed and "unit_price" not in safe_patch:
                fields_to_clear.add("unit_price")

        return self.upsert_draft(
            team_id,
            user_id,
            conversation_id,
            safe_patch,
            ttl_hours=ttl_hours,
            clear_fields=fields_to_clear,
        )

    def recalculate_totals(
        self,
        team_id: str,
        user_id: str,
        conversation_id: str,
        *,
        promotions: list[Any] | None = None,
        shipping_fee_vnd: int = 0,
        as_of_date: str | None = None,
    ) -> dict[str, Any] | None:
        """Authoritatively recompute gift_quantity, total_quantity, subtotal, discount, total_amount."""
        from app.services.consultation.promotion_engine import OrderLineItem, PriceCalculator

        draft = self.get_draft(team_id, user_id, conversation_id)
        if draft is None:
            return None
        p = draft["payload"]
        qty = int(p.get("quantity", 0) or 0)
        unit_price = int(p.get("unit_price", 0) or 0)
        if qty <= 0 or unit_price <= 0:
            raise ValueError("Sản phẩm, số lượng và đơn giá xác minh phải hợp lệ trước khi tính tổng tiền.")

        bd = PriceCalculator.calculate(
            items=[
                OrderLineItem(
                    product_id=str(p.get("product_id", "") or p.get("product_name", "")),
                    product_name=str(p.get("product_name", "")),
                    unit_price_vnd=unit_price,
                    quantity=qty,
                )
            ],
            promotions=promotions,
            shipping_fee_vnd=shipping_fee_vnd,
            as_of_date=as_of_date,
        )
        return self.merge_slots(
            team_id,
            user_id,
            conversation_id,
            {
                "gift_quantity": bd.gift_quantity,
                "total_quantity": bd.total_delivered_quantity,
                "subtotal": bd.subtotal_vnd,
                "discount": bd.discount_vnd,
                "shipping_fee": bd.shipping_fee_vnd,
                "total_amount": bd.total_payable_vnd,
                "promotion_id": ",".join(bd.applied_promotion_ids) if bd.applied_promotion_ids else "",
            },
            allow_recalculated_totals=True,
        )

    @staticmethod
    def merge_address_components(
        existing: dict[str, Any] | None,
        updates: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Merge address sub-components without wiping previously confirmed ward/district/province."""
        merged: dict[str, Any] = dict(existing or {})
        for key, val in (updates or {}).items():
            if isinstance(val, bool):
                if val:
                    merged[key] = True
                continue
            if val is not None and str(val).strip() != "":
                merged[key] = str(val).strip()
        return merged

    @staticmethod
    def format_address_from_components(components: dict[str, Any]) -> str:
        """Render canonical delivery address from preserved components without inventing house numbers."""
        parts: list[str] = []
        ordered_keys = (
            ("house_number", "road_hint", "hamlet", "ward", "district", "province")
            if components.get("hamlet")
            else ("house_number", "road_hint", "detail", "ward", "district", "province")
        )
        for k in ordered_keys:
            v = str(components.get(k, "") or "").strip()
            if v:
                parts.append(v)
        note = str(components.get("delivery_note", "") or "").strip()
        base = ", ".join(parts)
        if components.get("no_house_number") and "không có số nhà" not in base.lower():
            base = f"{base} (không có số nhà)" if base else "không có số nhà"
        if note and note.lower() not in base.lower():
            base = f"{base} - {note}" if base else note
        return base

    @classmethod
    def resolve_short_reply(
        cls,
        text: str,
        *,
        draft_payload: dict[str, Any] | None = None,
        pending_field: str = "",
    ) -> dict[str, Any]:
        """Resolve short/contextual replies ('00', 'DT8 nha', 'đúng rồi', etc.) against pending slot."""
        raw = (text or "").strip()
        ascii_lower = strip_vietnamese_accents(raw).lower().strip(" .,!?")
        payload = dict(draft_payload or {})
        resolved: dict[str, Any] = {"matched": False, "patch": {}, "action": None}

        if not ascii_lower:
            return resolved

        if ascii_lower in {"khong co so nha", "ko co so nha", "k co so nha", "nha khong co so nha", "nha khong so"}:
            comp = dict(payload.get("address_components") or {})
            comp["no_house_number"] = True
            resolved["matched"] = True
            resolved["action"] = "confirm_no_house_number"
            resolved["patch"] = {
                "address_components": comp,
                "pending_field": "",
            }
            return resolved

        if ascii_lower in {"00", "0", "khong co", "ko co", "k co", "o so nha do"}:
            # Ambiguous short reply: do NOT blindly mark no_house_number=True; ask/clarify based on context
            if pending_field in {"house_number", "address", "address_detail"}:
                resolved["matched"] = True
                resolved["action"] = "clarify_house_number"
                resolved["patch"] = {
                    "short_reply_note": raw,
                    "pending_field": "house_number",
                }
                return resolved
            return resolved

        if ascii_lower in {"dung roi", "ok", "chuan", "vang", "da dung", "chinh xac"}:
            resolved["matched"] = True
            resolved["action"] = "confirm_current_context"
            return resolved

        if ascii_lower in {"cai do", "nhu tren", "dung thong tin vua roi", "thoi lay nhu cu", "nhu cu"}:
            resolved["matched"] = True
            resolved["action"] = "reuse_previous_info"
            return resolved

        # Road/location hint like "DT8 nha", "DT8 nha khong co so nha", "QL1A"
        if re.search(r"\b(?:dt|ql|tl)\s*\d+\b", ascii_lower) and len(ascii_lower) <= 45:
            comp = dict(payload.get("address_components") or {})
            hint_m = re.search(r"\b((?:dt|ql|tl)\s*\d+)\b", ascii_lower)
            if hint_m:
                comp["road_hint"] = hint_m.group(1).upper().replace(" ", "")
            if "khong co so nha" in ascii_lower or "ko co so nha" in ascii_lower:
                comp["no_house_number"] = True
            resolved["matched"] = True
            resolved["action"] = "update_address_hint"
            resolved["patch"] = {"address_components": comp}
            return resolved

        return resolved

    @staticmethod
    def build_structured_summary(draft_payload: dict[str, Any]) -> str:
        """Build deterministic order summary strictly from structured draft fields (never LLM memory)."""
        prod = str(draft_payload.get("product_name", "") or "Chưa rõ sản phẩm").strip()
        qty = int(draft_payload.get("quantity", 0) or 0)
        gift_qty = int(draft_payload.get("gift_quantity", 0) or 0)
        total_delivered = qty + gift_qty
        unit_price = int(draft_payload.get("unit_price", 0) or 0)
        subtotal = int(draft_payload.get("subtotal", qty * unit_price) or 0)
        discount = int(draft_payload.get("discount", 0) or 0)
        shipping_fee = int(draft_payload.get("shipping_fee", 0) or 0)
        total_amount = int(draft_payload.get("total_amount", max(0, subtotal - discount + shipping_fee)) or 0)
        name = str(draft_payload.get("customer_name", "") or "Chưa có").strip()
        phone = str(draft_payload.get("phone", "") or "Chưa có").strip()
        address = str(draft_payload.get("address", "") or "Chưa có").strip()
        payment = str(draft_payload.get("payment_method", "") or "Chưa chọn").strip()

        lines = [
            "Dạ em xin tóm tắt thông tin đơn hàng của anh/chị:",
            f"1. Sản phẩm: {prod}",
            f"2. Số lượng mua: {qty}" + (f" (Tặng: {gift_qty}, Tổng nhận: {total_delivered})" if gift_qty > 0 else ""),
            f"3. Đơn giá: {unit_price:,}đ" if unit_price > 0 else "3. Đơn giá: Theo báo giá xác minh",
            f"4. Tạm tính: {subtotal:,}đ"
            + (f" | Giảm giá: {discount:,}đ" if discount > 0 else "")
            + (f" | Phí ship: {shipping_fee:,}đ" if shipping_fee > 0 else ""),
            f"5. Tổng thanh toán: {total_amount:,}đ",
            f"6. Người nhận: {name} - SĐT: {phone}",
            f"7. Địa chỉ giao hàng: {address}",
            f"8. Thanh toán: {payment}",
        ]
        return "\n".join(lines)
