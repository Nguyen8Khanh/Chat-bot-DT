"""Structured product catalog, pricing, promotion, conflict detection, and FAQ classification."""

from __future__ import annotations

from datetime import date, datetime, timezone
import logging
import re
import uuid
from typing import TYPE_CHECKING, Any

from app.db import Database, utc_now_iso
from app.services.rag_service import strip_vietnamese_accents

if TYPE_CHECKING:
    from app.services.cache.semantic_cache import SemanticAnswerCache
    from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)

BRAND_DISPLAY_NAME = "DT Food"
BRAND_SAMPLE_GREETING = "DT Food xin chào! Quý khách cần tư vấn về sản phẩm nào ạ?"


def _parse_vnd(raw: str) -> int | None:
    digits = re.sub(r"[^\d]", "", raw or "")
    if not digits:
        return None
    try:
        val = int(digits)
        return val if val > 0 else None
    except ValueError:
        return None


def _detect_package_form(name: str, spec: str) -> str:
    combined = strip_vietnamese_accents(f"{name} {spec}").lower()
    if "tho 800" in combined or re.search(r"\btho\b", combined):
        return "thố"
    if re.search(r"\bhu\b", combined):
        return "hũ"
    if re.search(r"\bchen\b", combined):
        return "chén"
    if re.search(r"\b(loc|log)\b", combined):
        return "lốc"
    if "hop qua" in combined or re.search(r"\bhop\b", combined):
        return "hộp"
    if re.search(r"\b(tui|goi)\b", combined):
        return "túi/gói"
    return ""


def _detect_product_line(name: str) -> str:
    lower = name.lower()
    if "khanest" in lower:
        return "KhaNest"
    if "dtnest" in lower:
        return "DTNest"
    if "chè yến" in lower or "che yen" in strip_vietnamese_accents(lower):
        return "Chè Yến"
    if "okinawa" in lower or "rong nho" in lower or "thạch" in lower:
        return "Okinawa / Thạch"
    if "baby joy" in lower:
        return "Baby Joy"
    return "Khác"


def _detect_product_kind(name: str, description: str = "") -> str:
    combined = strip_vietnamese_accents(f"{name} {description}").lower()
    if any(k in combined for k in ("yen tho", "yen to tho", "yen to kho", "nguyen lieu tho", "rong nho tach nuoc")):
        return "raw_material"
    return "finished_product"


def _classify_faq_group(category: str, title: str, content: str) -> str:
    cat_ascii = strip_vietnamese_accents(f"{category} {title}").lower()
    if any(k in cat_ascii for k in ("khuyen mai", "uu dai", "giam gia")):
        return "promotions"
    if any(k in cat_ascii for k in ("gia", "bao gia", "chiet khau", "menu")):
        return "pricing"
    if any(k in cat_ascii for k in ("giao hang", "ship", "doi tra", "thanh toan", "kiem hang", "bao quan")):
        return "policies"
    if any(k in cat_ascii for k in ("cong ty", "chi nhanh", "dia chi", "uy tin", "nha phan phoi")):
        return "company_info"
    if any(k in cat_ascii for k in ("san pham", "sua yen", "yen to", "yen danh cho", "combo", "set", "qua")):
        return "products"
    return "faq"


def normalize_retail_spec_unit(
    sku: str | None,
    name: str | None,
    price_type: str | None,
    raw_spec_unit: str | None,
) -> str:
    """Normalize ambiguous retail_vat spec units (e.g. 'hũ' -> 'lốc 6 hũ') without altering case_vat."""
    raw = str(raw_spec_unit or "").strip()
    if "retail" not in str(price_type or "").lower():
        return raw
    sku_u = str(sku or "").strip().upper()
    name_l = str(name or "").strip().lower()
    m_jars = re.search(r"(\d+)\s*h[ũu]\b", name_l)
    jar_suffix = f" {m_jars.group(1)} hũ" if m_jars else ""

    if "lốc" in name_l or re.search(r"L\d+$", sku_u):
        return f"lốc{jar_suffix}".strip()
    if "hộp quà" in name_l or sku_u.endswith("HQ"):
        return f"hộp quà{jar_suffix}".strip()
    if "khay" in name_l or re.search(r"C\d*$", sku_u):
        return f"khay{jar_suffix}".strip()
    return raw


class KnowledgeCatalogService:
    """Manages structured product catalog, pricing, valid promotions, conflicts, and cache sync."""

    def __init__(
        self,
        db: Database,
        *,
        rag_service: RAGService | None = None,
        semantic_cache: SemanticAnswerCache | None = None,
    ) -> None:
        self.db = db
        self.rag_service = rag_service
        self.semantic_cache = semantic_cache

    def _invalidate_caches(self, team_id: str) -> None:
        self.db.bump_knowledge_version(team_id)
        if self.rag_service is not None:
            try:
                self.rag_service._invalidate_team_rag_cache(team_id)
            except Exception:
                pass
        if self.semantic_cache is not None and getattr(self.semantic_cache, "enabled", False):
            try:
                self.semantic_cache.invalidate_team(team_id)
            except Exception:
                logger.debug("Failed invalidating semantic cache for team=%s", team_id, exc_info=True)

    def upsert_product(
        self,
        *,
        team_id: str,
        name: str,
        sku: str | None = None,
        barcode: str = "",
        category: str = "",
        product_kind: str = "finished_product",
        product_line: str = "",
        spec_unit: str = "",
        description: str = "",
        source_ref: str = "manual",
        verification_status: str = "verified",
        attributes: dict[str, str] | None = None,
        aliases: list[str] | None = None,
        bump_version: bool = True,
    ) -> str:
        """Idempotently insert or update a team-scoped product and its attributes/aliases."""
        now = utc_now_iso()
        clean_sku = sku.strip() if sku and sku.strip() else None
        clean_name = name.strip()

        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                existing = None
                if clean_sku is not None:
                    existing = conn.execute(
                        "SELECT id FROM product_catalog WHERE team_id = ? AND sku = ?",
                        (team_id, clean_sku),
                    ).fetchone()
                if existing is None:
                    existing = conn.execute(
                        "SELECT id FROM product_catalog WHERE team_id = ? AND name = ? AND spec_unit = ?",
                        (team_id, clean_name, spec_unit.strip()),
                    ).fetchone()

                if existing is not None:
                    product_id = str(existing["id"])
                    conn.execute(
                        """
                        UPDATE product_catalog
                        SET sku = COALESCE(?, sku),
                            barcode = CASE WHEN ? != '' THEN ? ELSE barcode END,
                            name = ?,
                            category = CASE WHEN ? != '' THEN ? ELSE category END,
                            product_kind = ?,
                            product_line = CASE WHEN ? != '' THEN ? ELSE product_line END,
                            spec_unit = CASE WHEN ? != '' THEN ? ELSE spec_unit END,
                            description = CASE WHEN ? != '' THEN ? ELSE description END,
                            source_ref = ?,
                            verification_status = ?,
                            updated_at = ?
                        WHERE id = ? AND team_id = ?
                        """,
                        (
                            clean_sku,
                            barcode.strip(),
                            barcode.strip(),
                            clean_name,
                            category.strip(),
                            category.strip(),
                            product_kind,
                            product_line.strip(),
                            product_line.strip(),
                            spec_unit.strip(),
                            spec_unit.strip(),
                            description.strip(),
                            description.strip(),
                            source_ref,
                            verification_status,
                            now,
                            product_id,
                            team_id,
                        ),
                    )
                else:
                    product_id = str(uuid.uuid4())
                    conn.execute(
                        """
                        INSERT INTO product_catalog (
                            id, team_id, sku, barcode, name, category, product_kind,
                            product_line, spec_unit, description, source_ref,
                            verification_status, is_active, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                        """,
                        (
                            product_id,
                            team_id,
                            clean_sku,
                            barcode.strip(),
                            clean_name,
                            category.strip(),
                            product_kind,
                            product_line.strip(),
                            spec_unit.strip(),
                            description.strip(),
                            source_ref,
                            verification_status,
                            now,
                            now,
                        ),
                    )

                if attributes:
                    for ak, av in attributes.items():
                        if ak and av and str(av).strip():
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO product_attributes (
                                    team_id, product_id, attr_key, attr_value, source_ref, created_at
                                ) VALUES (?, ?, ?, ?, ?, ?)
                                """,
                                (team_id, product_id, ak.strip(), str(av).strip(), source_ref, now),
                            )

                alias_pool = list(aliases or [])
                alias_pool.append(clean_name)
                if clean_sku:
                    alias_pool.append(clean_sku)
                for al in alias_pool:
                    clean_al = (al or "").strip()
                    if not clean_al:
                        continue
                    ascii_al = strip_vietnamese_accents(clean_al).lower()
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO product_aliases (
                            team_id, product_id, alias_text, alias_ascii, source_ref
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (team_id, product_id, clean_al, ascii_al, source_ref),
                    )

                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                self.db._close_conn(conn)

        if bump_version:
            self._invalidate_caches(team_id)
        return product_id

    def delete_product(self, team_id: str, product_id: str) -> bool:
        with self.db._lock:
            conn = self.db._connect()
            try:
                cur = conn.execute(
                    "DELETE FROM product_catalog WHERE id = ? AND team_id = ?",
                    (product_id, team_id),
                )
                conn.commit()
                deleted = cur.rowcount > 0
            finally:
                self.db._close_conn(conn)
        if deleted:
            self._invalidate_caches(team_id)
        return deleted

    def upsert_price_rule(
        self,
        *,
        team_id: str,
        product_id: str,
        price_type: str,
        spec_unit: str,
        amount_vnd: int,
        vat_included: bool = True,
        valid_from: str | None = None,
        valid_to: str | None = None,
        source_ref: str = "manual",
        verification_status: str = "verified",
    ) -> None:
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO price_rules (
                        team_id, product_id, price_type, spec_unit, amount_vnd,
                        currency, vat_included, valid_from, valid_to, source_ref,
                        verification_status, is_active, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'VND', ?, ?, ?, ?, ?, 1, ?, ?)
                    ON CONFLICT(team_id, product_id, price_type, spec_unit) DO UPDATE SET
                        amount_vnd = excluded.amount_vnd,
                        vat_included = excluded.vat_included,
                        valid_from = excluded.valid_from,
                        valid_to = excluded.valid_to,
                        source_ref = excluded.source_ref,
                        verification_status = excluded.verification_status,
                        updated_at = excluded.updated_at
                    """,
                    (
                        team_id,
                        product_id,
                        price_type,
                        spec_unit.strip(),
                        int(amount_vnd),
                        1 if vat_included else 0,
                        valid_from,
                        valid_to,
                        source_ref,
                        verification_status,
                        now,
                        now,
                    ),
                )
                conn.commit()
            finally:
                self.db._close_conn(conn)

    def upsert_promotion(
        self,
        *,
        team_id: str,
        title: str,
        description: str = "",
        product_id: str | None = None,
        conditions: str = "",
        valid_from: str | None = None,
        valid_to: str | None = None,
        source_ref: str = "manual",
        verification_status: str = "verified",
    ) -> None:
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO promotions (
                        team_id, title, description, product_id, conditions,
                        valid_from, valid_to, source_ref, verification_status,
                        is_active, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    ON CONFLICT(team_id, title, source_ref) DO UPDATE SET
                        description = excluded.description,
                        product_id = COALESCE(excluded.product_id, promotions.product_id),
                        conditions = excluded.conditions,
                        valid_from = excluded.valid_from,
                        valid_to = excluded.valid_to,
                        verification_status = excluded.verification_status,
                        updated_at = excluded.updated_at
                    """,
                    (
                        team_id,
                        title.strip(),
                        description.strip(),
                        product_id,
                        conditions.strip(),
                        valid_from,
                        valid_to,
                        source_ref,
                        verification_status,
                        now,
                        now,
                    ),
                )
                conn.commit()
            finally:
                self.db._close_conn(conn)

    def record_conflict(
        self,
        *,
        team_id: str,
        entity_type: str,
        entity_ref: str,
        conflict_reason: str,
        source_a: str,
        value_a: str,
        source_b: str,
        value_b: str,
    ) -> None:
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO knowledge_conflicts (
                        team_id, entity_type, entity_ref, conflict_reason,
                        source_a, value_a, source_b, value_b, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending_verification', ?, ?)
                    ON CONFLICT(team_id, entity_type, entity_ref, conflict_reason) DO UPDATE SET
                        value_a = excluded.value_a,
                        value_b = excluded.value_b,
                        updated_at = excluded.updated_at
                    """,
                    (
                        team_id,
                        entity_type,
                        entity_ref,
                        conflict_reason,
                        source_a,
                        value_a,
                        source_b,
                        value_b,
                        now,
                        now,
                    ),
                )
                conn.commit()
            finally:
                self.db._close_conn(conn)

    def search_products(
        self,
        team_id: str,
        *,
        query: str = "",
        product_kind: str | None = None,
        package_form: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        clauses = ["p.team_id = ?", "p.is_active = 1"]
        params: list[Any] = [team_id]
        if product_kind:
            clauses.append("p.product_kind = ?")
            params.append(product_kind)

        where_sql = " AND ".join(clauses)
        with self.db._lock:
            conn = self.db._connect()
            try:
                rows = conn.execute(
                    f"SELECT p.* FROM product_catalog p WHERE {where_sql} ORDER BY p.name ASC",
                    params,
                ).fetchall()
                results: list[dict[str, Any]] = []
                q_ascii = strip_vietnamese_accents(query).lower().strip()
                q_tokens = [t for t in re.findall(r"[^\W_]+", q_ascii) if len(t) >= 2]

                for r in rows:
                    prod = dict(r)
                    pid = prod["id"]
                    attr_rows = conn.execute(
                        "SELECT attr_key, attr_value FROM product_attributes WHERE team_id = ? AND product_id = ?",
                        (team_id, pid),
                    ).fetchall()
                    attrs = {str(ar["attr_key"]): str(ar["attr_value"]) for ar in attr_rows}
                    if package_form and attrs.get("package_form", "") != package_form:
                        continue

                    alias_rows = conn.execute(
                        "SELECT alias_ascii FROM product_aliases WHERE team_id = ? AND product_id = ?",
                        (team_id, pid),
                    ).fetchall()
                    aliases = [str(al["alias_ascii"]) for al in alias_rows]

                    if q_tokens:
                        haystack = strip_vietnamese_accents(
                            " ".join([prod["name"], prod["sku"] or "", prod["description"], *aliases, *attrs.values()])
                        ).lower()
                        if not all(tok in haystack for tok in q_tokens):
                            continue

                    prod["attributes"] = attrs
                    results.append(prod)
                    if len(results) >= limit:
                        break
                return results
            finally:
                self.db._close_conn(conn)

    def get_product_detail(self, team_id: str, product_id: str, *, as_of_date: str | None = None) -> dict[str, Any] | None:
        with self.db._lock:
            conn = self.db._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM product_catalog WHERE team_id = ? AND id = ?",
                    (team_id, product_id),
                ).fetchone()
                if row is None:
                    return None
                prod = dict(row)
                prod["attributes"] = {
                    str(r["attr_key"]): str(r["attr_value"])
                    for r in conn.execute(
                        "SELECT attr_key, attr_value FROM product_attributes WHERE team_id = ? AND product_id = ?",
                        (team_id, product_id),
                    ).fetchall()
                }
                prod["aliases"] = [
                    str(r["alias_text"])
                    for r in conn.execute(
                        "SELECT alias_text FROM product_aliases WHERE team_id = ? AND product_id = ?",
                        (team_id, product_id),
                    ).fetchall()
                ]
                ref_day = (as_of_date or date.today().isoformat())[:10]
                raw_prices = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT * FROM price_rules
                        WHERE team_id = ? AND product_id = ? AND is_active = 1
                          AND verification_status = 'verified'
                          AND (valid_from IS NULL OR valid_from = '' OR valid_from <= ?)
                          AND (valid_to IS NULL OR valid_to = '' OR valid_to >= ?)
                        """,
                        (team_id, product_id, ref_day, ref_day),
                    ).fetchall()
                ]
                for pr_row in raw_prices:
                    pr_row["spec_unit"] = normalize_retail_spec_unit(
                        prod.get("sku"),
                        prod.get("name"),
                        pr_row.get("price_type"),
                        pr_row.get("spec_unit"),
                    )
                prod["prices"] = raw_prices
            finally:
                self.db._close_conn(conn)

        prod["active_promotions"] = self.get_active_promotions(
            team_id, product_id=product_id, as_of_date=as_of_date
        )
        return prod

    def get_active_promotions(
        self,
        team_id: str,
        *,
        product_id: str | None = None,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return strictly valid promotions for ``as_of_date`` (YYYY-MM-DD); exclude expired ones."""
        check_day = as_of_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        clauses = ["team_id = ?", "is_active = 1", "verification_status = 'verified'"]
        params: list[Any] = [team_id]
        if product_id is not None:
            clauses.append("(product_id = ? OR product_id IS NULL)")
            params.append(product_id)

        with self.db._lock:
            conn = self.db._connect()
            try:
                rows = conn.execute(
                    f"SELECT * FROM promotions WHERE {' AND '.join(clauses)} ORDER BY id ASC",
                    params,
                ).fetchall()
            finally:
                self.db._close_conn(conn)

        valid: list[dict[str, Any]] = []
        for r in rows:
            vf = r["valid_from"]
            vt = r["valid_to"]
            if not vf and not vt:
                continue
            if vf and check_day < str(vf):
                continue
            if vt and check_day > str(vt):
                continue
            valid.append(dict(r))
        return valid

    def list_conflicts(self, team_id: str, *, status: str | None = None) -> list[dict[str, Any]]:
        clauses = ["team_id = ?"]
        params: list[Any] = [team_id]
        if status:
            clauses.append("status = ?")
            params.append(status)
        with self.db._lock:
            conn = self.db._connect()
            try:
                rows = conn.execute(
                    f"SELECT * FROM knowledge_conflicts WHERE {' AND '.join(clauses)} ORDER BY id ASC",
                    params,
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                self.db._close_conn(conn)

    def import_from_knowledge_items(self, team_id: str) -> dict[str, Any]:
        """Idempotently normalize existing knowledge_items into structured Stage 1 tables."""
        items = self.db.get_active_indexable_items(team_id)
        stats: dict[str, Any] = {
            "team_id": team_id,
            "products_processed": 0,
            "prices_processed": 0,
            "promotions_processed": 0,
            "conflicts_detected": 0,
            "faq_groups": {
                "company_info": 0,
                "products": 0,
                "pricing": 0,
                "promotions": 0,
                "policies": 0,
                "faq": 0,
            },
            "unverified_or_insufficient": [],
        }

        sku_to_id: dict[str, str] = {}
        doc_barcodes_by_sku: dict[str, tuple[str, str]] = {}

        for item in items:
            item_type = str(item.get("item_type", ""))
            source = str(item.get("source", ""))
            title = str(item.get("title", ""))
            content = str(item.get("content", ""))

            if item_type == "faq":
                grp = _classify_faq_group(str(item.get("category", "")), title, content)
                stats["faq_groups"][grp] += 1
                if grp in {"promotions", "pricing"} and not re.search(r"\d{1,2}/\d{1,2}/\d{4}", content):
                    stats["unverified_or_insufficient"].append(
                        f"FAQ '{title}' ({source}) thiếu ngày hiệu lực rõ ràng cho giá/khuyến mãi."
                    )
                continue

            if item_type != "document":
                continue

            # Detect legal-name discrepancy inside consolidated document
            if "Công ty Cổ phần DT FOOD" in content and "Công ty TNHH DT Food" in content:
                self.record_conflict(
                    team_id=team_id,
                    entity_type="company_info",
                    entity_ref="legal_entity_name",
                    conflict_reason="Tài liệu ghi nhận hai tên pháp nhân khác nhau",
                    source_a=f"{source}#MUC_I",
                    value_a="Công ty Cổ phần DT FOOD",
                    source_b=f"{source}#website_policy",
                    value_b="Công ty TNHH DT Food",
                )

            # Parse multi-line product document (new CTKM T12/2026 format)
            if "Tên sản phẩm:" in content and "Mã hàng (SKU):" in content:
                fields_ml: dict[str, str] = {}
                for raw_line in content.splitlines():
                    for seg in raw_line.split("|"):
                        if ":" in seg:
                            k, v = seg.split(":", 1)
                            fields_ml[k.strip()] = v.strip()

                prod_name = fields_ml.get("Tên sản phẩm", "")
                if prod_name:
                    sku = fields_ml.get("Mã hàng (SKU)") or None
                    if sku in {"—", "-", ""}:
                        sku = None
                    barcode = fields_ml.get("Barcode", "")
                    if barcode in {"—", "-"}:
                        barcode = ""
                    spec = fields_ml.get("Quy cách đóng gói", "") or fields_ml.get("Quy cách", "")
                    product_line = fields_ml.get("Dòng sản phẩm", "") or _detect_product_line(prod_name)
                    pkg_form = _detect_package_form(prod_name, spec)

                    attrs = {
                        k: v
                        for k, v in {
                            "spec": spec,
                            "package_form": pkg_form,
                            "product_line_detail": fields_ml.get("Dòng sản phẩm", ""),
                            "ingredients": fields_ml.get("Thành phần chính", ""),
                            "target_audience": fields_ml.get("Đối tượng phù hợp", ""),
                            "usage": fields_ml.get("Hướng dẫn sử dụng & Bảo quản", ""),
                        }.items()
                        if v
                    }
                    pid = self.upsert_product(
                        team_id=team_id,
                        name=prod_name,
                        sku=sku,
                        barcode=barcode,
                        category=_detect_product_line(prod_name),
                        product_kind=_detect_product_kind(prod_name, spec),
                        product_line=_detect_product_line(prod_name),
                        spec_unit=spec or pkg_form,
                        source_ref=source,
                        attributes=attrs,
                        aliases=[prod_name, pkg_form] if pkg_form else [prod_name],
                        bump_version=False,
                    )
                    if sku:
                        sku_to_id[sku] = pid
                    stats["products_processed"] += 1

                    retail_str = (
                        fields_ml.get("Giá bán lẻ (đã bao gồm VAT)")
                        or fields_ml.get("Giá bán lẻ (VNĐ)")
                        or ""
                    )
                    retail_vnd = _parse_vnd(retail_str)
                    if retail_vnd:
                        self.upsert_price_rule(
                            team_id=team_id,
                            product_id=pid,
                            price_type="retail_vat",
                            spec_unit=normalize_retail_spec_unit(
                                sku, prod_name, "retail_vat", pkg_form or "đơn vị"
                            ),
                            amount_vnd=retail_vnd,
                            vat_included=True,
                            valid_from="2026-12-01",
                            valid_to="2026-12-31",
                            source_ref=source,
                        )
                        stats["prices_processed"] += 1

                    case_str = (
                        fields_ml.get("Giá thùng (đã bao gồm VAT)")
                        or fields_ml.get("Giá thùng VAT (VNĐ)")
                        or ""
                    )
                    case_vnd = _parse_vnd(case_str)
                    if case_vnd and spec:
                        self.upsert_price_rule(
                            team_id=team_id,
                            product_id=pid,
                            price_type="case_vat",
                            spec_unit=spec,
                            amount_vnd=case_vnd,
                            vat_included=True,
                            valid_from="2026-12-01",
                            valid_to="2026-12-31",
                            source_ref=source,
                        )
                        stats["prices_processed"] += 1

                    promo_text = next(
                        (v for k, v in fields_ml.items() if k.lower().startswith("khuyến mãi")),
                        "",
                    )
                    if (
                        promo_text
                        and promo_text not in {"—", "-", "Không", "Không áp dụng"}
                        and "mã bổ sung" not in promo_text.lower()
                        and "chưa có trong bảng" not in promo_text.lower()
                    ):
                        self.upsert_promotion(
                            team_id=team_id,
                            title=f"CTKM T12/2026 - {sku or prod_name}",
                            description=promo_text,
                            product_id=pid,
                            conditions=promo_text,
                            valid_from="2026-12-01",
                            valid_to="2026-12-31",
                            source_ref=source,
                        )
                        stats["promotions_processed"] += 1
                    continue

            # Extract MỤC II product lines
            for line in content.splitlines():
                line_s = line.strip()
                if not line_s:
                    continue

                if line_s.startswith("Sản phẩm & Mã SKU:"):
                    m = re.match(r"Sản phẩm & Mã SKU:\s*([^|(]+?)(?:\s*\(([^)]+)\))?\s*\|(.*)$", line_s)
                    if not m:
                        continue
                    prod_name = m.group(1).strip()
                    code_part = (m.group(2) or "").strip()
                    rest = m.group(3).strip()

                    sku = None
                    barcode = ""
                    if "|" in code_part:
                        parts = [p.strip() for p in code_part.split("|")]
                        sku = parts[0] if parts[0] and parts[0] != "—" else None
                        barcode = parts[1].split()[0] if len(parts) > 1 else ""
                    elif code_part and "," not in code_part and ":" not in code_part:
                        sku = code_part

                    ing_m = re.search(r"Thành phần chính chi tiết:\s*([^|]+)", rest)
                    ingredients = ing_m.group(1).strip() if ing_m else ""
                    pkg_form = _detect_package_form(prod_name, rest)
                    kind = _detect_product_kind(prod_name, rest)
                    line_name = _detect_product_line(prod_name)

                    attrs: dict[str, str] = {}
                    if ingredients:
                        attrs["ingredients"] = ingredients
                    if pkg_form:
                        attrs["package_form"] = pkg_form
                    if barcode:
                        attrs["barcode"] = barcode
                        if sku:
                            doc_barcodes_by_sku[sku] = (barcode, f"{source}#MUC_II")

                    pid = self.upsert_product(
                        team_id=team_id,
                        name=prod_name,
                        sku=sku,
                        barcode=barcode,
                        category=line_name,
                        product_kind=kind,
                        product_line=line_name,
                        spec_unit=pkg_form,
                        description=rest[:500],
                        source_ref=f"{source}#MUC_II",
                        attributes=attrs,
                        aliases=[prod_name, pkg_form] if pkg_form else [prod_name],
                        bump_version=False,
                    )
                    if sku:
                        sku_to_id[sku] = pid
                    stats["products_processed"] += 1

                elif line_s.startswith("STT:") and "Mã hàng:" in line_s:
                    fields: dict[str, str] = {}
                    for seg in line_s.split("|"):
                        if ":" in seg:
                            k, v = seg.split(":", 1)
                            fields[k.strip()] = v.strip()

                    sku = fields.get("Mã hàng") or None
                    if sku == "—":
                        sku = None
                    barcode = fields.get("Mã Barcode", "")
                    if barcode == "—":
                        barcode = ""
                    prod_name = fields.get("Tên sản phẩm", "")
                    spec = fields.get("Quy cách", "")
                    if not prod_name:
                        continue

                    if sku and barcode and sku in doc_barcodes_by_sku:
                        prev_bc, prev_src = doc_barcodes_by_sku[sku]
                        if prev_bc and prev_bc != barcode:
                            self.record_conflict(
                                team_id=team_id,
                                entity_type="product",
                                entity_ref=sku,
                                conflict_reason="Mã Barcode khác nhau giữa Mục II và Mục III",
                                source_a=prev_src,
                                value_a=prev_bc,
                                source_b=f"{source}#MUC_III",
                                value_b=barcode,
                            )

                    pkg_form = _detect_package_form(prod_name, spec)
                    pid = self.upsert_product(
                        team_id=team_id,
                        name=prod_name,
                        sku=sku,
                        barcode=barcode,
                        category=_detect_product_line(prod_name),
                        product_kind=_detect_product_kind(prod_name, spec),
                        product_line=_detect_product_line(prod_name),
                        spec_unit=spec or pkg_form,
                        source_ref=f"{source}#MUC_III",
                        attributes={k: v for k, v in {"spec": spec, "package_form": pkg_form}.items() if v},
                        aliases=[prod_name, pkg_form] if pkg_form else [prod_name],
                        bump_version=False,
                    )
                    if sku:
                        sku_to_id[sku] = pid
                    stats["products_processed"] += 1

                    # Prices (T12/2026: 2026-12-01 .. 2026-12-31)
                    retail_vnd = _parse_vnd(fields.get("Giá bán lẻ (VNĐ)", ""))
                    if retail_vnd:
                        self.upsert_price_rule(
                            team_id=team_id,
                            product_id=pid,
                            price_type="retail_vat",
                            spec_unit=normalize_retail_spec_unit(
                                sku, prod_name, "retail_vat", pkg_form or "đơn vị"
                            ),
                            amount_vnd=retail_vnd,
                            vat_included=True,
                            valid_from="2026-12-01",
                            valid_to="2026-12-31",
                            source_ref=f"{source}#MUC_III",
                        )
                        stats["prices_processed"] += 1

                    case_vnd = _parse_vnd(fields.get("Giá thùng VAT (VNĐ)", ""))
                    if case_vnd and spec:
                        self.upsert_price_rule(
                            team_id=team_id,
                            product_id=pid,
                            price_type="case_vat",
                            spec_unit=spec,
                            amount_vnd=case_vnd,
                            vat_included=True,
                            valid_from="2026-12-01",
                            valid_to="2026-12-31",
                            source_ref=f"{source}#MUC_III",
                        )
                        stats["prices_processed"] += 1

                    promo_text = next(
                        (v for k, v in fields.items() if k.lower().startswith("khuyến mãi")),
                        "",
                    )
                    if promo_text and promo_text not in {"—", "-", "Không", "Không áp dụng"} and "mã bổ sung" not in promo_text.lower():
                        self.upsert_promotion(
                            team_id=team_id,
                            title=f"CTKM T12/2026 - {sku or prod_name}",
                            description=promo_text,
                            product_id=pid,
                            conditions=promo_text,
                            valid_from="2026-12-01",
                            valid_to="2026-12-31",
                            source_ref=f"{source}#MUC_III",
                        )
                        stats["promotions_processed"] += 1

            if "DT-YS70" in content and any(
                p in content
                for p in (
                    "chưa có trong bảng CTKM T12/2026",
                    "chưa nằm trong bảng CTKM T12/2026",
                    "chưa áp dụng CTKM T12/2026",
                )
            ):
                self.record_conflict(
                    team_id=team_id,
                    entity_type="promotion",
                    entity_ref="DT-YS70",
                    conflict_reason="Mã bổ sung chưa có trong bảng CTKM T12/2026 chính thức",
                    source_a=source,
                    value_a="DTNest Đường phèn Nhân sâm 70ml (DT-YS70)",
                    source_b=source,
                    value_b="Chưa nằm trong bảng CTKM T12/2026",
                )

        stats["conflicts_detected"] = len(self.list_conflicts(team_id, status="pending_verification"))
        return stats
