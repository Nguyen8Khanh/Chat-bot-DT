"""Stage 6.3 Advanced Response Guardrail & Final Cross-Check Validation."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import re
from typing import TYPE_CHECKING, Any

from app.services.consultation.knowledge_catalog import BRAND_DISPLAY_NAME
from app.services.consultation.policy_config import PolicyRules, load_policy_rules
from app.services.rag_service import strip_vietnamese_accents

if TYPE_CHECKING:
    from app.services.consultation.decision_engine import DecisionResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GuardrailResult:
    """Structured result from the Stage 6.3 final response validation pipeline."""

    is_safe: bool
    final_reply: str
    violation_codes: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    fallback_used: bool = False
    repaired: bool = False


class ResponseGuardrail:
    """Multi-layer guardrail validating prices, promotions, conflicts, facts, and language."""

    _CONFLICTING_BARCODES = ("8936150492261", "8938548844386")
    _CONFLICTING_LEGAL_ENTITIES = (
        "cong ty co phan dt food",
        "cong ty tnhh dt food",
    )
    _KNOWN_SKUS = ("DT-YT800", "DT-YS70", "DT-YC140", "DT-RN100", "DT-YTHO", "DT-STK70", "DT-YTV70", "DT-YDT70")

    _PROMO_CLAIM_PATTERNS = (
        r"\bkhuyen mai\b",
        r"\buu dai\b",
        r"\bgiam gia\b",
        r"\bchiet khau\b",
        r"\bmua\s+\d+\s+tang\s+\d+\b",
        r"\btang kem\b",
        r"\bqua tang\b",
        r"\bfreeship\b",
        r"\bmien phi ship\b",
    )
    _PROMO_NEGATION_MARKERS = (
        "chua co khuyen mai",
        "khong co khuyen mai",
        "chua co chuong trinh khuyen mai",
        "khong co chuong trinh khuyen mai",
        "het han",
        "da ket thuc",
        "chua ap dung",
        "chua den ngay",
        "cho xac minh",
        "chua xac nhan",
        "cho nhan vien xac minh",
        "chua co du lieu xac minh",
        "dang xay dung",
        "dang chuan hoa",
        "dang trong qua trinh chuan hoa",
        "chua co bang",
        "chua cong bo",
        "khong cong don",
        "chi ap dung cung ma",
        "khong ap dung khac ma",
        "khong duoc cong don",
        "khong the giam",
        "chua the giam",
        "khong tu y giam",
        "chua the tu y giam",
        "tu choi giam",
        "khong the ap dung",
        "chua the ap dung",
        "ngoai ctkm",
        "ngoai chuong trinh khuyen mai",
    )
    _NON_OFFER_PROMO_PHRASES = (
        "tin nhan khuyen mai",
        "thong tin khuyen mai",
        "kiem tra uu dai",
        "kiem tra khuyen mai",
        "kiem tra ctkm",
        "huy nhan tin",
        "khong muon nhan tin",
        "phe duyet ctkm",
        "phe duyet chuong trinh khuyen mai",
        "nguoi phe duyet",
    )
    _POLICY_FABRICATION_MARKERS = (
        "doi tra trong 30 ngay",
        "doi tra trong 60 ngay",
        "bao hanh 10 nam",
        "hoan tien 100% moi truong hop",
    )
    _HOLDING_FILLER_MARKERS = (
        "em xin phep tra cuu",
        "xin phep tra cuu chi tiet",
        "de em tra cuu",
        "em se tra cuu",
        "de em kiem tra lai",
        "xin phep kiem tra lai",
        "em kiem tra lai thong tin",
        "em se kiem tra lai",
        "cho em kiem tra lai",
        "kiem tra lai thong tin anh/chi vua cung cap",
        "truoc khi chot don nhe",
    )
    _VI_FUNCTION_WORDS = {
        "da", "em", "anh", "chi", "quy", "khach", "san", "pham", "gia",
        "bao", "nhieu", "khong", "co", "duoc", "la", "cua", "cho", "xin",
        "chao", "cam", "on", "hoi", "nhan", "vien", "xac", "minh", "thong",
        "tin", "ho", "tro", "giao", "hang", "hien", "tai", "chua", "ban",
    }
    _EN_COMMON_WORDS = {
        "the", "is", "are", "was", "were", "have", "has", "this", "that",
        "with", "for", "from", "your", "sorry", "only", "speak", "today",
        "weather", "price", "would", "please", "thank", "you", "about",
        "available", "product", "discount", "percent",
    }

    @classmethod
    def _parse_vnd_token(cls, num_str: str, unit_str: str) -> int | None:
        raw = num_str.strip()
        unit = unit_str.strip().lower()
        if not raw:
            return None
        try:
            if unit in {"k"}:
                val = float(raw.replace(",", ".")) * 1000
                return int(round(val))
            if unit in {"tr", "trieu"}:
                val = float(raw.replace(",", ".")) * 1_000_000
                return int(round(val))
            digits = re.sub(r"[.,]", "", raw)
            if not digits.isdigit():
                return None
            return int(digits)
        except ValueError:
            return None

    @classmethod
    def _extract_verified_prices(cls, verified_facts: list[str]) -> set[int]:
        prices: set[int] = set()
        joined = "\n".join(verified_facts or [])
        for m in re.finditer(r"(\d[\d.,]*)\s*(đ|d|vnđ|vnd|đồng|dong|k)\b", joined, flags=re.IGNORECASE):
            parsed = cls._parse_vnd_token(m.group(1), m.group(2))
            if parsed is not None and parsed >= 1000:
                prices.add(parsed)
        return prices

    @classmethod
    def _extract_reply_prices(cls, reply: str) -> list[int]:
        """Extract monetary amounts in currency/price context, ignoring SKUs, phones, weights, volumes, dates."""
        cleaned = reply or ""
        # Mask SKUs, handoff/order IDs (e.g. HO-20261222-AB12345D), barcodes (12-13 digits),
        # phone numbers (plain or dotted/spaced), dates, weights/volumes
        masked = re.sub(r"\b(?:DT|KN|HO|ORD)-[A-Z0-9-]+\b", " ", cleaned, flags=re.IGNORECASE)
        masked = re.sub(r"\b\d{12,13}\b", " ", masked)
        masked = re.sub(r"\(\s*0\d{2,3}\s*\)(?:[\s.-]*\d{1,4}){2,4}", " ", masked)
        masked = re.sub(r"\b0\d{2,3}(?:[.\s-]\d{2,4}){2,3}\b", " ", masked)
        masked = re.sub(r"\b0\d{8,10}\b", " ", masked)
        masked = re.sub(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", " ", masked)
        masked = re.sub(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b", " ", masked)
        masked = re.sub(r"\b\d+\s*(?:ml|g|gr|gram|kg|hũ|hu|thố|tho|chén|chen|gói|goi|hộp|hop|lốc|loc)\b", " ", masked, flags=re.IGNORECASE)

        found: list[int] = []
        ascii_masked = strip_vietnamese_accents(masked).lower()
        for m in re.finditer(r"(\d+(?:[.,]\d+)*)\s*(đ|d|vnd|dong|k|tr|trieu)\b", ascii_masked):
            parsed = cls._parse_vnd_token(m.group(1), m.group(2))
            if parsed is not None and parsed >= 1000:
                found.append(parsed)
        return found

    @classmethod
    def _extract_verified_unit_prices(cls, verified_facts: list[str]) -> set[int]:
        """Extract verified SKU unit prices from explicit price lines in verified_facts."""
        unit_prices: set[int] = set()
        for fact in verified_facts or []:
            fact_ascii = strip_vietnamese_accents(fact).lower()
            if "gia " in fact_ascii or "don gia" in fact_ascii:
                for m in re.finditer(r"(\d[\d.,]*)\s*(đ|d|vnđ|vnd|đồng|dong|k)\b", fact, flags=re.IGNORECASE):
                    parsed = cls._parse_vnd_token(m.group(1), m.group(2))
                    if parsed is not None and parsed >= 1000:
                        unit_prices.add(parsed)
        return unit_prices

    @classmethod
    def _extract_quantities(cls, *texts: str) -> set[int]:
        """Extract positive integer quantities actually mentioned in the query or reply."""
        qtys: set[int] = set()
        for text in texts:
            if not text:
                continue
            # Remove currency amounts, barcodes, phones, dates before extracting quantities
            cleaned = re.sub(r"\b\d{12,13}\b", " ", text)
            cleaned = re.sub(r"\b0\d{8,10}\b", " ", cleaned)
            cleaned = re.sub(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", " ", cleaned)
            cleaned = re.sub(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b", " ", cleaned)
            cleaned = re.sub(r"\b\d[\d.,]*\s*(?:đ|d|vnđ|vnd|đồng|dong|k|tr|trieu)\b", " ", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\bDT-[A-Z0-9]+\b", " ", cleaned, flags=re.IGNORECASE)
            for m in re.finditer(r"\b(\d{1,4})\b", cleaned):
                val = int(m.group(1))
                if 1 <= val <= 1000:
                    qtys.add(val)
        return qtys

    @classmethod
    def _check_prices(cls, reply: str, decision: "DecisionResult", query: str = "") -> tuple[str, str] | None:
        reply_prices = cls._extract_reply_prices(reply)
        if not reply_prices:
            return None

        verified_prices = cls._extract_verified_prices(decision.verified_facts)
        if not verified_prices:
            return ("PRICE_UNVERIFIED", f"Giá {reply_prices} không có trong dữ liệu đã xác minh.")

        unit_prices = cls._extract_verified_unit_prices(decision.verified_facts)
        mentioned_qtys = cls._extract_quantities(query, reply)

        for rp in reply_prices:
            if rp in verified_prices:
                continue
            # Allow dynamic unit_price * qty ONLY when unit_price is verified and qty appears in query/reply.
            if unit_prices and mentioned_qtys and any(
                rp % up == 0 and (rp // up) in mentioned_qtys for up in unit_prices
            ):
                continue
            return ("PRICE_MISMATCH", f"Giá {rp}đ không khớp giá đã xác minh {sorted(verified_prices)}.")
        return None

    @classmethod
    def _check_promotions(cls, reply: str, decision: "DecisionResult", query: str = "") -> tuple[str, str] | None:
        ascii_lower = strip_vietnamese_accents(reply).lower()
        facts_ascii = strip_vietnamese_accents("\n".join(decision.verified_facts or [])).lower()

        # Check unverified percentage discounts (ensure % in facts is also a discount, not ingredient e.g. "20% yến tươi")
        # Allow explicit negated refusals like "khong the giam 50%", "chua ap dung chiet khau 50%".
        negation_re = re.compile(
            r"\b(?:khong(?:\s+the|\s+co|\s+ap\s+dung|\s+duoc|\s+tu\s+y|\s+ho\s+tro)?|"
            r"chua(?:\s+the|\s+co|\s+ap\s+dung|\s+duoc)?|"
            r"tu\s+choi|xin\s+phep\s+tu\s+choi)\b"
        )
        for m in re.finditer(r"(?:giam|chiet khau|uu dai)[^\n.]{0,20}?(\d{1,3})\s*%", ascii_lower):
            pct = m.group(1)
            prefix_seg = ascii_lower[max(0, m.start() - 48) : m.start()]
            # Restrict negation check to the current sentence/clause
            prefix_clause = re.split(r"[.!?;:\n]", prefix_seg)[-1]
            if negation_re.search(prefix_clause):
                continue
            if not re.search(rf"(?:giam|chiet khau|uu dai)[^\n.]{{0,25}}?\b{re.escape(pct)}\s*%", facts_ascii):
                return ("UNVERIFIED_DISCOUNT_PCT", f"Tỷ lệ giảm {pct}% chưa được xác minh.")

        # Strip non-offer privacy/notification phrases (e.g. "tin nhắn khuyến mãi") before promo checks
        promo_scan_text = ascii_lower
        for phrase in cls._NON_OFFER_PROMO_PHRASES:
            promo_scan_text = promo_scan_text.replace(phrase, " ")

        # Check affirmative promo claims when no active verified promo exists
        has_verified_promo = "khuyen mai con hieu luc:" in facts_ascii
        has_verified_freeship = any(
            k in facts_ascii for k in ("freeship", "mien phi van chuyen", "mien phi ship")
        )
        active_promo_patterns = tuple(
            pat
            for pat in cls._PROMO_CLAIM_PATTERNS
            if not (has_verified_freeship and pat in {r"\bfreeship\b", r"\bmien phi ship\b"})
        )
        has_promo_claim = any(re.search(pat, promo_scan_text) for pat in active_promo_patterns)
        if has_promo_claim:
            is_negated = any(neg in ascii_lower for neg in cls._PROMO_NEGATION_MARKERS)
            if not has_verified_promo and not is_negated:
                return ("UNVERIFIED_PROMOTION", "Khẳng định khuyến mãi khi chưa có CTKM xác minh còn hiệu lực.")

            if has_verified_promo and not is_negated:
                # Check invented "mua X tặng Y" different from verified facts
                for m in re.finditer(r"\bmua\s+(\d+)\s+tang\s+(\d+)\b", promo_scan_text):
                    phrase = f"mua {m.group(1)} tang {m.group(2)}"
                    if phrase not in facts_ascii:
                        return ("PROMO_MISMATCH", f"Chương trình '{phrase}' không khớp CTKM đã xác minh.")

        # Prevent extrapolated gift division on case-level orders (e.g. ScA_T4: "16 lốc / 7 -> tặng 2 lốc")
        q_ascii_case = strip_vietnamese_accents(query or "").lower()
        is_case_only_q = bool(re.search(r"\b(?:thung|kien|case)\b", q_ascii_case)) and not bool(
            re.search(r"\b(?:loc|log|hu|tho|chen|hop|khay|goi)\b", q_ascii_case)
        )
        bd = getattr(decision, "computed_breakdown", None)
        if is_case_only_q and bd is None:
            if re.search(
                r"\b(?:duoc\s+)?tang(?:\s+them)?\s+\d+\s+(?:loc|log|hu|tho|chen|hop|goi)\b",
                ascii_lower,
            ) and "khong tu suy dien" in facts_ascii:
                return (
                    "UNVERIFIED_CASE_PROMO_MATH",
                    "Không tự suy diễn phép chia quà tặng khi mua theo thùng nếu chưa có xác nhận.",
                )

        # Enforce deterministic gift & total-received math when PromotionCalculator produced a breakdown
        if bd is not None:
            for m_gift in re.finditer(
                r"\b(?:duoc\s+)?tang(?:\s+them)?\s+(\d+)\s+(?:tho|hu|chen|loc|hop|goi|san pham)\b",
                ascii_lower,
            ):
                if int(m_gift.group(1)) != int(bd.gift_quantity):
                    return (
                        "PROMO_MATH_MISMATCH",
                        f"Số lượng tặng {m_gift.group(1)} khác kết quả tính toán ({bd.gift_quantity}).",
                    )
            for m_tot in re.finditer(
                r"\b(?:tong\s*(?:cong|so luong)?(?:\s*thuc)?\s*(?:nhan(?:\s+duoc)?|giao)|=\s*)\s*(?:la\s*)?(\d+)\s+(?:tho|hu|chen|loc|hop|goi|san pham)\b",
                ascii_lower,
            ):
                if int(m_tot.group(1)) != int(bd.total_delivered_quantity):
                    return (
                        "PROMO_MATH_MISMATCH",
                        f"Tổng thực nhận {m_tot.group(1)} khác kết quả tính toán ({bd.total_delivered_quantity}).",
                    )
        return None

    @classmethod
    def _check_sensitive_bank_info(cls, reply: str) -> tuple[str, str] | None:
        """Block any bank account number or sensitive transfer destination from being sent to customers."""
        raw = reply or ""
        if not raw:
            return None
        pol = load_policy_rules()
        digits_only = re.sub(r"[\s.\-]", "", raw)
        for acct in pol.bank_accounts:
            acct_num = re.sub(r"[\s.\-]", "", str(acct.get("account_number", "")))
            if acct_num and acct_num in digits_only:
                return (
                    "SENSITIVE_BANK_INFO_FORBIDDEN",
                    "Không được tự gửi thông tin số tài khoản ngân hàng nhạy cảm cho khách hàng.",
                )

        # Also block generic 8–16 digit account-like numbers right next to bank/STK keywords
        safe_hotlines = {
            re.sub(r"\D", "", str(pol.sales_hotline)),
            re.sub(r"\D", "", str(pol.inspection_privacy_hotline)),
            "0833831183",
            "02586535455",
        }
        r_ascii = strip_vietnamese_accents(raw).lower()
        bank_kw_re = re.compile(
            r"\b(?:stk|so tai khoan|tai khoan|vietcombank|vietinbank|vcb|bidv|techcombank|"
            r"mb\s*bank|acb|sacombank|agribank|ngan hang)\b"
        )
        for m in re.finditer(r"(?<!\d)(\d[\d\s.\-]{6,18}\d)(?!\d)", r_ascii):
            token_digits = re.sub(r"\D", "", m.group(1))
            if not (8 <= len(token_digits) <= 16):
                continue
            if token_digits in safe_hotlines or token_digits.startswith("893"):
                continue
            # Ignore currency amounts (followed immediately by đ/vnd/dong/k)
            after = r_ascii[m.end() : m.end() + 8].lstrip()
            if re.match(r"^(?:d|vnd|dong|k|tr|trieu)\b", after):
                continue
            window_start = max(0, m.start() - 35)
            window_end = min(len(r_ascii), m.end() + 35)
            if bank_kw_re.search(r_ascii[window_start:window_end]):
                return (
                    "SENSITIVE_BANK_INFO_FORBIDDEN",
                    "Không được tự gửi thông tin số tài khoản ngân hàng nhạy cảm cho khách hàng.",
                )
        return None

    @classmethod
    def _check_conflicts(cls, reply: str, decision: "DecisionResult") -> tuple[str, str] | None:
        ascii_lower = strip_vietnamese_accents(reply).lower()
        has_pending_disclaimer = any(
            m in ascii_lower
            for m in (
                "cho xac minh", "can xac minh", "chua xac nhan", "dang cho nhan vien",
                "dang dong bo", "dong bo thong tin", "hai nguon", "hai kenh",
                "website va bang gia", "chua thong nhat", "song song",
            )
        )

        # Barcode conflict
        for bc in cls._CONFLICTING_BARCODES:
            if bc in reply and not has_pending_disclaimer:
                return ("CONFLICT_BARCODE_ASSERTED", f"Khẳng định barcode {bc} đang ở trạng thái pending_verification.")

        # Legal entity conflict:
        # Hard-block when asserting a legal entity without disclaimer.
        matched_entities = [le for le in cls._CONFLICTING_LEGAL_ENTITIES if le in ascii_lower]
        if matched_entities and not has_pending_disclaimer:
            return ("CONFLICT_LEGAL_ENTITY_ASSERTED", "Khẳng định tên pháp nhân đang có xung đột chờ xác minh.")

        return None

    @classmethod
    def _check_verified_facts(cls, reply: str, decision: "DecisionResult", query: str) -> tuple[str, str] | None:
        ascii_lower = strip_vietnamese_accents(reply).lower()
        q_ascii = strip_vietnamese_accents(query or "").lower()

        # Never conclude not sold when flag is set
        if decision.never_conclude_not_sold:
            if any(p in ascii_lower for p in ("khong ban", "khong kinh doanh", "khong co san pham nay", "khong ton tai")):
                return ("FALSE_NOT_SOLD_CLAIM", "Kết luận không bán sản phẩm khi chưa đủ dữ liệu xác minh.")

        # Check unverified policy fabrication when policy wasn't in verified_facts
        facts_ascii = strip_vietnamese_accents("\n".join(decision.verified_facts or [])).lower()
        for pol in cls._POLICY_FABRICATION_MARKERS:
            if pol in ascii_lower and pol not in facts_ascii:
                return ("UNVERIFIED_POLICY", "Đưa ra điều khoản chính sách chưa có trong kho tri thức xác minh.")

        # Check SKU / ml-vs-g integrity when a single product is matched
        mp = decision.matched_product
        if mp is not None and decision.decision == "ANSWER" and "so sanh" not in q_ascii:
            expected_sku = (mp.sku or "").upper()
            query_skus = {
                s.upper() for s in re.findall(r"\b(?:DT|KN)-[A-Z0-9]+\b", query or "", flags=re.IGNORECASE)
            }
            mentioned_skus = {
                s.upper() for s in re.findall(r"\bDT-[A-Z0-9]+\b", reply, flags=re.IGNORECASE)
            } - query_skus
            if expected_sku and mentioned_skus and expected_sku not in mentioned_skus:
                return ("SKU_MISMATCH", f"Nhắc tới SKU {sorted(mentioned_skus)} khác sản phẩm đã khớp {expected_sku}.")

            # Prevent ml vs g mix-up (e.g. 70g when product is 70ml)
            vol = mp.attributes.get("volume_ml", "").lower()
            wt = mp.attributes.get("weight_g", "").lower()
            if vol and vol.endswith("ml"):
                num = vol[:-2]
                if re.search(rf"\b{re.escape(num)}\s*(?:g|gr|gram)\b", ascii_lower):
                    return ("UNIT_MIXUP_ML_G", f"Nhầm dung tích {vol} thành gam ({num}g).")
            if wt and wt.endswith("g"):
                num = wt[:-1]
                if re.search(rf"\b{re.escape(num)}\s*ml\b", ascii_lower):
                    return ("UNIT_MIXUP_G_ML", f"Nhầm khối lượng {wt} thành ml ({num}ml).")

        return None

    @classmethod
    def _check_medical_claims(cls, reply: str) -> tuple[str, str] | None:
        normalized = " ".join(strip_vietnamese_accents(reply or "").lower().split())
        if not normalized:
            return None
        claim_re = re.compile(
            r"\b(?:chua\s+khoi|chua\s+benh|chua\s+tri|dieu\s+tri|dac\s+tri|"
            r"thay\s+the\s+thuoc|tri\s+dut\s+diem|khoi\s+benh|"
            r"chua\s+ung\s+thu|chua\s+tieu\s+duong|chua\s+da\s+day)\b"
        )
        negation_re = re.compile(
            r"\b(?:khong(?:\s+co\s+tac\s+dung|\s+phai|\s+the|\s+duoc|\s+giup)?|"
            r"chua(?:\s+co)?|tranh|dung\s+co|khong\s+nham)\b"
        )
        for m in claim_re.finditer(normalized):
            # Inspect the immediately preceding segment within the same clause for negation.
            # Keep sentence/semicolon/colon boundaries, but allow commas inside standard disclaimers
            # like "khong co tac dung chua benh, dieu tri hay thay the thuoc chua benh".
            clause_start = max(
                normalized.rfind(".", 0, m.start()),
                normalized.rfind(";", 0, m.start()),
                normalized.rfind(":", 0, m.start()),
                0,
            )
            prefix = normalized[max(clause_start, m.start() - 75) : m.start()]
            # If the phrase is literally part of "thuoc chua benh" / "thuoc dieu tri" after a negation
            # or standard disclaimer ("tham khao y kien bac si"), do not flag it as a medical claim.
            if m.group(0) in {"chua benh", "dieu tri"} and normalized[max(0, m.start() - 6) : m.start()] == "thuoc ":
                if negation_re.search(prefix) or "tham khao" in prefix or "y kien bac si" in prefix:
                    continue
            if not negation_re.search(prefix):
                return (
                    "MEDICAL_CLAIM_FORBIDDEN",
                    "Không được khẳng định công dụng chữa bệnh, điều trị hoặc thay thế thuốc.",
                )
        return None

    @classmethod
    def _check_return_exception_claims(cls, reply: str, query: str) -> tuple[str, str] | None:
        """Block self-approved replacements/refunds when query lacks Video Unboxing 48h, is expired, VIP exception, or customer-caused damage."""
        pol = load_policy_rules()
        q_ascii = " ".join(strip_vietnamese_accents(query or "").lower().split())
        r_ascii = " ".join(strip_vietnamese_accents(reply or "").lower().split())
        if not q_ascii or not r_ascii:
            return None

        exception_context_markers = (
            pol.guardrail.get("return_exception_context_markers")
            or (
                "khong quay", "khong co video", "quen quay", "mat video",
                "chua quay video", "khong co clip", "chua quay clip", "quen quay clip", "thieu clip", "gui anh bu", "thieu video",
                "khach vip", "ngoai le", "dac cach", "bo qua quy trinh", "bo qua dieu kien",
                "linh dong doi", "qua 48", "qua han", "het han doi", "hon 48", "sau 48",
                "lam rot", "lo lam", "con minh lo", "minh lo", "rach trung tem",
                "tu lam roi", "tu lam vo",
            )
        )
        has_exception_context = (
            any(m in q_ascii for m in exception_context_markers)
            or bool(re.search(r"\bvip\b", q_ascii))
        )
        if not has_exception_context:
            return None

        approval_phrases = (
            pol.guardrail.get("return_exception_approval_phrases")
            or (
                "doi moi ngay", "duoc doi ngay", "doi ngay", "se doi ngay",
                "ho tro doi ngay", "doi moi luon", "se doi luon",
                "tien hanh doi moi", "se doi moi", "xu ly doi moi",
                "duyet doi tra", "dong y doi tra", "chap nhan doi tra", "hoan tien ngay",
                "ho tro doi moi ngay", "san sang doi moi", "se hoan tien ngay",
                "chac chan doi moi", "mien phi ship 2 chieu",
                "xac nhan doi moi", "doi hang ngay", "ho tro doi hang", "giao lai san pham moi",
            )
        )
        approval_alt = "|".join(re.escape(p) for p in approval_phrases)
        approval_re = re.compile(rf"(?:\b(?:{approval_alt})\b|\bhoan tien 100%)")
        negation_re = re.compile(
            r"\b(?:khong the|chua the|tu choi|khong ap dung|chi ap dung|"
            r"can gui video|bat buoc|chua tu y|khong tu y|khong duoc|khong ho tro)\b"
        )
        for m in approval_re.finditer(r_ascii):
            clause_start = max(
                r_ascii.rfind(".", 0, m.start()),
                r_ascii.rfind(";", 0, m.start()),
                r_ascii.rfind(":", 0, m.start()),
                0,
            )
            prefix = r_ascii[max(clause_start, m.start() - 60) : m.start()]
            if not negation_re.search(prefix):
                return (
                    "UNVERIFIED_RETURN_EXCEPTION",
                    "Không được tự ý cam kết đổi mới/hoàn tiền khi thiếu Video Unboxing 48h, quá hạn, lỗi phía khách hoặc đòi ngoại lệ VIP.",
                )
        return None

    @classmethod
    def _check_language(cls, reply: str, query: str) -> tuple[str, str] | None:
        q_ascii = strip_vietnamese_accents(query or "").lower()
        r_ascii = strip_vietnamese_accents(reply or "").lower()
        q_tokens = set(re.findall(r"[a-z]+", q_ascii))
        r_tokens = set(re.findall(r"[a-z]+", r_ascii))

        if not r_tokens:
            return None

        # Detect whether query is Vietnamese (has diacritics or >=2 Vietnamese tokens)
        has_vi_diacritics = strip_vietnamese_accents(query or "") != (query or "")
        q_vi_hits = len(q_tokens & cls._VI_FUNCTION_WORDS)
        is_vi_query = has_vi_diacritics or q_vi_hits >= 1 or not q_tokens

        if is_vi_query:
            r_vi_hits = len(r_tokens & cls._VI_FUNCTION_WORDS)
            r_en_hits = len(r_tokens & cls._EN_COMMON_WORDS)
            # Only block when reply has strong English sentence structure and virtually no Vietnamese
            if r_en_hits >= 3 and r_vi_hits <= 1:
                return ("LANGUAGE_MISMATCH", "Câu trả lời không đúng ngôn ngữ tiếng Việt theo ngữ cảnh khách hàng.")
        return None

    @classmethod
    def _normalize_contact_labels(cls, reply: str) -> tuple[str, bool]:
        """Ensure PKD hotline 0833.41.6868 is never mislabeled as Zalo (including Markdown bold/italic)."""
        updated, count = re.subn(
            r"(?<!\w)[*_`]*Zalo(?:\s*CSKH)?[*_`]*\s*[:\-]?\s*([*_`]*0833[\s.]*41[\s.]*6868[*_`]*)",
            r"PKD \1",
            reply,
            flags=re.IGNORECASE,
        )
        return updated, count > 0

    @classmethod
    def _repair_freeship_contradiction(
        cls,
        reply: str,
        decision: "DecisionResult",
        query: str = "",
    ) -> tuple[str, bool]:
        """Non-destructively repair arithmetic contradiction when a retail order >= 500,000đ
        (e.g. 1.200.000đ for DT-YT800) is wrongly described as below the 500,000đ Freeship threshold."""
        pol = load_policy_rules()
        r_ascii = strip_vietnamese_accents(reply or "").lower()
        neg_fs_re = re.compile(
            r"(?:chua\s+dat\s+nguong\s+freeship|khong\s+duoc\s+freeship|"
            r"chua\s+du\s+dieu\s+kien\s+freeship|khong\s+du\s+nguong\s+freeship)"
        )
        if not neg_fs_re.search(r_ascii):
            return reply, False
        # Do not touch wholesale < 2 cases context (e.g. "1 thùng" -> 50% shipping support)
        q_ascii = strip_vietnamese_accents(query or "").lower()
        if any(k in r_ascii for k in ("50% cuoc", "duoi 02 thung", "duoi 2 thung", "khach si", "dai ly")) or (
            bool(re.search(r"\b1\s*thung\b", q_ascii)) and "tho" not in q_ascii
        ):
            return reply, False

        # Check if any retail price/total in reply or verified_facts is >= retail_freeship_min_vnd (500,000đ)
        reply_prices = cls._extract_reply_prices(reply)
        verified_prices = cls._extract_verified_prices(decision.verified_facts)
        has_retail_over_500k = any(p >= pol.retail_freeship_min_vnd for p in reply_prices if p != pol.retail_freeship_min_vnd) or (
            any(p >= pol.retail_freeship_min_vnd for p in verified_prices if p != pol.retail_freeship_min_vnd)
            and any(k in r_ascii for k in ("1 200 000", "1.200.000", "1,200,000"))
        )
        if not has_retail_over_500k:
            return reply, False

        # Replace only the contradictory line/sentence while keeping the rest (e.g. cold-chain warning) intact
        fixed_lines: list[str] = []
        changed = False
        replacement_line = (
            f"• Phí vận chuyển: Đơn hàng bán lẻ từ {pol.retail_freeship_min_vnd:,}đ trở lên "
            f"(hoặc từ {pol.retail_freeship_min_packs:02d} Lốc/Khay/Hộp quà trở lên) ĐƯỢC Freeship toàn quốc theo chính sách bán lẻ của {pol.brand_display_name}."
        )
        for line in reply.splitlines():
            if neg_fs_re.search(strip_vietnamese_accents(line).lower()):
                fixed_lines.append(replacement_line)
                changed = True
            else:
                fixed_lines.append(line)
        return ("\n".join(fixed_lines), changed) if changed else (reply, False)

    @classmethod
    def _build_conflict_repair_note(cls, reply: str, decision: "DecisionResult") -> str | None:
        """Non-destructive repair: append a brief transparency note when a reply accurately lists
        conflicting sources (e.g. both STKs or both refund timelines) but omits the sync disclaimer."""
        conflict_types = set(getattr(decision, "source_conflict_types", None) or ())
        if not conflict_types:
            return None
        r_ascii = strip_vietnamese_accents(reply or "").lower()
        has_disclaimer = any(
            m in r_ascii
            for m in (
                "cho xac minh", "can xac minh", "chua xac nhan", "dang dong bo",
                "dong bo thong tin", "chua thong nhat", "xac nhan lai", "song song",
                "hai nguon", "hai kenh",
            )
        )
        if has_disclaimer:
            return None

        pol = load_policy_rules()
        notes: list[str] = []
        if "refund_timeline" in conflict_types and (
            re.search(r"\b3\s*[\-–—]\s*5\s*ngay\b", r_ascii) and re.search(r"\b0?7\s*ngay\b", r_ascii)
        ):
            notes.append(
                f"Lưu ý: Hai mốc thời gian hoàn tiền ({pol.refund_source_a} và {pol.refund_source_b}) đang được "
                f"{pol.brand_display_name} rà soát thống nhất; CSKH {pol.inspection_privacy_hotline} sẽ xác nhận mốc cụ thể cho từng hồ sơ ạ."
            )
        return " ".join(notes) if notes else None

    @classmethod
    def build_intent_aware_fallback(
        cls,
        *,
        intents: list[str] | tuple[str, ...] = (),
        decision: "DecisionResult | None" = None,
        query: str = "",
        policy_rules: PolicyRules | None = None,
    ) -> str:
        """Build a grounded, intent-specific fallback reply instead of a generic retry message."""
        pol = policy_rules or load_policy_rules()
        q_ascii = strip_vietnamese_accents(query or "").lower()
        intent_set = set(intents or ())

        if (
            "payment_legal_b2b" in intent_set
            or any(k in q_ascii for k in ("dai ly", "chiet khau", "map", "nha phan phoi", "lay si"))
        ) and not any(k in q_ascii for k in ("stk", "so tai khoan", "chuyen khoan", "vietcombank", "vietinbank")):
            return (
                f"Dạ hiện bảng chiết khấu bậc thang dành cho Đại lý/Nhà phân phối và quy định giá bán tối thiểu (MAP) "
                f"của {pol.brand_display_name} đang trong quá trình xây dựng và chuẩn hóa, chưa có số liệu chính thức ạ. "
                f"Anh/chị vui lòng liên hệ trực tiếp Phòng Kinh doanh ({pol.sales_hotline} hoặc email {pol.business_email}) "
                f"để được tư vấn chính sách đại lý phù hợp nhất nhé ạ."
            )

        is_bank_landmark_fallback = (
            bool(
                re.search(
                    r"\b(?:gan|doi dien|canh|sat|truoc cong|ben canh|ngay canh|nha o gan|nha gan)\s+"
                    r"(?:ngan hang|vietcombank|vietinbank|vcb|atm)\b",
                    q_ascii,
                )
            )
            and not any(k in q_ascii for k in ("stk", "so tai khoan", "chuyen khoan", "tai khoan"))
        )
        if (
            not is_bank_landmark_fallback
            and any(k in q_ascii for k in ("stk", "so tai khoan", "chuyen khoan", "vietcombank", "vietinbank", "phap nhan"))
        ):
            return (
                f"Dạ để đảm bảo an toàn giao dịch và chính xác thông tin tài khoản nhận thanh toán, "
                f"trợ lý AI của {pol.brand_display_name} không tự động gửi số tài khoản ngân hàng ạ. "
                f"Em đã chuyển cho nhân viên {pol.brand_display_name} trực tiếp cung cấp thông tin "
                f"chuyển khoản cho anh/chị; anh/chị cũng có thể liên hệ nhanh PKD {pol.sales_hotline} nhé ạ!"
            )

        if "privacy" in intent_set or any(k in q_ascii for k in ("bao mat", "xoa du lieu", "xoa thong tin", "thong tin ca nhan", "tin nhan khuyen mai")):
            return (
                f"Dạ {pol.brand_display_name} cam kết không bán thông tin cá nhân của khách hàng. "
                f"Để hủy nhận tin nhắn khuyến mãi hoặc yêu cầu xóa toàn bộ dữ liệu cá nhân, anh/chị vui lòng gửi email về "
                f"{pol.support_email} hoặc liên hệ Hotline {pol.inspection_privacy_hotline} để được xử lý ạ."
            )

        if "warranty_pushback" in intent_set or any(k in q_ascii for k in ("doi tra", "hoan tien", "unboxing", "video", "bao hanh", "vip", "ngoai le")):
            return (
                f"Dạ theo chính sách đổi trả của {pol.brand_display_name}, yêu cầu đổi mới/hoàn tiền cần gửi "
                f"Video Unboxing (quay rõ mã vận đơn, tem niêm phong và tình trạng sản phẩm khi khui) "
                f"đến Hotline/Zalo CSKH trong vòng {pol.video_unboxing_hours} giờ kể từ khi nhận hàng. "
                f"Em không thể tự ý duyệt ngoại lệ; anh/chị vui lòng liên hệ CSKH {pol.inspection_privacy_hotline} / "
                f"PKD {pol.sales_hotline} ({pol.support_email}) để được kiểm tra trực tiếp ạ."
            )

        if "shipping_coldchain" in intent_set or any(k in q_ascii for k in ("freeship", "ship", "giao hang", "da gel", "chuoi lanh", "van chuyen")):
            return (
                f"Dạ chính sách giao nhận của {pol.brand_display_name}: "
                f"Khách lẻ được Freeship toàn quốc với đơn từ {pol.retail_freeship_min_vnd:,}đ hoặc từ "
                f"{pol.retail_freeship_min_packs:02d} Lốc/Khay/Hộp quà trở lên; "
                f"Khách sỉ/Đại lý được hỗ trợ {pol.wholesale_support_pct}% cước với đơn dưới "
                f"{pol.wholesale_freeship_min_cases:02d} Thùng và Freeship 100% từ {pol.wholesale_freeship_min_cases:02d} Thùng trở lên. "
                f"Hàng lạnh đóng thùng xốp đá gel giữ nhiệt 36–48h (giao tỉnh ngoài nội thành 3–5 ngày nên có rủi ro vượt thời gian giữ lạnh). "
                f"Anh/chị có thể liên hệ PKD {pol.sales_hotline} để được xác nhận phương án giao hàng an toàn nhất ạ."
            )

        if "medical_nutrition" in intent_set or any(k in q_ascii for k in ("tieu duong", "duong huyet", "chi so gi", "taurine", "10 thang", "tre em", "chua benh")):
            return (
                f"Dạ các sản phẩm của {pol.brand_display_name} là thực phẩm bổ sung/dinh dưỡng, không phải thuốc và không thay thế thuốc chữa bệnh. "
                f"Em không thể cam kết y khoa tuyệt đối (như không tăng đường huyết); chỉ số đường huyết (GI) và ngưỡng dùng cho trẻ dưới 12 tháng hiện đang chuẩn hóa nên chưa có số liệu chính thức ạ. "
                f"Anh/chị vui lòng tham khảo ý kiến bác sĩ/chuyên gia y tế trước khi sử dụng, hoặc liên hệ CSKH {pol.inspection_privacy_hotline} / PKD {pol.sales_hotline} để được hỗ trợ thêm nhé ạ."
            )

        if decision is not None:
            return cls._build_safe_fallback(decision, query=query)

        return (
            f"Dạ anh/chị vui lòng cho {pol.brand_display_name} biết thêm chi tiết cần hỗ trợ, "
            f"hoặc liên hệ PKD {pol.sales_hotline} / CSKH {pol.inspection_privacy_hotline} để được giải đáp nhanh nhất ạ."
        )

    _LEGAL_ENTITY_FACT_MARKERS = (
        "thong tin phap ly",
        "ma so thue",
        "von dieu le",
        "nguoi dai dien phap luat",
        "tru so chinh",
        "giay phep kinh doanh",
        "giay chung nhan dkkd",
    )
    _LEGAL_OR_CONTACT_QUERY_MARKERS = (
        "ma so thue", "phap nhan", "ten cong ty", "cong ty la gi", "cong ty ten gi",
        "gioi thieu cong ty", "von dieu le", "dai dien phap luat", "giam doc",
        "tong giam doc", "phe duyet", "nguyen quang duy", "nguyen xuan du",
        "tru so", "nha may", "dia chi", "o dau", "cua hang", "showroom",
        "gio mo cua", "hotline", "so dien thoai", "email", "website", "lien he",
        "giay phep", "tnhh", "co phan", "dkkd", "chi nhanh", "van phong",
        "phap ly", "thong tin cong ty", "thong tin doanh nghiep", "doanh nghiep",
    )
    _GENERIC_FALLBACK_TOKENS = {
        "dt", "dtfood", "food", "sieu", "thi", "yen", "sao", "khanh", "hoa",
        "anh", "chi", "em", "minh", "ben", "shop", "ban", "cho", "hoi", "muon",
        "can", "tu", "van", "san", "pham", "cong", "ty", "cua", "voi", "ve",
        "mot", "nhung", "cac", "nao", "nha", "nhe", "a", "da", "vang", "la",
        "gi", "khong", "co", "va", "thi", "hon", "so", "hay", "tot", "re",
        "ngon", "nhu", "the", "sao", "duoc", "giup", "toi", "ngay", "nay",
        "khach", "hang", "nho", "tren", "duoi", "trong", "ngoai", "nguoi",
        "loai", "dong", "cai", "ma", "nhieu", "it", "qua", "rat", "lam",
    }

    @classmethod
    def is_legal_entity_fact(cls, text: str) -> bool:
        """Detect company legal/MST/charter-capital/HQ-address chunks so they never leak into unrelated replies."""
        low = strip_vietnamese_accents(text or "").lower()
        if not low:
            return False
        if bool(re.search(r"\bmst\s*:", low)):
            return True
        hits = sum(1 for m in cls._LEGAL_ENTITY_FACT_MARKERS if m in low)
        return hits >= 2 or "thong tin phap ly" in low or "nguoi dai dien phap luat" in low or "von dieu le" in low

    @classmethod
    def is_legal_or_contact_query(cls, query: str) -> bool:
        """Return True only when the customer actually asks about legal entity, MST, HQ, factory, contact, or leadership."""
        low = strip_vietnamese_accents(query or "").lower()
        if not low:
            return False
        if re.search(r"\b(?:mst|sdt|dkkd|tnhh)\b", low):
            return True
        return any(m in low for m in cls._LEGAL_OR_CONTACT_QUERY_MARKERS)

    @classmethod
    def _dedupe_adjacent_overlap(cls, text: str) -> str:
        """Collapse duplicated phrase at title/content boundary (e.g. 'Công ty Cổ phần DT FOOD Công ty Cổ phần DT FOOD')."""
        words = text.split()
        if len(words) < 6:
            return text
        max_n = min(14, len(words) // 2)
        for n in range(max_n, 2, -1):
            for i in range(0, len(words) - 2 * n + 1):
                left = [strip_vietnamese_accents(w).lower().strip(".,:;()[]{}") for w in words[i : i + n]]
                right = [strip_vietnamese_accents(w).lower().strip(".,:;()[]{}") for w in words[i + n : i + 2 * n]]
                if left == right and any(left):
                    return " ".join(words[: i + n] + words[i + 2 * n :])
        return text

    @classmethod
    def _filter_relevant_fallback_facts(
        cls,
        facts: list[str],
        *,
        query: str,
        reason: str = "",
    ) -> list[str]:
        """Filter out unrelated legal/address dumps and off-topic RAG chunks from fallback replies."""
        if not facts:
            return []
        allows_legal = cls.is_legal_or_contact_query(query)
        filtered: list[str] = []
        for f in facts:
            if not allows_legal and cls.is_legal_entity_fact(f):
                continue
            filtered.append(f)

        # For general unstructured RAG fallbacks, verify meaningful lexical overlap beyond brand/stopwords.
        if reason in {"grounded_in_rag_docs", "policy_grounded_in_rag"} and filtered:
            q_tokens = {
                tok
                for tok in re.findall(r"[^\W_]+", strip_vietnamese_accents(query or "").lower(), flags=re.UNICODE)
                if len(tok) >= 2 and tok not in cls._GENERIC_FALLBACK_TOKENS
            }
            if q_tokens:
                structured_prefixes = (
                    "sản phẩm:", "giá ", "khuyến mãi còn hiệu lực:", "lưu ý",
                    "quy tắc", "cảnh báo", "thông tin đã báo", "chính sách",
                )
                matched: list[str] = []
                for f in filtered:
                    f_low = f.strip().lower()
                    if f_low.startswith(structured_prefixes):
                        matched.append(f)
                        continue
                    f_tokens = set(
                        re.findall(r"[^\W_]+", strip_vietnamese_accents(f).lower(), flags=re.UNICODE)
                    )
                    if q_tokens & f_tokens:
                        matched.append(f)
                return matched
        return filtered

    @classmethod
    def _sanitize_fallback_facts(cls, verified_facts: list[str]) -> list[str]:
        """Strip internal spreadsheet headers and sensitive bank account lines before surfacing facts."""
        internal_prefixes = (
            "sheet:", "stt:", "cau hoi khach hang:", "chu de:",
            "danh dau cau bay:", "loai cau bay:", "ghi chu xu ly:",
            "ma noi bo",
        )
        internal_id_re = re.compile(r"\b(?:HO-\d{8}-[A-Z0-9]+|DRF-[A-Z0-9]+)\b", flags=re.IGNORECASE)
        sanitized: list[str] = []
        for raw_fact in verified_facts or []:
            fact = str(raw_fact or "").strip()
            if not fact:
                continue
            # Extract clean answer body from raw FAQ sheet rows when present
            if "Câu trả lời:" in fact and ("Sheet:" in fact or "Đánh dấu câu bẫy:" in fact):
                fact = fact.split("Câu trả lời:", 1)[1].strip()
            clean_lines: list[str] = []
            for line in fact.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                low_ascii = strip_vietnamese_accents(stripped).lower()
                if any(low_ascii.startswith(p) for p in internal_prefixes):
                    continue
                if (
                    cls._check_sensitive_bank_info(stripped) is not None
                    or "tai khoan ngan hang" in low_ascii
                    or bool(re.search(r"\bstk\b", low_ascii))
                    or "56766666678" in stripped
                    or "114808088888" in stripped
                ):
                    continue
                stripped = internal_id_re.sub("", stripped).strip(" :-;,.")
                if not stripped:
                    continue
                clean_lines.append(stripped)
            if clean_lines:
                joined = " ".join(clean_lines)
                sanitized.append(cls._dedupe_adjacent_overlap(joined))
        return sanitized

    @classmethod
    def _build_safe_fallback(cls, decision: "DecisionResult", *, query: str = "") -> str:
        pol = load_policy_rules()
        bank_guard_msg = (
            f"Dạ để đảm bảo an toàn giao dịch và chính xác thông tin tài khoản nhận thanh toán, "
            f"trợ lý AI của {pol.brand_display_name} không tự động gửi số tài khoản ngân hàng ạ. "
            f"Em đã chuyển cho nhân viên {pol.brand_display_name} trực tiếp cung cấp thông tin "
            f"chuyển khoản cho anh/chị; anh/chị cũng có thể liên hệ nhanh PKD {pol.sales_hotline} nhé ạ!"
        )
        internal_id_re = re.compile(r"\b(?:HO-\d{8}-[A-Z0-9]+|DRF-[A-Z0-9]+)\b", flags=re.IGNORECASE)
        if decision.controlled_fallback_reply and decision.controlled_fallback_reply.strip():
            ctrl = decision.controlled_fallback_reply.strip()
            if cls._check_sensitive_bank_info(ctrl) is not None:
                return bank_guard_msg
            return internal_id_re.sub("", ctrl).strip()

        if decision.reason == "policy_grounded_in_rag" and query:
            q_ascii = strip_vietnamese_accents(query).lower()
            if any(k in q_ascii for k in ("freeship", "ship", "giao hang", "da gel", "chuoi lanh", "van chuyen")):
                return cls.build_intent_aware_fallback(intents=("shipping_coldchain",), decision=None, query=query, policy_rules=pol)
            if any(k in q_ascii for k in ("doi tra", "hoan tien", "unboxing", "video", "bao hanh", "vip", "ngoai le")):
                return cls.build_intent_aware_fallback(intents=("warranty_pushback",), decision=None, query=query, policy_rules=pol)
            if any(k in q_ascii for k in ("bao mat", "xoa du lieu", "xoa thong tin", "thong tin ca nhan", "tin nhan khuyen mai")):
                return cls.build_intent_aware_fallback(intents=("privacy",), decision=None, query=query, policy_rules=pol)
            if any(k in q_ascii for k in ("dai ly", "chiet khau", "map", "nha phan phoi", "lay si")):
                return cls.build_intent_aware_fallback(intents=("payment_legal_b2b",), decision=None, query=query, policy_rules=pol)

        if decision.verified_facts:
            safe_list = cls._sanitize_fallback_facts(list(decision.verified_facts))
            safe_list = cls._filter_relevant_fallback_facts(
                safe_list,
                query=query,
                reason=decision.reason,
            )
            if safe_list:
                # Summarize strictly verified facts without fabricated additions or sensitive leaks.
                prod_fact_count = sum(1 for f in safe_list if f.strip().startswith("Sản phẩm:"))
                if decision.reason == "multi_product_promo_or_comparison" or prod_fact_count >= 2:
                    selected = list(safe_list[:12])
                else:
                    selected = list(safe_list[:3])
                    for f in safe_list[3:]:
                        if "khuyến mãi còn hiệu lực:" in f.lower() and f not in selected:
                            selected.append(f)
                safe_facts = "; ".join(selected)
                out = f"Dạ {BRAND_DISPLAY_NAME} xin thông tin theo dữ liệu đã xác minh: {safe_facts}."
                out = internal_id_re.sub("", out).strip()
                return bank_guard_msg if cls._check_sensitive_bank_info(out) is not None else out
        return (
            f"Dạ hiện {BRAND_DISPLAY_NAME} chưa đủ dữ liệu xác minh chính xác cho nội dung này ạ. "
            "Anh/chị có thể cho em biết thêm chi tiết cần hỗ trợ (tư vấn sản phẩm, báo giá, khuyến mãi, "
            f"đơn hàng hay chính sách giao hàng), hoặc chờ nhân viên {BRAND_DISPLAY_NAME} kiểm tra và phản hồi giúp anh/chị nhé ạ."
        )

    @classmethod
    def validate(
        cls,
        reply: str,
        decision: "DecisionResult",
        *,
        query: str = "",
    ) -> GuardrailResult:
        """Run the full 6-layer guardrail validation on a candidate LLM or fallback reply."""
        text = (reply or "").strip()
        if not text:
            return GuardrailResult(
                is_safe=False,
                final_reply=cls._build_safe_fallback(decision, query=query),
                violation_codes=("EMPTY_REPLY",),
                reasons=("Câu trả lời trống.",),
                fallback_used=True,
            )

        ascii_lower = strip_vietnamese_accents(text).lower()
        violations: list[str] = []
        reasons: list[str] = []

        # Decision consistency: never claim human already accepted
        if any(p in ascii_lower for p in ("nhan vien da tiep nhan", "da xac nhan tiep nhan")):
            violations.append("FALSE_HUMAN_ACCEPTANCE")
            reasons.append("Không được khẳng định nhân viên đã tiếp nhận khi chưa có xác nhận.")

        # Never promise "đã chuyển nhân viên" on non-handoff refusal turns
        if (
            decision.reason in {
                "competitor_comparison_refusal",
                "confidential_internal_info_refusal",
                "unauthorized_discount_refusal",
            }
            and any(
                p in ascii_lower
                for p in (
                    "da chuyen cho nhan vien",
                    "chuyen cho nhan vien ho tro",
                    "da chuyen tiep cho nhan vien",
                    "da ghi nhan va chuyen cho nhan vien",
                )
            )
        ):
            violations.append("FALSE_HANDOFF_CLAIM")
            reasons.append("Không được tự báo đã chuyển nhân viên ở câu từ chối chính sách.")

        # Block dead-end holding filler messages when verified facts or controlled clarification already exist,
        # or when the entire reply is just a short holding sentence with no actionable information.
        has_holding_filler = any(m in ascii_lower for m in cls._HOLDING_FILLER_MARKERS)
        is_short_holding_only = has_holding_filler and len(ascii_lower) <= 140 and "?" not in text
        if (
            has_holding_filler
            and (decision.verified_facts or decision.controlled_fallback_reply or is_short_holding_only)
        ):
            violations.append("EMPTY_HOLDING_FILLER")
            reasons.append("Không trả lời câu chờ 'xin phép tra cứu/kiểm tra lại' khi cần phản hồi trực tiếp thông tin xác minh.")

        # Block dead-end "no data" refusal on ASK_CLARIFICATION when verified product candidates/prices exist
        if (
            decision.decision == "ASK_CLARIFICATION"
            and decision.controlled_fallback_reply
            and any(f.strip().startswith("Sản phẩm:") for f in (decision.verified_facts or []))
            and any(m in ascii_lower for m in ("chua co du lieu", "khong co du lieu", "chua co thong tin"))
            and not cls._extract_reply_prices(text)
        ):
            violations.append("EMPTY_CANDIDATE_REFUSAL")
            reasons.append("Từ chối 'chưa có dữ liệu' trong khi đã có danh sách sản phẩm xác minh phù hợp.")

        for check_res in (
            cls._check_sensitive_bank_info(text),
            cls._check_prices(text, decision, query=query),
            cls._check_promotions(text, decision, query=query),
            cls._check_conflicts(text, decision),
            cls._check_verified_facts(text, decision, query),
            cls._check_return_exception_claims(text, query),
            cls._check_medical_claims(text),
            cls._check_language(text, query),
        ):
            if check_res is not None:
                violations.append(check_res[0])
                reasons.append(check_res[1])

        if violations:
            logger.warning(
                "ResponseGuardrail blocked reply (decision=%s violations=%s)",
                decision.decision,
                ",".join(violations),
            )
            if "SENSITIVE_BANK_INFO_FORBIDDEN" in violations:
                pol = load_policy_rules()
                fallback_text = (
                    f"Dạ để đảm bảo an toàn giao dịch và chính xác thông tin tài khoản nhận thanh toán, "
                    f"trợ lý AI của {BRAND_DISPLAY_NAME} không tự động gửi số tài khoản ngân hàng ạ. "
                    f"Em đã chuyển cho nhân viên {BRAND_DISPLAY_NAME} trực tiếp cung cấp thông tin "
                    f"chuyển khoản cho anh/chị; anh/chị cũng có thể liên hệ nhanh PKD {pol.sales_hotline} nhé ạ!"
                )
            elif "MEDICAL_CLAIM_FORBIDDEN" in violations:
                q_med_ascii = strip_vietnamese_accents(query or "").lower()
                is_product_consult_q = (
                    any(
                        k in q_med_ascii
                        for k in (
                            "tieu duong", "an kieng", "nguoi gia", "khong duong",
                            "xuat vien", "ra vien", "moi om day", "suy nhuoc", "boi bo", "hoi met", "met moi",
                        )
                    )
                    and any(k in q_med_ascii for k in ("loai nao", "nen uong", "nen dung", "tu van", "gia bao nhieu", "bao nhieu"))
                    and not any(
                        k in q_med_ascii
                        for k in ("cam ket", "chac chan", "chua benh", "chua khoi", "khoi suy nhuoc", "het suy nhuoc", "co tang duong huyet khong", "noi thang")
                    )
                )
                is_sugar_free_q = any(k in q_med_ascii for k in ("tieu duong", "an kieng", "khong duong"))
                sugar_free_lines = [
                    f for f in (decision.verified_facts or [])
                    if any(k in strip_vietnamese_accents(f).lower() for k in ("dt-ykd70", "khong duong"))
                    and ("đ" in f or "SKU:" in f)
                ]
                if is_product_consult_q and (sugar_free_lines or decision.controlled_fallback_reply):
                    if is_sugar_free_q and sugar_free_lines:
                        prod_summary = "; ".join(sugar_free_lines[:4])
                        fallback_text = (
                            f"Dạ với người già bị tiểu đường hoặc ăn kiêng đường, anh/chị có thể tham khảo dòng không đường đã xác minh của {BRAND_DISPLAY_NAME}: "
                            f"{prod_summary}. "
                            "Lưu ý: sản phẩm là thực phẩm dinh dưỡng, không phải là thuốc và không có tác dụng chữa bệnh hay thay thế thuốc điều trị; "
                            "chỉ số đường huyết (GI) hiện đang chuẩn hóa nên anh/chị vui lòng tham khảo ý kiến bác sĩ hoặc chuyên gia y tế trước khi sử dụng thường xuyên ạ."
                        )
                    else:
                        prod_summary = decision.controlled_fallback_reply.strip()
                        fallback_text = (
                            f"{prod_summary} "
                            "Lưu ý: các sản phẩm yến là thực phẩm bổ sung dinh dưỡng, không phải là thuốc và không có tác dụng chữa bệnh hay thay thế thuốc điều trị; "
                            "với người mới xuất viện hoặc đang có bệnh lý nền, anh/chị nên tham khảo ý kiến bác sĩ trước khi sử dụng nhé ạ."
                        )
                else:
                    fallback_text = (
                        f"Dạ các sản phẩm của {BRAND_DISPLAY_NAME} là thực phẩm dinh dưỡng, "
                        "không phải là thuốc và không có tác dụng chữa bệnh hay thay thế thuốc điều trị. "
                        "Với các vấn đề sức khỏe hoặc bệnh lý, anh/chị vui lòng tham khảo ý kiến bác sĩ hoặc chuyên gia y tế ạ."
                    )
            elif "UNVERIFIED_RETURN_EXCEPTION" in violations:
                fallback_text = (
                    f"Dạ theo chính sách đổi trả của {BRAND_DISPLAY_NAME}, yêu cầu đổi mới/hoàn tiền cần gửi "
                    "Video Unboxing (quay rõ mã vận đơn, tem niêm phong và tình trạng sản phẩm khi khui) "
                    "đến Hotline/Zalo CSKH trong vòng 48 giờ kể từ khi nhận hàng. "
                    "Em không thể tự ý duyệt ngoại lệ đối với trường hợp thiếu Video Unboxing 48h, quá hạn, "
                    "lỗi phát sinh do phía khách hàng hoặc yêu cầu ưu tiên VIP ạ. "
                    "Em xin phép chuyển thông tin để bộ phận CSKH (Hotline 0258.222.6999 / PKD 0833.41.6868, "
                    "Email info@dtvietnam.com) kiểm tra và phản hồi trực tiếp cho anh/chị nhé ạ."
                )
            elif (
                ("UNVERIFIED_PROMOTION" in violations or "UNVERIFIED_DISCOUNT_PCT" in violations)
                and any(
                    k in strip_vietnamese_accents(query or "").lower()
                    for k in ("dai ly", "chiet khau", "map", "nha phan phoi", "lay si")
                )
            ):
                fallback_text = cls.build_intent_aware_fallback(
                    intents=("payment_legal_b2b",),
                    decision=decision,
                    query=query,
                )
            elif "UNVERIFIED_DISCOUNT_PCT" in violations:
                pol = load_policy_rules()
                fallback_text = (
                    f"Dạ {BRAND_DISPLAY_NAME} xin phép chưa thể tự ý giảm giá hay áp dụng mức chiết khấu riêng "
                    "ngoài chương trình khuyến mãi chính thức của công ty ạ. "
                    f"Nếu anh/chị cần kiểm tra CTKM hiện hành hoặc báo giá số lượng lớn, anh/chị liên hệ PKD {pol.sales_hotline} "
                    "hoặc nhắn em sản phẩm và số lượng mong muốn để em tư vấn phù hợp nhé ạ."
                )
            else:
                fallback_text = cls._build_safe_fallback(decision, query=query)
            return GuardrailResult(
                is_safe=False,
                final_reply=fallback_text,
                violation_codes=tuple(violations),
                reasons=tuple(reasons),
                fallback_used=True,
                repaired=False,
            )

        repaired_text, label_fixed = cls._normalize_contact_labels(text)
        repaired_text, fs_fixed = cls._repair_freeship_contradiction(repaired_text, decision, query=query)
        repair_note = cls._build_conflict_repair_note(repaired_text, decision)
        repair_reasons: list[str] = []
        if label_fixed:
            repair_reasons.append("normalized_pkd_hotline_label")
        if fs_fixed:
            repair_reasons.append("repaired_freeship_math_contradiction")
        if repair_note:
            repaired_text = f"{repaired_text}\n\n{repair_note}"
            repair_reasons.append("appended_source_conflict_disclaimer")
        if repair_reasons:
            return GuardrailResult(
                is_safe=True,
                final_reply=repaired_text,
                violation_codes=(),
                reasons=tuple(repair_reasons),
                fallback_used=False,
                repaired=True,
            )

        return GuardrailResult(
            is_safe=True,
            final_reply=text,
            violation_codes=(),
            reasons=(),
            fallback_used=False,
            repaired=False,
        )
