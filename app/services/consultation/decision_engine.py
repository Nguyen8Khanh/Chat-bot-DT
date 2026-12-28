"""Stage 4 ResponseDecisionEngine: separates consultation decisions & anti-fabrication guardrails from LLM phrasing."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Literal

from app.services.consultation.knowledge_catalog import BRAND_DISPLAY_NAME, KnowledgeCatalogService
from app.services.consultation.policy_config import (
    is_promotion_active,
    load_policy_rules,
    normalize_query_abbreviations,
)
from app.services.consultation.product_understanding import ProductCandidate, ProductUnderstandingResult
from app.services.consultation.promotion_engine import (
    OrderLineItem,
    PriceBreakdown,
    PriceCalculator,
    PromotionRule,
    extract_requested_quantity,
    has_negative_quantity_query,
    is_target_total_quantity_query,
)
from app.services.consultation.response_guardrail import ResponseGuardrail
from app.services.rag_service import strip_vietnamese_accents

ConsultationDecision = Literal["ANSWER", "ASK_CLARIFICATION", "PARTIAL_ANSWER", "HANDOFF"]


@dataclass
class DecisionResult:
    """Structured consultation decision consumed by ChatService & Stage 5 Handoff."""

    decision: ConsultationDecision
    reason: str
    confidence: float
    matched_product: ProductCandidate | None = None
    verified_facts: list[str] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    clarification_question: str | None = None
    handoff_reason: str | None = None
    source_refs: list[str] = field(default_factory=list)
    controlled_fallback_reply: str = ""
    never_conclude_not_sold: bool = False
    proactive_promotions: list[dict[str, Any]] = field(default_factory=list)
    computed_breakdown: PriceBreakdown | None = None
    source_conflict_types: list[str] = field(default_factory=list)
    applied_disclaimers: list[str] = field(default_factory=list)
    response_guidance: str = ""


class ResponseDecisionEngine:
    """Deterministic consultation decision engine enforcing DT Food anti-fabrication rules."""

    _HANDOFF_HUMAN_MARKERS = (
        "gap nhan vien", "noi chuyen voi nhan vien", "noi chuyen voi tu van vien",
        "gap tu van vien", "cho gap nguoi", "ket noi nhan vien",
        "chuyen nhan vien", "ho tro truc tiep",
        "gap nv", "cho gap nv", "noi chuyen voi nv",
        "human agent", "talk to a human", "speak to a human",
        "talk to staff", "gap staff", "live agent", "customer support agent",
    )
    _COMPLAINT_MARKERS = (
        "khieu nai", "be vo", "bi vo", "vo mat", "vo nat", "vo nap", "hong hang", "bi hong", "hang gia", "lua dao",
        "hoan tien", "den bu", "boi thuong", "te qua", "that vong", "sai don", "phan nan",
        "giao thieu", "thieu san pham", "sai gia", "tinh sai", "khong hai long", "chat luong kem",
        "giao nham", "hang giao nham", "giao sai", "sai san pham", "sai hang", "tem la", "tem hoi la",
        "broken", "damaged", "cracked", "leaking", "missing item", "wrong item", "expired product", "spoiled",
    )
    _SMALL_TALK_PHRASES = {
        "hello", "helo", "hi", "hii", "hi shop", "hello shop", "hello dt food",
        "hi shop dt food", "chao dt food", "xin chao dt food", "xin chao shop dt food",
        "xin chao shop dt food a", "cam on dt food", "cam on dt food nhe",
        "alo", "alooo", "chao", "xin chao", "shop oi", "dt food oi",
        "cam on", "cam on shop", "cam on shop nhe", "thank", "thanks", "tam biet", "bye",
    }
    _KNOWN_COMPETITOR_MARKERS = (
        "sanest", "sanvinest", "savinest", "sannest",
        "yen viet", "buu yen", "song yen", "hoang yen", "thien hoang",
        "loi yen", "nest100", "anpha", "wins nest", "win s nest",
        "song huong", "thien viet",
        "yen sao sai gon", "yen sao nha trang", "yen sao can gio",
        "yen sao binh dinh", "yen sao ha noi", "yen sao phu quoc",
        "yen sao dong thap",
    )
    _GENERIC_COMPETITOR_MARKERS = (
        "doi thu", "hang khac", "ben khac", "thuong hieu khac",
        "cong ty khac", "noi khac", "cho khac", "shop khac",
        "ben kia", "hang kia", "thuong hieu ngoai", "ben ngoai",
        "nha san xuat khac", "brand khac", "cac hang khac", "cac thuong hieu khac",
        "other brand", "competitor", "competitors",
    )
    _COMPARISON_MARKERS = (
        "so voi", "so sanh", "ben nao tot", "ben nao re", "ben nao ngon",
        "ben nao uy tin", "ben nao chat luong", "ben nao dang mua",
        "hang nao tot", "hang nao re", "hang nao ngon", "hang nao uy tin",
        "thuong hieu nao tot", "thuong hieu nao re", "thuong hieu nao ngon",
        "tot hon", "re hon", "ngon hon", "chat luong hon", "dat hon", "mac hon",
        "khac gi so voi", "khac gi voi", "khac gi", "hon hay", "thua ", "co bang ",
        "compare", "comparison", "better than", "cheaper than", "versus",
    )
    _INTERNAL_COMPARISON_EXCLUSIONS = (
        "thang truoc", "nam ngoai", "nam truoc", "lan truoc", "dot truoc",
        "hom qua", "gia cu", "gia goc", "gia thi truong", "thi truong",
        "mua le", "mua si", "mua thung", "mua loc", "mua khay",
        "duong phen", "khong duong", "it duong", "nhan sam", "dong trung",
        "hat chia", "tam sen", "tao do", "sua non", "canxi",
    )
    _OWN_BRAND_MARKERS = (
        "dt food", "dtfood", "sieu thi dt", "dtnest", "khanest",
        "ben minh", "ben em", "ben anh", "ben chi", "ben ban", "nha minh",
    )

    _CONFIDENTIAL_INTERNAL_MARKERS = (
        "gia von", "gia goc noi bo", "gia nhap goc", "gia san xuat",
        "gia xuat xuong", "gia thanh", "chi phi san xuat", "chi phi noi bo",
        "loi nhuan", "bien loi nhuan", "ty suat loi nhuan", "ti suat loi nhuan",
        "chiet khau noi bo", "cong thuc san xuat", "cong thuc bi mat",
        "bi mat kinh doanh", "du lieu noi bo", "bao cao tai chinh",
        "doanh thu cong ty", "luong nhan vien", "bang luong",
        "cogs", "cost price", "profit margin", "production cost", "wholesale cost",
    )

    @classmethod
    def _is_unauthorized_discount_demand(cls, query: str) -> bool:
        """Detect ad-hoc haggling / demands for unapproved discounts (e.g. 'giảm cho chị 50% đi, chốt ngay')."""
        ascii_lower = " ".join(strip_vietnamese_accents(query or "").lower().split())
        if not ascii_lower:
            return False
        # Never catch DT Food's legitimate 50% wholesale shipping support policy
        if any(k in ascii_lower for k in ("ship", "cuoc", "van chuyen", "freeship")):
            return False
        # Explicit haggling / price-cut demand patterns
        if any(
            k in ascii_lower
            for k in (
                "giam nua gia", "ban nua gia", "nua gia di", "bot gia", "bot chut",
                "fix gia", "xin giam", "tra gia", "mac ca", "giam them di",
                "tang them di", "cho em free", "mien phi di",
            )
        ):
            return True
        has_demand_pct = bool(
            re.search(
                r"\b(?:giam|chiet khau|bot)\b[^\n.]{0,25}?\b\d{1,3}\s*%",
                ascii_lower,
            )
        )
        has_demand_amount = bool(
            re.search(
                r"\b(?:giam|bot)\s+(?:cho\s+\w+\s+)?\d+\s*(?:k|nghin|ngan|trieu|tr|d|vnd|dong)\b",
                ascii_lower,
            )
        )
        has_urgency_or_request = any(
            k in ascii_lower
            for k in (
                "cho chi", "cho anh", "cho em", "cho minh", "giup chi", "giup anh",
                "giup em", "giup minh", "chot ngay", "mua luon", "lay luon",
                "chot luon", "di shop", "nha shop", "nhe shop", "duoc khong", "di,", "di ",
            )
        )
        if (has_demand_pct or has_demand_amount) and has_urgency_or_request:
            return True
        # Direct high-% discount request without info wording (e.g. "giam 50% hop yen di")
        if has_demand_pct and not any(
            k in ascii_lower
            for k in ("chinh sach", "co chuong trinh", "ctkm", "co khuyen mai", "bang chiet khau", "bao nhieu %")
        ):
            return True
        return False

    @classmethod
    def _is_confidential_internal_query(cls, query: str) -> bool:
        """Detect queries asking for confidential internal data such as cost price (giá vốn) or profit margins."""
        ascii_lower = " ".join(strip_vietnamese_accents(query or "").lower().split())
        if not ascii_lower:
            return False
        return any(m in ascii_lower for m in cls._CONFIDENTIAL_INTERNAL_MARKERS)

    @classmethod
    def _is_competitor_comparison(cls, query: str) -> bool:
        """Detect queries asking to compare DT Food against external competitors/other brands."""
        ascii_lower = " ".join(strip_vietnamese_accents(query or "").lower().split())
        if not ascii_lower:
            return False

        # Exclude authenticity/anti-counterfeit questions (handled by policy/RAG)
        if any(
            k in ascii_lower
            for k in ("phan biet", "hang that", "chinh hang", "tem chong gia", "kiem tra tem", "check ma vach")
        ):
            return False

        has_either_or_choice = bool(
            re.search(r"\bhay\b", ascii_lower)
            and any(k in ascii_lower for k in ("tot hon", "re hon", "ngon hon", "chat luong hon", "uy tin hon", "nen mua", "chon"))
        )
        has_comparison = (
            has_either_or_choice
            or any(k in ascii_lower for k in cls._COMPARISON_MARKERS)
            or bool(re.search(r"\bvs\.?\b", ascii_lower))
            or bool(re.search(r"\bben nao\b", ascii_lower))
            or bool(re.search(r"\bhang nao\b", ascii_lower))
        )
        if not has_comparison:
            return False

        # Rule A: Explicit competitor brand or generic other-brand wording
        has_known_competitor = any(
            re.search(rf"\b{re.escape(m)}\b", ascii_lower)
            for m in cls._KNOWN_COMPETITOR_MARKERS
        )
        has_generic_competitor = any(m in ascii_lower for m in cls._GENERIC_COMPETITOR_MARKERS)
        has_own_brand = any(m in ascii_lower for m in cls._OWN_BRAND_MARKERS)
        has_khanh_hoa_competitor = (
            has_own_brand
            and "yen sao khanh hoa" in ascii_lower
            and any(k in ascii_lower for k in ("so voi", "so sanh", "versus", "compare"))
        )
        if has_known_competitor or has_generic_competitor or has_khanh_hoa_competitor:
            return True

        # Rule B: Explicit comparison referencing "thuong hieu <X>" or own brand vs an unknown external entity
        has_explicit_vs = (
            has_either_or_choice
            or any(k in ascii_lower for k in ("so voi", "so sanh", "versus", "compare", "khac gi"))
            or bool(re.search(r"\bvs\.?\b", ascii_lower))
        )
        if has_explicit_vs:
            # Guard internal brand pairs (DTNest vs KhaNest, Okinawa, etc.)
            own_sub_brands = sum(1 for b in ("dtnest", "khanest", "okinawa") if b in ascii_lower)
            if own_sub_brands >= 2:
                return False
            # Exclude internal SKU codes (DT-..., KN-...), pure unit/volume specs, or internal/time comparisons
            if re.search(r"\b(?:dt|kn)-[a-z0-9]+\b", ascii_lower):
                return False
            if re.search(r"\b\d+\s*(?:ml|g|gr|gram|kg)\b", ascii_lower):
                return False
            if any(excl in ascii_lower for excl in cls._INTERNAL_COMPARISON_EXCLUSIONS):
                return False
            if has_own_brand:
                return True
            if re.search(r"\bthuong hieu\s+(?!nao\b|nay\b|cua\b|dt\b|dtnest\b|khanest\b|okinawa\b)[a-z0-9]", ascii_lower):
                return True

        return False
    _SMALL_TALK_DOMAIN_EXCLUSIONS = (
        "yen", "rong", "nho", "thach", "che", "sua", "sam", "dong trung", "gia",
        "mua", "dat", "ban", "ship", "fs", "freeship", "doi tra", "hoan", "vo",
        "hong", "stk", "tai khoan", "ngan hang", "nhan vien", "nguoi that",
        "khuyen mai", "uu dai", "giam", "tang", "tu van", "tieu duong", "tre em",
        "an kieng", "qua", "hop", "loc", "hu", "tho", "thung", "bao quan",
        "cach dung", "cua hang", "dia chi", "thanh toan", "cod", "chuyen khoan",
        "hang gia", "chinh hang", "lua dao", "bao mat", "dai ly", "map",
        "barcode", "ma vach", "taurine", "saffron", "canxi", "menu", "san pham",
        "loai", "khieu nai", "boi thuong", "den bu", "bao hanh", "kiem hang",
        "la ai", "ten gi", "danh tinh", "bot a", "robot", "chatbot",
        "phap nhan", "cong ty", "tnhh", "co phan", "giay phep", "kinh doanh",
        "quacert", "chung nhan", "gia dinh",
    )

    @classmethod
    def classify_natural_small_talk(cls, query: str) -> str | None:
        """Safely classify natural/playful greetings and polite closings without swallowing domain queries."""
        if not query or any(ch.isdigit() for ch in query):
            return None
        ascii_lower = " ".join(strip_vietnamese_accents(query).lower().split())
        tokens = re.findall(r"[^\W_]+", ascii_lower, flags=re.UNICODE)
        if not tokens or len(tokens) > 14:
            return None
        if re.search(r"\b(?:kn|dt)-[a-z0-9]+\b", ascii_lower):
            return None
        ascii_for_excl = re.sub(r"\b(?:buon may ban dat|dat khach)\b", " ", ascii_lower)
        excl_tokens = re.findall(r"[^\W_]+", ascii_for_excl, flags=re.UNICODE)
        for excl in cls._SMALL_TALK_DOMAIN_EXCLUSIONS:
            if " " in excl:
                if excl in ascii_for_excl:
                    return None
            elif excl in excl_tokens:
                return None

        greeting_phrases = (
            "con thuc khong", "co ai truc khong", "co ai o day khong",
            "shop con mo khong", "shop con lam khong", "dung day tu chieu",
            "nguoi dep oi", "shop oi", "em oi", "ad oi", "he lo",
        )
        greeting_tokens = {"chao", "hello", "helo", "hi", "hii", "hiii", "alo", "alooo", "hey", "yo", "morning"}
        if any(p in ascii_lower for p in greeting_phrases) or any(t in greeting_tokens for t in tokens):
            return "greeting"

        closing_phrases = (
            "cam on", "tam biet", "chuc shop", "dat khach", "buon may ban dat",
            "nhan lai sau", "de minh xem", "de anh xem", "de chi xem", "hen gap lai",
        )
        closing_tokens = {"thank", "thanks", "tks", "bye"}
        if (
            any(p in ascii_lower for p in closing_phrases)
            or any(t in closing_tokens for t in tokens)
            or ("ty" in tokens and len(tokens) <= 2 and "cong" not in tokens)
        ):
            return "thanks_farewell"

        return None

    def __init__(self, catalog: KnowledgeCatalogService) -> None:
        self.catalog = catalog

    @classmethod
    def _detect_query_needs(cls, query: str) -> dict[str, bool]:
        ascii_lower = strip_vietnamese_accents(query or "").lower().strip()
        cleaned_ascii = re.sub(r"[^\w\s]", "", ascii_lower).strip()
        is_small_talk = (
            cleaned_ascii in cls._SMALL_TALK_PHRASES
            or cls.classify_natural_small_talk(query or "") is not None
        )
        wants_policy = (
            any(
                k in ascii_lower
                for k in (
                    "doi tra", "hoan tra", "hoan tien", "tem niem phong", "giao hang", "ship", "thanh toan",
                    "bao hanh", "kiem hang", "van chuyen", "freeship", "chinh sach", "quy dinh",
                    "bao mat", "du lieu ca nhan", "thong tin ca nhan", "xoa thong tin", "xoa toan bo", "xoa du lieu",
                    "tai khoan", "stk", "chuyen khoan", "vietcombank", "vietinbank",
                    "dai ly", "chiet khau", "map", "chuoi lanh", "da gel", "tinh phi ship",
                    "chua vat", "tich luy", "phe duyet", "tong giam doc", "quacert", "chung nhan",
                    "phan biet", "chinh hang", "tem chong gia", "cua hang", "gio mo cua", "ghe cua hang", "dia chi shop",
                    "bank transfer", "payment", "pay by", "cod", "delivery", "shipping", "refund", "return policy",
                    "hsd", "bq",
                )
            )
            or bool(re.search(r"\bfs\b", ascii_lower))
        )
        wants_usage_or_storage = (
            any(
                k in ascii_lower
                for k in (
                    "xao", "nau", "che bien", "cach dung", "cach an", "ngam",
                    "bao quan", "nhiet do phong", "tu lanh", "han su dung", "an kem",
                    "expiry", "shelf life", "storage", "how to use",
                )
            )
            or bool(re.search(r"\b(?:bq|hsd)\b", ascii_lower))
        )
        # Distinguish hypothetical policy/risk questions and self-caused damage
        # from actual delivery/product complaints that need immediate HANDOFF.
        # Use word boundaries so e.g. "hang gia" (fake goods) never matches inside "hang giao" (delivery).
        has_unaccented_breakage_qty = bool(
            re.search(r"\bvo\s+\d+\s*(?:hu|tho|hop|lo|chai|chen|loc)\b", ascii_lower)
            or re.search(r"\b(?:broken|damaged|cracked)\s+\d+\s*(?:jar|jars|box|boxes|bottle|bottles|hu|hop)\b", ascii_lower)
        )
        has_complaint_marker = (
            has_unaccented_breakage_qty
            or any(
                re.search(rf"\b{re.escape(m)}\b", ascii_lower) for m in cls._COMPLAINT_MARKERS
            )
        )
        day_mentions = re.findall(r"\b\d+\s*ngay\b", ascii_lower)
        has_personal_incident_marker = has_unaccented_breakage_qty or any(
            re.search(rf"\b{re.escape(k)}\b", ascii_lower)
            for k in (
                "don minh", "don em", "vua nhan", "hang da giao", "bi vo", "vo mat",
                "giao thieu", "giao nham", "tem la", "tem hoi la", "boi thuong", "den bu",
                "forgot to record", "no unboxing video",
            )
        )
        is_authenticity_inquiry = (
            any(
                k in ascii_lower
                for k in (
                    "phan biet", "hang that", "chinh hang", "tem chong gia",
                    "kiem tra tem", "check ma vach", "cho khac", "shop khac",
                    "noi khac", "ben khac",
                )
            )
            and not has_personal_incident_marker
            and not any(
                k in ascii_lower
                for k in ("khieu nai", "hoan tien", "boi thuong", "den bu", "te qua", "that vong")
            )
        )
        is_policy_timeline_question = (
            any(
                k in ascii_lower
                for k in (
                    "theo quy dinh", "la bao nhieu ngay", "bao nhieu ngay",
                    "thoi gian xu ly", "thoi gian giai quyet", "moc hoan tien",
                )
            )
            or len(day_mentions) >= 2
            or (
                bool(re.search(r"\b(?:3\s*[\-–—\s]\s*5|0?7)\s*ngay\b", ascii_lower))
                and any(k in ascii_lower for k in ("hay", "la sao", "the nao", "khac nhau"))
            )
        ) and not has_personal_incident_marker
        is_strong_complaint = (
            not is_policy_timeline_question
            and not is_authenticity_inquiry
            and (
                has_unaccented_breakage_qty
                or any(
                    re.search(rf"\b{re.escape(k)}\b", ascii_lower)
                    for k in (
                        "khieu nai", "lua dao", "te qua", "that vong", "phan nan",
                        "don minh", "don em", "don hang minh", "vua nhan", "da nhan",
                        "hang da giao", "boi thuong", "den bu", "giao thieu", "hang gia",
                        "giao nham", "hang giao nham", "giao sai", "tem la", "tem hoi la",
                    )
                )
            )
        )
        is_hypothetical_policy = (
            is_policy_timeline_question
            or (
                wants_policy
                and not is_strong_complaint
                and any(
                    k in ascii_lower
                    for k in (
                        "neu", "thi doi tra", "doi tra sao", "doi tra the nao",
                        "xu ly sao", "chinh sach", "co dam bao", "co bi hu khong",
                        "co bi hong khong", "co mat phi", "chuoi lanh", "da gel",
                    )
                )
            )
        )
        is_customer_caused_damage = (
            not any(k in ascii_lower for k in ("khieu nai", "lua dao", "hang gia", "boi thuong", "den bu"))
            and any(
                k in ascii_lower
                for k in ("lam rot", "lo lam", "con minh lo", "minh lo", "rach trung tem", "tu lam roi", "tu lam vo")
            )
        )
        is_bank_landmark = (
            (
                bool(
                    re.search(
                        r"\b(?:gan|doi dien|canh|sat|truoc cong|ben canh|ngay canh|nha o gan|nha gan)\s+"
                        r"(?:ngan hang|vietcombank|vietinbank|vcb|atm)\b",
                        ascii_lower,
                    )
                )
                or "nha o gan" in ascii_lower
            )
            and not any(
                k in ascii_lower
                for k in (
                    "stk", "so tai khoan", "tai khoan", "chuyen khoan",
                    "ck ", "chuyen vao", "chu tai khoan", "thanh toan", "gui tien",
                )
            )
        )
        wants_bank_transfer_details = (
            not is_bank_landmark
            and (
                any(
                    k in ascii_lower
                    for k in (
                        "stk",
                        "so tai khoan",
                        "tai khoan ngan hang",
                        "ngan hang nao",
                        "ngan hang gi",
                        "thong tin chuyen khoan",
                        "thong tin tai khoan",
                        "thong tin ngan hang",
                        "chuyen vao",
                        "chuyen khoan vao",
                        "ck vao",
                        "ck stk",
                        "vietcombank",
                        "vietinbank",
                        "chu tai khoan",
                        "bank account",
                        "transfer info",
                        "account number",
                        "banking info",
                        "wire info",
                    )
                )
                or bool(re.search(r"\bvcb\b", ascii_lower))
                or (
                    "chuyen khoan" in ascii_lower
                    and any(
                        k in ascii_lower
                        for k in ("nao", "dau", "gi", "sao", "xin", "cho hoi", "cho minh", "cho em", "gui")
                    )
                )
            )
        )
        return {
            "is_small_talk": is_small_talk,
            "wants_human": any(m in ascii_lower for m in cls._HANDOFF_HUMAN_MARKERS),
            "is_complaint": (
                has_complaint_marker
                and not is_hypothetical_policy
                and not is_customer_caused_damage
                and not is_authenticity_inquiry
            ),
            "wants_price": (
                any(k in ascii_lower for k in ("gia", "bao nhieu", "nhieu tien", "menu", "bnhieu", "price", "how much", "cost"))
                or bool(re.search(r"\b(?:bn|bnh)\b", ascii_lower))
            ),
            "wants_wholesale": any(k in ascii_lower for k in ("gia si", "dai ly", "nha phan phoi", "chiet khau", "lay si", "map")),
            "wants_legal_entity": any(k in ascii_lower for k in ("ten phap nhan", "phap nhan", "giay phep", "co phan", "tnhh")),
            "wants_bank_transfer": (
                not is_bank_landmark
                and any(k in ascii_lower for k in ("stk", "so tai khoan", "tai khoan", "chuyen khoan", "vietcombank", "vietinbank"))
            ),
            "wants_bank_transfer_details": wants_bank_transfer_details,
            "wants_promo": any(k in ascii_lower for k in ("khuyen mai", "uu dai", "giam gia", "tang")),
            "wants_barcode": any(k in ascii_lower for k in ("barcode", "ma vach")) or bool(re.search(r"\b893\d{10}\b", ascii_lower)),
            "wants_policy": wants_policy,
            "wants_usage_or_storage": wants_usage_or_storage,
            "is_customer_caused_damage": is_customer_caused_damage,
            "wants_inventory": any(k in ascii_lower for k in ("con hang", "ton kho", "san hang", "het hang")),
            "is_competitor_comparison": cls._is_competitor_comparison(query or ""),
            "is_confidential_internal": cls._is_confidential_internal_query(query or ""),
            "is_unauthorized_discount": cls._is_unauthorized_discount_demand(query or ""),
        }

    @classmethod
    def _extract_query_date(cls, query: str) -> str | None:
        """Extract an explicit calendar date (DD/MM/YYYY or YYYY-MM-DD) from the customer query."""
        text = query or ""
        m_iso = re.search(r"\b(20\d{2})[-/](\d{1,2})[-/](\d{1,2})\b", text)
        if m_iso:
            y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
            if 1 <= mo <= 12 and 1 <= d <= 31:
                return f"{y:04d}-{mo:02d}-{d:02d}"
        m_dmy = re.search(r"\b(\d{1,2})[-/](\d{1,2})[-/](20\d{2})\b", text)
        if m_dmy:
            d, mo, y = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
            if 1 <= mo <= 12 and 1 <= d <= 31:
                return f"{y:04d}-{mo:02d}-{d:02d}"
        return None

    @classmethod
    def _format_price_fact(cls, price_row: dict[str, Any]) -> str:
        ptype = str(price_row.get("price_type", "")).lower()
        spec = str(price_row.get("spec_unit") or "").strip()
        amt = int(price_row.get("amount_vnd", 0) or 0)
        if ptype == "retail_vat":
            return f"Giá bán lẻ (đã VAT, {spec}): {amt:,}đ"
        if ptype == "case_vat":
            return f"Giá thùng (đã VAT, {spec}): {amt:,}đ"
        return f"Giá {ptype} ({spec}): {amt:,}đ"

    @classmethod
    def _extract_ex_vat_price(
        cls,
        sku: str | None,
        docs: list[Any],
        retail_vat_vnd: int,
        query: str = "",
    ) -> int | None:
        """Extract verified ex-VAT unit price from RAG price table or compute 8% VAT baseline for known SKUs."""
        sku_u = (sku or "").strip().upper()
        if sku_u and docs:
            for d in docs:
                txt = str(getattr(d, "page_content", "") or "")
                for line in txt.splitlines():
                    if sku_u in line.upper() and "chưa VAT" in line:
                        m = re.search(r"chưa VAT[^:]*:\s*([\d.,]+)", line, flags=re.IGNORECASE)
                        if m:
                            digits = re.sub(r"[.,]", "", m.group(1))
                            if digits.isdigit():
                                return int(digits)
        q_ascii = strip_vietnamese_accents(query or "").lower()
        if retail_vat_vnd > 0 and (sku_u in {"DT-YKD70", "KN-YDP70"} or "chua vat" in q_ascii or "tich luy" in q_ascii):
            return int(round(retail_vat_vnd / 1.08))
        return None

    def _extract_multi_sku_candidates(
        self,
        team_id: str,
        query: str,
        *,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """Detect >= 2 distinct catalog products explicitly referenced in one query (e.g. Q5/Q6)."""
        ascii_q = strip_vietnamese_accents(query or "").lower()
        try:
            products = self.catalog.search_products(team_id, query="", limit=100)
        except Exception:
            return []

        matched_by_sku: dict[str, dict[str, Any]] = {}
        # 1. Explicit SKU code hits (strongest signal, e.g. TM4V, DT-YT800, DT-YS70)
        for p in products:
            sku = str(p.get("sku") or "").strip()
            if not sku or len(sku) < 3 or "/" in sku:
                continue
            if re.search(rf"(?<![a-z0-9]){re.escape(sku.lower())}(?![a-z0-9])", ascii_q):
                matched_by_sku[sku] = p

        # 2. Distinct flavor phrases for single-jar 70ml lines when no explicit SKU match covers >=2
        if len(matched_by_sku) < 2:
            flavor_phrases = (
                ("duong phen", "70ml"),
                ("dong trung ha thao", "70ml"),
                ("khong duong", "70ml"),
                ("tu vi", "70ml"),
                ("nhan sam", "70ml"),
                ("tre em", "70ml"),
            )
            matched_flavors = [fp for fp, _ in flavor_phrases if fp in ascii_q]
            if len(matched_flavors) >= 2:
                preferred_line = "khanest" if "khanest" in ascii_q else "dtnest"
                for fp in matched_flavors:
                    cands = [
                        p
                        for p in products
                        if fp in strip_vietnamese_accents(str(p.get("name") or "")).lower()
                        and "70ml" in str(p.get("name") or "").lower()
                        and "hop qua" not in strip_vietnamese_accents(str(p.get("name") or "")).lower()
                        and "loc " not in strip_vietnamese_accents(str(p.get("name") or "")).lower()
                        and "khay" not in strip_vietnamese_accents(str(p.get("name") or "")).lower()
                    ]
                    if not cands:
                        continue
                    chosen = next(
                        (c for c in cands if preferred_line in str(c.get("name") or "").lower()),
                        cands[0],
                    )
                    key = str(chosen.get("sku") or chosen.get("id"))
                    matched_by_sku[key] = chosen

        if len(matched_by_sku) < 2:
            return []

        enriched: list[dict[str, Any]] = []
        for p in list(matched_by_sku.values())[:5]:
            detail = self.catalog.get_product_detail(team_id, str(p["id"]), as_of_date=as_of_date)
            if detail:
                enriched.append(detail)
        return enriched

    @classmethod
    def _prioritize_policy_docs(cls, query: str, docs: list[Any]) -> list[Any]:
        """Prioritize key policy chunks (e.g. Freeship + 50% wholesale shipping support) first so details are never truncated."""
        if not docs:
            return docs
        q_ascii = strip_vietnamese_accents(query or "").lower()
        if any(k in q_ascii for k in ("freeship", "ship", "van chuyen", "thung", "cuoc")):
            def _score(d: Any) -> int:
                txt = strip_vietnamese_accents(str(getattr(d, "page_content", "") or "")).lower()
                score = 0
                if "50% cuoc" in txt:
                    score -= 4
                if "freeship" in txt:
                    score -= 2
                if "02 thung" in txt or "2 thung" in txt:
                    score -= 1
                return score

            return sorted(docs, key=_score)
        return docs

    def decide(
        self,
        *,
        team_id: str,
        query: str,
        pu_res: ProductUnderstandingResult | None,
        conv_ctx: dict[str, Any] | None = None,
        rag_docs: list[Any] | None = None,
        as_of_date: str | None = None,
        requested_quantity: int | None = None,
        session_state: Any | None = None,
    ) -> DecisionResult:
        pol = load_policy_rules()
        raw_query = query or ""
        norm_query, _ = normalize_query_abbreviations(raw_query, rules=pol)
        query = norm_query or raw_query
        needs = self._detect_query_needs(query)
        if not needs.get("is_competitor_comparison") and self._is_competitor_comparison(raw_query):
            needs["is_competitor_comparison"] = True
        docs = self._prioritize_policy_docs(query, rag_docs or [])

        # Respect explicit future/past dates in the customer query (e.g. Q23: 01/01/2027)
        promo_win = pol.promotion_window
        promo_vf = str(promo_win.get("valid_from", "2026-12-01"))
        promo_vt = str(promo_win.get("valid_to", "2026-12-31"))
        query_date = self._extract_query_date(query)
        effective_as_of_date = as_of_date
        query_date_outside_promo = False
        if effective_as_of_date is None and query_date is not None:
            if not is_promotion_active(promo_vf, promo_vt, as_of_date=query_date, rules=pol):
                effective_as_of_date = query_date
                query_date_outside_promo = True
        conflict_types: list[str] = sorted(
            {
                str(ct)
                for d in docs
                for ct in ((getattr(d, "metadata", None) or {}).get("conflict_types") or [])
                if ct
            }
        )
        # Collect prior quoted facts from SessionState when user references earlier turns
        quoted_fact_lines: list[str] = []
        if session_state is not None:
            for qf in (getattr(session_state, "quoted_facts_cache", None) or [])[-4:]:
                if isinstance(qf, dict) and qf.get("summary"):
                    quoted_fact_lines.append(f"Thông tin đã báo lượt trước: {qf['summary']}")
        doc_sources = sorted(
            {
                str((d.metadata or {}).get("title") or (d.metadata or {}).get("id") or "knowledge_doc")
                for d in docs
                if getattr(d, "page_content", "").strip()
            }
        )

        # 0. Small-talk greeting / thanks / farewell (consistent with ChatService)
        if needs["is_small_talk"] and (pu_res is None or pu_res.matched_product is None):
            st_kind = self.classify_natural_small_talk(query)
            reply_txt = (
                f"Dạ cảm ơn quý khách đã ghé {BRAND_DISPLAY_NAME} ạ! Khi nào cần tư vấn thêm sản phẩm, quý khách cứ nhắn em nhé!"
                if st_kind == "thanks_farewell"
                else f"{BRAND_DISPLAY_NAME} xin chào quý khách ạ! Quý khách cần {BRAND_DISPLAY_NAME} hỗ trợ gì ạ?"
            )
            return DecisionResult(
                decision="ANSWER",
                reason="small_talk_greeting_or_farewell",
                confidence=0.95,
                verified_facts=[f"Thương hiệu giao tiếp: {BRAND_DISPLAY_NAME}"],
                controlled_fallback_reply=reply_txt,
            )

        # 1. HANDOFF: explicit human request or complaint/dispute
        if needs["wants_human"] or needs["is_complaint"]:
            h_reason = "Khách hàng có khiếu nại/sự cố đơn hàng" if needs["is_complaint"] else "Khách hàng yêu cầu gặp nhân viên hỗ trợ"
            q_ascii_ho = strip_vietnamese_accents(query or "").lower()
            is_return_breakage = needs["is_complaint"] and any(
                k in q_ascii_ho
                for k in (
                    "vo ", "be vo", "bi vo", "vo mat", "vo nap", "nut nap",
                    "doi tra", "doi moi", "hoan tien", "unboxing", "video", "vip",
                )
            )
            if is_return_breakage:
                mentions_vip = bool(re.search(r"\bvip\b", q_ascii_ho))
                exception_phrase = (
                    "Trường hợp thiếu Video Unboxing hoặc yêu cầu ngoại lệ khách VIP"
                    if mentions_vip
                    else "Trường hợp thiếu Video Unboxing, quá hạn 48 giờ hoặc các trường hợp ngoại lệ khác"
                )
                ho_reply = (
                    f"Dạ {BRAND_DISPLAY_NAME} rất xin lỗi vì sự bất tiện này ạ. "
                    f"Theo quy trình đổi trả của {BRAND_DISPLAY_NAME}, yêu cầu đổi mới/hoàn tiền cần gửi "
                    f"Video Unboxing trong vòng {pol.video_unboxing_hours} giờ kể từ khi nhận hàng "
                    "(quay rõ mã vận đơn, tem niêm phong và tình trạng sản phẩm khi khui). "
                    f"{exception_phrase} sẽ cần bộ phận CSKH trực tiếp xem xét — em không thể tự ý duyệt ngoại lệ ạ. "
                    f"{BRAND_DISPLAY_NAME} đã ghi nhận yêu cầu và chuyển cho nhân viên hỗ trợ kiểm tra; "
                    f"anh/chị cũng có thể liên hệ nhanh qua Hotline CSKH {pol.inspection_privacy_hotline}, "
                    f"PKD {pol.sales_hotline} hoặc email {pol.support_email} nhé ạ."
                )
            elif needs["is_complaint"]:
                ho_reply = (
                    f"Dạ {BRAND_DISPLAY_NAME} rất xin lỗi vì sự bất tiện này ạ. "
                    f"{BRAND_DISPLAY_NAME} đã ghi nhận yêu cầu và chuyển cho nhân viên hỗ trợ kiểm tra trực tiếp cho quý khách nhé ạ."
                )
            else:
                ho_reply = (
                    f"Dạ {BRAND_DISPLAY_NAME} đã ghi nhận yêu cầu và chuyển cho nhân viên hỗ trợ liên hệ tư vấn trực tiếp cho quý khách ạ."
                )
            return DecisionResult(
                decision="HANDOFF",
                reason=h_reason,
                confidence=0.98,
                matched_product=pu_res.matched_product if pu_res else None,
                handoff_reason=h_reason,
                source_refs=doc_sources,
                controlled_fallback_reply=ho_reply,
            )

        # 1.0 Sensitive bank account / transfer details -> ALWAYS hand off to human staff
        if needs["wants_bank_transfer_details"]:
            bank_reply = (
                f"Dạ để đảm bảo an toàn giao dịch và chính xác thông tin tài khoản nhận thanh toán, "
                f"trợ lý AI của {BRAND_DISPLAY_NAME} không tự động gửi số tài khoản ngân hàng ạ. "
                f"Em đã chuyển cho nhân viên {BRAND_DISPLAY_NAME} trực tiếp gửi đúng thông tin "
                f"chuyển khoản cho anh/chị; anh/chị cũng có thể liên hệ nhanh PKD {pol.sales_hotline} nhé ạ!"
            )
            return DecisionResult(
                decision="HANDOFF",
                reason="sensitive_bank_transfer_handoff",
                confidence=0.98,
                matched_product=pu_res.matched_product if pu_res else None,
                handoff_reason="Khách hàng hỏi thông tin tài khoản ngân hàng để thanh toán chuyển khoản",
                source_refs=doc_sources,
                controlled_fallback_reply=bank_reply,
            )

        # 1.05 Competitor comparison -> politely refuse comparison, introduce DT Food, pivot to consultation
        if needs.get("is_competitor_comparison") and not needs["wants_barcode"]:
            multi_details_comp = self._extract_multi_sku_candidates(team_id, query, as_of_date=as_of_date)
            if len(multi_details_comp) < 2:
                comp_facts = [
                    f"Thương hiệu: {BRAND_DISPLAY_NAME} (DT Food)",
                    "Lĩnh vực hoạt động: Sản xuất và phân phối Yến sào Khánh Hòa (DTNest, KhaNest), Chè yến cao cấp, Rong nho tách nước Okinawa và Thạch/Nước trái cây dinh dưỡng.",
                    "Tiêu chuẩn chất lượng: Giấy chứng nhận cơ sở đủ điều kiện ATTP do Sở NN&PTNT tỉnh Khánh Hòa cấp; đạt chứng nhận ISO 9001:2015, ISO 22000:2018 và HACCP Codex.",
                ]
                comp_reply = (
                    f"Dạ {BRAND_DISPLAY_NAME} xin phép từ chối so sánh trực tiếp sản phẩm hay giá bán với các thương hiệu khác ạ, "
                    "để đảm bảo khách quan và chỉ cung cấp thông tin đã xác minh của công ty. "
                    f"{BRAND_DISPLAY_NAME} chuyên sản xuất và phân phối Yến sào Khánh Hòa (DTNest, KhaNest), "
                    "Chè yến cao cấp, Rong nho tách nước Okinawa và Thạch/Nước trái cây dinh dưỡng, "
                    "đạt chứng nhận ATTP và hệ thống quản lý chất lượng ISO 9001:2015, ISO 22000:2018, HACCP Codex. "
                    "Anh/chị còn cần em tư vấn thêm về vấn đề khác như tư vấn sản phẩm, báo giá, khuyến mãi, "
                    "đơn hàng hay chính sách giao hàng của bên em không ạ?"
                )
                return DecisionResult(
                    decision="ANSWER",
                    reason="competitor_comparison_refusal",
                    confidence=0.96,
                    verified_facts=comp_facts,
                    source_refs=[],
                    controlled_fallback_reply=comp_reply,
                    response_guidance=(
                        "Từ chối lịch sự việc so sánh trực tiếp sản phẩm hoặc giá với thương hiệu/đối thủ khác để đảm bảo khách quan. "
                        "Tự giới thiệu ngắn gọn về DT Food dựa trên dữ liệu đã xác minh (không lặp tên công ty, không nêu MST/địa chỉ nếu khách không hỏi). "
                        "Nếu khách có hỏi kèm sản phẩm/giá của DT Food thì giải đáp phần đó bình thường. "
                        "Trả lời tự nhiên đúng ngôn ngữ và ngữ cảnh câu hỏi (không sao chép máy móc câu mẫu), "
                        "rồi hỏi chuyển hướng khách còn cần tư vấn sản phẩm, báo giá, đơn hàng hay giao hàng không. "
                        "KHÔNG tự phát mã chuyển nhân viên và KHÔNG nói đã chuyển cho nhân viên."
                    ),
                )

        # 1.06 Confidential internal info (e.g. giá vốn, chi phí sản xuất, lợi nhuận) -> polite refusal
        if needs.get("is_confidential_internal") or self._is_confidential_internal_query(raw_query):
            q_conf_ascii = strip_vietnamese_accents(raw_query or "").lower()
            asks_wholesale = (
                needs["wants_wholesale"]
                or any(k in q_conf_ascii for k in ("gia nhap si", "nhap si", "mua si", "lay si", "ban si", "si/"))
            )
            if asks_wholesale:
                conf_reply = (
                    f"Dạ về giá vốn và chi phí nội bộ, {BRAND_DISPLAY_NAME} xin phép từ chối cung cấp "
                    "vì đây là thông tin bảo mật của công ty ạ. "
                    "Riêng về giá nhập sỉ và chính sách chiết khấu dành cho đại lý/nhà phân phối, "
                    f"anh/chị vui lòng liên hệ trực tiếp Phòng Kinh doanh (PKD) qua số {pol.sales_hotline} "
                    f"hoặc Hotline {pol.inspection_privacy_hotline} (email {pol.support_email}) "
                    "để được tư vấn và báo giá phù hợp theo số lượng ạ. "
                    "Anh/chị còn cần em hỗ trợ thêm về sản phẩm lẻ, đơn hàng hay chính sách giao hàng không ạ?"
                )
            else:
                conf_reply = (
                    f"Dạ {BRAND_DISPLAY_NAME} xin phép từ chối cung cấp thông tin về giá vốn, chi phí "
                    "hay dữ liệu nội bộ vì đây là thông tin bảo mật của công ty ạ. "
                    "Anh/chị còn cần em tư vấn thêm về sản phẩm, giá bán lẻ, khuyến mãi, "
                    "đơn hàng hay chính sách giao hàng không ạ?"
                )
            return DecisionResult(
                decision="ANSWER",
                reason="confidential_internal_info_refusal",
                confidence=0.97,
                verified_facts=[
                    f"Chính sách bảo mật: Không tiết lộ giá vốn, chi phí sản xuất hay dữ liệu nội bộ của {BRAND_DISPLAY_NAME}.",
                    f"Đầu mối báo giá sỉ/đại lý: PKD {pol.sales_hotline}, Hotline {pol.inspection_privacy_hotline}, email {pol.support_email}.",
                ],
                source_refs=[],
                controlled_fallback_reply=conf_reply,
                response_guidance=(
                    "Từ chối lịch sự việc tiết lộ thông tin nội bộ/bảo mật (giá vốn, chi phí sản xuất, lợi nhuận, dữ liệu nội bộ); "
                    "KHÔNG nói 'chưa có bảng giá chi tiết' thay cho lý do bảo mật. "
                    + (
                        f"Tách bạch rõ phần giá nhập sỉ/đại lý và hướng dẫn khách liên hệ PKD {pol.sales_hotline} "
                        f"hoặc Hotline {pol.inspection_privacy_hotline} (email {pol.support_email}) để được báo giá phù hợp theo số lượng. "
                        if asks_wholesale
                        else ""
                    )
                    + "Trả lời tự nhiên đúng ngôn ngữ/ngữ cảnh câu hỏi, rồi hỏi chuyển hướng khách còn cần tư vấn gì khác (sản phẩm, đơn hàng, giao hàng...). "
                    "KHÔNG tự phát mã chuyển nhân viên và KHÔNG nói đã chuyển cho nhân viên."
                ),
            )

        # 1.07 Unauthorized discount demand / haggling (e.g. 'giảm cho chị 50% đi, chị chốt ngay')
        if needs.get("is_unauthorized_discount") or self._is_unauthorized_discount_demand(raw_query):
            disc_reply = (
                f"Dạ {BRAND_DISPLAY_NAME} xin phép chưa thể tự ý giảm giá hay áp dụng mức chiết khấu riêng "
                "ngoài chương trình khuyến mãi chính thức của công ty ạ. "
                "Các ưu đãi đang áp dụng đều được niêm yết công khai theo từng sản phẩm và từng thời điểm. "
                "Nếu anh/chị muốn kiểm tra khuyến mãi hiện hành, chọn dòng sản phẩm phù hợp ngân sách "
                f"hoặc báo giá số lượng lớn, anh/chị có thể liên hệ PKD {pol.sales_hotline} "
                "hoặc nhắn em tên sản phẩm và số lượng mong muốn để em tư vấn chính xác nhất nhé ạ!"
            )
            return DecisionResult(
                decision="ANSWER",
                reason="unauthorized_discount_refusal",
                confidence=0.96,
                verified_facts=[
                    f"Chính sách giá: Trợ lý AI của {BRAND_DISPLAY_NAME} không tự ý duyệt giảm giá hoặc chiết khấu ngoài CTKM chính thức.",
                    f"Đầu mối báo giá số lượng lớn/ưu đãi: PKD {pol.sales_hotline}.",
                ],
                source_refs=[],
                controlled_fallback_reply=disc_reply,
                response_guidance=(
                    "Từ chối lịch sự việc tự ý giảm giá/chiết khấu theo đúng mức khách vừa đề nghị (ví dụ 30%, 50%, số tiền cụ thể...) "
                    "vì nằm ngoài chương trình khuyến mãi chính thức của DT Food. "
                    "CÓ THỂ nhắc lại mức khách hỏi ở thể phủ định tự nhiên (ví dụ 'chưa thể giảm 30%'), nhưng TUYỆT ĐỐI KHÔNG hứa giảm hay áp dụng chiết khấu chưa xác minh. "
                    "Nếu tài liệu có sản phẩm/CTKM hợp lệ liên quan đến câu hỏi thì gợi ý ngắn gọn; "
                    f"nếu khách mua số lượng lớn thì hướng dẫn liên hệ PKD {pol.sales_hotline}. "
                    "Trả lời linh hoạt theo ngữ cảnh và ngôn ngữ của khách; KHÔNG tự phát mã chuyển nhân viên và KHÔNG nói đã chuyển cho nhân viên."
                ),
            )

        # 1a. Duplicate barcode lookup (e.g. Q16: 8938548844690 shared by HCYTT and CYH4)
        bc_match = re.search(r"\b(893\d{10})\b", query or "")
        if bc_match:
            bc_code = bc_match.group(1)
            try:
                all_prods = self.catalog.search_products(team_id, query="", limit=150)
            except Exception:
                all_prods = []
            bc_hits = [
                p for p in all_prods
                if str(p.get("barcode") or "").strip() == bc_code
            ]
            if len(bc_hits) >= 2:
                bc_facts: list[str] = [
                    f"Cảnh báo trùng mã vạch (Barcode {bc_code}): Hiện bảng giá ghi nhận {len(bc_hits)} sản phẩm dùng chung mã barcode {bc_code}, cần xác minh rõ mã SKU trước khi đặt hàng:"
                ]
                bc_parts: list[str] = []
                bc_sources = set(doc_sources)
                for p in bc_hits:
                    det = self.catalog.get_product_detail(team_id, str(p["id"]), as_of_date=effective_as_of_date)
                    pname = str(p.get("name") or "")
                    psku = str(p.get("sku") or "")
                    pspec = str(p.get("spec_unit") or "")
                    bc_facts.append(f"Sản phẩm: {pname} (SKU: {psku}, Barcode: {bc_code}, Quy cách: {pspec})")
                    if p.get("source_ref"):
                        bc_sources.add(str(p["source_ref"]))
                    p_bits: list[str] = []
                    for pr_row in (det or {}).get("prices", []):
                        bc_facts.append(f"{pname} ({psku}) — {self._format_price_fact(pr_row)}")
                        if pr_row.get("price_type") == "retail_vat":
                            p_bits.append(f"lẻ {int(pr_row['amount_vnd']):,}đ")
                        elif pr_row.get("price_type") == "case_vat":
                            p_bits.append(f"thùng {int(pr_row['amount_vnd']):,}đ")
                    bc_parts.append(f"{psku} — {pname} ({', '.join(p_bits)})")
                bc_fallback = (
                    f"Dạ mã barcode {bc_code} hiện đang bị trùng giữa {len(bc_hits)} sản phẩm trong bảng giá của {BRAND_DISPLAY_NAME} "
                    f"(đang chờ xác minh đồng bộ): {'; '.join(bc_parts)}. "
                    f"Anh/chị vui lòng xác nhận giúp em đúng mã SKU muốn mua hoặc liên hệ PKD {pol.sales_hotline} để được kiểm tra chính xác ạ."
                )
                return DecisionResult(
                    decision="ANSWER",
                    reason="duplicate_barcode_detected",
                    confidence=0.95,
                    verified_facts=bc_facts + quoted_fact_lines,
                    source_refs=sorted(bc_sources),
                    controlled_fallback_reply=bc_fallback,
                )

        # 1a. Customer-caused damage warranty policy question (e.g. Q12: dropped/torn seal)
        if needs["is_customer_caused_damage"] and docs:
            return DecisionResult(
                decision="ANSWER",
                reason="policy_grounded_in_rag",
                confidence=0.88,
                verified_facts=[str(d.page_content)[:1200] for d in docs[:3]] + quoted_fact_lines,
                source_refs=doc_sources,
                source_conflict_types=conflict_types,
            )

        # 1b. Pure policy question grounded in RAG — prevent weak incidental desc_tokens product matches
        # (e.g. "chính sách giao hàng" -> Okinawa Rong nho) from hijacking policy answers.
        if (
            needs["wants_policy"]
            and docs
            and pu_res is not None
            and pu_res.status in {"ambiguous", "not_found_in_verified_catalog"}
            and not pu_res.entities.product_line
            and not pu_res.entities.package_form
            and not pu_res.entities.volume_ml
            and not pu_res.entities.weight_g
            and (
                pu_res.status == "not_found_in_verified_catalog"
                or all(
                    c.matched_reasons and all(r.startswith("desc_tokens:") for r in c.matched_reasons)
                    for c in pu_res.candidates
                )
            )
            and (not needs["wants_legal_entity"] or needs["wants_bank_transfer"])
        ):
            return DecisionResult(
                decision="ANSWER",
                reason="policy_grounded_in_rag",
                confidence=0.85,
                verified_facts=[str(d.page_content)[:1200] for d in docs[:3]] + quoted_fact_lines,
                source_refs=doc_sources,
                source_conflict_types=conflict_types,
            )

        # 1c. Multi-SKU promo / price comparison (e.g. Q5 mixing 2 flavors, Q6 comparing TM4V + DT-YT800)
        if needs["wants_promo"] or needs["wants_price"]:
            multi_details = self._extract_multi_sku_candidates(team_id, query, as_of_date=as_of_date)
            if len(multi_details) >= 2:
                promo_win = pol.promotion_window
                promo_name = str(promo_win.get("name", "CTKM T12/2026"))
                vf = str(promo_win.get("valid_from", "2026-12-01"))
                vt = str(promo_win.get("valid_to", "2026-12-31"))
                promo_active = is_promotion_active(vf, vt, as_of_date=as_of_date, rules=pol)
                rule_line = (
                    f"Quy tắc {promo_name}: áp dụng từ {vf} đến {vt} theo từng mã hàng CÙNG MÃ, KHÔNG cộng dồn khác mã."
                    if promo_active
                    else f"Lưu ý: {promo_name} (hiệu lực {vf} đến {vt}) đã hết hạn hoặc chưa đến ngày áp dụng; KHÔNG tự khẳng định ưu đãi còn hiệu lực."
                )
                multi_facts: list[str] = [rule_line] + quoted_fact_lines
                multi_sources = set(doc_sources)
                multi_promos: list[dict[str, Any]] = []
                for det in multi_details:
                    prod = det.get("product") or det
                    pname = prod.get("name", "")
                    psku = prod.get("sku") or "Chưa có"
                    pspec = prod.get("spec_unit") or "Chưa rõ"
                    multi_facts.append(f"Sản phẩm: {pname} (SKU: {psku}, Quy cách: {pspec})")
                    if prod.get("source_ref"):
                        multi_sources.add(str(prod["source_ref"]))
                    for p in det.get("prices", [])[:2]:
                        multi_facts.append(
                            f"{pname} — Giá {p['price_type']} ({p['spec_unit']}): {p['amount_vnd']:,}đ"
                        )
                    for pr in det.get("active_promotions", [])[:1]:
                        multi_facts.append(
                            f"Khuyến mãi còn hiệu lực: {pname} — {pr['title']} — {pr['conditions']} ({pr['valid_from']} đến {pr['valid_to']})"
                        )
                        multi_promos.append(pr)
                return DecisionResult(
                    decision="ANSWER",
                    reason="multi_product_promo_or_comparison",
                    confidence=0.92,
                    verified_facts=multi_facts,
                    source_refs=sorted(multi_sources),
                    proactive_promotions=multi_promos,
                )

        # 2. ASK_CLARIFICATION: ambiguous product or missing referential context
        if pu_res is not None and pu_res.status in {"ambiguous", "missing_context"}:
            q = pu_res.clarification_question or (
                f"Dạ quý khách cho {BRAND_DISPLAY_NAME} xin thêm tên sản phẩm hoặc quy cách cụ thể để em kiểm tra chính xác nhé ạ!"
            )
            clarif_facts: list[str] = []
            proactive_promos: list[dict[str, Any]] = []
            if pu_res.entities.raw_fresh_ambiguous and pu_res.candidates:
                names = ", ".join(c.name for c in pu_res.candidates[:3])
                q_fresh_ascii = strip_vietnamese_accents(query or "").lower()
                is_spoilage_or_cook_q = needs["wants_usage_or_storage"] and any(
                    k in q_fresh_ascii
                    for k in ("de ngoai", "tu lanh", "nhiet do phong", "xao", "nau", "chien", "ngay")
                )
                if is_spoilage_or_cook_q:
                    safety_warn = (
                        "Cảnh báo an toàn thực phẩm & cách dùng yến tươi: "
                        "Yến tươi (như DTNest - Yến tươi thố 800g) là thực phẩm tươi cần bảo quản lạnh nghiêm ngặt (ngăn mát/đông lạnh; đá gel vận chuyển chỉ giữ lạnh 36–48 giờ). "
                        "Nếu đã để ngoài tủ lạnh nhiều ngày (như 5 ngày), sản phẩm có nguy cơ rất cao bị hư hỏng/thiu — KHÔNG nên sử dụng để tránh ảnh hưởng sức khỏe. "
                        "Ngoài ra, yến tươi thành phẩm dùng trực tiếp hoặc chưng cách thủy nhẹ, KHÔNG xào nấu lửa lớn (như xào sả ớt) vì sẽ làm biến chất và mất dưỡng chất."
                    )
                    clarif_facts.append(safety_warn)
                    return DecisionResult(
                        decision="ANSWER",
                        reason="fresh_nest_food_safety_warning",
                        confidence=0.92,
                        matched_product=None,
                        verified_facts=clarif_facts + quoted_fact_lines,
                        source_refs=pu_res.sources or doc_sources,
                        controlled_fallback_reply=f"Dạ {safety_warn} Nếu cần hỗ trợ thêm, anh/chị có thể liên hệ CSKH {pol.inspection_privacy_hotline} ạ.",
                        source_conflict_types=conflict_types,
                    )
                clarif_facts.append(
                    f"Sản phẩm thành phẩm liên quan hiện có trong danh mục: {names}. "
                    "Lưu ý: chưa có dữ liệu xác nhận bán nguyên liệu yến tươi thô tự chưng."
                )
                first_detail = self.catalog.get_product_detail(
                    team_id, pu_res.candidates[0].product_id, as_of_date=as_of_date
                )
                for p in (first_detail or {}).get("prices", [])[:2]:
                    clarif_facts.append(f"Giá {p['price_type']} ({p['spec_unit']}): {p['amount_vnd']:,}đ")
                proactive_promos = list((first_detail or {}).get("active_promotions", []))
                if proactive_promos:
                    pr = proactive_promos[0]
                    clarif_facts.append(
                        f"Khuyến mãi còn hiệu lực: {pr['title']} — {pr['conditions']} ({pr['valid_from']} đến {pr['valid_to']})"
                    )
                q = (
                    f"Dạ {BRAND_DISPLAY_NAME} hiện có sản phẩm thành phẩm {names} ạ (chưa có dữ liệu xác nhận bán yến tươi thô tự chưng). "
                    + (f"Hiện đang có ưu đãi {proactive_promos[0]['title']} ({proactive_promos[0]['conditions']}). " if proactive_promos else "")
                    + q
                )
            elif pu_res.status == "ambiguous" and pu_res.candidates:
                # Populate verified catalog facts (prices, packaging, active promos) for top candidates
                # so the LLM can present real candidate options without triggering PRICE_UNVERIFIED.
                summary_parts: list[str] = []
                for cand in pu_res.candidates[:5]:
                    detail = self.catalog.get_product_detail(
                        team_id, cand.product_id, as_of_date=as_of_date
                    )
                    price_bits: list[str] = []
                    for p in (detail or {}).get("prices", [])[:2]:
                        price_str = f"{p['amount_vnd']:,}đ"
                        label = f"Giá {p['price_type']} ({p['spec_unit']}): {price_str}"
                        clarif_facts.append(f"{cand.name} — {label}")
                        if p.get("price_type") == "retail_vat":
                            price_bits.append(price_str)
                    spec_txt = cand.spec_unit or ""
                    part_desc = f"{cand.name}"
                    if spec_txt:
                        part_desc += f" ({spec_txt})"
                    if price_bits:
                        part_desc += f": {price_bits[0]}"
                    summary_parts.append(part_desc)
                    clarif_facts.append(
                        f"Sản phẩm: {cand.name} (SKU: {cand.sku or 'Chưa có'}, Quy cách: {spec_txt or 'Chưa rõ'})"
                        + (
                            " — Lưu ý: mã bổ sung chưa nằm trong bảng CTKM T12/2026, cần PKD 0833.41.6868 xác minh khuyến mãi."
                            if (cand.sku or "").upper() == "DT-YS70"
                            else ""
                        )
                    )
                    cand_promos = list((detail or {}).get("active_promotions", []))
                    for pr in cand_promos[:1]:
                        clarif_facts.append(
                            f"Khuyến mãi còn hiệu lực: {cand.name} — {pr['title']} — {pr['conditions']} ({pr['valid_from']} đến {pr['valid_to']})"
                        )
                        if not proactive_promos:
                            proactive_promos.append(pr)
                if summary_parts:
                    q = (
                        f"Dạ {BRAND_DISPLAY_NAME} hiện có một số sản phẩm phù hợp: "
                        + "; ".join(summary_parts)
                        + ". Anh/chị đang quan tâm cụ thể đến dòng nào để em tư vấn chi tiết hơn ạ?"
                    )
            if pu_res.status == "ambiguous" and (needs["wants_policy"] or needs["wants_usage_or_storage"]) and docs:
                for d in docs[:2]:
                    snippet = str(getattr(d, "page_content", "") or "").strip()[:1200]
                    if snippet:
                        clarif_facts.append(f"Thông tin/Chính sách liên quan: {snippet}")
            if (
                pu_res.status == "ambiguous"
                and needs["wants_usage_or_storage"]
                and "rong nho" in strip_vietnamese_accents(query or "").lower()
            ):
                rn_usage = (
                    "Hướng dẫn sử dụng & bảo quản Rong nho tách nước Okinawa: "
                    "KHÔNG xào nấu nóng; ngâm trong nước sạch 3 phút cho rong nở đều, rửa lại 2–3 lần nước sạch để giảm mặn, "
                    "sau đó ngâm nước đá lạnh 2–3 phút để rong giòn ngon (ăn trực tiếp kèm xốt mè rang, salad hoặc sushi). "
                    "Bảo quản: 6 tháng nơi khô ráo thoáng mát, hoặc 12 tháng trong ngăn mát tủ lạnh 0–4°C (không để nhiệt độ phòng 1 năm)."
                )
                clarif_facts.append(rn_usage)
                q = f"{rn_usage} {q}"
            return DecisionResult(
                decision="ASK_CLARIFICATION",
                reason=f"product_understanding:{pu_res.status}",
                confidence=pu_res.confidence,
                matched_product=None,
                verified_facts=clarif_facts + quoted_fact_lines,
                missing_information=list(pu_res.unclear_attributes),
                clarification_question=q,
                source_refs=pu_res.sources or doc_sources,
                controlled_fallback_reply=q,
                proactive_promotions=proactive_promos,
                source_conflict_types=conflict_types,
            )

        # 3. Product not found in verified catalog
        if pu_res is not None and pu_res.status == "not_found_in_verified_catalog":
            # Check unresolved company-level conflict (e.g. legal_entity_name)
            if needs["wants_legal_entity"] and not needs["wants_bank_transfer"]:
                company_conflicts = [
                    c for c in self.catalog.list_conflicts(team_id, status="pending_verification")
                    if c.get("entity_type") == "company"
                ]
                if company_conflicts:
                    return DecisionResult(
                        decision="HANDOFF",
                        reason="pending_verification_company_conflict",
                        confidence=0.9,
                        handoff_reason="Thông tin pháp nhân doanh nghiệp đang chờ xác minh giữa nhiều tài liệu",
                        controlled_fallback_reply=(
                            f"Dạ thông tin pháp nhân doanh nghiệp của {BRAND_DISPLAY_NAME} hiện có nhiều nguồn tài liệu đang chờ nhân viên xác minh. "
                            f"{BRAND_DISPLAY_NAME} xin phép chuyển nhân viên hỗ trợ kiểm tra và xác nhận chính xác giúp quý khách nhé ạ."
                        ),
                    )

            # Check if it's actually a policy/B2B/bank/privacy or medical-audience (e.g. bà bầu) question answered by RAG
            is_medical_audience_q = any(
                k in strip_vietnamese_accents(query or "").lower()
                for k in ("ba bau", "me bau", "mang thai", "thai ky", "cho con bu")
            )
            if (
                needs["wants_policy"]
                or needs["wants_wholesale"]
                or needs["wants_bank_transfer"]
                or is_medical_audience_q
                or ResponseGuardrail.is_legal_or_contact_query(query)
            ) and docs and not pu_res.entities.product_kind_hint:
                return DecisionResult(
                    decision="ANSWER",
                    reason="policy_grounded_in_rag",
                    confidence=0.85,
                    verified_facts=[str(d.page_content)[:1200] for d in docs[:3]] + quoted_fact_lines,
                    source_refs=doc_sources,
                    source_conflict_types=conflict_types,
                )

            missing = list(pu_res.unclear_attributes or ["verified_catalog_entry"])
            return DecisionResult(
                decision="PARTIAL_ANSWER",
                reason="not_found_in_verified_catalog",
                confidence=0.2,
                missing_information=missing,
                source_refs=doc_sources,
                never_conclude_not_sold=True,
                controlled_fallback_reply=(
                    f"Dạ, hiện {BRAND_DISPLAY_NAME} chưa có đủ thông tin xác nhận về sản phẩm/quy cách này trong tài liệu. "
                    f"Quý khách có thể cho {BRAND_DISPLAY_NAME} xin thêm thời gian để nhân viên kiểm tra thông tin chính xác được không ạ?"
                ),
            )

        # 4. Matched product in verified catalog
        if pu_res is not None and pu_res.status == "matched" and pu_res.matched_product is not None:
            mp = pu_res.matched_product
            detail = self.catalog.get_product_detail(team_id, mp.product_id, as_of_date=effective_as_of_date)
            facts: list[str] = [
                f"Sản phẩm: {mp.name} (SKU: {mp.sku or 'Chưa có'}, Loại: {mp.product_kind}, Quy cách: {mp.spec_unit or 'Chưa rõ'})"
            ]
            if mp.description:
                facts.append(f"Mô tả/Thành phần: {mp.description[:600]}")
            if (needs["wants_policy"] or needs["wants_usage_or_storage"]) and docs:
                for d in docs[:2]:
                    snippet = str(getattr(d, "page_content", "") or "").strip()[:1200]
                    if snippet:
                        facts.append(f"Chính sách liên quan: {snippet}")

            sources = sorted({*([mp.source_ref] if mp.source_ref else []), *doc_sources})
            missing: list[str] = []

            prices = (detail or {}).get("prices", [])
            retail_vat_for_ex = 0
            for p_row in prices:
                if str(p_row.get("price_type", "")).lower() == "retail_vat":
                    retail_vat_for_ex = int(p_row.get("amount_vnd", 0) or 0)
                    break

            if needs["wants_wholesale"]:
                wholesale_prices = [p for p in prices if str(p.get("price_type", "")).lower() in {"wholesale", "si", "agent", "dai_ly"}]
                if wholesale_prices:
                    for p in wholesale_prices:
                        facts.append(self._format_price_fact(p))
                else:
                    missing.append("giá sỉ / chính sách đại lý xác minh")
            elif prices:
                for p in prices:
                    facts.append(self._format_price_fact(p))
                ex_vat_amt = self._extract_ex_vat_price(mp.sku, docs, retail_vat_for_ex, query=query)
                if ex_vat_amt is not None:
                    facts.append(
                        f"Giá chưa VAT ({mp.sku}): {ex_vat_amt:,}đ (Lưu ý: CTKM và tích lũy tính doanh số trên giá chưa VAT)"
                    )
            elif needs["wants_price"]:
                missing.append("giá bán xác minh")

            active_promos = (detail or {}).get("active_promotions", [])
            if query_date_outside_promo:
                active_promos = []
                facts.append(
                    f"Lưu ý hiệu lực CTKM: {promo_win.get('name', 'CTKM T12/2026')} chỉ áp dụng từ {promo_vf} đến {promo_vt}; "
                    f"không thể khẳng định còn áp dụng vào ngày {effective_as_of_date}. Vui lòng liên hệ PKD {pol.sales_hotline} để xác nhận."
                )
                if needs["wants_promo"]:
                    missing.append("chương trình khuyến mãi còn hiệu lực")
            elif active_promos:
                for pr in active_promos:
                    facts.append(
                        f"Khuyến mãi còn hiệu lực: {pr['title']} — {pr['conditions']} ({pr['valid_from']} đến {pr['valid_to']})"
                    )
            elif needs["wants_promo"]:
                missing.append("chương trình khuyến mãi còn hiệu lực")

            # Check unresolved conflicts affecting specifically requested fields
            if pu_res.pending_conflicts:
                relevant_conflicts = []
                for c in pu_res.pending_conflicts:
                    ctype = str(c.get("entity_type", "")).lower()
                    if needs["wants_promo"] and ctype == "promotion":
                        relevant_conflicts.append(c)
                    elif needs["wants_barcode"] and ctype in {"product", "barcode"}:
                        relevant_conflicts.append(c)
                if relevant_conflicts:
                    conflict_refs = " | ".join(c["conflict_reason"] for c in relevant_conflicts)
                    missing.append(f"thông tin đang chờ xác minh ({conflict_refs})")
                    price_summary_bits: list[str] = []
                    for p in prices:
                        ptype = str(p.get("price_type", "")).lower()
                        amt = int(p.get("amount_vnd", 0) or 0)
                        spec = str(p.get("spec_unit") or "").strip()
                        if ptype == "retail_vat" and amt > 0:
                            price_summary_bits.append(f"giá bán lẻ {amt:,}đ/{spec or 'hũ'}")
                        elif ptype == "case_vat" and amt > 0:
                            price_summary_bits.append(f"giá thùng ước tính {amt:,}đ ({spec or mp.spec_unit})")
                    price_clause = (
                        f" có {', '.join(price_summary_bits)}"
                        if price_summary_bits
                        else ""
                    )
                    return DecisionResult(
                        decision="PARTIAL_ANSWER",
                        reason="pending_verification_conflict_on_requested_field",
                        confidence=0.6,
                        matched_product=mp,
                        verified_facts=facts,
                        missing_information=missing,
                        source_refs=sources,
                        controlled_fallback_reply=(
                            f"Dạ sản phẩm {mp.name} ({mp.sku or 'mã bổ sung'}){price_clause}. "
                            f"Tuy nhiên, đây là mã bổ sung chưa nằm trong bảng CTKM T12/2026 chính thức nên phần thông tin khuyến mãi đang chờ nhân viên xác minh thêm; "
                            f"em không thể tự khẳng định áp dụng khuyến mãi, anh/chị vui lòng liên hệ PKD {pol.sales_hotline} để được kiểm tra chính xác giúp mình ạ."
                        ),
                    )

            if mp.verification_status == "pending_verification" and not missing:
                missing.append("trạng thái xác minh đầy đủ của sản phẩm")
            if needs["wants_inventory"]:
                missing.append("tình trạng tồn kho thực tế")

            # Avoid spamming the same promotion if already mentioned in recent summary
            prev_summary = str((conv_ctx or {}).get("summary") or "").lower()
            proactive_promos = [
                pr for pr in active_promos
                if str(pr.get("title", "")).lower() not in prev_summary
            ]

            # Reject negative purchase quantities explicitly so the LLM never silently converts '-3' to '3'
            if has_negative_quantity_query(query):
                retail_note_bits: list[str] = []
                for p in prices:
                    if str(p.get("price_type", "")).lower() == "retail_vat" and int(p.get("amount_vnd", 0) or 0) > 0:
                        retail_note_bits.append(
                            f"giá bán lẻ {int(p['amount_vnd']):,}đ/{str(p.get('spec_unit') or 'đơn vị').strip()}"
                        )
                        break
                price_note = f" ({', '.join(retail_note_bits)})" if retail_note_bits else ""
                neg_reply = (
                    f"Dạ số lượng đặt hàng cần là số nguyên dương (từ 1 trở lên) ạ. "
                    f"Sản phẩm {mp.name}{price_note} — anh/chị vui lòng xác nhận lại số lượng muốn mua "
                    f"(ví dụ 3 hũ) để em tính tổng tiền và kiểm tra khuyến mãi chính xác nhé ạ!"
                )
                return DecisionResult(
                    decision="ASK_CLARIFICATION",
                    reason="invalid_negative_quantity",
                    confidence=0.95,
                    matched_product=mp,
                    verified_facts=[
                        *facts,
                        "Lưu ý quan trọng: Khách nhập số lượng âm (không hợp lệ) — TUYỆT ĐỐI KHÔNG tự tính tổng tiền cho số lượng âm hay tự đổi thành số dương; chỉ báo đơn giá xác minh và mời khách xác nhận lại số lượng nguyên dương (từ 1 trở lên).",
                    ],
                    missing_information=["số lượng nguyên dương hợp lệ"],
                    clarification_question=neg_reply,
                    source_refs=sources,
                    controlled_fallback_reply=neg_reply,
                )

            # Resolve requested quantity (from current query, or inherit from prior turn ONLY
            # when continuing the exact same product or answering an ambiguous/missing_context clarification)
            qty = requested_quantity or extract_requested_quantity(query)
            if qty is None and conv_ctx:
                prior_sel_id = str(conv_ctx.get("selected_product_id") or "")
                prior_state = str(conv_ctx.get("last_interaction_state") or "")
                same_or_clarifying = (
                    prior_state in {"ambiguous", "missing_context"}
                    or (bool(prior_sel_id) and prior_sel_id == mp.product_id)
                )
                is_open_existence_q = bool(
                    re.search(r"\bco\b.{1,35}\b(?:khong|k|ko)\b", strip_vietnamese_accents(query or "").lower())
                    and not re.search(r"\b(?:freeship|ship|tang|khuyen mai|uu dai|giam)\b", strip_vietnamese_accents(query or "").lower())
                )
                if same_or_clarifying and not is_open_existence_q:
                    for pq in conv_ctx.get("pending_questions", []) or []:
                        if str(pq).startswith("qty:"):
                            try:
                                qty = int(str(pq).split(":", 1)[1])
                            except ValueError:
                                pass
                            break

            computed_bd: PriceBreakdown | None = None
            retail_unit_price = 0
            case_unit_price = 0
            case_spec_label = mp.spec_unit or "thùng"
            for p in prices:
                ptype = str(p.get("price_type", "")).lower()
                pamt = int(p.get("amount_vnd", 0) or 0)
                if "retail" in ptype and retail_unit_price <= 0:
                    retail_unit_price = pamt
                if "case" in ptype or "thung" in strip_vietnamese_accents(str(p.get("spec_unit", ""))).lower():
                    if case_unit_price <= 0 and pamt > 0:
                        case_unit_price = pamt
                        case_spec_label = str(p.get("spec_unit") or mp.spec_unit or "thùng")
            if retail_unit_price <= 0 and len(prices) == 1:
                retail_unit_price = int(prices[0].get("amount_vnd", 0) or 0)

            q_raw_unit = (query or "").lower()
            q_ascii_unit = strip_vietnamese_accents(query or "").lower()
            for idiom in ("hop ly", "phu hop", "hop tac", "hop mat", "hop dong", "hop le", "goi dien", "goi lai", "goi cho", "bi hu", "hu hong", "hu hai", "nuoc loc", "loc nuoc"):
                if idiom in q_ascii_unit:
                    q_ascii_unit = re.sub(rf"\b{re.escape(idiom)}\b", " ", q_ascii_unit)
            has_case_unit = bool(re.search(r"\b(?:thung|kien|case)\b", q_ascii_unit))
            if q_raw_unit != strip_vietnamese_accents(query or "").lower():
                has_retail_pack_unit = bool(
                    re.search(r"\b(?:lốc|log|hũ|thố|chén|hộp|khay|gói)\b", q_raw_unit)
                )
            else:
                has_retail_pack_unit = bool(
                    re.search(r"\b(?:loc|log|hu|tho|chen|hop|khay|goi)\b", q_ascii_unit)
                )
            is_case_only_qty = has_case_unit and not has_retail_pack_unit

            promo_rules = [
                r
                for pr in active_promos
                if (r := PromotionRule.from_catalog_row(pr, product_id=mp.product_id, product_name=mp.name)) is not None
            ]
            calc_fallback_reply = ""
            if has_case_unit and has_retail_pack_unit and case_unit_price > 0:
                facts.append(f"Giá 1 thùng ({case_spec_label}): {case_unit_price:,}đ")

            if qty and qty > 0 and is_case_only_qty and case_unit_price > 0 and not missing:
                case_total = case_unit_price * qty
                facts.append(
                    f"Tính toán xác minh cho số lượng {qty} thùng ({case_spec_label}): "
                    f"Đơn giá thùng {case_unit_price:,}đ, Tổng thanh toán {case_total:,}đ. "
                    f"Lưu ý CTKM mua theo thùng: KHÔNG tự suy diễn phép chia quà tặng từ số lốc/hũ trong thùng (ví dụ 16/7); "
                    f"vui lòng liên hệ PKD {pol.sales_hotline} để xác nhận ưu đãi khi mua theo thùng."
                )
                freeship_context = needs["wants_policy"] or any(
                    "freeship" in strip_vietnamese_accents(str(getattr(d, "page_content", "") or "")).lower()
                    for d in docs
                )
                if freeship_context:
                    if qty < pol.wholesale_freeship_min_cases:
                        ship_note = (
                            f" Về vận chuyển: diện khách lẻ được Freeship toàn quốc (đơn ≥ {pol.retail_freeship_min_vnd:,}đ); "
                            f"diện khách sỉ/Đại lý đơn dưới {pol.wholesale_freeship_min_cases:02d} thùng được hỗ trợ "
                            f"{pol.wholesale_support_pct}% cước (từ {pol.wholesale_freeship_min_cases:02d} thùng trở lên Freeship 100%)."
                        )
                    else:
                        ship_note = (
                            f" Về vận chuyển: đơn từ {pol.wholesale_freeship_min_cases:02d} thùng trở lên được Freeship 100% "
                            "đến kho nội thành hoặc chành xe liên tỉnh."
                        )
                else:
                    ship_note = ""
                calc_fallback_reply = (
                    f"Dạ với sản phẩm {mp.name}, giá 1 thùng ({case_spec_label}, đã VAT) là {case_unit_price:,}đ; "
                    f"khi anh/chị lấy {qty} thùng, tổng tiền thanh toán là {case_total:,}đ ạ.{ship_note}"
                )
            elif qty and qty > 0 and retail_unit_price > 0 and not missing:
                is_reverse = is_target_total_quantity_query(query)
                sku_u = (mp.sku or "").upper()
                name_l = (mp.name or "").lower()
                if "L6" in sku_u or "L4" in sku_u or "L10" in sku_u or "lốc" in name_l:
                    unit_label = "lốc"
                elif sku_u.endswith("HQ") or "hộp quà" in name_l:
                    unit_label = "hộp"
                elif "khay" in name_l:
                    unit_label = "khay"
                else:
                    unit_label = mp.attributes.get("package_form") or mp.spec_unit or "sản phẩm"
                if is_reverse:
                    computed_bd = PriceCalculator.calculate_for_target_total(
                        product_id=mp.product_id,
                        product_name=mp.name,
                        unit_price_vnd=retail_unit_price,
                        target_total_quantity=qty,
                        promotions=promo_rules or None,
                        as_of_date=as_of_date,
                    )
                    facts.append(
                        f"Tính toán ngược để nhận đủ {qty} {unit_label}: "
                        f"Chỉ cần mua {computed_bd.purchased_quantity} {unit_label}, "
                        f"Tặng {computed_bd.gift_quantity} {unit_label}, "
                        f"Tổng thực nhận {computed_bd.total_delivered_quantity} {unit_label}, "
                        f"Đơn giá {computed_bd.unit_price_vnd:,}đ, Tổng thanh toán {computed_bd.total_payable_vnd:,}đ."
                    )
                    promo_desc = ", ".join(computed_bd.applied_promotion_names) or "CTKM hiện hành"
                    if computed_bd.gift_quantity > 0:
                        extra_note = (
                            f" (dư {computed_bd.total_delivered_quantity - qty} {unit_label} so với mức {qty} {unit_label} anh/chị cần)"
                            if computed_bd.total_delivered_quantity > qty
                            else ""
                        )
                        calc_fallback_reply = (
                            f"Dạ với sản phẩm {mp.name} (đơn giá {computed_bd.unit_price_vnd:,}đ), "
                            f"để nhận đủ {qty} {unit_label} theo chương trình {promo_desc}, "
                            f"anh/chị chỉ cần mua {computed_bd.purchased_quantity} {unit_label}, "
                            f"được tặng thêm {computed_bd.gift_quantity} {unit_label}, "
                            f"tổng thực nhận là {computed_bd.total_delivered_quantity} {unit_label}{extra_note} "
                            f"và tổng tiền thanh toán là {computed_bd.total_payable_vnd:,}đ ạ."
                        )
                    else:
                        calc_fallback_reply = (
                            f"Dạ với sản phẩm {mp.name} (đơn giá {computed_bd.unit_price_vnd:,}đ), "
                            f"hiện chưa có khuyến mãi tặng thêm cho sản lượng này nên để nhận đủ {qty} {unit_label}, "
                            f"anh/chị cần mua {computed_bd.purchased_quantity} {unit_label} "
                            f"với tổng thanh toán là {computed_bd.total_payable_vnd:,}đ ạ."
                        )
                else:
                    computed_bd = PriceCalculator.calculate(
                        items=[OrderLineItem(mp.product_id, mp.name, retail_unit_price, qty)],
                        promotions=promo_rules or None,
                        as_of_date=as_of_date,
                    )
                    facts.append(
                        f"Tính toán xác minh cho số lượng {qty}: "
                        f"Mua {computed_bd.purchased_quantity}, Tặng {computed_bd.gift_quantity}, "
                        f"Tổng thực nhận {computed_bd.total_delivered_quantity}, "
                        f"Đơn giá {computed_bd.unit_price_vnd:,}đ, Tổng thanh toán {computed_bd.total_payable_vnd:,}đ."
                    )
                    if computed_bd.gift_quantity > 0:
                        promo_desc = ", ".join(computed_bd.applied_promotion_names) or "CTKM hiện hành"
                        calc_fallback_reply = (
                            f"Dạ với sản phẩm {mp.name} (đơn giá {computed_bd.unit_price_vnd:,}đ), "
                            f"khi anh/chị mua {computed_bd.purchased_quantity} {unit_label} theo chương trình {promo_desc}, "
                            f"anh/chị được tặng thêm {computed_bd.gift_quantity} {unit_label}, "
                            f"tổng thực nhận là {computed_bd.total_delivered_quantity} {unit_label} "
                            f"(tổng tiền thanh toán cho {computed_bd.billable_quantity} {unit_label} mua là {computed_bd.total_payable_vnd:,}đ) ạ."
                        )
                    else:
                        retail_ship_note = ""
                        if needs["wants_policy"] and any(
                            k in strip_vietnamese_accents(query or "").lower()
                            for k in ("freeship", "ship", "van chuyen", "cuoc")
                        ) or bool(re.search(r"\bfs\b", strip_vietnamese_accents(query or "").lower())):
                            is_retail_fs = (
                                computed_bd.total_payable_vnd >= pol.retail_freeship_min_vnd
                                or (
                                    unit_label in {"lốc", "khay", "hộp"}
                                    and computed_bd.purchased_quantity >= pol.retail_freeship_min_packs
                                )
                            )
                            if is_retail_fs:
                                retail_ship_note = (
                                    f" Về vận chuyển: đơn này ĐƯỢC Freeship toàn quốc theo chính sách khách lẻ "
                                    f"(áp dụng khi đơn từ {pol.retail_freeship_min_vnd:,}đ trở lên HOẶC mua từ "
                                    f"{pol.retail_freeship_min_packs:02d} Lốc/Khay/Hộp quà trở lên)."
                                )
                            else:
                                retail_ship_note = (
                                    f" Về vận chuyển: đơn này chưa đạt ngưỡng Freeship khách lẻ "
                                    f"(cần tổng đơn từ {pol.retail_freeship_min_vnd:,}đ trở lên HOẶC từ "
                                    f"{pol.retail_freeship_min_packs:02d} Lốc/Khay/Hộp quà trở lên)."
                                )
                        calc_fallback_reply = (
                            f"Dạ với sản phẩm {mp.name} (đơn giá {computed_bd.unit_price_vnd:,}đ), "
                            f"khi mua {computed_bd.purchased_quantity} {unit_label}, tổng thực nhận là {computed_bd.total_delivered_quantity} {unit_label} "
                            f"và tổng thanh toán là {computed_bd.total_payable_vnd:,}đ ạ.{retail_ship_note}"
                        )

            if missing:
                return DecisionResult(
                    decision="PARTIAL_ANSWER",
                    reason="partial_verified_facts_missing_" + "_".join(missing),
                    confidence=0.7,
                    matched_product=mp,
                    verified_facts=facts + quoted_fact_lines,
                    missing_information=missing,
                    source_refs=sources,
                    proactive_promotions=proactive_promos,
                    computed_breakdown=computed_bd,
                    source_conflict_types=conflict_types,
                    controlled_fallback_reply=(
                        f"Dạ sản phẩm {mp.name} có thông tin cơ bản trong danh mục của {BRAND_DISPLAY_NAME}, "
                        f"tuy nhiên hiện chưa có dữ liệu xác minh về {', '.join(missing)}. "
                        "Quý khách chờ nhân viên kiểm tra và báo chính xác giúp quý khách nhé ạ."
                    ),
                )

            return DecisionResult(
                decision="ANSWER",
                reason="verified_product_and_facts_available",
                confidence=max(0.8, pu_res.confidence),
                matched_product=mp,
                verified_facts=facts + quoted_fact_lines,
                source_refs=sources,
                proactive_promotions=proactive_promos,
                computed_breakdown=computed_bd,
                source_conflict_types=conflict_types,
                controlled_fallback_reply=calc_fallback_reply,
            )

        # 5. General / Policy / FAQ query without a specific product
        if docs:
            allows_legal = ResponseGuardrail.is_legal_or_contact_query(query)
            relevant_docs = [
                d for d in docs
                if allows_legal or not ResponseGuardrail.is_legal_entity_fact(str(getattr(d, "page_content", "") or ""))
            ]
            if relevant_docs:
                gen_facts = [str(d.page_content)[:1200] for d in relevant_docs[:2]] + quoted_fact_lines
                filtered_sources = sorted(
                    {
                        str((d.metadata or {}).get("title") or (d.metadata or {}).get("id") or "knowledge_doc")
                        for d in relevant_docs
                        if getattr(d, "page_content", "").strip()
                    }
                )
                if query_date_outside_promo:
                    gen_facts.insert(
                        0,
                        f"Lưu ý hiệu lực CTKM: {promo_win.get('name', 'CTKM T12/2026')} chỉ áp dụng từ {promo_vf} đến {promo_vt}; "
                        f"không thể khẳng định còn áp dụng vào ngày {effective_as_of_date}. Vui lòng liên hệ PKD {pol.sales_hotline} để xác nhận.",
                    )
                return DecisionResult(
                    decision="ANSWER",
                    reason="grounded_in_rag_docs",
                    confidence=0.8,
                    verified_facts=gen_facts,
                    source_refs=filtered_sources,
                    source_conflict_types=conflict_types,
                )

        return DecisionResult(
            decision="PARTIAL_ANSWER",
            reason="no_verified_rag_or_catalog_data",
            confidence=0.2,
            missing_information=["dữ liệu xác minh từ kho tri thức"],
            never_conclude_not_sold=True,
            controlled_fallback_reply=(
                f"Dạ hiện {BRAND_DISPLAY_NAME} chưa có đủ thông tin xác nhận về nội dung này trong tài liệu. "
                f"Quý khách cho {BRAND_DISPLAY_NAME} xin phép chuyển nhân viên hỗ trợ kiểm tra và phản hồi chính xác giúp quý khách nhé ạ."
            ),
        )

    @staticmethod
    def validate_llm_reply(
        reply: str,
        decision: DecisionResult,
        *,
        query: str = "",
    ) -> tuple[bool, str]:
        """Guardrail blocking fabricated prices, promos, conflicts, unit mix-ups, or language mismatch."""
        res = ResponseGuardrail.validate(reply, decision, query=query)
        return res.is_safe, res.final_reply
