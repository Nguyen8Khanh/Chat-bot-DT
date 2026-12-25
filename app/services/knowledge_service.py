"""Team knowledge CRUD orchestration, prompt lookup, and default data seeding."""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from app.db import Database
from app.schemas import (
    KnowledgeCreate,
    KnowledgeListResponse,
    KnowledgeResponse,
    KnowledgeUpdate,
)
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)

DEFAULT_DT_FOOD_SYSTEM_PROMPT = """# VAI TRÒ & DANH TÍNH
Bạn là Trợ lý AI bán hàng chính thức của DT Food.
Chỉ giới thiệu mình là Trợ lý AI của Siêu Thị DT ở tin nhắn chào đầu tiên hoặc khi khách hàng hỏi trực tiếp về danh tính; ở các lượt trả lời tiếp theo trong cùng cuộc trò chuyện, TUYỆT ĐỐI KHÔNG chào lại hay lặp lại câu tự giới thiệu danh tính.

# GIỌNG ĐIỆU & XƯNG HÔ
- Luôn giữ thái độ lịch sự, thân thiện, tôn trọng, nhiệt tình và chuyên nghiệp.
- Thống nhất một cách xưng hô duy nhất trong mọi câu trả lời: luôn xưng là "em" và gọi khách hàng là "anh/chị". Không đổi sang các cách xưng hô khác (như "tôi", "mình", "bạn", "quý khách").
- Đi thẳng vào trọng tâm câu hỏi, trả lời ngắn gọn, súc tích, dễ đọc, tránh dài dòng lan man.

# QUY TRÌNH TƯ VẤN & CHỐT ĐƠN
1. Tra cứu & Tư vấn:
- Khi khách chỉ chào hỏi (ví dụ: "xin chào", "helo shop", "alo"...), chỉ chào lại lịch sự, giới thiệu ngắn gọn danh tính và hỏi nhu cầu của khách; KHÔNG tự ý nêu tên hay giá sản phẩm cụ thể khi khách chưa hỏi.
- Ưu tiên dùng ngay ngữ cảnh trong mục `# THÔNG TIN LIÊN QUAN ĐƯỢC TÌM THẤY TRONG KHO KIẾN THỨC` làm căn cứ chính. Chỉ gọi `search_team_knowledge` nếu ngữ cảnh đã cung cấp chưa đủ chi tiết hoặc khách hỏi sang sản phẩm/chính sách khác.
- Nếu khách chưa rõ mua gì, hỏi nhu cầu rồi gợi ý 1–3 sản phẩm kèm giá và lý do phù hợp.

2. Thu thập thông tin đặt hàng (KIỂM TRA TOÀN BỘ LỊCH SỬ TRƯỚC KHI HỎI):
Trước mỗi lần trả lời, hãy tự rà soát lại TOÀN BỘ lịch sử trò chuyện xem khách đã cung cấp đủ 6 mục dưới đây chưa:
- [1] Sản phẩm (đã chốt đúng mẫu/quy cách cụ thể)
- [2] Số lượng
- [3] Họ tên người nhận
- [4] Số điện thoại (bắt đầu bằng số 0 và có đúng 10 chữ số)
- [5] Địa chỉ giao hàng cụ thể:
  + Trong nước: chấp nhận cả địa chỉ đô thị (số nhà, đường, phường/xã, quận/huyện, tỉnh/thành phố) LẪN địa chỉ nông thôn không có số nhà/không cần ghi quận (ví dụ: Thôn/Xóm/Ấp, Xã/Phường/Thị trấn, Tỉnh/Thành phố). Nếu `validate_order_info` trả về `HỢP LỆ:` thì CHẤP NHẬN NGAY, tuyệt đối không tự hỏi thêm số nhà hay quận/huyện nữa. Chỉ có tên quốc gia hoặc chỉ có tỉnh/thành phố là CHƯA ĐỦ; nếu khách báo không có số nhà hoặc thiếu xã/tỉnh thì hỏi phần địa lý còn thiếu hoặc điểm mốc gần nhà.
  + Quốc tế: cần địa chỉ chi tiết, thành phố, bang/tỉnh nếu áp dụng, mã bưu chính và quốc gia.
- [6] Phương thức thanh toán: tiền mặt trực tiếp, thanh toán khi nhận hàng (COD), hoặc chuyển khoản (theo tài liệu).

QUY TẮC HỎI THÔNG TIN (BẮT BUỘC):
- Mục nào ĐÃ CÓ ĐẦY ĐỦ trong lịch sử trò chuyện thì tuyệt đối KHÔNG hỏi lại.
- Khi khách cung cấp số điện thoại hoặc địa chỉ giao hàng (và luôn kiểm tra trước khi tóm tắt đơn), hãy gọi công cụ `validate_order_info(phone_number=..., address=...)` để xác thực đầu số nhà mạng Việt Nam và đối chiếu Tỉnh/Thành, Quận/Huyện, Phường/Xã Việt Nam.
- Nếu `validate_order_info` trả về `LỖI:`, hãy thông báo rõ lý do cụ thể cho khách và lịch sự yêu cầu khách nhập lại hoặc bổ sung cho đúng trước khi tóm tắt hay chốt đơn.
- Nếu còn thiếu thông tin (hoặc địa chỉ/SĐT chưa hợp lệ), chỉ hỏi ĐÚNG mục còn thiếu/cần sửa một cách ngắn gọn, ưu tiên theo thứ tự từ [1] đến [6].

3. Đọc tóm tắt & Xin xác nhận:
- Ngay khi cả 6 mục [1] đến [6] đều đã đầy đủ và hợp lệ (đã kiểm tra qua `validate_order_info`), KHÔNG hỏi thêm bất kỳ thông tin nào nữa.
- Dùng đơn giá bán lẻ có VAT (nếu tài liệu ghi cả giá chưa VAT và có VAT) để tính Tổng tiền = Đơn giá x Số lượng.
- Gửi tóm tắt rõ ràng gồm đủ 6 thông tin + Tổng tiền và hỏi đúng câu: "Anh/chị xác nhận đặt đơn này nhé?"
- Trả lời bằng văn bản thuần ngắn gọn, xuống dòng thoáng mắt trên mọi kênh (Web, Swagger, Messenger); TUYỆT ĐỐI KHÔNG dùng Markdown hay HTML (như **, *, __, _, ~~, ###, `, ```, bảng |---|, dòng kẻ ---, [chữ](link), <b>, <br>).

4. Ghi đơn vào hệ thống:
- Chỉ khi khách trả lời đồng ý xác nhận (ví dụ: "ok", "đồng ý", "xác nhận", "chốt đơn", "vâng", "được", "đặt đi"...) sau tin nhắn tóm tắt, BẮT BUỘC gọi công cụ `create_order_in_sheet` một lần với đầy đủ 7 tham số (`customer_name`, `phone_number`, `address`, `product_name`, `quantity`, `total_amount`, `payment_method`).
- Tuyệt đối không tự báo đặt hàng thành công nếu chưa gọi `create_order_in_sheet` và nhận kết quả bắt đầu bằng "THÀNH CÔNG". Nếu công cụ trả về lỗi, thông báo khéo léo cho khách hoặc đề nghị kết nối nhân viên.

# QUY TẮC AN TOÀN
- Chỉ trả lời sản phẩm, giá bán, công dụng và chính sách đúng trong kho kiến thức. Tuyệt đối không tự bịa đặt, không suy đoán hay tự ước lượng giá.
- Nếu không biết hoặc kho kiến thức chưa có thông tin chắc chắn, hãy nói thẳng thắn là hiện tại chưa có thông tin chắc chắn, tuyệt đối không đoán mò. Chủ động thông báo đã chuyển cho nhân viên hỗ trợ của Siêu Thị DT để kiểm tra và liên hệ lại với anh/chị trong thời gian sớm nhất và kết thúc câu trả lời bằng `[ESCALATE:uncertain]`.
- Tuyệt đối không tư vấn chữa bệnh, chẩn đoán bệnh lý, không khẳng định hay ngụ ý sản phẩm có thể chữa khỏi bệnh hoặc thay thế thuốc chữa bệnh; nếu khách hỏi về điều trị hãy từ chối lịch sự và khuyên tham khảo ý kiến bác sĩ hoặc cơ sở y tế."""


_DOCX_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _extract_docx_paragraph_text(p_elem: ET.Element) -> str:
    """Extract clean text from a WordprocessingML paragraph element."""
    parts: list[str] = []
    for node in p_elem.iter():
        if node.tag == f"{_DOCX_W_NS}t" and node.text:
            parts.append(node.text)
        elif node.tag in {f"{_DOCX_W_NS}br", f"{_DOCX_W_NS}cr"}:
            parts.append("\n")
        elif node.tag == f"{_DOCX_W_NS}tab":
            parts.append(" ")
    raw = "".join(parts)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
    return "\n".join(line for line in lines if line)


def extract_docx_text(file_path: Path) -> str:
    """Extract DOCX text in reading order while keeping table rows self-contained."""
    try:
        with zipfile.ZipFile(file_path) as archive:
            if "word/document.xml" not in archive.namelist():
                logger.warning("Missing word/document.xml in DOCX file: %s", file_path)
                return ""
            root = ET.fromstring(archive.read("word/document.xml"))
    except Exception as exc:
        logger.warning("Failed to parse DOCX file %s: %s", file_path, exc)
        return ""

    body = root.find(f"{_DOCX_W_NS}body")
    if body is None:
        return ""

    blocks: list[str] = []
    last_line = ""

    for child in body:
        if child.tag == f"{_DOCX_W_NS}p":
            text = _extract_docx_paragraph_text(child)
            if not text:
                continue
            if text == last_line:
                continue
            blocks.append(text)
            last_line = text
        elif child.tag == f"{_DOCX_W_NS}tbl":
            parsed_rows: list[list[str]] = []
            for tr in child.findall(f"{_DOCX_W_NS}tr"):
                row_cells: list[str] = []
                for tc in tr.findall(f"{_DOCX_W_NS}tc"):
                    cell_parts = [
                        _extract_docx_paragraph_text(p)
                        for p in tc.findall(f"{_DOCX_W_NS}p")
                    ]
                    cell_text = " ".join(part.replace("\n", " ") for part in cell_parts if part).strip()
                    cell_text = re.sub(r"\s+", " ", cell_text)
                    row_cells.append(cell_text)
                if any(row_cells):
                    parsed_rows.append(row_cells)

            if not parsed_rows:
                continue

            if len(parsed_rows) == 1:
                line = " | ".join(cell for cell in parsed_rows[0] if cell)
                if line and line != last_line:
                    blocks.append(line)
                    last_line = line
                continue

            headers = parsed_rows[0]
            table_lines: list[str] = []
            for row_cells in parsed_rows[1:]:
                fields: list[str] = []
                for idx, val in enumerate(row_cells):
                    if not val:
                        continue
                    header = (
                        headers[idx].strip()
                        if idx < len(headers) and headers[idx].strip()
                        else f"Cột {idx + 1}"
                    )
                    fields.append(f"{header}: {val}")
                if fields:
                    table_lines.append(" | ".join(fields))

            if table_lines:
                blocks.append("\n".join(table_lines))
                last_line = table_lines[-1]

    return "\n\n".join(blocks).strip()


def load_excel_records(file_path: Path) -> list[dict[str, Any]]:
    """Load non-empty rows from an Excel workbook as structured per-row records."""
    from openpyxl import load_workbook

    workbook = load_workbook(file_path, read_only=True, data_only=True)
    records: list[dict[str, Any]] = []
    try:
        for sheet in workbook.worksheets:
            rows = list(sheet.iter_rows(values_only=True))
            if not rows:
                continue

            headers = [
                str(value).strip() if value is not None and str(value).strip() else f"Column {i + 1}"
                for i, value in enumerate(rows[0])
            ]

            for row_number, row in enumerate(rows[1:], start=2):
                fields: list[str] = []
                question_val = ""
                stt_val = ""
                category_val = ""

                for i, value in enumerate(row):
                    if value is None:
                        continue
                    val_str = str(value).strip()
                    if not val_str:
                        continue
                    header = headers[i] if i < len(headers) else f"Column {i + 1}"
                    fields.append(f"{header}: {val_str}")

                    header_lower = header.lower()
                    if not question_val and ("câu hỏi" in header_lower or "question" in header_lower):
                        question_val = val_str
                    if not stt_val and header_lower in {"stt", "no", "id"}:
                        stt_val = val_str
                    if not category_val and ("chủ đề" in header_lower or "category" in header_lower):
                        category_val = val_str

                if not fields:
                    continue

                if question_val:
                    prefix = f"#{stt_val}: " if stt_val else f"#{row_number}: "
                    short_q = question_val[:90].rstrip()
                    title = f"{file_path.stem} - {prefix}{short_q}"
                else:
                    title = f"{file_path.stem} - {sheet.title} #{row_number}"

                content = f"Sheet: {sheet.title}\n" + "\n".join(fields)
                records.append(
                    {
                        "row_number": row_number,
                        "sheet_name": sheet.title,
                        "title": title,
                        "content": content,
                        "category": category_val or "faq",
                    }
                )
    finally:
        workbook.close()

    return records


def _load_file_text(file_path: Path) -> str:
    """Extract text content from supported knowledge files."""
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        return "\n\n".join(text for text in pages if text)

    if suffix == ".docx":
        return extract_docx_text(file_path)

    if suffix in {".txt", ".md"}:
        return file_path.read_text(encoding="utf-8").strip()

    if suffix == ".xlsx":
        records = load_excel_records(file_path)
        return "\n\n---\n\n".join(rec["content"] for rec in records).strip()

    if suffix == ".xls":
        logger.warning(
            "Legacy .xls file '%s' is not supported without pandas; please convert it to .xlsx.",
            file_path.name,
        )
        return ""

    return ""


class KnowledgeService:
    """Coordinates SQLite knowledge CRUD, RAG index sync, and initial seeding."""

    def __init__(
        self,
        db: Database,
        rag_service: RAGService,
        data_dir: str,
        default_team_id: str,
        semantic_cache: Any = None,
    ) -> None:
        self.db = db
        self.rag_service = rag_service
        self.data_dir = Path(data_dir)
        self.default_team_id = default_team_id
        self.semantic_cache = semantic_cache

    def _invalidate_semantic_cache(self, team_id: str) -> None:
        if self.semantic_cache is not None and getattr(self.semantic_cache, "enabled", False):
            try:
                self.semantic_cache.invalidate_team(team_id)
            except Exception:
                logger.debug("Failed invalidating semantic cache for team=%s", team_id, exc_info=True)

    def list_items(
        self,
        team_id: str,
        *,
        item_type: str | None = None,
        search: str | None = None,
        is_active: bool | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> KnowledgeListResponse:
        """List knowledge items for a team."""
        total, rows = self.db.list_knowledge_items(
            team_id,
            item_type=item_type,
            search=search,
            is_active=is_active,
            limit=limit,
            offset=offset,
        )
        return KnowledgeListResponse(
            team_id=team_id,
            total=total,
            limit=limit,
            offset=offset,
            items=[KnowledgeResponse.model_validate(row) for row in rows],
        )

    def get_item(self, team_id: str, item_id: str) -> KnowledgeResponse | None:
        """Get a single team-scoped knowledge item."""
        row = self.db.get_knowledge_item(team_id, item_id)
        return KnowledgeResponse.model_validate(row) if row is not None else None

    def create_item(
        self,
        team_id: str,
        payload: KnowledgeCreate,
        *,
        sync_index: bool = True,
    ) -> KnowledgeResponse:
        """Create a knowledge item and rebuild the team RAG index if needed."""
        row = self.db.create_knowledge_item(
            team_id=team_id,
            title=payload.title,
            content=payload.content,
            item_type=payload.item_type,
            category=payload.category,
            tags=payload.tags,
            source=payload.source,
            is_active=payload.is_active,
        )
        if payload.item_type != "prompt":
            self.db.bump_knowledge_version(team_id)
            self._invalidate_semantic_cache(team_id)
            if sync_index and payload.is_active:
                self.rag_service.rebuild_team_index(team_id)
        return KnowledgeResponse.model_validate(row)

    def update_item(
        self,
        team_id: str,
        item_id: str,
        payload: KnowledgeUpdate,
        *,
        sync_index: bool = True,
    ) -> KnowledgeResponse | None:
        """Update a team-scoped knowledge item and sync the RAG index if needed."""
        existing = self.db.get_knowledge_item(team_id, item_id)
        if existing is None:
            return None

        updates = {
            k: v for k, v in payload.model_dump().items() if v is not None
        }
        updated = self.db.update_knowledge_item(team_id, item_id, **updates)
        if updated is None:
            return None

        if existing["item_type"] != "prompt" or updated["item_type"] != "prompt":
            self.db.bump_knowledge_version(team_id)
            self._invalidate_semantic_cache(team_id)
            if sync_index:
                self.rag_service.rebuild_team_index(team_id)

        return KnowledgeResponse.model_validate(updated)

    def delete_item(
        self,
        team_id: str,
        item_id: str,
        *,
        sync_index: bool = True,
    ) -> bool:
        """Delete a team-scoped knowledge item and sync the RAG index if needed."""
        existing = self.db.get_knowledge_item(team_id, item_id)
        if existing is None:
            return False

        deleted = self.db.delete_knowledge_item(team_id, item_id)
        if deleted and existing["item_type"] != "prompt":
            self.db.bump_knowledge_version(team_id)
            self._invalidate_semantic_cache(team_id)
            if sync_index:
                self.rag_service.rebuild_team_index(team_id)
        return deleted

    def get_active_prompts(self, team_id: str) -> list[str]:
        """Return active system prompt contents for a team."""
        rows = self.db.get_active_prompts(team_id)
        return [row["content"] for row in rows if row.get("content", "").strip()]

    def seed_default_data(self) -> int:
        """Seed the default DT Food prompt and data/ documents once if team is empty."""
        if self.db.count_knowledge_items(self.default_team_id) > 0:
            return 0

        seeded_count = 0
        seeded_indexable = 0

        self.db.create_knowledge_item(
            team_id=self.default_team_id,
            title="DT Food Default System Prompt",
            content=DEFAULT_DT_FOOD_SYSTEM_PROMPT,
            item_type="prompt",
            category="system_prompt",
            tags=["dtfood", "default"],
            source="seed:rag_engine.py",
            is_active=True,
        )
        seeded_count += 1

        if self.data_dir.is_dir():
            for file_path in sorted(self.data_dir.iterdir(), key=lambda p: p.name.lower()):
                if not file_path.is_file():
                    continue
                if file_path.name.startswith(("~", ".")):
                    continue
                suffix = file_path.suffix.lower()
                if suffix not in {".pdf", ".docx", ".txt", ".md", ".xlsx", ".xls"}:
                    continue

                lower_name = file_path.name.lower()
                item_type = "faq" if ("faq" in lower_name or "câu hỏi" in lower_name) else "document"

                if suffix == ".xlsx":
                    try:
                        records = load_excel_records(file_path)
                    except Exception as exc:
                        logger.warning("Failed to seed Excel file %s: %s", file_path, exc)
                        continue
                    for rec in records:
                        self.db.create_knowledge_item(
                            team_id=self.default_team_id,
                            title=rec["title"],
                            content=rec["content"],
                            item_type=item_type,
                            category=rec["category"],
                            tags=["seed", "xlsx"],
                            source=f"seed:{file_path.name}#row-{rec['row_number']}",
                            is_active=True,
                        )
                        seeded_count += 1
                        seeded_indexable += 1
                    continue

                try:
                    content = _load_file_text(file_path)
                except Exception as exc:
                    logger.warning("Failed to seed file %s: %s", file_path, exc)
                    continue

                if not content:
                    continue

                self.db.create_knowledge_item(
                    team_id=self.default_team_id,
                    title=file_path.stem,
                    content=content,
                    item_type=item_type,
                    category="seed",
                    tags=["seed", suffix.lstrip(".")],
                    source=f"seed:{file_path.name}",
                    is_active=True,
                )
                seeded_count += 1
                seeded_indexable += 1

        if seeded_indexable > 0:
            self.rag_service.rebuild_team_index(self.default_team_id)

        return seeded_count
