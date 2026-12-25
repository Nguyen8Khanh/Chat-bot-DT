# DT Chatbot API

Multi-team RAG & AI Chatbot service powered by **FastAPI**, **LangChain**, **Groq**, **Pure-Python Vector + BM25 (RRF)**, and **SQLite**, with lightweight HTTP API embeddings (zero PyTorch/FAISS), offline Vietnamese phone/address validation, **Facebook Messenger**, **Google Sheets**, **Render Free Tier (Docker)**, and **Cloudflare Tunnel** deployment.

Dịch vụ Chatbot AI & RAG đa nhóm (multi-team) hỗ trợ quản lý tri thức (CRUD Knowledge API), tìm kiếm lai BM25 + Vector thuần Python (RRF) dùng API embedding nhẹ (chạy mượt trên Render Free Tier 512MB RAM), xác thực SĐT & địa chỉ hành chính Việt Nam offline, lưu lịch sử hội thoại theo người dùng/phiên chat và triển khai nhanh qua Render hoặc Docker Compose + Cloudflare Tunnel.

---

## 1. Architecture / Kiến trúc hệ thống

- **API Layer (`app/routers/`)**:
  - `GET /`, `GET /health`, `GET /health/ready`, `GET /health/providers` — Service info, liveness, readiness (DB/FAISS/workers), and non-sensitive provider capabilities.
  - `/v1/knowledge` (`GET`, `POST`, `PUT`, `DELETE`, `POST /v1/knowledge/reindex`) — Team-scoped Knowledge CRUD (`prompt`, `document`, `faq`, `policy`) with optional `?sync_index=false` for batch imports.
  - `/v1/chat`, `/v1/conversations/{conversation_id}` — Conversational RAG endpoint (with first-time `welcome_message`, history TTL, small-talk handling, and anti-echo guardrails) & history lookup.
  - `/v1/queue/status`, `/v1/metrics`, `/v1/orders`, `/v1/orders/outbox/{id}/replay`, `/v1/auth/keys*` — Team-authenticated operations, reconciliation, metrics (`p50`/`p95`), and hashed API key management.
  - `/webhook`, `/webhook/messenger` *(optional, `ENABLE_MESSENGER=true`)* — Facebook Messenger webhook with `X-Hub-Signature-256` HMAC verification (`MESSENGER_APP_SECRET`) backed by SQLite persistent queue (`messenger_queue`).
- **Enterprise & Local-First Guide:** See [docs/ENTERPRISE_UPGRADE.md](docs/ENTERPRISE_UPGRADE.md) for local-first setup, backup/restore, worker operations, SQLite single-instance limits, and paid provider/PostgreSQL/Redis migration paths.
- **Core Services (`app/services/`)**:
  - `Database` (`app/db.py`) — Thread-safe SQLite (WAL mode) storing `knowledge_items` and `chat_messages` isolated by `team_id`, with TTL filtering (`CHAT_HISTORY_TTL_HOURS`).
  - `Embeddings` (`app/services/embeddings.py`) — Lightweight `httpx`-based embedding clients supporting **Gemini** (`gemini-embedding-001`), **OpenAI-compatible** (`/v1/embeddings`), **HuggingFace Inference**, or **BM25-only fallback** (`EMBEDDING_PROVIDER=none` or when no API key is configured) — zero PyTorch, Sentence-Transformers, or FAISS dependencies.
  - `RAGService` (`app/services/rag_service.py`) — Per-team hybrid search combining pure-Python Okapi **BM25** (accented + accent-stripped Vietnamese) and a lightweight pure-Python persistent cosine-similarity vector store (`index.json`) via **Reciprocal Rank Fusion (RRF)**, phonetic/fuzzy typo correction, automatic BM25 fallback if embedding APIs fail, lazy index rebuild, and non-blocking disk warm-up (`WARMUP_ON_STARTUP=true`).
  - `KnowledgeService` (`app/services/knowledge_service.py`) — Knowledge CRUD, structure-aware DOCX table extraction, PDF parsing via `pypdf`, per-row `.xlsx` FAQ ingestion via `openpyxl`, automatic index sync, and startup seeding from `data/` for `DEFAULT_TEAM_ID`.
  - `Validators` (`app/services/validators.py`) — Offline Vietnamese mobile carrier phone validator (`validate_phone_number`) and 63/34-province administrative address validator (`validate_address`) backed by `app/data/vn_admin_divisions.json.gz`, exposed as `validate_order_info`.
  - `ChatService` (`app/services/chat_service.py`) — Combines active team `prompt` entries, query rewriting for follow-ups, hybrid RAG, `validate_order_info`, optional Google Sheets order tool (`ENABLE_GOOGLE_SHEET=true`), Groq or OpenAI-compatible LLM backend, and per-conversation locking/history.

---

## 2. LLM, Embedding & Behavior Config / Cấu hình hệ thống

The service supports both **Groq** (`LLM_PROVIDER=groq`, default) and any **OpenAI-compatible `/v1/chat/completions`** server (`LLM_PROVIDER=openai_compatible`, e.g., vLLM, SGLang, Ollama, LM Studio):

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_PROVIDER` | `groq` | `groq` or `openai_compatible` (`openai` alias) |
| `GROQ_API_KEY` / `GROQ_MODEL` | `""` / `qwen/qwen3.8-27b` | Groq API credentials & model (when `LLM_PROVIDER=groq`) |
| `LLM_BASE_URL` | `""` | Endpoint URL, e.g. `http://your-vps:8000/v1` or `http://your-vps:8000/v1/chat/completions` |
| `LLM_API_KEY` | `""` | Optional bearer key for the OpenAI-compatible server |
| `LLM_MODEL` | `""` | Model name served by your endpoint (e.g. `Qwen3-VL-4B`) |
| `LLM_USE_TOOL_CALLING` | `true` | `true`: LangChain tool-calling agent; `false`: direct RAG context injection |
| `EMBEDDING_PROVIDER` | `gemini` | `gemini`, `openai_compatible` (`openai`), `huggingface` (`hf`), or `none` (`disabled`/`off`/`bm25` for BM25-only) |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model name for the selected provider |
| `GEMINI_API_KEY` | `""` | Google AI Studio API key when `EMBEDDING_PROVIDER=gemini` |
| `EMBEDDING_API_KEY` | `""` | Generic embedding API key override (takes precedence over `GEMINI_API_KEY` / `HF_TOKEN`) |
| `EMBEDDING_BASE_URL` | `""` | Optional custom embedding endpoint URL (e.g., self-hosted OpenAI-compatible server) |
| `EMBEDDING_TIMEOUT_SECONDS` | `20.0` | HTTP timeout (seconds) for remote embedding API requests |
| `HF_TOKEN` | `""` | HuggingFace Inference token when `EMBEDDING_PROVIDER=huggingface` |
| `WARMUP_ON_STARTUP` | `true` | Preload default team BM25 corpus and existing `index.json` from disk on boot (no remote calls) |
| `KEEPALIVE_ENABLED` | `auto` | In-app self-ping mode: `auto` (on for non-localhost URLs, off when `APP_ENV=test`), `true`, or `false` |
| `KEEPALIVE_URL` | `""` | Optional target URL override for keep-alive pings (defaults to Render's `RENDER_EXTERNAL_URL`) |
| `KEEPALIVE_INTERVAL_SECONDS` | `600` | Interval in seconds between in-app keep-alive pings (10 minutes; minimum `30`) |
| `GOOGLE_CREDENTIALS_JSON` | `""` | Raw or base64-encoded Google Service Account JSON for cloud deployments (Render) |
| `CHAT_HISTORY_LIMIT` / `CHAT_HISTORY_TTL_HOURS` | `10` / `6.0` | Max recent messages & active context window (hours) passed to LLM |
| `CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins |
| `WIDGET_VISITOR_RATE_LIMIT_PER_MINUTE` | `30` | Max `/v1/widget/chat` requests per minute per `(widget_key, client_ip)` |
| `MESSENGER_APP_SECRET` | `""` | Meta App Secret for `X-Hub-Signature-256` webhook verification |
| `LITESTREAM_ENABLED` | `auto` | SQLite R2 replication mode: `auto` (enables when all required vars are set), `true`, or `false` |
| `LITESTREAM_BUCKET` | `""` | Cloudflare R2 / S3-compatible bucket name for Litestream backups |
| `LITESTREAM_ENDPOINT` | `""` | S3-compatible endpoint URL (optional if `R2_ACCOUNT_ID` is set) |
| `R2_ACCOUNT_ID` | `""` | Raw Cloudflare Account ID only (not the full `https://...r2.cloudflarestorage.com` URL; use `LITESTREAM_ENDPOINT` for a full URL, though full R2 URLs are auto-normalized) |
| `LITESTREAM_REGION` | `auto` | S3 region (`auto` for Cloudflare R2) |
| `LITESTREAM_PATH` | `chatbot.db` | Replica object path inside the bucket |
| `LITESTREAM_ACCESS_KEY_ID` | `""` | R2 / S3 API Access Key ID (Object Read & Write) |
| `LITESTREAM_SECRET_ACCESS_KEY` | `""` | R2 / S3 API Secret Access Key |
| `LITESTREAM_SYNC_INTERVAL` | `1s` | Interval for syncing SQLite WAL frames to R2 |

---

## 3. Team App Key Authentication / Xác thực theo Team

Configure `APP_API_KEYS` in `.env` using either format:

- Comma-separated: `APP_API_KEYS=dtfood:dtfood-app-key-2026,team2:team2-key`
- JSON object: `APP_API_KEYS={"dtfood":"dtfood-app-key-2026"}`

Clients pass the team key via `Authorization: Bearer <app_api_key>` or `X-API-Key: <app_api_key>` (also supported via the **Authorize** button in Swagger UI `/docs`):

- `/v1/knowledge*` **always requires** a valid team API key (`401` if missing, `403` if invalid).
- `/v1/chat` and `/v1/conversations/{id}` use the authenticated team if a key is provided; if omitted and `REQUIRE_AUTH_FOR_CHAT=false` (default), requests route to `DEFAULT_TEAM_ID`.

---

## 4. Knowledge CRUD API (`/v1/knowledge`)

Supported `item_type` values: `prompt`, `document`, `faq`, `policy`.
- Items with `item_type: "prompt"` are injected into the team's system prompt.
- Items with `item_type` in `["document", "faq", "policy"]` are indexed into the team's pure-Python vector (`index.json`) + BM25 store. Pass `?sync_index=false` on bulk `POST`/`PUT`/`DELETE` calls and run `POST /v1/knowledge/reindex` once at the end.

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/v1/knowledge` | List team items (`item_type`, `search`, `is_active`, `limit`, `offset`) |
| `POST` | `/v1/knowledge` | Create a knowledge item (`201 Created`, optional `?sync_index=true\|false`) |
| `POST` | `/v1/knowledge/reindex` | Rebuild team vector + BM25 index from SQLite |
| `GET` | `/v1/knowledge/{knowledge_id}` | Get a single item by ID |
| `PUT` | `/v1/knowledge/{knowledge_id}` | Update item fields (`?sync_index=true\|false`) |
| `DELETE` | `/v1/knowledge/{knowledge_id}` | Delete item (`?sync_index=true\|false`) |

---

## 5. Chat API (`/v1/chat`)

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/v1/chat` | Send a question and receive RAG + LLM answer with `welcome_message` (turn 1) and `sources` |
| `GET` | `/v1/conversations/{conversation_id}?user_id=...` | Fetch saved conversation history |

---

## 6. Web Popup Chat Widget (`/widget/embed.js`)

Embed a Shadow DOM floating chat popup onto any website with a single `<script>` tag (zero external CSS/JS dependencies, mobile responsive, conversation persistence in `localStorage`, quick replies, markdown links, and escalation support contacts).

> [!NOTE]
> No demo HTML page is bundled on the server. To test locally, create any local `.html` file containing the `<script>` tag below (or paste it into your target site / browser console) pointing at your running server.

### Single-Line Embed Snippets

**Production mode (recommended — team-scoped `widget_key` + origin allowlist):**

```html
<script src="https://your-api-domain.com/widget/embed.js" data-widget-key="wgt_your_public_widget_key" defer></script>
```

**Quick `dtfood` default mode (when `REQUIRE_AUTH_FOR_CHAT=false`):**

```html
<script src="http://localhost:8000/widget/embed.js" defer></script>
```

*(You may also pass `data-widget-key="default"` explicitly.)*

### Supported `data-*` Attributes

Config precedence is: `DEFAULTS` -> `GET /v1/widget/config` -> `window.DTChatWidgetConfig` -> `data-*` script attributes.

| Attribute | Description | Default |
| --- | --- | --- |
| `data-widget-key` | Public `wgt_...` key (or `"default"` / omitted for `DEFAULT_TEAM_ID`) | `""` |
| `data-api-base` | Override API base URL (auto-detected from the script `src` origin) | Script origin |
| `data-title` | Header title | `"Siêu Thị DT"` |
| `data-subtitle` | Header subtitle | `"Trợ lý AI hỗ trợ 24/7"` |
| `data-primary-color` | 6-digit hex accent color (`#RRGGBB`) | `"#0F766E"` |
| `data-position` | Launcher position: `bottom-right` or `bottom-left` | `"bottom-right"` |
| `data-avatar-url` | Optional `http://` or `https://` avatar image URL | `""` |
| `data-welcome-message` | Initial greeting bubble shown when opening a fresh chat | Team/system greeting |
| `data-teaser-text` | Teaser tooltip next to launcher (set `""` to disable) | `"Cần tư vấn sản phẩm? Nhắn em ngay nhé!"` |
| `data-placeholder` | Composer input placeholder | `"Nhập câu hỏi của bạn..."` |
| `data-open` | Auto-open popup on load (`"true"` / `"false"`) | `"false"` |
| `data-show-sources` | Show RAG source chips under assistant replies (`"true"` / `"false"`) | `"false"` |

### `window.DTChatWidget` JavaScript API

| Method / Property | Description |
| --- | --- |
| `DTChatWidget.open()` | Open the chat popup window |
| `DTChatWidget.close()` | Close the chat popup window |
| `DTChatWidget.toggle()` | Toggle open/closed state |
| `DTChatWidget.reset()` | Clear saved widget conversation ID and start a fresh session |
| `DTChatWidget.send(text)` | Open the widget if closed and send a message programmatically (returns a `Promise`) |
| `DTChatWidget.isOpen()` | Return `true` if the popup is currently open, else `false` |
| `DTChatWidget.destroy()` | Unmount the widget DOM and clean up listeners |
| `DTChatWidget.version` | Widget script version string (`"1.0.0"`) |

### Widget Management API (`/v1/widgets`)

All `/v1/widgets*` endpoints require a team API key (`Authorization: Bearer <app_api_key>` or `X-API-Key: <app_api_key>`).

```bash
# 1. Create a widget (returns id and public widget_key starting with wgt_)
curl -X POST http://localhost:8000/v1/widgets \
  -H "Authorization: Bearer dtfood-app-key-2026" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Main Storefront",
    "allowed_origins": ["https://shop.vn", "https://*.shop.vn"],
    "title": "Siêu Thị DT",
    "primary_color": "#0F766E",
    "position": "bottom-right",
    "quick_replies": ["Tư vấn sản phẩm nổi bật", "Phí giao hàng"],
    "support_contacts": {
      "hotline": "0909123456",
      "zalo_url": "https://zalo.me/dtfood"
    }
  }'

# 2. List team widgets
curl http://localhost:8000/v1/widgets \
  -H "Authorization: Bearer dtfood-app-key-2026"

# 3. Get one widget by ID
curl http://localhost:8000/v1/widgets/<widget_id> \
  -H "Authorization: Bearer dtfood-app-key-2026"

# 4. Partial update
curl -X PUT http://localhost:8000/v1/widgets/<widget_id> \
  -H "Authorization: Bearer dtfood-app-key-2026" \
  -H "Content-Type: application/json" \
  -d '{"primary_color": "#1D4ED8", "is_active": true}'

# 5. Rotate public widget_key (immediately invalidates the old wgt_ key)
curl -X POST http://localhost:8000/v1/widgets/<widget_id>/rotate-key \
  -H "Authorization: Bearer dtfood-app-key-2026"

# 6. Delete a widget
curl -X DELETE http://localhost:8000/v1/widgets/<widget_id> \
  -H "Authorization: Bearer dtfood-app-key-2026"
```

### Security Guidance

- **Keep `APP_API_KEYS` secret; `widget_key` is public**: Never put an `APP_API_KEYS` secret in HTML or frontend JavaScript. A `widget_key` (`wgt_...`) is designed to be embedded in client HTML and is strictly isolated — it can only call `/v1/widget/config`, `/v1/widget/chat`, and `/v1/widget/conversations/{id}`, and is rejected (`403`) on `/v1/knowledge`, `/v1/orders`, `/v1/metrics`, `/v1/auth/keys`, and `/v1/widgets`.
- **Configure `allowed_origins`**: For production widgets, set `allowed_origins` to exact origins (`"https://shop.vn"`) or subdomain wildcards (`"https://*.shop.vn"`). Leave empty (`[]`) or `["*"]` only for development or open embeds.
- **Public config sanitization & rate limits**: `GET /v1/widget/config` never exposes `team_id`, `id`, or `allowed_origins`, and `POST /v1/widget/chat` enforces per-visitor rate limiting (`WIDGET_VISITOR_RATE_LIMIT_PER_MINUTE=30`).

---

## 7. Google Sheets Order Integration / Ghi đơn hàng vào Google Sheet

1. Copy `credentials.json.example` to `credentials.json` and replace its placeholder fields with your real **Google Cloud Service Account JSON key** (from a project with **Google Sheets API** enabled).
2. Share the target Google Sheet (`GOOGLE_SHEET_ID`) as **Editor** with the `client_email` inside `credentials.json`.
3. Create a worksheet tab named **`DonHang`** (exact spelling). Orders append 9 columns:
   `Thời gian | Họ tên | SĐT | Địa chỉ | Sản phẩm | Số lượng | Tổng tiền | Phương thức thanh toán | Trạng thái`
4. Set `ENABLE_GOOGLE_SHEET=true` and `GOOGLE_SHEET_ID=...` in `.env` (uncomment `- "./credentials.json:/app/credentials.json:ro"` in `docker-compose.yml` for local Docker, or set `GOOGLE_CREDENTIALS_JSON` with the raw or base64-encoded JSON string on Render / cloud platforms).

---

## 8. Local Development / Chạy cục bộ

Prerequisites: Python `>=3.12` and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Copy env template and configure GROQ_API_KEY / APP_API_KEYS
cp .env.example .env

# 2. Install dependencies
uv sync

# 3. Start API server
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 4. Run test suite
uv run pytest -v
```

Interactive Swagger docs: `http://localhost:8000/docs`

---

## 9. Docker Compose & Cloudflare Tunnel

```bash
# Build and start API + Cloudflare Quick Tunnel
docker compose up -d --build

# Check container health
docker compose ps

# Named Tunnel (when CLOUDFLARE_TUNNEL_TOKEN is set in .env)
docker compose --profile named-tunnel up -d --build api cloudflared-named
```

Persistent SQLite DB and per-team vector indices (`index.json`) are stored in the `chatbot_storage` Docker volume mounted at `/app/storage`.

---

## 10. Render Deployment (Free Tier / Docker)

The repository is pre-configured for **Render Free Tier (512 MB RAM)** using lightweight HTTP API embeddings and a pure-Python cosine vector store + Okapi BM25.

### Option A — Render Blueprint (`render.yaml`)
1. Push this repository to GitHub/GitLab.
2. In the Render Dashboard, choose **New + -> Blueprint**, select your repo, and Render will automatically detect `render.yaml` (`type: web`, `runtime: docker`, `plan: free`, `healthCheckPath: /health`).
3. Fill in the secret environment variables marked `sync: false`:
   - **Required for chat**: `GROQ_API_KEY`, `APP_API_KEYS` (e.g. `dtfood:your-strong-secret`)
   - **Recommended for semantic + BM25 hybrid search**: `GEMINI_API_KEY` (default `EMBEDDING_PROVIDER=gemini`, `EMBEDDING_MODEL=gemini-embedding-001`), or switch to `EMBEDDING_PROVIDER=openai_compatible` / `huggingface` / `none` (BM25-only, no embedding key needed)
   - **Optional (Google Sheets)**: set `ENABLE_GOOGLE_SHEET=true`, `GOOGLE_SHEET_ID`, and `GOOGLE_CREDENTIALS_JSON` (paste the raw service account JSON or its base64-encoded string — no file mount required)

### Option B — Manual Docker Web Service
Create a **Web Service** with **Runtime: Docker**, **Instance Type: Free**, **Health Check Path: `/health`**, and configure the same environment variables above.

### Keep-Alive (Preventing 15-Minute Free Tier Spin-Down)
- **Dual keep-alive**:
  - **In-app 10-minute self-pinger**: Enabled automatically on Render (`KEEPALIVE_ENABLED=auto`, `KEEPALIVE_INTERVAL_SECONDS=600`) whenever Render injects `RENDER_EXTERNAL_URL` (or you set `KEEPALIVE_URL`). It pings `KEEPALIVE_PATH` (`/health`) after the first interval so startup is never blocked, logs each successful ping at `INFO` level, and exposes non-sensitive worker stats under `checks.keepalive` on `/health/ready` (alongside `checks.workers.keepalive_running`).
  - **External 5-minute Cloudflare Worker Cron Trigger**: `workers/keepalive/` deploys the `chat-bot-dt-keepalive` Worker on a `*/5 * * * *` cron schedule to wake and keep the Render service warm independently of the in-app loop.
- **Worker endpoints & manual check**:
  - `GET /status` (or `GET /`): returns the worker metadata, configured `target_url`, cron `schedule` (`*/5 * * * *`), and available endpoints.
  - `GET /ping` or `POST /ping`: triggers an immediate keep-alive GET to the target URL with retry and returns HTTP `200` on success (`502` on failure) with ping diagnostics.
- **Important caveat**: Keep-alive prevents 15-minute idle spin-down (and fits within Render's 750 free hours/month for 1 web service), though Render may still periodically restart or redeploy free containers. Enabling Litestream + Cloudflare R2 (below) preserves `chatbot.db` across restarts and redeploys; without it, Render's ephemeral disk resets `/app/storage`.

### SQLite Persistence (Litestream + Cloudflare R2, 0 VND)
1. Create a **Cloudflare R2** bucket (Free tier: 10 GB/month).
2. Create an **R2 API Token** with **Object Read & Write** permission scoped to that bucket.
3. Set these Render environment variables (`LITESTREAM_ENABLED=auto` is already configured in `render.yaml`, along with `LITESTREAM_REGION=auto`, `LITESTREAM_PATH=chatbot.db`, and `LITESTREAM_SYNC_INTERVAL=1s`):
   - `LITESTREAM_BUCKET`
   - `R2_ACCOUNT_ID` (raw Cloudflare Account ID only, not the full `https://...r2.cloudflarestorage.com` URL; use `LITESTREAM_ENDPOINT` for a full URL, though full R2 URLs in `R2_ACCOUNT_ID` are auto-normalized)
   - `LITESTREAM_ACCESS_KEY_ID`
   - `LITESTREAM_SECRET_ACCESS_KEY`
4. Verify persistence in Render deploy logs and by calling `GET /health/ready` (`checks.litestream.active: true`).
5. **Restore & local safety notes**:
   - `RAGService` automatically rebuilds the BM25 + vector index from the restored `chatbot.db`.
   - Local Docker Compose continues using the `chatbot_storage` volume safely (`-if-db-not-exists` never overwrites an existing local DB).
   - Avoid writing to the DB during the brief ~2–3s zero-downtime deploy overlap when old and new Render containers run concurrently.

### Render Runtime Notes
- **Automatic `$PORT` binding**: Render injects `PORT` (typically `10000`). The container entrypoint (`/app/scripts/docker-entrypoint.sh`) launches Uvicorn with `--host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips '*'`, so both Render (`$PORT`) and local Docker (`8000`) work out of the box (and wraps Uvicorn via `litestream replicate` as PID 1 when Litestream is active).
- **Low Memory Footprint (< 512 MB RAM)**: Removing `torch`, `sentence-transformers`, `faiss-cpu`, `langchain-community`, and `pandas` keeps image builds fast and runtime RAM well below Render's 512 MB limit. Startup warm-up only loads local disk files (no blocking external API calls), so `/health` passes immediately.
- **Ephemeral Filesystem & Seeding Knowledge**: Render Free Tier has no persistent disk, and `data/` is intentionally excluded from the Docker image. With **Litestream + Cloudflare R2** enabled, `chatbot.db` persists across restarts/redeploys and `RAGService` rebuilds `index.json` + BM25 automatically. Without Litestream, `/app/storage` resets on redeploy or cold restart — re-seed knowledge via `POST /v1/knowledge` (use `?sync_index=false` for bulk uploads, then call `POST /v1/knowledge/reindex` once at the end), or attach a Render Persistent Disk mounted at `/app/storage` on a paid plan.
