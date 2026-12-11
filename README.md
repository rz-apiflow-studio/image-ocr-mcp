# Image OCR, Receipt/Invoice & QR/Barcode Extractor MCP

[![Glama MCP Server](https://glama.ai/mcp/servers/rz-apiflow-studio/image-ocr-mcp/badge)](https://glama.ai/mcp/servers/rz-apiflow-studio/image-ocr-mcp)

Extract clean **Image to Text (OCR)** across 10 languages, decode **QR Codes & Barcodes**, and run optional **Receipt/Invoice** structured extraction from public URLs or Base64 images — available in **Batch mode** and real-time **Standby HTTP / MCP (Model Context Protocol)** mode.

Engineered with **Tesseract Fast (`tessdata_fast`)** + **libzbar0** + **Pillow** (zero OpenCV bloat, `OMP_THREAD_LIMIT=1`) to run reliably inside **512 MB RAM** with built-in **IP-pinned SSRF protection** and **25MP decompression-bomb guards**.

---

## Key Features

- **Multi-Language OCR (`pytesseract` + `tessdata_fast`)**:
  - Built-in support for Top 10 languages: `eng`, `chi_sim`, `deu`, `fra`, `spa`, `por`, `ita`, `jpn`, `kor`, `rus` (mixable via `+`, e.g., `eng+chi_sim`).
  - Outputs raw `text`, clean LLM-ready `markdown`, `averageConfidence`, `charCount`, `wordCount`, and `lineCount`.
  - Optional automatic Pillow grayscale + autocontrast preprocessing for photos and scans.
- **QR Code & Barcode Decoder (`pyzbar` / `zbar`)**:
  - Automatically decodes **QR Code**, **EAN-13**, **UPC-A**, **Code128**, **Code39**, **PDF417**, and more into `barcodes: [{ "type": "...", "data": "..." }]`.
- **Heuristic Receipt & Invoice Extractor (`extractReceipt: true`)**:
  - Extracts `vendor`, `date`, `invoiceNumber`, `currency`, `subtotal`, `tax`, `total`, and `lineItems` directly from OCR text.
  - Explicitly includes `extractionMode: "heuristic"` and a `disclaimer` field for transparent downstream workflows.
- **Pro AI Multimodal Mode (`aiStructuredMode: true` — Gemini 2.5 Flash)**:
  - Optional high-accuracy multimodal extraction for **handwriting**, **complex multi-column tables**, **skewed receipts**, and **invoices**.
  - Returns `documentType` (`receipt`, `invoice`, `form`, `table`, `handwritten`, `general`), clean `markdown`, and structured `structuredData` (`vendor`, `date`, `invoiceNumber`, `currency`, `subtotal`, `tax`, `total`, `lineItems`, `tables`) with `extractionMode: "ai_gemini_flash"`.
  - **Dual-Key & Automatic Fallback**: Use our managed Pro AI key (`$0.02/image`, zero setup) OR bring your own `geminiApiKey` (BYOK, standard `$0.005/image`). If Gemini ever rate-limits or times out, the Actor automatically degrades to local Tesseract OCR with **$0 AI surcharge**.
- **Dual Input Modes**: Public **HTTP/HTTPS URLs** or inline **Base64** payloads (PNG, JPEG, WebP, BMP, TIFF, GIF; up to 20 MB each).
- **Dual Runtime: Batch + Standby HTTP / MCP**:
  - **Batch Mode**: Process lists of URLs and Base64 images into an Apify Dataset.
  - **Standby Mode**: Fast HTTP API (`GET /health`, `POST /ocr`) and **MCP JSON-RPC 2.0** (`POST /mcp` exposing `extract_image_ocr`) for Claude Desktop, Cursor, LangChain, CrewAI, and custom AI agents.

---

## Security & 512MB Memory Safety

- **IP-Pinned SSRF Protection**: Blocks non-HTTP(S) schemes, `localhost`, `.local`, `.internal`, RFC 1918 private networks, loopback, CGNAT (`100.64.0.0/10`), and cloud metadata (`169.254.169.254`) across up to 3 manually validated redirect hops, connecting directly to validated public IPs with `Host` and TLS SNI.
- **Decompression-Bomb & Size Caps**: Enforces `Image.MAX_IMAGE_PIXELS = 25,000,000` (25MP), hard 20 MB streaming download limit, automatic proportional downscaling for images exceeding 3,500px long edge, and `asyncio.Semaphore(2)` concurrency protection in Standby mode.
- **Ephemeral Processing**: Temporary image files are immediately deleted after extraction; no images are retained or sent to third-party AI APIs.

---

## Input Example (Batch Mode)

```json
{
  "urls": [
    "https://example.com/receipt.jpg"
  ],
  "images": [
    {
      "filename": "label.png",
      "base64": "iVBORw0KGgoAAAANSUhEUgAA..."
    }
  ],
  "languages": "eng",
  "enableBarcode": true,
  "extractReceipt": true,
  "autoPreprocess": true
}
```

## Standby HTTP & MCP Usage

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/health` | `GET` | Health check (`{"status": "ok"}`) |
| `/ocr` | `POST` | Direct JSON API for OCR, barcode & receipt extraction |
| `/mcp` | `POST` | MCP JSON-RPC 2.0 endpoint (`initialize`, `tools/list`, `tools/call` -> `extract_image_ocr`) |

---

## Transparent Pay-Per-Event (PPE) Pricing

- **`apify-actor-start`**: Standard platform startup event (`$0.001`).
- **`image-processed`**: `$0.005` per successfully processed image in Standard local Tesseract OCR mode or BYOK (`geminiApiKey`) mode.
- **`ai-extraction` (Pro AI Mode)**: `$0.02` per image when `aiStructuredMode: true` succeeds using our managed Gemini 2.5 Flash key (replaces `image-processed` — **never double-charged**).
- **Zero-Charge & Graceful Fallback Guarantee**:
  - If Gemini Pro Mode hits a timeout, 429, or 5xx, it automatically falls back to local Tesseract OCR and charges only `$0.005` (`image-processed`), **never `$0.02`**.
  - Corrupted images, decompression bombs, SSRF-blocked URLs, failed downloads, and empty images incur **$0** processing charges.
