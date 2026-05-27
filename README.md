# Sentiment Analyzer — HuggingFace Transformers.js

A browser-based sentiment analysis app that runs the **DistilBERT SST-2 model entirely in your browser** using [Transformers.js](https://huggingface.co/docs/transformers.js). No API key, no server, no CORS issues.

## How It Works

- Uses `@huggingface/transformers` (Transformers.js v3) via CDN
- Model: `Xenova/distilbert-base-uncased-finetuned-sst-2-english`
- Runs inference via **WebAssembly (WASM)** directly in the browser
- Model (~25MB) is downloaded once from HuggingFace CDN and **cached in your browser**
- Subsequent loads are instant and work **fully offline**

## Features

- Zero setup — no API key, no backend, no Python
- Real DistilBERT SST-2 transformer model running locally
- POSITIVE / NEGATIVE classification with confidence scores
- Per-label score breakdown bars
- Example buttons and analysis history
- Fully responsive dark-theme UI

## Tech Stack

| Layer | Technology |
|-------|-----------|
| AI Model | `Xenova/distilbert-base-uncased-finetuned-sst-2-english` |
| Inference | Transformers.js v3 (WebAssembly, in-browser) |
| Frontend | HTML5, CSS3, Vanilla JavaScript (ES Modules) |
| Fonts | Sora + DM Mono (Google Fonts) |

## Project Structure

```
sentiment-analyzer/
├── index.html   — App markup and layout
├── style.css    — Styling (dark theme, responsive)
├── app.js       — Transformers.js pipeline + UI logic (ES Module)
└── README.md    — This file
```

## Setup

**No setup needed.** Just serve the files over HTTP and open in a browser.

### Option A — VS Code Live Server
1. Install the **Live Server** extension in VS Code
2. Right-click `index.html` → **Open with Live Server**
3. Opens at `http://127.0.0.1:5500`

### Option B — Node.js
```bash
npx serve .
```

### Option C — Python
```bash
python -m http.server 8080
```

> **Important:** Must be served over `http://` (not opened as `file:///`). ES Modules require HTTP.

## First Load

On first use the model (~25MB) downloads from the HuggingFace CDN. A download progress indicator is shown. After that, the model is cached in your browser and loads instantly.

## Usage

1. Open the app in a browser
2. Wait for "✅ Model ready" status
3. Type or paste any text
4. Click **Analyze Sentiment** (or press `Ctrl+Enter`)

## Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `Ctrl + Enter` / `Cmd + Enter` | Run analysis |

## License

MIT — free to use, modify, and distribute.
