/**
 * Sentiment Analyzer
 * Uses @huggingface/transformers (Transformers.js) to run
 * Xenova/distilbert-base-uncased-finetuned-sst-2-english
 * entirely IN THE BROWSER via WebAssembly — no API key, no CORS.
 *
 * First run: model (~25MB) downloads from HuggingFace CDN and is cached.
 * Subsequent runs: instant, works fully offline.
 */

import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.0";

// Use browser cache for model files
env.useBrowserCache = true;
env.allowLocalModels = false;

const MODEL_ID = "Xenova/distilbert-base-uncased-finetuned-sst-2-english";

// ── Example texts ──────────────────────────────────────────────
const EXAMPLES = {
  positive: "I absolutely loved this product! The quality exceeded all my expectations and the customer service was outstanding. Highly recommend to everyone!",
  negative: "Terrible experience from start to finish. The product broke after two days, and customer support was completely unhelpful. Total waste of money.",
  mixed:    "The restaurant had a nice atmosphere and the staff were friendly, but the food was disappointing and overpriced for what you get."
};

// ── Sentiment display config ───────────────────────────────────
const SENTIMENT_CONFIG = {
  POSITIVE: { emoji: "😊", color: "#4ade80", bg: "rgba(74,222,128,0.12)", label: "Positive" },
  NEGATIVE: { emoji: "😞", color: "#f87171", bg: "rgba(248,113,113,0.12)", label: "Negative" },
  NEUTRAL:  { emoji: "😐", color: "#94a3b8", bg: "rgba(148,163,184,0.12)", label: "Neutral"  },
  MIXED:    { emoji: "🤔", color: "#fbbf24", bg: "rgba(251,191,36,0.12)",  label: "Mixed"    }
};

// ── State ──────────────────────────────────────────────────────
const history = [];
let classifier = null;

// ── DOM references ─────────────────────────────────────────────
const inputEl        = document.getElementById("input-text");
const analyzeBtn     = document.getElementById("analyze-btn");
const loadingEl      = document.getElementById("loading");
const loadingMsg     = document.getElementById("loading-msg");
const errorEl        = document.getElementById("error");
const resultArea     = document.getElementById("result-area");
const historySection = document.getElementById("history-section");
const historyList    = document.getElementById("history-list");
const modelStatus    = document.getElementById("model-status");

// ── Example buttons ────────────────────────────────────────────
document.querySelectorAll(".example-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    inputEl.value = EXAMPLES[btn.dataset.type] || "";
    inputEl.focus();
  });
});

// ── Keyboard shortcut ──────────────────────────────────────────
inputEl.addEventListener("keydown", e => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) analyze();
});

analyzeBtn.addEventListener("click", analyze);

// ── Load model on page ready ───────────────────────────────────
async function loadModel() {
  modelStatus.textContent = "⏳ Loading model…";
  modelStatus.style.color = "var(--mixed)";
  try {
    classifier = await pipeline(
      "sentiment-analysis",
      MODEL_ID,
      {
        progress_callback: (p) => {
          if (p.status === "downloading") {
            const pct = p.total ? Math.round((p.loaded / p.total) * 100) : "…";
            modelStatus.textContent = `⬇️ Downloading model: ${pct}%`;
          } else if (p.status === "ready") {
            modelStatus.textContent = "✅ Model ready";
            modelStatus.style.color = "var(--positive)";
          }
        }
      }
    );
    modelStatus.textContent = "✅ Model ready — running in your browser";
    modelStatus.style.color = "var(--positive)";
    analyzeBtn.disabled = false;
  } catch (err) {
    modelStatus.textContent = "❌ Failed to load model: " + err.message;
    modelStatus.style.color = "var(--negative)";
  }
}

// ── Core analyze function ──────────────────────────────────────
async function analyze() {
  const text = inputEl.value.trim();
  if (!text) { showError("Please enter some text to analyze."); return; }
  if (!classifier) { showError("Model is still loading, please wait…"); return; }

  setLoading(true, "Running inference…");
  hideError();
  resultArea.classList.add("hidden");

  try {
    // Returns: [{ label: "POSITIVE", score: 0.998 }, { label: "NEGATIVE", score: 0.002 }]
    const output = await classifier(text, { topk: 2 });
    const sorted = [...output].sort((a, b) => b.score - a.score);
    const result = buildResult(sorted);
    displayResult(result);
    addToHistory(text, result);
  } catch (err) {
    showError("Analysis failed: " + err.message);
  } finally {
    setLoading(false);
  }
}

// ── Build normalized result object ────────────────────────────
function buildResult(sorted) {
  const top = sorted[0];
  const label = top.label.toUpperCase();
  const score = top.score;

  const toneMap = {
    POSITIVE: score >= 0.97 ? "enthusiastic" : score >= 0.85 ? "optimistic" : "mildly positive",
    NEGATIVE: score >= 0.97 ? "frustrated"   : score >= 0.85 ? "critical"   : "mildly negative"
  };

  const confidence = score >= 0.99 ? "very high" : score >= 0.95 ? "high" : score >= 0.80 ? "moderate" : "low";
  const reasoning = label === "POSITIVE"
    ? `The text carries positive language patterns. Confidence is ${confidence} (${Math.round(score * 100)}%).`
    : `The text carries negative language patterns. Confidence is ${confidence} (${Math.round(score * 100)}%).`;

  return {
    label,
    score,
    tone: toneMap[label] || "neutral",
    key_phrases: label === "POSITIVE"
      ? ["positive language", "favorable tone", "affirmative phrasing"]
      : ["negative language", "critical tone", "unfavorable phrasing"],
    reasoning,
    all_scores: sorted
  };
}

// ── Display result ─────────────────────────────────────────────
function displayResult(r) {
  const cfg = SENTIMENT_CONFIG[r.label] || SENTIMENT_CONFIG.NEUTRAL;
  const pct = Math.round(r.score * 100);

  document.getElementById("result-emoji").textContent = cfg.emoji;
  document.getElementById("result-label").textContent = cfg.label;
  document.getElementById("result-label").style.color = cfg.color;
  document.getElementById("conf-pct").textContent = pct + "%";

  const bar = document.getElementById("conf-bar");
  bar.style.background = cfg.color;
  bar.style.width = "0%";
  requestAnimationFrame(() => requestAnimationFrame(() => { bar.style.width = pct + "%"; }));

  // Per-label score bars
  const scoresHTML = (r.all_scores || []).map(s => {
    const c = SENTIMENT_CONFIG[s.label.toUpperCase()] || SENTIMENT_CONFIG.NEUTRAL;
    const p = Math.round(s.score * 100);
    return `
      <div class="breakdown-row" style="align-items:center; gap:8px; margin-bottom:8px;">
        <span class="breakdown-key" style="min-width:80px;">${s.label}</span>
        <div style="flex:1; height:5px; background:rgba(255,255,255,0.06); border-radius:99px; overflow:hidden;">
          <div style="width:${p}%; height:100%; background:${c.color}; border-radius:99px;"></div>
        </div>
        <span style="font-family:var(--font-mono); font-size:12px; color:${c.color}; min-width:36px; text-align:right;">${p}%</span>
      </div>`;
  }).join("");

  const phrases = (r.key_phrases || []).map(p =>
    `<span class="phrase-tag" style="background:${cfg.bg}; color:${cfg.color};">${p}</span>`
  ).join("");

  document.getElementById("breakdown-content").innerHTML = `
    <div class="breakdown-row"><span class="breakdown-key">tone</span><span class="breakdown-val">${r.tone}</span></div>
    ${scoresHTML}
    <div class="breakdown-row"><span class="breakdown-key">key phrases</span><span class="breakdown-val">${phrases}</span></div>
    <div class="breakdown-row"><span class="breakdown-key">reasoning</span><span class="breakdown-val">${r.reasoning}</span></div>
  `;

  resultArea.classList.remove("hidden");
}

// ── History ────────────────────────────────────────────────────
function addToHistory(text, result) {
  history.unshift({ text, result });
  if (history.length > 5) history.pop();
  renderHistory();
}

function renderHistory() {
  if (!history.length) return;
  historySection.classList.remove("hidden");
  historyList.innerHTML = "";
  history.forEach(h => {
    const cfg = SENTIMENT_CONFIG[h.result.label] || SENTIMENT_CONFIG.NEUTRAL;
    const pct = Math.round(h.result.score * 100);
    const preview = h.text.length > 90 ? h.text.slice(0, 87) + "…" : h.text;
    const item = document.createElement("div");
    item.className = "history-item";
    item.setAttribute("role", "button");
    item.setAttribute("tabindex", "0");
    item.innerHTML = `
      <span class="history-emoji">${cfg.emoji}</span>
      <span class="history-text">${preview}</span>
      <span class="history-score">${pct}%</span>
    `;
    item.addEventListener("click", () => {
      inputEl.value = h.text;
      displayResult(h.result);
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
    item.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") item.click(); });
    historyList.appendChild(item);
  });
}

// ── UI helpers ─────────────────────────────────────────────────
function setLoading(on, msg = "Analyzing…") {
  loadingEl.classList.toggle("hidden", !on);
  if (loadingMsg) loadingMsg.textContent = msg;
  analyzeBtn.disabled = on || !classifier;
}

function showError(msg) {
  errorEl.textContent = msg;
  errorEl.classList.remove("hidden");
}

function hideError() {
  errorEl.classList.add("hidden");
}

// ── Boot ───────────────────────────────────────────────────────
analyzeBtn.disabled = true;
loadModel();
