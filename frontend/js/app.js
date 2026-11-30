// StockVision PSX Dashboard — Vanilla JS (works via FastAPI /app or static files)
const API = "";
const GH_RAW = (typeof window !== "undefined" && window.GITHUB_REPO)
  ? `https://raw.githubusercontent.com/${window.GITHUB_REPO}/main`
  : null;
let DATA = null;
let DASH = null;
let DASH_META = null;
let HISTORY = null;
let RISK = null;
let PORTFOLIO = null;
let LEARNING = null;
let OHLC = {};
let ACTIVE_SYMBOL = "HBL";

async function loadJSON(urls) {
  for (const u of urls) {
    try {
      const r = await fetch(u);
      if (r.ok) return await r.json();
    } catch (e) {}
  }
  return null;
}

function pct(v, digits = 1) {
  if (v == null || Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(digits)}%`;
}

function pkr(v) {
  if (v == null || Number.isNaN(v)) return "—";
  return `Rs. ${Number(v).toLocaleString("en-PK", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function dirPill(dir) {
  const isUp = dir === "UP";
  return `<span class="pill ${isUp ? "pill-up" : "pill-down"}">${isUp ? "▲" : "▼"} ${dir}</span>`;
}

function gatePill(tier) {
  if (tier === "HIGH_CONFIDENCE") return `<span class="pill pill-active">SIGNAL ACTIVE</span>`;
  if (tier === "CAUTIOUS") return `<span class="pill pill-cautious">CAUTIOUS WATCH</span>`;
  return `<span class="pill pill-abstain">ABSTAIN / NOISE</span>`;
}

function probBar(probUp) {
  const p = Math.max(0, Math.min(1, Number(probUp || 0.5)));
  const isUp = p >= 0.5;
  return `
    <div class="prob-bar-wrap">
      <div class="prob-bar"><div class="${isUp ? "prob-fill-up" : "prob-fill-down"}" style="width:${(p * 100).toFixed(1)}%"></div></div>
      <span class="num" style="min-width:42px;text-align:right;">${(p * 100).toFixed(1)}%</span>
    </div>`;
}

// Navigation tabs
function setupTabs() {
  const btns = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");
  btns.forEach(btn => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      btns.forEach(b => b.classList.toggle("active", b === btn));
      panels.forEach(p => p.classList.toggle("active", p.id === `tab-${target}`));
      if (target === "stock") drawPriceChart(ACTIVE_SYMBOL);
      if (target === "accuracy") drawHorizonChart();
    });
  });
}

function switchToStock(sym) {
  ACTIVE_SYMBOL = sym;
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === "stock"));
  document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === "tab-stock"));
  renderStockDeepDive(sym);
}

async function syncWithBackend(force = false) {
  const overlay = document.getElementById("syncOverlay");
  const title = document.getElementById("syncTitle");
  const sub = document.getElementById("syncSub");
  if (overlay) overlay.classList.remove("hidden");
  if (GH_RAW) {
    if (title) title.textContent = "Syncing Latest PSX Forecasts from GitHub Cloud…";
    if (sub) sub.textContent = "Loading updated 40-day, 60-day, and self-learning predictions.";
    return;
  }
  if (title) title.textContent = force
    ? "Re-syncing PSX Market Close & Self-Learning…"
    : "Checking PSX Market Close & Updating Models…";
  if (sub) sub.textContent = "Fetching latest Yahoo Finance bars, grading prior predictions, and updating forecasts.";

  try {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 90000);
    const resp = await fetch(`${API}/api/v1/sync-latest${force ? "?force=true" : ""}`, {
      method: "POST",
      signal: ctrl.signal,
    });
    clearTimeout(timer);
    if (resp.ok) {
      const info = await resp.json();
      if (info.new_sessions_processed > 0 && sub) {
        sub.textContent = `Processed ${info.new_sessions_processed} new session(s) up to ${info.latest_market_date}.`;
      }
    }
  } catch (e) {
    // Static mode or offline — silently fall back to saved results/*.json
  }
}

async function loadAllData() {
  const cb = `?t=${Date.now()}`;
  const gh = p => GH_RAW ? [`${GH_RAW}/${p}${cb}`] : [];
  DATA = await loadJSON([...gh("results/dual_horizon_dashboard.json"), API + "/api/v1/dual-horizon", "results/dual_horizon_dashboard.json", "../results/dual_horizon_dashboard.json"]);
  if (!DATA) {
    document.getElementById("asOfBadge").textContent = "Run scripts/build_dual_horizon_dashboard.py first";
    return;
  }

  HISTORY = await loadJSON([...gh("data/processed/history.json"), API + "/api/v1/history/all", "data/processed/history.json", "../data/processed/history.json"]);
  RISK = await loadJSON([...gh("results/risk/risk_report.json"), API + "/api/v1/risk", "results/risk/risk_report.json", "../results/risk/risk_report.json"]);
  PORTFOLIO = await loadJSON([...gh("results/portfolio/portfolio_report.json"), API + "/api/v1/portfolio", "results/portfolio/portfolio_report.json", "../results/portfolio/portfolio_report.json"]);
  LEARNING = await loadJSON([...gh("results/daily_learning_summary.json"), API + "/api/v1/learning", "results/daily_learning_summary.json", "../results/daily_learning_summary.json"]);

  const dashFull = await loadJSON([...gh("results/dashboard_models.json"), "results/dashboard_models.json", "../results/dashboard_models.json"]);
  if (dashFull && dashFull.symbols) {
    DASH = dashFull.symbols;
    DASH_META = dashFull.models;
  } else {
    DASH = {};
  }

  document.getElementById("asOfBadge").textContent =
    `Data: ${DATA.project.data_range} · Test: ${DATA.project.test_period}`;

  renderKPIs();
  renderWatchlist();
  renderLearningCard();
  renderSymbolPills();
  renderStockDeepDive(ACTIVE_SYMBOL);
  renderHorizonTable();
  renderPerSymbolTable();
  renderMethodologyAndRisk();
}

async function init() {
  setupTabs();
  const syncBtn = document.getElementById("syncNowBtn");
  if (syncBtn) {
    syncBtn.addEventListener("click", async () => {
      OHLC = {};
      await syncWithBackend(true);
      await loadAllData();
      document.getElementById("syncOverlay")?.classList.add("hidden");
    });
  }
  await syncWithBackend(false);
  await loadAllData();
  document.getElementById("syncOverlay")?.classList.add("hidden");
}

function renderKPIs() {
  const rows = DATA.horizon_comparison;
  const h40 = rows.find(r => r.horizon === 40) || {};
  const h60 = rows.find(r => r.horizon === 60) || {};
  const sr = DATA.short_term_risk || {};

  document.getElementById("kpi40Acc").textContent = pct(h40.top50_accuracy, 1);
  document.getElementById("kpi40Sub").textContent =
    `Full: ${pct(h40.full_accuracy, 1)} · Sel. Bal. Acc: ${pct(h40.top50_balanced_acc, 1)} (n=${(h40.n || 0).toLocaleString()})`;

  document.getElementById("kpi60Acc").textContent = pct(h60.top50_accuracy, 1);
  document.getElementById("kpi60Sub").textContent =
    `Full: ${pct(h60.full_accuracy, 1)} · Top-30%: ${pct(h60.top30_accuracy, 1)} (n=${(h60.n || 0).toLocaleString()})`;

  document.getElementById("kpi1Cov").textContent = pct(sr.interval_coverage_90, 1);
  document.getElementById("kpi1Sub").textContent =
    `1d Return MAE: ${pct(sr.mae_return, 2)} (Rs. ${sr.mae_price_pkr}) · Clf Dir: ${pct(sr.direction_accuracy_classifier, 1)}`;

  const active = DATA.symbols.filter(s => s.h40.gate_tier === "HIGH_CONFIDENCE").length;
  const cautious = DATA.symbols.filter(s => s.h40.gate_tier === "CAUTIOUS").length;
  const abstain = DATA.symbols.length - active - cautious;
  document.getElementById("kpiGate").textContent = `${active} Active / ${cautious} Watch`;
  document.getElementById("kpiGateSub").textContent =
    `${abstain} abstained on latest bar (${DATA.symbols[0]?.as_of || ""}) due to low margin`;
}

function renderWatchlist() {
  const tb = document.querySelector("#watchlistTable tbody");
  tb.innerHTML = DATA.symbols.map(s => {
    const iv = s.h1_risk.interval_90_pkr || [];
    const selAcc = s.h40.test_perf ? s.h40.test_perf.acc_selective : null;
    return `
      <tr class="clickable" data-sym="${s.symbol}">
        <td>
          <strong>${s.symbol}</strong>
          <div style="font-size:11.5px;color:var(--text-muted);">${s.sector}</div>
        </td>
        <td class="num"><strong>${pkr(s.last_close_pkr)}</strong></td>
        <td>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            ${dirPill(s.h40.direction)}
            ${probBar(s.h40.prob_up)}
          </div>
        </td>
        <td>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            ${dirPill(s.h60.direction)}
            ${probBar(s.h60.prob_up)}
          </div>
        </td>
        <td>${gatePill(s.h40.gate_tier)}</td>
        <td class="num">${iv[0] != null ? `${pkr(iv[0])} – ${pkr(iv[1])}` : "—"}</td>
        <td class="num"><strong>${pct(selAcc, 1)}</strong></td>
      </tr>`;
  }).join("");

  tb.querySelectorAll("tr.clickable").forEach(tr => {
    tr.addEventListener("click", () => switchToStock(tr.dataset.sym));
  });
}

function renderLearningCard() {
  const badge = document.getElementById("learningBadge");
  const body = document.getElementById("learningBody");
  if (!badge || !body) return;
  if (!LEARNING || !LEARNING.total_graded_predictions) {
    badge.textContent = "Ready";
    body.textContent = "Run scripts/daily_update_and_learn.py after market close to fetch, grade, and re-learn sequentially.";
    return;
  }
  const h1 = LEARNING.by_horizon && LEARNING.by_horizon["1"];
  badge.textContent = `Latest Close: ${LEARNING.latest_market_date || "—"}`;
  body.innerHTML = `
    Sequential online replay graded <strong class="num">${LEARNING.total_graded_predictions}</strong> predictions with
    <strong class="num">${pct(LEARNING.overall_hit_rate, 1)}</strong> hit rate` +
    (h1 ? ` (<code>h=1</code>: <strong class="num">${h1.correct}/${h1.n}</strong> = <strong class="num">${pct(h1.accuracy, 1)}</strong>)` : "") +
    `. <span class="num">${LEARNING.pending_predictions_count || 0}</span> predictions queued for future grading.`;
}

function renderSymbolPills() {
  const wrap = document.getElementById("symbolPills");
  wrap.innerHTML = DATA.symbols.map(s =>
    `<button class="sym-pill ${s.symbol === ACTIVE_SYMBOL ? "active" : ""}" data-sym="${s.symbol}">${s.symbol}</button>`
  ).join("");
  wrap.querySelectorAll(".sym-pill").forEach(btn => {
    btn.addEventListener("click", () => {
      ACTIVE_SYMBOL = btn.dataset.sym;
      renderStockDeepDive(ACTIVE_SYMBOL);
    });
  });
}

async function renderStockDeepDive(sym) {
  ACTIVE_SYMBOL = sym;
  document.querySelectorAll(".sym-pill").forEach(b => b.classList.toggle("active", b.dataset.sym === sym));
  const s = DATA.symbols.find(x => x.symbol === sym);
  if (!s) return;

  document.getElementById("deepDiveTitle").textContent = `${s.symbol} — ${s.sector}`;
  document.getElementById("deepDiveSub").textContent = `Latest session: ${s.as_of} · Last close: ${pkr(s.last_close_pkr)}`;
  document.getElementById("ohlcCsvLink").href = `${API}/api/v1/ohlc.csv?symbol=${sym}`;

  const h40 = s.h40, h60 = s.h60, h1 = s.h1_risk;
  document.getElementById("cardH40").innerHTML = `
    <div class="kpi-label">40-Day Medium-Term Trend</div>
    <div style="margin:10px 0;display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
      ${dirPill(h40.direction)} ${gatePill(h40.gate_tier)}
    </div>
    <p class="num" style="margin:6px 0;">P(up): <strong>${pct(h40.prob_up, 1)}</strong> · Margin: <strong>${pct(h40.confidence_margin, 1)}</strong></p>
    <p class="card-sub">90% Hist. Range: <span class="num">${pkr(h40.hist_range_90_pkr[0])} – ${pkr(h40.hist_range_90_pkr[1])}</span></p>
    <p class="card-sub">Unseen Test (Selective): <strong class="num">${pct(h40.test_perf?.acc_selective, 1)}</strong> (All: <span class="num">${pct(h40.test_perf?.acc_all, 1)}</span>)</p>
  `;

  document.getElementById("cardH60").innerHTML = `
    <div class="kpi-label">60-Day Medium-Term Trend</div>
    <div style="margin:10px 0;display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
      ${dirPill(h60.direction)} ${gatePill(h60.gate_tier)}
    </div>
    <p class="num" style="margin:6px 0;">P(up): <strong>${pct(h60.prob_up, 1)}</strong> · Margin: <strong>${pct(h60.confidence_margin, 1)}</strong></p>
    <p class="card-sub">90% Hist. Range: <span class="num">${pkr(h60.hist_range_90_pkr[0])} – ${pkr(h60.hist_range_90_pkr[1])}</span></p>
    <p class="card-sub">Unseen Test (Selective): <strong class="num">${pct(h60.test_perf?.acc_selective, 1)}</strong> (All: <span class="num">${pct(h60.test_perf?.acc_all, 1)}</span>)</p>
  `;

  document.getElementById("cardH1").innerHTML = `
    <div class="kpi-label">1-Day Short-Term Risk View</div>
    <div style="margin:10px 0;display:flex;align-items:center;gap:10px;">
      <span class="pill pill-navy">${h1.gate_status || "SUPPORTED"}</span>
    </div>
    <p class="num" style="margin:6px 0;">90% Price Interval: <strong>${pkr(h1.interval_90_pkr[0])} – ${pkr(h1.interval_90_pkr[1])}</strong></p>
    <p class="card-sub">Return Interval: <span class="num">[${pct(h1.interval_90_return[0], 2)}, ${pct(h1.interval_90_return[1], 2)}]</span></p>
    <p class="card-sub">Test MAE: <span class="num">${pct(h1.test_mae_return, 2)}</span> · Note: Short-term daily direction carries high noise (~53.9%).</p>
  `;

  await renderAllModelsTable(sym);
  await drawPriceChart(sym);
}

async function renderAllModelsTable(sym) {
  const tb = document.querySelector("#allModelsTable tbody");
  if (!DASH[sym]) {
    const r = await loadJSON([`${API}/api/v1/forecast/all-models?symbol=${sym}`]);
    if (r) {
      DASH[sym] = { as_of: r.as_of, models: r.models };
      DASH_META = r.models_meta;
    }
  }
  const dashSym = DASH[sym];
  if (!dashSym) {
    tb.innerHTML = `<tr><td colspan="7" style="color:var(--text-muted);">Multi-model breakdown available when served with dashboard_models.json.</td></tr>`;
    return;
  }
  const meta = {};
  (DASH_META || []).forEach(m => { meta[m.model] = m; });
  tb.innerHTML = dashSym.models.map(r => {
    const v = (meta[r.model] || {}).validation || {};
    return `
      <tr class="${r.recommended ? "highlight-row" : ""}">
        <td><strong>${r.model}</strong> ${r.recommended ? '<span class="pill pill-navy">Winner</span>' : ""}</td>
        <td class="num">${pkr(r.predicted_price_pkr)}</td>
        <td class="num">${r.mixed_signals ? "≈ " + pct(Math.abs(r.predicted_return), 2) : pct(r.predicted_return, 2)}</td>
        <td>${dirPill(r.direction)} ${r.mixed_signals ? '<span class="pill pill-cautious">Mixed Signals</span>' : ""}</td>
        <td class="num">${pct(r.certainty, 0)}</td>
        <td class="num">${v.mae_return != null ? v.mae_return.toFixed(5) : "—"}</td>
        <td class="num">${v.balanced_accuracy_fixed_rule != null ? pct(v.balanced_accuracy_fixed_rule, 1) : "—"}</td>
      </tr>`;
  }).join("");
}

async function drawPriceChart(sym) {
  const c = document.getElementById("historyChart");
  if (!c) return;
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);

  if (!OHLC[sym]) {
    const r = await loadJSON([`${API}/api/v1/ohlc?symbol=${sym}&limit=120`]);
    if (r && r.candles) OHLC[sym] = r.candles;
  }
  const candles = OHLC[sym];
  if (candles && candles.length) {
    const W = c.width, H = c.height, pad = 18, top = 28, bot = 20;
    const lo = Math.min(...candles.map(k => k.low));
    const hi = Math.max(...candles.map(k => k.high));
    const y = p => top + (hi - p) / (hi - lo || 1) * (H - top - bot);
    const bw = (W - 2 * pad) / candles.length;

    // Grid lines
    ctx.strokeStyle = "#e8e6df";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const gy = top + (H - top - bot) * (i / 4);
      ctx.beginPath(); ctx.moveTo(pad, gy); ctx.lineTo(W - pad, gy); ctx.stroke();
    }

    candles.forEach((k, i) => {
      const x = pad + i * bw + bw / 2;
      const up = k.close >= k.open;
      ctx.strokeStyle = up ? "#146c43" : "#b42318";
      ctx.fillStyle = ctx.strokeStyle;
      ctx.beginPath(); ctx.moveTo(x, y(k.high)); ctx.lineTo(x, y(k.low)); ctx.stroke();
      const yO = y(k.open), yC = y(k.close);
      ctx.fillRect(x - Math.max(1, bw * 0.32), Math.min(yO, yC), Math.max(2, bw * 0.64), Math.max(1.5, Math.abs(yC - yO)));
    });
    ctx.fillStyle = "#5b6470";
    ctx.font = "12px -apple-system, Segoe UI, sans-serif";
    ctx.fillText(`${sym} Raw OHLC (${candles.length} sessions to ${candles[candles.length - 1].date}) · Range: Rs. ${lo.toFixed(2)} – Rs. ${hi.toFixed(2)}`, pad, 18);
    return;
  }

  const h = HISTORY && HISTORY[sym];
  if (!h || !h.close) {
    ctx.fillStyle = "#5b6470";
    ctx.font = "13px -apple-system, Segoe UI, sans-serif";
    ctx.fillText("Price chart loads automatically when served via FastAPI (/app) or with data/processed/history.json.", 20, 40);
    return;
  }
  const v = h.close, min = Math.min(...v), max = Math.max(...v), W = c.width, H = c.height, pad = 20;
  ctx.strokeStyle = "#1b365d";
  ctx.lineWidth = 2;
  ctx.beginPath();
  v.forEach((p, i) => {
    const x = pad + (i / (v.length - 1)) * (W - 2 * pad);
    const y = H - 22 - ((p - min) / (max - min || 1)) * (H - 52);
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = "#5b6470";
  ctx.font = "12px -apple-system, Segoe UI, sans-serif";
  ctx.fillText(`${sym} Adjusted Close (last ${v.length} sessions) · Range: Rs. ${min.toFixed(2)} – Rs. ${max.toFixed(2)}`, pad, 18);
}

function drawHorizonChart() {
  const c = document.getElementById("horizonChart");
  if (!c || !DATA) return;
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);

  const rows = DATA.horizon_comparison;
  const W = c.width, H = c.height, padL = 55, padR = 25, padT = 35, padB = 40;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const minY = 0.35, maxY = 0.75;
  const yPos = v => padT + (maxY - v) / (maxY - minY) * plotH;

  // Grid lines
  ctx.font = "11.5px -apple-system, Segoe UI, sans-serif";
  [0.40, 0.50, 0.60, 0.70].forEach(val => {
    const y = yPos(val);
    ctx.strokeStyle = val === 0.60 ? "#146c43" : "#e4e2da";
    ctx.setLineDash(val === 0.60 ? [4, 4] : []);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = val === 0.60 ? "#146c43" : "#5b6470";
    ctx.fillText(`${(val * 100).toFixed(0)}%`, 12, y + 4);
  });

  const groupW = plotW / rows.length;
  const barW = Math.min(28, groupW * 0.24);

  rows.forEach((r, idx) => {
    const cx = padL + idx * groupW + groupW / 2;
    const bars = [
      { val: r.full_accuracy, color: "#94a3b8", label: "Full" },
      { val: r.top50_accuracy, color: "#1b365d", label: "Top 50%" },
      { val: r.majority_baseline, color: "#d6d3cb", label: "Majority" },
    ];
    bars.forEach((b, bi) => {
      if (b.val == null) return;
      const x = cx + (bi - 1) * (barW + 4) - barW / 2;
      const y = yPos(b.val);
      const h = yPos(minY) - y;
      ctx.fillStyle = b.color;
      ctx.fillRect(x, y, barW, h);
      ctx.fillStyle = "#16191d";
      ctx.fillText(`${(b.val * 100).toFixed(1)}%`, x - 2, y - 5);
    });
    ctx.fillStyle = "#16191d";
    ctx.font = "bold 12px -apple-system, Segoe UI, sans-serif";
    ctx.fillText(`${r.horizon}d`, cx - 10, H - 14);
    ctx.font = "11.5px -apple-system, Segoe UI, sans-serif";
  });

  // Legend
  const legend = [
    { color: "#94a3b8", text: "Full Accuracy" },
    { color: "#1b365d", text: "Selective Top-50% (Evidence Gate)" },
    { color: "#d6d3cb", text: "Majority Baseline" },
  ];
  let lx = padL;
  legend.forEach(l => {
    ctx.fillStyle = l.color;
    ctx.fillRect(lx, 10, 12, 12);
    ctx.fillStyle = "#16191d";
    ctx.fillText(l.text, lx + 17, 20);
    lx += ctx.measureText(l.text).width + 38;
  });
}

function renderHorizonTable() {
  const tb = document.querySelector("#horizonTable tbody");
  tb.innerHTML = DATA.horizon_comparison.map(r => {
    const isTarget = r.horizon === 40 || r.horizon === 60;
    return `
      <tr class="${isTarget ? "highlight-row" : ""}">
        <td><strong>${r.horizon}-Day</strong> ${isTarget ? '<span class="pill pill-navy">Primary</span>' : ""}</td>
        <td class="num">${(r.n || 0).toLocaleString()}</td>
        <td class="num">${pct(r.majority_baseline, 1)}</td>
        <td class="num">${pct(r.full_accuracy, 1)}</td>
        <td class="num">${pct(r.full_balanced_acc, 1)}</td>
        <td class="num"><strong>${pct(r.top50_accuracy, 1)}</strong></td>
        <td class="num">${pct(r.top50_balanced_acc, 1)}</td>
        <td class="num">${pct(r.top30_accuracy, 1)}</td>
      </tr>`;
  }).join("");
}

function renderPerSymbolTable() {
  const tb = document.querySelector("#perSymbolTable tbody");
  tb.innerHTML = DATA.symbols.map(s => {
    const p40 = s.h40.test_perf || {};
    const p60 = s.h60.test_perf || {};
    return `
      <tr>
        <td><strong>${s.symbol}</strong></td>
        <td>${s.sector}</td>
        <td class="num">${pct(p40.acc_all, 1)}</td>
        <td class="num"><strong>${pct(p40.acc_selective, 1)}</strong></td>
        <td class="num">${pct(p40.ba_selective, 1)}</td>
        <td class="num">${pct(p60.acc_all, 1)}</td>
        <td class="num"><strong>${pct(p60.acc_selective, 1)}</strong></td>
        <td class="num">${s.h1_risk.test_mae_return != null ? pct(s.h1_risk.test_mae_return, 2) : "—"}</td>
      </tr>`;
  }).join("");
}

function renderMethodologyAndRisk() {
  document.getElementById("problemStatement").textContent = DATA.project.problem_statement;

  const rSum = document.getElementById("riskSummary");
  const rTb = document.querySelector("#riskTable tbody");
  if (RISK && RISK.per_symbol) {
    rSum.textContent = `Risk-free benchmark: SBP policy rate (${RISK.risk_free_summary?.as_of || "latest"} = ${RISK.risk_free_summary?.latest_pct || "—"}%).`;
    rTb.innerHTML = RISK.per_symbol.map(r => `
      <tr>
        <td><strong>${r.symbol}</strong></td>
        <td class="num">${pct(r.annualised_return, 1)}</td>
        <td class="num">${pct(r.annualised_volatility, 1)}</td>
        <td class="num">${r.sharpe != null ? r.sharpe.toFixed(2) : "—"}</td>
        <td class="num">${pct(r.var_95_daily, 2)}</td>
        <td class="num">${pct(r.max_drawdown, 1)}</td>
        <td class="num">${r.beta_vs_kse100 != null ? r.beta_vs_kse100.toFixed(2) : "—"}</td>
      </tr>`).join("");
  } else {
    rSum.textContent = "Run scripts/build_risk_report.py to populate historical risk metrics.";
  }

  const pBox = document.getElementById("portfolioSummary");
  if (PORTFOLIO && PORTFOLIO.strategies) {
    const ew = PORTFOLIO.strategies.equal_weight || {};
    const mv = PORTFOLIO.strategies.max_sharpe_trailing || {};
    pBox.innerHTML = `<strong>Trailing 3-Year Portfolio Check:</strong> Equal-Weight Sharpe = <span class="num">${ew.sharpe?.toFixed(2) ?? "—"}</span> (Return ${pct(ew.annualised_return, 1)}) · Max-Sharpe Trailing = <span class="num">${mv.sharpe?.toFixed(2) ?? "—"}</span> (Return ${pct(mv.annualised_return, 1)}).`;
  } else {
    pBox.textContent = "Portfolio summary available when results/portfolio/portfolio_report.json is present.";
  }
}

init();
