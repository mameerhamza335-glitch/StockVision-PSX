// StockVision PSX v2 — Interactive Trading & Analytics Platform
const API = "";
const GH_RAW = (typeof window !== "undefined" && window.GITHUB_REPO)
  ? `https://raw.githubusercontent.com/${window.GITHUB_REPO}/main`
  : null;

let V2 = null;
let OHLC_CACHE = {};
let ACTIVE_SYM = "HBL";
let TIMEFRAME = 90;
let SHOW_MA = true;
let SHOW_PATTERNS = true;
let UNI_FILTER = "ALL";
let SEARCH_Q = "";
let SORT_BY = "confidence";
let ACTIVE_IDX = "KSE-100";
let HIST_TAB = "stocks";
let HIST_CONF_FILTER = "all";
let NEWS_FILTER = "ALL";
let CHART_STATE = null; // stores geometry for hover crosshair

async function loadJSON(urls) {
  for (const u of urls) {
    try {
      const r = await fetch(u);
      if (r.ok) return await r.json();
    } catch (e) {}
  }
  return null;
}

function pct(v, d = 1) { return v == null || Number.isNaN(v) ? "—" : `${(v * 100).toFixed(d)}%`; }
function pkr(v) { return v == null ? "—" : `Rs. ${Number(v).toLocaleString("en-PK", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`; }

function dirPill(dir) {
  const up = dir === "UP";
  return `<span class="pill ${up ? "pill-up" : "pill-down"}">${up ? "▲" : "▼"} ${dir}</span>`;
}

function gatePill(tier) {
  if (tier === "SIGNAL_ACTIVE") return `<span class="pill pill-up">SIGNAL ACTIVE</span>`;
  if (tier === "CAUTIOUS_WATCH") return `<span class="pill pill-amber">WATCH</span>`;
  return `<span class="pill pill-gray">WAIT</span>`;
}

async function triggerGitHubSync(titleEl, subEl) {
  const pat = (localStorage.getItem("psx_pulse_gh_pat") || "").trim();
  if (!pat || !window.GITHUB_REPO) return false;
  try {
    if (titleEl) titleEl.textContent = "Triggering Live PSX Fetch on GitHub…";
    if (subEl) subEl.textContent = "Fetching latest Yahoo Finance bars & recalculating models (~45s).";
    const headers = {
      "Authorization": `Bearer ${pat}`,
      "Accept": "application/vnd.github+json",
      "Content-Type": "application/json",
    };
    const disp = await fetch(
      `https://api.github.com/repos/${window.GITHUB_REPO}/actions/workflows/daily_ml.yml/dispatches`,
      { method: "POST", headers, body: JSON.stringify({ ref: "main" }) }
    );
    if (!disp.ok) return false;
    const t0 = Date.now();
    for (let i = 0; i < 16; i++) {
      await new Promise(r => setTimeout(r, 5000));
      const runsRes = await fetch(
        `https://api.github.com/repos/${window.GITHUB_REPO}/actions/runs?event=workflow_dispatch&per_page=1&t=${Date.now()}`,
        { headers }
      );
      if (!runsRes.ok) continue;
      const runs = await runsRes.json();
      const latest = runs.workflow_runs?.[0];
      if (latest && new Date(latest.created_at).getTime() >= t0 - 15000) {
        if (subEl) subEl.textContent = `Cloud job ${latest.status}… (${Math.round((Date.now() - t0) / 1000)}s)`;
        if (latest.status === "completed") return true;
      }
    }
  } catch (e) {}
  return false;
}

async function syncBackend(force = false) {
  const ov = document.getElementById("syncOverlay");
  const title = document.getElementById("syncTitle");
  const sub = document.getElementById("syncSub");
  if (ov) ov.classList.remove("hidden");
  if (GH_RAW) {
    if (force) {
      await triggerGitHubSync(title, sub);
    }
    if (title) title.textContent = "Syncing PSX Forecasts from GitHub Cloud…";
    if (sub) sub.textContent = "Fetching market sentiment, index outlook & 94 stock signals.";
    return;
  }
  if (title) title.textContent = force ? "Refreshing Market Data & Self-Learning…" : "Syncing PSX Market Data…";
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 90000);
    await fetch(`${API}/api/v1/sync-latest${force ? "?force=true" : ""}`, { method: "POST", signal: ctrl.signal });
    clearTimeout(t);
  } catch (e) {}
}

async function loadPlatform() {
  OHLC_CACHE = {};
  const cb = `?t=${Date.now()}`;
  const gh = p => GH_RAW ? [`${GH_RAW}/${p}${cb}`] : [];
  V2 = await loadJSON([...gh("results/v2_platform_data.json"), `${API}/api/v2/platform${cb}`, `results/v2_platform_data.json${cb}`, `../results/v2_platform_data.json${cb}`]);
  if (!V2) return;

  renderTopCards();
  renderWatchlist();
  renderHistoryDrawer();
  renderNewsDrawer();
  if (!V2.stocks.find(s => s.symbol === ACTIVE_SYM) && V2.stocks.length) {
    ACTIVE_SYM = V2.stocks[0].symbol;
  }
  await selectStock(ACTIVE_SYM);
}

function renderTopCards() {
  const s = V2.market_sentiment;
  const d = s.drivers;
  document.getElementById("topAsOf").textContent = `94 KSE-100 Equities · Latest Close: ${s.as_of}`;
  document.getElementById("sentAsOf").textContent = s.as_of;
  const sCls = s.score >= 60 ? "pill-up" : (s.score <= 38 ? "pill-down" : "pill-amber");
  document.getElementById("sentScore").innerHTML = `<span>${s.score}/100</span> <span class="pill ${sCls}">${s.label}</span>`;
  document.getElementById("sentDrivers").innerHTML =
    `Breadth (5d): <strong>${d.breadth_5d_pct}%</strong> advancing · 20d Trend: <strong>${d.market_return_20d_pct >= 0 ? "+" : ""}${d.market_return_20d_pct}%</strong> · News: <strong>${d.news_counts.positive} Positive / ${d.news_counts.negative} Negative</strong>`;

  renderIndexCard();

  const w = V2.winner_universe;
  const sc = V2.universe_scores[w] || {};
  document.getElementById("uniWinner").innerHTML = `<span>${w}</span> <span class="pill pill-up">${pct(sc.mean_sel50_acc, 1)} High-Conf. Hit Rate</span>`;
  const k30 = V2.universe_scores["KSE-30"]?.mean_sel50_acc;
  const k50 = V2.universe_scores["KSE-50"]?.mean_sel50_acc;
  const k100 = V2.universe_scores["KSE-100"]?.mean_sel50_acc;
  document.getElementById("uniCompare").textContent =
    `Medium-Term Hit Rate: KSE-100 ${pct(k100, 1)} · KSE-30 ${pct(k30, 1)} · KSE-50 ${pct(k50, 1)}`;
}

function renderIndexCard() {
  const map = V2.index_forecasts || { "KSE-100": V2.kse100_index_forecast };
  const idx = map[ACTIVE_IDX] || V2.kse100_index_forecast;
  const hMain = idx.h20 || idx.h10;
  document.getElementById("idxLevel").innerHTML =
    `<span>${Number(idx.last_close).toLocaleString()}</span> ${dirPill(hMain.direction)} <span class="muted num" style="font-size:11.5px;font-weight:600;">${idx.as_of}</span>`;

  const fmtRow = (label, h) => {
    if (!h) return "";
    const ret = h.predicted_return_pct != null ? `${h.predicted_return_pct >= 0 ? "+" : ""}${h.predicted_return_pct.toFixed(1)}%` : "";
    const conf = h.direction === "UP" ? h.prob_up : (1 - h.prob_up);
    const accStr = h.backtest_dir_acc != null ? ` · Hist. Acc ${pct(h.backtest_dir_acc, 0)}` : "";
    return `<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-top:3px;font-size:11.5px;">
      <span><strong>${label}</strong> ${dirPill(h.direction)}</span>
      <span class="num">Target <strong>${Number(h.predicted_level).toLocaleString()}</strong> (${ret})</span>
      <span class="muted num">${pct(conf, 0)} conf.${accStr}</span>
    </div>`;
  };

  document.getElementById("idxForecastLine").innerHTML =
    fmtRow("10D", idx.h10) + fmtRow("20D", idx.h20) + fmtRow("60D", idx.h60);
}

function renderWatchlist() {
  const box = document.getElementById("watchlistContainer");
  const filtered = V2.stocks.filter(st => {
    if (UNI_FILTER === "KSE-30" && !st.in_kse30) return false;
    if (UNI_FILTER === "KSE-50" && !st.in_kse50) return false;
    if (SEARCH_Q && !st.symbol.toLowerCase().includes(SEARCH_Q) && !st.sector.toLowerCase().includes(SEARCH_Q)) return false;
    return true;
  });
  filtered.sort((a, b) => {
    if (SORT_BY === "name") return a.symbol.localeCompare(b.symbol);
    if (SORT_BY === "change") return b.day_change_pct - a.day_change_pct;
    if (SORT_BY === "price") return b.last_close_pkr - a.last_close_pkr;
    return b.h40.margin - a.h40.margin;
  });
  document.getElementById("wlCount").textContent = filtered.length;

  box.innerHTML = filtered.map(st => {
    const chgCls = st.day_change_pct >= 0 ? "color:var(--green)" : "color:var(--red)";
    const chgStr = `${st.day_change_pct >= 0 ? "+" : ""}${st.day_change_pct.toFixed(2)}%`;
    return `
      <div class="wl-item ${st.symbol === ACTIVE_SYM ? "active" : ""}" data-sym="${st.symbol}">
        <div>
          <div><strong>${st.symbol}</strong> <span class="pill pill-gray" style="font-size:10px;">${st.universe_tier}</span></div>
          <div class="muted" style="font-size:11px;">${st.sector}</div>
        </div>
        <div style="text-align:right;" class="num">
          <div><strong>${pkr(st.last_close_pkr)}</strong> <span style="font-size:11.5px;${chgCls}">${chgStr}</span></div>
          <div style="margin-top:3px;display:flex;gap:4px;justify-content:flex-end;">
            ${dirPill(st.h40.direction)} ${gatePill(st.h40.gate_tier)}
          </div>
        </div>
      </div>`;
  }).join("");

  box.querySelectorAll(".wl-item").forEach(el => {
    el.addEventListener("click", () => selectStock(el.dataset.sym));
  });
}

async function selectStock(sym) {
  ACTIVE_SYM = sym;
  document.querySelectorAll(".wl-item").forEach(el => el.classList.toggle("active", el.dataset.sym === sym));
  const st = V2.stocks.find(s => s.symbol === sym);
  if (!st) return;

  document.getElementById("chartTitle").innerHTML = `${st.symbol} <span class="pill pill-navy">${st.sector}</span> <span class="pill pill-gray">${st.universe_tier}</span>`;
  document.getElementById("chartSub").textContent = `Last Close (${st.as_of}): ${pkr(st.last_close_pkr)} (${st.day_change_pct >= 0 ? "+" : ""}${st.day_change_pct.toFixed(2)}%) · Hover chart for OHLC & patterns`;

  const h1 = st.h1 || {};
  const h1Ret = h1.predicted_return_pct != null ? `${h1.predicted_return_pct >= 0 ? "+" : ""}${h1.predicted_return_pct}%` : "—";
  document.getElementById("sig1").innerHTML = `
    <div class="card-label"><span>Next Session (1-Day)</span>${gatePill(h1.gate_tier || "CAUTIOUS_WATCH")}</div>
    <div style="margin:8px 0;display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      ${dirPill(h1.direction || "UP")} <strong class="num">Upside Prob: ${pct(h1.prob_up, 1)}</strong>
      <span class="muted num">(${h1Ret})</span>
    </div>
    <div class="muted num">90% Risk Range: ${h1.range_90_pkr ? `${pkr(h1.range_90_pkr[0])} – ${pkr(h1.range_90_pkr[1])}` : "—"}</div>`;

  document.getElementById("sig40").innerHTML = `
    <div class="card-label"><span>40-Day Trend Outlook</span>${gatePill(st.h40.gate_tier)}</div>
    <div style="margin:8px 0;display:flex;align-items:center;gap:8px;">
      ${dirPill(st.h40.direction)} <strong class="num">Upside Prob: ${pct(st.h40.prob_up, 1)}</strong>
    </div>
    <div class="muted num">90% Expected Range: ${pkr(st.h40.range_90_pkr[0])} – ${pkr(st.h40.range_90_pkr[1])}</div>`;

  document.getElementById("sig60").innerHTML = `
    <div class="card-label"><span>60-Day Trend Outlook</span><span class="pill pill-navy">Position</span></div>
    <div style="margin:8px 0;display:flex;align-items:center;gap:8px;">
      ${dirPill(st.h60.direction)} <strong class="num">Upside Prob: ${pct(st.h60.prob_up, 1)}</strong>
    </div>
    <div class="muted num">90% Expected Range: ${pkr(st.h60.range_90_pkr[0])} – ${pkr(st.h60.range_90_pkr[1])}</div>`;

  const sent = V2.market_sentiment;
  const hl = sent.recent_headlines?.[0];
  document.getElementById("sigNews").innerHTML = `
    <div class="card-label"><span>Market Sentiment</span><span class="pill pill-navy">${sent.score}/100</span></div>
    <div style="margin:8px 0;"><strong>${sent.label}</strong> <span class="muted">(${sent.drivers.breadth_1d_pct}% stocks up)</span></div>
    <div class="muted" style="font-size:11.5px;">${hl ? `Latest (${hl.ticker}): ${hl.title.slice(0, 56)}…` : "Breadth & trend active."}</div>
    <div style="margin-top:6px;"><a href="#" id="openNewsInline" style="font-size:11.5px;font-weight:600;color:var(--navy);text-decoration:none;">View all ${sent.recent_headlines?.length || 0} headlines →</a></div>`;
  document.getElementById("openNewsInline")?.addEventListener("click", e => {
    e.preventDefault();
    document.getElementById("newsDrawerBackdrop")?.classList.remove("hidden");
  });

  await loadAndDrawChart(sym);
}

async function loadAndDrawChart(sym) {
  if (!OHLC_CACHE[sym]) {
    if (!GH_RAW) {
      const r = await loadJSON([`${API}/api/v2/ohlc?symbol=${sym}&limit=365`, `${API}/api/v1/ohlc?symbol=${sym}&limit=365`]);
      if (r && r.candles) OHLC_CACHE[sym] = r.candles;
    }
    if (!OHLC_CACHE[sym]) {
      const cb = `?t=${Date.now()}`;
      const gh = GH_RAW ? [`${GH_RAW}/results/ohlc_mobile.json${cb}`] : [];
      const mob = await loadJSON([...gh, `results/ohlc_mobile.json${cb}`, `../results/ohlc_mobile.json${cb}`]);
      if (mob && typeof mob === "object") {
        Object.assign(OHLC_CACHE, mob);
      }
    }
  }
  const all = OHLC_CACHE[sym] || [];
  const candles = all.slice(-TIMEFRAME);
  const patterns = window.detectCandlestickPatterns ? window.detectCandlestickPatterns(candles) : [];
  renderPatternStrip(candles, patterns);
  drawInteractiveChart(candles, patterns);
}

function renderPatternStrip(candles, patterns) {
  const strip = document.getElementById("patternStrip");
  const found = [];
  for (let i = patterns.length - 1; i >= 0 && found.length < 6; i--) {
    if (patterns[i]) found.push({ date: candles[i].date, ...patterns[i] });
  }
  if (!found.length) {
    strip.innerHTML = `<span class="muted">No major candlestick formations detected in this window.</span>`;
    return;
  }
  strip.innerHTML = found.map(p =>
    `<span class="pat-chip ${p.bias}" title="${p.desc}">${p.bias === "bullish" ? "▲" : (p.bias === "bearish" ? "▼" : "◆")} ${p.name} <span style="opacity:0.75;font-weight:500;">(${p.date})</span></span>`
  ).join("");
}

function drawInteractiveChart(candles, patterns, hoverIdx = -1) {
  const c = document.getElementById("taChart");
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  if (!candles.length) {
    ctx.fillStyle = "#6b7280";
    ctx.font = "13px sans-serif";
    ctx.fillText("Candlestick data available when connected to FastAPI backend.", 24, 40);
    CHART_STATE = null;
    return;
  }

  const padL = 14, padR = 66, padT = 22, padB = 26, volH = 52;
  const priceH = H - padT - padB - volH - 10;
  const lo = Math.min(...candles.map(k => k.low));
  const hi = Math.max(...candles.map(k => k.high));
  const maxVol = Math.max(...candles.map(k => k.volume || 1), 1);
  const yP = p => padT + (hi - p) / (hi - lo || 1) * priceH;
  const plotW = W - padL - padR;
  const step = plotW / candles.length;

  // Grid & Price Axis
  ctx.font = "11px -apple-system, Segoe UI, sans-serif";
  for (let i = 0; i <= 4; i++) {
    const val = lo + (hi - lo) * (i / 4);
    const y = yP(val);
    ctx.strokeStyle = "#eceef2";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillStyle = "#6b7280";
    ctx.fillText(val.toFixed(1), W - padR + 6, y + 4);
  }

  // Volume bars
  const volTop = padT + priceH + 10;
  candles.forEach((k, i) => {
    const x = padL + i * step + step / 2;
    const vh = (k.volume / maxVol) * volH;
    ctx.fillStyle = k.close >= k.open ? "rgba(15, 118, 68, 0.22)" : "rgba(192, 40, 30, 0.22)";
    ctx.fillRect(x - Math.max(1, step * 0.3), volTop + volH - vh, Math.max(2, step * 0.6), vh);
  });

  // Moving Averages (MA20 & MA50)
  if (SHOW_MA) {
    const drawMA = (win, color) => {
      ctx.beginPath();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      let started = false;
      for (let i = win - 1; i < candles.length; i++) {
        let sum = 0;
        for (let j = i - win + 1; j <= i; j++) sum += candles[j].close;
        const x = padL + i * step + step / 2;
        const y = yP(sum / win);
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };
    drawMA(20, "#2563eb");
    drawMA(50, "#d97706");
  }

  // Candlesticks + Pattern Markers
  candles.forEach((k, i) => {
    const x = padL + i * step + step / 2;
    const up = k.close >= k.open;
    ctx.strokeStyle = up ? "#0f7644" : "#c0281e";
    ctx.fillStyle = ctx.strokeStyle;
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(x, yP(k.high)); ctx.lineTo(x, yP(k.low)); ctx.stroke();
    const yO = yP(k.open), yC = yP(k.close);
    const bw = Math.max(2, Math.min(12, step * 0.64));
    ctx.fillRect(x - bw / 2, Math.min(yO, yC), bw, Math.max(1.5, Math.abs(yC - yO)));

    if (SHOW_PATTERNS && patterns[i]) {
      const pat = patterns[i];
      const color = pat.bias === "bullish" ? "#0f7644" : (pat.bias === "bearish" ? "#c0281e" : "#9a5b13");
      const bg = pat.bias === "bullish" ? "#e7f6ee" : (pat.bias === "bearish" ? "#fdecec" : "#fef6e8");
      const shortName = pat.name.replace("Bullish ", "").replace("Bearish ", "").replace("Three White ", "3 ").replace("Three Black ", "3 ");
      const py = pat.bias === "bullish" ? Math.min(H - padB - 6, yP(k.low) + 16) : Math.max(18, yP(k.high) - 10);
      // Draw clear rounded pill badge if spaced from previous badge
      if (!drawInteractiveChart._lastTagX || Math.abs(x - drawInteractiveChart._lastTagX) > 54) {
        ctx.font = "bold 10px -apple-system, Segoe UI, sans-serif";
        const tw = ctx.measureText(shortName).width + 10;
        const bx = Math.max(padL, Math.min(W - padR - tw, x - tw / 2));
        ctx.fillStyle = bg;
        ctx.strokeStyle = color;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(bx, py - 10, tw, 15, 4);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = color;
        ctx.fillText(shortName, bx + 5, py + 1);
        drawInteractiveChart._lastTagX = x;
      } else {
        ctx.fillStyle = color;
        ctx.font = "bold 11px sans-serif";
        ctx.fillText(pat.bias === "bullish" ? "▲" : (pat.bias === "bearish" ? "▼" : "◆"), x - 5, py);
      }
    }
  });
  drawInteractiveChart._lastTagX = null;

  // Hover Crosshair
  if (hoverIdx >= 0 && hoverIdx < candles.length) {
    const k = candles[hoverIdx];
    const x = padL + hoverIdx * step + step / 2;
    const y = yP(k.close);
    ctx.save();
    ctx.strokeStyle = "rgba(15, 41, 66, 0.45)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, H - padB); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.restore();
  }

  CHART_STATE = { candles, patterns, padL, step, W, H };
}

function setupChartHover() {
  const c = document.getElementById("taChart");
  const tt = document.getElementById("chartTooltip");
  c.addEventListener("mousemove", e => {
    if (!CHART_STATE) return;
    const rect = c.getBoundingClientRect();
    const scaleX = c.width / rect.width;
    const mx = (e.clientX - rect.left) * scaleX;
    const idx = Math.floor((mx - CHART_STATE.padL) / CHART_STATE.step);
    if (idx < 0 || idx >= CHART_STATE.candles.length) {
      tt.classList.add("hidden");
      drawInteractiveChart(CHART_STATE.candles, CHART_STATE.patterns, -1);
      return;
    }
    const k = CHART_STATE.candles[idx];
    const prev = idx > 0 ? CHART_STATE.candles[idx - 1] : k;
    const chg = prev.close ? ((k.close / prev.close - 1) * 100) : 0;
    const pat = CHART_STATE.patterns[idx];
    drawInteractiveChart(CHART_STATE.candles, CHART_STATE.patterns, idx);

    tt.innerHTML = `
      <div style="font-weight:700;margin-bottom:4px;">${ACTIVE_SYM} · ${k.date}</div>
      <div class="tt-row"><span>Open</span><span class="num">${k.open.toFixed(2)}</span></div>
      <div class="tt-row"><span>High</span><span class="num">${k.high.toFixed(2)}</span></div>
      <div class="tt-row"><span>Low</span><span class="num">${k.low.toFixed(2)}</span></div>
      <div class="tt-row"><span>Close</span><span class="num">${k.close.toFixed(2)} (${chg >= 0 ? "+" : ""}${chg.toFixed(2)}%)</span></div>
      <div class="tt-row"><span>Volume</span><span class="num">${Number(k.volume).toLocaleString()}</span></div>
      ${pat ? `<div class="tt-pat">Pattern: ${pat.name}<div style="font-weight:400;font-size:11px;color:#d1d5db;">${pat.desc}</div></div>` : ""}
    `;
    tt.classList.remove("hidden");
  });

  c.addEventListener("mouseleave", () => {
    tt.classList.add("hidden");
    if (CHART_STATE) drawInteractiveChart(CHART_STATE.candles, CHART_STATE.patterns, -1);
  });
}

function renderNewsDrawer() {
  const sent = V2?.market_sentiment || {};
  const nc = sent.drivers?.news_counts || { positive: 0, neutral: 0, negative: 0, total: 0 };
  const headlines = sent.recent_headlines || [];

  const badge = document.getElementById("newsCountBadge");
  if (badge) badge.textContent = `${nc.positive}+ / ${nc.negative}-`;

  document.querySelectorAll("#newsFilterTabs .seg-btn").forEach(x => x.classList.toggle("active", x.dataset.nf === NEWS_FILTER));

  const sumBox = document.getElementById("newsSummaryBox");
  if (sumBox) {
    sumBox.innerHTML = `<div class="sig-box"><strong>Last ${nc.total} PSX Headlines:</strong> <span class="pill pill-up">${nc.positive} Positive</span> <span class="pill pill-gray">${nc.neutral} Neutral</span> <span class="pill pill-down">${nc.negative} Negative</span></div>`;
  }

  const list = document.getElementById("newsHeadlinesList");
  if (!list) return;
  const filtered = NEWS_FILTER === "ALL" ? headlines : headlines.filter(h => h.label === NEWS_FILTER);
  if (!filtered.length) {
    list.innerHTML = `<div class="muted">No ${NEWS_FILTER.toLowerCase()} headlines in recent PSX feed.</div>`;
    return;
  }

  list.innerHTML = filtered.map(h => {
    const cls = h.label === "POSITIVE" ? "pill-up" : (h.label === "NEGATIVE" ? "pill-down" : "pill-gray");
    const titleHtml = h.url
      ? `<a href="${h.url}" target="_blank" rel="noopener noreferrer" style="color:inherit;text-decoration:none;">${h.title}</a>`
      : h.title;
    return `
      <div class="day-card" style="padding:12px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;">
          <div><span class="pill pill-navy">${h.ticker || "PSX"}</span> <span class="muted num" style="font-size:11px;">${h.date || ""} · ${h.source || "PSX"}</span></div>
          <span class="pill ${cls}">${h.label}</span>
        </div>
        <div style="font-weight:600;font-size:13px;line-height:1.35;margin-bottom:4px;">${titleHtml}</div>
        <div class="muted" style="font-size:11.5px;">${h.summary || ""}</div>
      </div>`;
  }).join("");
}

function renderHistoryDrawer() {
  const h = V2.history_7d || { days: [], summary: {} };
  const badge = document.getElementById("histHitBadge");
  badge.textContent = h.summary?.accuracy_pct != null ? `${h.summary.accuracy_pct}%` : "—";

  const sumBox = document.getElementById("historySummaryBox");
  const list = document.getElementById("historyDaysList");
  const confBar = document.getElementById("histConfFilter");
  document.querySelectorAll("#histTabs .seg-btn").forEach(x => x.classList.toggle("active", x.dataset.tab === HIST_TAB));
  if (confBar) confBar.style.display = HIST_TAB === "stocks" ? "inline-flex" : "none";
  document.querySelectorAll("#histConfFilter .seg-btn").forEach(x => x.classList.toggle("active", x.dataset.conf === HIST_CONF_FILTER));

  if (HIST_TAB === "index") {
    const map = V2.index_forecasts || { "KSE-100": V2.kse100_index_forecast };
    const idxObj = map[ACTIVE_IDX] || V2.kse100_index_forecast;
    const ih = idxObj?.history || { summary: {}, rows: [] };
    const s = ih.summary || {};
    sumBox.innerHTML = s.total
      ? `<div class="sig-box"><strong>${ACTIVE_IDX} Index Hit Rate:</strong> <span class="num">${s.hits}/${s.total}</span> (<strong class="num">${s.hit_rate_pct}%</strong>) · Avg Level Error: <strong class="num">${s.mean_error_pct}%</strong></div>`
      : `<div class="muted">No matured ${ACTIVE_IDX} index history available yet.</div>`;

    list.innerHTML = (ih.rows && ih.rows.length) ? `
      <div class="day-card">
        <table class="hist-table">
          <thead><tr><th>Horizon</th><th>Pred → Target</th><th>Predicted</th><th>Actual</th><th>Err %</th><th>Result</th></tr></thead>
          <tbody>
            ${ih.rows.map(r => `
              <tr>
                <td><strong>${r.horizon}D</strong></td>
                <td class="num" style="font-size:11px;">${r.date}<br>${r.target_date}</td>
                <td class="num">${dirPill(r.predicted_dir)}<br>${Number(r.predicted_level).toLocaleString()}</td>
                <td class="num">${dirPill(r.actual_dir)}<br>${Number(r.actual_level).toLocaleString()} (${r.actual_return_pct >= 0 ? "+" : ""}${r.actual_return_pct}%)</td>
                <td class="num">${r.error_pct}%</td>
                <td><span class="pill ${r.correct ? "pill-up" : "pill-down"}">${r.correct ? "HIT" : "MISS"}</span></td>
              </tr>`).join("")}
          </tbody>
        </table>
      </div>` : "";
    return;
  }

  const allRows = (h.days || []).flatMap(d => d.rows || []);
  let minMargin = 0;
  if (HIST_CONF_FILTER === "top50" && allRows.length) {
    const margins = allRows.map(r => Math.abs((r.prob_up ?? 50) - 50)).sort((a, b) => a - b);
    minMargin = margins[Math.floor(margins.length / 2)];
  }

  const filteredDays = (h.days || []).map(day => {
    const rows = (day.rows || []).filter(r => Math.abs((r.prob_up ?? 50) - 50) >= minMargin);
    const hits = rows.filter(r => r.correct).length;
    const total = rows.length;
    return {
      date: day.date,
      rows,
      hits,
      total,
      accuracy_pct: total ? Number((hits / total * 100).toFixed(1)) : 0,
    };
  }).filter(d => d.total > 0);

  const totAll = filteredDays.reduce((s, d) => s + d.total, 0);
  const hitsAll = filteredDays.reduce((s, d) => s + d.hits, 0);
  const accAll = totAll ? (hitsAll / totAll * 100).toFixed(1) : null;
  const label = HIST_CONF_FILTER === "top50" ? "14-Day Top 50% High-Conf. Hit Rate" : "14-Day Hit Rate";

  sumBox.innerHTML = totAll
    ? `<div class="sig-box"><strong>${label}:</strong> <span class="num">${hitsAll}/${totAll}</span> (<strong class="num">${accAll}%</strong>) across last ${filteredDays.length} trading days.</div>`
    : `<div class="muted">No graded daily predictions logged yet.</div>`;

  list.innerHTML = filteredDays.map(day => `
    <div class="day-card">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong class="num">${day.date}</strong>
        <span class="pill ${day.accuracy_pct >= 60 ? "pill-up" : (day.accuracy_pct >= 50 ? "pill-amber" : "pill-down")} num">${day.hits}/${day.total} (${day.accuracy_pct}%)</span>
      </div>
      <table class="hist-table">
        <thead><tr><th>Symbol</th><th>Pred</th><th>Actual</th><th>Move</th><th>Result</th></tr></thead>
        <tbody>
          ${day.rows.map(r => `
            <tr>
              <td><strong>${r.symbol}</strong></td>
              <td>${r.predicted}</td>
              <td>${r.actual}</td>
              <td class="num">${r.actual_return_pct >= 0 ? "+" : ""}${r.actual_return_pct}%</td>
              <td><span class="pill ${r.correct ? "pill-up" : "pill-down"}">${r.correct ? "HIT" : "MISS"}</span></td>
            </tr>`).join("")}
        </tbody>
      </table>
    </div>`).join("");
}

function setupControls() {
  document.querySelectorAll("#tfButtons .seg-btn").forEach(b => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#tfButtons .seg-btn").forEach(x => x.classList.toggle("active", x === b));
      TIMEFRAME = Number(b.dataset.tf);
      loadAndDrawChart(ACTIVE_SYM);
    });
  });

  document.getElementById("toggleMA").addEventListener("click", e => {
    SHOW_MA = !SHOW_MA;
    e.target.classList.toggle("active", SHOW_MA);
    loadAndDrawChart(ACTIVE_SYM);
  });

  document.getElementById("togglePat").addEventListener("click", e => {
    SHOW_PATTERNS = !SHOW_PATTERNS;
    e.target.classList.toggle("active", SHOW_PATTERNS);
    loadAndDrawChart(ACTIVE_SYM);
  });

  document.querySelectorAll("#uniFilter .seg-btn").forEach(b => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#uniFilter .seg-btn").forEach(x => x.classList.toggle("active", x === b));
      UNI_FILTER = b.dataset.u;
      renderWatchlist();
    });
  });

  document.getElementById("stockSearch").addEventListener("input", e => {
    SEARCH_Q = e.target.value.trim().toLowerCase();
    renderWatchlist();
  });

  document.getElementById("stockSort").addEventListener("change", e => {
    SORT_BY = e.target.value;
    renderWatchlist();
  });

  document.querySelectorAll("#idxSwitcher .seg-btn").forEach(b => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#idxSwitcher .seg-btn").forEach(x => x.classList.toggle("active", x === b));
      ACTIVE_IDX = b.dataset.idx;
      renderIndexCard();
      if (HIST_TAB === "index") renderHistoryDrawer();
    });
  });

  const newsBackdrop = document.getElementById("newsDrawerBackdrop");
  document.getElementById("openNewsBtn")?.addEventListener("click", () => { renderNewsDrawer(); newsBackdrop?.classList.remove("hidden"); });
  document.getElementById("closeNewsBtn")?.addEventListener("click", () => newsBackdrop?.classList.add("hidden"));
  newsBackdrop?.addEventListener("click", e => { if (e.target === newsBackdrop) newsBackdrop.classList.add("hidden"); });
  document.querySelectorAll("#newsFilterTabs .seg-btn").forEach(b => {
    b.addEventListener("click", () => { NEWS_FILTER = b.dataset.nf; renderNewsDrawer(); });
  });

  const backdrop = document.getElementById("historyDrawerBackdrop");
  document.getElementById("openHistoryBtn").addEventListener("click", () => { HIST_TAB = "stocks"; renderHistoryDrawer(); backdrop.classList.remove("hidden"); });
  document.getElementById("openIdxHistBtn").addEventListener("click", () => { HIST_TAB = "index"; renderHistoryDrawer(); backdrop.classList.remove("hidden"); });
  document.querySelectorAll("#histTabs .seg-btn").forEach(b => {
    b.addEventListener("click", () => { HIST_TAB = b.dataset.tab; renderHistoryDrawer(); });
  });
  document.querySelectorAll("#histConfFilter .seg-btn").forEach(b => {
    b.addEventListener("click", () => { HIST_CONF_FILTER = b.dataset.conf; renderHistoryDrawer(); });
  });
  document.getElementById("closeHistoryBtn").addEventListener("click", () => backdrop.classList.add("hidden"));
  backdrop.addEventListener("click", e => { if (e.target === backdrop) backdrop.classList.add("hidden"); });

  const tokenBtn = document.getElementById("cloudTokenBtn");
  if (tokenBtn && GH_RAW) {
    tokenBtn.classList.remove("hidden");
    const refreshTokLabel = () => {
      tokenBtn.textContent = localStorage.getItem("psx_pulse_gh_pat") ? "🔑 Key Saved" : "⚙ Sync Key";
    };
    refreshTokLabel();
    tokenBtn.addEventListener("click", () => {
      const cur = localStorage.getItem("psx_pulse_gh_pat") || "";
      const val = window.prompt("Enter GitHub Fine-Grained Token (Actions: Read & Write) stored ONLY on your phone (leave blank to clear):", cur);
      if (val === null) return;
      if (val.trim()) localStorage.setItem("psx_pulse_gh_pat", val.trim());
      else localStorage.removeItem("psx_pulse_gh_pat");
      refreshTokLabel();
    });
  }

  document.getElementById("syncNowBtn").addEventListener("click", async () => {
    OHLC_CACHE = {};
    await syncBackend(true);
    await loadPlatform();
    document.getElementById("syncOverlay")?.classList.add("hidden");
  });
}

async function init() {
  setupControls();
  setupChartHover();
  await syncBackend(false);
  await loadPlatform();
  document.getElementById("syncOverlay")?.classList.add("hidden");
}

init();
