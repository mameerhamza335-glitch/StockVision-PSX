// Textbook OHLC Candlestick Pattern Recognition Engine (PSX Technical Analysis)
// Categories: bullish_reversal, bearish_reversal, continuation, indecision

window.detectCandlestickPatterns = function (candles) {
  if (!candles || candles.length < 5) return [];

  const body = c => Math.abs(c.close - c.open);
  const range = c => Math.max(c.high - c.low, 1e-9);
  const isBull = c => c.close > c.open;
  const isBear = c => c.close < c.open;
  const upperWick = c => c.high - Math.max(c.open, c.close);
  const lowerWick = c => Math.min(c.open, c.close) - c.low;
  const bodyTop = c => Math.max(c.open, c.close);
  const bodyBot = c => Math.min(c.open, c.close);

  // Rolling 5-bar average close for trend context
  const ma5 = candles.map((_, i) => {
    const start = Math.max(0, i - 4);
    let s = 0;
    for (let j = start; j <= i; j++) s += candles[j].close;
    return s / (i - start + 1);
  });

  const out = new Array(candles.length).fill(null);

  for (let i = 0; i < candles.length; i++) {
    const c = candles[i];
    const b = body(c), r = range(c), uw = upperWick(c), lw = lowerWick(c);
    const downtrend = i >= 3 && c.close < ma5[i - 1];
    const uptrend = i >= 3 && c.close > ma5[i - 1];
    const hits = [];

    // --- 3-Candle & 5-Candle Patterns (highest specificity first) ---
    if (i >= 4) {
      const c0 = candles[i - 4], c1 = candles[i - 3], c2 = candles[i - 2], c3 = candles[i - 1];
      // Rising Three Methods
      if (isBull(c0) && body(c0) > 0.5 * range(c0) &&
          isBear(c1) && isBear(c2) && isBear(c3) &&
          Math.max(c1.high, c2.high, c3.high) <= c0.high &&
          Math.min(c1.low, c2.low, c3.low) >= c0.low &&
          isBull(c) && c.close > c0.close) {
        hits.push({ name: "Rising Three Methods", cat: "continuation", bias: "bullish", desc: "Bullish continuation after brief consolidation" });
      }
      // Falling Three Methods
      if (isBear(c0) && body(c0) > 0.5 * range(c0) &&
          isBull(c1) && isBull(c2) && isBull(c3) &&
          Math.max(c1.high, c2.high, c3.high) <= c0.high &&
          Math.min(c1.low, c2.low, c3.low) >= c0.low &&
          isBear(c) && c.close < c0.close) {
        hits.push({ name: "Falling Three Methods", cat: "continuation", bias: "bearish", desc: "Bearish continuation after brief pullback" });
      }
    }

    if (i >= 2) {
      const p2 = candles[i - 2], p1 = candles[i - 1];
      // Morning Star
      if (isBear(p2) && body(p2) > 0.45 * range(p2) &&
          body(p1) < 0.3 * range(p1) && bodyTop(p1) < p2.close &&
          isBull(c) && c.close > (p2.open + p2.close) / 2) {
        hits.push({ name: "Morning Star", cat: "bullish_reversal", bias: "bullish", desc: "3-candle bullish reversal; sellers losing control" });
      }
      // Evening Star
      if (isBull(p2) && body(p2) > 0.45 * range(p2) &&
          body(p1) < 0.3 * range(p1) && bodyBot(p1) > p2.close &&
          isBear(c) && c.close < (p2.open + p2.close) / 2) {
        hits.push({ name: "Evening Star", cat: "bearish_reversal", bias: "bearish", desc: "3-candle bearish reversal at resistance" });
      }
      // Three White Soldiers
      if (isBull(p2) && isBull(p1) && isBull(c) &&
          p1.close > p2.close && c.close > p1.close &&
          p1.open >= p2.open && p1.open <= p2.close &&
          c.open >= p1.open && c.open <= p1.close &&
          body(p2) > 0.45 * range(p2) && body(p1) > 0.45 * range(p1) && b > 0.45 * r) {
        hits.push({ name: "Three White Soldiers", cat: "bullish_reversal", bias: "bullish", desc: "3 consecutive strong bullish candles" });
      }
      // Three Black Crows
      if (isBear(p2) && isBear(p1) && isBear(c) &&
          p1.close < p2.close && c.close < p1.close &&
          p1.open <= p2.open && p1.open >= p2.close &&
          c.open <= p1.open && c.open >= p1.close &&
          body(p2) > 0.45 * range(p2) && body(p1) > 0.45 * range(p1) && b > 0.45 * r) {
        hits.push({ name: "Three Black Crows", cat: "bearish_reversal", bias: "bearish", desc: "3 consecutive strong bearish candles" });
      }
      // Upside / Downside Tasuki Gap
      if (isBull(p2) && isBull(p1) && p1.open > p2.close && isBear(c) &&
          c.open < p1.close && c.open > p1.open && c.close > p2.close && c.close < p1.open) {
        hits.push({ name: "Upside Tasuki Gap", cat: "continuation", bias: "bullish", desc: "Bullish gap continuation; pullback held above gap" });
      }
      if (isBear(p2) && isBear(p1) && p1.open < p2.close && isBull(c) &&
          c.open > p1.close && c.open < p1.open && c.close < p2.close && c.close > p1.open) {
        hits.push({ name: "Downside Tasuki Gap", cat: "continuation", bias: "bearish", desc: "Bearish gap continuation; bounce stayed below gap" });
      }
    }

    // --- 2-Candle Patterns ---
    if (i >= 1) {
      const p = candles[i - 1];
      // Bullish Engulfing
      if (isBear(p) && isBull(c) && c.open <= p.close && c.close >= p.open && b > body(p) * 1.05) {
        hits.push({ name: "Bullish Engulfing", cat: "bullish_reversal", bias: "bullish", desc: "Green body fully engulfs prior red candle" });
      }
      // Bearish Engulfing
      if (isBull(p) && isBear(c) && c.open >= p.close && c.close <= p.open && b > body(p) * 1.05) {
        hits.push({ name: "Bearish Engulfing", cat: "bearish_reversal", bias: "bearish", desc: "Red body fully engulfs prior green candle" });
      }
      // Piercing Line
      if (isBear(p) && body(p) > 0.4 * range(p) && isBull(c) &&
          c.open < p.low && c.close > (p.open + p.close) / 2 && c.close < p.open) {
        hits.push({ name: "Piercing Line", cat: "bullish_reversal", bias: "bullish", desc: "Bullish candle closes above midpoint of prior red" });
      }
      // Dark Cloud Cover
      if (isBull(p) && body(p) > 0.4 * range(p) && isBear(c) &&
          c.open > p.high && c.close < (p.open + p.close) / 2 && c.close > p.open) {
        hits.push({ name: "Dark Cloud Cover", cat: "bearish_reversal", bias: "bearish", desc: "Bearish candle closes below midpoint of prior green" });
      }
    }

    // --- Single-Candle Patterns ---
    if (b <= 0.10 * r) {
      hits.push({ name: "Doji", cat: "indecision", bias: "neutral", desc: "Open and close nearly equal; market indecision" });
    } else if (b <= 0.25 * r && uw >= 2.0 * b && lw >= 2.0 * b) {
      hits.push({ name: "High Wave", cat: "indecision", bias: "neutral", desc: "Very long wicks both sides; high volatility & uncertainty" });
    } else if (lw >= 2.0 * b && uw <= 0.4 * b && b <= 0.35 * r) {
      if (downtrend) {
        hits.push({ name: "Hammer", cat: "bullish_reversal", bias: "bullish", desc: "Long lower wick after decline; rejection of lower prices" });
      } else if (uptrend) {
        hits.push({ name: "Hanging Man", cat: "bearish_reversal", bias: "bearish", desc: "Long lower wick at top of uptrend; warning of selling" });
      }
    } else if (uw >= 2.0 * b && lw <= 0.4 * b && b <= 0.35 * r) {
      if (downtrend) {
        hits.push({ name: "Inverted Hammer", cat: "bullish_reversal", bias: "bullish", desc: "Long upper wick after decline; buyers testing control" });
      } else if (uptrend) {
        hits.push({ name: "Shooting Star", cat: "bearish_reversal", bias: "bearish", desc: "Long upper wick at top of uptrend; rejection of highs" });
      }
    } else if (b <= 0.30 * r && uw >= b && lw >= b) {
      hits.push({ name: "Spinning Top", cat: "indecision", bias: "neutral", desc: "Small body with balanced wicks; pause in trend" });
    }

    if (hits.length) out[i] = hits[0];
  }

  return out;
};
