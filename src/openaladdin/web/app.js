(function () {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const TAB_META = {
    forecast: {
      title: "Future Prediction",
      subtitle: "Simulate future stock price ranges from historical returns",
    },
    risk: {
      title: "Risk (VaR)",
      subtitle: "Estimate potential losses with VaR and Expected Shortfall",
    },
    stress: {
      title: "Stress & Drawdown",
      subtitle: "Evaluate scenarios, drawdowns, covariance, and risk contributions",
    },
    attribution: {
      title: "Attribution",
      subtitle: "Explain active return with Brinson–Fachler attribution",
    },
    performance: {
      title: "Performance",
      subtitle: "Measure returns, risk-adjusted ratios, and benchmark-relative performance",
    },
    bonds: {
      title: "Fixed Income",
      subtitle: "Price bonds and measure duration, convexity, and DV01",
    },
    optimizer: {
      title: "Optimizer",
      subtitle: "Build mean–variance optimal portfolios and view the efficient frontier",
    },
    portfolio: {
      title: "Portfolio",
      subtitle: "Value holdings, compute NAV weights, and aggregate exposures",
    },
  };

  const SOURCE_LABELS = {
    sample: "Demo data (synthetic)",
    yfinance: "Yahoo Finance (yfinance)",
    stooq: "Stooq",
    fred: "FRED (economic series)",
    frankfurter: "Frankfurter (FX rates)",
    csv: "Local CSV",
  };

  const SOURCE_WARNINGS = {
    sample:
      "Demo mode uses deterministic synthetic price paths — not real market data. Switch to Yahoo Finance for live prices.",
    fred: "FRED provides economic series levels, not stock prices — a forecast here projects the economic series level, not an equity price.",
    frankfurter:
      "Frankfurter provides ECB FX reference rates, not stock prices — a forecast here projects an exchange-rate level, not an equity price.",
  };

  const state = {
    forecast: null,
    backtest: null,
    hoverIndex: -1,
    geometry: null,
    sources: [],
    sourcesLoaded: false,
    autoDemoDone: false,
    frontier: null,
  };

  // ------------------------------------------------------------------ helpers
  function fmtNum(value, digits = 2) {
    if (value === null || value === undefined) return "—";
    const num = Number(value);
    if (!Number.isFinite(num)) return "—";
    return num.toLocaleString("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function fmtPrice(value) {
    if (value === null || value === undefined) return "—";
    const num = Number(value);
    if (!Number.isFinite(num)) return "—";
    const abs = Math.abs(num);
    return fmtNum(num, abs >= 100 ? 2 : abs >= 1 ? 3 : 4);
  }

  function fmtMoney(value, digits = 2) {
    if (value === null || value === undefined) return "—";
    const num = Number(value);
    if (!Number.isFinite(num)) return "—";
    return new Intl.NumberFormat("en-US", {
      style: "currency",
      currency: "USD",
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    }).format(num);
  }

  function fmtPct(value, digits = 2, signed = false) {
    if (value === null || value === undefined) return "—";
    const num = Number(value);
    if (!Number.isFinite(num)) return "—";
    const v = num * 100;
    const text = `${Math.abs(v).toFixed(digits)}%`;
    if (v < 0) return `-${text}`;
    if (signed && v > 0) return `+${text}`;
    return text;
  }

  function fmtCov(value) {
    const num = Number(value);
    if (!Number.isFinite(num)) return "—";
    return Math.abs(num) >= 0.001 ? num.toFixed(4) : num.toExponential(2);
  }

  function parseDate(iso) {
    const s = String(iso || "").slice(0, 10);
    const d = new Date(`${s}T00:00:00Z`);
    return Number.isNaN(d.getTime()) ? null : d;
  }

  function fmtLongDate(iso) {
    const d = parseDate(iso);
    if (!d) return String(iso || "—");
    return d.toLocaleDateString("en-US", {
      year: "numeric",
      month: "short",
      day: "numeric",
      timeZone: "UTC",
    });
  }

  function fmtShortDate(iso) {
    const d = parseDate(iso);
    if (!d) return String(iso || "");
    const month = d.toLocaleString("en-US", { month: "short", timeZone: "UTC" });
    return `${month} '${String(d.getUTCFullYear()).slice(2)}`;
  }

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function parseJsonField(selector, label) {
    const raw = $(selector).value.trim();
    if (!raw) return null;
    try {
      return JSON.parse(raw);
    } catch (err) {
      throw new Error(`${label} is not valid JSON: ${err.message}`);
    }
  }

  function numberField(selector, label) {
    const raw = $(selector).value.trim();
    if (raw === "") throw new Error(`${label} is required`);
    const value = Number(raw);
    if (!Number.isFinite(value)) throw new Error(`${label} must be a number`);
    return value;
  }

  function showError(selector, message) {
    const el = $(selector);
    if (!el) return;
    el.textContent = message;
    el.classList.remove("hidden");
  }

  function hideError(selector) {
    const el = $(selector);
    if (!el) return;
    el.classList.add("hidden");
    el.textContent = "";
  }

  function setLoading(button, loading, label) {
    if (!button) return;
    button.disabled = loading;
    button.classList.toggle("loading", loading);
    button.textContent = label;
  }

  function renderMetrics(container, items) {
    const el = typeof container === "string" ? $(container) : container;
    if (!el) return;
    el.innerHTML = items
      .map((item) => {
        const tone = item.tone ? ` ${item.tone}` : "";
        const sub = item.sub ? `<div class="metric-sub">${escapeHtml(item.sub)}</div>` : "";
        return `<div class="metric${tone}">
          <div class="metric-label">${escapeHtml(item.label)}</div>
          <div class="metric-value">${escapeHtml(item.value)}</div>
          ${sub}
        </div>`;
      })
      .join("");
  }

  function renderTableHead(table, labels) {
    table.querySelector("thead").innerHTML = `<tr>${labels
      .map((label) => `<th>${escapeHtml(label)}</th>`)
      .join("")}</tr>`;
  }

  function sourceLabel(source) {
    return SOURCE_LABELS[source] || source;
  }

  function safeFilename(value) {
    return String(value || "openaladdin").replace(/[^A-Za-z0-9._-]+/g, "_");
  }

  async function api(path, options = {}) {
    const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
    try {
      const apiKey = window.localStorage.getItem("openaladdin_api_key");
      if (apiKey) headers["X-API-Key"] = apiKey;
    } catch (err) {
      /* localStorage may be unavailable; ignore */
    }
    let response;
    try {
      response = await fetch(path, { ...options, headers });
    } catch (err) {
      throw new Error("Network error: could not reach the OpenALADDIN API.");
    }
    let data = null;
    try {
      data = await response.json();
    } catch (err) {
      data = null;
    }
    if (!response.ok) {
      let detail = data && data.detail ? data.detail : `Request failed (HTTP ${response.status})`;
      if (Array.isArray(detail)) {
        detail = detail
          .map((entry) => `${(entry.loc || []).join(".") || "request"}: ${entry.msg || "invalid"}`)
          .join("; ");
      }
      if (typeof detail !== "string") detail = JSON.stringify(detail);
      if (response.status === 401) {
        detail +=
          " — configure a key in the browser console with localStorage.setItem('openaladdin_api_key', '<key>').";
      }
      throw new Error(detail);
    }
    return data;
  }

  // ------------------------------------------------------------------ tabs
  function activateTab(name) {
    if (!TAB_META[name]) return;
    $$(".tab").forEach((btn) => {
      const active = btn.dataset.tab === name;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    $$(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${name}`);
    });
    $("#page-title").textContent = TAB_META[name].title;
    $("#page-subtitle").textContent = TAB_META[name].subtitle;
    if (name === "forecast" && state.forecast) {
      window.requestAnimationFrame(() => drawForecast(state.forecast, state.hoverIndex));
    }
    if (name === "optimizer" && state.frontier) {
      window.requestAnimationFrame(() => drawFrontier());
    }
  }

  // ------------------------------------------------------------------ health
  async function checkHealth() {
    const chip = $("#api-status");
    try {
      const response = await fetch("/health");
      if (!response.ok) throw new Error("unhealthy");
      const data = await response.json();
      chip.textContent = `API online · v${data.version}`;
      chip.classList.remove("error");
      chip.classList.add("ok");
    } catch (err) {
      chip.textContent = "API offline";
      chip.classList.remove("ok");
      chip.classList.add("error");
    }
  }

  // ------------------------------------------------------------------ sources
  function sourceOptionLabel(source) {
    const label = SOURCE_LABELS[source.name] || source.name;
    return source.available ? label : `${label} (unavailable)`;
  }

  function updateSourceNote() {
    const select = $("#forecast-source");
    const note = $("#forecast-source-note");
    if (!select || !note) return;
    const name = select.value;
    const meta = state.sources.find((source) => source.name === name);
    const warning = SOURCE_WARNINGS[name] || "";
    if (warning) {
      note.textContent = warning;
      note.classList.add("warning");
    } else if (meta && meta.description) {
      note.textContent = meta.description;
      note.classList.remove("warning");
    } else {
      note.textContent = "";
      note.classList.remove("warning");
    }
  }

  function populateSources(sources) {
    const select = $("#forecast-source");
    if (!select) return;
    const previous = select.value;
    select.innerHTML = "";
    sources.forEach((source) => {
      const option = document.createElement("option");
      option.value = source.name;
      option.textContent = sourceOptionLabel(source);
      option.disabled = !source.available;
      option.title = source.description || "";
      select.appendChild(option);
    });
    const previousAvailable = sources.find((s) => s.name === previous && s.available);
    const fallback =
      previousAvailable ||
      sources.find((s) => s.name === "sample" && s.available) ||
      sources.find((s) => s.name === "yfinance" && s.available) ||
      sources.find((s) => s.available) ||
      sources[0];
    if (fallback) select.value = fallback.name;
    updateSourceNote();
  }

  async function loadSources() {
    try {
      const data = await api("/api/v1/data/sources");
      state.sources = Array.isArray(data.sources) ? data.sources : [];
      state.sourcesLoaded = true;
      populateSources(state.sources);
      const sampleAvailable = state.sources.some((s) => s.name === "sample" && s.available);
      if (!state.autoDemoDone && sampleAvailable) {
        state.autoDemoDone = true;
        runDemo();
      }
    } catch (err) {
      state.sources = [
        { name: "sample", available: true, description: "Built-in synthetic demo data" },
        { name: "yfinance", available: true, description: "Yahoo Finance" },
      ];
      populateSources(state.sources);
      const note = $("#forecast-source-note");
      if (note) {
        note.textContent = "Could not load source availability from the API; using fallback options.";
        note.classList.add("warning");
      }
    }
  }

  // ------------------------------------------------------------------ forecast
  function runDemo() {
    const select = $("#forecast-source");
    const sampleOption = $$("option", select).find(
      (option) => option.value === "sample" && !option.disabled
    );
    if (sampleOption) select.value = "sample";
    $("#forecast-symbol").value = "AAPL";
    $("#forecast-lookback").value = "365";
    $("#forecast-horizon").value = "30";
    $("#forecast-model").value = "ensemble";
    $("#forecast-confidence").value = "0.9";
    $("#forecast-sims").value = "2000";
    $("#forecast-seed").value = "42";
    const cache = $("#forecast-use-cache");
    if (cache) cache.checked = false;
    updateSourceNote();
    submitForecast();
  }

  function buildForecastPayload() {
    const symbol = $("#forecast-symbol").value.trim();
    if (!symbol) throw new Error("Enter a ticker symbol");
    return {
      symbol,
      source: $("#forecast-source").value,
      lookback_days: Number($("#forecast-lookback").value),
      horizon: numberField("#forecast-horizon", "Horizon"),
      model: $("#forecast-model").value,
      confidence: Number($("#forecast-confidence").value),
      n_sims: numberField("#forecast-sims", "Simulations"),
      seed: numberField("#forecast-seed", "Seed"),
      use_cache: Boolean($("#forecast-use-cache") && $("#forecast-use-cache").checked),
    };
  }

  async function runForecast(event) {
    if (event) event.preventDefault();
    await submitForecast();
  }

  async function submitForecast() {
    hideError("#forecast-error");
    const button = $("#forecast-submit");
    const badge = $("#forecast-badge");
    setLoading(button, true, "Running simulation…");
    badge.textContent = "Running";
    try {
      const payload = buildForecastPayload();
      const data = await api("/api/v1/forecast/stock", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      state.forecast = data;
      state.hoverIndex = -1;
      renderForecast(data);
      resetBacktestView();
    } catch (err) {
      badge.textContent = "Error";
      showError("#forecast-error", err.message);
    } finally {
      setLoading(button, false, "Run prediction");
    }
  }

  function renderForecast(data) {
    const d = data.diagnostics;
    $("#forecast-title").textContent = `${data.symbol} price forecast`;
    $("#forecast-subtitle").textContent =
      `${sourceLabel(data.source)} · as of ${fmtLongDate(data.as_of)} · ` +
      `${d.observations} historical observations`;
    $("#forecast-badge").textContent =
      `${data.model.toUpperCase()} · ${data.horizon} trading days · ` +
      `${Math.round(data.confidence * 100)}% band`;
    $("#forecast-empty").classList.add("hidden");
    $("#forecast-tooltip").classList.add("hidden");
    const csvButton = $("#forecast-download-csv");
    const pngButton = $("#forecast-download-png");
    if (csvButton) csvButton.disabled = false;
    if (pngButton) pngButton.disabled = false;

    renderMetrics("#forecast-metrics", [
      {
        label: "Last price",
        value: fmtMoney(data.last_price),
        sub: `As of ${fmtLongDate(data.as_of)}`,
      },
      {
        label: `Expected price (${data.horizon}d)`,
        value: fmtMoney(d.expected_price),
        sub: `${fmtPct(d.expected_return, 2, true)} vs last price`,
        tone: d.expected_return >= 0 ? "up" : "down",
      },
      {
        label: "Probability up",
        value: fmtPct(d.probability_up, 1),
        sub: "Simulated paths ending above last price",
        tone: d.probability_up >= 0.5 ? "up" : "down",
      },
      {
        label: `${Math.round(data.confidence * 100)}% range at horizon`,
        value: `${fmtMoney(d.lower_end)} – ${fmtMoney(d.upper_end)}`,
        sub: "Lower to upper simulated band",
      },
      {
        label: "Annualized return",
        value: fmtPct(d.annualized_return, 2, true),
        sub: "Historical log-return estimate",
        tone: d.annualized_return >= 0 ? "up" : "down",
      },
      {
        label: "Annualized volatility",
        value: fmtPct(d.annualized_volatility, 2),
        sub: "Daily volatility × √252",
      },
    ]);

    renderForecastTable(data);
    window.requestAnimationFrame(() => drawForecast(data, -1));
  }

  function renderForecastTable(data) {
    const details = $("#forecast-table-details");
    const table = $("#forecast-table");
    if (!details || !table) return;
    const rows = [];
    for (let j = 1; j < data.forecast_dates.length; j++) {
      rows.push(`<tr>
        <td>${escapeHtml(fmtLongDate(data.forecast_dates[j]))}</td>
        <td>${escapeHtml(fmtMoney(data.forecast_mean[j]))}</td>
        <td>${escapeHtml(fmtMoney(data.forecast_median[j]))}</td>
        <td>${escapeHtml(fmtMoney(data.forecast_lower[j]))}</td>
        <td>${escapeHtml(fmtMoney(data.forecast_upper[j]))}</td>
      </tr>`);
    }
    table.querySelector("tbody").innerHTML = rows.join("");
    details.classList.remove("hidden");
  }

  function drawForecast(data, hoverIndex = -1) {
    const canvas = $("#forecast-chart");
    if (!canvas || !data) return;
    const wrap = canvas.parentElement;
    const cssW = wrap.clientWidth;
    const cssH = wrap.clientHeight;
    if (cssW < 40 || cssH < 40) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const hist = data.history_prices;
    const H = hist.length;
    const F = data.forecast_dates.length;
    const total = H + F - 1;
    const labels = [...data.history_dates, ...data.forecast_dates.slice(1)];

    const padL = cssW < 520 ? 54 : 66;
    const padR = 20;
    const padT = 20;
    const padB = 36;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;
    if (plotW <= 20 || plotH <= 20) return;

    const allValues = [
      ...hist,
      ...data.forecast_lower,
      ...data.forecast_upper,
      ...data.forecast_mean,
      ...data.forecast_median,
    ];
    let minV = Math.min(...allValues);
    let maxV = Math.max(...allValues);
    if (!Number.isFinite(minV) || !Number.isFinite(maxV)) return;
    if (minV === maxV) {
      minV -= 1;
      maxV += 1;
    }
    const padding = (maxV - minV) * 0.06;
    minV -= padding;
    maxV += padding;

    const xOf = (i) => padL + (i / Math.max(total - 1, 1)) * plotW;
    const yOf = (v) => padT + (1 - (v - minV) / (maxV - minV)) * plotH;

    // Grid + y-axis labels
    ctx.font = "11px Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.textBaseline = "middle";
    const yTicks = 5;
    for (let i = 0; i <= yTicks; i++) {
      const value = minV + ((maxV - minV) * i) / yTicks;
      const y = yOf(value);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.11)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      ctx.fillStyle = "#7f90b3";
      ctx.textAlign = "right";
      ctx.fillText(fmtPrice(value), padL - 10, y);
    }

    // X-axis labels
    const xTickCount = Math.min(cssW < 520 ? 3 : 5, total);
    const used = new Set();
    for (let k = 0; k < xTickCount; k++) {
      const idx = Math.round((k * (total - 1)) / Math.max(xTickCount - 1, 1));
      if (used.has(idx)) continue;
      used.add(idx);
      const x = xOf(idx);
      ctx.fillStyle = "#7f90b3";
      ctx.textBaseline = "alphabetic";
      ctx.textAlign = k === 0 ? "left" : k === xTickCount - 1 ? "right" : "center";
      ctx.fillText(fmtShortDate(labels[idx]), x, cssH - 12);
    }

    // Forecast background region
    const splitX = xOf(H - 1);
    const split = H - 1;
    ctx.fillStyle = "rgba(56, 189, 248, 0.04)";
    ctx.fillRect(splitX, padT, padL + plotW - splitX, plotH);

    // Confidence band
    ctx.beginPath();
    for (let j = 0; j < F; j++) {
      const idx = split + j;
      const x = xOf(idx);
      const y = yOf(data.forecast_lower[j]);
      if (j === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    for (let j = F - 1; j >= 0; j--) {
      const idx = split + j;
      ctx.lineTo(xOf(idx), yOf(data.forecast_upper[j]));
    }
    ctx.closePath();
    const bandGradient = ctx.createLinearGradient(0, padT, 0, padT + plotH);
    bandGradient.addColorStop(0, "rgba(56, 189, 248, 0.24)");
    bandGradient.addColorStop(1, "rgba(167, 139, 250, 0.1)");
    ctx.fillStyle = bandGradient;
    ctx.fill();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.28)";
    ctx.lineWidth = 1;
    ctx.stroke();

    // Historical area fill
    ctx.beginPath();
    for (let i = 0; i < H; i++) {
      const x = xOf(i);
      const y = yOf(hist[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.lineTo(xOf(H - 1), padT + plotH);
    ctx.lineTo(xOf(0), padT + plotH);
    ctx.closePath();
    const histGradient = ctx.createLinearGradient(0, padT, 0, padT + plotH);
    histGradient.addColorStop(0, "rgba(203, 213, 225, 0.11)");
    histGradient.addColorStop(1, "rgba(203, 213, 225, 0)");
    ctx.fillStyle = histGradient;
    ctx.fill();

    // Historical line
    ctx.beginPath();
    for (let i = 0; i < H; i++) {
      const x = xOf(i);
      const y = yOf(hist[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.stroke();

    const drawProjection = (values, color, width, dash) => {
      ctx.save();
      ctx.beginPath();
      for (let j = 0; j < F; j++) {
        const x = xOf(split + j);
        const y = yOf(values[j]);
        if (j === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.stroke();
      ctx.restore();
    };

    drawProjection(data.forecast_mean, "#a78bfa", 1.6, [5, 5]);
    drawProjection(data.forecast_median, "#38bdf8", 2.3, []);

    // Divider between history and projection
    ctx.save();
    ctx.setLineDash([4, 5]);
    ctx.strokeStyle = "rgba(226, 232, 240, 0.32)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(splitX, padT);
    ctx.lineTo(splitX, padT + plotH);
    ctx.stroke();
    ctx.restore();

    // Anchor dot
    ctx.beginPath();
    ctx.arc(splitX, yOf(hist[H - 1]), 4, 0, Math.PI * 2);
    ctx.fillStyle = "#e8eefb";
    ctx.fill();
    ctx.strokeStyle = "#0b1223";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Hover crosshair and marker
    if (hoverIndex >= 0 && hoverIndex < total) {
      const hx = xOf(hoverIndex);
      ctx.save();
      ctx.strokeStyle = "rgba(226, 232, 240, 0.38)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hx, padT);
      ctx.lineTo(hx, padT + plotH);
      ctx.stroke();
      ctx.restore();

      let value;
      let color;
      if (hoverIndex < H) {
        value = hist[hoverIndex];
        color = "#e8eefb";
      } else {
        const j = hoverIndex - split;
        value = data.forecast_median[j];
        color = "#38bdf8";
      }
      ctx.beginPath();
      ctx.arc(hx, yOf(value), 4.5, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = "#0b1223";
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    state.geometry = {
      padL,
      padR,
      padT,
      padB,
      plotW,
      plotH,
      total,
      split,
      labels,
      hist,
      H,
      F,
      cssW,
      cssH,
    };
  }

  function showForecastTooltip(index, event, canvas, geometry, data) {
    const tooltip = $("#forecast-tooltip");
    if (!tooltip) return;
    const rect = canvas.getBoundingClientRect();
    let html = `<div class="tt-date">${escapeHtml(fmtLongDate(geometry.labels[index]))}</div>`;
    if (index < geometry.H) {
      html += `<div class="tt-row"><span>Historical price</span><b>${fmtMoney(geometry.hist[index])}</b></div>`;
    } else {
      const j = index - geometry.split;
      html += `<div class="tt-row"><span>Mean</span><b>${fmtMoney(data.forecast_mean[j])}</b></div>`;
      html += `<div class="tt-row"><span>Median</span><b>${fmtMoney(data.forecast_median[j])}</b></div>`;
      html += `<div class="tt-row"><span>${Math.round(data.confidence * 100)}% band</span><b>${fmtMoney(data.forecast_lower[j])} – ${fmtMoney(data.forecast_upper[j])}</b></div>`;
    }
    tooltip.innerHTML = html;
    tooltip.classList.remove("hidden");

    const tw = tooltip.offsetWidth;
    const th = tooltip.offsetHeight;
    const cursorX = event.clientX - rect.left;
    const cursorY = event.clientY - rect.top;
    let left = cursorX + 14;
    if (left + tw > geometry.cssW - 8) left = cursorX - tw - 14;
    left = Math.max(8, left);
    let top = cursorY - th - 12;
    if (top < 8) top = cursorY + 16;
    if (top + th > geometry.cssH - 8) top = geometry.cssH - th - 8;
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${Math.max(8, top)}px`;
  }

  function hideForecastTooltip() {
    const tooltip = $("#forecast-tooltip");
    if (tooltip) tooltip.classList.add("hidden");
  }

  function bindForecastChart() {
    const canvas = $("#forecast-chart");
    if (!canvas) return;
    canvas.addEventListener("mousemove", (event) => {
      const data = state.forecast;
      const geometry = state.geometry;
      if (!data || !geometry) return;
      const rect = canvas.getBoundingClientRect();
      const x = event.clientX - rect.left;
      if (x < geometry.padL || x > geometry.padL + geometry.plotW) {
        hideForecastTooltip();
        if (state.hoverIndex !== -1) {
          state.hoverIndex = -1;
          drawForecast(data, -1);
        }
        return;
      }
      const ratio = (x - geometry.padL) / geometry.plotW;
      const index = Math.max(0, Math.min(geometry.total - 1, Math.round(ratio * (geometry.total - 1))));
      if (state.hoverIndex !== index) {
        state.hoverIndex = index;
        drawForecast(data, index);
      }
      showForecastTooltip(index, event, canvas, state.geometry, data);
    });
    canvas.addEventListener("mouseleave", () => {
      hideForecastTooltip();
      if (state.forecast && state.hoverIndex !== -1) {
        state.hoverIndex = -1;
        drawForecast(state.forecast, -1);
      }
    });
  }

  // ------------------------------------------------------------------ exports
  function triggerDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function downloadForecastCsv() {
    const data = state.forecast;
    if (!data) return;
    const lines = ["date,type,price,mean,median,lower,upper"];
    data.history_dates.forEach((date, i) => {
      lines.push([date, "history", data.history_prices[i], "", "", "", ""].join(","));
    });
    for (let j = 1; j < data.forecast_dates.length; j++) {
      lines.push(
        [
          data.forecast_dates[j],
          "forecast",
          "",
          data.forecast_mean[j],
          data.forecast_median[j],
          data.forecast_lower[j],
          data.forecast_upper[j],
        ].join(",")
      );
    }
    triggerDownload(
      new Blob([lines.join("\n") + "\n"], { type: "text/csv;charset=utf-8" }),
      `${safeFilename(data.symbol)}_forecast_${data.as_of}.csv`
    );
  }

  function downloadForecastPng() {
    const source = $("#forecast-chart");
    const data = state.forecast;
    if (!data || !source || !source.width || !source.height) return;
    const out = document.createElement("canvas");
    out.width = source.width;
    out.height = source.height;
    const ctx = out.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "#0b1223";
    ctx.fillRect(0, 0, out.width, out.height);
    ctx.drawImage(source, 0, 0);
    out.toBlob((blob) => {
      if (blob) {
        triggerDownload(blob, `${safeFilename(data.symbol)}_forecast_${data.as_of}.png`);
      }
    }, "image/png");
  }

  // ------------------------------------------------------------------ backtest
  function resetBacktestView() {
    state.backtest = null;
    hideError("#backtest-error");
    const results = $("#backtest-results");
    if (results) results.classList.add("hidden");
    const empty = $("#backtest-empty");
    if (empty) empty.classList.remove("hidden");
    const badge = $("#backtest-badge");
    if (badge) badge.textContent = "Not run";
  }

  function buildBacktestPayload() {
    const payload = buildForecastPayload();
    return {
      ...payload,
      n_sims: Math.max(100, Math.min(500, Math.round(Number(payload.n_sims) || 500))),
      step: 5,
      max_windows: 12,
      min_train_observations: 60,
    };
  }

  async function runBacktest() {
    hideError("#backtest-error");
    const button = $("#backtest-submit");
    const badge = $("#backtest-badge");
    setLoading(button, true, "Validating…");
    badge.textContent = "Running";
    try {
      const payload = buildBacktestPayload();
      const data = await api("/api/v1/forecast/backtest", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      state.backtest = data;
      renderBacktest(data);
    } catch (err) {
      badge.textContent = "Error";
      showError("#backtest-error", err.message);
    } finally {
      setLoading(button, false, "Validate model");
    }
  }

  function renderBacktest(data) {
    const badge = $("#backtest-badge");
    if (badge) badge.textContent = `Complete · ${data.n_windows} windows`;
    const empty = $("#backtest-empty");
    if (empty) empty.classList.add("hidden");
    const results = $("#backtest-results");
    if (results) results.classList.remove("hidden");

    const beatsNaive = data.mape <= data.baseline_mape;
    renderMetrics("#backtest-metrics", [
      {
        label: "Forecast MAPE",
        value: fmtPct(data.mape, 2),
        sub: `Naive baseline ${fmtPct(data.baseline_mape, 2)}`,
        tone: beatsNaive ? "up" : "down",
      },
      {
        label: "Directional accuracy",
        value: fmtPct(data.directional_accuracy, 1),
        sub: "Windows with the correct up/down sign",
        tone: data.directional_accuracy >= 0.5 ? "up" : "down",
      },
      {
        label: "Band coverage",
        value: fmtPct(data.interval_coverage, 1),
        sub: `Target ${fmtPct(data.confidence, 0)} · avg width ${fmtPct(data.mean_interval_width, 1)}`,
        tone: data.interval_coverage >= data.confidence ? "up" : "",
      },
      {
        label: "Median APE",
        value: fmtPct(data.median_ape, 2),
        sub: `${data.n_windows} rolling windows · ${data.horizon}d horizon`,
      },
      {
        label: "Validation verdict",
        value: beatsNaive ? "Beats naive" : "Lags naive",
        sub: `Median forecast vs last-price baseline`,
        tone: beatsNaive ? "up" : "down",
      },
      {
        label: "Settings",
        value: `${String(data.model).toUpperCase()} · seed ${data.seed}`,
        sub: `${data.n_sims} sims/window · step ${data.step}d`,
      },
    ]);

    const table = $("#backtest-table");
    if (!table) return;
    renderTableHead(table, [
      "Origin",
      "Target",
      "Last",
      "Realized",
      "Median fcst",
      "Band",
      "Covered",
      "Direction",
    ]);
    table.querySelector("tbody").innerHTML = data.records
      .map((record) => {
        const coveredClass = record.in_band ? "pos" : "neg";
        const directionClass = record.direction_correct ? "pos" : "neg";
        return `<tr>
          <td>${escapeHtml(fmtLongDate(record.origin_date))}</td>
          <td>${escapeHtml(fmtLongDate(record.target_date))}</td>
          <td>${escapeHtml(fmtMoney(record.last_price))}</td>
          <td>${escapeHtml(fmtMoney(record.realized_price))}</td>
          <td>${escapeHtml(fmtMoney(record.predicted_median))}</td>
          <td>${escapeHtml(fmtMoney(record.lower))} – ${escapeHtml(fmtMoney(record.upper))}</td>
          <td class="${coveredClass}">${record.in_band ? "Yes" : "No"}</td>
          <td class="${directionClass}">${record.direction_correct ? "Correct" : "Wrong"}</td>
        </tr>`;
      })
      .join("");
  }

  // ------------------------------------------------------------------ risk
  async function runRisk(event) {
    event.preventDefault();
    hideError("#risk-error");
    const button = $("#risk-form button[type=submit]");
    setLoading(button, true, "Calculating…");
    try {
      const weights = parseJsonField("#risk-weights", "Weights");
      if (!Array.isArray(weights)) throw new Error("Weights must be a JSON array of numbers");
      const covariance = parseJsonField("#risk-cov", "Covariance matrix");
      const returns = parseJsonField("#risk-returns", "Returns matrix");
      const payload = {
        weights,
        method: $("#risk-method").value,
        confidence: Number($("#risk-confidence").value),
        portfolio_value: numberField("#risk-value", "Portfolio value"),
        horizon: numberField("#risk-horizon", "Horizon"),
        n_sims: numberField("#risk-sims", "Monte Carlo simulations"),
        seed: numberField("#risk-seed", "Seed"),
      };
      if (covariance !== null) payload.covariance = covariance;
      if (returns !== null) payload.returns = returns;
      const data = await api("/api/v1/risk/var", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      renderMetrics("#risk-metrics", [
        {
          label: "Value at Risk",
          value: fmtMoney(data.var, 0),
          sub: `${fmtPct(data.confidence, 0)} confidence · ${data.horizon} period horizon`,
          tone: "down",
        },
        {
          label: "Expected Shortfall",
          value: fmtMoney(data.expected_shortfall, 0),
          sub: "Average loss beyond VaR in the tail",
          tone: "down",
        },
        {
          label: "Portfolio volatility",
          value: fmtPct(data.volatility, 2),
          sub: "Per period",
        },
        {
          label: "Method",
          value: String(data.method).replace("_", " "),
          sub: `Portfolio value ${fmtMoney(data.portfolio_value, 0)}`,
        },
      ]);
    } catch (err) {
      showError("#risk-error", err.message);
    } finally {
      setLoading(button, false, "Calculate risk");
    }
  }

  // ------------------------------------------------------------------ stress
  function updateStressCovParam() {
    const method = $("#stress-cov-method").value;
    const input = $("#stress-cov-param");
    if (!input) return;
    input.value = method === "shrinkage" ? "0.2" : "0.94";
  }

  async function runStress(event) {
    event.preventDefault();
    hideError("#stress-error");
    const button = $("#stress-form button[type=submit]");
    const badge = $("#stress-badge");
    setLoading(button, true, "Running…");
    badge.textContent = "Running";
    try {
      const weights = parseJsonField("#stress-weights", "Weights");
      if (!Array.isArray(weights)) throw new Error("Weights must be a JSON array of numbers");
      const scenarios = parseJsonField("#stress-scenarios", "Scenarios");
      if (!scenarios || typeof scenarios !== "object" || Array.isArray(scenarios)) {
        throw new Error("Scenarios must be a JSON object mapping names to shock arrays");
      }
      const returns = parseJsonField("#stress-returns", "Asset returns matrix");
      if (!Array.isArray(returns)) throw new Error("Asset returns must be a JSON matrix");
      const portfolioValue = numberField("#stress-value", "Portfolio value");
      const replayWindow = numberField("#stress-replay", "Replay window");
      const method = $("#stress-cov-method").value;
      const param = numberField("#stress-cov-param", "Decay / shrinkage");
      const covPayload = { returns, method };
      if (method === "ewma") covPayload.decay = param;
      if (method === "shrinkage") covPayload.delta = param;

      const covariance = await api("/api/v1/risk/covariance", {
        method: "POST",
        body: JSON.stringify(covPayload),
      });
      const [drawdown, stress, contributions] = await Promise.all([
        api("/api/v1/risk/drawdown", {
          method: "POST",
          body: JSON.stringify({ asset_returns: returns, weights }),
        }),
        api("/api/v1/risk/stress", {
          method: "POST",
          body: JSON.stringify({
            weights,
            portfolio_value: portfolioValue,
            scenarios,
            returns,
            replay_window: replayWindow,
          }),
        }),
        api("/api/v1/risk/contributions", {
          method: "POST",
          body: JSON.stringify({ weights, covariance: covariance.covariance }),
        }),
      ]);
      renderStress({ weights, drawdown, stress, contributions, covariance, portfolioValue });
      badge.textContent = "Complete";
    } catch (err) {
      badge.textContent = "Error";
      showError("#stress-error", err.message);
    } finally {
      setLoading(button, false, "Run stress diagnostics");
    }
  }

  function renderStress({ weights, drawdown, stress, contributions, covariance, portfolioValue }) {
    $("#stress-subtitle").textContent =
      `${weights.length} assets · weights [${weights.map((w) => fmtPct(w, 1)).join(", ")}] · ` +
      `portfolio ${fmtMoney(portfolioValue, 0)}`;

    renderMetrics("#stress-metrics", [
      {
        label: "Max drawdown",
        value: fmtPct(drawdown.max_drawdown, 2),
        sub: "Peak-to-trough decline",
        tone: drawdown.max_drawdown > 0 ? "down" : "",
      },
      {
        label: "Current drawdown",
        value: fmtPct(drawdown.current_drawdown, 2),
        sub: "End-of-sample underwater amount",
        tone: drawdown.current_drawdown > 0 ? "down" : "",
      },
      {
        label: "Average drawdown",
        value: fmtPct(drawdown.avg_drawdown, 2),
        sub: "Average of negative drawdowns",
      },
      {
        label: "Longest underwater",
        value: `${drawdown.max_drawdown_duration} periods`,
        sub: "Longest peak-to-recovery stretch",
      },
      {
        label: "Portfolio volatility",
        value: fmtPct(contributions.volatility, 2),
        sub: "Per period · from component contributions",
      },
      {
        label: "Covariance method",
        value: String(covariance.method).toUpperCase(),
        sub: `${covariance.n_periods} periods × ${covariance.n_assets} assets`,
      },
    ]);

    const contributionList = $("#stress-contributions");
    if (contributionList) {
      const percents = contributions.percent || [];
      contributionList.innerHTML = percents
        .map((percent, index) => {
          const value = Number(percent) || 0;
          const width = Math.max(0, Math.min(100, Math.abs(value) * 100));
          return `<div class="weight-row">
            <span class="weight-name">Asset ${index + 1}</span>
            <div class="weight-track"><div class="weight-fill${value < 0 ? " neg" : ""}" style="width:${width.toFixed(1)}%"></div></div>
            <span class="weight-value">${fmtPct(value, 1, true)}</span>
          </div>`;
        })
        .join("");
    }

    const covWrap = $("#stress-cov-table-wrap");
    const covTable = $("#stress-cov-table");
    if (covWrap && covTable && covariance.covariance) {
      const matrix = covariance.covariance;
      const n = matrix.length;
      const headers = ["Asset", ...Array.from({ length: n }, (_, i) => `Asset ${i + 1}`)];
      renderTableHead(covTable, headers);
      covTable.querySelector("tbody").innerHTML = matrix
        .map(
          (row, i) =>
            `<tr><td>Asset ${i + 1}</td>${row
              .map((value) => `<td>${escapeHtml(fmtCov(value))}</td>`)
              .join("")}</tr>`
        )
        .join("");
      covWrap.classList.remove("hidden");
    }

    const stressTable = $("#stress-table");
    if (stressTable) {
      renderTableHead(stressTable, ["Scenario", "Portfolio return", "P&L", "Loss"]);
      stressTable.querySelector("tbody").innerHTML = stress.results
        .map((row) => {
          const returnClass = row.portfolio_return >= 0 ? "pos" : "neg";
          const pnlClass = row.pnl >= 0 ? "pos" : "neg";
          const lossClass = row.loss > 0 ? "neg" : "pos";
          return `<tr>
            <td>${escapeHtml(row.scenario)}</td>
            <td class="${returnClass}">${fmtPct(row.portfolio_return, 2, true)}</td>
            <td class="${pnlClass}">${fmtMoney(row.pnl)}</td>
            <td class="${lossClass}">${fmtMoney(row.loss)}</td>
          </tr>`;
        })
        .join("");
    }
  }

  // ------------------------------------------------------------------ attribution
  async function runAttribution(event) {
    event.preventDefault();
    hideError("#attribution-error");
    const button = $("#attribution-form button[type=submit]");
    const badge = $("#attribution-badge");
    setLoading(button, true, "Running…");
    try {
      const payload = {
        portfolio_weights: parseJsonField("#attr-pw", "Portfolio weights"),
        benchmark_weights: parseJsonField("#attr-bw", "Benchmark weights"),
        portfolio_returns: parseJsonField("#attr-pr", "Portfolio returns"),
        benchmark_returns: parseJsonField("#attr-br", "Benchmark returns"),
      };
      for (const [key, value] of Object.entries(payload)) {
        if (!value || typeof value !== "object" || Array.isArray(value)) {
          throw new Error(`${key.replace(/_/g, " ")} must be a JSON object`);
        }
      }
      const data = await api("/api/v1/performance/attribution", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      renderAttribution(data);
      badge.textContent = "Complete";
    } catch (err) {
      badge.textContent = "Error";
      showError("#attribution-error", err.message);
    } finally {
      setLoading(button, false, "Run attribution");
    }
  }

  function renderAttribution(data) {
    $("#attribution-subtitle").textContent =
      `Portfolio ${fmtPct(data.portfolio_return)} vs benchmark ${fmtPct(data.benchmark_return)} · ` +
      `active return ${fmtPct(data.active_return, 2, true)}`;

    const toneOf = (v) => (v > 0 ? "up" : v < 0 ? "down" : "");

    renderMetrics("#attribution-metrics", [
      {
        label: "Active return",
        value: fmtPct(data.active_return, 2, true),
        sub: `Portfolio ${fmtPct(data.portfolio_return)} · Benchmark ${fmtPct(data.benchmark_return)}`,
        tone: toneOf(data.active_return),
      },
      {
        label: "Allocation effect",
        value: fmtPct(data.total_allocation, 2, true),
        sub: "Weight differences × relative benchmark returns",
        tone: toneOf(data.total_allocation),
      },
      {
        label: "Selection effect",
        value: fmtPct(data.total_selection, 2, true),
        sub: "Benchmark weights × segment outperformance",
        tone: toneOf(data.total_selection),
      },
      {
        label: "Interaction effect",
        value: fmtPct(data.total_interaction, 2, true),
        sub: "Combined weight and selection effects",
        tone: toneOf(data.total_interaction),
      },
    ]);

    const columns = [
      { key: "segment", label: "Segment", text: true },
      { key: "portfolio_weight", label: "Portfolio wt" },
      { key: "benchmark_weight", label: "Benchmark wt" },
      { key: "allocation", label: "Allocation", signed: true, colored: true },
      { key: "selection", label: "Selection", signed: true, colored: true },
      { key: "interaction", label: "Interaction", signed: true, colored: true },
      { key: "total", label: "Total", signed: true, colored: true },
    ];

    const table = $("#attribution-table");
    table.querySelector("thead").innerHTML =
      `<tr>${columns.map((col) => `<th>${escapeHtml(col.label)}</th>`).join("")}</tr>`;
    table.querySelector("tbody").innerHTML = data.table
      .map((row) => {
        const cells = columns.map((col) => {
          if (col.text) {
            return `<td>${escapeHtml(row[col.key])}</td>`;
          }
          const value = Number(row[col.key]);
          const cls = col.colored ? (value > 0 ? "pos" : value < 0 ? "neg" : "") : "";
          const text = col.signed ? fmtPct(value, 2, true) : fmtPct(value, 2);
          return `<td class="${cls}">${text}</td>`;
        });
        return `<tr>${cells.join("")}</tr>`;
      })
      .join("");
  }

  // ------------------------------------------------------------------ performance
  async function runPerformance(event) {
    event.preventDefault();
    hideError("#performance-error");
    const button = $("#performance-form button[type=submit]");
    const badge = $("#performance-badge");
    setLoading(button, true, "Calculating…");
    try {
      const returns = parseJsonField("#perf-returns", "Portfolio returns");
      if (!Array.isArray(returns)) throw new Error("Portfolio returns must be a JSON array");
      const payload = {
        returns,
        risk_free_rate: numberField("#perf-rf", "Risk-free rate"),
        periods_per_year: numberField("#perf-ppy", "Periods per year"),
      };
      const benchmarkRaw = $("#perf-benchmark").value.trim();
      if (benchmarkRaw !== "") {
        const benchmark = parseJsonField("#perf-benchmark", "Benchmark returns");
        if (!Array.isArray(benchmark)) throw new Error("Benchmark returns must be a JSON array");
        payload.benchmark_returns = benchmark;
      }
      const data = await api("/api/v1/performance/metrics", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      renderPerformance(data);
      badge.textContent = "Complete";
    } catch (err) {
      badge.textContent = "Error";
      showError("#performance-error", err.message);
    } finally {
      setLoading(button, false, "Calculate performance");
    }
  }

  function renderPerformance(data) {
    $("#performance-subtitle").textContent =
      `${data.observations} observations · ${data.periods_per_year} periods/year · ` +
      `risk-free ${fmtPct(data.risk_free_rate, 2)}`;

    const toneOf = (v) => (v > 0 ? "up" : v < 0 ? "down" : "");
    const items = [
      {
        label: "Cumulative return",
        value: fmtPct(data.cumulative_return, 2, true),
        sub: "Compounded over the sample",
        tone: toneOf(data.cumulative_return),
      },
      {
        label: "Annualized return",
        value: fmtPct(data.annualized_return, 2, true),
        sub: "Geometric, annualized",
        tone: toneOf(data.annualized_return),
      },
      {
        label: "Annualized volatility",
        value: fmtPct(data.annualized_volatility, 2),
        sub: "Sample standard deviation × √periods",
      },
      {
        label: "Sharpe ratio",
        value: fmtNum(data.sharpe_ratio, 2),
        sub: "Excess return per unit of volatility",
      },
      {
        label: "Sortino ratio",
        value: data.sortino_ratio === null ? "—" : fmtNum(data.sortino_ratio, 2),
        sub: data.sortino_ratio === null ? "No downside observations" : "Downside-risk adjusted",
      },
      {
        label: "Max drawdown",
        value: fmtPct(data.max_drawdown, 2),
        sub: "Peak-to-trough decline",
        tone: data.max_drawdown > 0 ? "down" : "",
      },
    ];
    if (data.benchmark) {
      items.push(
        {
          label: "Tracking error",
          value: fmtPct(data.benchmark.tracking_error, 2),
          sub: "Annualized volatility of active returns",
        },
        {
          label: "Information ratio",
          value: fmtNum(data.benchmark.information_ratio, 2),
          sub: "Active return per unit of tracking error",
        },
        {
          label: "Alpha (Jensen)",
          value: fmtPct(data.benchmark.alpha, 2, true),
          sub: "Annualized CAPM alpha",
          tone: toneOf(data.benchmark.alpha),
        },
        {
          label: "Beta",
          value: fmtNum(data.benchmark.beta, 2),
          sub: "Sensitivity to benchmark excess returns",
        },
        {
          label: "R-squared",
          value: fmtPct(data.benchmark.r_squared, 1),
          sub: "Share of variance explained by benchmark",
        }
      );
    }
    renderMetrics("#performance-metrics", items);

    const table = $("#performance-benchmark-table");
    const wrap = $("#performance-benchmark-wrap");
    if (table && wrap) {
      if (data.benchmark) {
        const rows = [
          ["Tracking error", fmtPct(data.benchmark.tracking_error, 2)],
          ["Information ratio", fmtNum(data.benchmark.information_ratio, 2)],
          ["Alpha", fmtPct(data.benchmark.alpha, 2, true)],
          ["Beta", fmtNum(data.benchmark.beta, 2)],
          ["R-squared", fmtPct(data.benchmark.r_squared, 1)],
        ];
        table.querySelector("tbody").innerHTML = rows
          .map(([label, value]) => `<tr><td>${escapeHtml(label)}</td><td>${escapeHtml(value)}</td></tr>`)
          .join("");
        wrap.classList.remove("hidden");
      } else {
        wrap.classList.add("hidden");
      }
    }
  }

  // ------------------------------------------------------------------ bonds
  async function runBond(event) {
    event.preventDefault();
    hideError("#bond-error");
    const button = $("#bond-form button[type=submit]");
    setLoading(button, true, "Pricing…");
    try {
      const payload = {
        face: numberField("#bond-face", "Face value"),
        coupon_rate: numberField("#bond-coupon", "Coupon rate"),
        ytm: numberField("#bond-ytm", "Yield to maturity"),
        maturity_years: numberField("#bond-maturity", "Maturity"),
        frequency: Number($("#bond-frequency").value),
      };
      const data = await api("/api/v1/fixed-income/bond", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      renderMetrics("#bond-metrics", [
        {
          label: "Bond price",
          value: fmtMoney(data.price),
          sub: `At ${fmtPct(data.ytm, 2)} yield to maturity`,
          tone: "accent",
        },
        {
          label: "Modified duration",
          value: `${fmtNum(data.modified_duration, 2)} yrs`,
          sub: "Price sensitivity to yield changes",
        },
        {
          label: "Macaulay duration",
          value: `${fmtNum(data.macaulay_duration, 2)} yrs`,
          sub: "Present-value weighted cash-flow time",
        },
        {
          label: "Convexity",
          value: fmtNum(data.convexity, 2),
          sub: "Curvature of price–yield relationship",
        },
        {
          label: "DV01",
          value: fmtMoney(data.dv01, 4),
          sub: "Price change per 1 basis point",
        },
        {
          label: "Yield to maturity",
          value: fmtPct(data.ytm, 2),
          sub: "Annual nominal, compounded at coupon frequency",
        },
      ]);
    } catch (err) {
      showError("#bond-error", err.message);
    } finally {
      setLoading(button, false, "Price bond");
    }
  }

  // ------------------------------------------------------------------ optimizer
  async function runOptimizer(event) {
    event.preventDefault();
    hideError("#optimizer-error");
    const button = $("#optimizer-form button[type=submit]");
    setLoading(button, true, "Optimizing…");
    try {
      const mu = parseJsonField("#opt-mu", "Expected returns");
      const cov = parseJsonField("#opt-cov", "Covariance matrix");
      if (!Array.isArray(mu)) throw new Error("Expected returns must be a JSON array");
      if (!Array.isArray(cov)) throw new Error("Covariance matrix must be a JSON matrix");
      const payload = {
        mu,
        cov,
        risk_aversion: numberField("#opt-lambda", "Risk aversion"),
      };
      const targetRaw = $("#opt-target").value.trim();
      if (targetRaw !== "") payload.target_return = numberField("#opt-target", "Target return");
      const data = await api("/api/v1/optimization/mean-variance", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      renderMetrics("#optimizer-metrics", [
        {
          label: "Expected return",
          value: fmtPct(data.expected_return, 2),
          sub: "Weighted expected return",
          tone: "up",
        },
        {
          label: "Volatility",
          value: fmtPct(data.volatility, 2),
          sub: "Weighted portfolio risk",
        },
        {
          label: "Risk aversion",
          value: fmtNum(data.risk_aversion, 2),
          sub: "Penalty on variance",
        },
        {
          label: "Solver status",
          value: data.success ? "Optimal" : "Check inputs",
          sub: data.message || "",
          tone: data.success ? "up" : "down",
        },
      ]);

      const list = $("#optimizer-weights");
      const maxAbs = Math.max(...data.weights.map((w) => Math.abs(Number(w))), 0.0001);
      list.innerHTML = data.weights
        .map((weight, index) => {
          const w = Number(weight);
          const width = Math.max(0, Math.min(100, (Math.abs(w) / maxAbs) * 100));
          return `<div class="weight-row">
            <span class="weight-name">Asset ${index + 1}</span>
            <div class="weight-track"><div class="weight-fill" style="width:${width.toFixed(1)}%"></div></div>
            <span class="weight-value">${fmtPct(w, 1)}</span>
          </div>`;
        })
        .join("");

      try {
        const frontier = await api("/api/v1/optimization/efficient-frontier", {
          method: "POST",
          body: JSON.stringify({ mu, cov, n_points: 25 }),
        });
        renderFrontier(frontier, data);
      } catch (frontierErr) {
        state.frontier = null;
        $("#frontier-badge").textContent = "Unavailable";
        $("#frontier-subtitle").textContent = frontierErr.message;
        $("#frontier-empty").classList.remove("hidden");
      }
    } catch (err) {
      showError("#optimizer-error", err.message);
    } finally {
      setLoading(button, false, "Optimize portfolio");
    }
  }

  function renderFrontier(frontier, optimal) {
    const points = frontier.points || [];
    state.frontier = { frontier, optimal };
    const empty = $("#frontier-empty");
    if (empty) empty.classList.add("hidden");
    $("#frontier-badge").textContent = "Plotted";
    $("#frontier-subtitle").textContent =
      `${points.length} frontier points · optimal volatility ${fmtPct(optimal.volatility, 2)}, ` +
      `expected return ${fmtPct(optimal.expected_return, 2)}`;
    window.requestAnimationFrame(() => drawFrontier());
  }

  function drawFrontier() {
    const canvas = $("#frontier-chart");
    const data = state.frontier;
    if (!canvas || !data) return;
    const wrap = canvas.parentElement;
    const cssW = wrap.clientWidth;
    const cssH = wrap.clientHeight;
    if (cssW < 40 || cssH < 40) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const points = data.frontier.points || [];
    const optimal = data.optimal;
    if (!points.length || !optimal) return;

    const xs = [...points.map((p) => Number(p.volatility)), Number(optimal.volatility)];
    const ys = [...points.map((p) => Number(p.expected_return)), Number(optimal.expected_return)];
    if (![...xs, ...ys].every((value) => Number.isFinite(value))) return;

    let minX = Math.min(...xs);
    let maxX = Math.max(...xs);
    let minY = Math.min(...ys);
    let maxY = Math.max(...ys);
    if (minX === maxX) {
      minX -= 0.01;
      maxX += 0.01;
    }
    if (minY === maxY) {
      minY -= 0.01;
      maxY += 0.01;
    }
    const padX = (maxX - minX) * 0.08;
    const padY = (maxY - minY) * 0.12;
    minX -= padX;
    maxX += padX;
    minY -= padY;
    maxY += padY;

    const padL = cssW < 520 ? 54 : 66;
    const padR = 22;
    const padT = 24;
    const padB = 40;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;
    if (plotW <= 20 || plotH <= 20) return;

    const xOf = (v) => padL + ((v - minX) / (maxX - minX)) * plotW;
    const yOf = (v) => padT + (1 - (v - minY) / (maxY - minY)) * plotH;

    ctx.font = "11px Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";

    // Horizontal grid + y labels
    ctx.textBaseline = "middle";
    const yTicks = 4;
    for (let i = 0; i <= yTicks; i++) {
      const value = minY + ((maxY - minY) * i) / yTicks;
      const y = yOf(value);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.11)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      ctx.fillStyle = "#7f90b3";
      ctx.textAlign = "right";
      ctx.fillText(fmtPct(value, 1), padL - 10, y);
    }

    // Vertical grid + x labels
    const xTicks = 4;
    ctx.textBaseline = "alphabetic";
    for (let i = 0; i <= xTicks; i++) {
      const value = minX + ((maxX - minX) * i) / xTicks;
      const x = xOf(value);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();
      ctx.fillStyle = "#7f90b3";
      ctx.textAlign = i === 0 ? "left" : i === xTicks ? "right" : "center";
      ctx.fillText(fmtPct(value, 1), x, cssH - 20);
    }

    // Axis captions
    ctx.fillStyle = "#7f90b3";
    ctx.font = "10.5px Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("Expected return", padL, 12);
    ctx.textAlign = "right";
    ctx.fillText("Volatility", padL + plotW, cssH - 4);

    // Frontier curve
    ctx.beginPath();
    points.forEach((point, index) => {
      const x = xOf(Number(point.volatility));
      const y = yOf(Number(point.expected_return));
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.stroke();

    // Frontier points
    points.forEach((point) => {
      ctx.beginPath();
      ctx.arc(xOf(Number(point.volatility)), yOf(Number(point.expected_return)), 3, 0, Math.PI * 2);
      ctx.fillStyle = "#38bdf8";
      ctx.fill();
      ctx.strokeStyle = "#0b1223";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    });

    // Current optimal portfolio
    const ox = xOf(Number(optimal.volatility));
    const oy = yOf(Number(optimal.expected_return));
    ctx.beginPath();
    ctx.arc(ox, oy, 6, 0, Math.PI * 2);
    ctx.fillStyle = "#fbbf24";
    ctx.fill();
    ctx.strokeStyle = "#0b1223";
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  // ------------------------------------------------------------------ portfolio
  async function runPortfolio(event) {
    event.preventDefault();
    hideError("#portfolio-error");
    const button = $("#portfolio-form button[type=submit]");
    const badge = $("#portfolio-badge");
    setLoading(button, true, "Valuing…");
    badge.textContent = "Running";
    try {
      const positions = parseJsonField("#portfolio-positions", "Positions");
      if (!Array.isArray(positions) || !positions.length) {
        throw new Error("Positions must be a non-empty JSON array");
      }
      const payload = {
        name: $("#portfolio-name").value.trim() || "Portfolio",
        cash: numberField("#portfolio-cash", "Cash"),
        positions,
      };
      const data = await api("/api/v1/portfolio/value", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      renderPortfolio(data);
      badge.textContent = "Complete";
    } catch (err) {
      badge.textContent = "Error";
      showError("#portfolio-error", err.message);
    } finally {
      setLoading(button, false, "Value portfolio");
    }
  }

  function renderPortfolio(data) {
    const positions = data.positions || [];
    const nav = Number(data.nav);
    const cashWeight = nav !== 0 ? Number(data.cash) / nav : 0;
    const largest = positions.reduce(
      (best, p) => (Math.abs(Number(p.weight)) > Math.abs(best.weight) ? p : best),
      { symbol: "—", weight: 0 }
    );
    const assetClasses = (data.exposures || []).find((group) => group.dimension === "asset_class");
    const grossExposure = positions.reduce((sum, p) => sum + Math.abs(Number(p.market_value)), 0);

    $("#portfolio-subtitle").textContent =
      `${data.name} · ${positions.length} positions · cash ${fmtPct(cashWeight, 1)} of NAV`;

    renderMetrics("#portfolio-metrics", [
      {
        label: "Net asset value",
        value: fmtMoney(data.nav, 2),
        sub: "Positions market value + cash",
        tone: "accent",
      },
      {
        label: "Positions value",
        value: fmtMoney(data.positions_value, 0),
        sub: `${positions.length} holdings · gross ${fmtMoney(grossExposure, 0)}`,
      },
      {
        label: "Cash",
        value: fmtMoney(data.cash, 0),
        sub: `${fmtPct(cashWeight, 1)} of NAV`,
      },
      {
        label: "Largest position",
        value: `${largest.symbol}`,
        sub: `${fmtPct(largest.weight, 1)} of NAV`,
      },
      {
        label: "Asset classes",
        value: assetClasses ? String(Object.keys(assetClasses.values).length) : "—",
        sub: assetClasses
          ? Object.keys(assetClasses.values)
              .map((name) => `${name} ${fmtPct(assetClasses.weights[name], 1)}`)
              .join(" · ")
          : "",
      },
      {
        label: "Portfolio name",
        value: data.name,
        sub: "Signed weights sum to 100% of NAV",
      },
    ]);

    const table = $("#portfolio-table");
    if (table) {
      renderTableHead(table, [
        "Symbol",
        "Quantity",
        "Price",
        "Market value",
        "Weight",
        "Asset class",
        "Sector",
        "Currency",
      ]);
      table.querySelector("tbody").innerHTML = positions
        .map((p) => {
          const weight = Number(p.weight);
          const mv = Number(p.market_value);
          const weightClass = weight >= 0 ? "pos" : "neg";
          const mvClass = mv >= 0 ? "pos" : "neg";
          return `<tr>
            <td><strong>${escapeHtml(p.symbol)}</strong></td>
            <td>${escapeHtml(fmtNum(p.quantity, Number.isInteger(Number(p.quantity)) ? 0 : 2))}</td>
            <td>${escapeHtml(fmtMoney(p.price))}</td>
            <td class="${mvClass}">${escapeHtml(fmtMoney(mv))}</td>
            <td class="${weightClass}">${escapeHtml(fmtPct(weight, 1))}</td>
            <td>${escapeHtml(p.asset_class)}</td>
            <td>${escapeHtml(p.sector)}</td>
            <td>${escapeHtml(p.currency)}</td>
          </tr>`;
        })
        .join("");
    }

    const list = $("#portfolio-exposures");
    if (list) {
      list.innerHTML = (data.exposures || [])
        .map((group) => {
          const rows = Object.entries(group.values || {})
            .map(([name, value]) => {
              const weight = Number((group.weights || {})[name]) || 0;
              const width = Math.max(0, Math.min(100, Math.abs(weight) * 100));
              return `<div class="weight-row exposure-row">
                <span class="weight-name">${escapeHtml(name)}</span>
                <div class="weight-track"><div class="weight-fill${weight < 0 ? " neg" : ""}" style="width:${width.toFixed(1)}%"></div></div>
                <span class="weight-value">${escapeHtml(fmtPct(weight, 1))} · ${escapeHtml(fmtMoney(value, 0))}</span>
              </div>`;
            })
            .join("");
          return `<div class="exposure-group">
            <div class="exposure-title">By ${escapeHtml(String(group.dimension).replace(/_/g, " "))}</div>
            ${rows}
          </div>`;
        })
        .join("");
    }
  }

  // ------------------------------------------------------------------ init
  function init() {
    $$(".tab").forEach((btn) => {
      btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    });

    const forecastForm = $("#forecast-form");
    const riskForm = $("#risk-form");
    const stressForm = $("#stress-form");
    const attributionForm = $("#attribution-form");
    const performanceForm = $("#performance-form");
    const bondForm = $("#bond-form");
    const optimizerForm = $("#optimizer-form");
    const portfolioForm = $("#portfolio-form");
    if (forecastForm) forecastForm.addEventListener("submit", runForecast);
    if (riskForm) riskForm.addEventListener("submit", runRisk);
    if (stressForm) stressForm.addEventListener("submit", runStress);
    if (attributionForm) attributionForm.addEventListener("submit", runAttribution);
    if (performanceForm) performanceForm.addEventListener("submit", runPerformance);
    if (bondForm) bondForm.addEventListener("submit", runBond);
    if (optimizerForm) optimizerForm.addEventListener("submit", runOptimizer);
    if (portfolioForm) portfolioForm.addEventListener("submit", runPortfolio);

    const demoButton = $("#forecast-demo");
    if (demoButton) {
      demoButton.addEventListener("click", () => {
        state.autoDemoDone = true;
        runDemo();
      });
    }
    const sourceSelect = $("#forecast-source");
    if (sourceSelect) sourceSelect.addEventListener("change", updateSourceNote);

    const csvButton = $("#forecast-download-csv");
    const pngButton = $("#forecast-download-png");
    if (csvButton) csvButton.addEventListener("click", downloadForecastCsv);
    if (pngButton) pngButton.addEventListener("click", downloadForecastPng);

    const backtestButton = $("#backtest-submit");
    if (backtestButton) backtestButton.addEventListener("click", runBacktest);

    const stressCovMethod = $("#stress-cov-method");
    if (stressCovMethod) stressCovMethod.addEventListener("change", updateStressCovParam);

    bindForecastChart();

    let resizeTimer = null;
    window.addEventListener("resize", () => {
      window.clearTimeout(resizeTimer);
      resizeTimer = window.setTimeout(() => {
        const forecastPanel = $("#tab-forecast");
        if (state.forecast && forecastPanel && forecastPanel.classList.contains("active")) {
          drawForecast(state.forecast, state.hoverIndex);
        }
        const optimizerPanel = $("#tab-optimizer");
        if (state.frontier && optimizerPanel && optimizerPanel.classList.contains("active")) {
          drawFrontier();
        }
      }, 140);
    });

    checkHealth();
    loadSources();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
