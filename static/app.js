(function() {
  const $ = id => document.getElementById(id);

  // State
  let ws = null;
  let wsPingTimer = null;
  let wsReconnectTimer = null;
  let isPipelineRunning = false;
  let autoScroll = true;
  let ssimHistory = [];
  let audioHistory = [];
  let filmstripHistory = [];
  let burnHistory = [];
  let healthHistory = [];
  let pricingConfig = { input_per_million: 0.10, output_per_million: 0.40, usd_to_inr: 86.0 };
  const MAX_SSIM_POINTS = 60;
  let dynamicTau = null;
  let baselineTau = 0.92;
  let errTimer = null;
  let streamStartMs = null;
  let elapsedTimerHandle = null;
  let activeProvider = 'gemini';

  // Feed state
  let countFree = 0;
  let countBilled = 0;
  let currentFilter = 'all';
  let feedRecords = [];
  const categoryCounts = { all: 0, llm: 0, gate: 0, audio: 0, system: 0, billed: 0 };

  // Scene history
  let descHistory = [];
  let descIndex = -1;
  let captionsEnabled = false;

  const DEFAULT_MODELS = {
    gemini: 'gemini-4-hydrogen',
    ollama: 'qwen2.5vl:7b',
    vllm: 'qwen2.5-vl-7b-instruct',
  };

  function safeGetStore(store, key, fallback = '') {
    try { return store.getItem(key) || fallback; } catch (_) { return fallback; }
  }

  function safeSetStore(store, key, val) {
    try { store.setItem(key, val); } catch (_) {}
  }

  function safeRemoveStore(store, key) {
    try { store.removeItem(key); } catch (_) {}
  }

  function themeColor(name, fallback) {
    const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return val || fallback;
  }

  function applyTheme(theme) {
    const next = theme === 'light' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    if (document.body) document.body.setAttribute('data-theme', next);
    safeSetStore(localStorage, 'vigil_theme', next);
    if ($('btnThemeToggle')) {
      $('btnThemeToggle').textContent = next === 'dark' ? 'Light' : 'Dark';
      $('btnThemeToggle').setAttribute('aria-pressed', String(next === 'light'));
    }
    try {
      renderChart();
      renderAudioChart();
      renderBurnChart();
      renderHealthChart();
    } catch (_) {}
  }

  if ($('btnThemeToggle')) {
    $('btnThemeToggle').addEventListener('click', () => {
      const current = document.documentElement.getAttribute('data-theme') || 'dark';
      applyTheme(current === 'dark' ? 'light' : 'dark');
    });
  }

  function escapeHtml(str) {
    return String(str).replace(/[&<>'"]/g, tag => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;'
    }[tag] || tag));
  }

  function formatDuration(totalSecs) {
    const s = Math.max(0, Math.floor(totalSecs));
    const hh = String(Math.floor(s / 3600)).padStart(2, '0');
    const mm = String(Math.floor((s % 3600) / 60)).padStart(2, '0');
    const ss = String(s % 60).padStart(2, '0');
    return `${hh}:${mm}:${ss}`;
  }

  function formatShortTime(rawT) {
    const secs = Math.max(0, Math.floor(rawT || 0));
    const mm = String(Math.floor(secs / 60)).padStart(2, '0');
    const ss = String(secs % 60).padStart(2, '0');
    return `${mm}:${ss}`;
  }

  function formatSourceLabel(url) {
    if (!url) return 'IDLE';
    if (/^\d+$/.test(url.trim())) return `Cam ${url.trim()}`;
    const ytMatch = url.match(/(?:v=|\/live\/|youtu\.be\/)([A-Za-z0-9_-]{6,})/);
    if (ytMatch) return `YT (${ytMatch[1].slice(0, 8)})`;
    const parts = url.split(/[\\/]/).filter(Boolean);
    const tail = parts[parts.length - 1] || url;
    return tail.length > 18 ? tail.slice(0, 15) + '...' : tail;
  }

  function getBackendUrl() {
    return safeGetStore(localStorage, 'vigil_backend_url', '').trim().replace(/\/$/, '');
  }

  function getApiToken() {
    return safeGetStore(sessionStorage, 'vigil_api_token', '').trim();
  }

  function authHeaders(extra) {
    const headers = Object.assign({}, extra || {});
    const tok = getApiToken();
    if (tok) headers.Authorization = `Bearer ${tok}`;
    return headers;
  }

  function apiUrl(path) {
    const base = getBackendUrl();
    return base ? `${base}${path}` : path;
  }

  function feedUrlWithToken() {
    const tok = getApiToken();
    const q = tok ? `?t=${Date.now()}&token=${encodeURIComponent(tok)}` : `?t=${Date.now()}`;
    return apiUrl(`/api/feed${q}`);
  }

  function wsUrl() {
    const base = getBackendUrl();
    let url;
    if (base) {
      const wsProto = base.startsWith('https') ? 'wss:' : 'ws:';
      const host = base.replace(/^https?:\/\//, '');
      url = `${wsProto}//${host}/ws`;
    } else {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws';
      url = `${proto}://${location.host}/ws`;
    }
    const tok = getApiToken();
    return tok ? `${url}?token=${encodeURIComponent(tok)}` : url;
  }

  function startElapsedTimer() {
    if (streamStartMs === null) streamStartMs = Date.now();
    if (elapsedTimerHandle) return;
    elapsedTimerHandle = setInterval(() => {
      if (streamStartMs !== null) {
        $('elapsedTimer').textContent = formatDuration((Date.now() - streamStartMs) / 1000);
      }
    }, 1000);
  }

  function stopElapsedTimer(reset) {
    if (elapsedTimerHandle) {
      clearInterval(elapsedTimerHandle);
      elapsedTimerHandle = null;
    }
    if (reset) {
      streamStartMs = null;
      $('elapsedTimer').textContent = '00:00:00';
    }
  }

  function showError(msg) {
    if (errTimer) clearTimeout(errTimer);
    $('errText').textContent = msg;
    $('errBanner').classList.add('visible');
    errTimer = setTimeout(() => {
      $('errBanner').classList.remove('visible');
      errTimer = null;
    }, 7000);
  }

  $('btnCloseErr').onclick = () => {
    if (errTimer) {
      clearTimeout(errTimer);
      errTimer = null;
    }
    $('errBanner').classList.remove('visible');
  };

  function setWsState(state, label) {
    const pill = $('wsPill');
    pill.className = `ws-pill ${state}`;
    $('wsText').textContent = label;
  }

  const liveFeedImg = $('liveFeedImg');
  liveFeedImg.addEventListener('load', () => {
    liveFeedImg.style.display = 'block';
    $('placeholder').style.display = 'none';
  });
  liveFeedImg.addEventListener('error', () => {
    liveFeedImg.style.display = 'none';
    $('placeholder').style.display = 'flex';
    $('placeholderText').textContent = isPipelineRunning
      ? 'Waiting for frames...'
      : 'Select a source to begin';
  });

  function startFeed() {
    $('placeholderText').textContent = 'Connecting...';
    liveFeedImg.src = feedUrlWithToken();
  }

  function stopFeed() {
    liveFeedImg.removeAttribute('src');
    liveFeedImg.style.display = 'none';
    $('placeholder').style.display = 'flex';
    $('placeholderText').textContent = 'Select a source to begin';
  }

  $('btnRefreshFeed').onclick = () => {
    if (isPipelineRunning) startFeed();
  };

  $('btnAspectFit').onclick = () => {
    const isCover = liveFeedImg.classList.toggle('cover');
    $('btnAspectFit').classList.toggle('active', isCover);
    $('btnAspectFit').setAttribute('aria-pressed', String(isCover));
    $('btnAspectFit').textContent = isCover ? 'Fill' : 'Fit';
  };

  $('btnSnapshot').onclick = () => {
    if (!isPipelineRunning || !liveFeedImg.naturalWidth) {
      showError('No live frame available.');
      return;
    }
    const c = document.createElement('canvas');
    c.width = liveFeedImg.naturalWidth;
    c.height = liveFeedImg.naturalHeight;
    c.getContext('2d').drawImage(liveFeedImg, 0, 0);
    const link = document.createElement('a');
    link.download = `vigil-snapshot-${Date.now()}.png`;
    link.href = c.toDataURL('image/png');
    link.click();
  };

  $('btnToggleCaptions').onclick = () => {
    captionsEnabled = !captionsEnabled;
    $('btnToggleCaptions').classList.toggle('active', captionsEnabled);
    $('btnToggleCaptions').setAttribute('aria-pressed', String(captionsEnabled));
    $('viewportCaption').classList.toggle('visible', captionsEnabled && Boolean($('viewportCaption').textContent));
  };

  $('btnFullscreen').onclick = () => {
    const vp = $('viewport');
    if (!document.fullscreenElement) {
      vp.requestFullscreen().catch(() => {});
    } else {
      document.exitFullscreen().catch(() => {});
    }
  };

  // Canvases
  const canvas = $('ssimChart');
  const ctx = canvas.getContext('2d');
  const PAD_LEFT = 30;
  const PAD_RIGHT = 8;
  const PAD_Y = 8;

  function sizeCanvasToParent(el, fallbackH) {
    if (!el || !el.parentElement) return null;
    const dpr = window.devicePixelRatio || 1;
    const cssW = Math.max(160, el.parentElement.clientWidth);
    const cssH = Math.max(fallbackH, el.parentElement.clientHeight || fallbackH);
    el.width = Math.floor(cssW * dpr);
    el.height = Math.floor(cssH * dpr);
    el.style.width = `${cssW}px`;
    el.style.height = `${cssH}px`;
    const c = el.getContext('2d');
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: c, w: cssW, h: cssH };
  }

  function resizeCanvas() {
    sizeCanvasToParent(canvas, 76);
    renderChart();
    renderAudioChart();
    renderBurnChart();
    renderHealthChart();
  }

  if (typeof ResizeObserver !== 'undefined') {
    new ResizeObserver(resizeCanvas).observe(document.body);
  } else {
    window.addEventListener('resize', resizeCanvas);
  }

  function getPlotPoints() {
    const w = canvas.clientWidth || 300;
    const h = canvas.clientHeight || 76;
    const plotW = Math.max(10, w - PAD_LEFT - PAD_RIGHT);
    const plotH = Math.max(10, h - PAD_Y * 2);
    return ssimHistory.map((pt, i) => {
      const x = ssimHistory.length === 1
        ? PAD_LEFT + plotW / 2
        : PAD_LEFT + (i / (MAX_SSIM_POINTS - 1)) * plotW;
      const clamped = Math.max(0.5, Math.min(1.0, pt.ssim));
      const y = PAD_Y + (1.0 - (clamped - 0.5) / 0.5) * plotH;
      return { x, y, pt };
    });
  }

  function renderChart() {
    const w = canvas.clientWidth || 300;
    const h = canvas.clientHeight || 76;
    ctx.clearRect(0, 0, w, h);

    const gridColor = themeColor('--chart-grid', 'rgba(216, 207, 198, 0.08)');
    const axisColor = themeColor('--chart-axis', '#8d8074');
    const tauColor = themeColor('--chart-tau', '#7d9eb2');
    const keptColor = themeColor('--chart-kept', '#84a97f');
    const dropColor = themeColor('--chart-drop', '#c26d65');

    const plotW = Math.max(10, w - PAD_LEFT - PAD_RIGHT);
    const plotH = Math.max(10, h - PAD_Y * 2);

    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;
    ctx.fillStyle = axisColor;
    ctx.font = '9px JetBrains Mono, monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';

    [1.0, 0.85, 0.7, 0.5].forEach(val => {
      const y = PAD_Y + (1.0 - (val - 0.5) / 0.5) * plotH;
      ctx.beginPath();
      ctx.moveTo(PAD_LEFT, y);
      ctx.lineTo(w - PAD_RIGHT, y);
      ctx.stroke();
      ctx.fillText(val.toFixed(2), PAD_LEFT - 4, y);
    });

    const activeTau = dynamicTau !== null ? dynamicTau : baselineTau;
    const tauY = PAD_Y + (1.0 - (Math.max(0.5, Math.min(1.0, activeTau)) - 0.5) / 0.5) * plotH;
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = tauColor;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(PAD_LEFT, tauY);
    ctx.lineTo(w - PAD_RIGHT, tauY);
    ctx.stroke();
    ctx.restore();

    if (ssimHistory.length === 0) return;

    const points = getPlotPoints();
    ctx.strokeStyle = axisColor;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    points.forEach((p, idx) => {
      if (idx === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });
    ctx.stroke();

    points.forEach(({ x, y, pt }) => {
      ctx.beginPath();
      ctx.arc(x, y, pt.kept ? 3.2 : 2.3, 0, Math.PI * 2);
      if (pt.kept) {
        ctx.fillStyle = keptColor;
        ctx.fill();
      } else {
        ctx.strokeStyle = dropColor;
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    });
  }

  canvas.addEventListener('mousemove', e => {
    if (ssimHistory.length === 0) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const pts = getPlotPoints();
    let best = null;
    let bestDist = Infinity;
    for (const p of pts) {
      const d = Math.abs(p.x - mx);
      if (d < bestDist) {
        bestDist = d;
        best = p;
      }
    }
    const tip = $('chartTooltip');
    if (best && bestDist < 18) {
      tip.textContent = `t=${best.pt.t}s | ssim=${best.pt.ssim.toFixed(3)} | ${best.pt.kept ? 'KEPT' : 'DROP'}`;
      tip.style.display = 'block';
      tip.style.left = `${Math.min(Math.max(best.x - 45, 4), rect.width - 170)}px`;
      tip.style.top = `${Math.max(best.y - 24, 2)}px`;
    } else {
      tip.style.display = 'none';
    }
  });

  canvas.addEventListener('mouseleave', () => {
    $('chartTooltip').style.display = 'none';
  });

  function setSettingsLocked(locked) {
    ['tau', 'provider', 'modelName', 'temperature', 'maxOutputTokens', 'thinkingLevel',
     'mediaResolution', 'rateLimitCalls', 'rateLimitWindow', 'maxConcurrency',
     'audioCapture', 'adaptive', 'esc', 'gate', 'bounded', 'emitThumbnails',
     'geminiKey', 'runIdInput'].forEach(id => {
      if ($(id)) $(id).disabled = locked;
    });
    if (!locked) syncProviderFields();
    $('settingsLockNote').classList.toggle('visible', locked);
  }

  function syncAudioDependency() {
    const audioOn = $('audioCapture').checked;
    $('esc').disabled = !audioOn || isPipelineRunning;
    $('escLabel').classList.toggle('disabled', !audioOn);
  }

  $('audioCapture').onchange = syncAudioDependency;

  function applyGateFrame(ev) {
    if (typeof ev.tau === 'number') dynamicTau = ev.tau;
    if (typeof ev.ssim === 'number') {
      ssimHistory.push({ ssim: ev.ssim, kept: Boolean(ev.kept), t: ev.t });
      if (ssimHistory.length > MAX_SSIM_POINTS) ssimHistory.shift();
      renderChart();
    }
    if (typeof ev.rms === 'number') {
      audioHistory.push({ rms: ev.rms, speech: Boolean(ev.speech), t: ev.t });
      if (audioHistory.length > MAX_SSIM_POINTS) audioHistory.shift();
      renderAudioChart();
    }
    if (ev.gate) {
      applyStatus({ gate: ev.gate, tau: ev.tau, running: true });
    }
  }

  function applyStatus(s, runId) {
    if (!s) return;
    if (typeof s.running === 'boolean') {
      isPipelineRunning = s.running;
      $('btnStart').disabled = s.running;
      $('btnStop').disabled = !s.running;
      setSettingsLocked(s.running);
      syncAudioDependency();

      const pill = $('statusPill');
      const badge = $('streamBadgeOverlay');
      if (s.running) {
        pill.className = s.circuit_open ? 'status-pill degraded' : 'status-pill live';
        $('statusText').textContent = s.circuit_open ? 'DEGRADED' : 'LIVE';
        badge.classList.add('live');
        $('streamTypeTag').textContent = formatSourceLabel(s.url);
        startElapsedTimer();
      } else {
        pill.className = 'status-pill';
        $('statusText').textContent = 'IDLE';
        badge.classList.remove('live');
        $('streamTypeTag').textContent = 'IDLE';
        stopElapsedTimer(false);
      }
    }

    if (s.provider) {
      activeProvider = s.provider;
    }

    if (s.provider || s.model) {
      const mLabel = s.model ? `${s.provider || activeProvider}/${s.model}` : (s.provider || activeProvider);
      $('modelBadge').textContent = mLabel;
      if ($('statModel')) $('statModel').textContent = mLabel;
    }

    if ($('statModelParams') && (typeof s.temperature === 'number' || typeof s.max_output_tokens === 'number')) {
      const temp = typeof s.temperature === 'number' ? s.temperature.toFixed(1) : '0.2';
      const maxTok = typeof s.max_output_tokens === 'number' ? s.max_output_tokens : 256;
      $('statModelParams').textContent = `temp ${temp} | max ${maxTok}`;
    }

    if ($('circuitBadge')) {
      const cbOpen = Boolean(s.circuit_open);
      $('circuitBadge').textContent = cbOpen ? 'CB: OPEN' : 'CB: OK';
      $('circuitBadge').classList.toggle('open', cbOpen);
    }

    if (typeof s.escalated === 'boolean') {
      $('escalationBadge').classList.toggle('active', s.escalated);
    }

    const activeRunId = runId || (s.metrics && s.metrics.run_id);
    if (activeRunId && isPipelineRunning) {
      $('runIdBadge').textContent = activeRunId;
      $('runIdBadge').classList.add('visible');
    } else if (!isPipelineRunning) {
      $('runIdBadge').classList.remove('visible');
    }

    if (typeof s.tau === 'number') {
      dynamicTau = s.tau;
      renderChart();
    }

    if (s.url) {
      $('statSource').textContent = formatSourceLabel(s.url);
    } else if (s.running === false) {
      $('statSource').textContent = 'IDLE';
    }
    if (typeof s.reconnects === 'number') {
      $('statReconnects').textContent = `${s.reconnects} reconnects`;
    }
    if (typeof s.frames_captured === 'number') {
      $('statFramesCaptured').textContent = `${s.frames_captured} captured`;
    }
    if ($('statRateQuota') && typeof s.rate_limit_calls === 'number') {
      $('statRateQuota').textContent = `${s.rate_limit_calls} / ${s.rate_limit_window_s || 60}s`;
    }
    if ($('statConcurrency') && typeof s.max_concurrency === 'number') {
      $('statConcurrency').textContent = `${s.max_concurrency} workers`;
    }

    if ($('gridPrimaryState')) {
      $('gridPrimaryState').textContent = isPipelineRunning ? 'LIVE' : 'IDLE';
      $('gridPrimaryUrl').textContent = s.url || 'None';
    }

    const g = s.gate || {};
    const m = s.metrics || {};
    const mem = s.memory || {};

    if (g.frames_seen !== undefined) {
      const pct = (g.frame_retention * 100).toFixed(1);
      const saved = (100 - parseFloat(pct)).toFixed(1);
      $('statKept').textContent = g.frames_kept;
      $('statKeptSub').textContent = `${g.frames_seen} seen`;
      $('statDropped').textContent = g.frames_dropped;
      $('statRetention').textContent = `${pct}% kept | ${saved}% saved`;
      $('retentionBar').style.width = `${Math.min(100, parseFloat(pct))}%`;

      const audioPct = ((g.audio_retention || 0) * 100).toFixed(1);
      $('statAudioRetention').textContent = `${audioPct}%`;
      $('statAudioSub').textContent = `${g.escalations || 0} escalations`;
    }

    if (m.tokens_total !== undefined) {
      $('statTokens').textContent = m.tokens_total.toLocaleString();
      $('statTokensRate').textContent = `${Math.round(m.tokens_per_hour || 0).toLocaleString()} tok/hr | in ${(m.tokens_in || 0).toLocaleString()} / out ${(m.tokens_out || 0).toLocaleString()}`;
      $('statLatency').textContent = m.p95_latency_s ? `${m.p95_latency_s}s` : '-';
      $('statLatencySub').textContent = `p50: ${m.p50_latency_s || '-'}s | p95: ${m.p95_latency_s || '-'}s`;

      const errCount = m.errors || 0;
      $('statErrors').textContent = `${errCount} err`;
      const cbText = s.circuit_open ? 'CB OPEN' : 'CB OK';
      $('statHealthSub').textContent = `${m.rate_limit_faults || 0} 429s | ${m.retries || 0} retries | ${cbText}`;

      const usd = ((m.tokens_in || 0) * pricingConfig.input_per_million + (m.tokens_out || 0) * pricingConfig.output_per_million) / 1e6;
      const inr = usd * (pricingConfig.usd_to_inr || 86.0);
      $('statCostUsd').textContent = `$${usd.toFixed(4)}`;
      $('statCostInr').textContent = `Rs ${inr.toFixed(2)}`;
    }

    if (s.queue_depth !== undefined) {
      $('statQueue').textContent = `${s.queue_depth}/${s.queue_maxsize || 10}`;
    }

    if (mem.mode) {
      $('statMemory').textContent = mem.mode === 'bounded' ? 'BOUNDED' : 'UNBOUNDED';
      $('statCompaction').textContent = `${mem.compactions || 0} compactions`;
    }
  }

  function renderCurrentDescription() {
    if (descIndex < 0 || descIndex >= descHistory.length) {
      $('btnPrevDesc').disabled = true;
      $('btnNextDesc').disabled = true;
      $('ciMeta').textContent = '';
      return;
    }
    const item = descHistory[descIndex];
    $('ciBody').textContent = item.text;
    $('ciTimestamp').textContent = formatShortTime(item.t);
    $('ciMeta').textContent = `${descIndex + 1}/${descHistory.length}`;
    $('btnPrevDesc').disabled = descIndex <= 0;
    $('btnNextDesc').disabled = descIndex >= descHistory.length - 1;
    if (captionsEnabled) {
      $('viewportCaption').textContent = item.text;
      $('viewportCaption').classList.add('visible');
    }
  }

  $('btnPrevDesc').onclick = () => {
    if (descIndex > 0) {
      descIndex -= 1;
      renderCurrentDescription();
    }
  };

  $('btnNextDesc').onclick = () => {
    if (descIndex < descHistory.length - 1) {
      descIndex += 1;
      renderCurrentDescription();
    }
  };

  $('btnCopyDesc').onclick = () => {
    const txt = $('ciBody').textContent.trim();
    if (!txt) return;
    navigator.clipboard.writeText(txt).then(() => {
      $('btnCopyDesc').textContent = 'Copied';
      setTimeout(() => { $('btnCopyDesc').textContent = 'Copy'; }, 1200);
    }).catch(() => {});
  };

  function resetRunVisuals() {
    ssimHistory = [];
    audioHistory = [];
    filmstripHistory = [];
    burnHistory = [];
    healthHistory = [];
    descHistory = [];
    descIndex = -1;
    renderCurrentDescription();
    renderFilmstrip();
    renderChart();
    renderAudioChart();
    renderBurnChart();
    renderHealthChart();
    $('ciBody').textContent = 'Waiting for stream.';
    $('ciTimestamp').textContent = '00:00';
    $('viewportCaption').textContent = '';
    $('viewportCaption').classList.remove('visible');
    $('retentionBar').style.width = '0%';
    streamStartMs = Date.now();
    startElapsedTimer();
  }

  function updateCounterDisplay() {
    $('cntFree').textContent = countFree;
    $('cntBilled').textContent = countBilled;
    const total = countFree + countBilled;
    const pct = total > 0 ? Math.round((countFree / total) * 100) : 100;
    $('cntRatio').textContent = `${pct}%`;
  }

  function updateChipLabels() {
    document.querySelectorAll('#filterChips .chip').forEach(btn => {
      const f = btn.dataset.filter;
      const base = f.charAt(0).toUpperCase() + f.slice(1);
      btn.textContent = `${base} (${categoryCounts[f] || 0})`;
    });
  }

  function formatEventRow(ev) {
    const t = ev.t !== undefined ? `${Number(ev.t).toFixed(1)}s` : (ev.t_start !== undefined ? `${Number(ev.t_start).toFixed(1)}s` : '-');
    const isBilled = ev.cost === 'billed';
    let category = 'system';
    let tagClass = 'tag';
    let tagText = ev.type;
    let msg = '';
    let badges = '';

    switch (ev.type) {
      case 'description':
        category = 'llm';
        tagClass = 'tag tag-llm';
        tagText = ev.escalated ? 'LLM (ESC)' : 'LLM';
        msg = escapeHtml(ev.text);
        badges = `<span class="badge-tokens">${ev.tokens} tok</span><span class="badge-latency">${ev.latency_s}s</span>`;
        break;
      case 'frame_kept':
        category = 'gate';
        tagClass = 'tag tag-gate';
        tagText = 'KEPT';
        msg = `SSIM ${ev.ssim} < tau ${ev.tau} (${escapeHtml(ev.reason || 'change')})`;
        break;
      case 'gate_drop_run':
        category = 'gate';
        tagClass = 'tag tag-gate';
        tagText = 'DROPPED';
        msg = `${ev.count} frames dropped (${ev.t_start}s-${ev.t_end}s)`;
        break;
      case 'audio_speech':
        category = 'audio';
        tagClass = 'tag tag-audio';
        tagText = 'SPEECH';
        msg = `${ev.duration_ms} ms speech (rms ${ev.peak_rms})`;
        break;
      case 'audio_silence':
        category = 'audio';
        tagClass = 'tag tag-audio';
        tagText = 'SILENCE';
        msg = `${ev.duration_ms} ms dropped`;
        break;
      case 'escalation':
        category = 'audio';
        tagClass = 'tag tag-escalation';
        tagText = 'ESCALATION';
        msg = `Loud speech (rms=${ev.rms}) -> tau=${ev.tau}`;
        break;
      case 'chunk_queued':
        category = 'system';
        tagText = 'QUEUED';
        msg = `Chunk #${ev.chunk}: ${ev.images} img, ${ev.speech_ms} ms speech`;
        break;
      case 'memory_compacted':
        category = 'llm';
        tagClass = 'tag tag-llm';
        tagText = 'COMPACT';
        msg = `Compaction #${ev.compaction_number} (${ev.events_folded} events)`;
        badges = `<span class="badge-tokens">${ev.tokens} tok</span>`;
        break;
      case 'backpressure':
        category = 'system';
        tagText = 'BACKPRESSURE';
        msg = `Paused ${ev.waited_s}s (queue ${ev.queue_depth})`;
        break;
      case 'rate_limit_wait':
        category = 'system';
        tagText = 'RATE LIMIT';
        msg = `Paced ${ev.waited_s}s`;
        break;
      case 'degraded':
        category = 'system';
        tagClass = 'tag tag-degraded';
        tagText = 'CIRCUIT OPEN';
        msg = `${ev.consecutive_failures} failures; cooldown ${ev.cooldown_s}s`;
        break;
      case 'error':
        category = 'system';
        tagClass = 'tag tag-error';
        tagText = 'ERROR';
        msg = escapeHtml(ev.error || 'unknown error');
        break;
      case 'started':
        category = 'system';
        tagText = 'STARTED';
        msg = 'Pipeline running.';
        break;
      case 'stopped':
        category = 'system';
        tagText = 'STOPPED';
        msg = 'Pipeline stopped.';
        break;
      default:
        msg = escapeHtml(JSON.stringify(ev));
    }

    const row = document.createElement('li');
    row.className = 'event-row';
    row.dataset.category = category;
    row.dataset.billed = isBilled ? 'true' : 'false';
    row.dataset.search = `${tagText} ${msg} ${t}`.toLowerCase();
    row.innerHTML = `
      <div class="event-meta">
        <span class="event-time">${escapeHtml(t)}</span>
        <span class="${tagClass}">${escapeHtml(tagText)}</span>
        ${badges}
      </div>
      <div class="event-text">${msg}</div>
    `;
    return { row, category, isBilled };
  }

  function rowMatchesFilter(row, query) {
    const catMatch =
      currentFilter === 'all' ||
      (currentFilter === 'billed' && row.dataset.billed === 'true') ||
      row.dataset.category === currentFilter;
    if (!catMatch) return false;
    if (!query) return true;
    return (row.dataset.search || '').includes(query);
  }

  function updateNoMatchPlaceholder(visibleCount) {
    const feed = $('timelineFeed');
    const existing = $('noMatchPlaceholder');
    if (visibleCount === 0 && feed.querySelectorAll('.event-row').length > 0) {
      if (!existing) {
        const li = document.createElement('li');
        li.id = 'noMatchPlaceholder';
        li.className = 'timeline-empty';
        li.innerHTML = '<div>No matching events.</div>';
        feed.appendChild(li);
      }
    } else if (existing) {
      existing.remove();
    }
  }

  function applyFilter() {
    const q = $('filterInput').value.trim().toLowerCase();
    const rows = $('timelineFeed').querySelectorAll('.event-row');
    let visibleCount = 0;
    rows.forEach(r => {
      const show = rowMatchesFilter(r, q);
      r.classList.toggle('hidden', !show);
      if (show) visibleCount++;
    });
    updateNoMatchPlaceholder(visibleCount);
  }

  function addEvent(ev) {
    if (ev.type === 'frame') {
      applyGateFrame(ev);
      return;
    }

    const feed = $('timelineFeed');
    const empty = $('emptyPlaceholder');
    if (empty) empty.remove();

    feedRecords.push(ev);
    if (feedRecords.length > 500) feedRecords.shift();

    if (ev.type === 'frame_kept' && ev.thumb_b64) {
      filmstripHistory.push({
        t: ev.t,
        ssim: ev.ssim,
        reason: ev.reason,
        thumb_b64: ev.thumb_b64,
      });
      if (filmstripHistory.length > 24) filmstripHistory.shift();
      renderFilmstrip();
    }

    if (ev.type === 'description') {
      descHistory.push({ t: ev.t, text: ev.text });
      if (descHistory.length > 100) descHistory.shift();
      descIndex = descHistory.length - 1;
      renderCurrentDescription();
      const card = document.querySelector('.current-interpretation-card');
      card.classList.remove('flash');
      void card.offsetWidth;
      card.classList.add('flash');

      if (typeof ev.tokens_cum === 'number') {
        burnHistory.push({ t: ev.t || 0, tokens_cum: ev.tokens_cum });
        if (burnHistory.length > 120) burnHistory.shift();
        renderBurnChart();
      }
      if (typeof ev.latency_s === 'number') {
        healthHistory.push({
          t: ev.t || 0,
          latency: ev.latency_s,
          queue: (ev.status && ev.status.queue_depth) || 0,
        });
        if (healthHistory.length > 120) healthHistory.shift();
        renderHealthChart();
      }
    }

    if (ev.type === 'error' || ev.type === 'degraded') {
      const msg = ev.error || `Circuit breaker open after ${ev.consecutive_failures} failures`;
      showError(msg);
    }

    if (ev.type === 'escalation') {
      $('escalationBadge').classList.add('active');
    }

    const { row, category, isBilled } = formatEventRow(ev);
    if (isBilled) {
      countBilled++;
      categoryCounts.billed++;
    } else {
      countFree++;
    }
    categoryCounts.all++;
    categoryCounts[category] = (categoryCounts[category] || 0) + 1;

    updateCounterDisplay();
    updateChipLabels();

    const q = $('filterInput').value.trim().toLowerCase();
    if (!rowMatchesFilter(row, q)) {
      row.classList.add('hidden');
    }

    feed.appendChild(row);
    while (feed.querySelectorAll('.event-row').length > 250) {
      const firstRow = feed.querySelector('.event-row');
      if (firstRow) firstRow.remove();
      else break;
    }

    const visibleCount = feed.querySelectorAll('.event-row:not(.hidden)').length;
    updateNoMatchPlaceholder(visibleCount);

    const wrap = feed.parentElement;
    if (autoScroll) {
      wrap.scrollTop = wrap.scrollHeight;
    }
  }

  function clearTimelineFeed(message) {
    feedRecords = [];
    countFree = 0;
    countBilled = 0;
    Object.keys(categoryCounts).forEach(k => { categoryCounts[k] = 0; });
    updateCounterDisplay();
    updateChipLabels();
    $('timelineFeed').innerHTML = `<li class="timeline-empty" id="emptyPlaceholder"><div>${escapeHtml(message)}</div></li>`;
  }

  $('btnClearTimeline').onclick = () => clearTimelineFeed('Cleared.');

  $('btnAutoScroll').onclick = () => {
    autoScroll = !autoScroll;
    $('btnAutoScroll').classList.toggle('active', autoScroll);
    $('btnAutoScroll').setAttribute('aria-pressed', String(autoScroll));
    if (autoScroll) {
      const wrap = $('timelineFeed').parentElement;
      wrap.scrollTop = wrap.scrollHeight;
      $('btnJumpLatest').classList.remove('visible');
    }
  };

  $('timelineFeed').parentElement.addEventListener('scroll', e => {
    const el = e.target;
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 28;
    $('btnJumpLatest').classList.toggle('visible', !atBottom && el.scrollHeight > el.clientHeight + 40);
  });

  $('btnJumpLatest').onclick = () => {
    const wrap = $('timelineFeed').parentElement;
    wrap.scrollTop = wrap.scrollHeight;
    $('btnJumpLatest').classList.remove('visible');
  };

  $('filterInput').addEventListener('input', applyFilter);

  document.querySelectorAll('#filterChips .chip').forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll('#filterChips .chip').forEach(c => {
        c.classList.remove('active');
        c.setAttribute('aria-pressed', 'false');
      });
      btn.classList.add('active');
      btn.setAttribute('aria-pressed', 'true');
      currentFilter = btn.dataset.filter;
      applyFilter();
    };
  });

  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    link.click();
    URL.revokeObjectURL(url);
  }

  $('btnExportJson').onclick = () => {
    if (feedRecords.length === 0) return showError('Nothing to export.');
    downloadFile(`vigil-events-${Date.now()}.json`, JSON.stringify(feedRecords, null, 2), 'application/json');
  };

  $('btnExportCsv').onclick = () => {
    if (feedRecords.length === 0) return showError('Nothing to export.');
    const cols = ['type', 'cost', 't', 't_start', 't_end', 'ssim', 'tau', 'rms', 'tokens', 'latency_s', 'text', 'error'];
    const escCsv = v => `"${String(v === undefined || v === null ? '' : v).replace(/"/g, '""')}"`;
    const lines = [cols.join(',')];
    for (const ev of feedRecords) {
      lines.push(cols.map(c => escCsv(ev[c])).join(','));
    }
    downloadFile(`vigil-events-${Date.now()}.csv`, lines.join('\n'), 'text/csv');
  };

  function connect() {
    if (ws) {
      try { ws.onclose = null; ws.close(); } catch (_) {}
    }
    if (wsPingTimer) { clearInterval(wsPingTimer); wsPingTimer = null; }
    if (wsReconnectTimer) { clearTimeout(wsReconnectTimer); wsReconnectTimer = null; }

    setWsState('reconnecting', 'CONNECTING');
    ws = new WebSocket(wsUrl());

    ws.onopen = () => {
      setWsState('connected', 'LIVE');
      wsPingTimer = setInterval(() => {
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send('ping');
        }
      }, 25000);
    };

    ws.onclose = () => {
      if (wsPingTimer) { clearInterval(wsPingTimer); wsPingTimer = null; }
      setWsState('disconnected', 'OFFLINE');
      wsReconnectTimer = setTimeout(connect, 2500);
    };

    ws.onmessage = msg => {
      let ev;
      try { ev = JSON.parse(msg.data); } catch (_) { return; }
      addEvent(ev);
      if (ev.status) {
        applyStatus(ev.status);
      } else if (ev.type === 'started') {
        resetRunVisuals();
        startFeed();
      } else if (ev.type === 'stopped') {
        stopFeed();
      }
    };
  }

  $('tau').oninput = () => {
    baselineTau = parseFloat($('tau').value);
    $('tauVal').textContent = baselineTau.toFixed(2);
    if (!isPipelineRunning) {
      dynamicTau = null;
      renderChart();
    }
  };

  function updateQuotaPreview() {
    if (!$('quotaPreview')) return;
    const calls = $('rateLimitCalls') ? $('rateLimitCalls').value : '12';
    const win = $('rateLimitWindow') ? $('rateLimitWindow').value : '60';
    const workers = $('maxConcurrency') ? $('maxConcurrency').value : '3';
    const temp = $('temperature') ? $('temperature').value : '0.2';
    $('quotaPreview').textContent = `${calls} req / ${win}s · ${workers} workers · temp ${temp}`;
  }

  ['rateLimitCalls', 'rateLimitWindow', 'maxConcurrency', 'temperature'].forEach(id => {
    if ($(id)) $(id).addEventListener('input', updateQuotaPreview);
  });

  function syncProviderFields() {
    const p = $('provider').value;
    const isGemini = p === 'gemini';
    if ($('geminiKey')) $('geminiKey').disabled = !isGemini || isPipelineRunning;
    if ($('thinkingLevel')) $('thinkingLevel').disabled = !isGemini || isPipelineRunning;
    if ($('mediaResolution')) $('mediaResolution').disabled = !isGemini || isPipelineRunning;
  }

  $('provider').onchange = () => {
    const p = $('provider').value;
    if ($('modelName')) {
      $('modelName').value = DEFAULT_MODELS[p] || '';
    }
    syncProviderFields();
  };

  $('btnToggleKey').onclick = () => {
    const inp = $('geminiKey');
    const show = inp.type === 'password';
    inp.type = show ? 'text' : 'password';
    $('btnToggleKey').textContent = show ? 'Hide' : 'Show';
  };

  $('btnToggleSettings').onclick = () => {
    switchView('config');
  };

  $('btnClearUrl').onclick = () => {
    $('url').value = '';
    $('url').focus();
    syncActivePreset();
  };

  function syncActivePreset() {
    const cur = $('url').value.trim();
    document.querySelectorAll('.preset-btn').forEach(b => {
      b.classList.toggle('active', b.dataset.url === cur);
    });
  }
  $('url').addEventListener('input', syncActivePreset);

  document.querySelectorAll('.preset-btn').forEach(btn => {
    btn.onclick = () => {
      $('url').value = btn.dataset.url;
      syncActivePreset();
    };
  });

  const fileInput = $('fileUpload');
  $('btnUpload').onclick = () => fileInput.click();
  fileInput.onchange = () => {
    if (fileInput.files.length > 0) {
      uploadVideoFile(fileInput.files[0]);
      fileInput.value = '';
    }
  };

  const controlCard = $('controlCard');
  controlCard.addEventListener('dragover', e => {
    e.preventDefault();
    controlCard.classList.add('drag-over');
  });
  controlCard.addEventListener('dragleave', () => controlCard.classList.remove('drag-over'));
  controlCard.addEventListener('drop', e => {
    e.preventDefault();
    controlCard.classList.remove('drag-over');
    if (e.dataTransfer.files.length > 0) {
      uploadVideoFile(e.dataTransfer.files[0]);
    }
  });

  async function uploadVideoFile(file) {
    const origText = $('btnUpload').textContent;
    $('btnUpload').textContent = 'Uploading...';
    $('btnUpload').disabled = true;

    const formData = new FormData();
    formData.append('file', file);

    try {
      const r = await fetch(apiUrl('/api/upload'), {
        method: 'POST',
        headers: authHeaders(),
        body: formData,
      });
      const d = await r.json();
      if (!r.ok || d.error) {
        showError(d.error || d.detail || 'Upload failed.');
      } else {
        $('url').value = d.path;
        syncActivePreset();
      }
    } catch (_) {
      showError('Upload failed.');
    } finally {
      $('btnUpload').disabled = false;
      $('btnUpload').textContent = origText;
    }
  }

  function switchView(viewName) {
    document.querySelectorAll('.nav-item').forEach(btn => {
      const active = btn.dataset.view === viewName;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-current', active ? 'page' : 'false');
    });
    document.querySelectorAll('.dashboard-view').forEach(sec => {
      const match = sec.id === `view-${viewName}`;
      sec.hidden = !match;
      sec.classList.toggle('active', match);
    });
    if (viewName === 'runs') loadServerRuns();
    if (viewName === 'telemetry') {
      renderBurnChart();
      renderHealthChart();
    }
    if (viewName === 'live') {
      resizeCanvas();
    }
  }

  document.querySelectorAll('.nav-item').forEach(btn => {
    btn.onclick = () => switchView(btn.dataset.view);
  });

  function renderFilmstrip() {
    const list = $('filmstripList');
    $('filmstripCount').textContent = `${filmstripHistory.length}`;
    if (filmstripHistory.length === 0) {
      list.innerHTML = '<div class="filmstrip-empty">Kept frames appear here.</div>';
      return;
    }
    list.innerHTML = filmstripHistory.map(item => `
      <div class="filmstrip-item ${item.reason === 'escalated' ? 'escalated' : ''}" title="t=${item.t}s | SSIM=${item.ssim}">
        <img src="data:image/jpeg;base64,${item.thumb_b64}" alt="Frame at ${item.t}s">
        <div class="filmstrip-meta">${Number(item.t).toFixed(1)}s</div>
      </div>
    `).join('');
  }

  function renderAudioChart() {
    const c = $('audioChart');
    const sized = sizeCanvasToParent(c, 32);
    if (!sized) return;
    const { ctx: cctx, w, h } = sized;
    cctx.clearRect(0, 0, w, h);

    const plotW = Math.max(10, w - PAD_LEFT - PAD_RIGHT);
    const rmsColor = themeColor('--chart-rms', '#cfa05b');
    const speechColor = themeColor('--ok', '#84a97f');
    const axisColor = themeColor('--chart-axis', '#8d8074');

    cctx.fillStyle = axisColor;
    cctx.font = '9px JetBrains Mono, monospace';
    cctx.textAlign = 'right';
    cctx.fillText('RMS', PAD_LEFT - 4, h / 2 + 3);

    if (audioHistory.length === 0) return;
    const barW = Math.max(2, plotW / MAX_SSIM_POINTS - 1);
    audioHistory.forEach((pt, i) => {
      const x = PAD_LEFT + (i / (MAX_SSIM_POINTS - 1)) * plotW;
      const amp = Math.min(1.0, pt.rms * 3.5);
      const barH = Math.max(2, amp * (h - 4));
      cctx.fillStyle = pt.speech ? speechColor : rmsColor;
      cctx.fillRect(x, h - barH - 2, barW, barH);
    });
  }

  function renderBurnChart() {
    const c = $('burnChart');
    const sized = sizeCanvasToParent(c, 120);
    if (!sized) return;
    const { ctx: cctx, w, h } = sized;
    cctx.clearRect(0, 0, w, h);
    $('burnSummary').textContent = burnHistory.length
      ? `${burnHistory[burnHistory.length - 1].tokens_cum.toLocaleString()} tokens`
      : '0 tokens';
    if (burnHistory.length < 2) return;

    const accent = themeColor('--accent', '#c48b5c');
    const maxTok = Math.max(...burnHistory.map(p => p.tokens_cum), 1);
    const pad = 12;
    cctx.strokeStyle = accent;
    cctx.lineWidth = 2;
    cctx.beginPath();
    burnHistory.forEach((pt, i) => {
      const x = pad + (i / (burnHistory.length - 1)) * (w - pad * 2);
      const y = h - pad - (pt.tokens_cum / maxTok) * (h - pad * 2);
      if (i === 0) cctx.moveTo(x, y);
      else cctx.lineTo(x, y);
    });
    cctx.stroke();
  }

  function renderHealthChart() {
    const c = $('healthChart');
    const sized = sizeCanvasToParent(c, 120);
    if (!sized) return;
    const { ctx: cctx, w, h } = sized;
    cctx.clearRect(0, 0, w, h);
    $('healthSummary').textContent = `${healthHistory.length} samples`;
    if (healthHistory.length < 2) return;

    const infoColor = themeColor('--info', '#7d9eb2');
    const warnColor = themeColor('--warn', '#cfa05b');
    const maxLat = Math.max(...healthHistory.map(p => p.latency), 0.5);
    const pad = 12;

    cctx.strokeStyle = infoColor;
    cctx.lineWidth = 2;
    cctx.beginPath();
    healthHistory.forEach((pt, i) => {
      const x = pad + (i / (healthHistory.length - 1)) * (w - pad * 2);
      const y = h - pad - (pt.latency / maxLat) * (h - pad * 2);
      if (i === 0) cctx.moveTo(x, y);
      else cctx.lineTo(x, y);
    });
    cctx.stroke();

    cctx.fillStyle = warnColor;
    healthHistory.forEach((pt, i) => {
      if (pt.queue > 0) {
        const x = pad + (i / (healthHistory.length - 1)) * (w - pad * 2);
        const barH = Math.min(24, pt.queue * 3);
        cctx.fillRect(x - 1, h - pad - barH, 3, barH);
      }
    });
  }

  async function loadServerRuns() {
    const tbody = $('runsTableBody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="8" class="runs-empty">Loading...</td></tr>';
    try {
      const r = await fetch(apiUrl('/api/runs'), { headers: authHeaders() });
      const d = await r.json();
      const runs = d.runs || [];
      if (runs.length === 0) {
        tbody.innerHTML = '<tr><td colspan="8" class="runs-empty">No runs saved yet.</td></tr>';
        return;
      }
      tbody.innerHTML = runs.map(run => {
        const cfg = run.config || {};
        const m = run.metrics || {};
        const g = run.gate || {};
        const retPct = g.frame_retention !== undefined ? `${(g.frame_retention * 100).toFixed(1)}%` : '-';
        const mode = cfg.memory_bounded ? 'bounded' : 'unbounded';
        const csvLink = run.has_csv
          ? `<a class="btn btn-secondary btn-sm" href="${escapeHtml(apiUrl(`/api/runs/${encodeURIComponent(run.run_id)}/csv`))}" download>CSV</a>`
          : '-';
        return `
          <tr>
            <td><code>${escapeHtml(run.run_id)}</code></td>
            <td>${escapeHtml(cfg.provider || '-')}</td>
            <td>${escapeHtml(mode)}</td>
            <td>${retPct}</td>
            <td>${(m.tokens_total || 0).toLocaleString()}</td>
            <td>${m.p95_latency_s ? `${m.p95_latency_s}s` : '-'}</td>
            <td>${m.errors || 0}</td>
            <td>${csvLink}</td>
          </tr>
        `;
      }).join('');
    } catch (_) {
      tbody.innerHTML = '<tr><td colspan="8" class="runs-empty">Failed to load runs.</td></tr>';
    }
  }

  if ($('btnRefreshRuns')) $('btnRefreshRuns').onclick = loadServerRuns;

  if ($('btnGridMode')) {
    $('btnGridMode').onclick = () => {
      const grid = $('cameraGrid');
      const open = grid.hidden;
      grid.hidden = !open;
      $('btnGridMode').classList.toggle('active', open);
      $('btnGridMode').setAttribute('aria-pressed', String(open));
    };
  }
  if ($('btnFocusPrimary')) {
    $('btnFocusPrimary').onclick = () => {
      $('cameraGrid').hidden = true;
      $('btnGridMode').classList.remove('active');
      $('btnGridMode').setAttribute('aria-pressed', 'false');
    };
  }
  document.querySelectorAll('.grid-launch-btn').forEach(btn => {
    btn.onclick = () => {
      $('url').value = btn.dataset.url;
      syncActivePreset();
      $('cameraGrid').hidden = true;
      $('btnGridMode').classList.remove('active');
      $('btnGridMode').setAttribute('aria-pressed', 'false');
      $('btnStart').click();
    };
  });

  // Backend Settings Modal
  const modal = $('backendModal');
  $('btnBackendSettings').onclick = () => {
    const isOpen = modal.classList.toggle('open');
    $('btnBackendSettings').setAttribute('aria-expanded', String(isOpen));
    $('backendTestStatus').textContent = '';
    $('backendTestStatus').className = 'backend-test-status';
    if (isOpen) {
      $('backendUrlInput').value = getBackendUrl();
      $('apiTokenInput').value = getApiToken();
      $('backendUrlInput').focus();
    }
  };

  $('btnTestBackend').onclick = async () => {
    const raw = $('backendUrlInput').value.trim().replace(/\/$/, '');
    const statusEl = $('backendTestStatus');
    statusEl.className = 'backend-test-status';
    statusEl.textContent = 'Checking...';
    try {
      const r = await fetch(raw ? `${raw}/healthz` : '/healthz', { headers: authHeaders() });
      const d = await r.json();
      if (r.ok && d.ok) {
        statusEl.className = 'backend-test-status ok';
        statusEl.textContent = `Connected (ffmpeg=${d.dependencies?.ffmpeg ? 'yes' : 'no'})`;
      } else {
        statusEl.className = 'backend-test-status err';
        statusEl.textContent = `HTTP ${r.status}`;
      }
    } catch (_) {
      statusEl.className = 'backend-test-status err';
      statusEl.textContent = 'Unreachable';
    }
  };

  $('btnSaveBackend').onclick = () => {
    const val = $('backendUrlInput').value.trim().replace(/\/$/, '');
    const tok = $('apiTokenInput').value.trim();
    if (val) localStorage.setItem('vigil_backend_url', val);
    else localStorage.removeItem('vigil_backend_url');
    if (tok) sessionStorage.setItem('vigil_api_token', tok);
    else sessionStorage.removeItem('vigil_api_token');
    modal.classList.remove('open');
    $('btnBackendSettings').setAttribute('aria-expanded', 'false');
    connect();
    fetch(apiUrl('/api/status'), { headers: authHeaders() }).then(r => r.json()).then(applyStatus).catch(() => {});
  };

  $('btnResetBackend').onclick = () => {
    localStorage.removeItem('vigil_backend_url');
    sessionStorage.removeItem('vigil_api_token');
    $('backendUrlInput').value = '';
    $('apiTokenInput').value = '';
    modal.classList.remove('open');
    $('btnBackendSettings').setAttribute('aria-expanded', 'false');
    connect();
  };

  document.addEventListener('click', e => {
    if (modal.classList.contains('open') && !modal.contains(e.target) && e.target !== $('btnBackendSettings') && !$('btnBackendSettings').contains(e.target)) {
      modal.classList.remove('open');
      $('btnBackendSettings').setAttribute('aria-expanded', 'false');
    }
  });

  // Start / Stop
  $('btnStart').onclick = async () => {
    const url = $('url').value.trim();
    if (!url) return showError('Enter a stream URL or path.');
    const prov = $('provider').value;
    const key = $('geminiKey').value.trim();

    $('btnStart').disabled = true;
    $('btnStart').textContent = 'Starting...';

    try {
      const payload = {
        url,
        tau: parseFloat($('tau').value),
        adaptive: $('adaptive').checked,
        escalation: $('esc').checked,
        provider: prov,
        model: $('modelName') ? $('modelName').value.trim() || null : null,
        temperature: $('temperature') ? parseFloat($('temperature').value) : 0.2,
        max_output_tokens: $('maxOutputTokens') ? parseInt($('maxOutputTokens').value, 10) : 256,
        thinking_level: $('thinkingLevel') ? $('thinkingLevel').value : 'low',
        media_resolution: $('mediaResolution') ? $('mediaResolution').value : 'media_resolution_medium',
        rate_limit_calls: $('rateLimitCalls') ? parseInt($('rateLimitCalls').value, 10) : 12,
        rate_limit_window_s: $('rateLimitWindow') ? parseFloat($('rateLimitWindow').value) : 60,
        max_concurrency: $('maxConcurrency') ? parseInt($('maxConcurrency').value, 10) : 3,
        bounded: $('bounded').checked,
        audio: $('audioCapture').checked,
        gate: $('gate').checked,
        emit_thumbnails: $('emitThumbnails').checked,
        run_id: $('runIdInput').value.trim() || null,
        api_key: key || null,
      };
      const r = await fetch(apiUrl('/api/start'), {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(payload),
      });
      const d = await r.json();
      if (!r.ok || d.error) {
        showError(d.error || d.detail || 'Failed to start.');
        $('btnStart').disabled = false;
      } else {
        resetRunVisuals();
        clearTimelineFeed('Waiting for events...');
        applyStatus(d.status, d.run_id);
        startFeed();
      }
    } catch (_) {
      showError('Server unreachable.');
      $('btnStart').disabled = false;
    } finally {
      $('btnStart').textContent = 'Start';
    }
  };

  $('btnStop').onclick = async () => {
    $('btnStop').disabled = true;
    try {
      const r = await fetch(apiUrl('/api/stop'), { method: 'POST', headers: authHeaders() });
      const d = await r.json();
      if (d.status) applyStatus(d.status);
    } catch (_) {
      showError('Stop failed.');
    }
    stopFeed();
  };

  document.addEventListener('keydown', e => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') {
      if (e.key === 'Escape') e.target.blur();
      return;
    }
    if (e.key === '/') {
      e.preventDefault();
      $('filterInput').focus();
    } else if (e.key === ' ' && e.target === document.body) {
      e.preventDefault();
      if (isPipelineRunning) $('btnStop').click();
      else $('btnStart').click();
    } else if (e.key === 'Escape' && modal.classList.contains('open')) {
      modal.classList.remove('open');
      $('btnBackendSettings').setAttribute('aria-expanded', 'false');
    }
  });

  // Init
  applyTheme(safeGetStore(localStorage, 'vigil_theme', 'dark'));
  syncActivePreset();
  syncAudioDependency();
  syncProviderFields();
  updateQuotaPreview();
  if ($('modelName')) {
    $('modelName').value = DEFAULT_MODELS[$('provider').value] || 'gemini-4-hydrogen';
  }
  resizeCanvas();
  connect();

  fetch(apiUrl('/api/pricing'))
    .then(r => r.json())
    .then(p => {
      const def = p['gemini-4-hydrogen'] || p.default || p['gemini-2.5-flash'];
      if (def) pricingConfig = { ...def, usd_to_inr: p.usd_to_inr || 86.0 };
    })
    .catch(() => {});

  fetch(apiUrl('/api/status'), { headers: authHeaders() })
    .then(r => r.json())
    .then(s => {
      applyStatus(s);
      if (s.running) startFeed();
    })
    .catch(() => {});
})();
