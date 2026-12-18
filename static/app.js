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
  let pricingConfig = { input_per_million: 0.075, output_per_million: 0.30, usd_to_inr: 86.0 };
  const MAX_SSIM_POINTS = 60;
  let dynamicTau = null;
  let baselineTau = 0.92;
  let errTimer = null;
  let streamStartMs = null;
  let elapsedTimerHandle = null;
  let activeProvider = 'mock';

  // Feed state
  let countFree = 0;
  let countBilled = 0;
  let currentFilter = 'all';
  let feedRecords = [];
  const categoryCounts = { all: 0, llm: 0, gate: 0, audio: 0, system: 0, billed: 0 };

  // Scene interpretation history
  let descHistory = [];
  let descIndex = -1;
  let captionsEnabled = false;

  const EMPTY_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>';

  // Helpers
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
    if (/^\d+$/.test(url.trim())) return `Webcam ${url.trim()}`;
    const ytMatch = url.match(/(?:v=|\/live\/|youtu\.be\/)([A-Za-z0-9_-]{6,})/);
    if (ytMatch) return `YouTube (${ytMatch[1].slice(0, 8)})`;
    const parts = url.split(/[\\/]/).filter(Boolean);
    const tail = parts[parts.length - 1] || url;
    return tail.length > 18 ? tail.slice(0, 15) + '...' : tail;
  }

  function getBackendUrl() {
    return (localStorage.getItem('vigil_backend_url') || '').trim().replace(/\/$/, '');
  }

  function getApiToken() {
    return (sessionStorage.getItem('vigil_api_token') || '').trim();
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

  // Elapsed timer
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

  // Error banner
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

  // WebSocket status pill
  function setWsState(state, label) {
    const pill = $('wsPill');
    pill.className = `ws-pill ${state}`;
    $('wsText').textContent = label;
  }

  // Video feed controls
  const liveFeedImg = $('liveFeedImg');
  liveFeedImg.addEventListener('load', () => {
    liveFeedImg.style.display = 'block';
    $('placeholder').style.display = 'none';
  });
  liveFeedImg.addEventListener('error', () => {
    liveFeedImg.style.display = 'none';
    $('placeholder').style.display = 'flex';
    $('placeholderText').textContent = isPipelineRunning
      ? 'Waiting for video frames...'
      : 'Select a stream or upload a video to begin';
  });

  function startFeed() {
    $('placeholderText').textContent = 'Connecting to stream...';
    liveFeedImg.src = feedUrlWithToken();
  }

  function stopFeed() {
    liveFeedImg.removeAttribute('src');
    liveFeedImg.style.display = 'none';
    $('placeholder').style.display = 'flex';
    $('placeholderText').textContent = 'Select a stream or upload a video to begin';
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
      showError('No live frame available to capture.');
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

  // SSIM HiDPI chart
  const canvas = $('ssimChart');
  const ctx = canvas.getContext('2d');
  const PAD_LEFT = 30;
  const PAD_RIGHT = 8;
  const PAD_Y = 8;

  function resizeCanvas() {
    const wrap = canvas.parentElement;
    if (!wrap) return;
    const dpr = window.devicePixelRatio || 1;
    const cssW = Math.max(200, wrap.clientWidth);
    const cssH = 92;
    canvas.width = Math.floor(cssW * dpr);
    canvas.height = Math.floor(cssH * dpr);
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    renderChart();
  }

  if (typeof ResizeObserver !== 'undefined') {
    new ResizeObserver(resizeCanvas).observe($('chartCard'));
  } else {
    window.addEventListener('resize', resizeCanvas);
  }
  setTimeout(resizeCanvas, 50);

  function getPlotPoints() {
    const w = canvas.clientWidth || 700;
    const h = 92;
    const plotW = Math.max(10, w - PAD_LEFT - PAD_RIGHT);
    const plotH = h - PAD_Y * 2;
    const step = plotW / (MAX_SSIM_POINTS - 1);
    const offset = MAX_SSIM_POINTS - ssimHistory.length;
    return ssimHistory.map((pt, i) => ({
      ...pt,
      x: PAD_LEFT + (offset + i) * step,
      y: PAD_Y + (1 - Math.min(Math.max(pt.score, 0), 1)) * plotH,
    }));
  }

  function renderChart() {
    if (!ctx) return;
    const w = canvas.clientWidth || 700;
    const h = 92;
    const plotH = h - PAD_Y * 2;
    ctx.clearRect(0, 0, w, h);

    // Y-axis grid and tick labels
    ctx.font = '10px JetBrains Mono, monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    [0.2, 0.6, 1.0].forEach(val => {
      const gy = PAD_Y + (1 - val) * plotH;
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.06)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(PAD_LEFT, gy);
      ctx.lineTo(w - PAD_RIGHT, gy);
      ctx.stroke();

      ctx.fillStyle = '#7c8ba1';
      ctx.fillText(val.toFixed(1), PAD_LEFT - 4, gy);
    });

    const activeTau = dynamicTau !== null ? dynamicTau : (parseFloat($('tau').value) || 0.92);
    const tauY = PAD_Y + (1 - Math.min(Math.max(activeTau, 0), 1)) * plotH;

    // Threshold line
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.75)';
    ctx.lineWidth = 1.25;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(PAD_LEFT, tauY);
    ctx.lineTo(w - PAD_RIGHT, tauY);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = '#38bdf8';
    ctx.textAlign = 'left';
    ctx.fillText(`τ ${activeTau.toFixed(2)}`, PAD_LEFT + 4, Math.max(10, tauY - 7));

    if (ssimHistory.length === 0) return;

    const pts = getPlotPoints();
    if (pts.length > 1) {
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.22)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      pts.forEach((pt, i) => {
        if (i === 0) ctx.moveTo(pt.x, pt.y);
        else ctx.lineTo(pt.x, pt.y);
      });
      ctx.stroke();
    }

    // Kept: filled green dot; Dropped: hollow red ring
    pts.forEach(pt => {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 3, 0, Math.PI * 2);
      if (pt.kept) {
        ctx.fillStyle = '#10b981';
        ctx.fill();
      } else {
        ctx.fillStyle = '#0a0d14';
        ctx.fill();
        ctx.strokeStyle = '#f43f5e';
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    });
  }

  canvas.addEventListener('mousemove', e => {
    if (ssimHistory.length === 0) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const pts = getPlotPoints();
    let nearest = null;
    let bestDist = 14;
    pts.forEach(pt => {
      const d = Math.abs(pt.x - mx);
      if (d < bestDist) {
        bestDist = d;
        nearest = pt;
      }
    });
    const tip = $('chartTooltip');
    if (!nearest) {
      tip.style.display = 'none';
      return;
    }
    const stateLabel = nearest.kept ? 'KEPT' : 'DROPPED';
    const timeLabel = nearest.t !== undefined ? `t=${nearest.t.toFixed(1)}s · ` : '';
    tip.textContent = `${timeLabel}SSIM ${nearest.score.toFixed(3)} · ${stateLabel}`;
    tip.style.display = 'block';
    tip.style.left = `${Math.min(rect.width - 150, Math.max(4, nearest.x - 50))}px`;
    tip.style.top = `${Math.max(2, nearest.y - 26)}px`;
  });

  canvas.addEventListener('mouseleave', () => {
    $('chartTooltip').style.display = 'none';
  });

  // Lock or unlock start-only settings while streaming
  function setSettingsLocked(locked) {
    const ids = ['url', 'btnUpload', 'tau', 'provider', 'geminiKey', 'audioCapture', 'adaptive', 'esc', 'gate', 'bounded', 'emitThumbnails', 'runIdInput'];
    ids.forEach(id => {
      const el = $(id);
      if (el) el.disabled = locked;
    });
    document.querySelectorAll('.preset-btn').forEach(b => { b.disabled = locked; });
    $('btnClearUrl').disabled = locked;
    $('settingsLockNote').classList.toggle('visible', locked);
    if (!locked) syncAudioDependency();
  }

  function syncAudioDependency() {
    const audioOn = $('audioCapture').checked;
    $('esc').disabled = isPipelineRunning || !audioOn;
    $('escLabel').classList.toggle('disabled', !audioOn);
  }
  $('audioCapture').onchange = syncAudioDependency;

  // Apply gate-only update on high-rate frame events
  function applyGateFrame(ev) {
    const g = ev.gate || {};
    $('statKept').textContent = (g.frames_kept || 0).toLocaleString();
    $('statKeptSub').textContent = `${(g.frames_seen || 0).toLocaleString()} total seen`;
    $('statDropped').textContent = (g.frames_dropped || 0).toLocaleString();
    const retNum = g.frame_retention != null ? g.frame_retention * 100 : 0;
    const savedNum = Math.max(0, 100 - retNum);
    $('statRetention').textContent = `${retNum.toFixed(1)}% retention · ${savedNum.toFixed(1)}% saved`;
    $('retentionBar').style.width = `${Math.min(retNum, 100)}%`;

    if (ev.tau !== undefined) {
      dynamicTau = ev.tau;
      $('tauVal').textContent = `${ev.tau.toFixed(2)} (live)`;
    }
    ssimHistory.push({ score: ev.ssim, kept: ev.kept, t: ev.t });
    if (ssimHistory.length > MAX_SSIM_POINTS) ssimHistory.shift();
    audioHistory.push({ rms: ev.rms || 0, speech: Boolean(ev.speech), t: ev.t });
    if (audioHistory.length > MAX_SSIM_POINTS) audioHistory.shift();
    renderChart();
    renderAudioChart();
  }

  // Full status update
  function applyStatus(s, runId) {
    if (!s) return;
    const g = s.gate || {};
    const m = s.metrics || {};
    const mem = s.memory || {};
    const wasRunning = isPipelineRunning;
    isPipelineRunning = Boolean(s.running);

    if (s.provider) {
      activeProvider = s.provider;
      if ($('provider').value !== s.provider && isPipelineRunning) {
        $('provider').value = s.provider;
        $('geminiKeyGroup').style.display = s.provider === 'gemini' ? 'flex' : 'none';
      }
    }
    if (s.tau !== undefined && s.tau !== null && !wasRunning) {
      baselineTau = s.tau;
      if (isPipelineRunning) {
        $('tau').value = Number(s.tau).toFixed(2);
        $('tauVal').textContent = Number(s.tau).toFixed(2);
      }
    }

    const pill = $('statusPill');
    const badgeOverlay = $('streamBadgeOverlay');
    if (isPipelineRunning) {
      pill.className = 'status-pill live';
      $('statusText').textContent = 'LIVE STREAMING';
      badgeOverlay.classList.add('live');
      $('streamTypeTag').textContent = 'LIVE OPENCV STREAM';
      $('btnStart').disabled = true;
      $('btnStop').disabled = false;
      setSettingsLocked(true);
      startElapsedTimer();
      if (!wasRunning) startFeed();
    } else {
      pill.className = 'status-pill';
      $('statusText').textContent = 'IDLE';
      badgeOverlay.classList.remove('live');
      $('streamTypeTag').textContent = 'STANDBY';
      $('btnStart').disabled = false;
      $('btnStop').disabled = true;
      setSettingsLocked(false);
      stopElapsedTimer(wasRunning);
      if (wasRunning || !liveFeedImg.getAttribute('src')) stopFeed();
    }

    if (runId) {
      $('runIdBadge').textContent = runId;
      $('runIdBadge').classList.add('active');
    } else if (!isPipelineRunning) {
      $('runIdBadge').classList.remove('active');
    }

    $('escalationBadge').classList.toggle('active', Boolean(s.escalated));
    $('mockBadge').classList.toggle('active', (s.provider || $('provider').value) === 'mock');

    $('statKept').textContent = (g.frames_kept || 0).toLocaleString();
    $('statKeptSub').textContent = `${(g.frames_seen || 0).toLocaleString()} total seen`;

    $('statDropped').textContent = (g.frames_dropped || 0).toLocaleString();
    const retNum = g.frame_retention != null ? g.frame_retention * 100 : 0;
    const savedNum = Math.max(0, 100 - retNum);
    $('statRetention').textContent = `${retNum.toFixed(1)}% retention · ${savedNum.toFixed(1)}% saved`;
    $('retentionBar').style.width = `${Math.min(retNum, 100)}%`;

    $('statTokens').textContent = (m.tokens_total || 0).toLocaleString();
    $('statTokensRate').textContent = `${(m.tokens_per_hour || 0).toLocaleString(undefined, { maximumFractionDigits: 0 })} tok/hr`;

    const tokIn = m.tokens_in || 0;
    const tokOut = m.tokens_out || 0;
    const costUsd = activeProvider === 'mock'
      ? 0
      : (tokIn / 1e6) * pricingConfig.input_per_million + (tokOut / 1e6) * pricingConfig.output_per_million;
    const costInr = costUsd * pricingConfig.usd_to_inr;
    $('statCostUsd').textContent = `$${costUsd.toFixed(4)}`;
    $('statCostInr').textContent = `₹${costInr.toFixed(2)} INR`;

    if ($('gridPrimaryState')) {
      $('gridPrimaryState').textContent = isPipelineRunning ? 'LIVE' : 'IDLE';
      $('gridPrimaryUrl').textContent = s.url || 'No active stream';
    }

    const p50 = m.p50_latency_s ? `${m.p50_latency_s.toFixed(2)}s` : '—';
    const p95 = m.p95_latency_s ? `${m.p95_latency_s.toFixed(2)}s` : '—';
    $('statLatency').textContent = p95 !== '—' ? p95 : p50;
    $('statLatencySub').textContent = `p50: ${p50} | p95: ${p95}`;

    const queueMax = s.queue_maxsize ?? 10;
    $('statQueue').textContent = `${s.queue_depth ?? 0}/${queueMax}`;
    $('statFramesCaptured').textContent = `${(s.frames_captured || 0).toLocaleString()} captured`;

    $('statSource').textContent = formatSourceLabel(s.url);
    $('statSource').title = s.url || 'IDLE';
    $('statReconnects').textContent = `${s.reconnects || 0} reconnects`;

    const memMode = mem.mode === 'append_only' ? 'UNBOUNDED' : 'BOUNDED';
    $('statMemory').textContent = memMode;
    const compactions = mem.compactions || 0;
    const recentCount = mem.recent || 0;
    $('statCompaction').textContent = `${compactions} compactions · ${recentCount} recent`;

    const audioRet = g.audio_retention != null ? g.audio_retention * 100 : 0;
    $('statAudioRetention').textContent = `${audioRet.toFixed(1)}%`;
    $('statAudioSub').textContent = `${g.escalations || 0} escalations`;

    $('statErrors').textContent = `${m.errors || 0} err`;
    $('statHealthSub').textContent = `${m.rate_limit_faults || 0} 429s · ${m.retries || 0} retries`;
  }

  // Description banner navigation
  function renderCurrentDescription() {
    if (descHistory.length === 0 || descIndex < 0) {
      $('ciBody').textContent = isPipelineRunning
        ? 'Monitoring stream... Analysis updates as frames are processed.'
        : 'Start a stream to see live scene descriptions.';
      $('ciTimestamp').textContent = '00:00';
      $('ciMeta').textContent = '';
      $('viewportCaption').textContent = '';
      $('viewportCaption').classList.remove('visible');
      $('btnPrevDesc').disabled = true;
      $('btnNextDesc').disabled = true;
      return;
    }
    const item = descHistory[descIndex];
    $('ciBody').textContent = item.text;
    $('ciTimestamp').textContent = item.timeStr;
    const bits = [item.provider, item.tokens ? `${item.tokens} tok` : '', item.latency_s ? `${item.latency_s}s` : ''].filter(Boolean);
    $('ciMeta').textContent = bits.join(' · ');
    $('viewportCaption').textContent = item.text;
    $('viewportCaption').classList.toggle('visible', captionsEnabled);
    $('btnPrevDesc').disabled = descIndex <= 0;
    $('btnNextDesc').disabled = descIndex >= descHistory.length - 1;
  }

  $('btnPrevDesc').onclick = () => {
    if (descIndex > 0) {
      descIndex--;
      renderCurrentDescription();
    }
  };

  $('btnNextDesc').onclick = () => {
    if (descIndex < descHistory.length - 1) {
      descIndex++;
      renderCurrentDescription();
    }
  };

  $('btnCopyDesc').onclick = () => {
    const text = $('ciBody').textContent;
    if (text && navigator.clipboard) {
      navigator.clipboard.writeText(text).then(() => {
        $('btnCopyDesc').textContent = 'Copied';
        setTimeout(() => { $('btnCopyDesc').textContent = 'Copy'; }, 1200);
      }).catch(() => {});
    }
  };

  // Reset run state on new stream start
  function resetRunVisuals() {
    ssimHistory = [];
    audioHistory = [];
    filmstripHistory = [];
    burnHistory = [];
    healthHistory = [];
    dynamicTau = null;
    baselineTau = parseFloat($('tau').value) || 0.92;
    $('tauVal').textContent = baselineTau.toFixed(2);
    descHistory = [];
    descIndex = -1;
    streamStartMs = Date.now();
    renderCurrentDescription();
    renderFilmstrip();
    renderChart();
    renderAudioChart();
    renderBurnChart();
    renderHealthChart();
    clearTimelineFeed('Starting stream...');
  }

  // Counters and chip labels
  function updateCounterDisplay() {
    const total = countFree + countBilled;
    const ratio = total > 0 ? (countFree / total * 100).toFixed(1) + '%' : '100%';
    $('cntFree').textContent = countFree.toLocaleString();
    $('cntBilled').textContent = countBilled.toLocaleString();
    $('cntRatio').textContent = ratio;
  }

  function updateChipLabels() {
    const labels = { all: 'All', llm: 'LLM', gate: 'Gate', audio: 'Audio', system: 'System', billed: 'Billed' };
    document.querySelectorAll('#filterChips .chip').forEach(btn => {
      const f = btn.dataset.filter;
      btn.textContent = `${labels[f] || f} (${categoryCounts[f] || 0})`;
    });
  }

  function formatEventRow(ev) {
    const type = ev.type;
    let tag = '';
    let cat = 'system';
    let body = '';
    let rawT = ev.t ?? 0;
    let textToSearch = '';

    switch (type) {
      case 'description': {
        tag = 'LLM';
        cat = 'llm';
        rawT = ev.t ?? 0;
        const badges = [
          ev.tokens ? `<span class="badge badge-tokens">${ev.tokens} tok</span>` : '',
          ev.latency_s ? `<span class="badge badge-latency">${ev.latency_s}s</span>` : ''
        ].filter(Boolean).join(' ');
        body = `${escapeHtml(ev.text || '')} ${badges}`;
        textToSearch = ev.text || '';
        break;
      }
      case 'frame_kept': {
        tag = 'KEPT';
        cat = 'gate';
        rawT = ev.t ?? 0;
        const ssimVal = (ev.ssim ?? 0).toFixed(2);
        const tauVal = (ev.tau ?? baselineTau).toFixed(2);
        body = `frame passed, SSIM ${ssimVal} below τ ${tauVal}`;
        textToSearch = body;
        break;
      }
      case 'gate_drop_run': {
        tag = 'DROPPED';
        cat = 'gate';
        rawT = ev.t_start ?? ev.t_end ?? 0;
        const minS = (ev.ssim_min ?? 0).toFixed(2);
        const maxS = (ev.ssim_max ?? 0).toFixed(2);
        body = `${ev.count} frames dropped, no change (SSIM ${minS} to ${maxS})`;
        textToSearch = body;
        break;
      }
      case 'audio_speech': {
        tag = 'HEARD';
        cat = 'audio';
        rawT = ev.t_start ?? 0;
        const durS = ((ev.duration_ms ?? 0) / 1000).toFixed(1);
        const peak = (ev.peak_rms ?? 0).toFixed(2);
        body = `speech, ${durS}s, peak ${peak}`;
        textToSearch = body;
        break;
      }
      case 'audio_silence': {
        tag = 'SILENT';
        cat = 'audio';
        rawT = ev.t_start ?? 0;
        const silS = ((ev.duration_ms ?? 0) / 1000).toFixed(1);
        body = `${silS}s silence, ${ev.frames_dropped ?? 0} frames dropped`;
        textToSearch = body;
        break;
      }
      case 'escalation': {
        tag = 'ESCALATED';
        cat = 'audio';
        rawT = ev.t ?? 0;
        const escTau = (ev.tau ?? 0.98).toFixed(2);
        const rmsVal = ev.rms !== undefined ? ` (rms ${Number(ev.rms).toFixed(3)})` : '';
        body = `loud audio${rmsVal}, τ relaxed ${baselineTau.toFixed(2)} -> ${escTau}`;
        textToSearch = body;
        break;
      }
      case 'chunk_queued': {
        tag = 'QUEUED';
        cat = 'system';
        rawT = ev.t ?? 0;
        const qMax = ev.queue_maxsize ?? 10;
        body = `chunk ${ev.chunk}, ${ev.images} frames, ${ev.speech_ms ?? 0}ms speech, queue ${ev.queue_depth}/${qMax}`;
        textToSearch = body;
        break;
      }
      case 'memory_compacted': {
        tag = 'MEMORY';
        cat = 'system';
        rawT = ev.t ?? 0;
        const tokBadge = ev.tokens ? ` <span class="badge badge-tokens">${ev.tokens} tok</span>` : '';
        body = `summary rewritten, ${ev.events_folded ?? 0} events folded, ${ev.summary_chars ?? 0} chars${tokBadge}`;
        textToSearch = body;
        break;
      }
      case 'degraded': {
        tag = 'DEGRADED';
        cat = 'system';
        rawT = ev.t ?? 0;
        body = `circuit breaker open after ${ev.consecutive_failures ?? 0} failures, cooling down ${ev.cooldown_s ?? 30}s`;
        textToSearch = body;
        break;
      }
      case 'backpressure': {
        tag = 'WAITED';
        cat = 'system';
        rawT = ev.t ?? 0;
        const waitS = (ev.waited_s ?? 0).toFixed(1);
        body = `feeder blocked ${waitS}s, queue full`;
        textToSearch = body;
        break;
      }
      case 'rate_limit_wait': {
        tag = 'THROTTLED';
        cat = 'system';
        rawT = ev.t ?? 0;
        const rateS = (ev.waited_s ?? 0).toFixed(1);
        body = `rate limiter held ${rateS}s`;
        textToSearch = body;
        break;
      }
      case 'error': {
        tag = 'ERROR';
        cat = 'system';
        rawT = ev.t ?? 0;
        body = escapeHtml(ev.error || 'pipeline error');
        textToSearch = body;
        break;
      }
      default:
        return null;
    }
    return { tag, cat, body, rawT, textToSearch };
  }

  function rowMatchesFilter(row, query) {
    const cat = row.dataset.category;
    const cost = row.dataset.cost;
    const txt = row.dataset.text || '';
    const matchesCat =
      currentFilter === 'all' ||
      (currentFilter === 'billed' ? cost === 'billed' : cat === currentFilter);
    const matchesQuery = !query || txt.includes(query);
    return matchesCat && matchesQuery;
  }

  function updateNoMatchPlaceholder(visibleCount) {
    const list = $('timelineFeed');
    const existing = $('noMatchPlaceholder');
    const hasRows = list.querySelectorAll('.feed-row').length > 0;
    if (hasRows && visibleCount === 0) {
      if (!existing) {
        const li = document.createElement('li');
        li.id = 'noMatchPlaceholder';
        li.className = 'timeline-empty';
        li.innerHTML = '<div>No matching events.</div><button type="button" class="btn btn-secondary btn-sm" id="btnResetFeedFilter">Clear filters</button>';
        list.appendChild(li);
        $('btnResetFeedFilter').onclick = () => {
          $('filterInput').value = '';
          document.querySelector('#filterChips .chip[data-filter="all"]').click();
        };
      }
    } else if (existing) {
      existing.remove();
    }
  }

  function applyFilter() {
    const q = $('filterInput').value.toLowerCase().trim();
    let visible = 0;
    document.querySelectorAll('.feed-row').forEach(row => {
      const show = rowMatchesFilter(row, q);
      row.style.display = show ? 'flex' : 'none';
      if (show) visible++;
    });
    updateNoMatchPlaceholder(visible);
  }

  function addEvent(ev) {
    if (ev.type === 'frame') return;

    const rowData = formatEventRow(ev);
    if (!rowData) return;

    const list = $('timelineFeed');
    const placeholder = $('emptyPlaceholder');
    if (placeholder) placeholder.remove();

    const cost = ev.cost === 'billed' ? 'billed' : 'free';
    if (cost === 'billed') {
      countBilled++;
      categoryCounts.billed++;
    } else {
      countFree++;
    }
    categoryCounts.all++;
    categoryCounts[rowData.cat] = (categoryCounts[rowData.cat] || 0) + 1;
    updateCounterDisplay();
    updateChipLabels();

    const timeStr = formatShortTime(rowData.rawT);

    if (ev.type === 'description' && ev.text) {
      const wasAtEnd = descIndex === descHistory.length - 1;
      descHistory.push({
        text: ev.text,
        timeStr,
        tokens: ev.tokens,
        latency_s: ev.latency_s,
        provider: ev.provider || activeProvider,
      });
      if (descHistory.length > 100) descHistory.shift();
      if (wasAtEnd || descIndex === -1) descIndex = descHistory.length - 1;
      renderCurrentDescription();
    }

    feedRecords.push({
      time: timeStr,
      t: rowData.rawT,
      type: ev.type,
      tag: rowData.tag,
      category: rowData.cat,
      cost,
      text: rowData.textToSearch,
      raw: ev,
    });
    if (feedRecords.length > 1000) feedRecords.shift();

    const li = document.createElement('li');
    const isLlm = ev.type === 'description';
    li.className = `feed-row ${cost === 'billed' ? 'row-billed' : 'row-free'}${isLlm ? ' row-llm' : ''}`;
    li.dataset.category = rowData.cat;
    li.dataset.cost = cost;
    li.dataset.text = `${timeStr} ${rowData.tag} ${rowData.textToSearch}`.toLowerCase();

    const detailJson = escapeHtml(JSON.stringify(ev, null, 2));
    li.innerHTML = `
      <span class="row-time">${timeStr}</span>
      <span class="row-tag tag-${rowData.tag.toLowerCase()}">${rowData.tag}</span>
      <div class="row-body">
        <div>${rowData.body}</div>
        <pre class="row-detail">${detailJson}</pre>
      </div>
      <button type="button" class="row-copy-btn" aria-label="Copy event text">Copy</button>
    `;

    li.addEventListener('click', e => {
      if (e.target.closest('.row-copy-btn')) return;
      li.classList.toggle('expanded');
    });

    li.querySelector('.row-copy-btn').addEventListener('click', e => {
      e.stopPropagation();
      if (navigator.clipboard) {
        navigator.clipboard.writeText(`[${timeStr}] ${rowData.tag}: ${rowData.textToSearch}`).catch(() => {});
      }
    });

    const q = $('filterInput').value.toLowerCase().trim();
    const show = rowMatchesFilter(li, q);
    li.style.display = show ? 'flex' : 'none';

    list.appendChild(li);

    const rows = list.querySelectorAll('.feed-row');
    if (rows.length > 400) {
      rows[0].remove();
    }

    if (autoScroll) {
      list.scrollTop = list.scrollHeight;
      $('btnJumpLatest').classList.remove('visible');
    } else {
      $('btnJumpLatest').classList.add('visible');
    }
  }

  function clearTimelineFeed(message) {
    countFree = 0;
    countBilled = 0;
    feedRecords = [];
    Object.keys(categoryCounts).forEach(k => { categoryCounts[k] = 0; });
    updateCounterDisplay();
    updateChipLabels();
    $('btnJumpLatest').classList.remove('visible');
    $('timelineFeed').innerHTML = `
      <li class="timeline-empty" id="emptyPlaceholder">
        ${EMPTY_SVG}
        <div>${escapeHtml(message || 'Feed cleared. Awaiting new events...')}</div>
      </li>`;
  }

  // Auto-scroll pause on manual scroll up
  $('timelineFeed').addEventListener('scroll', () => {
    const el = $('timelineFeed');
    const atBottom = (el.scrollHeight - el.scrollTop - el.clientHeight) <= 24;
    if (!atBottom && autoScroll) {
      autoScroll = false;
      $('btnAutoScroll').classList.remove('active');
      $('btnAutoScroll').setAttribute('aria-pressed', 'false');
    }
    if (atBottom) {
      $('btnJumpLatest').classList.remove('visible');
    }
  });

  $('btnJumpLatest').onclick = () => {
    const el = $('timelineFeed');
    autoScroll = true;
    $('btnAutoScroll').classList.add('active');
    $('btnAutoScroll').setAttribute('aria-pressed', 'true');
    el.scrollTop = el.scrollHeight;
    $('btnJumpLatest').classList.remove('visible');
  };

  $('btnAutoScroll').onclick = () => {
    autoScroll = !autoScroll;
    $('btnAutoScroll').classList.toggle('active', autoScroll);
    $('btnAutoScroll').setAttribute('aria-pressed', String(autoScroll));
    if (autoScroll) {
      const el = $('timelineFeed');
      el.scrollTop = el.scrollHeight;
      $('btnJumpLatest').classList.remove('visible');
    }
  };

  $('btnClearTimeline').onclick = () => clearTimelineFeed('Feed cleared. Awaiting new events...');
  $('filterInput').oninput = applyFilter;

  document.querySelectorAll('#filterChips .chip').forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll('#filterChips .chip').forEach(b => {
        b.classList.remove('active');
        b.setAttribute('aria-pressed', 'false');
      });
      btn.classList.add('active');
      btn.setAttribute('aria-pressed', 'true');
      currentFilter = btn.dataset.filter;
      applyFilter();
    };
  });

  // Export JSON / CSV
  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  $('btnExportJson').onclick = () => {
    if (feedRecords.length === 0) {
      showError('No events to export yet.');
      return;
    }
    downloadFile(`vigil-feed-${Date.now()}.json`, JSON.stringify(feedRecords, null, 2), 'application/json');
  };

  $('btnExportCsv').onclick = () => {
    if (feedRecords.length === 0) {
      showError('No events to export yet.');
      return;
    }
    const header = 'time,t,type,tag,category,cost,text\n';
    const rows = feedRecords.map(r => {
      const safeText = `"${String(r.text || '').replace(/"/g, '""')}"`;
      return `${r.time},${r.t},${r.type},${r.tag},${r.category},${r.cost},${safeText}`;
    });
    downloadFile(`vigil-feed-${Date.now()}.csv`, header + rows.join('\n'), 'text/csv');
  };

  // WebSocket connection
  function connect() {
    if (wsReconnectTimer) {
      clearTimeout(wsReconnectTimer);
      wsReconnectTimer = null;
    }
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      ws.close();
    }
    setWsState('reconnecting', 'CONNECTING');
    try {
      ws = new WebSocket(wsUrl());
    } catch (e) {
      setWsState('offline', 'OFFLINE');
      return;
    }

    ws.onopen = () => {
      setWsState('connected', 'WS LIVE');
      if (wsPingTimer) clearInterval(wsPingTimer);
      wsPingTimer = setInterval(() => {
        if (ws && ws.readyState === WebSocket.OPEN) ws.send('ping');
      }, 20000);
    };

    ws.onmessage = e => {
      let ev;
      try { ev = JSON.parse(e.data); } catch { return; }

      if (ev.type === 'frame') {
        applyGateFrame(ev);
      } else if (ev.type === 'started') {
        applyStatus(ev.status);
      } else if (ev.type === 'stopped') {
        applyStatus(ev.status);
      } else {
        if (ev.type === 'description' && ev.status) {
          applyStatus(ev.status);
          const m = ev.status.metrics || {};
          burnHistory.push({ t: ev.t ?? 0, tokens: ev.tokens_cum ?? m.tokens_total ?? 0 });
          if (burnHistory.length > 120) burnHistory.shift();
          healthHistory.push({ t: ev.t ?? 0, queue: ev.status.queue_depth ?? 0, latency: ev.latency_s ?? 0 });
          if (healthHistory.length > 120) healthHistory.shift();
          renderBurnChart();
          renderHealthChart();
        }
        if (ev.type === 'frame_kept') {
          filmstripHistory.push({
            t: ev.t ?? 0,
            ssim: ev.ssim ?? 0,
            reason: ev.reason || 'change',
            thumb_b64: ev.thumb_b64 || null,
          });
          if (filmstripHistory.length > 8) filmstripHistory.shift();
          renderFilmstrip();
        }
        addEvent(ev);
        if (ev.type === 'degraded') {
          $('statusPill').className = 'status-pill degraded';
          $('statusText').textContent = 'DEGRADED';
          showError(`Provider circuit breaker open (${ev.consecutive_failures ?? 0} failures).`);
        }
        if (ev.error) showError(ev.error);
      }
    };

    ws.onerror = () => {
      setWsState('offline', 'WS ERROR');
    };

    ws.onclose = () => {
      if (wsPingTimer) {
        clearInterval(wsPingTimer);
        wsPingTimer = null;
      }
      setWsState('reconnecting', 'RECONNECTING');
      wsReconnectTimer = setTimeout(connect, 1500);
    };
  }

  // Presets & URL input
  function syncActivePreset() {
    const val = $('url').value.trim();
    document.querySelectorAll('.preset-btn').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.url === val);
    });
  }

  document.querySelectorAll('.preset-btn').forEach(btn => {
    btn.onclick = () => {
      $('url').value = btn.dataset.url;
      syncActivePreset();
    };
  });

  $('url').addEventListener('input', syncActivePreset);
  $('url').addEventListener('keydown', e => {
    if (e.key === 'Enter' && !$('btnStart').disabled) {
      $('btnStart').click();
    }
  });

  $('btnClearUrl').onclick = () => {
    $('url').value = '';
    syncActivePreset();
    $('url').focus();
  };

  // File upload & drag-drop
  async function uploadVideoFile(file) {
    if (!file) return;
    $('btnUpload').disabled = true;
    const origText = $('btnUpload').innerHTML;
    $('btnUpload').textContent = 'Uploading...';
    try {
      const form = new FormData();
      form.append('file', file);
      const res = await fetch(apiUrl('/api/upload'), {
        method: 'POST',
        headers: authHeaders(),
        body: form,
      });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        showError(data.detail || data.error || 'Video upload failed.');
      } else {
        $('url').value = data.path;
        syncActivePreset();
      }
    } catch (err) {
      showError(`Upload failed: ${err}`);
    } finally {
      $('btnUpload').innerHTML = origText;
      $('btnUpload').disabled = isPipelineRunning;
      $('fileUpload').value = '';
    }
  }

  $('btnUpload').onclick = () => $('fileUpload').click();
  $('fileUpload').onchange = e => {
    if (e.target.files && e.target.files[0]) {
      uploadVideoFile(e.target.files[0]);
    }
  };

  const controlCard = $('controlCard');
  controlCard.addEventListener('dragover', e => {
    if (isPipelineRunning) return;
    e.preventDefault();
    controlCard.classList.add('drag-over');
  });
  controlCard.addEventListener('dragleave', () => controlCard.classList.remove('drag-over'));
  controlCard.addEventListener('drop', e => {
    controlCard.classList.remove('drag-over');
    if (isPipelineRunning) return;
    e.preventDefault();
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) uploadVideoFile(file);
  });

  // Dashboard views & navigation
  function switchView(viewName) {
    document.querySelectorAll('.nav-item').forEach(btn => {
      const active = btn.dataset.view === viewName;
      btn.classList.toggle('active', active);
      if (active) btn.setAttribute('aria-current', 'page');
      else btn.removeAttribute('aria-current');
    });
    document.querySelectorAll('.dashboard-view').forEach(sec => {
      const active = sec.id === `view-${viewName}`;
      sec.classList.toggle('active', active);
      sec.hidden = !active;
    });
    if (viewName === 'runs') loadServerRuns();
    if (viewName === 'telemetry') {
      renderBurnChart();
      renderHealthChart();
    }
    if (viewName === 'live') {
      resizeCanvas();
      renderAudioChart();
    }
  }

  document.querySelectorAll('.nav-item').forEach(btn => {
    btn.onclick = () => switchView(btn.dataset.view);
  });

  $('btnToggleSettings').onclick = () => {
    switchView('config');
    $('btnToggleSettings').setAttribute('aria-expanded', 'true');
  };

  // Kept-frame filmstrip
  function renderFilmstrip() {
    const list = $('filmstripList');
    if (!list) return;
    $('filmstripCount').textContent = `${filmstripHistory.length} keyframe${filmstripHistory.length === 1 ? '' : 's'}`;
    if (filmstripHistory.length === 0) {
      list.innerHTML = '<div class="filmstrip-empty">Kept keyframes appear here during active runs.</div>';
      return;
    }
    list.innerHTML = '';
    filmstripHistory.slice().reverse().forEach(item => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `filmstrip-item${item.reason === 'escalated' ? ' escalated' : ''}`;
      const timeStr = formatShortTime(item.t);
      const imgHtml = item.thumb_b64
        ? `<img class="filmstrip-thumb" src="data:image/jpeg;base64,${item.thumb_b64}" alt="Keyframe at ${timeStr}">`
        : `<div class="filmstrip-thumb"></div>`;
      btn.innerHTML = `${imgHtml}<div class="filmstrip-meta"><span>${timeStr}</span><span>${item.ssim.toFixed(2)}</span></div>`;
      btn.onclick = () => {
        $('filterInput').value = timeStr;
        applyFilter();
      };
      list.appendChild(btn);
    });
  }

  // Synchronized Audio RMS & VAD strip
  function renderAudioChart() {
    const c = $('audioChart');
    if (!c || !c.parentElement) return;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(200, c.parentElement.clientWidth);
    const h = 38;
    c.width = Math.floor(w * dpr);
    c.height = Math.floor(h * dpr);
    c.style.width = `${w}px`;
    c.style.height = `${h}px`;
    const actx = c.getContext('2d');
    if (!actx) return;
    actx.setTransform(dpr, 0, 0, dpr, 0, 0);
    actx.clearRect(0, 0, w, h);

    const padL = 30;
    const padR = 8;
    const plotW = Math.max(10, w - padL - padR);
    const threshY = h - Math.min(1, 0.08 / 0.25) * (h - 6) - 2;
    actx.strokeStyle = 'rgba(251, 191, 36, 0.45)';
    actx.setLineDash([3, 3]);
    actx.beginPath();
    actx.moveTo(padL, threshY);
    actx.lineTo(w - padR, threshY);
    actx.stroke();
    actx.setLineDash([]);

    if (audioHistory.length === 0) return;
    const barW = Math.max(2, plotW / MAX_SSIM_POINTS - 2);
    const step = plotW / (MAX_SSIM_POINTS - 1);
    const offset = MAX_SSIM_POINTS - audioHistory.length;
    audioHistory.forEach((pt, i) => {
      const x = padL + (offset + i) * step - barW / 2;
      const norm = Math.min(1, (pt.rms || 0) / 0.25);
      const barH = Math.max(2, norm * (h - 6));
      actx.fillStyle = pt.speech ? '#fbbf24' : 'rgba(148, 163, 184, 0.45)';
      actx.fillRect(x, h - barH - 2, barW, barH);
    });
  }

  // Telemetry burn-rate and health charts
  function renderBurnChart() {
    const c = $('burnChart');
    if (!c || !c.parentElement) return;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(200, c.parentElement.clientWidth);
    const h = 140;
    c.width = Math.floor(w * dpr);
    c.height = Math.floor(h * dpr);
    c.style.width = `${w}px`;
    c.style.height = `${h}px`;
    const bctx = c.getContext('2d');
    if (!bctx) return;
    bctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    bctx.clearRect(0, 0, w, h);
    if (burnHistory.length === 0) return;

    const maxTok = Math.max(100, ...burnHistory.map(p => p.tokens));
    $('burnSummary').textContent = `${burnHistory[burnHistory.length - 1].tokens.toLocaleString()} tokens`;
    bctx.strokeStyle = '#38bdf8';
    bctx.lineWidth = 2;
    bctx.beginPath();
    burnHistory.forEach((p, i) => {
      const x = 12 + (i / Math.max(1, burnHistory.length - 1)) * (w - 24);
      const y = h - 12 - (p.tokens / maxTok) * (h - 24);
      if (i === 0) bctx.moveTo(x, y);
      else bctx.lineTo(x, y);
    });
    bctx.stroke();
  }

  function renderHealthChart() {
    const c = $('healthChart');
    if (!c || !c.parentElement) return;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(200, c.parentElement.clientWidth);
    const h = 140;
    c.width = Math.floor(w * dpr);
    c.height = Math.floor(h * dpr);
    c.style.width = `${w}px`;
    c.style.height = `${h}px`;
    const hctx = c.getContext('2d');
    if (!hctx) return;
    hctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    hctx.clearRect(0, 0, w, h);
    if (healthHistory.length === 0) return;

    $('healthSummary').textContent = `${healthHistory.length} samples`;
    const maxLat = Math.max(1, ...healthHistory.map(p => p.latency));
    hctx.strokeStyle = '#34d399';
    hctx.lineWidth = 2;
    hctx.beginPath();
    healthHistory.forEach((p, i) => {
      const x = 12 + (i / Math.max(1, healthHistory.length - 1)) * (w - 24);
      const y = h - 12 - (p.latency / maxLat) * (h - 24);
      if (i === 0) hctx.moveTo(x, y);
      else hctx.lineTo(x, y);
    });
    hctx.stroke();
  }

  // Server run history browser
  async function loadServerRuns() {
    const tbody = $('runsTableBody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="8" class="runs-empty">Loading server runs...</td></tr>';
    try {
      const res = await fetch(apiUrl('/api/runs'), { headers: authHeaders() });
      const data = await res.json();
      const runs = data.runs || [];
      if (runs.length === 0) {
        tbody.innerHTML = '<tr><td colspan="8" class="runs-empty">No completed runs in logs/ yet.</td></tr>';
        return;
      }
      tbody.innerHTML = runs.map(r => {
        const cfg = r.config || {};
        const met = r.metrics || {};
        const gate = r.gate || {};
        const retPct = ((gate.frame_retention || 0) * 100).toFixed(1);
        const mode = cfg.memory_bounded === false ? 'unbounded' : 'bounded';
        const p95 = met.p95_latency_s ? `${Number(met.p95_latency_s).toFixed(2)}s` : '—';
        const csvCell = r.has_csv
          ? `<a class="btn btn-secondary btn-sm" href="${apiUrl('/api/runs/' + encodeURIComponent(r.run_id) + '/csv')}" download>CSV</a>`
          : '—';
        return `<tr>
          <td>${escapeHtml(r.run_id)}</td>
          <td>${escapeHtml(cfg.provider || 'mock')}</td>
          <td>${mode}</td>
          <td>${retPct}%</td>
          <td>${(met.tokens_total || 0).toLocaleString()}</td>
          <td>${p95}</td>
          <td>${met.errors || 0}</td>
          <td>${csvCell}</td>
        </tr>`;
      }).join('');
    } catch (err) {
      tbody.innerHTML = `<tr><td colspan="8" class="runs-empty">Failed to load runs: ${escapeHtml(err.message || err)}</td></tr>`;
    }
  }

  if ($('btnRefreshRuns')) $('btnRefreshRuns').onclick = loadServerRuns;

  // 2x2 Camera grid toggle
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
      if (!$('btnStart').disabled) $('btnStart').click();
    };
  });

  $('provider').onchange = e => {
    $('geminiKeyGroup').style.display = e.target.value === 'gemini' ? 'flex' : 'none';
    if (!isPipelineRunning) {
      $('mockBadge').classList.toggle('active', e.target.value === 'mock');
    }
  };

  $('btnToggleKey').onclick = () => {
    const inp = $('geminiKey');
    inp.type = inp.type === 'password' ? 'text' : 'password';
  };

  $('tau').oninput = e => {
    baselineTau = parseFloat(e.target.value);
    $('tauVal').textContent = baselineTau.toFixed(2);
    renderChart();
  };

  // Backend URL modal
  $('btnBackendSettings').onclick = () => {
    const modal = $('backendModal');
    const isOpen = modal.classList.toggle('open');
    $('btnBackendSettings').setAttribute('aria-expanded', String(isOpen));
    if (isOpen) {
      $('backendUrlInput').value = getBackendUrl();
      $('apiTokenInput').value = getApiToken();
      $('backendTestStatus').textContent = '';
      $('backendTestStatus').className = 'backend-test-status';
      $('backendUrlInput').focus();
    }
  };

  $('btnTestBackend').onclick = async () => {
    const raw = $('backendUrlInput').value.trim().replace(/\/$/, '');
    const testUrl = raw ? `${raw}/api/status` : '/api/status';
    const tok = $('apiTokenInput').value.trim();
    const hdrs = tok ? { Authorization: `Bearer ${tok}` } : {};
    const statusEl = $('backendTestStatus');
    statusEl.className = 'backend-test-status';
    statusEl.textContent = 'Testing connection...';
    const t0 = performance.now();
    try {
      const res = await fetch(testUrl, { headers: hdrs });
      const ms = Math.round(performance.now() - t0);
      if (res.ok) {
        statusEl.className = 'backend-test-status ok';
        statusEl.textContent = `Connected (HTTP ${res.status}, ${ms}ms)`;
      } else {
        statusEl.className = 'backend-test-status err';
        statusEl.textContent = `HTTP ${res.status} (${ms}ms)`;
      }
    } catch (err) {
      statusEl.className = 'backend-test-status err';
      statusEl.textContent = `Connection failed: ${err.message || err}`;
    }
  };

  $('btnSaveBackend').onclick = () => {
    const val = $('backendUrlInput').value.trim().replace(/\/$/, '');
    const tok = $('apiTokenInput').value.trim();
    if (val) localStorage.setItem('vigil_backend_url', val);
    else localStorage.removeItem('vigil_backend_url');
    if (tok) sessionStorage.setItem('vigil_api_token', tok);
    else sessionStorage.removeItem('vigil_api_token');
    $('backendModal').classList.remove('open');
    $('btnBackendSettings').setAttribute('aria-expanded', 'false');
    connect();
    fetch(apiUrl('/api/status'), { headers: authHeaders() }).then(r => r.json()).then(s => applyStatus(s)).catch(() => {});
  };

  $('btnResetBackend').onclick = () => {
    localStorage.removeItem('vigil_backend_url');
    sessionStorage.removeItem('vigil_api_token');
    $('backendUrlInput').value = '';
    $('apiTokenInput').value = '';
    $('backendModal').classList.remove('open');
    $('btnBackendSettings').setAttribute('aria-expanded', 'false');
    connect();
    fetch(apiUrl('/api/status'), { headers: authHeaders() }).then(r => r.json()).then(s => applyStatus(s)).catch(() => {});
  };

  // Start & Stop actions
  $('btnStart').onclick = async () => {
    const url = $('url').value.trim();
    if (!url) {
      showError('Please enter a valid video URL or file path.');
      return;
    }

    $('btnStart').disabled = true;
    try {
      const res = await fetch(apiUrl('/api/start'), {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          url,
          tau: parseFloat($('tau').value),
          adaptive: $('adaptive').checked,
          escalation: $('esc').checked,
          audio: $('audioCapture').checked,
          gate: $('gate').checked,
          bounded: $('bounded').checked,
          provider: $('provider').value,
          run_id: $('runIdInput').value.trim() || undefined,
          emit_thumbnails: $('emitThumbnails').checked,
          api_key: $('geminiKey').value.trim() || undefined
        })
      });
      const data = await res.json();
      if (!res.ok) {
        showError(data.error || 'Failed to start stream.');
        $('btnStart').disabled = false;
      } else {
        resetRunVisuals();
        applyStatus(data.status, data.run_id);
      }
    } catch (e) {
      showError(String(e));
      $('btnStart').disabled = false;
    }
  };

  $('btnStop').onclick = async () => {
    try {
      const res = await fetch(apiUrl('/api/stop'), { method: 'POST', headers: authHeaders() });
      const data = await res.json();
      applyStatus(data.status);
    } catch (e) {
      showError(String(e));
    }
  };

  // Keyboard shortcuts
  document.addEventListener('keydown', e => {
    const activeTag = document.activeElement ? document.activeElement.tagName : '';
    const isTyping = activeTag === 'INPUT' || activeTag === 'TEXTAREA' || activeTag === 'SELECT';

    if (e.key === '/' && !isTyping) {
      e.preventDefault();
      $('filterInput').focus();
    } else if (e.key === 'Escape') {
      if (document.activeElement === $('filterInput') && $('filterInput').value) {
        $('filterInput').value = '';
        applyFilter();
      } else if ($('backendModal').classList.contains('open')) {
        $('backendModal').classList.remove('open');
        $('btnBackendSettings').setAttribute('aria-expanded', 'false');
      }
    } else if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      if (isPipelineRunning && !$('btnStop').disabled) $('btnStop').click();
      else if (!isPipelineRunning && !$('btnStart').disabled) $('btnStart').click();
    }
  });

  // Init
  syncActivePreset();
  syncAudioDependency();
  $('mockBadge').classList.toggle('active', $('provider').value === 'mock');
  fetch(apiUrl('/api/pricing')).then(r => r.json()).then(p => {
    const g = p['gemini-2.5-flash'] || p.default || {};
    pricingConfig = {
      input_per_million: Number(g.input_per_million ?? 0.075),
      output_per_million: Number(g.output_per_million ?? 0.30),
      usd_to_inr: Number(p.usd_to_inr ?? 86.0),
    };
  }).catch(() => {});
  connect();
  fetch(apiUrl('/api/status'), { headers: authHeaders() }).then(r => r.json()).then(s => applyStatus(s)).catch(() => {});
})();
