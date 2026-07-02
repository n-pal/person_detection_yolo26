// public/app.js
(() => {
  const $ = (id) => document.getElementById(id);
  const socket = io();

  // ── source-type segmented control ─────────────────────────────────────
  let sourceType = 'rtsp';
  const sourceSeg = $('sourceSeg');
  sourceSeg.addEventListener('click', (e) => {
    const btn = e.target.closest('button');
    if (!btn) return;
    sourceType = btn.dataset.val;
    [...sourceSeg.children].forEach((b) => b.classList.toggle('active', b === btn));
    $('srcRtsp').style.display = sourceType === 'rtsp' ? '' : 'none';
    $('srcFile').style.display = sourceType === 'file' ? '' : 'none';
    $('srcUpload').style.display = sourceType === 'upload' ? '' : 'none';
  });

  let transport = 'tcp';
  const transportSeg = $('transportSeg');
  transportSeg.addEventListener('click', (e) => {
    const btn = e.target.closest('button');
    if (!btn) return;
    transport = btn.dataset.val;
    [...transportSeg.children].forEach((b) => b.classList.toggle('active', b === btn));
  });

  // ── video upload ─────────────────────────────────────────────────────
  let uploadedPath = null;
  $('uploadInput').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    $('uploadStatus').textContent = 'Uploading ' + file.name + '…';
    const fd = new FormData();
    fd.append('video', file);
    try {
      const r = await fetch('/api/upload-video', { method: 'POST', body: fd });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || 'upload failed');
      uploadedPath = j.path;
      $('uploadStatus').textContent = '✓ Uploaded: ' + j.originalName;
    } catch (err) {
      $('uploadStatus').textContent = 'Upload failed: ' + err.message;
      uploadedPath = null;
    }
  });

  // ── models dropdown ──────────────────────────────────────────────────
  const modelSelect = $('modelSelect');

  async function loadModels(selectName) {
    try {
      const r = await fetch('/api/models');
      const models = await r.json();
      modelSelect.innerHTML = '';
      if (!models.length) {
        modelSelect.innerHTML = '<option value="">— no models found in models/ —</option>';
        return;
      }
      for (const m of models) {
        const opt = document.createElement('option');
        opt.value = m.name;
        opt.textContent = `${m.name}  (${m.nbFile}, ${m.soFile})`;
        modelSelect.appendChild(opt);
      }
      if (selectName) modelSelect.value = selectName;
    } catch {
      modelSelect.innerHTML = '<option value="">— failed to load models —</option>';
    }
  }
  loadModels();

  $('toggleAddModel').addEventListener('click', () => {
    const box = $('addModelBox');
    box.style.display = box.style.display === 'none' ? 'block' : 'none';
  });

  $('uploadModelBtn').addEventListener('click', async () => {
    const name = $('newModelName').value.trim();
    const nbFile = $('newModelNb').files[0];
    const soFile = $('newModelSo').files[0];
    const statusEl = $('modelUploadStatus');

    if (!name) return (statusEl.textContent = 'Enter a model name.');
    if (!nbFile || !soFile) return (statusEl.textContent = 'Choose both a .nb and a .so file.');

    statusEl.textContent = 'Uploading…';
    const fd = new FormData();
    fd.append('name', name);
    fd.append('nb', nbFile);
    fd.append('so', soFile);
    try {
      const r = await fetch('/api/upload-model', { method: 'POST', body: fd });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || 'upload failed');
      statusEl.textContent = '✓ Added "' + name + '"';
      $('newModelName').value = '';
      $('newModelNb').value = '';
      $('newModelSo').value = '';
      await loadModels(name);
      $('addModelBox').style.display = 'none';
    } catch (err) {
      statusEl.textContent = 'Failed: ' + err.message;
    }
  });

  // ── error box ────────────────────────────────────────────────────────
  function showError(msg) {
    const box = $('errBox');
    box.textContent = msg;
    box.classList.toggle('show', !!msg);
  }

  // ── start / stop ─────────────────────────────────────────────────────
  $('startBtn').addEventListener('click', async () => {
    showError('');
    let source = '';
    if (sourceType === 'rtsp') source = $('rtspUrl').value.trim();
    else if (sourceType === 'file') source = $('filePath').value.trim();
    else if (sourceType === 'upload') source = uploadedPath || '';

    if (!source) {
      showError(
        sourceType === 'upload'
          ? 'Upload a video file first.'
          : 'Enter a source (' + (sourceType === 'rtsp' ? 'RTSP URL' : 'video path') + ').'
      );
      return;
    }
    if (!modelSelect.value) {
      showError('Pick a model from the dropdown (or add one first).');
      return;
    }

    const body = {
      source,
      modelName: modelSelect.value,
      conf: parseFloat($('conf').value) || 0.26,
      nms: parseFloat($('nms').value) || 0.56,
      recordFps: parseFloat($('recordFps').value) || 15,
      level: $('level').value,
      transport,
      loop: (sourceType === 'file' ? $('loopFile').checked : $('loopUpload').checked),
      swapHeads: $('swapHeads').checked,
      noSharpen: $('noSharpen').checked,
      noDenoise: $('noDenoise').checked,
      noRecord: $('noRecord').checked,
    };

    $('startBtn').disabled = true;
    try {
      const r = await fetch('/api/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const j = await r.json();
      if (!r.ok || !j.ok) throw new Error(j.error || 'failed to start');
    } catch (err) {
      showError(err.message);
      $('startBtn').disabled = false;
    }
  });

  $('stopBtn').addEventListener('click', async () => {
    $('stopBtn').disabled = true;
    await fetch('/api/stop', { method: 'POST' });
  });

  // ── live feed <img> — reload only when we transition into "running" ────
  function setFeedRunning(running) {
    const img = $('feedImg');
    const empty = $('feedEmpty');
    if (running) {
      img.src = '/live/stream.mjpg?_=' + Date.now();
      img.style.display = 'block';
      empty.style.display = 'none';
    } else {
      img.removeAttribute('src');
      img.style.display = 'none';
      empty.style.display = 'block';
    }
  }

  function applyState(state) {
    const pill = $('statusPill');
    const text = $('statusText');
    pill.classList.toggle('live', !!state.running);
    text.textContent = state.running ? 'Live' : 'Idle';
    $('startBtn').disabled = !!state.running;
    $('stopBtn').disabled = !state.running;
    $('recBadge').classList.toggle('on', !!state.running && !(state.args && state.args.noRecord));
    $('dlLink').style.display = state.outputVideoAvailable ? 'inline-flex' : 'none';
    setFeedRunning(!!state.running);
  }

  // ── stats panel ──────────────────────────────────────────────────────
  function applyStats(stats) {
    if (!stats) return;
    $('statPersons').textContent = stats.person_count ?? 0;
    $('statScene').textContent = stats.scene_condition ?? '—';
    $('statConf').textContent = stats.conf_threshold != null ? stats.conf_threshold.toFixed(2) : '—';
    $('statUpdated').textContent = stats.updated_local ? stats.updated_local.split(' ')[1] : '—';
    const cam = stats.cameras && stats.cameras[0];
    $('feedRes').textContent = cam ? `${cam.frame_width}×${cam.frame_height}` : '';
  }

  // ── log console ──────────────────────────────────────────────────────
  const consoleEl = $('console');
  const LOOKS_LIKE_ERROR = /error|exception|traceback|failed/i;
  function appendLog(line) {
    const div = document.createElement('div');
    div.className = 'l' + (LOOKS_LIKE_ERROR.test(line) ? ' err' : '');
    div.textContent = line;
    consoleEl.appendChild(div);
    while (consoleEl.children.length > 500) consoleEl.removeChild(consoleEl.firstChild);
    consoleEl.scrollTop = consoleEl.scrollHeight;
  }

  socket.on('state', applyState);
  socket.on('stats', applyStats);
  socket.on('log', (evt) => appendLog(evt.line));

  // Poll state once on load as a fallback in case the first socket 'state'
  // event races the initial render.
  fetch('/api/state').then((r) => r.json()).then(applyState).catch(() => {});
})();
