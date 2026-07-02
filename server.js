// server.js
// Node dashboard for the YOLO26s asnn person detector.
//
// Responsibilities:
//  - Serve the dashboard UI (public/)
//  - Spawn/stop yolo26_rtsp.py with the library/model/source/params chosen
//    on the dashboard (POST /api/start, /api/stop)
//  - Proxy the Python script's local-only ffmpeg MJPEG server (started with
//    --mjpeg-port) out to any number of browser tabs at GET /live/stream.mjpg
//  - Tail person_live.json and stream it + the child's stdout/stderr to the
//    browser over Socket.IO
//  - Serve the finished/growing output.mp4 for download
//
// Run:  cd server && npm install && node server.js
// Then open http://<board-ip>:8080

'use strict';

const path = require('path');
const fs = require('fs');
const http = require('http');
const os = require('os');
const { spawn } = require('child_process');

const express = require('express');
const multer = require('multer');
const { Server: SocketIOServer } = require('socket.io');

// ── Config (env-overridable) ────────────────────────────────────────────────
const DASHBOARD_PORT = parseInt(process.env.DASHBOARD_PORT || '8080', 10);
const MJPEG_PORT = parseInt(process.env.MJPEG_PORT || '8090', 10);
const MJPEG_HOST = process.env.MJPEG_HOST || '127.0.0.1';
const PYTHON_BIN = process.env.PYTHON_BIN || 'python3';
const SCRIPT_PATH = process.env.SCRIPT_PATH || path.join(__dirname, '..', 'yolo26_rtsp.py');
const WORK_DIR = process.env.WORK_DIR || path.join(__dirname, 'data');
const UPLOAD_DIR = path.join(__dirname, 'uploads');
// Static model store: MODELS_DIR/<name>/<name>.nb + MODELS_DIR/<name>/libnn_<name>.so
// e.g. MODELS_DIR/krish/krish.nb + MODELS_DIR/krish/libnn_krish.so
const MODELS_DIR = process.env.MODELS_DIR || path.join(__dirname, 'models');
const OUTPUT_VIDEO = path.join(WORK_DIR, 'output.mp4');
const LIVE_JSON = path.join(WORK_DIR, 'person_live.json');

for (const dir of [WORK_DIR, UPLOAD_DIR, MODELS_DIR]) {
  fs.mkdirSync(dir, { recursive: true });
}

// ── App / server / sockets ───────────────────────────────────────────────────
const app = express();
const server = http.createServer(app);
const io = new SocketIOServer(server, { cors: { origin: '*' } });

app.use(express.json());
app.use(express.static(path.join(__dirname, 'public')));

const upload = multer({ dest: UPLOAD_DIR });
// Model uploads go straight into MODELS_DIR/<tmp>, then get renamed/moved
// into MODELS_DIR/<name>/ once we know the chosen model name (see route).
const modelUpload = multer({ dest: UPLOAD_DIR });

// ── Model directory scanning ────────────────────────────────────────────────
// Every subdirectory of MODELS_DIR is treated as one selectable model.
// Inside it we look for exactly one *.nb file and one *.so file (by
// convention <name>.nb + libnn_<name>.so, but we just take whichever .nb /
// .so we find so hand-placed folders work too).
function scanModels() {
  let entries;
  try {
    entries = fs.readdirSync(MODELS_DIR, { withFileTypes: true });
  } catch {
    return [];
  }
  const models = [];
  for (const ent of entries) {
    if (!ent.isDirectory()) continue;
    const dir = path.join(MODELS_DIR, ent.name);
    let files;
    try {
      files = fs.readdirSync(dir);
    } catch {
      continue;
    }
    const nb = files.find((f) => f.toLowerCase().endsWith('.nb'));
    const so = files.find((f) => f.toLowerCase().endsWith('.so'));
    if (!nb || !so) continue; // incomplete pair — skip, don't crash the list
    models.push({
      name: ent.name,
      model: path.join(dir, nb),
      library: path.join(dir, so),
      nbFile: nb,
      soFile: so,
    });
  }
  models.sort((a, b) => a.name.localeCompare(b.name));
  return models;
}

function getModelByName(name) {
  return scanModels().find((m) => m.name === name) || null;
}

// ── Detector process state ──────────────────────────────────────────────────
let child = null;
let childArgsUsed = null;
let childStartedAt = null;

function isRunning() {
  return child !== null && !child.killed;
}

function broadcastLog(line) {
  io.emit('log', { t: Date.now(), line });
}

function buildArgs(opts, resolved) {
  const args = [
    SCRIPT_PATH,
    '--library', resolved.library,
    '--model', resolved.model,
    '--source', opts.source,
    '--conf', String(opts.conf ?? 0.26),
    '--nms', String(opts.nms ?? 0.56),
    '--record-fps', String(opts.recordFps ?? 15),
    '--output', OUTPUT_VIDEO,
    '--live-json', LIVE_JSON,
    '--mjpeg-port', String(MJPEG_PORT),
    '--mjpeg-host', MJPEG_HOST,
    '--transport', opts.transport === 'udp' ? 'udp' : 'tcp',
    '--level', String(opts.level ?? '0'),
  ];
  if (opts.loop) args.push('--loop');
  if (opts.swapHeads) args.push('--swap-heads');
  if (opts.noSharpen) args.push('--no-sharpen');
  if (opts.noDenoise) args.push('--no-denoise');
  if (opts.noRecord) args.push('--no-record');
  if (opts.imageSeconds) args.push('--image-seconds', String(opts.imageSeconds));
  return args;
}

function startDetector(opts) {
  if (isRunning()) {
    throw new Error('detector already running — stop it first');
  }
  if (!opts.modelName) {
    throw new Error('pick a model from the dropdown (or upload one)');
  }
  const picked = getModelByName(opts.modelName);
  if (!picked) {
    throw new Error('model "' + opts.modelName + '" not found in ' + MODELS_DIR);
  }
  if (!opts.source) {
    throw new Error('source (RTSP URL or video path) is required');
  }

  const args = buildArgs(opts, picked);
  broadcastLog('$ ' + PYTHON_BIN + ' ' + args.join(' '));

  child = spawn(PYTHON_BIN, args, { cwd: WORK_DIR });
  childArgsUsed = { ...opts, resolvedLibrary: picked.library, resolvedModel: picked.model };
  childStartedAt = Date.now();

  child.stdout.setEncoding('utf8');
  child.stderr.setEncoding('utf8');
  child.stdout.on('data', (chunk) => chunk.split(/\r?\n/).forEach((l) => l && broadcastLog(l)));
  child.stderr.on('data', (chunk) => chunk.split(/\r?\n/).forEach((l) => l && broadcastLog(l)));

  child.on('exit', (code, signal) => {
    broadcastLog(`[process exited] code=${code} signal=${signal}`);
    child = null;
    childStartedAt = null;
    io.emit('state', getState());
  });
  child.on('error', (err) => {
    broadcastLog('[spawn error] ' + err.message);
  });

  io.emit('state', getState());
}

function stopDetector() {
  if (!isRunning()) return;
  // SIGTERM: the python script converts this into a clean KeyboardInterrupt
  // exit, finalizing output.mp4 and stopping ffmpeg cleanly.
  child.kill('SIGTERM');
  setTimeout(() => {
    if (isRunning()) child.kill('SIGKILL');
  }, 6000);
}

function getState() {
  return {
    running: isRunning(),
    startedAt: childStartedAt,
    args: childArgsUsed,
    mjpegUrl: `/live/stream.mjpg`,
    outputVideoAvailable: fs.existsSync(OUTPUT_VIDEO),
  };
}

// ── person_live.json tail → socket.io ───────────────────────────────────────
let lastStatsMtime = 0;
setInterval(() => {
  fs.stat(LIVE_JSON, (err, stat) => {
    if (err) return;
    if (stat.mtimeMs === lastStatsMtime) return;
    lastStatsMtime = stat.mtimeMs;
    fs.readFile(LIVE_JSON, 'utf8', (err2, data) => {
      if (err2) return;
      try {
        io.emit('stats', JSON.parse(data));
      } catch {
        /* mid-write, ignore, next tick will catch it */
      }
    });
  });
}, 400);

// ── MJPEG proxy: one upstream connection to Python's ffmpeg http server,
//    fanned out to N browser clients ─────────────────────────────────────────
//
// ffmpeg's built-in "-listen 1" http server is single-client. We connect to
// it once, split the multipart stream on JPEG SOI/EOI markers, keep the
// latest full frame, and re-serve a fresh multipart/x-mixed-replace stream
// to every browser that hits /live/stream.mjpg — decoupled from however
// many tabs are open.

const SOI = Buffer.from([0xff, 0xd8]);
const EOI = Buffer.from([0xff, 0xd9]);

class MjpegHub {
  constructor(host, port) {
    this.host = host;
    this.port = port;
    this.clients = new Set();
    this.buf = Buffer.alloc(0);
    this.connected = false;
    this.reconnectDelay = 1000;
    this._connect();
  }

  _connect() {
    const req = http.get({ host: this.host, port: this.port, path: '/stream.mjpg', timeout: 4000 }, (res) => {
      this.connected = true;
      this.reconnectDelay = 1000;
      broadcastLog('[mjpeg] connected to upstream ffmpeg stream');
      res.on('data', (chunk) => this._onData(chunk));
      res.on('end', () => this._onDisconnect());
      res.on('error', () => this._onDisconnect());
    });
    req.on('error', () => this._onDisconnect());
    req.on('timeout', () => req.destroy());
  }

  _onDisconnect() {
    if (this.connected) broadcastLog('[mjpeg] upstream disconnected, retrying…');
    this.connected = false;
    this.buf = Buffer.alloc(0);
    setTimeout(() => this._connect(), this.reconnectDelay);
    this.reconnectDelay = Math.min(this.reconnectDelay * 1.5, 8000);
  }

  _onData(chunk) {
    this.buf = this.buf.length ? Buffer.concat([this.buf, chunk]) : chunk;
    // Extract every complete JPEG frame currently buffered.
    for (;;) {
      const start = this.buf.indexOf(SOI);
      if (start === -1) {
        this.buf = Buffer.alloc(0);
        break;
      }
      const end = this.buf.indexOf(EOI, start + 2);
      if (end === -1) {
        if (start > 0) this.buf = this.buf.slice(start);
        break;
      }
      const frame = this.buf.slice(start, end + 2);
      this.buf = this.buf.slice(end + 2);
      this._publish(frame);
    }
  }

  _publish(frame) {
    for (const res of this.clients) {
      res.write(
        `--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ${frame.length}\r\n\r\n`
      );
      res.write(frame);
      res.write('\r\n');
    }
  }

  addClient(res) {
    res.writeHead(200, {
      'Content-Type': 'multipart/x-mixed-replace; boundary=frame',
      'Cache-Control': 'no-cache, no-store, must-revalidate, max-age=0',
      Pragma: 'no-cache',
      Connection: 'close',
    });
    this.clients.add(res);
    res.on('close', () => this.clients.delete(res));
  }
}

const mjpegHub = new MjpegHub(MJPEG_HOST, MJPEG_PORT);

app.get('/live/stream.mjpg', (req, res) => {
  mjpegHub.addClient(res);
});

// ── API routes ───────────────────────────────────────────────────────────────

app.get('/api/state', (req, res) => res.json(getState()));

app.get('/api/stats', (req, res) => {
  fs.readFile(LIVE_JSON, 'utf8', (err, data) => {
    if (err) return res.json(null);
    try {
      res.json(JSON.parse(data));
    } catch {
      res.json(null);
    }
  });
});

app.get('/api/models', (req, res) => {
  res.json(scanModels());
});

// Uploads a new model: multipart fields "nb" and "so", plus a "name" field.
// Files land in MODELS_DIR/<name>/<name>.nb and MODELS_DIR/<name>/libnn_<name>.so,
// matching the existing on-disk convention (e.g. models/krish/krish.nb +
// models/krish/libnn_krish.so), so it shows up in the dropdown immediately.
app.post(
  '/api/upload-model',
  modelUpload.fields([{ name: 'nb', maxCount: 1 }, { name: 'so', maxCount: 1 }]),
  (req, res) => {
    const rawName = (req.body.name || '').trim();
    const cleanup = () => {
      for (const f of [req.files?.nb?.[0], req.files?.so?.[0]]) {
        if (f) fs.unlink(f.path, () => {});
      }
    };

    if (!rawName || !/^[a-zA-Z0-9_-]+$/.test(rawName)) {
      cleanup();
      return res.status(400).json({ error: 'model name must be alphanumeric (letters, digits, _ or -)' });
    }
    const nbFile = req.files?.nb?.[0];
    const soFile = req.files?.so?.[0];
    if (!nbFile || !soFile) {
      cleanup();
      return res.status(400).json({ error: 'both a .nb file and a .so file are required' });
    }
    if (!nbFile.originalname.toLowerCase().endsWith('.nb')) {
      cleanup();
      return res.status(400).json({ error: 'the "nb" file must have a .nb extension' });
    }
    if (!soFile.originalname.toLowerCase().endsWith('.so')) {
      cleanup();
      return res.status(400).json({ error: 'the "so" file must have a .so extension' });
    }

    const destDir = path.join(MODELS_DIR, rawName);
    if (fs.existsSync(destDir)) {
      cleanup();
      return res.status(409).json({ error: 'a model named "' + rawName + '" already exists' });
    }

    try {
      fs.mkdirSync(destDir, { recursive: true });
      fs.renameSync(nbFile.path, path.join(destDir, rawName + '.nb'));
      fs.renameSync(soFile.path, path.join(destDir, 'libnn_' + rawName + '.so'));
    } catch (err) {
      cleanup();
      return res.status(500).json({ error: 'failed to save model: ' + err.message });
    }

    broadcastLog('[models] added "' + rawName + '" -> ' + destDir);
    res.json({ ok: true, model: getModelByName(rawName) });
  }
);

app.post('/api/upload-video', upload.single('video'), (req, res) => {
  if (!req.file) return res.status(400).json({ error: 'no file received' });
  res.json({ path: req.file.path, originalName: req.file.originalname });
});

app.post('/api/start', (req, res) => {
  try {
    startDetector(req.body || {});
    res.json({ ok: true, state: getState() });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/stop', (req, res) => {
  stopDetector();
  res.json({ ok: true });
});

app.get('/download/output.mp4', (req, res) => {
  if (!fs.existsSync(OUTPUT_VIDEO)) return res.status(404).send('no recording yet');
  res.download(OUTPUT_VIDEO, 'output.mp4');
});

// ── Socket.IO: send current state/stats immediately on connect ─────────────
io.on('connection', (socket) => {
  socket.emit('state', getState());
  fs.readFile(LIVE_JSON, 'utf8', (err, data) => {
    if (!err) {
      try {
        socket.emit('stats', JSON.parse(data));
      } catch {
        /* ignore */
      }
    }
  });
});

// ── Shutdown ─────────────────────────────────────────────────────────────────
process.on('SIGINT', () => {
  stopDetector();
  process.exit(0);
});
process.on('SIGTERM', () => {
  stopDetector();
  process.exit(0);
});

server.listen(DASHBOARD_PORT, () => {
  const nets = os.networkInterfaces();
  const ips = Object.values(nets)
    .flat()
    .filter((n) => n && n.family === 'IPv4' && !n.internal)
    .map((n) => n.address);
  console.log(`Dashboard listening on:`);
  console.log(`  http://localhost:${DASHBOARD_PORT}`);
  ips.forEach((ip) => console.log(`  http://${ip}:${DASHBOARD_PORT}`));
  console.log(`Detector script: ${SCRIPT_PATH}`);
  console.log(`MJPEG upstream expected at: http://${MJPEG_HOST}:${MJPEG_PORT}/stream.mjpg`);
});
