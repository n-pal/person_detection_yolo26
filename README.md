# YOLO26s Detector — Node Dashboard

Controls `yolo26_rtsp.py` from a web dashboard and shows the live annotated
feed at `http://<board-ip>:8080`.

# Run the server using the below command

```bash
SCRIPT_PATH=/home/electron/yolo26/yolo26_rtsp.py node server.js
```

## How it fits together

```
Browser  ──HTTP/WebSocket──▶  Node (server/server.js, port 8080)
                                 │  spawns / kills
                                 ▼
                          yolo26_rtsp.py  (--library .so, --model .nb, --source ...)
                                 │
                    ┌────────────┼───────────────────┐
                    ▼            ▼                    ▼
            output.mp4    person_live.json     ffmpeg MJPEG server
        (fragmented,     (atomic write,        (127.0.0.1:8090,
         downloadable     tailed by Node        one consumer)
         mid-run)         every 400ms)                │
                                                        ▼
                                          Node proxies + fans out to
                                          every browser tab at
                                          GET /live/stream.mjpg
```

Detection boxes and the HUD (fps, brightness, person count) are drawn by
`draw_overlay`/`draw_hud` in the Python script itself and are already baked
into both `output.mp4` and the live MJPEG feed — the dashboard doesn't
re-draw anything, it just displays what Python produced.

`yolo26_rtsp.py` is your original script with one addition: a
`MjpegBroadcaster` class and a `--mjpeg-port` flag. When set (the dashboard
always sets it), the script duplicates each annotated frame to a second,
lightweight ffmpeg process that serves it as MJPEG over HTTP on
`127.0.0.1:8090`. Everything else — inference, NMS, brightness pipeline,
`output.mp4` recording, `person_live.json` — is untouched.

## Setup

Requires: Node.js 18+, `ffmpeg` on PATH, and the existing Python
environment with `asnn`, `opencv-python`, `numpy` already working (same as
before — this doesn't change your Python dependencies).

```bash
cd yolo26-dashboard/server
npm install
node server.js
```

Then open `http://<board-ip>:8080` from any browser on the same network.

By default the server looks for `yolo26_rtsp.py` one directory up
(`../yolo26_rtsp.py` relative to `server/`), and runs Python as `python3`.
Override with env vars if needed:

```bash
PYTHON_BIN=/usr/bin/python3 \
SCRIPT_PATH=/opt/detector/yolo26_rtsp.py \
DASHBOARD_PORT=8080 \
MJPEG_PORT=8090 \
node server.js
```

## Using the dashboard

1. **Source** — pick RTSP URL, a video file path already on the board, or
   upload a video file from your browser (it's saved to `server/uploads/`
   and used as the source path).
2. **Library / Model** — absolute paths to your `.so` and `.nb` files on
   the board's filesystem (the same paths you'd normally pass to `--library`
   / `--model` on the command line). The dashboard validates they exist
   before starting.
3. **Start** — spawns `yolo26_rtsp.py` with those args plus the fixed
   `--mjpeg-port 8090 --output server/data/output.mp4 --live-json
   server/data/person_live.json`. The live feed, person count, scene
   condition (dark/normal/overexposed), and process log all update in
   real time.
4. **Stop** — sends `SIGTERM`, which the script already handles as a clean
   shutdown (finalizes `output.mp4`, closes ffmpeg cleanly).
5. **Download output.mp4** — appears once a recording exists, even while
   the detector is still running (fragmented MP4 stays valid mid-write).

## Notes / things worth knowing

- Only one detector run at a time in this version — `Start` is disabled
  while one is already running. If you need multiple simultaneous
  cameras, each would need its own `--mjpeg-port` and its own MJPEG hub
  in `server.js`; the current code is single-stream by design to match
  "one node server, one live output" as asked.
- The MJPEG broadcaster inside Python only accepts **one** downstream
  connection at a time (ffmpeg's `-listen 1`), which is why Node connects
  to it exactly once and re-broadcasts to as many browser tabs as you
  open — don't point anything else at `127.0.0.1:8090` directly while the
  dashboard is running, or they'll fight over that single connection.
- `--swap-heads`, `--no-sharpen`, `--no-denoise`, `--no-record` are all
  exposed as checkboxes for the same diagnostics you had on the CLI.
- I couldn't run the actual detection path here since it depends on the
  `asnn` NPU runtime, which only exists on the Khadas board — I verified
  the Python file compiles cleanly and the Node server boots, serves the
  dashboard, and rejects bad start requests as expected. Worth a real
  end-to-end run on-device before relying on it.
