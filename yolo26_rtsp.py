#!/usr/bin/env python3
"""
YOLO26s person detection on Khadas Electron (asnn) — production pipeline.

Source:      RTSP stream (rtsp://...), local video file (video.mp4), or a
             single photo (.jpg/.png/...) — auto-detected from --source.
Preprocess:  BGR → RGB → resize/letterbox to 640×640 → adaptive brightness
             enhancement on the resized frame (lifts dark/shadow areas,
             tames overexposed ones) → float32 NPU tensor.
Detect:      asnn NPU inference using the given --library (.so) and
             --model (.nb) → 3-scale decode → refine → desk-aware NMS →
             map boxes back to the original frame → confidence filter.
Output:      headless only (no GUI) — annotated frames are streamed to
             output.mp4 via an ffmpeg subprocess using fragmented-MP4 mux
             flags, so the file stays valid and downloadable even if the
             process is stopped, killed, or crashes mid-run. Optionally,
             the same annotated frames are also broadcast live as MJPEG
             over HTTP (see --mjpeg-port) for a Node/browser dashboard.
Live JSON:   ``person_live.json`` (atomic write each loop)
"""

from __future__ import annotations

import argparse
import atexit
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any

os.environ["PYTHONUNBUFFERED"] = "1"

import cv2 as cv
import numpy as np
from asnn.api import asnn
from asnn.types import output_format

log = logging.getLogger("yolo26_rtsp")

# ── Model geometry (YOLO26s, reg_max=1, 84 ch / scale) ─────────────────────
GRID_SIZES = (20, 40, 80)
STRIDES = (32, 16, 8)
LISTSIZE = 5
NUM_CLS = 1
SCALE_CONF_MUL = (1.0, 0.92, 0.78)

INV_255 = 1.0 / 255.0
LETTERBOX_PAD = 114

# ── Production defaults ─────────────────────────────────────────────────────
DEFAULT_CONF = 0.26
DEFAULT_NMS = 0.56
DEFAULT_IMGSZ = (640, 640)
PERSON_LIVE_JSON = "person_live.json"
DEFAULT_OUTPUT_VIDEO = "output.mp4"
DEFAULT_RECORD_FPS = 15.0

# Internal decode can be slightly below display conf in dark scenes (recall),
# then results are clipped to --conf before draw/count (no weak/yellow boxes).
DECODE_MARGIN_DARK = 0.06
DECODE_FLOOR = 0.26

MIN_BOX_AREA = 0.00008
MIN_BOX_W = 0.004
MIN_BOX_H = 0.006
MIN_ASPECT = 0.35
MAX_ASPECT = 5.5
VERT_NMS_SEP = 0.055

# ── Brightness thresholds ────────────────────────────────────────────────────
DARK_THRESH        = 60    # mean luma below this → full dark processing
MILD_DARK_THRESH   = 90    # between 60–90 → mildly dark
BRIGHT_THRESH      = 170   # above this → overexposed
MILD_BRIGHT_THRESH = 140   # between 140–170 → mildly bright

cv.setNumThreads(2)


@dataclass
class RuntimeState:
    img_w: int = 640
    img_h: int = 640
    prebuf: np.ndarray | None = None
    grid_caches: tuple = ()
    gamma_luts: dict = field(default_factory=dict)


@dataclass
class PreprocessConfig:
    clahe_clip: float = 2.4
    clahe_grid: int = 8
    gamma: float = 1.42
    luma_scale: float = 1.06
    dark_threshold: int = 100
    brightness_beta: int = 16
    max_boost: int = 48
    sharpen: bool = True        # unsharp mask on normal/dark frames
    denoise: bool = True        # bilateral filter before CLAHE on dark frames
    denoise_d: int = 5          # bilateral filter diameter (5 = fast, 9 = thorough)
    denoise_sigma: float = 30.0 # bilateral color + space sigma


@dataclass
class LetterboxMeta:
    ratio: float
    pad_x: int
    pad_y: int
    orig_w: int
    orig_h: int


RT = RuntimeState()
PP = PreprocessConfig()


class GridCache:
    __slots__ = (
        "ax", "ay", "inv_w", "inv_h", "grid_h",
        "scale_conf_mul", "y_center_norm", "spatial_thresh",
    )

    def __init__(self, grid_h: int, grid_w: int, stride: int, img_w: int, img_h: int, scale_conf_mul: float):
        col = np.arange(grid_w, dtype=np.float32)
        row = np.arange(grid_h, dtype=np.float32)
        self.ax = (col + 0.5).reshape(1, grid_w)
        self.ay = (row + 0.5).reshape(grid_h, 1)
        self.inv_w = stride / float(img_w)
        self.inv_h = stride / float(img_h)
        self.grid_h = grid_h
        self.scale_conf_mul = float(scale_conf_mul)
        y = ((row + 0.5) * stride / float(img_h)).reshape(grid_h, 1)
        self.y_center_norm = y.astype(np.float32)
        self.spatial_thresh = self._build_spatial_scale(grid_h, y)

    @staticmethod
    def _build_spatial_scale(grid_h: int, y: np.ndarray) -> np.ndarray:
        t = np.ones((grid_h, 1), dtype=np.float32)
        t = np.where(y >= 0.46, t * 0.82, t)
        if grid_h >= 40:
            t = np.where(y <= 0.34, t * 0.88, t)
            mid = (y >= 0.18) & (y <= 0.42)
            t = np.where(mid, t * 0.90, t)
        return t


def init_runtime(img_w: int, img_h: int) -> None:
    RT.img_w, RT.img_h = int(img_w), int(img_h)
    RT.prebuf = np.empty((3, RT.img_h, RT.img_w), dtype=np.float32)
    RT.grid_caches = tuple(
        GridCache(g, g, s, RT.img_w, RT.img_h, m)
        for g, s, m in zip(GRID_SIZES, STRIDES, SCALE_CONF_MUL)
    )


# ── Utilities ───────────────────────────────────────────────────────────────

class FpsMeter:
    __slots__ = ("interval", "count", "fps", "t0")

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.count = 0
        self.fps = 0.0
        self.t0 = time.perf_counter()

    def tick(self) -> float:
        self.count += 1
        elapsed = time.perf_counter() - self.t0
        if elapsed >= self.interval:
            self.fps = self.count / elapsed
            self.count = 0
            self.t0 = time.perf_counter()
        return self.fps


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def measure_brightness(rgb: np.ndarray) -> float:
    return float(np.mean(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)))


def to_rgb(frame: np.ndarray) -> np.ndarray:
    if frame is None:
        raise ValueError("empty frame")
    if frame.ndim == 2:
        return cv.cvtColor(frame, cv.COLOR_GRAY2RGB)
    if frame.shape[2] == 3:
        return cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    if frame.shape[2] == 4:
        return cv.cvtColor(frame, cv.COLOR_BGRA2RGB)
    raise ValueError("unsupported channels: {}".format(frame.shape[2]))


def decode_confidence(display_conf: float, mean_l_in: float) -> float:
    """Internal decode threshold (may be < display conf in dark scenes)."""
    if mean_l_in >= 100:
        return display_conf
    t = max(0.0, min(1.0, (100.0 - mean_l_in) / 50.0))
    return max(DECODE_FLOOR, display_conf - DECODE_MARGIN_DARK * t)


# ── Preprocess ──────────────────────────────────────────────────────────────

def _make_clahe(clip: float, grid: int) -> cv.CLAHE:
    """Create a fresh CLAHE instance per call — avoids stale clipLimit bug."""
    return cv.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))


def _gamma_lut(gamma: float) -> np.ndarray:
    key = round(gamma, 3)
    if key not in RT.gamma_luts:
        inv = 1.0 / gamma
        RT.gamma_luts[key] = (np.linspace(0, 1, 256) ** inv * 255).astype(np.uint8)
    return RT.gamma_luts[key]


def _cap_luma_rgb(rgb: np.ndarray, target: float) -> np.ndarray:
    """Scale down L channel if mean luma exceeds target — prevents washout."""
    mean_l = measure_brightness(rgb)
    if mean_l <= target + 2:
        return rgb
    lab = cv.cvtColor(rgb, cv.COLOR_RGB2LAB)
    l, a, b = cv.split(lab)
    l = np.clip(l.astype(np.float32) * (target / mean_l), 0, 255).astype(np.uint8)
    return cv.cvtColor(cv.merge([l, a, b]), cv.COLOR_LAB2RGB)


def enhance_rgb(rgb: np.ndarray) -> tuple[np.ndarray, float, float]:
    """
    Adaptive preprocessing for CCTV/RTSP frames.

    Handles five conditions automatically (no flags needed):
      - Severely dark  (mean < 60):  full CLAHE + boost + gamma + denoise
      - Mildly dark    (60–90):      CLAHE + small boost + gamma
      - Normal         (90–140):     standard CLAHE + optional sharpening
      - Mildly bright  (140–170):    light CLAHE only
      - Overexposed    (>170):       luma rescale → gentle CLAHE

    Returns (enhanced_rgb, mean_brightness_in, mean_brightness_out).
    """
    mean_in = measure_brightness(rgb)

    # ── Step 1: Denoise before CLAHE in dark frames ──────────────────────────
    if PP.denoise and mean_in < MILD_DARK_THRESH:
        rgb = cv.bilateralFilter(
            rgb,
            d=PP.denoise_d,
            sigmaColor=PP.denoise_sigma,
            sigmaSpace=PP.denoise_sigma,
        )

    # ── Step 2: Convert to LAB — operate only on luminance ──────────────────
    lab = cv.cvtColor(rgb, cv.COLOR_RGB2LAB)
    l, a, b = cv.split(lab)

    # ── Step 3: CLAHE + brightness adjustment per condition ──────────────────
    if mean_in < DARK_THRESH:
        clahe = _make_clahe(clip=3.0, grid=PP.clahe_grid)
        l = clahe.apply(l)
        boost = int(min(PP.max_boost, (DARK_THRESH - mean_in) * 0.5 + PP.brightness_beta))
        if boost > 0:
            l = cv.add(l, boost)
        l = np.clip(l.astype(np.float32) * PP.luma_scale, 0, 255).astype(np.uint8)

    elif mean_in < MILD_DARK_THRESH:
        clahe = _make_clahe(clip=2.2, grid=PP.clahe_grid)
        l = clahe.apply(l)
        boost = int((MILD_DARK_THRESH - mean_in) * 0.2)
        if boost > 0:
            l = cv.add(l, boost)
        luma_scale = min(PP.luma_scale, 1.06)
        l = np.clip(l.astype(np.float32) * luma_scale, 0, 255).astype(np.uint8)

    elif mean_in > BRIGHT_THRESH:
        scale = 130.0 / float(mean_in)
        l = np.clip(l.astype(np.float32) * scale, 0, 255).astype(np.uint8)
        clahe = _make_clahe(clip=1.5, grid=PP.clahe_grid)
        l = clahe.apply(l)

    elif mean_in > MILD_BRIGHT_THRESH:
        clahe = _make_clahe(clip=1.8, grid=PP.clahe_grid)
        l = clahe.apply(l)

    else:
        clahe = _make_clahe(clip=2.0, grid=PP.clahe_grid)
        l = clahe.apply(l)

    # ── Step 4: Rebuild RGB from modified LAB ────────────────────────────────
    out = cv.cvtColor(cv.merge([l, a, b]), cv.COLOR_LAB2RGB)

    # ── Step 5: Gamma correction — lifts dark midtones (dark frames only) ───
    if mean_in < MILD_DARK_THRESH:
        gamma = PP.gamma + max(0.0, (MILD_DARK_THRESH - mean_in) * 0.003)
        out = cv.LUT(out, _gamma_lut(gamma))

    # ── Step 6: Sharpening — unsharp mask (skip on overexposed frames) ───────
    if PP.sharpen and mean_in < BRIGHT_THRESH:
        blur = cv.GaussianBlur(out, (0, 0), sigmaX=1.2)
        out = cv.addWeighted(out, 1.4, blur, -0.4, 0)

    # ── Step 7: Final luma cap — prevent washout from compounding boosts ─────
    cap = 92.0 if mean_in < DARK_THRESH else 96.0
    out = _cap_luma_rgb(out, cap)

    return out, mean_in, measure_brightness(out)


def letterbox(rgb: np.ndarray) -> tuple[np.ndarray, LetterboxMeta]:
    h, w = rgb.shape[:2]
    tw, th = RT.img_w, RT.img_h
    r = min(tw / w, th / h)
    nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    resized = cv.resize(rgb, (nw, nh), interpolation=cv.INTER_LINEAR)
    pad_x, pad_y = (tw - nw) // 2, (th - nh) // 2
    out = np.full((th, tw, 3), LETTERBOX_PAD, dtype=np.uint8)
    out[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return out, LetterboxMeta(r, pad_x, pad_y, w, h)


def prepare_frame(bgr: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray, LetterboxMeta]:
    """
    Full preprocessing pipeline (in this exact order):
      1. BGR → RGB
      2. Resize/letterbox to the model's input resolution (640×640 by default)
      3. Adaptive brightness enhancement (lifts dark/shadow regions, tames
         overexposed ones) — runs on the already-resized 640×640 image
      4. Convert to the float32 NPU tensor

    Preprocessing always runs (adaptive logic handles all lighting conditions),
    and works identically whether the source frame came from RTSP, a video
    file, or a single photo.
    """
    rgb = to_rgb(bgr)
    lettered, meta = letterbox(rgb)            # step 2: resize to 640x640 first
    enhanced, mean_in, mean_out = enhance_rgb(lettered)  # step 3: brightness/dark fix on the resized image
    np.copyto(RT.prebuf, enhanced.astype(np.float32).transpose(2, 0, 1) * INV_255)
    return RT.prebuf, mean_in, mean_out, meta


# ── Postprocess ─────────────────────────────────────────────────────────────

def decode_scale(raw: np.ndarray, cache: GridCache, conf_decode: float) -> tuple[np.ndarray, np.ndarray]:
    probs = sigmoid(raw[0])
    thresh = conf_decode * cache.scale_conf_mul * cache.spatial_thresh
    mask = probs >= thresh
    if not np.any(mask):
        return np.empty((0, 4), np.float32), np.empty(0, np.float32)

    l, t, r, b = raw[NUM_CLS : NUM_CLS + 4]
    x1 = (cache.ax - l) * cache.inv_w
    y1 = (cache.ay - t) * cache.inv_h
    x2 = (cache.ax + r) * cache.inv_w
    y2 = (cache.ay + b) * cache.inv_h
    boxes = np.stack((x1[mask], y1[mask], x2[mask], y2[mask]), axis=-1).astype(np.float32)
    return boxes, probs[mask].astype(np.float32)


def refine_boxes(boxes: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if boxes.size == 0:
        return boxes, scores
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    ar = h / (w + 1e-6)
    ok = (
        (w > MIN_BOX_W)
        & (h > MIN_BOX_H)
        & (w * h > MIN_BOX_AREA)
        & (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
        & (ar > MIN_ASPECT)
        & (ar < MAX_ASPECT)
    )
    return boxes[ok], scores[ok]


def nms_desk_aware(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> np.ndarray:
    if boxes.size == 0:
        return np.array([], dtype=np.int64)
    x1, y1, x2, y2 = boxes.T
    cy = (y1 + y2) * 0.5
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        ovr = inter / (areas[i] + areas[rest] - inter + 1e-6)
        dup = (ovr > iou_thresh) & (np.abs(cy[i] - cy[rest]) < VERT_NMS_SEP)
        order = rest[~dup]
    return np.array(keep, dtype=np.int64)


def suppress_nested(boxes: np.ndarray, scores: np.ndarray, min_score: float) -> tuple[np.ndarray, np.ndarray]:
    """Remove low-conf boxes overlapping a higher-conf box (same seat), keep desk stacks."""
    n = len(scores)
    if n < 2:
        return boxes, scores
    cy = (boxes[:, 1] + boxes[:, 3]) * 0.5
    order = scores.argsort()[::-1]
    keep = np.ones(n, dtype=bool)
    for ii, i in enumerate(order):
        if not keep[i] or scores[i] < min_score:
            continue
        for j in order[ii + 1 :]:
            if not keep[j] or scores[j] >= min_score:
                continue
            if abs(cy[i] - cy[j]) > 0.045:
                continue
            xx1, yy1 = max(boxes[i, 0], boxes[j, 0]), max(boxes[i, 1], boxes[j, 1])
            xx2, yy2 = min(boxes[i, 2], boxes[j, 2]), min(boxes[i, 3], boxes[j, 3])
            if xx2 <= xx1 or yy2 <= yy1:
                continue
            inter = (xx2 - xx1) * (yy2 - yy1)
            aj = (boxes[j, 2] - boxes[j, 0]) * (boxes[j, 3] - boxes[j, 1])
            ai = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            if inter / (ai + aj - inter + 1e-6) > 0.38:
                keep[j] = False
    return boxes[keep], scores[keep]


def map_boxes_to_frame(boxes: np.ndarray, meta: LetterboxMeta) -> np.ndarray:
    tw, th = float(RT.img_w), float(RT.img_h)
    ow, oh = float(meta.orig_w), float(meta.orig_h)
    r, px, py = meta.ratio, float(meta.pad_x), float(meta.pad_y)
    out = boxes.copy()
    out[:, 0] = (boxes[:, 0] * tw - px) / r / ow
    out[:, 2] = (boxes[:, 2] * tw - px) / r / ow
    out[:, 1] = (boxes[:, 1] * th - py) / r / oh
    out[:, 3] = (boxes[:, 3] * th - py) / r / oh
    np.clip(out, 0.0, 1.0, out=out)
    return out


def postprocess(
    outputs: list[np.ndarray],
    conf_decode: float,
    conf_display: float,
    nms_thresh: float,
    meta: LetterboxMeta,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    boxes_list, scores_list = [], []
    for raw, cache in zip(outputs, RT.grid_caches):
        b, s = decode_scale(raw, cache, conf_decode)
        if b.size:
            boxes_list.append(b)
            scores_list.append(s)
    if not boxes_list:
        return None, None

    boxes = np.concatenate(boxes_list, axis=0)
    scores = np.concatenate(scores_list, axis=0)
    boxes, scores = refine_boxes(boxes, scores)
    if boxes.size == 0:
        return None, None

    keep = nms_desk_aware(boxes, scores, nms_thresh)
    boxes, scores = boxes[keep], scores[keep]
    boxes, scores = suppress_nested(boxes, scores, conf_display)
    boxes = map_boxes_to_frame(boxes, meta)

    ok = scores >= conf_display
    boxes, scores = boxes[ok], scores[ok]
    if boxes.size == 0:
        return None, None
    return boxes, scores


def parse_npu_output(arr: np.ndarray, grid_h: int, grid_w: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    expected = LISTSIZE * grid_h * grid_w
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3:
        if arr.shape[0] == LISTSIZE:
            return arr
        if arr.shape[-1] == LISTSIZE:
            return arr.transpose(2, 0, 1)
    if arr.size == expected:
        return arr.reshape(LISTSIZE, grid_h, grid_w)
    raise ValueError("unexpected asnn shape {} for {}x{}".format(arr.shape, grid_h, grid_w))


# Toggled from --swap-heads. Default order assumes the NPU emits
# data=[stride8, stride16, stride32] (finest-first), which is the common
# asnn/ONNX export order for a 3-head YOLO. If a model was compiled with a
# different head order, decode still "succeeds" (same total element count
# per head, so no ValueError) but every box lands at the wrong scale/stride
# and gets thrown out by refine_boxes()'s area/aspect gates -> near-zero
# final detections even though raw confidences may be fine. --swap-heads
# lets you test the reverse mapping without editing code.
HEAD_ORDER_DEFAULT = (2, 1, 0)   # index into `data` for (grid20, grid40, grid80)
HEAD_ORDER_SWAPPED = (0, 1, 2)


def run_inference(
    asnn: asnn,
    tensor: np.ndarray,
    head_order: tuple[int, int, int] = HEAD_ORDER_DEFAULT,
) -> tuple[list[np.ndarray], list[float]]:
    data = asnn.nn_inference(
        [tensor],
        platform="ONNX",
        reorder="2 1 0",
        output_tensor=3,
        output_format=output_format.OUT_FORMAT_FLOAT32,
    )
    i0, i1, i2 = head_order
    outputs = [
        parse_npu_output(data[i0], GRID_SIZES[0], GRID_SIZES[0]),
        parse_npu_output(data[i1], GRID_SIZES[1], GRID_SIZES[1]),
        parse_npu_output(data[i2], GRID_SIZES[2], GRID_SIZES[2]),
    ]
    # Max raw class-confidence per scale, pre-threshold — cheap diagnostic
    # that tells you whether decode is a near-miss (values just under conf)
    # or a dead signal (values pinned near 0, usually INT8 quantization
    # wiping out the class head — same failure mode you hit on the gender
    # head before).
    max_conf_per_scale = [float(sigmoid(o[0]).max()) if o.size else 0.0 for o in outputs]
    return outputs, max_conf_per_scale


# ── RTSP capture ────────────────────────────────────────────────────────────

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def _is_rtsp(source: str) -> bool:
    return source.lower().startswith(("rtsp://", "rtsps://"))


def _is_image(source: str) -> bool:
    return os.path.splitext(source.lower())[1] in IMAGE_EXTS


class LatestFrameReader:
    """
    Reads frames from any of three source types — auto-detected from
    ``source``:
      - live RTSP stream   (rtsp:// / rtsps://)        → reconnects forever, latest frame only
      - local video file   (e.g. video.mp4)             → plays once at native FPS, then ends
      - single photo       (e.g. photo.jpg/.png/...)    → re-emits the same frame for
                                                            ``image_hold_seconds`` so a normal
                                                            ``output.mp4`` is still produced,
                                                            then ends
    """

    def __init__(
        self,
        source: str,
        transport: str = "tcp",
        loop_file: bool = False,
        image_hold_seconds: float = 4.0,
        image_fps: float = 15.0,
    ):
        self.source = source
        self.transport = transport
        self.is_image = _is_image(source)
        self.is_file = (not _is_rtsp(source)) and not self.is_image
        self.loop_file = loop_file
        self.image_hold_seconds = max(0.1, image_hold_seconds)
        self.image_fps = max(1.0, image_fps)
        self._lock = threading.Lock()
        self._frame = None
        self._ok = False
        self._stamp = 0
        self._ended = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap: cv.VideoCapture | None = None
        self.file_fps = 0.0

    def _open(self) -> cv.VideoCapture:
        if self.is_file:
            if not os.path.isfile(self.source):
                raise FileNotFoundError("source file not found: {}".format(self.source))
            cap = cv.VideoCapture(self.source, cv.CAP_FFMPEG)
            self.file_fps = cap.get(cv.CAP_PROP_FPS) or 0.0
            return cap
        proto = "tcp" if self.transport == "tcp" else "udp"
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;{}|fflags;nobuffer|flags;low_delay|max_delay;0".format(proto)
        )
        cap = cv.VideoCapture(self.source, cv.CAP_FFMPEG)
        cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def start(self) -> bool:
        if self.is_image:
            if not os.path.isfile(self.source):
                return False
            img = cv.imread(self.source, cv.IMREAD_COLOR)
            if img is None:
                return False
            with self._lock:
                self._frame = img
                self._ok = True
                self._stamp = 1
            self._thread = threading.Thread(target=self._image_loop, daemon=True, name="image-reader")
            self._thread.start()
            return True
        self._cap = self._open()
        if not self._cap.isOpened():
            return False
        name = "file-reader" if self.is_file else "rtsp-reader"
        self._thread = threading.Thread(target=self._loop, daemon=True, name=name)
        self._thread.start()
        return True

    def _image_loop(self) -> None:
        """Re-emit the still photo at ``image_fps`` for ``image_hold_seconds``."""
        frame_dt = 1.0 / self.image_fps
        n_frames = max(1, int(self.image_hold_seconds * self.image_fps))
        for _ in range(n_frames):
            if self._stop.is_set():
                return
            t0 = time.perf_counter()
            with self._lock:
                self._stamp += 1
            remaining = frame_dt - (time.perf_counter() - t0)
            if remaining > 0:
                time.sleep(remaining)
        with self._lock:
            self._ended = True

    def _loop(self) -> None:
        frame_dt = (1.0 / self.file_fps) if (self.is_file and self.file_fps > 0) else 0.0
        while not self._stop.is_set():
            if self._cap is None or not self._cap.isOpened():
                if self.is_file:
                    with self._lock:
                        self._ended = True
                    return
                time.sleep(0.5)
                self._cap = self._open()
                continue
            t0 = time.perf_counter()
            ret, frame = self._cap.read()
            if not ret:
                if self.is_file:
                    if self.loop_file:
                        self._cap.set(cv.CAP_PROP_POS_FRAMES, 0)
                        continue
                    with self._lock:
                        self._ended = True
                    return
                time.sleep(0.2)
                if self._cap is not None:
                    self._cap.release()
                self._cap = self._open()
                continue
            with self._lock:
                self._frame = frame
                self._ok = True
                self._stamp += 1
            # Pace file playback to its native FPS; RTSP is naturally paced by the source.
            if frame_dt > 0:
                remaining = frame_dt - (time.perf_counter() - t0)
                if remaining > 0:
                    time.sleep(remaining)

    def has_ended(self) -> bool:
        with self._lock:
            return self._ended

    def get_copy(self) -> tuple[bool, np.ndarray | None, int]:
        with self._lock:
            if not self._ok or self._frame is None:
                return False, None, 0
            return True, self._frame.copy(), self._stamp

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()


# ── Headless MP4 recording (ffmpeg subprocess — no OpenCV VideoWriter) ──────

class FfmpegMp4Writer:
    """
    Pipes raw BGR frames into an ffmpeg subprocess that encodes a fragmented
    MP4. OpenCV's VideoWriter is unreliable on Amlogic A311D / Khadas Electron
    boards (missing FFmpeg backend support), so we shell out to the system
    ffmpeg binary directly instead.

    The ``frag_keyframe+empty_moov+default_base_moof`` mux flags write the
    MP4 as a series of self-contained fragments (similar to a livestream
    segment), so ``output.mp4`` stays a valid, playable file throughout the
    recording — not just after a clean shutdown. ``stop()`` is still always
    called (see ``_FINALIZE_REGISTRY`` / signal handlers below) so the last
    fragment is flushed and the ffmpeg process exits cleanly, but even an
    abrupt kill leaves a downloadable, playable file behind.
    """

    # Tracks every writer that's been started, so a process-level signal
    # handler or atexit hook can finalize all of them even if the normal
    # try/finally in main() never gets a chance to run.
    _FINALIZE_REGISTRY: list["FfmpegMp4Writer"] = []

    def __init__(self, path: str, width: int, height: int, fps: float):
        self.path = path
        self.width = width
        self.height = height
        self.fps = max(1.0, float(fps))
        self._proc: subprocess.Popen | None = None

    def start(self) -> bool:
        d = os.path.dirname(os.path.abspath(self.path))
        if d:
            os.makedirs(d, exist_ok=True)
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", "{}x{}".format(self.width, self.height),
            "-r", str(self.fps),
            "-i", "-",
            "-an",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-tune", "zerolatency",
            "-pix_fmt", "yuv420p",
            "-movflags", "frag_keyframe+empty_moov+default_base_moof",
            self.path,
        ]
        try:
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        except Exception:
            log.exception("failed to start ffmpeg recorder")
            return False
        FfmpegMp4Writer._FINALIZE_REGISTRY.append(self)
        return True

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv.resize(frame_bgr, (self.width, self.height), interpolation=cv.INTER_LINEAR)
        try:
            self._proc.stdin.write(frame_bgr.tobytes())
        except (BrokenPipeError, OSError):
            log.exception("ffmpeg recorder pipe broken")

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            self._proc.wait(timeout=5.0)
        except Exception:
            try:
                self._proc.terminate()
            except Exception:
                pass
        self._proc = None
        try:
            FfmpegMp4Writer._FINALIZE_REGISTRY.remove(self)
        except ValueError:
            pass


def _finalize_all_writers() -> None:
    """Safety net: close every still-open ffmpeg recorder so output.mp4 is
    always a valid, downloadable file — even if the process is killed,
    crashes, or main()'s normal try/finally never runs."""
    for w in list(FfmpegMp4Writer._FINALIZE_REGISTRY):
        try:
            w.stop()
        except Exception:
            pass


atexit.register(_finalize_all_writers)


class MjpegBroadcaster:
    """
    Spawns an ffmpeg subprocess that re-muxes the same annotated BGR frames
    (boxes/HUD already drawn by draw_overlay/draw_hud) into a live MJPEG
    stream, served by ffmpeg's own tiny built-in HTTP server
    (``-listen 1``). ffmpeg's HTTP server only really serves one downstream
    connection at a time, so this is meant to have exactly ONE consumer —
    the Node dashboard — which then fans the stream out to any number of
    browser tabs. Independent of MP4 recording; safe to run with or without
    --no-record.
    """

    def __init__(self, port: int, width: int, height: int, fps: float, host: str = "127.0.0.1"):
        self.port = port
        self.host = host
        self.width = width
        self.height = height
        self.fps = max(1.0, float(fps))
        self._proc: subprocess.Popen | None = None

    def start(self) -> bool:
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", "{}x{}".format(self.width, self.height),
            "-r", str(self.fps),
            "-i", "-",
            "-an",
            "-c:v", "mjpeg",
            "-q:v", "6",
            "-huffman", "optimal",
            "-f", "mjpeg",
            "-listen", "1",
            "http://{}:{}/stream.mjpg".format(self.host, self.port),
        ]
        try:
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        except Exception:
            log.exception("failed to start mjpeg broadcaster")
            return False
        return True

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv.resize(frame_bgr, (self.width, self.height), interpolation=cv.INTER_LINEAR)
        try:
            self._proc.stdin.write(frame_bgr.tobytes())
        except (BrokenPipeError, OSError):
            # Normal when no client is currently connected to ffmpeg's http
            # server yet, or between Node reconnect attempts — don't spam
            # the log at ERROR level for this one.
            log.debug("mjpeg broadcaster pipe broken (no client connected?)")

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.terminate()
            self._proc.wait(timeout=3.0)
        except Exception:
            pass
        self._proc = None


def _install_signal_handlers() -> None:
    """SIGINT already raises KeyboardInterrupt in Python by default; SIGTERM
    does not (it terminates immediately), so we convert it to a clean
    KeyboardInterrupt-style exit that still runs main()'s finally block."""

    def _handler(signum, _frame):
        log.info("received signal %s — finalizing output.mp4 and stopping", signum)
        raise KeyboardInterrupt()

    try:
        signal.signal(signal.SIGTERM, _handler)
    except (ValueError, OSError):
        pass  # not on the main thread / unsupported platform — atexit still covers us


# ── Overlay / logging (headless — drawn onto recorded frames only) ─────────

def _brightness_label(mean_in: float) -> str:
    if mean_in < DARK_THRESH:
        return "DARK"
    if mean_in < MILD_DARK_THRESH:
        return "DIM"
    if mean_in > BRIGHT_THRESH:
        return "OVEREXP"
    if mean_in > MILD_BRIGHT_THRESH:
        return "BRIGHT"
    return "NORMAL"


def draw_overlay(frame: np.ndarray, boxes: np.ndarray, scores: np.ndarray) -> None:
    h, w = frame.shape[:2]
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = box
        left, top = max(0, int(x1 * w)), max(0, int(y1 * h))
        right, bottom = min(w, int(x2 * w)), min(h, int(y2 * h))
        cv.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv.putText(
            frame,
            "person {:.2f}".format(float(score)),
            (left, max(0, top - 4)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv.LINE_AA,
        )


def draw_hud(
    frame: np.ndarray,
    n_person: int,
    cam_fps: float,
    npu_fps: float,
    latency_ms: float,
    conf: float,
    mean_in: float,
    mean_out: float,
) -> None:
    label = _brightness_label(mean_in)
    cv.putText(
        frame,
        "pers {} | cam {:.0f} | npu {:.0f} | {:.0f}ms | conf {:.2f} | in~{:.0f} out~{:.0f} [{}]".format(
            n_person, cam_fps, npu_fps, latency_ms, conf, mean_in, mean_out, label
        ),
        (8, 24),
        cv.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
        cv.LINE_AA,
    )


def print_status(
    n_person: int,
    cam_fps: float,
    npu_fps: float,
    latency_ms: float,
    conf: float,
    mean_in: float,
    mean_out: float,
) -> None:
    label = _brightness_label(mean_in)
    line = (
        "[HEADLESS] persons={n} | cam_fps={cam:.1f} | npu_fps={npu:.1f} | {ms:.0f}ms | "
        "conf={cf:.2f} | in~{i:.0f} out~{o:.0f} [{lbl}]"
    ).format(
        n=n_person,
        cam=cam_fps,
        npu=npu_fps,
        ms=latency_ms,
        cf=conf,
        i=mean_in,
        o=mean_out,
        lbl=label,
    )
    if sys.stdout.isatty():
        sys.stdout.write("\r\033[K" + line)
    else:
        print(line)
    sys.stdout.flush()


# ── Live JSON ────────────────────────────────────────────────────────────────

def _persons_list_json(
    boxes: np.ndarray | None,
    scores: np.ndarray | None,
    orig_w: int,
    orig_h: int,
) -> list[dict[str, Any]]:
    if boxes is None or scores is None or len(scores) == 0:
        return []
    ow, oh = float(max(orig_w, 1)), float(max(orig_h, 1))
    out: list[dict[str, Any]] = []
    for i in range(len(scores)):
        x1, y1, x2, y2 = (float(boxes[i, 0]), float(boxes[i, 1]), float(boxes[i, 2]), float(boxes[i, 3]))
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        out.append(
            {
                "index": i,
                "score": float(scores[i]),
                "x1": x1 * ow,
                "y1": y1 * oh,
                "x2": x2 * ow,
                "y2": y2 * oh,
                "x1_norm": x1,
                "y1_norm": y1,
                "x2_norm": x2,
                "y2_norm": y2,
                "center_x": cx * ow,
                "center_y": cy * oh,
                "center_x_norm": cx,
                "center_y_norm": cy,
            }
        )
    return out


def build_live_status_payload(
    *,
    source: str,
    seq: int,
    frame: np.ndarray,
    boxes: np.ndarray | None,
    scores: np.ndarray | None,
    conf_threshold: float,
    mean_in: float,
    mean_out: float,
) -> dict[str, Any]:
    """One RTSP stream snapshot for ``person_live.json`` (zeros when no person)."""
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    persons = _persons_list_json(boxes, scores, fw, fh)
    n = len(persons)
    any_person = n > 0
    if any_person:
        best_i = int(np.argmax(scores))
        bx = boxes[best_i]
        best_x1, best_y1 = float(bx[0]), float(bx[1])
        best_x2, best_y2 = float(bx[2]), float(bx[3])
        best_sc = float(scores[best_i])
    else:
        best_x1 = best_y1 = best_x2 = best_y2 = best_sc = 0.0
    best_cx = (best_x1 + best_x2) * 0.5 if any_person else 0.0
    best_cy = (best_y1 + best_y2) * 0.5 if any_person else 0.0
    now = time.time()
    return {
        "updated_unix": now,
        "updated_local": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
        "any_person": any_person,
        "person_count": n,
        "conf_threshold": float(conf_threshold),
        "brightness_in": round(mean_in, 1),
        "brightness_out": round(mean_out, 1),
        "scene_condition": _brightness_label(mean_in),
        "cameras": [
            {
                "camera": 0,
                "source": source,
                "seq": int(seq),
                "frame_width": fw,
                "frame_height": fh,
                "person": any_person,
                "person_count": n,
                "x1_norm": best_x1,
                "y1_norm": best_y1,
                "x2_norm": best_x2,
                "y2_norm": best_y2,
                "center_x_norm": best_cx,
                "center_y_norm": best_cy,
                "score": best_sc,
                "persons": persons,
            }
        ],
    }


def atomic_write_json(path: str, obj: dict[str, Any]) -> None:
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = "{}.tmp.{}.{}".format(path, os.getpid(), threading.get_ident())
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=2))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ── CLI ─────────────────────────────────────────────────────────────────────

def parse_imgsz(values: list[int]) -> tuple[int, int]:
    if len(values) == 1:
        return values[0], values[0]
    if len(values) == 2:
        return values[0], values[1]
    sys.exit("--imgsz: one value (square) or two: W H")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="YOLO26s asnn person detector — RTSP, video file, or photo source, headless, records to MP4",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--library", required=True, help="libnn_yolo26s.so path")
    p.add_argument("--model", required=True, help="yolo26s.nb path")
    p.add_argument("--source", required=True, help="RTSP URL (rtsp://...) or path to a local video file (e.g. video.mp4)")
    p.add_argument("--transport", default="tcp", choices=["tcp", "udp"], help="RTSP transport (ignored for file sources)")
    p.add_argument("--loop", action="store_true", help="Loop the input video file when it ends (ignored for RTSP/photo)")
    p.add_argument("--image-seconds", type=float, default=4.0, help="How long to hold a still photo source in output.mp4 (seconds)")
    p.add_argument("--level", default="0", help="asnn performance level")
    p.add_argument("--conf", type=float, default=DEFAULT_CONF, help="Person confidence (display + count)")
    p.add_argument("--nms", type=float, default=DEFAULT_NMS, help="NMS IoU threshold")
    p.add_argument("--imgsz", type=int, nargs="+", default=list(DEFAULT_IMGSZ), metavar="N")
    p.add_argument("--output", default=DEFAULT_OUTPUT_VIDEO, help="Output MP4 path (annotated recording)")
    p.add_argument("--record-fps", type=float, default=DEFAULT_RECORD_FPS, help="MP4 recording FPS")
    p.add_argument("--no-record", action="store_true", help="Disable MP4 recording")
    p.add_argument("--mjpeg-port", type=int, default=0, help="If >0, also broadcast annotated frames live as MJPEG on this port (for a dashboard). 0 disables it.")
    p.add_argument("--mjpeg-host", default="127.0.0.1", help="Bind host for the MJPEG broadcaster (127.0.0.1 if Node runs on the same machine)")
    p.add_argument("--live-json", default=PERSON_LIVE_JSON, help="Path to write the live detection JSON snapshot")
    p.add_argument("--no-sharpen", action="store_true", help="Disable unsharp mask sharpening")
    p.add_argument("--no-denoise", action="store_true", help="Disable bilateral denoising for dark frames")
    p.add_argument(
        "--swap-heads",
        action="store_true",
        help=(
            "Swap the NPU output-tensor -> grid-scale mapping in run_inference() "
            "(data[0,1,2] instead of data[2,1,0]). Try this if persons are never "
            "detected despite being clearly visible — it usually means the "
            "compiled .nb emits its 3 heads in the opposite order this script "
            "assumes, so every box is decoded at the wrong stride and gets "
            "filtered out by the box-shape gates before you ever see it."
        ),
    )
    p.add_argument(
        "--debug-conf",
        action="store_true",
        help="Print max raw class-confidence per scale every frame (before thresholding) "
             "to help tell a near-miss threshold problem apart from a dead/quantized head.",
    )
    p.add_argument(
        "--max-inference-errors",
        type=int,
        default=30,
        help="Consecutive NPU inference/decode errors allowed before aborting "
             "(prevents one bad frame from silently killing detection for the rest "
             "of the recording while the video keeps playing).",
    )
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s %(message)s")
    _install_signal_handlers()

    if not os.path.isfile(args.model):
        sys.exit("model not found: {}".format(args.model))
    if not os.path.isfile(args.library):
        sys.exit("library not found: {}".format(args.library))

    conf = max(0.05, min(0.95, args.conf))
    nms = max(0.3, min(0.9, args.nms))
    img_w, img_h = parse_imgsz(args.imgsz)
    init_runtime(img_w, img_h)

    PP.sharpen = not args.no_sharpen
    PP.denoise = not args.no_denoise

    level = int(args.level) if args.level in ("1", "2") else 0

    live_json_path = args.live_json

    log.info(
        "asnn init conf=%.2f nms=%.2f size=%dx%d sharpen=%s denoise=%s live_json=%s output=%s mjpeg_port=%s",
        conf, nms, img_w, img_h,
        PP.sharpen, PP.denoise,
        live_json_path, args.output, args.mjpeg_port or "disabled",
    )
    head_order = HEAD_ORDER_SWAPPED if args.swap_heads else HEAD_ORDER_DEFAULT
    log.info("head_order=%s (swap_heads=%s)", head_order, args.swap_heads)

    net = asnn("Electron")
    net.nn_init(library=args.library, model=args.model, level=level)

    reader = LatestFrameReader(
        args.source,
        args.transport,
        loop_file=args.loop,
        image_hold_seconds=args.image_seconds,
        image_fps=args.record_fps,
    )
    if not reader.start():
        sys.exit("cannot open source: {}".format(args.source))
    src_kind = "image" if reader.is_image else ("file" if reader.is_file else "rtsp")
    log.info("source=%s (%s)", args.source, src_kind)

    cam_fps_m, npu_fps_m = FpsMeter(), FpsMeter()
    cam_fps = npu_fps = 0.0
    last_stamp = -1

    writer: FfmpegMp4Writer | None = None
    mjpeg: MjpegBroadcaster | None = None
    consecutive_errors = 0
    frame_idx = 0
    max_conf_seen = [0.0, 0.0, 0.0]  # running max per scale, for a summary at exit

    try:
        while True:
            ok, frame, stamp = reader.get_copy()
            if not ok or frame is None:
                if (reader.is_file or reader.is_image) and reader.has_ended():
                    log.info("end of file reached: %s", args.source)
                    break
                time.sleep(0.005)
                continue
            if stamp != last_stamp:
                cam_fps = cam_fps_m.tick()
                last_stamp = stamp

            tensor, mean_in, mean_out, meta = prepare_frame(frame)
            conf_decode = decode_confidence(conf, mean_in)

            # Inference + decode are wrapped so one bad/transient NPU frame
            # can't silently kill detection for the rest of the run while
            # the recording keeps rolling — that's the "video plays but
            # detection quietly stopped" failure mode. We log the error,
            # skip drawing boxes for *this* frame only, and keep going.
            # After --max-inference-errors CONSECUTIVE failures we give up
            # for real (something is actually broken, not a one-off).
            boxes = scores = None
            latency_ms = 0.0
            try:
                t0 = time.perf_counter()
                outputs, scale_max_conf = run_inference(net, tensor, head_order)
                boxes, scores = postprocess(outputs, conf_decode, conf, nms, meta)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                consecutive_errors = 0
                for i, v in enumerate(scale_max_conf):
                    if v > max_conf_seen[i]:
                        max_conf_seen[i] = v
                if args.debug_conf:
                    log.info(
                        "frame %d raw_max_conf scale20/40/80=%.3f/%.3f/%.3f decode_thr~%.3f",
                        frame_idx, scale_max_conf[0], scale_max_conf[1], scale_max_conf[2], conf_decode,
                    )
            except Exception:
                consecutive_errors += 1
                log.exception(
                    "inference/decode failed on frame %d (consecutive=%d/%d) — skipping boxes for this frame",
                    frame_idx, consecutive_errors, args.max_inference_errors,
                )
                if consecutive_errors >= args.max_inference_errors:
                    log.error(
                        "%d consecutive inference errors — aborting so output.mp4 "
                        "still finalizes cleanly instead of hanging",
                        consecutive_errors,
                    )
                    break
            frame_idx += 1
            npu_fps = npu_fps_m.tick()

            n_person = 0 if boxes is None else len(boxes)

            try:
                payload = build_live_status_payload(
                    source=args.source,
                    seq=stamp,
                    frame=frame,
                    boxes=boxes,
                    scores=scores,
                    conf_threshold=conf,
                    mean_in=mean_in,
                    mean_out=mean_out,
                )
                atomic_write_json(live_json_path, payload)
            except Exception:
                log.exception("Failed writing %s", live_json_path)

            print_status(n_person, cam_fps, npu_fps, latency_ms, conf, mean_in, mean_out)

            need_annotated_frame = (not args.no_record) or (args.mjpeg_port > 0)
            if need_annotated_frame:
                # Draw annotations on the *original* frame so the recording
                # matches native camera resolution, not the letterboxed tensor.
                rec_frame = frame.copy()
                if boxes is not None:
                    draw_overlay(rec_frame, boxes, scores)
                draw_hud(rec_frame, n_person, cam_fps, npu_fps, latency_ms, conf, mean_in, mean_out)

                if not args.no_record and writer is None:
                    h, w = rec_frame.shape[:2]
                    writer = FfmpegMp4Writer(args.output, w, h, args.record_fps)
                    if not writer.start():
                        log.error("MP4 recording disabled (ffmpeg failed to start)")
                        writer = None
                        args.no_record = True
                    else:
                        log.info("recording to %s (%dx%d @ %.1f fps)", args.output, w, h, args.record_fps)

                if args.mjpeg_port > 0 and mjpeg is None:
                    h, w = rec_frame.shape[:2]
                    mjpeg = MjpegBroadcaster(args.mjpeg_port, w, h, args.record_fps, host=args.mjpeg_host)
                    if not mjpeg.start():
                        log.error("MJPEG live broadcast disabled (ffmpeg failed to start)")
                        mjpeg = None
                    else:
                        log.info(
                            "live MJPEG broadcasting on http://%s:%d/stream.mjpg (%dx%d @ %.1f fps)",
                            args.mjpeg_host, args.mjpeg_port, w, h, args.record_fps,
                        )

                if writer is not None:
                    writer.write(rec_frame)
                if mjpeg is not None:
                    mjpeg.write(rec_frame)
    except KeyboardInterrupt:
        log.info("stopped by user")
    finally:
        print("", flush=True)
        log.info(
            "run summary: frames=%d max_raw_conf_seen scale20/40/80=%.3f/%.3f/%.3f "
            "(display conf=%.2f) — if these maxima never approach %.2f, the class head "
            "is effectively dead for this scene (quantization/head-order suspect), not "
            "just under-threshold",
            frame_idx, max_conf_seen[0], max_conf_seen[1], max_conf_seen[2], conf, conf,
        )
        reader.stop()
        if writer is not None:
            writer.stop()
        if mjpeg is not None:
            mjpeg.stop()


if __name__ == "__main__":
    init_runtime(*DEFAULT_IMGSZ)
    main()
