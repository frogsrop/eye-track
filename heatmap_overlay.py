"""
Heatmap Overlay — per-pixel alpha transparent OBS window
=========================================================
Run alongside gaze_tracker.py.  Connects to GazeServer on localhost:7070
and renders a soft gradient glow with true per-pixel alpha
(UpdateLayeredWindow + ULW_ALPHA).

No solid parts — everything is a smooth gradient that fades to fully
transparent at the edges.  No gaze dot, just the heat bloom.

Controls:  R = reset   Q = quit
"""

import json
import socket
import pathlib
import logging
import ctypes
import ctypes.wintypes as wt
import threading
import numpy as np
import cv2
import pygame

import sys as _sys
if getattr(_sys, 'frozen', False):
    _APP = pathlib.Path(_sys.executable).parent
else:
    _APP = pathlib.Path(__file__).parent

# ── Logging ──────────────────────────────────────────────────────────────────
_LOG_PATH = _APP / "heatmap_overlay.log"
logging.basicConfig(
    filename=str(_LOG_PATH),
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("heatmap_overlay")
log.info("=== HeatmapOverlay starting ===")
log.info("frozen=%s  _APP=%s", getattr(_sys, 'frozen', False), _APP)

SCALE      = 4      # heatmap downsample factor
GAZE_SIGMA = 80     # circular Gaussian stamp radius in screen pixels
DECAY      = 0.96   # ~0.3 s half-life at 60 fps
MAX_ALPHA  = 190    # peak opacity 0-255; < 255 keeps even the centre translucent
ALPHA_POW  = 0.55   # < 1 spreads gradient so centre never looks like a hard dot
UPDATE_HZ  = 60

# Pre-compute circular Gaussian stamp (stamped into heatmap each frame).
# Using a stamp instead of a single pixel guarantees a perfect circle.
_sigma_hm  = max(1.0, GAZE_SIGMA / SCALE)
_stamp_r   = int(_sigma_hm * 3)
_yy, _xx   = np.mgrid[-_stamp_r:_stamp_r + 1, -_stamp_r:_stamp_r + 1]
_STAMP     = np.exp(-(_xx ** 2 + _yy ** 2) / (2.0 * _sigma_hm ** 2)).astype(np.float32)

# ── Windows API ───────────────────────────────────────────────────────────────
GWL_EXSTYLE       = -20
WS_EX_LAYERED     = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
HWND_TOPMOST      = wt.HWND(-1)
SWP_NOMOVE        = 0x0002
SWP_NOSIZE        = 0x0001
SWP_NOACTIVATE    = 0x0010
ULW_ALPHA         = 0x00000002
AC_SRC_OVER       = 0x00
AC_SRC_ALPHA      = 0x01
DIB_RGB_COLORS    = 0


class _BMIH(ctypes.Structure):
    _fields_ = [
        ("biSize",wt.DWORD),("biWidth",wt.LONG),("biHeight",wt.LONG),
        ("biPlanes",wt.WORD),("biBitCount",wt.WORD),("biCompression",wt.DWORD),
        ("biSizeImage",wt.DWORD),("biXPelsPerMeter",wt.LONG),
        ("biYPelsPerMeter",wt.LONG),("biClrUsed",wt.DWORD),("biClrImportant",wt.DWORD),
    ]

class _BMI(ctypes.Structure):
    _fields_ = [("bmiHeader", _BMIH), ("bmiColors", wt.DWORD * 3)]

class _PT(ctypes.Structure):
    _fields_ = [("x", wt.LONG), ("y", wt.LONG)]

class _SZ(ctypes.Structure):
    _fields_ = [("cx", wt.LONG), ("cy", wt.LONG)]

class _BLEND(ctypes.Structure):
    _fields_ = [("BlendOp",ctypes.c_ubyte),("BlendFlags",ctypes.c_ubyte),
                ("SourceConstantAlpha",ctypes.c_ubyte),("AlphaFormat",ctypes.c_ubyte)]


class LayeredRenderer:
    """GDI memory DC backed renderer using UpdateLayeredWindow (true per-pixel alpha)."""

    def __init__(self, hwnd: int, w: int, h: int):
        self.hwnd = hwnd
        self.w, self.h = w, h
        user32 = ctypes.windll.user32
        gdi32  = ctypes.windll.gdi32

        self._hdc_screen = user32.GetDC(None)
        self._hdc_mem    = gdi32.CreateCompatibleDC(self._hdc_screen)

        bmi = _BMI()
        bmi.bmiHeader.biSize      = ctypes.sizeof(_BMIH)
        bmi.bmiHeader.biWidth     = w
        bmi.bmiHeader.biHeight    = -h   # negative = top-down rows
        bmi.bmiHeader.biPlanes    = 1
        bmi.bmiHeader.biBitCount  = 32
        bmi.bmiHeader.biCompression = 0  # BI_RGB

        self._bits = ctypes.c_void_p()
        self._hbmp = gdi32.CreateDIBSection(
            self._hdc_mem, ctypes.byref(bmi), DIB_RGB_COLORS,
            ctypes.byref(self._bits), None, 0)
        gdi32.SelectObject(self._hdc_mem, self._hbmp)

    def present(self, bgra: np.ndarray):
        """Upload a pre-multiplied BGRA array and push it to the layered window."""
        ctypes.memmove(self._bits, bgra.ctypes.data, bgra.nbytes)

        blend = _BLEND()
        blend.BlendOp             = AC_SRC_OVER
        blend.SourceConstantAlpha = 255
        blend.AlphaFormat         = AC_SRC_ALPHA

        ctypes.windll.user32.UpdateLayeredWindow(
            self.hwnd,
            self._hdc_screen,
            ctypes.byref(_PT(0, 0)),
            ctypes.byref(_SZ(self.w, self.h)),
            self._hdc_mem,
            ctypes.byref(_PT(0, 0)),
            0,
            ctypes.byref(blend),
            ULW_ALPHA,
        )

    def cleanup(self):
        ctypes.windll.gdi32.DeleteObject(self._hbmp)
        ctypes.windll.gdi32.DeleteDC(self._hdc_mem)
        ctypes.windll.user32.ReleaseDC(None, self._hdc_screen)


def _setup_window(hwnd: int):
    user32 = ctypes.windll.user32
    ex = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ex | WS_EX_LAYERED | WS_EX_TRANSPARENT)
    user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0,
                        SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)


# ── Colour palette ────────────────────────────────────────────────────────────
# Intensity 0→1 maps to: deep navy → steel blue → teal → amber → soft orange
_STOPS = [
    (0.00, ( 10,  15,  90)),
    (0.25, ( 20, 100, 190)),
    (0.50, ( 15, 175, 155)),
    (0.75, (190, 175,  25)),
    (1.00, (230,  80,  18)),
]

def _build_lut() -> np.ndarray:
    lut = np.zeros((256, 3), dtype=np.float32)
    for i in range(256):
        t = i / 255.0
        for k in range(len(_STOPS) - 1):
            t0, c0 = _STOPS[k];  t1, c1 = _STOPS[k + 1]
            if t <= t1:
                a = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
                lut[i] = [c0[j] + a * (c1[j] - c0[j]) for j in range(3)]
                break
    return lut

_LUT = _build_lut()   # shape (256, 3)  float32


def heatmap_to_bgra(heatmap: np.ndarray, sw: int, sh: int) -> np.ndarray:
    """Return (H, W, 4) uint8 BGRA with pre-multiplied alpha, fully gradient."""
    hm_h, hm_w = heatmap.shape
    # The stamp is already a Gaussian circle; just a tiny smoothing pass
    # to soften any upscaling blockyness after INTER_LINEAR resize.
    blurred = cv2.GaussianBlur(heatmap, (5, 5), 1.5)

    mx = blurred.max()
    if mx < 1e-9:
        return np.zeros((sh, sw, 4), dtype=np.uint8)

    # Power curve < 1 spreads the gradient so centre never looks like a solid dot
    norm = np.clip(blurred / mx, 0.0, 1.0) ** ALPHA_POW

    norm_big = cv2.resize(norm.astype(np.float32), (sw, sh),
                          interpolation=cv2.INTER_LINEAR)
    np.clip(norm_big, 0.0, 1.0, out=norm_big)

    # Alpha: smooth 0 → MAX_ALPHA, no hard threshold
    alpha_f = norm_big * MAX_ALPHA                   # float, 0..MAX_ALPHA
    alpha   = alpha_f.astype(np.uint8)               # uint8 alpha channel
    a_norm  = (alpha_f / 255.0)[..., np.newaxis]     # (H, W, 1) for broadcasting

    # Colour from LUT
    idx = (norm_big * 255).astype(np.uint8)
    rgb = _LUT[idx]                                  # (H, W, 3) float32, R G B

    # Pre-multiply RGB by alpha (required for AC_SRC_ALPHA / ULW_ALPHA)
    rgb_pm = np.clip(rgb * a_norm, 0, 255).astype(np.uint8)

    # BGRA layout expected by GDI DIB
    bgra = np.empty((sh, sw, 4), dtype=np.uint8)
    bgra[..., 0] = rgb_pm[..., 2]   # B
    bgra[..., 1] = rgb_pm[..., 1]   # G
    bgra[..., 2] = rgb_pm[..., 0]   # R
    bgra[..., 3] = alpha             # A
    return np.ascontiguousarray(bgra)


class GazeClient:
    """Connects to GazeServer on localhost:7070, reads newline-delimited JSON."""

    def __init__(self, host: str = "localhost", port: int = 7070):
        self._host = host
        self._port = port
        self._lock = threading.Lock()
        self._pos = None
        self._alive = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while self._alive:
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.connect((self._host, self._port))
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                log.info("Connected to GazeServer %s:%d", self._host, self._port)
                buf = b""
                while self._alive:
                    data = sock.recv(4096)
                    if not data:
                        break
                    buf += data
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        try:
                            d = json.loads(line)
                            with self._lock:
                                self._pos = (float(d["x"]), float(d["y"]))
                        except (json.JSONDecodeError, KeyError):
                            pass
            except (ConnectionRefusedError, OSError) as e:
                log.debug("GazeClient connect failed: %s — retrying in 1s", e)
            finally:
                try:
                    sock.close()
                except OSError:
                    pass
            if self._alive:
                import time
                time.sleep(1.0)

    def get(self):
        with self._lock:
            return self._pos

    def close(self):
        self._alive = False
        self._thread.join(timeout=2.0)


def main():
    log.info("pygame.init()")
    pygame.init()
    info = pygame.display.Info()
    sw, sh = info.current_w, info.current_h
    log.info("screen size: %dx%d", sw, sh)

    pygame.display.set_mode((sw, sh), pygame.NOFRAME)
    pygame.display.set_caption("Gaze Heatmap Overlay")
    hwnd = pygame.display.get_wm_info()["window"]
    log.info("hwnd=%s — setting up layered window", hwnd)
    _setup_window(hwnd)

    renderer = LayeredRenderer(hwnd, sw, sh)
    log.info("LayeredRenderer created")
    renderer.present(np.zeros((sh, sw, 4), dtype=np.uint8))  # start fully transparent

    client = GazeClient()
    log.info("GazeClient started")

    hm_w = sw // SCALE
    hm_h = sh // SCALE
    heatmap = np.zeros((hm_h, hm_w), dtype=np.float32)

    clock    = pygame.time.Clock()
    frame    = 0
    gx, gy   = float(sw // 2), float(sh // 2)
    has_gaze = False
    dirty    = False

    log.info("entering main loop")
    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif ev.key == pygame.K_r:
                    heatmap[:] = 0
                    renderer.present(np.zeros((sh, sw, 4), dtype=np.uint8))
                    dirty = False

        pos = client.get()
        if pos is not None:
            gx, gy   = pos
            has_gaze = True

        if has_gaze:
            heatmap *= DECAY
            hx = min(int(gx / SCALE), hm_w - 1)
            hy = min(int(gy / SCALE), hm_h - 1)
            # Stamp a circular Gaussian (guarantees round shape, not square)
            sr  = _stamp_r
            y0  = max(0, hy - sr);  y1  = min(hm_h, hy + sr + 1)
            x0  = max(0, hx - sr);  x1  = min(hm_w, hx + sr + 1)
            sy0 = y0 - (hy - sr);   sy1 = sy0 + (y1 - y0)
            sx0 = x0 - (hx - sr);   sx1 = sx0 + (x1 - x0)
            heatmap[y0:y1, x0:x1] += _STAMP[sy0:sy1, sx0:sx1]
            dirty = True

        if dirty:
            renderer.present(heatmap_to_bgra(heatmap, sw, sh))
            dirty = False

        frame += 1
        clock.tick(UPDATE_HZ)

    client.close()
    renderer.cleanup()
    pygame.quit()


if __name__ == "__main__":
    main()
