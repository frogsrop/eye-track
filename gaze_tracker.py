"""
Gaze Tracker — L2CS-Net + iris ratios
Shows a dot on screen where you look.

Feature vector: [iris_la_x, iris_la_y, iris_ra_x, iris_ra_y, pitch_l2cs, yaw_l2cs]
L2CS-Net provides accurate head-pose-aware pitch/yaw (replaces the old
geometric proxy that was insensitive to head rotation).
Iris ratios provide the fine-grained within-pose gaze sensitivity.

Controls:
  C  = recalibrate     H  = toggle heatmap
  R  = reset heatmap   Q  = quit
"""

import os
import sys
import json
import time
import queue
import socket
import pathlib
import threading
import numpy as np
import cv2
import pygame
import torch
import torch.nn as nn
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ── Path resolution (works both as script and PyInstaller bundle) ─────────────
if getattr(sys, 'frozen', False):
    _BUNDLE = pathlib.Path(sys._MEIPASS)          # read-only bundled assets
    _APP    = pathlib.Path(sys.executable).parent  # writable dir next to .exe
else:
    _BUNDLE = pathlib.Path(__file__).parent
    _APP    = pathlib.Path(__file__).parent

# ── L2CS-Net ─────────────────────────────────────────────────────────────────
L2CS_DIR = _BUNDLE / "L2CS-Net"
WEIGHTS   = _BUNDLE / "L2CS-Net" / "models" / "Gaze360" / "L2CSNet_gaze360.pkl"
if not getattr(sys, 'frozen', False):
    sys.path.insert(0, str(L2CS_DIR))
from l2cs.utils import prep_input_numpy, getArch  # noqa: E402

# ── MediaPipe model ──────────────────────────────────────────────────────────
MP_MODEL_PATH = str(_BUNDLE / "face_landmarker.task")

# ── Calibration save file ────────────────────────────────────────────────────
CALIB_PATH = _APP / "calibration.npz"


def save_calibration(features: np.ndarray, screen_pts: np.ndarray):
    np.savez(str(CALIB_PATH), features=features, screen_pts=screen_pts)
    print(f"Calibration saved to {CALIB_PATH}  "
          f"({len(features)} samples, "
          f"{len(np.unique(screen_pts, axis=0))} points)")


def load_calibration():
    """Returns (features, screen_pts) or (None, None) if no save exists."""
    if not CALIB_PATH.exists():
        return None, None
    data = np.load(str(CALIB_PATH))
    return data["features"], data["screen_pts"]

# ── TCP gaze server ─────────────────────────────────────────────────────────
class GazeServer:
    """Streams gaze positions to connected TCP clients on localhost:7070."""

    def __init__(self, host: str = "localhost", port: int = 7070):
        self._clients = []
        self._lock = threading.Lock()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(4)
        self._sock.settimeout(1.0)
        self._alive = True
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()
        print(f"GazeServer listening on {host}:{port}")

    def _accept_loop(self):
        while self._alive:
            try:
                conn, addr = self._sock.accept()
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                with self._lock:
                    self._clients.append(conn)
                print(f"GazeServer: client connected from {addr}")
            except socket.timeout:
                continue
            except OSError:
                break

    def broadcast(self, x: float, y: float):
        msg = (json.dumps({"x": x, "y": y}) + "\n").encode()
        with self._lock:
            alive = []
            for c in self._clients:
                try:
                    c.sendall(msg)
                    alive.append(c)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    try:
                        c.close()
                    except OSError:
                        pass
            self._clients = alive

    def close(self):
        self._alive = False
        with self._lock:
            for c in self._clients:
                try:
                    c.close()
                except OSError:
                    pass
            self._clients.clear()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


# ── Iris landmark indices ────────────────────────────────────────────────────
L_INNER, L_OUTER, L_IRIS = 133, 33, 468
R_INNER, R_OUTER, R_IRIS = 362, 263, 473


# ─────────────────────────────────────────────────────────────────────────────
# L2CS-Net gaze estimator
# ─────────────────────────────────────────────────────────────────────────────
class L2CSGazeEstimator:
    """
    BGR face crop -> (pitch, yaw) in radians.
    L2CS-Net ResNet50 trained on Gaze360.
    """

    def __init__(self, weights_path: pathlib.Path, device: str = "cpu"):
        self.device = device
        self.model  = getArch("ResNet50", 90)
        self.model.load_state_dict(
            torch.load(str(weights_path), map_location=device))
        self.model.to(device).eval()
        self.softmax    = nn.Softmax(dim=1)
        self.idx_tensor = torch.FloatTensor(list(range(90))).to(device)

    def predict(self, face_bgr: np.ndarray):
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        img      = prep_input_numpy(cv2.resize(face_rgb, (224, 224)), self.device)
        with torch.no_grad():
            yaw_l, pitch_l = self.model(img)          # model.py returns (yaw, pitch)
        pitch = float(torch.sum(self.softmax(pitch_l) * self.idx_tensor, dim=1) * 4 - 180)
        yaw   = float(torch.sum(self.softmax(yaw_l)   * self.idx_tensor, dim=1) * 4 - 180)
        return pitch * (np.pi / 180.0), yaw * (np.pi / 180.0)


class AsyncGazeEstimator:
    """
    Runs L2CSGazeEstimator in a background daemon thread.
    PyTorch releases the GIL so it truly runs in parallel.
    """

    def __init__(self, estimator: L2CSGazeEstimator):
        self._est    = estimator
        self._q      = queue.Queue(maxsize=1)
        self._lock   = threading.Lock()
        self._result = None
        self._alive  = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        while self._alive:
            try:
                crop = self._q.get(timeout=0.05)
                result = self._est.predict(crop)
                with self._lock:
                    self._result = result
            except queue.Empty:
                continue
            except Exception:
                pass

    def submit(self, crop: np.ndarray):
        try:
            while not self._q.empty():
                self._q.get_nowait()
            self._q.put_nowait(crop.copy())
        except Exception:
            pass

    def get_result(self):
        with self._lock:
            return self._result

    def close(self):
        self._alive = False
        self._thread.join(timeout=2.0)


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction
# ─────────────────────────────────────────────────────────────────────────────
def get_face_crop(frame_bgr: np.ndarray, landmarks, padding: float = 0.20):
    """Return face bbox crop; None if invalid."""
    h, w = frame_bgr.shape[:2]
    xs   = [lm.x for lm in landmarks]
    ys   = [lm.y for lm in landmarks]
    bw   = max(xs) - min(xs)
    bh   = max(ys) - min(ys)
    x1 = max(0, int((min(xs) - bw * padding) * w))
    x2 = min(w, int((max(xs) + bw * padding) * w))
    y1 = max(0, int((min(ys) - bh * padding) * h))
    y2 = min(h, int((max(ys) + bh * padding) * h))
    if x2 - x1 < 32 or y2 - y1 < 32:
        return None
    return frame_bgr[y1:y2, x1:x2]


def get_iris_features(landmarks, img_w: int, img_h: int,
                      pitch_l2cs: float, yaw_l2cs: float):
    """
    Returns 6-element feature vector:
      [la_x, la_y, ra_x, ra_y, pitch_l2cs, yaw_l2cs]

    Iris ratios encode where within the eye the iris sits (high sensitivity
    to gaze direction, ~0.0-1.0 range).
    L2CS-Net pitch/yaw capture head-pose-aware gaze (replaces the old
    geometric proxy that drifted with head rotation).
    """
    if len(landmarks) < 478:
        return None

    def lm(i):
        return np.array([landmarks[i].x * img_w, landmarks[i].y * img_h])

    l_iris  = lm(L_IRIS);  l_inner = lm(L_INNER);  l_outer = lm(L_OUTER)
    r_iris  = lm(R_IRIS);  r_inner = lm(R_INNER);  r_outer = lm(R_OUTER)
    l_w = np.linalg.norm(l_inner - l_outer) + 1e-6
    r_w = np.linalg.norm(r_outer - r_inner) + 1e-6

    def ratio(iris, ca, cb, span):
        ax = (cb - ca) / span
        pe = np.array([-ax[1], ax[0]])
        d  = iris - ca
        return np.array([np.dot(d, ax) / span, np.dot(d, pe) / span])

    lr = ratio(l_iris, l_outer, l_inner, l_w)
    rr = ratio(r_iris, r_inner, r_outer, r_w)

    return np.array([lr[0], lr[1], rr[0], rr[1], pitch_l2cs, yaw_l2cs])


# ─────────────────────────────────────────────────────────────────────────────
# Gaze mapper
# ─────────────────────────────────────────────────────────────────────────────
class GazeMapper:
    """
    Degree-2 polynomial Ridge regression:
      6 raw features -> 21 polynomial terms -> (screen_x, screen_y)

    Iris features (a,b,c,d) get degree-2 expansion for intra-eye sensitivity.
    L2CS-Net pitch/yaw are included linearly + cross-terms with iris x-coords
    so the model can correct for residual head-rotation artefacts.
    """

    def __init__(self):
        self._cx = self._cy = None
        self._Xm = self._Xs = self._ym = self._ys = None
        self._train_feats = None
        self._train_pts   = None

    @staticmethod
    def _phi(F: np.ndarray) -> np.ndarray:
        rows = []
        for f in F:
            a, b, c, d, pitch, yaw = f
            rows.append([
                1,
                # iris linear
                a, b, c, d,
                # iris degree-2
                a*a, b*b, c*c, d*d,
                a*b, a*c, a*d, b*c, b*d, c*d,
                # L2CS-Net pose (linear)
                pitch, yaw,
                # iris-x × pose cross-terms
                a*yaw, a*pitch,
                c*yaw, c*pitch,
            ])
        return np.array(rows, dtype=np.float64)

    def fit(self, features: np.ndarray, screen_pts: np.ndarray):
        # Store raw data so add_corrections can re-fit with extras
        self._train_feats = np.array(features, dtype=np.float64)
        self._train_pts   = np.array(screen_pts, dtype=np.float64)

        MAX_PER_PT = 25

        pts = np.array(screen_pts, dtype=np.float64)
        unique = np.unique(pts, axis=0)
        tf, tp = [], []
        for upt in unique:
            idx = np.where(np.all(pts == upt, axis=1))[0]
            if len(idx) > MAX_PER_PT:
                idx = np.random.choice(idx, MAX_PER_PT, replace=False)
            tf.extend(features[idx])
            tp.extend(pts[idx])
        features = np.array(tf)
        pts      = np.array(tp)

        X = self._phi(features)

        self._Xm = X.mean(axis=0);  self._Xs = X.std(axis=0)
        self._Xs[self._Xs < 1e-8]  = 1.0
        Xn = (X - self._Xm) / self._Xs

        self._ym = pts.mean(axis=0); self._ys = pts.std(axis=0)
        self._ys[self._ys < 1e-8]  = 1.0
        yn = (pts - self._ym) / self._ys

        lam = 1e-2
        A   = Xn.T @ Xn + lam * np.eye(Xn.shape[1])
        self._cx = np.linalg.solve(A, Xn.T @ yn[:, 0])
        self._cy = np.linalg.solve(A, Xn.T @ yn[:, 1])

    def predict(self, feat: np.ndarray):
        if self._cx is None:
            return None
        phi_n = (self._phi(feat[np.newaxis])[0] - self._Xm) / self._Xs
        sx = float(np.dot(phi_n, self._cx)) * self._ys[0] + self._ym[0]
        sy = float(np.dot(phi_n, self._cy)) * self._ys[1] + self._ym[1]
        return sx, sy

    def add_corrections(self, corr_feats: np.ndarray, corr_pts: np.ndarray):
        """
        Append correction samples to the training set and refit.
        corr_feats: Nx6, corr_pts: Nx2  (pixel coords)
        """
        # Combine original training data (reconstructed from norm params)
        # with new correction samples, then refit.
        # We store the raw training arrays for this purpose.
        combined_feats = np.vstack([self._train_feats, corr_feats])
        combined_pts   = np.vstack([self._train_pts,   corr_pts])
        self.fit(combined_feats, combined_pts)


# ─────────────────────────────────────────────────────────────────────────────
# MediaPipe wrapper
# ─────────────────────────────────────────────────────────────────────────────
class FaceLandmarkerWrapper:
    def __init__(self, model_path: str):
        self._lock   = threading.Lock()
        self._result = None
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            running_mode=mp_vision.RunningMode.LIVE_STREAM,
            result_callback=self._cb,
        )
        self._lm = mp_vision.FaceLandmarker.create_from_options(opts)

    def _cb(self, result, _img, _ts):
        with self._lock:
            self._result = result

    def detect_async(self, frame_bgr: np.ndarray, ts_ms: int):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._lm.detect_async(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)

    def get_result(self):
        with self._lock:
            return self._result

    def close(self):
        self._lm.close()


# ─────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ─────────────────────────────────────────────────────────────────────────────
def draw_dot(surface, x, y, radius=18, color=(255, 50, 50)):
    pygame.draw.circle(surface, color, (int(x), int(y)), radius)
    pygame.draw.circle(surface, (255, 255, 255), (int(x), int(y)), radius // 3)


def draw_target(surface, x, y, color=(50, 220, 50)):
    pygame.draw.circle(surface, color, (x, y), 20, 3)
    pygame.draw.circle(surface, color, (x, y), 5)
    pygame.draw.line(surface, color, (x - 30, y), (x + 30, y), 2)
    pygame.draw.line(surface, color, (x, y - 30), (x, y + 30), 2)


# ─────────────────────────────────────────────────────────────────────────────
# Calibration
# ─────────────────────────────────────────────────────────────────────────────
HEAD_POSES = [
    "HEAD STRAIGHT",
    "HEAD TURNED LEFT  (~15 deg)",
    "HEAD TURNED RIGHT (~15 deg)",
    "CHIN DOWN  (tilt slightly down)",
    "CHIN UP    (tilt slightly up)",
]


def _calib_one_pass(screen, cap, detector, async_gaze, sw, sh,
                    targets, pose_label, pass_idx, total_passes,
                    font_big, font_sm, font_xs):
    """
    Collect samples for all targets in a single head-pose pass.
    Returns list of (feat, [tx,ty]) pairs, or None on abort.
    Head must be momentarily still during collection (stability filter).
    """
    YAW_STABLE_THRESH = 0.25   # rad std over last 5 samples

    collected_pairs = []

    for pt_idx, (tx, ty) in enumerate(targets):
        samples    = []
        recording  = False
        last_frame = None
        recent_yaw = []
        stable     = False

        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return None
                    if event.key == pygame.K_SPACE:
                        if not recording:
                            recording = True
                        else:
                            recording = False
                            break
            else:
                ret, frame = cap.read()
                if ret:
                    last_frame = frame
                    detector.detect_async(frame, int(time.time() * 1000))
                time.sleep(0.02)

                result = detector.get_result()
                if result and result.face_landmarks and last_frame is not None:
                    lms  = result.face_landmarks[0]
                    h, w = last_frame.shape[:2]
                    crop = get_face_crop(last_frame, lms)
                    if crop is not None:
                        async_gaze.submit(crop)

                    gaze_l2cs = async_gaze.get_result()
                    if gaze_l2cs is not None:
                        pitch_l2cs, yaw_l2cs = gaze_l2cs
                        recent_yaw.append(yaw_l2cs)
                        if len(recent_yaw) > 5:
                            recent_yaw.pop(0)
                        stable = (len(recent_yaw) >= 5 and
                                  np.std(recent_yaw) < YAW_STABLE_THRESH)

                        if recording and stable:
                            feat = get_iris_features(lms, w, h, pitch_l2cs, yaw_l2cs)
                            if feat is not None:
                                samples.append(feat)

                # Draw
                screen.fill((255, 255, 255))
                draw_target(screen, tx, ty,
                            color=(0, 180, 0) if recording else (0, 80, 200))

                pass_lbl = font_xs.render(
                    f"Pass {pass_idx}/{total_passes}: {pose_label}",
                    True, (100, 80, 0))
                screen.blit(pass_lbl, (sw // 2 - pass_lbl.get_width() // 2, 20))

                if not recording:
                    l1 = font_big.render(
                        f"Point {pt_idx + 1}/{len(targets)}",
                        True, (20, 20, 20))
                    l2 = font_sm.render(
                        "Stare at cross, hold this head pose  --  SPACE to record",
                        True, (30, 100, 30))
                    screen.blit(l1, l1.get_rect(center=(sw // 2, sh // 2 - 30)))
                    screen.blit(l2, l2.get_rect(center=(sw // 2, sh // 2 + 20)))
                else:
                    l1 = font_big.render("* RECORDING", True, (0, 160, 0))
                    l2 = font_sm.render(
                        f"{len(samples)} samples  --  SPACE to finish",
                        True, (0, 120, 0))
                    screen.blit(l1, l1.get_rect(center=(sw // 2, sh // 2 - 30)))
                    screen.blit(l2, l2.get_rect(center=(sw // 2, sh // 2 + 20)))

                    ind_col  = (0, 160, 0) if stable else (200, 0, 0)
                    ind_text = "HEAD STABLE" if stable else "HEAD MOVING -- hold still"
                    ind_surf = font_xs.render(ind_text, True, ind_col)
                    screen.blit(ind_surf,
                                ind_surf.get_rect(center=(sw // 2, sh // 2 + 55)))

                pygame.display.flip()
                continue

            break  # SPACE to finish point

        if not samples:
            msg = font_big.render(
                "No stable samples! Keep head still.", True, (180, 0, 0))
            screen.fill((255, 255, 255))
            screen.blit(msg, msg.get_rect(center=(sw // 2, sh // 2)))
            pygame.display.flip()
            time.sleep(2)
            continue

        for feat in samples:
            collected_pairs.append((feat, [tx, ty]))

    return collected_pairs


def calibration_phase(screen, cap, detector, async_gaze, sw, sh):
    """
    Multi-pass calibration: each pass uses a different head orientation.
    This teaches the model to predict screen position regardless of head pose.

    Pass 1 (required): head straight
    Passes 2-5 (optional): different head orientations
    ENTER to start next pass, ESC to finish calibrating.
    """
    font_big = pygame.font.SysFont(None, 52)
    font_sm  = pygame.font.SysFont(None, 34)
    font_xs  = pygame.font.SysFont(None, 26)

    ex, ey   = sw // 30,       sh // 20         # tight edge margin (~3% / 5%)
    ix, iy   = int(sw * 0.25), int(sh * 0.25)  # outer inner ring ~25%
    mx, my   = int(sw * 0.50), int(sh * 0.50)  # centre
    qx, qy   = int(sw * 0.12), int(sh * 0.12)  # close-edge ring ~12%
    targets = [
        # ── tight outer edges (8 pts) ────────────────────────────────────
        (ex,       ey),       (sw // 2,  ey),       (sw - ex, ey),
        (ex,       sh // 2),                         (sw - ex, sh // 2),
        (ex,       sh - ey),  (sw // 2,  sh - ey),  (sw - ex, sh - ey),
        # ── close-edge ring ~12% inset (8 pts) ───────────────────────────
        (qx,       qy),       (sw // 2,  qy),        (sw - qx, qy),
        (qx,       sh // 2),                          (sw - qx, sh // 2),
        (qx,       sh - qy),  (sw // 2,  sh - qy),   (sw - qx, sh - qy),
        # ── inner ring ~25% inset (4 pts) ────────────────────────────────
        (ix,       iy),       (sw - ix,  iy),
        (ix,       sh - iy),  (sw - ix,  sh - iy),
        # ── mid-edge quarters (4 pts) ────────────────────────────────────
        (sw // 4,  sh // 4),  (sw * 3 // 4, sh // 4),
        (sw // 4,  sh * 3 // 4), (sw * 3 // 4, sh * 3 // 4),
        # ── centre (1 pt) ─────────────────────────────────────────────────
        (mx,       my),
    ]

    all_features   = []
    all_screen_pts = []

    for pass_idx, pose_label in enumerate(HEAD_POSES, start=1):
        # ── Between-pass instruction screen ─────────────────────────────────
        screen.fill((255, 255, 255))
        title = font_big.render(
            f"Pass {pass_idx}/{len(HEAD_POSES)}: {pose_label}",
            True, (140, 80, 0))
        if pass_idx == 1:
            sub1 = font_sm.render(
                "Keep your head in this position for all 5 points.",
                True, (30, 30, 30))
            sub2 = font_sm.render(
                "ENTER to begin  --  ESC to skip remaining passes",
                True, (30, 100, 30))
        else:
            sub1 = font_sm.render(
                f"Move your head to: {pose_label}",
                True, (30, 30, 30))
            sub2 = font_sm.render(
                "ENTER to begin  --  ESC to finish calibration now",
                True, (30, 100, 30))
        screen.blit(title, title.get_rect(center=(sw // 2, sh // 2 - 60)))
        screen.blit(sub1,  sub1.get_rect(center=(sw // 2, sh // 2)))
        screen.blit(sub2,  sub2.get_rect(center=(sw // 2, sh // 2 + 50)))
        pygame.display.flip()

        # Wait for ENTER or ESC
        waiting = True
        skip_pass = False
        while waiting:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None, None
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        if pass_idx == 1:
                            return None, None   # abort entirely
                        skip_pass = True        # done with passes
                        waiting = False
                    elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        waiting = False
            time.sleep(0.02)

        if skip_pass:
            break   # user is happy with passes so far

        # ── Run this pass ────────────────────────────────────────────────────
        pairs = _calib_one_pass(
            screen, cap, detector, async_gaze, sw, sh,
            targets, pose_label, pass_idx, len(HEAD_POSES),
            font_big, font_sm, font_xs)

        if pairs is None:
            if pass_idx == 1:
                return None, None   # first pass abort = full abort
            break   # later pass abort = use what we have

        for feat, spt in pairs:
            all_features.append(feat)
            all_screen_pts.append(spt)

        print(f"Pass {pass_idx} ({pose_label}): "
              f"{len(pairs)} samples collected.")

    if len(all_features) < 6:
        return None, None

    feats = np.array(all_features, dtype=np.float64)
    pts   = np.array(all_screen_pts, dtype=np.float64)

    names = ["la_x", "la_y", "ra_x", "ra_y", "pitch_l2cs", "yaw_l2cs"]
    print("\nFeature ranges over all calibration passes:")
    for i, n in enumerate(names):
        print(f"  {n:12s}: [{feats[:, i].min():.4f}, {feats[:, i].max():.4f}]"
              f"  std={feats[:, i].std():.4f}")

    return feats, pts


# ─────────────────────────────────────────────────────────────────────────────
# Heatmap
# ─────────────────────────────────────────────────────────────────────────────
def build_heatmap_surface(heatmap, sw, sh):
    if heatmap.max() < 1:
        return None
    blurred = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=20)
    norm    = np.clip(blurred / blurred.max() * 255, 0, 255).astype(np.uint8)
    colored = cv2.cvtColor(
        cv2.applyColorMap(norm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    hm_rgb = cv2.resize(colored, (sw, sh), interpolation=cv2.INTER_LINEAR)
    hm_a   = cv2.resize(norm,    (sw, sh), interpolation=cv2.INTER_LINEAR)
    alpha  = np.clip(hm_a.astype(np.float32) * 0.85, 0, 210).astype(np.uint8)
    surf   = pygame.image.frombuffer(
        np.dstack([hm_rgb, alpha]).tobytes(), (sw, sh), "RGBA")
    return surf.convert_alpha()


# ─────────────────────────────────────────────────────────────────────────────
# Tracking
# ─────────────────────────────────────────────────────────────────────────────
def tracking_phase(screen, cap, detector, async_gaze, mapper, sw, sh,
                    server=None):
    """
    Main tracking loop.

    Online refinement (SPACE key):
      - Hold SPACE to collect ~1 second of samples at your current gaze point.
      - When SPACE is released, those samples are labelled with the dot's
        current position and the model is immediately refitted.
      - Use this to nudge the dot toward where you're actually looking.
    """
    font    = pygame.font.SysFont(None, 34)
    font_sm = pygame.font.SysFont(None, 28)
    clock   = pygame.time.Clock()

    smooth_x, smooth_y = float(sw // 2), float(sh // 2)
    alpha_s = 0.30

    scale        = 4
    hm_w, hm_h  = sw // scale, sh // scale
    heatmap      = np.zeros((hm_h, hm_w), dtype=np.float32)
    heatmap_surf = None
    show_heatmap = False
    heatmap_dirty = False
    frame_count  = 0

    # Online-refinement state
    refine_active    = False
    refine_feats     = []   # feature vectors collected during SPACE hold
    refine_target_x  = 0.0
    refine_target_y  = 0.0
    # Accumulated correction samples (persist across refinement sessions)
    correction_feats = []
    correction_pts   = []

    running     = True
    recalibrate = False
    last_frame  = None
    last_feat   = None

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif event.key == pygame.K_c:
                    recalibrate = True
                    running = False
                elif event.key == pygame.K_h:
                    show_heatmap = not show_heatmap
                elif event.key == pygame.K_r:
                    heatmap[:] = 0
                    heatmap_surf = None
                elif event.key == pygame.K_SPACE:
                    # Start refinement collection
                    refine_active   = True
                    refine_feats    = []
                    refine_target_x = smooth_x
                    refine_target_y = smooth_y
            if event.type == pygame.KEYUP:
                if event.key == pygame.K_SPACE and refine_active:
                    refine_active = False
                    if len(refine_feats) >= 5:
                        # Label collected features with the dot's position
                        tx = int(round(refine_target_x))
                        ty = int(round(refine_target_y))
                        for f in refine_feats:
                            correction_feats.append(f)
                            correction_pts.append([tx, ty])
                        # Refit mapper with original + correction samples
                        mapper.add_corrections(
                            np.array(correction_feats),
                            np.array(correction_pts))
                        # Persist the improved calibration
                        save_calibration(mapper._train_feats, mapper._train_pts)
                        print(f"Refinement: added {len(refine_feats)} samples "
                              f"at ({tx},{ty}). "
                              f"Total corrections: {len(correction_feats)}")

        ret, frame = cap.read()
        if ret:
            last_frame = frame
            detector.detect_async(frame, int(time.time() * 1000))

        result = detector.get_result()
        if result and result.face_landmarks and last_frame is not None:
            lms  = result.face_landmarks[0]
            h, w = last_frame.shape[:2]
            crop = get_face_crop(last_frame, lms)
            if crop is not None:
                async_gaze.submit(crop)

            gaze_l2cs = async_gaze.get_result()
            if gaze_l2cs is not None:
                pitch_l2cs, yaw_l2cs = gaze_l2cs
                feat = get_iris_features(lms, w, h, pitch_l2cs, yaw_l2cs)
                if feat is not None:
                    last_feat = feat
                    gaze_pt   = mapper.predict(feat)
                    if gaze_pt is not None:
                        gx = max(0.0, min(float(sw - 1), gaze_pt[0]))
                        gy = max(0.0, min(float(sh - 1), gaze_pt[1]))
                        smooth_x = alpha_s * gx + (1 - alpha_s) * smooth_x
                        smooth_y = alpha_s * gy + (1 - alpha_s) * smooth_y

                        heatmap *= 0.985
                        hx = min(int(smooth_x / scale), hm_w - 1)
                        hy = min(int(smooth_y / scale), hm_h - 1)
                        heatmap[hy, hx] += 1.0
                        heatmap_dirty = True

                        if server is not None:
                            server.broadcast(smooth_x, smooth_y)

                    # Collect for active refinement
                    if refine_active:
                        refine_feats.append(feat)

        frame_count += 1
        if show_heatmap and heatmap_dirty and frame_count % 8 == 0:
            heatmap_surf  = build_heatmap_surface(heatmap, sw, sh)
            heatmap_dirty = False

        screen.fill((255, 255, 255))
        if show_heatmap and heatmap_surf:
            screen.blit(heatmap_surf, (0, 0))

        hint = font.render(
            "Q=quit  C=recalib  H=heatmap  R=reset  SPACE=refine(hold)",
            True, (80, 80, 80))
        screen.blit(hint, (10, 10))

        if refine_active:
            msg = font_sm.render(
                f"Stare at where you WANT the dot  --  release SPACE to lock  "
                f"({len(refine_feats)} samples)",
                True, (160, 100, 0))
            screen.blit(msg, msg.get_rect(center=(sw // 2, sh - 40)))
            # Draw refinement target circle at dot position
            pygame.draw.circle(screen, (200, 130, 0),
                               (int(smooth_x), int(smooth_y)), 30, 3)

        draw_dot(screen, smooth_x, smooth_y)
        pygame.display.flip()
        clock.tick(60)

    return recalibrate


# ─────────────────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not os.path.exists(MP_MODEL_PATH):
        print(f"ERROR: MediaPipe model not found at {MP_MODEL_PATH}")
        sys.exit(1)
    if not WEIGHTS.exists():
        print(f"ERROR: L2CS-Net weights not found at {WEIGHTS}")
        sys.exit(1)

    print("Loading L2CS-Net (ResNet50, Gaze360)...", end=" ", flush=True)
    gaze_est   = L2CSGazeEstimator(WEIGHTS)
    async_gaze = AsyncGazeEstimator(gaze_est)
    print("done.")

    detector = FaceLandmarkerWrapper(MP_MODEL_PATH)

    pygame.init()
    info = pygame.display.Info()
    sw, sh = info.current_w, info.current_h
    screen = pygame.display.set_mode((sw, sh), pygame.FULLSCREEN)
    pygame.display.set_caption("Gaze Tracker")
    pygame.mouse.set_visible(False)

    mapper = GazeMapper()
    server = GazeServer()

    try:
        # ── Try to load saved calibration ────────────────────────────────────
        saved_feats, saved_pts = load_calibration()
        if saved_feats is not None:
            # Show "use saved / recalibrate" prompt
            font_b = pygame.font.SysFont(None, 52)
            font_s = pygame.font.SysFont(None, 34)
            screen.fill((255, 255, 255))
            l1 = font_b.render("Saved calibration found", True, (20, 20, 20))
            l2 = font_s.render(
                f"{len(saved_feats)} samples  |  "
                f"{len(np.unique(saved_pts, axis=0))} points",
                True, (60, 60, 60))
            l3 = font_s.render(
                "ENTER = use saved   C = recalibrate",
                True, (30, 100, 30))
            screen.blit(l1, l1.get_rect(center=(sw // 2, sh // 2 - 60)))
            screen.blit(l2, l2.get_rect(center=(sw // 2, sh // 2)))
            screen.blit(l3, l3.get_rect(center=(sw // 2, sh // 2 + 50)))
            pygame.display.flip()

            use_saved = None
            while use_saved is None:
                for event in pygame.event.get():
                    if event.type == pygame.KEYDOWN:
                        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                            use_saved = True
                        elif event.key == pygame.K_c:
                            use_saved = False
                        elif event.key in (pygame.K_q, pygame.K_ESCAPE):
                            use_saved = False
                time.sleep(0.02)

            if use_saved:
                mapper.fit(saved_feats, saved_pts)
                print(f"Loaded saved calibration: {len(saved_feats)} samples.")
                redo = tracking_phase(
                    screen, cap, detector, async_gaze, mapper, sw, sh,
                    server)
                if not redo:
                    raise SystemExit

        # ── Calibration / tracking loop ───────────────────────────────────────
        while True:
            features, screen_pts = calibration_phase(
                screen, cap, detector, async_gaze, sw, sh)
            if features is None or len(features) < 6:
                print("Calibration aborted or too few samples.")
                break
            mapper.fit(features, screen_pts)
            save_calibration(features, screen_pts)
            n_pts = len(np.unique(screen_pts, axis=0))
            print(f"Calibration done -- {len(features)} samples, {n_pts} points.")
            redo = tracking_phase(
                screen, cap, detector, async_gaze, mapper, sw, sh,
                server)
            if not redo:
                break
    finally:
        server.close()
        pygame.mouse.set_visible(True)
        pygame.quit()
        async_gaze.close()
        detector.close()
        cap.release()
        print("Done.")


if __name__ == "__main__":
    main()
