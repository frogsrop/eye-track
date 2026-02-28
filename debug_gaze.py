"""
Debug tool — shows raw iris + head-pose features in real time.
Look at the centre of the screen, then slowly rotate your head left/right/up/down.
Watch which values change and how much.
Press Q to quit.
"""

import time
import threading
import json
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODEL_PATH     = "face_landmarker.task"
SCREENSHOT_PATH = "debug_screen.png"   # Claude reads this
STATS_PATH      = "debug_stats.json"   # Claude reads this

L_INNER, L_OUTER, L_IRIS = 133, 33, 468
R_INNER, R_OUTER, R_IRIS = 362, 263, 473


# ── detector (same as main script) ───────────────────────────────────────────
class Detector:
    def __init__(self):
        self._lock = threading.Lock()
        self._result = None
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            running_mode=mp_vision.RunningMode.LIVE_STREAM,
            result_callback=self._cb,
        )
        self._lm = mp_vision.FaceLandmarker.create_from_options(options)

    def _cb(self, r, img, ts):
        with self._lock:
            self._result = r

    def send(self, frame_bgr, ts):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._lm.detect_async(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

    def get(self):
        with self._lock:
            return self._result

    def close(self):
        self._lm.close()


# ── feature extraction (mirrors main script exactly) ─────────────────────────
def extract(landmarks, img_w, img_h):
    if len(landmarks) < 478:
        return None

    def p(i):
        return np.array([landmarks[i].x * img_w, landmarks[i].y * img_h])

    # iris ratios
    l_iris, l_inner, l_outer = p(L_IRIS), p(L_INNER), p(L_OUTER)
    r_iris, r_inner, r_outer = p(R_IRIS), p(R_INNER), p(R_OUTER)
    l_w = np.linalg.norm(l_inner - l_outer) + 1e-6
    r_w = np.linalg.norm(r_outer - r_inner) + 1e-6

    def ratio(iris, ca, cb, span):
        ax = (cb - ca) / span
        pe = np.array([-ax[1], ax[0]])
        d = iris - ca
        return np.dot(d, ax) / span, np.dot(d, pe) / span

    la_x, la_y = ratio(l_iris, l_outer, l_inner, l_w)
    ra_x, ra_y = ratio(r_iris, r_inner, r_outer, r_w)

    # head pose proxies
    nose    = p(1)
    le      = (p(33)  + p(133)) / 2
    re      = (p(263) + p(362)) / 2
    eye_mid = (le + re) / 2
    ied     = np.linalg.norm(re - le) + 1e-6
    chin    = p(152)
    fh      = abs(chin[1] - eye_mid[1]) + 1e-6

    yaw   = (nose[0] - eye_mid[0]) / ied
    pitch = (nose[1] - eye_mid[1]) / fh

    return dict(la_x=la_x, la_y=la_y, ra_x=ra_x, ra_y=ra_y, yaw=yaw, pitch=pitch)


# ── rolling history for sparklines ───────────────────────────────────────────
HIST = 120

class History:
    def __init__(self, keys):
        self.keys = keys
        self.data = {k: [] for k in keys}

    def push(self, vals):
        for k in self.keys:
            self.data[k].append(vals[k])
            if len(self.data[k]) > HIST:
                self.data[k].pop(0)

    def sparkline(self, key, x, y, w, h, canvas, color):
        d = self.data[key]
        if len(d) < 2:
            return
        mn, mx = min(d), max(d)
        rng = mx - mn if mx != mn else 0.001
        pts = []
        for i, v in enumerate(d):
            px = x + int(i / HIST * w)
            py = y + h - int((v - mn) / rng * h)
            pts.append((px, py))
        for i in range(len(pts) - 1):
            cv2.line(canvas, pts[i], pts[i + 1], color, 1)
        # current value label
        cv2.putText(canvas, f"{d[-1]:+.3f}", (x + w + 4, y + h // 2 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        # min/max
        cv2.putText(canvas, f"{mn:.2f}", (x, y + h + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)
        cv2.putText(canvas, f"{mx:.2f}", (x + w - 25, y + h + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)


# ── draw iris & landmarks on camera frame ────────────────────────────────────
def draw_landmarks(frame, landmarks, img_w, img_h):
    pts = {
        L_IRIS: (0, 255, 255), L_OUTER: (0, 200, 0), L_INNER: (0, 200, 0),
        R_IRIS: (0, 255, 255), R_OUTER: (200, 0, 0), R_INNER: (200, 0, 0),
        1: (200, 200, 0),   # nose tip
        152: (200, 0, 200), # chin
    }
    for idx, col in pts.items():
        lm = landmarks[idx]
        x, y = int(lm.x * img_w), int(lm.y * img_h)
        cv2.circle(frame, (x, y), 3, col, -1)

    # eye lines
    def px(i): return (int(landmarks[i].x * img_w), int(landmarks[i].y * img_h))
    cv2.line(frame, px(L_OUTER), px(L_INNER), (0, 200, 0), 1)
    cv2.line(frame, px(R_INNER), px(R_OUTER), (200, 0, 0), 1)


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    det = Detector()

    KEYS   = ["la_x", "la_y", "ra_x", "ra_y", "yaw", "pitch"]
    COLORS = [
        (0,   220, 100),   # la_x  green
        (0,   160,  60),   # la_y  dark green
        (50,  150, 255),   # ra_x  blue
        (30,  100, 200),   # ra_y  dark blue
        (255, 180,   0),   # yaw   yellow
        (255,  80,   0),   # pitch orange
    ]
    hist = History(KEYS)

    PANEL_W = 500
    SPARK_W = 260
    SPARK_H = 35
    ROW_H   = 60

    STEPS = [
        ("HEAD STRAIGHT",  "Eyes on CENTER of screen"),
        ("TURN LEFT",      "Eyes still on CENTER"),
        ("HEAD STRAIGHT",  "Eyes on CENTER of screen"),
        ("TURN RIGHT",     "Eyes still on CENTER"),
        ("HEAD STRAIGHT",  "Eyes on CENTER of screen"),
        ("TILT UP",        "Eyes still on CENTER"),
        ("HEAD STRAIGHT",  "Eyes on CENTER of screen"),
        ("TILT DOWN",      "Eyes still on CENTER"),
        ("HEAD STRAIGHT",  "Eyes on CENTER of screen"),
    ]
    STEP_DURATION = 3.5   # seconds per step

    print("Debug running — follow the on-screen instructions.")
    print(f"Screenshot auto-saves to:  {SCREENSHOT_PATH}")
    print(f"Stats auto-saves to:       {STATS_PATH}")
    print("Press Q to quit.")

    last_save  = 0
    test_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        ts = int(time.time() * 1000)
        det.send(frame, ts)

        result = det.get()
        feats = None
        if result and result.face_landmarks:
            h, w = frame.shape[:2]
            draw_landmarks(frame, result.face_landmarks[0], w, h)
            feats = extract(result.face_landmarks[0], w, h)
            if feats:
                hist.push(feats)

        # ── build side panel ─────────────────────────────────────────────
        panel_h = frame.shape[0]
        panel = np.zeros((panel_h, PANEL_W, 3), dtype=np.uint8)

        cv2.putText(panel, "Feature  (head rotating — should stay stable if working)",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        for i, (key, color) in enumerate(zip(KEYS, COLORS)):
            y0 = 35 + i * ROW_H
            # label
            cv2.putText(panel, key, (8, y0 + SPARK_H // 2 + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
            # sparkline
            sx = 90
            hist.sparkline(key, sx, y0, SPARK_W, SPARK_H, panel, color)

            # variance badge (how much this feature wobbles)
            d = hist.data[key]
            if len(d) > 5:
                var = np.std(d[-30:])
                badge_col = (0, 200, 0) if var < 0.01 else (0, 165, 255) if var < 0.03 else (0, 0, 220)
                cv2.putText(panel, f"std={var:.3f}", (sx + SPARK_W + 55, y0 + SPARK_H // 2 + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, badge_col, 1)

        cv2.putText(panel,
                    "Green std = stable  Orange = some drift  Red = large drift",
                    (8, panel_h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 140, 140), 1)

        # ── fixation cross — stare at this dot, don't move your eyes ─────
        fx, fy = PANEL_W // 2, panel_h - 12
        cv2.circle(panel, (fx, fy), 8, (0, 0, 220), -1)
        cv2.circle(panel, (fx, fy), 3, (255, 255, 255), -1)
        cv2.line(panel, (fx - 14, fy), (fx + 14, fy), (0, 0, 200), 1)
        cv2.line(panel, (fx, fy - 14), (fx, fy + 14), (0, 0, 200), 1)
        cv2.putText(panel, "STARE HERE", (fx - 38, fy - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 100, 220), 1)

        # ── combine frame + panel ────────────────────────────────────────
        cam_small = cv2.resize(frame, (640, panel_h))

        # ── step instruction banner (drawn on cam_small after resize) ─────
        elapsed     = time.time() - test_start
        total_duration = len(STEPS) * STEP_DURATION
        done = elapsed >= total_duration
        step_idx    = min(int(elapsed / STEP_DURATION), len(STEPS) - 1)
        step_remain = max(0, STEP_DURATION - (elapsed - step_idx * STEP_DURATION))
        head_instr, eye_instr = STEPS[step_idx]

        cv2.rectangle(cam_small, (0, 0), (640, 80), (20, 20, 20), -1)
        if done:
            cv2.putText(cam_small, "ALL DONE! Saving results...",
                        (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 100), 2)
        else:
            cv2.putText(cam_small, f"HEAD: {head_instr}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                        (0, 255, 150) if "STRAIGHT" in head_instr else (0, 180, 255), 2)
            cv2.putText(cam_small, f"EYES: {eye_instr}",
                        (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 50), 1)
            bar_w = int((step_remain / STEP_DURATION) * 638)
            cv2.rectangle(cam_small, (1, 74), (bar_w, 79), (0, 200, 80), -1)
            cv2.putText(cam_small, f"Step {step_idx+1}/{len(STEPS)}",
                        (560, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)

        combined = np.hstack([cam_small, panel])
        cv2.imshow("Gaze Debug — Q to quit", combined)

        # ── auto-save screenshot + stats every second ─────────────────────
        now = time.time()
        if now - last_save >= 1.0:
            last_save = now
            cv2.imwrite(SCREENSHOT_PATH, combined)
            # write stats json
            stats = {}
            for k in KEYS:
                d = hist.data[k]
                if d:
                    stats[k] = {
                        "current": round(d[-1], 4),
                        "mean":    round(float(np.mean(d)), 4),
                        "std":     round(float(np.std(d)), 4),
                        "min":     round(float(np.min(d)), 4),
                        "max":     round(float(np.max(d)), 4),
                    }
            with open(STATS_PATH, "w") as f:
                json.dump(stats, f, indent=2)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or done:
            # save one final screenshot before exiting
            cv2.imwrite(SCREENSHOT_PATH, combined)
            with open(STATS_PATH, "w") as f:
                stats = {}
                for k in KEYS:
                    d = hist.data[k]
                    if d:
                        stats[k] = {
                            "current": round(d[-1], 4),
                            "mean":    round(float(np.mean(d)), 4),
                            "std":     round(float(np.std(d)), 4),
                            "min":     round(float(np.min(d)), 4),
                            "max":     round(float(np.max(d)), 4),
                        }
                json.dump(stats, f, indent=2)
            if done:
                time.sleep(1.5)   # show "ALL DONE" for a moment
            break

    cap.release()
    det.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
