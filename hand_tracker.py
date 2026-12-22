"""
Real-time Hand Landmark Tracker + Interactive Toys (OpenCV + MediaPipe).

Controls:
  H / Click Button - Hide/Show all HUD & landmark overlays (camera + tracking keep running)
  P / Click FX     - Cycle 4-finger portal fill effect (Holo Plasma, Cyber Lens, Matrix Rain, Kaleidoscope)
  X                - Dismiss/clear active or pinned portal
  L                - Toggle landmark index numbers (0-20)
  N                - Toggle landmark names (WRIST, THUMB_TIP, etc.)
  C                - Toggle live 21-landmark coordinates HUD panel
  B                - Toggle hand bounding boxes & handedness labels
  M                - Toggle mirror (horizontal flip)
  F                - Toggle fullscreen
  S                - Save a snapshot to ./snapshots/
  Q / Esc          - Quit

4-Finger Portal Gesture:
  1. Touch BOTH thumbs + BOTH index fingers together -> arms with a glowing ring
  2. Pull all 4 fingers apart -> spawns a live 4-corner resizable window
  3. Pinch all 4 fingers back together -> closes the window
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from hand_stabilizer import HandStabilizer
from portal_box import FourFingerPortal
from portal_fills import EFFECT_NAMES

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"

LANDMARK_NAMES = [
    "WRIST",
    "THUMB_CMC",
    "THUMB_MCP",
    "THUMB_IP",
    "THUMB_TIP",
    "INDEX_MCP",
    "INDEX_PIP",
    "INDEX_DIP",
    "INDEX_TIP",
    "MIDDLE_MCP",
    "MIDDLE_PIP",
    "MIDDLE_DIP",
    "MIDDLE_TIP",
    "RING_MCP",
    "RING_PIP",
    "RING_DIP",
    "RING_TIP",
    "PINKY_MCP",
    "PINKY_PIP",
    "PINKY_DIP",
    "PINKY_TIP",
]

# BGR colors per finger group for crisp visual distinction
FINGER_COLORS = {
    "wrist": (245, 245, 245),   # White
    "thumb": (66, 165, 245),    # Orange-amber
    "index": (102, 230, 120),   # Mint green
    "middle": (245, 210, 66),   # Cyan-sky
    "ring": (235, 130, 220),    # Orchid pink
    "pinky": (110, 120, 255),   # Coral red
}

HAND_CONNECTIONS = [
    (conn.start, conn.end)
    for conn in vision.HandLandmarksConnections.HAND_CONNECTIONS
]


def landmark_color(idx: int) -> tuple[int, int, int]:
    if idx == 0:
        return FINGER_COLORS["wrist"]
    if 1 <= idx <= 4:
        return FINGER_COLORS["thumb"]
    if 5 <= idx <= 8:
        return FINGER_COLORS["index"]
    if 9 <= idx <= 12:
        return FINGER_COLORS["middle"]
    if 13 <= idx <= 16:
        return FINGER_COLORS["ring"]
    return FINGER_COLORS["pinky"]


def ensure_model(model_path: Path) -> Path:
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe HandLandmarker model to {model_path} ...")
    urllib.request.urlretrieve(MODEL_URL, str(model_path))
    print("Model downloaded.")
    return model_path


def open_camera(index: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
    backends = (
        [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY]
        if sys.platform == "win32"
        else [cv2.CAP_ANY]
    )
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            if backend == cv2.CAP_DSHOW:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
    raise RuntimeError(
        f"Could not open camera index {index}. Check that a webcam is connected and not in use."
    )


def draw_translucent_rect(
    frame: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int] = (18, 18, 22),
    alpha: float = 0.68,
) -> None:
    x1, y1 = max(0, pt1[0]), max(0, pt1[1])
    x2, y2 = min(frame.shape[1], pt2[0]), min(frame.shape[0], pt2[1])
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = np.full_like(roi, color, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)


def draw_button(
    frame: np.ndarray,
    rect: tuple[int, int, int, int],
    label: str,
    *,
    accent: tuple[int, int, int] = (90, 220, 255),
    alpha: float = 0.72,
    border_thickness: int = 1,
) -> None:
    x1, y1, x2, y2 = rect
    draw_translucent_rect(frame, (x1, y1), (x2, y2), color=(20, 22, 28), alpha=alpha)
    cv2.rectangle(frame, (x1, y1), (x2, y2), accent, border_thickness, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    tx = x1 + (x2 - x1 - tw) // 2
    ty = y1 + (y2 - y1 + th) // 2
    cv2.putText(
        frame,
        label,
        (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        accent,
        1,
        cv2.LINE_AA,
    )


def point_in_rect(x: int, y: int, rect: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


def draw_hand_landmarks(
    frame: np.ndarray,
    result: vision.HandLandmarkerResult | None,
    *,
    show_indices: bool,
    show_names: bool,
    show_boxes: bool,
    mirrored: bool,
) -> None:
    if result is None or not result.hand_landmarks:
        return

    h, w = frame.shape[:2]

    for hand_idx, landmarks in enumerate(result.hand_landmarks):
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

        hand_label = f"Hand {hand_idx + 1}"
        if result.handedness and hand_idx < len(result.handedness):
            cat = result.handedness[hand_idx][0]
            name = cat.category_name
            if mirrored:
                if name == "Left":
                    name = "Right"
                elif name == "Right":
                    name = "Left"
            hand_label = f"{name} ({cat.score * 100:.0f}%)"

        if show_boxes and pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            pad = 18
            x1, y1 = max(0, min(xs) - pad), max(0, min(ys) - pad)
            x2, y2 = min(w - 1, max(xs) + pad), min(h - 1, max(ys) + pad)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 220, 255), 2, cv2.LINE_AA)

            label_y = max(24, y1 - 8)
            (tw, th), _ = cv2.getTextSize(
                hand_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            draw_translucent_rect(
                frame, (x1, label_y - th - 8), (x1 + tw + 12, label_y + 4), alpha=0.75
            )
            cv2.putText(
                frame,
                hand_label,
                (x1 + 6, label_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (90, 220, 255),
                2,
                cv2.LINE_AA,
            )

        for start_idx, end_idx in HAND_CONNECTIONS:
            p1, p2 = pts[start_idx], pts[end_idx]
            color = landmark_color(end_idx)
            cv2.line(frame, p1, p2, (20, 20, 20), 5, cv2.LINE_AA)
            cv2.line(frame, p1, p2, color, 2, cv2.LINE_AA)

        for idx, (cx, cy) in enumerate(pts):
            color = landmark_color(idx)
            is_tip = idx in (4, 8, 12, 16, 20)
            radius = 7 if is_tip else 5
            cv2.circle(frame, (cx, cy), radius + 2, (15, 15, 15), -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), radius, color, -1, cv2.LINE_AA)

            if show_names:
                text = f"{idx}:{LANDMARK_NAMES[idx]}"
                cv2.putText(
                    frame,
                    text,
                    (cx + 8, cy - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (0, 0, 0),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    text,
                    (cx + 8, cy - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            elif show_indices:
                text = str(idx)
                cv2.putText(
                    frame,
                    text,
                    (cx + 7, cy - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (0, 0, 0),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    text,
                    (cx + 7, cy - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )


def draw_coordinates_panel(
    frame: np.ndarray,
    result: vision.HandLandmarkerResult | None,
) -> None:
    if result is None or not result.hand_landmarks:
        return

    h, w = frame.shape[:2]
    panel_w = 300
    line_h = 18
    x0 = w - panel_w - 12
    y0 = 12
    landmarks = result.hand_landmarks[0]
    panel_h = 34 + len(landmarks) * line_h + 8

    draw_translucent_rect(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), alpha=0.75)
    cv2.putText(
        frame,
        "HAND 1 LANDMARKS (x, y, z)",
        (x0 + 10, y0 + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (90, 220, 255),
        1,
        cv2.LINE_AA,
    )

    for idx, lm in enumerate(landmarks):
        y = y0 + 42 + idx * line_h
        name = LANDMARK_NAMES[idx]
        row = f"{idx:02d} {name:<10} {lm.x:0.2f} {lm.y:0.2f} {lm.z:+0.2f}"
        cv2.putText(
            frame,
            row,
            (x0 + 10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            landmark_color(idx),
            1,
            cv2.LINE_AA,
        )


def draw_hud(
    frame: np.ndarray,
    fps: float,
    num_hands: int,
    portal: FourFingerPortal,
    *,
    show_indices: bool,
    show_names: bool,
    show_coords: bool,
    show_boxes: bool,
    mirrored: bool,
    status_msg: str,
    hide_btn_rect: tuple[int, int, int, int],
    fx_btn_rect: tuple[int, int, int, int],
) -> None:
    h, w = frame.shape[:2]

    # Top-left stats bar
    draw_translucent_rect(frame, (12, 12), (355, 82), alpha=0.72)
    cv2.putText(
        frame,
        "HAND LANDMARK TRACKER",
        (22, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (90, 220, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"FPS: {fps:4.1f} | {w}x{h} | Hands: {num_hands} ({num_hands * 21} pts)",
        (22, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )

    # Interactive buttons below the stats bar
    total_fx = len(EFFECT_NAMES)
    draw_button(frame, hide_btn_rect, "HIDE UI [H]", accent=(255, 210, 90))
    draw_button(
        frame,
        fx_btn_rect,
        f"{portal.effect_idx + 1:02d}/{total_fx:02d} {portal.effect_name} [O/P]",
        accent=(235, 150, 255),
    )

    # Bottom controls bar
    controls = (
        f"[H] Hide  [O/P] FX ({portal.effect_idx + 1}/{total_fx})  [X] Clear  "
        f"[L] IDs:{'ON' if show_indices else 'OFF'}  "
        f"[N] Names:{'ON' if show_names else 'OFF'}  "
        f"[C] Coords:{'ON' if show_coords else 'OFF'}  "
        f"[B] Box:{'ON' if show_boxes else 'OFF'}  "
        f"[M] Mirror:{'ON' if mirrored else 'OFF'}  "
        "[F] Full  [S] Snap  [Q] Quit"
    )
    draw_translucent_rect(frame, (12, h - 40), (w - 12, h - 10), alpha=0.72)
    cv2.putText(
        frame,
        controls,
        (22, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    if status_msg:
        draw_translucent_rect(frame, (12, 130), (355, 158), alpha=0.78)
        cv2.putText(
            frame,
            status_msg,
            (22, 149),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (102, 230, 120),
            1,
            cv2.LINE_AA,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time OpenCV + MediaPipe Hand Landmark Tracker"
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--width", type=int, default=1920, help="Requested capture width (default: 1920)")
    parser.add_argument("--height", type=int, default=1080, help="Requested capture height (default: 1080)")
    parser.add_argument("--fps", type=int, default=60, help="Requested capture FPS (default: 60)")
    parser.add_argument("--max-hands", type=int, default=2, help="Max hands to track (default: 2)")
    parser.add_argument(
        "--infer-width",
        type=int,
        default=960,
        help="Width used for MediaPipe inference while displaying full camera resolution (default: 960)",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.50,
        help="Minimum initial hand detection confidence (default: 0.50)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to hand_landmarker.task model file",
    )
    parser.add_argument(
        "--record-diag",
        type=Path,
        default=None,
        help="Path to write per-frame JSONL diagnostic telemetry",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Auto-close after this many seconds (0 = run until quit)",
    )
    parser.add_argument(
        "--review-fills",
        type=Path,
        default=None,
        help="Interactive fill review mode: [Enter]=keep, [N]=drop, saves decisions JSON",
    )
    return parser.parse_args()


def _serialize_hands(result: object | None) -> list[dict]:
    if result is None or not getattr(result, "hand_landmarks", None):
        return []
    out = []
    hds = getattr(result, "handedness", None) or []
    for i, lms in enumerate(result.hand_landmarks):
        hd_label = hds[i][0].category_name if (i < len(hds) and hds[i]) else "?"
        hd_score = round(float(hds[i][0].score), 3) if (i < len(hds) and hds[i]) else 0.0
        pts = [[round(float(lm.x), 4), round(float(lm.y), 4), round(float(lm.z), 4)] for lm in lms]
        t_pt, i_pt = pts[4], pts[8]
        ti_dist = round(float(((t_pt[0] - i_pt[0]) ** 2 + (t_pt[1] - i_pt[1]) ** 2) ** 0.5), 4)
        out.append(
            {
                "hd": hd_label,
                "score": hd_score,
                "ti_dist": ti_dist,
                "lm": pts,
            }
        )
    return out


def main() -> None:
    args = parse_args()
    model_path = ensure_model(args.model)

    latest_result: list[vision.HandLandmarkerResult | None] = [None]
    result_lock = threading.Lock()

    def on_result(
        result: vision.HandLandmarkerResult,
        _output_image: mp.Image,
        _timestamp_ms: int,
    ) -> None:
        with result_lock:
            latest_result[0] = result

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_hands=args.max_hands,
        min_hand_detection_confidence=args.min_confidence,
        min_hand_presence_confidence=0.30,
        min_tracking_confidence=0.30,
        result_callback=on_result,
    )

    cap = open_camera(args.camera, args.width, args.height, args.fps)
    window_name = "Hand Landmark Tracker (OpenCV + MediaPipe)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    portal = FourFingerPortal()
    stabilizer = HandStabilizer(max_hands=args.max_hands)

    review_mode = args.review_fills is not None
    review_decisions: list[tuple[int, str, bool]] = []  # (idx, name, kept)
    if review_mode:
        # Start with a centered preview portal so Fill 01/30 is visible immediately
        portal.state = "PINNED"
        portal.open_progress = 1.0
        portal.pinned_since = time.perf_counter()
        portal.smoothed_corners = np.array(
            [[340, 190], [940, 190], [940, 530], [340, 530]], dtype=np.float32
        )
        portal.effect_idx = 0

    ui_hidden = review_mode
    show_indices = True
    show_names = False
    show_coords = True
    show_boxes = True
    mirrored = True
    fullscreen = False
    window_sized = False
    status_msg = ""
    status_until = 0.0

    # Clickable button hitboxes
    hide_btn_visible = (12, 90, 132, 120)
    fx_btn_visible = (140, 90, 415, 120)
    show_btn_hidden = (12, 12, 118, 38)

    click_events: list[tuple[int, int]] = []

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            click_events.append((x, y))

    cv2.setMouseCallback(window_name, on_mouse)

    prev_time = time.perf_counter()
    start_time = prev_time
    fps = 0.0
    last_ts_ms = -1
    frame_idx = 0
    diag_file = args.record_diag.open("w", encoding="utf-8") if args.record_diag else None

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Failed to read frame from camera.")
                    break

                frame_idx += 1

                fh, fw = frame.shape[:2]
                if not window_sized:
                    cv2.resizeWindow(window_name, fw, fh)
                    window_sized = True

                if mirrored:
                    frame = cv2.flip(frame, 1)

                # Background hand tracking ALWAYS runs, even when UI is hidden
                if args.infer_width > 0 and fw > args.infer_width:
                    scale = args.infer_width / fw
                    infer_bgr = cv2.resize(
                        frame,
                        (args.infer_width, int(fh * scale)),
                        interpolation=cv2.INTER_AREA,
                    )
                else:
                    infer_bgr = frame

                rgb_frame = cv2.cvtColor(infer_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                ts_ms = int(time.perf_counter() * 1000)
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms

                landmarker.detect_async(mp_image, ts_ms)

                with result_lock:
                    raw_result = latest_result[0]

                now = time.perf_counter()
                result = stabilizer.update(raw_result, now)

                # Process any mouse clicks on our on-screen buttons
                while click_events:
                    mx, my = click_events.pop(0)
                    if ui_hidden:
                        if point_in_rect(mx, my, show_btn_hidden):
                            ui_hidden = False
                    else:
                        if point_in_rect(mx, my, hide_btn_visible):
                            ui_hidden = True
                        elif point_in_rect(mx, my, fx_btn_visible):
                            fx_name = portal.cycle_effect()
                            status_msg = f"Portal FX: {fx_name}"
                            status_until = now + 2.0

                # Update & draw interactive 4-finger portal (works in both normal & clean camera mode!)
                portal.update(result, fw, fh, now)
                portal.draw(frame, now)

                if diag_file is not None:
                    rec = {
                        "f": frame_idx,
                        "t": round(now - start_time, 4),
                        "fps": round(fps, 1),
                        "raw": _serialize_hands(raw_result),
                        "stab": _serialize_hands(result),
                        "stab_ev": list(stabilizer.last_events),
                        "portal": {
                            "state": portal.state,
                            "twist_deg": round(portal.twist_deg, 1),
                            "spread": round(portal.last_max_spread, 4),
                            "bind": [
                                portal._left_top_lm,
                                portal._left_bot_lm,
                                portal._right_top_lm,
                                portal._right_bot_lm,
                            ],
                            "corners": (
                                [[round(float(c[0]), 1), round(float(c[1]), 1)] for c in portal.smoothed_corners]
                                if portal.smoothed_corners is not None
                                else None
                            ),
                            "ev": list(portal.last_events),
                        },
                    }
                    diag_file.write(json.dumps(rec) + "\n")

                if args.duration > 0:
                    rem = max(0.0, args.duration - (now - start_time))
                    cv2.putText(
                        frame,
                        f"REC {rem:4.1f}s",
                        (fw - 165, 36),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (60, 70, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    if (now - start_time) >= args.duration:
                        break

                dt = now - prev_time
                prev_time = now
                if dt > 0:
                    fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0 else (1.0 / dt)

                if now > status_until:
                    status_msg = ""

                if ui_hidden:
                    # Clean camera mode: only a subtle corner button to restore UI
                    draw_button(
                        frame,
                        show_btn_hidden,
                        "SHOW UI [H]",
                        accent=(210, 210, 210),
                        alpha=0.35,
                        border_thickness=1,
                    )
                else:
                    draw_hand_landmarks(
                        frame,
                        result,
                        show_indices=show_indices,
                        show_names=show_names,
                        show_boxes=show_boxes,
                        mirrored=mirrored,
                    )

                    if show_coords:
                        draw_coordinates_panel(frame, result)

                    num_hands = len(result.hand_landmarks) if result else 0
                    draw_hud(
                        frame,
                        fps,
                        num_hands,
                        portal,
                        show_indices=show_indices,
                        show_names=show_names,
                        show_coords=show_coords,
                        show_boxes=show_boxes,
                        mirrored=mirrored,
                        status_msg=status_msg,
                        hide_btn_rect=hide_btn_visible,
                        fx_btn_rect=fx_btn_visible,
                    )

                if review_mode:
                    # Top-center review banner
                    kept_n = sum(1 for _, _, k in review_decisions if k)
                    drop_n = sum(1 for _, _, k in review_decisions if not k)
                    cur_i = portal.effect_idx
                    banner = f"REVIEW {cur_i + 1:02d}/{len(EFFECT_NAMES)}: {portal.effect_name}"
                    hint = f"[ENTER] Keep   [N] Throw Away   [Bksp] Undo   |   Kept: {kept_n}  Dropped: {drop_n}"
                    bx1, bx2 = max(12, fw // 2 - 330), min(fw - 12, fw // 2 + 330)
                    draw_translucent_rect(frame, (bx1, 12), (bx2, 76), alpha=0.80)
                    cv2.putText(
                        frame,
                        banner,
                        (bx1 + 18, 38),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.68,
                        (110, 245, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        frame,
                        hint,
                        (bx1 + 18, 64),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (230, 230, 230),
                        1,
                        cv2.LINE_AA,
                    )

                cv2.imshow(window_name, frame)

                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif review_mode and key in (13, 10):  # Enter -> KEEP
                    review_decisions.append((portal.effect_idx, portal.effect_name, True))
                    if len(review_decisions) >= len(EFFECT_NAMES):
                        break
                    portal.effect_idx = len(review_decisions)
                    status_msg = f"KEPT: {review_decisions[-1][1]}"
                    status_until = time.perf_counter() + 1.2
                elif review_mode and key in (ord("n"), ord("N")):  # N -> THROW AWAY
                    review_decisions.append((portal.effect_idx, portal.effect_name, False))
                    if len(review_decisions) >= len(EFFECT_NAMES):
                        break
                    portal.effect_idx = len(review_decisions)
                    status_msg = f"DROPPED: {review_decisions[-1][1]}"
                    status_until = time.perf_counter() + 1.2
                elif review_mode and key == 8:  # Backspace -> Undo
                    if review_decisions:
                        prev_i, prev_name, _ = review_decisions.pop()
                        portal.effect_idx = prev_i
                        status_msg = f"UNDO: {prev_name}"
                        status_until = time.perf_counter() + 1.2
                elif key in (ord("h"), ord("H")):
                    ui_hidden = not ui_hidden
                elif key in (ord("p"), ord("P")):
                    fx_name = portal.cycle_effect(1)
                    status_msg = f"FX {portal.effect_idx + 1:02d}/{len(EFFECT_NAMES):02d}: {fx_name}"
                    status_until = time.perf_counter() + 2.0
                elif key in (ord("o"), ord("O")):
                    fx_name = portal.cycle_effect(-1)
                    status_msg = f"FX {portal.effect_idx + 1:02d}/{len(EFFECT_NAMES):02d}: {fx_name}"
                    status_until = time.perf_counter() + 2.0
                elif key in (ord("x"), ord("X")):
                    portal.reset()
                    status_msg = "Portal cleared"
                    status_until = time.perf_counter() + 1.5
                elif key in (ord("l"), ord("L")):
                    show_indices = not show_indices
                elif key in (ord("n"), ord("N")):
                    show_names = not show_names
                elif key in (ord("c"), ord("C")):
                    show_coords = not show_coords
                elif key in (ord("b"), ord("B")):
                    show_boxes = not show_boxes
                elif key in (ord("m"), ord("M")):
                    mirrored = not mirrored
                elif key in (ord("f"), ord("F")):
                    fullscreen = not fullscreen
                    cv2.setWindowProperty(
                        window_name,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                    )
                elif key in (ord("s"), ord("S")):
                    snap_dir = Path(__file__).parent / "snapshots"
                    snap_dir.mkdir(exist_ok=True)
                    snap_path = snap_dir / f"hand_{time.strftime('%Y%m%d_%H%M%S')}.png"
                    cv2.imwrite(str(snap_path), frame)
                    status_msg = f"Saved: {snap_path.name}"
                    status_until = time.perf_counter() + 2.5
    finally:
        if review_mode and args.review_fills is not None:
            out = {
                "kept": [name for _, name, k in review_decisions if k],
                "dropped": [name for _, name, k in review_decisions if not k],
                "reviewed": len(review_decisions),
                "total": len(EFFECT_NAMES),
            }
            args.review_fills.write_text(json.dumps(out, indent=2), encoding="utf-8")
        if diag_file is not None:
            diag_file.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
