"""
Interactive 4-Finger Pinch-and-Pull Resizable, Twistable & Pinnable Portal Window.

Gestures:
  1. Touch BOTH thumbs (4) + BOTH index fingers (8) together -> ARMED.
  2. Pull all 4 fingers apart -> ACTIVE (4-corner live resize + 3D twist).
  3. Hold both hands STILL and quickly click/flick BOTH pinky fingers (20)
     at the same time -> PINNED (detaches the portal floating in mid-air).
  4. Recapture a PINNED portal (after 3.0s delay):
       - Place all 4 fingertips back onto the 4 pinned corners (anchors turn green)
       - Hold still and quickly click BOTH pinky fingers once -> ACTIVE.
  5. Pinch all 4 fingers tightly together while ACTIVE -> closes the portal.

Press [P] to cycle portal fill effects:
  - HOLO PLASMA   : Screen-space neon plasma + scanlines blended over your cam
  - CYBER LENS    : 1:1 pixel-locked glowing neon X-ray / edge-vision magic lens
  - MATRIX RAIN   : Screen-space falling digital code rain over your cam
  - KALEIDOSCOPE  : Live 4-way mirrored kaleidoscope of the region behind the box
"""

from __future__ import annotations

import collections
import math
from typing import Literal

import cv2
import numpy as np

from portal_fills import EFFECT_NAMES, PortalFillEngine

PortalState = Literal["IDLE", "ARMED", "ACTIVE", "PINNED"]

RECAPTURE_DELAY_SEC = 5.0
REPIN_DELAY_SEC = 5.0


def _order_quad_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as [top-left, top-right, bottom-right, bottom-left]."""
    idx_x = np.argsort(pts[:, 0])
    left_pair = pts[idx_x[:2]]
    right_pair = pts[idx_x[2:]]
    tl, bl = left_pair[np.argsort(left_pair[:, 1])]
    tr, br = right_pair[np.argsort(right_pair[:, 1])]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class FourFingerPortal:
    def __init__(self) -> None:
        self.state: PortalState = "IDLE"
        self.effect_idx: int = 0

        # Persistent corner tracking: [TL, TR, BR, BL]
        self.smoothed_corners: np.ndarray | None = None
        self._left_center: np.ndarray | None = None
        self._right_center: np.ndarray | None = None
        self._left_top_lm: int = 8
        self._left_bot_lm: int = 4
        self._right_top_lm: int = 8
        self._right_bot_lm: int = 4

        self.open_progress: float = 0.0
        self.twist_ratio: float = 0.0
        self.twist_deg: float = 0.0
        self.last_two_hand_time: float = 0.0
        self.armed_since: float = 0.0
        self.active_since: float = 0.0
        self.pinned_since: float = 0.0
        self._recaptured_at: float = -10.0
        self.last_centroid: tuple[int, int] = (0, 0)
        self.last_max_spread: float = 0.0
        self.last_events: list[str] = []

        # Double-pinky fast click detector (requires hands to be still!)
        self._pinky_hist: list[collections.deque[tuple[float, float]]] = [
            collections.deque(maxlen=12),
            collections.deque(maxlen=12),
        ]
        # Recent palm + thumb/index positions to verify hands are still before pinky click
        self._hand_pos_hist: list[collections.deque[tuple[float, np.ndarray, np.ndarray]]] = [
            collections.deque(maxlen=10),
            collections.deque(maxlen=10),
        ]
        self._pinky_click_time: list[float] = [-10.0, -10.0]
        self._last_toggle_time: float = -10.0
        self._recapture_ready: bool = False  # True when >=3s pinned AND all 4 fingers on corners
        self._flash_text: str = ""
        self._flash_until: float = 0.0

        self._num_strips = 14
        self._fills = PortalFillEngine()

    @property
    def effect_name(self) -> str:
        return EFFECT_NAMES[self.effect_idx]

    def cycle_effect(self, step: int = 1) -> str:
        self.effect_idx = (self.effect_idx + step) % len(EFFECT_NAMES)
        return self.effect_name

    def _clear_pinky_state(self) -> None:
        self._pinky_click_time = [-10.0, -10.0]
        self._pinky_hist[0].clear()
        self._pinky_hist[1].clear()
        self._hand_pos_hist[0].clear()
        self._hand_pos_hist[1].clear()

    def reset(self) -> None:
        self.state = "IDLE"
        self.smoothed_corners = None
        self._left_center = None
        self._right_center = None
        self.open_progress = 0.0
        self.twist_ratio = 0.0
        self.twist_deg = 0.0
        self._recapture_ready = False
        self._recaptured_at = -10.0
        self._clear_pinky_state()

    def _extract_hands(
        self,
        result: object | None,
        frame_w: int,
        frame_h: int,
    ) -> list[dict[int, np.ndarray]]:
        if result is None or not getattr(result, "hand_landmarks", None):
            return []

        hands: list[dict[int, np.ndarray]] = []
        for h_lms in result.hand_landmarks[:2]:
            hands.append(
                {
                    0: np.array([h_lms[0].x * frame_w, h_lms[0].y * frame_h], dtype=np.float32),
                    4: np.array([h_lms[4].x * frame_w, h_lms[4].y * frame_h], dtype=np.float32),
                    8: np.array([h_lms[8].x * frame_w, h_lms[8].y * frame_h], dtype=np.float32),
                    9: np.array([h_lms[9].x * frame_w, h_lms[9].y * frame_h], dtype=np.float32),
                    20: np.array([h_lms[20].x * frame_w, h_lms[20].y * frame_h], dtype=np.float32),
                }
            )
        return hands

    def _hands_are_still(
        self,
        left_h: dict[int, np.ndarray],
        right_h: dict[int, np.ndarray],
        now: float,
    ) -> bool:
        """
        Return True only if BOTH hands (palm + thumb/index tips) have been
        relatively stationary over the last ~0.18s. Prevents fast hand sweeps
        from ever triggering a pinky click.
        """
        both_still = True
        for idx, h in enumerate((left_h, right_h)):
            scale = float(np.linalg.norm(h[9] - h[0]))
            if scale < 12.0:
                both_still = False
                continue
            palm = 0.5 * (h[0] + h[9])
            tips = np.stack([h[4], h[8]], axis=0)
            hist = self._hand_pos_hist[idx]
            hist.append((now, palm, tips))

            recent = [(t_p, p_p, ti_p) for (t_p, p_p, ti_p) in hist if (now - t_p) <= 0.18]
            if len(recent) < 2:
                both_still = False
                continue

            max_palm_move = max(float(np.linalg.norm(palm - p_p)) for (_, p_p, _) in recent)
            max_tip_move = max(
                float(np.linalg.norm(tips - ti_p, axis=1).max()) for (_, _, ti_p) in recent
            )
            # Hand must stay steady relative to its own scale
            if max_palm_move > 0.22 * scale or max_tip_move > 0.28 * scale:
                both_still = False
        return both_still

    def _update_pinky_clicks(
        self,
        left_h: dict[int, np.ndarray],
        right_h: dict[int, np.ndarray],
        now: float,
    ) -> bool:
        """
        Detect a fast simultaneous pinky click/flick on BOTH hands while both
        hands are held STILL.
        """
        if not self._hands_are_still(left_h, right_h, now):
            # Moving hands invalidate pending pinky clicks so sweeps never false-pin
            self._pinky_click_time = [-10.0, -10.0]
            return False

        for idx, h in enumerate((left_h, right_h)):
            scale = float(np.linalg.norm(h[9] - h[0]))
            if scale < 12.0:
                continue
            ext = float(np.linalg.norm(h[20] - h[0])) / scale
            hist = self._pinky_hist[idx]
            hist.append((now, ext))

            recent_exts = [e for (t_prev, e) in hist if (now - t_prev) <= 0.24]
            if len(recent_exts) >= 2:
                peak = max(recent_exts[:-1])
                drop = peak - ext
                if drop >= 0.24:
                    self._pinky_click_time[idx] = now

        if (now - self._last_toggle_time) < 0.65:
            return False
        t0, t1 = self._pinky_click_time
        if (now - t0) <= 0.24 and (now - t1) <= 0.24 and abs(t0 - t1) <= 0.24:
            self._last_toggle_time = now
            self._clear_pinky_state()
            return True
        return False

    def _bind_initial_corners(self, hands: list[dict[int, np.ndarray]]) -> np.ndarray:
        c0 = 0.5 * (hands[0][4] + hands[0][8])
        c1 = 0.5 * (hands[1][4] + hands[1][8])

        if c0[0] <= c1[0]:
            left_h, right_h = hands[0], hands[1]
            self._left_center, self._right_center = c0, c1
        else:
            left_h, right_h = hands[1], hands[0]
            self._left_center, self._right_center = c1, c0

        if left_h[8][1] <= left_h[4][1]:
            self._left_top_lm, self._left_bot_lm = 8, 4
        else:
            self._left_top_lm, self._left_bot_lm = 4, 8

        if right_h[8][1] <= right_h[4][1]:
            self._right_top_lm, self._right_bot_lm = 8, 4
        else:
            self._right_top_lm, self._right_bot_lm = 4, 8

        return np.array(
            [
                left_h[self._left_top_lm],
                right_h[self._right_top_lm],
                right_h[self._right_bot_lm],
                left_h[self._left_bot_lm],
            ],
            dtype=np.float32,
        )

    def _match_left_right(
        self, hands: list[dict[int, np.ndarray]]
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        c0 = 0.5 * (hands[0][4] + hands[0][8])
        c1 = 0.5 * (hands[1][4] + hands[1][8])

        if self._left_center is None or self._right_center is None:
            if c0[0] <= c1[0]:
                self._left_center, self._right_center = c0, c1
                return hands[0], hands[1]
            self._left_center, self._right_center = c1, c0
            return hands[1], hands[0]

        cost_keep = float(
            np.linalg.norm(c0 - self._left_center) + np.linalg.norm(c1 - self._right_center)
        )
        cost_swap = float(
            np.linalg.norm(c0 - self._right_center) + np.linalg.norm(c1 - self._left_center)
        )
        if cost_keep <= cost_swap:
            self._left_center, self._right_center = c0, c1
            return hands[0], hands[1]
        self._left_center, self._right_center = c1, c0
        return hands[1], hands[0]

    def _align_hands_to_pinned_corners(
        self, hands: list[dict[int, np.ndarray]]
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], tuple[int, int, int, int]] | None:
        """
        Check if all 4 fingertips are placed on the 4 pinned corners.
        Returns (left_h, right_h, (l_top, l_bot, r_top, r_bot)) if aligned, else None.
        """
        if self.smoothed_corners is None:
            return None
        tl, tr, br, bl = self.smoothed_corners
        c0 = 0.5 * (hands[0][4] + hands[0][8])
        c1 = 0.5 * (hands[1][4] + hands[1][8])
        left_mid = 0.5 * (tl + bl)
        right_mid = 0.5 * (tr + br)

        if (
            np.linalg.norm(c0 - left_mid) + np.linalg.norm(c1 - right_mid)
            <= np.linalg.norm(c0 - right_mid) + np.linalg.norm(c1 - left_mid)
        ):
            left_h, right_h = hands[0], hands[1]
        else:
            left_h, right_h = hands[1], hands[0]

        l_d_keep = max(float(np.linalg.norm(left_h[8] - tl)), float(np.linalg.norm(left_h[4] - bl)))
        l_d_swap = max(float(np.linalg.norm(left_h[4] - tl)), float(np.linalg.norm(left_h[8] - bl)))
        r_d_keep = max(float(np.linalg.norm(right_h[8] - tr)), float(np.linalg.norm(right_h[4] - br)))
        r_d_swap = max(float(np.linalg.norm(right_h[4] - tr)), float(np.linalg.norm(right_h[8] - br)))

        grab_thresh = 72.0
        if min(l_d_keep, l_d_swap) <= grab_thresh and min(r_d_keep, r_d_swap) <= grab_thresh:
            l_top, l_bot = (8, 4) if l_d_keep <= l_d_swap else (4, 8)
            r_top, r_bot = (8, 4) if r_d_keep <= r_d_swap else (4, 8)
            return left_h, right_h, (l_top, l_bot, r_top, r_bot)
        return None

    def _update_twist_metrics(self) -> None:
        if self.smoothed_corners is None:
            self.twist_deg = 0.0
            self.twist_ratio = 0.0
            return
        tl, tr, br, bl = self.smoothed_corners
        lv = bl - tl
        rv = br - tr
        if np.linalg.norm(lv) > 2.0 and np.linalg.norm(rv) > 2.0:
            a_l = math.atan2(float(lv[1]), float(lv[0]))
            a_r = math.atan2(float(rv[1]), float(rv[0]))
            d_theta = abs(_wrap_pi(a_r - a_l))
            self.twist_deg = math.degrees(d_theta)
            self.twist_ratio = min(1.0, d_theta / math.pi)
        else:
            self.twist_deg = 0.0
            self.twist_ratio = 0.0

    def update(
        self,
        result: object | None,
        frame_w: int,
        frame_h: int,
        now: float,
    ) -> None:
        self.last_events = []
        hands = self._extract_hands(result, frame_w, frame_h)

        # PINNED portals float indefinitely; recapture ONLY after 3.0s delay,
        # when all 4 fingers are back on the 4 corners AND both pinkies click once!
        if self.state == "PINNED":
            self._recapture_ready = False
            if len(hands) == 2 and (now - self.pinned_since) >= RECAPTURE_DELAY_SEC:
                aligned = self._align_hands_to_pinned_corners(hands)
                if aligned is not None:
                    self._recapture_ready = True
                    left_h, right_h, (l_top, l_bot, r_top, r_bot) = aligned
                    if self._update_pinky_clicks(left_h, right_h, now):
                        self._left_center = 0.5 * (left_h[4] + left_h[8])
                        self._right_center = 0.5 * (right_h[4] + right_h[8])
                        self._left_top_lm, self._left_bot_lm = l_top, l_bot
                        self._right_top_lm, self._right_bot_lm = r_top, r_bot
                        self.state = "ACTIVE"
                        self.active_since = now
                        self._recaptured_at = now
                        self._recapture_ready = False
                        self._flash_text = "RECAPTURED"
                        self._flash_until = now + 0.7
                        self.last_events.append("corner_pinky_recapture")
                        return
                else:
                    self._clear_pinky_state()
            return

        if len(hands) < 2:
            if (
                len(hands) == 1
                and self.state == "ACTIVE"
                and self.smoothed_corners is not None
                and self._left_center is not None
                and self._right_center is not None
            ):
                h0 = hands[0]
                c0 = 0.5 * (h0[4] + h0[8])
                d_left = float(np.linalg.norm(c0 - self._left_center))
                d_right = float(np.linalg.norm(c0 - self._right_center))
                corners = self.smoothed_corners.copy()
                if d_left <= d_right:
                    self._left_center = c0
                    corners[0] = h0[self._left_top_lm]
                    corners[3] = h0[self._left_bot_lm]
                else:
                    self._right_center = c0
                    corners[1] = h0[self._right_top_lm]
                    corners[2] = h0[self._right_bot_lm]
                self.smoothed_corners = 0.92 * corners + 0.08 * self.smoothed_corners
                self._update_twist_metrics()

            if self.state == "ACTIVE" and (now - self.last_two_hand_time) > 1.2:
                self.open_progress = max(0.0, self.open_progress - 0.12)
                if self.open_progress <= 0.01:
                    self.reset()
            elif self.state == "ARMED" and (now - self.last_two_hand_time) > 0.35:
                self.state = "IDLE"
            return

        self.last_two_hand_time = now
        tips = np.array([hands[0][4], hands[0][8], hands[1][4], hands[1][8]], dtype=np.float32)
        centroid = tips.mean(axis=0)
        self.last_centroid = (int(centroid[0]), int(centroid[1]))

        dists = np.linalg.norm(tips - centroid, axis=1)
        max_spread = float(dists.max()) / max(1, frame_w)
        self.last_max_spread = max_spread

        touch_thresh = 0.045
        pull_thresh = 0.052
        close_thresh = 0.036

        if self.state == "IDLE":
            if max_spread <= touch_thresh:
                self.state = "ARMED"
                self.armed_since = now
                self.smoothed_corners = _order_quad_corners(tips)

        elif self.state == "ARMED":
            self.smoothed_corners = _order_quad_corners(tips)
            if max_spread <= touch_thresh:
                self.armed_since = now
            elif max_spread >= pull_thresh:
                self.state = "ACTIVE"
                self.active_since = now
                self.open_progress = 0.85
                self.smoothed_corners = self._bind_initial_corners(hands)
                self._clear_pinky_state()
            elif (now - self.armed_since) > 4.0:
                self.state = "IDLE"

        elif self.state == "ACTIVE":
            left_h, right_h = self._match_left_right(hands)

            # Fast simultaneous double-pinky click while hands are STILL -> DETACH & PIN!
            # Freshly opened portals can pin after 0.45s; just-recaptured portals wait 5.0s.
            can_pin = (
                (now - self.active_since) > 0.45
                and (now - self._recaptured_at) >= REPIN_DELAY_SEC
            )
            if can_pin and self._update_pinky_clicks(left_h, right_h, now):
                self.state = "PINNED"
                self.pinned_since = now
                self._recapture_ready = False
                self._flash_text = "PINNED"
                self._flash_until = now + 0.8
                self.last_events.append("pinky_pin")
                return

            corners = np.array(
                [
                    left_h[self._left_top_lm],
                    right_h[self._right_top_lm],
                    right_h[self._right_bot_lm],
                    left_h[self._left_bot_lm],
                ],
                dtype=np.float32,
            )
            if self.smoothed_corners is None:
                self.smoothed_corners = corners
            else:
                self.smoothed_corners = 0.92 * corners + 0.08 * self.smoothed_corners

            self.open_progress = min(1.0, self.open_progress + 0.35)
            self._update_twist_metrics()

            if max_spread <= close_thresh and (now - self.active_since) > 0.35:
                self.reset()

    def _compute_ribbon_rails(
        self, corners: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tl, tr, br, bl = corners
        l_c = 0.5 * (tl + bl)
        r_c = 0.5 * (tr + br)
        l_v = 0.5 * (bl - tl)
        r_v = 0.5 * (br - tr)

        r_l = float(np.linalg.norm(l_v))
        r_r = float(np.linalg.norm(r_v))
        a_l = math.atan2(float(l_v[1]), float(l_v[0])) if r_l > 1e-3 else math.pi * 0.5
        a_r = math.atan2(float(r_v[1]), float(r_v[0])) if r_r > 1e-3 else math.pi * 0.5
        d_theta = _wrap_pi(a_r - a_l)
        twist = min(1.0, abs(d_theta) / math.pi)

        t_raw = max(0.0, min(1.0, (twist - 0.06) / 0.25))
        t_blend = t_raw * t_raw * (3.0 - 2.0 * t_raw)

        n = self._num_strips
        top_rail = np.zeros((n + 1, 2), dtype=np.float32)
        bot_rail = np.zeros((n + 1, 2), dtype=np.float32)
        half_vecs = np.zeros((n + 1, 2), dtype=np.float32)

        for i in range(n + 1):
            u = i / n
            c = (1.0 - u) * l_c + u * r_c
            s_curve = 0.5 - 0.5 * math.cos(math.pi * u)
            w = (1.0 - 0.78 * t_blend) * u + (0.78 * t_blend) * s_curve

            v = (1.0 - w) * l_v + w * r_v
            top_rail[i] = c - v
            bot_rail[i] = c + v
            half_vecs[i] = v

        return top_rail, bot_rail, half_vecs

    def _build_masks(
        self,
        corners: np.ndarray,
        top_rail: np.ndarray | None,
        bot_rail: np.ndarray | None,
        half_vecs: np.ndarray | None,
        frame_w: int,
        frame_h: int,
    ) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray] | None:
        if top_rail is None or bot_rail is None or half_vecs is None:
            pts = corners
        else:
            pts = np.vstack([top_rail, bot_rail])

        x1 = max(0, int(pts[:, 0].min()) - 3)
        y1 = max(0, int(pts[:, 1].min()) - 3)
        x2 = min(frame_w, int(pts[:, 0].max()) + 4)
        y2 = min(frame_h, int(pts[:, 1].max()) + 4)
        rw, rh = x2 - x1, y2 - y1
        if rw < 4 or rh < 4:
            return None

        offset = np.array([x1, y1], dtype=np.float32)
        front_mask = np.zeros((rh, rw), dtype=np.uint8)
        back_mask = np.zeros((rh, rw), dtype=np.uint8)

        if top_rail is None or bot_rail is None or half_vecs is None:
            poly = (corners - offset).astype(np.int32)
            cv2.fillConvexPoly(front_mask, poly, 255, lineType=cv2.LINE_AA)
            return (x1, y1, x2, y2), front_mask, back_mask

        n = self._num_strips
        for i in range(n):
            v0, v1 = half_vecs[i], half_vecs[i + 1]
            if float(np.dot(v0, v1)) < 0.0:
                l0 = float(np.linalg.norm(v0))
                l1 = float(np.linalg.norm(v1))
                frac = l0 / max(l0 + l1, 1e-4)
                c0 = 0.5 * (top_rail[i] + bot_rail[i])
                c1 = 0.5 * (top_rail[i + 1] + bot_rail[i + 1])
                p_cross = (1.0 - frac) * c0 + frac * c1

                for tri in (
                    np.array([top_rail[i], p_cross, bot_rail[i]], dtype=np.float32),
                    np.array([p_cross, top_rail[i + 1], bot_rail[i + 1]], dtype=np.float32),
                ):
                    area = float(
                        (tri[1, 0] - tri[0, 0]) * (tri[2, 1] - tri[0, 1])
                        - (tri[2, 0] - tri[0, 0]) * (tri[1, 1] - tri[0, 1])
                    )
                    target = back_mask if area < 0 else front_mask
                    cv2.fillConvexPoly(target, (tri - offset).astype(np.int32), 255, lineType=cv2.LINE_AA)
            else:
                quad = np.array(
                    [top_rail[i], top_rail[i + 1], bot_rail[i + 1], bot_rail[i]],
                    dtype=np.float32,
                )
                e1 = quad[1] - quad[0]
                e2 = quad[3] - quad[0]
                area = float(e1[0] * e2[1] - e1[1] * e2[0])
                target = back_mask if area < 0 else front_mask
                cv2.fillConvexPoly(target, (quad - offset).astype(np.int32), 255, lineType=cv2.LINE_AA)

        return (x1, y1, x2, y2), front_mask, back_mask

    def draw(self, frame: np.ndarray, now: float) -> None:
        h, w = frame.shape[:2]
        self._fills.step(h)

        if self.state == "IDLE":
            return

        if self.state == "ARMED":
            cx, cy = self.last_centroid
            pulse = int(16 + 7 * math.sin(now * 14.0))
            cv2.circle(frame, (cx, cy), pulse + 4, (255, 180, 60), 2, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), pulse, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 5, (90, 240, 255), -1, cv2.LINE_AA)
            cv2.putText(
                frame,
                "PULL APART",
                (cx - 46, cy - pulse - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (90, 240, 255),
                2,
                cv2.LINE_AA,
            )
            return

        if self.smoothed_corners is None or self.open_progress <= 0.02:
            return

        corners = self.smoothed_corners.copy()
        if self.open_progress < 0.999:
            c = corners.mean(axis=0)
            corners = c + (corners - c) * self.open_progress

        span = float(np.linalg.norm(corners[1] - corners[0]) + np.linalg.norm(corners[3] - corners[0]))
        if span < 28.0:
            return

        is_flat_box = self.twist_ratio < 0.06 and cv2.isContourConvex(corners.astype(np.int32))
        if is_flat_box:
            top_rail = bot_rail = half_vecs = None
        else:
            top_rail, bot_rail, half_vecs = self._compute_ribbon_rails(corners)

        mask_data = self._build_masks(corners, top_rail, bot_rail, half_vecs, w, h)
        if mask_data is None:
            return
        (x1, y1, x2, y2), front_mask, back_mask = mask_data

        roi = frame[y1:y2, x1:x2]
        filled = self._fills.apply_fill(self.effect_idx, roi, x1, y1, w, h, now)

        # Tint back-facing twisted pixels subtly before smooth AA compositing
        back_only = (back_mask > 0) & (front_mask == 0)
        if back_only.any():
            filled = filled.copy()
            back_px = filled[back_only].astype(np.float32)
            back_px[:, 0] = np.clip(back_px[:, 0] * 1.12 + 18, 0, 255)
            back_px[:, 1] = np.clip(back_px[:, 1] * 0.72, 0, 255)
            back_px[:, 2] = np.clip(back_px[:, 2] * 1.18 + 26, 0, 255)
            filled[back_only] = back_px.astype(np.uint8)

        # Anti-aliased alpha composite (3x3 Gaussian feather eliminates stair-stepped edges)
        combined_mask = cv2.bitwise_or(front_mask, back_mask)
        aa_mask = cv2.GaussianBlur(combined_mask, (3, 3), 0.75)
        alpha = (aa_mask.astype(np.float32) * (1.0 / 255.0))[:, :, None]
        roi[:] = (filled.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)

        # Optional crazy outside-border FX (lightning, fire embers, frost, sonar, lasers, etc.)
        self._fills.draw_outside_fx(self.effect_idx, frame, corners, now)

        # No borders — just the clean fill!
        # When PINNED, draw only minimal corner dots so you can see where to place
        # your 4 fingers to recapture (turns green when aligned after 5s).
        if self.state == "PINNED":
            dot_color = (100, 255, 130) if self._recapture_ready else (60, 210, 255)
            for cx, cy in corners.astype(np.int32):
                cv2.circle(frame, (int(cx), int(cy)), 4, dot_color, -1, cv2.LINE_AA)

        # Brief status flash right above the portal on Pin / Recapture
        if now < self._flash_until and self._flash_text:
            flash_color = (100, 255, 130) if self._flash_text == "RECAPTURED" else (60, 210, 255)
            center = corners.mean(axis=0)
            tx, ty = int(center[0]) - 48, max(28, int(corners[:, 1].min()) - 14)
            cv2.putText(
                frame,
                self._flash_text,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                flash_color,
                2,
                cv2.LINE_AA,
            )
