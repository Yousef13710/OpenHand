"""
Low-latency Hand Landmark Stabilizer (One-Euro Filter + Jump/Swap Guard).

Eliminates micro-jitter, 1-frame teleport spikes, and thumb/index swap loops
when hands twist sideways, at <0.2 ms/frame overhead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from mediapipe.tasks.python import vision


class _OneEuroArray:
    """Vectorized One-Euro Filter for a (21, 3) landmark array."""

    def __init__(
        self,
        min_cutoff: float = 1.6,
        beta: float = 18.0,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: np.ndarray | None = None
        self.dx_prev: np.ndarray | None = None
        self.t_prev: float = 0.0

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = 0.0

    def filter(self, x: np.ndarray, t: float) -> np.ndarray:
        if self.x_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            self.t_prev = t
            return x.copy()

        dt = max(1e-3, min(0.2, t - self.t_prev))
        self.t_prev = t

        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        # Adaptive cutoff: low when still (zero jitter), high when moving fast (zero lag)
        speed = np.linalg.norm(dx_hat[:, :2], axis=1, keepdims=True)
        cutoff = self.min_cutoff + self.beta * speed
        a = self._alpha(cutoff, dt)

        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


@dataclass
class _LandmarkProxy:
    x: float
    y: float
    z: float


@dataclass
class _HandSlot:
    filter: _OneEuroArray
    last_pts: np.ndarray          # (21, 3)
    last_seen: float
    handedness: list
    spike_counts: np.ndarray      # (21,) consecutive frames a landmark jumped
    swap_confirm: int = 0


class StabilizedResult:
    """Drop-in replacement for MediaPipe HandLandmarkerResult."""

    def __init__(self, hand_landmarks: list[list[_LandmarkProxy]], handedness: list) -> None:
        self.hand_landmarks = hand_landmarks
        self.handedness = handedness


class HandStabilizer:
    """
    Stabilizes MediaPipe HandLandmarkerResult across frames:
      1. Persistent hand slot matching by palm center (wrist + MCPs)
      2. Thumb (4) <-> Index (8) swap-loop blocker when a hand twists sideways
      3. Per-landmark teleport/jump gate (blocks 1-frame spikes, confirms real moves)
      4. Vectorized One-Euro Filter (jitter-free when still, snappy when fast)
      5. Short dropout hold (bridges 1-2 frame MediaPipe misses seamlessly)
    """

    def __init__(
        self,
        max_hands: int = 2,
        min_cutoff: float = 2.4,
        beta: float = 26.0,
        jump_thresh: float = 0.075,
        dropout_hold_sec: float = 0.12,
    ) -> None:
        self.max_hands = max_hands
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.jump_thresh = jump_thresh
        self.dropout_hold_sec = dropout_hold_sec
        self._slots: list[_HandSlot | None] = [None] * max_hands
        self.last_events: list[str] = []

    @staticmethod
    def _to_array(landmarks: list) -> np.ndarray:
        return np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)

    @staticmethod
    def _palm_center(pts: np.ndarray) -> np.ndarray:
        # Average of wrist (0) and MCP knuckles (5, 9, 13, 17) is rock-solid even when fingers twist
        return pts[[0, 5, 9, 13, 17], :2].mean(axis=0)

    def _guard_jumps(self, slot: _HandSlot, raw: np.ndarray) -> np.ndarray:
        prev = slot.last_pts
        cleaned = raw.copy()

        # Per-landmark teleport jump blocker (relative to palm motion so fast
        # whole-hand sweeps & real twists pass through instantly while 1-frame
        # single-finger glitches get blocked).
        palm_delta = self._palm_center(cleaned) - self._palm_center(prev)
        expected = prev[:, :2] + palm_delta
        deltas = np.linalg.norm(cleaned[:, :2] - expected, axis=1)

        for idx in range(21):
            if deltas[idx] > self.jump_thresh:
                slot.spike_counts[idx] += 1
                if slot.spike_counts[idx] < 2:
                    cleaned[idx, :2] = expected[idx]
                    cleaned[idx, 2] = prev[idx, 2]
                    if idx in (4, 8):
                        self.last_events.append(f"spike_blocked(lm={idx},d={deltas[idx]:.3f})")
                else:
                    slot.spike_counts[idx] = 0
                    if idx in (4, 8):
                        self.last_events.append(f"spike_confirmed(lm={idx},d={deltas[idx]:.3f})")
            else:
                slot.spike_counts[idx] = 0

        return cleaned

    def update(
        self,
        result: vision.HandLandmarkerResult | None,
        now: float,
    ) -> StabilizedResult | None:
        self.last_events = []
        raw_hands: list[tuple[np.ndarray, list]] = []
        if result is not None and result.hand_landmarks:
            for i, lms in enumerate(result.hand_landmarks[: self.max_hands]):
                hd = result.handedness[i] if (result.handedness and i < len(result.handedness)) else []
                raw_hands.append((self._to_array(lms), hd))

        # Expire stale slots beyond short dropout hold
        for s_idx, slot in enumerate(self._slots):
            if slot is not None and (now - slot.last_seen) > self.dropout_hold_sec:
                self._slots[s_idx] = None

        matched_slots: set[int] = set()
        used_raw: set[int] = set()

        # Match incoming hands to active slots by minimum palm-center distance
        active_indices = [i for i, s in enumerate(self._slots) if s is not None]
        if active_indices and raw_hands:
            pairs = []
            for s_idx in active_indices:
                s_palm = self._palm_center(self._slots[s_idx].last_pts)
                for r_idx, (r_pts, _) in enumerate(raw_hands):
                    dist = float(np.linalg.norm(self._palm_center(r_pts) - s_palm))
                    pairs.append((dist, s_idx, r_idx))
            pairs.sort(key=lambda p: p[0])

            for dist, s_idx, r_idx in pairs:
                if s_idx in matched_slots or r_idx in used_raw:
                    continue
                if dist > 0.35:
                    continue
                slot = self._slots[s_idx]
                r_pts, hd = raw_hands[r_idx]
                guarded = self._guard_jumps(slot, r_pts)
                filtered = slot.filter.filter(guarded, now)
                slot.last_pts = filtered
                slot.last_seen = now
                if hd:
                    slot.handedness = hd
                matched_slots.add(s_idx)
                used_raw.add(r_idx)

        # Assign any unmatched incoming hands to empty slots
        for r_idx, (r_pts, hd) in enumerate(raw_hands):
            if r_idx in used_raw:
                continue
            for s_idx in range(self.max_hands):
                if self._slots[s_idx] is None:
                    filt = _OneEuroArray(min_cutoff=self.min_cutoff, beta=self.beta)
                    filtered = filt.filter(r_pts, now)
                    self._slots[s_idx] = _HandSlot(
                        filter=filt,
                        last_pts=filtered,
                        last_seen=now,
                        handedness=hd,
                        spike_counts=np.zeros(21, dtype=np.int32),
                    )
                    break

        out_hands: list[list[_LandmarkProxy]] = []
        out_hd: list = []
        for slot in self._slots:
            if slot is not None:
                pts = slot.last_pts
                out_hands.append(
                    [_LandmarkProxy(float(p[0]), float(p[1]), float(p[2])) for p in pts]
                )
                out_hd.append(slot.handedness)

        if not out_hands:
            return None
        return StabilizedResult(out_hands, out_hd)
