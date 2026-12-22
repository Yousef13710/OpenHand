"""
Curated Real-Time Portal Fills + Outside-Border Effects (pure NumPy + OpenCV).

Every fill runs in screen-space (1:1 pixel aligned, never warped) and returns
a BGR ROI matching the portal bounding box. Selected fills also draw live
outside-border FX onto the full camera frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FillSpec:
    name: str
    category: str
    has_outside_fx: bool
    tagline: str


FILL_SPECS: list[FillSpec] = [
    FillSpec("HOLO PLASMA", "Energy", False, "Iridescent cyan/magenta liquid plasma + scanlines"),
    FillSpec("CYBER LENS", "Vision", False, "Twilight thermal + glowing electric cyan Canny edges"),
    FillSpec("NIGHT VISION", "Vision", False, "Phosphor green NVG amplification + grain & scanlines"),
    FillSpec("X-RAY BONE", "Vision", False, "Inverted blue-white medical radiograph + bright contours"),
    FillSpec("SONAR PULSE", "Vision", True, "Deep-sea cyan radar + expanding echo rings OUTSIDE"),
    FillSpec("RGB GLITCH", "Cyber", True, "Heavy RGB split + tear slices + glitch shards OUTSIDE"),
    FillSpec("NEON WIREFRAME", "Cyber", False, "Pitch-black void with rainbow neon outlines"),
    FillSpec("LIQUID MERCURY", "Optical", False, "Shimmering T-1000 chrome liquid-metal reflection"),
    FillSpec("PIXEL MOSAIC", "Optical", False, "Chunky 8-bit retro arcade pixelation + neon palette"),
    FillSpec("QUANTUM FOAM", "Cosmic", False, "Shimmering subatomic wave-interference patterns"),
    FillSpec("COMIC BOOK", "Art", False, "Bold black ink outlines + posterized pop-art colors"),
    FillSpec("PENCIL SKETCH", "Art", False, "Real-time hand-drawn graphite sketch on white paper"),
    FillSpec("INVERTED VOID", "Art", True, "Negative-color reality + pulsing UV shadow orbs OUTSIDE"),
    FillSpec("WITNESS BLUR", "Censor", False, "Heavy TV documentary frosted-glass face blur"),
    FillSpec("REDACTED", "Censor", False, "Solid pitch-black classified [ REDACTED ] censor bar"),
    FillSpec("CENSORED", "Censor", False, "Blurred mosaic + yellow/black hazard CENSORED tape"),
]

EFFECT_NAMES = [s.name for s in FILL_SPECS]


class PortalFillEngine:
    def __init__(self) -> None:
        self._rng = np.random.default_rng(42)

    def step(self, _frame_h: int) -> None:
        pass

    @staticmethod
    def _small_grid(x1: int, y1: int, rw: int, rh: int, div: int = 4, scale: float = 0.012):
        sw, sh = max(2, rw // div), max(2, rh // div)
        xs = np.linspace(x1, x1 + rw, sw, dtype=np.float32) * scale
        ys = np.linspace(y1, y1 + rh, sh, dtype=np.float32) * scale
        return np.meshgrid(xs, ys)

    def apply_fill(
        self,
        effect_idx: int,
        roi: np.ndarray,
        x1: int,
        y1: int,
        frame_w: int,
        frame_h: int,
        t: float,
    ) -> np.ndarray:
        rh, rw = roi.shape[:2]

        if effect_idx == 0:  # HOLO PLASMA
            gx, gy = self._small_grid(x1, y1, rw, rh)
            v = (
                np.sin(gx + t * 2.2)
                + np.sin(gy - t * 1.7)
                + np.sin((gx + gy) * 0.8 + t * 1.3)
                + np.sin(np.sqrt((gx - 7.5) ** 2 + (gy - 4.2) ** 2) * 1.6 - t * 2.8)
            ) * 0.25
            b = np.clip((0.55 + 0.45 * np.sin(v * math.pi + 0.4)) * 255, 35, 255).astype(np.uint8)
            g = np.clip((0.35 + 0.45 * np.sin(v * math.pi + 2.1)) * 230, 15, 240).astype(np.uint8)
            r = np.clip((0.50 + 0.50 * np.sin(v * math.pi + 4.0)) * 255, 25, 255).astype(np.uint8)
            p = cv2.resize(cv2.merge([b, g, r]), (rw, rh), interpolation=cv2.INTER_LINEAR)
            out = cv2.addWeighted(p, 0.58, roi, 0.42, 0)
            out[::3] = (out[::3].astype(np.uint16) * 86 // 100).astype(np.uint8)
            return out

        if effect_idx == 1:  # CYBER LENS
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            thermal = cv2.applyColorMap(gray, cv2.COLORMAP_TWILIGHT_SHIFTED)
            edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 45, 120)
            edges_glow = cv2.dilate(edges, np.ones((2, 2), np.uint8))
            out = cv2.addWeighted(thermal, 0.72, roi, 0.28, 0)
            out[edges_glow > 0] = (255, 245, 90)
            out[::3] = (out[::3].astype(np.uint16) * 88 // 100).astype(np.uint8)
            return out

        if effect_idx == 2:  # NIGHT VISION
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            boost = np.clip(gray.astype(np.float32) * 1.45 + 15, 0, 255).astype(np.uint8)
            noise = self._rng.integers(-18, 19, size=(rh, rw), dtype=np.int16)
            g = np.clip(boost.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            out = cv2.merge([(g // 4).astype(np.uint8), g, (g // 5).astype(np.uint8)])
            out[::2] = (out[::2].astype(np.uint16) * 88 // 100).astype(np.uint8)
            return out

        if effect_idx == 3:  # X-RAY BONE
            gray = 255 - cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            eq = cv2.equalizeHist(gray)
            edges = cv2.Canny(gray, 50, 130)
            out = cv2.applyColorMap(eq, cv2.COLORMAP_BONE)
            out[:, :, 0] = np.clip(out[:, :, 0].astype(np.int16) + 35, 0, 255).astype(np.uint8)
            out[edges > 0] = (255, 245, 210)
            return out

        if effect_idx == 4:  # SONAR PULSE
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 40, 110)
            out = np.zeros_like(roi)
            out[:, :, 0] = np.clip(gray // 2 + 25, 0, 255).astype(np.uint8)
            out[:, :, 1] = np.clip(gray // 3 + 15, 0, 255).astype(np.uint8)
            out[edges > 0] = (255, 240, 80)
            cx, cy = rw // 2, rh // 2
            max_r = int(math.hypot(cx, cy)) + 10
            for k in range(3):
                r = int((t * 150 + k * (max_r / 3)) % max_r)
                cv2.circle(out, (cx, cy), r, (255, 255, 110), 2, cv2.LINE_AA)
            return out

        if effect_idx == 5:  # RGB GLITCH
            shift = int(8 + 6 * math.sin(t * 19.0))
            out = np.empty_like(roi)
            out[:, :, 0] = np.roll(roi[:, :, 0], -shift, axis=1)
            out[:, :, 1] = roi[:, :, 1]
            out[:, :, 2] = np.roll(roi[:, :, 2], shift, axis=1)
            for _ in range(4):
                sy = int(self._rng.integers(0, max(1, rh - 12)))
                sh = int(self._rng.integers(4, min(18, rh - sy + 1)))
                dx = int(self._rng.integers(-28, 29))
                out[sy : sy + sh] = np.roll(out[sy : sy + sh], dx, axis=1)
            return out

        if effect_idx == 6:  # NEON WIREFRAME
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 35, 100)
            edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
            hue = ((np.linspace(0, 179, rw, dtype=np.float32) + t * 90) % 180).astype(np.uint8)
            hsv = np.zeros((rh, rw, 3), dtype=np.uint8)
            hsv[:, :, 0] = hue[None, :]
            hsv[:, :, 1] = 255
            hsv[:, :, 2] = edges
            return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        if effect_idx == 7:  # LIQUID MERCURY
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.clip(np.sqrt(gx * gx + gy * gy) * 1.2 + 95 + 35 * math.sin(t * 3.0), 0, 255).astype(np.uint8)
            b = np.clip(mag.astype(np.int16) + 18, 0, 255).astype(np.uint8)
            g = mag
            r = np.clip(mag.astype(np.int16) - 6, 0, 255).astype(np.uint8)
            return cv2.merge([b, g, r])

        if effect_idx == 8:  # PIXEL MOSAIC
            pw, ph = max(2, rw // 14), max(2, rh // 14)
            small = cv2.resize(roi, (pw, ph), interpolation=cv2.INTER_AREA)
            small = (small // 48) * 48 + 24
            return cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)

        if effect_idx == 9:  # QUANTUM FOAM
            gx, gy = self._small_grid(x1, y1, rw, rh, scale=0.03)
            q = np.sin(gx * 2.0 + t * 3.0) * np.sin(gy * 2.0 - t * 2.5) + np.cos(np.hypot(gx, gy) * 1.7 + t * 4.0)
            n = np.clip((q + 2.0) * 0.25, 0, 1)
            b = np.clip(np.sin(n * 9.0) * 127 + 128, 0, 255).astype(np.uint8)
            g = np.clip(np.sin(n * 9.0 + 2.1) * 127 + 128, 0, 255).astype(np.uint8)
            r = np.clip(np.sin(n * 9.0 + 4.2) * 127 + 128, 0, 255).astype(np.uint8)
            foam = cv2.resize(cv2.merge([b, g, r]), (rw, rh), interpolation=cv2.INTER_LINEAR)
            return cv2.addWeighted(foam, 0.55, roi, 0.45, 0)

        if effect_idx == 10:  # COMIC BOOK
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            edges = cv2.adaptiveThreshold(
                cv2.medianBlur(gray, 5), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 6
            )
            poster = (cv2.bilateralFilter(roi, 5, 60, 60) // 48) * 48 + 24
            return cv2.bitwise_and(poster, poster, mask=edges)

        if effect_idx == 11:  # PENCIL SKETCH
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            inv = 255 - gray
            blur = cv2.GaussianBlur(inv, (15, 15), 0)
            sketch = cv2.divide(gray, np.maximum(255 - blur, 1), scale=256.0)
            return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)

        if effect_idx == 12:  # INVERTED VOID
            inv = 255 - roi
            inv[:, :, 0] = np.clip(inv[:, :, 0].astype(np.int16) + 30, 0, 255).astype(np.uint8)
            inv[:, :, 2] = np.clip(inv[:, :, 2].astype(np.int16) + 25, 0, 255).astype(np.uint8)
            return inv

        if effect_idx == 13:  # WITNESS BLUR (fast downscale + heavy blur + upscale = silky frosted glass)
            sw, sh = max(2, rw // 6), max(2, rh // 6)
            small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (9, 9), 0)
            blur = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_LINEAR)
            # Subtle frosted glass sheen
            frost = np.full_like(blur, (235, 235, 240))
            return cv2.addWeighted(blur, 0.90, frost, 0.10, 0)

        if effect_idx == 14:  # REDACTED (solid pitch-black classified bar with centered stamp)
            out = np.full_like(roi, (10, 10, 12))
            noise = self._rng.integers(0, 10, size=(rh, rw, 1), dtype=np.uint8)
            out = cv2.add(out, np.repeat(noise, 3, axis=2))
            font_scale = max(0.45, min(1.3, rw / 260.0))
            thick = max(1, int(round(font_scale * 2.2)))
            label = "REDACTED"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
            tx = max(6, (rw - tw) // 2)
            ty = max(th + 6, (rh + th) // 2)
            cv2.putText(out, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (245, 245, 245), thick, cv2.LINE_AA)
            return out

        # 15: CENSORED (heavy pixel blur + yellow/black hazard stripes + CENSORED strip)
        pw, ph = max(2, rw // 16), max(2, rh // 16)
        out = cv2.resize(cv2.resize(roi, (pw, ph), interpolation=cv2.INTER_AREA), (rw, rh), interpolation=cv2.INTER_NEAREST)
        out = (out.astype(np.uint16) * 55 // 100).astype(np.uint8)
        # Animated diagonal yellow/black hazard stripe band across the middle
        band_h = max(24, int(rh * 0.34))
        by1 = max(0, (rh - band_h) // 2)
        by2 = min(rh, by1 + band_h)
        yy, xx = np.mgrid[by1:by2, 0:rw]
        stripe = (((xx + yy + int(t * 45)) // 18) % 2) == 0
        band = out[by1:by2]
        band[stripe] = (20, 215, 255)   # Hazard yellow (BGR)
        band[~stripe] = (15, 15, 18)    # Black
        # Center black plate + bold white CENSORED text
        font_scale = max(0.45, min(1.15, rw / 270.0))
        thick = max(1, int(round(font_scale * 2.2)))
        label = "CENSORED"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
        tx = max(6, (rw - tw) // 2)
        ty = max(th + 6, (rh + th) // 2)
        pad_x, pad_y = 10, 6
        cv2.rectangle(
            out,
            (max(0, tx - pad_x), max(0, ty - th - pad_y)),
            (min(rw - 1, tx + tw + pad_x), min(rh - 1, ty + pad_y)),
            (12, 12, 15),
            -1,
        )
        cv2.putText(out, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thick, cv2.LINE_AA)
        return out

    def draw_outside_fx(
        self,
        effect_idx: int,
        frame: np.ndarray,
        corners: np.ndarray,
        t: float,
    ) -> None:
        if not FILL_SPECS[effect_idx].has_outside_fx:
            return

        center = corners.mean(axis=0)
        edges = [(corners[i], corners[(i + 1) % 4]) for i in range(4)]

        if effect_idx == 4:  # SONAR PULSE: expanding cyan echo rings outside
            cx, cy = int(center[0]), int(center[1])
            base_r = int(max(np.linalg.norm(corners - center, axis=1)))
            for k in range(2):
                prog = (t * 0.85 + k * 0.5) % 1.0
                r = base_r + int(prog * 95)
                cv2.circle(frame, (cx, cy), r, (255, 240, 70), 2 if prog < 0.5 else 1, cv2.LINE_AA)

        elif effect_idx == 5:  # RGB GLITCH: floating glitch shards outside edges
            for _ in range(8):
                p1, p2 = edges[int(self._rng.integers(0, 4))]
                u = float(self._rng.uniform(0, 1))
                base = p1 * (1 - u) + p2 * u
                dx = int(self._rng.integers(-45, 46))
                dy = int(self._rng.integers(-12, 13))
                rx, ry = int(base[0] + dx), int(base[1] + dy)
                rw_s = int(self._rng.integers(12, 42))
                rh_s = int(self._rng.integers(3, 8))
                col = [(255, 50, 255), (255, 255, 40), (60, 60, 255)][int(self._rng.integers(0, 3))]
                cv2.rectangle(frame, (rx, ry), (rx + rw_s, ry + rh_s), col, -1)

        elif effect_idx == 12:  # INVERTED VOID: pulsing ultraviolet shadow orbs outside
            for k in range(16):
                p1, p2 = edges[k % 4]
                u = (k / 4.0) % 1.0
                base = p1 * (1 - u) + p2 * u
                out_dir = base - center
                nrm = float(np.linalg.norm(out_dir))
                if nrm < 1.0:
                    continue
                out_dir /= nrm
                r = int(12 + 12 * math.sin(t * 5.0 + k))
                pt = (base + out_dir * r).astype(np.int32)
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 3, (230, 50, 190), -1, cv2.LINE_AA)
