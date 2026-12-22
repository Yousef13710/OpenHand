<div align="center">

<img src="docs/hero-banner.jpg" alt="OpenHand — Real-Time 4-Finger AR Portal" width="100%" />

<br/>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks_API-0097A7?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
[![FPS](https://img.shields.io/badge/Performance-30%2B_FPS-10B981?style=for-the-badge)](#architecture)
[![Fills](https://img.shields.io/badge/Live_Fills-16_Effects-EC4899?style=for-the-badge)](#16-live-portal-fills)

### Pinch the air. Pull open a floating AR portal. Twist it in 3D. Pin it in mid-air.

**OpenHand** turns any standard webcam into a **30+ FPS interactive AR hand-tracking playground** — powered by async MediaPipe 21-point hand tracking, a zero-lag One-Euro stabilizer, and a borderless anti-aliased 4-finger portal with **16 real-time screen-space fills** and outside-border FX.

[Visual Gesture Guide](#-visual-gesture-guide) • [16 Live Fills](#-16-live-portal-fills) • [Quick Start](#-quick-start) • [Controls](#-controls) • [Architecture](#-architecture)

</div>

---

## ✨ Visual Gesture Guide

<div align="center">
  <img src="docs/gesture-guide.svg" alt="OpenHand 4-Step Gesture Guide" width="100%" />
</div>

<br/>

> **How it feels:** Every corner of the portal stays persistently locked to its own fingertip (both thumbs + both index fingers). Spin your hands in opposite directions to twist the frame into a smooth 3D S-curve ribbon — the pixels inside stay **1:1 screen-space aligned** with zero warping or stretching.

- **Close anytime:** Pinch all 4 fingers tightly back together while active (or press `X`).
- **Clean Camera Mode:** Press **`H`** (or click **`HIDE UI [H]`**) to hide all landmarks and HUD bars while keeping background tracking and portals fully active.

---

## 🎨 16 Live Portal Fills

Cycle live with **`P`** (next) / **`O`** (prev) or click the HUD pill. Fills marked **`⚡ Outside FX`** also render animated effects *outside* the portal edges into your room.

| # | Fill | Category | Description |
| :-: | :--- | :---: | :--- |
| `01` | **`HOLO PLASMA`** | 🌌 Energy | Iridescent cyan/magenta liquid plasma waves + scanlines |
| `02` | **`CYBER LENS`** | 🔬 Vision | Twilight thermal + glowing electric-cyan Canny edge vision |
| `03` | **`NIGHT VISION`** | 🔬 Vision | Spec-ops phosphor-green NVG amplification + live grain |
| `04` | **`X-RAY BONE`** | 🔬 Vision | Inverted blue-white medical radiograph + glowing contours |
| `05` | **`SONAR PULSE`** | 🔬 Vision | Deep-sea cyan radar sweeps + **⚡ expanding echo rings outside** |
| `06` | **`RGB GLITCH`** | 👾 Cyber | Heavy RGB chromatic split + tear slices + **⚡ glitch shards outside** |
| `07` | **`NEON WIREFRAME`** | 👾 Cyber | Pitch-black void with animated rainbow neon room outlines |
| `08` | **`LIQUID MERCURY`** | 🪞 Optical | Shimmering T-1000 chrome liquid-metal Sobel reflection |
| `09` | **`PIXEL MOSAIC`** | 🪞 Optical | Chunky 8-bit retro arcade pixelation + quantized palette |
| `10` | **`QUANTUM FOAM`** | 🌌 Cosmic | Shimmering subatomic wave-interference ripples |
| `11` | **`COMIC BOOK`** | 🎨 Art | Bold black ink outlines + posterized pop-art colors |
| `12` | **`PENCIL SKETCH`** | 🎨 Art | Real-time hand-drawn graphite sketch on bright paper |
| `13` | **`INVERTED VOID`** | 🎨 Art | Negative-color reality + **⚡ pulsing UV shadow orbs outside** |
| `14` | **`WITNESS BLUR`** | 🕶️ Censor | Heavy frosted-glass TV documentary face blur |
| `15` | **`REDACTED`** | 🕶️ Censor | Solid pitch-black classified bar with auto-scaling **`REDACTED`** stamp |
| `16` | **`CENSORED`** | 🕶️ Censor | Dark mosaic + scrolling yellow/black hazard tape + **`CENSORED`** plate |

---

## 🚀 Quick Start

```bash
git clone https://github.com/Yousef13710/OpenHand.git
cd OpenHand

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python hand_tracker.py
```

> **Windows one-click:** Double-click `run.bat` after installing dependencies.  
> The MediaPipe `hand_landmarker.task` model (~7.8 MB) downloads automatically into `models/` on first launch.

### Optional CLI Flags

```bash
python hand_tracker.py --camera 0 --width 1920 --height 1080 --infer-width 960
```

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--camera` | `0` | Webcam index (use `1` for virtual/phone webcams) |
| `--width` / `--height` | `1920` / `1080` | Requested capture resolution (auto-negotiates sensor max) |
| `--infer-width` | `960` | Async MediaPipe inference width while keeping full-res display |
| `--max-hands` | `2` | Maximum simultaneous hands to track |

---

## ⌨️ Controls

| Key | Action |
| :-: | :--- |
| `H` | Hide / show all HUD & landmark overlays *(camera + tracking stay on)* |
| `P` / `O` | Next / previous portal fill (`01/16` – `16/16`) |
| `X` | Clear active or pinned portal |
| `L` | Toggle landmark index numbers (`0`–`20`) |
| `N` | Toggle landmark names (`WRIST`, `THUMB_TIP`, etc.) |
| `C` | Toggle live 21-landmark `(x, y, z)` coordinates panel |
| `B` | Toggle hand bounding boxes & Left/Right labels |
| `M` | Toggle mirror flip |
| `F` | Toggle fullscreen |
| `S` | Save snapshot to `snapshots/` *(git-ignored)* |
| `Q` / `Esc` | Quit |

---

## 🧠 Architecture

```mermaid
flowchart LR
    A["Webcam Capture<br/>(MSMF / MJPG 30+ FPS)"] --> B["Async MediaPipe<br/>HandLandmarker<br/>(LIVE_STREAM)"]
    B --> C["HandStabilizer<br/>(One-Euro Filter +<br/>Spike Gate + Palm ID)"]
    C --> D["FourFingerPortal<br/>(Pinch / 3D S-Curve Twist /<br/>Still-Hand Pinky Pin)"]
    D --> E["PortalFillEngine<br/>(16 Screen-Space Fills +<br/>AA Mask + Outside FX)"]
    E --> F["Live OpenCV Display"]
```

| File | Responsibility |
| :--- | :--- |
| [`hand_tracker.py`](hand_tracker.py) | Camera capture, async MediaPipe loop, HUD buttons, and keyboard controls |
| [`hand_stabilizer.py`](hand_stabilizer.py) | Vectorized One-Euro Filter, palm-relative 1-frame spike blocker, and hand slot matching |
| [`portal_box.py`](portal_box.py) | 4-finger gesture state machine, 3D S-curve ribbon mask, anti-aliasing, and pinky pin/recapture |
| [`portal_fills.py`](portal_fills.py) | All 16 real-time screen-space fills and outside-border FX |
