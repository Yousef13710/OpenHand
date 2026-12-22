# Hand Portal Tracker (OpenCV + MediaPipe)

Real-time 21-point hand landmark tracker and interactive 4-finger AR portal built with OpenCV and MediaPipe `HandLandmarker`.

## Features
- **30+ FPS Async Hand Tracking**: MediaPipe `HandLandmarker` in `LIVE_STREAM` mode with a vectorized **One-Euro Filter**, palm-relative 1-frame spike blocker, and persistent hand ID matching (`hand_stabilizer.py`).
- **4-Finger Resizable & 3D Twistable Portal** (`portal_box.py`):
  - **Open**: Touch both thumbs + both index fingers tightly together (`PULL APART` indicator), then pull apart to spawn a borderless, anti-aliased window controlled corner-by-corner by your 4 fingertips.
  - **3D Twist**: Spin your hands in opposite directions to smoothly twist the portal frame into a 3D S-curve ribbon while the pixels inside stay 1:1 screen-space aligned.
  - **Pin in Mid-Air**: Hold both hands still and quickly click/flick both pinky fingers inward at the same time to detach and pin the portal floating in place.
  - **Recapture**: After a 5-second lock, place all 4 fingertips back on the 4 corner dots (they turn green) and click both pinkies once to recapture (cannot be re-pinned for 5 seconds).
  - **Close**: Pinch all 4 fingers tightly back together (or press `X`).
- **16 Curated Live Fills** (`portal_fills.py`):
  - `HOLO PLASMA`, `CYBER LENS`, `NIGHT VISION`, `X-RAY BONE`, `SONAR PULSE` *(+outside FX)*, `RGB GLITCH` *(+outside FX)*, `NEON WIREFRAME`, `LIQUID MERCURY`, `PIXEL MOSAIC`, `QUANTUM FOAM`, `COMIC BOOK`, `PENCIL SKETCH`, `INVERTED VOID` *(+outside FX)*, `WITNESS BLUR`, `REDACTED`, `CENSORED`.
- **Clean Camera Mode**: Press `H` (or click **`HIDE UI [H]`**) to hide all landmarks and HUD while keeping background hand tracking and interactive portals active.

## Quick Start

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
python hand_tracker.py
```

On Windows you can also double-click `run.bat`. The MediaPipe `hand_landmarker.task` model is downloaded automatically into `models/` on first run.

## Controls
| Key | Action |
| --- | --- |
| `H` | Hide / show all UI & landmark overlays (camera + tracking stay on) |
| `P` / `O` | Next / previous portal fill (`1`–`16`) |
| `X` | Clear active or pinned portal |
| `L` | Toggle landmark index numbers (`0`–`20`) |
| `N` | Toggle landmark names |
| `C` | Toggle live 21-landmark `(x, y, z)` panel |
| `B` | Toggle hand bounding boxes & Left/Right labels |
| `M` | Toggle mirror flip |
| `F` | Toggle fullscreen |
| `S` | Save snapshot to `snapshots/` (git-ignored) |
| `Q` / `Esc` | Quit |
