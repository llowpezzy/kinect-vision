# kinect-vision

Local real-time **object recognition**, **facial recognition**, and **3D depth-based liveness detection** for Microsoft Kinect, built in Rust.

Everything runs 100% locally — no cloud APIs required.

## Features

- **Hot-Plug & Resilience:** Uses a `SensorStatus` enum (`Searching`, `Connected`, `Disconnected(String)`). The capture thread polls every 2 seconds when unplugged, automatically resumes when reconnected, and displays a live status badge in the UI without crashing.
- **Mock-First Fallback:** Built-in animated RGB + 16-bit 3D depth generator (`--mock` flag or automatic fallback when no Kinect SDK/device is found) so the full UI, liveness detector, face matching, and SQLite database can be tested immediately.
- **3D Depth-Based Liveness Detection:** Evaluates median depth, depth variance (σ), and center-vs-edge facial relief (nose protrusion relative to cheeks/border) to reject flat-photo or screen spoof attacks.
- **Low-Latency Concurrency:** Separate capture, AI inference, and UI rendering threads connected by `crossbeam_channel::bounded(1)` so stale frames are dropped instead of lagging the display.
- **Local SQLite Storage:** Stores enrolled face embeddings (as little-endian `f32` BLOBs) and event logs (`FACE_MATCH`, `FACE_UNKNOWN`, `SPOOF_ALERT`, `OBJECT`, `ENROLL`) using bundled SQLite (`rusqlite`).
- **Auto-Launch Ready:** `--headless` mode runs silently as a background logger/security daemon for OS USB plug-in rules (Linux `udev` or Windows Task Scheduler).

## Quick Start

### Prerequisites

**Windows 10 / 11:**
- [Rust](https://rustup.rs/) (`rustup-init.exe` — MSVC toolchain)
- [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with the **"Desktop development with C++"** workload selected

**Linux:**
- [Rust](https://rustup.rs/) (stable toolchain)
- Standard GUI/OpenGL libraries (`libxkbcommon`, `libwayland`, `libx11`, Mesa OpenGL)

### Clone & Run (Windows PowerShell / Terminal)
```powershell
git clone https://github.com/llowpezzy/kinect-vision.git
cd kinect-vision

# Launch the GUI dashboard with the mock Kinect RGB + 3D depth feed
cargo run -- --mock
```

> **Tip (No Rust install needed):** GitHub Actions automatically builds a Windows executable on every push to `main`. Go to the **Actions** tab on GitHub, open the latest workflow run, and download the **`kinect-vision-windows-x64`** artifact (`kinect-vision.exe`). Run it from PowerShell with `.\kinect-vision.exe --mock`.

### Other Run Modes
```powershell
# Auto-probe for a physical Kinect every 2s (falls back to mock if unplugged)
# Windows uses built-in pnputil with CREATE_NO_WINDOW; Linux checks /sys/bus/usb/devices
cargo run

# Headless daemon mode (background logger for Task Scheduler / udev)
cargo run --release -- --headless

# Quick headless smoke test that exits after 30 frames
cargo run -- --headless --mock --max-frames 30

# Run unit tests
cargo test
```

## CLI Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--mock` | `false` | Force the built-in mock RGB + 3D depth frame generator |
| `--headless` | `false` | Run without a GUI, logging status and detection summaries to stdout |
| `--db <PATH>` | `kinect_vision.db` | Path to the local SQLite database file |
| `--models <DIR>` | `models` | Directory containing local ONNX model files |
| `--threshold <F32>` | `0.55` | Cosine similarity threshold for face recognition matches |
| `--max-frames <N>` | `0` | Optional frame limit in `--headless` mode (`0` = run until terminated) |

## Folder Structure

```text
kinect-vision/
├── Cargo.toml
├── models/                  # Expected ONNX files: yolov8n.onnx, scrfd.onnx, arcface.onnx
│   └── README.md
└── src/
    ├── main.rs              # CLI parsing, DB init, thread orchestration, egui launch
    ├── sensor/
    │   ├── mod.rs           # KinectFrame, SensorStatus, median depth & 3D liveness math
    │   └── kinect.rs        # Hot-plug capture loop, SDK/USB probe hooks, mock fallback
    ├── vision/
    │   ├── mod.rs           # DetectionBox, ProcessedFrame, ONNX engine & worker thread
    │   └── math.rs          # Cosine similarity, L2 normalization & BLOB serialization
    ├── storage/
    │   └── db.rs            # SQLite schema & CRUD for faces (BLOB embeddings) and events
    └── ui/
        └── app.rs           # egui dashboard: RGB/depth feed, boxes, status badge, enroll form, log
```

## Adding ONNX Models (Optional)

Place the following ONNX files in [`models/`](models/README.md) to enable neural inference via ONNX Runtime (`ort`):

- `models/yolov8n.onnx` — YOLOv8-nano object detector (`1x3x640x640` NCHW float32 RGB)
- `models/scrfd.onnx` — SCRFD face detector (`1x3x640x640` NCHW float32 RGB)
- `models/arcface.onnx` — ArcFace embedding extractor (`1x3x112x112` NCHW float32 face crop)

When any model file is absent, `kinect-vision` automatically falls back to its built-in heuristic detector and 128-D crop descriptor so enroll-and-match and 3D liveness remain runnable out of the box.

## Native Kinect SDK Hooks

Optional Cargo feature flags are stubbed in `Cargo.toml` and `src/sensor/kinect.rs`:

```bash
cargo build --release --features kinect-v2
# or
cargo build --release --features libfreenect
```

## Auto-Launch Daemon Examples

**Linux (`udev`):** Trigger `--headless` when a Microsoft Kinect (`045e:02ae`, `045e:02bf`, `045e:02c4`, `045e:02d8`, `045e:02d9`) is plugged in:
```udev
ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="045e", ATTR{idProduct}=="02c4", RUN+="/path/to/kinect-vision --headless"
```

**Windows (Task Scheduler):** Create a task triggered on USB device arrival event pointing to `kinect-vision.exe --headless`.
