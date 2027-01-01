# ONNX Vision Models

Place the following local ONNX Runtime models in this directory to enable full neural inference:

- `yolov8n.onnx` — YOLOv8-nano object detector (input: `1x3x640x640` NCHW float32 RGB normalized `[0, 1]`)
- `scrfd.onnx` — SCRFD face detector (input: `1x3x640x640` NCHW float32 RGB)
- `arcface.onnx` — ArcFace face embedding extractor (input: `1x3x112x112` NCHW float32 aligned face crop)

If any model file is absent, `kinect-vision` automatically falls back to its built-in heuristic/mock detector and deterministic face embedding extractor so the full UI, 3D depth liveness check, and SQLite database pipeline remain immediately runnable and testable.
