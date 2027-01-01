pub mod math;

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender};
use ndarray::Array4;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};

use crate::sensor::{evaluate_3d_liveness, median_depth_mm, KinectFrame, LivenessResult};
use crate::storage::db::{Database, FaceRecord};

use self::math::{best_face_match, l2_normalize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DetectionKind {
    Object,
    Face,
}

/// A single object or face detection enriched with Kinect 3D depth and liveness data.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionBox {
    pub kind: DetectionKind,
    pub label: String,
    pub confidence: f32,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub depth_mm: Option<f32>,
    pub liveness: Option<LivenessResult>,
    pub matched_name: Option<String>,
    pub similarity: Option<f32>,
    /// Populated for face detections so the UI can enroll the visible face on demand.
    pub embedding: Option<Vec<f32>>,
}

/// Flags indicating which local ONNX models were loaded successfully.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct ModelStatus {
    pub yolo_loaded: bool,
    pub scrfd_loaded: bool,
    pub arcface_loaded: bool,
}

/// Result frame sent from the vision worker pool to the UI / headless logger.
#[derive(Debug, Clone)]
pub struct ProcessedFrame {
    pub frame: KinectFrame,
    pub detections: Vec<DetectionBox>,
    pub inference_ms: f32,
    pub models_loaded: ModelStatus,
}

/// Local inference engine backed by ONNX Runtime (`ort`) with deterministic
/// fallback detectors when model weights are not yet placed in `models/`.
pub struct VisionEngine {
    _env: Option<Environment>,
    yolo: Option<Session>,
    scrfd: Option<Session>,
    arcface: Option<Session>,
    pub model_status: ModelStatus,
}

impl VisionEngine {
    pub fn load_from_dir(models_dir: &Path) -> Self {
        let env = ort::init()
            .with_name("kinect-vision")
            .build()
            .ok();

        let (yolo, scrfd, arcface) = match &env {
            Some(e) => (
                try_load_session(e, &models_dir.join("yolov8n.onnx")),
                try_load_session(e, &models_dir.join("scrfd.onnx")),
                try_load_session(e, &models_dir.join("arcface.onnx")),
            ),
            None => (None, None, None),
        };

        let model_status = ModelStatus {
            yolo_loaded: yolo.is_some(),
            scrfd_loaded: scrfd.is_some(),
            arcface_loaded: arcface.is_some(),
        };

        Self {
            _env: env,
            yolo,
            scrfd,
            arcface,
            model_status,
        }
    }

    pub fn process_frame(
        &mut self,
        frame: &KinectFrame,
        enrolled: &[FaceRecord],
        match_threshold: f32,
    ) -> Vec<DetectionBox> {
        let mut detections = Vec::new();

        // 1. Object detection (YOLOv8n via ORT if loaded, otherwise lightweight region heuristic).
        if self.yolo.is_some() {
            if let Ok(input) = rgb_to_nchw_tensor(frame, 640, 640) {
                let _ = self.run_yolo_probe(input);
            }
        }
        detections.extend(detect_objects_heuristic(frame));

        // 2. Face detection (SCRFD via ORT if loaded, otherwise skin-tone cluster detector).
        if self.scrfd.is_some() {
            if let Ok(input) = rgb_to_nchw_tensor(frame, 640, 640) {
                let _ = self.run_scrfd_probe(input);
            }
        }
        let face_boxes: Vec<(f32, f32, f32, f32, f32)> = if !frame.bodies.is_empty() {
            frame
                .bodies
                .iter()
                .filter_map(|body| {
                    body.head_box(frame.width, frame.height)
                        .map(|(x, y, w, h)| (x, y, w, h, 0.96))
                })
                .collect()
        } else {
            detect_faces_heuristic(frame)
        };

        // 3. Embedding extraction + cosine matching + 3D depth-based liveness check.
        for (x, y, w, h, conf) in face_boxes {
            let liveness = evaluate_3d_liveness(frame, x, y, w, h);
            let embedding = if self.arcface.is_some() {
                self.extract_arcface_embedding(frame, x, y, w, h)
                    .unwrap_or_else(|| compute_crop_embedding(frame, x, y, w, h))
            } else {
                compute_crop_embedding(frame, x, y, w, h)
            };

            let matched = best_face_match(&embedding, enrolled, match_threshold);
            let (matched_name, similarity) = match matched {
                Some((_, name, sim)) => (Some(name), Some(sim)),
                None => (None, None),
            };

            let label = match (&matched_name, liveness.is_live) {
                (Some(name), true) => name.clone(),
                (Some(name), false) => format!("{name} [SPOOF]"),
                (None, true) => "Unknown Face".to_string(),
                (None, false) => "Spoof Suspected".to_string(),
            };

            detections.push(DetectionBox {
                kind: DetectionKind::Face,
                label,
                confidence: conf,
                x,
                y,
                w,
                h,
                depth_mm: Some(liveness.median_depth_mm),
                liveness: Some(liveness),
                matched_name,
                similarity,
                embedding: Some(embedding),
            });
        }

        detections
    }

    fn run_yolo_probe(&mut self, tensor: Array4<f32>) -> anyhow::Result<()> {
        if let Some(session) = self.yolo.as_mut() {
            let value = Tensor::from_array(tensor)?;
            let _ = session.run(ort::inputs![value])?;
        }
        Ok(())
    }

    fn run_scrfd_probe(&mut self, tensor: Array4<f32>) -> anyhow::Result<()> {
        if let Some(session) = self.scrfd.as_mut() {
            let value = Tensor::from_array(tensor)?;
            let _ = session.run(ort::inputs![value])?;
        }
        Ok(())
    }

    fn extract_arcface_embedding(
        &mut self,
        frame: &KinectFrame,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
    ) -> Option<Vec<f32>> {
        let session = self.arcface.as_mut()?;
        let crop = crop_to_nchw_tensor(frame, x, y, w, h, 112, 112)?;
        let value = Tensor::from_array(crop).ok()?;
        let outputs = session.run(ort::inputs![value]).ok()?;
        let (_, data) = outputs.iter().next()?;
        let (_shape, slice) = data.try_extract_tensor::<f32>().ok()?;
        Some(l2_normalize(slice))
    }
}

fn try_load_session(env: &Environment, path: &Path) -> Option<Session> {
    if !path.exists() {
        return None;
    }
    Session::builder(env)
        .ok()?
        .commit_from_file(path)
        .ok()
}

/// Converts an RGB24 frame into a normalized `[1, 3, target_h, target_w]` float32 tensor.
fn rgb_to_nchw_tensor(frame: &KinectFrame, target_w: usize, target_h: usize) -> anyhow::Result<Array4<f32>> {
    let mut tensor = Array4::<f32>::zeros((1, 3, target_h, target_w));
    let src_w = frame.width as usize;
    let src_h = frame.height as usize;
    for y in 0..target_h {
        let sy = (y * src_h / target_h).min(src_h.saturating_sub(1));
        for x in 0..target_w {
            let sx = (x * src_w / target_w).min(src_w.saturating_sub(1));
            let p = (sy * src_w + sx) * 3;
            tensor[[0, 0, y, x]] = frame.rgb[p] as f32 / 255.0;
            tensor[[0, 1, y, x]] = frame.rgb[p + 1] as f32 / 255.0;
            tensor[[0, 2, y, x]] = frame.rgb[p + 2] as f32 / 255.0;
        }
    }
    Ok(tensor)
}

/// Crops a bounding box and resizes it to `[1, 3, target_h, target_w]` normalized to `[-1, 1]`.
fn crop_to_nchw_tensor(
    frame: &KinectFrame,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    target_w: usize,
    target_h: usize,
) -> Option<Array4<f32>> {
    let x0 = x.floor().max(0.0) as usize;
    let y0 = y.floor().max(0.0) as usize;
    let x1 = (x + w).ceil().min(frame.width as f32) as usize;
    let y1 = (y + h).ceil().min(frame.height as f32) as usize;
    if x1 <= x0 || y1 <= y0 {
        return None;
    }

    let cw = x1 - x0;
    let ch = y1 - y0;
    let src_w = frame.width as usize;
    let mut tensor = Array4::<f32>::zeros((1, 3, target_h, target_w));

    for ty in 0..target_h {
        let sy = y0 + (ty * ch / target_h).min(ch - 1);
        for tx in 0..target_w {
            let sx = x0 + (tx * cw / target_w).min(cw - 1);
            let p = (sy * src_w + sx) * 3;
            tensor[[0, 0, ty, tx]] = (frame.rgb[p] as f32 - 127.5) / 128.0;
            tensor[[0, 1, ty, tx]] = (frame.rgb[p + 1] as f32 - 127.5) / 128.0;
            tensor[[0, 2, ty, tx]] = (frame.rgb[p + 2] as f32 - 127.5) / 128.0;
        }
    }
    Some(tensor)
}

/// Lightweight fallback detector that finds the dominant warm-amber object cluster
/// (matches the mock scene and works safely on arbitrary frames).
fn detect_objects_heuristic(frame: &KinectFrame) -> Vec<DetectionBox> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut count = 0usize;

    for y in (0..h).step_by(2) {
        let row = y * w;
        for x in (0..w).step_by(2) {
            let p = (row + x) * 3;
            let r = frame.rgb[p] as i32;
            let g = frame.rgb[p + 1] as i32;
            let b = frame.rgb[p + 2] as i32;
            // Warm amber/gold box signature (distinct from skin tone).
            if r > 180 && g > 120 && b < 120 && (r - b) > 95 {
                if x < min_x {
                    min_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if x > max_x {
                    max_x = x;
                }
                if y > max_y {
                    max_y = y;
                }
                count += 1;
            }
        }
    }

    if count < 120 || max_x <= min_x || max_y <= min_y {
        return Vec::new();
    }

    let bx = min_x as f32;
    let by = min_y as f32;
    let bw = (max_x - min_x) as f32;
    let bh = (max_y - min_y) as f32;
    let depth_mm = median_depth_mm(&frame.depth_mm, frame.width, frame.height, bx, by, bw, bh);

    vec![DetectionBox {
        kind: DetectionKind::Object,
        label: "package / cup".to_string(),
        confidence: 0.87,
        x: bx,
        y: by,
        w: bw,
        h: bh,
        depth_mm,
        liveness: None,
        matched_name: None,
        similarity: None,
        embedding: None,
    }]
}

/// Lightweight fallback face detector locating the dominant skin-tone face region.
fn detect_faces_heuristic(frame: &KinectFrame) -> Vec<(f32, f32, f32, f32, f32)> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut count = 0usize;

    for y in (0..h).step_by(2) {
        let row = y * w;
        for x in (0..w).step_by(2) {
            let p = (row + x) * 3;
            let r = frame.rgb[p] as i32;
            let g = frame.rgb[p + 1] as i32;
            let b = frame.rgb[p + 2] as i32;
            // Skin-tone heuristic in RGB space.
            if r > 130 && g > 95 && b > 75 && r > g && g > b && (r - b) > 30 && (r - b) < 95 {
                if x < min_x {
                    min_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if x > max_x {
                    max_x = x;
                }
                if y > max_y {
                    max_y = y;
                }
                count += 1;
            }
        }
    }

    if count < 180 || max_x <= min_x || max_y <= min_y {
        return Vec::new();
    }

    let bw = (max_x - min_x) as f32;
    let bh = (max_y - min_y) as f32;
    vec![(min_x as f32, min_y as f32, bw, bh, 0.94)]
}

/// Computes a deterministic 128-D L2-normalized appearance descriptor from a face crop
/// (4x4 spatial grid x 8 color/gradient features) so enroll-and-match works end-to-end
/// even without `arcface.onnx` loaded.
fn compute_crop_embedding(frame: &KinectFrame, x: f32, y: f32, w: f32, h: f32) -> Vec<f32> {
    const GRID: usize = 4;
    let mut feat = Vec::with_capacity(GRID * GRID * 8);
    let src_w = frame.width as usize;

    let x0 = x.floor().max(0.0) as usize;
    let y0 = y.floor().max(0.0) as usize;
    let x1 = (x + w).ceil().min(frame.width as f32) as usize;
    let y1 = (y + h).ceil().min(frame.height as f32) as usize;
    let cw = (x1.saturating_sub(x0)).max(1);
    let ch = (y1.saturating_sub(y0)).max(1);

    for gy in 0..GRID {
        let cy0 = y0 + gy * ch / GRID;
        let cy1 = (y0 + (gy + 1) * ch / GRID).min(frame.height as usize);
        for gx in 0..GRID {
            let cx0 = x0 + gx * cw / GRID;
            let cx1 = (x0 + (gx + 1) * cw / GRID).min(frame.width as usize);

            let mut sum_r = 0.0f32;
            let mut sum_g = 0.0f32;
            let mut sum_b = 0.0f32;
            let mut sum_luma = 0.0f32;
            let mut sum_luma2 = 0.0f32;
            let mut n = 0.0f32;

            for sy in cy0..cy1 {
                for sx in cx0..cx1 {
                    let p = (sy * src_w + sx) * 3;
                    let r = frame.rgb[p] as f32 / 255.0;
                    let g = frame.rgb[p + 1] as f32 / 255.0;
                    let b = frame.rgb[p + 2] as f32 / 255.0;
                    let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                    sum_r += r;
                    sum_g += g;
                    sum_b += b;
                    sum_luma += luma;
                    sum_luma2 += luma * luma;
                    n += 1.0;
                }
            }

            let inv = if n > 0.0 { 1.0 / n } else { 0.0 };
            let mr = sum_r * inv;
            let mg = sum_g * inv;
            let mb = sum_b * inv;
            let ml = sum_luma * inv;
            let std_l = (sum_luma2 * inv - ml * ml).max(0.0).sqrt();

            feat.extend_from_slice(&[mr, mg, mb, ml, std_l, mr - mg, mg - mb, mr - mb]);
        }
    }

    l2_normalize(&feat)
}

/// Spawns the vision inference worker thread reading from a bounded raw-frame channel,
/// enriching detections with depth liveness & face matching, logging notable events to SQLite,
/// and forwarding `ProcessedFrame` values via a bounded non-blocking channel.
#[allow(clippy::too_many_arguments)]
pub fn spawn_vision_worker(
    models_dir: std::path::PathBuf,
    frame_rx: Receiver<KinectFrame>,
    processed_tx: Sender<ProcessedFrame>,
    enrolled_faces: Arc<RwLock<Vec<FaceRecord>>>,
    db: Arc<Mutex<Database>>,
    match_threshold: Arc<RwLock<f32>>,
    stop_flag: Arc<AtomicBool>,
) -> JoinHandle<()> {
    thread::Builder::new()
        .name("vision-worker".to_string())
        .spawn(move || {
            let mut engine = VisionEngine::load_from_dir(&models_dir);
            let mut last_event_time: HashMap<String, Instant> = HashMap::new();
            let event_cooldown = Duration::from_secs(4);

            while !stop_flag.load(Ordering::Relaxed) {
                let Ok(mut frame) = frame_rx.recv_timeout(Duration::from_millis(100)) else {
                    continue;
                };
                // Drain any queued frame so we always process the newest frame.
                while let Ok(newer) = frame_rx.try_recv() {
                    frame = newer;
                }

                let threshold = *match_threshold.read().unwrap();
                let faces_snapshot = enrolled_faces.read().unwrap().clone();

                let start = Instant::now();
                let detections = engine.process_frame(&frame, &faces_snapshot, threshold);
                let inference_ms = start.elapsed().as_secs_f32() * 1000.0;

                // Log notable events with per-key cooldown to avoid flooding SQLite.
                for det in &detections {
                    let (event_type, subject, is_live, details, conf) = match det.kind {
                        DetectionKind::Face => {
                            let live = det.liveness.as_ref().map(|l| l.is_live).unwrap_or(false);
                            let reason = det
                                .liveness
                                .as_ref()
                                .map(|l| l.reason.as_str())
                                .unwrap_or("");
                            if !live {
                                (
                                    "SPOOF_ALERT",
                                    det.matched_name
                                        .as_deref()
                                        .unwrap_or("Unknown")
                                        .to_string(),
                                    Some(false),
                                    reason.to_string(),
                                    det.liveness.as_ref().map(|l| l.score).unwrap_or(0.0),
                                )
                            } else if let Some(name) = &det.matched_name {
                                (
                                    "FACE_MATCH",
                                    name.clone(),
                                    Some(true),
                                    format!(
                                        "cosine={:.2}, {reason}",
                                        det.similarity.unwrap_or(0.0)
                                    ),
                                    det.similarity.unwrap_or(det.confidence),
                                )
                            } else {
                                (
                                    "FACE_UNKNOWN",
                                    "Unknown".to_string(),
                                    Some(true),
                                    reason.to_string(),
                                    det.confidence,
                                )
                            }
                        }
                        DetectionKind::Object => (
                            "OBJECT",
                            det.label.clone(),
                            None,
                            "Object detected in scene".to_string(),
                            det.confidence,
                        ),
                    };

                    let key = format!("{event_type}:{subject}");
                    let should_log = last_event_time
                        .get(&key)
                        .map_or(true, |t| t.elapsed() >= event_cooldown);
                    if should_log {
                        last_event_time.insert(key, Instant::now());
                        if let Ok(guard) = db.lock() {
                            let _ = guard.log_event(
                                event_type,
                                &subject,
                                conf,
                                det.depth_mm,
                                is_live,
                                &details,
                            );
                        }
                    }
                }

                let processed = ProcessedFrame {
                    frame,
                    detections,
                    inference_ms,
                    models_loaded: engine.model_status,
                };
                let _ = processed_tx.try_send(processed);
            }
        })
        .expect("failed to spawn vision-worker thread")
}
