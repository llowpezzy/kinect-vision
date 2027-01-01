pub mod kinect;
#[cfg(target_os = "windows")]
pub mod kinect_v2_win;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// Current lifecycle state of the Kinect sensor capture pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SensorStatus {
    Searching,
    Connected,
    Disconnected(String),
}

impl SensorStatus {
    pub fn label(&self) -> String {
        match self {
            SensorStatus::Searching => "Searching for Kinect...".to_string(),
            SensorStatus::Connected => "Connected".to_string(),
            SensorStatus::Disconnected(reason) => format!("Disconnected: {reason}"),
        }
    }

    pub fn is_connected(&self) -> bool {
        matches!(self, SensorStatus::Connected)
    }
}

/// Number of anatomical joints in a Microsoft Kinect v2 skeleton.
pub const BODY_JOINT_COUNT: usize = 25;

/// Standard Kinect v2 anatomical bone segments connecting pairs of `JointType` indices.
pub const BONE_CONNECTIONS: &[(usize, usize)] = &[
    // Torso & head
    (0, 1),   // SpineBase -> SpineMid
    (1, 20),  // SpineMid -> SpineShoulder
    (20, 2),  // SpineShoulder -> Neck
    (2, 3),   // Neck -> Head
    // Left arm
    (20, 4),  // SpineShoulder -> ShoulderLeft
    (4, 5),   // ShoulderLeft -> ElbowLeft
    (5, 6),   // ElbowLeft -> WristLeft
    (6, 7),   // WristLeft -> HandLeft
    (7, 21),  // HandLeft -> HandTipLeft
    (6, 22),  // WristLeft -> ThumbLeft
    // Right arm
    (20, 8),  // SpineShoulder -> ShoulderRight
    (8, 9),   // ShoulderRight -> ElbowRight
    (9, 10),  // ElbowRight -> WristRight
    (10, 11), // WristRight -> HandRight
    (11, 23), // HandRight -> HandTipRight
    (10, 24), // WristRight -> ThumbRight
    // Left leg
    (0, 12),  // SpineBase -> HipLeft
    (12, 13), // HipLeft -> KneeLeft
    (13, 14), // KneeLeft -> AnkleLeft
    (14, 15), // AnkleLeft -> FootLeft
    // Right leg
    (0, 16),  // SpineBase -> HipRight
    (16, 17), // HipRight -> KneeRight
    (17, 18), // KneeRight -> AnkleRight
    (18, 19), // AnkleRight -> FootRight
];

/// Joint tracking confidence returned by Kinect v2 body tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrackingState {
    NotTracked,
    Inferred,
    Tracked,
}

/// A single tracked skeleton joint projected into frame pixel coordinates.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Joint2D {
    pub joint_type: u8,
    pub x: f32,
    pub y: f32,
    /// Distance from the Kinect sensor in meters.
    pub z_m: f32,
    pub state: TrackingState,
}

/// Tracked 25-joint body skeleton for a single person (up to 6 simultaneous on Kinect v2).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BodySkeleton {
    pub tracking_id: u64,
    /// Stable slot index (0..5) for assigning distinct overlay colors per person.
    pub color_index: usize,
    pub joints: Vec<Joint2D>,
}

impl BodySkeleton {
    /// Returns the joint with the given Kinect v2 `JointType` index if present and tracked.
    pub fn joint(&self, joint_type: usize) -> Option<&Joint2D> {
        self.joints
            .iter()
            .find(|j| j.joint_type as usize == joint_type && j.state != TrackingState::NotTracked)
    }

    /// Returns the approximate distance from the sensor (meters) using SpineMid or SpineBase.
    pub fn depth_m(&self) -> Option<f32> {
        self.joint(1)
            .or_else(|| self.joint(0))
            .or_else(|| self.joint(3))
            .map(|j| j.z_m)
    }

    /// Estimates a face bounding box `(x, y, w, h)` in frame pixels around the Head joint.
    pub fn head_box(&self, frame_w: u32, frame_h: u32) -> Option<(f32, f32, f32, f32)> {
        let head = self.joint(3)?;
        let z = head.z_m.max(0.45);
        // Scale face box inversely with distance (~0.24 m tall human head projected onto frame).
        let scale = (frame_h as f32 * 0.24) / z;
        let bh = scale.clamp(36.0, frame_h as f32 * 0.55);
        let bw = (bh * 0.78).clamp(30.0, frame_w as f32 * 0.45);
        let x = (head.x - bw * 0.5).clamp(0.0, (frame_w as f32 - bw).max(0.0));
        let y = (head.y - bh * 0.52).clamp(0.0, (frame_h as f32 - bh).max(0.0));
        Some((x, y, bw, bh))
    }
}

/// Synchronized RGB + 16-bit depth + multi-person body tracking frame.
#[derive(Debug, Clone)]
pub struct KinectFrame {
    pub width: u32,
    pub height: u32,
    /// Packed RGB24 bytes (length == width * height * 3).
    pub rgb: Vec<u8>,
    /// Depth values in millimeters (0 indicates invalid/no-return pixel).
    pub depth_mm: Vec<u16>,
    /// Tracked person skeletons (up to 6 simultaneous people on Kinect v2).
    pub bodies: Vec<BodySkeleton>,
    pub timestamp: DateTime<Utc>,
    pub frame_id: u64,
    pub is_mock: bool,
}

impl KinectFrame {
    /// Converts the 16-bit depth map into a colorized RGB24 preview image for the UI.
    pub fn depth_to_rgb(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.depth_mm.len() * 3);
        const MIN_MM: f32 = 400.0;
        const MAX_MM: f32 = 4000.0;

        for &d in &self.depth_mm {
            if d == 0 {
                out.extend_from_slice(&[12, 14, 20]);
                continue;
            }
            let norm = ((d as f32 - MIN_MM) / (MAX_MM - MIN_MM)).clamp(0.0, 1.0);
            // Near = warm cyan/bright emerald, Far = deep indigo/blue
            let t = 1.0 - norm;
            let r = (t * t * 235.0) as u8;
            let g = (t * 220.0 + (1.0 - t) * 40.0) as u8;
            let b = ((1.0 - t) * 190.0 + t * 90.0) as u8;
            out.extend_from_slice(&[r, g, b]);
        }
        out
    }
}

/// Summary statistics for valid depth samples inside a rectangular region of interest.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DepthStats {
    pub min_mm: f32,
    pub max_mm: f32,
    pub median_mm: f32,
    pub std_dev_mm: f32,
    pub valid_ratio: f32,
    pub sample_count: usize,
}

/// Output of 3D depth-based anti-spoofing liveness analysis on a face bounding box.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LivenessResult {
    pub is_live: bool,
    /// Confidence score in [0.0, 1.0].
    pub score: f32,
    pub median_depth_mm: f32,
    pub depth_std_dev_mm: f32,
    /// Positive when the center (nose/brow) is closer to the sensor than the outer cheeks/border.
    pub relief_mm: f32,
    pub reason: String,
}

/// Computes clamped pixel bounds `[x0, y0, x1, y1)` for a floating-point ROI.
fn clamp_roi(width: u32, height: u32, x: f32, y: f32, w: f32, h: f32) -> (u32, u32, u32, u32) {
    let x0 = x.floor().max(0.0) as u32;
    let y0 = y.floor().max(0.0) as u32;
    let x1 = (x + w).ceil().min(width as f32).max(x0 as f32) as u32;
    let y1 = (y + h).ceil().min(height as f32).max(y0 as f32) as u32;
    (x0.min(width), y0.min(height), x1.min(width), y1.min(height))
}

fn median_from_slice(values: &mut [u16]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    let mid = values.len() / 2;
    values.select_nth_unstable(mid);
    let hi = values[mid] as f32;
    if values.len() % 2 == 1 {
        Some(hi)
    } else {
        let lo = values[..mid].iter().copied().max().unwrap_or(values[mid]) as f32;
        Some((lo + hi) * 0.5)
    }
}

/// Computes the median valid depth (in millimeters) within the given bounding box.
pub fn median_depth_mm(
    depth_mm: &[u16],
    width: u32,
    height: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
) -> Option<f32> {
    let (x0, y0, x1, y1) = clamp_roi(width, height, x, y, w, h);
    if x1 <= x0 || y1 <= y0 || depth_mm.len() < (width * height) as usize {
        return None;
    }

    let mut samples = Vec::new();
    let stride = width as usize;
    for row in y0..y1 {
        let row_start = row as usize * stride;
        for col in x0..x1 {
            let d = depth_mm[row_start + col as usize];
            if d > 0 {
                samples.push(d);
            }
        }
    }

    median_from_slice(&mut samples)
}

/// Computes median, min, max, standard deviation, and valid pixel coverage for an ROI.
pub fn depth_stats_in_roi(
    depth_mm: &[u16],
    width: u32,
    height: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
) -> Option<DepthStats> {
    let (x0, y0, x1, y1) = clamp_roi(width, height, x, y, w, h);
    if x1 <= x0 || y1 <= y0 || depth_mm.len() < (width * height) as usize {
        return None;
    }

    let total_pixels = ((x1 - x0) * (y1 - y0)) as usize;
    let mut samples = Vec::with_capacity(total_pixels);
    let mut min_v = u16::MAX;
    let mut max_v = 0u16;
    let mut sum = 0.0f64;

    let stride = width as usize;
    for row in y0..y1 {
        let row_start = row as usize * stride;
        for col in x0..x1 {
            let d = depth_mm[row_start + col as usize];
            if d > 0 {
                samples.push(d);
                if d < min_v {
                    min_v = d;
                }
                if d > max_v {
                    max_v = d;
                }
                sum += d as f64;
            }
        }
    }

    if samples.is_empty() {
        return None;
    }

    let count = samples.len();
    let mean = sum / count as f64;
    let variance = samples
        .iter()
        .map(|&d| {
            let diff = d as f64 - mean;
            diff * diff
        })
        .sum::<f64>()
        / count as f64;

    let median_mm = median_from_slice(&mut samples).unwrap_or(mean as f32);

    Some(DepthStats {
        min_mm: min_v as f32,
        max_mm: max_v as f32,
        median_mm,
        std_dev_mm: variance.sqrt() as f32,
        valid_ratio: count as f32 / total_pixels as f32,
        sample_count: count,
    })
}

/// Evaluates whether a detected face region exhibits true 3D human geometry
/// rather than a flat photo, printed cutout, or phone screen spoof.
pub fn evaluate_3d_liveness(
    frame: &KinectFrame,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
) -> LivenessResult {
    const MIN_FACE_DEPTH_MM: f32 = 300.0;
    const MAX_FACE_DEPTH_MM: f32 = 4500.0;
    const MIN_VALID_RATIO: f32 = 0.35;
    const MIN_RELIEF_MM: f32 = 12.0;
    const MIN_STD_DEV_MM: f32 = 7.0;

    let Some(overall) = depth_stats_in_roi(&frame.depth_mm, frame.width, frame.height, x, y, w, h)
    else {
        return LivenessResult {
            is_live: false,
            score: 0.0,
            median_depth_mm: 0.0,
            depth_std_dev_mm: 0.0,
            relief_mm: 0.0,
            reason: "No valid depth data in face ROI".to_string(),
        };
    };

    if overall.valid_ratio < MIN_VALID_RATIO {
        return LivenessResult {
            is_live: false,
            score: 0.1,
            median_depth_mm: overall.median_mm,
            depth_std_dev_mm: overall.std_dev_mm,
            relief_mm: 0.0,
            reason: format!(
                "Insufficient depth coverage ({:.0}%)",
                overall.valid_ratio * 100.0
            ),
        };
    }

    if overall.median_mm < MIN_FACE_DEPTH_MM || overall.median_mm > MAX_FACE_DEPTH_MM {
        return LivenessResult {
            is_live: false,
            score: 0.15,
            median_depth_mm: overall.median_mm,
            depth_std_dev_mm: overall.std_dev_mm,
            relief_mm: 0.0,
            reason: format!("Face depth out of range ({:.0} mm)", overall.median_mm),
        };
    }

    // Center region approximates nose/brow ridge.
    let cx = x + w * 0.32;
    let cy = y + h * 0.30;
    let cw = w * 0.36;
    let ch = h * 0.36;
    let center_median = median_depth_mm(&frame.depth_mm, frame.width, frame.height, cx, cy, cw, ch)
        .unwrap_or(overall.median_mm);

    // Outer edge strips approximate cheeks/temple/jaw contour (farther from sensor).
    let mut edge_samples = Vec::new();
    let (x0, y0, x1, y1) = clamp_roi(frame.width, frame.height, x, y, w, h);
    let band_x = ((x1 - x0) / 5).max(1);
    let band_y = ((y1 - y0) / 5).max(1);
    let stride = frame.width as usize;

    for row in y0..y1 {
        let row_start = row as usize * stride;
        let is_y_edge = row < y0 + band_y || row >= y1.saturating_sub(band_y);
        for col in x0..x1 {
            let is_x_edge = col < x0 + band_x || col >= x1.saturating_sub(band_x);
            if is_x_edge || is_y_edge {
                let d = frame.depth_mm[row_start + col as usize];
                if d > 0 && (d as f32 - overall.median_mm).abs() < 260.0 {
                    edge_samples.push(d);
                }
            }
        }
    }

    let edge_median = median_from_slice(&mut edge_samples).unwrap_or(overall.median_mm);
    // Positive relief means the center protrudes closer to the Kinect than the edges.
    let relief_mm = edge_median - center_median;

    let relief_score = (relief_mm / 38.0).clamp(0.0, 1.0);
    let variance_score = (overall.std_dev_mm / 26.0).clamp(0.0, 1.0);
    let score = (relief_score * 0.65 + variance_score * 0.35).clamp(0.0, 1.0);

    let is_live = relief_mm >= MIN_RELIEF_MM && overall.std_dev_mm >= MIN_STD_DEV_MM;
    let reason = if is_live {
        format!(
            "3D face geometry verified (relief {relief_mm:.1} mm, σ {:.1} mm)",
            overall.std_dev_mm
        )
    } else if relief_mm < MIN_RELIEF_MM {
        format!("Flat surface / spoof suspected (relief {relief_mm:.1} mm < {MIN_RELIEF_MM:.0} mm)")
    } else {
        format!(
            "Low depth variance / spoof suspected (σ {:.1} mm < {MIN_STD_DEV_MM:.0} mm)",
            overall.std_dev_mm
        )
    };

    LivenessResult {
        is_live,
        score,
        median_depth_mm: overall.median_mm,
        depth_std_dev_mm: overall.std_dev_mm,
        relief_mm,
        reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_frame(width: u32, height: u32, depth_mm: Vec<u16>) -> KinectFrame {
        KinectFrame {
            width,
            height,
            rgb: vec![0u8; (width * height * 3) as usize],
            depth_mm,
            bodies: Vec::new(),
            timestamp: Utc::now(),
            frame_id: 1,
            is_mock: true,
        }
    }

    #[test]
    fn test_body_skeleton_head_box_and_depth() {
        let skel = BodySkeleton {
            tracking_id: 42,
            color_index: 0,
            joints: vec![
                Joint2D {
                    joint_type: 1, // SpineMid
                    x: 320.0,
                    y: 220.0,
                    z_m: 1.5,
                    state: TrackingState::Tracked,
                },
                Joint2D {
                    joint_type: 3, // Head
                    x: 320.0,
                    y: 120.0,
                    z_m: 1.4,
                    state: TrackingState::Tracked,
                },
            ],
        };
        assert_eq!(skel.depth_m(), Some(1.5));
        let (x, y, w, h) = skel.head_box(640, 360).unwrap();
        assert!(w > 25.0 && h > 30.0);
        assert!(x >= 0.0 && y >= 0.0);
        assert!(x + w <= 640.0 && y + h <= 360.0);
    }

    #[test]
    fn test_median_depth_ignores_zeros() {
        let depth = vec![0, 1000, 0, 1200, 1100, 0, 1300, 1150, 0];
        let med = median_depth_mm(&depth, 3, 3, 0.0, 0.0, 3.0, 3.0).unwrap();
        assert!((med - 1150.0).abs() < 0.01);
    }

    #[test]
    fn test_liveness_accepts_3d_curved_face() {
        let w = 100u32;
        let h = 100u32;
        let mut depth = vec![2000u16; (w * h) as usize];
        let cx = 50.0f32;
        let cy = 50.0f32;
        let rx = 30.0f32;
        let ry = 38.0f32;

        for y in 12..88 {
            for x in 20..80 {
                let nx = (x as f32 - cx) / rx;
                let ny = (y as f32 - cy) / ry;
                let r2 = nx * nx + ny * ny;
                if r2 <= 1.0 {
                    // Hemisphere protruding 65 mm closer at the center.
                    let bulge = (1.0 - r2).sqrt() * 65.0;
                    depth[(y * w + x) as usize] = (1050.0 - bulge) as u16;
                } else {
                    depth[(y * w + x) as usize] = 1060;
                }
            }
        }

        let frame = make_frame(w, h, depth);
        let result = evaluate_3d_liveness(&frame, 20.0, 12.0, 60.0, 76.0);
        assert!(result.is_live, "expected live face, got: {:?}", result);
        assert!(result.relief_mm > 20.0);
    }

    #[test]
    fn test_liveness_rejects_flat_photo_spoof() {
        let w = 100u32;
        let h = 100u32;
        let depth = vec![1000u16; (w * h) as usize];
        let frame = make_frame(w, h, depth);
        let result = evaluate_3d_liveness(&frame, 20.0, 12.0, 60.0, 76.0);
        assert!(!result.is_live, "expected spoof rejection, got: {:?}", result);
        assert!(result.relief_mm.abs() < 1.0);
    }

    #[test]
    fn test_liveness_rejects_missing_depth() {
        let w = 64u32;
        let h = 64u32;
        let depth = vec![0u16; (w * h) as usize];
        let frame = make_frame(w, h, depth);
        let result = evaluate_3d_liveness(&frame, 10.0, 10.0, 30.0, 30.0);
        assert!(!result.is_live);
    }
}
