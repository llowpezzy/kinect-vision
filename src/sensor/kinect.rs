use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use chrono::Utc;
use crossbeam_channel::Sender;

use super::{KinectFrame, SensorStatus};

/// Configuration for the Kinect capture thread and fallback generator.
#[derive(Debug, Clone)]
pub struct SensorConfig {
    /// Forces mock frame generation even if a Kinect device is attached.
    pub force_mock: bool,
    /// Interval between reconnect probes when no sensor is available (default: 2 s).
    pub retry_interval: Duration,
    /// Target frame rate for the mock generator and capture loop.
    pub target_fps: u32,
    pub width: u32,
    pub height: u32,
}

impl Default for SensorConfig {
    fn default() -> Self {
        Self {
            force_mock: false,
            retry_interval: Duration::from_secs(2),
            target_fps: 20,
            width: 640,
            height: 480,
        }
    }
}

/// Probes the system for a connected Microsoft Kinect v1 or v2 sensor.
///
/// When compiled with `--features kinect-v2` or `--features libfreenect`, this
/// is the hook where the native SDK initialization would be invoked.
pub fn probe_hardware() -> Result<Option<String>, String> {
    #[cfg(feature = "kinect-v2")]
    {
        // Hook for linking freenect2 / Kinect for Windows v2 SDK.
        return Ok(Some("Kinect v2 SDK backend enabled".to_string()));
    }

    #[cfg(feature = "libfreenect")]
    {
        // Hook for linking libfreenect (Kinect v1 / Xbox 360).
        return Ok(Some("libfreenect backend enabled".to_string()));
    }

    #[cfg(not(any(feature = "kinect-v2", feature = "libfreenect")))]
    {
        #[allow(dead_code)]
        const KINECT_VENDOR: &str = "045e";
        #[allow(dead_code)]
        const KINECT_PRODUCTS: &[(&str, &str)] = &[
            ("02ae", "Kinect v1 Camera (Xbox 360)"),
            ("02bf", "Kinect v1 Camera (Windows)"),
            ("02c2", "Kinect v1 Motor"),
            ("02c4", "Kinect v2 Sensor"),
            ("02d8", "Kinect v2 Sensor"),
            ("02d9", "Kinect v2 Sensor"),
        ];

        // Safe, dependency-free USB presence check on Linux.
        #[cfg(target_os = "linux")]
        {
            if let Ok(entries) = std::fs::read_dir("/sys/bus/usb/devices") {
                for entry in entries.flatten() {
                    let path = entry.path();
                    let vid = std::fs::read_to_string(path.join("idVendor"))
                        .map(|s| s.trim().to_ascii_lowercase())
                        .unwrap_or_default();
                    if vid != KINECT_VENDOR {
                        continue;
                    }
                    let pid = std::fs::read_to_string(path.join("idProduct"))
                        .map(|s| s.trim().to_ascii_lowercase())
                        .unwrap_or_default();
                    if let Some((_, name)) = KINECT_PRODUCTS.iter().find(|(p, _)| *p == pid) {
                        return Ok(Some((*name).to_string()));
                    }
                }
            }
        }

        // Safe, dependency-free USB presence check on Windows using built-in pnputil.
        // Uses CREATE_NO_WINDOW (0x08000000) so polling never flashes a console window.
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;

            if let Ok(output) = std::process::Command::new("pnputil")
                .args(["/enum-devices", "/connected"])
                .creation_flags(CREATE_NO_WINDOW)
                .output()
            {
                let text = String::from_utf8_lossy(&output.stdout).to_ascii_lowercase();
                for (pid, name) in KINECT_PRODUCTS {
                    let needle = format!("vid_{KINECT_VENDOR}&pid_{pid}");
                    if text.contains(&needle) {
                        return Ok(Some((*name).to_string()));
                    }
                }
            }
        }

        Ok(None)
    }
}

/// Deterministic synthetic RGB + 16-bit depth frame generator for testing the
/// full UI, 3D liveness detector, face matcher, and SQLite pipeline without hardware.
pub struct MockFrameGenerator {
    width: u32,
    height: u32,
    frame_id: u64,
}

impl MockFrameGenerator {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            frame_id: 0,
        }
    }

    pub fn next_frame(&mut self) -> KinectFrame {
        self.frame_id += 1;
        let t = self.frame_id as f32 * 0.045;
        let w = self.width;
        let h = self.height;
        let pixel_count = (w * h) as usize;
        let mut rgb = vec![0u8; pixel_count * 3];
        let mut depth_mm = vec![2400u16; pixel_count];

        // Animate a person gently swaying across the center of the frame.
        let face_cx = w as f32 * 0.48 + (t * 0.7).sin() * 48.0;
        let face_cy = h as f32 * 0.36 + (t * 1.1).cos() * 14.0;
        let face_rx = w as f32 * 0.088;
        let face_ry = h as f32 * 0.145;

        // Periodically simulate a flat-photo spoof attack (for ~45 frames every 220 frames)
        // so the user can observe 3D liveness switching between LIVE and SPOOF ALERT.
        let is_spoof_cycle = (self.frame_id % 220) >= 175;

        // Secondary object (e.g. cup / tablet on a desk) moving smoothly on the right.
        let obj_cx = w as f32 * 0.77 + (t * 0.5).cos() * 20.0;
        let obj_cy = h as f32 * 0.68;
        let obj_hw = w as f32 * 0.075;
        let obj_hh = h as f32 * 0.105;

        let torso_cx = face_cx;
        let torso_top = face_cy + face_ry * 0.85;
        let torso_hw = face_rx * 2.25;

        for y in 0..h {
            let yf = y as f32;
            let row_grad = yf / h as f32;
            for x in 0..w {
                let xf = x as f32;
                let idx = (y * w + x) as usize;
                let p = idx * 3;

                // Dark studio room background with subtle grid lines.
                let mut r = (22.0 + row_grad * 18.0) as u8;
                let mut g = (27.0 + row_grad * 22.0) as u8;
                let mut b = (38.0 + row_grad * 28.0) as u8;
                let mut d = 2350u16 + ((yf * 0.6) as u16);

                if (x % 64 == 0) || (y % 64 == 0) {
                    r = r.saturating_add(10);
                    g = g.saturating_add(12);
                    b = b.saturating_add(16);
                }

                // Torso silhouette.
                let dx_t = (xf - torso_cx).abs();
                if yf >= torso_top && dx_t <= torso_hw * (1.0 + (yf - torso_top) * 0.0012) {
                    r = 46;
                    g = 72;
                    b = 112;
                    d = 1180;
                }

                // Secondary desk object (rounded box silhouette).
                if (xf - obj_cx).abs() <= obj_hw && (yf - obj_cy).abs() <= obj_hh {
                    r = 212;
                    g = 148;
                    b = 64;
                    d = 1380;
                    // Highlight band to give it visual definition.
                    if (yf - obj_cy).abs() < 8.0 {
                        r = 238;
                        g = 186;
                        b = 104;
                    }
                }

                // Head / face ellipsoid.
                let nx = (xf - face_cx) / face_rx;
                let ny = (yf - face_cy) / face_ry;
                let r2 = nx * nx + ny * ny;
                if r2 <= 1.0 {
                    // Warm skin tone with subtle directional shading.
                    let shade = (1.0 - r2 * 0.35).clamp(0.5, 1.0);
                    r = (218.0 * shade) as u8;
                    g = (172.0 * shade) as u8;
                    b = (142.0 * shade) as u8;

                    // Eyes.
                    let eye_y = -0.18;
                    let left_eye = (nx + 0.34).powi(2) + (ny - eye_y).powi(2) * 1.8;
                    let right_eye = (nx - 0.34).powi(2) + (ny - eye_y).powi(2) * 1.8;
                    if left_eye < 0.022 || right_eye < 0.022 {
                        r = 38;
                        g = 42;
                        b = 54;
                    }

                    // Nose bridge & mouth cue.
                    if nx.abs() < 0.08 && ny > -0.12 && ny < 0.28 {
                        r = r.saturating_sub(18);
                        g = g.saturating_sub(20);
                        b = b.saturating_sub(20);
                    }
                    if nx.abs() < 0.28 && (ny - 0.45).abs() < 0.045 {
                        r = 165;
                        g = 96;
                        b = 92;
                    }

                    // True 3D depth dome vs flat photo plane spoof.
                    if is_spoof_cycle {
                        // Flat printed photo / tablet held at constant depth.
                        d = 1040;
                    } else {
                        let dome = (1.0 - r2).sqrt() * 48.0;
                        // Nose ridge protrudes an additional ~14 mm toward the sensor.
                        let nose_bump = if nx.abs() < 0.16 && ny > -0.15 && ny < 0.26 {
                            14.0 * (1.0 - (nx / 0.16).abs())
                        } else {
                            0.0
                        };
                        d = (1090.0 - dome - nose_bump).round().max(400.0) as u16;
                    }
                }

                // Subtle moving horizontal scan indicator in mock feed.
                let scan_y = (self.frame_id * 3) as u32 % h;
                if y == scan_y {
                    g = g.saturating_add(16);
                    b = b.saturating_add(24);
                }

                rgb[p] = r;
                rgb[p + 1] = g;
                rgb[p + 2] = b;
                depth_mm[idx] = d;
            }
        }

        KinectFrame {
            width: w,
            height: h,
            rgb,
            depth_mm,
            timestamp: Utc::now(),
            frame_id: self.frame_id,
            is_mock: true,
        }
    }
}

/// Spawns the resilient hot-plug capture loop on a dedicated background thread.
///
/// The thread never panics when hardware is absent or unplugged. It reports
/// `SensorStatus` updates and pushes frames through a bounded channel using
/// `try_send` so stale frames are dropped rather than lagging the UI.
pub fn spawn_capture_thread(
    config: SensorConfig,
    frame_tx: Sender<KinectFrame>,
    status_tx: Sender<SensorStatus>,
    stop_flag: Arc<AtomicBool>,
) -> JoinHandle<()> {
    thread::Builder::new()
        .name("kinect-capture".to_string())
        .spawn(move || {
            let mut mock = MockFrameGenerator::new(config.width, config.height);
            let frame_interval = Duration::from_secs_f64(1.0 / config.target_fps.max(1) as f64);
            let mut last_probe = Instant::now() - config.retry_interval;
            let mut status = SensorStatus::Searching;
            let _ = status_tx.try_send(status.clone());

            #[cfg(target_os = "windows")]
            let mut v2_session: Option<super::kinect_v2_win::KinectV2Session> = None;
            #[cfg(target_os = "windows")]
            let mut last_live_frame = Instant::now() - Duration::from_secs(10);

            while !stop_flag.load(Ordering::Relaxed) {
                if config.force_mock {
                    if status != SensorStatus::Connected {
                        status = SensorStatus::Connected;
                        let _ = status_tx.try_send(status.clone());
                    }
                    let frame = mock.next_frame();
                    let _ = frame_tx.try_send(frame);
                    thread::sleep(frame_interval);
                    continue;
                }

                // On Windows, stream real RGB + depth frames from Kinect v2 (Kinect20.dll).
                #[cfg(target_os = "windows")]
                {
                    if v2_session.is_none() && last_probe.elapsed() >= config.retry_interval {
                        last_probe = Instant::now();
                        match super::kinect_v2_win::KinectV2Session::open() {
                            Ok(session) => {
                                v2_session = Some(session);
                                if status != SensorStatus::Searching {
                                    status = SensorStatus::Searching;
                                    let _ = status_tx.try_send(status.clone());
                                }
                            }
                            Err(err) => {
                                let next = SensorStatus::Disconnected(format!(
                                    "{err} (using mock feed)"
                                ));
                                if status != next {
                                    status = next;
                                    let _ = status_tx.try_send(status.clone());
                                }
                            }
                        }
                    }

                    if let Some(session) = v2_session.as_mut() {
                        if session.is_available() {
                            if status != SensorStatus::Connected {
                                status = SensorStatus::Connected;
                                let _ = status_tx.try_send(status.clone());
                            }
                            if let Some(frame) = session.try_acquire_frame() {
                                last_live_frame = Instant::now();
                                let _ = frame_tx.try_send(frame);
                                thread::sleep(Duration::from_millis(8));
                                continue;
                            }
                            // Wait briefly for the next 30 fps frame while keeping live mode.
                            if last_live_frame.elapsed() < Duration::from_secs(3) {
                                thread::sleep(Duration::from_millis(8));
                                continue;
                            }
                        } else {
                            let next = SensorStatus::Disconnected(
                                "Kinect v2 not available — check USB 3.0 & power".to_string(),
                            );
                            if status != next {
                                status = next;
                                let _ = status_tx.try_send(status.clone());
                            }
                            // If unplugged for > 2s after opening, keep polling.
                            if last_probe.elapsed() >= config.retry_interval {
                                last_probe = Instant::now();
                            }
                        }
                    }

                    // Fall back to mock frames only while no live Kinect v2 stream is active.
                    let frame = mock.next_frame();
                    let _ = frame_tx.try_send(frame);
                    thread::sleep(frame_interval);
                    continue;
                }

                // Non-Windows platforms: poll hardware every `retry_interval` and fall back to mock.
                #[cfg(not(target_os = "windows"))]
                {
                    if last_probe.elapsed() >= config.retry_interval {
                        last_probe = Instant::now();
                        match probe_hardware() {
                            Ok(Some(_device_name)) => {
                                if status != SensorStatus::Connected {
                                    status = SensorStatus::Connected;
                                    let _ = status_tx.try_send(status.clone());
                                }
                            }
                            Ok(None) => {
                                let next = SensorStatus::Disconnected(
                                    "No Kinect SDK/device found (using mock feed)".to_string(),
                                );
                                if status != next {
                                    status = next;
                                    let _ = status_tx.try_send(status.clone());
                                }
                            }
                            Err(err) => {
                                let next = SensorStatus::Disconnected(err);
                                if status != next {
                                    status = next;
                                    let _ = status_tx.try_send(status.clone());
                                }
                            }
                        }
                    }

                    let frame = mock.next_frame();
                    let _ = frame_tx.try_send(frame);
                    thread::sleep(frame_interval);
                }
            }
        })
        .expect("failed to spawn kinect-capture thread")
}
