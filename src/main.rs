mod sensor;
mod storage;
mod ui;
mod vision;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use anyhow::Result;
use clap::Parser;
use crossbeam_channel::bounded;

use crate::sensor::kinect::{spawn_capture_thread, SensorConfig};
use crate::sensor::{KinectFrame, SensorStatus};
use crate::storage::db::Database;
use crate::ui::app::KinectVisionApp;
use crate::vision::{spawn_vision_worker, DetectionKind, ProcessedFrame};

/// Local real-time object recognition, facial recognition, and 3D depth-based
/// liveness detection for Microsoft Kinect.
#[derive(Debug, Parser)]
#[command(name = "kinect-vision", version, about)]
struct Cli {
    /// Force the built-in mock RGB + 3D depth frame generator.
    #[arg(long)]
    mock: bool,

    /// Run silently without a GUI (logger/security daemon mode for OS plug-in rules).
    #[arg(long)]
    headless: bool,

    /// Path to the local SQLite database file.
    #[arg(long, default_value = "kinect_vision.db")]
    db: PathBuf,

    /// Directory containing local ONNX models (yolov8n.onnx, scrfd.onnx, arcface.onnx).
    #[arg(long, default_value = "models")]
    models: PathBuf,

    /// Cosine similarity threshold for face recognition matches.
    #[arg(long, default_value_t = 0.55)]
    threshold: f32,

    /// Optional frame limit for headless runs (0 = run until terminated).
    #[arg(long, default_value_t = 0)]
    max_frames: u64,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    // Initialize SQLite database and load enrolled faces into shared memory cache.
    let db = Database::open(&cli.db)?;
    let initial_faces = db.list_faces()?;
    println!(
        "[kinect-vision] DB ready at {:?} ({} enrolled face(s))",
        cli.db,
        initial_faces.len()
    );

    let db = Arc::new(Mutex::new(db));
    let enrolled_faces = Arc::new(RwLock::new(initial_faces));
    let match_threshold = Arc::new(RwLock::new(cli.threshold.clamp(0.1, 0.99)));
    let stop_flag = Arc::new(AtomicBool::new(false));

    // Bounded(1) channels ensure stale frames are dropped instead of lagging the pipeline.
    let (raw_tx, raw_rx) = bounded::<KinectFrame>(1);
    let (processed_tx, processed_rx) = bounded::<ProcessedFrame>(1);
    let (status_tx, status_rx) = bounded::<SensorStatus>(4);

    let sensor_config = SensorConfig {
        force_mock: cli.mock,
        ..SensorConfig::default()
    };

    let capture_handle = spawn_capture_thread(
        sensor_config,
        raw_tx,
        status_tx,
        Arc::clone(&stop_flag),
    );

    let vision_handle = spawn_vision_worker(
        cli.models.clone(),
        raw_rx,
        processed_tx,
        Arc::clone(&enrolled_faces),
        Arc::clone(&db),
        Arc::clone(&match_threshold),
        Arc::clone(&stop_flag),
    );

    if cli.headless {
        println!(
            "[kinect-vision] Running in headless daemon mode (mock={})...",
            cli.mock
        );
        let mut seen_frames = 0u64;
        while !stop_flag.load(Ordering::Relaxed) {
            while let Ok(status) = status_rx.try_recv() {
                println!("[sensor] {}", status.label());
            }

            if let Ok(pf) = processed_rx.recv_timeout(Duration::from_millis(250)) {
                seen_frames += 1;
                if seen_frames == 1 || seen_frames % 10 == 0 || cli.max_frames > 0 && seen_frames == cli.max_frames {
                    let faces: Vec<String> = pf
                        .detections
                        .iter()
                        .filter(|d| d.kind == DetectionKind::Face)
                        .map(|d| {
                            let live = d
                                .liveness
                                .as_ref()
                                .map(|l| if l.is_live { "LIVE" } else { "SPOOF" })
                                .unwrap_or("N/A");
                            format!("{}[{}]", d.label, live)
                        })
                        .collect();
                    let objs = pf
                        .detections
                        .iter()
                        .filter(|d| d.kind == DetectionKind::Object)
                        .count();
                    let bodies = pf.frame.bodies.len();
                    println!(
                        "[frame #{:05}] {:.1} ms | bodies={} | objects={} | faces=[{}]",
                        pf.frame.frame_id,
                        pf.inference_ms,
                        bodies,
                        objs,
                        faces.join(", ")
                    );
                }

                if cli.max_frames > 0 && seen_frames >= cli.max_frames {
                    println!("[kinect-vision] Reached --max-frames={}, shutting down.", cli.max_frames);
                    stop_flag.store(true, Ordering::Relaxed);
                    break;
                }
            }
        }
    } else {
        let native_options = eframe::NativeOptions {
            viewport: eframe::egui::ViewportBuilder::default()
                .with_inner_size([1180.0, 720.0])
                .with_min_inner_size([860.0, 540.0])
                .with_title("kinect-vision"),
            ..Default::default()
        };

        let stop_flag_for_app = Arc::clone(&stop_flag);
        let run_result = eframe::run_native(
            "kinect-vision",
            native_options,
            Box::new(move |cc| {
                Ok(Box::new(KinectVisionApp::new(
                    cc,
                    processed_rx,
                    status_rx,
                    enrolled_faces,
                    db,
                    match_threshold,
                    stop_flag_for_app,
                )))
            }),
        );

        stop_flag.store(true, Ordering::Relaxed);
        if let Err(err) = run_result {
            eprintln!("[kinect-vision] UI error: {err}");
        }
    }

    let _ = capture_handle.join();
    let _ = vision_handle.join();
    Ok(())
}
