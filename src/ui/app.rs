use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use crossbeam_channel::Receiver;
use eframe::egui::{
    self, Align2, Color32, ColorImage, FontId, Pos2, Rect, RichText, Rounding, Stroke,
    TextureHandle, TextureOptions, Vec2,
};

use crate::sensor::{BodySkeleton, SensorStatus, TrackingState, BONE_CONNECTIONS};
use crate::storage::db::{Database, EventRecord, FaceRecord};
use crate::vision::{DetectionBox, DetectionKind, ModelStatus, ProcessedFrame};

/// Real-time `eframe` / `egui` dashboard for `kinect-vision`.
pub struct KinectVisionApp {
    processed_rx: Receiver<ProcessedFrame>,
    status_rx: Receiver<SensorStatus>,
    enrolled_faces: Arc<RwLock<Vec<FaceRecord>>>,
    db: Arc<Mutex<Database>>,
    match_threshold: Arc<RwLock<f32>>,
    stop_flag: Arc<AtomicBool>,

    sensor_status: SensorStatus,
    latest_frame: Option<ProcessedFrame>,
    rgb_texture: Option<TextureHandle>,
    depth_texture: Option<TextureHandle>,
    show_depth_preview: bool,
    show_skeletons: bool,

    // UI form state
    enroll_name: String,
    feedback_msg: Option<(String, bool)>,
    cached_events: Vec<EventRecord>,
    last_event_refresh: Instant,

    // FPS tracking
    frame_counter: u64,
    fps_window_start: Instant,
    fps: f32,
}

impl KinectVisionApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        processed_rx: Receiver<ProcessedFrame>,
        status_rx: Receiver<SensorStatus>,
        enrolled_faces: Arc<RwLock<Vec<FaceRecord>>>,
        db: Arc<Mutex<Database>>,
        match_threshold: Arc<RwLock<f32>>,
        stop_flag: Arc<AtomicBool>,
    ) -> Self {
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = Color32::from_rgb(16, 19, 27);
        visuals.window_fill = Color32::from_rgb(20, 24, 34);
        visuals.extreme_bg_color = Color32::from_rgb(11, 13, 19);
        cc.egui_ctx.set_visuals(visuals);

        let cached_events = db
            .lock()
            .ok()
            .and_then(|g| g.recent_events(40).ok())
            .unwrap_or_default();

        Self {
            processed_rx,
            status_rx,
            enrolled_faces,
            db,
            match_threshold,
            stop_flag,
            sensor_status: SensorStatus::Searching,
            latest_frame: None,
            rgb_texture: None,
            depth_texture: None,
            show_depth_preview: true,
            show_skeletons: true,
            enroll_name: String::new(),
            feedback_msg: None,
            cached_events,
            last_event_refresh: Instant::now(),
            frame_counter: 0,
            fps_window_start: Instant::now(),
            fps: 0.0,
        }
    }

    fn poll_channels(&mut self, ctx: &egui::Context) {
        while let Ok(status) = self.status_rx.try_recv() {
            self.sensor_status = status;
        }

        let mut newest: Option<ProcessedFrame> = None;
        while let Ok(pf) = self.processed_rx.try_recv() {
            newest = Some(pf);
        }

        if let Some(pf) = newest {
            let size = [pf.frame.width as usize, pf.frame.height as usize];
            let rgb_img = ColorImage::from_rgb(size, &pf.frame.rgb);
            match &mut self.rgb_texture {
                Some(tex) => tex.set(rgb_img, TextureOptions::LINEAR),
                None => {
                    self.rgb_texture = Some(ctx.load_texture(
                        "kinect_rgb",
                        rgb_img,
                        TextureOptions::LINEAR,
                    ));
                }
            }

            if self.show_depth_preview {
                let depth_rgb = pf.frame.depth_to_rgb();
                let depth_img = ColorImage::from_rgb(size, &depth_rgb);
                match &mut self.depth_texture {
                    Some(tex) => tex.set(depth_img, TextureOptions::LINEAR),
                    None => {
                        self.depth_texture = Some(ctx.load_texture(
                            "kinect_depth",
                            depth_img,
                            TextureOptions::LINEAR,
                        ));
                    }
                }
            }

            self.frame_counter += 1;
            let elapsed = self.fps_window_start.elapsed().as_secs_f32();
            if elapsed >= 0.5 {
                self.fps = self.frame_counter as f32 / elapsed;
                self.frame_counter = 0;
                self.fps_window_start = Instant::now();
            }

            self.latest_frame = Some(pf);
        }

        if self.last_event_refresh.elapsed().as_secs_f32() >= 0.8 {
            self.refresh_events();
        }
    }

    fn refresh_events(&mut self) {
        if let Ok(guard) = self.db.lock() {
            if let Ok(events) = guard.recent_events(40) {
                self.cached_events = events;
            }
        }
        self.last_event_refresh = Instant::now();
    }

    fn refresh_enrolled_cache(&self) {
        if let Ok(guard) = self.db.lock() {
            if let Ok(list) = guard.list_faces() {
                if let Ok(mut cache) = self.enrolled_faces.write() {
                    *cache = list;
                }
            }
        }
    }

    fn current_face_embedding(&self) -> Option<(Vec<f32>, bool)> {
        let pf = self.latest_frame.as_ref()?;
        pf.detections.iter().find_map(|d| {
            if d.kind == DetectionKind::Face {
                let live = d.liveness.as_ref().map(|l| l.is_live).unwrap_or(false);
                d.embedding.clone().map(|emb| (emb, live))
            } else {
                None
            }
        })
    }

    fn render_top_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("top_bar")
            .exact_height(50.0)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new("kinect-vision")
                            .strong()
                            .size(18.0)
                            .color(Color32::from_rgb(232, 238, 250)),
                    );
                    ui.separator();

                    // SensorStatus badge
                    let (badge_color, badge_bg) = match &self.sensor_status {
                        SensorStatus::Connected => (
                            Color32::from_rgb(52, 211, 153),
                            Color32::from_rgba_unmultiplied(16, 185, 129, 38),
                        ),
                        SensorStatus::Searching => (
                            Color32::from_rgb(251, 191, 36),
                            Color32::from_rgba_unmultiplied(245, 158, 11, 38),
                        ),
                        SensorStatus::Disconnected(_) => (
                            Color32::from_rgb(248, 113, 113),
                            Color32::from_rgba_unmultiplied(239, 68, 68, 38),
                        ),
                    };

                    egui::Frame::none()
                        .fill(badge_bg)
                        .stroke(Stroke::new(1.0_f32, badge_color))
                        .rounding(Rounding::same(12.0))
                        .inner_margin(egui::Margin::symmetric(10.0, 3.0))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(format!("● {}", self.sensor_status.label()))
                                    .size(12.0)
                                    .strong()
                                    .color(badge_color),
                            );
                        });

                    if let Some(pf) = &self.latest_frame {
                        if pf.frame.is_mock {
                            ui.label(
                                RichText::new("MOCK FEED")
                                    .size(11.0)
                                    .color(Color32::from_rgb(147, 197, 253)),
                            );
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add_space(6.0);
                        ui.checkbox(&mut self.show_depth_preview, "Depth Map");
                        ui.checkbox(&mut self.show_skeletons, "Skeletons");
                        ui.separator();

                        let inf_ms = self
                            .latest_frame
                            .as_ref()
                            .map(|f| f.inference_ms)
                            .unwrap_or(0.0);
                        ui.label(
                            RichText::new(format!("{:.1} FPS  |  {:.1} ms", self.fps, inf_ms))
                                .monospace()
                                .size(12.0)
                                .color(Color32::from_rgb(180, 192, 214)),
                        );

                        ui.separator();
                        let models = self
                            .latest_frame
                            .as_ref()
                            .map(|f| f.models_loaded)
                            .unwrap_or(ModelStatus::default());
                        model_pill(ui, "ArcFace", models.arcface_loaded);
                        model_pill(ui, "SCRFD", models.scrfd_loaded);
                        model_pill(ui, "YOLOv8n", models.yolo_loaded);
                    });
                });
            });
    }

    fn render_side_panel(&mut self, ctx: &egui::Context) {
        egui::SidePanel::right("control_panel")
            .default_width(340.0)
            .min_width(300.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add_space(8.0);
                    // --- Face Enrollment Card ---
                    ui.heading(RichText::new("Face Enrollment").size(15.0));
                    ui.add_space(4.0);

                    let live_face_state = self.current_face_embedding();
                    let status_text = match &live_face_state {
                        Some((_, true)) => ("Live 3D face ready to enroll", Color32::from_rgb(52, 211, 153)),
                        Some((_, false)) => ("Face detected, but liveness FAILED", Color32::from_rgb(248, 113, 113)),
                        None => ("No face currently in frame", Color32::from_rgb(148, 163, 184)),
                    };
                    ui.label(RichText::new(status_text.0).size(12.0).color(status_text.1));

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.enroll_name)
                                .hint_text("Person name...")
                                .desired_width(185.0),
                        );
                        let can_enroll = !self.enroll_name.trim().is_empty()
                            && matches!(live_face_state, Some((_, true)));
                        if ui
                            .add_enabled(can_enroll, egui::Button::new("Enroll"))
                            .clicked()
                        {
                            if let Some((emb, _)) = live_face_state {
                                let name = self.enroll_name.trim().to_string();
                                let res = self
                                    .db
                                    .lock()
                                    .ok()
                                    .map(|g| g.enroll_face(&name, &emb));
                                match res {
                                    Some(Ok(_)) => {
                                        self.refresh_enrolled_cache();
                                        let _ = self.db.lock().ok().map(|g| {
                                            let _ = g.log_event(
                                                "ENROLL",
                                                &name,
                                                1.0,
                                                None,
                                                Some(true),
                                                "Enrolled via dashboard",
                                            );
                                        });
                                        self.refresh_events();
                                        self.feedback_msg =
                                            Some((format!("Enrolled '{name}'"), true));
                                        self.enroll_name.clear();
                                    }
                                    Some(Err(e)) => {
                                        self.feedback_msg = Some((format!("Error: {e}"), false));
                                    }
                                    None => {}
                                }
                            }
                        }
                    });

                    if let Some((msg, ok)) = &self.feedback_msg {
                        let col = if *ok {
                            Color32::from_rgb(52, 211, 153)
                        } else {
                            Color32::from_rgb(248, 113, 113)
                        };
                        ui.label(RichText::new(msg).size(11.5).color(col));
                    }

                    ui.add_space(6.0);
                    let faces_snapshot = self.enrolled_faces.read().unwrap().clone();
                    if faces_snapshot.is_empty() {
                        ui.label(
                            RichText::new("No enrolled faces yet.")
                                .italics()
                                .size(12.0)
                                .color(Color32::from_rgb(130, 142, 164)),
                        );
                    } else {
                        let mut to_delete: Option<i64> = None;
                        for face in &faces_snapshot {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(&face.name).strong().size(12.5));
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui.small_button("Delete").clicked() {
                                            to_delete = Some(face.id);
                                        }
                                        ui.label(
                                            RichText::new(format!("{}D", face.embedding.len()))
                                                .size(11.0)
                                                .color(Color32::from_rgb(140, 152, 174)),
                                        );
                                    },
                                );
                            });
                        }
                        if let Some(id) = to_delete {
                            if let Ok(guard) = self.db.lock() {
                                let _ = guard.delete_face(id);
                            }
                            self.refresh_enrolled_cache();
                        }
                    }

                    ui.add_space(8.0);
                    ui.separator();

                    // --- Matching Threshold Slider ---
                    ui.collapsing("Matching & Liveness Settings", |ui| {
                        let mut thr = *self.match_threshold.read().unwrap();
                        ui.label(format!("Cosine Similarity Threshold: {:.2}", thr));
                        if ui.add(egui::Slider::new(&mut thr, 0.20..=0.95)).changed() {
                            *self.match_threshold.write().unwrap() = thr;
                        }
                        ui.label(
                            RichText::new(
                                "3D liveness requires nose/center relief ≥ 12 mm and depth σ ≥ 7 mm.",
                            )
                            .size(11.0)
                            .color(Color32::from_rgb(150, 162, 184)),
                        );
                    });

                    ui.add_space(8.0);
                    ui.separator();

                    // --- Event Log Card ---
                    ui.horizontal(|ui| {
                        ui.heading(RichText::new("Event Log").size(15.0));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Clear").clicked() {
                                if let Ok(g) = self.db.lock() {
                                    let _ = g.clear_events();
                                }
                                self.refresh_events();
                            }
                            if ui.small_button("Refresh").clicked() {
                                self.refresh_events();
                            }
                        });
                    });
                    ui.add_space(4.0);

                    if self.cached_events.is_empty() {
                        ui.label(
                            RichText::new("Waiting for events...")
                                .italics()
                                .size(12.0)
                                .color(Color32::from_rgb(130, 142, 164)),
                        );
                    } else {
                        for ev in &self.cached_events {
                            let badge_col = match ev.event_type.as_str() {
                                "FACE_MATCH" => Color32::from_rgb(52, 211, 153),
                                "SPOOF_ALERT" => Color32::from_rgb(248, 113, 113),
                                "FACE_UNKNOWN" => Color32::from_rgb(251, 191, 36),
                                "ENROLL" => Color32::from_rgb(167, 139, 250),
                                _ => Color32::from_rgb(96, 165, 250),
                            };
                            let time_short = ev
                                .created_at
                                .split('T')
                                .nth(1)
                                .and_then(|s| s.split('.').next())
                                .unwrap_or(&ev.created_at);

                            egui::Frame::none()
                                .fill(Color32::from_rgb(24, 29, 41))
                                .rounding(Rounding::same(6.0))
                                .inner_margin(egui::Margin::symmetric(8.0, 5.0))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(&ev.event_type)
                                                .strong()
                                                .size(10.5)
                                                .color(badge_col),
                                        );
                                        ui.label(
                                            RichText::new(&ev.subject).strong().size(11.5),
                                        );
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.label(
                                                    RichText::new(time_short)
                                                        .monospace()
                                                        .size(10.5)
                                                        .color(Color32::from_rgb(135, 148, 170)),
                                                );
                                            },
                                        );
                                    });
                                    let depth_txt = ev
                                        .depth_mm
                                        .map(|d| format!("{:.2} m", d / 1000.0))
                                        .unwrap_or_else(|| "-".to_string());
                                    ui.label(
                                        RichText::new(format!(
                                            "conf {:.2} · depth {} · {}",
                                            ev.confidence, depth_txt, ev.details
                                        ))
                                        .size(10.5)
                                        .color(Color32::from_rgb(165, 176, 198)),
                                    );
                                });
                            ui.add_space(4.0);
                        }
                    }
                });
            });
    }

    fn render_center_panel(&self, ctx: &egui::Context) {
        egui::CentralPanel::default().show(ctx, |ui| {
            let avail = ui.available_size();
            let Some(tex) = &self.rgb_texture else {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        RichText::new("Waiting for Kinect video stream...")
                            .size(16.0)
                            .color(Color32::from_rgb(148, 163, 184)),
                    );
                });
                return;
            };

            let pf = self.latest_frame.as_ref().unwrap();
            let frame_w = pf.frame.width as f32;
            let frame_h = pf.frame.height as f32;
            let aspect = frame_w / frame_h.max(1.0);

            // Reserve a little space below for the live detection summary bar.
            let feed_h = (avail.y - 42.0).max(160.0);
            let mut draw_w = avail.x;
            let mut draw_h = draw_w / aspect;
            if draw_h > feed_h {
                draw_h = feed_h;
                draw_w = draw_h * aspect;
            }

            let (rect, _) = ui.allocate_exact_size(Vec2::new(draw_w, draw_h), egui::Sense::hover());
            let painter = ui.painter_at(rect);

            // Draw live RGB video feed.
            painter.image(
                tex.id(),
                rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );

            // Draw multi-person 25-joint body skeletons underneath bounding box labels.
            let sx = rect.width() / frame_w;
            let sy = rect.height() / frame_h;
            if self.show_skeletons {
                for body in &pf.frame.bodies {
                    paint_skeleton(&painter, rect.min, sx, sy, body);
                }
            }

            // Draw bounding boxes & labels.
            for det in &pf.detections {
                paint_detection(&painter, rect.min, sx, sy, det);
            }

            // Optional depth-map picture-in-picture inset.
            if self.show_depth_preview {
                if let Some(dtex) = &self.depth_texture {
                    let pip_w = (rect.width() * 0.25).clamp(110.0, 210.0);
                    let pip_h = pip_w / aspect;
                    let pip_min = Pos2::new(rect.right() - pip_w - 10.0, rect.bottom() - pip_h - 10.0);
                    let pip_rect = Rect::from_min_size(pip_min, Vec2::new(pip_w, pip_h));
                    painter.rect_stroke(
                        pip_rect.expand(1.5),
                        Rounding::same(4.0),
                        Stroke::new(1.5_f32, Color32::from_rgba_unmultiplied(148, 163, 184, 180)),
                    );
                    painter.image(
                        dtex.id(),
                        pip_rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                    painter.text(
                        pip_rect.left_top() + Vec2::new(6.0, 4.0),
                        Align2::LEFT_TOP,
                        "DEPTH (mm)",
                        FontId::proportional(10.5),
                        Color32::WHITE,
                    );
                }
            }

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let face_count = pf
                    .detections
                    .iter()
                    .filter(|d| d.kind == DetectionKind::Face)
                    .count();
                let obj_count = pf.detections.len().saturating_sub(face_count);
                let body_count = pf.frame.bodies.len();
                ui.label(
                    RichText::new(format!(
                        "Frame #{}  ·  {}×{}  ·  Bodies: {}  ·  Faces: {}  ·  Objects: {}",
                        pf.frame.frame_id,
                        pf.frame.width,
                        pf.frame.height,
                        body_count,
                        face_count,
                        obj_count
                    ))
                    .monospace()
                    .size(12.0)
                    .color(Color32::from_rgb(172, 184, 206)),
                );
            });
        });
    }
}

impl eframe::App for KinectVisionApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_channels(ctx);
        self.render_top_bar(ctx);
        self.render_side_panel(ctx);
        self.render_center_panel(ctx);

        // Request smooth periodic repaints (~30 Hz) without pegging CPU.
        ctx.request_repaint_after(std::time::Duration::from_millis(33));
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.stop_flag.store(true, Ordering::Relaxed);
    }
}

fn model_pill(ui: &mut egui::Ui, name: &str, loaded: bool) {
    let (color, label) = if loaded {
        (Color32::from_rgb(52, 211, 153), format!("{name} ●"))
    } else {
        (Color32::from_rgb(148, 163, 184), format!("{name} ○"))
    };
    ui.label(RichText::new(label).size(11.0).color(color));
}

fn paint_detection(
    painter: &egui::Painter,
    origin: Pos2,
    sx: f32,
    sy: f32,
    det: &DetectionBox,
) {
    let min = Pos2::new(origin.x + det.x * sx, origin.y + det.y * sy);
    let max = Pos2::new(origin.x + (det.x + det.w) * sx, origin.y + (det.y + det.h) * sy);
    let box_rect = Rect::from_min_max(min, max);

    let color = match det.kind {
        DetectionKind::Object => Color32::from_rgb(56, 189, 248),
        DetectionKind::Face => match (&det.liveness, &det.matched_name) {
            (Some(l), _) if !l.is_live => Color32::from_rgb(248, 113, 113),
            (_, Some(_)) => Color32::from_rgb(52, 211, 153),
            _ => Color32::from_rgb(251, 191, 36),
        },
    };

    painter.rect_stroke(box_rect, Rounding::same(4.0), Stroke::new(2.2_f32, color));

    let depth_str = det
        .depth_mm
        .map(|d| format!("{:.2}m", d / 1000.0))
        .unwrap_or_default();

    let header = match det.kind {
        DetectionKind::Face => {
            let live_tag = det
                .liveness
                .as_ref()
                .map(|l| {
                    if l.is_live {
                        format!("LIVE {:.0}%", l.score * 100.0)
                    } else {
                        "SPOOF!".to_string()
                    }
                })
                .unwrap_or_default();
            let sim_tag = det
                .similarity
                .map(|s| format!(" ({:.2})", s))
                .unwrap_or_default();
            format!("{}{} · {} · {}", det.label, sim_tag, live_tag, depth_str)
        }
        DetectionKind::Object => format!("{} {:.0}% · {}", det.label, det.confidence * 100.0, depth_str),
    };

    let text_pos = Pos2::new(box_rect.left() + 2.0, (box_rect.top() - 18.0).max(origin.y + 2.0));
    let galley = painter.layout_no_wrap(header, FontId::proportional(11.5), Color32::from_rgb(12, 16, 24));
    let bg_rect = Rect::from_min_size(
        text_pos - Vec2::new(3.0, 1.5),
        galley.size() + Vec2::new(6.0, 3.0),
    );
    painter.rect_filled(bg_rect, Rounding::same(3.0), color);
    painter.galley(text_pos, galley, Color32::from_rgb(12, 16, 24));
}

fn paint_skeleton(
    painter: &egui::Painter,
    origin: Pos2,
    sx: f32,
    sy: f32,
    body: &BodySkeleton,
) {
    const PALETTE: [Color32; 6] = [
        Color32::from_rgb(52, 211, 153),  // emerald
        Color32::from_rgb(56, 189, 248),  // sky cyan
        Color32::from_rgb(251, 191, 36),  // amber
        Color32::from_rgb(192, 132, 252), // violet
        Color32::from_rgb(251, 113, 133), // coral
        Color32::from_rgb(163, 230, 53),  // lime
    ];
    let bone_color = PALETTE[body.color_index % PALETTE.len()];
    let inferred_color = Color32::from_rgba_unmultiplied(
        bone_color.r(),
        bone_color.g(),
        bone_color.b(),
        130,
    );

    // Draw anatomical bones.
    for &(a_id, b_id) in BONE_CONNECTIONS {
        if let (Some(a), Some(b)) = (body.joint(a_id), body.joint(b_id)) {
            let p1 = Pos2::new(origin.x + a.x * sx, origin.y + a.y * sy);
            let p2 = Pos2::new(origin.x + b.x * sx, origin.y + b.y * sy);
            let both_tracked = a.state == TrackingState::Tracked && b.state == TrackingState::Tracked;
            let stroke = if both_tracked {
                Stroke::new(2.4_f32, bone_color)
            } else {
                Stroke::new(1.6_f32, inferred_color)
            };
            painter.line_segment([p1, p2], stroke);
        }
    }

    // Draw tracked joints.
    for j in &body.joints {
        if j.state == TrackingState::NotTracked {
            continue;
        }
        let pos = Pos2::new(origin.x + j.x * sx, origin.y + j.y * sy);
        let radius = if j.joint_type == 3 { 4.5_f32 } else { 3.2_f32 };
        let fill = if j.state == TrackingState::Tracked {
            bone_color
        } else {
            inferred_color
        };
        painter.circle_filled(pos, radius, fill);
    }

    // Draw subtle person ID / distance tag near SpineShoulder (20) or SpineMid (1).
    if let Some(anchor) = body.joint(20).or_else(|| body.joint(1)).or_else(|| body.joint(0)) {
        let depth_txt = body
            .depth_m()
            .map(|d| format!("{:.2}m", d))
            .unwrap_or_default();
        let tag = format!("Body #{} · {}", body.color_index + 1, depth_txt);
        let tag_pos = Pos2::new(origin.x + anchor.x * sx + 10.0, origin.y + anchor.y * sy - 8.0);
        let galley = painter.layout_no_wrap(tag, FontId::proportional(10.5), bone_color);
        let bg = Rect::from_min_size(tag_pos - Vec2::new(3.0, 1.5), galley.size() + Vec2::new(6.0, 3.0));
        painter.rect_filled(bg, Rounding::same(3.0), Color32::from_rgba_unmultiplied(12, 16, 24, 195));
        painter.galley(tag_pos, galley, bone_color);
    }
}
