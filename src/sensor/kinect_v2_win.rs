//! Zero-dependency dynamic Windows backend for Microsoft Kinect v2 (Xbox One / Windows v2).
//!
//! Loads `Kinect20.dll` (installed by Kinect for Windows SDK / Runtime 2.0) at runtime
//! via `LoadLibraryW` + `GetProcAddress` so the binary compiles cleanly on Windows even
//! without the SDK headers present at build time.

use std::ffi::c_void;
use std::ptr;

use chrono::Utc;

use super::{BodySkeleton, Joint2D, KinectFrame, TrackingState, BODY_JOINT_COUNT};

const MAX_BODIES: usize = 6;
// Kinect v2 color camera pinhole intrinsics (1920x1080) scaled to OUT_WIDTH x OUT_HEIGHT.
const COLOR_FX: f32 = 1081.37;
const COLOR_FY: f32 = 1081.37;
const COLOR_CX: f32 = 959.5;
const COLOR_CY: f32 = 539.5;

type HModule = *mut c_void;
type FarProc = *const c_void;
type HResult = i32;
type Boolean = u8;

const COLOR_WIDTH: usize = 1920;
const COLOR_HEIGHT: usize = 1080;
const DEPTH_WIDTH: usize = 512;
const DEPTH_HEIGHT: usize = 424;

// Output resolution for low-latency vision inference and UI display.
const OUT_WIDTH: u32 = 640;
const OUT_HEIGHT: u32 = 360;

// Kinect v2 ColorImageFormat_Rgba (4 bytes/pixel: R, G, B, A).
const COLOR_IMAGE_FORMAT_RGBA: i32 = 1;

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryW(lp_lib_file_name: *const u16) -> HModule;
    fn GetProcAddress(h_module: HModule, lp_proc_name: *const u8) -> FarProc;
    fn FreeLibrary(h_lib_module: HModule) -> i32;
}

#[inline]
fn succeeded(hr: HResult) -> bool {
    hr >= 0
}

// ---------------------------------------------------------------------------
// Minimal Kinect.h COM vtable definitions (exact SDK 2.0 slot order)
// ---------------------------------------------------------------------------

#[repr(C)]
struct ComObject<V> {
    vtbl: *const V,
}

#[repr(C)]
struct IKinectSensorVtbl {
    // IUnknown
    query_interface: extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> HResult,
    add_ref: extern "system" fn(*mut c_void) -> u32,
    release: extern "system" fn(*mut c_void) -> u32,
    // IKinectSensor
    subscribe_is_available_changed: extern "system" fn(*mut c_void, *mut usize) -> HResult,
    unsubscribe_is_available_changed: extern "system" fn(*mut c_void, usize) -> HResult,
    get_is_available_changed_event_data:
        extern "system" fn(*mut c_void, usize, *mut *mut c_void) -> HResult,
    open: extern "system" fn(*mut c_void) -> HResult,
    close: extern "system" fn(*mut c_void) -> HResult,
    get_is_open: extern "system" fn(*mut c_void, *mut Boolean) -> HResult,
    get_is_available: extern "system" fn(*mut c_void, *mut Boolean) -> HResult,
    get_color_frame_source:
        extern "system" fn(*mut c_void, *mut *mut ComObject<IColorFrameSourceVtbl>) -> HResult,
    get_depth_frame_source:
        extern "system" fn(*mut c_void, *mut *mut ComObject<IDepthFrameSourceVtbl>) -> HResult,
    get_body_frame_source:
        extern "system" fn(*mut c_void, *mut *mut ComObject<IBodyFrameSourceVtbl>) -> HResult,
    // Remaining slots omitted (never called).
}

#[repr(C)]
struct IColorFrameSourceVtbl {
    // IUnknown
    query_interface: extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> HResult,
    add_ref: extern "system" fn(*mut c_void) -> u32,
    release: extern "system" fn(*mut c_void) -> u32,
    // IColorFrameSource
    subscribe_frame_captured: extern "system" fn(*mut c_void, *mut usize) -> HResult,
    unsubscribe_frame_captured: extern "system" fn(*mut c_void, usize) -> HResult,
    get_frame_captured_event_data:
        extern "system" fn(*mut c_void, usize, *mut *mut c_void) -> HResult,
    get_is_active: extern "system" fn(*mut c_void, *mut Boolean) -> HResult,
    open_reader:
        extern "system" fn(*mut c_void, *mut *mut ComObject<IColorFrameReaderVtbl>) -> HResult,
}

#[repr(C)]
struct IColorFrameReaderVtbl {
    // IUnknown
    query_interface: extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> HResult,
    add_ref: extern "system" fn(*mut c_void) -> u32,
    release: extern "system" fn(*mut c_void) -> u32,
    // IColorFrameReader
    subscribe_frame_arrived: extern "system" fn(*mut c_void, *mut usize) -> HResult,
    unsubscribe_frame_arrived: extern "system" fn(*mut c_void, usize) -> HResult,
    get_frame_arrived_event_data:
        extern "system" fn(*mut c_void, usize, *mut *mut c_void) -> HResult,
    acquire_latest_frame:
        extern "system" fn(*mut c_void, *mut *mut ComObject<IColorFrameVtbl>) -> HResult,
}

#[repr(C)]
struct IColorFrameVtbl {
    // IUnknown
    query_interface: extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> HResult,
    add_ref: extern "system" fn(*mut c_void) -> u32,
    release: extern "system" fn(*mut c_void) -> u32,
    // IColorFrame
    get_raw_color_image_format: extern "system" fn(*mut c_void, *mut i32) -> HResult,
    get_frame_description: extern "system" fn(*mut c_void, *mut *mut c_void) -> HResult,
    copy_raw_frame_data_to_array: extern "system" fn(*mut c_void, u32, *mut u8) -> HResult,
    access_raw_underlying_buffer:
        extern "system" fn(*mut c_void, *mut u32, *mut *mut u8) -> HResult,
    copy_converted_frame_data_to_array:
        extern "system" fn(*mut c_void, u32, *mut u8, i32) -> HResult,
}

#[repr(C)]
struct IDepthFrameSourceVtbl {
    // IUnknown
    query_interface: extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> HResult,
    add_ref: extern "system" fn(*mut c_void) -> u32,
    release: extern "system" fn(*mut c_void) -> u32,
    // IDepthFrameSource
    subscribe_frame_captured: extern "system" fn(*mut c_void, *mut usize) -> HResult,
    unsubscribe_frame_captured: extern "system" fn(*mut c_void, usize) -> HResult,
    get_frame_captured_event_data:
        extern "system" fn(*mut c_void, usize, *mut *mut c_void) -> HResult,
    get_is_active: extern "system" fn(*mut c_void, *mut Boolean) -> HResult,
    open_reader:
        extern "system" fn(*mut c_void, *mut *mut ComObject<IDepthFrameReaderVtbl>) -> HResult,
}

#[repr(C)]
struct IDepthFrameReaderVtbl {
    // IUnknown
    query_interface: extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> HResult,
    add_ref: extern "system" fn(*mut c_void) -> u32,
    release: extern "system" fn(*mut c_void) -> u32,
    // IDepthFrameReader
    subscribe_frame_arrived: extern "system" fn(*mut c_void, *mut usize) -> HResult,
    unsubscribe_frame_arrived: extern "system" fn(*mut c_void, usize) -> HResult,
    get_frame_arrived_event_data:
        extern "system" fn(*mut c_void, usize, *mut *mut c_void) -> HResult,
    acquire_latest_frame:
        extern "system" fn(*mut c_void, *mut *mut ComObject<IDepthFrameVtbl>) -> HResult,
}

#[repr(C)]
struct IDepthFrameVtbl {
    // IUnknown
    query_interface: extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> HResult,
    add_ref: extern "system" fn(*mut c_void) -> u32,
    release: extern "system" fn(*mut c_void) -> u32,
    // IDepthFrame
    copy_frame_data_to_array: extern "system" fn(*mut c_void, u32, *mut u16) -> HResult,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CameraSpacePoint {
    x: f32,
    y: f32,
    z: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NativeJoint {
    joint_type: i32,
    position: CameraSpacePoint,
    tracking_state: i32,
}

#[repr(C)]
struct IBodyFrameSourceVtbl {
    // IUnknown (0..2)
    query_interface: extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> HResult,
    add_ref: extern "system" fn(*mut c_void) -> u32,
    release: extern "system" fn(*mut c_void) -> u32,
    // IBodyFrameSource (3..8)
    subscribe_frame_captured: extern "system" fn(*mut c_void, *mut usize) -> HResult,
    unsubscribe_frame_captured: extern "system" fn(*mut c_void, usize) -> HResult,
    get_frame_captured_event_data:
        extern "system" fn(*mut c_void, usize, *mut *mut c_void) -> HResult,
    get_is_active: extern "system" fn(*mut c_void, *mut Boolean) -> HResult,
    get_body_count: extern "system" fn(*mut c_void, *mut i32) -> HResult,
    open_reader:
        extern "system" fn(*mut c_void, *mut *mut ComObject<IBodyFrameReaderVtbl>) -> HResult,
}

#[repr(C)]
struct IBodyFrameReaderVtbl {
    // IUnknown (0..2)
    query_interface: extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> HResult,
    add_ref: extern "system" fn(*mut c_void) -> u32,
    release: extern "system" fn(*mut c_void) -> u32,
    // IBodyFrameReader (3..6)
    subscribe_frame_arrived: extern "system" fn(*mut c_void, *mut usize) -> HResult,
    unsubscribe_frame_arrived: extern "system" fn(*mut c_void, usize) -> HResult,
    get_frame_arrived_event_data:
        extern "system" fn(*mut c_void, usize, *mut *mut c_void) -> HResult,
    acquire_latest_frame:
        extern "system" fn(*mut c_void, *mut *mut ComObject<IBodyFrameVtbl>) -> HResult,
}

#[repr(C)]
struct IBodyFrameVtbl {
    // IUnknown (0..2)
    query_interface: extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> HResult,
    add_ref: extern "system" fn(*mut c_void) -> u32,
    release: extern "system" fn(*mut c_void) -> u32,
    // IBodyFrame (3)
    get_and_refresh_body_data:
        extern "system" fn(*mut c_void, u32, *mut *mut ComObject<IBodyVtbl>) -> HResult,
}

#[repr(C)]
struct IBodyVtbl {
    // IUnknown (0..2)
    query_interface: extern "system" fn(*mut c_void, *const c_void, *mut *mut c_void) -> HResult,
    add_ref: extern "system" fn(*mut c_void) -> u32,
    release: extern "system" fn(*mut c_void) -> u32,
    // IBody (3..15)
    get_joints: extern "system" fn(*mut c_void, u32, *mut NativeJoint) -> HResult,
    _get_joint_orientations: extern "system" fn(),
    _get_engaged: extern "system" fn(),
    _get_expression_detection_results: extern "system" fn(),
    _get_activity_detection_results: extern "system" fn(),
    _get_appearance_detection_results: extern "system" fn(),
    _get_hand_left_state: extern "system" fn(),
    _get_hand_left_confidence: extern "system" fn(),
    _get_hand_right_state: extern "system" fn(),
    _get_hand_right_confidence: extern "system" fn(),
    _get_clipped_edges: extern "system" fn(),
    get_tracking_id: extern "system" fn(*mut c_void, *mut u64) -> HResult,
    get_is_tracked: extern "system" fn(*mut c_void, *mut Boolean) -> HResult,
}

type GetDefaultKinectSensorFn =
    extern "system" fn(*mut *mut ComObject<IKinectSensorVtbl>) -> HResult;

unsafe fn release_com<V>(obj: *mut ComObject<V>) {
    if !obj.is_null() {
        let vtbl = (*obj).vtbl;
        let release_fn: extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(*((vtbl as *const usize).add(2)));
        release_fn(obj as *mut c_void);
    }
}

/// Active Kinect v2 live capture session backed by `Kinect20.dll`.
pub struct KinectV2Session {
    module: HModule,
    sensor: *mut ComObject<IKinectSensorVtbl>,
    color_reader: *mut ComObject<IColorFrameReaderVtbl>,
    depth_reader: *mut ComObject<IDepthFrameReaderVtbl>,
    body_reader: *mut ComObject<IBodyFrameReaderVtbl>,
    color_rgba_buf: Vec<u8>,
    depth_raw_buf: Vec<u16>,
    last_rgb: Vec<u8>,
    last_depth: Vec<u16>,
    last_bodies: Vec<BodySkeleton>,
    has_color: bool,
    frame_id: u64,
}

impl KinectV2Session {
    /// Attempts to load `Kinect20.dll`, open the default Kinect v2 sensor, and
    /// open its color and depth frame readers.
    pub fn open() -> Result<Self, String> {
        let dll_name: Vec<u16> = "Kinect20.dll\0".encode_utf16().collect();
        let module = unsafe { LoadLibraryW(dll_name.as_ptr()) };
        if module.is_null() {
            return Err(
                "Kinect for Windows SDK/Runtime 2.0 (Kinect20.dll) not found".to_string(),
            );
        }

        let proc = unsafe { GetProcAddress(module, b"GetDefaultKinectSensor\0".as_ptr()) };
        if proc.is_null() {
            unsafe { FreeLibrary(module) };
            return Err("GetDefaultKinectSensor export missing in Kinect20.dll".to_string());
        }

        let get_default: GetDefaultKinectSensorFn = unsafe { std::mem::transmute(proc) };
        let mut sensor: *mut ComObject<IKinectSensorVtbl> = ptr::null_mut();
        let hr = get_default(&mut sensor);
        if !succeeded(hr) || sensor.is_null() {
            unsafe { FreeLibrary(module) };
            return Err(format!("GetDefaultKinectSensor failed (HRESULT 0x{hr:08x})"));
        }

        // Open sensor streaming.
        let open_hr = unsafe { ((*(*sensor).vtbl).open)(sensor as *mut c_void) };
        if !succeeded(open_hr) {
            unsafe {
                release_com(sensor);
                FreeLibrary(module);
            }
            return Err(format!("IKinectSensor::Open failed (HRESULT 0x{open_hr:08x})"));
        }

        // Open ColorFrameReader.
        let mut color_source: *mut ComObject<IColorFrameSourceVtbl> = ptr::null_mut();
        let hr = unsafe {
            ((*(*sensor).vtbl).get_color_frame_source)(sensor as *mut c_void, &mut color_source)
        };
        if !succeeded(hr) || color_source.is_null() {
            unsafe {
                ((*(*sensor).vtbl).close)(sensor as *mut c_void);
                release_com(sensor);
                FreeLibrary(module);
            }
            return Err(format!("get_ColorFrameSource failed (HRESULT 0x{hr:08x})"));
        }

        let mut color_reader: *mut ComObject<IColorFrameReaderVtbl> = ptr::null_mut();
        let hr = unsafe {
            ((*(*color_source).vtbl).open_reader)(color_source as *mut c_void, &mut color_reader)
        };
        unsafe { release_com(color_source) };
        if !succeeded(hr) || color_reader.is_null() {
            unsafe {
                ((*(*sensor).vtbl).close)(sensor as *mut c_void);
                release_com(sensor);
                FreeLibrary(module);
            }
            return Err(format!("IColorFrameSource::OpenReader failed (HRESULT 0x{hr:08x})"));
        }

        // Open DepthFrameReader.
        let mut depth_source: *mut ComObject<IDepthFrameSourceVtbl> = ptr::null_mut();
        let hr = unsafe {
            ((*(*sensor).vtbl).get_depth_frame_source)(sensor as *mut c_void, &mut depth_source)
        };
        if !succeeded(hr) || depth_source.is_null() {
            unsafe {
                release_com(color_reader);
                ((*(*sensor).vtbl).close)(sensor as *mut c_void);
                release_com(sensor);
                FreeLibrary(module);
            }
            return Err(format!("get_DepthFrameSource failed (HRESULT 0x{hr:08x})"));
        }

        let mut depth_reader: *mut ComObject<IDepthFrameReaderVtbl> = ptr::null_mut();
        let hr = unsafe {
            ((*(*depth_source).vtbl).open_reader)(depth_source as *mut c_void, &mut depth_reader)
        };
        unsafe { release_com(depth_source) };
        if !succeeded(hr) || depth_reader.is_null() {
            unsafe {
                release_com(color_reader);
                ((*(*sensor).vtbl).close)(sensor as *mut c_void);
                release_com(sensor);
                FreeLibrary(module);
            }
            return Err(format!("IDepthFrameSource::OpenReader failed (HRESULT 0x{hr:08x})"));
        }

        // Open BodyFrameReader (gracefully optional: color + depth continue if unavailable).
        let mut body_reader: *mut ComObject<IBodyFrameReaderVtbl> = ptr::null_mut();
        let mut body_source: *mut ComObject<IBodyFrameSourceVtbl> = ptr::null_mut();
        let hr = unsafe {
            ((*(*sensor).vtbl).get_body_frame_source)(sensor as *mut c_void, &mut body_source)
        };
        if succeeded(hr) && !body_source.is_null() {
            let mut reader_ptr: *mut ComObject<IBodyFrameReaderVtbl> = ptr::null_mut();
            let ohr = unsafe {
                ((*(*body_source).vtbl).open_reader)(body_source as *mut c_void, &mut reader_ptr)
            };
            unsafe { release_com(body_source) };
            if succeeded(ohr) && !reader_ptr.is_null() {
                body_reader = reader_ptr;
            }
        }

        let out_pixels = (OUT_WIDTH * OUT_HEIGHT) as usize;
        Ok(Self {
            module,
            sensor,
            color_reader,
            depth_reader,
            body_reader,
            color_rgba_buf: vec![0u8; COLOR_WIDTH * COLOR_HEIGHT * 4],
            depth_raw_buf: vec![0u16; DEPTH_WIDTH * DEPTH_HEIGHT],
            last_rgb: vec![0u8; out_pixels * 3],
            last_depth: vec![0u16; out_pixels],
            last_bodies: Vec::new(),
            has_color: false,
            frame_id: 0,
        })
    }

    /// Returns true if the physical Kinect v2 sensor is currently connected and active.
    pub fn is_available(&self) -> bool {
        let mut available: Boolean = 0;
        let hr = unsafe {
            ((*(*self.sensor).vtbl).get_is_available)(self.sensor as *mut c_void, &mut available)
        };
        succeeded(hr) && available != 0
    }

    /// Polls for the latest color, depth, and multi-person body skeleton frames.
    /// Returns `Some(KinectFrame)` whenever fresh data arrives (`640×360` RGB24 + `u16` mm depth + up to 6 bodies).
    pub fn try_acquire_frame(&mut self) -> Option<KinectFrame> {
        let mut updated = false;

        // 1. Try acquiring the latest color frame.
        let mut color_frame: *mut ComObject<IColorFrameVtbl> = ptr::null_mut();
        let chr = unsafe {
            ((*(*self.color_reader).vtbl).acquire_latest_frame)(
                self.color_reader as *mut c_void,
                &mut color_frame,
            )
        };
        if succeeded(chr) && !color_frame.is_null() {
            let cap = self.color_rgba_buf.len() as u32;
            let copy_hr = unsafe {
                ((*(*color_frame).vtbl).copy_converted_frame_data_to_array)(
                    color_frame as *mut c_void,
                    cap,
                    self.color_rgba_buf.as_mut_ptr(),
                    COLOR_IMAGE_FORMAT_RGBA,
                )
            };
            unsafe { release_com(color_frame) };

            if succeeded(copy_hr) {
                downscale_rgba_to_rgb(
                    &self.color_rgba_buf,
                    COLOR_WIDTH,
                    COLOR_HEIGHT,
                    &mut self.last_rgb,
                    OUT_WIDTH as usize,
                    OUT_HEIGHT as usize,
                );
                self.has_color = true;
                updated = true;
            }
        }

        // 2. Try acquiring the latest depth frame.
        let mut depth_frame: *mut ComObject<IDepthFrameVtbl> = ptr::null_mut();
        let dhr = unsafe {
            ((*(*self.depth_reader).vtbl).acquire_latest_frame)(
                self.depth_reader as *mut c_void,
                &mut depth_frame,
            )
        };
        if succeeded(dhr) && !depth_frame.is_null() {
            let cap = self.depth_raw_buf.len() as u32;
            let copy_hr = unsafe {
                ((*(*depth_frame).vtbl).copy_frame_data_to_array)(
                    depth_frame as *mut c_void,
                    cap,
                    self.depth_raw_buf.as_mut_ptr(),
                )
            };
            unsafe { release_com(depth_frame) };

            if succeeded(copy_hr) {
                resize_depth(
                    &self.depth_raw_buf,
                    DEPTH_WIDTH,
                    DEPTH_HEIGHT,
                    &mut self.last_depth,
                    OUT_WIDTH as usize,
                    OUT_HEIGHT as usize,
                );
                updated = true;
            }
        }

        // 3. Try acquiring the latest multi-person body skeleton frame (up to 6 people).
        if !self.body_reader.is_null() {
            let mut body_frame: *mut ComObject<IBodyFrameVtbl> = ptr::null_mut();
            let bhr = unsafe {
                ((*(*self.body_reader).vtbl).acquire_latest_frame)(
                    self.body_reader as *mut c_void,
                    &mut body_frame,
                )
            };
            if succeeded(bhr) && !body_frame.is_null() {
                let mut body_ptrs: [*mut ComObject<IBodyVtbl>; MAX_BODIES] =
                    [ptr::null_mut(); MAX_BODIES];
                let ghr = unsafe {
                    ((*(*body_frame).vtbl).get_and_refresh_body_data)(
                        body_frame as *mut c_void,
                        MAX_BODIES as u32,
                        body_ptrs.as_mut_ptr(),
                    )
                };
                if succeeded(ghr) {
                    let mut skeletons = Vec::new();
                    let sx = OUT_WIDTH as f32 / COLOR_WIDTH as f32;
                    let sy = OUT_HEIGHT as f32 / COLOR_HEIGHT as f32;

                    for (idx, &body) in body_ptrs.iter().enumerate() {
                        if body.is_null() {
                            continue;
                        }
                        let mut is_tracked: Boolean = 0;
                        let thr = unsafe {
                            ((*(*body).vtbl).get_is_tracked)(body as *mut c_void, &mut is_tracked)
                        };
                        if succeeded(thr) && is_tracked != 0 {
                            let mut tracking_id: u64 = 0;
                            let _ = unsafe {
                                ((*(*body).vtbl).get_tracking_id)(
                                    body as *mut c_void,
                                    &mut tracking_id,
                                )
                            };
                            let mut native_joints = [NativeJoint::default(); BODY_JOINT_COUNT];
                            let jhr = unsafe {
                                ((*(*body).vtbl).get_joints)(
                                    body as *mut c_void,
                                    BODY_JOINT_COUNT as u32,
                                    native_joints.as_mut_ptr(),
                                )
                            };
                            if succeeded(jhr) {
                                let joints = native_joints
                                    .iter()
                                    .filter_map(|nj| {
                                        let state = match nj.tracking_state {
                                            2 => TrackingState::Tracked,
                                            1 => TrackingState::Inferred,
                                            _ => TrackingState::NotTracked,
                                        };
                                        if state == TrackingState::NotTracked
                                            || nj.position.z <= 0.05
                                        {
                                            return None;
                                        }
                                        // Pinhole projection from Kinect camera space (meters) to color image pixels.
                                        let cx = (COLOR_FX * (nj.position.x / nj.position.z)
                                            + COLOR_CX)
                                            * sx;
                                        let cy = (COLOR_CY
                                            - COLOR_FY * (nj.position.y / nj.position.z))
                                            * sy;
                                        Some(Joint2D {
                                            joint_type: nj.joint_type.clamp(0, 24) as u8,
                                            x: cx,
                                            y: cy,
                                            z_m: nj.position.z,
                                            state,
                                        })
                                    })
                                    .collect();
                                skeletons.push(BodySkeleton {
                                    tracking_id,
                                    color_index: idx,
                                    joints,
                                });
                            }
                        }
                        unsafe { release_com(body) };
                    }
                    self.last_bodies = skeletons;
                    updated = true;
                } else {
                    for &body in &body_ptrs {
                        if !body.is_null() {
                            unsafe { release_com(body) };
                        }
                    }
                }
                unsafe { release_com(body_frame) };
            }
        }

        if !updated || !self.has_color {
            return None;
        }

        self.frame_id += 1;
        Some(KinectFrame {
            width: OUT_WIDTH,
            height: OUT_HEIGHT,
            rgb: self.last_rgb.clone(),
            depth_mm: self.last_depth.clone(),
            bodies: self.last_bodies.clone(),
            timestamp: Utc::now(),
            frame_id: self.frame_id,
            is_mock: false,
        })
    }
}

impl Drop for KinectV2Session {
    fn drop(&mut self) {
        unsafe {
            release_com(self.body_reader);
            release_com(self.color_reader);
            release_com(self.depth_reader);
            if !self.sensor.is_null() {
                ((*(*self.sensor).vtbl).close)(self.sensor as *mut c_void);
                release_com(self.sensor);
            }
            if !self.module.is_null() {
                FreeLibrary(self.module);
            }
        }
    }
}

/// Fast nearest-neighbor RGBA (1920×1080) -> RGB24 (640×360) downscaler.
fn downscale_rgba_to_rgb(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
) {
    for dy in 0..dst_h {
        let sy = dy * src_h / dst_h;
        let src_row = sy * src_w;
        let dst_row = dy * dst_w;
        for dx in 0..dst_w {
            let sx = dx * src_w / dst_w;
            let sp = (src_row + sx) * 4;
            let dp = (dst_row + dx) * 3;
            dst[dp] = src[sp];
            dst[dp + 1] = src[sp + 1];
            dst[dp + 2] = src[sp + 2];
        }
    }
}

/// Fast nearest-neighbor depth (512×424) -> output resolution (`640×360`) resizer.
fn resize_depth(
    src: &[u16],
    src_w: usize,
    src_h: usize,
    dst: &mut [u16],
    dst_w: usize,
    dst_h: usize,
) {
    for dy in 0..dst_h {
        let sy = dy * src_h / dst_h;
        let src_row = sy * src_w;
        let dst_row = dy * dst_w;
        for dx in 0..dst_w {
            let sx = dx * src_w / dst_w;
            dst[dst_row + dx] = src[src_row + sx];
        }
    }
}
