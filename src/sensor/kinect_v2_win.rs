//! Zero-dependency dynamic Windows backend for Microsoft Kinect v2 (Xbox One / Windows v2).
//!
//! Loads `Kinect20.dll` (installed by Kinect for Windows SDK / Runtime 2.0) at runtime
//! via `LoadLibraryW` + `GetProcAddress` so the binary compiles cleanly on Windows even
//! without the SDK headers present at build time.

use std::ffi::c_void;
use std::ptr;

use chrono::Utc;

use super::KinectFrame;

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
    color_rgba_buf: Vec<u8>,
    depth_raw_buf: Vec<u16>,
    last_rgb: Vec<u8>,
    last_depth: Vec<u16>,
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

        let out_pixels = (OUT_WIDTH * OUT_HEIGHT) as usize;
        Ok(Self {
            module,
            sensor,
            color_reader,
            depth_reader,
            color_rgba_buf: vec![0u8; COLOR_WIDTH * COLOR_HEIGHT * 4],
            depth_raw_buf: vec![0u16; DEPTH_WIDTH * DEPTH_HEIGHT],
            last_rgb: vec![0u8; out_pixels * 3],
            last_depth: vec![0u16; out_pixels],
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

    /// Polls for the latest color and depth frames. Returns `Some(KinectFrame)` whenever
    /// a fresh frame is available (resizing to `640×360` RGB24 + `u16` mm depth).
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

        if !updated || !self.has_color {
            return None;
        }

        self.frame_id += 1;
        Some(KinectFrame {
            width: OUT_WIDTH,
            height: OUT_HEIGHT,
            rgb: self.last_rgb.clone(),
            depth_mm: self.last_depth.clone(),
            timestamp: Utc::now(),
            frame_id: self.frame_id,
            is_mock: false,
        })
    }
}

impl Drop for KinectV2Session {
    fn drop(&mut self) {
        unsafe {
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
