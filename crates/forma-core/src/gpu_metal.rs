//! Zero-dependency native Apple Metal GPU compute backend for Forma's path tracer & denoiser.
//!
//! Links directly against macOS's built-in `Metal.framework` + `Foundation.framework` + `libobjc`
//! (zero external crates, ~25 KB binary impact!). Enumerates ALL Metal GPUs via `MTLCopyAllDevices()`
//! and saturates every GPU core in parallel using Apple Silicon unified shared memory (`StorageModeShared`).

#![cfg(target_os = "macos")]

use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::OnceLock;

pub type Id = *mut c_void;
pub type Sel = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MTLSize {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

pub const NO_TEX: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuTexDesc {
    /// Pixel offset into flat RGBA8 `texels` buffer (`uchar4` index).
    pub offset: u32,
    pub width: u32,
    pub height: u32,
    /// Bit 0: `is_srgb` (1 = sRGB color map, 0 = linear data map).
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuBvhNode {
    pub bmin: [f32; 3],
    pub left_or_first: u32,
    pub bmax: [f32; 3],
    pub count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuInstance {
    pub inv_r0: [f32; 4],
    pub inv_r1: [f32; 4],
    pub inv_r2: [f32; 4],
    pub nrm_r0: [f32; 4],
    pub nrm_r1: [f32; 4],
    pub nrm_r2: [f32; 4],
    pub blas_node_base: u32,
    pub blas_tri_base: u32,
    pub blas_mat_base: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuTri {
    pub p0: [f32; 3],
    pub mat_idx: u32,
    pub e1: [f32; 3],
    pub edge_mask: u32,
    pub e2: [f32; 3],
    pub is_stage: u32,
    pub n0: [f32; 3],
    pub uv0_x: f32,
    pub n1: [f32; 3],
    pub uv0_y: f32,
    pub n2: [f32; 3],
    pub uv1_x: f32,
    pub gn: [f32; 3],
    pub uv1_y: f32,
    pub uv2: [f32; 2],
    pub has_uv: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuMat {
    pub color: [f32; 4],
    pub emission: [f32; 3],
    pub emission_strength: f32,
    pub metallic: f32,
    pub roughness: f32,
    pub coat: f32,
    pub coat_roughness: f32,
    pub ior: f32,
    pub transmission: f32,
    pub micro_roughness: f32,
    pub subsurface: f32,
    pub shader_id: u32,
    pub shader_scale: f32,
    pub normal_scale: f32,
    pub alpha_cutoff: f32,
    pub base_tex: u32,
    pub norm_tex: u32,
    pub mr_tex: u32,
    pub em_tex: u32,
    pub occ_tex: u32,
    pub occ_strength: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuAreaLight {
    pub pos: [f32; 3],
    pub half_w: f32,
    pub right: [f32; 3],
    pub half_h: f32,
    pub up: [f32; 3],
    pub area: f32,
    pub normal: [f32; 3],
    pub strength: f32,
    pub color: [f32; 3],
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuSpotLight {
    pub pos: [f32; 3],
    pub energy: f32,
    pub dir: [f32; 3],
    pub cos_outer: f32,
    pub color: [f32; 3],
    pub cos_inner: f32,
    pub radius: f32,
    pub _p0: f32,
    pub _p1: f32,
    pub _p2: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuPointLight {
    pub pos: [f32; 3],
    pub energy: f32,
    pub color: [f32; 3],
    pub radius: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuParams {
    pub cam_pos: [f32; 3],
    pub half_w: f32,
    pub cam_fwd: [f32; 3],
    pub half_h: f32,
    pub cam_right: [f32; 3],
    pub focus_dist: f32,
    pub cam_up: [f32; 3],
    pub lens_radius: f32,
    pub world_col: [f32; 3],
    pub ao_dist: f32,
    pub width: u32,
    pub height: u32,
    pub y_offset: u32,
    pub y_count: u32,
    pub spp: u32,
    pub mode: u32,
    pub max_bounces: u32,
    pub blades: u32,
    pub n_areas: u32,
    pub n_spots: u32,
    pub n_points: u32,
    pub seed_offset: u32,
    // Physically-based atmospheric sky, directional sun, volumetric mist & Mie God Rays
    pub sun_dir: [f32; 3],
    pub sun_energy: f32,
    pub sun_color: [f32; 3],
    pub sun_cos_rad: f32,
    pub sky_zenith: [f32; 3],
    pub sky_clouds: f32,
    pub sky_horizon: [f32; 3],
    pub fog_density: f32,
    pub sky_haze: [f32; 3],
    pub fog_height: f32,
    pub fog_color: [f32; 3],
    pub fog_base_z: f32,
    pub godrays: f32,
    pub godray_g: f32,
    pub time_sec: f32,
    pub sky_enabled: u32,
    // Equirectangular HDRI sky environment map (hdri_width > 0 enables HDRI sampling)
    pub hdri_width: u32,
    pub hdri_height: u32,
    pub hdri_rot_rad: f32,
    pub hdri_strength: f32,
    // 2-Level Hardware BVH Instancing (Static BVH + TLAS -> BLAS)
    pub has_static_bvh: u32,
    pub n_tlas_nodes: u32,
    pub _inst_pad0: u32,
    pub _inst_pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DenoiseParams {
    width: u32,
    height: u32,
    step: i32,
    c_phi: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PostFxParams {
    w: u32,
    h: u32,
    dw: u32,
    dh: u32,
    streaks_threshold: f32,
    streaks_strength: f32,
    bloom_threshold: f32,
    bloom_strength: f32,
    bloom_sigma2: f32,
    bloom_rad: i32,
    exposure_mul: f32,
    contrast: f32,
    vignette: f32,
    fade: f32,
    streak_dir_x: f32,
    streak_dir_y: f32,
    streak_step: f32,
    streak_gain: f32,
    horiz: u32,
    accumulate: u32,
}

const METAL_SHADER_SRC: &str = include_str!("pathtrace.metal");

#[link(name = "Metal", kind = "framework")]
#[link(name = "Foundation", kind = "framework")]
#[link(name = "objc")]
extern "C" {
    fn MTLCopyAllDevices() -> Id;
    fn MTLCreateSystemDefaultDevice() -> Id;
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    fn objc_autoreleasePoolPush() -> Id;
    fn objc_autoreleasePoolPop(pool: Id);
}

#[inline]
unsafe fn sel(name: &str) -> Sel {
    let cs = CString::new(name).unwrap();
    sel_registerName(cs.as_ptr())
}

#[inline]
unsafe fn msg0(obj: Id, s: &str) -> Id {
    let f: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(objc_msgSend as *const ());
    f(obj, sel(s))
}

#[inline]
unsafe fn msg0_void(obj: Id, s: &str) {
    let f: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(objc_msgSend as *const ());
    f(obj, sel(s));
}

#[inline]
unsafe fn msg0_usize(obj: Id, s: &str) -> usize {
    let f: unsafe extern "C" fn(Id, Sel) -> usize = std::mem::transmute(objc_msgSend as *const ());
    f(obj, sel(s))
}

#[inline]
unsafe fn msg0_cstr(obj: Id, s: &str) -> *const c_char {
    let f: unsafe extern "C" fn(Id, Sel) -> *const c_char = std::mem::transmute(objc_msgSend as *const ());
    f(obj, sel(s))
}

#[inline]
unsafe fn msg1_id(obj: Id, s: &str, a: Id) -> Id {
    let f: unsafe extern "C" fn(Id, Sel, Id) -> Id = std::mem::transmute(objc_msgSend as *const ());
    f(obj, sel(s), a)
}

#[inline]
unsafe fn msg1_void_id(obj: Id, s: &str, a: Id) {
    let f: unsafe extern "C" fn(Id, Sel, Id) = std::mem::transmute(objc_msgSend as *const ());
    f(obj, sel(s), a);
}

#[inline]
unsafe fn msg1_usize_id(obj: Id, s: &str, idx: usize) -> Id {
    let f: unsafe extern "C" fn(Id, Sel, usize) -> Id = std::mem::transmute(objc_msgSend as *const ());
    f(obj, sel(s), idx)
}

unsafe fn nsstring(s: &str) -> Id {
    let cls = objc_getClass(c"NSString".as_ptr());
    let cs = CString::new(s).unwrap();
    let f: unsafe extern "C" fn(Id, Sel, *const c_char) -> Id =
        std::mem::transmute(objc_msgSend as *const ());
    f(cls, sel("stringWithUTF8String:"), cs.as_ptr())
}

unsafe fn nserror_desc(err: Id) -> String {
    if err.is_null() {
        return "unknown Metal error".into();
    }
    let desc = msg0(err, "localizedDescription");
    if desc.is_null() {
        return "unknown Metal error".into();
    }
    let ptr = msg0_cstr(desc, "UTF8String");
    if ptr.is_null() {
        return "unknown Metal error".into();
    }
    CStr::from_ptr(ptr).to_string_lossy().into_owned()
}

unsafe fn new_buffer_bytes<T>(dev: Id, slice: &[T]) -> Result<Id, String> {
    let byte_len = (slice.len() * std::mem::size_of::<T>()).max(16);
    let buf = if slice.is_empty() {
        let f: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id =
            std::mem::transmute(objc_msgSend as *const ());
        f(dev, sel("newBufferWithLength:options:"), byte_len, 0) // MTLResourceStorageModeShared = 0
    } else {
        let f: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) -> Id =
            std::mem::transmute(objc_msgSend as *const ());
        f(dev, sel("newBufferWithBytes:length:options:"), slice.as_ptr() as *const c_void, byte_len, 0)
    };
    if buf.is_null() {
        return Err(format!("MTLDevice failed to allocate {byte_len}-byte shared buffer"));
    }
    Ok(buf)
}

unsafe fn new_buffer_empty(dev: Id, byte_len: usize) -> Result<Id, String> {
    let len = byte_len.max(16);
    let f: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id =
        std::mem::transmute(objc_msgSend as *const ());
    let buf = f(dev, sel("newBufferWithLength:options:"), len, 0);
    if buf.is_null() {
        return Err(format!("MTLDevice failed to allocate {len}-byte output buffer"));
    }
    Ok(buf)
}

unsafe fn set_buffer(enc: Id, buf: Id, offset: usize, index: usize) {
    let f: unsafe extern "C" fn(Id, Sel, Id, usize, usize) =
        std::mem::transmute(objc_msgSend as *const ());
    f(enc, sel("setBuffer:offset:atIndex:"), buf, offset, index);
}

unsafe fn set_bytes<T>(enc: Id, val: &T, index: usize) {
    let f: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) =
        std::mem::transmute(objc_msgSend as *const ());
    f(enc, sel("setBytes:length:atIndex:"), val as *const T as *const c_void, std::mem::size_of::<T>(), index);
}

unsafe fn dispatch_threads(enc: Id, grid: MTLSize, tg: MTLSize) {
    let f: unsafe extern "C" fn(Id, Sel, MTLSize, MTLSize) =
        std::mem::transmute(objc_msgSend as *const ());
    f(enc, sel("dispatchThreads:threadsPerThreadgroup:"), grid, tg);
}

struct MetalDeviceCtx {
    name: String,
    device: Id,
    queue: Id,
    pso_trace: Id,
    pso_denoise: Id,
    pso_extract_streaks: Id,
    pso_extract: Id,
    pso_streak: Id,
    pso_bloom: Id,
    pso_agx: Id,
}

// Metal devices, queues, and compute pipeline states are explicitly thread-safe per Apple docs.
unsafe impl Send for MetalDeviceCtx {}
unsafe impl Sync for MetalDeviceCtx {}

struct MetalEngine {
    devices: Vec<MetalDeviceCtx>,
}

unsafe impl Send for MetalEngine {}
unsafe impl Sync for MetalEngine {}

static METAL_ENGINE: OnceLock<Result<MetalEngine, String>> = OnceLock::new();

unsafe fn make_pso(dev: Id, lib: Id, fn_name: &str, dev_name: &str) -> Result<Id, String> {
    let fn_ns = nsstring(fn_name);
    let f = msg1_id(lib, "newFunctionWithName:", fn_ns);
    if f.is_null() {
        return Err(format!("Metal kernel function '{fn_name}' missing on {dev_name}"));
    }
    let new_pso: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
        std::mem::transmute(objc_msgSend as *const ());
    let mut err: Id = std::ptr::null_mut();
    let pso = new_pso(dev, sel("newComputePipelineStateWithFunction:error:"), f, &mut err);
    msg0_void(f, "release");
    if pso.is_null() {
        return Err(format!("Metal PSO '{fn_name}' failed on {dev_name}: {}", nserror_desc(err)));
    }
    Ok(pso)
}

fn init_metal_engine() -> Result<MetalEngine, String> {
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let res = (|| -> Result<MetalEngine, String> {
            let mut raw_devs: Vec<Id> = Vec::new();
            let arr = MTLCopyAllDevices();
            if !arr.is_null() {
                let cnt = msg0_usize(arr, "count");
                for i in 0..cnt {
                    let d = msg1_usize_id(arr, "objectAtIndex:", i);
                    if !d.is_null() {
                        msg0(d, "retain");
                        raw_devs.push(d);
                    }
                }
                msg0_void(arr, "release");
            }
            if raw_devs.is_empty() {
                let d = MTLCreateSystemDefaultDevice();
                if !d.is_null() {
                    raw_devs.push(d);
                }
            }
            if raw_devs.is_empty() {
                return Err("no Metal GPU devices available".into());
            }

            let src_ns = nsstring(METAL_SHADER_SRC);

            let mut contexts = Vec::new();
            for dev in raw_devs {
                let name_ns = msg0(dev, "name");
                let name_ptr = if !name_ns.is_null() {
                    msg0_cstr(name_ns, "UTF8String")
                } else {
                    std::ptr::null()
                };
                let name = if !name_ptr.is_null() {
                    CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
                } else {
                    "Metal GPU".into()
                };

                let mut err: Id = std::ptr::null_mut();
                let new_lib: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
                    std::mem::transmute(objc_msgSend as *const ());
                let lib = new_lib(
                    dev,
                    sel("newLibraryWithSource:options:error:"),
                    src_ns,
                    std::ptr::null_mut(),
                    &mut err,
                );
                if lib.is_null() {
                    return Err(format!("Metal shader compile failed on {name}: {}", nserror_desc(err)));
                }

                let pso_trace = make_pso(dev, lib, "kernel_pathtrace", &name)?;
                let pso_denoise = make_pso(dev, lib, "kernel_atrous_denoise", &name)?;
                let pso_extract_streaks = make_pso(dev, lib, "kernel_postfx_extract_streaks", &name)?;
                let pso_extract = make_pso(dev, lib, "kernel_postfx_extract", &name)?;
                let pso_streak = make_pso(dev, lib, "kernel_kawase_streak", &name)?;
                let pso_bloom = make_pso(dev, lib, "kernel_bloom_sep", &name)?;
                let pso_agx = make_pso(dev, lib, "kernel_agx_tonemap", &name)?;
                msg0_void(lib, "release");

                let queue = msg0(dev, "newCommandQueue");
                if queue.is_null() {
                    return Err(format!("Metal commandQueue creation failed on {name}"));
                }

                contexts.push(MetalDeviceCtx {
                    name,
                    device: dev,
                    queue,
                    pso_trace,
                    pso_denoise,
                    pso_extract_streaks,
                    pso_extract,
                    pso_streak,
                    pso_bloom,
                    pso_agx,
                });
            }
            Ok(MetalEngine { devices: contexts })
        })();
        objc_autoreleasePoolPop(pool);
        res
    }
}

unsafe fn safe_tg(pso: Id, pref_w: usize, pref_h: usize) -> MTLSize {
    let max_tg = msg0_usize(pso, "maxTotalThreadsPerThreadgroup").max(32);
    let tw = pref_w.min(max_tg);
    let th = (max_tg / tw).clamp(1, pref_h);
    MTLSize {
        width: tw,
        height: th,
        depth: 1,
    }
}

/// Encode 4-pass GPU A-Trous Denoise + Kawase Starlight Glare + Separable Gaussian Bloom + AgX sRGB8
/// directly into `cmd` on `ctx`! Returns allocated temp buffers (caller releases after waitUntilCompleted)
/// and the final compact `out_rgb` (`w * h * 3` bytes) buffer.
#[allow(clippy::too_many_arguments)]
unsafe fn encode_gpu_postfx_pipeline(
    ctx: &MetalDeviceCtx,
    cmd: Id,
    b_hdr_in: Id,
    b_alb: Id,
    b_nrm: Id,
    w: usize,
    h: usize,
    post: &crate::studio::PostConfig,
    fade: f32,
) -> Result<(Id, Vec<Id>), String> {
    let dev = ctx.device;
    let mut temp_bufs: Vec<Id> = Vec::new();
    let grid_full = MTLSize { width: w, height: h, depth: 1 };

    // 1. Optional 3-pass Mirror-Preserving Joint-Bilateral A-Trous Denoise on GPU
    let mut active_hdr = b_hdr_in;
    if post.denoise {
        let hdr_bytes = w * h * std::mem::size_of::<[f32; 4]>();
        let b_hdr_b = new_buffer_empty(dev, hdr_bytes)?;
        temp_bufs.push(b_hdr_b);
        let tg_dn = safe_tg(ctx.pso_denoise, 16, 16);
        let steps = [1i32, 2, 4];
        let mut src_b = b_hdr_in;
        let mut dst_b = b_hdr_b;
        for (iter, &step) in steps.iter().enumerate() {
            let enc = msg0(cmd, "computeCommandEncoder");
            msg1_void_id(enc, "setComputePipelineState:", ctx.pso_denoise);
            let dp = DenoiseParams {
                width: w as u32,
                height: h as u32,
                step,
                c_phi: 0.20 / (1.0 + iter as f32 * 0.65),
            };
            set_buffer(enc, src_b, 0, 0);
            set_buffer(enc, b_alb, 0, 1);
            set_buffer(enc, b_nrm, 0, 2);
            set_buffer(enc, dst_b, 0, 3);
            set_bytes(enc, &dp, 4);
            dispatch_threads(enc, grid_full, tg_dn);
            msg0_void(enc, "endEncoding");
            std::mem::swap(&mut src_b, &mut dst_b);
        }
        active_hdr = src_b;
    }

    // 2. Full-res needle-sharp Kawase Starlight Glare + Half-res Soft-Knee Crisp Bloom
    let full_bytes = w * h * std::mem::size_of::<[f32; 4]>();
    let dw = (w / 2).max(1);
    let dh = (h / 2).max(1);
    let half_bytes = dw * dh * std::mem::size_of::<[f32; 4]>();
    let grid_half = MTLSize { width: dw, height: dh, depth: 1 };

    let want_streaks = post.streaks_strength > 1e-4 && post.streaks_count > 0;
    let want_bloom = post.bloom_strength > 1e-4;
    let rays = post.streaks_count.clamp(2, 8);
    let scale_px = (post.bloom_radius * (w as f32 / 1920.0) * 0.5).clamp(2.0, 24.0);
    let bloom_rad = (scale_px * 2.2).ceil() as i32;
    let bloom_sigma2 = 2.0 * scale_px * scale_px;

    let mut pf = PostFxParams {
        w: w as u32,
        h: h as u32,
        dw: dw as u32,
        dh: dh as u32,
        streaks_threshold: post.streaks_threshold.max(0.5),
        streaks_strength: if want_streaks { post.streaks_strength } else { 0.0 },
        bloom_threshold: post.bloom_threshold.max(0.1),
        bloom_strength: if want_bloom { post.bloom_strength } else { 0.0 },
        bloom_sigma2,
        bloom_rad,
        exposure_mul: 2.0f32.powf(post.exposure),
        contrast: post.contrast,
        vignette: post.vignette,
        fade,
        streak_dir_x: 1.0,
        streak_dir_y: 0.0,
        streak_step: 1.0,
        streak_gain: post.streaks_strength * (2.4 / rays as f32),
        horiz: 1,
        accumulate: 0,
    };

    let b_streak_acc = new_buffer_empty(dev, if want_streaks { full_bytes } else { 16 })?;
    let b_bloom_a = new_buffer_empty(dev, if want_bloom { half_bytes } else { 16 })?;
    temp_bufs.push(b_streak_acc);
    temp_bufs.push(b_bloom_a);

    // Full-resolution pinpoint Kawase iterative 4-tap diamond starlight glare
    if want_streaks {
        let b_streak_peaks = new_buffer_empty(dev, full_bytes)?;
        let b_ping = new_buffer_empty(dev, full_bytes)?;
        let b_pong = new_buffer_empty(dev, full_bytes)?;
        temp_bufs.push(b_streak_peaks);
        temp_bufs.push(b_ping);
        temp_bufs.push(b_pong);

        let enc = msg0(cmd, "computeCommandEncoder");
        msg1_void_id(enc, "setComputePipelineState:", ctx.pso_extract_streaks);
        set_buffer(enc, active_hdr, 0, 0);
        set_buffer(enc, b_streak_peaks, 0, 1);
        set_buffer(enc, b_streak_acc, 0, 2);
        set_bytes(enc, &pf, 3);
        dispatch_threads(enc, grid_full, safe_tg(ctx.pso_extract_streaks, 16, 16));
        msg0_void(enc, "endEncoding");

        let tg_st = safe_tg(ctx.pso_streak, 16, 16);
        let base_ang = post.streaks_angle_deg.to_radians();
        for r in 0..rays {
            let ang = base_ang + (r as f32) * std::f32::consts::TAU / (rays as f32);
            pf.streak_dir_x = ang.cos();
            pf.streak_dir_y = ang.sin();

            // Pass 0: peaks -> ping (step 1 px full-res)
            pf.streak_step = 1.0;
            pf.accumulate = 0;
            let e0 = msg0(cmd, "computeCommandEncoder");
            msg1_void_id(e0, "setComputePipelineState:", ctx.pso_streak);
            set_buffer(e0, b_streak_peaks, 0, 0);
            set_buffer(e0, b_ping, 0, 1);
            set_bytes(e0, &pf, 2);
            dispatch_threads(e0, grid_full, tg_st);
            msg0_void(e0, "endEncoding");

            // Pass 1: ping -> pong (step 3 px full-res)
            pf.streak_step = 3.0;
            let e1 = msg0(cmd, "computeCommandEncoder");
            msg1_void_id(e1, "setComputePipelineState:", ctx.pso_streak);
            set_buffer(e1, b_ping, 0, 0);
            set_buffer(e1, b_pong, 0, 1);
            set_bytes(e1, &pf, 2);
            dispatch_threads(e1, grid_full, tg_st);
            msg0_void(e1, "endEncoding");

            // Pass 2: pong -> ping (step 9 px full-res)
            pf.streak_step = 9.0;
            let e2 = msg0(cmd, "computeCommandEncoder");
            msg1_void_id(e2, "setComputePipelineState:", ctx.pso_streak);
            set_buffer(e2, b_pong, 0, 0);
            set_buffer(e2, b_ping, 0, 1);
            set_bytes(e2, &pf, 2);
            dispatch_threads(e2, grid_full, tg_st);
            msg0_void(e2, "endEncoding");

            // Pass 3: ping +=> streak_acc (step 24 px full-res, direct accumulate!)
            pf.streak_step = 24.0;
            pf.accumulate = 1;
            let e3 = msg0(cmd, "computeCommandEncoder");
            msg1_void_id(e3, "setComputePipelineState:", ctx.pso_streak);
            set_buffer(e3, b_ping, 0, 0);
            set_buffer(e3, b_streak_acc, 0, 1);
            set_bytes(e3, &pf, 2);
            dispatch_threads(e3, grid_full, tg_st);
            msg0_void(e3, "endEncoding");
        }
    }

    // Half-resolution Soft-Knee Separable Gaussian Bloom (H + V)
    if want_bloom {
        let enc = msg0(cmd, "computeCommandEncoder");
        msg1_void_id(enc, "setComputePipelineState:", ctx.pso_extract);
        set_buffer(enc, active_hdr, 0, 0);
        set_buffer(enc, b_bloom_a, 0, 1);
        set_bytes(enc, &pf, 2);
        dispatch_threads(enc, grid_half, safe_tg(ctx.pso_extract, 16, 16));
        msg0_void(enc, "endEncoding");

        let b_bloom_b = new_buffer_empty(dev, half_bytes)?;
        temp_bufs.push(b_bloom_b);
        let tg_bl = safe_tg(ctx.pso_bloom, 16, 16);

        pf.horiz = 1;
        let eh = msg0(cmd, "computeCommandEncoder");
        msg1_void_id(eh, "setComputePipelineState:", ctx.pso_bloom);
        set_buffer(eh, b_bloom_a, 0, 0);
        set_buffer(eh, b_bloom_b, 0, 1);
        set_bytes(eh, &pf, 2);
        dispatch_threads(eh, grid_half, tg_bl);
        msg0_void(eh, "endEncoding");

        pf.horiz = 0;
        let ev = msg0(cmd, "computeCommandEncoder");
        msg1_void_id(ev, "setComputePipelineState:", ctx.pso_bloom);
        set_buffer(ev, b_bloom_b, 0, 0);
        set_buffer(ev, b_bloom_a, 0, 1);
        set_bytes(ev, &pf, 2);
        dispatch_threads(ev, grid_half, tg_bl);
        msg0_void(ev, "endEncoding");
    }

    // 3. Final AgX Filmic Tonemapping + Vignette + Fade + compact sRGB8 packing!
    let b_out_rgb = new_buffer_empty(dev, w * h * 3)?;
    temp_bufs.push(b_out_rgb);
    let enc = msg0(cmd, "computeCommandEncoder");
    msg1_void_id(enc, "setComputePipelineState:", ctx.pso_agx);
    set_buffer(enc, active_hdr, 0, 0);
    set_buffer(enc, b_streak_acc, 0, 1);
    set_buffer(enc, b_bloom_a, 0, 2);
    set_buffer(enc, b_out_rgb, 0, 3);
    set_bytes(enc, &pf, 4);
    dispatch_threads(enc, grid_full, safe_tg(ctx.pso_agx, 16, 16));
    msg0_void(enc, "endEncoding");

    Ok((b_out_rgb, temp_bufs))
}

/// Returns human-readable summary of all active Metal GPUs (e.g. `"Apple M5 Max (1 Metal GPU)"`).
pub fn metal_device_summary() -> Option<String> {
    let eng = METAL_ENGINE.get_or_init(init_metal_engine).as_ref().ok()?;
    let names: Vec<&str> = eng.devices.iter().map(|d| d.name.as_str()).collect();
    Some(format!("{} ({} Metal GPU{})", names.join(" + "), names.len(), if names.len() > 1 { "s" } else { "" }))
}

/// Trace a contiguous horizontal band `[y_offset .. y_offset + y_count]` across ALL available
/// Metal GPUs, returning raw float4 G-buffers (`hdr`, `albedo`, `normal_depth`) for hybrid CPU+GPU merging.
#[allow(clippy::too_many_arguments)]
pub fn trace_metal_band_f4(
    nodes: &[GpuBvhNode],
    tris: &[GpuTri],
    mats: &[GpuMat],
    areas: &[GpuAreaLight],
    spots: &[GpuSpotLight],
    points: &[GpuPointLight],
    tex_descs: &[GpuTexDesc],
    texels: &[[u8; 4]],
    hdri_pixels: &[[f32; 4]],
    tlas_nodes: &[GpuBvhNode],
    tlas_insts: &[GpuInstance],
    base_params: GpuParams,
) -> Result<(Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<[f32; 4]>), String> {
    let eng = METAL_ENGINE
        .get_or_init(init_metal_engine)
        .as_ref()
        .map_err(|e| e.clone())?;
    let w = base_params.width as usize;
    let total_rows = base_params.y_count as usize;
    if total_rows == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    let n_devs = eng.devices.len();
    if n_devs == 1 {
        return dispatch_trace_band(
            &eng.devices[0],
            nodes,
            tris,
            mats,
            areas,
            spots,
            points,
            tex_descs,
            texels,
            hdri_pixels,
            tlas_nodes,
            tlas_insts,
            base_params,
        );
    }
    let total_px = w * total_rows;
    let mut hdr_all = vec![[0.0f32; 4]; total_px];
    let mut alb_all = vec![[0.0f32; 4]; total_px];
    let mut nrm_all = vec![[0.0f32; 4]; total_px];
    let rows_per_gpu = total_rows.div_ceil(n_devs);
    let results: Vec<Result<(usize, usize, Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<[f32; 4]>), String>> =
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_devs);
            for (gi, ctx) in eng.devices.iter().enumerate() {
                let local_y = gi * rows_per_gpu;
                if local_y >= total_rows {
                    continue;
                }
                let y_count = (local_y + rows_per_gpu).min(total_rows) - local_y;
                let mut p = base_params;
                p.y_offset = base_params.y_offset + local_y as u32;
                p.y_count = y_count as u32;
                handles.push(scope.spawn(move || {
                    dispatch_trace_band(
                        ctx, nodes, tris, mats, areas, spots, points, tex_descs, texels, hdri_pixels,
                        tlas_nodes, tlas_insts, p,
                    )
                    .map(|(hc, ac, nc)| (local_y, y_count, hc, ac, nc))
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
    for res in results {
        let (local_y, y_count, hc, ac, nc) = res?;
        let dst = local_y * w;
        let len = y_count * w;
        hdr_all[dst..dst + len].copy_from_slice(&hc);
        alb_all[dst..dst + len].copy_from_slice(&ac);
        nrm_all[dst..dst + len].copy_from_slice(&nc);
    }
    Ok((hdr_all, alb_all, nrm_all))
}

/// Run full-frame Metal GPU A-Trous Denoise + Kawase Starlight Glare + Separable Bloom + AgX sRGB8
/// on pre-accumulated float4 G-buffers (used to unify Hybrid GPU+CPU bands and CPU-stolen film frames!).
pub fn run_metal_postfx_rgb(
    hdr_all: &[[f32; 4]],
    alb_all: &[[f32; 4]],
    nrm_all: &[[f32; 4]],
    w: usize,
    h: usize,
    post: &crate::studio::PostConfig,
    fade: f32,
) -> Result<Vec<u8>, String> {
    let eng = METAL_ENGINE
        .get_or_init(init_metal_engine)
        .as_ref()
        .map_err(|e| e.clone())?;
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let res = (|| -> Result<Vec<u8>, String> {
            let ctx = &eng.devices[0];
            let b_hdr = new_buffer_bytes(ctx.device, hdr_all)?;
            let b_alb = new_buffer_bytes(ctx.device, alb_all)?;
            let b_nrm = new_buffer_bytes(ctx.device, nrm_all)?;
            let cmd = msg0(ctx.queue, "commandBuffer");
            if cmd.is_null() {
                return Err("Metal failed to create postfx commandBuffer".into());
            }
            let (b_rgb, temps) = encode_gpu_postfx_pipeline(ctx, cmd, b_hdr, b_alb, b_nrm, w, h, post, fade)?;
            msg0_void(cmd, "commit");
            msg0_void(cmd, "waitUntilCompleted");
            let status = msg0_usize(cmd, "status");
            let out = if status == 5 {
                Err(format!("Metal postfx failed on {}: {}", ctx.name, nserror_desc(msg0(cmd, "error"))))
            } else {
                let p_rgb = msg0(b_rgb, "contents") as *const u8;
                Ok(std::slice::from_raw_parts(p_rgb, w * h * 3).to_vec())
            };
            for b in [b_hdr, b_alb, b_nrm] {
                if !b.is_null() {
                    msg0_void(b, "release");
                }
            }
            for b in temps {
                if !b.is_null() {
                    msg0_void(b, "release");
                }
            }
            out
        })();
        objc_autoreleasePoolPop(pool);
        res
    }
}

/// End-to-end 100% GPU rendering across ALL available Metal GPUs:
/// Path Tracing -> 4-Pass GPU A-Trous Denoise -> GPU Kawase Starlight Glare -> GPU Bloom -> GPU AgX -> sRGB8!
#[allow(clippy::too_many_arguments)]
pub fn render_metal_gpu_rgb(
    nodes: &[GpuBvhNode],
    tris: &[GpuTri],
    mats: &[GpuMat],
    areas: &[GpuAreaLight],
    spots: &[GpuSpotLight],
    points: &[GpuPointLight],
    tex_descs: &[GpuTexDesc],
    texels: &[[u8; 4]],
    hdri_pixels: &[[f32; 4]],
    tlas_nodes: &[GpuBvhNode],
    tlas_insts: &[GpuInstance],
    base_params: GpuParams,
    post: &crate::studio::PostConfig,
    fade: f32,
) -> Result<Vec<u8>, String> {
    let eng = METAL_ENGINE
        .get_or_init(init_metal_engine)
        .as_ref()
        .map_err(|e| e.clone())?;

    let w = base_params.width as usize;
    let h = base_params.height as usize;
    let n_devs = eng.devices.len();

    // Fast path (single GPU, e.g. Apple M1..M5 Max): ENTIRE pipeline executes in ONE Metal command buffer
    // with ZERO intermediate float4 readbacks! Only compact w*h*3 sRGB8 bytes are read from unified memory!
    if n_devs == 1 {
        return dispatch_single_gpu_full(
            &eng.devices[0],
            nodes,
            tris,
            mats,
            areas,
            spots,
            points,
            tex_descs,
            texels,
            hdri_pixels,
            tlas_nodes,
            tlas_insts,
            base_params,
            post,
            fade,
        );
    }

    // Multi-GPU path (e.g. Mac Pro with 2+ GPUs): trace scanline bands in parallel across ALL GPUs,
    // then run full-frame GPU A-Trous Denoise + GPU Glare + GPU Bloom + GPU AgX on GPU 0!
    let total_px = w * h;
    let mut hdr_all = vec![[0.0f32; 4]; total_px];
    let mut alb_all = vec![[0.0f32; 4]; total_px];
    let mut nrm_all = vec![[0.0f32; 4]; total_px];

    let rows_per_gpu = h.div_ceil(n_devs);
    let results: Vec<Result<(usize, usize, Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<[f32; 4]>), String>> =
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_devs);
            for (gi, ctx) in eng.devices.iter().enumerate() {
                let y_start = gi * rows_per_gpu;
                if y_start >= h {
                    continue;
                }
                let y_end = (y_start + rows_per_gpu).min(h);
                let y_count = y_end - y_start;
                let mut p = base_params;
                p.y_offset = y_start as u32;
                p.y_count = y_count as u32;
                handles.push(scope.spawn(move || {
                    dispatch_trace_band(
                        ctx, nodes, tris, mats, areas, spots, points, tex_descs, texels, hdri_pixels,
                        tlas_nodes, tlas_insts, p,
                    )
                    .map(|(hc, ac, nc)| (y_start, y_count, hc, ac, nc))
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

    for res in results {
        let (y_start, y_count, hc, ac, nc) = res?;
        let dst = y_start * w;
        let len = y_count * w;
        hdr_all[dst..dst + len].copy_from_slice(&hc);
        alb_all[dst..dst + len].copy_from_slice(&ac);
        nrm_all[dst..dst + len].copy_from_slice(&nc);
    }

    // Run full-frame GPU Denoise + Glare + Bloom + AgX on GPU 0
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let res = (|| -> Result<Vec<u8>, String> {
            let ctx = &eng.devices[0];
            let b_hdr = new_buffer_bytes(ctx.device, &hdr_all)?;
            let b_alb = new_buffer_bytes(ctx.device, &alb_all)?;
            let b_nrm = new_buffer_bytes(ctx.device, &nrm_all)?;
            let cmd = msg0(ctx.queue, "commandBuffer");
            let (b_rgb, temps) = encode_gpu_postfx_pipeline(ctx, cmd, b_hdr, b_alb, b_nrm, w, h, post, fade)?;
            msg0_void(cmd, "commit");
            msg0_void(cmd, "waitUntilCompleted");
            let status = msg0_usize(cmd, "status");
            let out = if status == 5 {
                Err(format!("Metal postfx failed on {}: {}", ctx.name, nserror_desc(msg0(cmd, "error"))))
            } else {
                let p_rgb = msg0(b_rgb, "contents") as *const u8;
                Ok(std::slice::from_raw_parts(p_rgb, w * h * 3).to_vec())
            };
            for b in [b_hdr, b_alb, b_nrm] {
                msg0_void(b, "release");
            }
            for b in temps {
                msg0_void(b, "release");
            }
            out
        })();
        objc_autoreleasePoolPop(pool);
        res
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_single_gpu_full(
    ctx: &MetalDeviceCtx,
    nodes: &[GpuBvhNode],
    tris: &[GpuTri],
    mats: &[GpuMat],
    areas: &[GpuAreaLight],
    spots: &[GpuSpotLight],
    points: &[GpuPointLight],
    tex_descs: &[GpuTexDesc],
    texels: &[[u8; 4]],
    hdri_pixels: &[[f32; 4]],
    tlas_nodes: &[GpuBvhNode],
    tlas_insts: &[GpuInstance],
    params: GpuParams,
    post: &crate::studio::PostConfig,
    fade: f32,
) -> Result<Vec<u8>, String> {
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let res = (|| -> Result<Vec<u8>, String> {
            let dev = ctx.device;
            let w = params.width as usize;
            let h = params.y_count as usize;
            let out_bytes = w * h * std::mem::size_of::<[f32; 4]>();

            let b_nodes = new_buffer_bytes(dev, nodes)?;
            let b_tris = new_buffer_bytes(dev, tris)?;
            let b_mats = new_buffer_bytes(dev, mats)?;
            let b_areas = new_buffer_bytes(dev, areas)?;
            let b_spots = new_buffer_bytes(dev, spots)?;
            let b_points = new_buffer_bytes(dev, points)?;
            let b_tex_descs = new_buffer_bytes(dev, tex_descs)?;
            let b_texels = new_buffer_bytes(dev, texels)?;
            let b_hdri = new_buffer_bytes(dev, hdri_pixels)?;
            let b_tlas_nodes = new_buffer_bytes(dev, tlas_nodes)?;
            let b_tlas_insts = new_buffer_bytes(dev, tlas_insts)?;
            let b_hdr = new_buffer_empty(dev, out_bytes)?;
            let b_alb = new_buffer_empty(dev, out_bytes)?;
            let b_nrm = new_buffer_empty(dev, out_bytes)?;

            let cmd = msg0(ctx.queue, "commandBuffer");
            if cmd.is_null() {
                return Err("Metal failed to create commandBuffer".into());
            }

            // Pass 1: All-Core Metal GPU Path Tracing
            let enc = msg0(cmd, "computeCommandEncoder");
            msg1_void_id(enc, "setComputePipelineState:", ctx.pso_trace);
            set_buffer(enc, b_nodes, 0, 0);
            set_buffer(enc, b_tris, 0, 1);
            set_buffer(enc, b_mats, 0, 2);
            set_buffer(enc, b_areas, 0, 3);
            set_buffer(enc, b_spots, 0, 4);
            set_buffer(enc, b_points, 0, 5);
            set_bytes(enc, &params, 6);
            set_buffer(enc, b_hdr, 0, 7);
            set_buffer(enc, b_alb, 0, 8);
            set_buffer(enc, b_nrm, 0, 9);
            set_buffer(enc, b_tex_descs, 0, 10);
            set_buffer(enc, b_texels, 0, 11);
            set_buffer(enc, b_hdri, 0, 12);
            set_buffer(enc, b_tlas_nodes, 0, 13);
            set_buffer(enc, b_tlas_insts, 0, 14);
            let grid = MTLSize { width: w, height: h, depth: 1 };
            dispatch_threads(enc, grid, safe_tg(ctx.pso_trace, 8, 8));
            msg0_void(enc, "endEncoding");

            // Passes 2..N: 4-Pass GPU Denoise + GPU Kawase Starlight + GPU Bloom + GPU AgX -> sRGB8!
            let (b_out_rgb, temps) = encode_gpu_postfx_pipeline(ctx, cmd, b_hdr, b_alb, b_nrm, w, h, post, fade)?;

            msg0_void(cmd, "commit");
            msg0_void(cmd, "waitUntilCompleted");

            let status = msg0_usize(cmd, "status");
            let out = if status == 5 {
                Err(format!(
                    "Metal command buffer failed on {}: {}",
                    ctx.name,
                    nserror_desc(msg0(cmd, "error"))
                ))
            } else {
                let p_rgb = msg0(b_out_rgb, "contents") as *const u8;
                Ok(std::slice::from_raw_parts(p_rgb, w * h * 3).to_vec())
            };

            for b in [
                b_nodes, b_tris, b_mats, b_areas, b_spots, b_points, b_tex_descs, b_texels, b_hdri,
                b_tlas_nodes, b_tlas_insts, b_hdr, b_alb, b_nrm,
            ] {
                if !b.is_null() {
                    msg0_void(b, "release");
                }
            }
            for b in temps {
                if !b.is_null() {
                    msg0_void(b, "release");
                }
            }
            out
        })();
        objc_autoreleasePoolPop(pool);
        res
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_trace_band(
    ctx: &MetalDeviceCtx,
    nodes: &[GpuBvhNode],
    tris: &[GpuTri],
    mats: &[GpuMat],
    areas: &[GpuAreaLight],
    spots: &[GpuSpotLight],
    points: &[GpuPointLight],
    tex_descs: &[GpuTexDesc],
    texels: &[[u8; 4]],
    hdri_pixels: &[[f32; 4]],
    tlas_nodes: &[GpuBvhNode],
    tlas_insts: &[GpuInstance],
    params: GpuParams,
) -> Result<(Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<[f32; 4]>), String> {
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let res = (|| -> Result<(Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<[f32; 4]>), String> {
            let dev = ctx.device;
            let px_count = (params.width as usize) * (params.y_count as usize);
            let out_bytes = px_count * std::mem::size_of::<[f32; 4]>();

            let b_nodes = new_buffer_bytes(dev, nodes)?;
            let b_tris = new_buffer_bytes(dev, tris)?;
            let b_mats = new_buffer_bytes(dev, mats)?;
            let b_areas = new_buffer_bytes(dev, areas)?;
            let b_spots = new_buffer_bytes(dev, spots)?;
            let b_points = new_buffer_bytes(dev, points)?;
            let b_tex_descs = new_buffer_bytes(dev, tex_descs)?;
            let b_texels = new_buffer_bytes(dev, texels)?;
            let b_hdri = new_buffer_bytes(dev, hdri_pixels)?;
            let b_tlas_nodes = new_buffer_bytes(dev, tlas_nodes)?;
            let b_tlas_insts = new_buffer_bytes(dev, tlas_insts)?;
            let b_hdr = new_buffer_empty(dev, out_bytes)?;
            let b_alb = new_buffer_empty(dev, out_bytes)?;
            let b_nrm = new_buffer_empty(dev, out_bytes)?;

            let cmd = msg0(ctx.queue, "commandBuffer");
            if cmd.is_null() {
                return Err("Metal failed to create commandBuffer".into());
            }

            let enc = msg0(cmd, "computeCommandEncoder");
            msg1_void_id(enc, "setComputePipelineState:", ctx.pso_trace);
            set_buffer(enc, b_nodes, 0, 0);
            set_buffer(enc, b_tris, 0, 1);
            set_buffer(enc, b_mats, 0, 2);
            set_buffer(enc, b_areas, 0, 3);
            set_buffer(enc, b_spots, 0, 4);
            set_buffer(enc, b_points, 0, 5);
            set_bytes(enc, &params, 6);
            set_buffer(enc, b_hdr, 0, 7);
            set_buffer(enc, b_alb, 0, 8);
            set_buffer(enc, b_nrm, 0, 9);
            set_buffer(enc, b_tex_descs, 0, 10);
            set_buffer(enc, b_texels, 0, 11);
            set_buffer(enc, b_hdri, 0, 12);
            set_buffer(enc, b_tlas_nodes, 0, 13);
            set_buffer(enc, b_tlas_insts, 0, 14);
            let grid = MTLSize {
                width: params.width as usize,
                height: params.y_count as usize,
                depth: 1,
            };
            dispatch_threads(enc, grid, safe_tg(ctx.pso_trace, 8, 8));
            msg0_void(enc, "endEncoding");

            msg0_void(cmd, "commit");
            msg0_void(cmd, "waitUntilCompleted");

            let status = msg0_usize(cmd, "status");
            let out = if status == 5 {
                Err(format!("Metal trace band failed on {}: {}", ctx.name, nserror_desc(msg0(cmd, "error"))))
            } else {
                let p_hdr = msg0(b_hdr, "contents") as *const [f32; 4];
                let p_alb = msg0(b_alb, "contents") as *const [f32; 4];
                let p_nrm = msg0(b_nrm, "contents") as *const [f32; 4];
                Ok((
                    std::slice::from_raw_parts(p_hdr, px_count).to_vec(),
                    std::slice::from_raw_parts(p_alb, px_count).to_vec(),
                    std::slice::from_raw_parts(p_nrm, px_count).to_vec(),
                ))
            };

            for b in [
                b_nodes, b_tris, b_mats, b_areas, b_spots, b_points, b_tex_descs, b_texels, b_hdri,
                b_tlas_nodes, b_tlas_insts, b_hdr, b_alb, b_nrm,
            ] {
                if !b.is_null() {
                    msg0_void(b, "release");
                }
            }
            out
        })();
        objc_autoreleasePoolPop(pool);
        res
    }
}
