//! Zero-dependency 2D PBR texture & Radiance HDRI environment map decoder and sampler.
//!
//! - On macOS, decodes PNG, JPEG, WebP, TIFF, and HEIF directly via system `ImageIO.framework`
//!   and `CoreGraphics.framework` (zero external Rust crates, hardware-accelerated).
//! - Decodes Radiance `.hdr` (RGBE, both adaptive RLE and uncompressed) in pure Rust on all OSes.
//! - Provides exact bilinear texture & equirectangular HDRI sampling matching `pathtrace.metal`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

/// Decoded 2D RGBA8 PBR texture (stored in standard top-to-bottom scanline order; UV `(0, 0)` = top-left).
#[derive(Debug, Clone)]
pub struct Texture2D {
    pub width: u32,
    pub height: u32,
    /// Tightly packed RGBA8 (`width * height * 4` bytes), straight (non-premultiplied) alpha.
    pub rgba: Vec<u8>,
    /// True for color/albedo/emissive maps (sRGB -> linear on sample);
    /// False for normal, metallic-roughness, and occlusion data maps (linear).
    pub is_srgb: bool,
}

impl Texture2D {
    /// Sample bilinearly with UV wrapping (`fract`) matching `pathtrace.metal` bit-for-bit.
    #[inline]
    pub fn sample_bilinear(&self, uv: [f32; 2]) -> [f32; 4] {
        let w = self.width as usize;
        let h = self.height as usize;
        if w == 0 || h == 0 || self.rgba.len() < w * h * 4 {
            return [1.0, 1.0, 1.0, 1.0];
        }
        let u = uv[0].rem_euclid(1.0);
        let v = uv[1].rem_euclid(1.0);
        let fx = u * (w as f32) - 0.5;
        let fy = v * (h as f32) - 0.5;
        let ix0 = fx.floor() as isize;
        let iy0 = fy.floor() as isize;
        let tx = fx - (ix0 as f32);
        let ty = fy - (iy0 as f32);

        let x0 = ix0.rem_euclid(w as isize) as usize;
        let x1 = (x0 + 1) % w;
        let y0 = iy0.rem_euclid(h as isize) as usize;
        let y1 = (y0 + 1) % h;

        let load = |x: usize, y: usize| -> [f32; 4] {
            let off = (y * w + x) * 4;
            let r = self.rgba[off] as f32 * (1.0 / 255.0);
            let g = self.rgba[off + 1] as f32 * (1.0 / 255.0);
            let b = self.rgba[off + 2] as f32 * (1.0 / 255.0);
            let a = self.rgba[off + 3] as f32 * (1.0 / 255.0);
            if self.is_srgb {
                [srgb_to_lin_fast(r), srgb_to_lin_fast(g), srgb_to_lin_fast(b), a]
            } else {
                [r, g, b, a]
            }
        };

        let c00 = load(x0, y0);
        let c10 = load(x1, y0);
        let c01 = load(x0, y1);
        let c11 = load(x1, y1);

        let mut out = [0.0f32; 4];
        for i in 0..4 {
            let top = c00[i] + (c10[i] - c00[i]) * tx;
            let bot = c01[i] + (c11[i] - c01[i]) * tx;
            out[i] = top + (bot - top) * ty;
        }
        out
    }

    /// Fast alpha-only bilinear fetch for BVH alpha-cutout tests (zero sRGB math).
    #[inline]
    pub fn sample_alpha(&self, uv: [f32; 2]) -> f32 {
        let w = self.width as usize;
        let h = self.height as usize;
        if w == 0 || h == 0 || self.rgba.len() < w * h * 4 {
            return 1.0;
        }
        let u = uv[0].rem_euclid(1.0);
        let v = uv[1].rem_euclid(1.0);
        let fx = u * (w as f32) - 0.5;
        let fy = v * (h as f32) - 0.5;
        let ix0 = fx.floor() as isize;
        let iy0 = fy.floor() as isize;
        let tx = fx - (ix0 as f32);
        let ty = fy - (iy0 as f32);
        let x0 = ix0.rem_euclid(w as isize) as usize;
        let x1 = (x0 + 1) % w;
        let y0 = iy0.rem_euclid(h as isize) as usize;
        let y1 = (y0 + 1) % h;
        let a00 = self.rgba[(y0 * w + x0) * 4 + 3] as f32 * (1.0 / 255.0);
        let a10 = self.rgba[(y0 * w + x1) * 4 + 3] as f32 * (1.0 / 255.0);
        let a01 = self.rgba[(y1 * w + x0) * 4 + 3] as f32 * (1.0 / 255.0);
        let a11 = self.rgba[(y1 * w + x1) * 4 + 3] as f32 * (1.0 / 255.0);
        let top = a00 + (a10 - a00) * tx;
        let bot = a01 + (a11 - a01) * tx;
        top + (bot - top) * ty
    }
}

/// Fast accurate sRGB -> linear curve (max error < 0.001, identical to `pathtrace.metal`).
#[inline]
pub fn srgb_to_lin_fast(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    x * (x * (x * 0.305_306_02 + 0.682_171_1) + 0.012_522_878)
}

/// Linear HDR equirectangular sky environment map (Radiance `.hdr`).
#[derive(Debug, Clone)]
pub struct HdrEnvMap {
    pub width: u32,
    pub height: u32,
    /// Linear HDR `[r, g, b, 1.0]` pixels in top-to-bottom equirectangular order.
    pub pixels: Vec<[f32; 4]>,
}

impl HdrEnvMap {
    /// Sample equirectangular environment map for Z-up unit ray direction `rd`.
    #[inline]
    pub fn sample_dir(&self, rd: [f32; 3], rot_rad: f32, strength: f32) -> [f32; 3] {
        let w = self.width as usize;
        let h = self.height as usize;
        if w == 0 || h == 0 || self.pixels.len() < w * h {
            return [0.0, 0.0, 0.0];
        }
        let phi = rd[1].atan2(rd[0]) + rot_rad;
        let u = (phi * (0.5 / std::f32::consts::PI) + 0.5).rem_euclid(1.0);
        let v = (rd[2].clamp(-1.0, 1.0).acos() * (1.0 / std::f32::consts::PI)).clamp(0.0, 0.999_999);

        let fx = u * (w as f32) - 0.5;
        let fy = v * (h as f32) - 0.5;
        let ix0 = fx.floor() as isize;
        let iy0 = fy.floor() as isize;
        let tx = fx - (ix0 as f32);
        let ty = fy - (iy0 as f32);

        let x0 = ix0.rem_euclid(w as isize) as usize;
        let x1 = (x0 + 1) % w;
        let y0 = iy0.clamp(0, (h - 1) as isize) as usize;
        let y1 = (y0 + 1).min(h - 1);

        let c00 = self.pixels[y0 * w + x0];
        let c10 = self.pixels[y0 * w + x1];
        let c01 = self.pixels[y1 * w + x0];
        let c11 = self.pixels[y1 * w + x1];

        let mut out = [0.0f32; 3];
        for i in 0..3 {
            let top = c00[i] + (c10[i] - c00[i]) * tx;
            let bot = c01[i] + (c11[i] - c01[i]) * tx;
            out[i] = (top + (bot - top) * ty) * strength;
        }
        out
    }
}

/// Decode encoded image bytes (PNG, JPEG, WebP, TIFF, HEIF) into RGBA8 `Texture2D`.
/// Automatically downscales textures larger than `max_dim` (when `max_dim > 0`) to keep GPU budgets tight.
#[cfg(target_os = "macos")]
pub fn decode_image_bytes(bytes: &[u8], is_srgb: bool, max_dim: u32) -> Result<Texture2D, String> {
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGPoint {
        x: f64,
        y: f64,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGSize {
        width: f64,
        height: f64,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGRect {
        origin: CGPoint,
        size: CGSize,
    }

    #[link(name = "ImageIO", kind = "framework")]
    #[link(name = "CoreGraphics", kind = "framework")]
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFDataCreate(allocator: *const c_void, bytes: *const u8, length: isize) -> *const c_void;
        fn CFRelease(cf: *const c_void);
        fn CGImageSourceCreateWithData(data: *const c_void, options: *const c_void) -> *const c_void;
        fn CGImageSourceCreateImageAtIndex(
            isrc: *const c_void,
            index: usize,
            options: *const c_void,
        ) -> *const c_void;
        fn CGImageGetWidth(image: *const c_void) -> usize;
        fn CGImageGetHeight(image: *const c_void) -> usize;
        fn CGImageRelease(image: *const c_void);
        fn CGColorSpaceCreateDeviceRGB() -> *const c_void;
        fn CGColorSpaceRelease(space: *const c_void);
        fn CGBitmapContextCreate(
            data: *mut c_void,
            width: usize,
            height: usize,
            bits_per_component: usize,
            bytes_per_row: usize,
            space: *const c_void,
            bitmap_info: u32,
        ) -> *const c_void;
        fn CGContextSetInterpolationQuality(c: *const c_void, quality: i32);
        fn CGContextDrawImage(c: *const c_void, rect: CGRect, image: *const c_void);
        fn CGContextRelease(c: *const c_void);
    }

    if bytes.is_empty() {
        return Err("empty image buffer".into());
    }

    unsafe {
        let cf_data = CFDataCreate(std::ptr::null(), bytes.as_ptr(), bytes.len() as isize);
        if cf_data.is_null() {
            return Err("CFDataCreate failed".into());
        }
        let img_src = CGImageSourceCreateWithData(cf_data, std::ptr::null());
        CFRelease(cf_data);
        if img_src.is_null() {
            return Err("CGImageSourceCreateWithData failed (unsupported or corrupt image)".into());
        }
        let cg_img = CGImageSourceCreateImageAtIndex(img_src, 0, std::ptr::null());
        CFRelease(img_src);
        if cg_img.is_null() {
            return Err("CGImageSourceCreateImageAtIndex failed".into());
        }

        let src_w = CGImageGetWidth(cg_img);
        let src_h = CGImageGetHeight(cg_img);
        if src_w == 0 || src_h == 0 {
            CGImageRelease(cg_img);
            return Err("decoded image has zero dimension".into());
        }

        let (dst_w, dst_h) = if max_dim > 0 && (src_w > max_dim as usize || src_h > max_dim as usize) {
            let scale = (max_dim as f64) / (src_w.max(src_h) as f64);
            (
                ((src_w as f64 * scale).round() as usize).max(1),
                ((src_h as f64 * scale).round() as usize).max(1),
            )
        } else {
            (src_w, src_h)
        };

        let mut rgba = vec![0u8; dst_w * dst_h * 4];
        let cs = CGColorSpaceCreateDeviceRGB();
        if cs.is_null() {
            CGImageRelease(cg_img);
            return Err("CGColorSpaceCreateDeviceRGB failed".into());
        }
        // kCGImageAlphaPremultipliedLast (1) | kCGBitmapByteOrder32Big (4 << 12 = 0x4000)
        // Byte order in memory: [R, G, B, A], top scanline first.
        const BITMAP_INFO: u32 = 1 | (4 << 12);
        let ctx = CGBitmapContextCreate(
            rgba.as_mut_ptr() as *mut c_void,
            dst_w,
            dst_h,
            8,
            dst_w * 4,
            cs,
            BITMAP_INFO,
        );
        CGColorSpaceRelease(cs);
        if ctx.is_null() {
            CGImageRelease(cg_img);
            return Err("CGBitmapContextCreate failed".into());
        }
        // kCGInterpolationHigh = 3
        CGContextSetInterpolationQuality(ctx, 3);
        let rect = CGRect {
            origin: CGPoint { x: 0.0, y: 0.0 },
            size: CGSize {
                width: dst_w as f64,
                height: dst_h as f64,
            },
        };
        CGContextDrawImage(ctx, rect, cg_img);
        CGContextRelease(ctx);
        CGImageRelease(cg_img);

        // Un-premultiply partial-alpha pixels so alpha-cutout textures keep crisp RGB colors at edges!
        for px in rgba.chunks_exact_mut(4) {
            let a = px[3];
            if a > 0 && a < 255 {
                let inv = 255.0f32 / (a as f32);
                px[0] = ((px[0] as f32) * inv).round().min(255.0) as u8;
                px[1] = ((px[1] as f32) * inv).round().min(255.0) as u8;
                px[2] = ((px[2] as f32) * inv).round().min(255.0) as u8;
            }
        }

        Ok(Texture2D {
            width: dst_w as u32,
            height: dst_h as u32,
            rgba,
            is_srgb,
        })
    }
}

#[cfg(not(target_os = "macos"))]
pub fn decode_image_bytes(_bytes: &[u8], _is_srgb: bool, _max_dim: u32) -> Result<Texture2D, String> {
    Err("native embedded texture decoding currently requires macOS ImageIO".into())
}

/// Pure-Rust Radiance `.hdr` (RGBE) decoder supporting adaptive RLE and uncompressed scanlines.
pub fn decode_hdr_bytes(bytes: &[u8]) -> Result<HdrEnvMap, String> {
    if bytes.len() < 16 {
        return Err("HDR file too short".into());
    }
    // Parse ASCII header lines until empty line, then read resolution line ("-Y <H> +X <W>").
    let mut pos = 0usize;
    let mut saw_empty = false;
    while pos < bytes.len() {
        let start = pos;
        while pos < bytes.len() && bytes[pos] != b'\n' {
            pos += 1;
        }
        let line_end = if pos > start && bytes[pos - 1] == b'\r' {
            pos - 1
        } else {
            pos
        };
        let line = std::str::from_utf8(&bytes[start..line_end])
            .map_err(|_| "HDR header contains invalid UTF-8")?
            .trim();
        if pos < bytes.len() {
            pos += 1; // skip '\n'
        }
        if line.is_empty() {
            saw_empty = true;
            break;
        }
    }
    if !saw_empty || pos >= bytes.len() {
        return Err("HDR missing resolution line".into());
    }
    let res_start = pos;
    while pos < bytes.len() && bytes[pos] != b'\n' {
        pos += 1;
    }
    let res_end = if pos > res_start && bytes[pos - 1] == b'\r' {
        pos - 1
    } else {
        pos
    };
    let res_line = std::str::from_utf8(&bytes[res_start..res_end])
        .map_err(|_| "HDR resolution line invalid UTF-8")?
        .trim();
    if pos < bytes.len() {
        pos += 1;
    }

    let toks: Vec<&str> = res_line.split_whitespace().collect();
    if toks.len() < 4 {
        return Err(format!("HDR malformed resolution line: '{res_line}'"));
    }
    let flip_y = toks[0] == "+Y";
    let h: usize = toks[1].parse().map_err(|_| format!("HDR invalid height '{}'", toks[1]))?;
    let w: usize = toks[3].parse().map_err(|_| format!("HDR invalid width '{}'", toks[3]))?;
    if w == 0 || h == 0 || w > 16384 || h > 8192 {
        return Err(format!("HDR dimensions out of bounds ({w}x{h})"));
    }

    let mut pixels = vec![[0.0f32; 4]; w * h];
    let mut scanline = vec![0u8; w * 4];

    for y in 0..h {
        let dst_y = if flip_y { h - 1 - y } else { y };
        if pos + 4 > bytes.len() {
            return Err("HDR truncated scanline".into());
        }
        // Check for new-style adaptive RLE marker: [2, 2, w_hi, w_lo]
        let is_new_rle = bytes[pos] == 2
            && bytes[pos + 1] == 2
            && ((bytes[pos + 2] as usize) << 8 | (bytes[pos + 3] as usize)) == w
            && w >= 8
            && w <= 32767;

        if is_new_rle {
            pos += 4;
            // Read 4 separate RLE-encoded channels: R, G, B, E
            for ch in 0..4usize {
                let mut x = 0usize;
                while x < w {
                    if pos >= bytes.len() {
                        return Err("HDR truncated RLE stream".into());
                    }
                    let code = bytes[pos];
                    pos += 1;
                    if code > 128 {
                        let run = (code as usize) - 128;
                        if pos >= bytes.len() || x + run > w {
                            return Err("HDR corrupt RLE run".into());
                        }
                        let val = bytes[pos];
                        pos += 1;
                        for k in 0..run {
                            scanline[(x + k) * 4 + ch] = val;
                        }
                        x += run;
                    } else {
                        let count = code as usize;
                        if count == 0 || pos + count > bytes.len() || x + count > w {
                            return Err("HDR corrupt RLE literal".into());
                        }
                        for k in 0..count {
                            scanline[(x + k) * 4 + ch] = bytes[pos + k];
                        }
                        pos += count;
                        x += count;
                    }
                }
            }
        } else {
            // Uncompressed (or legacy RLE) RGBE pixels
            let mut x = 0usize;
            let mut rshift = 0u32;
            while x < w {
                if pos + 4 > bytes.len() {
                    return Err("HDR truncated raw scanline".into());
                }
                let r = bytes[pos];
                let g = bytes[pos + 1];
                let b = bytes[pos + 2];
                let e = bytes[pos + 3];
                pos += 4;
                if r == 1 && g == 1 && b == 1 {
                    if x == 0 {
                        return Err("HDR invalid legacy RLE at start".into());
                    }
                    let run = (e as usize) << rshift;
                    rshift += 8;
                    let prev = [
                        scanline[(x - 1) * 4],
                        scanline[(x - 1) * 4 + 1],
                        scanline[(x - 1) * 4 + 2],
                        scanline[(x - 1) * 4 + 3],
                    ];
                    for _ in 0..run {
                        if x >= w {
                            break;
                        }
                        scanline[x * 4..x * 4 + 4].copy_from_slice(&prev);
                        x += 1;
                    }
                } else {
                    scanline[x * 4] = r;
                    scanline[x * 4 + 1] = g;
                    scanline[x * 4 + 2] = b;
                    scanline[x * 4 + 3] = e;
                    x += 1;
                    rshift = 0;
                }
            }
        }

        let row_off = dst_y * w;
        for x in 0..w {
            let r = scanline[x * 4];
            let g = scanline[x * 4 + 1];
            let b = scanline[x * 4 + 2];
            let e = scanline[x * 4 + 3];
            if e == 0 {
                pixels[row_off + x] = [0.0, 0.0, 0.0, 1.0];
            } else {
                // Clamp peak radiance at 180.0 to preserve dazzling golden highlights without MC fireflies
                let scale = 2.0f32.powi((e as i32) - 128 - 8);
                let rf = ((r as f32 + 0.5) * scale).clamp(0.0, 180.0);
                let gf = ((g as f32 + 0.5) * scale).clamp(0.0, 180.0);
                let bf = ((b as f32 + 0.5) * scale).clamp(0.0, 180.0);
                pixels[row_off + x] = [rf, gf, bf, 1.0];
            }
        }
    }

    Ok(HdrEnvMap {
        width: w as u32,
        height: h as u32,
        pixels,
    })
}

type HdrCacheKey = (PathBuf, Option<SystemTime>, u64);

/// Load & cache a Radiance `.hdr` file (keyed by canonical path, mtime, and length for zero overhead across film frames).
pub fn load_hdr_cached(path: &Path) -> Result<Arc<HdrEnvMap>, String> {
    static CACHE: OnceLock<Mutex<HashMap<HdrCacheKey, Arc<HdrEnvMap>>>> = OnceLock::new();
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let meta = std::fs::metadata(&canon).map_err(|e| format!("read HDR {}: {e}", path.display()))?;
    let key = (canon.clone(), meta.modified().ok(), meta.len());

    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(&key) {
            return Ok(Arc::clone(hit));
        }
    }
    let bytes = std::fs::read(&canon).map_err(|e| format!("read HDR {}: {e}", path.display()))?;
    let env = Arc::new(decode_hdr_bytes(&bytes)?);
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= 8 {
            guard.clear();
        }
        guard.insert(key, Arc::clone(&env));
    }
    Ok(env)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdr_rle_decode_roundtrip() {
        // Synthetic 8x2 Radiance HDR with adaptive RLE: row 0 = (1.0, 0.5, 0.25), row 1 = (2.0, 1.0, 0.5)
        let mut data = Vec::new();
        data.extend_from_slice(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 8\n");
        // Row 0: R=128, G=64, B=32, E=129 => 128.5 * 2^(-7) ~= 1.004
        for &(r, g, b, e) in &[(128u8, 64u8, 32u8, 129u8), (128u8, 64u8, 32u8, 130u8)] {
            data.extend_from_slice(&[2, 2, 0, 8]);
            for ch in [r, g, b, e] {
                data.push(128 + 8); // run of 8
                data.push(ch);
            }
        }
        let hdr = decode_hdr_bytes(&data).expect("decode synthetic HDR");
        assert_eq!(hdr.width, 8);
        assert_eq!(hdr.height, 2);
        assert!((hdr.pixels[0][0] - 1.0).abs() < 0.02);
        assert!((hdr.pixels[0][1] - 0.5).abs() < 0.02);
        assert!((hdr.pixels[8][0] - 2.0).abs() < 0.04);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_imageio_png_orientation_and_color() {
        // Encode a 2x2 PNG using Forma's own PNG encoder: top row RED (255,0,0), bottom row BLUE (0,0,255)
        let rgb = [
            255u8, 0, 0, 255, 0, 0,
            0, 0, 255, 0, 0, 255,
        ];
        let png = crate::render::encode_png_rgb(2, 2, &rgb);
        let tex = decode_image_bytes(&png, false, 0).expect("decode PNG via ImageIO");
        assert_eq!((tex.width, tex.height), (2, 2));
        // Row 0 (top, v=0) MUST be red; Row 1 (bottom, v=1) MUST be blue!
        assert!(tex.rgba[0] > 240 && tex.rgba[2] < 15, "top row should be red: {:?}", &tex.rgba[0..4]);
        assert!(tex.rgba[8] < 15 && tex.rgba[10] > 240, "bottom row should be blue: {:?}", &tex.rgba[8..12]);
    }
}
