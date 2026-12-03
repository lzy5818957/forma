//! Cinema post-processing pipeline in pure, zero-dependency Rust:
//! - Edge-preserving Joint-Bilateral A-Trous Wavelet G-Buffer denoiser
//! - Rotatable 4-point Diamond Starlight Glare (Streaks) & Separable Gaussian Bloom
//! - Troy Sobotka AgX Filmic Tonemapping (Medium-High Contrast Luxury Look)
//! - Crisp anti-aliased SDF vector typography overlays & HUD badges
//! - Luminous platinum laser-scan breakdown wipe compositor

use crate::studio::{PostConfig, TitleOverlay};

#[inline]
fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

#[inline]
fn srgb_encode(v: f32) -> u8 {
    let x = v.clamp(0.0, 1.0);
    let s = if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Edge-preserving 4-pass Joint-Bilateral A-Trous Wavelet Denoiser guided by Albedo, Normal & Depth.
/// Preserves bright chrome specular spikes (high-luminance features) while smoothing diffuse/rough noise.
pub fn denoise_atrous(
    hdr: &[[f32; 3]],
    albedo: &[[f32; 3]],
    normal: &[[f32; 3]],
    depth: &[f32],
    w: usize,
    h: usize,
) -> Vec<[f32; 3]> {
    let n = w * h;
    let mut cur = hdr.to_vec();
    let mut next = vec![[0.0f32; 3]; n];
    const KERN: [f32; 3] = [1.0, 2.0 / 3.0, 1.0 / 6.0];
    let steps = [1isize, 2, 4, 8];

    for (iter, &step) in steps.iter().enumerate() {
        let c_phi = 0.55 / (1.0 + iter as f32 * 0.55);
        let n_phi = 0.08f32;
        let a_phi = 0.14f32;
        for y in 0..h {
            for x in 0..w {
                let pi = y * w + x;
                let c0 = cur[pi];
                let d0 = depth[pi];
                // Preserve crisp background & blazing chrome specular glints untouched
                if !d0.is_finite() || luma(c0) > 6.5 {
                    next[pi] = c0;
                    continue;
                }
                let n0 = normal[pi];
                let a0 = albedo[pi];
                let l0 = luma(c0);
                let mut sum = [0.0f32; 3];
                let mut w_sum = 0.0f32;

                for ky in -2isize..=2 {
                    let sy = y as isize + ky * step;
                    if sy < 0 || sy >= h as isize {
                        continue;
                    }
                    let wy = KERN[ky.unsigned_abs()];
                    for kx in -2isize..=2 {
                        let sx = x as isize + kx * step;
                        if sx < 0 || sx >= w as isize {
                            continue;
                        }
                        let qi = sy as usize * w + sx as usize;
                        let dq = depth[qi];
                        if !dq.is_finite() {
                            continue;
                        }
                        // Depth stop (relative to depth so macro & wide shots both stay sharp)
                        let dd = (d0 - dq).abs() / (d0.abs() * 0.06 + 1e-4);
                        if dd > 3.5 {
                            continue;
                        }
                        // Normal stop
                        let nq = normal[qi];
                        let nd = (n0[0] - nq[0]).powi(2) + (n0[1] - nq[1]).powi(2) + (n0[2] - nq[2]).powi(2);
                        let w_n = (-nd / n_phi).exp();
                        // Albedo stop
                        let aq = albedo[qi];
                        let ad = (a0[0] - aq[0]).powi(2) + (a0[1] - aq[1]).powi(2) + (a0[2] - aq[2]).powi(2);
                        let w_a = (-ad / a_phi).exp();
                        // Luminance-adaptive color stop (protects razor highlights & shadows!)
                        let cq = cur[qi];
                        let lq = luma(cq);
                        let dc = (c0[0] - cq[0]).powi(2) + (c0[1] - cq[1]).powi(2) + (c0[2] - cq[2]).powi(2);
                        let l_scale = (l0.max(lq) + 0.12).powi(2);
                        let w_c = (-dc / (c_phi * l_scale + 1e-5)).exp();
                        let w_d = (-dd * dd * 0.5).exp();

                        let wt = wy * KERN[kx.unsigned_abs()] * w_n * w_a * w_c * w_d;
                        sum[0] += cq[0] * wt;
                        sum[1] += cq[1] * wt;
                        sum[2] += cq[2] * wt;
                        w_sum += wt;
                    }
                }
                if w_sum > 1e-6 {
                    let inv = 1.0 / w_sum;
                    next[pi] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
                } else {
                    next[pi] = c0;
                }
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}

/// Bilinear fetch helper for silky anti-aliased directional streak sampling.
#[inline]
fn sample_bilinear(buf: &[[f32; 3]], w: usize, h: usize, fx: f32, fy: f32) -> [f32; 3] {
    if fx < 0.0 || fy < 0.0 || fx > (w - 1) as f32 || fy > (h - 1) as f32 {
        return [0.0; 3];
    }
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let c00 = buf[y0 * w + x0];
    let c10 = buf[y0 * w + x1];
    let c01 = buf[y1 * w + x0];
    let c11 = buf[y1 * w + x1];
    let mut out = [0.0f32; 3];
    for ch in 0..3 {
        let top = c00[ch] * (1.0 - tx) + c10[ch] * tx;
        let bot = c01[ch] * (1.0 - tx) + c11[ch] * tx;
        out[ch] = top * (1.0 - ty) + bot * ty;
    }
    out
}

/// Kawase (2004) / Blender-style iterative normalized multi-point diamond starlight glare.
/// Produces silky, razor-thin, anti-aliased starlight rays on pinpoint chrome specular glints
/// without ever turning broad reflections into blocky X-bands!
fn add_starlight_streaks(hdr: &mut [[f32; 3]], w: usize, h: usize, cfg: &PostConfig) {
    if cfg.streaks_strength <= 1e-4 || cfg.streaks_count == 0 {
        return;
    }
    // Downsample 2x for fast, silky-smooth cinema streaks
    let dw = (w / 2).max(1);
    let dh = (h / 2).max(1);
    let dn = dw * dh;
    let thresh = cfg.streaks_threshold.max(0.5);

    // Extract high-contrast specular highlights (suppress flat wide slabs using local high-pass weighting!)
    let mut src_peaks = vec![[0.0f32; 3]; dn];
    let mut has_any = false;
    for dy in 0..dh {
        let sy = (dy * 2).min(h - 1);
        for dx in 0..dw {
            let sx = (dx * 2).min(w - 1);
            let c = hdr[sy * w + sx];
            let l = luma(c);
            if l > thresh {
                // Soft-knee excess capped so huge flat reflections stay delicate while glints sparkle
                let excess = ((l - thresh) / (l + 1.5)).min(1.0);
                let val = (l - thresh).min(8.0) * excess / l.max(1e-5);
                src_peaks[dy * dw + dx] = [c[0] * val, c[1] * val, c[2] * val];
                has_any = true;
            }
        }
    }
    if !has_any {
        return;
    }

    let rays = cfg.streaks_count.clamp(2, 8);
    let base_ang = cfg.streaks_angle_deg.to_radians();
    let mut acc = vec![[0.0f32; 3]; dn];
    let mut ping = vec![[0.0f32; 3]; dn];
    let mut pong = vec![[0.0f32; 3]; dn];
    let fade = 0.87f32;

    for r in 0..rays {
        let ang = base_ang + (r as f32) * std::f32::consts::TAU / (rays as f32);
        let dir_x = ang.cos();
        let dir_y = ang.sin();
        ping.copy_from_slice(&src_peaks);

        // 3 Kawase iterative 4-tap streak passes (effective span = 64 half-res px = 128 full-res px)
        for pass in 0..3u32 {
            let step = (4u32.pow(pass)) as f32;
            let w0 = 1.0f32;
            let w1 = fade.powf(step);
            let w2 = fade.powf(step * 2.0);
            let w3 = fade.powf(step * 3.0);
            let inv_norm = 1.0 / (w0 + w1 + w2 + w3);
            for y in 0..dh {
                let fy = y as f32;
                for x in 0..dw {
                    let fx = x as f32;
                    let c0 = ping[y * dw + x];
                    let c1 = sample_bilinear(&ping, dw, dh, fx + dir_x * step, fy + dir_y * step);
                    let c2 = sample_bilinear(&ping, dw, dh, fx + dir_x * (step * 2.0), fy + dir_y * (step * 2.0));
                    let c3 = sample_bilinear(&ping, dw, dh, fx + dir_x * (step * 3.0), fy + dir_y * (step * 3.0));
                    // Subtle prismatic tint on outer streak tips
                    pong[y * dw + x] = [
                        (c0[0] * w0 + c1[0] * w1 + c2[0] * w2 * 0.96 + c3[0] * w3 * 0.90) * inv_norm,
                        (c0[1] * w0 + c1[1] * w1 + c2[1] * w2 + c3[1] * w3) * inv_norm,
                        (c0[2] * w0 + c1[2] * w1 + c2[2] * w2 * 1.05 + c3[2] * w3 * 1.12) * inv_norm,
                    ];
                }
            }
            std::mem::swap(&mut ping, &mut pong);
        }
        for i in 0..dn {
            acc[i][0] += ping[i][0];
            acc[i][1] += ping[i][1];
            acc[i][2] += ping[i][2];
        }
    }

    // Bilinear upsample + subtle additive diamond glint into HDR framebuffer
    let gain = cfg.streaks_strength * (1.2 / rays as f32);
    for y in 0..h {
        let fy = (y as f32 + 0.5) * 0.5 - 0.5;
        let fy_c = fy.clamp(0.0, (dh - 1) as f32);
        for x in 0..w {
            let fx = (x as f32 + 0.5) * 0.5 - 0.5;
            let fx_c = fx.clamp(0.0, (dw - 1) as f32);
            let s = sample_bilinear(&acc, dw, dh, fx_c, fy_c);
            let idx = y * w + x;
            hdr[idx][0] += s[0] * gain;
            hdr[idx][1] += s[1] * gain;
            hdr[idx][2] += s[2] * gain;
        }
    }
}

/// Fast separable Gaussian bloom halation on linear HDR highlights.
fn add_bloom(hdr: &mut [[f32; 3]], w: usize, h: usize, cfg: &PostConfig) {
    if cfg.bloom_strength <= 1e-4 {
        return;
    }
    // Downsample 2x for fast wide cinema halation
    let dw = (w / 2).max(1);
    let dh = (h / 2).max(1);
    let thresh = cfg.bloom_threshold.max(0.1);
    let mut buf = vec![[0.0f32; 3]; dw * dh];

    for dy in 0..dh {
        let sy = (dy * 2).min(h - 1);
        for dx in 0..dw {
            let sx = (dx * 2).min(w - 1);
            let c = hdr[sy * w + sx];
            let l = luma(c);
            if l > thresh {
                let soft = ((l - thresh) / (l + 0.5)).min(1.0);
                let cap = l.min(18.0) / l.max(1e-5);
                buf[dy * dw + dx] = [c[0] * soft * cap, c[1] * soft * cap, c[2] * soft * cap];
            }
        }
    }

    let scale_px = (cfg.bloom_radius * (w as f32 / 1920.0) * 0.5).clamp(2.0, 28.0);
    let rad = (scale_px * 2.2).ceil() as isize;
    let sigma2 = 2.0 * scale_px * scale_px;
    let mut weights = Vec::with_capacity((rad * 2 + 1) as usize);
    let mut w_tot = 0.0f32;
    for k in -rad..=rad {
        let wt = (-(k * k) as f32 / sigma2).exp();
        weights.push(wt);
        w_tot += wt;
    }
    for wt in &mut weights {
        *wt /= w_tot;
    }

    let mut tmp = vec![[0.0f32; 3]; dw * dh];
    // Horizontal pass
    for y in 0..dh {
        let row = y * dw;
        for x in 0..dw {
            let mut s = [0.0f32; 3];
            for k in -rad..=rad {
                let sx = (x as isize + k).clamp(0, dw as isize - 1) as usize;
                let wt = weights[(k + rad) as usize];
                let c = buf[row + sx];
                s[0] += c[0] * wt;
                s[1] += c[1] * wt;
                s[2] += c[2] * wt;
            }
            tmp[row + x] = s;
        }
    }
    // Vertical pass
    for y in 0..dh {
        for x in 0..dw {
            let mut s = [0.0f32; 3];
            for k in -rad..=rad {
                let sy = (y as isize + k).clamp(0, dh as isize - 1) as usize;
                let wt = weights[(k + rad) as usize];
                let c = tmp[sy * dw + x];
                s[0] += c[0] * wt;
                s[1] += c[1] * wt;
                s[2] += c[2] * wt;
            }
            buf[y * dw + x] = s;
        }
    }

    // Bilinear upsample + additive blend into HDR buffer
    let gain = cfg.bloom_strength;
    for y in 0..h {
        let fy = (y as f32 + 0.5) * 0.5 - 0.5;
        let y0 = fy.floor().clamp(0.0, (dh - 1) as f32) as usize;
        let y1 = (y0 + 1).min(dh - 1);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);
        for x in 0..w {
            let fx = (x as f32 + 0.5) * 0.5 - 0.5;
            let x0 = fx.floor().clamp(0.0, (dw - 1) as f32) as usize;
            let x1 = (x0 + 1).min(dw - 1);
            let tx = (fx - x0 as f32).clamp(0.0, 1.0);
            let c00 = buf[y0 * dw + x0];
            let c10 = buf[y0 * dw + x1];
            let c01 = buf[y1 * dw + x0];
            let c11 = buf[y1 * dw + x1];
            for ch in 0..3 {
                let top = c00[ch] * (1.0 - tx) + c10[ch] * tx;
                let bot = c01[ch] * (1.0 - tx) + c11[ch] * tx;
                hdr[y * w + x][ch] += (top * (1.0 - ty) + bot * ty) * gain;
            }
        }
    }
}

/// Troy Sobotka AgX Filmic Tonemapping with punchy luxury contrast look.
#[inline]
pub fn agx_tonemap(lin: [f32; 3], exposure_mul: f32, contrast: f32) -> [f32; 3] {
    let r = (lin[0] * exposure_mul).max(0.0);
    let g = (lin[1] * exposure_mul).max(0.0);
    let b = (lin[2] * exposure_mul).max(0.0);

    // AgX inset matrix (sRGB linear -> AgX working space)
    let mut x = [
        0.842479062253094 * r + 0.0784335999999992 * g + 0.0792237451477643 * b,
        0.0423282422610123 * r + 0.878468636469772 * g + 0.0791661274605434 * b,
        0.0423756549057051 * r + 0.0784336 * g + 0.879142973793104 * b,
    ];

    // Log2 encoding over [-12.47393, 4.026069]
    const MIN_EV: f32 = -12.47393;
    const MAX_EV: f32 = 4.026069;
    const INV_RANGE: f32 = 1.0 / (MAX_EV - MIN_EV);
    for v in &mut x {
        let lv = v.max(1e-10).log2().clamp(MIN_EV, MAX_EV);
        let t = (lv - MIN_EV) * INV_RANGE;
        // 6th-order AgX default contrast approximation (Blender 4.x/5.x)
        let t2 = t * t;
        let t4 = t2 * t2;
        *v = 15.5 * t4 * t2
            - 40.14 * t4 * t
            + 31.96 * t4
            - 6.868 * t2 * t
            + 0.4298 * t2
            + 0.1191 * t
            - 0.00232;
    }

    // AgX outset matrix back to linear display space
    let mut out = [
        (1.19687900512017 * x[0] - 0.0980208811401368 * x[1] - 0.0990297440797205 * x[2]).clamp(0.0, 1.0),
        (-0.0528968517574562 * x[0] + 1.15190312990417 * x[1] - 0.0989611768448433 * x[2]).clamp(0.0, 1.0),
        (-0.0529716355144438 * x[0] - 0.0980434501171241 * x[1] + 1.15107367264116 * x[2]).clamp(0.0, 1.0),
    ];

    // Convert AgX display-encoded curve to linear and apply luxury contrast punch
    for v in &mut out {
        let lin_d = v.powf(2.2);
        *v = lin_d.powf(contrast.clamp(0.7, 1.6));
    }
    out
}

/// Complete post-processing pipeline: denoise -> streaks -> bloom -> AgX tonemap -> vignette -> overlays -> sRGB8.
pub fn postprocess_frame(
    hdr_in: &[[f32; 3]],
    albedo: &[[f32; 3]],
    normal: &[[f32; 3]],
    depth: &[f32],
    w: usize,
    h: usize,
    cfg: &PostConfig,
    overlays: &[TitleOverlay],
    fade: f32,
) -> Vec<u8> {
    let mut hdr = if cfg.denoise {
        denoise_atrous(hdr_in, albedo, normal, depth, w, h)
    } else {
        hdr_in.to_vec()
    };

    add_starlight_streaks(&mut hdr, w, h, cfg);
    add_bloom(&mut hdr, w, h, cfg);

    let exp_mul = 2.0f32.powf(cfg.exposure);
    let fade_c = fade.clamp(0.0, 1.0);
    let mut rgb = vec![0u8; w * h * 3];
    let inv_w = 1.0 / (w.max(1) as f32);
    let inv_h = 1.0 / (h.max(1) as f32);

    for y in 0..h {
        let ny = (y as f32 + 0.5) * inv_h * 2.0 - 1.0;
        for x in 0..w {
            let nx = (x as f32 + 0.5) * inv_w * 2.0 - 1.0;
            let mut col = agx_tonemap(hdr[y * w + x], exp_mul, cfg.contrast);
            if cfg.vignette > 1e-4 {
                let r2 = (nx * nx + ny * ny) * 0.5;
                let vig = (1.0 - r2 * cfg.vignette).clamp(0.25, 1.0);
                col[0] *= vig;
                col[1] *= vig;
                col[2] *= vig;
            }
            col[0] *= fade_c;
            col[1] *= fade_c;
            col[2] *= fade_c;
            let idx = (y * w + x) * 3;
            rgb[idx] = srgb_encode(col[0]);
            rgb[idx + 1] = srgb_encode(col[1]);
            rgb[idx + 2] = srgb_encode(col[2]);
        }
    }

    for ov in overlays {
        if ov.alpha > 1e-3 && fade_c > 1e-3 {
            let mut ov_eff = ov.clone();
            ov_eff.alpha *= fade_c;
            draw_title_overlay(&mut rgb, w, h, &ov_eff);
        }
    }

    rgb
}

/// Smoothly composites two sRGB8 frames across a luminous platinum vertical laser scan bar at `scan_x` [0..1].
pub fn compose_laser_wipe(
    left_rgb: &[u8],
    right_rgb: &[u8],
    w: usize,
    h: usize,
    scan_x: f32,
    beam_tint: [f32; 3],
) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 3];
    let inv_w = 1.0 / (w.max(1) as f32);
    for y in 0..h {
        for x in 0..w {
            let xn = (x as f32 + 0.5) * inv_w;
            let mask = ((scan_x - xn) / 0.016 + 0.5).clamp(0.0, 1.0);
            let d = xn - scan_x;
            let glow = (-0.5 * (d / 0.0085).powi(2)).exp() * 1.15;
            let core = (-0.5 * (d / 0.0020).powi(2)).exp() * 1.65;
            let idx = (y * w + x) * 3;
            for c in 0..3 {
                let l = left_rgb[idx + c] as f32 / 255.0;
                let r = right_rgb[idx + c] as f32 / 255.0;
                let base = r * (1.0 - mask) + l * mask;
                let v = (base + (glow + core) * beam_tint[c]).clamp(0.0, 1.0);
                out[idx + c] = (v * 255.0 + 0.5) as u8;
            }
        }
    }
    out
}

// ============================================================================
// Crisp Anti-Aliased SDF Vector Luxury Typography Engine (Zero Font Files!)
// ============================================================================

/// Vector glyph strokes in normalized [0..1] x [0..1] box (y=0 top, y=1 bottom).
fn glyph_strokes(ch: char) -> &'static [(f32, f32, f32, f32)] {
    match ch.to_ascii_uppercase() {
        'A' => &[(0.5, 0.02, 0.06, 0.98), (0.5, 0.02, 0.94, 0.98), (0.22, 0.66, 0.78, 0.66)],
        'B' => &[(0.12, 0.04, 0.12, 0.96), (0.12, 0.04, 0.68, 0.04), (0.68, 0.04, 0.86, 0.22), (0.86, 0.22, 0.68, 0.48), (0.12, 0.48, 0.72, 0.48), (0.72, 0.48, 0.90, 0.72), (0.90, 0.72, 0.70, 0.96), (0.12, 0.96, 0.70, 0.96)],
        'C' => &[(0.88, 0.18, 0.62, 0.04), (0.62, 0.04, 0.28, 0.08), (0.28, 0.08, 0.08, 0.34), (0.08, 0.34, 0.08, 0.66), (0.08, 0.66, 0.28, 0.92), (0.28, 0.92, 0.62, 0.96), (0.62, 0.96, 0.88, 0.82)],
        'D' => &[(0.12, 0.04, 0.12, 0.96), (0.12, 0.04, 0.60, 0.04), (0.60, 0.04, 0.88, 0.26), (0.88, 0.26, 0.88, 0.74), (0.88, 0.74, 0.60, 0.96), (0.12, 0.96, 0.60, 0.96)],
        'E' => &[(0.14, 0.04, 0.14, 0.96), (0.14, 0.04, 0.86, 0.04), (0.14, 0.49, 0.74, 0.49), (0.14, 0.96, 0.86, 0.96)],
        'F' => &[(0.16, 0.04, 0.16, 0.96), (0.16, 0.04, 0.86, 0.04), (0.16, 0.50, 0.72, 0.50)],
        'G' => &[(0.88, 0.18, 0.62, 0.04), (0.62, 0.04, 0.28, 0.08), (0.28, 0.08, 0.08, 0.34), (0.08, 0.34, 0.08, 0.66), (0.08, 0.66, 0.28, 0.92), (0.28, 0.92, 0.66, 0.96), (0.66, 0.96, 0.88, 0.80), (0.88, 0.80, 0.88, 0.54), (0.54, 0.54, 0.88, 0.54)],
        'H' => &[(0.14, 0.04, 0.14, 0.96), (0.86, 0.04, 0.86, 0.96), (0.14, 0.49, 0.86, 0.49)],
        'I' => &[(0.50, 0.04, 0.50, 0.96), (0.30, 0.04, 0.70, 0.04), (0.30, 0.96, 0.70, 0.96)],
        'J' => &[(0.74, 0.04, 0.74, 0.74), (0.74, 0.74, 0.52, 0.96), (0.52, 0.96, 0.24, 0.92), (0.24, 0.92, 0.12, 0.76)],
        'K' => &[(0.14, 0.04, 0.14, 0.96), (0.86, 0.04, 0.16, 0.52), (0.32, 0.42, 0.88, 0.96)],
        'L' => &[(0.16, 0.04, 0.16, 0.96), (0.16, 0.96, 0.86, 0.96)],
        'M' => &[(0.08, 0.96, 0.08, 0.04), (0.08, 0.04, 0.50, 0.62), (0.50, 0.62, 0.92, 0.04), (0.92, 0.04, 0.92, 0.96)],
        'N' => &[(0.14, 0.96, 0.14, 0.04), (0.14, 0.04, 0.86, 0.96), (0.86, 0.96, 0.86, 0.04)],
        'O' => &[(0.50, 0.04, 0.80, 0.14), (0.80, 0.14, 0.92, 0.50), (0.92, 0.50, 0.80, 0.86), (0.80, 0.86, 0.50, 0.96), (0.50, 0.96, 0.20, 0.86), (0.20, 0.86, 0.08, 0.50), (0.08, 0.50, 0.20, 0.14), (0.20, 0.14, 0.50, 0.04)],
        'P' => &[(0.14, 0.04, 0.14, 0.96), (0.14, 0.04, 0.66, 0.04), (0.66, 0.04, 0.88, 0.22), (0.88, 0.22, 0.88, 0.36), (0.88, 0.36, 0.66, 0.54), (0.14, 0.54, 0.66, 0.54)],
        'Q' => &[(0.50, 0.04, 0.80, 0.14), (0.80, 0.14, 0.92, 0.50), (0.92, 0.50, 0.80, 0.86), (0.80, 0.86, 0.50, 0.96), (0.50, 0.96, 0.20, 0.86), (0.20, 0.86, 0.08, 0.50), (0.08, 0.50, 0.20, 0.14), (0.20, 0.14, 0.50, 0.04), (0.62, 0.72, 0.94, 0.98)],
        'R' => &[(0.14, 0.04, 0.14, 0.96), (0.14, 0.04, 0.66, 0.04), (0.66, 0.04, 0.86, 0.22), (0.86, 0.22, 0.86, 0.34), (0.86, 0.34, 0.66, 0.50), (0.14, 0.50, 0.66, 0.50), (0.56, 0.50, 0.88, 0.96)],
        'S' => &[(0.84, 0.16, 0.60, 0.04), (0.60, 0.04, 0.28, 0.06), (0.28, 0.06, 0.12, 0.24), (0.12, 0.24, 0.26, 0.44), (0.26, 0.44, 0.74, 0.56), (0.74, 0.56, 0.88, 0.76), (0.88, 0.76, 0.70, 0.94), (0.70, 0.94, 0.34, 0.96), (0.34, 0.96, 0.12, 0.82)],
        'T' => &[(0.06, 0.04, 0.94, 0.04), (0.50, 0.04, 0.50, 0.96)],
        'U' => &[(0.14, 0.04, 0.14, 0.70), (0.14, 0.70, 0.30, 0.92), (0.30, 0.92, 0.70, 0.92), (0.70, 0.92, 0.86, 0.70), (0.86, 0.70, 0.86, 0.04)],
        'V' => &[(0.08, 0.04, 0.50, 0.96), (0.92, 0.04, 0.50, 0.96)],
        'W' => &[(0.04, 0.04, 0.26, 0.96), (0.26, 0.96, 0.50, 0.38), (0.50, 0.38, 0.74, 0.96), (0.74, 0.96, 0.96, 0.04)],
        'X' => &[(0.10, 0.04, 0.90, 0.96), (0.90, 0.04, 0.10, 0.96)],
        'Y' => &[(0.10, 0.04, 0.50, 0.52), (0.90, 0.04, 0.50, 0.52), (0.50, 0.52, 0.50, 0.96)],
        'Z' => &[(0.12, 0.04, 0.88, 0.04), (0.88, 0.04, 0.12, 0.96), (0.12, 0.96, 0.88, 0.96)],
        '0' => &[(0.50, 0.04, 0.80, 0.16), (0.80, 0.16, 0.88, 0.50), (0.88, 0.50, 0.80, 0.84), (0.80, 0.84, 0.50, 0.96), (0.50, 0.96, 0.20, 0.84), (0.20, 0.84, 0.12, 0.50), (0.12, 0.50, 0.20, 0.16), (0.20, 0.16, 0.50, 0.04)],
        '1' => &[(0.28, 0.20, 0.52, 0.04), (0.52, 0.04, 0.52, 0.96), (0.24, 0.96, 0.78, 0.96)],
        '2' => &[(0.16, 0.22, 0.38, 0.04), (0.38, 0.04, 0.72, 0.06), (0.72, 0.06, 0.86, 0.26), (0.86, 0.26, 0.14, 0.96), (0.14, 0.96, 0.88, 0.96)],
        '3' => &[(0.16, 0.12, 0.56, 0.04), (0.56, 0.04, 0.84, 0.22), (0.84, 0.22, 0.56, 0.48), (0.38, 0.48, 0.62, 0.48), (0.62, 0.48, 0.86, 0.72), (0.86, 0.72, 0.58, 0.96), (0.58, 0.96, 0.16, 0.86)],
        '4' => &[(0.68, 0.96, 0.68, 0.04), (0.68, 0.04, 0.10, 0.66), (0.10, 0.66, 0.90, 0.66)],
        '5' => &[(0.82, 0.04, 0.18, 0.04), (0.18, 0.04, 0.16, 0.46), (0.16, 0.46, 0.62, 0.42), (0.62, 0.42, 0.86, 0.64), (0.86, 0.64, 0.68, 0.94), (0.68, 0.94, 0.20, 0.92)],
        '6' => &[(0.78, 0.10, 0.44, 0.04), (0.44, 0.04, 0.14, 0.34), (0.14, 0.34, 0.14, 0.74), (0.14, 0.74, 0.42, 0.96), (0.42, 0.96, 0.78, 0.86), (0.78, 0.86, 0.84, 0.58), (0.84, 0.58, 0.54, 0.42), (0.54, 0.42, 0.14, 0.54)],
        '7' => &[(0.12, 0.04, 0.88, 0.04), (0.88, 0.04, 0.34, 0.96)],
        '8' => &[(0.50, 0.04, 0.80, 0.20), (0.80, 0.20, 0.50, 0.48), (0.50, 0.48, 0.20, 0.20), (0.20, 0.20, 0.50, 0.04), (0.50, 0.48, 0.84, 0.74), (0.84, 0.74, 0.50, 0.96), (0.50, 0.96, 0.16, 0.74), (0.16, 0.74, 0.50, 0.48)],
        '9' => &[(0.84, 0.46, 0.46, 0.58), (0.46, 0.58, 0.16, 0.42), (0.16, 0.42, 0.22, 0.14), (0.22, 0.14, 0.56, 0.04), (0.56, 0.04, 0.84, 0.26), (0.84, 0.26, 0.84, 0.66), (0.84, 0.66, 0.56, 0.96), (0.56, 0.96, 0.22, 0.90)],
        '-' | '—' | '–' => &[(0.08, 0.50, 0.92, 0.50)],
        '/' => &[(0.78, 0.04, 0.22, 0.96)],
        '.' => &[(0.46, 0.90, 0.54, 0.90)],
        '·' => &[(0.46, 0.50, 0.54, 0.50)],
        ':' => &[(0.46, 0.32, 0.54, 0.32), (0.46, 0.72, 0.54, 0.72)],
        _ => &[],
    }
}

fn draw_sdf_segment(
    rgb: &mut [u8],
    w: usize,
    h: usize,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    radius: f32,
    col: [f32; 3],
    alpha: f32,
) {
    let pad = (radius + 1.5).ceil();
    let min_x = (x0.min(x1) - pad).floor().max(0.0) as usize;
    let max_x = (x0.max(x1) + pad).ceil().min((w - 1) as f32) as usize;
    let min_y = (y0.min(y1) - pad).floor().max(0.0) as usize;
    let max_y = (y0.max(y1) + pad).ceil().min((h - 1) as f32) as usize;
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len2 = (dx * dx + dy * dy).max(1e-6);

    for py in min_y..=max_y {
        let fy = py as f32 + 0.5;
        for px in min_x..=max_x {
            let fx = px as f32 + 0.5;
            let t = (((fx - x0) * dx + (fy - y0) * dy) / len2).clamp(0.0, 1.0);
            let cx = x0 + dx * t;
            let cy = y0 + dy * t;
            let dist = ((fx - cx).powi(2) + (fy - cy).powi(2)).sqrt();
            let cov = (radius + 0.65 - dist).clamp(0.0, 1.0) * alpha;
            if cov > 1e-3 {
                let idx = (py * w + px) * 3;
                for c in 0..3 {
                    let bg = rgb[idx + c] as f32 / 255.0;
                    let blended = bg * (1.0 - cov) + col[c] * cov;
                    rgb[idx + c] = (blended.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
            }
        }
    }
}

pub fn draw_vector_text(
    rgb: &mut [u8],
    w: usize,
    h: usize,
    text: &str,
    cx: f32,
    cy: f32,
    char_h: f32,
    tracking: f32,
    stroke_w: f32,
    col: [f32; 3],
    alpha: f32,
    align_left: bool,
) {
    if text.is_empty() || alpha <= 1e-3 {
        return;
    }
    let char_w = char_h * 0.62;
    let step = char_w + tracking;
    let chars: Vec<char> = text.chars().collect();
    let total_w = if chars.is_empty() { 0.0 } else { (chars.len() as f32 - 1.0) * step + char_w };
    let start_x = if align_left { cx } else { cx - total_w * 0.5 };
    let top_y = cy - char_h * 0.5;
    let rad = (stroke_w * 0.5).max(0.55);

    for (i, ch) in chars.into_iter().enumerate() {
        let ox = start_x + i as f32 * step;
        for &(ax, ay, bx, by) in glyph_strokes(ch) {
            draw_sdf_segment(
                rgb,
                w,
                h,
                ox + ax * char_w,
                top_y + ay * char_h,
                ox + bx * char_w,
                top_y + by * char_h,
                rad,
                col,
                alpha,
            );
        }
    }
}

/// Draws a Parisian high-luxury multi-line title card (eyebrow, title, hairline divider, subtitle, caption, footer).
pub fn draw_title_overlay(rgb: &mut [u8], w: usize, h: usize, ov: &TitleOverlay) {
    let sc = h as f32 / 1080.0;
    let cx = ov.x * w as f32;
    let cy = ov.y * h as f32;
    let col = ov.color;
    let silver = [col[0] * 0.84, col[1] * 0.86, col[2] * 0.90];
    let mist = [col[0] * 0.70, col[1] * 0.74, col[2] * 0.80];

    if !ov.eyebrow.is_empty() {
        draw_vector_text(rgb, w, h, &ov.eyebrow, cx, cy - 115.0 * sc, 15.0 * sc, 6.5 * sc, 1.3 * sc, mist, ov.alpha * 0.78, false);
    }
    if !ov.title.is_empty() {
        draw_vector_text(rgb, w, h, &ov.title, cx, cy - 42.0 * sc, 48.0 * sc, 12.0 * sc, 2.8 * sc, col, ov.alpha * 0.96, false);
    }
    if ov.divider {
        let half_len = 200.0 * sc;
        let div_y = (cy + 14.0 * sc).round() as usize;
        if div_y < h {
            let x0 = (cx - half_len).max(0.0) as usize;
            let x1 = (cx + half_len).min((w - 1) as f32) as usize;
            for x in x0..=x1 {
                let u = ((x as f32 - cx) / half_len).abs().clamp(0.0, 1.0);
                let fade = (1.0 - u) * ov.alpha * 0.72;
                let idx = (div_y * w + x) * 3;
                for c in 0..3 {
                    let bg = rgb[idx + c] as f32 / 255.0;
                    rgb[idx + c] = ((bg * (1.0 - fade) + col[c] * fade).clamp(0.0, 1.0) * 255.0) as u8;
                }
            }
        }
    }
    if !ov.subtitle.is_empty() {
        draw_vector_text(rgb, w, h, &ov.subtitle, cx, cy + 62.0 * sc, 30.0 * sc, 9.5 * sc, 2.0 * sc, col, ov.alpha * 0.94, false);
    }
    if !ov.caption.is_empty() {
        draw_vector_text(rgb, w, h, &ov.caption, cx, cy + 114.0 * sc, 15.0 * sc, 7.0 * sc, 1.3 * sc, silver, ov.alpha * 0.84, false);
    }
    if !ov.footer.is_empty() {
        draw_vector_text(rgb, w, h, &ov.footer, cx, cy + 162.0 * sc, 12.0 * sc, 5.5 * sc, 1.15 * sc, mist, ov.alpha * 0.70, false);
    }
}

/// Draws a minimalist top-left telemetry HUD badge for Breakdown Showcase renders.
pub fn draw_hud_badge(rgb: &mut [u8], w: usize, h: usize, heading: &str, sub: &str, alpha: f32) {
    if alpha <= 1e-3 {
        return;
    }
    let sc = h as f32 / 1080.0;
    let x0 = 84.0 * sc;
    let y0 = 92.0 * sc;
    // Left platinum accent bar
    draw_sdf_segment(
        rgb,
        w,
        h,
        x0 - 20.0 * sc,
        y0 - 16.0 * sc,
        x0 - 20.0 * sc,
        y0 + 40.0 * sc,
        1.5 * sc,
        [0.84, 0.93, 1.0],
        alpha * 0.88,
    );
    draw_vector_text(rgb, w, h, heading, x0, y0, 21.0 * sc, 5.2 * sc, 1.8 * sc, [0.95, 0.97, 1.0], alpha * 0.95, true);
    draw_vector_text(rgb, w, h, sub, x0, y0 + 28.0 * sc, 12.5 * sc, 3.6 * sc, 1.2 * sc, [0.74, 0.80, 0.88], alpha * 0.78, true);
}
