//! General-purpose zero-dependency procedural nature, landform, foliage, particle & East-Asian
//! architectural geometry generators for Forma.
//!
//! All primitives return standard `PolyMesh` instances (often multi-material with explicit
//! procedural shaders & subsurface scattering) that work seamlessly with Forma's Metal GPU
//! path tracer, BVH, transforms, and glTF/OBJ/STL exporters.

use crate::math::Vec3;
use crate::mesh::{
    Material, PolyMesh, SHADER_BARK, SHADER_FOLIAGE, SHADER_MOSS_ROCK, SHADER_WATERFALL,
};
use std::f64::consts::{PI, TAU};

// ============================================================================
// Deterministic Fast Value / FBM / Ridged-Multifractal Noise & PRNG
// ============================================================================

#[derive(Clone, Copy)]
struct FastRng(u64);

impl FastRng {
    fn new(seed: u64) -> Self {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xBF58_476D_1CE4_E5B9);
        s ^= s >> 30;
        s = s.wrapping_mul(0x94D0_49BB_1331_11EB);
        Self(s | 1)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D)) >> 32) as u32
    }

    #[inline]
    fn f64(&mut self) -> f64 {
        (self.next_u32() as f64) * (1.0 / 4_294_967_296.0)
    }

    #[inline]
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }
}

#[inline]
fn hash2i(ix: i32, iy: i32, seed: u32) -> f64 {
    let mut h = (ix as u32)
        .wrapping_mul(374_761_393)
        ^ (iy as u32).wrapping_mul(668_265_263)
        ^ seed.wrapping_mul(1_274_126_177);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) & 0xFFFF) as f64 * (1.0 / 65535.0)
}

#[inline]
fn vnoise2(x: f64, y: f64, seed: u32) -> f64 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f64;
    let fy = y - iy as f64;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash2i(ix, iy, seed);
    let b = hash2i(ix + 1, iy, seed);
    let c = hash2i(ix, iy + 1, seed);
    let d = hash2i(ix + 1, iy + 1, seed);
    (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy
}

fn fbm2(mut x: f64, mut y: f64, seed: u32, octaves: usize) -> f64 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut norm = 0.0;
    for i in 0..octaves {
        sum += amp * vnoise2(x, y, seed.wrapping_add(i as u32 * 97));
        norm += amp;
        let nx = x * 1.72 - y * 1.15 + 11.3;
        let ny = x * 1.15 + y * 1.72 + 27.9;
        x = nx;
        y = ny;
        amp *= 0.5;
    }
    sum / norm.max(1e-9)
}

fn ridged2(mut x: f64, mut y: f64, seed: u32, octaves: usize) -> f64 {
    let mut sum = 0.0;
    let mut amp = 0.55;
    let mut norm = 0.0;
    for i in 0..octaves {
        let n = vnoise2(x, y, seed.wrapping_add(i as u32 * 131));
        let r = 1.0 - (2.0 * n - 1.0).abs();
        sum += amp * (r * r);
        norm += amp;
        let nx = x * 1.82 - y * 1.08 + 7.4;
        let ny = x * 1.08 + y * 1.82 + 19.1;
        x = nx;
        y = ny;
        amp *= 0.48;
    }
    sum / norm.max(1e-9)
}

#[inline]
fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0).max(1e-12)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn build_frame(dir: Vec3) -> (Vec3, Vec3) {
    let up = if dir.z.abs() < 0.92 { Vec3::Z } else { Vec3::X };
    let t = up.cross(dir).normalized();
    let b = dir.cross(t).normalized();
    (t, b)
}

fn add_mat_tri(mesh: &mut PolyMesh, a: usize, b: usize, c: usize, mat_id: u16, op_id: u32) {
    let fi = mesh.add_face([a, b, c].as_slice(), op_id, None);
    mesh.faces[fi].mat_id = mat_id;
}

fn add_mat_quad(mesh: &mut PolyMesh, a: usize, b: usize, c: usize, d: usize, mat_id: u16, op_id: u32) {
    let fi = mesh.add_face([a, b, c, d].as_slice(), op_id, None);
    mesh.faces[fi].mat_id = mat_id;
}

// ============================================================================
// 1. Procedural Heightfield Terrain (`terrain` / `heightfield`)
// ============================================================================

/// Generate a procedural heightfield terrain mesh centered on XY.
///
/// Styles:
/// - `"valley"`: Scenic mountain lake valley with submerged central basin (`lake_r`),
///   low mossy promontory shores, towering flanking canyons, and a golden-hour sun-pass notch along +Y.
/// - `"ridge"`: Sweeping ridged alpine mountain range.
/// - `"island"`: Craggy central scenic island rising out of deep water.
/// - `"peaks"`: Sea of jagged Karst peaks and misty hollows.
#[allow(clippy::too_many_arguments)]
pub fn make_terrain(
    size_x: f64,
    size_y: f64,
    segs_x: usize,
    segs_y: usize,
    height: f64,
    seed: u32,
    style: &str,
    lake_r: f64,
    op_id: u32,
) -> PolyMesh {
    let sx = segs_x.clamp(8, 180);
    let sy = segs_y.clamp(8, 180);
    let mut mesh = PolyMesh::new();
    mesh.materials = vec![Material {
        name: "terrain_rock".into(),
        color: [0.16, 0.155, 0.145, 1.0],
        metallic: 0.0,
        roughness: 0.84,
        shader: SHADER_MOSS_ROCK,
        shader_scale: 0.85,
        ..Material::default()
    }];
    mesh.smooth_angle_deg = Some(68.0);
    mesh.weighted_normals = false;

    let style_lc = style.trim().to_lowercase();
    let lr = lake_r.max(1.0);
    let half_x = size_x * 0.5;
    let half_y = size_y * 0.5;

    let mut grid = vec![vec![0usize; sx + 1]; sy + 1];
    for j in 0..=sy {
        let v = j as f64 / sy as f64;
        let y = (v - 0.5) * size_y;
        for i in 0..=sx {
            let u = i as f64 / sx as f64;
            let x = (u - 0.5) * size_x;
            let z = match style_lc.as_str() {
                "ridge" => {
                    let r = ridged2(x * 0.022, y * 0.022, seed, 5);
                    let f = fbm2(x * 0.045, y * 0.045, seed + 17, 4);
                    let ridge_env = 1.0 - smoothstep(0.0, half_y, y.abs()) * 0.55;
                    (r * 0.72 + f * 0.28) * height * ridge_env
                }
                "island" => {
                    let d = (x * x + y * y).sqrt();
                    let env = 1.0 - smoothstep(lr * 0.35, lr * 1.65, d);
                    let r = ridged2(x * 0.035, y * 0.035, seed, 5);
                    let f = fbm2(x * 0.08, y * 0.08, seed + 31, 4);
                    -2.2 + (2.2 + height * (r * 0.65 + f * 0.35)) * env
                }
                "peaks" => {
                    let r = ridged2(x * 0.028, y * 0.028, seed, 5);
                    let f = fbm2(x * 0.06, y * 0.06, seed + 53, 3);
                    (r.powf(1.45) * 0.8 + f * 0.2) * height
                }
                _ => {
                    // "valley": carved jade mirror lake, mossy banks, flanking cliffs, +Y sunset canyon notch
                    let lake_d = (x * x * 1.15 + (y - lr * 0.15).powi(2) * 0.78).sqrt();
                    let basin = smoothstep(lr * 0.72, lr * 1.48, lake_d);
                    let shore_noise = (fbm2(x * 0.09, y * 0.09, seed + 7, 4) - 0.45) * 2.1;

                    // Gentle scenic foreground bank (-Y) & side promontories where bridge/pavilion/trees sit
                    let canyon_x = smoothstep(lr * 0.92, half_x * 0.92, x.abs());
                    let far_wall = smoothstep(lr * 1.25, half_y * 0.96, y);
                    // Carve a majestic sunset V-notch down the +Y valley axis so God Rays pour through!
                    let sun_notch = 1.0 - 0.72 * (-((x - y * 0.14) / (lr * 0.95)).powi(2)).exp() * smoothstep(0.0, lr * 1.5, y);
                    let back_rim = smoothstep(lr * 1.15, half_y * 0.96, -y) * 0.38;

                    let macro_h = (canyon_x * 0.88 + far_wall * 0.78 * sun_notch + back_rim).clamp(0.0, 1.35);
                    let r = ridged2(x * 0.022, y * 0.022, seed, 5);
                    let f = fbm2(x * 0.055, y * 0.055, seed + 41, 4);
                    let rock_h = height * macro_h * (0.38 + 0.62 * (r * 0.70 + f * 0.30));

                    // Low mossy shore shelf around the lake edge
                    let shelf = smoothstep(lr * 0.75, lr * 1.22, lake_d) * (1.25 + shore_noise * 0.55);
                    // Small rocky islet / peninsula shelf at (0, 0) for lakeside pavilion if desired
                    let lake_floor = -1.85 + 0.35 * f;
                    lake_floor * (1.0 - basin) + (shelf + rock_h) * basin
                }
            };
            grid[j][i] = mesh.add_vert(Vec3::new(x, y, z));
        }
    }

    for j in 0..sy {
        for i in 0..sx {
            let a = grid[j][i];
            let b = grid[j][i + 1];
            let c = grid[j + 1][i + 1];
            let d = grid[j + 1][i];
            add_mat_quad(&mut mesh, a, b, c, d, 0, op_id);
        }
    }
    mesh
}

// ============================================================================
// 2. Craggy Stratified Karst Mountain Peak / Cliff Monolith (`rock_spire`)
// ============================================================================

/// Generate a stratified Huangshan / Zhangjiajie craggy Karst peak, cliff monolith, or river boulder.
pub fn make_rock_spire(
    radius: f64,
    height: f64,
    segs: usize,
    seed: u32,
    crag: f64,
    twist: f64,
    op_id: u32,
) -> PolyMesh {
    let s = segs.clamp(8, 64);
    let rings = ((s * 3) / 4).clamp(14, 36);
    let cr = crag.clamp(0.05, 1.5);
    let tw = twist.to_radians();

    let mut mesh = PolyMesh::new();
    mesh.materials = vec![Material {
        name: "karst_granite".into(),
        color: [0.135, 0.140, 0.155, 1.0],
        metallic: 0.0,
        roughness: 0.86,
        shader: SHADER_MOSS_ROCK,
        shader_scale: (4.5 / radius.max(0.5)).clamp(0.28, 2.8) as f32,
        ..Material::default()
    }];
    mesh.smooth_angle_deg = Some(36.0);
    mesh.weighted_normals = false;

    let mut rng = FastRng::new(seed as u64 ^ 0xA341_316C);
    let lean_x = rng.range(-0.14, 0.14) * radius;
    let lean_y = rng.range(-0.14, 0.14) * radius;
    let phase1 = rng.range(0.0, TAU);
    let phase2 = rng.range(0.0, TAU);
    let lobes = rng.range(3.0, 5.8).round();

    let mut ring_verts: Vec<Vec<usize>> = Vec::with_capacity(rings + 1);
    for r in 0..=rings {
        let v = r as f64 / rings as f64;
        // Dramatic Karst profile: flared talus base -> steep striated vertical pillar -> craggy notched crown
        let base_flare = 1.28 * (-v * 4.5).exp();
        let shaft = (1.0 - v.powf(1.65) * 0.84).max(0.06);
        let strata = 1.0 + 0.08 * cr * (v * 18.0 + phase1).sin();
        let mut row = Vec::with_capacity(s);

        let cx = lean_x * v * v;
        let cy = lean_y * v * v;
        let z = v * height;

        for k in 0..s {
            let theta = (k as f64 / s as f64) * TAU;
            let th_tw = theta + v * tw;
            let flute = 1.0
                + 0.24 * cr * (th_tw * lobes + phase1).cos()
                + 0.14 * cr * (th_tw * (lobes + 2.0) - phase2 + v * 3.0).sin();
            let nx = th_tw.cos() * 1.45;
            let ny = th_tw.sin() * 1.45;
            let ridge = ridged2(nx + v * 0.7, ny + v * 1.9, seed, 4);
            let rad = radius * (shaft + base_flare * 0.35) * strata * flute * (0.72 + 0.52 * cr * ridge);
            // Jagged summit crest height modulation on top rings
            let z_crag = if v > 0.72 {
                let top_w = (v - 0.72) / 0.28;
                (ridge - 0.5) * height * 0.14 * cr * top_w
            } else {
                0.0
            };
            row.push(mesh.add_vert(Vec3::new(cx + theta.cos() * rad, cy + theta.sin() * rad, z + z_crag)));
        }
        ring_verts.push(row);
    }

    // Side quads
    for r in 0..rings {
        for k in 0..s {
            let kn = (k + 1) % s;
            add_mat_quad(
                &mut mesh,
                ring_verts[r][k],
                ring_verts[r][kn],
                ring_verts[r + 1][kn],
                ring_verts[r + 1][k],
                0,
                op_id,
            );
        }
    }

    // Craggy summit cap
    let top_z = height * (1.0 + 0.03 * cr);
    let apex = mesh.add_vert(Vec3::new(lean_x, lean_y, top_z));
    for k in 0..s {
        let kn = (k + 1) % s;
        add_mat_tri(&mut mesh, ring_verts[rings][k], ring_verts[rings][kn], apex, 0, op_id);
    }
    // Flat bottom cap
    let bot = mesh.add_vert(Vec3::new(0.0, 0.0, 0.0));
    for k in 0..s {
        let kn = (k + 1) % s;
        add_mat_tri(&mut mesh, ring_verts[0][kn], ring_verts[0][k], bot, 0, op_id);
    }

    mesh
}

// ============================================================================
// 3. Sweeping Upturned East-Asian Flying-Eave Roof (`eave_roof` / `pagoda_roof`)
// ============================================================================

/// Generate an authentic concave upturned flying-eave Chinese/East-Asian polygonal roof (`反宇飞檐翘角`)
/// with corrugated ceramic tile flutes (`瓦垄`), upturned corner eaves, solid soffit thickness,
/// and raised corner hip ridges (`垂脊`).
#[allow(clippy::too_many_arguments)]
pub fn make_eave_roof(
    r_out: f64,
    r_in: f64,
    height: f64,
    sides: usize,
    flare: f64,
    curve: f64,
    thickness: f64,
    op_id: u32,
) -> PolyMesh {
    let n_sides = sides.clamp(4, 16);
    let sub_s = 10usize; // subdivisions per polygon face for silky upturned eaves + tile flutes
    let rings = 10usize;
    let total_cols = n_sides * sub_s;
    let th = thickness.max(0.04);
    let fl = flare.clamp(0.0, 1.5);
    let cv = curve.clamp(0.6, 3.2);

    let mut mesh = PolyMesh::new();
    mesh.materials = vec![
        // mat 0: Glazed dark slate-jade / obsidian ceramic roof tiles
        Material {
            name: "roof_tile".into(),
            color: [0.065, 0.082, 0.095, 1.0],
            metallic: 0.08,
            roughness: 0.28,
            coat: 0.45,
            coat_roughness: 0.14,
            ..Material::default()
        },
        // mat 1: Gilded bronze / crimson ridge & eave trim
        Material {
            name: "roof_ridge".into(),
            color: [0.68, 0.46, 0.18, 1.0],
            metallic: 0.72,
            roughness: 0.30,
            ..Material::default()
        },
    ];
    mesh.smooth_angle_deg = Some(38.0);
    mesh.weighted_normals = false;

    let mut top_grid = vec![vec![0usize; total_cols]; rings + 1];
    let mut bot_grid = vec![vec![0usize; total_cols]; rings + 1];

    // Precompute polygon corner unit directions
    let corners: Vec<(f64, f64)> = (0..n_sides)
        .map(|s| {
            let a = (s as f64 / n_sides as f64) * TAU;
            (a.cos(), a.sin())
        })
        .collect();

    for r in 0..=rings {
        // v = 0 at outer eave tip, v = 1 at upper ridge/apex
        let v = r as f64 / rings as f64;
        // Classic concave Chinese roof sag curve: sweeps down then kicks up gracefully at outer eave!
        let base_r = r_out + (r_in - r_out) * v;
        let base_z = height * v.powf(cv);

        for s in 0..n_sides {
            let c0 = corners[s];
            let c1 = corners[(s + 1) % n_sides];
            for j in 0..sub_s {
                let col = s * sub_s + j;
                let u = j as f64 / sub_s as f64;
                // Linear interpolation along polygon face
                let px = c0.0 * (1.0 - u) + c1.0 * u;
                let py = c0.1 * (1.0 - u) + c1.1 * u;

                // Corner proximity [0 at mid-face .. 1 at corner hip ridge]
                let corner_d = (2.0 * u - 1.0).abs(); // 0 at middle, 1 at corners
                let corner_w = corner_d.powf(2.6);
                let eave_w = (1.0 - v).powf(2.2);

                // Flying-eave upward swoop & outward corner flare!
                let flare_r = 1.0 + 0.16 * fl * corner_w * eave_w;
                let lift_z = height * 0.34 * fl * corner_w * eave_w;

                // Corrugated ceramic tile flutes (瓦垄) along the slope!
                let tile_wave = ((u * (sub_s as f64) * PI).cos().abs()) * 0.028 * (1.0 - 0.55 * v);
                // Raised hip ridge rib at exact corners (j == 0)
                let ridge_bump = if j == 0 { 0.065 * (0.4 + 0.6 * (1.0 - v)) } else { 0.0 };

                let x = px * base_r * flare_r;
                let y = py * base_r * flare_r;
                let z_top = base_z + lift_z + tile_wave + ridge_bump;
                let z_bot = base_z + lift_z - th * (0.65 + 0.35 * v);

                top_grid[r][col] = mesh.add_vert(Vec3::new(x, y, z_top));
                bot_grid[r][col] = mesh.add_vert(Vec3::new(x, y, z_bot));
            }
        }
    }

    // Top tiled surface & bottom eaves soffit
    for r in 0..rings {
        for c in 0..total_cols {
            let cn = (c + 1) % total_cols;
            let is_ridge = (c % sub_s == 0) || (cn % sub_s == 0);
            let mat_id = if is_ridge && r < rings { 1 } else { 0 };
            // Outward normal UP on top surface
            add_mat_quad(
                &mut mesh,
                top_grid[r][c],
                top_grid[r][cn],
                top_grid[r + 1][cn],
                top_grid[r + 1][c],
                mat_id,
                op_id,
            );
            // Outward normal DOWN on underside soffit
            add_mat_quad(
                &mut mesh,
                bot_grid[r][cn],
                bot_grid[r][c],
                bot_grid[r + 1][c],
                bot_grid[r + 1][cn],
                0,
                op_id,
            );
        }
    }

    // Outer fascia rim connecting top & bottom eave edges (gold/crimson trim!)
    for c in 0..total_cols {
        let cn = (c + 1) % total_cols;
        add_mat_quad(
            &mut mesh,
            bot_grid[0][c],
            bot_grid[0][cn],
            top_grid[0][cn],
            top_grid[0][c],
            1,
            op_id,
        );
    }

    // Upper rim / apex seal
    if r_in <= 0.05 {
        let apex_t = mesh.add_vert(Vec3::new(0.0, 0.0, height + 0.06));
        let apex_b = mesh.add_vert(Vec3::new(0.0, 0.0, height - th));
        for c in 0..total_cols {
            let cn = (c + 1) % total_cols;
            add_mat_tri(&mut mesh, top_grid[rings][c], top_grid[rings][cn], apex_t, 1, op_id);
            add_mat_tri(&mut mesh, bot_grid[rings][cn], bot_grid[rings][c], apex_b, 0, op_id);
        }
    } else {
        for c in 0..total_cols {
            let cn = (c + 1) % total_cols;
            add_mat_quad(
                &mut mesh,
                top_grid[rings][c],
                top_grid[rings][cn],
                bot_grid[rings][cn],
                bot_grid[rings][c],
                1,
                op_id,
            );
        }
    }

    mesh
}

// ============================================================================
// 4. Curved Ancient Masonry Stone Arch Bridge (`arch_bridge`)
// ============================================================================

/// Generate an ancient Chinese parabolic stone arch bridge aligned along X (`-len/2 .. +len/2`),
/// with solid masonry vault, stepped deck, low stone parapet rails, and lotus-finial balustrade posts.
pub fn make_arch_bridge(
    length: f64,
    width: f64,
    arch_h: f64,
    deck_t: f64,
    posts: usize,
    op_id: u32,
) -> PolyMesh {
    let segs = 28usize;
    let half_l = length * 0.5;
    let half_w = width * 0.5;
    let dt = deck_t.max(0.18);

    let mut mesh = PolyMesh::new();
    mesh.materials = vec![
        // mat 0: Aged mossy bridge masonry granite
        Material {
            name: "bridge_stone".into(),
            color: [0.24, 0.23, 0.21, 1.0],
            metallic: 0.0,
            roughness: 0.82,
            shader: SHADER_MOSS_ROCK,
            shader_scale: 1.4,
            ..Material::default()
        },
        // mat 1: Carved pale limestone parapet coping & lotus finials
        Material {
            name: "bridge_carved".into(),
            color: [0.38, 0.35, 0.30, 1.0],
            metallic: 0.0,
            roughness: 0.68,
            shader: SHADER_MOSS_ROCK,
            shader_scale: 2.0,
            ..Material::default()
        },
    ];
    mesh.smooth_angle_deg = Some(28.0);
    mesh.weighted_normals = false;

    let arch_top = |u: f64| -> f64 {
        let s = (u * PI).sin().max(0.0);
        arch_h * s.powf(1.35)
    };
    let arch_bot = |u: f64| -> f64 {
        // Semicircular vault underneath opening cleanly over the lake, plunging into abutments at ends!
        let x_n = (u * 2.0 - 1.0).abs(); // 0 at center, 1 at ends
        if x_n > 0.78 {
            -1.45
        } else {
            let c = (1.0 - (x_n / 0.78).powi(2)).max(0.0).sqrt();
            (arch_h - dt * 1.1) * c - 0.35 * (1.0 - c)
        }
    };

    // Main masonry arch body
    let mut tl = Vec::with_capacity(segs + 1);
    let mut tr = Vec::with_capacity(segs + 1);
    let mut bl = Vec::with_capacity(segs + 1);
    let mut br = Vec::with_capacity(segs + 1);
    for i in 0..=segs {
        let u = i as f64 / segs as f64;
        let x = -half_l + u * length;
        let zt = arch_top(u);
        let zb = arch_bot(u).min(zt - dt);
        tl.push(mesh.add_vert(Vec3::new(x, -half_w, zt)));
        tr.push(mesh.add_vert(Vec3::new(x, half_w, zt)));
        bl.push(mesh.add_vert(Vec3::new(x, -half_w, zb)));
        br.push(mesh.add_vert(Vec3::new(x, half_w, zb)));
    }
    for i in 0..segs {
        add_mat_quad(&mut mesh, tl[i], tl[i + 1], tr[i + 1], tr[i], 0, op_id); // deck top
        add_mat_quad(&mut mesh, br[i], br[i + 1], bl[i + 1], bl[i], 0, op_id); // vault underside
        add_mat_quad(&mut mesh, bl[i], bl[i + 1], tl[i + 1], tl[i], 0, op_id); // -Y facade
        add_mat_quad(&mut mesh, tr[i], tr[i + 1], br[i + 1], br[i], 0, op_id); // +Y facade
    }
    add_mat_quad(&mut mesh, bl[0], tl[0], tr[0], br[0], 0, op_id);
    add_mat_quad(&mut mesh, br[segs], tr[segs], tl[segs], bl[segs], 0, op_id);

    // Sweeping stone parapet walls on both sides (+Y and -Y)
    let rail_h = 0.68;
    let rail_w = 0.16;
    for &side in &[-1.0f64, 1.0] {
        let yc = side * (half_w - rail_w * 0.55);
        let y0 = yc - rail_w * 0.5;
        let y1 = yc + rail_w * 0.5;
        let mut r_tl = Vec::with_capacity(segs + 1);
        let mut r_tr = Vec::with_capacity(segs + 1);
        let mut r_bl = Vec::with_capacity(segs + 1);
        let mut r_br = Vec::with_capacity(segs + 1);
        for i in 0..=segs {
            let u = i as f64 / segs as f64;
            let x = -half_l + u * length;
            let zb = arch_top(u) - 0.04;
            let zt = zb + rail_h;
            r_tl.push(mesh.add_vert(Vec3::new(x, y0, zt)));
            r_tr.push(mesh.add_vert(Vec3::new(x, y1, zt)));
            r_bl.push(mesh.add_vert(Vec3::new(x, y0, zb)));
            r_br.push(mesh.add_vert(Vec3::new(x, y1, zb)));
        }
        for i in 0..segs {
            add_mat_quad(&mut mesh, r_tl[i], r_tl[i + 1], r_tr[i + 1], r_tr[i], 1, op_id);
            add_mat_quad(&mut mesh, r_bl[i], r_bl[i + 1], r_tl[i + 1], r_tl[i], 1, op_id);
            add_mat_quad(&mut mesh, r_tr[i], r_tr[i + 1], r_br[i + 1], r_br[i], 1, op_id);
        }
        add_mat_quad(&mut mesh, r_bl[0], r_tl[0], r_tr[0], r_br[0], 1, op_id);
        add_mat_quad(&mut mesh, r_br[segs], r_tr[segs], r_tl[segs], r_bl[segs], 1, op_id);
    }

    // Carved square balustrade pillars + lotus-bud finials along both railings
    let n_posts = posts.clamp(3, 15);
    let pw = 0.13;
    let ph = 0.96;
    for &side in &[-1.0f64, 1.0] {
        let yc = side * (half_w - rail_w * 0.55);
        for p in 0..n_posts {
            let u = p as f64 / (n_posts - 1) as f64;
            let x = -half_l + 0.18 + u * (length - 0.36);
            let zb = arch_top(u) - 0.05;
            let zt = zb + ph;
            // Pillar shaft box
            let v0 = mesh.add_vert(Vec3::new(x - pw, yc - pw, zb));
            let v1 = mesh.add_vert(Vec3::new(x + pw, yc - pw, zb));
            let v2 = mesh.add_vert(Vec3::new(x + pw, yc + pw, zb));
            let v3 = mesh.add_vert(Vec3::new(x - pw, yc + pw, zb));
            let v4 = mesh.add_vert(Vec3::new(x - pw, yc - pw, zt));
            let v5 = mesh.add_vert(Vec3::new(x + pw, yc - pw, zt));
            let v6 = mesh.add_vert(Vec3::new(x + pw, yc + pw, zt));
            let v7 = mesh.add_vert(Vec3::new(x - pw, yc + pw, zt));
            add_mat_quad(&mut mesh, v0, v1, v5, v4, 1, op_id);
            add_mat_quad(&mut mesh, v1, v2, v6, v5, 1, op_id);
            add_mat_quad(&mut mesh, v2, v3, v7, v6, 1, op_id);
            add_mat_quad(&mut mesh, v3, v0, v4, v7, 1, op_id);
            add_mat_quad(&mut mesh, v4, v5, v6, v7, 1, op_id);
            // Carved lotus-bud finial pyramid/octahedron atop pillar
            let fw = pw * 1.15;
            let zm = zt + 0.12;
            let tip = mesh.add_vert(Vec3::new(x, yc, zt + 0.30));
            let f0 = mesh.add_vert(Vec3::new(x - fw, yc - fw, zm));
            let f1 = mesh.add_vert(Vec3::new(x + fw, yc - fw, zm));
            let f2 = mesh.add_vert(Vec3::new(x + fw, yc + fw, zm));
            let f3 = mesh.add_vert(Vec3::new(x - fw, yc + fw, zm));
            add_mat_quad(&mut mesh, v4, v5, f1, f0, 1, op_id);
            add_mat_quad(&mut mesh, v5, v6, f2, f1, 1, op_id);
            add_mat_quad(&mut mesh, v6, v7, f3, f2, 1, op_id);
            add_mat_quad(&mut mesh, v7, v4, f0, f3, 1, op_id);
            add_mat_tri(&mut mesh, f0, f1, tip, 1, op_id);
            add_mat_tri(&mut mesh, f1, f2, tip, 1, op_id);
            add_mat_tri(&mut mesh, f2, f3, tip, 1, op_id);
            add_mat_tri(&mut mesh, f3, f0, tip, 1, op_id);
        }
    }

    mesh
}

// ============================================================================
// 5. Gnarled Procedural Tree with Thousands of Crisp 3D Individual Leaves (`tree`)
// ============================================================================

/// Append a crisp, curled 5-lobed 3D maple leaf (7 vertices, 5 triangles) at `pos` with basis `(u, v, n)`.
fn add_maple_leaf_3d(
    mesh: &mut PolyMesh,
    pos: Vec3,
    u: Vec3,
    v: Vec3,
    n: Vec3,
    size: f64,
    mat_id: u16,
    op_id: u32,
) {
    // 5-lobed palmate maple geometry with gentle organic 3D V-cupping & curled apex!
    let s = size;
    let p_base = pos - v * (0.36 * s) + n * (0.04 * s);
    let p_mid = pos + v * (0.04 * s) - n * (0.06 * s); // cupped palm center
    let p_tip = pos + v * (0.66 * s) + n * (0.11 * s); // upturned main lobe tip
    let p_l1 = pos - u * (0.58 * s) + v * (0.24 * s) + n * (0.09 * s); // upper-left lobe
    let p_r1 = pos + u * (0.58 * s) + v * (0.24 * s) + n * (0.09 * s); // upper-right lobe
    let p_l2 = pos - u * (0.42 * s) - v * (0.18 * s) + n * (0.06 * s); // lower-left lobe
    let p_r2 = pos + u * (0.42 * s) - v * (0.18 * s) + n * (0.06 * s); // lower-right lobe

    let ib = mesh.add_vert(p_base);
    let im = mesh.add_vert(p_mid);
    let it = mesh.add_vert(p_tip);
    let il1 = mesh.add_vert(p_l1);
    let ir1 = mesh.add_vert(p_r1);
    let il2 = mesh.add_vert(p_l2);
    let ir2 = mesh.add_vert(p_r2);

    // 5 crisp triangles forming a genuine palmate 5-point maple silhouette!
    add_mat_tri(mesh, ib, ir2, im, mat_id, op_id);
    add_mat_tri(mesh, ib, im, il2, mat_id, op_id);
    add_mat_tri(mesh, im, ir1, it, mat_id, op_id);
    add_mat_tri(mesh, im, it, il1, mat_id, op_id);
    add_mat_tri(mesh, im, ir2, ir1, mat_id, op_id);
    add_mat_tri(mesh, im, il1, il2, mat_id, op_id);
}

/// Append a crisp arched 3D pine-needle spray fan (6 verts, 4 tris) for Huangshan cliff pines!
fn add_pine_spray_3d(
    mesh: &mut PolyMesh,
    pos: Vec3,
    u: Vec3,
    v: Vec3,
    n: Vec3,
    size: f64,
    mat_id: u16,
    op_id: u32,
) {
    let s = size;
    let p0 = pos - v * (0.35 * s);
    let p1 = pos - u * (0.55 * s) + v * (0.25 * s) + n * (0.14 * s);
    let p2 = pos - u * (0.22 * s) + v * (0.65 * s) + n * (0.18 * s);
    let p3 = pos + u * (0.22 * s) + v * (0.65 * s) + n * (0.18 * s);
    let p4 = pos + u * (0.55 * s) + v * (0.25 * s) + n * (0.14 * s);
    let i0 = mesh.add_vert(p0);
    let i1 = mesh.add_vert(p1);
    let i2 = mesh.add_vert(p2);
    let i3 = mesh.add_vert(p3);
    let i4 = mesh.add_vert(p4);
    add_mat_tri(mesh, i0, i2, i1, mat_id, op_id);
    add_mat_tri(mesh, i0, i3, i2, mat_id, op_id);
    add_mat_tri(mesh, i0, i4, i3, mat_id, op_id);
}

/// Append a gnarled tapered multi-segment wood branch tube along `pts` with radii `rads`.
fn add_branch_tube(
    mesh: &mut PolyMesh,
    pts: &[Vec3],
    rads: &[f64],
    sides: usize,
    op_id: u32,
) {
    if pts.len() < 2 {
        return;
    }
    let mut rings: Vec<Vec<usize>> = Vec::with_capacity(pts.len());
    for i in 0..pts.len() {
        let dir = if i == 0 {
            (pts[1] - pts[0]).normalized()
        } else if i + 1 == pts.len() {
            (pts[i] - pts[i - 1]).normalized()
        } else {
            (pts[i + 1] - pts[i - 1]).normalized()
        };
        let (t, b) = build_frame(dir);
        let r = rads[i].max(0.008);
        let mut ring = Vec::with_capacity(sides);
        for k in 0..sides {
            let a = (k as f64 / sides as f64) * TAU;
            let p = pts[i] + t * (a.cos() * r) + b * (a.sin() * r);
            ring.push(mesh.add_vert(p));
        }
        rings.push(ring);
    }
    for i in 0..(rings.len() - 1) {
        for k in 0..sides {
            let kn = (k + 1) % sides;
            add_mat_quad(mesh, rings[i][k], rings[i][kn], rings[i + 1][kn], rings[i + 1][k], 0, op_id);
        }
    }
    // Cap tip
    let tip = mesh.add_vert(*pts.last().unwrap());
    let last = rings.last().unwrap();
    for k in 0..sides {
        let kn = (k + 1) % sides;
        add_mat_tri(mesh, last[k], last[kn], tip, 0, op_id);
    }
}

/// Generate a gnarled procedural ancient maple or Huangshan cliff pine tree with twisting multi-tier
/// branches and thousands of crisp individual sculpted 3D leaves (ZERO blobby spheres!).
#[allow(clippy::too_many_arguments)]
pub fn make_tree(
    height: f64,
    spread: f64,
    trunk_r: f64,
    leaf_count: usize,
    lean_x: f64,
    lean_y: f64,
    seed: u32,
    time: f64,
    wind: f64,
    style: &str,
    op_id: u32,
) -> PolyMesh {
    let is_pine = style.trim().to_lowercase().contains("pine");
    let mut mesh = PolyMesh::new();
    if is_pine {
        mesh.materials = vec![
            Material {
                name: "pine_bark".into(),
                color: [0.11, 0.082, 0.062, 1.0],
                metallic: 0.0,
                roughness: 0.90,
                shader: SHADER_BARK,
                shader_scale: 1.1,
                ..Material::default()
            },
            Material {
                name: "pine_needle_deep".into(),
                color: [0.038, 0.115, 0.055, 1.0],
                metallic: 0.0,
                roughness: 0.50,
                subsurface: 0.35,
                shader: SHADER_FOLIAGE,
                shader_scale: 1.2,
                ..Material::default()
            },
            Material {
                name: "pine_needle_jade".into(),
                color: [0.055, 0.155, 0.068, 1.0],
                metallic: 0.0,
                roughness: 0.48,
                subsurface: 0.42,
                shader: SHADER_FOLIAGE,
                shader_scale: 1.2,
                ..Material::default()
            },
            Material {
                name: "pine_needle_sun".into(),
                color: [0.085, 0.185, 0.072, 1.0],
                metallic: 0.0,
                roughness: 0.46,
                subsurface: 0.48,
                shader: SHADER_FOLIAGE,
                shader_scale: 1.2,
                ..Material::default()
            },
        ];
    } else {
        mesh.materials = vec![
            Material {
                name: "maple_bark".into(),
                color: [0.095, 0.068, 0.054, 1.0],
                metallic: 0.0,
                roughness: 0.88,
                shader: SHADER_BARK,
                shader_scale: 1.2,
                ..Material::default()
            },
            Material {
                name: "maple_crimson".into(),
                color: [0.56, 0.042, 0.022, 1.0],
                metallic: 0.0,
                roughness: 0.42,
                subsurface: 0.82,
                shader: SHADER_FOLIAGE,
                shader_scale: 1.0,
                ..Material::default()
            },
            Material {
                name: "maple_vermilion".into(),
                color: [0.80, 0.125, 0.026, 1.0],
                metallic: 0.0,
                roughness: 0.40,
                subsurface: 0.88,
                shader: SHADER_FOLIAGE,
                shader_scale: 1.0,
                ..Material::default()
            },
            Material {
                name: "maple_gold".into(),
                color: [0.90, 0.34, 0.038, 1.0],
                metallic: 0.0,
                roughness: 0.38,
                subsurface: 0.92,
                shader: SHADER_FOLIAGE,
                shader_scale: 1.0,
                ..Material::default()
            },
        ];
    }
    // Use flat-fast corner normals for thousands of tiny crisp individual leaves (zero smoothing blur & <1ms build!)
    mesh.smooth_angle_deg = Some(0.0);
    mesh.weighted_normals = false;

    let mut rng = FastRng::new(seed as u64 ^ 0x517C_C1B7_2722_0A95);
    let h = height.max(1.0);
    let sp = spread.max(0.8);
    let tr = trunk_r.max(0.06);

    // Gentle organic breeze sway increasing smoothly with height
    let sway = |p: Vec3| -> Vec3 {
        let zf = (p.z / h).clamp(0.0, 1.4);
        let amp = wind * 0.14 * zf * zf;
        let dx = (time * 1.15 + seed as f64 * 0.7 + p.y * 0.25).sin() * amp
            + (time * 2.3 + p.x * 0.6).cos() * amp * 0.28;
        let dy = (time * 0.85 + seed as f64 * 1.3 + p.x * 0.25).cos() * amp * 0.65;
        Vec3::new(p.x + dx, p.y + dy, p.z)
    };

    // 1. Gnarled twisting main trunk with flared buttress root base
    let trunk_segs = 9usize;
    let mut trunk_pts = Vec::with_capacity(trunk_segs + 1);
    let mut trunk_rads = Vec::with_capacity(trunk_segs + 1);
    let curve_ph = rng.range(0.0, TAU);
    let fork_h = h * if is_pine { 0.56 } else { 0.44 };
    for i in 0..=trunk_segs {
        let u = i as f64 / trunk_segs as f64;
        let z = u * fork_h * 1.18;
        let gnarl = (u * PI * 1.6 + curve_ph).sin() * tr * 1.45 * u;
        let x = lean_x * u.powf(1.25) + gnarl;
        let y = lean_y * u.powf(1.25) + (u * PI * 1.3 + curve_ph * 1.7).cos() * tr * 1.1 * u;
        let rad = tr * ((1.0 - 0.58 * u) + 0.55 * (-u * 7.0).exp());
        trunk_pts.push(sway(Vec3::new(x, y, z)));
        trunk_rads.push(rad);
    }
    add_branch_tube(&mut mesh, &trunk_pts, &trunk_rads, 7, op_id);

    // 3 gnarled surface roots gripping the ground
    for r_idx in 0..3 {
        let a = (r_idx as f64 / 3.0) * TAU + rng.range(-0.3, 0.3);
        let r_pts = vec![
            trunk_pts[1],
            Vec3::new(a.cos() * tr * 1.8, a.sin() * tr * 1.8, tr * 0.35),
            Vec3::new(a.cos() * tr * 3.1, a.sin() * tr * 3.1, -0.35),
        ];
        add_branch_tube(&mut mesh, &r_pts, &[tr * 0.58, tr * 0.36, tr * 0.14], 5, op_id);
    }

    // 2. Primary, secondary, and tertiary gnarled limbs -> collect foliage tuft anchor clouds!
    let mut tufts: Vec<(Vec3, f64, f64)> = Vec::new(); // (center, radius_xy, radius_z)
    let n_primary = if is_pine { 6 } else { 7 };

    for bi in 0..n_primary {
        let frac = 0.55 + 0.45 * (bi as f64 / (n_primary - 1).max(1) as f64);
        let t_idx = ((frac * (trunk_segs as f64)).round() as usize).min(trunk_segs);
        let origin = trunk_pts[t_idx];
        let base_r = trunk_rads[t_idx] * rng.range(0.50, 0.68);

        let az = (bi as f64 / n_primary as f64) * TAU + rng.range(-0.28, 0.28) + curve_ph;
        // Bias branches gracefully in the tree's lean direction
        let limb_len = sp * rng.range(0.55, 1.05) * (1.12 - 0.28 * frac);
        let elev = if is_pine {
            rng.range(0.10, 0.42) + 0.28 * frac
        } else {
            rng.range(0.24, 0.68) + 0.25 * frac
        };

        let dir_xy = Vec3::new(az.cos(), az.sin(), 0.0);
        let p0 = origin;
        let p1 = sway(origin + dir_xy * (limb_len * 0.36) + Vec3::new(lean_x * 0.18, lean_y * 0.18, limb_len * elev * 0.55));
        let p2 = sway(origin + dir_xy * (limb_len * 0.72) + Vec3::new(lean_x * 0.32, lean_y * 0.32, limb_len * elev * 0.86 + rng.range(-0.25, 0.35)));
        let p3 = sway(origin + dir_xy * limb_len + Vec3::new(lean_x * 0.42, lean_y * 0.42, limb_len * elev * 0.92 + rng.range(-0.15, 0.45)));

        add_branch_tube(&mut mesh, &[p0, p1, p2, p3], &[base_r, base_r * 0.72, base_r * 0.44, base_r * 0.20], 5, op_id);

        // Add tuft cloud at primary branch tip
        tufts.push((p3, sp * rng.range(0.22, 0.34), h * rng.range(0.08, 0.14)));

        // 3 secondary gnarled boughs fanning off each primary limb
        let n_sub = 3usize;
        for si in 0..n_sub {
            let start = if si == 0 { p1 } else { p2 };
            let sub_az = az + rng.range(-0.85, 0.85) + (si as f64 - 1.0) * 0.52;
            let sub_len = limb_len * rng.range(0.36, 0.58);
            let sub_up = rng.range(0.08, 0.48) * sub_len;
            let sd = Vec3::new(sub_az.cos(), sub_az.sin(), 0.0);
            let q1 = sway(start + sd * (sub_len * 0.52) + Vec3::new(0.0, 0.0, sub_up * 0.65));
            let q2 = sway(start + sd * sub_len + Vec3::new(0.0, 0.0, sub_up));
            add_branch_tube(&mut mesh, &[start, q1, q2], &[base_r * 0.45, base_r * 0.24, base_r * 0.10], 4, op_id);

            // Painterly horizontal foliage pad around twig cluster (tiered Chinese ink-painting silhouette!)
            let pad_xy = sp * rng.range(0.18, 0.32);
            let pad_z = h * if is_pine { rng.range(0.045, 0.085) } else { rng.range(0.085, 0.16) };
            tufts.push((q2, pad_xy, pad_z));
            if si == 1 {
                tufts.push((q1 + Vec3::new(0.0, 0.0, 0.25), pad_xy * 0.85, pad_z * 0.85));
            }
        }
    }

    // Crown apex tuft
    let top_p = sway(Vec3::new(lean_x * 1.15, lean_y * 1.15, h * 0.88));
    tufts.push((top_p, sp * 0.36, h * 0.14));

    // 3. Populate thousands of crisp individual 3D curled leaves across the layered branch tufts!
    let target_leaves = leaf_count.clamp(120, 4000);
    let n_tufts = tufts.len().max(1);
    let base_leaf_sz = if is_pine {
        (sp * 0.105).clamp(0.22, 0.55)
    } else {
        (sp * 0.072).clamp(0.14, 0.34)
    };

    for li in 0..target_leaves {
        let (tc, r_xy, r_z) = tufts[li % n_tufts];
        // Shell-biased pancake distribution so leaves form crisp layered foliage pads with air gaps!
        let ang = rng.range(0.0, TAU);
        let rr = rng.f64().powf(0.55) * r_xy;
        let dz = (rng.f64() * 2.0 - 1.0) * r_z * (1.0 - 0.35 * (rr / r_xy.max(1e-6)));
        let mut lp = Vec3::new(tc.x + ang.cos() * rr, tc.y + ang.sin() * rr, tc.z + dz);

        // Micro-flutter per individual leaf in the breeze!
        if wind > 1e-4 {
            let fl_p = time * 2.8 + li as f64 * 0.37;
            lp.x += fl_p.sin() * 0.025 * wind;
            lp.z += (fl_p * 1.3).cos() * 0.018 * wind;
        }

        // Organic outward + slightly drooping natural leaf orientation
        let yaw = ang + rng.range(-1.2, 1.2);
        let pitch = rng.range(-0.62, 0.42);
        let roll = rng.range(-0.55, 0.55);
        let (sy, cy) = yaw.sin_cos();
        let (sp_a, cp_a) = pitch.sin_cos();
        let (sr, cr) = roll.sin_cos();

        let v_dir = Vec3::new(cy * cp_a, sy * cp_a, sp_a).normalized();
        let right0 = Vec3::new(-sy, cy, 0.0);
        let up0 = right0.cross(v_dir).normalized();
        let u_dir = (right0 * cr + up0 * sr).normalized();
        let n_dir = u_dir.cross(v_dir).normalized();

        let sz = base_leaf_sz * rng.range(0.72, 1.35);
        // Sun-kissed outer/upper leaves lean more fiery gold-vermilion; inner leaves richer deep crimson!
        let height_bias = ((lp.z - tc.z) / r_z.max(0.1) + 0.5).clamp(0.0, 1.0);
        let r_col = rng.f64() * 0.72 + height_bias * 0.28;
        let mat_id: u16 = if r_col < 0.38 {
            1
        } else if r_col < 0.76 {
            2
        } else {
            3
        };

        if is_pine {
            add_pine_spray_3d(&mut mesh, lp, u_dir, v_dir, n_dir, sz, mat_id, op_id);
        } else {
            add_maple_leaf_3d(&mut mesh, lp, u_dir, v_dir, n_dir, sz, mat_id, op_id);
        }
    }

    mesh
}

// ============================================================================
// 6. Animated Tumbling 3D Falling Autumn Leaves Cloud (`scatter_leaves`)
// ============================================================================

/// Generate `count` realistic sculpted 3D curled autumn maple leaves drifting & tumbling
/// continuously on sinusoidal mountain wind currents, plus floating leaves on the water surface!
#[allow(clippy::too_many_arguments)]
pub fn make_scatter_leaves(
    count: usize,
    center: Vec3,
    span_x: f64,
    span_y: f64,
    z_min: f64,
    z_max: f64,
    leaf_size: f64,
    time: f64,
    seed: u32,
    wind_x: f64,
    wind_y: f64,
    op_id: u32,
) -> PolyMesh {
    let n = count.clamp(1, 2000);
    let mut mesh = PolyMesh::new();
    mesh.materials = vec![
        Material {
            name: "fall_leaf_crimson".into(),
            color: [0.62, 0.048, 0.022, 1.0],
            metallic: 0.0,
            roughness: 0.38,
            subsurface: 0.92,
            shader: SHADER_FOLIAGE,
            shader_scale: 1.5,
            ..Material::default()
        },
        Material {
            name: "fall_leaf_scarlet".into(),
            color: [0.84, 0.145, 0.028, 1.0],
            metallic: 0.0,
            roughness: 0.36,
            subsurface: 0.95,
            shader: SHADER_FOLIAGE,
            shader_scale: 1.5,
            ..Material::default()
        },
        Material {
            name: "fall_leaf_gold".into(),
            color: [0.94, 0.38, 0.042, 1.0],
            metallic: 0.0,
            roughness: 0.34,
            subsurface: 0.96,
            shader: SHADER_FOLIAGE,
            shader_scale: 1.5,
            ..Material::default()
        },
    ];
    mesh.smooth_angle_deg = Some(0.0);
    mesh.weighted_normals = false;

    let mut rng = FastRng::new(seed as u64 ^ 0xD1B5_4A32_D192_ED03);
    let z_span = (z_max - z_min).max(1.0);
    let sx = span_x.max(1.0);
    let sy = span_y.max(1.0);

    for i in 0..n {
        let x0 = rng.range(-0.5, 0.5) * sx;
        let y0 = rng.range(-0.5, 0.5) * sy;
        let z0 = rng.range(0.0, z_span);
        let ph = rng.range(0.0, TAU);
        let swirl_f = rng.range(0.45, 1.15);
        let swirl_r = rng.range(0.45, 1.65);
        let fall_v = rng.range(0.42, 0.95);
        let sz = leaf_size * rng.range(0.70, 1.38);
        let mat_id = (i % 3) as u16;

        // 18% of leaves float poetically on the mirror water surface!
        let is_floating = (i % 11) < 2;
        let (pos, yaw, pitch, roll) = if is_floating {
            let fx = (x0 + wind_x * 0.22 * time + (time * 0.35 + ph).sin() * 0.4).rem_euclid(sx) - sx * 0.5;
            let fy = (y0 + wind_y * 0.22 * time + (time * 0.28 + ph).cos() * 0.4).rem_euclid(sy) - sy * 0.5;
            (
                Vec3::new(center.x + fx, center.y + fy, z_min + 0.025),
                ph + time * 0.18,
                0.04 * (time * 1.6 + ph).sin(),
                0.04 * (time * 1.3 + ph).cos(),
            )
        } else {
            let z = (z0 - fall_v * time).rem_euclid(z_span) + z_min;
            let wx = (x0 + wind_x * time + (time * swirl_f + ph).sin() * swirl_r).rem_euclid(sx) - sx * 0.5;
            let wy = (y0 + wind_y * time + (time * swirl_f * 0.82 + ph * 1.3).cos() * swirl_r).rem_euclid(sy) - sy * 0.5;
            let yaw = ph + time * rng.range(0.9, 2.2);
            let pitch = (time * rng.range(1.4, 3.1) + ph).sin() * 1.15;
            let roll = (time * rng.range(1.1, 2.6) + ph * 1.7).cos() * 1.35;
            (Vec3::new(center.x + wx, center.y + wy, z), yaw, pitch, roll)
        };

        let (sy_a, cy_a) = yaw.sin_cos();
        let (sp_a, cp_a) = pitch.sin_cos();
        let (sr_a, cr_a) = roll.sin_cos();
        let v_dir = Vec3::new(cy_a * cp_a, sy_a * cp_a, sp_a).normalized();
        let right0 = Vec3::new(-sy_a, cy_a, 0.0);
        let up0 = right0.cross(v_dir).normalized();
        let u_dir = (right0 * cr_a + up0 * sr_a).normalized();
        let n_dir = u_dir.cross(v_dir).normalized();

        add_maple_leaf_3d(&mut mesh, pos, u_dir, v_dir, n_dir, sz, mat_id, op_id);
    }

    mesh
}

// ============================================================================
// 7. Animated Luminous Spirit / Firefly Particle Cloud (`scatter_particles`)
// ============================================================================

/// Generate `count` glowing floating spirit motes / fireflies / golden embers drifting upward
/// in organic swirling vortex currents with gentle breathing luminescence pulsing.
#[allow(clippy::too_many_arguments)]
pub fn make_scatter_particles(
    count: usize,
    center: Vec3,
    span_x: f64,
    span_y: f64,
    z_min: f64,
    z_max: f64,
    radius: f64,
    time: f64,
    seed: u32,
    rise: f64,
    color: [f32; 3],
    emission: f32,
    op_id: u32,
) -> PolyMesh {
    let n = count.clamp(1, 2500);
    let mut mesh = PolyMesh::new();
    let em = emission.max(0.5);
    // 3 rich luminous tones around the requested base color (ivory-gold, warm amber, glowing honey-orange)
    mesh.materials = vec![
        Material {
            name: "particle_bright".into(),
            color: [color[0], color[1], color[2], 1.0],
            emission: [
                (color[0] * 1.05).min(1.0),
                (color[1] * 1.08).min(1.0),
                (color[2] * 1.25).min(1.0),
            ],
            emission_strength: em * 1.25,
            roughness: 0.2,
            ..Material::default()
        },
        Material {
            name: "particle_gold".into(),
            color: [color[0], color[1], color[2], 1.0],
            emission: color,
            emission_strength: em,
            roughness: 0.2,
            ..Material::default()
        },
        Material {
            name: "particle_ember".into(),
            color: [color[0], color[1] * 0.72, color[2] * 0.45, 1.0],
            emission: [color[0], color[1] * 0.68, color[2] * 0.36],
            emission_strength: em * 0.85,
            roughness: 0.2,
            ..Material::default()
        },
    ];
    mesh.smooth_angle_deg = Some(0.0);
    mesh.weighted_normals = false;

    let mut rng = FastRng::new(seed as u64 ^ 0x94D0_49BB_1331_11EB);
    let z_span = (z_max - z_min).max(1.0);
    let sx = span_x.max(1.0);
    let sy = span_y.max(1.0);

    for i in 0..n {
        let x0 = rng.range(-0.5, 0.5) * sx;
        let y0 = rng.range(-0.5, 0.5) * sy;
        let z0 = rng.range(0.0, z_span);
        let ph = rng.range(0.0, TAU);
        let freq = rng.range(0.32, 0.85);
        let orb_r = rng.range(0.35, 1.45);
        let spd = rise * rng.range(0.55, 1.45);
        let pulse_f = rng.range(0.9, 2.4);
        let pulse = 0.48 + 0.52 * (0.5 + 0.5 * (time * pulse_f + ph).sin());
        let r = radius * rng.range(0.55, 1.45) * pulse;

        let z = (z0 + spd * time).rem_euclid(z_span) + z_min;
        let x = center.x + x0 + (time * freq + ph).sin() * orb_r;
        let y = center.y + y0 + (time * freq * 0.86 + ph * 1.4).cos() * orb_r;
        let mat_id = (i % 3) as u16;

        // Crisp 6-vertex, 8-triangle octahedron (diamond light mote)
        let vp = mesh.add_vert(Vec3::new(x, y, z + r));
        let vm = mesh.add_vert(Vec3::new(x, y, z - r));
        let vx0 = mesh.add_vert(Vec3::new(x + r, y, z));
        let vx1 = mesh.add_vert(Vec3::new(x - r, y, z));
        let vy0 = mesh.add_vert(Vec3::new(x, y + r, z));
        let vy1 = mesh.add_vert(Vec3::new(x, y - r, z));
        add_mat_tri(&mut mesh, vx0, vy0, vp, mat_id, op_id);
        add_mat_tri(&mut mesh, vy0, vx1, vp, mat_id, op_id);
        add_mat_tri(&mut mesh, vx1, vy1, vp, mat_id, op_id);
        add_mat_tri(&mut mesh, vy1, vx0, vp, mat_id, op_id);
        add_mat_tri(&mut mesh, vy0, vx0, vm, mat_id, op_id);
        add_mat_tri(&mut mesh, vx1, vy0, vm, mat_id, op_id);
        add_mat_tri(&mut mesh, vy1, vx1, vm, mat_id, op_id);
        add_mat_tri(&mut mesh, vx0, vy1, vm, mat_id, op_id);
    }

    mesh
}

// ============================================================================
// 8. Sculpted Ribbon Cliff Waterfall (`waterfall`)
// ============================================================================

/// Generate a curving ribbon cliff waterfall descending from `z = height` down to `z = 0`,
/// with organic undulating streams & animated foam curtain shader (`SHADER_WATERFALL`).
pub fn make_waterfall(
    width: f64,
    height: f64,
    depth: f64,
    segs: usize,
    seed: u32,
    op_id: u32,
) -> PolyMesh {
    let sx = segs.clamp(6, 40);
    let sy = (segs * 2).clamp(12, 64);
    let mut mesh = PolyMesh::new();
    mesh.materials = vec![Material {
        name: "waterfall_foam".into(),
        color: [0.76, 0.82, 0.84, 1.0],
        metallic: 0.0,
        roughness: 0.25,
        coat: 0.45,
        coat_roughness: 0.12,
        shader: SHADER_WATERFALL,
        shader_scale: 0.75,
        ..Material::default()
    }];
    mesh.smooth_angle_deg = Some(60.0);
    mesh.weighted_normals = false;

    let mut grid = vec![vec![0usize; sx + 1]; sy + 1];
    for j in 0..=sy {
        // v = 0 at cliff crest, v = 1 at lake plunge pool
        let v = j as f64 / sy as f64;
        let z = height * (1.0 - v);
        // Parabolic gravity fall curving outward (-Y) then flaring gently at the splash pool!
        let y_curve = -depth * v.powf(0.62);
        let w_flare = width * (0.78 + 0.55 * v.powf(1.4));
        for i in 0..=sx {
            let u = i as f64 / sx as f64;
            let x = (u - 0.5) * w_flare;
            let ripple = (fbm2(u * 4.5, v * 3.0, seed, 3) - 0.5) * 0.65;
            let edge_tuck = (1.0 - (2.0 * u - 1.0).powi(4)).max(0.0);
            let y = y_curve - ripple * edge_tuck;
            grid[j][i] = mesh.add_vert(Vec3::new(x, y, z));
        }
    }
    for j in 0..sy {
        for i in 0..sx {
            add_mat_quad(&mut mesh, grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i], 0, op_id);
        }
    }
    mesh
}
