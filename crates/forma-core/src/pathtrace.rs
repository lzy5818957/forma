//! Pure-Rust, zero-dependency, multi-threaded physically-based GGX path tracer ("Tiny Cycles").
//!
//! Features:
//! - SAH-binned flat BVH with iterative traversal (handles 100k+ CAD triangles smoothly)
//! - Smooth interpolated per-corner normals + polygon-boundary edge mask for clean CAD wireframes
//! - Heitz (2018) GGX VNDF microfacet BRDF with Metallic, Clearcoat, IOR, Transmission, Emission & 3D micro-roughness
//! - Physical feathered gradient Area Softboxes (invisible to primary rays, reflected in chrome!), Spot & Point lights
//! - Perspective thin-lens camera with 9-blade polygonal bokeh Depth of Field
//! - Multi-pass output: `Pbr`, `Clay` (raytraced hemisphere AO), and `Wireframe` (reflective obsidian + luminous CAD edges)
//! - Full G-buffer (albedo, normal, linear depth) passed to `postfx` (A-Trous denoiser, AgX, 4-pt starlight streaks, bloom)

use crate::math::Vec3;
use crate::mesh::{Material, PolyMesh};
use crate::postfx::{draw_title_overlay, postprocess_frame};
use crate::studio::{ComputeDevice, PostConfig, RenderMode, StudioCamera, StudioConfig, StudioLight};

#[derive(Clone, Copy)]
struct F3(f32, f32, f32);

impl F3 {
    const ZERO: Self = Self(0.0, 0.0, 0.0);
    #[inline]
    fn from_vec3(v: Vec3) -> Self {
        Self(v.x as f32, v.y as f32, v.z as f32)
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1, self.2 + o.2)
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0, self.1 - o.1, self.2 - o.2)
    }
    #[inline]
    fn mul(self, s: f32) -> Self {
        Self(self.0 * s, self.1 * s, self.2 * s)
    }
    #[inline]
    fn mul3(self, o: Self) -> Self {
        Self(self.0 * o.0, self.1 * o.1, self.2 * o.2)
    }
    #[inline]
    fn dot(self, o: Self) -> f32 {
        self.0 * o.0 + self.1 * o.1 + self.2 * o.2
    }
    #[inline]
    fn cross(self, o: Self) -> Self {
        Self(
            self.1 * o.2 - self.2 * o.1,
            self.2 * o.0 - self.0 * o.2,
            self.0 * o.1 - self.1 * o.0,
        )
    }
    #[inline]
    fn len_sq(self) -> f32 {
        self.dot(self)
    }
    #[inline]
    fn len(self) -> f32 {
        self.len_sq().sqrt()
    }
    #[inline]
    fn norm(self) -> Self {
        let l = self.len();
        if l > 1e-12 {
            self.mul(1.0 / l)
        } else {
            Self(0.0, 0.0, 1.0)
        }
    }
    #[inline]
    fn min(self, o: Self) -> Self {
        Self(self.0.min(o.0), self.1.min(o.1), self.2.min(o.2))
    }
    #[inline]
    fn max(self, o: Self) -> Self {
        Self(self.0.max(o.0), self.1.max(o.1), self.2.max(o.2))
    }
    #[inline]
    fn get(self, ax: usize) -> f32 {
        match ax {
            0 => self.0,
            1 => self.1,
            _ => self.2,
        }
    }
    #[inline]
    fn to_arr(self) -> [f32; 3] {
        [self.0, self.1, self.2]
    }
    #[inline]
    fn max_comp(self) -> f32 {
        self.0.max(self.1).max(self.2)
    }
}

#[derive(Clone, Copy)]
struct Tri {
    p0: F3,
    e1: F3,
    e2: F3,
    n0: F3,
    n1: F3,
    n2: F3,
    gn: F3,
    mat_idx: u16,
    /// Bitmask of real polygon edges (bit0: v0-v1, bit1: v1-v2, bit2: v2-v0) for crisp wireframe!
    edge_mask: u8,
    /// True if triangle belongs to a stage/plinth surface (kept reflective in Wireframe mode).
    is_stage: bool,
}

impl Tri {
    #[inline]
    fn bounds(&self) -> (F3, F3) {
        let p1 = self.p0.add(self.e1);
        let p2 = self.p0.add(self.e2);
        let bmin = self.p0.min(p1).min(p2);
        let bmax = self.p0.max(p1).max(p2);
        (bmin, bmax)
    }
    #[inline]
    fn centroid(&self) -> F3 {
        let p1 = self.p0.add(self.e1);
        let p2 = self.p0.add(self.e2);
        self.p0.add(p1).add(p2).mul(1.0 / 3.0)
    }
}

#[derive(Clone, Copy)]
struct BvhNode {
    bmin: F3,
    bmax: F3,
    left_or_first: u32,
    count: u32, // 0 => internal node (left = left_or_first, right = left_or_first + 1)
}

struct Bvh {
    nodes: Vec<BvhNode>,
    tris: Vec<Tri>,
}

impl Bvh {
    fn build(mut tris: Vec<Tri>) -> Self {
        let n = tris.len();
        if n == 0 {
            return Self {
                nodes: Vec::new(),
                tris,
            };
        }
        let mut nodes = Vec::with_capacity(n * 2);
        let mut centroids: Vec<F3> = tris.iter().map(|t| t.centroid()).collect();
        let mut tbounds: Vec<(F3, F3)> = tris.iter().map(|t| t.bounds()).collect();
        nodes.push(BvhNode {
            bmin: F3::ZERO,
            bmax: F3::ZERO,
            left_or_first: 0,
            count: n as u32,
        });
        Self::subdivide(&mut nodes, &mut tris, &mut centroids, &mut tbounds, 0);
        Self { nodes, tris }
    }

    fn subdivide(
        nodes: &mut Vec<BvhNode>,
        tris: &mut [Tri],
        centroids: &mut [F3],
        tbounds: &mut [(F3, F3)],
        node_idx: usize,
    ) {
        let first = nodes[node_idx].left_or_first as usize;
        let count = nodes[node_idx].count as usize;
        let mut bmin = F3(f32::INFINITY, f32::INFINITY, f32::INFINITY);
        let mut bmax = F3(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        let mut cmin = bmin;
        let mut cmax = bmax;
        for i in first..first + count {
            bmin = bmin.min(tbounds[i].0);
            bmax = bmax.max(tbounds[i].1);
            cmin = cmin.min(centroids[i]);
            cmax = cmax.max(centroids[i]);
        }
        nodes[node_idx].bmin = bmin;
        nodes[node_idx].bmax = bmax;
        if count <= 4 {
            return;
        }

        // SAH binned split across 3 axes (8 bins)
        let mut best_axis = 0usize;
        let mut best_pos = 0.0f32;
        let mut best_cost = f32::INFINITY;
        const BINS: usize = 8;

        for ax in 0..3 {
            let lo = cmin.get(ax);
            let hi = cmax.get(ax);
            let span = hi - lo;
            if span < 1e-7 {
                continue;
            }
            let scale = BINS as f32 / span;
            let mut b_min = [F3(f32::INFINITY, f32::INFINITY, f32::INFINITY); BINS];
            let mut b_max = [F3(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY); BINS];
            let mut b_cnt = [0usize; BINS];
            for i in first..first + count {
                let bi = (((centroids[i].get(ax) - lo) * scale) as usize).min(BINS - 1);
                b_cnt[bi] += 1;
                b_min[bi] = b_min[bi].min(tbounds[i].0);
                b_max[bi] = b_max[bi].max(tbounds[i].1);
            }

            let mut left_area = [0.0f32; BINS - 1];
            let mut left_cnt = [0usize; BINS - 1];
            let mut lmin = F3(f32::INFINITY, f32::INFINITY, f32::INFINITY);
            let mut lmax = F3(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            let mut lsum = 0usize;
            for i in 0..BINS - 1 {
                lsum += b_cnt[i];
                lmin = lmin.min(b_min[i]);
                lmax = lmax.max(b_max[i]);
                left_cnt[i] = lsum;
                left_area[i] = if lsum > 0 { box_area(lmin, lmax) } else { 0.0 };
            }

            let mut rmin = F3(f32::INFINITY, f32::INFINITY, f32::INFINITY);
            let mut rmax = F3(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            let mut rsum = 0usize;
            for i in (0..BINS - 1).rev() {
                rsum += b_cnt[i + 1];
                rmin = rmin.min(b_min[i + 1]);
                rmax = rmax.max(b_max[i + 1]);
                let ra = if rsum > 0 { box_area(rmin, rmax) } else { 0.0 };
                if left_cnt[i] > 0 && rsum > 0 {
                    let cost = left_cnt[i] as f32 * left_area[i] + rsum as f32 * ra;
                    if cost < best_cost {
                        best_cost = cost;
                        best_axis = ax;
                        best_pos = lo + (i + 1) as f32 * (span / BINS as f32);
                    }
                }
            }
        }

        let parent_cost = count as f32 * box_area(bmin, bmax);
        if best_cost >= parent_cost * 0.99 && count <= 12 {
            return;
        }

        // Partition in place
        let mut i = first;
        let mut j = first + count;
        while i < j {
            if centroids[i].get(best_axis) < best_pos {
                i += 1;
            } else {
                j -= 1;
                tris.swap(i, j);
                centroids.swap(i, j);
                tbounds.swap(i, j);
            }
        }
        let mut left_count = i - first;
        if left_count == 0 || left_count == count {
            left_count = count / 2;
        }

        let left_idx = nodes.len();
        nodes.push(BvhNode {
            bmin: F3::ZERO,
            bmax: F3::ZERO,
            left_or_first: first as u32,
            count: left_count as u32,
        });
        nodes.push(BvhNode {
            bmin: F3::ZERO,
            bmax: F3::ZERO,
            left_or_first: (first + left_count) as u32,
            count: (count - left_count) as u32,
        });
        nodes[node_idx].left_or_first = left_idx as u32;
        nodes[node_idx].count = 0;

        Self::subdivide(nodes, tris, centroids, tbounds, left_idx);
        Self::subdivide(nodes, tris, centroids, tbounds, left_idx + 1);
    }

    #[inline]
    fn intersect(&self, ro: F3, rd: F3, t_max: f32) -> Option<Hit> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_d = F3(
            if rd.0.abs() > 1e-12 { 1.0 / rd.0 } else { 1e12 },
            if rd.1.abs() > 1e-12 { 1.0 / rd.1 } else { 1e12 },
            if rd.2.abs() > 1e-12 { 1.0 / rd.2 } else { 1e12 },
        );
        let mut best_t = t_max;
        let mut hit: Option<Hit> = None;
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        let mut cur = 0u32;

        loop {
            let node = &self.nodes[cur as usize];
            if node.count > 0 {
                let start = node.left_or_first as usize;
                let end = start + node.count as usize;
                for ti in start..end {
                    let tri = &self.tris[ti];
                    if let Some((t, u, v)) = intersect_tri(ro, rd, tri, best_t) {
                        best_t = t;
                        hit = Some(Hit {
                            t,
                            u,
                            v,
                            tri_idx: ti,
                        });
                    }
                }
                if sp == 0 {
                    break;
                }
                sp -= 1;
                cur = stack[sp];
            } else {
                let l = node.left_or_first;
                let r = l + 1;
                let tl = intersect_aabb(ro, inv_d, self.nodes[l as usize].bmin, self.nodes[l as usize].bmax, best_t);
                let tr = intersect_aabb(ro, inv_d, self.nodes[r as usize].bmin, self.nodes[r as usize].bmax, best_t);
                match (tl, tr) {
                    (Some(dl), Some(dr)) => {
                        if dl < dr {
                            if sp < 64 {
                                stack[sp] = r;
                                sp += 1;
                            }
                            cur = l;
                        } else {
                            if sp < 64 {
                                stack[sp] = l;
                                sp += 1;
                            }
                            cur = r;
                        }
                    }
                    (Some(_), None) => cur = l,
                    (None, Some(_)) => cur = r,
                    (None, None) => {
                        if sp == 0 {
                            break;
                        }
                        sp -= 1;
                        cur = stack[sp];
                    }
                }
            }
        }
        hit
    }

    #[inline]
    fn occluded(&self, ro: F3, rd: F3, t_max: f32) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let inv_d = F3(
            if rd.0.abs() > 1e-12 { 1.0 / rd.0 } else { 1e12 },
            if rd.1.abs() > 1e-12 { 1.0 / rd.1 } else { 1e12 },
            if rd.2.abs() > 1e-12 { 1.0 / rd.2 } else { 1e12 },
        );
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        let mut cur = 0u32;
        loop {
            let node = &self.nodes[cur as usize];
            if node.count > 0 {
                let start = node.left_or_first as usize;
                let end = start + node.count as usize;
                for ti in start..end {
                    if intersect_tri(ro, rd, &self.tris[ti], t_max).is_some() {
                        return true;
                    }
                }
                if sp == 0 {
                    break;
                }
                sp -= 1;
                cur = stack[sp];
            } else {
                let l = node.left_or_first;
                let r = l + 1;
                let hl = intersect_aabb(ro, inv_d, self.nodes[l as usize].bmin, self.nodes[l as usize].bmax, t_max).is_some();
                let hr = intersect_aabb(ro, inv_d, self.nodes[r as usize].bmin, self.nodes[r as usize].bmax, t_max).is_some();
                match (hl, hr) {
                    (true, true) => {
                        if sp < 64 {
                            stack[sp] = r;
                            sp += 1;
                        }
                        cur = l;
                    }
                    (true, false) => cur = l,
                    (false, true) => cur = r,
                    (false, false) => {
                        if sp == 0 {
                            break;
                        }
                        sp -= 1;
                        cur = stack[sp];
                    }
                }
            }
        }
        false
    }
}

#[inline]
fn box_area(bmin: F3, bmax: F3) -> f32 {
    let e = bmax.sub(bmin);
    (e.0 * e.1 + e.1 * e.2 + e.2 * e.0).max(0.0)
}

#[inline]
fn intersect_aabb(ro: F3, inv_d: F3, bmin: F3, bmax: F3, t_max: f32) -> Option<f32> {
    let tx0 = (bmin.0 - ro.0) * inv_d.0;
    let tx1 = (bmax.0 - ro.0) * inv_d.0;
    let ty0 = (bmin.1 - ro.1) * inv_d.1;
    let ty1 = (bmax.1 - ro.1) * inv_d.1;
    let tz0 = (bmin.2 - ro.2) * inv_d.2;
    let tz1 = (bmax.2 - ro.2) * inv_d.2;
    let tmin = tx0.min(tx1).max(ty0.min(ty1)).max(tz0.min(tz1)).max(1e-5);
    let tmax = tx0.max(tx1).min(ty0.max(ty1)).min(tz0.max(tz1)).min(t_max);
    if tmax >= tmin { Some(tmin) } else { None }
}

#[inline]
fn intersect_tri(ro: F3, rd: F3, tri: &Tri, t_max: f32) -> Option<(f32, f32, f32)> {
    let h = rd.cross(tri.e2);
    let a = tri.e1.dot(h);
    if a.abs() < 1e-10 {
        return None;
    }
    let f = 1.0 / a;
    let s = ro.sub(tri.p0);
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(tri.e1);
    let v = f * rd.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * tri.e2.dot(q);
    if t > 1e-4 && t < t_max {
        Some((t, u, v))
    } else {
        None
    }
}

struct Hit {
    t: f32,
    u: f32,
    v: f32,
    tri_idx: usize,
}

#[derive(Clone, Copy)]
struct AreaCard {
    pos: F3,
    right: F3,
    up: F3,
    normal: F3,
    half_w: f32,
    half_h: f32,
    area: f32,
    color: F3,
    strength: f32,
    gradient: bool,
    camera_visible: bool,
}

impl AreaCard {
    fn from_light(
        pos: Vec3,
        target: Vec3,
        width: f64,
        height: f64,
        color: [f32; 3],
        strength: f32,
        gradient: bool,
        camera_visible: bool,
    ) -> Self {
        let p = F3::from_vec3(pos);
        let t = F3::from_vec3(target);
        let normal = t.sub(p).norm();
        let ref_up = if normal.2.abs() < 0.96 {
            F3(0.0, 0.0, 1.0)
        } else {
            F3(0.0, 1.0, 0.0)
        };
        let right = normal.cross(ref_up).norm();
        let up = right.cross(normal).norm();
        let w = (width as f32).max(1e-4);
        let h = (height as f32).max(1e-4);
        Self {
            pos: p,
            right,
            up,
            normal,
            half_w: w * 0.5,
            half_h: h * 0.5,
            area: w * h,
            color: F3(color[0], color[1], color[2]),
            strength,
            gradient,
            camera_visible,
        }
    }

    #[inline]
    fn eval_emission(&self, lu: f32, lv: f32) -> F3 {
        let falloff = if self.gradient {
            // Smooth cubic EASE feathering across both U and V -> silky liquid-chrome reflections!
            let fu = (1.0 - lu.abs()).clamp(0.0, 1.0);
            let fv = (1.0 - lv.abs()).clamp(0.0, 1.0);
            let su = fu * fu * (3.0 - 2.0 * fu);
            let sv = fv * fv * (3.0 - 2.0 * fv);
            su * sv
        } else {
            1.0
        };
        self.color.mul(self.strength * falloff)
    }

    #[inline]
    fn intersect(&self, ro: F3, rd: F3, t_max: f32, is_primary: bool) -> Option<(f32, F3)> {
        if is_primary && !self.camera_visible {
            return None;
        }
        let denom = rd.dot(self.normal);
        // Emit from front side facing the scene (normal points toward target, so ray going toward light has rd.dot(normal) < 0)
        if denom >= -1e-6 {
            return None;
        }
        let t = self.pos.sub(ro).dot(self.normal) / denom;
        if t <= 1e-4 || t >= t_max {
            return None;
        }
        let hit_p = ro.add(rd.mul(t)).sub(self.pos);
        let lu = hit_p.dot(self.right) / self.half_w;
        let lv = hit_p.dot(self.up) / self.half_h;
        if lu.abs() <= 1.0 && lv.abs() <= 1.0 {
            Some((t, self.eval_emission(lu, lv)))
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
struct SpotLight {
    pos: F3,
    dir: F3,
    color: F3,
    energy: f32,
    cos_outer: f32,
    cos_inner: f32,
    radius: f32,
}

#[derive(Clone, Copy)]
struct PointLight {
    pos: F3,
    color: F3,
    energy: f32,
    radius: f32,
}

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    #[inline]
    fn new(seed: u64) -> Self {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        s ^= s >> 30;
        s = s.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        s ^= s >> 27;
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
    fn f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }
}

#[inline]
fn build_onb(n: F3) -> (F3, F3) {
    let sign = if n.2 >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + n.2);
    let b = n.0 * n.1 * a;
    let t = F3(1.0 + sign * n.0 * n.0 * a, sign * b, -sign * n.0);
    let bt = F3(b, sign + n.1 * n.1 * a, -n.1);
    (t, bt)
}

#[inline]
fn hash3(ix: i32, iy: i32, iz: i32) -> f32 {
    let mut h = (ix.wrapping_mul(374_761_393))
        ^ (iy.wrapping_mul(668_265_263))
        ^ (iz.wrapping_mul(1_274_126_177));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) as u32 & 0xFFFF) as f32 * (1.0 / 65535.0)
}

/// Fast 3D procedural value noise [0..1] for micro-roughness (obsidian stone & hand-polished chrome).
fn value_noise_3d(p: F3) -> f32 {
    let ix = p.0.floor() as i32;
    let iy = p.1.floor() as i32;
    let iz = p.2.floor() as i32;
    let fx = p.0 - ix as f32;
    let fy = p.1 - iy as f32;
    let fz = p.2 - iz as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let c000 = hash3(ix, iy, iz);
    let c100 = hash3(ix + 1, iy, iz);
    let c010 = hash3(ix, iy + 1, iz);
    let c110 = hash3(ix + 1, iy + 1, iz);
    let c001 = hash3(ix, iy, iz + 1);
    let c101 = hash3(ix + 1, iy, iz + 1);
    let c011 = hash3(ix, iy + 1, iz + 1);
    let c111 = hash3(ix + 1, iy + 1, iz + 1);

    let x00 = c000 + (c100 - c000) * ux;
    let x10 = c010 + (c110 - c010) * ux;
    let x01 = c001 + (c101 - c001) * ux;
    let x11 = c011 + (c111 - c011) * ux;
    let y0 = x00 + (x10 - x00) * uy;
    let y1 = x01 + (x11 - x01) * uy;
    y0 + (y1 - y0) * uz
}

/// Heitz (2018) GGX Visible Normal Distribution Function (VNDF) importance sampling in local tangent frame (+Z = normal).
#[inline]
fn sample_ggx_vndf(ve: F3, alpha: f32, u1: f32, u2: f32) -> F3 {
    let vh = F3(alpha * ve.0, alpha * ve.1, ve.2).norm();
    let lensq = vh.0 * vh.0 + vh.1 * vh.1;
    let t1 = if lensq > 1e-12 {
        F3(-vh.1, vh.0, 0.0).mul(1.0 / lensq.sqrt())
    } else {
        F3(1.0, 0.0, 0.0)
    };
    let t2 = vh.cross(t1);
    let r = u1.clamp(0.0, 0.999_999).sqrt();
    let phi = 2.0 * std::f32::consts::PI * u2;
    let px = r * phi.cos();
    let mut py = r * phi.sin();
    let s = 0.5 * (1.0 + vh.2);
    py = (1.0 - s) * (1.0 - px * px).max(0.0).sqrt() + s * py;
    let pz = (1.0 - px * px - py * py).max(0.0).sqrt();
    let nh = t1.mul(px).add(t2.mul(py)).add(vh.mul(pz));
    F3(alpha * nh.0, alpha * nh.1, nh.2.max(1e-5)).norm()
}

#[inline]
fn ggx_d(ndh: f32, alpha2: f32) -> f32 {
    let d = ndh * ndh * (alpha2 - 1.0) + 1.0;
    alpha2 / (std::f32::consts::PI * d * d + 1e-7)
}

#[inline]
fn smith_g1(ndv: f32, alpha2: f32) -> f32 {
    2.0 * ndv / (ndv + (alpha2 + (1.0 - alpha2) * ndv * ndv).max(1e-7).sqrt())
}

#[inline]
fn fresnel_schlick(f0: F3, cos_theta: f32) -> F3 {
    let m = (1.0 - cos_theta).clamp(0.0, 1.0);
    let m5 = m * m * m * m * m;
    F3(
        f0.0 + (1.0 - f0.0) * m5,
        f0.1 + (1.0 - f0.1) * m5,
        f0.2 + (1.0 - f0.2) * m5,
    )
}

#[inline]
fn sample_cosine_hemisphere(u1: f32, u2: f32) -> F3 {
    let r = u1.clamp(0.0, 1.0).sqrt();
    let phi = 2.0 * std::f32::consts::PI * u2;
    F3(r * phi.cos(), r * phi.sin(), (1.0 - u1).max(0.0).sqrt())
}

/// Evaluate combined GGX specular + Lambertian diffuse + Clearcoat BRDF for direct lighting NEE.
#[inline]
fn eval_brdf(n: F3, v: F3, l: F3, base: F3, metallic: f32, rough: f32, coat: f32, coat_rough: f32, ior: f32) -> F3 {
    let ndl = n.dot(l);
    let ndv = n.dot(v);
    if ndl <= 1e-5 || ndv <= 1e-5 {
        return F3::ZERO;
    }
    let h = v.add(l).norm();
    let ndh = n.dot(h).max(0.0);
    let vdh = v.dot(h).max(0.0);

    let r_diel = ((ior - 1.0) / (ior + 1.0)).powi(2).clamp(0.02, 0.2);
    let f0 = F3(
        r_diel * (1.0 - metallic) + base.0 * metallic,
        r_diel * (1.0 - metallic) + base.1 * metallic,
        r_diel * (1.0 - metallic) + base.2 * metallic,
    );
    let f = fresnel_schlick(f0, vdh);
    let alpha = (rough * rough).max(0.0025);
    let alpha2 = alpha * alpha;
    let d = ggx_d(ndh, alpha2);
    let g = smith_g1(ndv, alpha2) * smith_g1(ndl, alpha2);
    let spec = f.mul((d * g / (4.0 * ndv * ndl + 1e-6)).min(40.0));

    let kd = F3(1.0 - f.0, 1.0 - f.1, 1.0 - f.2).mul(1.0 - metallic);
    let diff = base.mul3(kd).mul(1.0 / std::f32::consts::PI);

    let mut total = diff.add(spec);
    if coat > 1e-3 {
        let ca = (coat_rough * coat_rough).max(0.0015);
        let ca2 = ca * ca;
        let cd = ggx_d(ndh, ca2);
        let cg = smith_g1(ndv, ca2) * smith_g1(ndl, ca2);
        let cf = 0.04 + 0.96 * (1.0 - vdh).clamp(0.0, 1.0).powi(5);
        let cspec = (cd * cg * cf * coat / (4.0 * ndv * ndl + 1e-6)).min(35.0);
        total = total.mul(1.0 - coat * cf).add(F3(cspec, cspec, cspec));
    }
    total
}

/// Sample polygonal bokeh disk (e.g., 9-blade luxury cinema lens aperture).
#[inline]
fn sample_bokeh_disk(blades: u32, u1: f32, u2: f32) -> (f32, f32) {
    let r = u1.sqrt();
    let theta = 2.0 * std::f32::consts::PI * u2;
    if blades >= 3 && blades <= 16 {
        let n = blades as f32;
        let sector = std::f32::consts::TAU / n;
        let local = (theta % sector) - sector * 0.5;
        let poly_r = (sector * 0.5).cos() / local.cos().max(0.1);
        let rr = r * poly_r;
        (rr * theta.cos(), rr * theta.sin())
    } else {
        (r * theta.cos(), r * theta.sin())
    }
}

struct PreparedScene {
    bvh: Bvh,
    mats: Vec<Material>,
    areas: Vec<AreaCard>,
    spots: Vec<SpotLight>,
    points: Vec<PointLight>,
    cam: StudioCamera,
    world_col: F3,
    world_str: f32,
    sky: crate::studio::SkyConfig,
    time_sec: f32,
}

fn prepare_scene(parts: &[(&str, &PolyMesh)], studio: &StudioConfig) -> Result<PreparedScene, String> {
    let mut tris = Vec::new();
    let mut mats = Vec::new();
    let mut g_min = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut g_max = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);

    for &(part_name, mesh) in parts {
        if mesh.faces.is_empty() || mesh.verts.is_empty() {
            continue;
        }
        let lname = part_name.to_lowercase();
        let is_stage = lname.contains("plinth") || lname.contains("floor") || lname.contains("stage") || lname.contains("pedestal") || lname.contains("base");

        // Auto-smooth 32° by default in PBR renderer unless explicitly set on mesh (boxes stay crisp, cylinders become silky!)
        let mut smoothed_mesh;
        let m_ref = if mesh.smooth_angle_deg.is_none() {
            smoothed_mesh = mesh.clone();
            smoothed_mesh.smooth_angle_deg = Some(32.0);
            smoothed_mesh.weighted_normals = true;
            &smoothed_mesh
        } else {
            mesh
        };

        let corner_n = m_ref.compute_corner_normals();
        let mat_base = mats.len();
        if m_ref.materials.is_empty() {
            mats.push(Material::default());
        } else {
            mats.extend(m_ref.materials.iter().cloned());
        }

        for &v in &m_ref.verts {
            g_min = Vec3::new(g_min.x.min(v.x), g_min.y.min(v.y), g_min.z.min(v.z));
            g_max = Vec3::new(g_max.x.max(v.x), g_max.y.max(v.y), g_max.z.max(v.z));
        }

        for (fi, f) in m_ref.faces.iter().enumerate() {
            let gn = m_ref.face_normal(fi);
            if gn.len_sq() <= 1e-18 || f.verts.len() < 3 {
                continue;
            }
            let mat_idx = (mat_base + (f.mat_id as usize).min(m_ref.materials.len().saturating_sub(1))) as u16;
            let k = f.verts.len();
            let cns = &corner_n[fi];

            // Build lookup from vertex index in face -> corner normal & polygon adjacency for edge_mask
            let find_corner = |vi: usize| -> usize {
                f.verts.iter().position(|&x| x == vi).unwrap_or(0)
            };
            let is_poly_edge = |ci_a: usize, ci_b: usize| -> bool {
                (ci_a + 1) % k == ci_b || (ci_b + 1) % k == ci_a
            };

            let gn_f = F3::from_vec3(gn);
            for [a, b, c] in m_ref.triangulate_face(fi) {
                let ca = find_corner(a);
                let cb = find_corner(b);
                let cc = find_corner(c);
                let p0 = F3::from_vec3(m_ref.verts[a]);
                let p1 = F3::from_vec3(m_ref.verts[b]);
                let p2 = F3::from_vec3(m_ref.verts[c]);
                let e1 = p1.sub(p0);
                let e2 = p2.sub(p0);
                if e1.cross(e2).len_sq() <= 1e-20 {
                    continue;
                }
                let mut mask = 0u8;
                if is_poly_edge(ca, cb) { mask |= 1; }
                if is_poly_edge(cb, cc) { mask |= 2; }
                if is_poly_edge(cc, ca) { mask |= 4; }

                tris.push(Tri {
                    p0,
                    e1,
                    e2,
                    n0: F3::from_vec3(cns[ca]).norm(),
                    n1: F3::from_vec3(cns[cb]).norm(),
                    n2: F3::from_vec3(cns[cc]).norm(),
                    gn: gn_f,
                    mat_idx,
                    edge_mask: mask,
                    is_stage,
                });
            }
        }
    }

    if tris.is_empty() {
        return Err("cannot path-trace empty scene".into());
    }

    let center = (g_min + g_max) * 0.5;
    let span = (g_max - g_min).len().max(1e-3);

    // Camera (use explicit studio camera, or auto-frame a dramatic 3/4 luxury shot)
    let cam = studio.camera.clone().unwrap_or_else(|| StudioCamera {
        pos: center + Vec3::new(-span * 1.15, -span * 1.65, span * 0.58),
        target: center,
        up: Vec3::Z,
        lens_mm: 65.0,
        fstop: 5.6,
        focus_dist: None,
        blades: 9,
    });

    // Lights (use explicit lights, or auto-build a luxury 4-softbox studio rig scaled to scene!)
    let mut areas = Vec::new();
    let mut spots = Vec::new();
    let mut points = Vec::new();

    if studio.lights.is_empty() && !studio.sky.enabled {
        // Default Cartier/Jewelry Obsidian Studio Softbox Rig
        let s = span;
        areas.push(AreaCard::from_light(
            center + Vec3::new(-s * 0.5, -s * 0.5, s * 1.8),
            center,
            s * 2.4,
            s * 0.65,
            [0.96, 0.985, 1.0],
            14.0,
            true,
            false,
        ));
        areas.push(AreaCard::from_light(
            center + Vec3::new(-s * 1.8, -s * 1.5, s * 0.7),
            center,
            s * 1.9,
            s * 1.4,
            [0.94, 0.97, 1.0],
            6.5,
            true,
            false,
        ));
        areas.push(AreaCard::from_light(
            center + Vec3::new(s * 1.6, -s * 1.6, s * 0.6),
            center,
            s * 1.8,
            s * 1.2,
            [0.90, 0.94, 0.99],
            3.5,
            true,
            false,
        ));
        areas.push(AreaCard::from_light(
            center + Vec3::new(s * 1.4, s * 1.2, s * 1.1),
            center,
            s * 0.55,
            s * 2.0,
            [0.86, 0.94, 1.0],
            22.0,
            true,
            false,
        ));
        areas.push(AreaCard::from_light(
            center + Vec3::new(-s * 1.3, s * 1.3, s * 1.1),
            center,
            s * 0.55,
            s * 1.8,
            [0.93, 0.96, 1.0],
            16.0,
            true,
            false,
        ));
    } else {
        for l in &studio.lights {
            match *l {
                StudioLight::Area { pos, target, width, height, color, strength, gradient, camera_visible } => {
                    areas.push(AreaCard::from_light(pos, target, width, height, color, strength, gradient, camera_visible));
                }
                StudioLight::Spot { pos, target, color, energy, angle_deg, blend, radius } => {
                    let p = F3::from_vec3(pos);
                    let dir = F3::from_vec3(target).sub(p).norm();
                    let half_rad = (angle_deg.clamp(1.0, 175.0) * 0.5).to_radians() as f32;
                    let cos_outer = half_rad.cos();
                    let cos_inner = (half_rad * (1.0 - blend.clamp(0.0, 0.99) as f32)).cos();
                    spots.push(SpotLight {
                        pos: p,
                        dir,
                        color: F3(color[0], color[1], color[2]),
                        energy,
                        cos_outer,
                        cos_inner,
                        radius: radius as f32,
                    });
                }
                StudioLight::Point { pos, color, energy, radius } => {
                    points.push(PointLight {
                        pos: F3::from_vec3(pos),
                        color: F3(color[0], color[1], color[2]),
                        energy,
                        radius: radius as f32,
                    });
                }
            }
        }
    }

    let bvh = Bvh::build(tris);
    Ok(PreparedScene {
        bvh,
        mats,
        areas,
        spots,
        points,
        cam,
        world_col: F3(studio.world_color[0], studio.world_color[1], studio.world_color[2]),
        world_str: studio.world_strength,
        sky: studio.sky.clone(),
        time_sec: studio.time_sec,
    })
}

fn eval_cpu_sky(sc: &PreparedScene, rd: F3, include_disc: bool) -> F3 {
    if !sc.sky.enabled {
        return sc.world_col.mul(sc.world_str);
    }
    let sun_dir = F3::from_vec3(sc.sky.sun_dir).norm();
    let elev = rd.2.clamp(0.0, 1.0);
    let h_t = (1.0 - elev).powf(2.6);
    let zen = F3(sc.sky.zenith[0], sc.sky.zenith[1], sc.sky.zenith[2]);
    let hor = F3(sc.sky.horizon[0], sc.sky.horizon[1], sc.sky.horizon[2]);
    let haze = F3(sc.sky.haze[0], sc.sky.haze[1], sc.sky.haze[2]);
    let sun_col = F3(sc.sky.sun_color[0], sc.sky.sun_color[1], sc.sky.sun_color[2]);
    let mut sky = zen.mul(1.0 - h_t).add(hor.mul(h_t));
    let mu = rd.dot(sun_dir).max(0.0);
    sky = sky.add(haze.mul(mu.powf(6.0) * 0.62)).add(sun_col.mul(mu.powf(64.0) * 2.4));
    if include_disc && sc.sky.sun_energy > 1e-4 {
        let cos_r = sc.sky.sun_radius_deg.clamp(0.1, 15.0).to_radians().cos();
        if mu > cos_r {
            sky = sky.add(sun_col.mul(sc.sky.sun_energy * 2.8));
        }
    }
    sky
}

fn trace_pbr(
    sc: &PreparedScene,
    mut ro: F3,
    mut rd: F3,
    rng: &mut Rng,
    max_bounces: usize,
) -> (F3, F3, F3, f32) {
    let mut radiance = F3::ZERO;
    let mut throughput = F3(1.0, 1.0, 1.0);
    let mut g_albedo = F3::ZERO;
    let mut g_normal = F3(0.0, 0.0, 1.0);
    let mut g_depth = f32::INFINITY;
    let mut last_was_specular = true;

    for bounce in 0..max_bounces {
        let is_primary = bounce == 0;
        let hit_opt = sc.bvh.intersect(ro, rd, f32::INFINITY);
        let t_geom = hit_opt.as_ref().map_or(f32::INFINITY, |h| h.t);

        // Check ray intersection against physical softbox area lights!
        let mut best_area_t = t_geom;
        let mut area_hit_em: Option<F3> = None;
        for ac in &sc.areas {
            if let Some((ta, em)) = ac.intersect(ro, rd, best_area_t, is_primary) {
                best_area_t = ta;
                area_hit_em = Some(em);
            }
        }
        if let Some(em) = area_hit_em {
            // Only accumulate area light directly on specular/primary bounces to avoid double-counting NEE!
            if last_was_specular || is_primary {
                radiance = radiance.add(throughput.mul3(em));
            }
            break;
        }

        let Some(hit) = hit_opt else {
            radiance = radiance.add(throughput.mul3(eval_cpu_sky(sc, rd, is_primary || last_was_specular)));
            break;
        };

        let tri = &sc.bvh.tris[hit.tri_idx];
        let mat = &sc.mats[tri.mat_idx as usize];
        let w_bary = 1.0 - hit.u - hit.v;
        let mut n = tri.n0.mul(w_bary).add(tri.n1.mul(hit.u)).add(tri.n2.mul(hit.v)).norm();
        let mut gn = tri.gn;
        let front_face = rd.dot(gn) < 0.0;
        if !front_face {
            gn = gn.mul(-1.0);
        }
        if n.dot(gn) < 0.0 {
            n = n.mul(-1.0);
        }
        let hit_p = ro.add(rd.mul(hit.t));
        let v = rd.mul(-1.0);

        let base = F3(mat.color[0], mat.color[1], mat.color[2]);
        let metallic = mat.metallic.clamp(0.0, 1.0);
        let mut rough = mat.roughness.clamp(0.012, 1.0);
        if mat.micro_roughness > 1e-4 {
            let nval = value_noise_3d(hit_p.mul(18.0));
            rough = (rough + (nval - 0.5) * mat.micro_roughness).clamp(0.01, 0.98);
        }
        let coat = mat.coat.clamp(0.0, 1.0);
        let coat_rough = mat.coat_roughness.clamp(0.008, 1.0);
        let ior = mat.ior.clamp(1.01, 3.0);

        if is_primary {
            g_albedo = base;
            g_normal = n;
            g_depth = hit.t;
        }

        // Emissive mesh (e.g., diamond stardust bokeh motes!)
        if mat.emission_strength > 1e-4 {
            let em = F3(mat.emission[0], mat.emission[1], mat.emission[2]).mul(mat.emission_strength);
            radiance = radiance.add(throughput.mul3(em));
            break;
        }

        let shadow_ro = hit_p.add(gn.mul(2e-4));

        // Direct Directional Sun NEE (CPU parity)
        if sc.sky.enabled && sc.sky.sun_energy > 1e-4 && mat.transmission < 0.5 {
            let sun_dir = F3::from_vec3(sc.sky.sun_dir).norm();
            let sun_li = F3(sc.sky.sun_color[0], sc.sky.sun_color[1], sc.sky.sun_color[2]).mul(sc.sky.sun_energy);
            let ndl = n.dot(sun_dir);
            if ndl > 1e-4 {
                if !sc.bvh.occluded(shadow_ro, sun_dir, 420.0) {
                    let brdf = eval_brdf(n, v, sun_dir, base, metallic, rough, coat, coat_rough, ior);
                    radiance = radiance.add(throughput.mul3(brdf.mul3(sun_li).mul(ndl)));
                }
            } else if mat.subsurface > 1e-4 {
                let back_ndl = (-ndl).max(0.0);
                if !sc.bvh.occluded(hit_p.add(sun_dir.mul(1.5e-3)), sun_dir, 420.0) {
                    radiance = radiance.add(throughput.mul3(base.mul3(sun_li).mul(mat.subsurface * 0.42 * back_ndl)));
                }
            }
        }

        // Direct light Next-Event Estimation (NEE) for diffuse & glossy-rough surfaces
        let use_nee_areas = rough >= 0.08 && mat.transmission < 0.5;
        if use_nee_areas {
            for ac in &sc.areas {
                let su = rng.f32() * 2.0 - 1.0;
                let sv = rng.f32() * 2.0 - 1.0;
                let lp = ac.pos.add(ac.right.mul(su * ac.half_w)).add(ac.up.mul(sv * ac.half_h));
                let to_l = lp.sub(shadow_ro);
                let dist2 = to_l.len_sq();
                let dist = dist2.sqrt();
                let ldir = to_l.mul(1.0 / dist.max(1e-6));
                let cos_l = (-ldir.dot(ac.normal)).max(0.0);
                let ndl = n.dot(ldir);
                if ndl > 1e-4 && cos_l > 1e-4 && !sc.bvh.occluded(shadow_ro, ldir, dist - 3e-4) {
                    let le = ac.eval_emission(su, sv);
                    let brdf = eval_brdf(n, v, ldir, base, metallic, rough, coat, coat_rough, ior);
                    let geom = (ndl * cos_l * ac.area / dist2.max(1e-4)).min(12.0);
                    radiance = radiance.add(throughput.mul3(brdf.mul3(le).mul(geom)));
                }
            }
        }

        // Spot lights NEE
        for sp in &sc.spots {
            let jitter = if sp.radius > 1e-4 {
                let (t1, t2) = build_onb(sp.dir);
                let (dx, dy) = sample_bokeh_disk(0, rng.f32(), rng.f32());
                t1.mul(dx * sp.radius).add(t2.mul(dy * sp.radius))
            } else {
                F3::ZERO
            };
            let lp = sp.pos.add(jitter);
            let to_l = lp.sub(shadow_ro);
            let dist2 = to_l.len_sq();
            let dist = dist2.sqrt();
            let ldir = to_l.mul(1.0 / dist.max(1e-6));
            let cos_ang = (-ldir.dot(sp.dir)).max(0.0);
            if cos_ang > sp.cos_outer {
                let ndl = n.dot(ldir);
                if ndl > 1e-4 && !sc.bvh.occluded(shadow_ro, ldir, dist - 3e-4) {
                    let t_spot = ((cos_ang - sp.cos_outer) / (sp.cos_inner - sp.cos_outer).max(1e-5)).clamp(0.0, 1.0);
                    let spot_falloff = t_spot * t_spot * (3.0 - 2.0 * t_spot);
                    let brdf = eval_brdf(n, v, ldir, base, metallic, rough, coat, coat_rough, ior);
                    let li = sp.color.mul(sp.energy * spot_falloff / (4.0 * std::f32::consts::PI * dist2.max(1e-4)));
                    radiance = radiance.add(throughput.mul3(brdf.mul3(li).mul(ndl)));
                }
            }
        }

        // Point lights NEE (soft spherical radius jitter)
        for pt in &sc.points {
            let jitter = if pt.radius > 1e-4 {
                let z = rng.f32() * 2.0 - 1.0;
                let phi = rng.f32() * std::f32::consts::TAU;
                let r = (1.0 - z * z).max(0.0).sqrt();
                F3(r * phi.cos(), r * phi.sin(), z).mul(pt.radius)
            } else {
                F3::ZERO
            };
            let to_l = pt.pos.add(jitter).sub(shadow_ro);
            let dist2 = to_l.len_sq();
            let dist = dist2.sqrt();
            let ldir = to_l.mul(1.0 / dist.max(1e-6));
            let ndl = n.dot(ldir);
            if ndl > 1e-4 && !sc.bvh.occluded(shadow_ro, ldir, dist - 3e-4) {
                let brdf = eval_brdf(n, v, ldir, base, metallic, rough, coat, coat_rough, ior);
                let li = pt.color.mul(pt.energy / (4.0 * std::f32::consts::PI * dist2.max(1e-4)));
                radiance = radiance.add(throughput.mul3(brdf.mul3(li).mul(ndl)));
            }
        }

        // Dielectric Glass / Diamond Refraction branch
        if mat.transmission > 0.5 {
            let eta = if front_face { 1.0 / ior } else { ior };
            let cos_i = v.dot(n).clamp(0.0, 1.0);
            let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
            let r0 = ((1.0 - ior) / (1.0 + ior)).powi(2);
            let fres = r0 + (1.0 - r0) * (1.0 - cos_i).powi(5);
            if sin2_t > 1.0 || rng.f32() < fres {
                rd = n.mul(2.0 * cos_i).sub(v).norm();
                ro = hit_p.add(gn.mul(2e-4));
            } else {
                let cos_t = (1.0 - sin2_t).sqrt();
                rd = rd.mul(eta).add(n.mul(eta * cos_i - cos_t)).norm();
                ro = hit_p.sub(gn.mul(2e-4));
                throughput = throughput.mul3(base);
            }
            last_was_specular = true;
            continue;
        }

        // BSDF Lobe selection: Clearcoat vs Base Specular (GGX VNDF) vs Diffuse
        let (t1, t2) = build_onb(n);
        let ndv = n.dot(v).max(1e-4);
        let r_diel = ((ior - 1.0) / (ior + 1.0)).powi(2).clamp(0.02, 0.2);
        let f0 = F3(
            r_diel * (1.0 - metallic) + base.0 * metallic,
            r_diel * (1.0 - metallic) + base.1 * metallic,
            r_diel * (1.0 - metallic) + base.2 * metallic,
        );
        let f_view = fresnel_schlick(f0, ndv);
        let p_coat = if coat > 1e-3 {
            let cf = 0.04 + 0.96 * (1.0 - ndv).powi(5);
            (coat * cf * 1.4).clamp(0.0, 0.55)
        } else {
            0.0
        };
        let p_spec = (1.0 - p_coat) * (f_view.max_comp().max(metallic)).clamp(0.08, 1.0);
        let xi = rng.f32();

        if xi < p_coat {
            // Clearcoat GGX reflection (gives obsidian wet mirror reflections + crisp electroplated topcoat!)
            let alpha = (coat_rough * coat_rough).max(0.0012);
            let ve = F3(v.dot(t1), v.dot(t2), ndv).norm();
            let h_loc = sample_ggx_vndf(ve, alpha, rng.f32(), rng.f32());
            let h = t1.mul(h_loc.0).add(t2.mul(h_loc.1)).add(n.mul(h_loc.2)).norm();
            let l = h.mul(2.0 * v.dot(h)).sub(v).norm();
            let ndl = n.dot(l);
            if ndl <= 1e-5 {
                break;
            }
            let cf = 0.04 + 0.96 * (1.0 - v.dot(h).max(0.0)).powi(5);
            let g2 = smith_g1(ndl, alpha * alpha);
            let w_coat = (coat * cf * g2 / p_coat.max(1e-4)).min(3.5);
            throughput = throughput.mul(w_coat);
            ro = shadow_ro;
            rd = l;
            last_was_specular = coat_rough < 0.09 || !use_nee_areas;
        } else if xi < p_coat + p_spec {
            // Metallic / Dielectric GGX VNDF reflection
            let alpha = (rough * rough).max(0.0012);
            let ve = F3(v.dot(t1), v.dot(t2), ndv).norm();
            let h_loc = sample_ggx_vndf(ve, alpha, rng.f32(), rng.f32());
            let h = t1.mul(h_loc.0).add(t2.mul(h_loc.1)).add(n.mul(h_loc.2)).norm();
            let l = h.mul(2.0 * v.dot(h)).sub(v).norm();
            let ndl = n.dot(l);
            if ndl <= 1e-5 {
                break;
            }
            let f = fresnel_schlick(f0, v.dot(h).max(0.0));
            let g2 = smith_g1(ndl, alpha * alpha);
            throughput = throughput.mul3(f.mul((g2 / p_spec.max(1e-4)).min(4.0)));
            ro = shadow_ro;
            rd = l;
            last_was_specular = !use_nee_areas;
        } else {
            // Lambertian diffuse bounce
            let p_diff = (1.0 - p_coat - p_spec).max(1e-4);
            let l_loc = sample_cosine_hemisphere(rng.f32(), rng.f32());
            let l = t1.mul(l_loc.0).add(t2.mul(l_loc.1)).add(n.mul(l_loc.2)).norm();
            let kd = F3(1.0 - f_view.0, 1.0 - f_view.1, 1.0 - f_view.2).mul(1.0 - metallic);
            throughput = throughput.mul3(base.mul3(kd).mul((1.0 / p_diff).min(4.0)));
            ro = shadow_ro;
            rd = l;
            last_was_specular = false;
        }

        // Russian roulette termination after bounce 3
        if bounce >= 3 {
            let p = throughput.max_comp().clamp(0.08, 0.95);
            if rng.f32() > p {
                break;
            }
            throughput = throughput.mul(1.0 / p);
        }
    }

    // Clamp extreme single-sample fireflies while keeping bright chrome sparkles intact
    let peak = radiance.max_comp();
    if peak > 28.0 {
        radiance = radiance.mul(28.0 / peak);
    }
    (radiance, g_albedo, g_normal, g_depth)
}

/// Museum Porcelain Clay pass with real raytraced cosine-weighted hemisphere ambient occlusion.
fn trace_clay(sc: &PreparedScene, ro: F3, rd: F3, rng: &mut Rng) -> (F3, F3, F3, f32) {
    let Some(hit) = sc.bvh.intersect(ro, rd, f32::INFINITY) else {
        return (F3(0.055, 0.060, 0.070), F3(0.055, 0.060, 0.070), F3(0.0, 0.0, 1.0), f32::INFINITY);
    };
    let tri = &sc.bvh.tris[hit.tri_idx];
    let w_bary = 1.0 - hit.u - hit.v;
    let mut n = tri.n0.mul(w_bary).add(tri.n1.mul(hit.u)).add(tri.n2.mul(hit.v)).norm();
    let mut gn = tri.gn;
    if rd.dot(gn) > 0.0 { gn = gn.mul(-1.0); }
    if n.dot(gn) < 0.0 { n = n.mul(-1.0); }
    let hit_p = ro.add(rd.mul(hit.t));
    let shadow_ro = hit_p.add(gn.mul(2e-4));

    // Raytraced Ambient Occlusion
    let (t1, t2) = build_onb(n);
    let ao_dist = (sc.cam.pos - sc.cam.target).len() as f32 * 0.14;
    let mut unocc = 0.0f32;
    const AO_RAYS: usize = 4;
    for _ in 0..AO_RAYS {
        let l_loc = sample_cosine_hemisphere(rng.f32(), rng.f32());
        let ldir = t1.mul(l_loc.0).add(t2.mul(l_loc.1)).add(n.mul(l_loc.2)).norm();
        if !sc.bvh.occluded(shadow_ro, ldir, ao_dist) {
            unocc += 1.0;
        }
    }
    let ao = unocc / (AO_RAYS as f32);

    // Soft museum key + rim + sky hemisphere fill
    let key_dir = F3(-0.55, -0.60, 0.58).norm();
    let rim_dir = F3(0.65, 0.52, 0.55).norm();
    let key_vis = if !sc.bvh.occluded(shadow_ro, key_dir, ao_dist * 8.0) { 1.0 } else { 0.25 };
    let diff = n.dot(key_dir).max(0.0) * 0.85 * key_vis
        + n.dot(rim_dir).max(0.0) * 0.32
        + (0.35 + 0.25 * n.2.clamp(-1.0, 1.0));
    let base = if tri.is_stage {
        F3(0.14, 0.15, 0.17)
    } else {
        F3(0.84, 0.86, 0.89)
    };
    let col = base.mul(diff * (0.28 + 0.72 * ao));
    (col, base, n, hit.t)
}

/// Holographic CAD Wireframe pass: deep reflective obsidian pedestal + glowing luminous platinum edges!
fn trace_wireframe(sc: &PreparedScene, mut ro: F3, mut rd: F3, _rng: &mut Rng) -> (F3, F3, F3, f32) {
    let mut radiance = F3::ZERO;
    let mut weight = 1.0f32;
    let mut g_albedo = F3(0.01, 0.015, 0.025);
    let mut g_normal = F3(0.0, 0.0, 1.0);
    let mut g_depth = f32::INFINITY;

    for bounce in 0..2 {
        let Some(hit) = sc.bvh.intersect(ro, rd, f32::INFINITY) else {
            radiance = radiance.add(F3(0.008, 0.013, 0.024).mul(weight));
            break;
        };
        let tri = &sc.bvh.tris[hit.tri_idx];
        let w_bary = 1.0 - hit.u - hit.v;
        let mut n = tri.n0.mul(w_bary).add(tri.n1.mul(hit.u)).add(tri.n2.mul(hit.v)).norm();
        let mut gn = tri.gn;
        if rd.dot(gn) > 0.0 { gn = gn.mul(-1.0); }
        if n.dot(gn) < 0.0 { n = n.mul(-1.0); }
        let hit_p = ro.add(rd.mul(hit.t));
        if bounce == 0 {
            g_normal = n;
            g_depth = hit.t;
        }

        if tri.is_stage {
            // Keep obsidian plinth reflective so the glowing wireframe reflects beneath the product!
            let v = rd.mul(-1.0);
            let fres = 0.06 + 0.72 * (1.0 - v.dot(n).max(0.0)).powi(4);
            radiance = radiance.add(F3(0.012, 0.015, 0.022).mul(weight * (1.0 - fres)));
            weight *= fres * 0.88;
            ro = hit_p.add(gn.mul(2e-4));
            rd = n.mul(2.0 * v.dot(n)).sub(v).norm();
            continue;
        }

        // Compute distance to closest real polygon edge (using triangle altitudes from edge_mask!)
        let area2 = tri.e1.cross(tri.e2).len().max(1e-10);
        let len01 = tri.e1.len().max(1e-7);
        let len12 = tri.e2.sub(tri.e1).len().max(1e-7);
        let len20 = tri.e2.len().max(1e-7);
        let mut min_d = f32::INFINITY;
        // edge v0-v1 has opposite barycentric coord v
        if (tri.edge_mask & 1) != 0 { min_d = min_d.min(hit.v * area2 / len01); }
        // edge v1-v2 has opposite barycentric coord w_bary
        if (tri.edge_mask & 2) != 0 { min_d = min_d.min(w_bary * area2 / len12); }
        // edge v2-v0 has opposite barycentric coord u
        if (tri.edge_mask & 4) != 0 { min_d = min_d.min(hit.u * area2 / len20); }

        // Screen-space thickness scaled by hit distance so edges stay crisp at any zoom (even on 150k-tri CAD meshes!)
        let wire_thick = (hit.t * 0.00058).max(1e-5);
        let edge_factor = (1.0 - (min_d / wire_thick)).clamp(0.0, 1.0);
        let edge_glow = edge_factor * edge_factor * (3.0 - 2.0 * edge_factor);

        // Dark obsidian metallic core + glowing ice-platinum wireframe lines
        let fres = (1.0 - (-rd.dot(n)).max(0.0)).powi(3);
        let core_col = F3(0.015, 0.022, 0.036).add(F3(0.04, 0.065, 0.10).mul(fres));
        let wire_col = F3(1.55, 2.05, 2.55);
        let surf = core_col.mul(1.0 - edge_glow).add(wire_col.mul(edge_glow));
        radiance = radiance.add(surf.mul(weight));
        if bounce == 0 {
            g_albedo = surf;
        }
        break;
    }

    (radiance, g_albedo, g_normal, g_depth)
}

/// Return a concise description of the compute backend that will execute rendering.
pub fn active_compute_backend(device: ComputeDevice) -> String {
    let cpu_desc = || {
        #[cfg(not(target_arch = "wasm32"))]
        let n = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4);
        #[cfg(target_arch = "wasm32")]
        let n = 1usize;
        format!("CPU ({n} threads)")
    };
    if device == ComputeDevice::Cpu {
        return cpu_desc();
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(summary) = crate::gpu_metal::metal_device_summary() {
            return summary;
        }
        if device == ComputeDevice::Gpu {
            return "Metal GPU unavailable".into();
        }
    }
    cpu_desc()
}

/// Render a full scene (named parts + StudioConfig) to sRGB8 pixel buffer (`w * h * 3`),
/// automatically utilizing ALL available GPUs (Apple Metal Compute on macOS) with CPU fallback.
pub fn render_studio_rgb(
    parts: &[(&str, &PolyMesh)],
    studio: &StudioConfig,
    width: usize,
    height: usize,
    samples: usize,
    mode: RenderMode,
) -> Result<Vec<u8>, String> {
    render_studio_rgb_with_device(parts, studio, width, height, samples, mode, ComputeDevice::Auto)
}

/// Render a full scene (named parts + StudioConfig) to sRGB8 pixel buffer (`w * h * 3`)
/// on the requested compute device (`Auto` = all GPUs first, `Gpu` = require GPU, `Cpu` = CPU threads).
pub fn render_studio_rgb_with_device(
    parts: &[(&str, &PolyMesh)],
    studio: &StudioConfig,
    width: usize,
    height: usize,
    samples: usize,
    mode: RenderMode,
    device: ComputeDevice,
) -> Result<Vec<u8>, String> {
    let w = width.clamp(64, 3840);
    let h = height.clamp(64, 2160);
    let spp = samples.clamp(1, 512);
    let prepared = prepare_scene(parts, studio)?;

    // Build camera orthonormal basis & thin-lens parameters
    let cam_pos = F3::from_vec3(prepared.cam.pos);
    let cam_tgt = F3::from_vec3(prepared.cam.target);
    let cam_fwd = cam_tgt.sub(cam_pos).norm();
    let cam_up_ref = F3::from_vec3(prepared.cam.up).norm();
    let cam_right = cam_fwd.cross(cam_up_ref).norm();
    let cam_up = cam_right.cross(cam_fwd).norm();

    let aspect = w as f32 / h as f32;
    let sensor_w = 36.0f32;
    let lens = (prepared.cam.lens_mm as f32).clamp(12.0, 300.0);
    let half_w = sensor_w / (2.0 * lens);
    let half_h = half_w / aspect;
    let focus_dist = prepared
        .cam
        .focus_dist
        .map(|d| d as f32)
        .unwrap_or_else(|| cam_tgt.sub(cam_pos).len().max(0.05));
    // Lens aperture radius scaled cleanly to scene units
    let lens_radius = if prepared.cam.fstop > 0.1 && mode == RenderMode::Pbr {
        // Real physical lens diameter (mm -> scene units scaled gently for crisp luxury macro DOF)
        let phys_r = (lens * 0.001) / (2.0 * prepared.cam.fstop as f32);
        phys_r.min(focus_dist * 0.045)
    } else {
        0.0
    };
    let blades = prepared.cam.blades;

    let max_bounces = match mode {
        RenderMode::Pbr => if prepared.sky.enabled { 3 } else { 7 },
        RenderMode::Clay => 1,
        RenderMode::Wireframe => 2,
    };

    // Mode-appropriate post-processing (compute BEFORE dispatch so GPU knows whether to run GPU A-Trous denoise!)
    let mut post_cfg: PostConfig = studio.post.clone();
    match mode {
        RenderMode::Pbr => {}
        RenderMode::Clay => {
            post_cfg.streaks_strength = 0.0;
            post_cfg.bloom_strength = 0.0;
            post_cfg.contrast = 1.02;
            post_cfg.exposure = 0.05;
        }
        RenderMode::Wireframe => {
            post_cfg.streaks_strength = 0.0;
            post_cfg.bloom_strength = 0.14;
            post_cfg.bloom_threshold = 1.05;
            post_cfg.denoise = false; // Keep pixel-sharp glowing wireframe edges razor crisp!
        }
    }

    let overlays = if mode == RenderMode::Pbr {
        studio.overlays.as_slice()
    } else {
        &[]
    };

    // =========================================================================
    // Native All-GPU Metal Compute Path (macOS: saturates every Metal GPU core!)
    // =========================================================================
    #[cfg(target_os = "macos")]
    if device != ComputeDevice::Cpu {
        use crate::gpu_metal::{
            render_metal_gpu_rgb, GpuAreaLight, GpuBvhNode, GpuMat, GpuParams, GpuPointLight,
            GpuSpotLight, GpuTri,
        };
        let gpu_nodes: Vec<GpuBvhNode> = prepared
            .bvh
            .nodes
            .iter()
            .map(|n| GpuBvhNode {
                bmin: n.bmin.to_arr(),
                left_or_first: n.left_or_first,
                bmax: n.bmax.to_arr(),
                count: n.count,
            })
            .collect();
        let gpu_tris: Vec<GpuTri> = prepared
            .bvh
            .tris
            .iter()
            .map(|t| GpuTri {
                p0: t.p0.to_arr(),
                mat_idx: t.mat_idx as u32,
                e1: t.e1.to_arr(),
                edge_mask: t.edge_mask as u32,
                e2: t.e2.to_arr(),
                is_stage: if t.is_stage { 1 } else { 0 },
                n0: t.n0.to_arr(),
                _p0: 0.0,
                n1: t.n1.to_arr(),
                _p1: 0.0,
                n2: t.n2.to_arr(),
                _p2: 0.0,
                gn: t.gn.to_arr(),
                _p3: 0.0,
            })
            .collect();
        let gpu_mats: Vec<GpuMat> = prepared
            .mats
            .iter()
            .map(|m| GpuMat {
                color: m.color,
                emission: m.emission,
                emission_strength: m.emission_strength,
                metallic: m.metallic,
                roughness: m.roughness,
                coat: m.coat,
                coat_roughness: m.coat_roughness,
                ior: m.ior,
                transmission: m.transmission,
                micro_roughness: m.micro_roughness,
                subsurface: m.subsurface,
                shader_id: m.shader,
                shader_scale: m.shader_scale,
                _pad0: 0.0,
                _pad1: 0.0,
            })
            .collect();
        let gpu_areas: Vec<GpuAreaLight> = prepared
            .areas
            .iter()
            .map(|a| GpuAreaLight {
                pos: a.pos.to_arr(),
                half_w: a.half_w,
                right: a.right.to_arr(),
                half_h: a.half_h,
                up: a.up.to_arr(),
                area: a.area,
                normal: a.normal.to_arr(),
                strength: a.strength,
                color: a.color.to_arr(),
                flags: (if a.gradient { 1 } else { 0 }) | (if a.camera_visible { 2 } else { 0 }),
            })
            .collect();
        let gpu_spots: Vec<GpuSpotLight> = prepared
            .spots
            .iter()
            .map(|s| GpuSpotLight {
                pos: s.pos.to_arr(),
                energy: s.energy,
                dir: s.dir.to_arr(),
                cos_outer: s.cos_outer,
                color: s.color.to_arr(),
                cos_inner: s.cos_inner,
                radius: s.radius,
                _p0: 0.0,
                _p1: 0.0,
                _p2: 0.0,
            })
            .collect();
        let gpu_points: Vec<GpuPointLight> = prepared
            .points
            .iter()
            .map(|p| GpuPointLight {
                pos: p.pos.to_arr(),
                energy: p.energy,
                color: p.color.to_arr(),
                radius: p.radius,
            })
            .collect();

        let mode_u32 = match mode {
            RenderMode::Pbr => 0,
            RenderMode::Clay => 1,
            RenderMode::Wireframe => 2,
        };
        let ao_dist = ((prepared.cam.pos - prepared.cam.target).len() as f32) * 0.14;
        let sun_dir = F3::from_vec3(prepared.sky.sun_dir).norm();
        let sun_cos_rad = prepared.sky.sun_radius_deg.clamp(0.1, 15.0).to_radians().cos();
        let gpu_params = GpuParams {
            cam_pos: cam_pos.to_arr(),
            half_w,
            cam_fwd: cam_fwd.to_arr(),
            half_h,
            cam_right: cam_right.to_arr(),
            focus_dist,
            cam_up: cam_up.to_arr(),
            lens_radius,
            world_col: prepared.world_col.mul(prepared.world_str).to_arr(),
            ao_dist,
            width: w as u32,
            height: h as u32,
            y_offset: 0,
            y_count: h as u32,
            spp: spp as u32,
            mode: mode_u32,
            max_bounces: max_bounces as u32,
            blades,
            n_areas: gpu_areas.len() as u32,
            n_spots: gpu_spots.len() as u32,
            n_points: gpu_points.len() as u32,
            seed_offset: 1803,
            sun_dir: sun_dir.to_arr(),
            sun_energy: prepared.sky.sun_energy,
            sun_color: prepared.sky.sun_color,
            sun_cos_rad,
            sky_zenith: prepared.sky.zenith,
            sky_clouds: prepared.sky.clouds,
            sky_horizon: prepared.sky.horizon,
            fog_density: prepared.sky.fog_density,
            sky_haze: prepared.sky.haze,
            fog_height: prepared.sky.fog_height,
            fog_color: prepared.sky.fog_color,
            fog_base_z: prepared.sky.fog_base_z,
            godrays: prepared.sky.godrays,
            godray_g: prepared.sky.godray_g,
            time_sec: prepared.time_sec,
            sky_enabled: if prepared.sky.enabled { 1 } else { 0 },
        };

        match render_metal_gpu_rgb(
            &gpu_nodes,
            &gpu_tris,
            &gpu_mats,
            &gpu_areas,
            &gpu_spots,
            &gpu_points,
            gpu_params,
            &post_cfg,
            studio.fade,
        ) {
            Ok(mut rgb) => {
                for ov in overlays {
                    if ov.alpha > 1e-3 {
                        draw_title_overlay(&mut rgb, w, h, ov);
                    }
                }
                return Ok(rgb);
            }
            Err(err) => {
                if device == ComputeDevice::Gpu {
                    return Err(format!("GPU rendering requested but Metal failed: {err}"));
                }
                eprintln!("forma: Metal GPU unavailable ({err}), falling back to multi-threaded CPU");
            }
        }
    }

    #[cfg(not(target_os = "macos"))]
    if device == ComputeDevice::Gpu {
        return Err("GPU compute backend currently supports macOS Metal GPUs; use --device auto or --device cpu on this OS".into());
    }

    let total_px = w * h;
    let mut hdr = vec![[0.0f32; 3]; total_px];
    let mut albedo = vec![[0.0f32; 3]; total_px];
    let mut normal = vec![[0.0f32; 3]; total_px];
    let mut depth = vec![f32::INFINITY; total_px];

    let render_rows = |y_start: usize,
                       y_end: usize,
                       hdr_sl: &mut [[f32; 3]],
                       alb_sl: &mut [[f32; 3]],
                       nrm_sl: &mut [[f32; 3]],
                       dep_sl: &mut [f32]| {
        let inv_spp = 1.0 / (spp as f32);
        for local_y in 0..(y_end - y_start) {
            let y = y_start + local_y;
            let row_off = local_y * w;
            for x in 0..w {
                let mut rng = Rng::new(((y as u64) << 16) ^ (x as u64) ^ 0xA5A5_1806);
                let mut acc_c = F3::ZERO;
                let mut acc_a = F3::ZERO;
                let mut acc_n = F3::ZERO;
                let mut acc_d = 0.0f32;
                let mut hit_cnt = 0u32;

                // Stratified R2 quasi-random subpixel sequence (converges ~3x cleaner than pure random!)
                let jx0 = rng.f32();
                let jy0 = rng.f32();
                for s in 0..spp {
                    let sf = s as f32;
                    let jx = (jx0 + sf * 0.754_877_66).fract();
                    let jy = (jy0 + sf * 0.569_840_3).fract();
                    let ndc_x = ((x as f32 + jx) / w as f32) * 2.0 - 1.0;
                    let ndc_y = 1.0 - ((y as f32 + jy) / h as f32) * 2.0;

                    let base_dir = cam_fwd
                        .add(cam_right.mul(ndc_x * half_w))
                        .add(cam_up.mul(ndc_y * half_h))
                        .norm();

                    let (ro, rd) = if lens_radius > 1e-6 {
                        let focus_pt = cam_pos.add(base_dir.mul(focus_dist / base_dir.dot(cam_fwd).max(0.1)));
                        let (bx, by) = sample_bokeh_disk(blades, rng.f32(), rng.f32());
                        let o = cam_pos
                            .add(cam_right.mul(bx * lens_radius))
                            .add(cam_up.mul(by * lens_radius));
                        (o, focus_pt.sub(o).norm())
                    } else {
                        (cam_pos, base_dir)
                    };

                    let (c, a, n, d) = match mode {
                        RenderMode::Pbr => trace_pbr(&prepared, ro, rd, &mut rng, max_bounces),
                        RenderMode::Clay => trace_clay(&prepared, ro, rd, &mut rng),
                        RenderMode::Wireframe => trace_wireframe(&prepared, ro, rd, &mut rng),
                    };
                    acc_c = acc_c.add(c);
                    acc_a = acc_a.add(a);
                    acc_n = acc_n.add(n);
                    if d.is_finite() {
                        acc_d += d;
                        hit_cnt += 1;
                    }
                }
                let pi = row_off + x;
                hdr_sl[pi] = acc_c.mul(inv_spp).to_arr();
                alb_sl[pi] = acc_a.mul(inv_spp).to_arr();
                nrm_sl[pi] = acc_n.norm().to_arr();
                dep_sl[pi] = if hit_cnt > 0 { acc_d / hit_cnt as f32 } else { f32::INFINITY };
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(h)
            .max(1);
        let rows_per_thread = h.div_ceil(n_threads);
        std::thread::scope(|scope| {
            let mut hdr_rem = hdr.as_mut_slice();
            let mut alb_rem = albedo.as_mut_slice();
            let mut nrm_rem = normal.as_mut_slice();
            let mut dep_rem = depth.as_mut_slice();
            let mut y_cur = 0usize;
            while y_cur < h {
                let y_end = (y_cur + rows_per_thread).min(h);
                let chunk_px = (y_end - y_cur) * w;
                let (hc, hr) = hdr_rem.split_at_mut(chunk_px);
                let (ac, ar) = alb_rem.split_at_mut(chunk_px);
                let (nc, nr) = nrm_rem.split_at_mut(chunk_px);
                let (dc, dr) = dep_rem.split_at_mut(chunk_px);
                hdr_rem = hr;
                alb_rem = ar;
                nrm_rem = nr;
                dep_rem = dr;
                let ys = y_cur;
                scope.spawn(move || render_rows(ys, y_end, hc, ac, nc, dc));
                y_cur = y_end;
            }
        });
    }

    #[cfg(target_arch = "wasm32")]
    {
        render_rows(0, h, &mut hdr, &mut albedo, &mut normal, &mut depth);
    }

    Ok(postprocess_frame(&hdr, &albedo, &normal, &depth, w, h, &post_cfg, overlays, studio.fade))
}

/// Render a studio frame directly to PNG bytes (reusing Forma's pure-Rust Deflate PNG encoder!).
pub fn render_studio_png_bytes(
    parts: &[(&str, &PolyMesh)],
    studio: &StudioConfig,
    width: usize,
    height: usize,
    samples: usize,
    mode: RenderMode,
) -> Result<Vec<u8>, String> {
    render_studio_png_bytes_with_device(parts, studio, width, height, samples, mode, ComputeDevice::Auto)
}

/// Render a studio frame directly to PNG bytes on the specified compute device.
pub fn render_studio_png_bytes_with_device(
    parts: &[(&str, &PolyMesh)],
    studio: &StudioConfig,
    width: usize,
    height: usize,
    samples: usize,
    mode: RenderMode,
    device: ComputeDevice,
) -> Result<Vec<u8>, String> {
    let rgb = render_studio_rgb_with_device(parts, studio, width, height, samples, mode, device)?;
    Ok(crate::render::encode_png_rgb(width.clamp(64, 3840) as u32, height.clamp(64, 2160) as u32, &rgb))
}
