//! Pure-Rust Mesh Modifiers:
//! - True normal-offset `solidify_mesh` (angle-weighted vertex pseudonormals + miter clamping)
//! - Non-linear deformers: `deform_simple` (bend, twist, taper), `deform_curve`, `deform_lattice`
//!   with automatic edge pre-subdivision so coarse primitives deform smoothly!

use crate::math::Vec3;
use crate::mesh::{edge_key, PolyMesh};
use smallvec::{smallvec, SmallVec};
use std::collections::HashMap;

/// Subdivide edges longer than `max_edge_len` via midpoint triangle splitting (preserving watertightness).
pub fn subdivide_for_deform(mesh: &PolyMesh, axis: char, steps: usize, op_id: u32) -> PolyMesh {
    let steps = steps.clamp(1, 24);
    let bb = mesh.aabb();
    let sz = bb.size();
    let axis_len = match axis {
        'x' | 'X' => sz.x,
        'y' | 'Y' => sz.y,
        _ => sz.z,
    };
    let target_len = (axis_len / (steps as f64)).max(1e-4);

    // Triangulate first so midpoint splits never create T-junctions across shared edges
    let mut cur = PolyMesh::new();
    cur.verts = mesh.verts.clone();
    cur.materials = mesh.materials.clone();
    cur.smooth_angle_deg = mesh.smooth_angle_deg;
    cur.weighted_normals = mesh.weighted_normals;
    for (fi, f) in mesh.faces.iter().enumerate() {
        for tri in mesh.triangulate_face(fi) {
            let nf = cur.add_face(SmallVec::from_slice(&tri), op_id, None);
            cur.faces[nf].mat_id = f.mat_id;
            cur.faces[nf].tags = f.tags.clone();
        }
    }

    // Up to 4 uniform midpoint-refinement passes until longest edge <= target_len (capped at 40k tris)
    for _pass in 0..4 {
        let mut max_e = 0.0f64;
        for f in &cur.faces {
            if f.verts.len() != 3 { continue; }
            for &(a, b) in &[(f.verts[0], f.verts[1]), (f.verts[1], f.verts[2]), (f.verts[2], f.verts[0])] {
                max_e = max_e.max((cur.verts[a] - cur.verts[b]).len());
            }
        }
        if max_e <= target_len * 1.15 || cur.faces.len() * 4 > 40_000 {
            break;
        }
        let mut next = PolyMesh::new();
        next.verts = cur.verts.clone();
        next.materials = cur.materials.clone();
        next.smooth_angle_deg = cur.smooth_angle_deg;
        next.weighted_normals = cur.weighted_normals;
        let mut mid_cache: HashMap<(usize, usize), usize> = HashMap::with_capacity(cur.faces.len() * 2);
        let mut get_mid = |a: usize, b: usize, verts: &mut Vec<Vec3>| -> usize {
            let k = edge_key(a, b);
            *mid_cache.entry(k).or_insert_with(|| {
                let p = (verts[a] + verts[b]) * 0.5;
                let id = verts.len();
                verts.push(p);
                id
            })
        };
        for f in &cur.faces {
            if f.verts.len() != 3 { continue; }
            let (a, b, c) = (f.verts[0], f.verts[1], f.verts[2]);
            let ab = get_mid(a, b, &mut next.verts);
            let bc = get_mid(b, c, &mut next.verts);
            let ca = get_mid(c, a, &mut next.verts);
            for t in [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]] {
                let nf = next.add_face(SmallVec::from_slice(&t), op_id, None);
                next.faces[nf].mat_id = f.mat_id;
                next.faces[nf].tags = f.tags.clone();
            }
        }
        cur = next;
    }
    cur
}

/// True normal-offset Solidify modifier (angle-weighted vertex pseudonormals + miter clamping).
/// Works cleanly on concave L-shapes, curved vaults, and open shells without AABB distortion!
/// When `open_top == true` on a closed solid, removes top faces (`normal.z > 0.85` at `z_max`) first,
/// then offsets the remaining shell along exact vertex pseudonormals and bridges the rim cleanly.
pub fn solidify_mesh(
    mesh: &PolyMesh,
    thickness: f64,
    offset: f64,
    open_top: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if thickness.abs() < 1e-9 {
        return Err("solidify thickness must be non-zero".into());
    }
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("solidify: empty mesh".into());
    }

    let bb = mesh.aabb();
    let z_tol = (1e-4 * bb.size().z).max(1e-9);
    let mut keep_faces: Vec<usize> = Vec::with_capacity(mesh.faces.len());
    for (fi, f) in mesh.faces.iter().enumerate() {
        if open_top {
            let n = mesh.face_normal(fi);
            let z_avg = f.verts.iter().map(|&vi| mesh.verts[vi].z).sum::<f64>() / (f.verts.len().max(1) as f64);
            let all_at_top = f.verts.iter().all(|&vi| (mesh.verts[vi].z - bb.max.z).abs() < z_tol);
            if (n.z > 0.85 && (z_avg - bb.max.z).abs() < z_tol) || (n.len_sq() < 1e-12 && all_at_top) {
                continue;
            }
        }
        keep_faces.push(fi);
    }
    if keep_faces.is_empty() {
        return Err("solidify: no faces left after removing top".into());
    }

    // Compute angle-weighted vertex pseudonormals & even-thickness miter scale factor
    let nv = mesh.verts.len();
    let mut v_norm = vec![Vec3::ZERO; nv];
    let mut v_face_normals: Vec<Vec<Vec3>> = vec![Vec::new(); nv];

    for &fi in &keep_faces {
        let f = &mesh.faces[fi];
        let fnrm = mesh.face_normal(fi);
        if fnrm.len_sq() < 1e-12 { continue; }
        let k = f.verts.len();
        for ci in 0..k {
            let vi = f.verts[ci];
            let p = mesh.verts[vi];
            let prev = mesh.verts[f.verts[(ci + k - 1) % k]];
            let next = mesh.verts[f.verts[(ci + 1) % k]];
            let e1 = (prev - p).normalized();
            let e2 = (next - p).normalized();
            let ang = e1.dot(e2).clamp(-1.0, 1.0).acos().max(1e-4);
            v_norm[vi] += fnrm * ang;
            v_face_normals[vi].push(fnrm);
        }
    }

    // Even-thickness offset: d_v = thickness / mean(dot(n_v, n_f)), miter-clamped to [1.0, 2.2]
    let mut v_disp = vec![Vec3::ZERO; nv];
    for vi in 0..nv {
        let n = v_norm[vi].normalized();
        if n.len_sq() < 1e-12 {
            continue;
        }
        let mut min_dot = 1.0f64;
        for &fnrm in &v_face_normals[vi] {
            let d = n.dot(fnrm);
            if d > 0.1 {
                min_dot = min_dot.min(d);
            }
        }
        let miter = (1.0 / min_dot.max(0.45)).clamp(1.0, 2.2);
        v_disp[vi] = n * (thickness * miter);
    }

    // offset in [-1.0, +1.0]: -1.0 = inward only, 0.0 = centered, +1.0 = outward only
    let off = offset.clamp(-1.0, 1.0);
    let outer_fac = (off + 1.0) * 0.5;
    let inner_fac = (off - 1.0) * 0.5;

    let mut out = PolyMesh::new();
    out.materials = mesh.materials.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;

    let mut outer_map: Vec<Option<usize>> = vec![None; nv];
    let mut inner_map: Vec<Option<usize>> = vec![None; nv];

    for &fi in &keep_faces {
        for &vi in &mesh.faces[fi].verts {
            if outer_map[vi].is_none() {
                let p_out = mesh.verts[vi] + v_disp[vi] * outer_fac;
                let p_in = mesh.verts[vi] + v_disp[vi] * inner_fac;
                outer_map[vi] = Some(out.add_vert(p_out));
                inner_map[vi] = Some(out.add_vert(p_in));
            }
        }
    }

    // Track directed boundary edges of the kept face set so we bridge the rim cleanly
    let mut dir_count: HashMap<(usize, usize), usize> = HashMap::new();
    let mut has_pinched_face = false;
    for &fi in &keep_faces {
        let f = &mesh.faces[fi];
        let k = f.verts.len();
        // Outer shell face (original winding)
        let mut ov: SmallVec<[usize; 4]> = SmallVec::with_capacity(k);
        let mut iv: SmallVec<[usize; 4]> = SmallVec::with_capacity(k);
        for &vi in &f.verts {
            ov.push(outer_map[vi].unwrap());
            iv.push(inner_map[vi].unwrap());
        }
        let ofi = out.add_face(ov, op_id, Some("outer"));
        out.faces[ofi].mat_id = f.mat_id;
        for t in &f.tags { out.faces[ofi].add_tag(t.clone()); }

        // Inner shell face (reversed winding)
        iv.reverse();
        let ifi = out.add_face(iv, op_id, Some("cavity"));
        out.faces[ifi].mat_id = f.mat_id;

        // Guard against excessive thickness folding/inverting outer or inner offset faces
        let orig_n = mesh.face_normal(fi);
        if orig_n.len_sq() > 1e-12 {
            let out_n = out.face_normal(ofi);
            let in_n = out.face_normal(ifi);
            if out_n.dot(orig_n) <= 1e-4 {
                return Err(format!(
                    "solidify thickness ({thickness}) inverts outer offset faces / self-intersects; reduce thickness"
                ));
            }
            if in_n.len_sq() < 1e-12 {
                has_pinched_face = true;
            } else if (-in_n).dot(orig_n) <= 1e-4 {
                return Err(format!(
                    "solidify thickness ({thickness}) inverts offset faces / self-intersects; reduce thickness"
                ));
            }
        }

        for ci in 0..k {
            let a = f.verts[ci];
            let b = f.verts[(ci + 1) % k];
            *dir_count.entry((a, b)).or_insert(0) += 1;
        }
    }

    // Bridge every naked boundary half-edge (a -> b where (b -> a) is absent) with a rim quad
    for (&(a, b), &cnt) in &dir_count {
        if cnt == 1 && !dir_count.contains_key(&(b, a)) {
            let oa = outer_map[a].unwrap();
            let ob = outer_map[b].unwrap();
            let ib = inner_map[b].unwrap();
            let ia = inner_map[a].unwrap();
            // Outer face uses (oa -> ob), inner reversed face uses (ib -> ia), so rim uses (ob -> oa -> ia -> ib)
            out.add_face(smallvec![ob, oa, ia, ib], op_id, Some("rim"));
        }
    }

    if has_pinched_face {
        let tol = (bb.size().len() * 1e-7).clamp(1e-9, 1e-6);
        out.weld_and_clean(tol);
    }

    out.ensure_outward_winding();
    if out.faces.len() <= 8_000 && crate::boolean::has_self_intersections(&out) {
        return Err(format!(
            "solidify thickness ({thickness}) produces a self-intersecting shell; reduce thickness"
        ));
    }
    Ok(out)
}

/// Non-linear Simple Deform modifiers (`bend`, `twist`, `taper`) matching Blender's SimpleDeform math.
pub fn deform_simple(
    mesh: &PolyMesh,
    mode: &str,
    axis: char,
    angle_deg: f64,
    factor: f64,
    subdivs: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if mesh.faces.is_empty() {
        return Err("deform: empty mesh".into());
    }
    let m_low = mode.to_lowercase();
    let auto_steps = if subdivs > 0 {
        subdivs.clamp(2, 24)
    } else if m_low == "taper" {
        8
    } else {
        ((angle_deg.abs() / 12.0).ceil() as usize).clamp(8, 24)
    };

    // Subdivide along longitudinal axis for smooth curvature
    let mut out = subdivide_for_deform(mesh, axis, auto_steps, op_id);
    let bb = out.aabb();
    let c = bb.center();
    let sz = bb.size();

    let (min_t, span_t) = match axis {
        'x' | 'X' => (bb.min.x, sz.x.max(1e-6)),
        'y' | 'Y' => (bb.min.y, sz.y.max(1e-6)),
        _ => (bb.min.z, sz.z.max(1e-6)),
    };

    match m_low.as_str() {
        "twist" => {
            let total_rad = angle_deg.to_radians();
            for v in &mut out.verts {
                let rel = *v - c;
                let u = match axis {
                    'x' | 'X' => (v.x - min_t) / span_t - 0.5,
                    'y' | 'Y' => (v.y - min_t) / span_t - 0.5,
                    _ => (v.z - min_t) / span_t - 0.5,
                };
                let (s, cs) = (u * total_rad).sin_cos();
                *v = match axis {
                    'x' | 'X' => Vec3::new(v.x, c.y + rel.y * cs - rel.z * s, c.z + rel.y * s + rel.z * cs),
                    'y' | 'Y' => Vec3::new(c.x + rel.x * cs + rel.z * s, v.y, c.z - rel.x * s + rel.z * cs),
                    _ => Vec3::new(c.x + rel.x * cs - rel.y * s, c.y + rel.x * s + rel.y * cs, v.z),
                };
            }
        }
        "taper" => {
            let k = factor.clamp(-0.95, 4.0);
            for v in &mut out.verts {
                let rel = *v - c;
                let u = match axis {
                    'x' | 'X' => (v.x - min_t) / span_t,
                    'y' | 'Y' => (v.y - min_t) / span_t,
                    _ => (v.z - min_t) / span_t,
                };
                let sc = (1.0 + k * u).max(0.05);
                *v = match axis {
                    'x' | 'X' => Vec3::new(v.x, c.y + rel.y * sc, c.z + rel.z * sc),
                    'y' | 'Y' => Vec3::new(c.x + rel.x * sc, v.y, c.z + rel.z * sc),
                    _ => Vec3::new(c.x + rel.x * sc, c.y + rel.y * sc, v.z),
                };
            }
        }
        "bend" => {
            let total_rad = angle_deg.to_radians();
            if total_rad.abs() > 1e-5 {
                // Arc radius R = L / theta so arc length along neutral center axis is preserved!
                let radius = span_t / total_rad;
                for v in &mut out.verts {
                    let rel = *v - c;
                    match axis {
                        // Bend along X (curving toward +Z)
                        'x' | 'X' => {
                            let theta = rel.x / radius;
                            let r = radius - rel.z;
                            let (s, cs) = theta.sin_cos();
                            *v = Vec3::new(c.x + r * s, v.y, c.z + radius - r * cs);
                        }
                        // Bend along Y (curving toward +Z)
                        'y' | 'Y' => {
                            let theta = rel.y / radius;
                            let r = radius - rel.z;
                            let (s, cs) = theta.sin_cos();
                            *v = Vec3::new(v.x, c.y + r * s, c.z + radius - r * cs);
                        }
                        // Bend along Z (curving toward +X)
                        _ => {
                            let theta = rel.z / radius;
                            let r = radius - rel.x;
                            let (s, cs) = theta.sin_cos();
                            *v = Vec3::new(c.x + radius - r * cs, v.y, c.z + r * s);
                        }
                    }
                }
            }
        }
        other => return Err(format!("deform: unknown mode '{other}' (expected bend|twist|taper|curve|lattice)")),
    }

    out.ensure_outward_winding();
    Ok(out)
}

/// Deform a mesh smoothly along a 3D polyline/curve using twist-free parallel transport frames.
pub fn deform_curve(
    mesh: &PolyMesh,
    path: &[Vec3],
    axis: char,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if path.len() < 2 {
        return Err("deform_curve requires at least 2 path points".into());
    }
    if path.len() > 256 {
        return Err("deform_curve exceeds 256 path points".into());
    }
    let mut out = subdivide_for_deform(mesh, axis, path.len().clamp(8, 24), op_id);
    let bb = out.aabb();
    let c = bb.center();
    let sz = bb.size();

    // Arc-length parameterization of path
    let mut cum = vec![0.0f64; path.len()];
    for i in 1..path.len() {
        cum[i] = cum[i - 1] + (path[i] - path[i - 1]).len();
    }
    let total_len = *cum.last().unwrap_or(&0.0);
    if total_len < 1e-6 {
        return Err("deform_curve path has zero length".into());
    }

    // Build parallel-transport frames (T, N, B) along path
    let n = path.len();
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let t = if i == 0 {
            path[1] - path[0]
        } else if i == n - 1 {
            path[n - 1] - path[n - 2]
        } else {
            path[i + 1] - path[i - 1]
        };
        tangents.push(t.normalized());
    }
    let mut normals = Vec::with_capacity(n);
    let mut binormals = Vec::with_capacity(n);
    let mut cur_n = if tangents[0].z.abs() < 0.9 {
        tangents[0].cross(Vec3::Z).normalized()
    } else {
        tangents[0].cross(Vec3::Y).normalized()
    };
    let mut cur_b = tangents[0].cross(cur_n).normalized();
    normals.push(cur_n);
    binormals.push(cur_b);
    for i in 1..n {
        let ax = tangents[i - 1].cross(tangents[i]);
        let sa = ax.len();
        if sa > 1e-9 {
            let k = ax / sa;
            let ang = sa.atan2(tangents[i - 1].dot(tangents[i]).clamp(-1.0, 1.0));
            let (s, cs) = ang.sin_cos();
            cur_n = (cur_n * cs + k.cross(cur_n) * s + k * (k.dot(cur_n) * (1.0 - cs))).normalized();
            cur_b = tangents[i].cross(cur_n).normalized();
        }
        normals.push(cur_n);
        binormals.push(cur_b);
    }

    let (min_t, span_t) = match axis {
        'x' | 'X' => (bb.min.x, sz.x.max(1e-6)),
        'y' | 'Y' => (bb.min.y, sz.y.max(1e-6)),
        _ => (bb.min.z, sz.z.max(1e-6)),
    };

    for v in &mut out.verts {
        let (u, lx, ly) = match axis {
            'x' | 'X' => ((v.x - min_t) / span_t, v.y - c.y, v.z - c.z),
            'y' | 'Y' => ((v.y - min_t) / span_t, v.x - c.x, v.z - c.z),
            _ => ((v.z - min_t) / span_t, v.x - c.x, v.y - c.y),
        };
        let target_s = u.clamp(0.0, 1.0) * total_len;
        let idx = cum.partition_point(|&s| s < target_s).saturating_sub(1).min(n - 2);
        let seg_l = (cum[idx + 1] - cum[idx]).max(1e-9);
        let frac = ((target_s - cum[idx]) / seg_l).clamp(0.0, 1.0);
        let p = path[idx] * (1.0 - frac) + path[idx + 1] * frac;
        let nn = (normals[idx] * (1.0 - frac) + normals[idx + 1] * frac).normalized();
        let nb = (binormals[idx] * (1.0 - frac) + binormals[idx + 1] * frac).normalized();
        *v = p + nn * lx + nb * ly;
    }

    out.ensure_outward_winding();
    Ok(out)
}

/// Trilinear 3D Free-Form Deformation (FFD Lattice) mapping the mesh AABB into 8 deformed corner points:
/// order: `[000, 100, 010, 110, 001, 101, 011, 111]` in `(x, y, z)` bit order.
pub fn deform_lattice(mesh: &PolyMesh, corners: &[Vec3; 8], op_id: u32) -> Result<PolyMesh, String> {
    if mesh.faces.is_empty() {
        return Err("lattice: empty mesh".into());
    }
    let mut out = subdivide_for_deform(mesh, 'z', 6, op_id);
    let bb = out.aabb();
    let sz = bb.size();
    let sx = sz.x.max(1e-6);
    let sy = sz.y.max(1e-6);
    let sz_l = sz.z.max(1e-6);

    for v in &mut out.verts {
        let u = ((v.x - bb.min.x) / sx).clamp(0.0, 1.0);
        let w = ((v.y - bb.min.y) / sy).clamp(0.0, 1.0);
        let t = ((v.z - bb.min.z) / sz_l).clamp(0.0, 1.0);
        let c00 = corners[0] * (1.0 - u) + corners[1] * u;
        let c10 = corners[2] * (1.0 - u) + corners[3] * u;
        let c01 = corners[4] * (1.0 - u) + corners[5] * u;
        let c11 = corners[6] * (1.0 - u) + corners[7] * u;
        let c0 = c00 * (1.0 - w) + c10 * w;
        let c1 = c01 * (1.0 - w) + c11 * w;
        *v = c0 * (1.0 - t) + c1 * t;
    }
    out.ensure_outward_winding();
    Ok(out)
}

/// Real-time directional travelling wind gust & flutter deformation for grass fields, prairies, and forests.
/// Uses per-vertex `mesh.wind_weights` (from glTF `COLOR_0` R-channel: 0 = root locked, 1 = full tip sway)
/// when present, or automatically falls back to normalized height `((z - z_min)/(z_max - z_min))^1.5`.
/// Also tilts vertex normals downwind in sync with travelling gusts so sunlight shimmers across prairie waves!
pub fn apply_wind(
    mesh: &PolyMesh,
    strength: f64,
    speed: f64,
    scale: f64,
    dir: (f64, f64),
    flutter: f64,
    time: f64,
) -> PolyMesh {
    let mut out = mesh.clone();
    if out.verts.is_empty() || strength.abs() < 1e-9 {
        return out;
    }
    let dl = (dir.0 * dir.0 + dir.1 * dir.1).sqrt();
    let (dx, dy) = if dl > 1e-9 { (dir.0 / dl, dir.1 / dl) } else { (1.0, 0.0) };
    let (px, py) = (-dy, dx);

    let use_weights = out.wind_weights.len() == out.verts.len();
    let (z_min, inv_h) = if use_weights {
        (0.0, 1.0)
    } else {
        let bb = out.aabb();
        (bb.min.z, 1.0 / (bb.max.z - bb.min.z).max(1e-4))
    };
    let has_vn = out.vert_normals.len() == out.verts.len();
    let inv_s = 1.0 / strength.abs().max(0.25);

    for i in 0..out.verts.len() {
        let v = out.verts[i];
        let w = if use_weights {
            out.wind_weights[i] as f64
        } else {
            (((v.z - z_min) * inv_h).clamp(0.0, 1.0)).powf(1.5)
        };
        if w < 1e-4 {
            continue;
        }
        let along = v.x * dx + v.y * dy;
        let across = v.x * px + v.y * py;
        let p1 = along * scale - time * speed;
        let p2 = along * (scale * 2.15) + across * (scale * 0.78) - time * (speed * 1.55) + 1.7;
        let p3 = v.x * 1.35 + v.y * 1.15 + v.z * 0.65 - time * (speed * 3.6);
        let wave = 0.62 * p1.sin() + 0.38 * p2.sin();
        let gust = 0.56 + 0.44 * wave; // sustained downwind lean + rolling gust surges
        let disp = strength * w * (gust + flutter * p3.sin());
        let cross = 0.18 * strength * w * p2.cos();
        let arc_drop = (0.20 * disp * disp * inv_s).min(0.32 * strength.abs() * w);

        out.verts[i] = Vec3::new(
            v.x + dx * disp + px * cross,
            v.y + dy * disp + py * cross,
            v.z - arc_drop,
        );
        if has_vn {
            let tilt = (0.36 * w * gust).clamp(-0.65, 0.65);
            let n = out.vert_normals[i];
            let nt = Vec3::new(n.x + dx * tilt, n.y + dy * tilt, n.z);
            if nt.len_sq() > 1e-12 {
                out.vert_normals[i] = nt.normalized();
            }
        }
    }
    out
}
