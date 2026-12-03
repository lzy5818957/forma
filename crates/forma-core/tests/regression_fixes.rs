use forma_core::boolean::has_overlapping_components;
use forma_core::export::{write_glb_bytes, write_scene_glb_bytes};
use forma_core::import::read_glb_bytes;
use forma_core::math::Vec3;
use forma_core::mesh::{Material, PolyMesh};
use forma_core::primitives::{make_box, make_cylinder};
use forma_core::render::{render_blueprint_svg_string, render_quad_png_bytes, render_view_png_bytes};
use forma_core::uv::unwrap_lscm;
use std::sync::Arc;
use std::time::Instant;

fn parse_glb(bytes: &[u8]) -> (serde_json::Value, &[u8]) {
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let json: serde_json::Value = serde_json::from_slice(&bytes[20..20 + json_len]).unwrap();
    let bin_hdr = 20 + json_len;
    let bin_len = u32::from_le_bytes(bytes[bin_hdr..bin_hdr + 4].try_into().unwrap()) as usize;
    let bin = &bytes[bin_hdr + 8..bin_hdr + 8 + bin_len];
    (json, bin)
}

#[test]
fn test_zero_length_normals_repaired_and_shifted_newell_accurate() {
    // Box far from origin with an intentional collinear stitch triangle attached
    let mut mesh = make_box(1.0, 1.0, 1.0, 1);
    mesh.translate(Vec3::new(1000.0, -500.0, 250.0));
    let v0 = mesh.verts[0];
    let v1 = mesh.verts[1];
    let mid = (v0 + v1) * 0.5;
    let vm = mesh.add_vert(mid);
    // Collinear micro-sliver triangle (exact zero 3D area)
    mesh.add_face(smallvec::smallvec![0, vm, 1], 2, Some("sliver"));

    for smooth in [None, Some(38.0)] {
        let mut m = mesh.clone();
        m.smooth_angle_deg = smooth;
        m.weighted_normals = smooth.is_some();

        let cn = m.compute_corner_normals();
        for face_cn in &cn {
            for &n in face_cn {
                assert!(n.is_finite(), "non-finite corner normal");
                assert!(
                    (n.len() - 1.0).abs() < 1e-6,
                    "non-unit corner normal len={}",
                    n.len()
                );
            }
        }

        let glb = write_glb_bytes(&m, true).expect("glb export");
        let (json, bin) = parse_glb(&glb);
        let prims = json["meshes"][0]["primitives"].as_array().unwrap();
        for prim in prims {
            let nrm_acc_i = prim["attributes"]["NORMAL"].as_u64().unwrap() as usize;
            let nrm_acc = &json["accessors"][nrm_acc_i];
            let bv = &json["bufferViews"][nrm_acc["bufferView"].as_u64().unwrap() as usize];
            let off = bv["byteOffset"].as_u64().unwrap() as usize;
            let cnt = nrm_acc["count"].as_u64().unwrap() as usize;
            for i in 0..cnt {
                let o = off + i * 12;
                let nx = f32::from_le_bytes(bin[o..o + 4].try_into().unwrap());
                let ny = f32::from_le_bytes(bin[o + 4..o + 8].try_into().unwrap());
                let nz = f32::from_le_bytes(bin[o + 8..o + 12].try_into().unwrap());
                let l2 = (nx as f64).powi(2) + (ny as f64).powi(2) + (nz as f64).powi(2);
                assert!(
                    (l2 - 1.0).abs() < 1e-4,
                    "GLB normal #{i} non-unit: [{nx},{ny},{nz}] len^2={l2}"
                );
            }
        }
    }
}

#[test]
fn test_glb_unconditional_welding_per_prim_compaction_and_u16_indices() {
    let mut a = make_cylinder(0.1, 1.0, 16, 1);
    a.assign_material(
        Material {
            name: "orange".into(),
            color: [0.92, 0.28, 0.08, 1.0],
            metallic: 0.2,
            roughness: 0.3,
            ..Default::default()
        },
        None,
    );
    let mut b = make_box(0.4, 0.4, 0.1, 2);
    b.translate(Vec3::new(0.0, 0.0, -0.55));
    b.assign_material(
        Material {
            name: "steel".into(),
            color: [0.58, 0.62, 0.67, 1.0],
            metallic: 0.85,
            roughness: 0.35,
            ..Default::default()
        },
        None,
    );
    // Raw mesh: smooth_angle_deg = None, no UVs
    a.append_mesh(&b);
    assert!(a.smooth_angle_deg.is_none());

    let glb = write_glb_bytes(&a, true).expect("raw glb");
    let (json, _bin) = parse_glb(&glb);
    let prims = json["meshes"][0]["primitives"].as_array().unwrap();
    assert_eq!(prims.len(), 2);

    // Distinct per-primitive vertex attribute accessors (no cross-material sharing)
    let pos0 = prims[0]["attributes"]["POSITION"].as_u64().unwrap();
    let pos1 = prims[1]["attributes"]["POSITION"].as_u64().unwrap();
    assert_ne!(pos0, pos1, "primitives must have compacted independent POSITION buffers");

    // Both primitives use u16 (5123) indices and weld vertices (< 3 * tris)
    for prim in prims {
        let idx_acc = &json["accessors"][prim["indices"].as_u64().unwrap() as usize];
        assert_eq!(idx_acc["componentType"].as_u64().unwrap(), 5123);
        let pos_cnt = json["accessors"][prim["attributes"]["POSITION"].as_u64().unwrap() as usize]["count"]
            .as_u64()
            .unwrap();
        let idx_cnt = idx_acc["count"].as_u64().unwrap();
        assert!(pos_cnt < idx_cnt, "raw GLB vertices should be welded ({pos_cnt} vs {idx_cnt})");
    }

    // Scene GLB export also welds, compacts per-prim, and uses u16 indices
    let arc_a = Arc::new(a);
    let sglb = write_scene_glb_bytes(&[("prop", &arc_a, [0.0, 0.0, 0.0])], true).expect("scene glb");
    let (sjson, _) = parse_glb(&sglb);
    let sprims = sjson["meshes"][0]["primitives"].as_array().unwrap();
    assert_eq!(sprims.len(), 2);
    assert_ne!(
        sprims[0]["attributes"]["POSITION"],
        sprims[1]["attributes"]["POSITION"]
    );
    assert_eq!(
        sjson["accessors"][sprims[0]["indices"].as_u64().unwrap() as usize]["componentType"],
        5123
    );

    // Round-trip import succeeds with u16 indices
    let rt = read_glb_bytes(&glb).expect("round-trip u16 glb");
    assert_eq!(rt.faces.len(), arc_a.triangulated().faces.len());
}

#[test]
fn test_uv_unwrap_deterministic_zero_inversions_and_elongated_packing() {
    // Build an 8m kinked tubular rail with stanchions (representative elongated prop)
    let pts = vec![
        Vec3::new(-4.0, 0.0, 0.85),
        Vec3::new(-1.5, 0.0, 0.85),
        Vec3::new(1.5, 0.0, 0.35),
        Vec3::new(4.0, 0.0, 0.35),
    ];
    let bar = forma_core::primitives::make_tube(&pts, 0.045, 16, false, 1).expect("tube");
    let mut post1 = make_cylinder(0.032, 0.85, 12, 2);
    post1.translate(Vec3::new(-3.4, 0.0, 0.445));
    let mut post2 = make_cylinder(0.032, 0.35, 12, 3);
    post2.translate(Vec3::new(3.4, 0.0, 0.195));
    let m1 = forma_core::boolean::boolean_op(&bar, &post1, forma_core::boolean::BoolOp::Union, None, 4)
        .expect("union 1");
    let base = forma_core::boolean::boolean_op(&m1, &post2, forma_core::boolean::BoolOp::Union, None, 5)
        .expect("union 2");

    let mut run1 = base.clone();
    let stats1 = unwrap_lscm(&mut run1, 45.0, 0.01).expect("unwrap run1");
    let mut run2 = base.clone();
    let stats2 = unwrap_lscm(&mut run2, 45.0, 0.01).expect("unwrap run2");

    assert_eq!(stats1.charts, stats2.charts, "chart count must be deterministic");
    assert!((stats1.utilization - stats2.utilization).abs() < 1e-12);
    assert_eq!(stats1.inverted_tris, 0, "expected zero inverted UV tris");
    // Longest single indivisible quad on the middle ramp is 3.04m while total surface area is ~2.53 m^2,
    // so the theoretical square-atlas ceiling is 2.53 / 3.04^2 = 27.4%.
    assert!(
        stats1.utilization >= 0.25,
        "expected >=25% atlas utilization (near 27.4% theoretical ceiling), got {:.1}%",
        stats1.utilization * 100.0
    );
    // Byte-identical GLB output across runs
    let g1 = write_glb_bytes(&run1, true).unwrap();
    let g2 = write_glb_bytes(&run2, true).unwrap();
    assert_eq!(g1, g2, "unwrapped GLB must be byte-identical across runs");

    // Multi-segment elongated rail with baseplates reaches >40% utilization
    let seg_pts = vec![
        Vec3::new(-4.0, 0.0, 0.85),
        Vec3::new(-2.5, 0.0, 0.85),
        Vec3::new(-1.0, 0.0, 0.85),
        Vec3::new(0.5, 0.0, 0.60),
        Vec3::new(2.0, 0.0, 0.35),
        Vec3::new(4.0, 0.0, 0.35),
    ];
    let mut seg_rail = forma_core::primitives::make_tube(&seg_pts, 0.045, 16, false, 10).unwrap();
    for x in [-3.4, -1.5, 1.5, 3.4] {
        let mut plate = make_box(0.32, 0.42, 0.03, 11);
        plate.translate(Vec3::new(x, 0.0, 0.015));
        seg_rail.append_mesh(&plate);
    }
    let seg_stats = unwrap_lscm(&mut seg_rail, 45.0, 0.01).expect("unwrap seg_rail");
    assert_eq!(seg_stats.inverted_tris, 0);
    assert!(
        seg_stats.utilization >= 0.45,
        "expected >=45% utilization on segmented rail + plates, got {:.1}%",
        seg_stats.utilization * 100.0
    );
}

#[test]
fn test_renderer_per_view_tight_framing_on_elongated_prop() {
    // 20:1 aspect ratio beam (8.0m X, 0.4m Y, 0.4m Z)
    let beam = make_box(8.0, 0.4, 0.4, 1);
    let png = render_quad_png_bytes(&beam, 256).expect("quad png");
    assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut rendered: Vec<Vec<u8>> = Vec::new();
    for view in ["quad", "front", "back", "right", "left", "top", "iso"] {
        let bytes = render_view_png_bytes(&beam, 256, view).expect(view);
        assert_eq!(&bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert!(bytes.len() > 1500, "view '{view}' PNG too small ({} bytes)", bytes.len());
        rendered.push(bytes);
    }
    assert_ne!(rendered[1], rendered[3], "front and right views of 20:1 beam must differ");
    assert_ne!(rendered[1], rendered[6], "front and iso views of 20:1 beam must differ");
    let svg = render_blueprint_svg_string(&beam, "beam").expect("svg");
    assert!(svg.contains("8.000 m"));
    assert!(svg.contains("0.400 m"));
}

#[test]
fn test_sweep_and_prune_many_disjoint_shells_fast_and_accurate() {
    // 10 x 10 x 10 = 1,000 disjoint shells verified via sweep-and-prune broadphase.
    let mut grid = PolyMesh::new();
    let unit = make_box(0.5, 0.5, 0.5, 1);
    for ix in 0..10 {
        for iy in 0..10 {
            for iz in 0..10 {
                let mut c = unit.clone();
                c.translate(Vec3::new(ix as f64 * 1.0, iy as f64 * 1.0, iz as f64 * 1.0));
                grid.append_mesh(&c);
            }
        }
    }
    let t0 = Instant::now();
    let ov = has_overlapping_components(&grid);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(!ov, "disjoint 1,000-shell grid must not report overlap");
    let max_ms = if cfg!(debug_assertions) { 2000.0 } else { 250.0 };
    assert!(
        elapsed_ms < max_ms,
        "1,000-shell overlap check took too long: {elapsed_ms:.2} ms (limit {max_ms:.0} ms)"
    );

    // Inject one overlapping shell into the grid -> must return true
    let mut collider = make_box(0.6, 0.6, 0.6, 2);
    collider.translate(Vec3::new(4.2, 4.2, 4.2));
    grid.append_mesh(&collider);
    assert!(
        has_overlapping_components(&grid),
        "injected overlapping shell must be detected"
    );

    // Valid negative-volume inner cavity inside an outer shell -> must return false
    let mut hollow = make_box(2.0, 2.0, 2.0, 3);
    let mut cavity = make_box(1.0, 1.0, 1.0, 4);
    cavity.flip_winding();
    hollow.append_mesh(&cavity);
    assert!(
        !has_overlapping_components(&hollow),
        "valid negative-volume inner cavity must not trigger overlap"
    );
}
