//! End-to-end tests for Forma's pure-Rust cinema stack:
//! - SAH-BVH GGX path tracer (Pbr / Clay / Wireframe)
//! - A-Trous G-buffer denoiser, Kawase diamond starlight glare, AgX tonemapping & SDF vector typography
//! - 48kHz stereo procedural audio synthesis & WAV export
//! - Pure-Rust Baseline JPEG encoder & QuickTime MOV muxer with synced LPCM audio
//! - Draco glTF compression detection diagnostics

use forma_core::audio::{synthesize_audio, write_wav};
use forma_core::postfx::{compose_laser_wipe, draw_hud_badge};
use forma_core::video::{encode_jpeg_rgb, write_quicktime_mov};
use forma_core::{AudioCue, ComputeDevice, Material, RenderMode, Scene, StudioCamera, StudioLight, TitleOverlay};
use forma_core::math::Vec3;

#[test]
fn test_pbr_clay_wireframe_render_and_typography() {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    scene.add_cyl("hero", 0.15, 0.30, 32, Vec3::new(0.0, 0.0, 0.15), 'z').unwrap();
    scene.add_cyl("obsidian_plinth", 0.40, 0.04, 48, Vec3::new(0.0, 0.0, -0.02), 'z').unwrap();

    // Assign luxury chrome & obsidian materials
    let mut hero = scene.get_part("hero").unwrap().as_ref().clone();
    hero.assign_material(
        Material {
            name: "mirror_chrome".into(),
            color: [0.95, 0.97, 0.99, 1.0],
            metallic: 1.0,
            roughness: 0.04,
            coat: 0.4,
            coat_roughness: 0.015,
            ..Default::default()
        },
        None,
    );
    scene.set_part("hero", hero).unwrap();

    let mut plinth = scene.get_part("obsidian_plinth").unwrap().as_ref().clone();
    plinth.assign_material(
        Material {
            name: "obsidian".into(),
            color: [0.005, 0.006, 0.008, 1.0],
            metallic: 0.05,
            roughness: 0.05,
            coat: 0.9,
            coat_roughness: 0.015,
            ior: 1.55,
            micro_roughness: 0.03,
            ..Default::default()
        },
        None,
    );
    scene.set_part("obsidian_plinth", plinth).unwrap();

    scene.studio.camera = Some(StudioCamera {
        pos: Vec3::new(-0.7, -1.2, 0.35),
        target: Vec3::new(0.0, 0.0, 0.14),
        up: Vec3::Z,
        lens_mm: 58.0,
        fstop: 4.5,
        focus_dist: None,
        blades: 9,
    });
    scene.studio.lights.push(StudioLight::Area {
        pos: Vec3::new(-0.8, -0.8, 0.9),
        target: Vec3::new(0.0, 0.0, 0.15),
        width: 1.2,
        height: 0.5,
        color: [0.96, 0.98, 1.0],
        strength: 12.0,
        gradient: true,
        camera_visible: false,
    });
    scene.studio.overlays.push(TitleOverlay {
        eyebrow: "TEST SUITE".into(),
        title: "FORMA CINEMA".into(),
        subtitle: "PURE RUST".into(),
        caption: "PBR · AGX · GLARE".into(),
        footer: String::new(),
        x: 0.65,
        y: 0.5,
        alpha: 0.95,
        color: [0.95, 0.97, 1.0],
        divider: true,
    });

    let pbr = scene.render_pbr_rgb(None, 160, 96, 4, RenderMode::Pbr).unwrap();
    let clay = scene.render_pbr_rgb(None, 160, 96, 2, RenderMode::Clay).unwrap();
    let mut wire = scene.render_pbr_rgb(None, 160, 96, 2, RenderMode::Wireframe).unwrap();
    assert_eq!(pbr.len(), 160 * 96 * 3);
    assert_eq!(clay.len(), 160 * 96 * 3);
    assert_eq!(wire.len(), 160 * 96 * 3);
    assert!(pbr.iter().any(|&v| v > 40), "PBR render should contain bright reflections/typography");
    assert!(clay.iter().any(|&v| v > 60), "Clay AO render should illuminate geometry");
    assert!(wire.iter().any(|&v| v > 80), "Wireframe render should emit bright edge lines");

    draw_hud_badge(&mut wire, 160, 96, "02 / WIRE", "TEST", 1.0);
    let wiped = compose_laser_wipe(&pbr, &wire, 160, 96, 0.5, [0.9, 0.95, 1.0]);
    assert_eq!(wiped.len(), 160 * 96 * 3);

    // Verify pure-Rust PNG encoding
    let png = scene.render_pbr_png_bytes(None, 128, 72, 2, RenderMode::Pbr).unwrap();
    assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

    // On macOS, explicitly verify Metal GPU compute produces consistent output vs CPU reference!
    #[cfg(target_os = "macos")]
    {
        let gpu_pbr = scene
            .render_pbr_rgb_with_device(None, 128, 72, 8, RenderMode::Pbr, ComputeDevice::Gpu)
            .expect("macOS Metal GPU render must succeed");
        let cpu_pbr = scene
            .render_pbr_rgb_with_device(None, 128, 72, 8, RenderMode::Pbr, ComputeDevice::Cpu)
            .expect("CPU fallback render must succeed");
        assert_eq!(gpu_pbr.len(), cpu_pbr.len());
        let mean_abs_diff: f64 = gpu_pbr
            .iter()
            .zip(cpu_pbr.iter())
            .map(|(&a, &b)| (a as f64 - b as f64).abs())
            .sum::<f64>()
            / gpu_pbr.len() as f64;
        assert!(
            mean_abs_diff < 12.0,
            "Metal GPU & CPU path tracer outputs diverged too far (mean_abs_diff={mean_abs_diff:.2})"
        );
    }
}

#[test]
fn test_procedural_audio_jpeg_and_quicktime_mov_muxing() {
    let cues = vec![
        AudioCue::Pad { root_hz: 73.42, gain: 0.9 },
        AudioCue::Impact { time_s: 0.05, f_start: 90.0, f_end: 36.7, dur_s: 0.8, gain: 0.35 },
        AudioCue::Chime { time_s: 0.2, freq_hz: 1174.66, dur_s: 0.8, gain: 0.12, pan: -0.3 },
        AudioCue::Riser { hit_s: 0.8, dur_s: 0.5, gain: 0.12 },
        AudioCue::Click { time_s: 0.8, gain: 0.22 },
    ];
    let pcm = synthesize_audio(&cues, 1.0);
    assert_eq!(pcm.len(), 48_000 * 2);
    let max_amp = pcm.iter().map(|&s| s.unsigned_abs()).max().unwrap_or(0);
    assert!(max_amp > 2000, "synthesized audio should be audible (max_amp={max_amp})");

    let tmp_dir = std::env::temp_dir();
    let wav_path = tmp_dir.join("forma_cinema_test.wav");
    write_wav(&wav_path, &pcm).unwrap();
    let wav_bytes = std::fs::read(&wav_path).unwrap();
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");
    let _ = std::fs::remove_file(&wav_path);

    // Encode 4 synthetic RGB frames to Baseline JPEG + QuickTime MOV with synced audio
    let w = 64usize;
    let h = 48usize;
    let mut jpegs = Vec::new();
    for f in 0..4 {
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                rgb[idx] = ((x * 4 + f * 16) % 255) as u8;
                rgb[idx + 1] = ((y * 5) % 255) as u8;
                rgb[idx + 2] = 180;
            }
        }
        let jpg = encode_jpeg_rgb(w, h, &rgb, 90);
        assert_eq!(&jpg[0..2], &[0xFF, 0xD8]); // SOI
        assert_eq!(&jpg[jpg.len() - 2..], &[0xFF, 0xD9]); // EOI
        jpegs.push(jpg);
    }

    let mov_path = tmp_dir.join("forma_cinema_test.mov");
    write_quicktime_mov(&mov_path, w as u16, h as u16, 24, &jpegs, Some(&pcm)).unwrap();
    let mov_bytes = std::fs::read(&mov_path).unwrap();
    assert_eq!(&mov_bytes[4..8], b"ftyp");
    assert!(mov_bytes.windows(4).any(|w| w == b"moov"));
    assert!(mov_bytes.windows(4).any(|w| w == b"jpeg"));
    assert!(mov_bytes.windows(4).any(|w| w == b"sowt"));
    let _ = std::fs::remove_file(&mov_path);
}

#[test]
fn test_draco_glb_helpful_error_message() {
    // Minimal synthetic GLB advertising KHR_draco_mesh_compression on primitive
    let json = r#"{"asset":{"version":"2.0"},"accessors":[{"componentType":5126,"count":3,"type":"VEC3"}],"bufferViews":[{"buffer":0,"byteLength":4}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"extensions":{"KHR_draco_mesh_compression":{"bufferView":0,"attributes":{"POSITION":0}}}}]}]}"#;
    let mut json_padded = json.as_bytes().to_vec();
    while json_padded.len() % 4 != 0 {
        json_padded.push(b' ');
    }
    let bin = [0u8; 4];
    let total_len = 12 + 8 + json_padded.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // glTF
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_padded.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // JSON
    glb.extend_from_slice(&json_padded);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // BIN
    glb.extend_from_slice(&bin);

    let err = forma_core::import::read_glb_bytes(&glb).unwrap_err();
    assert!(err.contains("KHR_draco_mesh_compression"), "unexpected error: {err}");
}
