//! Declarative studio photography, path-tracing, post-processing, typography, and audio scene config.
//! Pure data types with zero external dependencies beyond `serde`.

use crate::math::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ComputeDevice {
    /// Automatically utilize ALL available GPUs + ALL CPU cores in heterogeneous hybrid parallel mode.
    Auto,
    /// Require GPU compute acceleration only (errors if no GPU is available).
    Gpu,
    /// Force multi-threaded CPU path tracing only.
    Cpu,
}

impl ComputeDevice {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_lowercase().as_str() {
            "auto" | "all" | "hybrid" | "both" => Ok(Self::Auto),
            "gpu" | "metal" => Ok(Self::Gpu),
            "cpu" => Ok(Self::Cpu),
            other => Err(format!("unknown device '{other}' (expected auto, hybrid, gpu, or cpu)")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RenderMode {
    /// Physically-based multi-bounce GGX path tracer with AgX, glare, and denoiser.
    Pbr,
    /// Museum porcelain matte clay pass with raytraced hemisphere ambient occlusion.
    Clay,
    /// Dark reflective obsidian core with luminous platinum CAD wireframe overlay.
    Wireframe,
}

impl RenderMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_lowercase().as_str() {
            "pbr" | "hero" | "cycles" | "pathtrace" | "luxury" => Ok(Self::Pbr),
            "clay" | "ao" | "white" => Ok(Self::Clay),
            "wire" | "wireframe" | "cad" => Ok(Self::Wireframe),
            other => Err(format!(
                "unknown render mode '{other}' (expected pbr, clay, or wireframe)"
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudioCamera {
    pub pos: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    /// Focal length in mm on a 36mm full-frame sensor (default 65mm).
    pub lens_mm: f64,
    /// Aperture f-stop for thin-lens DOF (<= 0 disables DOF; default 5.6).
    pub fstop: f64,
    /// Optional explicit focus distance (defaults to |target - pos|).
    pub focus_dist: Option<f64>,
    /// Aperture bokeh blade count (default 9).
    pub blades: u32,
}

impl Default for StudioCamera {
    fn default() -> Self {
        Self {
            pos: Vec3::new(-0.8, -1.6, 0.45),
            target: Vec3::new(0.0, 0.0, 0.2),
            up: Vec3::Z,
            lens_mm: 65.0,
            fstop: 5.6,
            focus_dist: None,
            blades: 9,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum StudioLight {
    /// Physical rectangular softbox card. With `gradient = true`, emits a silky
    /// smooth EASE-feathered luminance profile ideal for liquid-chrome jewelry reflections.
    Area {
        pos: Vec3,
        target: Vec3,
        width: f64,
        height: f64,
        color: [f32; 3],
        strength: f32,
        gradient: bool,
        camera_visible: bool,
    },
    /// Focused studio spotlight with soft angular penumbra.
    Spot {
        pos: Vec3,
        target: Vec3,
        color: [f32; 3],
        energy: f32,
        angle_deg: f64,
        blend: f64,
        radius: f64,
    },
    /// Omnidirectional spherical studio lamp.
    Point {
        pos: Vec3,
        color: [f32; 3],
        energy: f32,
        radius: f64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostConfig {
    /// Exposure stops (default 0.0).
    pub exposure: f32,
    /// Contrast boost after AgX curve (default 1.08).
    pub contrast: f32,
    /// 4-point diamond starlight glare intensity (default 0.26).
    pub streaks_strength: f32,
    /// Linear HDR luminance threshold for starlight streaks (default 2.6).
    pub streaks_threshold: f32,
    /// Number of starlight rays (default 4).
    pub streaks_count: u32,
    /// Starlight rotation angle in degrees (default 32.0).
    pub streaks_angle_deg: f32,
    /// Soft cinema bloom halation intensity (default 0.16).
    pub bloom_strength: f32,
    /// Linear HDR luminance threshold for bloom (default 1.5).
    pub bloom_threshold: f32,
    /// Bloom blur radius in pixels at 1080p scale (default 18.0).
    pub bloom_radius: f32,
    /// Edge-preserving joint-bilateral a-trous G-buffer denoiser (default true).
    pub denoise: bool,
    /// Subtle radial lens vignette [0..1] (default 0.14).
    pub vignette: f32,
}

impl Default for PostConfig {
    fn default() -> Self {
        Self {
            exposure: 0.15,
            contrast: 1.06,
            streaks_strength: 0.26,
            streaks_threshold: 2.6,
            streaks_count: 4,
            streaks_angle_deg: 32.0,
            bloom_strength: 0.15,
            bloom_threshold: 1.5,
            bloom_radius: 18.0,
            denoise: true,
            vignette: 0.14,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TitleOverlay {
    pub eyebrow: String,
    pub title: String,
    pub subtitle: String,
    pub caption: String,
    pub footer: String,
    /// Normalized screen center X [0..1] (default 0.68 for right-side end card).
    pub x: f32,
    /// Normalized screen center Y [0..1] from top (default 0.50).
    pub y: f32,
    /// Overall opacity [0..1].
    pub alpha: f32,
    /// Base tint RGB [0..1] (default platinum).
    pub color: [f32; 3],
    /// Draw tapered hairline divider between title and subtitle.
    pub divider: bool,
}

impl Default for TitleOverlay {
    fn default() -> Self {
        Self {
            eyebrow: String::new(),
            title: String::new(),
            subtitle: String::new(),
            caption: String::new(),
            footer: String::new(),
            x: 0.68,
            y: 0.50,
            alpha: 1.0,
            color: [0.94, 0.96, 0.99],
            divider: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AudioCue {
    /// Lush dark-velvet major-9th obsidian luxury pad across the full clip.
    Pad { root_hz: f64, gain: f32 },
    /// Deep cinema sub-bass impact drop at `time_s`.
    Impact { time_s: f64, f_start: f64, f_end: f64, dur_s: f64, gain: f32 },
    /// Crystalline FM jewelry chime bell at `time_s`.
    Chime { time_s: f64, freq_hz: f64, dur_s: f64, gain: f32, pan: f32 },
    /// Airy shimmer reverse riser peaking cleanly at `hit_s`.
    Riser { hit_s: f64, dur_s: f64, gain: f32 },
    /// Precision Swiss-watch mechanical lock click at `time_s`.
    Click { time_s: f64, gain: f32 },
    /// Karplus-Strong physical plucked string (Guqin / Guzheng / Harp / Koto).
    Pluck { time_s: f64, freq_hz: f64, dur_s: f64, gain: f32, pan: f32, bright: f32 },
    /// Expressive breathy bamboo flute / Xiao / Shakuhachi sustained swell.
    Flute { time_s: f64, freq_hz: f64, dur_s: f64, gain: f32, pan: f32, vibrato: f32 },
    /// Immersive stereo natural environment bed (mountain wind + distant waterfall murmur).
    Ambient { gain: f32, wind: f32, water: f32 },
}

/// Physically-based atmospheric sky dome, directional sun, volumetric valley mist & Mie God Rays.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkyConfig {
    pub enabled: bool,
    /// Unit vector pointing TOWARD the sun (e.g. (0.15, 0.96, 0.22) for golden sunset).
    pub sun_dir: Vec3,
    /// Direct sun tint RGB.
    pub sun_color: [f32; 3],
    /// Direct sun irradiance multiplier.
    pub sun_energy: f32,
    /// Angular sun disc radius in degrees (controls both sun disc size and soft shadow penumbra).
    pub sun_radius_deg: f32,
    /// Upper sky zenith color.
    pub zenith: [f32; 3],
    /// Horizon scattering band color.
    pub horizon: [f32; 3],
    /// Warm circumsolar Mie halo color.
    pub haze: [f32; 3],
    /// Backlit volumetric cloud layer coverage [0..1].
    pub clouds: f32,
    /// Exponential height-fog density (0 disables fog & volumetric march).
    pub fog_density: f32,
    /// Fog vertical scale height in scene units (meters).
    pub fog_height: f32,
    /// Base Z elevation where valley mist pools.
    pub fog_base_z: f32,
    /// Ambient fog in-scattering color.
    pub fog_color: [f32; 3],
    /// Shadowed ray-marched Mie God-Ray intensity (Tyndall shafts).
    pub godrays: f32,
    /// Henyey-Greenstein phase anisotropy [-0.95..0.95] (0.72 = crisp forward shafts).
    pub godray_g: f32,
    /// Optional Radiance `.hdr` equirectangular sky environment map path (IBL lighting & reflections!).
    #[serde(default)]
    pub hdri_path: Option<String>,
    /// Azimuth rotation of HDRI environment map in degrees.
    #[serde(default)]
    pub hdri_rot_deg: f32,
    /// Exposure/radiance multiplier for HDRI environment map (default 1.0).
    #[serde(default = "default_hdri_strength")]
    pub hdri_strength: f32,
}

fn default_hdri_strength() -> f32 {
    1.0
}

impl Default for SkyConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            sun_dir: Vec3::new(0.18, 0.96, 0.20).normalized(),
            sun_color: [1.0, 0.64, 0.30],
            sun_energy: 6.5,
            sun_radius_deg: 1.6,
            zenith: [0.055, 0.085, 0.17],
            horizon: [0.72, 0.36, 0.17],
            haze: [1.0, 0.58, 0.22],
            clouds: 0.45,
            fog_density: 0.0,
            fog_height: 18.0,
            fog_base_z: 0.0,
            fog_color: [0.46, 0.31, 0.22],
            godrays: 0.0,
            godray_g: 0.74,
            hdri_path: None,
            hdri_rot_deg: 0.0,
            hdri_strength: 1.0,
        }
    }
}

/// Hardware-instanced 3D asset scatter group (1 cached BLAS BVH + thousands of zero-copy TLAS transforms!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstanceGroup {
    pub path: String,
    /// Little-endian float32 binary table of `[x, y, z, yaw_rad, sx, sy, sz]` (7 f32s per instance).
    pub transforms_path: String,
    pub wind_strength: f32,
    pub wind_speed: f32,
    pub wind_scale: f32,
    pub wind_dir: [f32; 2],
    pub time_sec: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudioConfig {
    pub camera: Option<StudioCamera>,
    pub world_color: [f32; 3],
    pub world_strength: f32,
    #[serde(default)]
    pub sky: SkyConfig,
    /// Animation time in seconds (auto-populated from scene scalar `time` for animated water/mist/clouds).
    #[serde(default)]
    pub time_sec: f32,
    pub lights: Vec<StudioLight>,
    #[serde(default)]
    pub instances: Vec<InstanceGroup>,
    pub post: PostConfig,
    pub overlays: Vec<TitleOverlay>,
    pub audio_cues: Vec<AudioCue>,
    /// Optional overall fade-to-black multiplier [0..1] (1 = normal, 0 = black).
    pub fade: f32,
}

impl Default for StudioConfig {
    fn default() -> Self {
        Self {
            camera: None,
            world_color: [0.002, 0.0025, 0.0038],
            world_strength: 1.0,
            sky: SkyConfig::default(),
            time_sec: 0.0,
            lights: Vec::new(),
            instances: Vec::new(),
            post: PostConfig::default(),
            overlays: Vec::new(),
            audio_cues: Vec::new(),
            fade: 1.0,
        }
    }
}
