//! Forma-Pipe: Declarative pipeline modeling dialect (`name = prim(...) | op(...)`).
//!
//! Grammar overview:
//!   stmt  := ID '=' expr | expr
//!   expr  := pipe_item ('|' pipe_item)*
//!   item  := call | ID | scalar_expr | tuple | list
//!   call  := ID '(' [arg (',' arg)*] ')'
//!   arg   := [ID '='] expr

use forma_core::boolean::BoolOp;
use forma_core::math::Vec3;
use forma_core::selector::{EdgeSelector, FaceSelector};
use forma_core::{PolyMesh, Scene};
use std::collections::HashMap;
use std::f64::consts::PI;

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Num(f64),
    Str(String),
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Eq,
    Pipe,
    Plus,
    Minus,
    Star,
    Slash,
    Newline,
    Eof,
}

impl Tok {
    fn describe(&self) -> String {
        match self {
            Tok::Ident(s) => format!("identifier '{s}'"),
            Tok::Num(v) => format!("number '{v}'"),
            Tok::Str(s) => format!("string \"{s}\""),
            Tok::LParen => "'('".into(),
            Tok::RParen => "')'".into(),
            Tok::LBracket => "'['".into(),
            Tok::RBracket => "']'".into(),
            Tok::Comma => "','".into(),
            Tok::Eq => "'='".into(),
            Tok::Pipe => "'|'".into(),
            Tok::Plus => "'+'".into(),
            Tok::Minus => "'-'".into(),
            Tok::Star => "'*'".into(),
            Tok::Slash => "'/'".into(),
            Tok::Newline => "end of line".into(),
            Tok::Eof => "end of input".into(),
        }
    }
}

fn tokenize(src: &str) -> Result<Vec<(Tok, usize)>, String> {
    let mut out = Vec::new();
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut line = 1usize;
    let mut depth = 0i32;

    while i < chars.len() {
        let c = chars[i];
        if c == ' ' || c == '\t' || c == '\r' {
            i += 1;
            continue;
        }
        if c == '\\' && i + 1 < chars.len() && chars[i + 1] == '\n' {
            i += 2;
            line += 1;
            continue;
        }
        if c == '#' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '\n' {
            line += 1;
            i += 1;
            if depth == 0 {
                // Consume the entire contiguous run of whitespace/newlines/comments in O(N) total
                // time; if the next real character is '|', suppress the newline (multi-line pipe).
                while i < chars.len() {
                    if chars[i] == '\n' {
                        line += 1;
                        i += 1;
                    } else if chars[i] == ' ' || chars[i] == '\t' || chars[i] == '\r' {
                        i += 1;
                    } else if chars[i] == '#' {
                        while i < chars.len() && chars[i] != '\n' {
                            i += 1;
                        }
                    } else {
                        break;
                    }
                }
                if i < chars.len() && chars[i] == '|' {
                    continue;
                }
                out.push((Tok::Newline, line));
            }
            continue;
        }
        match c {
            '(' => { depth += 1; out.push((Tok::LParen, line)); i += 1; }
            ')' => { depth -= 1; out.push((Tok::RParen, line)); i += 1; }
            '[' => { depth += 1; out.push((Tok::LBracket, line)); i += 1; }
            ']' => { depth -= 1; out.push((Tok::RBracket, line)); i += 1; }
            ',' => { out.push((Tok::Comma, line)); i += 1; }
            '=' => { out.push((Tok::Eq, line)); i += 1; }
            '|' => { out.push((Tok::Pipe, line)); i += 1; }
            '+' => { out.push((Tok::Plus, line)); i += 1; }
            '-' => { out.push((Tok::Minus, line)); i += 1; }
            '*' => { out.push((Tok::Star, line)); i += 1; }
            '/' => { out.push((Tok::Slash, line)); i += 1; }
            ';' => { out.push((Tok::Newline, line)); i += 1; }
            '"' | '\'' => {
                let q = c;
                i += 1;
                let mut s = String::new();
                while i < chars.len() && chars[i] != q {
                    s.push(chars[i]);
                    i += 1;
                }
                if i >= chars.len() {
                    return Err(format!("line {line}: unterminated string literal"));
                }
                i += 1;
                out.push((Tok::Str(s), line));
            }
            c if c.is_ascii_digit() || (c == '.' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit()) => {
                let start = i;
                while i < chars.len()
                    && (chars[i].is_ascii_digit()
                        || chars[i] == '.'
                        || chars[i] == 'e'
                        || chars[i] == 'E'
                        || ((chars[i] == '+' || chars[i] == '-')
                            && i > start
                            && (chars[i - 1] == 'e' || chars[i - 1] == 'E')))
                {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                let v: f64 = s.parse().map_err(|_| format!("line {line}: invalid number '{s}'"))?;
                out.push((Tok::Num(v), line));
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                out.push((Tok::Ident(s), line));
            }
            _ => return Err(format!("line {line}: unexpected character '{c}'")),
        }
    }
    out.push((Tok::Eof, line));
    Ok(out)
}

#[derive(Debug, Clone)]
enum Val {
    Num(f64),
    Bool(bool),
    Str(String),
    List(Vec<Val>),
    Mesh(PolyMesh),
}

impl Val {
    fn as_num(&self, ctx: &str) -> Result<f64, String> {
        match self {
            Val::Num(n) => Ok(*n),
            _ => Err(format!("{ctx}: expected number")),
        }
    }
    fn as_bool(&self, ctx: &str) -> Result<bool, String> {
        match self {
            Val::Bool(b) => Ok(*b),
            Val::Num(n) => Ok(*n != 0.0),
            _ => Err(format!("{ctx}: expected bool")),
        }
    }
    fn as_str(&self, ctx: &str) -> Result<&str, String> {
        match self {
            Val::Str(s) => Ok(s.as_str()),
            _ => Err(format!("{ctx}: expected string")),
        }
    }
    fn as_vec3(&self, ctx: &str) -> Result<Vec3, String> {
        match self {
            Val::List(v) if v.len() == 3 => Ok(Vec3::new(
                v[0].as_num(ctx)?,
                v[1].as_num(ctx)?,
                v[2].as_num(ctx)?,
            )),
            _ => Err(format!("{ctx}: expected 3-tuple (x, y, z)")),
        }
    }
    fn as_vec3_list(&self, ctx: &str) -> Result<Vec<Vec3>, String> {
        match self {
            Val::List(v) if v.len() == 3 && matches!(v[0], Val::Num(_)) => {
                Ok(vec![self.as_vec3(ctx)?])
            }
            Val::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    out.push(it.as_vec3(ctx)?);
                }
                Ok(out)
            }
            _ => Err(format!("{ctx}: expected (x,y,z) or [(x,y,z), ...]")),
        }
    }
    fn as_vec2_list(&self, ctx: &str) -> Result<Vec<(f64, f64)>, String> {
        match self {
            Val::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    match it {
                        Val::List(p) if p.len() == 2 => {
                            out.push((p[0].as_num(ctx)?, p[1].as_num(ctx)?));
                        }
                        _ => return Err(format!("{ctx}: expected list of (a, b) pairs")),
                    }
                }
                Ok(out)
            }
            _ => Err(format!("{ctx}: expected list of (a, b) pairs")),
        }
    }
    fn as_mesh(&self, ctx: &str) -> Result<PolyMesh, String> {
        match self {
            Val::Mesh(m) => Ok(m.clone()),
            _ => Err(format!("{ctx}: expected mesh")),
        }
    }
}

const MAX_PARSE_DEPTH: usize = 128;
const MAX_BATCH_POINTS: usize = 512;
const MAX_COMP_ITERS: usize = 512;
const MAX_TOTAL_COMP_STEPS: usize = 8192;
const MAX_MACRO_DEPTH: usize = 16;
const MAX_MACRO_CALLS: usize = 2048;

/// Count-like arguments (segs, levels, n, degree) must be whole non-negative integers.
fn whole_count(v: f64, ctx: &str) -> Result<usize, String> {
    if v.is_finite() && v >= 0.0 && v.fract() == 0.0 && v <= 1.0e9 {
        Ok(v as usize)
    } else {
        Err(format!("{ctx}: count arguments (segs, levels, n, degree) must be whole numbers >= 0 (got {v})"))
    }
}

/// Whole signed integer helper for `range(start, stop, step)` bounds.
fn whole_int(v: f64, ctx: &str) -> Result<i64, String> {
    if v.is_finite() && v.fract() == 0.0 && v.abs() <= 1.0e9 {
        Ok(v as i64)
    } else {
        Err(format!("{ctx}: range bounds/step must be finite whole integers (got {v})"))
    }
}

fn check_finite(v: f64, ctx: &str) -> Result<f64, String> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("{ctx}: non-finite numeric result ({v})"))
    }
}

fn edit_distance(a: &str, b: &str) -> usize {
    let ab: Vec<char> = a.chars().collect();
    let bb: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut curr = vec![0usize; bb.len() + 1];
    for (i, &ca) in ab.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bb.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bb.len()]
}

fn check_allowed_kwargs(kw: &HashMap<String, Val>, allowed: &[&str], ctx: &str) -> Result<(), String> {
    if kw.is_empty() {
        return Ok(());
    }
    let mut unknown: Vec<&str> = kw
        .keys()
        .map(|k| k.as_str())
        .filter(|k| !allowed.contains(k))
        .collect();
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort_unstable();
    let first = unknown[0];
    let suggestion = allowed
        .iter()
        .map(|&cand| (edit_distance(first, cand), cand))
        .filter(|&(d, _)| d <= 2)
        .min_by_key(|&(d, _)| d)
        .map(|(_, cand)| format!(" — did you mean '{cand}'?"))
        .unwrap_or_default();
    if allowed.is_empty() {
        Err(format!("{ctx}: unknown keyword argument '{first}' (accepts positional arguments only)"))
    } else {
        Err(format!(
            "{ctx}: unknown keyword argument '{first}'{suggestion} (valid: {})",
            allowed.join(", ")
        ))
    }
}

fn warn_if_clamped(scene: &mut Scene, op: &str, param: &str, requested: usize, lo: usize, hi: usize) {
    if requested < lo || requested > hi {
        let clamped = requested.clamp(lo, hi);
        scene.push_warning(format!(
            "{op}: {param}={requested} clamped to {clamped} (supported range {lo}..={hi})"
        ));
    }
}

/// Maximum number of positional arguments each function accepts.
fn max_call_positional(name: &str) -> Option<usize> {
    Some(match name {
        "sqrt" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "abs" | "deg" | "rad" => 1,
        "atan2" | "min" | "max" | "pow" | "step" => 2,
        "clamp" | "lerp" | "mix" | "smoothstep" | "select" => 3,
        "camera" => 2,
        "world" => 2,
        "sky" => 0,
        "instances" => 2,
        "light_area" => 4,
        "light_spot" => 3,
        "light_point" => 2,
        "post" => 0,
        "title" => 2,
        "audio_pad" => 2,
        "audio_impact" => 2,
        "audio_chime" => 2,
        "audio_riser" => 2,
        "audio_click" => 2,
        "audio_pluck" => 2,
        "audio_flute" => 2,
        "audio_ambient" => 1,
        "terrain" | "heightfield" => 4,
        "rock_spire" | "mountain" => 3,
        "eave_roof" | "pagoda_roof" => 4,
        "arch_bridge" => 3,
        "tree" => 3,
        "scatter_leaves" => 2,
        "scatter_particles" => 2,
        "waterfall" => 3,
        "bezier" => 2,
        "nurbs" | "bspline" => 3,
        "clearance" | "section" => 2,
        "checkpoint" | "rollback" | "del" | "remove" | "units" | "unit" => 1,
        "undo" => 0,
        "box" => 3,
        "cyl" | "cylinder" | "prism" => 4,
        "cone" | "frustum" => 4,
        "sphere" => 2,
        "torus" => 3,
        "revolve" => 2,
        "arc_tube" => 7,
        "tube" => 3,
        "extrude2d" => 3,
        "pipe" | "hollow_cyl" => 5,
        "loft" => 2,
        "thread" | "helix" => 5,
        "sweep" => 2,
        "text3d" | "text" => 3,
        "gear" => 5,
        "load" | "import" => 2,
        _ => return None,
    })
}

/// Most positional arguments each pipeline op reads (not counting the piped mesh).
fn max_pipe_positional(op_name: &str) -> Option<usize> {
    Some(match op_name {
        "add" | "union" | "cut" | "sub" | "diff" | "intersect" => 1,
        "bevel" => 3,
        "shell" | "extrude" | "subsurf" | "subdiv" => 2,
        "inset" => 3,
        "move" | "translate" | "rot" | "rotate" | "scale" | "color" => 3,
        "align_z0" => 1,
        "align" => 3,
        "on" | "place_on" => 2,
        "mat" | "material" => 4,
        "mirror" => 2,
        "pattern_linear" | "array" | "pattern_radial" | "radial" => 3,
        "decimate" | "lod" | "remesh" => 1,
        "flat" => 0,
        "smooth" | "unwrap" | "uv" => 2,
        "solidify" | "deform" | "bisect" | "wind" | "wind_sway" => 3,
        _ => return None,
    })
}

fn check_positional_count(n: usize, max: Option<usize>, allowed_kw: Option<&[&str]>, ctx: &str) -> Result<(), String> {
    let Some(max) = max else { return Ok(()) };
    if n <= max {
        return Ok(());
    }
    let kws = match allowed_kw {
        Some(k) if !k.is_empty() => format!("; keywords: {}", k.join(", ")),
        _ => String::new(),
    };
    Err(format!("{ctx}: takes at most {max} positional argument(s), got {n}{kws}"))
}

const CALL_NAMES: &[&str] = &[
    "box", "cyl", "cylinder", "prism", "cone", "frustum", "sphere", "torus", "revolve", "arc_tube", "tube", "extrude2d",
    "pipe", "hollow_cyl", "loft", "thread", "helix", "sweep", "text3d", "text", "gear", "load", "import", "bezier", "nurbs",
    "bspline", "clearance", "section", "checkpoint", "rollback", "undo", "units", "unit", "del", "remove", "sqrt", "sin",
    "cos", "tan", "asin", "acos", "atan", "atan2", "abs", "deg", "rad",
    "min", "max", "clamp", "lerp", "mix", "smoothstep", "pow", "step", "select",
    "camera", "world", "sky", "instances", "light_area", "light_spot", "light_point", "post", "title",
    "audio_pad", "audio_impact", "audio_chime", "audio_riser", "audio_click",
    "audio_pluck", "audio_flute", "audio_ambient",
    "terrain", "heightfield", "rock_spire", "mountain", "eave_roof", "pagoda_roof",
    "arch_bridge", "tree", "scatter_leaves", "scatter_particles", "waterfall",
];

const PIPE_OP_NAMES: &[&str] = &[
    "add", "union", "cut", "sub", "diff", "intersect", "bevel", "shell", "extrude", "inset", "subsurf",
    "subdiv", "move", "translate", "rot", "rotate", "scale", "align_z0", "align", "on", "place_on", "mat", "material",
    "color", "mirror", "pattern_linear", "array", "pattern_radial", "radial", "decimate", "lod", "smooth", "flat",
    "solidify", "deform", "unwrap", "uv", "remesh", "bisect", "wind", "wind_sway",
];

/// " — did you mean 'x'?" for the closest known name, plus the full list of accepted names.
fn unknown_name_hint(name: &str, known: &[&str]) -> String {
    let lower = name.to_lowercase();
    let best = known.iter().map(|k| (edit_distance(&lower, k), *k)).min();
    let suggestion = match best {
        Some((d, k)) if d <= 2.max(name.len() / 3) => format!(" (did you mean '{k}'?)"),
        _ => String::new(),
    };
    format!("{suggestion}; accepted: {}", known.join(", "))
}

fn is_builtin_name(name: &str) -> bool {
    CALL_NAMES.contains(&name)
        || PIPE_OP_NAMES.contains(&name)
        || matches!(
            name,
            "def" | "for" | "in" | "range" | "true" | "True" | "false" | "False" | "pi" | "PI"
        )
}

fn allowed_call_kwargs(name: &str) -> Option<&'static [&'static str]> {
    Some(match name {
        "sqrt" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "abs" | "deg" | "rad" => &["x"],
        "atan2" => &["y", "x"],
        "min" | "max" | "pow" => &["a", "b"],
        "step" => &["edge", "x"],
        "clamp" => &["x", "lo", "hi"],
        "lerp" | "mix" => &["a", "b", "t"],
        "smoothstep" => &["e0", "e1", "x"],
        "select" => &["cond", "a", "b"],
        "camera" => &["pos", "at", "target", "look", "up", "lens", "fstop", "focus_dist", "blades"],
        "world" => &["color", "strength"],
        "sky" => &[
            "enabled", "sun_dir", "sun_color", "sun_energy", "sun_radius",
            "zenith", "horizon", "haze", "clouds",
            "fog_density", "fog_height", "fog_base_z", "fog_color",
            "godrays", "godray_g", "time",
            "hdri", "hdri_rot", "hdri_strength",
        ],
        "instances" => &[
            "path", "file", "transforms", "data",
            "wind_strength", "wind", "wind_speed", "speed", "wind_scale", "scale", "dir", "time",
        ],
        "light_area" => &["pos", "at", "target", "width", "w", "height", "h", "size", "color", "strength", "energy", "gradient", "visible"],
        "light_spot" => &["pos", "at", "target", "color", "energy", "strength", "angle", "blend", "radius"],
        "light_point" => &["pos", "at", "color", "energy", "strength", "radius"],
        "post" => &["exposure", "contrast", "streaks", "streaks_threshold", "streaks_count", "streaks_angle", "bloom", "bloom_threshold", "bloom_radius", "denoise", "vignette", "fade"],
        "title" => &["text", "title", "subtitle", "sub", "eyebrow", "caption", "footer", "x", "y", "alpha", "color", "divider"],
        "audio_pad" => &["root", "freq", "gain"],
        "audio_impact" => &["at", "time", "f_start", "f_end", "dur", "gain"],
        "audio_chime" => &["at", "time", "freq", "dur", "gain", "pan"],
        "audio_riser" => &["at", "hit", "time", "dur", "gain"],
        "audio_click" => &["at", "time", "gain"],
        "audio_pluck" => &["at", "time", "freq", "dur", "gain", "pan", "bright"],
        "audio_flute" => &["at", "time", "freq", "dur", "gain", "pan", "vibrato"],
        "audio_ambient" => &["gain", "wind", "water"],
        "terrain" | "heightfield" => &[
            "sx", "size_x", "w", "sy", "size_y", "d", "height", "h", "segs", "segs_x", "segs_y",
            "seed", "style", "lake_r", "rot", "rotate", "at", "center", "z0",
        ],
        "rock_spire" | "mountain" => &[
            "r", "radius", "h", "height", "segs", "segments", "seed", "crag", "twist",
            "rot", "rotate", "at", "center", "z0",
        ],
        "eave_roof" | "pagoda_roof" => &[
            "r_out", "ro", "r", "r_in", "ri", "h", "height", "sides", "segs", "flare", "curve", "thickness", "t",
            "rot", "rotate", "at", "center", "z0",
        ],
        "arch_bridge" => &[
            "length", "len", "l", "width", "w", "arch_h", "h", "height", "deck_t", "posts",
            "rot", "rotate", "at", "center", "z0",
        ],
        "tree" => &[
            "h", "height", "spread", "r", "trunk_r", "leaves", "leaf_count", "lean", "lean_x", "lean_y",
            "seed", "time", "wind", "style", "rot", "rotate", "at", "center", "z0",
        ],
        "scatter_leaves" => &[
            "count", "n", "center", "span", "span_x", "span_y", "z_min", "z_max", "size",
            "time", "seed", "wind", "wind_x", "wind_y", "rot", "rotate", "at", "z0",
        ],
        "scatter_particles" => &[
            "count", "n", "center", "span", "span_x", "span_y", "z_min", "z_max", "r", "radius",
            "time", "seed", "rise", "color", "emission", "rot", "rotate", "at", "z0",
        ],
        "waterfall" => &[
            "w", "width", "h", "height", "d", "depth", "segs", "segments", "seed",
            "rot", "rotate", "at", "center", "z0",
        ],
        "bezier" => &["points", "pts", "segs", "segments"],
        "nurbs" | "bspline" => &["points", "pts", "degree", "deg", "segs", "segments", "weights"],
        "clearance" => &["a", "b"],
        "section" => &["part", "p", "z"],
        "checkpoint" | "rollback" | "del" | "remove" => &["name", "tag"],
        "units" | "unit" => &["name", "unit"],
        "undo" => &[],
        "box" => &["sx", "x", "w", "width", "sy", "y", "d", "depth", "sz", "z", "h", "height", "rot", "rotate", "at", "center", "z0"],
        "cyl" | "cylinder" | "prism" => &["r", "radius", "h", "height", "len", "length", "segs", "segments", "sides", "axis", "rot", "rotate", "at", "center", "z0"],
        "cone" | "frustum" => &["r0", "r_bot", "r_bottom", "r1", "r_top", "h", "height", "segs", "segments", "axis", "rot", "rotate", "at", "center", "z0"],
        "sphere" => &["r", "radius", "segs", "segments", "rot", "rotate", "at", "center", "z0"],
        "torus" => &["R", "major", "r", "minor", "segs", "segments", "rot", "rotate", "at", "center", "z0"],
        "revolve" => &["profile", "points", "pts", "segs", "segments", "rot", "rotate", "at", "center", "z0"],
        "arc_tube" => &["center", "at", "rx", "r_x", "rz", "r_z", "start", "start_deg", "a0", "end", "end_deg", "a1", "r", "tube_r", "radius", "segs", "segments", "arc_segs", "rot", "rotate", "z0"],
        "tube" => &["points", "pts", "r", "radius", "segs", "segments", "closed", "rot", "rotate", "at", "center", "z0"],
        "extrude2d" => &["points", "pts", "z0", "z1", "holes", "rot", "rotate", "at", "center"],
        "pipe" | "hollow_cyl" => &["r_out", "ro", "outer", "r", "r_in", "ri", "inner", "h", "height", "len", "length", "segs", "segments", "axis", "rot", "rotate", "at", "center", "z0"],
        "loft" => &["sections", "profiles", "segs", "segments", "rot", "rotate", "at", "center", "z0"],
        "thread" | "helix" => &["r_minor", "r_min", "r_in", "r0", "r", "r_major", "r_maj", "r_out", "r1", "pitch", "p", "turns", "n", "segs", "segments", "rot", "rotate", "at", "center", "z0"],
        "sweep" => &["profile", "path", "closed", "scale_end", "taper", "twist", "twist_deg", "rot", "rotate", "at", "center", "z0"],
        "text3d" | "text" => &["text", "size", "h", "height", "depth", "d", "t", "rot", "rotate", "at", "center", "z0"],
        "gear" => &["teeth", "z", "n", "module", "m", "h", "height", "pressure_angle", "pa", "bore", "bore_r", "rot", "rotate", "at", "center", "z0"],
        "load" | "import" => &["path", "file", "yup", "rot", "rotate", "at", "center", "z0"],
        _ => return None,
    })
}

fn allowed_pipe_kwargs(op_name: &str) -> Option<&'static [&'static str]> {
    Some(match op_name {
        "add" | "union" | "cut" | "sub" | "diff" | "intersect" => &["other", "at"],
        "bevel" => &["edges", "w", "width", "r", "radius", "segs", "segments"],
        "shell" => &["t", "thickness", "wall", "open_top"],
        "extrude" => &["faces", "dist", "d"],
        "inset" => &["faces", "amt", "amount", "depth"],
        "subsurf" | "subdiv" => &["levels", "level", "n", "crease"],
        "move" | "translate" | "scale" | "align_z0" | "color" | "flat" => &[],
        "rot" | "rotate" => &["pivot", "center"],
        "align" => &["axis", "mode", "val", "to"],
        "on" | "place_on" => &["base", "gap"],
        "mat" | "material" => &[
            "name", "color", "metallic", "m", "roughness", "r", "faces", "tag",
            "coat", "coat_roughness", "ior", "transmission", "emission", "emission_strength",
            "micro_roughness", "subsurface", "sss", "shader", "shader_scale",
        ],
        "mirror" => &["axis", "union"],
        "pattern_linear" | "array" => &["count", "n", "step", "union"],
        "pattern_radial" | "radial" => &["count", "n", "r", "radius", "axis", "union"],
        "decimate" | "lod" => &["ratio", "faces", "target_faces"],
        "smooth" => &["angle", "weighted"],
        "solidify" => &["t", "thickness", "offset", "open_top"],
        "deform" => &["mode", "axis", "path", "corners", "angle", "factor", "subdivs"],
        "unwrap" | "uv" => &["angle", "margin"],
        "remesh" => &["voxel_size", "size"],
        "bisect" => &["normal", "offset", "clear_inner"],
        "wind" | "wind_sway" => &["strength", "speed", "scale", "dir", "flutter", "time"],
        _ => return None,
    })
}

#[derive(Clone)]
struct MacroParam {
    name: String,
    default_range: Option<(usize, usize)>,
}

#[derive(Clone)]
struct MacroDef {
    params: Vec<MacroParam>,
    body_start: usize,
    body_end: usize,
}

struct Parser<'a> {
    toks: Vec<(Tok, usize)>,
    pos: usize,
    depth: usize,
    stmts: usize,
    comp_steps: usize,
    macro_depth: usize,
    macro_calls: usize,
    scene: &'a mut Scene,
    vars: HashMap<String, Val>,
    macros: HashMap<String, MacroDef>,
}

impl<'a> Parser<'a> {
    fn enter(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_PARSE_DEPTH {
            return Err(format!("line {}: expression nesting exceeds limit ({MAX_PARSE_DEPTH})", self.line()));
        }
        Ok(())
    }
    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }
    fn peek(&self) -> &Tok {
        &self.toks[self.pos].0
    }
    fn line(&self) -> usize {
        self.toks[self.pos].1
    }
    fn bump(&mut self) -> Tok {
        let t = self.toks[self.pos].0.clone();
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        t
    }
    fn expect(&mut self, expected: &Tok) -> Result<(), String> {
        if self.peek() == expected {
            self.bump();
            Ok(())
        } else {
            Err(format!("line {}: expected {}, got {}", self.line(), expected.describe(), self.peek().describe()))
        }
    }

    fn run(&mut self) -> Result<(), String> {
        while !matches!(self.peek(), Tok::Eof) {
            while matches!(self.peek(), Tok::Newline) {
                self.bump();
            }
            if matches!(self.peek(), Tok::Eof) {
                break;
            }
            self.stmts += 1;
            let max_stmts = self.scene.max_statements;
            if max_stmts > 0 && self.stmts > max_stmts {
                return Err(format!("script exceeds maximum statement limit ({max_stmts})"));
            }
            self.parse_stmt()?;
            while matches!(self.peek(), Tok::Newline) {
                self.bump();
            }
        }
        Ok(())
    }

    fn parse_stmt(&mut self) -> Result<(), String> {
        // Check `def name(p1, p2=default) = expr`
        if matches!(self.peek(), Tok::Ident(s) if s == "def")
            && !matches!(self.toks.get(self.pos + 1).map(|t| &t.0), Some(Tok::Eq))
        {
            return self.parse_def_stmt();
        }
        // Check `ID = expr`
        if let Tok::Ident(name) = self.peek().clone() {
            if self.pos + 1 < self.toks.len() && matches!(self.toks[self.pos + 1].0, Tok::Eq) {
                self.bump(); // ident
                self.bump(); // '='
                let val = self.parse_pipe()?;
                let stored_val = match val {
                    Val::Mesh(m) => {
                        if !name.starts_with('_') {
                            self.scene.set_part(name.clone(), m).map_err(|e| e.to_string())?;
                            // Keep Parser::vars synced with the winding-corrected mesh stored in Scene.
                            Val::Mesh((**self.scene.get_part(&name).map_err(|e| e.to_string())?).clone())
                        } else {
                            Val::Mesh(m)
                        }
                    }
                    Val::Num(n) => {
                        if !name.starts_with('_') && n.is_finite() {
                            self.scene.set_scalar(name.clone(), n);
                        }
                        Val::Num(n)
                    }
                    other => other,
                };
                self.vars.insert(name, stored_val);
                return Ok(());
            }
        }
        let val = self.parse_pipe()?;
        // If a standalone expression evaluates to a mesh and scene has no parts yet, keep it as "result"
        if let Val::Mesh(m) = val {
            if self.scene.part_names().is_empty() {
                self.scene.set_part("result", m).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    fn parse_def_stmt(&mut self) -> Result<(), String> {
        let def_line = self.line();
        self.bump(); // 'def'
        let macro_name = match self.bump() {
            Tok::Ident(s) => s,
            other => {
                return Err(format!(
                    "line {def_line}: expected macro name after 'def', got {}",
                    other.describe()
                ))
            }
        };
        if is_builtin_name(&macro_name) {
            return Err(format!("line {def_line}: cannot redefine built-in '{macro_name}'"));
        }
        self.expect(&Tok::LParen)?;
        let mut params: Vec<MacroParam> = Vec::new();
        let mut seen_default = false;
        while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
            let p_line = self.line();
            let pname = match self.bump() {
                Tok::Ident(s) => s,
                other => {
                    return Err(format!(
                        "line {p_line}: expected parameter name in macro '{macro_name}', got {}",
                        other.describe()
                    ))
                }
            };
            if params.iter().any(|p| p.name == pname) {
                return Err(format!(
                    "line {p_line}: duplicate parameter '{pname}' in macro '{macro_name}'"
                ));
            }
            let default_range = if matches!(self.peek(), Tok::Eq) {
                self.bump(); // '='
                let d_start = self.pos;
                let mut p_depth = 0usize;
                let mut b_depth = 0usize;
                while !matches!(self.peek(), Tok::Eof) {
                    if p_depth == 0 && b_depth == 0 && matches!(self.peek(), Tok::Comma | Tok::RParen) {
                        break;
                    }
                    match self.peek() {
                        Tok::LParen => p_depth += 1,
                        Tok::RParen => p_depth = p_depth.saturating_sub(1),
                        Tok::LBracket => b_depth += 1,
                        Tok::RBracket => b_depth = b_depth.saturating_sub(1),
                        _ => {}
                    }
                    self.bump();
                }
                let d_end = self.pos;
                if d_start == d_end {
                    return Err(format!(
                        "line {p_line}: missing default expression for parameter '{pname}' in macro '{macro_name}'"
                    ));
                }
                seen_default = true;
                Some((d_start, d_end))
            } else {
                if seen_default {
                    return Err(format!(
                        "line {p_line}: non-default parameter '{pname}' follows default parameter in macro '{macro_name}'"
                    ));
                }
                None
            };
            params.push(MacroParam {
                name: pname,
                default_range,
            });
            if matches!(self.peek(), Tok::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&Tok::RParen)?;
        self.expect(&Tok::Eq)?;
        let body_start = self.pos;
        let mut p_depth = 0usize;
        let mut b_depth = 0usize;
        while !matches!(self.peek(), Tok::Newline | Tok::Eof) {
            match self.peek() {
                Tok::LParen => p_depth += 1,
                Tok::RParen => {
                    if p_depth == 0 {
                        return Err(format!("line {}: unmatched ')' in macro '{macro_name}'", self.line()));
                    }
                    p_depth -= 1;
                }
                Tok::LBracket => b_depth += 1,
                Tok::RBracket => {
                    if b_depth == 0 {
                        return Err(format!("line {}: unmatched ']' in macro '{macro_name}'", self.line()));
                    }
                    b_depth -= 1;
                }
                _ => {}
            }
            self.bump();
        }
        if p_depth != 0 || b_depth != 0 {
            return Err(format!("line {def_line}: unclosed delimiter in macro '{macro_name}'"));
        }
        let body_end = self.pos;
        if body_start == body_end {
            return Err(format!("line {def_line}: macro '{macro_name}' requires a body expression after '='"));
        }
        self.macros.insert(
            macro_name,
            MacroDef {
                params,
                body_start,
                body_end,
            },
        );
        Ok(())
    }

    fn parse_pipe(&mut self) -> Result<Val, String> {
        self.enter()?;
        let res = (|| {
            let mut cur = self.parse_add()?;
            while matches!(self.peek(), Tok::Pipe) {
                self.bump();
                let line = self.line();
                let op_name = match self.bump() {
                    Tok::Ident(s) => s,
                    other => return Err(format!("line {line}: expected op name after '|', got {other:?}")),
                };
                let (pos_args, kw_args) = self.parse_call_args()?;
                let base = cur.as_mesh(&format!("line {line}: pipe into '{op_name}'"))?;
                let next_mesh = self.apply_pipe_op(base, &op_name, pos_args, kw_args, line)?;
                cur = Val::Mesh(next_mesh);
            }
            Ok(cur)
        })();
        self.leave();
        res
    }

    fn parse_add(&mut self) -> Result<Val, String> {
        let mut lhs = self.parse_mul()?;
        while matches!(self.peek(), Tok::Plus | Tok::Minus) {
            let op = self.bump();
            let rhs = self.parse_mul()?;
            let a = lhs.as_num("arithmetic")?;
            let b = rhs.as_num("arithmetic")?;
            let r = if op == Tok::Plus { a + b } else { a - b };
            lhs = Val::Num(check_finite(r, "arithmetic")?);
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Val, String> {
        let mut lhs = self.parse_unary()?;
        while matches!(self.peek(), Tok::Star | Tok::Slash) {
            let op = self.bump();
            let rhs = self.parse_unary()?;
            let a = lhs.as_num("arithmetic")?;
            let b = rhs.as_num("arithmetic")?;
            let r = if op == Tok::Star { a * b } else { a / b };
            lhs = Val::Num(check_finite(r, "arithmetic")?);
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Val, String> {
        self.enter()?;
        let res = if matches!(self.peek(), Tok::Minus) {
            self.bump();
            let v = self.parse_unary()?;
            Ok(Val::Num(-v.as_num("unary '-'")?))
        } else if matches!(self.peek(), Tok::Plus) {
            self.bump();
            self.parse_unary()
        } else {
            self.parse_atom()
        };
        self.leave();
        res
    }

    fn parse_atom(&mut self) -> Result<Val, String> {
        let line = self.line();
        match self.bump() {
            Tok::Num(n) => Ok(Val::Num(n)),
            Tok::Str(s) => Ok(Val::Str(s)),
            Tok::LParen => {
                if matches!(self.peek(), Tok::RParen) {
                    self.bump();
                    return Ok(Val::List(Vec::new()));
                }
                let first = self.parse_pipe()?;
                if matches!(self.peek(), Tok::Comma) {
                    let mut items = vec![first];
                    while matches!(self.peek(), Tok::Comma) {
                        self.bump();
                        if matches!(self.peek(), Tok::RParen) {
                            break;
                        }
                        items.push(self.parse_pipe()?);
                    }
                    self.expect(&Tok::RParen)?;
                    Ok(Val::List(items))
                } else {
                    self.expect(&Tok::RParen)?;
                    Ok(first)
                }
            }
            Tok::LBracket => {
                if let Some(for_pos) = self.find_list_comp_for() {
                    return self.parse_list_comp(self.pos, for_pos, line);
                }
                let mut items = Vec::new();
                while !matches!(self.peek(), Tok::RBracket | Tok::Eof) {
                    items.push(self.parse_pipe()?);
                    if matches!(self.peek(), Tok::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(&Tok::RBracket)?;
                Ok(Val::List(items))
            }
            Tok::Ident(id) => {
                if matches!(self.peek(), Tok::LParen) {
                    let (pos_args, kw_args) = self.parse_call_args()?;
                    return self.eval_call(&id, pos_args, kw_args, line);
                }
                match id.as_str() {
                    "true" | "True" => Ok(Val::Bool(true)),
                    "false" | "False" => Ok(Val::Bool(false)),
                    "pi" | "PI" => Ok(Val::Num(PI)),
                    _ => {
                        if let Some(v) = self.vars.get(&id) {
                            Ok(v.clone())
                        } else if let Ok(m) = self.scene.get_part(&id) {
                            Ok(Val::Mesh((**m).clone()))
                        } else if matches!(
                            id.as_str(),
                            "vertical"
                                | "horizontal"
                                | "top_rim"
                                | "bottom_rim"
                                | "outer_rim"
                                | "rim"
                                | "sharp"
                                | "boundary"
                                | "all"
                                | "top"
                                | "bottom"
                                | "front"
                                | "back"
                                | "left"
                                | "right"
                                | "sides"
                                | "side"
                                | "x"
                                | "y"
                                | "z"
                                | "min"
                                | "center"
                                | "mid"
                                | "max"
                        ) {
                            Ok(Val::Str(id))
                        } else {
                            Err(format!("line {line}: unknown identifier '{id}'"))
                        }
                    }
                }
            }
            other => Err(format!("line {line}: unexpected token {other:?}")),
        }
    }

    /// Look ahead from just after `[` for a top-level `for` keyword before any depth-0 `,` or `]`.
    fn find_list_comp_for(&self) -> Option<usize> {
        let mut k = self.pos;
        let mut p_depth = 0usize;
        let mut b_depth = 0usize;
        while k < self.toks.len() {
            match &self.toks[k].0 {
                Tok::Eof => return None,
                Tok::LParen => p_depth += 1,
                Tok::RParen => p_depth = p_depth.saturating_sub(1),
                Tok::LBracket => b_depth += 1,
                Tok::RBracket => {
                    if b_depth == 0 && p_depth == 0 {
                        return None;
                    }
                    b_depth = b_depth.saturating_sub(1);
                }
                Tok::Comma if p_depth == 0 && b_depth == 0 => return None,
                Tok::Ident(s) if p_depth == 0 && b_depth == 0 && s == "for" => return Some(k),
                _ => {}
            }
            k += 1;
        }
        None
    }

    fn parse_list_comp(&mut self, body_start: usize, for_pos: usize, line: usize) -> Result<Val, String> {
        let ctx = format!("line {line}: list comprehension");
        if body_start == for_pos {
            return Err(format!("{ctx}: missing expression before 'for'"));
        }
        self.pos = for_pos + 1; // past 'for'
        let var_name = match self.bump() {
            Tok::Ident(s) if !matches!(s.as_str(), "for" | "in" | "def") => s,
            other => {
                return Err(format!(
                    "{ctx}: expected loop variable name after 'for', got {}",
                    other.describe()
                ))
            }
        };
        match self.bump() {
            Tok::Ident(ref s) if s == "in" => {}
            other => return Err(format!("{ctx}: expected 'in' after '{var_name}', got {}", other.describe())),
        }
        match self.bump() {
            Tok::Ident(ref s) if s == "range" => {}
            other => return Err(format!("{ctx}: expected 'range(...)' after 'in', got {}", other.describe())),
        }
        let (r_pos, r_kw) = self.parse_call_args()?;
        if !r_kw.is_empty() {
            return Err(format!("{ctx}: range() accepts positional arguments only"));
        }
        let (start, stop, step) = match r_pos.len() {
            1 => (0i64, whole_int(r_pos[0].as_num(&ctx)?, &ctx)?, 1i64),
            2 => (
                whole_int(r_pos[0].as_num(&ctx)?, &ctx)?,
                whole_int(r_pos[1].as_num(&ctx)?, &ctx)?,
                1i64,
            ),
            3 => (
                whole_int(r_pos[0].as_num(&ctx)?, &ctx)?,
                whole_int(r_pos[1].as_num(&ctx)?, &ctx)?,
                whole_int(r_pos[2].as_num(&ctx)?, &ctx)?,
            ),
            n => return Err(format!("{ctx}: range() takes 1 to 3 arguments, got {n}")),
        };
        if step == 0 {
            return Err(format!("{ctx}: range() step must not be 0"));
        }
        self.expect(&Tok::RBracket)?;
        let after_bracket = self.pos;

        let count_i64: i64 = if step > 0 {
            if stop <= start {
                0
            } else {
                (stop - start + step - 1) / step
            }
        } else if stop >= start {
            0
        } else {
            (start - stop + (-step) - 1) / (-step)
        };
        if count_i64 as usize > MAX_COMP_ITERS {
            return Err(format!(
                "{ctx}: range count ({count_i64}) exceeds limit ({MAX_COMP_ITERS})"
            ));
        }
        let count = count_i64 as usize;

        let prev_var = self.vars.get(&var_name).cloned();
        let eval_res: Result<Vec<Val>, String> = (|| {
            let mut out = Vec::with_capacity(count);
            for idx in 0..count {
                self.comp_steps += 1;
                if self.comp_steps > MAX_TOTAL_COMP_STEPS {
                    return Err(format!(
                        "{ctx}: total list comprehension iterations exceed limit ({MAX_TOTAL_COMP_STEPS})"
                    ));
                }
                let cur_val = start + (idx as i64) * step;
                self.vars.insert(var_name.clone(), Val::Num(cur_val as f64));
                self.pos = body_start;
                let item = self.parse_pipe()?;
                if self.pos != for_pos {
                    return Err(format!(
                        "line {}: unexpected {} before 'for' in list comprehension",
                        self.line(),
                        self.peek().describe()
                    ));
                }
                out.push(item);
            }
            Ok(out)
        })();

        match prev_var {
            Some(v) => {
                self.vars.insert(var_name, v);
            }
            None => {
                self.vars.remove(&var_name);
            }
        }
        self.pos = after_bracket;
        Ok(Val::List(eval_res?))
    }

    fn eval_macro_call(
        &mut self,
        name: &str,
        mdef: MacroDef,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        line: usize,
    ) -> Result<Val, String> {
        let ctx = format!("line {line}: {name}()");
        if self.macro_depth >= MAX_MACRO_DEPTH {
            return Err(format!("{ctx}: macro call depth exceeds limit ({MAX_MACRO_DEPTH})"));
        }
        self.macro_calls += 1;
        if self.macro_calls > MAX_MACRO_CALLS {
            return Err(format!("{ctx}: total macro calls exceed limit ({MAX_MACRO_CALLS})"));
        }
        if pos.len() > mdef.params.len() {
            return Err(format!(
                "{ctx}: takes at most {} positional argument(s), got {}",
                mdef.params.len(),
                pos.len()
            ));
        }
        let param_names: Vec<&str> = mdef.params.iter().map(|p| p.name.as_str()).collect();
        check_allowed_kwargs(&kw, &param_names, &ctx)?;
        for (i, p) in mdef.params.iter().enumerate() {
            if i < pos.len() && kw.contains_key(&p.name) {
                return Err(format!(
                    "{ctx}: parameter '{}' passed both positionally and by keyword",
                    p.name
                ));
            }
        }

        let saved_pos = self.pos;
        self.macro_depth += 1;
        let mut shadowed: Vec<(String, Option<Val>)> = Vec::with_capacity(mdef.params.len());

        let result: Result<Val, String> = (|| {
            for (i, param) in mdef.params.iter().enumerate() {
                let val = if i < pos.len() {
                    pos[i].clone()
                } else if let Some(v) = kw.get(&param.name) {
                    v.clone()
                } else if let Some((d_start, d_end)) = param.default_range {
                    self.pos = d_start;
                    let v = self.parse_pipe()?;
                    if self.pos != d_end {
                        return Err(format!(
                            "line {}: unexpected {} in default value for parameter '{}'",
                            self.line(),
                            self.peek().describe(),
                            param.name
                        ));
                    }
                    v
                } else {
                    return Err(format!("{ctx}: missing required argument '{}'", param.name));
                };
                let old = self.vars.insert(param.name.clone(), val);
                shadowed.push((param.name.clone(), old));
            }
            self.pos = mdef.body_start;
            let val = self.parse_pipe()?;
            if self.pos != mdef.body_end {
                return Err(format!(
                    "line {}: unexpected {} in body of macro '{name}'",
                    self.line(),
                    self.peek().describe()
                ));
            }
            Ok(val)
        })();

        for (pname, old) in shadowed.into_iter().rev() {
            match old {
                Some(v) => {
                    self.vars.insert(pname, v);
                }
                None => {
                    self.vars.remove(&pname);
                }
            }
        }
        self.pos = saved_pos;
        self.macro_depth = self.macro_depth.saturating_sub(1);
        result
    }

    fn parse_call_args(&mut self) -> Result<(Vec<Val>, HashMap<String, Val>), String> {
        self.expect(&Tok::LParen)?;
        let mut pos_args = Vec::new();
        let mut kw_args = HashMap::new();
        while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
            if let Tok::Ident(k) = self.peek().clone() {
                if self.pos + 1 < self.toks.len() && matches!(self.toks[self.pos + 1].0, Tok::Eq) {
                    self.bump();
                    self.bump();
                    let v = self.parse_pipe()?;
                    kw_args.insert(k, v);
                } else {
                    pos_args.push(self.parse_pipe()?);
                }
            } else {
                pos_args.push(self.parse_pipe()?);
            }
            if matches!(self.peek(), Tok::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&Tok::RParen)?;
        Ok((pos_args, kw_args))
    }

    fn eval_call(
        &mut self,
        name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        line: usize,
    ) -> Result<Val, String> {
        if let Some(mdef) = self.macros.get(name).cloned() {
            return self.eval_macro_call(name, mdef, pos, kw, line);
        }
        let ctx = format!("line {line}: {name}()");
        if let Some(allowed) = allowed_call_kwargs(name) {
            check_allowed_kwargs(&kw, allowed, &ctx)?;
        }
        check_positional_count(pos.len(), max_call_positional(name), allowed_call_kwargs(name), &ctx)?;
        let get_num_any = |idx: usize, keys: &[&str], def: Option<f64>| -> Result<f64, String> {
            for &k in keys {
                if let Some(v) = kw.get(k) {
                    return v.as_num(&ctx);
                }
            }
            if idx < pos.len() {
                pos[idx].as_num(&ctx)
            } else if let Some(d) = def {
                Ok(d)
            } else {
                Err(format!("{ctx}: missing argument '{}' (pos {idx})", keys[0]))
            }
        };
        let get_num = |idx: usize, key: &str, def: Option<f64>| -> Result<f64, String> {
            get_num_any(idx, &[key], def)
        };

        // Math helpers & spatial inspection queries
        match name {
            "sqrt" => return Ok(Val::Num(check_finite(get_num(0, "x", None)?.sqrt(), "sqrt")?)),
            "sin" => return Ok(Val::Num(check_finite(get_num(0, "x", None)?.sin(), "sin")?)),
            "cos" => return Ok(Val::Num(check_finite(get_num(0, "x", None)?.cos(), "cos")?)),
            "tan" => return Ok(Val::Num(check_finite(get_num(0, "x", None)?.tan(), "tan")?)),
            "asin" => return Ok(Val::Num(check_finite(get_num(0, "x", None)?.asin(), "asin")?)),
            "acos" => return Ok(Val::Num(check_finite(get_num(0, "x", None)?.acos(), "acos")?)),
            "atan" => return Ok(Val::Num(check_finite(get_num(0, "x", None)?.atan(), "atan")?)),
            "atan2" => {
                let y = get_num(0, "y", None)?;
                let x = get_num(1, "x", None)?;
                return Ok(Val::Num(check_finite(y.atan2(x), "atan2")?));
            }
            "abs" => return Ok(Val::Num(get_num(0, "x", None)?.abs())),
            "deg" => return Ok(Val::Num(get_num(0, "x", None)?.to_degrees())),
            "rad" => return Ok(Val::Num(get_num(0, "x", None)?.to_radians())),
            "min" => return Ok(Val::Num(get_num(0, "a", None)?.min(get_num(1, "b", None)?))),
            "max" => return Ok(Val::Num(get_num(0, "a", None)?.max(get_num(1, "b", None)?))),
            "pow" => return Ok(Val::Num(check_finite(get_num(0, "a", None)?.powf(get_num(1, "b", None)?), "pow")?)),
            "step" => {
                let edge = get_num(0, "edge", None)?;
                let x = get_num(1, "x", None)?;
                return Ok(Val::Num(if x >= edge { 1.0 } else { 0.0 }));
            }
            "clamp" => {
                let x = get_num(0, "x", None)?;
                let lo = get_num(1, "lo", Some(0.0))?;
                let hi = get_num(2, "hi", Some(1.0))?;
                return Ok(Val::Num(x.clamp(lo.min(hi), lo.max(hi))));
            }
            "lerp" | "mix" => {
                let a = get_num(0, "a", None)?;
                let b = get_num(1, "b", None)?;
                let t = get_num(2, "t", None)?;
                return Ok(Val::Num(a + (b - a) * t));
            }
            "smoothstep" => {
                let e0 = get_num(0, "e0", None)?;
                let e1 = get_num(1, "e1", None)?;
                let x = get_num(2, "x", None)?;
                let span = e1 - e0;
                let t = if span.abs() < 1e-12 {
                    if x >= e1 { 1.0 } else { 0.0 }
                } else {
                    ((x - e0) / span).clamp(0.0, 1.0)
                };
                return Ok(Val::Num(t * t * (3.0 - 2.0 * t)));
            }
            "select" => {
                let cond = get_num(0, "cond", None)?;
                let a = get_num(1, "a", None)?;
                let b = get_num(2, "b", None)?;
                return Ok(Val::Num(if cond > 0.0 { a } else { b }));
            }
            "camera" => {
                let pos_v = kw.get("pos").or_else(|| kw.get("at")).or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing pos=(x,y,z)"))?.as_vec3(&ctx)?;
                let tgt_v = kw.get("target").or_else(|| kw.get("look")).or_else(|| pos.get(1))
                    .map(|v| v.as_vec3(&ctx)).transpose()?.unwrap_or(Vec3::ZERO);
                let up_v = kw.get("up").map(|v| v.as_vec3(&ctx)).transpose()?.unwrap_or(Vec3::Z);
                let lens = kw.get("lens").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(65.0);
                let fstop = kw.get("fstop").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(5.6);
                let focus_dist = kw.get("focus_dist").map(|v| v.as_num(&ctx)).transpose()?;
                let blades = kw.get("blades").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(9.0).clamp(0.0, 16.0) as u32;
                self.scene.studio.camera = Some(forma_core::StudioCamera {
                    pos: pos_v,
                    target: tgt_v,
                    up: up_v,
                    lens_mm: lens,
                    fstop,
                    focus_dist,
                    blades,
                });
                return Ok(Val::Bool(true));
            }
            "world" => {
                let col_v = kw.get("color").or_else(|| pos.first())
                    .map(|v| v.as_vec3(&ctx)).transpose()?.unwrap_or(Vec3::new(0.002, 0.0025, 0.0038));
                let str_v = kw.get("strength").or_else(|| pos.get(1))
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0) as f32;
                self.scene.studio.world_color = [col_v.x as f32, col_v.y as f32, col_v.z as f32];
                self.scene.studio.world_strength = str_v.max(0.0);
                return Ok(Val::Bool(true));
            }
            "instances" => {
                let path = kw.get("path").or_else(|| kw.get("file")).or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing mesh path"))?.as_str(&ctx)?.to_string();
                let transforms_path = kw.get("transforms").or_else(|| kw.get("data")).or_else(|| pos.get(1))
                    .ok_or(format!("{ctx}: missing transforms .bin path"))?.as_str(&ctx)?.to_string();
                let wind_strength = kw.get("wind_strength").or_else(|| kw.get("wind"))
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0) as f32;
                let wind_speed = kw.get("wind_speed").or_else(|| kw.get("speed"))
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.8) as f32;
                let wind_scale = kw.get("wind_scale").or_else(|| kw.get("scale"))
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.04) as f32;
                let wind_dir = if let Some(dv) = kw.get("dir") {
                    match dv {
                        Val::List(v) if v.len() >= 2 => [v[0].as_num(&ctx)? as f32, v[1].as_num(&ctx)? as f32],
                        _ => [0.88, 0.48],
                    }
                } else {
                    [0.88, 0.48]
                };
                let time_sec = kw.get("time").map(|v| v.as_num(&ctx)).transpose()?
                    .unwrap_or_else(|| self.scene.get_scalar("time").unwrap_or(0.0)) as f32;
                self.scene.studio.instances.push(forma_core::studio::InstanceGroup {
                    path,
                    transforms_path,
                    wind_strength,
                    wind_speed,
                    wind_scale,
                    wind_dir,
                    time_sec,
                });
                return Ok(Val::Bool(true));
            }
            "sky" => {
                let s = &mut self.scene.studio.sky;
                s.enabled = kw.get("enabled").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                if let Some(v) = kw.get("sun_dir") {
                    let d = v.as_vec3(&ctx)?;
                    if d.len_sq() > 1e-12 {
                        s.sun_dir = d.normalized();
                    }
                }
                if let Some(v) = kw.get("sun_color") {
                    let c = v.as_vec3(&ctx)?;
                    s.sun_color = [c.x as f32, c.y as f32, c.z as f32];
                }
                if let Some(v) = kw.get("sun_energy") { s.sun_energy = v.as_num(&ctx)?.max(0.0) as f32; }
                if let Some(v) = kw.get("sun_radius") { s.sun_radius_deg = v.as_num(&ctx)?.clamp(0.1, 15.0) as f32; }
                if let Some(v) = kw.get("zenith") {
                    let c = v.as_vec3(&ctx)?;
                    s.zenith = [c.x as f32, c.y as f32, c.z as f32];
                }
                if let Some(v) = kw.get("horizon") {
                    let c = v.as_vec3(&ctx)?;
                    s.horizon = [c.x as f32, c.y as f32, c.z as f32];
                }
                if let Some(v) = kw.get("haze") {
                    let c = v.as_vec3(&ctx)?;
                    s.haze = [c.x as f32, c.y as f32, c.z as f32];
                }
                if let Some(v) = kw.get("clouds") { s.clouds = v.as_num(&ctx)?.clamp(0.0, 1.0) as f32; }
                if let Some(v) = kw.get("fog_density") { s.fog_density = v.as_num(&ctx)?.max(0.0) as f32; }
                if let Some(v) = kw.get("fog_height") { s.fog_height = v.as_num(&ctx)?.max(0.5) as f32; }
                if let Some(v) = kw.get("fog_base_z") { s.fog_base_z = v.as_num(&ctx)? as f32; }
                if let Some(v) = kw.get("fog_color") {
                    let c = v.as_vec3(&ctx)?;
                    s.fog_color = [c.x as f32, c.y as f32, c.z as f32];
                }
                if let Some(v) = kw.get("godrays") { s.godrays = v.as_num(&ctx)?.max(0.0) as f32; }
                if let Some(v) = kw.get("godray_g") { s.godray_g = v.as_num(&ctx)?.clamp(-0.92, 0.92) as f32; }
                if let Some(v) = kw.get("hdri") {
                    let hp = v.as_str(&ctx)?.trim();
                    s.hdri_path = if hp.is_empty() { None } else { Some(hp.to_string()) };
                }
                if let Some(v) = kw.get("hdri_rot") { s.hdri_rot_deg = v.as_num(&ctx)? as f32; }
                if let Some(v) = kw.get("hdri_strength") { s.hdri_strength = v.as_num(&ctx)?.max(0.0) as f32; }
                if let Some(v) = kw.get("time") { self.scene.studio.time_sec = v.as_num(&ctx)? as f32; }
                return Ok(Val::Bool(true));
            }
            "light_area" => {
                let pos_v = kw.get("pos").or_else(|| kw.get("at")).or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing pos=(x,y,z)"))?.as_vec3(&ctx)?;
                let tgt_v = kw.get("target").or_else(|| pos.get(1))
                    .map(|v| v.as_vec3(&ctx)).transpose()?.unwrap_or(Vec3::ZERO);
                let size_def = kw.get("size").map(|v| v.as_num(&ctx)).transpose()?;
                let width = kw.get("width").or_else(|| kw.get("w")).or_else(|| pos.get(2))
                    .map(|v| v.as_num(&ctx)).transpose()?.or(size_def).unwrap_or(1.2);
                let height = kw.get("height").or_else(|| kw.get("h")).or_else(|| pos.get(3))
                    .map(|v| v.as_num(&ctx)).transpose()?.or(size_def).unwrap_or(0.4);
                let col_v = kw.get("color").map(|v| v.as_vec3(&ctx)).transpose()?.unwrap_or(Vec3::new(0.95, 0.98, 1.0));
                let strength = kw.get("strength").or_else(|| kw.get("energy"))
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(12.0) as f32;
                let gradient = kw.get("gradient").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                let visible = kw.get("visible").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                self.scene.studio.lights.push(forma_core::StudioLight::Area {
                    pos: pos_v,
                    target: tgt_v,
                    width,
                    height,
                    color: [col_v.x as f32, col_v.y as f32, col_v.z as f32],
                    strength: strength.max(0.0),
                    gradient,
                    camera_visible: visible,
                });
                return Ok(Val::Bool(true));
            }
            "light_spot" => {
                let pos_v = kw.get("pos").or_else(|| kw.get("at")).or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing pos=(x,y,z)"))?.as_vec3(&ctx)?;
                let tgt_v = kw.get("target").or_else(|| pos.get(1))
                    .map(|v| v.as_vec3(&ctx)).transpose()?.unwrap_or(Vec3::ZERO);
                let energy = kw.get("energy").or_else(|| kw.get("strength")).or_else(|| pos.get(2))
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(20.0) as f32;
                let col_v = kw.get("color").map(|v| v.as_vec3(&ctx)).transpose()?.unwrap_or(Vec3::new(0.95, 0.98, 1.0));
                let angle = kw.get("angle").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(36.0);
                let blend = kw.get("blend").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.85);
                let radius = kw.get("radius").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.08);
                self.scene.studio.lights.push(forma_core::StudioLight::Spot {
                    pos: pos_v,
                    target: tgt_v,
                    color: [col_v.x as f32, col_v.y as f32, col_v.z as f32],
                    energy: energy.max(0.0),
                    angle_deg: angle,
                    blend,
                    radius,
                });
                return Ok(Val::Bool(true));
            }
            "light_point" => {
                let pos_v = kw.get("pos").or_else(|| kw.get("at")).or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing pos=(x,y,z)"))?.as_vec3(&ctx)?;
                let energy = kw.get("energy").or_else(|| kw.get("strength")).or_else(|| pos.get(1))
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(10.0) as f32;
                let col_v = kw.get("color").map(|v| v.as_vec3(&ctx)).transpose()?.unwrap_or(Vec3::new(1.0, 1.0, 1.0));
                let radius = kw.get("radius").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.05);
                self.scene.studio.lights.push(forma_core::StudioLight::Point {
                    pos: pos_v,
                    color: [col_v.x as f32, col_v.y as f32, col_v.z as f32],
                    energy: energy.max(0.0),
                    radius,
                });
                return Ok(Val::Bool(true));
            }
            "post" => {
                let p = &mut self.scene.studio.post;
                if let Some(v) = kw.get("exposure") { p.exposure = v.as_num(&ctx)? as f32; }
                if let Some(v) = kw.get("contrast") { p.contrast = v.as_num(&ctx)? as f32; }
                if let Some(v) = kw.get("streaks") { p.streaks_strength = v.as_num(&ctx)? as f32; }
                if let Some(v) = kw.get("streaks_threshold") { p.streaks_threshold = v.as_num(&ctx)? as f32; }
                if let Some(v) = kw.get("streaks_count") { p.streaks_count = v.as_num(&ctx)?.clamp(0.0, 8.0) as u32; }
                if let Some(v) = kw.get("streaks_angle") { p.streaks_angle_deg = v.as_num(&ctx)? as f32; }
                if let Some(v) = kw.get("bloom") { p.bloom_strength = v.as_num(&ctx)? as f32; }
                if let Some(v) = kw.get("bloom_threshold") { p.bloom_threshold = v.as_num(&ctx)? as f32; }
                if let Some(v) = kw.get("bloom_radius") { p.bloom_radius = v.as_num(&ctx)? as f32; }
                if let Some(v) = kw.get("denoise") { p.denoise = v.as_bool(&ctx)?; }
                if let Some(v) = kw.get("vignette") { p.vignette = v.as_num(&ctx)? as f32; }
                if let Some(v) = kw.get("fade") { self.scene.studio.fade = v.as_num(&ctx)?.clamp(0.0, 1.0) as f32; }
                return Ok(Val::Bool(true));
            }
            "title" => {
                let title_s = kw.get("text").or_else(|| kw.get("title")).or_else(|| pos.first())
                    .map(|v| v.as_str(&ctx)).transpose()?.unwrap_or("").to_string();
                let sub_s = kw.get("subtitle").or_else(|| kw.get("sub")).or_else(|| pos.get(1))
                    .map(|v| v.as_str(&ctx)).transpose()?.unwrap_or("").to_string();
                let eyebrow = kw.get("eyebrow").map(|v| v.as_str(&ctx)).transpose()?.unwrap_or("").to_string();
                let caption = kw.get("caption").map(|v| v.as_str(&ctx)).transpose()?.unwrap_or("").to_string();
                let footer = kw.get("footer").map(|v| v.as_str(&ctx)).transpose()?.unwrap_or("").to_string();
                let x = kw.get("x").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.68) as f32;
                let y = kw.get("y").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.50) as f32;
                let alpha = kw.get("alpha").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0) as f32;
                let col_v = kw.get("color").map(|v| v.as_vec3(&ctx)).transpose()?.unwrap_or(Vec3::new(0.94, 0.96, 0.99));
                let divider = kw.get("divider").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                self.scene.studio.overlays.push(forma_core::TitleOverlay {
                    eyebrow,
                    title: title_s,
                    subtitle: sub_s,
                    caption,
                    footer,
                    x,
                    y,
                    alpha: alpha.clamp(0.0, 1.0),
                    color: [col_v.x as f32, col_v.y as f32, col_v.z as f32],
                    divider,
                });
                return Ok(Val::Bool(true));
            }
            "audio_pad" => {
                let root = kw.get("root").or_else(|| kw.get("freq")).or_else(|| pos.first())
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(73.42);
                let gain = kw.get("gain").or_else(|| pos.get(1))
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0) as f32;
                self.scene.studio.audio_cues.push(forma_core::AudioCue::Pad { root_hz: root, gain });
                return Ok(Val::Bool(true));
            }
            "audio_impact" => {
                let at = kw.get("at").or_else(|| kw.get("time")).or_else(|| pos.first())
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let gain = kw.get("gain").or_else(|| pos.get(1))
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.34) as f32;
                let f_start = kw.get("f_start").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(92.0);
                let f_end = kw.get("f_end").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(36.7);
                let dur = kw.get("dur").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(2.2);
                self.scene.studio.audio_cues.push(forma_core::AudioCue::Impact {
                    time_s: at, f_start, f_end, dur_s: dur, gain,
                });
                return Ok(Val::Bool(true));
            }
            "audio_chime" => {
                let at = kw.get("at").or_else(|| kw.get("time")).or_else(|| pos.first())
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let freq = kw.get("freq").or_else(|| pos.get(1))
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1174.66);
                let dur = kw.get("dur").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(3.0);
                let gain = kw.get("gain").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.11) as f32;
                let pan = kw.get("pan").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0) as f32;
                self.scene.studio.audio_cues.push(forma_core::AudioCue::Chime {
                    time_s: at, freq_hz: freq, dur_s: dur, gain, pan,
                });
                return Ok(Val::Bool(true));
            }
            "audio_riser" => {
                let hit = kw.get("at").or_else(|| kw.get("hit")).or_else(|| kw.get("time")).or_else(|| pos.first())
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.5);
                let dur = kw.get("dur").or_else(|| pos.get(1))
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.1);
                let gain = kw.get("gain").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.13) as f32;
                self.scene.studio.audio_cues.push(forma_core::AudioCue::Riser { hit_s: hit, dur_s: dur, gain });
                return Ok(Val::Bool(true));
            }
            "audio_click" => {
                let at = kw.get("at").or_else(|| kw.get("time")).or_else(|| pos.first())
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let gain = kw.get("gain").or_else(|| pos.get(1))
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.24) as f32;
                self.scene.studio.audio_cues.push(forma_core::AudioCue::Click { time_s: at, gain });
                return Ok(Val::Bool(true));
            }
            "audio_pluck" => {
                let at = kw.get("at").or_else(|| kw.get("time")).or_else(|| pos.first())
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let freq = kw.get("freq").or_else(|| pos.get(1))
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(293.66);
                let dur = kw.get("dur").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(3.2);
                let gain = kw.get("gain").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.22) as f32;
                let pan = kw.get("pan").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0) as f32;
                let bright = kw.get("bright").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.48) as f32;
                self.scene.studio.audio_cues.push(forma_core::AudioCue::Pluck {
                    time_s: at, freq_hz: freq, dur_s: dur, gain, pan, bright,
                });
                return Ok(Val::Bool(true));
            }
            "audio_flute" => {
                let at = kw.get("at").or_else(|| kw.get("time")).or_else(|| pos.first())
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let freq = kw.get("freq").or_else(|| pos.get(1))
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(587.33);
                let dur = kw.get("dur").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(3.6);
                let gain = kw.get("gain").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.16) as f32;
                let pan = kw.get("pan").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0) as f32;
                let vibrato = kw.get("vibrato").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0) as f32;
                self.scene.studio.audio_cues.push(forma_core::AudioCue::Flute {
                    time_s: at, freq_hz: freq, dur_s: dur, gain, pan, vibrato,
                });
                return Ok(Val::Bool(true));
            }
            "audio_ambient" => {
                let gain = kw.get("gain").or_else(|| pos.first())
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.10) as f32;
                let wind = kw.get("wind").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0) as f32;
                let water = kw.get("water").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.65) as f32;
                self.scene.studio.audio_cues.push(forma_core::AudioCue::Ambient { gain, wind, water });
                return Ok(Val::Bool(true));
            }
            "bezier" => {
                let ctrl = kw.get("points").or_else(|| kw.get("pts")).or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing control points"))?.as_vec3_list(&ctx)?;
                let segs = whole_count(get_num_any(1, &["segs", "segments"], Some(24.0))?, &ctx)?;
                warn_if_clamped(self.scene, "bezier", "segs", segs, 4, 128);
                let pts = forma_core::curves::eval_bezier_3d(&ctrl, segs).map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::List(pts.into_iter().map(|p| Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)])).collect()));
            }
            "nurbs" | "bspline" => {
                let ctrl = kw.get("points").or_else(|| kw.get("pts")).or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing control points"))?.as_vec3_list(&ctx)?;
                let degree = whole_count(get_num_any(1, &["degree", "deg"], Some(3.0))?, &ctx)?;
                let segs = whole_count(get_num_any(2, &["segs", "segments"], Some(32.0))?, &ctx)?;
                warn_if_clamped(self.scene, "nurbs", "segs", segs, 4, 128);
                let weights: Option<Vec<f64>> = kw.get("weights").map(|v| match v {
                    Val::List(items) => items.iter().map(|it| it.as_num(&ctx)).collect::<Result<Vec<_>, _>>(),
                    _ => Err(format!("{ctx}: weights must be list of numbers")),
                }).transpose()?;
                let pts = forma_core::curves::eval_nurbs_3d(&ctrl, weights.as_deref(), degree, segs)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::List(pts.into_iter().map(|p| Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)])).collect()));
            }
            "clearance" => {
                let ma = pos.first().or_else(|| kw.get("a")).ok_or(format!("{ctx}: missing part a"))?.as_mesh(&ctx)?;
                let mb = pos.get(1).or_else(|| kw.get("b")).ok_or(format!("{ctx}: missing part b"))?.as_mesh(&ctx)?;
                let rep = forma_core::spatial::clearance(&ma, &mb);
                self.scene.push_note(rep.summary("a", "b"));
                return Ok(Val::Num(rep.min_distance));
            }
            "section" => {
                let m = pos.first().or_else(|| kw.get("part")).or_else(|| kw.get("p")).ok_or(format!("{ctx}: missing part"))?.as_mesh(&ctx)?;
                let z = get_num(1, "z", Some(0.0))?;
                let rep = forma_core::spatial::section_z(&m, z);
                self.scene.push_note(rep.summary("part"));
                return Ok(Val::Num(rep.area));
            }
            "checkpoint" => {
                let tag = pos.first().or_else(|| kw.get("name")).or_else(|| kw.get("tag")).ok_or(format!("{ctx}: missing tag"))?.as_str(&ctx)?;
                self.scene.checkpoint(tag);
                return Ok(Val::Bool(true));
            }
            "rollback" => {
                let tag = pos.first().or_else(|| kw.get("name")).or_else(|| kw.get("tag")).ok_or(format!("{ctx}: missing tag"))?.as_str(&ctx)?;
                self.scene.rollback(tag).map_err(|e| format!("{ctx}: {e}"))?;
                self.vars.clear();
                for (k, &v) in self.scene.scalars() {
                    self.vars.insert(k.clone(), Val::Num(v));
                }
                return Ok(Val::Bool(true));
            }
            "units" | "unit" => {
                let name = pos.first().or_else(|| kw.get("unit")).or_else(|| kw.get("name")).ok_or(format!("{ctx}: missing unit name (m, cm, mm, um, in, ft)"))?.as_str(&ctx)?;
                self.scene.unit = forma_core::Unit::parse(name).map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::Bool(true));
            }
            "undo" => {
                self.scene.undo().map_err(|e| format!("{ctx}: {e}"))?;
                self.vars.clear();
                for (k, &v) in self.scene.scalars() {
                    self.vars.insert(k.clone(), Val::Num(v));
                }
                return Ok(Val::Bool(true));
            }
            "del" | "remove" => {
                let target = pos
                    .first()
                    .or_else(|| kw.get("name"))
                    .or_else(|| kw.get("tag"))
                    .ok_or(format!("{ctx}: missing part name"))?
                    .as_str(&ctx)?;
                self.scene.remove_part(target).map_err(|e| format!("{ctx}: {e}"))?;
                self.vars.remove(target);
                return Ok(Val::Bool(true));
            }
            // Functional call equivalents of pipeline ops: e.g. cut(base, cyl(...)), bevel(nut, top_rim, 0.1)
            "add" | "union" | "cut" | "sub" | "diff" | "intersect" | "bevel" | "shell"
            | "extrude" | "inset" | "subsurf" | "subdiv" | "move" | "translate" | "rot"
            | "rotate" | "scale" | "align_z0" | "align" | "on" | "place_on" | "mirror"
            | "pattern_linear" | "pattern_radial" | "array" | "radial"
            | "mat" | "material" | "color"
            | "decimate" | "lod" | "smooth" | "flat" | "solidify" | "deform"
            | "unwrap" | "uv" | "remesh" | "bisect" | "wind" | "wind_sway" => {
                if pos.is_empty() {
                    return Err(format!("{ctx}: requires target mesh as first argument (or use `mesh | {name}(...)`)"));
                }
                let mut rest = pos;
                let base = rest.remove(0).as_mesh(&ctx)?;
                let out = self.apply_pipe_op(base, name, rest, kw, line)?;
                return Ok(Val::Mesh(out));
            }
            _ => {}
        }

        let op_id = self.scene.next_op();
        let mut mesh = match name {
            "box" => {
                let sx = get_num_any(0, &["sx", "x", "w", "width"], None)?;
                let sy = get_num_any(1, &["sy", "y", "d", "depth"], Some(sx))?;
                let sz = get_num_any(2, &["sz", "z", "h", "height"], Some(sy))?;
                if !sx.is_finite() || !sy.is_finite() || !sz.is_finite() || sx <= 1e-9 || sy <= 1e-9 || sz <= 1e-9 {
                    return Err(format!("{ctx}: box requires positive dimensions (sx={sx}, sy={sy}, sz={sz})"));
                }
                forma_core::primitives::make_box(sx, sy, sz, op_id)
            }
            "cyl" | "cylinder" | "prism" => {
                let r = get_num_any(0, &["r", "radius"], None)?;
                let h = get_num_any(1, &["h", "height", "len", "length"], None)?;
                if !r.is_finite() || !h.is_finite() || r <= 1e-9 || h <= 1e-9 {
                    return Err(format!("{ctx}: cyl requires positive radius and height (r={r}, h={h})"));
                }
                let segs = whole_count(get_num_any(2, &["segs", "segments", "sides"], Some(32.0))?, &ctx)?;
                warn_if_clamped(self.scene, "cyl", "segs", segs, 3, 128);
                let mut m = forma_core::primitives::make_cylinder(r, h, segs, op_id);
                let axis = kw
                    .get("axis")
                    .or_else(|| pos.get(3))
                    .and_then(|v| v.as_str(&ctx).ok())
                    .unwrap_or("z");
                match axis.to_lowercase().as_str() {
                    "x" => m.rotate_deg(0.0, 90.0, 0.0),
                    "y" => m.rotate_deg(90.0, 0.0, 0.0),
                    _ => {}
                }
                m
            }
            "cone" | "frustum" => {
                let r0 = get_num_any(0, &["r0", "r_bot", "r_bottom"], None)?;
                let r1 = get_num_any(1, &["r1", "r_top"], None)?;
                let h = get_num_any(2, &["h", "height"], None)?;
                if !h.is_finite() || h <= 1e-9 || !r0.is_finite() || !r1.is_finite() || r0 < 0.0 || r1 < 0.0 || r0.max(r1) <= 1e-9 {
                    return Err(format!("{ctx}: cone requires positive height and at least one positive radius (r0={r0}, r1={r1}, h={h})"));
                }
                let segs = whole_count(get_num_any(3, &["segs", "segments"], Some(32.0))?, &ctx)?;
                warn_if_clamped(self.scene, "cone", "segs", segs, 3, 128);
                let mut m = forma_core::primitives::make_cone(r0, r1, h, segs, op_id);
                if let Some(ax) = kw.get("axis").and_then(|v| v.as_str(&ctx).ok()) {
                    match ax.to_lowercase().as_str() {
                        "x" => m.rotate_deg(0.0, 90.0, 0.0),
                        "y" => m.rotate_deg(90.0, 0.0, 0.0),
                        _ => {}
                    }
                }
                m
            }
            "sphere" => {
                let r = get_num_any(0, &["r", "radius"], None)?;
                if !r.is_finite() || r <= 1e-9 {
                    return Err(format!("{ctx}: sphere requires positive radius (r={r})"));
                }
                let segs = whole_count(get_num_any(1, &["segs", "segments"], Some(32.0))?, &ctx)?;
                warn_if_clamped(self.scene, "sphere", "segs", segs, 4, 96);
                forma_core::primitives::make_sphere(r, segs, (segs / 2).max(12), op_id)
            }
            "torus" => {
                let maj = get_num_any(0, &["R", "major"], None)?;
                let min = get_num_any(1, &["r", "minor"], None)?;
                if !maj.is_finite() || !min.is_finite() || maj <= 1e-9 || min <= 1e-9 {
                    return Err(format!("{ctx}: torus requires positive major and minor radii (R={maj}, r={min})"));
                }
                let segs = whole_count(get_num_any(2, &["segs", "segments"], Some(32.0))?, &ctx)?;
                warn_if_clamped(self.scene, "torus", "segs", segs, 6, 96);
                forma_core::primitives::make_torus(maj, min, segs, (segs / 2).max(12), op_id)
            }
            "revolve" => {
                let prof_val = kw
                    .get("profile")
                    .or_else(|| kw.get("points"))
                    .or_else(|| kw.get("pts"))
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing profile list"))?;
                let prof = prof_val.as_vec2_list(&ctx)?;
                let segs = whole_count(get_num_any(1, &["segs", "segments"], Some(32.0))?, &ctx)?;
                warn_if_clamped(self.scene, "revolve", "segs", segs, 6, 128);
                forma_core::primitives::make_revolve(&prof, segs, op_id).map_err(|e| format!("{ctx}: {e}"))?
            }
            "arc_tube" => {
                let center = if let Some(v) = kw.get("center").or_else(|| kw.get("at")).or_else(|| pos.first()) {
                    v.as_vec3(&ctx)?
                } else {
                    Vec3::ZERO
                };
                let rx = get_num_any(1, &["rx", "r_x"], None)?;
                let rz = get_num_any(2, &["rz", "r_z"], Some(rx))?;
                let start = get_num_any(3, &["start", "start_deg", "a0"], Some(-90.0))?;
                let end = get_num_any(4, &["end", "end_deg", "a1"], Some(90.0))?;
                let r = get_num_any(5, &["r", "tube_r", "radius"], Some(0.08))?;
                let segs = whole_count(get_num_any(6, &["segs", "segments", "arc_segs"], Some(16.0))?, &ctx)?;
                warn_if_clamped(self.scene, "arc_tube", "segs", segs, 4, 128);
                forma_core::primitives::make_arc_tube(center, rx, rz, start, end, r, segs, 12, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "tube" => {
                let pts = kw
                    .get("points")
                    .or_else(|| kw.get("pts"))
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing points"))?
                    .as_vec3_list(&ctx)?;
                let r = get_num_any(1, &["r", "radius"], Some(0.08))?;
                let segs = whole_count(get_num_any(2, &["segs", "segments"], Some(12.0))?, &ctx)?;
                warn_if_clamped(self.scene, "tube", "segs", segs, 6, 64);
                let closed = kw.get("closed").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                forma_core::primitives::make_tube(&pts, r, segs, closed, op_id).map_err(|e| format!("{ctx}: {e}"))?
            }
            "extrude2d" => {
                let pts = kw
                    .get("points")
                    .or_else(|| kw.get("pts"))
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing points"))?
                    .as_vec2_list(&ctx)?;
                let z0 = get_num(1, "z0", Some(0.0))?;
                let z1 = get_num(2, "z1", Some(1.0))?;
                if let Some(holes_v) = kw.get("holes") {
                    let mut holes: Vec<Vec<(f64, f64)>> = Vec::new();
                    if let Val::List(items) = holes_v {
                        for h in items {
                            holes.push(h.as_vec2_list(&ctx)?);
                        }
                    } else {
                        return Err(format!("{ctx}: holes must be list of 2D polygons"));
                    }
                    forma_core::curves::make_extrude_2d_with_holes(&pts, &holes, z0, z1, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    forma_core::primitives::make_extrude_2d(&pts, z0, z1, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                }
            }
            "pipe" | "hollow_cyl" => {
                let r_out = get_num_any(0, &["r_out", "ro", "outer", "r"], None)?;
                let r_in = get_num_any(1, &["r_in", "ri", "inner"], None)?;
                let h = get_num_any(2, &["h", "height", "len", "length"], None)?;
                let segs = whole_count(get_num_any(3, &["segs", "segments"], Some(32.0))?, &ctx)?;
                warn_if_clamped(self.scene, "pipe", "segs", segs, 6, 128);
                let mut m = forma_core::primitives::make_pipe(r_out, r_in, h, segs, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                let axis = kw
                    .get("axis")
                    .or_else(|| pos.get(4))
                    .and_then(|v| v.as_str(&ctx).ok())
                    .unwrap_or("z");
                match axis.to_lowercase().as_str() {
                    "x" => m.rotate_deg(0.0, 90.0, 0.0),
                    "y" => m.rotate_deg(90.0, 0.0, 0.0),
                    _ => {}
                }
                m
            }
            "loft" => {
                let secs_val = kw
                    .get("sections")
                    .or_else(|| kw.get("profiles"))
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing sections [(z, [(x,y),...]), ...]"))?;
                let mut sections: Vec<(f64, Vec<(f64, f64)>)> = Vec::new();
                if let Val::List(items) = secs_val {
                    for it in items {
                        if let Val::List(pair) = it {
                            if pair.len() == 2 {
                                let z = pair[0].as_num(&ctx)?;
                                let poly = pair[1].as_vec2_list(&ctx)?;
                                sections.push((z, poly));
                                continue;
                            }
                        }
                        return Err(format!("{ctx}: each loft section must be (z, [(x,y), ...])"));
                    }
                } else {
                    return Err(format!("{ctx}: sections must be a list"));
                }
                let segs = whole_count(get_num_any(1, &["segs", "segments"], Some(24.0))?, &ctx)?;
                warn_if_clamped(self.scene, "loft", "segs", segs, 8, 128);
                forma_core::primitives::make_loft(&sections, segs, op_id).map_err(|e| format!("{ctx}: {e}"))?
            }
            "thread" | "helix" => {
                let r_min = get_num_any(0, &["r_minor", "r_min", "r_in", "r0", "r"], None)?;
                let r_maj = get_num_any(1, &["r_major", "r_maj", "r_out", "r1"], Some(r_min * 1.15))?;
                let pitch = get_num_any(2, &["pitch", "p"], Some(r_min * 0.3))?;
                let turns = get_num_any(3, &["turns", "n"], Some(4.0))?;
                let segs = whole_count(get_num_any(4, &["segs", "segments"], Some(28.0))?, &ctx)?;
                warn_if_clamped(self.scene, "thread", "segs", segs, 12, 96);
                forma_core::primitives::make_thread(r_min, r_maj, pitch, turns, segs, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "sweep" => {
                let prof = kw
                    .get("profile")
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing 2D profile"))?
                    .as_vec2_list(&ctx)?;
                let path = kw
                    .get("path")
                    .or_else(|| pos.get(1))
                    .ok_or(format!("{ctx}: missing 3D path"))?
                    .as_vec3_list(&ctx)?;
                let closed = kw.get("closed").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                let scale_end = kw.get("scale_end").or_else(|| kw.get("taper")).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0);
                let twist_deg = kw.get("twist").or_else(|| kw.get("twist_deg")).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                if (scale_end - 1.0).abs() > 1e-6 || twist_deg.abs() > 1e-6 {
                    forma_core::curves::make_sweep_advanced(&prof, &path, scale_end, twist_deg, closed, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    forma_core::primitives::make_sweep(&prof, &path, closed, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                }
            }
            "text3d" | "text" => {
                let txt = kw
                    .get("text")
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing text string"))?
                    .as_str(&ctx)?;
                let h = get_num_any(1, &["size", "h", "height"], Some(0.5))?;
                let d = get_num_any(2, &["depth", "d", "t"], Some(0.1))?;
                forma_core::primitives::make_text_3d(txt, h, d, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "gear" => {
                let teeth = whole_count(get_num_any(0, &["teeth", "z", "n"], None)?, &ctx)?;
                let module = get_num_any(1, &["module", "m"], Some(1.0))?;
                let h = get_num_any(2, &["h", "height"], Some(1.0))?;
                let pa = get_num_any(3, &["pressure_angle", "pa"], Some(20.0))?;
                let bore = get_num_any(4, &["bore", "bore_r"], Some(0.0))?;
                forma_core::primitives::make_gear(teeth, module, h, pa, bore, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "load" | "import" => {
                let path_or_key = kw
                    .get("path")
                    .or_else(|| kw.get("file"))
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing path/asset string"))?
                    .as_str(&ctx)?;
                let yup = kw
                    .get("yup")
                    .or_else(|| pos.get(1))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?;
                self.scene
                    .load_asset_mesh_with_opts(path_or_key, yup)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "terrain" | "heightfield" => {
                let sx = get_num_any(0, &["sx", "size_x", "w"], Some(140.0))?;
                let sy = get_num_any(1, &["sy", "size_y", "d"], Some(sx))?;
                let h = get_num_any(2, &["height", "h"], Some(32.0))?;
                let segs_def = get_num_any(3, &["segs"], Some(84.0))?;
                let segs_x = whole_count(kw.get("segs_x").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(segs_def), &ctx)?;
                let segs_y = whole_count(kw.get("segs_y").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(segs_def), &ctx)?;
                let seed = kw.get("seed").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(42.0) as u32;
                let style = kw.get("style").map(|v| v.as_str(&ctx)).transpose()?.unwrap_or("valley");
                let lake_r = kw.get("lake_r").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(18.0);
                forma_core::nature::make_terrain(sx, sy, segs_x, segs_y, h, seed, style, lake_r, op_id)
            }
            "rock_spire" | "mountain" => {
                let r = get_num_any(0, &["r", "radius"], Some(14.0))?;
                let h = get_num_any(1, &["h", "height"], Some(48.0))?;
                let segs = whole_count(get_num_any(2, &["segs", "segments"], Some(28.0))?, &ctx)?;
                let seed = kw.get("seed").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(7.0) as u32;
                let crag = kw.get("crag").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.85);
                let twist = kw.get("twist").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(18.0);
                forma_core::nature::make_rock_spire(r, h, segs, seed, crag, twist, op_id)
            }
            "eave_roof" | "pagoda_roof" => {
                let r_out = get_num_any(0, &["r_out", "ro", "r"], Some(3.2))?;
                let r_in = get_num_any(1, &["r_in", "ri"], Some(0.15))?;
                let h = get_num_any(2, &["h", "height"], Some(1.8))?;
                let sides = whole_count(get_num_any(3, &["sides", "segs"], Some(6.0))?, &ctx)?;
                let flare = kw.get("flare").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.85);
                let curve = kw.get("curve").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.55);
                let thickness = kw.get("thickness").or_else(|| kw.get("t")).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.14);
                forma_core::nature::make_eave_roof(r_out, r_in, h, sides, flare, curve, thickness, op_id)
            }
            "arch_bridge" => {
                let length = get_num_any(0, &["length", "len", "l"], Some(11.0))?;
                let width = get_num_any(1, &["width", "w"], Some(2.6))?;
                let arch_h = get_num_any(2, &["arch_h", "h", "height"], Some(1.65))?;
                let deck_t = kw.get("deck_t").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.42);
                let posts = whole_count(kw.get("posts").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(7.0), &ctx)?;
                forma_core::nature::make_arch_bridge(length, width, arch_h, deck_t, posts, op_id)
            }
            "tree" => {
                let h = get_num_any(0, &["h", "height"], Some(7.5))?;
                let spread = get_num_any(1, &["spread", "r"], Some(h * 0.62))?;
                let leaves = whole_count(get_num_any(2, &["leaves", "leaf_count"], Some(1100.0))?, &ctx)?;
                let trunk_r = kw.get("trunk_r").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or((h * 0.048).clamp(0.14, 0.55));
                let (lean_x, lean_y) = if let Some(lv) = kw.get("lean") {
                    match lv {
                        Val::List(v) if v.len() >= 2 => (v[0].as_num(&ctx)?, v[1].as_num(&ctx)?),
                        _ => (0.0, 0.0),
                    }
                } else {
                    (
                        kw.get("lean_x").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0),
                        kw.get("lean_y").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0),
                    )
                };
                let seed = kw.get("seed").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(11.0) as u32;
                let time = kw.get("time").map(|v| v.as_num(&ctx)).transpose()?
                    .unwrap_or_else(|| self.scene.get_scalar("time").unwrap_or(0.0));
                let wind = kw.get("wind").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0);
                let style = kw.get("style").map(|v| v.as_str(&ctx)).transpose()?.unwrap_or("maple");
                forma_core::nature::make_tree(h, spread, trunk_r, leaves, lean_x, lean_y, seed, time, wind, style, op_id)
            }
            "scatter_leaves" => {
                let count = whole_count(get_num_any(0, &["count", "n"], Some(480.0))?, &ctx)?;
                let size = get_num_any(1, &["size"], Some(0.11))?;
                let center = kw.get("center").map(|v| v.as_vec3(&ctx)).transpose()?.unwrap_or(Vec3::ZERO);
                let span_def = kw.get("span").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(28.0);
                let span_x = kw.get("span_x").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(span_def);
                let span_y = kw.get("span_y").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(span_def);
                let z_min = kw.get("z_min").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.02);
                let z_max = kw.get("z_max").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(11.0);
                let time = kw.get("time").map(|v| v.as_num(&ctx)).transpose()?
                    .unwrap_or_else(|| self.scene.get_scalar("time").unwrap_or(0.0));
                let seed = kw.get("seed").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(101.0) as u32;
                let (wx, wy) = if let Some(wv) = kw.get("wind") {
                    match wv {
                        Val::List(v) if v.len() >= 2 => (v[0].as_num(&ctx)?, v[1].as_num(&ctx)?),
                        _ => (0.85, -0.35),
                    }
                } else {
                    (
                        kw.get("wind_x").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.85),
                        kw.get("wind_y").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(-0.35),
                    )
                };
                forma_core::nature::make_scatter_leaves(count, center, span_x, span_y, z_min, z_max, size, time, seed, wx, wy, op_id)
            }
            "scatter_particles" => {
                let count = whole_count(get_num_any(0, &["count", "n"], Some(450.0))?, &ctx)?;
                let radius = get_num_any(1, &["r", "radius"], Some(0.032))?;
                let center = kw.get("center").map(|v| v.as_vec3(&ctx)).transpose()?.unwrap_or(Vec3::ZERO);
                let span_def = kw.get("span").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(30.0);
                let span_x = kw.get("span_x").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(span_def);
                let span_y = kw.get("span_y").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(span_def);
                let z_min = kw.get("z_min").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.25);
                let z_max = kw.get("z_max").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(9.5);
                let time = kw.get("time").map(|v| v.as_num(&ctx)).transpose()?
                    .unwrap_or_else(|| self.scene.get_scalar("time").unwrap_or(0.0));
                let seed = kw.get("seed").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(202.0) as u32;
                let rise = kw.get("rise").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.32);
                let col = kw.get("color").map(|v| v.as_vec3(&ctx)).transpose()?.unwrap_or(Vec3::new(1.0, 0.78, 0.34));
                let emission = kw.get("emission").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(22.0) as f32;
                forma_core::nature::make_scatter_particles(
                    count, center, span_x, span_y, z_min, z_max, radius, time, seed, rise,
                    [col.x as f32, col.y as f32, col.z as f32], emission, op_id,
                )
            }
            "waterfall" => {
                let w = get_num_any(0, &["w", "width"], Some(4.5))?;
                let h = get_num_any(1, &["h", "height"], Some(26.0))?;
                let d = get_num_any(2, &["d", "depth"], Some(4.0))?;
                let segs = whole_count(kw.get("segs").or_else(|| kw.get("segments")).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(14.0), &ctx)?;
                let seed = kw.get("seed").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(77.0) as u32;
                forma_core::nature::make_waterfall(w, h, d, segs, seed, op_id)
            }
            _ => {
                let mut known: Vec<&str> = CALL_NAMES.to_vec();
                known.extend_from_slice(PIPE_OP_NAMES);
                return Err(format!("{ctx}: unknown function '{name}'{}", unknown_name_hint(name, &known)));
            }
        };

        // Optional placement kwargs common to all primitives: rot=, at= (single OR multi-point!), z0=
        if let Some(rot) = kw.get("rot").or_else(|| kw.get("rotate")) {
            let rv = rot.as_vec3(&ctx)?;
            mesh.rotate_deg(rv.x, rv.y, rv.z);
        }
        if name != "arc_tube" && name != "scatter_leaves" && name != "scatter_particles" {
            if let Some(at) = kw.get("at").or_else(|| kw.get("center")) {
                let pts = at.as_vec3_list(&ctx)?;
                if pts.len() > MAX_BATCH_POINTS {
                    return Err(format!("{ctx}: at=[...] count {} exceeds limit ({MAX_BATCH_POINTS})", pts.len()));
                }
                if pts.len() == 1 {
                    mesh.translate(pts[0]);
                } else if pts.len() > 1 {
                    let base = mesh;
                    let mut combined = PolyMesh::new();
                    for p in pts {
                        let mut inst = base.clone();
                        inst.translate(p);
                        if combined.faces.is_empty() {
                            combined = inst;
                        } else if combined.aabb().overlaps(&inst.aabb(), 1e-5) {
                            combined = forma_core::boolean::boolean_op(&combined, &inst, BoolOp::Union, None, op_id)
                                .map_err(|e| format!("{ctx}: {e}"))?;
                        } else {
                            combined.append_mesh(&inst);
                        }
                    }
                    mesh = combined;
                }
            }
        }
        if name != "extrude2d" {
            if let Some(z0v) = kw.get("z0") {
                let z0 = z0v.as_num(&ctx)?;
                let bb = mesh.aabb();
                if bb.is_valid() {
                    mesh.translate(Vec3::new(0.0, 0.0, z0 - bb.min.z));
                }
            }
        }
        Ok(Val::Mesh(mesh))
    }

    fn apply_pipe_op(
        &mut self,
        mut mesh: PolyMesh,
        op_name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        line: usize,
    ) -> Result<PolyMesh, String> {
        let ctx = format!("line {line}: | {op_name}()");
        if let Some(allowed) = allowed_pipe_kwargs(op_name) {
            check_allowed_kwargs(&kw, allowed, &ctx)?;
        }
        check_positional_count(pos.len(), max_pipe_positional(op_name), allowed_pipe_kwargs(op_name), &ctx)?;
        let op_id = self.scene.next_op();
        match op_name {
            "add" | "union" | "cut" | "sub" | "diff" | "intersect" => {
                let kind = match op_name {
                    "add" | "union" => BoolOp::Union,
                    "intersect" => BoolOp::Intersect,
                    _ => BoolOp::Difference,
                };
                let other_mesh = pos.first().or_else(|| kw.get("other")).ok_or(format!("{ctx}: missing operand"))?.as_mesh(&ctx)?;
                let placements = if let Some(at) = kw.get("at") {
                    let pts = at.as_vec3_list(&ctx)?;
                    if pts.len() > MAX_BATCH_POINTS {
                        return Err(format!("{ctx}: at=[...] count {} exceeds limit ({MAX_BATCH_POINTS})", pts.len()));
                    }
                    pts
                } else {
                    vec![Vec3::ZERO]
                };
                if placements.len() > 1 {
                    let tools: Vec<PolyMesh> = placements
                        .into_iter()
                        .map(|p| {
                            let mut inst = other_mesh.clone();
                            if p.len_sq() > 1e-12 {
                                inst.translate(p);
                            }
                            inst
                        })
                        .collect();
                    mesh = forma_core::boolean::boolean_batch(&mesh, &tools, kind, None, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                } else if let Some(&p) = placements.first() {
                    let mut inst = other_mesh;
                    if p.len_sq() > 1e-12 {
                        inst.translate(p);
                    }
                    mesh = forma_core::boolean::boolean_op(&mesh, &inst, kind, None, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                }
                Ok(mesh)
            }
            "bevel" => {
                let sel_s = kw.get("edges").or_else(|| pos.first()).ok_or(format!("{ctx}: missing edges selector"))?.as_str(&ctx)?;
                let sel = EdgeSelector::parse_simple(sel_s).map_err(|e| format!("{ctx}: {e}"))?;
                let w = kw
                    .get("w")
                    .or_else(|| kw.get("width"))
                    .or_else(|| kw.get("r"))
                    .or_else(|| kw.get("radius"))
                    .or_else(|| pos.get(1))
                    .ok_or(format!("{ctx}: missing width"))?
                    .as_num(&ctx)?;
                let segs = whole_count(
                    kw.get("segs")
                        .or_else(|| kw.get("segments"))
                        .or_else(|| pos.get(2))
                        .map(|v| v.as_num(&ctx))
                        .transpose()?
                        .unwrap_or(1.0),
                    &ctx,
                )?;
                let (out, warn) = forma_core::ops::bevel_edges_with_warning(&mesh, &sel, w, segs, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                if let Some(msg) = warn {
                    self.scene.push_warning(msg);
                }
                Ok(out)
            }
            "shell" => {
                let t = kw
                    .get("t")
                    .or_else(|| kw.get("thickness"))
                    .or_else(|| kw.get("wall"))
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing thickness"))?
                    .as_num(&ctx)?;
                let open_top = kw.get("open_top").or_else(|| pos.get(1)).map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                forma_core::ops::shell_solid(&mesh, t, open_top, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "extrude" => {
                let sel_s = kw.get("faces").or_else(|| pos.first()).ok_or(format!("{ctx}: missing faces selector"))?.as_str(&ctx)?;
                let sel = FaceSelector::parse_simple(sel_s).map_err(|e| format!("{ctx}: {e}"))?;
                let dist = kw.get("dist").or_else(|| kw.get("d")).or_else(|| pos.get(1)).ok_or(format!("{ctx}: missing dist"))?.as_num(&ctx)?;
                forma_core::ops::extrude_faces(&mesh, &sel, dist, None, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "inset" => {
                let sel_s = kw.get("faces").or_else(|| pos.first()).ok_or(format!("{ctx}: missing faces selector"))?.as_str(&ctx)?;
                let sel = FaceSelector::parse_simple(sel_s).map_err(|e| format!("{ctx}: {e}"))?;
                let amt = kw.get("amt").or_else(|| kw.get("amount")).or_else(|| pos.get(1)).ok_or(format!("{ctx}: missing amount"))?.as_num(&ctx)?;
                let depth = kw.get("depth").or_else(|| pos.get(2)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                forma_core::ops::inset_faces(&mesh, &sel, amt, depth, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "subsurf" | "subdiv" => {
                let lv = kw
                    .get("levels")
                    .or_else(|| kw.get("level"))
                    .or_else(|| kw.get("n"))
                    .or_else(|| pos.first())
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0);
                let lv = whole_count(lv, &ctx)?;
                let crease_deg = if let Some(cv) = kw.get("crease").or_else(|| pos.get(1)) {
                    match cv {
                        Val::Bool(true) => Some(55.0),
                        Val::Bool(false) => None,
                        Val::Num(deg) if deg.is_finite() && *deg > 0.0 => Some(*deg),
                        Val::Num(deg) if deg.is_finite() && *deg <= 0.0 => None,
                        _ => {
                            return Err(format!(
                                "{ctx}: invalid crease value (expected bool or finite angle in degrees)"
                            ))
                        }
                    }
                } else {
                    None
                };
                let eff_lv = lv.min(4);
                if self.scene.max_faces_per_part > 0 && eff_lv > 0 {
                    let corners: usize = mesh.faces.iter().map(|f| f.verts.len()).sum();
                    let est_faces = corners.saturating_mul(4usize.saturating_pow((eff_lv - 1) as u32));
                    if est_faces > self.scene.max_faces_per_part {
                        return Err(format!(
                            "{ctx}: subsurf({lv}) would produce ~{est_faces} faces, exceeding max_faces_per_part ({})",
                            self.scene.max_faces_per_part
                        ));
                    }
                }
                Ok(forma_core::ops::subsurf_catmull_clark_creased(&mesh, lv, crease_deg, op_id))
            }
            "move" | "translate" => {
                let v = if pos.len() == 1 {
                    pos[0].as_vec3(&ctx)?
                } else {
                    Vec3::new(
                        pos.first().map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0),
                        pos.get(1).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0),
                        pos.get(2).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0),
                    )
                };
                mesh.translate(v);
                Ok(mesh)
            }
            "rot" | "rotate" => {
                let rx = pos.first().map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let ry = pos.get(1).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let rz = pos.get(2).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                if let Some(pv) = kw.get("pivot").or_else(|| kw.get("center")) {
                    let p = pv.as_vec3(&ctx)?;
                    mesh.translate(Vec3::new(-p.x, -p.y, -p.z));
                    mesh.rotate_deg(rx, ry, rz);
                    mesh.translate(p);
                } else {
                    mesh.rotate_deg(rx, ry, rz);
                }
                Ok(mesh)
            }
            "scale" => {
                let sx = pos.first().ok_or(format!("{ctx}: missing scale"))?.as_num(&ctx)?;
                let sy = pos.get(1).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(sx);
                let sz = pos.get(2).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(sy);
                if !sx.is_finite() || !sy.is_finite() || !sz.is_finite()
                    || sx.abs() <= 1e-9 || sy.abs() <= 1e-9 || sz.abs() <= 1e-9
                {
                    return Err(format!("{ctx}: scale requires non-zero finite axes (sx={sx}, sy={sy}, sz={sz})"));
                }
                mesh.scale(Vec3::new(sx, sy, sz));
                Ok(mesh)
            }
            "align_z0" => {
                let z = pos.first().map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let bb = mesh.aabb();
                if bb.is_valid() {
                    mesh.translate(Vec3::new(0.0, 0.0, z - bb.min.z));
                }
                Ok(mesh)
            }
            "align" => {
                let ax = kw.get("axis").or_else(|| pos.first()).ok_or(format!("{ctx}: missing axis"))?.as_str(&ctx)?.chars().next().unwrap_or('z');
                let mode = kw.get("mode").or_else(|| pos.get(1)).map(|v| v.as_str(&ctx)).transpose()?.unwrap_or("min");
                let val = kw.get("val").or_else(|| kw.get("to")).or_else(|| pos.get(2)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                forma_core::spatial::align_mesh(&mut mesh, ax, mode, val).map_err(|e| format!("{ctx}: {e}"))?;
                Ok(mesh)
            }
            "on" | "place_on" => {
                let base = pos.first().or_else(|| kw.get("base")).ok_or(format!("{ctx}: missing base part"))?.as_mesh(&ctx)?;
                let gap = kw.get("gap").or_else(|| pos.get(1)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                forma_core::spatial::place_on_mesh(&mut mesh, &base, gap);
                Ok(mesh)
            }
            "mat" | "material" => {
                let mname = kw.get("name").or_else(|| pos.first()).map(|v| v.as_str(&ctx)).transpose()?.unwrap_or("mat").to_string();
                let col_v = if let Some(cv) = kw.get("color").or_else(|| pos.get(1)) {
                    cv.as_vec3(&ctx)?
                } else {
                    Vec3::new(0.78, 0.80, 0.84)
                };
                let metallic = kw.get("metallic").or_else(|| kw.get("m")).or_else(|| pos.get(2)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.1) as f32;
                let roughness = kw.get("roughness").or_else(|| kw.get("r")).or_else(|| pos.get(3)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.5) as f32;
                let tag_filter = kw.get("faces").or_else(|| kw.get("tag")).map(|v| v.as_str(&ctx)).transpose()?;
                let coat = kw.get("coat").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0) as f32;
                let coat_roughness = kw.get("coat_roughness").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.02) as f32;
                let ior = kw.get("ior").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.5) as f32;
                let transmission = kw.get("transmission").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0) as f32;
                let em_v = kw.get("emission").map(|v| v.as_vec3(&ctx)).transpose()?.unwrap_or(Vec3::ZERO);
                let emission_strength = kw.get("emission_strength").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(if em_v.len_sq() > 1e-8 { 1.0 } else { 0.0 }) as f32;
                let micro_roughness = kw.get("micro_roughness").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0) as f32;
                let subsurface = kw.get("subsurface").or_else(|| kw.get("sss")).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0) as f32;
                let shader = match kw.get("shader") {
                    Some(v) => forma_core::Material::parse_shader(v.as_str(&ctx)?).map_err(|e| format!("{ctx}: {e}"))?,
                    None => 0,
                };
                let shader_scale = kw.get("shader_scale").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0) as f32;
                let mat = forma_core::Material {
                    name: mname,
                    color: [col_v.x as f32, col_v.y as f32, col_v.z as f32, 1.0],
                    metallic: metallic.clamp(0.0, 1.0),
                    roughness: roughness.clamp(0.0, 1.0),
                    emission: [em_v.x as f32, em_v.y as f32, em_v.z as f32],
                    emission_strength: emission_strength.max(0.0),
                    coat: coat.clamp(0.0, 1.0),
                    coat_roughness: coat_roughness.clamp(0.005, 1.0),
                    ior: ior.clamp(1.01, 3.0),
                    transmission: transmission.clamp(0.0, 1.0),
                    micro_roughness: micro_roughness.clamp(0.0, 0.5),
                    subsurface: subsurface.clamp(0.0, 2.0),
                    shader,
                    shader_scale: shader_scale.clamp(0.02, 50.0),
                    ..Default::default()
                };
                mesh.assign_material(mat, tag_filter);
                Ok(mesh)
            }
            "color" => {
                let col_v = if pos.len() == 1 {
                    pos[0].as_vec3(&ctx)?
                } else {
                    Vec3::new(
                        pos.first().ok_or(format!("{ctx}: missing r"))?.as_num(&ctx)?,
                        pos.get(1).ok_or(format!("{ctx}: missing g"))?.as_num(&ctx)?,
                        pos.get(2).ok_or(format!("{ctx}: missing b"))?.as_num(&ctx)?,
                    )
                };
                let mat = forma_core::Material {
                    name: format!("rgb_{:.2}_{:.2}_{:.2}", col_v.x, col_v.y, col_v.z),
                    color: [col_v.x as f32, col_v.y as f32, col_v.z as f32, 1.0],
                    metallic: 0.1,
                    roughness: 0.5,
                    ..Default::default()
                };
                mesh.assign_material(mat, None);
                Ok(mesh)
            }
            "mirror" => {
                let ax = pos.first().or_else(|| kw.get("axis")).ok_or(format!("{ctx}: missing axis"))?.as_str(&ctx)?.chars().next().unwrap_or('x');
                let u = kw.get("union").or_else(|| pos.get(1)).map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                forma_core::ops::mirror_mesh(&mesh, ax, u, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "pattern_linear" | "array" => {
                let cnt = whole_count(kw.get("count").or_else(|| kw.get("n")).or_else(|| pos.first()).ok_or(format!("{ctx}: missing count"))?.as_num(&ctx)?, &ctx)?;
                let step = kw.get("step").or_else(|| pos.get(1)).ok_or(format!("{ctx}: missing step (dx,dy,dz)"))?.as_vec3(&ctx)?;
                let u = kw.get("union").or_else(|| pos.get(2)).map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                forma_core::ops::array_linear_bounded(&mesh, cnt, step, u, self.scene.max_faces_per_part, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "pattern_radial" | "radial" => {
                let cnt = whole_count(kw.get("count").or_else(|| kw.get("n")).or_else(|| pos.first()).ok_or(format!("{ctx}: missing count"))?.as_num(&ctx)?, &ctx)?;
                let (pos_r, pos_u) = match pos.get(1) {
                    Some(Val::Bool(_)) => (None, pos.get(1)),
                    Some(_) => (pos.get(1), pos.get(2)),
                    None => (None, None),
                };
                let radius = kw.get("r").or_else(|| kw.get("radius")).or(pos_r).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let axis = match kw.get("axis") {
                    Some(v) => v.as_str(&ctx)?.chars().next().unwrap_or('z'),
                    None => 'z',
                };
                let u = kw.get("union").or(pos_u).map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                forma_core::ops::array_radial_ex_bounded(&mesh, cnt, radius, axis, u, self.scene.max_faces_per_part, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "decimate" | "lod" => {
                let ratio = kw.get("ratio").or_else(|| pos.first()).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.5);
                let target_faces = kw.get("faces").or_else(|| kw.get("target_faces")).map(|v| v.as_num(&ctx)).transpose()?.map(|x| x.max(4.0) as usize);
                forma_core::ops::decimate_mesh(&mesh, ratio, target_faces, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "smooth" => {
                let angle = kw.get("angle").or_else(|| pos.first()).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(35.0);
                let weighted = kw.get("weighted").or_else(|| pos.get(1)).map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                mesh.smooth_angle_deg = Some(angle.clamp(0.0, 180.0));
                mesh.weighted_normals = weighted;
                Ok(mesh)
            }
            "flat" => {
                mesh.smooth_angle_deg = None;
                mesh.weighted_normals = false;
                Ok(mesh)
            }
            "solidify" => {
                let t = kw.get("t").or_else(|| kw.get("thickness")).or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing thickness"))?.as_num(&ctx)?;
                let offset = kw.get("offset").or_else(|| pos.get(1)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(-1.0);
                let open_top = kw.get("open_top").or_else(|| pos.get(2)).map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                forma_core::deform::solidify_mesh(&mesh, t, offset, open_top, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "deform" => {
                let mode = kw.get("mode").or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing deform mode (bend|twist|taper|curve|lattice)"))?.as_str(&ctx)?;
                match mode.to_lowercase().as_str() {
                    "curve" => {
                        let path = kw.get("path").or_else(|| pos.get(1))
                            .ok_or(format!("{ctx}: deform('curve') missing path=[(x,y,z),...]"))?.as_vec3_list(&ctx)?;
                        let axis = kw.get("axis").or_else(|| pos.get(2))
                            .and_then(|v| v.as_str(&ctx).ok()).and_then(|s| s.chars().next()).unwrap_or('z');
                        forma_core::deform::deform_curve(&mesh, &path, axis, op_id).map_err(|e| format!("{ctx}: {e}"))
                    }
                    "lattice" => {
                        let pts = kw.get("corners").or_else(|| pos.get(1))
                            .ok_or(format!("{ctx}: deform('lattice') missing 8 corner points"))?.as_vec3_list(&ctx)?;
                        if pts.len() != 8 {
                            return Err(format!("{ctx}: deform('lattice') requires exactly 8 corner points, got {}", pts.len()));
                        }
                        let corners: [Vec3; 8] = pts.try_into().unwrap();
                        forma_core::deform::deform_lattice(&mesh, &corners, op_id).map_err(|e| format!("{ctx}: {e}"))
                    }
                    _ => {
                        let axis = kw.get("axis").or_else(|| pos.get(1))
                            .and_then(|v| v.as_str(&ctx).ok()).and_then(|s| s.chars().next()).unwrap_or('z');
                        let angle = kw.get("angle").or_else(|| pos.get(2)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(45.0);
                        let factor = kw.get("factor").or_else(|| pos.get(2)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.5);
                        let subdivs = whole_count(kw.get("subdivs").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0), &ctx)?;
                        forma_core::deform::deform_simple(&mesh, mode, axis, angle, factor, subdivs, op_id)
                            .map_err(|e| format!("{ctx}: {e}"))
                    }
                }
            }
            "unwrap" | "uv" => {
                let angle = kw.get("angle").or_else(|| pos.first()).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(45.0);
                let margin = kw.get("margin").or_else(|| pos.get(1)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.01) as f32;
                let stats = forma_core::uv::unwrap_lscm(&mut mesh, angle, margin).map_err(|e| format!("{ctx}: {e}"))?;
                self.scene.push_note(format!(
                    "uv: charts={} util={:.1}% stretch={:.3} inv={}",
                    stats.charts, stats.utilization * 100.0, stats.mean_stretch, stats.inverted_tris
                ));
                Ok(mesh)
            }
            "remesh" => {
                let vs = kw.get("voxel_size").or_else(|| kw.get("size")).or_else(|| pos.first())
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                forma_core::remesh::remesh_voxel(&mesh, vs, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "bisect" => {
                let n = kw.get("normal").or_else(|| pos.first())
                    .map(|v| v.as_vec3(&ctx)).transpose()?.unwrap_or(Vec3::Z);
                let offset = kw.get("offset").or_else(|| pos.get(1)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let clear_inner = kw.get("clear_inner").or_else(|| pos.get(2)).map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                forma_core::remesh::bisect_mesh(&mesh, n, offset, clear_inner, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "wind" | "wind_sway" => {
                let strength = kw.get("strength").or_else(|| pos.first())
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.35);
                let speed = kw.get("speed").or_else(|| pos.get(1))
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(2.0);
                let scale = kw.get("scale").or_else(|| pos.get(2))
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.05);
                let dir = if let Some(dv) = kw.get("dir") {
                    match dv {
                        Val::List(v) if v.len() >= 2 => (v[0].as_num(&ctx)?, v[1].as_num(&ctx)?),
                        _ => (1.0, 0.25),
                    }
                } else {
                    (1.0, 0.25)
                };
                let flutter = kw.get("flutter").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.08);
                let time = kw.get("time").map(|v| v.as_num(&ctx)).transpose()?
                    .unwrap_or_else(|| self.scene.get_scalar("time").unwrap_or(0.0));
                Ok(forma_core::deform::apply_wind(&mesh, strength, speed, scale, dir, flutter, time))
            }
            _ => Err(format!("{ctx}: unknown pipeline op '{op_name}'{}", unknown_name_hint(op_name, PIPE_OP_NAMES))),
        }
    }
}

pub fn eval_pipe(scene: &mut Scene, src: &str) -> Result<(), String> {
    let toks = tokenize(src)?;
    let mut vars = HashMap::new();
    for (k, &v) in scene.scalars() {
        vars.insert(k.clone(), Val::Num(v));
    }
    let mut p = Parser {
        toks,
        pos: 0,
        depth: 0,
        stmts: 0,
        comp_steps: 0,
        macro_depth: 0,
        macro_calls: 0,
        scene,
        vars,
        macros: HashMap::new(),
    };
    p.run()
}
