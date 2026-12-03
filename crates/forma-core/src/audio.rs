//! Zero-dependency pure-Rust 48kHz stereo procedural cinema soundtrack & SFX synthesizer.
//!
//! Synthesizes luxury dark-velvet pads, sub-bass cinema impacts, FM crystalline chimes,
//! airy reverse risers, precision Swiss-watch mechanical clicks, stereo shimmer reverb,
//! and writes standard 16-bit PCM WAV files or interleaved PCM for direct video muxing.

use crate::studio::AudioCue;
use std::f64::consts::TAU;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const SAMPLE_RATE: u32 = 48_000;

fn mix_stereo(dst: &mut [[f32; 2]], start: usize, clip: &[[f32; 2]]) {
    if start >= dst.len() {
        return;
    }
    let end = dst.len().min(start + clip.len());
    for i in 0..(end - start) {
        dst[start + i][0] += clip[i][0];
        dst[start + i][1] += clip[i][1];
    }
}

fn pan_gains(pan: f32) -> (f32, f32) {
    let a = ((pan.clamp(-1.0, 1.0) + 1.0) * std::f32::consts::FRAC_PI_4) as f64;
    (a.cos() as f32, a.sin() as f32)
}

/// Synthesize a complete 48kHz stereo soundtrack from declarative `AudioCue` entries.
/// Returns interleaved 16-bit signed stereo PCM `[L0, R0, L1, R1, ...]`.
pub fn synthesize_audio(cues: &[AudioCue], duration_s: f64) -> Vec<i16> {
    let sr = SAMPLE_RATE as f64;
    let total_samples = ((duration_s.max(0.1)) * sr).round() as usize;
    let mut buf = vec![[0.0f32; 2]; total_samples];

    for cue in cues {
        match *cue {
            AudioCue::Pad { root_hz, gain } => {
                // Lush dark-velvet major-9th obsidian pad (Root/2, Root, 5th, 9th, maj3, maj7)
                let voices: [(f64, f32, f32); 6] = [
                    (root_hz * 0.5, 0.22, 0.0),
                    (root_hz * 1.0, 0.18, -0.15),
                    (root_hz * 1.5, 0.13, 0.18),
                    (root_hz * 2.25, 0.09, -0.35),
                    (root_hz * 2.5, 0.08, 0.35),
                    (root_hz * 3.75, 0.05, -0.42),
                ];
                let fade_in = (1.4 * sr) as usize;
                let fade_out = (2.2 * sr) as usize;
                for i in 0..total_samples {
                    let t = i as f64 / sr;
                    let mut l = 0.0f32;
                    let mut r = 0.0f32;
                    for &(freq, amp, pan) in &voices {
                        let lfo = 0.72 + 0.28 * (0.5 + 0.5 * (TAU * (0.11 + freq * 0.0003) * t + pan as f64).sin());
                        let sl = (TAU * freq * 0.9985 * t).sin() + 0.12 * (TAU * freq * 2.0 * t).sin();
                        let sr_v = (TAU * freq * 1.0015 * t).sin() + 0.12 * (TAU * freq * 2.0 * t).sin();
                        let (gl, gr) = pan_gains(pan);
                        l += sl as f32 * amp * lfo as f32 * gl;
                        r += sr_v as f32 * amp * lfo as f32 * gr;
                    }
                    let mut env = 1.0f64;
                    if i < fade_in && fade_in > 0 {
                        env *= (i as f64 / fade_in as f64 * std::f64::consts::FRAC_PI_2).sin().powf(1.5);
                    }
                    if i + fade_out > total_samples && fade_out > 0 {
                        let rem = total_samples - i;
                        env *= (rem as f64 / fade_out as f64 * std::f64::consts::FRAC_PI_2).sin().powf(1.5);
                    }
                    buf[i][0] += l * env as f32 * gain;
                    buf[i][1] += r * env as f32 * gain;
                }
            }
            AudioCue::Impact { time_s, f_start, f_end, dur_s, gain } => {
                let n = (dur_s.max(0.1) * sr) as usize;
                let mut clip = vec![[0.0f32; 2]; n];
                let mut phase = 0.0f64;
                for i in 0..n {
                    let t = i as f64 / sr;
                    let freq = f_end + (f_start - f_end) * (-t * 9.0).exp();
                    phase += TAU * freq / sr;
                    let atk = (t / 0.012).min(1.0);
                    let env = atk * (-t * 2.1).exp();
                    let v = ((phase.sin() + 0.18 * (phase * 2.0).sin() * (-t * 5.0).exp()) * env) as f32 * gain;
                    clip[i] = [v, v];
                }
                mix_stereo(&mut buf, (time_s.max(0.0) * sr) as usize, &clip);
            }
            AudioCue::Chime { time_s, freq_hz, dur_s, gain, pan } => {
                let n = (dur_s.max(0.1) * sr) as usize;
                let mut clip = vec![[0.0f32; 2]; n];
                let (gl, gr) = pan_gains(pan);
                let decay = 2.6 / dur_s.max(0.4);
                for i in 0..n {
                    let t = i as f64 / sr;
                    let mod_sig = (TAU * freq_hz * 2.756 * t).sin() * (-t * 4.5).exp() * 1.15;
                    let car = 0.65 * (TAU * freq_hz * t + mod_sig).sin()
                        + 0.25 * (TAU * freq_hz * 2.0 * t).sin() * (-t * 2.8).exp()
                        + 0.10 * (TAU * freq_hz * 3.005 * t).sin() * (-t * 5.0).exp();
                    let atk = (t / 0.006).min(1.0);
                    let v = (car * atk * (-t * decay).exp()) as f32 * gain;
                    clip[i] = [v * gl, v * gr];
                }
                mix_stereo(&mut buf, (time_s.max(0.0) * sr) as usize, &clip);
            }
            AudioCue::Riser { hit_s, dur_s, gain } => {
                let n = (dur_s.max(0.1) * sr) as usize;
                let mut clip = vec![[0.0f32; 2]; n];
                let mut rng_state = ((hit_s * 1000.0) as u64).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let mut lp1 = 0.0f64;
                let mut lp2 = 0.0f64;
                for i in 0..n {
                    let t = i as f64 / sr;
                    let p = t / dur_s.max(0.1);
                    rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let white = (((rng_state >> 33) as f64) / (u32::MAX as f64 / 2.0)) - 1.0;
                    // Rising resonant bandpass approximation via 2-pole filter
                    let alpha = (0.04 + 0.22 * p).min(0.45);
                    lp1 += alpha * (white - lp1);
                    lp2 += alpha * 0.35 * (lp1 - lp2);
                    let air = lp1 - lp2;
                    let shimmer = (TAU * (293.66 * (1.0 + 0.5 * p)) * t).sin() * 0.25;
                    let env = p.powf(3.0) * ((dur_s - t) / 0.015).clamp(0.0, 1.0);
                    let m = ((air * 1.4 + shimmer) * env) as f32 * gain;
                    let sw = (t * 4.0).sin() as f32 * 0.12;
                    clip[i] = [m * (0.9 + sw), m * (0.9 - sw)];
                }
                let start_s = (hit_s - dur_s).max(0.0);
                mix_stereo(&mut buf, (start_s * sr) as usize, &clip);
            }
            AudioCue::Click { time_s, gain } => {
                let n = (0.18 * sr) as usize;
                let mut clip = vec![[0.0f32; 2]; n];
                for i in 0..n {
                    let t = i as f64 / sr;
                    let c = ((TAU * 2450.0 * t).sin() * (-t * 95.0).exp() * 0.6
                        + (TAU * 5120.0 * t).sin() * (-t * 140.0).exp() * 0.5
                        + (TAU * 880.0 * t).sin() * (-t * 55.0).exp() * 0.4) as f32
                        * gain;
                    clip[i] = [c, c * 0.95];
                }
                mix_stereo(&mut buf, (time_s.max(0.0) * sr) as usize, &clip);
            }
        }
    }

    // Multi-tap lowpass stereo shimmer reverb
    let delays_l = [2064usize, 4272, 7056, 11184, 17808, 25968];
    let delays_r = [2256usize, 4656, 7824, 12048, 19056, 27696];
    let gains = [0.40f32, 0.32, 0.25, 0.19, 0.13, 0.08];
    let mut rev = vec![[0.0f32; 2]; total_samples];
    for ((&dl, &dr), &g) in delays_l.iter().zip(delays_r.iter()).zip(gains.iter()) {
        for i in dl..total_samples {
            rev[i][0] += buf[i - dl][0] * g + buf[i - dl][1] * (g * 0.35);
        }
        for i in dr..total_samples {
            rev[i][1] += buf[i - dr][1] * g + buf[i - dr][0] * (g * 0.35);
        }
    }
    // Warm 1-pole lowpass damping on reverb tail
    let mut lp = [0.0f32; 2];
    let wet = 0.40f32;
    let mut peak = 1e-5f32;
    for i in 0..total_samples {
        lp[0] += 0.26 * (rev[i][0] - lp[0]);
        lp[1] += 0.26 * (rev[i][1] - lp[1]);
        buf[i][0] = buf[i][0] * (1.0 - wet * 0.32) + lp[0] * wet;
        buf[i][1] = buf[i][1] * (1.0 - wet * 0.32) + lp[1] * wet;
        peak = peak.max(buf[i][0].abs()).max(buf[i][1].abs());
    }

    // Soft tanh luxury master limiter -> 16-bit interleaved stereo PCM
    let mut pcm = Vec::with_capacity(total_samples * 2);
    let norm = if peak > 0.05 { 1.12 / peak } else { 1.0 };
    for s in buf {
        let l = (s[0] * norm).tanh() * 0.85;
        let r = (s[1] * norm).tanh() * 0.85;
        pcm.push((l.clamp(-1.0, 1.0) * 32767.0) as i16);
        pcm.push((r.clamp(-1.0, 1.0) * 32767.0) as i16);
    }
    pcm
}

/// Write standard 48kHz 16-bit stereo RIFF WAVE file.
pub fn write_wav(path: &Path, pcm_stereo: &[i16]) -> Result<(), String> {
    let data_bytes = (pcm_stereo.len() * 2) as u32;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut bw = BufWriter::new(f);
    bw.write_all(b"RIFF").map_err(|e| e.to_string())?;
    bw.write_all(&(36 + data_bytes).to_le_bytes()).map_err(|e| e.to_string())?;
    bw.write_all(b"WAVE").map_err(|e| e.to_string())?;
    bw.write_all(b"fmt ").map_err(|e| e.to_string())?;
    bw.write_all(&16u32.to_le_bytes()).map_err(|e| e.to_string())?;
    bw.write_all(&1u16.to_le_bytes()).map_err(|e| e.to_string())?; // PCM
    bw.write_all(&2u16.to_le_bytes()).map_err(|e| e.to_string())?; // stereo
    bw.write_all(&SAMPLE_RATE.to_le_bytes()).map_err(|e| e.to_string())?;
    bw.write_all(&(SAMPLE_RATE * 4).to_le_bytes()).map_err(|e| e.to_string())?; // byte rate
    bw.write_all(&4u16.to_le_bytes()).map_err(|e| e.to_string())?; // block align
    bw.write_all(&16u16.to_le_bytes()).map_err(|e| e.to_string())?; // bits/sample
    bw.write_all(b"data").map_err(|e| e.to_string())?;
    bw.write_all(&data_bytes.to_le_bytes()).map_err(|e| e.to_string())?;
    for &s in pcm_stereo {
        bw.write_all(&s.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    bw.flush().map_err(|e| e.to_string())
}
