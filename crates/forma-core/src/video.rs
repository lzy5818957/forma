//! Zero-dependency pure-Rust video mastering:
//! - Spec-compliant Baseline JPEG encoder (YCbCr 4:4:4, Annex K Huffman, fast separable 8x8 DCT)
//! - Native QuickTime `.mov` muxer (`jpeg` video track + `sowt` 48kHz 16-bit stereo LPCM audio track)
//! - Seamless `.mp4` (H.264 + AAC) output using macOS native `/usr/bin/avconvert` or `ffmpeg` if installed.

use crate::audio::SAMPLE_RATE;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

// ============================================================================
// Pure-Rust Baseline JPEG Encoder (ITU-T T.81, YCbCr 4:4:4)
// ============================================================================

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const STD_LUMA_QUANT: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

const STD_CHROMA_QUANT: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

// ITU-T T.81 Annex K standard Huffman tables
const DC_LUMA_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_LUMA_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const DC_CHROMA_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const DC_CHROMA_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const AC_LUMA_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d];
const AC_LUMA_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

const AC_CHROMA_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
const AC_CHROMA_VALS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

struct HuffTable {
    codes: [u16; 256],
    lens: [u8; 256],
}

impl HuffTable {
    fn build(bits: &[u8; 16], vals: &[u8]) -> Self {
        let mut codes = [0u16; 256];
        let mut lens = [0u8; 256];
        let mut code = 0u16;
        let mut vi = 0usize;
        for (len_idx, &count) in bits.iter().enumerate() {
            let blen = (len_idx + 1) as u8;
            for _ in 0..count {
                let sym = vals[vi] as usize;
                codes[sym] = code;
                lens[sym] = blen;
                code += 1;
                vi += 1;
            }
            code <<= 1;
        }
        Self { codes, lens }
    }
}

struct JpegBitWriter {
    out: Vec<u8>,
    buf: u32,
    bits: u8,
}

impl JpegBitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            buf: 0,
            bits: 0,
        }
    }
    #[inline]
    fn write_bits(&mut self, val: u16, n: u8) {
        if n == 0 {
            return;
        }
        self.buf = (self.buf << n) | ((val as u32) & ((1u32 << n) - 1));
        self.bits += n;
        while self.bits >= 8 {
            self.bits -= 8;
            let b = ((self.buf >> self.bits) & 0xFF) as u8;
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0x00); // JPEG marker byte stuffing
            }
        }
    }
    fn flush(&mut self) {
        if self.bits > 0 {
            let pad = 8 - self.bits;
            self.write_bits((1u16 << pad) - 1, pad);
        }
    }
}

fn scale_quant(base: &[u8; 64], quality: u8) -> [u8; 64] {
    let q = quality.clamp(1, 100) as i32;
    let scale = if q < 50 { 5000 / q } else { 200 - q * 2 };
    let mut out = [1u8; 64];
    for i in 0..64 {
        let v = ((base[i] as i32 * scale + 50) / 100).clamp(1, 255);
        out[i] = v as u8;
    }
    out
}

/// Exact 8-point 1D DCT-II via cosine table (clean, fast, zero external deps).
fn dct_8x8(block: &mut [f32; 64], cos_tbl: &[[f32; 8]; 8]) {
    let mut tmp = [0.0f32; 64];
    // Row DCT
    for r in 0..8 {
        let off = r * 8;
        for u in 0..8 {
            let mut s = 0.0f32;
            for x in 0..8 {
                s += block[off + x] * cos_tbl[x][u];
            }
            let cu = if u == 0 { 0.353_553_38 } else { 0.5 };
            tmp[off + u] = s * cu;
        }
    }
    // Col DCT
    for c in 0..8 {
        for v in 0..8 {
            let mut s = 0.0f32;
            for y in 0..8 {
                s += tmp[y * 8 + c] * cos_tbl[y][v];
            }
            let cv = if v == 0 { 0.353_553_38 } else { 0.5 };
            block[v * 8 + c] = s * cv;
        }
    }
}

#[inline]
fn encode_vlc(bw: &mut JpegBitWriter, val: i32) -> u8 {
    if val == 0 {
        return 0;
    }
    let abs_v = val.unsigned_abs();
    let nbits = (32 - abs_v.leading_zeros()) as u8;
    let bits = if val > 0 {
        val as u16
    } else {
        (val + (1 << nbits) - 1) as u16
    };
    bw.write_bits(bits, nbits);
    nbits
}

#[inline]
fn bit_cat(val: i32) -> u8 {
    if val == 0 {
        0
    } else {
        (32 - val.unsigned_abs().leading_zeros()) as u8
    }
}

fn encode_block(
    bw: &mut JpegBitWriter,
    block: &mut [f32; 64],
    cos_tbl: &[[f32; 8]; 8],
    quant_zz: &[u8; 64],
    dc_huff: &HuffTable,
    ac_huff: &HuffTable,
    prev_dc: &mut i32,
) {
    dct_8x8(block, cos_tbl);
    let mut q = [0i32; 64];
    for i in 0..64 {
        let v = block[ZIGZAG[i]] / (quant_zz[i] as f32);
        q[i] = v.round() as i32;
    }

    // DC coefficient
    let diff = q[0] - *prev_dc;
    *prev_dc = q[0];
    let cat = bit_cat(diff).min(11);
    bw.write_bits(dc_huff.codes[cat as usize], dc_huff.lens[cat as usize]);
    if cat > 0 {
        let _ = encode_vlc(bw, diff);
    }

    // AC coefficients
    let mut last_nz = 63usize;
    while last_nz > 0 && q[last_nz] == 0 {
        last_nz -= 1;
    }
    if last_nz == 0 {
        bw.write_bits(ac_huff.codes[0x00], ac_huff.lens[0x00]); // EOB
        return;
    }
    let mut i = 1usize;
    while i <= last_nz {
        let mut run = 0usize;
        while i <= last_nz && q[i] == 0 && run < 16 {
            run += 1;
            i += 1;
        }
        if run == 16 {
            bw.write_bits(ac_huff.codes[0xF0], ac_huff.lens[0xF0]); // ZRL
            continue;
        }
        let val = q[i];
        let c = bit_cat(val).min(10);
        let sym = ((run as u8) << 4) | c;
        bw.write_bits(ac_huff.codes[sym as usize], ac_huff.lens[sym as usize]);
        let _ = encode_vlc(bw, val);
        i += 1;
    }
    if last_nz < 63 {
        bw.write_bits(ac_huff.codes[0x00], ac_huff.lens[0x00]); // EOB
    }
}

/// Encode sRGB8 image (`w * h * 3`) to a spec-compliant Baseline JPEG byte buffer (YCbCr 4:4:4).
pub fn encode_jpeg_rgb(w: usize, h: usize, rgb: &[u8], quality: u8) -> Vec<u8> {
    let q_y_raw = scale_quant(&STD_LUMA_QUANT, quality);
    let q_c_raw = scale_quant(&STD_CHROMA_QUANT, quality);
    let mut q_y_zz = [1u8; 64];
    let mut q_c_zz = [1u8; 64];
    for i in 0..64 {
        q_y_zz[i] = q_y_raw[ZIGZAG[i]];
        q_c_zz[i] = q_c_raw[ZIGZAG[i]];
    }

    let dc_y = HuffTable::build(&DC_LUMA_BITS, &DC_LUMA_VALS);
    let dc_c = HuffTable::build(&DC_CHROMA_BITS, &DC_CHROMA_VALS);
    let ac_y = HuffTable::build(&AC_LUMA_BITS, &AC_LUMA_VALS);
    let ac_c = HuffTable::build(&AC_CHROMA_BITS, &AC_CHROMA_VALS);

    let mut cos_tbl = [[0.0f32; 8]; 8];
    for x in 0..8 {
        for u in 0..8 {
            cos_tbl[x][u] = (((2 * x + 1) * u) as f32 * std::f32::consts::PI / 16.0).cos();
        }
    }

    let mut out = Vec::with_capacity(w * h / 3 + 1024);
    // SOI
    out.extend_from_slice(&[0xFF, 0xD8]);
    // APP0 JFIF
    out.extend_from_slice(&[
        0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00,
        0x01, 0x00, 0x00,
    ]);
    // DQT (Luma=0, Chroma=1)
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    out.extend_from_slice(&q_y_zz);
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x01]);
    out.extend_from_slice(&q_c_zz);
    // SOF0 (Baseline DCT, 8-bit, 3 components 1x1 4:4:4)
    out.extend_from_slice(&[
        0xFF,
        0xC0,
        0x00,
        0x11,
        0x08,
        (h >> 8) as u8,
        (h & 0xFF) as u8,
        (w >> 8) as u8,
        (w & 0xFF) as u8,
        0x03,
        0x01,
        0x11,
        0x00,
        0x02,
        0x11,
        0x01,
        0x03,
        0x11,
        0x01,
    ]);
    // DHT helpers
    let write_dht = |buf: &mut Vec<u8>, tc_th: u8, bits: &[u8; 16], vals: &[u8]| {
        let len = (2 + 1 + 16 + vals.len()) as u16;
        buf.extend_from_slice(&[0xFF, 0xC4, (len >> 8) as u8, (len & 0xFF) as u8, tc_th]);
        buf.extend_from_slice(bits);
        buf.extend_from_slice(vals);
    };
    write_dht(&mut out, 0x00, &DC_LUMA_BITS, &DC_LUMA_VALS);
    write_dht(&mut out, 0x10, &AC_LUMA_BITS, &AC_LUMA_VALS);
    write_dht(&mut out, 0x01, &DC_CHROMA_BITS, &DC_CHROMA_VALS);
    write_dht(&mut out, 0x11, &AC_CHROMA_BITS, &AC_CHROMA_VALS);
    // SOS
    out.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3F, 0x00,
    ]);

    let mut bw = JpegBitWriter::new(w * h / 4);
    let mut prev_y = 0i32;
    let mut prev_cb = 0i32;
    let mut prev_cr = 0i32;
    let mut by_blk = [0.0f32; 64];
    let mut bcb_blk = [0.0f32; 64];
    let mut bcr_blk = [0.0f32; 64];

    for by in (0..h).step_by(8) {
        for bx in (0..w).step_by(8) {
            for dy in 0..8 {
                let sy = (by + dy).min(h - 1);
                for dx in 0..8 {
                    let sx = (bx + dx).min(w - 1);
                    let idx = (sy * w + sx) * 3;
                    let r = rgb[idx] as f32;
                    let g = rgb[idx + 1] as f32;
                    let b = rgb[idx + 2] as f32;
                    let bi = dy * 8 + dx;
                    by_blk[bi] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0;
                    bcb_blk[bi] = -0.168736 * r - 0.331264 * g + 0.5 * b;
                    bcr_blk[bi] = 0.5 * r - 0.418688 * g - 0.081312 * b;
                }
            }
            encode_block(&mut bw, &mut by_blk, &cos_tbl, &q_y_zz, &dc_y, &ac_y, &mut prev_y);
            encode_block(&mut bw, &mut bcb_blk, &cos_tbl, &q_c_zz, &dc_c, &ac_c, &mut prev_cb);
            encode_block(&mut bw, &mut bcr_blk, &cos_tbl, &q_c_zz, &dc_c, &ac_c, &mut prev_cr);
        }
    }
    bw.flush();
    out.extend_from_slice(&bw.out);
    // EOI
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

// ============================================================================
// Pure-Rust QuickTime `.mov` Muxer (`jpeg` video + `sowt` 48kHz Stereo LPCM)
// ============================================================================

fn atom(tag: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let sz = (8 + payload.len()) as u32;
    let mut out = Vec::with_capacity(sz as usize);
    out.extend_from_slice(&sz.to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    out
}

fn full_atom(tag: &[u8; 4], version: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(4 + payload.len());
    body.push(version);
    body.push(((flags >> 16) & 0xFF) as u8);
    body.push(((flags >> 8) & 0xFF) as u8);
    body.push((flags & 0xFF) as u8);
    body.extend_from_slice(payload);
    atom(tag, &body)
}

fn identity_matrix() -> [u8; 36] {
    let mut m = [0u8; 36];
    m[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    m[16..20].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    m[32..36].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    m
}

/// Write a native QuickTime `.mov` containing Motion-JPEG video frames + optional 48kHz 16-bit stereo LPCM audio.
/// Zero external libraries — directly playable in QuickTime, Finder, VLC, Premiere, DaVinci, iMovie.
pub fn write_quicktime_mov(
    path: &Path,
    width: u16,
    height: u16,
    fps: u32,
    jpeg_frames: &[Vec<u8>],
    audio_pcm_stereo: Option<&[i16]>,
) -> Result<(), String> {
    if jpeg_frames.is_empty() {
        return Err("cannot write video with 0 frames".into());
    }
    let fps = fps.max(1);
    let video_timescale = fps * 100;
    let sample_dur = 100u32;
    let n_frames = jpeg_frames.len() as u32;
    let video_dur = n_frames * sample_dur;

    // 1. ftyp atom (20 bytes)
    let mut ftyp_body = Vec::new();
    ftyp_body.extend_from_slice(b"qt  ");
    ftyp_body.extend_from_slice(&0x2005_0300u32.to_be_bytes());
    ftyp_body.extend_from_slice(b"qt  ");
    let ftyp = atom(b"ftyp", &ftyp_body);

    // 2. Layout mdat offsets (ftyp.len() + 8-byte mdat header)
    let mdat_header_off = ftyp.len() as u64;
    let mut cur_off = mdat_header_off + 8;
    let mut frame_offsets = Vec::with_capacity(jpeg_frames.len());
    let mut frame_sizes = Vec::with_capacity(jpeg_frames.len());
    let mut mdat_payload_len: usize = 0;
    for jf in jpeg_frames {
        frame_offsets.push(cur_off as u32);
        frame_sizes.push(jf.len() as u32);
        cur_off += jf.len() as u64;
        mdat_payload_len += jf.len();
    }
    let audio_offset = cur_off as u32;
    let audio_bytes_len = audio_pcm_stereo.map_or(0, |pcm| pcm.len() * 2);
    mdat_payload_len += audio_bytes_len;

    // 3. Build mvhd
    let mut mvhd_b = Vec::new();
    mvhd_b.extend_from_slice(&0u32.to_be_bytes()); // creation
    mvhd_b.extend_from_slice(&0u32.to_be_bytes()); // mod
    mvhd_b.extend_from_slice(&video_timescale.to_be_bytes());
    mvhd_b.extend_from_slice(&video_dur.to_be_bytes());
    mvhd_b.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate 1.0
    mvhd_b.extend_from_slice(&0x0100u16.to_be_bytes()); // volume 1.0
    mvhd_b.extend_from_slice(&[0u8; 10]); // reserved
    mvhd_b.extend_from_slice(&identity_matrix());
    mvhd_b.extend_from_slice(&[0u8; 24]); // pre_defined
    let next_track_id = if audio_bytes_len > 0 { 3u32 } else { 2u32 };
    mvhd_b.extend_from_slice(&next_track_id.to_be_bytes());
    let mvhd = full_atom(b"mvhd", 0, 0, &mvhd_b);

    // 4. Build Video Track (`jpeg`)
    let mut tkhd_v = Vec::new();
    tkhd_v.extend_from_slice(&0u32.to_be_bytes());
    tkhd_v.extend_from_slice(&0u32.to_be_bytes());
    tkhd_v.extend_from_slice(&1u32.to_be_bytes()); // track_id
    tkhd_v.extend_from_slice(&0u32.to_be_bytes());
    tkhd_v.extend_from_slice(&video_dur.to_be_bytes());
    tkhd_v.extend_from_slice(&[0u8; 8]);
    tkhd_v.extend_from_slice(&0u16.to_be_bytes()); // layer
    tkhd_v.extend_from_slice(&0u16.to_be_bytes()); // alt group
    tkhd_v.extend_from_slice(&0u16.to_be_bytes()); // volume
    tkhd_v.extend_from_slice(&0u16.to_be_bytes());
    tkhd_v.extend_from_slice(&identity_matrix());
    tkhd_v.extend_from_slice(&((width as u32) << 16).to_be_bytes());
    tkhd_v.extend_from_slice(&((height as u32) << 16).to_be_bytes());
    let tkhd_v_atom = full_atom(b"tkhd", 0, 3, &tkhd_v);

    let mut mdhd_v = Vec::new();
    mdhd_v.extend_from_slice(&0u32.to_be_bytes());
    mdhd_v.extend_from_slice(&0u32.to_be_bytes());
    mdhd_v.extend_from_slice(&video_timescale.to_be_bytes());
    mdhd_v.extend_from_slice(&video_dur.to_be_bytes());
    mdhd_v.extend_from_slice(&0x55C4u16.to_be_bytes()); // und
    mdhd_v.extend_from_slice(&0u16.to_be_bytes());
    let mdhd_v_atom = full_atom(b"mdhd", 0, 0, &mdhd_v);

    let mut hdlr_v = Vec::new();
    hdlr_v.extend_from_slice(b"mhlr");
    hdlr_v.extend_from_slice(b"vide");
    hdlr_v.extend_from_slice(&[0u8; 12]);
    hdlr_v.extend_from_slice(b"\x05Video");
    let hdlr_v_atom = full_atom(b"hdlr", 0, 0, &hdlr_v);

    let vmhd = full_atom(b"vmhd", 0, 1, &[0u8; 8]);
    let dref = full_atom(b"dref", 0, 0, &[0, 0, 0, 1, 0, 0, 0, 12, b'a', b'l', b'i', b's', 0, 0, 0, 1]);
    let dinf = atom(b"dinf", &dref);

    // stsd for `jpeg` Photo-JPEG
    let mut jpeg_entry = Vec::new();
    jpeg_entry.extend_from_slice(&[0u8; 6]);
    jpeg_entry.extend_from_slice(&1u16.to_be_bytes()); // data ref idx
    jpeg_entry.extend_from_slice(&[0u8; 16]); // version/rev/vendor/quality
    jpeg_entry.extend_from_slice(&width.to_be_bytes());
    jpeg_entry.extend_from_slice(&height.to_be_bytes());
    jpeg_entry.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // 72 dpi
    jpeg_entry.extend_from_slice(&0x0048_0000u32.to_be_bytes());
    jpeg_entry.extend_from_slice(&0u32.to_be_bytes());
    jpeg_entry.extend_from_slice(&1u16.to_be_bytes()); // frame count
    let mut comp_name = [0u8; 32];
    comp_name[0] = 10;
    comp_name[1..11].copy_from_slice(b"Photo JPEG");
    jpeg_entry.extend_from_slice(&comp_name);
    jpeg_entry.extend_from_slice(&24u16.to_be_bytes()); // depth
    jpeg_entry.extend_from_slice(&(-1i16).to_be_bytes()); // colortable id
    let jpeg_atom = atom(b"jpeg", &jpeg_entry);
    let mut stsd_v_b = Vec::new();
    stsd_v_b.extend_from_slice(&1u32.to_be_bytes());
    stsd_v_b.extend_from_slice(&jpeg_atom);
    let stsd_v = full_atom(b"stsd", 0, 0, &stsd_v_b);

    let mut stts_v_b = Vec::new();
    stts_v_b.extend_from_slice(&1u32.to_be_bytes());
    stts_v_b.extend_from_slice(&n_frames.to_be_bytes());
    stts_v_b.extend_from_slice(&sample_dur.to_be_bytes());
    let stts_v = full_atom(b"stts", 0, 0, &stts_v_b);

    let mut stsc_v_b = Vec::new();
    stsc_v_b.extend_from_slice(&1u32.to_be_bytes());
    stsc_v_b.extend_from_slice(&1u32.to_be_bytes()); // first chunk
    stsc_v_b.extend_from_slice(&1u32.to_be_bytes()); // 1 sample per chunk
    stsc_v_b.extend_from_slice(&1u32.to_be_bytes()); // desc idx
    let stsc_v = full_atom(b"stsc", 0, 0, &stsc_v_b);

    let mut stsz_v_b = Vec::new();
    stsz_v_b.extend_from_slice(&0u32.to_be_bytes());
    stsz_v_b.extend_from_slice(&n_frames.to_be_bytes());
    for &s in &frame_sizes {
        stsz_v_b.extend_from_slice(&s.to_be_bytes());
    }
    let stsz_v = full_atom(b"stsz", 0, 0, &stsz_v_b);

    let mut stco_v_b = Vec::new();
    stco_v_b.extend_from_slice(&n_frames.to_be_bytes());
    for &o in &frame_offsets {
        stco_v_b.extend_from_slice(&o.to_be_bytes());
    }
    let stco_v = full_atom(b"stco", 0, 0, &stco_v_b);

    let mut stbl_v_b = Vec::new();
    stbl_v_b.extend_from_slice(&stsd_v);
    stbl_v_b.extend_from_slice(&stts_v);
    stbl_v_b.extend_from_slice(&stsc_v);
    stbl_v_b.extend_from_slice(&stsz_v);
    stbl_v_b.extend_from_slice(&stco_v);
    let stbl_v = atom(b"stbl", &stbl_v_b);

    let mut minf_v_b = Vec::new();
    minf_v_b.extend_from_slice(&vmhd);
    minf_v_b.extend_from_slice(&dinf);
    minf_v_b.extend_from_slice(&stbl_v);
    let minf_v = atom(b"minf", &minf_v_b);

    let mut mdia_v_b = Vec::new();
    mdia_v_b.extend_from_slice(&mdhd_v_atom);
    mdia_v_b.extend_from_slice(&hdlr_v_atom);
    mdia_v_b.extend_from_slice(&minf_v);
    let mdia_v = atom(b"mdia", &mdia_v_b);

    let mut trak_v_b = Vec::new();
    trak_v_b.extend_from_slice(&tkhd_v_atom);
    trak_v_b.extend_from_slice(&mdia_v);
    let trak_v = atom(b"trak", &trak_v_b);

    // 5. Optional Audio Track (`sowt` 48kHz 16-bit Little-Endian Stereo LPCM)
    let mut moov_b = Vec::new();
    moov_b.extend_from_slice(&mvhd);
    moov_b.extend_from_slice(&trak_v);

    if let Some(pcm) = audio_pcm_stereo {
        let n_audio_samples = (pcm.len() / 2) as u32;
        if n_audio_samples > 0 {
            let mut tkhd_a = Vec::new();
            tkhd_a.extend_from_slice(&0u32.to_be_bytes());
            tkhd_a.extend_from_slice(&0u32.to_be_bytes());
            tkhd_a.extend_from_slice(&2u32.to_be_bytes());
            tkhd_a.extend_from_slice(&0u32.to_be_bytes());
            tkhd_a.extend_from_slice(&video_dur.to_be_bytes());
            tkhd_a.extend_from_slice(&[0u8; 8]);
            tkhd_a.extend_from_slice(&0u16.to_be_bytes());
            tkhd_a.extend_from_slice(&0u16.to_be_bytes());
            tkhd_a.extend_from_slice(&0x0100u16.to_be_bytes()); // volume 1.0
            tkhd_a.extend_from_slice(&0u16.to_be_bytes());
            tkhd_a.extend_from_slice(&identity_matrix());
            tkhd_a.extend_from_slice(&0u32.to_be_bytes());
            tkhd_a.extend_from_slice(&0u32.to_be_bytes());
            let tkhd_a_atom = full_atom(b"tkhd", 0, 3, &tkhd_a);

            let mut mdhd_a = Vec::new();
            mdhd_a.extend_from_slice(&0u32.to_be_bytes());
            mdhd_a.extend_from_slice(&0u32.to_be_bytes());
            mdhd_a.extend_from_slice(&SAMPLE_RATE.to_be_bytes());
            mdhd_a.extend_from_slice(&n_audio_samples.to_be_bytes());
            mdhd_a.extend_from_slice(&0x55C4u16.to_be_bytes());
            mdhd_a.extend_from_slice(&0u16.to_be_bytes());
            let mdhd_a_atom = full_atom(b"mdhd", 0, 0, &mdhd_a);

            let mut hdlr_a = Vec::new();
            hdlr_a.extend_from_slice(b"mhlr");
            hdlr_a.extend_from_slice(b"soun");
            hdlr_a.extend_from_slice(&[0u8; 12]);
            hdlr_a.extend_from_slice(b"\x05Sound");
            let hdlr_a_atom = full_atom(b"hdlr", 0, 0, &hdlr_a);

            let smhd = full_atom(b"smhd", 0, 0, &[0u8; 4]);

            // stsd `sowt` (16-bit LE signed stereo LPCM)
            let mut sowt = Vec::new();
            sowt.extend_from_slice(&[0u8; 6]);
            sowt.extend_from_slice(&1u16.to_be_bytes()); // data ref
            sowt.extend_from_slice(&0u16.to_be_bytes()); // version 0
            sowt.extend_from_slice(&0u16.to_be_bytes());
            sowt.extend_from_slice(&0u32.to_be_bytes());
            sowt.extend_from_slice(&2u16.to_be_bytes()); // 2 channels
            sowt.extend_from_slice(&16u16.to_be_bytes()); // 16-bit
            sowt.extend_from_slice(&0u16.to_be_bytes());
            sowt.extend_from_slice(&0u16.to_be_bytes());
            sowt.extend_from_slice(&(SAMPLE_RATE << 16).to_be_bytes()); // 48000.0 fixed 16.16
            let sowt_atom = atom(b"sowt", &sowt);
            let mut stsd_a_b = Vec::new();
            stsd_a_b.extend_from_slice(&1u32.to_be_bytes());
            stsd_a_b.extend_from_slice(&sowt_atom);
            let stsd_a = full_atom(b"stsd", 0, 0, &stsd_a_b);

            let mut stts_a_b = Vec::new();
            stts_a_b.extend_from_slice(&1u32.to_be_bytes());
            stts_a_b.extend_from_slice(&n_audio_samples.to_be_bytes());
            stts_a_b.extend_from_slice(&1u32.to_be_bytes());
            let stts_a = full_atom(b"stts", 0, 0, &stts_a_b);

            let mut stsc_a_b = Vec::new();
            stsc_a_b.extend_from_slice(&1u32.to_be_bytes());
            stsc_a_b.extend_from_slice(&1u32.to_be_bytes());
            stsc_a_b.extend_from_slice(&n_audio_samples.to_be_bytes());
            stsc_a_b.extend_from_slice(&1u32.to_be_bytes());
            let stsc_a = full_atom(b"stsc", 0, 0, &stsc_a_b);

            let mut stsz_a_b = Vec::new();
            stsz_a_b.extend_from_slice(&4u32.to_be_bytes()); // 4 bytes per stereo 16-bit frame
            stsz_a_b.extend_from_slice(&n_audio_samples.to_be_bytes());
            let stsz_a = full_atom(b"stsz", 0, 0, &stsz_a_b);

            let mut stco_a_b = Vec::new();
            stco_a_b.extend_from_slice(&1u32.to_be_bytes());
            stco_a_b.extend_from_slice(&audio_offset.to_be_bytes());
            let stco_a = full_atom(b"stco", 0, 0, &stco_a_b);

            let mut stbl_a_b = Vec::new();
            stbl_a_b.extend_from_slice(&stsd_a);
            stbl_a_b.extend_from_slice(&stts_a);
            stbl_a_b.extend_from_slice(&stsc_a);
            stbl_a_b.extend_from_slice(&stsz_a);
            stbl_a_b.extend_from_slice(&stco_a);
            let stbl_a = atom(b"stbl", &stbl_a_b);

            let mut minf_a_b = Vec::new();
            minf_a_b.extend_from_slice(&smhd);
            minf_a_b.extend_from_slice(&dinf);
            minf_a_b.extend_from_slice(&stbl_a);
            let minf_a = atom(b"minf", &minf_a_b);

            let mut mdia_a_b = Vec::new();
            mdia_a_b.extend_from_slice(&mdhd_a_atom);
            mdia_a_b.extend_from_slice(&hdlr_a_atom);
            mdia_a_b.extend_from_slice(&minf_a);
            let mdia_a = atom(b"mdia", &mdia_a_b);

            let mut trak_a_b = Vec::new();
            trak_a_b.extend_from_slice(&tkhd_a_atom);
            trak_a_b.extend_from_slice(&mdia_a);
            moov_b.extend_from_slice(&atom(b"trak", &trak_a_b));
        }
    }
    let moov = atom(b"moov", &moov_b);

    // 6. Stream ftyp + mdat + moov cleanly to disk
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut bw = BufWriter::new(f);
    bw.write_all(&ftyp).map_err(|e| e.to_string())?;
    let mdat_sz = (8 + mdat_payload_len) as u32;
    bw.write_all(&mdat_sz.to_be_bytes()).map_err(|e| e.to_string())?;
    bw.write_all(b"mdat").map_err(|e| e.to_string())?;
    for jf in jpeg_frames {
        bw.write_all(jf).map_err(|e| e.to_string())?;
    }
    if let Some(pcm) = audio_pcm_stereo {
        for &s in pcm {
            bw.write_all(&s.to_le_bytes()).map_err(|e| e.to_string())?;
        }
    }
    bw.write_all(&moov).map_err(|e| e.to_string())?;
    bw.flush().map_err(|e| e.to_string())
}

/// Write either a pure-Rust `.mov` directly OR a hardware-encoded H.264/AAC `.mp4`
/// (using macOS built-in `/usr/bin/avconvert` or `ffmpeg` if available on Linux/Windows).
pub fn write_video(
    path: &Path,
    width: u16,
    height: u16,
    fps: u32,
    jpeg_frames: &[Vec<u8>],
    audio_pcm_stereo: Option<&[i16]>,
) -> Result<String, String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("mov")
        .to_lowercase();

    if ext == "mov" {
        write_quicktime_mov(path, width, height, fps, jpeg_frames, audio_pcm_stereo)?;
        return Ok("pure-Rust QuickTime MOV (Motion-JPEG + 48kHz LPCM)".into());
    }

    if ext == "mp4" {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let tmp_mov = path.with_extension("forma_tmp.mov");
            write_quicktime_mov(&tmp_mov, width, height, fps, jpeg_frames, audio_pcm_stereo)?;

            // Try macOS built-in hardware VideoToolbox `avconvert` first (zero external installs!)
            if Path::new("/usr/bin/avconvert").exists() {
                let _ = std::fs::remove_file(path);
                let status = std::process::Command::new("/usr/bin/avconvert")
                    .args([
                        "--preset",
                        "PresetHighestQuality",
                        "--source",
                        &tmp_mov.to_string_lossy(),
                        "--output",
                        &path.to_string_lossy(),
                        "--replace",
                    ])
                    .output();
                if let Ok(out) = status {
                    if out.status.success() && path.exists() {
                        let _ = std::fs::remove_file(&tmp_mov);
                        return Ok("H.264 + AAC MP4 (pure-Rust MOV -> macOS VideoToolbox avconvert)".into());
                    }
                }
            }

            // Fallback: system `ffmpeg` if available
            if let Ok(out) = std::process::Command::new("ffmpeg")
                .args([
                    "-y",
                    "-i",
                    &tmp_mov.to_string_lossy(),
                    "-c:v",
                    "libx264",
                    "-crf",
                    "16",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "256k",
                    &path.to_string_lossy(),
                ])
                .output()
            {
                if out.status.success() && path.exists() {
                    let _ = std::fs::remove_file(&tmp_mov);
                    return Ok("H.264 + AAC MP4 (pure-Rust MOV -> ffmpeg)".into());
                }
            }

            // Final zero-dependency fallback: rename MOV so user still gets a playable video!
            let fallback_mov = path.with_extension("mov");
            let _ = std::fs::rename(&tmp_mov, &fallback_mov);
            return Err(format!(
                "no H.264 transcoder (`avconvert`/`ffmpeg`) found; wrote zero-dep playable QuickTime video to {}",
                fallback_mov.display()
            ));
        }
    }

    Err(format!("unsupported video extension '.{ext}' (use '.mp4' or '.mov')"))
}
