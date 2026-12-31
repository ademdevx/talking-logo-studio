// =====================================================================================
//  Talking Logo Studio — in ONE Rust file
// =====================================================================================
//
//  Record → clean your voice (cheap mic → professional) → edit (Audacity-style) →
//  animate the talking <A> mascot → export video. Plus a LIVE enhancement mode that
//  cleans your microphone in real time and exposes it as a virtual microphone
//  ("talking_logo_mic") that other software (Discord, OBS, Zoom, games…) can use.
//
//  This is a ground-up Rust rewrite of the original Python app (audio_fx.py,
//  clean_voice.py, talking_logo.py, audio_panel.py, talking_logo_gui.py, theme.py).
//  Everything the Python version did with ffmpeg filter graphs is now done natively
//  in Rust (faster, no subprocess per effect, works as a live stream processor):
//
//    * RNNoise AI noise removal — the original neural network (models "sh"/"bd")
//      re-implemented sample-for-sample from the ffmpeg arnndn reference, with the
//      model weights embedded in this file. Works offline AND live.
//    * True voice-cleanup chain: DC removal → gentle de-click → 80 Hz high-pass →
//      automatic 50/60 Hz hum notches → AI (or classic FFT) noise removal →
//      de-esser → Clear-voice EQ → compressor → BS.1770 loudness to −16 LUFS →
//      look-ahead limiter. 48 kHz output option, exactly like the original.
//    * All Audacity-style effects (preview-before-apply, selection or whole file):
//      Enhance, AI NR, hum removal, de-click, de-clip, classic NR with noise
//      profile (selection / silent intro / quietest stretch), EQ presets, bass &
//      treble, de-esser, low cut, normalize (LUFS or peak), amplify, speed
//      (pitch-preserving), compress, gate, limit, reverse, fades.
//    * Non-destructive editing with 60-step undo/redo, clipboard copy/paste/insert,
//      waveform + spectrogram timeline with zoom, mood-change blocks on the timeline.
//    * Mascot animation (same 12 moods, same look) rendered natively — no Python,
//      no cairosvg. Video export pipes raw frames straight into ffmpeg:
//      transparent VP9 WebM and/or MP4 with background + AAC audio.
//    * Projects (.tlproj JSON, compatible with the Python app's files) and
//      settings in ~/.config/talking-logo/settings.json.
//    * Live enhancement: pick your mic, toggle it on, and every other app can
//      record from the cleaned virtual microphone. Includes auto-level, hum
//      removal and a level meter.
//
//  Requirements at runtime: ffmpeg/ffprobe on PATH (or $TLS_FFMPEG / $TLS_FFPROBE),
//  and for the virtual microphone: PipeWire/PulseAudio tools (pactl + paplay).
//
//  ----------------------------------------------------------------------------------
//  BUILD — this file is the whole program. It needs a tiny Cargo manifest because
//  a GUI + audio I/O need two libraries. Create a folder with:
//
//      Cargo.toml            src/main.rs  (= this file)
//
//  Cargo.toml:
//      [package]
//      name = "talking-logo-studio"
//      version = "1.0.0"
//      edition = "2021"
//
//      [[bin]]
//      name = "talking-logo-studio"
//      path = "src/main.rs"
//
//      [dependencies]
//      eframe = { version = "0.38", default-features = false,
//                 features = ["glow", "x11", "default_fonts", "clipboard"] }
//      cpal = "0.18"
//
//      [profile.dev]
//      debug = 0
//
//      [profile.release]
//      opt-level = 3
//
//  then:  cargo build --release        (Linux: needs ALSA dev headers, e.g.
//  `sudo pacman -S alsa-lib` on Arch / `sudo apt install libasound2-dev` on Debian)
//
//  RUN:   ./talking-logo-studio [audio-file.wav | project.tlproj]
//         ./talking-logo-studio clean input.wav -o out.wav --strength strong
//         ./talking-logo-studio render --mood happy --audio voice.wav
//  ----------------------------------------------------------------------------------
//
//  Keyboard shortcuts: Space play/stop · R record · M add mood change · Delete
//  remove mood change / cut selection · ←/→ ±1 s (Shift ±5 s) · Home/End ·
//  I/O set part-to-use in/out · +/− zoom · 0 fit · Esc clear selection / cancel
//  preview · F1 help · Ctrl+Z/Y undo/redo · Ctrl+X/C/V cut/copy/paste ·
//  Ctrl+A select all · Ctrl+O open · Ctrl+Shift+O open project · Ctrl+S save
//  project · Ctrl+E export video · Enter apply preview · Shift+Space play selection
// =====================================================================================

#![allow(dead_code)]
#![allow(unused_variables)]
#![allow(unused_mut)]
#![allow(unused_imports)]

use eframe::egui;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample};
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

// =====================================================================================
//  Theme — dark purple palette
// =====================================================================================

const COL_BG: egui::Color32 = egui::Color32::from_rgb(0x15, 0x0e, 0x20); // window background
const COL_CARD: egui::Color32 = egui::Color32::from_rgb(0x20, 0x16, 0x33); // card background
const COL_PANEL: egui::Color32 = egui::Color32::from_rgb(0x2a, 0x1d, 0x45); // inputs / buttons
const COL_PANEL_HOV: egui::Color32 = egui::Color32::from_rgb(0x37, 0x27, 0x5c);
const COL_LINE: egui::Color32 = egui::Color32::from_rgb(0x3f, 0x2c, 0x63); // borders
const COL_FG: egui::Color32 = egui::Color32::from_rgb(0xf2, 0xeb, 0xfc); // main text
const COL_DIM: egui::Color32 = egui::Color32::from_rgb(0xab, 0x9a, 0xc9); // dimmed text
const COL_FAINT: egui::Color32 = egui::Color32::from_rgb(0x7e, 0x6f, 0x9e); // hints
const COL_ACC: egui::Color32 = egui::Color32::from_rgb(0xa6, 0x78, 0xff); // violet accent
const COL_ACC_H: egui::Color32 = egui::Color32::from_rgb(0xc4, 0xa3, 0xff);
const COL_ACC_DARK: egui::Color32 = egui::Color32::from_rgb(0x1c, 0x10, 0x30); // text on accent
const COL_RED: egui::Color32 = egui::Color32::from_rgb(0xff, 0x5d, 0x7d); // record / playhead
const COL_WAVE: egui::Color32 = egui::Color32::from_rgb(0x9d, 0x7b, 0xff); // waveform
const COL_SEL: egui::Color32 = egui::Color32::from_rgb(0x5b, 0x8d, 0xef); // selection tint
const COL_CHK_A: egui::Color32 = egui::Color32::from_rgb(0x27, 0x1c, 0x3f); // checkerboard (transparent preview)
const COL_CHK_B: egui::Color32 = egui::Color32::from_rgb(0x1d, 0x15, 0x30);

fn col_rgb(c: egui::Color32) -> (f32, f32, f32) {
    (c.r() as f32 / 255.0, c.g() as f32 / 255.0, c.b() as f32 / 255.0)
}
fn hex_to_rgb(h: &str) -> Option<(u8, u8, u8)> {
    let h = h.trim().strip_prefix('#')?;
    if h.len() != 6 { return None; }
    let v = u32::from_str_radix(h, 16).ok()?;
    Some((((v >> 16) & 255) as u8, ((v >> 8) & 255) as u8, (v & 255) as u8))
}
fn rgb_to_hex(r: f32, g: f32, b: f32) -> String {
    format!("#{:02x}{:02x}{:02x}",
        r.round().clamp(0.0, 255.0) as u8,
        g.round().clamp(0.0, 255.0) as u8,
        b.round().clamp(0.0, 255.0) as u8)
}
fn col32_hex(h: &str) -> egui::Color32 {
    match hex_to_rgb(h) {
        Some((r, g, b)) => egui::Color32::from_rgb(r, g, b),
        None => egui::Color32::WHITE,
    }
}
/// Blend `fg` over `bg` by alpha a (like the Python app's mix()).
fn mix_col(fg: egui::Color32, bg: egui::Color32, a: f32) -> egui::Color32 {
    let (fr, fg_, fb) = col_rgb(fg);
    let (br, bg_, bb) = col_rgb(bg);
    egui::Color32::from_rgb(
        ((br + (fr - br) * a) * 255.0).round() as u8,
        ((bg_ + (fg_ - bg_) * a) * 255.0).round() as u8,
        ((bb + (fb - bb) * a) * 255.0).round() as u8,
    )
}
fn fmt_t(t: f32) -> String {
    let t = t.max(0.0);
    format!("{}:{:04.1}", (t / 60.0) as i64, t % 60.0)
}
fn db_to_lin(db: f32) -> f32 { 10f32.powf(db / 20.0) }
fn lin_to_db(x: f32) -> f32 { 20.0 * x.log10() }
fn clamp_db(db: f32, lo: f32, hi: f32) -> f32 { db.max(lo).min(hi) }

/// Percentile with linear interpolation (numpy default).
fn percentile(sorted: &[f32], p: f32) -> f32 {
    if sorted.is_empty() { return 0.0; }
    if sorted.len() == 1 { return sorted[0]; }
    let rank = (p / 100.0) * (sorted.len() - 1) as f32;
    let lo = rank.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let fr = rank - lo as f32;
    sorted[lo] * (1.0 - fr) + sorted[hi] * fr
}
fn percentile_of(mut v: Vec<f32>, p: f32) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    percentile(&v, p)
}
fn rms_of(x: &[f32]) -> f32 {
    if x.is_empty() { return 0.0; }
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
}
fn peak_of(x: &[f32]) -> f32 { x.iter().fold(0.0f32, |m, v| m.max(v.abs())) }

// =====================================================================================
//  ffmpeg / ffprobe discovery
// =====================================================================================

fn ffmpeg_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("TLS_FFMPEG") { let p = PathBuf::from(p); if p.exists() { return Some(p); } }
    find_on_path("ffmpeg")
        .or_else(|| exe_sibling("ffmpeg"))
}
fn ffprobe_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("TLS_FFPROBE") { let p = PathBuf::from(p); if p.exists() { return Some(p); } }
    find_on_path("ffprobe")
        .or_else(|| exe_sibling("ffprobe"))
        .or_else(|| ffmpeg_path().map(|p| p.with_file_name("ffprobe")))
}
fn exe_sibling(name: &str) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?.to_path_buf();
    let cand = dir.join(name);
    if cand.exists() { Some(cand) } else { None }
}
fn find_on_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(name);
        if cand.is_file() { return Some(cand); }
    }
    None
}
fn run_capture(prog: &Path, args: &[&str]) -> Result<Vec<u8>, String> {
    let out = Command::new(prog).args(args).output()
        .map_err(|e| format!("Could not run {}: {e}", prog.display()))?;
    if out.status.success() {
        Ok(out.stdout)
    } else {
        Err(format!("{} failed: {}", prog.display(), String::from_utf8_lossy(&out.stderr).chars().rev().take(600).collect::<String>().chars().rev().collect::<String>()))
    }
}

// =====================================================================================
//  SPSC ring buffer (f32) — for realtime audio threads, no allocation in callbacks
// =====================================================================================

struct RingWriter { buf: Arc<RingShared>, write: usize }
struct RingReader { buf: Arc<RingShared>, read: usize }
struct RingShared {
    data: Mutex<Vec<f32>>, // capacity fixed after creation; contents touched via raw index under lock-free protocol below
    cap: usize,
    write_pos: std::sync::atomic::AtomicUsize,
    read_pos: std::sync::atomic::AtomicUsize,
}
// Simpler safe design: one Mutex<VecDeque<f32>> is fine at these block sizes and
// avoids unsafe; contention is negligible (producer pushes <=10 ms blocks).
struct F32Queue { q: Mutex<VecDeque<f32>>, cap: usize }
impl F32Queue {
    fn new(cap: usize) -> Self { Self { q: Mutex::new(VecDeque::with_capacity(cap.min(1 << 20))), cap } }
    fn push_slice(&self, s: &[f32]) -> usize {
        let mut q = self.q.lock().unwrap();
        let can = self.cap.saturating_sub(q.len()).min(s.len());
        for &v in &s[..can] { q.push_back(v); }
        can
    }
    fn pop_into(&self, out: &mut [f32]) -> usize {
        let mut q = self.q.lock().unwrap();
        let n = out.len().min(q.len());
        for o in out.iter_mut().take(n) { *o = q.pop_front().unwrap_or(0.0); }
        n
    }
    fn len(&self) -> usize { self.q.lock().unwrap().len() }
    fn clear(&self) { self.q.lock().unwrap().clear(); }
}

// =====================================================================================
//  FFT — mixed-radix (2/3/5…) Cooley–Tukey, works for 960 (RNNoise), 2048, 512, …
// (planned scratch buffers are kept in the caller where it matters.)
// =====================================================================================

#[derive(Clone, Copy, Default)]
struct Cpx { re: f32, im: f32 }
impl Cpx {
    fn new(re: f32, im: f32) -> Self { Self { re, im } }
    fn mul(&self, o: Cpx) -> Cpx { Cpx { re: self.re * o.re - self.im * o.im, im: self.re * o.im + self.im * o.re } }
    fn add(&self, o: Cpx) -> Cpx { Cpx { re: self.re + o.re, im: self.im + o.im } }
    fn sub(&self, o: Cpx) -> Cpx { Cpx { re: self.re - o.re, im: self.im - o.im } }
    fn scale(&self, s: f32) -> Cpx { Cpx { re: self.re * s, im: self.im * s } }
    fn norm2(&self) -> f32 { self.re * self.re + self.im * self.im }
}

fn smallest_factor(mut n: usize) -> usize {
    if n % 2 == 0 { return 2; }
    let mut p = 3;
    while p * p <= n { if n % p == 0 { return p; } p += 2; }
    n
}

/// In-place-free FFT: reads `x` (strided by `stride`, length n), writes n values to `out`.
fn fft_rec(x: &[Cpx], x0: usize, stride: usize, out: &mut [Cpx], sign: f32) {
    let n = out.len();
    if n == 1 { out[0] = x[x0]; return; }
    if n == 0 { return; }
    let p = smallest_factor(n);
    let m = n / p;
    // p sub-transforms of size m into a scratch
    let mut subs: Vec<Cpx> = vec![Cpx::default(); n];
    for k in 0..p {
        fft_rec(x, x0 + k * stride, stride * p, &mut subs[k * m..(k + 1) * m], sign);
    }
    // combine: out[j + m*t] for t in 0..p uses DFT-p over subs[k][j] with twiddle
    for j in 0..m {
        for t in 0..p {
            let idx = j + m * t;
            let mut acc = Cpx::default();
            for k in 0..p {
                let ang = sign * 2.0 * std::f32::consts::PI * ((idx * k) % n) as f32 / n as f32;
                let (s, c) = ang.sin_cos();
                let w = Cpx::new(c, s);
                acc = acc.add(subs[k * m + j].mul(w));
            }
            out[idx] = acc;
        }
    }
}

fn fft(input: &[Cpx], inverse: bool) -> Vec<Cpx> {
    let n = input.len();
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut out = vec![Cpx::default(); n];
    if n == 0 { return out; }
    fft_rec(input, 0, 1, &mut out, sign);
    if inverse {
        let s = 1.0 / n as f32;
        for v in out.iter_mut() { *v = v.scale(s); }
    }
    out
}

/// Real-input FFT helper: windowed samples -> half spectrum (n/2+1 bins), unscaled forward.
fn rfft_half(samples: &[f32]) -> Vec<Cpx> {
    let n = samples.len();
    let inp: Vec<Cpx> = samples.iter().map(|&v| Cpx::new(v, 0.0)).collect();
    let mut full = fft(&inp, false);
    full.truncate(n / 2 + 1);
    full
}
fn irfft_half(half: &[Cpx], n: usize) -> Vec<f32> {
    let mut full = vec![Cpx::default(); n];
    for i in 0..half.len().min(n) { full[i] = half[i]; }
    for i in half.len()..n {
        full[i] = Cpx::new(half[n - i].re, -half[n - i].im);
    }
    let t = fft(&full, true);
    t.iter().map(|c| c.re).collect()
}

fn hann_window(n: usize) -> Vec<f32> {
    (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (n - 1).max(1) as f32).cos()).collect()
}

// =====================================================================================
//  AudioBuffer — the one in-memory audio representation (planar f32)
// =====================================================================================

#[derive(Clone)]
struct AudioBuffer {
    sr: u32,
    channels: Vec<Vec<f32>>, // 1 = mono, 2 = stereo (more kept if the file has them)
}
impl AudioBuffer {
    fn new(sr: u32, channels: Vec<Vec<f32>>) -> Self { Self { sr, channels } }
    fn frames(&self) -> usize { self.channels.first().map(|c| c.len()).unwrap_or(0) }
    fn seconds(&self) -> f32 { self.frames() as f32 / self.sr.max(1) as f32 }
    fn nch(&self) -> usize { self.channels.len().max(1) }
    fn is_mono(&self) -> bool { self.channels.len() <= 1 }
    fn mono_mix(&self) -> Vec<f32> {
        if self.channels.len() == 1 { return self.channels[0].clone(); }
        let n = self.frames();
        let mut out = vec![0.0f32; n];
        let inv = 1.0 / self.channels.len() as f32;
        for ch in &self.channels {
            for i in 0..n.min(ch.len()) { out[i] += ch[i] * inv; }
        }
        out
    }
    fn slice(&self, a_s: f32, b_s: f32) -> AudioBuffer {
        let a = ((a_s.max(0.0) * self.sr as f32) as usize).min(self.frames());
        let b = ((b_s.max(0.0) * self.sr as f32) as usize).min(self.frames()).max(a);
        AudioBuffer { sr: self.sr, channels: self.channels.iter().map(|c| c[a..b].to_vec()).collect() }
    }
    fn concat(&self, other: &AudioBuffer) -> AudioBuffer {
        let other2;
        let other = if other.sr == self.sr && other.nch() == self.nch() {
            other
        } else {
            other2 = other.resampled_to(self.sr, self.nch());
            &other2
        };
        let mut chans: Vec<Vec<f32>> = Vec::with_capacity(self.nch());
        for i in 0..self.nch() {
            let mut v = self.channels.get(i).cloned().unwrap_or_else(|| self.channels[0].clone());
            if let Some(oc) = other.channels.get(i) { v.extend_from_slice(oc); }
            chans.push(v);
        }
        AudioBuffer { sr: self.sr, channels: chans }
    }
    fn resampled_to(&self, sr: u32, nch: usize) -> AudioBuffer {
        let mut chans = Vec::with_capacity(nch);
        for i in 0..nch {
            let src = if i < self.channels.len() { &self.channels[i] } else { &self.channels[self.channels.len() - 1] };
            chans.push(resample_sinc(src, self.sr, sr));
        }
        AudioBuffer { sr, channels: chans }
    }
    fn silence(sr: u32, nch: usize, secs: f32) -> AudioBuffer {
        let n = (secs * sr as f32).round() as usize;
        AudioBuffer { sr, channels: vec![vec![0.0; n]; nch] }
    }
    fn with_gain_db(&self, db: f32) -> AudioBuffer {
        let g = db_to_lin(db);
        AudioBuffer { sr: self.sr, channels: self.channels.iter().map(|c| c.iter().map(|v| v * g).collect()).collect() }
    }
    fn peak(&self) -> f32 { self.channels.iter().map(|c| peak_of(c)).fold(0.0f32, f32::max) }
    fn dc(&self) -> f32 { let m = self.mono_mix(); if m.is_empty() { 0.0 } else { m.iter().sum::<f32>() / m.len() as f32 } }
}

// =====================================================================================
//  Biquads (RBJ cookbook) — the building blocks for EQ / HPF / hum notches / de-esser
// =====================================================================================

#[derive(Clone, Copy)]
struct Coeffs { b0: f32, b1: f32, b2: f32, a1: f32, a2: f32 }
impl Coeffs {
    fn norm(b0: f32, b1: f32, b2: f32, a0: f32, a1: f32, a2: f32) -> Self {
        Self { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 }
    }
    fn highpass(fc: f32, sr: f32, q: f32) -> Self {
        let w = 2.0 * std::f32::consts::PI * (fc / sr).min(0.49);
        let (s, c) = w.sin_cos();
        let a = s / (2.0 * q);
        Self::norm((1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0, 1.0 + a, -2.0 * c, 1.0 - a)
    }
    fn lowpass(fc: f32, sr: f32, q: f32) -> Self {
        let w = 2.0 * std::f32::consts::PI * (fc / sr).min(0.49);
        let (s, c) = w.sin_cos();
        let a = s / (2.0 * q);
        Self::norm((1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0, 1.0 + a, -2.0 * c, 1.0 - a)
    }
    fn peaking(fc: f32, sr: f32, q: f32, db: f32) -> Self {
        let w = 2.0 * std::f32::consts::PI * (fc / sr).min(0.49);
        let (s, c) = w.sin_cos();
        let a = s / (2.0 * q);
        let big_a = db_to_lin(db).powf(0.5); // 10^(db/40)
        Self::norm(1.0 + a * big_a, -2.0 * c, 1.0 - a * big_a, 1.0 + a / big_a, -2.0 * c, 1.0 - a / big_a)
    }
    fn lowshelf(fc: f32, sr: f32, db: f32) -> Self {
        let w = 2.0 * std::f32::consts::PI * (fc / sr).min(0.49);
        let (s, c) = w.sin_cos();
        let big_a = db_to_lin(db).powf(0.5);
        let alpha = s / 2.0 * (2.0f32).sqrt(); // shelf slope S=1
        Self::norm(
            big_a * ((big_a + 1.0) - (big_a - 1.0) * c + 2.0 * alpha * big_a.sqrt()),
            2.0 * big_a * ((big_a - 1.0) - (big_a + 1.0) * c),
            big_a * ((big_a + 1.0) - (big_a - 1.0) * c - 2.0 * alpha * big_a.sqrt()),
            (big_a + 1.0) + (big_a - 1.0) * c + 2.0 * alpha * big_a.sqrt(),
            -2.0 * ((big_a - 1.0) - (big_a + 1.0) * c),
            (big_a + 1.0) + (big_a - 1.0) * c - 2.0 * alpha * big_a.sqrt())
    }
    fn highshelf(fc: f32, sr: f32, db: f32) -> Self {
        let w = 2.0 * std::f32::consts::PI * (fc / sr).min(0.49);
        let (s, c) = w.sin_cos();
        let big_a = db_to_lin(db).powf(0.5);
        let alpha = s / 2.0 * (2.0f32).sqrt();
        Self::norm(big_a * ((big_a + 1.0) + (big_a - 1.0) * c + 2.0 * alpha * big_a.sqrt()),
            -2.0 * big_a * ((big_a - 1.0) + (big_a + 1.0) * c),
            big_a * ((big_a + 1.0) + (big_a - 1.0) * c - 2.0 * alpha * big_a.sqrt()),
            (big_a + 1.0) - (big_a - 1.0) * c + 2.0 * alpha * big_a.sqrt(),
            2.0 * ((big_a - 1.0) - (big_a + 1.0) * c),
            (big_a + 1.0) - (big_a - 1.0) * c - 2.0 * alpha * big_a.sqrt())
    }
    fn notch(fc: f32, sr: f32, q: f32) -> Self {
        let w = 2.0 * std::f32::consts::PI * (fc / sr).min(0.49);
        let (s, c) = w.sin_cos();
        let a = s / (2.0 * q);
        Self::norm(1.0, -2.0 * c, 1.0, 1.0 + a, -2.0 * c, 1.0 - a)
    }
    fn direct(b: [f32; 3], a: [f32; 3]) -> Self {
        Self { b0: b[0] / a[0], b1: b[1] / a[0], b2: b[2] / a[0], a1: a[1] / a[0], a2: a[2] / a[0] }
    }
}

#[derive(Clone, Copy, Default)]
struct Biquad { c: Coeffs, s1: f32, s2: f32 }
const COEFF_IDENTITY: Coeffs = Coeffs { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0 };
impl Default for Coeffs { fn default() -> Self { COEFF_IDENTITY } }
impl Biquad {
    fn new(c: Coeffs) -> Self { Self { c, s1: 0.0, s2: 0.0 } }
    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.c.b0 * x + self.s1;
        self.s1 = self.c.b1 * x - self.c.a1 * y + self.s2;
        self.s2 = self.c.b2 * x - self.c.a2 * y;
        y
    }
    fn reset(&mut self) { self.s1 = 0.0; self.s2 = 0.0; }
}

/// Run a cascade of identical-coefficient biquads over every channel (separate state per channel).
fn run_biquads(channels: &mut [Vec<f32>], coeffs: &[Coeffs]) {
    if coeffs.is_empty() { return; }
    for ch in channels.iter_mut() {
        let mut states: Vec<Biquad> = coeffs.iter().map(|c| Biquad::new(*c)).collect();
        for x in ch.iter_mut() {
            let mut v = *x;
            for st in states.iter_mut() { v = st.process(v); }
            *x = v;
        }
    }
}
fn biquad_channel(mut x: Vec<f32>, coeffs: &[Coeffs]) -> Vec<f32> {
    let mut states: Vec<Biquad> = coeffs.iter().map(|c| Biquad::new(*c)).collect();
    for v in x.iter_mut() {
        let mut s = *v;
        for st in states.iter_mut() { s = st.process(s); }
        *v = s;
    }
    x
}

// ---------- EQ presets (same numbers as the original app, + one new podcast preset) ----------
#[derive(Clone, Copy)]
enum EqBand { HP(f32), LP(f32), Peak(f32, f32, f32), LowShelf(f32, f32), HighShelf(f32, f32) }
struct EqPreset { name: &'static str, bands: &'static [EqBand] }
const EQ_PRESETS: &[EqPreset] = &[
    EqPreset { name: "Clear voice", bands: &[
        EqBand::HP(80.0), EqBand::Peak(250.0, 1.0, -2.0), EqBand::Peak(3500.0, 1.0, 2.5), EqBand::HighShelf(9000.0, 1.5)] },
    EqPreset { name: "Warm", bands: &[EqBand::Peak(150.0, 1.0, 2.5), EqBand::Peak(5000.0, 1.0, -2.0)] },
    EqPreset { name: "Bright", bands: &[EqBand::Peak(5000.0, 1.0, 3.0), EqBand::HighShelf(10000.0, 2.0)] },
    EqPreset { name: "Deep radio voice", bands: &[EqBand::HP(60.0), EqBand::Peak(110.0, 1.0, 4.0), EqBand::Peak(3000.0, 1.0, 1.5)] },
    EqPreset { name: "Reduce boxy sound", bands: &[EqBand::Peak(400.0, 1.2, -4.0)] },
    EqPreset { name: "Reduce harshness", bands: &[EqBand::Peak(3000.0, 1.2, -3.0), EqBand::Peak(6500.0, 1.5, -2.0)] },
    EqPreset { name: "Phone / walkie-talkie", bands: &[EqBand::HP(300.0), EqBand::LP(3400.0), EqBand::Peak(1500.0, 1.0, 3.0)] },
    EqPreset { name: "Broadcast podcast", bands: &[
        EqBand::HP(75.0), EqBand::LowShelf(120.0, 2.0), EqBand::Peak(280.0, 1.0, -2.0),
        EqBand::Peak(4000.0, 1.0, 2.0), EqBand::HighShelf(10000.0, 1.5)] },
];
fn eq_coeffs(preset: Option<&str>, sr: f32, bass_db: f32, treble_db: f32) -> Vec<Coeffs> {
    let mut out = Vec::new();
    if let Some(p) = EQ_PRESETS.iter().find(|p| Some(p.name) == preset) {
        for b in p.bands {
            out.push(match *b {
                EqBand::HP(f) => Coeffs::highpass(f, sr, 0.7071),
                EqBand::LP(f) => Coeffs::lowpass(f, sr, 0.7071),
                EqBand::Peak(f, q, g) => Coeffs::peaking(f, sr, q, g),
                EqBand::LowShelf(f, g) => Coeffs::lowshelf(f, sr, g),
                EqBand::HighShelf(f, g) => Coeffs::highshelf(f, sr, g),
            });
        }
    }
    if bass_db != 0.0 { out.push(Coeffs::lowshelf(110.0, sr, bass_db)); }
    if treble_db != 0.0 { out.push(Coeffs::highshelf(8000.0, sr, treble_db)); }
    out
}
fn hum_coeffs(f0: f32, sr: f32) -> Vec<Coeffs> {
    (1..=5).filter_map(|k| {
        let f = f0 * k as f32;
        if f < sr * 0.48 { Some(Coeffs::peaking(f, sr, 40.0, -30.0)) } else { None }
    }).collect()
}

// =====================================================================================
//  Dynamics: compressor / gate / limiter / de-esser (linked channels, stateful = live-safe)
// =====================================================================================

fn env_coef(ms: f32, sr: f32) -> f32 {
    if ms <= 0.0 { return 1.0; }
    (-1.0 / (ms * 0.001 * sr)).exp()
}

#[derive(Clone)]
struct Compressor {
    thr_db: f32, ratio: f32, knee_db: f32,
    attack_c: f32, release_c: f32, makeup: f32,
    env: f32,
}
impl Compressor {
    fn new(sr: f32, thr_db: f32, ratio: f32, attack_ms: f32, release_ms: f32, makeup_db: f32) -> Self {
        Self { thr_db, ratio, knee_db: 6.0,
               attack_c: env_coef(attack_ms, sr), release_c: env_coef(release_ms, sr),
               makeup: db_to_lin(makeup_db), env: 0.0 }
    }
    fn preset(sr: f32, level: &str) -> Self {
        let (thr, ratio, mk) = match level {
            "light" => (-18.0, 2.0, 1.0),
            "strong" => (-26.0, 4.0, 2.0),
            _ => (-22.0, 3.0, 1.5),
        };
        Self::new(sr, thr, ratio, 12.0, 250.0, mk)
    }
    /// Returns the gain (incl. makeup) for a frame whose peak level is `level`.
    fn gain_for(&mut self, level: f32) -> f32 {
        let a = level.abs();
        let c = if a > self.env { self.attack_c } else { self.release_c };
        self.env = c * self.env + (1.0 - c) * a;
        let env_db = lin_to_db(self.env.max(1e-9));
        let over = env_db - self.thr_db;
        let half_knee = self.knee_db / 2.0;
        let gr_db = if over > half_knee {
            -(over - half_knee) * (1.0 - 1.0 / self.ratio) - half_knee * (1.0 - 1.0 / self.ratio)
        } else if over > -half_knee {
            let t = over + half_knee;
            -((1.0 - 1.0 / self.ratio) * t * t) / (2.0 * self.knee_db)
        } else { 0.0 };
        db_to_lin(gr_db) * self.makeup
    }
}
fn apply_dynamics_buffer(channels: &mut [Vec<f32>], comp: &mut Compressor) {
    let nch = channels.len();
    let n = channels.first().map(|c| c.len()).unwrap_or(0);
    for i in 0..n {
        let mut level = 0.0f32;
        for ch in channels.iter() { level = level.max(ch[i].abs()); }
        let g = comp.gain_for(level);
        for ch in channels.iter_mut() { ch[i] *= g; }
    }
    let _ = nch;
}

#[derive(Clone)]
struct Gate {
    thr_open: f32, thr_close: f32, floor: f32,
    attack_c: f32, release_c: f32,
    hold_left: usize, hold_samples: usize,
    gain: f32, is_open: bool, env: f32,
}
impl Gate {
    fn new(sr: f32, noise_db: f32) -> Self {
        // same rule as the original: threshold = noise + 9 dB, clamped to [-54, -26] dB-ish (lin .002..0.05)
        let thr = (10f32.powf((noise_db + 9.0) / 20.0)).clamp(0.002, 0.05);
        Self {
            thr_open: thr, thr_close: thr / 1.6, floor: 0.12,
            attack_c: env_coef(8.0, sr), release_c: env_coef(220.0, sr),
            hold_left: 0, hold_samples: (0.08 * sr) as usize,
            gain: 1.0, is_open: true, env: 0.0,
        }
    }
    fn gain_for(&mut self, level: f32) -> f32 {
        let a = level.abs();
        let c = if a > self.env { env_coef(2.0, 48000.0) } else { env_coef(60.0, 48000.0) };
        self.env = c * self.env + (1.0 - c) * a; // detector smoothing is sr-normalised in caller via block usage; keeps live simple
        if self.is_open {
            if self.env < self.thr_close {
                if self.hold_left > 0 { self.hold_left -= 1; }
                else { self.is_open = false; }
            } else { self.hold_left = self.hold_samples; }
        } else if self.env > self.thr_open {
            self.is_open = true;
            self.hold_left = self.hold_samples;
        }
        let target = if self.is_open { 1.0 } else { self.floor };
        let c = if target > self.gain { self.attack_c } else { self.release_c };
        self.gain = c * self.gain + (1.0 - c) * target;
        self.gain
    }
}
fn apply_gate_buffer(channels: &mut [Vec<f32>], gate: &mut Gate, sr: f32) {
    // re-create smoothing coefs at the real sample rate (detector stays generic)
    gate.attack_c = env_coef(8.0, sr);
    gate.release_c = env_coef(220.0, sr);
    gate.hold_samples = (0.08 * sr) as usize;
    let n = channels.first().map(|c| c.len()).unwrap_or(0);
    for i in 0..n {
        let mut level = 0.0f32;
        for ch in channels.iter() { level = level.max(ch[i].abs()); }
        let g = gate.gain_for(level);
        for ch in channels.iter_mut() { ch[i] *= g; }
    }
}

/// Offline look-ahead limiter (the final safety stage). Linked channels.
fn limiter_offline(channels: &mut [Vec<f32>], sr: f32, ceiling_db: f32) {
    let ceiling = db_to_lin(ceiling_db);
    let n = channels.first().map(|c| c.len()).unwrap_or(0);
    if n == 0 || ceiling <= 0.0 { return; }
    let nch = channels.len();
    let mut g: Vec<f32> = vec![1.0; n];
    for i in 0..n {
        let mut level = 0.0f32;
        for ch in channels.iter() { level = level.max(ch[i].abs()); }
        if level > ceiling { g[i] = ceiling / level; }
    }
    let la = ((0.005 * sr) as usize).max(1); // 5 ms look-ahead
    // Backward one-pole smoothing: spreads every gain drop backwards over ~LA
    // samples, so the gain is already falling before a peak hits (look-ahead).
    let mut g2 = g.clone();
    let back_c = (-1.0 / (la as f32 * 0.5).max(1.0)).exp();
    for i in (0..n.saturating_sub(1)).rev() {
        // never let the smoothed gain exceed what this sample needs
        g2[i] = ((1.0 - back_c) * g[i] + back_c * g2[i + 1]).min(g[i]);
    }
    // release smoothing forwards
    let rel_c = env_coef(60.0, sr);
    let mut cur = g2[0];
    for i in 0..n {
        let target = g2[i];
        if target < cur { cur = target; }
        else { cur = rel_c * cur + (1.0 - rel_c) * target; }
        g2[i] = cur;
    }
    for i in 0..n {
        let gv = g2[i];
        for ch in channels.iter_mut() { ch[i] *= gv; }
    }
    let _ = nch;
}

/// Fast streaming limiter for the live path (attack ~0.3 ms, release 80 ms, linked).
#[derive(Clone)]
struct FastLimiter { ceiling: f32, gain: f32, attack_c: f32, release_c: f32 }
impl FastLimiter {
    fn new(sr: f32, ceiling_db: f32) -> Self {
        Self { ceiling: db_to_lin(ceiling_db), gain: 1.0,
               attack_c: env_coef(0.3, sr), release_c: env_coef(80.0, sr) }
    }
    fn gain_for(&mut self, level: f32) -> f32 {
        let target = if level > self.ceiling && level > 0.0 { self.ceiling / level } else { 1.0 };
        let c = if target < self.gain { self.attack_c } else { self.release_c };
        self.gain = c * self.gain + (1.0 - c) * target;
        self.gain
    }
}

#[derive(Clone)]
struct Deesser {
    hp: Vec<Biquad>, lp: Vec<Biquad>,
    intensity: f32,
    env: f32, ref_env: f32,
    attack_c: f32, release_c: f32, ref_c: f32,
    gain: f32,
}
impl Deesser {
    fn new(sr: f32, intensity: f32) -> Self {
        let hp = vec![Biquad::new(Coeffs::highpass(3000.0, sr, 0.7071))];
        let lp = vec![Biquad::new(Coeffs::lowpass(9000.0, sr, 0.7071))];
        Self { hp, lp, intensity,
               env: 0.0, ref_env: 0.0, gain: 1.0,
               attack_c: env_coef(2.0, sr), release_c: env_coef(120.0, sr), ref_c: env_coef(400.0, sr) }
    }
    fn preset(sr: f32, level: &str) -> Self {
        let i = match level { "light" => 0.35, "strong" => 0.85, _ => 0.55 };
        Self::new(sr, i)
    }
    fn reset(&mut self) { for s in self.hp.iter_mut().chain(self.lp.iter_mut()) { s.reset(); } self.env = 0.0; self.ref_env = 0.0; self.gain = 1.0; }
    /// `mono_det` = mono mix sample. Returns gain for this frame.
    fn gain_for(&mut self, mono_det: f32) -> f32 {
        let mut d = mono_det;
        for s in self.hp.iter_mut() { d = s.process(d); }
        for s in self.lp.iter_mut() { d = s.process(d); }
        let a = d.abs();
        let c = if a > self.env { self.attack_c } else { self.release_c };
        self.env = c * self.env + (1.0 - c) * a;
        self.ref_env = self.ref_c * self.ref_env + (1.0 - self.ref_c) * self.env;
        let env_db = lin_to_db(self.env.max(1e-9));
        let ref_db = lin_to_db(self.ref_env.max(1e-9));
        let excess = env_db - ref_db - 2.0;
        let max_red = 4.0 + 10.0 * self.intensity;
        let red = if excess > 0.0 { (excess * (0.35 + self.intensity)).min(max_red) } else { 0.0 };
        let target = db_to_lin(-red);
        let gc = if target < self.gain { self.attack_c } else { self.release_c };
        self.gain = gc * self.gain + (1.0 - gc) * target;
        self.gain
    }
}
fn apply_deesser_buffer(channels: &mut [Vec<f32>], deess: &mut Deesser) {
    let n = channels.first().map(|c| c.len()).unwrap_or(0);
    let nch = channels.len().max(1) as f32;
    for i in 0..n {
        let mut mono = 0.0f32;
        for ch in channels.iter() { mono += ch[i]; }
        mono /= nch;
        let g = deess.gain_for(mono);
        if g < 0.999 {
            for ch in channels.iter_mut() { ch[i] *= g; }
        }
    }
}

// =====================================================================================
//  Repair: de-click (impulse interpolation) and de-clip (plateau interpolation)
// =====================================================================================

fn declick_channel(x: &mut [f32]) -> usize {
    let n = x.len();
    if n < 16 { return 0; }
    let mut flagged = vec![false; n];
    let win = 512usize;
    let half = win / 2;
    let mut fixed = 0usize;
    // second-difference detector with local MAD thresholds
    let d2 = |x: &[f32], i: usize| -> f32 { x[i] - 0.5 * (x[i - 1] + x[i + 1]) };
    let mut i = 1usize;
    while i < n - 1 {
        let w0 = i.saturating_sub(half);
        let w1 = (i + half).min(n - 1);
        // local robust scale from a subsample of the window
        let mut vals: Vec<f32> = Vec::with_capacity(64);
        let step = ((w1 - w0) / 64).max(1);
        let mut j = w0.max(1);
        while j < w1 {
            vals.push(d2(x, j).abs());
            j += step.max(1);
        }
        let med = if vals.is_empty() { 0.0 } else { percentile_of(vals, 50.0) };
        let sigma = (1.4826 * med).max(1e-4);
        let thr = (8.0 * sigma).max(0.012);
        if d2(x, i).abs() > thr {
            // expand around the click
            let mut a = i;
            while a > w0.max(1) && d2(x, a - 1).abs() > thr * 0.6 { a -= 1; }
            let mut b = i;
            while b < (n - 2).min(w1) && d2(x, b + 1).abs() > thr * 0.6 { b += 1; }
            for k in a..=b.min(n - 1) { flagged[k] = true; }
            i = b + 1;
        } else {
            i += 1;
        }
    }
    // interpolate flagged runs linearly between good anchors
    let mut k = 0usize;
    while k < n {
        if flagged[k] {
            let a = k;
            while k < n && flagged[k] { k += 1; }
            let b = k; // first good after run
            let left_v = if a > 0 { x[a - 1] } else if b < n { x[b] } else { 0.0 };
            let right_v = if b < n { x[b] } else { left_v };
            let span = (b - a + 1) as f32;
            for (idx, m) in (a..b).enumerate() {
                let t = (idx as f32 + 1.0) / span;
                x[m] = left_v + (right_v - left_v) * t;
                fixed += 1;
            }
        } else { k += 1; }
    }
    fixed
}

fn declip_channel(x: &mut [f32]) -> usize {
    let n = x.len();
    if n < 8 { return 0; }
    let is_clip = |v: f32| v.abs() >= 0.9985;
    let mut repaired = 0usize;
    let mut i = 0usize;
    while i < n {
        if is_clip(x[i]) {
            let a = i;
            let mut b = i;
            while b + 1 < n && is_clip(x[b + 1]) { b += 1; }
            i = b + 1;
            let run = b + 1 - a;
            if run > 4096 { continue; }
            if a == 0 || b + 1 >= n { continue; }
            let x0 = x[a - 1];
            let x1 = x[b + 1];
            // slopes from neighbouring good samples (clamped)
            let m0 = if a >= 2 { (x[a - 1] - x[a - 2]).clamp(-0.25, 0.25) } else { 0.0 };
            let m1 = if b + 2 < n { (x[b + 2] - x[b + 1]).clamp(-0.25, 0.25) } else { 0.0 };
            let sign = if x[a] >= 0.0 { 1.0 } else { -1.0 };
            let h = run as f32 + 1.0;
            for k in 0..run {
                let t = (k as f32 + 1.0) / h; // 0..1 across the plateau
                let tt = t * t * t;
                let t2 = t * t;
                // cubic Hermite
                let v = (2.0 * tt - 3.0 * t2 + 1.0) * x0
                    + (tt - 2.0 * t2 + t) * h * m0
                    + (-2.0 * tt + 3.0 * t2) * x1
                    + (tt - t2) * h * m1;
                let lin = x0 + (x1 - x0) * t;
                let chosen = if run <= 24 { v.clamp(-1.0, 1.0) } else { lin };
                x[a + k] = chosen;
                repaired += 1;
            }
            let _ = sign;
        } else { i += 1; }
    }
    repaired
}

fn remove_dc(channels: &mut [Vec<f32>]) {
    for ch in channels.iter_mut() {
        if ch.is_empty() { continue; }
        let mean = ch.iter().sum::<f32>() / ch.len() as f32;
        if mean.abs() > 1e-5 {
            for v in ch.iter_mut() { *v -= mean; }
        }
    }
}

// =====================================================================================
//  Resampling — windowed-sinc (offline) + streaming variant for the live path
// =====================================================================================

fn sinc_kernel_at<F: Fn(i64) -> f32>(center: f64, hw: f64, scale: f64, get: F) -> f32 {
    let j0 = (center - hw).ceil() as i64;
    let j1 = (center + hw).floor() as i64;
    let mut sum = 0.0f32;
    let mut wsum = 0.0f32;
    let mut j = j0;
    while j <= j1 {
        let d = center - j as f64;
        let x = 2.0 * scale * d / std::f64::consts::PI;
        let sinc = if x.abs() < 1e-9 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
        let win = 0.5 + 0.5 * (std::f64::consts::PI * d / hw).cos();
        let w = (scale * sinc * win) as f32;
        sum += w * get(j);
        wsum += w.abs();
        j += 1;
    }
    let _ = wsum;
    // normalize by the kernel DC gain computed analytically-ish: use sum of weights over full support
    let mut norm = 0.0f32;
    let mut j = j0;
    while j <= j1 {
        let d = center - j as f64;
        let x = 2.0 * scale * d / std::f64::consts::PI;
        let sinc = if x.abs() < 1e-9 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
        let win = 0.5 + 0.5 * (std::f64::consts::PI * d / hw).cos();
        norm += (scale * sinc * win) as f32;
        j += 1;
    }
    if norm.abs() < 1e-6 { 0.0 } else { sum / norm }
}

fn resample_sinc(x: &[f32], in_sr: u32, out_sr: u32) -> Vec<f32> {
    if x.is_empty() || in_sr == 0 || out_sr == 0 { return Vec::new(); }
    if in_sr == out_sr { return x.to_vec(); }
    let ratio = out_sr as f64 / in_sr as f64;
    let scale = ratio.min(1.0);
    let hw = (24.0 / scale).min(256.0);
    let out_len = ((x.len() as f64) * ratio).round() as usize;
    let n = x.len() as i64;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let center = i as f64 / ratio;
        let v = sinc_kernel_at(center, hw, scale, |j| {
            if j >= 0 && j < n { x[j as usize] } else { 0.0 }
        });
        out.push(v);
    }
    out
}

struct StreamResampler {
    in_sr: u32, out_sr: u32, ratio: f64, scale: f64, hw: f64,
    buf: Vec<f32>, buf_start: i64, // absolute index of buf[0]
    next_center: f64,             // absolute input coord of next output
}
impl StreamResampler {
    fn new(in_sr: u32, out_sr: u32) -> Self {
        let ratio = out_sr as f64 / in_sr.max(1) as f64;
        let scale = ratio.min(1.0);
        let hw = (24.0 / scale).min(256.0);
        Self { in_sr, out_sr, ratio, scale, hw, buf: Vec::new(), buf_start: 0, next_center: 0.0 }
    }
    fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        if self.in_sr == self.out_sr { return samples.to_vec(); }
        self.buf.extend_from_slice(samples);
        let abs_end = self.buf_start + self.buf.len() as i64;
        let mut out = Vec::new();
        loop {
            let last_needed = self.next_center + self.hw;
            if last_needed > abs_end as f64 - 1.0 { break; }
            let center = self.next_center;
            let start = self.buf_start;
            let buf = &self.buf;
            let v = sinc_kernel_at(center, self.hw, self.scale, |j| {
                let idx = j - start;
                if idx >= 0 && (idx as usize) < buf.len() { buf[idx as usize] } else { 0.0 }
            });
            out.push(v);
            self.next_center += 1.0 / self.ratio;
        }
        // drop consumed samples (keep kernel margin)
        let keep_from = (self.next_center - self.hw - 2.0).floor() as i64;
        if keep_from > self.buf_start {
            let drop = (keep_from - self.buf_start) as usize;
            if drop > 0 && drop <= self.buf.len() {
                self.buf.drain(..drop);
                self.buf_start += drop as i64;
            }
        }
        out
    }
    fn flush(&mut self) -> Vec<f32> {
        // emit remaining outputs with zero padding beyond the end (short tail)
        let mut out = Vec::new();
        let abs_end = self.buf_start + self.buf.len() as i64;
        while self.next_center < abs_end as f64 {
            let center = self.next_center;
            let start = self.buf_start;
            let buf = &self.buf;
            let v = sinc_kernel_at(center, self.hw, self.scale, |j| {
                let idx = j - start;
                if idx >= 0 && (idx as usize) < buf.len() { buf[idx as usize] } else { 0.0 }
            });
            out.push(v);
            self.next_center += 1.0 / self.ratio;
        }
        out
    }
}

// =====================================================================================
//  Loudness — BS.1770 integrated (for normalize / enhance) + measurement report
// =====================================================================================

fn bs1770_block_loudness(powers: &[f32]) -> f32 {
    // powers: per-block summed channel mean squares (already K-weighted)
    let z: f32 = powers.iter().sum::<f32>() / powers.len().max(1) as f32;
    -0.691 + 10.0 * z.max(1e-12).log10()
}

/// Turns a block loudness back into the power it was computed from.
fn block_power(lufs: f32) -> f32 { 10f32.powf((lufs + 0.691) / 10.0) }
fn integrated_lufs(channels: &[Vec<f32>], sr: u32) -> Option<f32> {
    if channels.is_empty() || channels[0].is_empty() { return None; }
    // work at 48 kHz with the exact BS.1770 filter coefficients
    let chans48: Vec<Vec<f32>> = if sr == 48000 {
        channels.to_vec()
    } else {
        channels.iter().map(|c| resample_sinc(c, sr, 48000)).collect()
    };
    let pre = Coeffs::direct([1.53512485958697, -2.69169618940638, 1.19839281085285],
                             [1.0, -1.69065929318241, 0.73248077421585]);
    let rlb = Coeffs::direct([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621]);
    let weights = [1.0f32, 1.0, 1.0, 1.41, 1.41];
    let mut filtered: Vec<Vec<f32>> = Vec::with_capacity(chans48.len());
    for (ci, ch) in chans48.iter().enumerate() {
        let mut st1 = Biquad::new(pre);
        let mut st2 = Biquad::new(rlb);
        let mut out = Vec::with_capacity(ch.len());
        for &x in ch { out.push(st2.process(st1.process(x))); }
        filtered.push(out);
        let _ = (ci, weights);
    }
    let block = 19200usize; // 400 ms @48k
    let hop = 4800usize;    // 100 ms
    let n = filtered.first().map(|c| c.len()).unwrap_or(0);
    if n < block / 4 { return None; }
    let mut ls: Vec<f32> = Vec::new();
    let mut start = 0usize;
    while start + block <= n || (ls.is_empty() && start < n) {
        let end = (start + block).min(n);
        if end - start < block / 4 { break; }
        let mut z = 0.0f32;
        for (ci, ch) in filtered.iter().enumerate() {
            let w = weights.get(ci).copied().unwrap_or(1.0);
            let seg = &ch[start..end];
            let mp: f32 = seg.iter().map(|v| v * v).sum::<f32>() / seg.len() as f32;
            z += w * mp;
        }
        ls.push(-0.691 + 10.0 * z.max(1e-12).log10());
        start += hop;
        if start >= n { break; }
    }
    if ls.is_empty() { return None; }
    let abs_gated: Vec<f32> = ls.iter().copied().filter(|&v| v > -70.0).collect();
    if abs_gated.is_empty() { return None; }
    let prelim = bs1770_block_loudness(&abs_gated.iter().map(|&v| block_power(v)).collect::<Vec<_>>());
    let rel_thr = prelim - 10.0;
    let final_blocks: Vec<f32> = abs_gated.iter().copied().filter(|&v| v > rel_thr).collect();
    if final_blocks.is_empty() { return Some(prelim); }
    Some(bs1770_block_loudness(&final_blocks.iter().map(|&v| block_power(v)).collect::<Vec<_>>()))
}

/// Short-term (3 s) loudness values → LRA estimate (10th–95th percentile of gated ST).
fn lra_estimate(channels: &[Vec<f32>], sr: u32) -> Option<f32> {
    let win = (3.0 * sr as f32) as usize;
    let hop = sr as usize; // 1 s
    let n = channels.first().map(|c| c.len()).unwrap_or(0);
    if n < win { return None; }
    let mut vals = Vec::new();
    let mut s = 0usize;
    while s + win <= n {
        let seg_ch: Vec<Vec<f32>> = channels.iter().map(|c| c[s..s + win].to_vec()).collect();
        if let Some(l) = integrated_lufs(&seg_ch, sr) {
            if l > -70.0 { vals.push(l); }
        }
        s += hop;
    }
    if vals.len() < 4 { return None; }
    let p95 = percentile_of(vals.clone(), 95.0);
    let p10 = percentile_of(vals, 10.0);
    Some((p95 - p10).max(0.0))
}

/// True-peak estimate via 4× Catmull-Rom cubic oversampling.
fn true_peak_db(channels: &[Vec<f32>]) -> f32 {
    let mut peak = 0.0f32;
    for ch in channels {
        let n = ch.len();
        if n < 4 { continue; }
        for i in 1..n - 1 {
            let p0 = ch[i - 1]; let p1 = ch[i]; let p2 = ch[i + 1];
            let p3 = ch[(i + 2).min(n - 1)];
            for k in 1..4 {
                let t = k as f32 / 4.0;
                let t2 = t * t; let t3 = t2 * t;
                let v = 0.5 * ((2.0 * p1) + (-p0 + p2) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
                peak = peak.max(v.abs());
            }
            peak = peak.max(p1.abs());
        }
    }
    lin_to_db(peak.max(1e-9))
}

#[derive(Clone)]
struct Measure {
    sr: u32, lufs: Option<f32>, lra: Option<f32>, tp_db: f32, peak_db: f32,
    noise_db: f32, speech_db: f32, clip_pct: f32, dc: f32, hum: Option<f32>, seconds: f32,
}

fn measure_buffer(buf: &AudioBuffer) -> Option<Measure> {
    let sr = buf.sr;
    if buf.frames() < (sr / 5) as usize { return None; }
    let mono = buf.mono_mix();
    let hop = ((sr as f32 * 0.02) as usize).max(1);
    let n = mono.len() / hop;
    let mut db: Vec<f32> = Vec::with_capacity(n);
    for i in 0..n {
        let seg = &mono[i * hop..(i + 1) * hop];
        db.push(lin_to_db(rms_of(seg).max(1e-9)));
    }
    let total = buf.frames().max(1);
    let clipped: usize = buf.channels.iter().map(|c| c.iter().filter(|&&v| v.abs() >= 0.995).count()).sum();
    let hum = detect_hum(&mono, sr);
    Some(Measure {
        sr,
        lufs: integrated_lufs(&buf.channels, sr),
        lra: lra_estimate(&buf.channels, sr),
        tp_db: true_peak_db(&buf.channels),
        peak_db: lin_to_db(buf.peak().max(1e-9)),
        noise_db: percentile_of(db.clone(), 10.0),
        speech_db: percentile_of(db, 90.0),
        clip_pct: clipped as f32 / (total * buf.nch()) as f32 * 100.0,
        dc: buf.dc(),
        hum,
        seconds: buf.seconds(),
    })
}

fn report(m: Option<Measure>, title: &str) -> String {
    let m = match m { Some(m) => m, None => return "Not enough audio to measure.".to_string() };
    let mut l: Vec<String> = Vec::new();
    l.push(title.to_string());
    l.push(String::new());
    if let Some(v) = m.lufs { l.push(format!("Loudness:     {v:.1} LUFS   (YouTube target: about -14 to -16)")); }
    l.push(format!("Peak level:   {:.1} dBFS   (true peak {:.1} dBFS)", m.peak_db, m.tp_db));
    l.push(format!("Voice level:  {:.1} dB    Background noise: {:.1} dB    Gap: {:.0} dB", m.speech_db, m.noise_db, m.speech_db - m.noise_db));
    if let Some(v) = m.lra { l.push(format!("Dynamics:     {v:.1} LU")); }
    l.push(format!("Clipping:     {:.3}% of samples", m.clip_pct));
    match m.hum {
        Some(f) => l.push(format!("Mains hum:    {} Hz detected", f as i64)),
        None => l.push("Mains hum:    none detected".to_string()),
    }
    l.push(String::new());
    let mut tips: Vec<String> = Vec::new();
    let gap = m.speech_db - m.noise_db;
    if gap < 20.0 { tips.push("• Lots of background noise: try \u{201c}AI noise removal\u{201d} or \u{201c}Enhance my voice\u{201d}.".to_string()); }
    else if gap < 30.0 { tips.push("• Some background noise: \u{201c}AI noise removal\u{201d} will make the voice cleaner.".to_string()); }
    if let Some(f) = m.hum { tips.push(format!("• {} Hz hum found: use \u{201c}Remove hum\u{201d}.", f as i64)); }
    if m.clip_pct > 0.01 || m.peak_db > -0.3 { tips.push("• The recording clips (distorts when too loud): try \u{201c}Fix clipping\u{201d}, and record quieter next time.".to_string()); }
    if let Some(v) = m.lufs {
        if v < -22.0 { tips.push("• Quiet recording: use \u{201c}Normalize\u{201d} to bring it to -16 LUFS.".to_string()); }
        if v > -12.0 { tips.push("• Very loud: use \u{201c}Normalize\u{201d} to avoid distortion on YouTube.".to_string()); }
    }
    if m.dc.abs() > 0.01 { tips.push("• DC offset detected (harmless, but \u{201c}Remove clicks\u{201d} tidies it).".to_string()); }
    if tips.is_empty() { tips.push("\u{2713} Nothing to fix - this recording sounds healthy.".to_string()); }
    l.extend(tips);
    l.join("\n")
}

// =====================================================================================
//  Hum detection (50/60 Hz) & quietest-stretch finder — FFT based, like the original
// =====================================================================================

fn detect_hum(x: &[f32], sr: u32) -> Option<f32> {
    if sr == 0 || x.len() < (sr as usize) * 3 / 2 { return None; }
    let n = sr as usize;
    let mut nfft = 1usize;
    while nfft < n * 2 { nfft <<= 1; }
    let win = hann_window(n);
    let mut acc = vec![0.0f32; nfft / 2 + 1];
    let mut frames = 0usize;
    let max_frames = 40usize;
    let mut pos = 0usize;
    while pos + n <= x.len() && frames < max_frames {
        let mut inp: Vec<Cpx> = vec![Cpx::default(); nfft];
        for i in 0..n { inp[i] = Cpx::new(x[pos + i] * win[i], 0.0); }
        let spec = fft(&inp, false);
        for i in 0..acc.len() { acc[i] += spec[i].norm2(); }
        frames += 1;
        pos += n / 2;
    }
    if frames == 0 { return None; }
    let bin_hz = sr as f32 / nfft as f32;
    let power_at = |f: f32| -> f32 {
        let idx = (f / bin_hz).round() as i64;
        let mut best = 0.0f32;
        for d in -1i64..=1 { let i = idx + d; if i >= 0 && (i as usize) < acc.len() { best = best.max(acc[i as usize]); } }
        best
    };
    let mut best: Option<(f32, f32)> = None;
    for f0 in [50.0f32, 60.0] {
        let pk = power_at(f0);
        let mut refs: Vec<f32> = Vec::new();
        let mut f = f0 - 20.0;
        while f <= f0 + 21.0 {
            if (f - f0).abs() > 4.0 { refs.push(power_at(f.max(1.0))); }
            f += 1.0;
        }
        let reference = percentile_of(refs, 50.0) + 1e-18;
        let ratio_db = 10.0 * (pk / reference).log10();
        if best.map(|(_, r)| ratio_db > r).unwrap_or(true) && ratio_db > 10.0 {
            best = Some((f0, ratio_db));
        }
    }
    best.map(|(f, _)| f)
}

fn quietest_range(buf: &AudioBuffer, length: f32) -> Option<(f32, f32)> {
    let mono = buf.mono_mix();
    let x = resample_sinc(&mono, buf.sr, 8000);
    let hop = 160usize; // 20 ms @8k
    let n = x.len() / hop;
    if n < 40 { return None; }
    let mut rms: Vec<f32> = Vec::with_capacity(n);
    for i in 0..n { rms.push(rms_of(&x[i * hop..(i + 1) * hop])); }
    let w = ((length * 50.0) as usize).max(5);
    if n <= w { return None; }
    let mut best_i = 0usize;
    let mut best_v = f32::INFINITY;
    let mut sum: f32 = rms[..w].iter().sum();
    for i in 0..=(n - w) {
        if i > 0 { sum += rms[i + w - 1] - rms[i - 1]; }
        let avg = sum / w as f32;
        if avg < best_v { best_v = avg; best_i = i; }
    }
    if best_v < percentile_of(rms.clone(), 90.0) * 0.5 {
        Some((best_i as f32 * hop as f32 / 8000.0, (best_i + w) as f32 * hop as f32 / 8000.0))
    } else { None }
}

// =====================================================================================
//  Classic FFT noise reduction (the "like Audacity" mode) — Wiener-style spectral gain
//  with a noise spectrum learned from a profile (or estimated automatically).
// =====================================================================================

const SPEC_NFFT: usize = 2048;
const SPEC_HOP: usize = 512;

fn spec_frame_powers(x: &[f32], window: &[f32]) -> Vec<f32> {
    let mut inp: Vec<Cpx> = x.iter().zip(window.iter()).map(|(&s, &w)| Cpx::new(s * w, 0.0)).collect();
    inp.resize(SPEC_NFFT, Cpx::default());
    let spec = fft(&inp, false);
    spec[..SPEC_NFFT / 2 + 1].iter().map(|c| c.norm2()).collect()
}

/// Average power spectrum of a noise-only sample.
fn noise_psd_from_profile(profile: &[f32]) -> Vec<f32> {
    let win = hann_window(SPEC_NFFT);
    let nb = SPEC_NFFT / 2 + 1;
    let mut acc = vec![0.0f32; nb];
    let mut count = 0usize;
    if profile.len() < SPEC_NFFT {
        let mut padded = vec![0.0f32; SPEC_NFFT];
        padded[..profile.len()].copy_from_slice(profile);
        let p = spec_frame_powers(&padded, &win);
        for i in 0..nb { acc[i] += p[i]; }
        return acc;
    }
    let mut pos = 0usize;
    while pos + SPEC_NFFT <= profile.len() && count < 2000 {
        let p = spec_frame_powers(&profile[pos..pos + SPEC_NFFT], &win);
        for i in 0..nb { acc[i] += p[i]; }
        count += 1;
        pos += SPEC_HOP;
    }
    if count > 0 { for v in acc.iter_mut() { *v /= count as f32; } }
    acc
}

/// Automatic noise spectrum: low percentile of per-bin power across frames
/// (minimum-statistics flavour — tracks the quiet floor of each frequency).
fn noise_psd_auto(x: &[f32]) -> Vec<f32> {
    let win = hann_window(SPEC_NFFT);
    let nb = SPEC_NFFT / 2 + 1;
    let mut frames: Vec<Vec<f32>> = Vec::new();
    let mut pos = 0usize;
    while pos + SPEC_NFFT <= x.len() {
        frames.push(spec_frame_powers(&x[pos..pos + SPEC_NFFT], &win));
        pos += SPEC_HOP;
        if frames.len() >= 4000 { break; }
    }
    if frames.is_empty() { return vec![1e-12; nb]; }
    let mut out = vec![0.0f32; nb];
    let nf = frames.len();
    // subsample frames for the percentile if there are very many
    let stride = (nf / 800).max(1);
    let idxs: Vec<usize> = (0..nf).step_by(stride).collect();
    for b in 0..nb {
        let mut col: Vec<f32> = idxs.iter().map(|&fi| frames[fi][b]).collect();
        col.sort_by(|a, b2| a.partial_cmp(b2).unwrap_or(std::cmp::Ordering::Equal));
        out[b] = percentile(&col, 12.0);
    }
    out
}

struct SpectralCore {
    window: Vec<f32>,
    noise: Vec<f32>,
    alpha: f32,      // over-subtraction
    floor: f32,      // minimum gain
    prev_gain: Vec<f32>,
    psd_smooth: Vec<f32>,
    adapt: bool,     // streaming: slowly track the noise floor
}
impl SpectralCore {
    fn new(noise: Vec<f32>, nr_db: f32, adapt: bool) -> Self {
        let nb = SPEC_NFFT / 2 + 1;
        Self {
            window: hann_window(SPEC_NFFT),
            noise,
            alpha: db_to_lin(nr_db) * 0.85,
            floor: db_to_lin(-(nr_db + 18.0)).max(0.012),
            prev_gain: vec![1.0; nb],
            psd_smooth: vec![0.0; nb],
            adapt,
        }
    }
    fn process_spec(&mut self, spec: &mut [Cpx]) {
        let nb = spec.len();
        let mut gains = vec![0.0f32; nb];
        for b in 0..nb {
            let p = spec[b].norm2();
            // smooth the PSD a little in time (less musical noise)
            self.psd_smooth[b] = 0.65 * self.psd_smooth[b] + 0.35 * p;
            if self.adapt {
                // minimum-statistics tracker: fall fast, rise very slowly
                if p < self.noise[b] { self.noise[b] = 0.92 * self.noise[b] + 0.08 * p; }
                else { self.noise[b] *= 1.0006; }
            }
            let ps = self.psd_smooth[b].max(p * 0.5).max(1e-12);
            let gs = (1.0 - self.alpha * self.noise[b] / ps).clamp(0.0, 1.0).sqrt();
            let gs = gs.max(self.floor);
            // temporal smoothing: fast down, slower up
            let c = if gs < self.prev_gain[b] { 0.75 } else { 0.35 };
            gains[b] = c * self.prev_gain[b] + (1.0 - c) * gs;
        }
        // light frequency smoothing
        let mut sm = gains.clone();
        for b in 1..nb - 1 { sm[b] = 0.25 * gains[b - 1] + 0.5 * gains[b] + 0.25 * gains[b + 1]; }
        self.prev_gain = sm.clone();
        for b in 0..nb { spec[b] = spec[b].scale(sm[b]); }
    }
}

/// Offline spectral NR on one channel. `profile` = noise-only samples (or None = auto).
fn spectral_nr_channel(x: &[f32], nr_db: f32, profile: Option<&[f32]>) -> Vec<f32> {
    if x.is_empty() { return Vec::new(); }
    let noise = match profile {
        Some(p) if !p.is_empty() => noise_psd_from_profile(p),
        _ => noise_psd_auto(x),
    };
    let mut core = SpectralCore::new(noise, nr_db, false);
    let win = core.window.clone();
    // zero-pad by one frame each side so edges get proper overlap-add coverage
    let mut padded = vec![0.0f32; SPEC_NFFT];
    padded.extend_from_slice(x);
    padded.extend(vec![0.0f32; SPEC_NFFT]);
    let total = padded.len();
    let mut ola = vec![0.0f32; total + SPEC_NFFT];
    let mut wsum = vec![0.0f32; total + SPEC_NFFT];
    let mut pos = 0usize;
    while pos + SPEC_NFFT <= total {
        let frame = &padded[pos..pos + SPEC_NFFT];
        let mut spec: Vec<Cpx> = frame.iter().zip(win.iter()).map(|(&s, &w)| Cpx::new(s * w, 0.0)).collect();
        let mut full = fft(&spec, false);
        let mut half: Vec<Cpx> = full[..SPEC_NFFT / 2 + 1].to_vec();
        core.process_spec(&mut half);
        for i in 0..half.len() { full[i] = half[i]; }
        for i in (SPEC_NFFT / 2 + 1)..SPEC_NFFT { full[i] = Cpx::new(full[SPEC_NFFT - i].re, -full[SPEC_NFFT - i].im); }
        let t = fft(&full, true);
        for i in 0..SPEC_NFFT {
            let v = t[i].re * win[i];
            ola[pos + i] += v;
            wsum[pos + i] += win[i] * win[i];
        }
        pos += SPEC_HOP;
    }
    let mut out = vec![0.0f32; x.len()];
    for i in 0..x.len() {
        let idx = i + SPEC_NFFT;
        out[i] = if wsum[idx] > 1e-6 { ola[idx] / wsum[idx] } else { 0.0 };
    }
    out
}

/// Streaming spectral NR for the live path (adaptive noise estimate, ~43 ms latency).
struct StreamSpectralNr {
    core: SpectralCore,
    in_q: VecDeque<f32>,
    ola: VecDeque<f32>,
    wsum: VecDeque<f32>,
    primed: bool,
}
impl StreamSpectralNr {
    fn new(nr_db: f32) -> Self {
        let nb = SPEC_NFFT / 2 + 1;
        Self {
            core: SpectralCore::new(vec![0.0; nb], nr_db, true),
            in_q: VecDeque::new(), ola: VecDeque::new(), wsum: VecDeque::new(), primed: false,
        }
    }
    fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        self.in_q.extend(samples.iter().copied());
        if !self.primed {
            // seed the noise estimate from the first frame
            if self.in_q.len() >= SPEC_NFFT {
                let first: Vec<f32> = self.in_q.iter().take(SPEC_NFFT).copied().collect();
                self.core.noise = spec_frame_powers(&first, &self.core.window.clone());
                self.core.psd_smooth = self.core.noise.clone();
                self.primed = true;
            } else { return Vec::new(); }
        }
        let mut out_all: Vec<f32> = Vec::new();
        while self.in_q.len() >= SPEC_NFFT {
            let frame: Vec<f32> = self.in_q.iter().take(SPEC_NFFT).copied().collect();
            let win = self.core.window.clone();
            let mut spec: Vec<Cpx> = frame.iter().zip(win.iter()).map(|(&s, &w)| Cpx::new(s * w, 0.0)).collect();
            let mut full = fft(&spec, false);
            let mut half: Vec<Cpx> = full[..SPEC_NFFT / 2 + 1].to_vec();
            self.core.process_spec(&mut half);
            for i in 0..half.len() { full[i] = half[i]; }
            for i in (SPEC_NFFT / 2 + 1)..SPEC_NFFT { full[i] = Cpx::new(full[SPEC_NFFT - i].re, -full[SPEC_NFFT - i].im); }
            let t = fft(&full, true);
            while self.ola.len() < SPEC_NFFT { self.ola.push_back(0.0); self.wsum.push_back(0.0); }
            for i in 0..SPEC_NFFT {
                self.ola[i] += t[i].re * win[i];
                self.wsum[i] += win[i] * win[i];
            }
            for _ in 0..SPEC_HOP { self.in_q.pop_front(); }
            let mut produced = 0usize;
            for _ in 0..SPEC_HOP {
                let o = self.ola.pop_front().unwrap_or(0.0);
                let w = self.wsum.pop_front().unwrap_or(0.0);
                out_all.push(if w > 1e-6 { o / w } else { 0.0 });
                produced += 1;
            }
            let _ = produced;
        }
        out_all
    }
}

// =====================================================================================
//  RNNoise (native port of ffmpeg's arnndn inference — same math, same .rnnn weights)
//  FRAME_SIZE = 480 @ 48 kHz (10 ms), 22 bands, 42 features. See af_arnndn.c.
// =====================================================================================

const RN_FRAME: usize = 480;
const RN_WINDOW: usize = 960;
const RN_FREQ: usize = 481;
const RN_BANDS: usize = 22;
const RN_CEPS_MEM: usize = 8;
const RN_DELTA: usize = 6;
const RN_FEATURES: usize = 42; // 22 + 3*6 + 2
const RN_PITCH_MIN: i32 = 60;
const RN_PITCH_MAX: i32 = 768;
const RN_PITCH_FRAME: usize = 960;
const RN_PITCH_BUF: usize = 1728;
const RN_EBAND: [usize; 22] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100];
const ACT_TANH: u8 = 0;
const ACT_SIGMOID: u8 = 1;
const ACT_RELU: u8 = 2;

#[derive(Clone)]
struct DenseLayer {
    nb_inputs: usize,
    nb_neurons: usize,
    activation: u8,
    weights: Vec<f32>, // layout [input * nb_neurons + neuron] (file order)
    bias: Vec<f32>,
}
#[derive(Clone)]
struct GruLayer {
    nb_inputs: usize,
    nb_neurons: usize,
    activation: u8,
    input_w: Vec<f32>,  // [gate][neuron][input]  gate: 0=z, 1=r, 2=h
    recur_w: Vec<f32>,  // [gate][neuron][prev_state]
    bias: Vec<f32>,     // 3 * nb_neurons
}
#[derive(Clone)]
struct RnModel {
    input_dense: DenseLayer,
    vad_gru: GruLayer,
    noise_gru: GruLayer,
    denoise_gru: GruLayer,
    denoise_output: DenseLayer,
    vad_output: DenseLayer,
}

struct TokenIter { toks: std::vec::IntoIter<i32> }
impl TokenIter {
    fn next_val(&mut self) -> Option<i32> { self.toks.next() }
}

fn parse_rn_model(text: &str) -> Option<RnModel> {
    // first line must be the header
    let mut lines = text.lines();
    let first = lines.next()?;
    if !first.starts_with("rnnoise-nu model file version 1") { return None; }
    let rest: String = lines.collect::<Vec<_>>().join("\n");
    let toks: Vec<i32> = rest.split_whitespace().filter_map(|s| s.parse::<i32>().ok()).collect();
    let mut it = TokenIter { toks: toks.into_iter() };
    fn read_dense(it: &mut TokenIter) -> Option<DenseLayer> {
        let nb_inputs = it.next_val()? as usize;
        let nb_neurons = it.next_val()? as usize;
        let act_raw = it.next_val()?;
        let activation = match act_raw { 1 => ACT_SIGMOID, 2 => ACT_RELU, _ => ACT_TANH };
        let mut weights = vec![0.0f32; nb_inputs * nb_neurons];
        for w in weights.iter_mut() { *w = it.next_val()? as f32; }
        let mut bias = vec![0.0f32; nb_neurons];
        for b in bias.iter_mut() { *b = it.next_val()? as f32; }
        Some(DenseLayer { nb_inputs, nb_neurons, activation, weights, bias })
    }
    fn read_gru(it: &mut TokenIter) -> Option<GruLayer> {
        let nb_inputs = it.next_val()? as usize;
        let nb_neurons = it.next_val()? as usize;
        let act_raw = it.next_val()?;
        let activation = match act_raw { 1 => ACT_SIGMOID, 2 => ACT_RELU, _ => ACT_TANH };
        // input weights: file order k (input) outer, gate middle, neuron inner.
        let mut input_w = vec![0.0f32; 3 * nb_neurons * nb_inputs];
        for k in 0..nb_inputs {
            for g in 0..3 {
                for j in 0..nb_neurons {
                    let v = it.next_val()? as f32;
                    input_w[(g * nb_neurons + j) * nb_inputs + k] = v;
                }
            }
        }
        let mut recur_w = vec![0.0f32; 3 * nb_neurons * nb_neurons];
        for k in 0..nb_neurons {
            for g in 0..3 {
                for j in 0..nb_neurons {
                    let v = it.next_val()? as f32;
                    recur_w[(g * nb_neurons + j) * nb_neurons + k] = v;
                }
            }
        }
        let mut bias = vec![0.0f32; 3 * nb_neurons];
        for b in bias.iter_mut() { *b = it.next_val()? as f32; }
        Some(GruLayer { nb_inputs, nb_neurons, activation, input_w, recur_w, bias })
    }
    let input_dense = read_dense(&mut it)?;
    let vad_gru = read_gru(&mut it)?;
    let noise_gru = read_gru(&mut it)?;
    let denoise_gru = read_gru(&mut it)?;
    let denoise_output = read_dense(&mut it)?;
    let vad_output = read_dense(&mut it)?;
    // sanity checks (same as ffmpeg)
    if input_dense.nb_inputs != RN_FEATURES { return None; }
    if noise_gru.nb_inputs != input_dense.nb_neurons + vad_gru.nb_neurons + RN_FEATURES { return None; }
    if denoise_gru.nb_inputs != vad_gru.nb_neurons + noise_gru.nb_neurons + RN_FEATURES { return None; }
    if denoise_output.nb_neurons != RN_BANDS || vad_output.nb_neurons != 1 { return None; }
    Some(RnModel { input_dense, vad_gru, noise_gru, denoise_gru, denoise_output, vad_output })
}

fn rn_model(kind: &str) -> Option<Arc<RnModel>> {
    static CACHE_SH: OnceLock<Option<Arc<RnModel>>> = OnceLock::new();
    static CACHE_BD: OnceLock<Option<Arc<RnModel>>> = OnceLock::new();
    let cache = if kind == "bd" { &CACHE_BD } else { &CACHE_SH };
    cache.get_or_init(|| {
        let txt = if kind == "bd" { MODEL_BD } else { MODEL_SH };
        parse_rn_model(txt).map(Arc::new)
    }).clone()
}

fn act_apply(act: u8, x: f32) -> f32 {
    match act {
        ACT_SIGMOID => 0.5 + 0.5 * (0.5 * x).tanh(),
        ACT_RELU => x.max(0.0),
        _ => x.tanh(),
    }
}
const W_SCALE: f32 = 1.0 / 256.0;

fn compute_dense(layer: &DenseLayer, input: &[f32], output: &mut [f32]) {
    let n = layer.nb_neurons;
    let m = layer.nb_inputs;
    for i in 0..n {
        let mut sum = layer.bias[i];
        for j in 0..m {
            sum += layer.weights[j * n + i] * input.get(j).copied().unwrap_or(0.0);
        }
        output[i] = act_apply(layer.activation, W_SCALE * sum);
    }
}

fn compute_gru(gru: &GruLayer, state: &mut [f32], input: &[f32]) {
    let n = gru.nb_neurons;
    let m = gru.nb_inputs;
    let mut z = vec![0.0f32; n];
    let mut r = vec![0.0f32; n];
    let mut h = vec![0.0f32; n];
    let idx_in = |g: usize, neuron: usize, k: usize| (g * n + neuron) * m + k;
    let idx_rec = |g: usize, neuron: usize, k: usize| (g * n + neuron) * n + k;
    for i in 0..n {
        let mut s = gru.bias[i];
        for k in 0..m { s += gru.input_w[idx_in(0, i, k)] * input.get(k).copied().unwrap_or(0.0); }
        for k in 0..n { s += gru.recur_w[idx_rec(0, i, k)] * state[k]; }
        z[i] = act_apply(ACT_SIGMOID, W_SCALE * s);
    }
    for i in 0..n {
        let mut s = gru.bias[n + i];
        for k in 0..m { s += gru.input_w[idx_in(1, i, k)] * input.get(k).copied().unwrap_or(0.0); }
        for k in 0..n { s += gru.recur_w[idx_rec(1, i, k)] * state[k]; }
        r[i] = act_apply(ACT_SIGMOID, W_SCALE * s);
    }
    for i in 0..n {
        let mut s = gru.bias[2 * n + i];
        for k in 0..m { s += gru.input_w[idx_in(2, i, k)] * input.get(k).copied().unwrap_or(0.0); }
        for k in 0..n { s += gru.recur_w[idx_rec(2, i, k)] * state[k] * r[k]; }
        let a = act_apply(gru.activation, W_SCALE * s);
        h[i] = z[i] * state[i] + (1.0 - z[i]) * a;
    }
    state[..n].copy_from_slice(&h);
}

// ---- pitch helpers (direct ports of the CELT routines in af_arnndn.c) ----

fn inner_prod(x: &[f32], y: &[f32], n: usize) -> f32 {
    let mut s = 0.0f32;
    for i in 0..n { s += x[i] * y[i]; }
    s
}
fn pitch_xcorr(x: &[f32], y: &[f32], xcorr: &mut [f32], len: usize, max_pitch: usize) {
    for i in 0..max_pitch {
        let mut s = 0.0f32;
        for j in 0..len { s += x[j] * y[j + i]; }
        xcorr[i] = s;
    }
}
fn celt_autocorr(x: &[f32], ac: &mut [f32], lag: usize, n: usize) {
    // overlap == 0 path of the original
    let fast_n = n - lag;
    pitch_xcorr(x, x, ac, fast_n, lag + 1);
    for k in 0..=lag {
        let mut d = 0.0f32;
        let mut i = k + fast_n;
        while i < n { d += x[i] * x[i - k]; i += 1; }
        ac[k] += d;
    }
}
fn celt_lpc(lpc: &mut [f32], ac: &[f32], p: usize) {
    let mut err = ac[0];
    for v in lpc.iter_mut() { *v = 0.0; }
    if ac[0] != 0.0 {
        for i in 0..p {
            let mut rr = 0.0f32;
            for j in 0..i { rr += lpc[j] * ac[i - j]; }
            rr += ac[i + 1];
            let r = -rr / err;
            lpc[i] = r;
            let mut j = 0usize;
            while j < (i + 1) >> 1 {
                let tmp1 = lpc[j];
                let tmp2 = lpc[i - 1 - j];
                lpc[j] = tmp1 + r * tmp2;
                lpc[i - 1 - j] = tmp2 + r * tmp1;
                j += 1;
            }
            err -= r * r * err;
            if err < 0.001 * ac[0] { break; }
        }
    }
}
fn celt_fir5(x: &mut [f32], num: &[f32], n: usize) {
    let mut mem = [0.0f32; 5];
    let (num0, num1, num2, num3, num4) = (num[0], num[1], num[2], num[3], num[4]);
    let (mut m0, mut m1, mut m2, mut m3, mut m4) = (mem[0], mem[1], mem[2], mem[3], mem[4]);
    for i in 0..n {
        let xi = x[i];
        let sum = xi + num0 * m0 + num1 * m1 + num2 * m2 + num3 * m3 + num4 * m4;
        m4 = m3; m3 = m2; m2 = m1; m1 = m0; m0 = xi;
        x[i] = sum;
    }
    mem = [m0, m1, m2, m3, m4];
    let _ = mem;
}
fn pitch_downsample(x: &[f32], x_lp: &mut [f32], len: usize) {
    // C == 1 path
    let mut i = 1usize;
    while i < len >> 1 {
        x_lp[i] = 0.5 * (0.5 * (x[2 * i - 1] + x[2 * i + 1]) + x[2 * i]);
        i += 1;
    }
    x_lp[0] = 0.5 * (0.5 * x[1] + x[0]);
    let half = len >> 1;
    let mut ac = [0.0f32; 5];
    celt_autocorr(x_lp, &mut ac, 4, half);
    ac[0] *= 1.0001;
    for i in 1..=4 { let f = 0.008 * i as f32; ac[i] -= ac[i] * f * f; }
    let mut lpc = [0.0f32; 4];
    celt_lpc(&mut lpc, &ac, 4);
    let mut tmp = 1.0f32;
    for i in 0..4 { tmp *= 0.9; lpc[i] *= tmp; }
    let c1 = 0.8f32;
    let lpc2 = [lpc[0] + 0.8, lpc[1] + c1 * lpc[0], lpc[2] + c1 * lpc[1], lpc[3] + c1 * lpc[2], c1 * lpc[3]];
    celt_fir5(x_lp, &lpc2, half);
}
fn dual_inner_prod(x: &[f32], y1: &[f32], y2: &[f32], n: usize, out1: &mut f32, out2: &mut f32) {
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    for i in 0..n { s1 += x[i] * y1[i]; s2 += x[i] * y2[i]; }
    *out1 = s1; *out2 = s2;
}
fn compute_pitch_gain(xy: f32, xx: f32, yy: f32) -> f32 { xy / (1.0 + xx * yy).sqrt() }
const SECOND_CHECK: [usize; 16] = [0, 0, 3, 2, 3, 2, 5, 2, 3, 2, 3, 2, 5, 2, 3, 2];

fn find_best_pitch(xcorr: &[f32], y: &[f32], len: usize, max_pitch: usize, best_pitch: &mut [i32; 2]) {
    let mut best_num = [-1.0f32, -1.0];
    let mut best_den = [0.0f32, 0.0];
    best_pitch[0] = 0;
    best_pitch[1] = 1;
    let mut syy = 1.0f32;
    for j in 0..len { syy += y[j] * y[j]; }
    for i in 0..max_pitch {
        if xcorr[i] > 0.0 {
            let x16 = xcorr[i] * 1e-12;
            let num = x16 * x16;
            if num * best_den[1] > best_num[1] * syy {
                if num * best_den[0] > best_num[0] * syy {
                    best_num[1] = best_num[0];
                    best_den[1] = best_den[0];
                    best_pitch[1] = best_pitch[0];
                    best_num[0] = num;
                    best_den[0] = syy;
                    best_pitch[0] = i as i32;
                } else {
                    best_num[1] = num;
                    best_den[1] = syy;
                    best_pitch[1] = i as i32;
                }
            }
        }
        syy += y[i + len] * y[i + len] - y[i] * y[i];
        if syy < 1.0 { syy = 1.0; }
    }
}

fn pitch_search(x: &[f32], y: &[f32], len: usize, max_pitch: usize) -> i32 {
    let mut x_lp4 = vec![0.0f32; RN_WINDOW];
    let mut y_lp4 = vec![0.0f32; RN_WINDOW];
    let mut xcorr = vec![0.0f32; RN_WINDOW];
    let lag = len + max_pitch;
    for j in 0..(len >> 2) { x_lp4[j] = x[2 * j]; }
    for j in 0..(lag >> 2) { y_lp4[j] = y[2 * j]; }
    pitch_xcorr(&x_lp4, &y_lp4, &mut xcorr, len >> 2, max_pitch >> 2);
    let mut best = [0i32; 2];
    find_best_pitch(&xcorr, &y_lp4, len >> 2, max_pitch >> 2, &mut best);
    for i in 0..(max_pitch >> 1) {
        xcorr[i] = 0.0;
        if (i as i32 - 2 * best[0]).abs() > 2 && (i as i32 - 2 * best[1]).abs() > 2 { continue; }
        let s = inner_prod(x, &y[i..], len >> 1);
        xcorr[i] = s.max(-1.0);
    }
    find_best_pitch(&xcorr, y, len >> 1, max_pitch >> 1, &mut best);
    let mut offset = 0i32;
    let bp = best[0];
    if bp > 0 && bp < (max_pitch >> 1) as i32 - 1 {
        let a = xcorr[(bp - 1) as usize];
        let b = xcorr[bp as usize];
        let c = xcorr[(bp + 1) as usize];
        if c - a > 0.7 * (b - a) { offset = 1; }
        else if a - c > 0.7 * (b - c) { offset = -1; }
    }
    2 * best[0] - offset
}

fn remove_doubling(x_full: &[f32], maxperiod_in: i32, minperiod_in: i32, n_in: usize,
                   t0: &mut i32, prev_period: i32, prev_gain: f32) -> f32 {
    let minperiod0 = minperiod_in;
    let maxperiod = (maxperiod_in / 2) as usize;
    let minperiod = (minperiod_in / 2) as usize;
    let mut t0v = (*t0 / 2) as usize;
    let prev_p = (prev_period / 2) as i32;
    let n = n_in / 2;
    // x points at x_full[maxperiod]; access via base offset
    let base = maxperiod;
    let at = |idx: i64| -> f32 { x_full[(base as i64 + idx) as usize] };
    if t0v >= maxperiod { t0v = maxperiod - 1; }
    let mut t = t0v;
    let slice = |off: i64| -> Vec<f32> { (0..n as i64).map(|i| at(off + i)).collect() };
    let x0 = slice(0);
    let xm = slice(-(t0v as i64));
    let (mut xx, mut xy) = (0.0f32, 0.0f32);
    dual_inner_prod(&x0, &x0, &xm, n, &mut xx, &mut xy);
    let mut yy_lookup = vec![0.0f32; RN_PITCH_MAX as usize + 1];
    yy_lookup[0] = xx;
    let mut yy = xx;
    for i in 1..=maxperiod {
        let xmim = at(-(i as i64));
        let xnmi = at((n - i) as i64);
        yy = yy + xmim * xmim - xnmi * xnmi;
        yy_lookup[i] = yy.max(0.0);
    }
    yy = yy_lookup[t0v];
    let (mut best_xy, mut best_yy) = (xy, yy);
    let mut g = compute_pitch_gain(xy, xx, yy);
    let g0 = g;
    for k in 2..=15usize {
        let t1 = ((2 * t0v + k) / (2 * k)) as i32;
        if t1 < minperiod as i32 { break; }
        let t1b = if k == 2 {
            if t1 as usize + t0v > maxperiod { t0v as i32 } else { (t0v as i32) + t1 }
        } else { ((2 * SECOND_CHECK[k] * t0v + k) / (2 * k)) as i32 };
        let xs1 = slice(-(t1 as i64));
        let xs2 = slice(-(t1b as i64));
        let (mut xy1, mut xy2) = (0.0f32, 0.0f32);
        dual_inner_prod(&x0, &xs1, &xs2, n, &mut xy1, &mut xy2);
        xy1 = 0.5 * (xy1 + xy2);
        let yy1 = 0.5 * (yy_lookup[t1 as usize] + yy_lookup[t1b as usize]);
        let g1 = compute_pitch_gain(xy1, xx, yy1);
        let cont = if (t1 - prev_p).abs() <= 1 { prev_gain }
            else if (t1 - prev_p).abs() <= 2 && 5 * (k as i32) * (k as i32) < t0v as i32 { prev_gain * 0.5 }
            else { 0.0 };
        let mut thresh = (0.7 * g0 - cont).max(0.3);
        if (t1 as usize) < 3 * minperiod {
            thresh = (0.85 * g0 - cont).max(0.4);
        } else if (t1 as usize) < 2 * minperiod {
            thresh = (0.9 * g0 - cont).max(0.5);
        }
        if g1 > thresh {
            best_xy = xy1;
            best_yy = yy1;
            t = t1 as usize;
            g = g1;
        }
    }
    best_xy = best_xy.max(0.0);
    let mut pg = if best_yy <= best_xy { 1.0 } else { best_xy / (best_yy + 1.0) };
    let mut xcorr = [0.0f32; 3];
    for k in 0..3 {
        let off = -((t + k) as i64 - 1);
        let xs = slice(off);
        xcorr[k] = inner_prod(&x0, &xs, n);
    }
    let offset = if (xcorr[2] - xcorr[0]) > 0.7 * (xcorr[1] - xcorr[0]) { 1 }
        else if (xcorr[0] - xcorr[2]) > 0.7 * (xcorr[1] - xcorr[2]) { -1 }
        else { 0 };
    if pg > g { pg = g; }
    let mut new_t0 = (2 * t) as i32 + offset;
    if new_t0 < minperiod0 { new_t0 = minperiod0; }
    *t0 = new_t0;
    pg
}

fn band_energy(x: &[Cpx]) -> [f32; RN_BANDS] {
    let mut sum = [0.0f32; RN_BANDS];
    for i in 0..RN_BANDS - 1 {
        let bs = (RN_EBAND[i + 1] - RN_EBAND[i]) << 2;
        let start = RN_EBAND[i] << 2;
        for j in 0..bs {
            let frac = j as f32 / bs as f32;
            let tmp = x[start + j].norm2();
            sum[i] += (1.0 - frac) * tmp;
            sum[i + 1] += frac * tmp;
        }
    }
    sum[0] *= 2.0;
    sum[RN_BANDS - 1] *= 2.0;
    sum
}
fn band_corr(x: &[Cpx], p: &[Cpx]) -> [f32; RN_BANDS] {
    let mut sum = [0.0f32; RN_BANDS];
    for i in 0..RN_BANDS - 1 {
        let bs = (RN_EBAND[i + 1] - RN_EBAND[i]) << 2;
        let start = RN_EBAND[i] << 2;
        for j in 0..bs {
            let frac = j as f32 / bs as f32;
            let tmp = x[start + j].re * p[start + j].re + x[start + j].im * p[start + j].im;
            sum[i] += (1.0 - frac) * tmp;
            sum[i + 1] += frac * tmp;
        }
    }
    sum[0] *= 2.0;
    sum[RN_BANDS - 1] *= 2.0;
    sum
}
fn interp_band_gain(g: &mut [f32], band_e: &[f32]) {
    for v in g.iter_mut() { *v = 0.0; }
    for i in 0..RN_BANDS - 1 {
        let bs = (RN_EBAND[i + 1] - RN_EBAND[i]) << 2;
        let start = RN_EBAND[i] << 2;
        for j in 0..bs {
            let frac = j as f32 / bs as f32;
            g[start + j] = (1.0 - frac) * band_e[i] + frac * band_e[i + 1];
        }
    }
}

struct RnState {
    vad: Vec<f32>,
    noise: Vec<f32>,
    denoise: Vec<f32>,
}

struct RnProcessor {
    model: Arc<RnModel>,
    window: Vec<f32>,
    dct_table: [[f32; RN_BANDS]; RN_BANDS],
    analysis_mem: [f32; RN_FRAME],
    synthesis_mem: [f32; RN_FRAME],
    cepstral_mem: [[f32; RN_BANDS]; RN_CEPS_MEM],
    memid: usize,
    pitch_buf: [f32; RN_PITCH_BUF],
    last_gain: f32,
    last_period: i32,
    mem_hp: [f32; 2],
    lastg: [f32; RN_BANDS],
    history: [f32; RN_FRAME],
    rnn: RnState,
    mix: f32,
}

impl RnProcessor {
    fn new(model: Arc<RnModel>, mix: f32) -> Self {
        let mut window = vec![0.0f32; RN_WINDOW];
        for i in 0..RN_FRAME {
            let s = (0.5 * std::f32::consts::PI * (i as f32 + 0.5) / RN_FRAME as f32).sin();
            window[i] = (0.5 * std::f32::consts::PI * s * s).sin();
            window[RN_WINDOW - 1 - i] = window[i];
        }
        let mut dct_table = [[0.0f32; RN_BANDS]; RN_BANDS];
        for j in 0..RN_BANDS {
            for i in 0..RN_BANDS {
                let mut v = ((i as f32 + 0.5) * j as f32 * std::f32::consts::PI / RN_BANDS as f32).cos();
                if j == 0 { v *= 0.5f32.sqrt(); }
                dct_table[j][i] = v;
            }
        }
        let m = model.clone();
        Self {
            rnn: RnState {
                vad: vec![0.0; m.vad_gru.nb_neurons],
                noise: vec![0.0; m.noise_gru.nb_neurons],
                denoise: vec![0.0; m.denoise_gru.nb_neurons],
            },
            model,
            window, dct_table,
            analysis_mem: [0.0; RN_FRAME],
            synthesis_mem: [0.0; RN_FRAME],
            cepstral_mem: [[0.0; RN_BANDS]; RN_CEPS_MEM],
            memid: 0,
            pitch_buf: [0.0; RN_PITCH_BUF],
            last_gain: 0.0,
            last_period: 0,
            mem_hp: [0.0; 2],
            lastg: [0.0; RN_BANDS],
            history: [0.0; RN_FRAME],
            mix,
        }
    }

    fn dct22(&self, inp: &[f32], out: &mut [f32]) {
        let scale = (2.0f32 / RN_BANDS as f32).sqrt();
        for i in 0..RN_BANDS {
            let mut sum = 0.0f32;
            for j in 0..RN_BANDS { sum += inp[j] * self.dct_table[i][j]; }
            out[i] = sum * scale;
        }
    }

    fn frame_analysis(&mut self, inp: &[f32]) -> (Vec<Cpx>, [f32; RN_BANDS]) {
        let mut x = vec![0.0f32; RN_WINDOW];
        x[..RN_FRAME].copy_from_slice(&self.analysis_mem);
        x[RN_FRAME..].copy_from_slice(&inp[..RN_FRAME]);
        self.analysis_mem.copy_from_slice(&inp[..RN_FRAME]);
        for i in 0..RN_WINDOW { x[i] *= self.window[i]; }
        let spec_in: Vec<Cpx> = x.iter().map(|&v| Cpx::new(v, 0.0)).collect();
        let full = fft(&spec_in, false);
        let ex = band_energy(&full[..RN_FREQ]);
        (full[..RN_FREQ].to_vec(), ex)
    }

    fn frame_synthesis(&mut self, y: &[Cpx]) -> Vec<f32> {
        // inverse transform (Hermitian completion), /WINDOW via fft inverse scaling
        let mut full = vec![Cpx::default(); RN_WINDOW];
        full[..RN_FREQ].copy_from_slice(y);
        for i in RN_FREQ..RN_WINDOW {
            full[i] = Cpx::new(y[RN_WINDOW - i].re, -y[RN_WINDOW - i].im);
        }
        let t = fft(&full, true);
        let mut x: Vec<f32> = t.iter().map(|c| c.re).collect();
        for i in 0..RN_WINDOW { x[i] *= self.window[i]; }
        for i in 0..RN_FRAME { x[i] += self.synthesis_mem[i]; }
        let out: Vec<f32> = x[..RN_FRAME].to_vec();
        self.synthesis_mem.copy_from_slice(&x[RN_FRAME..]);
        let imix = 1.0 - self.mix.max(0.0);
        if imix > 0.0 {
            out.iter().enumerate().map(|(i, &v)| v * self.mix + self.history[i] * imix).collect()
        } else { out }
    }

    /// Returns true when the frame was (near-)silent and features were zeroed.
    fn compute_frame_features(&mut self, xin: &[f32], x_spec: &mut Vec<Cpx>, ex: &mut [f32; RN_BANDS],
                              p_spec: &mut Vec<Cpx>, ep: &mut [f32; RN_BANDS], exp: &mut [f32; RN_BANDS],
                              features: &mut [f32; RN_FEATURES]) -> bool {
        let (spec, e) = self.frame_analysis(xin);
        *x_spec = spec;
        *ex = e;
        // pitch history shift
        self.pitch_buf.copy_within(RN_FRAME.., 0);
        self.pitch_buf[RN_PITCH_BUF - RN_FRAME..].copy_from_slice(&xin[..RN_FRAME]);
        let mut lp = vec![0.0f32; RN_PITCH_BUF / 2];
        pitch_downsample(&self.pitch_buf.clone(), &mut lp, RN_PITCH_BUF);
        let pitch_off = (RN_PITCH_MAX >> 1) as usize;
        let mut pitch_index = pitch_search(&lp[pitch_off..], &lp, RN_PITCH_FRAME, (RN_PITCH_MAX - 3 * RN_PITCH_MIN) as usize);
        pitch_index = RN_PITCH_MAX - pitch_index;
        let gain = remove_doubling(&lp, RN_PITCH_MAX, RN_PITCH_MIN, RN_PITCH_FRAME, &mut pitch_index, self.last_period, self.last_gain);
        self.last_period = pitch_index;
        self.last_gain = gain;
        // pitch-synchronous frame
        let mut p = vec![0.0f32; RN_WINDOW];
        let start = (RN_PITCH_BUF - RN_WINDOW) as i32 - pitch_index;
        for i in 0..RN_WINDOW {
            let idx = start + i as i32;
            p[i] = if idx >= 0 && (idx as usize) < RN_PITCH_BUF { self.pitch_buf[idx as usize] } else { 0.0 };
        }
        for i in 0..RN_WINDOW { p[i] *= self.window[i]; }
        let pspec_in: Vec<Cpx> = p.iter().map(|&v| Cpx::new(v, 0.0)).collect();
        let pfull = fft(&pspec_in, false);
        *p_spec = pfull.clone();
        *ep = band_energy(&pfull[..RN_FREQ]);
        let mut ec = band_corr(x_spec, &pfull[..RN_FREQ]);
        for i in 0..RN_BANDS { ec[i] /= (0.001 + ex[i] * ep[i]).sqrt(); }
        *exp = ec;
        let mut tmp = [0.0f32; RN_BANDS];
        self.dct22(&ec, &mut tmp);
        for i in 0..RN_DELTA { features[RN_BANDS + 2 * RN_DELTA + i] = tmp[i]; }
        features[RN_BANDS + 2 * RN_DELTA] -= 1.3;
        features[RN_BANDS + 2 * RN_DELTA + 1] -= 0.9;
        features[RN_BANDS + 3 * RN_DELTA] = 0.01 * (pitch_index - 300) as f32;
        // log band energies with follow/max clamping
        let mut ly = [0.0f32; RN_BANDS];
        let mut log_max = -2.0f32;
        let mut follow = -2.0f32;
        let mut total_e = 0.0f32;
        for i in 0..RN_BANDS {
            let mut v = (1e-2 + ex[i]).log10();
            v = v.max((log_max - 7.0).max(follow - 1.5));
            ly[i] = v;
            log_max = log_max.max(v);
            follow = (follow - 1.5).max(v);
            total_e += ex[i];
        }
        if total_e < 0.04 {
            for v in features.iter_mut() { *v = 0.0; }
            return true;
        }
        let mut ceps = [0.0f32; RN_BANDS];
        self.dct22(&ly, &mut ceps);
        ceps[0] -= 12.0;
        ceps[1] -= 4.0;
        let memid = self.memid;
        let c0 = ceps;
        let c1 = self.cepstral_mem[(memid + RN_CEPS_MEM - 1) % RN_CEPS_MEM];
        let c2 = self.cepstral_mem[(memid + RN_CEPS_MEM - 2) % RN_CEPS_MEM];
        self.cepstral_mem[memid] = ceps;
        self.memid += 1;
        for i in 0..RN_DELTA {
            features[i] = c0[i] + c1[i] + c2[i];
            features[RN_BANDS + i] = c0[i] - c2[i];
            features[RN_BANDS + RN_DELTA + i] = c0[i] - 2.0 * c1[i] + c2[i];
        }
        for i in RN_DELTA..RN_BANDS { features[i] = ceps[i]; }
        if self.memid == RN_CEPS_MEM { self.memid = 0; }
        // spectral variability
        let mut variability = 0.0f32;
        for i in 0..RN_CEPS_MEM {
            let mut mindist = 1e15f32;
            for j in 0..RN_CEPS_MEM {
                if j == i { continue; }
                let mut dist = 0.0f32;
                for k in 0..RN_BANDS {
                    let d = self.cepstral_mem[i][k] - self.cepstral_mem[j][k];
                    dist += d * d;
                }
                if dist < mindist { mindist = dist; }
            }
            variability += mindist;
        }
        features[RN_BANDS + 3 * RN_DELTA + 1] = variability / RN_CEPS_MEM as f32 - 2.1;
        false
    }

    fn compute_rnn(&mut self, features: &[f32; RN_FEATURES]) -> [f32; RN_BANDS] {
        let m = &self.model;
        let mut dense_out = vec![0.0f32; m.input_dense.nb_neurons];
        compute_dense(&m.input_dense, features, &mut dense_out);
        compute_gru(&m.vad_gru, &mut self.rnn.vad, &dense_out);
        let mut vad_out = vec![0.0f32; 1];
        compute_dense(&m.vad_output, &self.rnn.vad.clone(), &mut vad_out);
        let _ = vad_out;
        let mut noise_input = Vec::with_capacity(m.noise_gru.nb_inputs);
        noise_input.extend_from_slice(&dense_out);
        noise_input.extend_from_slice(&self.rnn.vad);
        noise_input.extend_from_slice(features);
        compute_gru(&m.noise_gru, &mut self.rnn.noise, &noise_input);
        let mut denoise_input = Vec::with_capacity(m.denoise_gru.nb_inputs);
        denoise_input.extend_from_slice(&self.rnn.vad);
        denoise_input.extend_from_slice(&self.rnn.noise);
        denoise_input.extend_from_slice(features);
        compute_gru(&m.denoise_gru, &mut self.rnn.denoise, &denoise_input);
        let mut gains = [0.0f32; RN_BANDS];
        let mut gbuf = vec![0.0f32; m.denoise_output.nb_neurons];
        compute_dense(&m.denoise_output, &self.rnn.denoise.clone(), &mut gbuf);
        gains.copy_from_slice(&gbuf[..RN_BANDS]);
        gains
    }

    fn pitch_filter(&self, x: &mut [Cpx], p: &[Cpx], ex: &[f32; RN_BANDS], ep: &[f32; RN_BANDS],
                    exp: &[f32; RN_BANDS], g: &[f32; RN_BANDS]) {
        let mut r = [0.0f32; RN_BANDS];
        for i in 0..RN_BANDS {
            r[i] = if exp[i] > g[i] { 1.0 } else {
                let e2 = exp[i] * exp[i];
                let g2 = g[i] * g[i];
                (e2 * (1.0 - g2) / (0.001 + g2 * (1.0 - e2))).clamp(0.0, 1.0).sqrt()
            };
            r[i] *= (ex[i] / (1e-8 + ep[i])).sqrt();
        }
        let mut rf = vec![0.0f32; RN_FREQ];
        interp_band_gain(&mut rf, &r);
        for i in 0..RN_FREQ { x[i] = x[i].add(p[i].scale(rf[i])); }
        let new_e = band_energy(&x[..RN_FREQ]);
        let mut norm = [0.0f32; RN_BANDS];
        for i in 0..RN_BANDS { norm[i] = (ex[i] / (1e-8 + new_e[i])).sqrt(); }
        let mut normf = vec![0.0f32; RN_FREQ];
        interp_band_gain(&mut normf, &norm);
        for i in 0..RN_FREQ { x[i] = x[i].scale(normf[i]); }
    }

    /// Process one 480-sample frame at 48 kHz. Input must be exactly RN_FRAME long.
    fn process_frame(&mut self, inp: &[f32]) -> Vec<f32> {
        // the reference applies a gentle fixed high-pass before feature extraction
        let mut xframe = inp.to_vec();
        {
            let (b0, b1) = (-2.0f32, 1.0f32);
            let (a0, a1) = (-1.99599f32, 0.99600f32);
            let mut mem = self.mem_hp;
            for v in xframe.iter_mut() {
                let xi = *v;
                let yi = xi + mem[0];
                mem[0] = mem[1] + (b0 * xi - a0 * yi);
                mem[1] = b1 * xi - a1 * yi;
                *v = yi;
            }
            self.mem_hp = mem;
        }
        let mut x_spec = vec![Cpx::default(); RN_FREQ];
        let mut p_spec = vec![Cpx::default(); RN_FREQ];
        let mut ex = [0.0f32; RN_BANDS];
        let mut ep = [0.0f32; RN_BANDS];
        let mut exp = [0.0f32; RN_BANDS];
        let mut features = [0.0f32; RN_FEATURES];
        let silence = self.compute_frame_features(&xframe, &mut x_spec, &mut ex, &mut p_spec, &mut ep, &mut exp, &mut features);
        if !silence {
            let mut g = self.compute_rnn(&features);
            let p_full: Vec<Cpx> = p_spec.clone();
            self.pitch_filter(&mut x_spec, &p_full, &ex, &ep, &exp, &g);
            for i in 0..RN_BANDS {
                g[i] = g[i].max(0.6 * self.lastg[i]);
                self.lastg[i] = g[i];
            }
            let mut gf = vec![0.0f32; RN_FREQ];
            interp_band_gain(&mut gf, &g);
            for i in 0..RN_FREQ { x_spec[i] = x_spec[i].scale(gf[i]); }
        }
        let out = self.frame_synthesis(&x_spec);
        self.history.copy_from_slice(&inp[..RN_FRAME]);
        out
    }
}

/// Offline RNNoise on whole channels (any sample rate): resample → 48 kHz → process → back.
fn rnnoise_process(channels: &[Vec<f32>], sr: u32, kind: &str, mix: f32) -> Option<Vec<Vec<f32>>> {
    let model = rn_model(kind)?;
    let mut out_ch: Vec<Vec<f32>> = Vec::with_capacity(channels.len());
    for ch in channels {
        let at48: Vec<f32> = if sr == 48000 { ch.clone() } else { resample_sinc(ch, sr, 48000) };
        let target_len = at48.len();
        let mut proc = RnProcessor::new(model.clone(), mix);
        let mut out48: Vec<f32> = Vec::with_capacity(target_len);
        let mut pos = 0usize;
        while pos < target_len {
            let mut frame = vec![0.0f32; RN_FRAME];
            let take = (target_len - pos).min(RN_FRAME);
            frame[..take].copy_from_slice(&at48[pos..pos + take]);
            let o = proc.process_frame(&frame);
            out48.extend_from_slice(&o[..take]);
            pos += RN_FRAME;
        }
        out48.truncate(target_len);
        let back = if sr == 48000 { out48 } else {
            let mut r = resample_sinc(&out48, 48000, sr);
            r.resize(ch.len(), 0.0);
            r
        };
        out_ch.push(back);
    }
    Some(out_ch)
}

/// Streaming RNNoise wrapper for the live path (mono, any rate, with resampling).
struct LiveRn {
    proc: RnProcessor,
    in_q: VecDeque<f32>,
    res_in: Option<StreamResampler>,
    res_out: Option<StreamResampler>,
    sr: u32,
}
impl LiveRn {
    fn new(kind: &str, mix: f32) -> Option<Self> {
        let model = rn_model(kind)?;
        Some(Self { proc: RnProcessor::new(model, mix), in_q: VecDeque::new(), res_in: None, res_out: None, sr: 48000 })
    }
    fn ensure_rate(&mut self, sr: u32) {
        if self.sr != sr || self.res_in.is_none() && sr != 48000 {
            self.sr = sr;
            if sr != 48000 {
                self.res_in = Some(StreamResampler::new(sr, 48000));
                self.res_out = Some(StreamResampler::new(48000, sr));
            } else {
                self.res_in = None;
                self.res_out = None;
            }
        }
    }
    fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        // NOTE: caller sets rate via ensure_rate before first push
        let at48: Vec<f32> = match &mut self.res_in {
            Some(r) => r.push(samples),
            None => samples.to_vec(),
        };
        self.in_q.extend(at48.iter().copied());
        let mut out48: Vec<f32> = Vec::new();
        while self.in_q.len() >= RN_FRAME {
            let frame: Vec<f32> = self.in_q.drain(..RN_FRAME).collect();
            let o = self.proc.process_frame(&frame);
            out48.extend_from_slice(&o);
        }
        match &mut self.res_out {
            Some(r) => r.push(&out48),
            None => out48,
        }
    }
}

// __MODELS_BEGIN__
// ---- Embedded RNNoise model weights (the original app's models/sh.rnnn + bd.rnnn,
// ---- embedded so this one file is fully self-contained) ----
const MODEL_SH: &str = r##"rnnoise-nu model file version 1
42 24 0
-16 13 24 36 -17 5 8 55 19 3 36 -72 41 11 7 1 57 -16 0 -16 7 9 7 -13 -28 17 9 -39 -10 -4 26 23 11 -16 -13 -58 58 -17 -7 3 28 -32 60 35 -26 6 13 -11 -15 2 68 -19 -40 25 -44 -5 26 10 22 -54 22 -18 0 7 40 31 18 49 -32 -53 22 -45 -50 8 50 -68 -10 -52 54 -37 -30 61 40 12 -33 -27 5 47 -28 -40 -17 13 -17 -71 -44 25 61 20 -8 29 -8 -55 -54 38 -6 0 66 -23 -9 -6 21 34 0 -46 22 -48 25 -26 -81 -32 -13 38 -15 10 8 28 59 66 6 -65 -2 -20 -68 -27 -2 16 8 27 26 -10 33 31 -30 9 114 -87 1 -12 80 -19 -66 86 1 6 -91 81 -51 -85 72 4 117 -121 -125 -125 -17 121 56 99 65 -3 -4 99 123 54 127 64 -32 -1 -53 -86 52 -65 72 115 33 -53 11 -40 -3 94 19 126 127 -122 9 52 127 100 -60 51 36 2 -128 73 -68 -69 29 -4 106 -115 -126 -52 29 127 29 52 -64 96 -115 -13 126 -47 -29 40 -59 -35 -59 0 -114 63 18 48 123 -121 -48 -87 -4 30 -125 66 30 73 -117 37 70 -95 -121 -23 110 110 13 -97 -18 58 -31 -30 53 -53 -69 -6 -5 17 46 8 63 -119 -44 -107 122 94 40 14 -112 -77 -66 85 -128 -126 48 32 121 -48 50 7 -27 13 9 3 -112 127 -86 62 -51 121 -127 -114 127 88 -8 -53 50 -10 -63 -39 127 61 -20 -29 -69 69 83 43 -124 87 -7 104 51 62 8 81 127 21 126 125 106 -41 -37 -124 58 39 1 126 -10 -47 53 -24 24 -23 -13 -23 -1 51 -23 9 127 89 -125 -125 127 127 -79 12 -20 83 1 19 51 27 -51 19 51 -23 -3 -39 -27 126 3 -30 99 35 122 -9 -109 71 9 40 116 90 -20 -118 109 32 71 48 -128 56 125 57 29 -107 -120 23 127 65 -121 80 94 89 -23 -124 81 36 8 113 80 124 -78 25 -110 -54 66 -8 -30 127 25 122 -11 55 127 -8 111 99 75 13 92 22 73 -24 34 -122 -123 -57 -47 -118 17 61 -6 48 -55 -1 127 108 78 6 -28 -32 60 -111 107 -75 1 113 -45 123 -11 -39 33 27 90 77 13 67 -6 90 -20 -15 100 114 120 114 124 -97 -126 -72 1 -128 -126 -35 -89 117 6 -103 -24 30 -21 -5 -56 76 104 -11 -34 46 -98 52 43 -88 39 41 114 -69 -9 17 -32 -88 -119 127 127 114 98 111 -16 8 117 -9 122 4 126 -97 -34 -128 50 -97 41 61 -71 127 -54 5 -71 31 21 -54 15 96 39 9 -27 121 8 -89 80 127 125 115 -128 -58 39 18 127 -56 47 -78 -26 26 119 95 -120 -128 -6 -128 122 -20 -125 -80 -37 -86 -6 43 -97 -101 124 89 87 102 125 -128 -118 -26 85 114 -101 127 -31 -48 -5 91 -66 -67 7 -86 96 9 -76 8 82 -47 -108 18 126 -128 -117 117 -77 -20 -23 81 41 -9 -28 127 127 -115 127 101 86 117 2 -106 -32 12 58 -52 -79 3 31 46 119 96 -45 -101 -70 -54 108 4 -45 -49 57 -128 86 55 -105 -126 120 71 -57 73 -20 -118 -109 -21 -74 -34 -18 127 -2 -70 -13 27 -21 45 -70 -96 17 97 37 32 3 102 -124 3 -25 -21 39 65 -2 -109 -19 58 -60 -97 2 127 100 -52 119 38 46 32 3 -91 12 12 87 -47 25 -58 -64 4 80 9 -4 -36 -20 -12 40 -11 4 31 51 124 61 57 -36 54 54 78 -46 -46 24 -49 -10 -1 3 -65 1 9 -59 110 -50 14 73 -33 -113 15 17 -47 -64 3 27 -37 7 57 17 -78 -14 -71 94 50 13 -50 82 21 -84 77 39 110 78 20 46 36 -71 -18 19 75 -20 47 9 0 120 86 -48 -69 29 -6 -69 -5 -5 23 32 -81 -116 34 3 121 -48 64 31 35 25 -63 11 -37 -6 -58 118 -70 59 -6 -75 11 -3 -29 -37 55 99 8 -20 81 -31 68 -31 43 -74 60 -27 1 58 118 -127 -114 -116 123 -13 7 21 127 27 -121 -14 -54 -128 98 -53 127 126 30 118 -57 124 -116 42 127 -128 -114 -117 123 23 58 70 127 3 -119 -119 25 -128 127 -82 127 64 -122 120 -31 126 -116 -64 124 -111 -102 -112 -33 26 77 31 42 -42 -82 -50 114 90 117 -44 127 71 -128 50 -71 3 82 -63 9 46 118 64 -59 -82 39 106 -113 11 107 59 84 -17 -18 -36 61 37 97 -51 22 -127 -50 -77 83 -6 -35 -77 124 73 75 89 74 -49 -29 54 99 -10 -39 -39 9 34 58 -23 -55 -30 -81 -99 -25 43 -123 127 0 124 123 78 -81 43 19 46 11 119 43 119 -16 7 49 -93 8 -125 127 -70 -15 27 73 -1 -31 -18 -9 -35 -46 -52 -34 1 -33 32 20 -22 -46 -33 91 44 -42 -38 56 -64 61 -38 28 80 -19 -14 -55 39 -10 65 58 -25 89 4 48 6 58 -15 -61 67 -128 -26 49
-29 -110 -15 27 -55 -124 82 -100 -127 -1 -121 -32 -64 -2 -55 104 -111 27 -33 42 82 -34 1 -82
24 24 0
6 91 -48 -46 101 -56 -50 -13 -33 -73 -123 79 -128 -75 28 -6 19 68 116 -16 -30 -108 -80 65 -42 -41 -58 66 -36 51 48 60 35 -99 -44 6 -86 -65 -61 14 -44 58 16 -37 -14 18 35 0 -41 18 -5 11 -35 11 8 29 -29 -63 6 87 75 -38 -13 -18 -40 -48 60 11 -26 -14 -30 -13 -89 -111 -56 34 -42 16 -85 17 40 -60 114 -121 -61 68 73 -5 106 -13 24 -56 71 7 50 -57 -13 -54 -59 -44 42 61 -119 -93 -28 -6 16 -32 34 -44 49 32 -50 17 -62 6 -52 -5 -13 41 -16 5 18 -44 89 0 -50 14 1 62 -27 -68 -33 14 -7 -22 8 -29 -54 -18 -27 69 -49 -80 63 30 127 26 -28 63 48 127 -2 28 125 29 124 119 -7 106 -26 -123 63 37 95 48 113 -6 7 74 127 74 51 48 -78 -1 -33 -11 125 -103 -10 -26 78 -6 35 -60 -87 105 -4 -38 -14 64 -17 33 -27 -21 5 -53 7 14 37 45 13 -80 2 -45 8 -60 -9 -47 67 -35 69 14 29 6 -75 -68 -92 99 4 -120 -63 -45 0 -5 -102 -30 44 0 -66 -13 -86 12 15 78 19 -85 -30 61 -112 19 -50 46 -75 27 126 -2 52 22 -71 14 -31 82 30 -22 47 -65 28 106 -12 -10 36 -4 -56 46 -27 -27 -13 -4 -6 -35 -58 2 52 -3 -13 -47 -41 11 -85 -44 12 24 80 -27 -32 8 125 -64 90 18 -60 -109 126 -59 64 72 -43 49 72 127 53 83 90 107 127 27 77 59 123 -8 113 12 41 97 28 -41 83 70 -50 57 -124 -62 7 32 127 2 35 113 121 -72 72 126 -104 -45 44 92 -30 111 -46 62 74 7 -106 -126 -113 -17 -65 -113 -111 111 -74 -80 90 -10 52 -115 85 -4 92 105 7 110 127 2 69 77 3 1 11 -75 -62 37 121 115 48 96 24 39 42 67 67 12 125 -34 35 7 40 -54 -72 10 44 25 35 -126 -36 -21 59 19 -44 -8 -45 -69 -1 -90 64 -75 85 70 85 51 30 10 41 78 -11 21 30 -45 3 14 10 -26 14 18 -67 -48 -76 27 -20 -21 -9 -77 2 127 -76 29 26 -30 127 5 41 121 127 31 -64 -39 4 -49 -121 6 69 -67 5 -122 -100 -18 -117 -23 -26 41 4 -96 -81 11 -9 -14 106 -97 65 -126 127 -20 44 8 -28 -40 -102 -56 30 -90 -90 11 5 -99 1 43 59 5 42 -39 -31 -17 94 -1 18 87 -24 -39 -19 52 -73 -17 79 4 -67 2 -117 10 -9 -14 -13 -25 127 -71 -79 29 -8 -90 26 35 -24 -30 -3 106 -6 -68 63 9 28 5 31 35 -74 -75 16 36 39 -122 11 3 43 74 -26 124 45 -15 42 64 -18 -58 54 41 -9 -40 -70 -1 -16 -33 -3 38 -25 -71 -31 34 8 -51 48 -33 -6 -44 25 -72 -6 62 -36 -69 -84 17 -56 -128 -109 -14 -60 -88 -52 -127 -125 90 -7 -73 -84 -28 -77 39 28 109 117 -124 -72 -1 43 12 44 -5 -44 -50 -6 95 69 -106 -6 -15 -14 11 -32 -57 53 31 12 -4 -35 -88 -2 16 38 9 74 24 24 13 -24 109 42 32 25 31 -22 -36 -57 -27 -1 -11 -3 -28 -23 17 19 60 29 -44 74 -86 19 -50 -6 -92 28 27 -68 -31 22 125 6 -64 -20 -124 -97 -30 -75 -37 25 -105 -61 -35 120 21 4 -41 -77 -75 54 -9 -118 -35 -112 58 -81 91 64 -122 -89 -70 18 62 105 -119 102 3 119 -17 2 99 40 -21 -9 -51 51 58 103 -87 -10 116 -101 8 -43 125 -125 -72 -49 -64 -9 -6 -81 -65 85 56 -20 -19 49 -108 -38 33 1 11 -56 -9 5 55 21 -9 42 -87 42 -11 68 -37 37 -30 -118 -82 -4 5 9 -120 0 33 11 98 -71 -87 -79 -49 15 37 -70 21 -30 -34 1 -49 1 -58 -3 -44 53 -11 63 -27 -3 0 55 37 58 32 -14 -2 36 52 0 6 -74 26 -8 6 95 77 -39 -63 -3 -64 -126 57 53 91 27 95 -15 23 57 -26 60 20 87 33 -26 -12 59 -58 55 -60 -18 77 -51 -4 -77 60 41 14 -5 -8 -18 -40 56 21 42 -7 18 -12 20 -44 -17 -44 -9 -6 29 -30 76 -49 76 10 -39 28 33 63 -66 -1 -23 25 63 -37 86 57 99 -23 -48 -49 -79 3 5 1 58 -9 -1 -81 -74 39 -2 -1 107 58 42 62 -1 -42 -3 -45 -9 -15 -53 -68 4 28 5 -68 -46 -41 73 -101 48 51 38 72 -41 -97 -82 20 64 44 28 -56 25 -22 42 -60 -7 -7 79 -26 -36 34 -35 -27 -26 23 53 30 24 -47 46 30 29 44 60 -19 57 70 10 55 -63 -41 9 -86 39 19 -61 29 21 -43 75 117 43 0 106 -126 -31 38 81 60 122 -38 7 -96 124 -46 -55 79 -116 4 -110 -15 86 -64 5 124 -41 -120 -3 114 -117 -34 -23 123 108 -43 -38 -78 82 -34 61 50 56 10 41 -25 47 -28 23 -65 82 -14 -85 61 -43 9 53 -76 0 108 127 40 82 120 126 126 -74 1 -111 -73 105 121 115 -8 120 81 127 58 127 127 127 122 119 -29 127 56 126 127 87 104 17 -81 -31 -113 119 -56 121 -101 72 28 -95 -102 81 115 59 126 91 -1 77 8 80 61 33 31 123 19 15 -99 21 -113 44 -127 -49 -106 23 -19 122 16 92 0 -42 110 94 -120 -81 -102 -12 94 -48 -3 -43 121 61 5 -107 -86 -77 -122 92 -40 -75 -2 26 14 -17 -76 -15 117 12 30 75 -102 -60 4 -44 8 1 -39 5 -127 -37 93 29 -52 -41 -35 -2 58 -17 -9 -9 -18 109 -92 -123 64 72 -13 116 28 -16 34 74 -117 27 44 -71 -33 -15 91 -119 -104 -106 77 -41 16 6 -44 -19 -88 0 7 -14 -123 -126 62 64 -53 63 87 23 51 101 87 59 -55 -12 9 -2 -86 35 -13 12 -21 76 14 28 -50 -111 52 50 -28 -56 60 -1 -89 68 30 -31 -51 -19 -20 -38 44 19 118 -2 -80 -49 52 -41 48 -10 -36 -87 -5 -99 -26 -32 62 -71 -97 -13 33 -15 124 44 35 -45 17 -127 -13 -95 21 -3 49 -42 -83 -103 118 -125 -117 -109 -56 -83 -105 -116 25 -17 -82 -56 -31 -13 -81 -108 66 -60 18 11 120 -123 -97 -70 57 14 95 -20 79 -13 10 100 24 -51 21 -2 39 46 2 -52 -14 -22 -23 33 3 24 1 -37 35 53 16 -74 39 -72 -32 -28 -70 101 -6 -11 49 46 60 -122 78 -5 32 -128 -50 -67 -42 8 82 78 127 64 -24 -48 115 -5 -34 -105 -33 -22 19 14 49 -4 -86 -5 -10 -8 -18 126 -53 113 -19 62 0 -50 -18 -55 -96 -17 -62 46 -9 -34 8 82 -126 -63 -3 81 37 94 -22 26 -33 78 -5 77 104 -37 -16 -125 5 -9 -30 18 -56 48 33 123 77 -33 127 -65 1 -85 -59 77 -5 39 -17 73 -32 7 -10 -12 -39 -68 92 -45 -45 -3 20 -83 -12 49 55 1 -36 -71 127 -9 62 -22 -25 55 35 -53 97 115 117 56 74 -35 -26 38 85 -81 -10 27 -36 -57 -36 -23 -13 -79 20 -63 61 22 -70 -59 17 34 -29 84 4 77 -7 34 -11 -40 -117 -37 -122 48 -12 -29 -1 68 72 -15 46 -94 53 94 -128 -105 -53 -50 -51 53 16 -9 126 93 -15 114 45 -48 -97 -121 28 -41 -47 -42 32 68 26 121 19 -84 -18 -84 55 -20 -25 38 -54 70 54 -78 62 11 33 -45 -13 24 10 115 -74 -62 68 15 -106 -8 -10 -126 -111 30 33 -31 123 47 81 56 10 94 -59 127 -9 -58 118 126 124 74 127 38 80 96 123 102 124 29 22 -40 65 86 1 -91 18 98 56 35 39 81 73 16 23 11 60 17 -9 100 13 52 -13 -59 -6 60 77 -85 10 46 -44 -4 32 -123 26 47 43 8 64 -71 -125 43 -14 -35 -52 63 -40 106 9 -109 62 37 -14 -58 -57 29 -54 -122 -68 -126 -101 66 120 -28 117 47 -42 -59 112 -99 98 -91 -25 52 -67 51 -27 73 15 -29 47 -117 71 -39 55 25 25 -124 -19 -32 106 -127 -105 102 -8 12 -87 9 -66 22 17 -113 113 49 19 2 -52 -21 -7 116 21 68 126 -75 -66 -109 34 -64 26 -67 -113 102 10 -37 -56 122 -115 7 19 101 61 106 127 18 -6 90 32 68 84 73 -38 50 -60 105 117 -14 28 42 -114 -53 56 37 -31 29 9 23 -89 -13 -123 25 -56 119 -124 124 125 -62 10 -15 127 14 108 -32 -17 54 -30 -47 26 -52 85 -49 -45 -126 70 -121 -69 87 62 -30 -72 32 -2
94 99 3 47 75 15 26 17 43 21 -51 -43 52 50 77 116 83 -33 5 -64 4 127 51 -27 80 30 -35 -21 13 27 -121 66 3 -36 -30 -96 -13 -24 -49 32 52 -14 7 -91 31 -72 -54 -34 72 -111 21 -101 106 1 -97 127 127 86 21 -88 -4 21 127 -85 115 90 -72 -36 -73 127 -104 -101 -25 -76 38 -75 -32 -123 -75 -96 -103 -63 -64 50 87 -123 -47 -53 -108 -112 -5 -64 -57 -120 -126 -25 58 -50 43 -56 -31 -59 109 10 18 -75 -25 -57 50 -33 11 -43 -31 44 49 28 -42 -92 48 -13 -17 66 20 3 -56 -59 17 27 -15 31 45 82 -8 17 -1 -54 44 10 54 -74 31 0 63 -38 -115 127 44 -83 -128 -123 -21 -87 -109 127 -128 110 114 61 -128 -91 -127 37 49 1 -25 106 45 -125 36 78 21 68 -39 43 17 2 -27 -74 10 75 35 -48 -4 1 62 26 -31 85 -114 -119 -25 -21 4 48 5 -97 53 -51 -93 -16 17 -109 -100 66 97 73 115 45 91 33 -18 -125 22 80 -121 -121 -49 -115 68 -97 -27 -5 -83 -69 -89 -55 -20 92 67 -103 -84 -127 -98 -109 -72 -52 -107 -126 -22 -66 25 -2 27 53 10 -22 -16 24 40 -10 -117 76 -47 -123 0 -76 -30 19 -3 -77 52 -96 47 -48 -92 19 118 13 -116 -125 18 -49 -70 42 22 0 20 17 15 9 -11 -58 4 -9 51 -77 75 3 26 125 -5 61 -75 52 52 51 16 45 71 28 26 114 -20 65 -37 -10 36 -19 -39 77 35 -10 61 93 -82 42 -57 -14 -30 -8 13 9 13 -26 -9 -18 35 -25 88 -1 23 -39 43 37 0 28 18 -61 26 -44 83 53 15 90 90 118 80 44 -4 26 82 26 47 47 -30 -35 -2 79 -55 -61 88 -13 -50 94 127 -25 -19 76 -1 -53 -48 -128 -40 -107 121 96 103 70 42 -24 65 77 58 14 10 21 -12 -27 71 -26 -79 -51 -26 -49 0 -5 -2 -52 13 -53 -14 63 -59 -89 -7 13 68 -41 -42 75 -103 71 -76 76 84 -20 -39 15 -74 120 -35 -10 -127 -38 -127 -74 -38 -8 106 -46 112 64 127 -112 126 -21 127 -62 -126 0 16 -113 43 29 44 -125 125 12 -72 -32 22 -22 26 -94 -117 25 120 -47 -4 14 10 -34 -53 14 16 -104 57 -11 -12 23 14 112 -4 -53 -17 67 47 104 -22 -10 -27 99 -56 51 -127 114 -13 -82 -125 76 0 29 -88 -117 -127 90 -101 8 -36 -18 53 -99 -7 52 22 111 -86 112 38 -59 103 40 126 14 -77 -21 -42 61 102 81 -24 95 69 124 125 118 71 18 -8 40 -87 83 1 5 42 64 -4 63 -3 -128 -35 17 23 -45 15 61 36 -20 -30 36 -16 21 91 -127 -15 -102 97 -50 11 86 119 -1 90 -12 38 -37 122 -56 60 20 -61 -60 -64 55 -34 -82 -4 127 -40 116 114 99 113 122 54 115 -51 -6 29 123 116 103 96 76 100 82 113 127 127 85 34 2 31 -1 14 35 -9 38 22 88 119 -15 26 -37 18 -50 75 -42 -96 -54 14 -30 17 -37 -4 -80 112 -43 79 25 -16 18 51 50 24 -13 82 -101 88 -18 29 -34 16 74 13 11 7 33 68 -8 -74 -101 -32 -93 -116 -87 6 -43 127 -118 -124 31 -7 -38 -28 -40 -104 -114 -125 -51 -66 -63 70 6 6 -12 61 -78 -122 -93 -105 26 124 31 -104 -87 -127 -20 42 -67 -20 -63 -24 -11 -44 -88 -30 -58 -20 6 -42 65 8 -40 31 86 -29 -62 -96 -35 -36 46 83 14 17 34 -25 15 -26 27 -122 -67 7 40 -96 -102 74 -66 -128 65 84 102 -21 72 -126 -107 -77 -101 32 70 84 34 116 -123 -61 117 -65 -84 -15 105 -1 66 -19 123 73 -108 69 119 -19 -117 7 44 104 -60 120 -93 114 -3 -124 17 -95 42 -5 -24 -45 29 -85 -22 121 -76 -102 -111 -14 126 16 20 122 124 78 -99 -19 112 116 58 105 -31 126 106 -10 77 74 -100 -103 -128 -28 29 124 50 97 27 -54 49 114 58 80 -52 -128 40 116 -91 -69 -15 71 -114 98 -120 -1 -34 122 123 -10 -51 19 -56 -41 -29 -66 -62 15 -46 127 -128 22 -128 127 -88 -126 125 126 -36 6 114 40 -128 127 -53 117 127 -126 -97 -126 125 -48 -126 -128 120 105 -95 -128 -128 -16 -93 -120 119 -123 94 108 40 -128 -115 -127 95 -27 29 -27 116 106 -116 -33 117 16 -36 -111 112 -69 -102 -28 127 -27 32 16 -48 -93 -57 46 -76 -29 -39 -108 -37 -40 58 57 18 111 -68 127 -82 -108 83 99 -87 10 -26 51 87 127 -51 127 33 -84 -126 24 109 -102 -125 -127 12 -51 6 -126 -117 98 13 -34 -63 113 122 -64 79 -116 -121 -63 -25 -13 37 -2 -53 87 66 -20 -92 -36 125 -38 37 96 34 31 45 -83 23 -101 99 60 -8 48 -26 22 -19 49 -18 127 74 10 -2 117 -7 127 -92 -60 8 95 29 29 -15 120 66 115 -73 117 -9 -10 -27 -88 37 -86 25 85 127 -66 113 11 42 -19 34 20 37 34 36 -49 30 86 86 -11 9 62 60 77 101 71 20 3 7 -2 59 32 -1 -18 25 -74 115 -14 -15 -3 17 12 83 48 58 61 83 29 2 -27 41 -17 -3 50 -107 -8 67 -22 75 43 73 -79 -59 67 -91 7 47 27 -96 -18 8 -99 -31 37 43 -65 -92 25 63 -2 123 104 16 -38 -4 -84 -16 92 54 31 62 121 124 42 -64 58 113 126 46 -65 28 -49 -79 -65 -49 -7 -66 41 -18 -98 52 20 41 30 23 -13 14 -34 100 -52 -78 5 -36 -81 -85 -93 67 -127 44 80 -94 -40 -24 -68 -118 -77 12 64 94 126 -92 38 110 90 -105 114 92 -83 20 -36 0 -108 68 65 -3 -34 39 86 100 18 85 -113 -53 99 -17 23 1 -29 -36 -6 -8 30 20 11 64 -27 -29 14 89 48 18 -77 47 74 107 -13 81 35 35 32 127 89 13 63 88 14 -16 123 21 80 -49 -55 -36 59 -65 -86 -70 -24 -46 44 -57 56 11 -43 30 -19 -23 -6 -8 100 22 -83 22 -56 42 -126 -100 109 -19 -66 15 -122 -31 2 97 38 104 -61 -37 41 127 -82 -127 -61 12 -110 5 -8 -81 -9 56 -51 25 -65 -56 -32 87 16 33 -8 84 26 13 -3 -64 -37 -6 72 -119 13 -49 13 -127 -61 79 86 45 115 -34 34 47 113 37 33 48 -68 -7 -103 112 -102 -9 60 -18 125 -48 -46 -76 112 -17 -11 127 122 95 122 -35 -108 -127 -100 -87 -76 -83 -69 -118 -23 29 9 -43 40 83 -34 -59 63 52 -27 -59 -10 -60 97 31 -14 -45 7 -6 43 33 -5 55 -93 -33 -117 30 -24 69 -48 -34 83 -42 -68 19 -70 5 -32 -7 -62 66 -21 -79 49 49 120 -26 -20 8 -16 -109 23 -3 88 49 122 21 -84 -41 59 -38 -27 78 127 54 47 -37 68 -81 -13 -80 -45 82 120 35 -46 -103 10 -82 88 19 5 26 -54 75 -107 -82 -52 68 -68 -4 10 9 83 116 7 31 -120 114 -76 124 -125 73 63 -123 -127 -39 -22 35 -121 -120 -127 127 -110 -118 77 110 106 -118 114 44 -105 -114 126 -122 12 -116 -88 -108 -108 21 -28 108 122 -99 -120 -59 -112 -125 -127 -100 -85 -127 -120 -101 -25 -30 119 -36 -8 -44 18 -23 -13 -115 79 -35 90 -20 -27 -40 -41 -46 25 32 -21 -7 -54 -21 -38 127 -67 75 -78 64 121 -57 -127 -44 -2 28 -96 -4 -128 -45 -124 -42 -8 -51 90 -115 109 -7 26 94 -51 69 -87 -2 -110 22 29 28 71 -102 -51 27 -85 -29 17 12 -26 56 49 77 -32 -12 -19 29 39 79 -37 7 18 32 -36 46 78 4 -4 24 24 -50 35 -44 23 -71 -15 93 -36 -27 -22 -100 13 -75 41 15 7 -30 122 115 -48 -62 11 99 116 -46 89 37 21 -10 -1 68 -115 -3 1 59 114 35 127 71 -40 27 -10 -24 -26 -28 -30 -123 108 18 117 1 -27 0 93 3 -127 5 78 33 117 -103 87 22 -72 2 -49 -68 0 -32 -4 -90 17 20 -113 -46 -88 91 -7 5 -9 35 102 38 -122 9 -45 127 47 11 -48 14 -62 -52 -43 -28 -79 -58 -33 -9 -37 40 14 9 75 4 17 -33 37 86 127 127 102 127 -56 -49 -9 -43 -26 -21 126 94 127 119 107 19 108 36 121 124 -1 -22 -21 -77 98 2 -21 -1 25 96 -7 5 39 7 11 -10 -30 45 48 17 69 -28 31 -6 -70 116 -56 127 -52 68 57 -62 -75 -37 -41 -25 -39 -77 -84 94 -30 -52 14 121 7 -105 114 29
-76 -101 94 -127 -128 -80 -124 -119 -112 127 127 127 126 -20 -119 -118 -110 -123 -121 -124 -123 -121 -121 -96 -15 1 78 -28 -55 16 22 23 74 8 4 -12 26 32 15 43 40 44 32 52 61 0 11 58 11 -13 16 -39 41 -100 -32 9 25 -77 19 -90 7 27 44 -30 81 21 -23 -33 -25 13 -64 -41
90 48 2
-6 -26 117 -37 37 10 81 20 -35 -23 51 -28 -20 -51 12 53 27 -29 -19 75 23 5 -37 59 -35 5 35 -6 -39 -9 -18 26 32 -34 -16 -51 37 -64 -43 60 -14 87 31 31 14 -4 -44 48 20 13 -40 12 20 22 -59 -11 7 -81 -95 -6 -21 60 13 0 32 91 -17 6 -72 -29 -4 10 -30 -41 51 8 11 4 -20 -23 4 -6 -35 -40 -1 -85 48 -13 -4 88 -53 -81 32 47 50 49 -4 10 -47 37 -11 26 -34 -8 19 -5 6 50 50 -17 -24 9 3 19 17 4 -72 3 8 -18 -27 8 16 32 -95 14 -33 -28 30 -13 1 19 3 -16 19 21 30 -56 51 -33 62 6 1 -13 -43 20 -48 -33 -33 -14 28 70 16 15 8 -49 -73 3 -21 25 -26 19 28 32 50 -78 12 -26 78 108 78 -5 49 -7 -60 -10 14 56 -46 -40 50 -4 -4 36 -29 28 -13 -11 27 3 31 -25 -25 9 47 -47 35 -13 -5 -22 27 25 -25 20 -29 -80 -6 47 -30 -99 -43 10 -28 36 50 20 24 0 46 12 -52 -53 -51 15 -13 -19 64 45 -30 -66 -30 3 -28 48 56 31 4 -10 -12 1 -1 -12 -4 11 23 -29 29 -1 -8 26 -17 8 36 0 -11 8 19 7 45 33 56 -32 22 -17 32 49 -67 -18 40 8 3 -20 -21 -2 26 -46 25 -13 3 13 22 33 -39 -23 55 -35 -11 -23 -3 92 60 45 44 59 -28 -29 -7 -29 -42 5 -24 -19 -37 47 38 29 -93 29 -25 -39 48 7 41 -10 -24 96 -16 30 33 -46 -6 11 42 38 29 -44 -46 -91 -37 39 -63 28 -22 32 75 26 14 17 35 -61 -52 77 -45 13 -20 65 34 21 -34 -56 -14 -26 -59 -42 56 19 20 59 -36 15 57 85 -92 18 53 -3 -37 -30 41 39 73 -17 -98 18 23 0 -36 -59 0 93 -45 39 -31 -19 31 -40 -23 7 -3 -63 -8 17 -37 3 -23 5 -14 -25 -28 -7 5 21 27 15 28 -2 58 -5 29 -25 40 -5 48 -48 20 -13 -10 -28 -16 -22 -7 -17 20 22 -28 -18 40 -10 -33 3 -42 -2 96 44 26 10 -15 30 12 35 41 -28 62 26 -25 -12 -5 16 -20 24 26 -34 9 -3 17 8 -62 -2 -60 -30 -12 -52 61 29 -11 -46 25 22 -12 10 3 -1 86 41 36 -30 -20 -10 -1 21 22 10 -3 -37 -73 21 5 -25 36 -21 53 -18 21 26 31 21 -17 30 13 40 25 -31 -14 22 58 37 51 -19 13 -20 49 -49 -3 8 -1 54 23 -6 30 2 33 20 13 -5 28 1 60 -53 12 2 14 11 -18 5 -15 -11 -17 17 -9 22 -21 26 24 2 -16 2 -30 -11 -15 12 -10 28 -7 -37 -26 32 -22 -19 0 11 13 4 -11 5 13 -18 8 -24 49 -10 -8 -16 15 18 -19 5 -61 39 32 -62 20 -12 -68 7 -64 14 37 -17 -12 -50 15 60 78 35 -36 0 0 -24 5 22 11 -15 38 -10 32 36 29 41 9 -56 57 -28 -11 7 104 -72 -23 -10 -14 -30 40 -32 -25 14 37 28 -42 -10 10 31 40 1 21 -42 65 -24 -50 55 59 -27 44 9 5 14 -52 -37 -14 51 89 -28 18 -6 15 -9 4 30 27 19 -6 23 14 -46 16 71 -13 19 40 -67 -41 -25 47 -17 -21 -56 -31 1 1 -18 -22 25 -17 68 45 37 14 -50 -11 14 -16 20 38 -29 -36 -20 -4 33 53 -12 -10 11 -22 45 -7 -23 -10 63 -60 31 -47 -49 17 -14 1 -1 10 33 -4 13 -25 15 23 -15 40 19 50 -38 -79 24 61 35 -24 34 40 -32 -50 -58 63 24 5 -19 31 -77 19 2 -34 -42 -16 -17 -16 74 -38 -6 -15 93 -48 40 -14 0 1 -41 -7 -44 -42 -23 57 2 13 3 -13 22 -38 45 48 -21 26 23 12 -19 -3 69 -40 -83 -4 -2 -68 -29 80 -45 29 102 22 17 -45 21 63 39 -61 9 43 -26 -43 -16 -6 -53 50 -13 -23 21 7 31 -2 -11 37 -53 -26 -21 -43 15 10 -39 -32 -50 15 11 12 -12 -27 17 28 -11 46 -8 -14 -20 -53 -3 -3 -17 37 -70 44 -7 -9 -26 -43 -15 8 27 -10 -35 7 52 -30 8 5 2 3 24 18 49 24 28 -24 9 31 -16 -17 67 31 -47 -2 -77 10 -24 32 45 -35 -5 -5 8 30 -8 -40 59 -11 -20 31 52 -37 10 35 62 16 -21 26 50 9 7 -35 -13 -55 12 16 34 63 31 45 12 -54 -29 30 -2 -23 -9 66 20 -18 -24 -52 -41 -44 1 -31 1 14 53 -31 71 6 -5 -35 27 29 -6 -33 -33 61 -16 67 53 48 24 -29 -44 -11 -62 -45 1 -34 45 -65 -22 2 -57 -48 11 -49 11 44 -22 -12 -10 -6 -6 22 13 -33 26 -18 36 26 -43 13 -2 -13 -6 -29 -20 -32 7 -23 14 5 -28 -17 26 -33 -31 26 -12 -14 -34 -54 -40 22 28 20 35 -59 5 0 -29 -17 -20 -1 -37 39 -11 89 -17 6 41 -17 52 -26 -89 29 4 -126 -55 -43 -28 -58 -43 33 39 92 42 -17 0 2 -42 26 -42 44 30 15 -28 18 -42 -29 -24 -16 39 -32 47 10 2 83 -5 -15 18 -10 27 40 32 28 -48 -7 66 -40 -1 1 -15 -17 56 17 37 -51 -78 19 -61 -18 -9 28 9 57 68 -8 8 49 -19 -22 -20 -7 -25 -68 16 41 2 -53 27 -86 -37 21 18 11 53 -5 6 -28 8 10 -78 -2 -26 9 -3 -12 -1 -3 -1 -36 -7 -1 20 14 -34 8 29 -3 1 40 -1 58 7 24 -11 -39 25 -37 -2 -30 5 -7 13 4 -53 -20 -21 -7 16 -18 -2 22 2 12 0 -6 23 21 -19 -23 33 28 -39 -21 47 19 68 -25 13 92 17 -27 5 -7 -61 -15 -9 17 60 -13 -71 21 28 36 -57 -27 33 6 39 -22 41 93 2 -46 -22 12 13 31 -13 -9 -41 46 -31 51 -43 -27 -64 11 70 -13 11 -44 16 -3 -32 -22 47 -8 -13 -71 -45 12 35 -1 -7 -19 9 -8 54 36 5 15 -22 87 -84 -9 -54 28 -32 25 -77 -20 7 -13 -67 -21 -21 -68 -75 21 -32 -24 -88 16 -56 -39 -36 -15 -27 13 -15 37 26 -7 -14 -54 13 31 23 -27 -25 12 -39 57 -5 47 6 21 -42 7 23 -14 -11 23 -8 -16 5 -33 34 13 -36 -77 6 23 19 58 6 -30 66 47 -12 -24 27 -46 2 -83 0 -26 -90 39 -15 -33 112 -41 -69 19 52 -19 -32 -26 -43 -17 -7 -14 -16 -66 12 2 -17 -1 -14 47 9 -126 -121 -65 15 -49 -2 37 -6 6 5 -83 -60 -40 -41 88 -39 8 -36 -72 72 34 28 -45 -54 3 -82 16 58 -9 127 -46 -74 -57 -22 -67 -28 50 -16 -37 14 38 -40 -79 -26 -10 34 10 -68 -40 -9 -70 4 33 25 -12 108 -60 -7 79 -19 44 105 30 2 -74 40 78 80 12 56 -23 10 -18 8 -114 58 31 44 21 29 14 -19 -56 4 -88 32 -20 -37 -23 -26 -7 32 -43 53 62 1 23 93 11 28 -18 8 -9 28 4 44 -15 20 39 37 -99 46 -5 -9 -34 61 9 11 -55 -35 46 0 -1 -32 -57 -40 4 -18 -16 -19 -15 43 49 -58 72 -71 -1 37 82 127 -12 -54 35 -20 -37 -6 19 -74 -39 -16 6 47 68 -17 67 -35 -124 -12 80 43 62 3 -21 -57 58 -83 -38 29 -34 1 -12 64 -78 42 -21 -78 30 -74 -38 -56 18 54 -80 46 19 -17 -18 -29 -48 -33 -44 -48 42 -44 18 13 38 39 13 6 -74 47 3 -6 -25 21 -13 -32 3 -20 -5 -1 -36 19 -37 -31 48 15 7 -62 19 -7 46 -11 -15 4 13 35 35 9 37 2 0 -53 -28 57 -7 8 12 -29 17 -4 -6 17 26 -17 -17 -10 4 -8 -24 -6 7 -14 17 -6 1 -3 -82 -51 46 -11 26 -9 -25 9 30 12 41 50 -28 15 48 0 -26 -29 -57 -19 25 -45 -17 17 -42 25 -18 -21 -22 24 0 3 -5 -2 73 78 2 -41 17 22 -59 74 33 41 22 37 -75 29 9 -9 -18 22 42 22 32 32 7 -48 -66 -52 -1 43 -82 54 35 65 -56 45 81 -40 52 -77 -55 22 5 -33 -48 19 -32 25 -74 -3 36 -18 71 0 -7 -66 -7 12 -48 -45 -57 -8 20 -17 7 6 -24 19 14 -10 -6 29 33 -25 -4 55 -24 -25 -31 -13 2 27 3 35 -25 38 -14 24 22 -42 52 -22 -21 -41 -23 12 -18 -35 3 38 10 -18 -6 1 26 -50 37 -43 18 -16 -11 1 0 73 -73 -38 -3 2 -3 22 8 -20 -8 -12 29 0 38 -15 7 -4 30 -35 -43 -23 -8 48 39 -86 55 21 -5 102 -36 -54 -79 10 29 -12 32 60 45 -30 -17 45 -30 -116 27 -74 -66 -34 -25 120 -40 -5 -52 -17 -22 117 -8 82 -65 5 -18 21 21 -9 14 51 -21 -20 45 59 -56 56 -4 -48 47 -4 1 -36 29 -13 -7 28 -35 38 -100 -71 33 21 -36 52 19 33 78 37 -20 3 22 -12 10 -5 -28 1 -3 -6 -73 5 -82 -39 -49 18 1 14 56 18 4 34 26 16 -2 40 34 -41 23 -19 0 -12 25 -9 6 -8 -14 40 -11 -11 29 -23 13 22 -42 -61 2 -11 -8 -33 -3 80 -59 -47 47 0 18 -25 46 85 10 -6 -27 -5 67 -69 64 -40 -118 -25 -37 -65 -63 -46 -9 16 17 -84 -9 34 -89 -61 -1 3 -64 -70 -33 -5 48 55 67 30 -55 -29 24 -59 49 -35 50 66 0 43 74 -47 52 -50 -27 48 14 -53 67 -22 14 17 50 -28 22 68 -54 -15 -20 -25 -24 71 -9 -10 -17 40 70 -23 13 -81 35 -11 40 3 45 77 100 2 64 6 -31 42 20 -24 37 13 3 1 1 -11 17 64 -72 63 -41 64 -17 30 10 -15 -12 -15 -41 29 63 -32 38 40 0 -1 -41 22 19 -27 40 24 -87 4 -39 -41 -12 3 28 63 -57 -28 -41 -25 -13 43 74 -17 -76 124 -48 -5 117 100 -93 -58 -62 43 -37 73 -58 27 24 -22 -25 -46 -84 12 55 9 -4 1 35 10 76 -50 2 113 43 -34 -41 23 57 29 40 17 94 -94 -42 29 9 6 -14 -102 21 32 19 43 -62 36 -8 36 75 -35 -37 2 41 -9 26 -42 30 -45 42 -22 -2 3 7 49 -122 -17 -22 -1 -15 20 37 78 99 44 -26 34 59 26 33 4 21 -41 35 -4 39 19 8 36 -124 -2 18 -107 4 -96 36 19 -7 25 -95 25 37 22 -14 22 -27 -59 -31 -11 98 -34 91 -6 -63 18 -15 -45 -33 -81 83 -17 -25 79 -61 -101 12 -33 -12 38 -14 3 20 21 23 -15 27 -19 -4 -43 68 -45 -67 -45 -15 -83 -38 -39 -61 2 -28 -27 -54 7 23 -39 -53 -89 -123 -24 38 -37 32 8 -82 -15 26 48 -10 66 13 63 -63 -12 2 79 -1 92 32 106 17 113 -50 26 -57 -69 -13 18 -6 122 18 48 47 8 10 -75 54 23 82 -4 -22 27 9 15 2 3 54 -29 -56 62 -33 -17 -35 -16 -2 -14 23 27 -19 21 -38 5 -50 1 -8 -43 -46 9 43 55 -97 74 66 -43 -84 100 37 43 -21 -38 19 74 -43 -28 -50 -22 10 -13 -17 58 -14 -116 -57 27 -52 -35 -89 38 -51 -60 -45 -11 -26 23 31 27 -55 29 17 29 49 33 47 57 -13 1 1 15 -4 -13 8 -12 15 -28 -28 -2 9 -12 5 29 -39 26 52 -31 51 64 20 -47 -63 -27 34 68 31 54 -13 -7 34 -59 -1 -107 -20 -64 35 0 18 30 44 18 -67 -58 26 17 -26 -40 -37 -109 -12 21 24 -66 -1 -39 -20 5 47 38 -35 78 -19 -24 -36 26 -66 28 -59 -27 -33 -21 -55 -52 37 -21 8 54 -34 -5 -53 -38 33 1 -40 -16 4 8 -67 -1 31 -5 -33 -36 -8 -12 -20 16 52 10 21 13 7 -45 -19 -18 -30 -44 13 -13 -11 9 3 -6 -22 36 -3 -27 -37 -8 -16 9 28 -1 4 -26 39 -25 -1 14 -28 -10 -16 6 -1 -9 -15 -12 -7 20 -8 -4 -1 18 -28 -22 21 -7 35 -12 -3 28 -35 7 -22 51 -1 -29 51 31 -5 -17 -18 66 -30 -39 21 5 11 1 -26 46 -50 7 -21 38 2 -36 -1 32 12 -18 -45 -15 40 -39 -50 62 64 -12 -29 43 1 -27 0 24 19 42 -34 10 -53 100 -9 10 -92 -10 8 -55 27 -6 6 9 9 0 -16 13 -21 86 36 49 -9 -66 56 -53 -25 55 -53 -9 -28 20 65 -56 -1 -71 -15 -3 95 38 40 6 -60 -46 -69 -38 -7 42 -12 59 39 4 35 -18 -28 -52 16 52 -9 31 28 27 1 7 -1 -52 -42 -6 -14 4 -10 3 -26 -23 34 -89 52 17 -57 19 2 25 10 19 14 -3 -7 26 -38 -5 -2 -27 21 -8 16 24 -30 -32 -60 40 35 47 -60 -56 15 -12 22 -37 2 16 12 13 -46 -40 -66 -66 -56 -67 20 -10 -58 -27 -36 19 19 -65 11 11 -57 -4 -31 -29 -31 -45 -78 77 42 12 -53 44 -19 -34 -60 -42 -13 1 26 57 24 -27 39 -37 -12 44 -44 -34 -67 43 50 29 4 21 -83 51 33 -6 13 -74 30 2 52 -12 4 16 26 -32 -53 3 -23 34 -44 -21 72 10 -35 -33 -35 11 11 -4 52 -2 6 -70 64 15 -17 3 16 -14 4 -52 -73 -2 -22 -18 -89 0 28 12 -51 -23 -24 10 45 34 13 -61 -9 33 -55 -6 -5 -58 35 11 -16 22 -36 -19 -60 50 3 -55 10 -31 -27 -62 45 -64 46 11 18 90 50 -20 -36 -103 30 7 -6 -12 -24 1 6 9 62 -12 -68 -27 -79 -37 18 85 14 -11 -29 54 -57 63 47 -15 3 17 -46 101 76 31 -51 -40 -20 -60 -43 -9 15 -39 -60 1 -15 5 -41 -34 27 -23 8 -23 45 -25 33 -70 5 -41 46 5 -8 51 35 -38 -34 -67 -122 -11 -50 -6 11 10 -41 1 33 -27 -40 -7 -65 72 35 0 -30 -78 25 -11 61 -15 -44 -33 22 -51 -41 71 40 3 -36 10 40 -41 -22 -21 3 -1 22 11 8 11 49 -31 -17 -11 -7 74 -65 12 16 32 -22 -3 34 15 35 -3 20 36 14 -25 31 -4 65 11 -39 -22 -78 -28 3 -11 14 22 38 -45 -15 -32 -77 -58 17 -65 11 24 -33 22 10 -36 36 4 -48 71 6 -92 -77 71 -17 -46 -43 -18 87 -40 77 -63 -16 -26 -16 -27 18 -39 -67 88 -74 -9 28 69 -11 -37 0 -14 -68 7 16 34 27 -15 -23 16 -28 33 55 6 36 4 -59 19 93 -59 2 78 26 -1 8 0 -8 28 -2 -59 42 2 -23 -18 -98 15 68 -10 -12 69 84 9 7 21 -34 -31 8 85 66 -34 9 38 106 53 22 36 -11 35 -36 22 2 19 -66 33 38 -16 5 41 44 16 -30 -58 -66 50 0 -51 36 -1 -21 -4 -38 37 2 -36 -26 45 -18 36 20 -44 89 -13 14 38 -77 4 -5 17 7 1 89 -49 69 -22 48 26 31 43 20 -58 -39 -18 -26 79 11 1 -3 -28 69 -26 22 93 35 10 -16 -34 -38 -54 14 -43 -1 25 72 -66 -30 53 -30 -6 -11 49 24 -31 17 70 78 31 40 84 -7 118 15 48 -56 68 -40 -8 44 -35 13 8 -32 -8 -53 41 32 42 -59 36 13 36 32 14 32 105 -60 -57 -54 -11 -49 -55 43 75 19 -4 -32 10 -50 -24 4 -15 -101 30 39 6 -2 -23 54 -19 -29 -12 -12 12 3 11 31 29 1 -48 -71 -57 -41 -35 6 46 -1 17 27 -5 30 -11 -28 -6 -32 42 -9 -45 -28 -5 32 7 -22 -17 20 -9 -26 -12 -11 24 21 31 -19 42 -17 -20 41 13 -15 -97 -52 49 -21 -5 28 -9 35 9 24 75 0 69 -65 -98 -4 10 48 -38 4 -95 41 -7 -11 -39 -45 -15 -11 -59 -83 -59 -43 -41 -22 22 -73 58 -10 -46 -54 9 -13 -102 11 -50 -2 14 -78 8 -32 1 -65 -27 -24 -1 -40 -33 -54 17 -15 9 -70 23 -8 17 -25 -87 -12 -28 19 -1 22 -6 -36 11 -34 -97 -71 -11 3 -1 49 -33 -7 -28 -7 -16 -127 16 5 21 -13 10 -53 44 -70 50 -13 7 -16 62 29 -20 -78 -8 -13 45 22 41 -11 1 3 39 -11 -15 30 9 -68 -37 37 21 -33 35 -5 -20 66 -41 -8 21 20 -45 -49 67 1 46 -13 -14 -55 -14 24 -11 -3 -54 -4 7 49 -40 80 86 -29 -13 -42 -42 25 30 -6 2 23 40 97 5 71 104 50 44 -39 -6 99 47 -37 -12 12 36 120 6 -13 -55 58 72 104 -1 77 -14 26 25 22 73 17 48 -29 6 76 45 -62 11 -47 36 -7 50 -35 -26 89 5 -60 -6 -3 -30 48 -80 29 11 81 -21 32 -18 75 -59 32 31 -43 32 47 34 15 51 15 17 -6 -52 14 60 -23 79 87 19 -34 -2 2 38 -60 -36 -24 19 -15 31 29 57 29 22 33 43 58 -49 -28 13 21 15 42 -24 -30 19 23 48 -55 8 55 -15 36 53 -66 14 31 5 -46 5 44 -34 -6 30 -41 -18 -42 86 -3 37 -17 21 47 10 -10 -13 2 43 5 -41 10 35 20 -7 2 14 -38 -3 56 -32 -43 -23 -34 55 -31 9 28 -8 -53 2 -23 22 21 58 -1 19 3 -37 41 15 -6 -43 -31 -32 -41 -24 -5 19 23 54 28 5 -4 9 -37 -45 16 16 12 -3 9 0 -5 42 -25 29 -12 17 10 34 5 4 -42 -8 8 -25 42 21 26 14 17 34 -5 3 8 -15 -44 64 13 9 -24 22 31 -41 -3 44 -14 -28 -13 -5 7 17 -17 -15 -11 -1 1 48 47 0 6 -43 34 6 16 30 -23 -12 -28 -6 -7 3 65 5 25 16 4 1 14 26 -1 -37 -4 -6 -7 -10 18 -20 -9 29 7 13 13 13 17 -3 6 -47 14 39 64 -34 4 -20 -17 22 52 -56 -2 -47 -7 -31 -6 -38 -4 20 -7 -5 31 34 1 -69 18 -47 -44 -42 -23 -36 38 31 15 9 52 -28 -14 37 46 50 0 10 -9 46 1 -70 52 1 12 -8 21 65 -29 6 -13 22 60 -4 4 1 -21 9 14 11 -14 15 -63 -25 -4 -11 -15 -18 -52 12 -49 -38 -17 14 -12 26 5 3 11 -38 37 51 -21 9 -34 -15 25 -40 -26 -21 10 24 -27 -14 22 1 8 10 -29 -33 -10 -8 44 -3 15 -1 -37 -2 6 8 -35 -9 3 -7 -45 -14 -33 36 -29 -28 -18 -6 17 11 12 13 8 13 7 15 -36 -12 -17 35 39 -21 -21 4 38 -20 13 -11 -34 -18 31 89 -27 -55 28 -5 -6 -64 42 -20 1 -2 8 81 81 -2 -20 41 -10 -56 -66 28 40 32 28 -29 62 11 44 -30 -15 -55 -5 49 35 38 -29 54 37 -75 -76 -10 0 6 -17 18 30 -23 1 -6 11 -49 -22 -58 -53 -4 12 11 4 6 22 -14 2 -20 52 26 -1 -80 38 40 12 -2 16 5 20 34 -37 27 13 -61 25 -87 -57 -4 -3 22 2 -43 53 45 38 -1 -12 -13 -22 -8 10 40 -25 12 0 15 -5 14 0 11 -20 21 -1 25 -20 29 3 28 -30 -8 -38 29 50 22 -10 -1 14 40 16 -5 10 -24 -24 -40 -15 -13 16 -7 5 -13 -49 17 27 -3 -13 -18 -20 6 36 6 -31 31 56 13 -33 38 -19 40 -24 -14 11 27 50 82 -36 15 -35 -19 -3 45 34 -12 14 17 -50 -25 0 -28 0 37 60 50 -37 12 -13 15 -15 66 5 -38 -27 2 28 31 -4 27 34 -13 35 26 57 -22 -14 -9 -28 -34 18 25 20 11 -46 6 36 13 15 37 9 4 -44 -4 -12 18 -24 -1 34 5 52 -18 -74 13 21 19 7 49 -27 -38 6 62 37 -1 18 9 -32 13 4 19 -9 34 -9 -22 17 -4 0 19 16 17 -43 -2 -21 11 14 -26 -9 27 -22 7 25 18 13 -12 27 0 17 -23 -63 -31 -13 -25 -25 4 -10 -8 -35 19 39 -8 -55 26 30 42 -59 -19 23 9 0 -5 33 -20 -59 15 -55 12 15 -16 4 -4 -19 -54 -6 7 20 -13 6 -53 45 -28 -49 24 -22 -14 -39 34 15 -8 16 38 33 24 -1 18 -17 9 43 47 8 -5 13 -15 28 -13 -14 12 5 -32 -24 -29 -27 68 -45 -32 42 -4 34 2 16 23 -4 -3 0 -14 77 8 26 27 -22 7 -4 17 -49 13 15 -8 23 11 -9 9 35 30 32 -11 -5 -3 20 18 -10 15 47 10 19 -2 59 -9 -26 -21 19 -12 9 20 42 18 -14 20 -52 4 21 28 -11 35 27 -21 -4 -11 -22 -17 29 23 17 -8 -4 13 -14 -33 19 7 50 24 0 -25 30 -4 -28 30 -43 -44 -21 57 26 -8 -10 -35 22 10 15 3 1 -33 -20 -10 23 9 19 -29 12 5 -2 35 -74 33 -13 -5 -72 -40 3 15 -2 -3 -47 26 -29 10 -19 -25 -27 -60 12 -35 -89 -18 -23 1 -48 30 -13 6 -19 -53 32 3 -55 38 -17 1 -13 15 -20 -3 -6 -24 32 -25 -7 -5 -30 32 -6 2 33 -31 54 34 17 13 23 10 52 25 24 41 -5 38 11 20 24 5 -34 2 -9 -16 -17 -8 2 1 0 8 -1 0 -14 -21 15 16 -15 14 24 7 -31 -9 -28 -5 -13 27 33 34 23 -37 9 27 -9 20 -16 7 8 -49 -25 15 -8 -22 14 -28 -38 2 -24 6 -14 -35 7 44 0 -27 45 -21 -23 24 -78 7 -26 4 16 -4 -1 -36 10 18 -1 84 -6 55 38 -39 81 -61 -46 12 -13 52 8 -71 26 31 -17 -3 19 10 -63 -5 8 32 29 -11 36 6 -32 34 -14 -7 8 19 -10 -2 -29 -6 27 25 -14 46 -12 37 4 49 10 62 -23 43 -32 -5 -18 -18 -36 -10 11 4 2 32 22 -38 -9 17 16 -12 38 22 36 34 9 -25 2 -19 -9 -19 -19 -3 16 -15 0 22 -6 -21 -1 7 23 -24 19 -15 -6 -28 -28 37 10 -2 -3 -19 13 -12 -22 -7 -22 5 13 -26 4 12 17 -34 28 -6 -28 15 24 -22 1 -8 33 -28 14 1 29 13 3 -8 59 13 11 26 -26 3 -21 -34 13 40 59 7 16 -5 -18 -25 19 5 -15 14 -67 -3 12 -16 8 18 -1 43 17 -56 -6 15 22 -6 -2 -48 60 -18 11 4 -11 13 -53 -3 16 -12 -1 -2 35 -23 -2 -11 9 -17 -44 -23 3 -1 -9 4 -16 12 7 2 -14 14 -4 14 -42 35 10 -28 19 10 28 30 21 65 39 -13 -7 -13 -22 18 6 7 -16 -10 36 -50 5 -23 34 -6 -26 -3 -39 26 -20 -11 5 11 -2 22 -29 -6 -21 -9 18 -31 29 4 -15 14 -27 26 33 24 15 -43 -12 -43 9 19 -31 -13 -27 -27 -6 20 -21 1 13 -12 -8 -6 -36 20 2 35 10 12 35 -20 -23 -29 -10 50 11 41 13 -46 17 -44 -46 27 23 -6 10 26 26 -14 45 54 22 51 60 35 7 43 27 -35 -38 -1 37 -15 -24 -2 -28 -7 43 -44 -14 4 6 -18 13 -13 21 -3 -17 62 23 -59 41 36 15 -2 13 -34 27 18 -29 -6 5 37 -43 6 -4 37 3 4 79 23 -27 15 -32 -25 -1 -1 67 -14 -19 7 -4 -15 -13 -39 11 36 9 -44 -26 22 7 16 17 0 -33 -42 -12 5 -11 -16 -7 20 -31 -31 -11 -16 -22 6 11 -3 44 32 -17 17 0 -55 26 49 11 -5 14 -36 4 15 20 -6 -15 -37 -2 -40 7 5 1 22 -13 0 34 14 19 48 10 -17 20 -17 -38 -27 -61 3 26 7 -17 -41 -32 -18 20 72 49 -18 -9 -18 3 -3 18 52 52 26 6 19 6 -96 0 -26 -7 10 15 -18 -32 3 -19 44 -26 13 -46 -50 -28 34 0 14 30 -42 -19 -21 30 22 -44 74 -29 -4 -11 -2 1 10 -58 -7 57 -44 10 -13 -13 7 6 -13 -20 81 -27 -22 18 -7 11 -12 -5 4 34 -13 54 -7 2 -23 -51 -13 -9 -37 -34 49 61 30 39 -3 -57 3 -31 17 -22 16 -33 19 -9 -1 65 -32 6 -38 16 21 -3 16 14 7 29 -57 19 -33 -5 -13 53 63 0 4 37 -24 53 -39 9 -91 -1 38 -17 19 -37 -41 -12 -15 29 4 21 -15 -31 -8 12 -16 -4 -24 -118 12 -11 -64 59 -8 28 24 -69 -10 20 27 -20 55 29 -69 -14 -29 -12 36 -50 74 57 -116 22 -28 80 16 -20 -38 10 -2 -1 35 13 3 29 46 -45 -25 15 -26 62 2 -1 31 98 -53 49 -3 18 -25 45 36 -43 -49 22 -6 -36 35 42 9 -19 -22 54 -3 12 12 49 -16 35 -20 34 75 -42 -33 42 -77 -8 -15 -5 -27 -12 -45 55 -5 51 19 12 30 -33 -43 -58 -12 15 5 52 38 -16 3 0 3 -25 26 11 38 44 41 -27 -23 -7 -45 -24 -29 -13 -12 44 -3 -21 36 -56 22 -50 50 18 -9 -59 38 31 30 5 21 -1 -46 -2 7 2 -26 10 -31 -6 -10 33 -74 74 -86 -105 -30 -13 -78 33 -37 1 33 -72 14 3 -96 23 31 -19 52 -53 6 47 -52 -36 -27 -50 -86 22 29 -19 24 -63 -96 -19 -33 -49 -113 3 -23 107 34 25 -26 11 49 39 -28 -15 -31 -4 -19 -8 -12 -42 -7 -20 -6 -32 86 -17 10 -96 38 14 10 42 -74 -17 -53 13 4 26 -18 -11 76 -8 55 -29 -11 -25 31 39 63 -14 -26 -21 20 6 5 104 40 5 22 -25 4 4 24 -32 6 -29 -3 -52 66 20 -30 -28 -23 -32 8 -16 13 16 -2 29 28 -31 3 -13 -77 10 16 -3 24 3 35 17 10 16 -11 36 4 6 43 56 -11 -23 28 26 -7 -44 1 -1 15 39 49 30 16 15 58 59 -59 50 25 1 -93 43 35 -8 19 -114 -101 -25 24 27 11 -12 -19 -14 -12 40 27 14 -21 32 13 -9 -47 -25 -106 11 -22 -4 33 -55 -33 -25 -67 -113 7 -25 -34 26 16 42 -14 20 -2 5 -25 -1 -31 -85 12 -2 -51 40 18 -27 -17 -15 21 10 15 15 -54 -8 17 -72 16 -38 -29 -26 0 -52 -18 -21 -51 46 -41 13 -102 -28 45 -56 -38 90 28 16 -4 -27 1 -14 -22 -18 30 -74 25 -1 -12 17 9 5 35 5 -6 -9 -16 16 21 22 63 28 20 -10 -31 -36 -9 -40 12 -41 4 8 -26 47 -34 3 2 19 -14 5 -4 26 -1 -27 -1 22 34 -13 24 -78 64 30 35 13 51 -8 -76 38 52 -31 23 -22 -27 34 -108 0 -43 -59 17 -109 56 -5 -16 20 -8 51 3 12 -8 -45 5 32 -12 9 -28 14 -114 -42 -29 -68 -15 -34 -9 -71 -40 -28 -78 -5 -1 34 -27 23 -19 31 23 -5 -33 20 -17 -16 -25 -92 45 29 24 3 -15 -29 -6 31 37 -57 -48 34 -76 -37 26 38 111 27 -41 -6 -27 67 -48 -37 26 -62 -90 25 -69 47 -27 24 18 -4 13 26 -38 -37 37 -1 13 29 0 44 15 -41 -2 -13 31 -6 31 2 -28 0 -16 15 5 0 14 -12 43 -43 -41 23 -59 65 -11 -17 -9 45 25 -47 -14 -48 -11 4 12 -26 -20 -5 -9 -43 -11 -1 -11 -29 -15 23 -17 -3 -2 69 10 14 -38 12 30 -3 45 52 -1 19 34 -8 30 16 -37 -23 -85 -5 -11 -12 -46 29 42 -5 10 -14 23 -27 9 16 24 12 15 -8 -2 -15 13 24 -3 -3 -28 -40 -9 -32 -6 40 -20 -20 -22 7 6 19 7 37 20 -29 -29 2 -24 34 11 64 46 -34 -7 22 3 -9 20 0 30 -7 -20 16 23 -23 7 -17 -2 11 -29 10 35 5 -5 -13 -23 -9 9 -6 23 6 13 1 -23 -11 -22 -20 -33 2 26 5 -16 37 -10 -15 25 -10 -19 -14 -3 41 23 -1 -11 -8 9 27 9 -5 15 -10 -23 -13 -34 -3 -6 -10 27 -23 -23 45 -79 -10 -43 1 6 27 -51 -17 53 1 1 14 28 -26 24 81 24 37 0 29 -25 33 23 0 -37 -17 55 -51 -12 -32 -66 59 55 -22 -36 52 47 0 3 -3 -52 -31 -55 -30 -4 -15 27 -51 -43 29 18 -5 42 -4 -57 -48 -62 23 -5 2 -18 -5 1 -14 -28 -30 -29 22 -53 68 -16 11 17 -15 -28 -4 48 19 -32 -12 -50 31 -37 5 1 -52 2 6 13 27 1 26 35 -56 -10 6 19 3 -21 3 4 -19 -28 -20 -25 -17 8 -13 -5 41 -38 15 28 -5 0 -10 46 -69 17 4 21 -41 -8 -15 -24 7 -2 0 3 11 15 -1 2 13 -2 -12 9 1 -12 -66 -5 27 32 -25 5 -19 -14 8 -31 3 -31 -34 -36 -25 -48 35 21 -11 -30 6 -32 -52 9 -12 24 0 -2 -33 24 35 16 -34 5 -24 -28 45 -4 10 7 21 -43 6 -12 -32 15 24 -15 -7 22 -19 -17 -6 -25 30 38 -21 2 -23 8 22 -6 -7 18 0 -15 19 -46 9 -17 55 12 0 -10 14 -11 -4 -34 -21 -27 -3 -2 10 4 -15 15 23 -39 22 -4 -27 22 -4 35 28 10 19 3 -34 -17 -10 1 -43 17 -33 -24 18 -18 7 -8 -15 27 -18 3 29 -17 38 -28 4 -32 4 2 -21 4 -20 1 -20 17 46 19 25 -27 -23 -1 23 -16 -14 29 -25 -21 -51 41 0 11 -23 -3 -31 9 -16 14 -51 -36 -18 -5 -76 43 39 52 35 -21 -3 -29 -1 14 -25 -15 -67 27 4 2 0 8 -4 -42 25 26 -49 -5 -9 -26 31 59 18 7 -20 7 55 -46 -40 -56 2 35 52 36 -23 -21 -15 3 58 6 -24 27 -12 -11 -14 15 -36 14 -16 15 24 3 40 -7 -39 -24 22 -36 -23 1 -21 6 -45 2 15 -53 35 20 13 -11 31 17 9 -16 -58 45 -23 -10 7 43 14 -24 -47 6 -46 -65 35 5 -11 15 -16 9 -17 -33 -7 -10 -8 -20 -39 12 -20 24 30 -46 -19 -25 -28 31 20 6 23 15 32 -38 10 -26 5 -40 58 6 -11 5 -15 5 30 -10 11 -17 -46 -13 -5 32 -40 42 44 -30 -14 7 27 -15 -19 -12 32 -7 65 76 13 -17 46 41 42 35 -7 27 89 -23 29 -18 16 42 27 -49 30 -30 30 61 8 -15 57 -20 29 36 2 26 -34 -46 -24 32 12 30 1 -19 -1 70 -33 53 -37 -6 38 53 43 -40 29 -36 -39 -31 2 -5 -10 13 -32 -10 64 -53 -17 21 -36 2 -36 24 39 4 -15 28 -46 -41 18 -10 -28 35 8 -23 -43 -11 10 44 17 -2 11 24 -46 28 10 25 19 -22 17 -1 -41 -49 -40 -19 20 25 43 -21 -57 -1 19 58 -16 -8 2 -19 0 -20 -18 -30 -5 -16 19 -21 -35 -32 -28 -19 15 33 9 37 54 39 -20 -6 22 61 -20 31 -20 46 28 -36 54 -78 -24 97 -18 75 40 -50 45 -43 41 26 88 15 -70 -21 -17 44 6 -69 -11 72 6 9 -2 2 18 15 70 2 5 49 -43 63 -32 67 37 -28 -45 -77 -12 63 -46 24 28 -3 -40 -54 26 -26 -46 10 39 74 -23 -48 88 12 -13 -58 51 -7 65 29 -49 17 9 38 74 12 47 31 9 -16 10 4 54 14 28 67 45 52 51 74 -31 1 -45 2 3 -32 -37 9 32 -23 28 0 1 -11 14 12 -54 0 12 24 7 -22 16 3 -31 15 4 18 -1 -26 -13 47 10 -2 37 4 4 -77 -20 -36 -23 11 -26 -44 -47 25 19 12 2 1 -2 -1 1 34 -20 14 53 -31 32 37 -51 15 102 17 -19 -15 29 -18 -6 -17 39 43 56 28 0 -28 10 -61 -10 -26 41 -27 15 65 -72 -11 10 23 -28 27 21 -2 69 14 34 -28 21 -32 -7 27 -31 -16 -26 0 4 -14 48 25 -4 4 65 3 11 -32 -4 -25 41 -52 7 -21 -103 41 -13 49 -8 -1 -62 4 1 -21 -9 16 -6 20 36 37 -33 -10 16 17 63 3 -23 -30 11 3 -16 43 -27 -44 16 -36 -37 0 -28 17 32 37 31 5 -17 25 -7 -11 -35 14 17 -19 -31 -15 6 -4 -8 39 15 -14 4 12 6 -28 -18 -27 27 0 5 -55 0 -28 30 7 14 -20 -2 -13 -17 -28 -3 24 8 12 11 -12 5 48 -30 -50 -28 -30 15 14 19 23 -3 25 26 -16 14 20 -1 -18 0 -69 61 2 -20 33 -12 23 7 -12 0 54 12 -1 -29 -21 -6 -22 -29 -36 5 29 -36 -4 -31 -43 38 -21 47 8 4 47 -16 5 -42 40 -28 -46 3 28 18 -27 7 1 26 9 -21 2 -20 25 0 25 -26 4 43 -10 -9 -24 -37 -1 -13 30 16 14 -9 -35 -39 -27 22 -32 -22 20 -19 -32 26 16 21 10 34 21 -34 -21 -5 -2 15 19 -3 -3 14 -22 30 2 -18 -30 -24 -7 -19 -12 -16 -1 -22 -9 6 -20 13 -26 -8 -9 6 -34 9 36 -18 12 8 -33 -6 23 -37 5 11 -29 -7 62 12 10 14 -50 -49 -24 50 -8 5 25 -6 -6 -27 -10 -59 -10 41 52 -55 4 -23 28 -15 15 42 3 38 -8 -76 34 -36 -59 -1 3 -15 46 24 69 56 31 -29 -29 -5 38 42 6 7 4 -43 -31 45 11 27 41 -18 -21 -8 -9 -8 21 -26 -3 41 40 14 -10 -42 -25 -17 8 -52 -17 54 25 44 5 21 25 -6 15 27 2 24 18 -17 46 -12 43 10 11 5 -7 -22 4 2 -38 -12 -14 -16 6 -25 17 -23 13 -24 35 22 29 41 -26 0 22 38 37 -8 40 -12 54 17 -10 45 -8 -17 31 -27 -12 -38 0 32 -15 -8 -8 5 40 32 -21 -15 -41 6 -7 -27 62 -30 -24 21 8 -56 -36 -37 -27 -41 63 0 -1 45 65 2 61 9 -18 -11 -24 29 -55 65 -23 22 -29 -36 56 -5 -32 58 13 61 28 -37 -11 -70 14 -92 -22 -4 -9 -6 13 -50 -53 -16 -19 -14 -46 2 -5 -7 -18 -25 -5 6 -11 -11 -14 34 -6 -37 -12 8 -4 58 -31 -20 -15 -19 -7 -59 -7 15 -15 -13 53 22 -16 -31 -57 8 -1 67 25 -17 -25 4 35 -6 10 -61 -63 4 -23 -7 -19 31 0 23 -7 31 -10 0 -6 -16 -21 -9 -11 -13 -18 2 -18 38 -8 14 6 13 16 -60 -25 38 33 -19 35 -18 -22 -7 -5 10 14 9 6 42 -25 0 2 35 24 15 42 3 -12 12 0 20 -10 -5 20 9 -15 15 -8 -3 -6 8 19 12 -14 -20 -6 12 12 -10 14 -4 42 -20 -24 13 -4 21 -9 11 13 -6 -12 2 -21 -5 5 -1 -7 1 0 -34 20 -31 4 7 -12 -11 -25 28 -2 41 15 -9 -22 -18 -28 5 14 -10 10 19 11 12 -7 -41 1 35 -19 -32 -10 -25 8 19 6 8 -30 -12 9 -24 -19 15 18 -8 -22 -14 -43 -17 0 2 1 19 18 21 2 2 8 3 0 -4 3 -6 19 16 7 2 -2 3 0 -9 0 -3 9 -18 10 -1 16 0 -16 13 -4 -7 8 -4 5 6 14 16 20 13 -6 -1 2 -1 -5 9 -13 -3 8 -16 0 -17 -16 28 47 -6 8 11 14 5 -16 26 -8 21 32 -20 -9 -12 -5 -2 -60 12 -25 9 -15 -26 -33 -55 10 -39 -10 -19 -10 -16 36 -21 5 -6 26 15 -9 16 19 46 14 26 -1 -26 -4 10 13 40 49 -8 5 17 -22 38 -35 40 2 72 -33 62 -8 15 -17 15 33 -23 -111 -32 53 37 6 41 -48 1 -5 46 -12 5 -13 1 -21 11 6 18 -23 12 -36 -51 -12 -7 23 -32 -14 16 15 5 9 15 16 -37 9 13 -42 -16 -21 13 1 19 -31 27 13 -6 2 -24 -18 -10 13 -23 22 22 35 -1 19 9 -7 -34 8 21 1 8 -9 0 25 -36 22 -26 8 -29 -44 -19 2 -19 -28 13 22 -4 43 14 -23 11 10 -13 40 35 -24 -40 5 -48 -17 1 29 -6 -1 22 -42 -9 11 14 -9 -21 16 -24 -14 -22 35 -13 -5 -9 -1 22 -39 4 -27 -34 7 53 -25 -17 -8 13 12 12 -50 29 -35 5 -53 10 38 46 -25 5 -55 7 -43 39 5 36 -18 -32 47 10 -29 45 -28 52 2 -35 -40 -18 -83 4 -14 -14 -18 10 41 11 -3 33 -75 -10 36 9 -51 -116 -4 9 -6 50 15 18 8 -54 -23 19 -18 -24 -1 -33 1 57 -35 30 5 17 -5 11 0 -34 9 45 32 39 -25 30 30 30 22 -34 -13 22 6 22 14 -23 7 -66 14 15 -22 -31 30 28 12 -27 -24 33 -6 -45 -55 30 -56 21 11 16 -17 3 -19 -41 -2 17 14 -27 -7 77 -5 11 12 37 8 -17 43 0 0 20 -8 12 29 -13 -28 -27 -52 -4 -29 49 30 8 -10 -74 -4 -5 -17 -8 57 15 2 26 18 -60 22 47 31 -47 2 -16 -13 -38 -9 -35 52 4 7 -3 -52 -21 -50 -21 -41 33 -23 45 -3 37 36 3 -3 -37 40 -7 -15 -43 32 80 -24 -122 -1 22 29 -3 13 -3 13 -50 62 -25 -38 -19 -17 -20 31 -15 33 -14 11 -26 -18 -47 23 26 24 -11 11 -18 -18 23 20 0 -2 22 6 -8 -34 36 -37 -18 -2 -21 18 -41 28 12 24 -84 -16 18 -6 -17 16 -26 -23 71 -4 -16 -70 -38 -9 32 -33 23 -25 6 -27 8 -22 -75 44 -18 -120 -43 4 64 11 -58 82 -1 -53 -11 7 35 -43 -14 67 -26 -3 4 70 4 7 51 10 -16 -18 -12 -52 21 28 -16 18 15 8 9 34 -39 0 -37 4 -45 -16 -38 18 28 39 23 -36 -15 51 -41 -4 39 105 48 -52 -21 -1 -5 -12 0 98 -26 100 -63 79 -44 33 -77 -43 81 -33 -93 -42 16 56 -22 7 -18 -8 -50 19 36 -66 -35 9 -34 -10 -23 -56 -27 47 -45 20 -6 23 -32 13 16 -10 -36 -9 -35 -20 9 -7 -7 14 -3 -9 -19 -19 26 2 -12 11 -10 30 40 -4 100 13 14 -45 -35 7 2 -39 17 -40 -58 10 9 -13 -65 6 53 -51 51 -19 13 8 -74 -36 46 45 31 16 26 -9 -43 61 48 -20 56 -10 -24 -20 -23 80 23 11 13 1 -36 -47 27 -40 -82 -26 -36 -2 -16 -11 -13 39 64 -70 0 -64 -8 54 0 -36 8 59 20 -10 -38 3 -119 -63 -36 -14 1 14 58 -70 30 24 -45 26 -44 17 -41 16 -66 23 -42 -19 73 -2 -35 -8 27 31 -85 41 94 -50 28 -27 5 -12 87 -20 -13 -16 -55 -2 -6 -1 -5 -19 -62 25 -59 37 -5 7 -10 17 -25 -25 -24 -22 32 -28 -3 -24 -2 4 -3 6 -33 -15 9 -26 29 13 35 27 50 20 -38 29 1 47 -11 -19 -22 -121 -9 14 67 125 -88 -78 -30 -69 42 -58 89 -34 -18 0 -13 -95 114 40 21 -119 53 -40 127 -87 114 30 -127 -74 127 -75 125 24 40 66 -52 -35 -117 -96 -11 5 73 -6 19 124 -42 89 -13 19 -127 -7 7 79 -6 58 126 -71 127 5 -116 91 -44 -113 90 -7 4 -66 -45 28 -56 -101 -70 -87 -45 -31 42 97 -53 37 82 -9 9 -28 25 -24 28 -99 -104 15 -31 -24 59 78 -15 -118 -34 -68 35 -9 -69 107 -110 -45 79 -11 66 127 -28 -5 -124 42 124 1 -7 -127 119 -10 -93 99 67 18 36 8 -31 -33 -74 32 36 -120 -80 -34 72 22 63 63 21 34 123 9 -29 -126 85 -36 126 -68 -18 10 13 -4 20 -27 -101 9 99 -31 120 -88 120 -56 11 -4 58 3 30 -51 7 29 -122 -22 -32 -125 5 -91 114 127 -31 -61 2 41 -102 63 -44 -74 70 49 -29 -5 -7 112 88 126 -37 68 49 51 -126 109 -87 -126 -56 -73 81 4 -15 121 -39 -68 -65 10 127 -26 -100 63 45 105 78 -37 77 -10 79 50 -65 -5 75 -8 -42 -1 -128 -104 115 35 -14 -7 -70 3 -20 -54 -20 11 -97 -85 -128 8 -26 112 78 35 11 39 118 51 119 -117 -99 -60 -127 10 38 -24 -125 86 -77 -26 24 -5 -6 6 34 -23 -127 10 6 -66 24 2 -7 12 -62 25 32 -31 -42 48 -104 96 -125 84 127 48 125 -54 -36 31 -33 117 -42 22 127 -8 4 10 -89 49 52 96 18 57 43 42 119 14 -90 -86 -78 -100 -22 -6 83 -87 7 126 -28 38 31 -18 -110 -86 -14 38 120 108 56 -69 40 127 -54 15 -55 68 -77 55 -125 9 63 -7 28 31 -82 67 36 52 39 61 94 -39 126 -57 -70 125 65 -81 17 -35 -12 31 35 -24 -41 -116 -14 34 49 -17 127 37 -124 -10 39 -125 -35 69 126 127 -31 16 -60 -23 25 -12 29 -26 -54 26 -55 45 -63 -106 -10 29 14 -42 41 0 127 7 30 127 122 -67 55 -11 -54 56 -97 42 -112 -98 44 -60 47 28 64 -30 0 -34 -17 0 -127 42 27 56 -126 3 46 48 -114 108 -73 8 -59 122 44 30 -41 -37 -29 85 69 60 11 -87 -26 87 20 16 79 -99 -35 -48 -54 -39 -42 13 62 44 45 49 47 -91 -103 -116 -4 124 -23 -18 -128 74 66 84 20 72 127 48 84 -26 -8 20 57 109 64 127 40 -66 13 120 -95 -128 -93 28 -126 122 3 -47 -2 44 55 19 -101 -120 70 -8 33 127 -45 -97 -76 84 -70 -22 33 22 -17 22 -26 61 -44 14 -27 4 -120 -85 55 -52 -104 43 18 19 -35 30 -126 -91 104 126 -7 -7 -46 125 -123 2 -48 -56 40 55 6 -53 -50 124 -34 -48 -14 69 -23 -32 -101 -105 26 -6 -2 -87 108 9 77 -75 -24 -79 28 87 20 15 -62 64 24 26 59 67 -31 89 -60 -73 -46 -58 -21 -61 44 -111 -127 -26 -93 -105 -52 43 -123 -94 -10 -53 -90 -71 -33 22 -85 37 -105 -125 -76 -127 125 127 64 -123 83 -94 90 0 -9 126 38 -81 77 -83 61 59 126 -120 71 -4 14 -124 92 127 -6 -3 125 36 -127 -79 127 127 -127 -72 127 -38 -9 107 -19 16 124 103 -128 -65 30 -70 28 -66 21 -121 -43 44 -69 -127 60 -119 -36 4 -81 32 27 24 78 55 -18 -47 -127 64 25 -51 65 125 -3 -95 56 -20 -105 -9 56 126 118 10 -21 -18 -128 66 40 -19 85 126 -128 78 -127 49 40 26 -127 -116 -126 -65 122 -2 -22 -58 -20 107 127 -85 0 -84 -47 -120 -23 74 -21 -56 -100 5 -128 7 -53 -8 -125 -41 -107 -11 -53 -127 -54 36 79 11 26 -128 -75 52 53 -27 -37 -124 7 -109 -22 -128 -40 125 -4 -84 99 103 -34 -20 -127 -107 -92 119 63 82 123 98 40 123 93 -124 33 43 34 -31 -113 16 123 2 126 75 -48 127 -50 -61 -35 31 62 37 127 -128 58 122 112 -39 -96 58 32 126 -16 -67 39 -87 -108 127 39 -108 65 -1 -96 22 18 67 78 24 70 127 47 2 127 -127 23 39 10 -94 99 23 8 -45 56 -12 115 117 -38 27 20 92 20 101 -71 116 -122 77 -109 -23 -80 62 50 -69 127 94 20 -108 101 41 -69 127 41 -77 -16 -26 -126 126 -115 77 39 127 -70 73 -126 50 50 55 127 -10 12 10 22 72 45 54 2 18 -45 -120 -122 -100 -63 0 87 -7 -63 -92 4 -96 -50 -21 -75 -86 46 -124 -4 -39 -125 55 82 -59 -72 -67 57 1 22 -92 70 118 -100 1 37 -110 -120 -127 -9 -47 -122 -83 54 125 -122 -25 17 -65 1 94 107 -10 11 5 17 -34 35 57 -124 52 103 36 65 5 -14 -97 -35 -4 -40 -6 23 5 43 -67 126 99 -38 12 127 127 96 -19 109 -68 -122 -118 -124 -31 3 34 48 46 47 -16 -13 -29 37 8 107 4 79 104 -3 -61 -88 48 -127 -18 24 -18 -106 39 -33 85 -81 -91 -11 127 -125 122 -33 22 -127 -90 -101 -126 122 -128 10 51 -81 -15 65 56 -13 -83 16 -125 10 95 21 28 125 45 -59 -127 -65 34 -127 52 114 127 68 -89 8 -29 46 15 53 -122 52 -71 -30 -16 124 50 -43 8 -100 -71 30 101 60 -18 -113 126 -122 121 2 12 -59 6 0 123 113 35 3 -18 40 -68 59 5 -9 21 9 17 -6 111 20 92 -100 -32 -36 -90 -98 2 -79 105 54 -99 13 -85 -34 100 -123 73 28 -128 16 75 67 0 -85 -7 0 55 38 -121 -123 -127 60 2 -19 -1 -125 127 -127 -122 -81 -34 60 72 83 96 115 126 -25 33 -98 -30 -89 -125 96 -37 112 86 25 -68 -46 -31 -127 127 -6 -116 10 45 -125 -104 -127 124 -124 -76 -122 -115 -75 48 -14 76 13 36 70 -87 -39 -127 115 -66 -93 127 -17 -69 -117 -127 116 117 120 -36 123 0 40 -33 127 -43 103 -5 -127 -37 84 -3 97 126 -127 36 25 116 127 61 3 125 30 42 2 56 -56 125 125 -59 -122 20 -117 77 -79 106 29 109 127 53 17 -88 93 -120 -28 125 59 32 -28 -75 -127 39 9 -59 -126 18 20 -126 -1 -62 36 45 27 123 -29 -78 106 110 37 13 -126 81 127 -52 -68 72 -54 -127 65 -85 -117 -102 29 -38 -12 -52 -106 -13 55 -6 37 -52 -38 126 -120 127 -98 -114 -128 28 2 -78 -53 -30 117 -44 69 -51 -14 127 34 -5 23 -40 -128 -8 21 120 -2 50 -118 -82 -66 -73 88 126 -28 21 41 17 -91 91 48 -121 3 -13 18 123 -127 68 -9 39 -23 88 -121 15 121 99 127 80 49 53 -76 114 58 -83 -125 127 66 -123 98 120 55 114 27 -20 47 -2 13 -111 5 124 107 4 78 -22 -35 127 3 127 32 23 122 30 99 21 58 -56 -123 75 111 -128 -105 -97 -127 11 13 -44 46 46 -35 -108 -49 47 -128 13 28 -24 -81 121 127 98 -69 27 29 -11 23 36 -128 126 3 -114 -122 1 123 6 119 127 -86 -127 -119 -14 37 -1 24 41 -4 39 -36 -106 0 -49 -127 -79 -114 -116 4 -2 120 -63 -86 -9 -92 110 31 73 -70 -42 -119 -14 -47 127 -117 108 127 26 -18 -18 -92 -96 84 -2 -96 50 57 -52 126 88 50 -94 -36 95 -26 -31 91 124 -13 -85 -82 127 67 87 94 93 59 -103 -40 -22 -19 -62 55 127 42 30 39 -114 -19 68 85 24 -26 67 -125 -1 75 124 -22 -106 -18 43 12 -128 105 117 -67 120 -31 -72 -71 -113 48 -78 -93 18 -58 -86 110 -118 -102 -128 -56 -15 -128 6 -88 -43 66 48 69 112 -49 127 -31 -127 127 127 31 -11 -25 80 -90 -60 -39 40 -32 -124 78 -31 -71 -112 4 -26 -49 -61 -74 127 -32 14 94 -42 50 -101 8 -2 127 -79 48 -125 56 20 40 -20 49 -83 17 36 45 107 -41 119 -52 91 -56 127 -69 -13 52 -31 87 -21 -29 -17 -92 127 -117 -78 71 6 -1 -63 -127 -9 112 -76 -123 70 -63 42 40 125 29 -104 -83 -127 63 76 49 -114 39 82 106 -127 70 48 9 9 -58 -18 -54 -31 56 66 1 -61 -114 47 46 -55 4 127 -13 100 83 29 -102 10 -48 29 126 20 19 32 -97 26 97 -37 -85 127 -112 29 1 -115 0 -121 -100 -41 -120 32 -116 -11 126 67 1 -46 -127 -94 -69 -124 127 125 -24 -127 5 -107 39 -108 46 125 52 -126 115 -41 121 95 -122 17 -45 -101 -122 40 9 -126 3 -48 -21 -6 -125 117 81 20 14 -115 -72 7 -40 -60 46 -11 103 27 -56 -124 4 106 51 -128 -61 -89 -78 124 30 -89 -119 51 75 127 -35 123 127 123 95 79 -121 101 54 59 27 -105 2 25 -81 126 15 57 -52 111 -9 25 115 95 -30 121 95 40 59 124 124 -84 2 -48 76 -18 -126 39 65 0 -71 -59 3 -57 63 -58 -37 28 -50 -8 9 -56 0 -75 125 -125 -51 -46 -119 73 8 -96 5 24 45 39 -28 -126 9 16 -78 -105 -23 -65 -3 -88 -47 -36 -49 -38 -125 34 -95 39 -78 -87 102 84 -12 105 -38 -23 73 -112 17 -35 -125 -32 -58 -26 2 -49 88 34 -52 -14 -57 103 -91 -60 -20 -49 93 -115 75 26 87 -47 -53 -125 57 -5 -87 48 9 22 -67 -12 102 -72 96 37 122 -48 -48 -128 124 -36 -126 92 -74 1 5 -128 6 -115 -77 -75 27 -50 -45 39 127 -75 125 -115 -48 110 -16 -126 -126 -1 51 112 126 123 29 127 -89 69 55 62 -113 -30 112 127 -35 -128 -10 -124 97 -6 -18 -54 -123 -125 76 86 -33 -122 83 -85 125 -128 -61 0 -32 -93 32 -24 -5 -86 -114 -20 -3 -128 -12 -47 11 -92 -84 4 49 -85 -127 21 -43 -6 113 -114 -97 40 -125 123 -109 38 -16 125 29 89 -91 -31 -97 127 -71 41 -19 -54 -121 115 125 -46 105 -127 127 8 120 -9 -14 127 4 34 24 -69 123 72 57 -115 83 -56 95 -76 -52 -128 -70 61 21 -75 10 26 -125 -18 33 -91 118 -127 121 -94 126 -60 17 -57 -54 -41 127 -43 107 -118 -18 7 58 3 -41 5 -121 -15 -128 -61 66 21 71 127 -128 124 -30 -121 -18 -119 14 53 116 73 24 -72 84 108 118 17 -106 126 -86 -127 -106 0 -37 38 -8 18 -125 -108 71 -3 76 4 -117 -92 -81 20 34 -10 69 -65 -35 -90 98 -11 -41 -83 37 0 -47 -38 -3 60 -73 -111 49 -124 127 82 -123 -7 49 49 -82 31 78 -126 127 42 -64 35 93 127 -55 -125 37 -33 -90 -25 74 -69 -84 -32 -118 111 72 -127 -88 83 47 92 -39 121 -45 -19 2 -116 68 -91 30 39 14 125 99 -35 127 -128 40 -68 -64 -63 -126 -116 127 -6 -17 -45 -29 -84 105 126 -77 -66 -45 66 127 122 35 123 71 127 -53 -34 -127 126 -22 49 80 74 -19 -62 -69 -118 -41 98 -128 -98 -103 -94 -77 127 11 9 -68 -81 111 -9 97 25 60 127 -56 122 115 -36 29 -20 57 -66 85 16 -126 -53 82 -127 -5 47 -29 -125 -122 -73 -80 9 80 -90 112 -59 -29 6 -125 67 17 -68 -39 26 -39 18 17 14 34 -98 -48 -83 126 113 -22 115 -29 -10 -89 70 -123 24 -32 121 44 -126 92 32 -66 -50 20 84 63 -16 101 -97 -122 -127 -120 -4 57 -51 81 -112 63 -120 -80 100 90 -123 65 53 -9 -27 87 33 62 -23 118 -78 126 -126 127 9 79 -9 -47 -3 27 2 -7 41 -97 -53 -29 -23 4 46 -34 -4 14 26 -31 -72 46 -29 -29 -52 41 -80 -16 6 4 -7 31 -3 15 82 77 -27 -2 28 -52 124 -48 -13 -28 23 -21 35 -20 -114 37 -86 -43 73 -49 92 90 32 51 -17 41 -4 -1 -53 32 -25 -24 -16 -15 -43 84 44 -74 -4 -10 -54 6 23 -38 2 -110 -16 47 8 27 18 -6 57 -42 0 20 -12 17 -47 61 22 35 127 122 71 -24 -46 -9 -6 -22 15 42 -9 19 37 -126 2 71 46 -38 -45 -22 -120 45 -127 -84 -17 107 -73 -24 75 -5 15 -23 -63 -14 3 -43 35 -126 21 -68 -19 41 -45 126 2 -34 10 25 -12 43 4 9 -128 -3 124 -43 19 0 64 58 41 -34 -28 27 -42 -39 18 -5 -14 -47 -1 -81 -3 50 -58 12 6 -87 -5 9 119 79 22 5 -20 75 14 -32 38 -68 -12 -21 -33 51 121 102 -69 -120 -33 2 70 -35 -62 -25 -47 -38 10 78 5 51 -23 33 -105 84 -28 78 -99 16 -77 -127 -49 -49 -107 -60 127 124 127 -45 -80 74 -65 47 38 16 -68 -6 -3 -79 -9 68 109 -50 -65 -114 -13 69 -10 -117 81 98 -32 -19 -38 9 60 6 39 39 -15 -10 -125 -17 -17 94 -120 20 -71 -39 39 -63 55 65 74 -15 -53 -25 -102 25 -124 -50 -123 46 15 -125 -76 -54 -41 -30 7 -52 9 -56 -8 28 -128 -10 -126 -9 127 18 -60 11 6 -74 -74 127 -34 -44 94 78 -37 37 -41 -19 127 -12 -12 -92 64 22 -28 37 6 8 -17 22 121 -34 -22 -5 39 -7 74 5 -14 55 -78 26 97 -72 -101 -99 93 100 100 38 -38 47 68 100 9 28 -5 116 115 63 113 28 -103 -55 -124 31 -65 -124 -116 -51 -31 65 -68 -13 -22 -62 38 41 87 7 -10 19 -23 -10 -47 -21 118 -25 -63 121 -42 126 -36 -46 56 -93 16 22 4 127 94 18 15 -115 43 124 89 -14 30 52 124 127 -57 71 84 -82 -45 56 10 -6 -46 85 -40 4 -66 -59 -126 6 127 33 -94 -56 -41 91 33 -73 77 -66 47 50 -40 -113 121 -60 59 126 4 -112 -66 105 -126 95 -61 -40 6 -29 84 21 -9 -117 -45 -90 -28 19 -18 -16 -21 -36 32 8 22 -115 41 27 61 -4 47 2 -18 1 -43 -35 -79 12 -103 127 89 68 26 52 31 5 77 5 99 22 -30 25 -126 -45 -2 -32 -46 -71 21 -6 -32 32 -125 -14 38 -49 -8 -17 -42 -21 -84 -49 -49 108 -2 -95 59 -3 7 -43 -49 -9 65 127 32 -128 2 -62 114 -99 -4 54 -35 -110 -18 49 -1 -64 121 -114 -117 -62 -27 -89 -99 18 127 12 30 -71 65 63 114 -82 67 34 -53 -123 15 -70 68 -49 -16 -13 -94 -28 -70 -34 -81 -127 -58 -46 25 -123 107 -25 8 -127 -29 78 -41 -12 71 28 -45 34 -8 -42 -96 116 12 103 -127 -117 25 -46 -124 -109 3 -114 13 -26 -59 -5 65 -39 -40 112 80 103 18 28 -47 -7 23 -77 32 122 103 -19 -24 -22 -101 55 -127 92 103 -4 13 -17 7 -104 36 -33 -80 95 -104 51 87 -12 -23 -59 -127 -58 -93 16 97 -44 -124 -124 -12 -67 50 -120 54 -7 -5 -83 95 -32 -107 24 -23 -124 -56 20 104 -106 20 -77 21 53 -126 -18 -33 93 127 -111 -62 39 -1 -87 -24 52 -120 -47 9 51 76 -21 -128 -50 126 -71 -25 89 24 -102 51 -76 16 -25 4 -65 19 74 -125 34 -101 -46 52 -33 -90 -45 -37 66 -120 -18 53 121 -93 127 -24 125 -24 12 127 18 21 73 79 21 61 -103 84 -78 67 -11 -63 -126 2 -5 97 -33 -49 -114 1 -69 0 -65 -26 61 16 -13 -38 -79 53 102 19 35 91 54 22 5 -7 -49 -16 -119 -5 -106 19 101 -8 102 68 -8 123 15 -52 -8 -110 -86 89 -5 -66 -56 107 -35 77 115 90 -63 -44 -22 -58 -62 -10 -44 -66 -80 -86 86 -44 -41 82 8 90 -80 -109 67 -87 127 56 24 -127 -33 -25 -127 -22 -52 -65 -5 -45 -73 -4 127 25 -106 20 -78 -31 -21 -47 -58 53 1 47 -87 76 113 82 -60 33 -107 -60 -62 -13 40 1 -3 -103 -65 -9 -46 1 -29 -70 -5 -51 -2 44 14 62 127 30 -107 -62 15 71 -88 95 -29 33 39 -52 -14 12 -27 27 -17 36 -60 2 -41 -74 6 -48 -46 42 -29 38 36 64 -22 0 60 10 -37 22 -24 3 1 -32 11 -16 -27 77 -71 63 8 93 5 -113 -67 -49 126 -64 14 -105 47 -89 -49 12 34 -73 -27 -16 -17 -53 27 12 -6 -4 -31 -84 9 -126 62 -113 -11 44 -114 -56 41 -14 -53 72 88 -61 92 26 -127 48 31 -24 44 -28 -12 50 -14 -12 -11 86 85 106 -32 31 -74 -34 -8 -27 34 1 -8 -125 -77 8 40 38 43 5 -33 -119 -6 -14 -27 -19 92 6 33 -69 -42 -8 -82 101 -5 34 -25 92 -88 24 -37 49 62 -12 90 38 -49 -3 -23 3 13 -39 -7 -115 98 58 -125 17 -39 56 -73 70 -13 -93 81 98 2 -2 26 64 -58 1 -35 -59 -41 -83 50 -9 -41 -16 -12 81 74 37 -49 99 53 -18 -36 -36 127 58 0 53 -25 124 -84 12 6 -56 23 55 67 -80 -43 -61 -14 33 33 70 109 29 49 -6 -14 47 -28 27 -121 2 -80 91 32 30 28 57 -86 42 0 -69 50 -8 -64 -19 27 -43 -11 42 39 78 119 120 -112 -19 -49 23 2 -52 8 -1 102 -46 -10 72 26 18 -10 -21 1 40 -45 14 27 45 77 -86 -102 -71 38 -36 9 -59 75 16 -86 58 -12 73 49 -30 -54 -128 72 9 75 46 -25 68 42 34 11 88 -56 -32 44 13 111 -70 51 54 -33 85 -55 24 102 -67 106 -74 -18 -76 121 -18 -32 1 -4 126 -70 79 -32 123 108 58 -8 25 -25 -37 -38 107 2 -47 -70 63 3 91 20 21 25 -33 -31 15 47 -1 -13 -3 -10 7 -8 -45 -3 11 33 -33 86 -22 42 -7 3 117 18 -23 -42 42 33 40 113 24 -40 23 29 -30 -47 32 -51 60 -14 5 25 -19 -34 2 -90 57 127 70 -33 -2 123 -44 -26 38 68 15 -15 -81 47 32 99 37 71 -2 44 110 127 -11 -50 77 19 21 36 -8 8 4 -1 -2 -96 -17 -60 105 29 48 14 -8 -121 -52 -2 118 51 13 -46 43 -33 82 0 -59 -49 21 63 -8 -36 -28 20 35 -73 65 -76 19 -19 -13 35 -119 127 -22 86 37 -57 85 -74 -35 -55 -90 -72 18 -67 -38 82 -17 -29 -114 5 78 -7 3 -18 -22 17 5 -63 -114 -109 127 10 -61 35 54 -59 -116 -45 7 56 85 -71 74 84 11 50 -114 27 7 84 -108 37 -22 56 22 76 15 -123 -7 -5 91 13 -27 109 22 72 68 -27 -86 -91 18 32 -30 0 27 51 -89 -76 74 -85 4 -30 -64 -24 14 -25 58 -18 -101 -102 51 -14 -66 15 -75 -9 127 -62 -95 -2 19 66 64 -15 -34 86 -94 30 -3 107 -12 81 -80 -1 71 -74 -61 -79 -124 -45 27 -10 -6 -102 -30 6 -38 -39 24 -23 37 -91 13 -34 -8 32 19 125 115 121 98 22 -10 47 8 40 -3 47 -20 21 23 -113 -118 -14 6 5 33 -11 -120 86 76 34 68 14 127 77 126 8 10 80 39 -22 -27 -21 -57 -44 -60 -42 -12 -14 -24 10 -24 37 29 -91 77 52 43 -80 106 -23 -70 -23 66 -82 -31 49 -43 -3 -92 -51 35 -30 -15 -8 126 98 17 -45 71 -38 72 27 55 -26 89 -18 -60 -16 87 40 36 -40 -115 -13 39 -49 -34 -117 3 -55 2 -17 60 -14 -70 -33 -38 -4 104 115 16 -61 -38 36 -4 5 35 -28 60 15 6 27 -3 63 -122 27 -7 11 -16 -45 10 30 -28 -20 0 104 33 53 -32 37 86 82 -16 14 46 32 -9 -55 87 -15 -87 5 -7 62 14 -61 41 20 -89 -20 -58 88 62 20 -60 51 125 -126 -53 -16 21 61 16 -11 -31 -44 24 -71 80 -104 -8 -75 -123 -70 -60 -70 29 22 -128 62 -23 17 -28 31 2 -36 -27 -21 111 4 127 32 -18 32 -125 70 -123 -25 46 -36 50 38 -20 85 -28 -26 35 16 -117 59 12 -52 -16 34 36 39 -6 127 8 -106 -26 -3 24 -1 -34 -28 -92 40 -63 -124 80 -15 27 -24 -36 -6 15 23 15 -52 -8 2 28 -105 -126 102 -9 -64 27 -36 93 31 -11 13 9 -47 23 35 8 16 -3 -11 -90 -40 -72 52 105 -23 -9 -105 9 61 127 63 -3 10 -18 -51 20 15 -28 84 73 43 -128 109 99 -126 -128 51 -71 77 -62 -63 74 79 26 -35 125 -14 -101 8 -109 31 -126 -126 -51 38 -52 -73 -3 31 -127 -80 -57 -67 8 -15 -29 -28 -12 13 125 -127 -2 63 24 127 -51 31 53 -91 -65 42 -127 -57 122 -62 -68 101 7 -63 -104 106 -102 81 24 -125 -42 1 82 54 -118 -1 -55 5 10 -122 -128 -125 -124 -123 -63 -20 22 62 44 28 -114 35 -128 -65 -127 -31 -41 127 124 95 126 61 127 -37 63 -125 127 -48 -76 6 -47 39 -82 6 127 6 -72 -91 -115 -22 127 -68 -125 28 -87 11 25 -126 79 -10 -102 -63 -47 53 16 10 -41 -28 44 127 -11 17 29 -30 -31 -78 32 73 85 -76 -128 -3 54 -125 -118 66 -56 105 44 -19 -71 53 77 27 40 47 95 -12 13 5 -99 26 -11 39 -74 -90 74 -3 -127 12 21 71 -23 -102 -52 16 103 -13 84 11 -69 26 13 18 87 40 -11 -119 -32 34 54 3 111 -24 -69 -2 104 -32 -35 80 -127 8 10 -124 72 6 -79 19 -80 -4 -92 -29 -10 0 -128 -125 -122 -115 14 -62 88 64 35 -90 0 6 -125 46 -52 47 4 115 22 52 126 79 127 0 -39 -125 127 -3 -69 -41 77 -42 -18 65 127 -69 -44 -30 -53 -123 -6 33 -24 -34 -108 -41 -21 -74 29 -37 -121 -78 23 -46 125 92 -38 -23 -11 32 20 -21 72 19 -14 -39 -34 -17 125 12 -74 -41 61 118 120 102 -106 104 -4 -124 -58 -30 126 85 -37 123 124 81 127 -71 28 11 108 44 21 127 36 102 127 29 7 93 127 -77 -121 127 40 -74 33 127 -38 25 -89 -57 18 57 -117 68 54 -41 127 120 20 62 -89 -65 99 22 -118 -85 -127 -7 67 126 -29 51 14 1 -123 29 -37 48 64 93 54 -11 127 121 98 -21 40 -31 -34 -28 119 17 73 96 121 92 45 -23 -83 -91 -67 115 123 -19 -124 64 -20 -103 10 46 46 -30 18 95 -66 90 13 54 77 15 -128 121 121 84 -30 -43 -15 127 -117 -124 62 -56 -36 -128 20 42 17 -54 -34 -125 71 -38 -46 14 11 127 -38 -14 103 35 127 58 9 123 72 -16 68 -61 -126 -128 16 -84 74 71 79 73 -12 76 -127 -5 126 77 -37 100 -41 -12 -9 114 29 -16 -126 -125 124 50 -15 17 -23 -85 39 105 105 10 5 113 127 60 -82 91 -27 12 -37 122 11 51 10 33 -73 44 -128 121 -77 -7 14 119 -21 -91 62 -22 -120 -62 -100 4 52 -42 -16 36 127 -3 73 -12 -124 33 11 20 65 127 109 71 -28 8 29 63 50 -75 -15 62 -127 45 -13 -8 -15 -58 -55 -3 -106 38 -113 -26 74 127 -30 -36 -52 10 109 82 -127 126 -6 43 -36 -4 -108 3 -7 -65 -125 127 -125 74 19 -122 28 46 57 -35 -66 -17 48 -21 5 15 86 -23 42 57 -44 -42 -58 -41 5 -90 120 -77 -128 -85 -49 62 25 -30 -55 2 -118 -82 50 106 -11 127 29 -44 -7 -27 -99 4 73 -34 121 -35 -69 28 75 -109 55 -72 122 -2 21 94 56 123 -95 114 -107 7 127 114 32 102 69 -16 -94 -30 69 127 -106 47 51 46 71 -112 48 -73 -42 -49 22 -43 62 -21 -6 -46 122 36 113 -109 -127 -111 70 40 101 127 123 -19 -8 -109 16 36 -45 16 -42 66 -128 52 -32 -42 -7 59 7 8 55 -20 -11 19 126 60 -19 -57 -45 -49 126 -42 -28 -43 62 77 58 -7 6 -71 3 -53 -34 13 -107 127 42 24 8 -81 -1 46 -4 41 99 -48 18 -98 6 -62 -60 -55 9 -16 22 122 16 62 -32 -33 47 -128 80 4 -57 4 -17 84 -36 -125 -73 -56 -3 33 -24 122 82 -126 -5 -39 -126 12 94 3 25 124 -67 -90 -59 -125 -8 -15 -69 5 -128 75 87 102 -91 -89 -70 5 34 37 64 -9 -126 -39 -68 63 -110 75 41 0 29 -98 94 -59 -33 0 -67 -21 47 -17 -19 6 127 66 80 1 -126 -59 26 91 21 82 42 -85 34 -65 -38 83 71 -1 83 -68 -128 3 -4 2 9 -31 37 -52 -121 -17 32 45 -26 -39 16 30 127 102 -24 49 57 -37 -67 -67 -14 56 -56 117 38 -107 -87 90 -71 -10 15 3 -14 -3 111 64 126 18 7 54 24 59 -75 87 -15 -61 77 60 -5 -64 -28 25 28 43 10 -28 25 -57 -1 -24 -36 71 -44 15 12 38 -48 1 -3 30 -14 23 6 93 -5 -61 67 10 22 -48 -47 23 -15 5 36 -24 -7 -24 37 -47 -10 83 -4 9 -17 -110 103 54 70 -2 -49 59 15 11 -92 51 70 81 38 -8 -75 -27 83 33 8 20 17 34 40 11 -26 -92 14 25 56 62 -43 11 -124 24 -81 25 81 5 7 53 -23 27 49 3 -11 -15 -111 -127 -24 18 -4 3 2 14 11 29 -49 26 16 -56 34 39 -40 7 8 -1 79 43 3 28 -11 -7 9 -128 8 -52 -55 30 35 36 -15 -31 -33 -38 -10 0 18 -17 4 13 19 2 -9 -33 -110 -65 7 -35 -10 61 32 21 63 8 -126 -41 -16 -12 -38 -121 27 -47 -123 26 -55 -6 21 53 -31 -13 -45 2 -8 21 -102 38 -95 -64 -1 15 -58 -53 -35 -19 8 -49 7 63 92 -15 -18 -58 -20 48 -15 24 -4 17 -73 -2 43 -21 38 -43 -109 -40 57 -63 99 5 -10 -81 -8 49 13 85 106 -15 -128 -72 42 30 -90 86 -4 -44 -108 17 -20 -43 -16 -13 8 103 18 20 -94 24 -47 -5 -27 -23 0 -8 -3 -5 -17 -8 -6 12 37 -29 6 -40 -77 -95 -10 5 -126 71 -29 36 41 24 -61 -18 -16 39 15 -62 11 -72 -5 31 33 45 -28 34 -45 25 8 -27 15 1 -22
-36 -43 8 -25 -42 -31 127 -51 -25 26 23 31 73 -36 -37 72 15 -2 -103 -56 -58 0 -15 -38 -45 -46 30 32 20 -1 -33 36 -78 44 4 12 -63 -95 40 -18 21 48 -26 -5 24 -29 82 -17 -21 44 41 -12 7 19 47 -38 -26 22 -60 57 -51 -36 83 47 -30 -11 -50 -14 66 -85 58 14 46 -18 8 6 -4 -42 21 7 74 8 -12 28 11 -94 0 -11 6 -12 10 -23 11 3 16 24 -29 -20 45 17 -4 -71 -97 -62 -26 -76 4 20 -61 43 20 -42 4 -9 81 -45 -55 -9 -62 61 -31 100 -11 4 -13 4 -21 -49 -15 77 -14 49 12 -30 -7 4 36 -73 -11 82 53 -45 8 42 125 106 75 70 -44 38 18 -41 -41 32 -33 -48 91 -104 -128 125 78 42 -64 -40 -101 64 76 -56 -28 -69 -36 -30 -37 31 28 -41 -120 -49 -61 7 -68 26 35 36 -15 -21 -58 -59 -6 27 80 16 0 40 -6 -38 -60 -60 -1 56 0 21 -55 -44 -88 38 81 47 18 63 14 67 2 22 36 -49 12 -26 35 1 -6 -64 12 -87 25 -46 24 38 -3 46 -74 27 -6 30 -8 -13 70 22 -30 -30 -85 -27 32 -33 19 -24 -14 -1 -124 33 -48 -70 -17 -38 13 -115 37 -42 -64 -19 40 -31 -8 -35 -16 -89 -17 -16 9 -85 36 59 -11 -4 14 6 47 66 3 -16 30 -75 33 -5 -92 51 9 118 -110 -45 -82 50 -65 -39 46 -7 15 68 -26 24 56 -126 24 42 -17 -12 5 26 -6 -113 -5 76 127 32 93 12 51 -6 14 84 126 52 -43 47 -6 48 20 -7 8 1 59 70 37 8 15 30 33 -6 -38 56 -65 37 -38 53 -58 -19 -5 -7 -32 22 1 113 -10 -66 -3 -37 125 -26 41 -102 -63 127 -64 -2 -24 -27 -9 -13 -3 -42 -105 99 75 72 -27 13 4 27 11 16 -36 36 -19 -112 -100 9 10 42 -30 36 -128 -26 -77 -6 -63 94 33 -37 43 75 -71 -11 -85 -7 -62 -73 67 -4 13 -2 70 -41 -20 4 -6 54 40 52 -32 117 -36 15 -13 6 -45 -71 30 27 43 18 35 -16 45 39 20 -33 38 55 -93 67 79 72 -8 -29 9 -9 -60 -18 47 21 127 90 -37 39 35 31 -10 54 1 39 48 -68 18 8 -64 -99 29 -40 80 101 -46 60 -47 -48 -47 52 -10 -2 102 21 -22 27 54 -6 -46 2 -46 -87 4 -30 -56 -47 1 51 -24 -17 15 -17 -15 7 -5 -60 28 -32 -67 -48 2 11 51 28 12 -95 11 29 -26 33 16 21 27 -10 -12 -15 -60 7 -85 -9 -1 -34 13 -47 -37 -31 7 -26 -13 13 32 10 12 1 -22 54 33 9 12 -47 11 -4 -20 90 -35 -17 34 -38 72 62 -62 -6 0 37 -117 40 -48 28 12 -15 -11 -76 -39 77 34 -2 49 89 -49 -15 56 -32 4 -39 -76 -44 -29 22 -12 10 -50 25 11 -55 14 83 -90 60 62 32 17 9 -10 78 28 50 31 4 -30 -30 -13 51 -10 -15 57 32 -124 57 -69 -43 -1 9 -51 57 -76 127 55 -53 24 42 46 -36 -26 6 -72 51 -41 -2 20 43 27 57 -51 -46 30 9 1 35 -18 -83 18 -2 66 7 15 -44 50 82 -32 35 -64 4 -11 -4 -4 -35 0 -61 -26 -45 -26 -20 -27 -12 45 -26 -94 -29 6 25 24 63 -44 -18 126 54 4 14 -35 45 -3 89 -23 11 -44 -29 -8 18 25 80 -24 15 41 0 -27 -40 1 17 -4 -29 -26 9 24 -33 5 -22 -40 20 29 20 89 40 18 -18 101 17 31 65 -39 -15 42 19 -46 36 -87 -80 4 -66 -28 16 87 -9 -50 51 -66 -102 -33 -26 -13 -7 -87 15 28 -14 -5 -69 3 -66 -17 -56 -11 71 22 72 -49 -39 -26 -60 32 18 76 24 -2 42 15 50 -45 -8 -19 -22 -75 63 23 -40 -44 -21 100 -88 -38 -51 13 19 -46 -6 14 -50 -11 -27 27 23 13 6 8 -6 82 -18 1 59 -34 62 -31 84 -60 53 8 -1 23 74 50 -44 -53 32 -7 20 -44 54 -39 -109 -127 2 -117 -61 -21 31 40 32 5 -10 -19 -7 -66 -127 45 -19 17 -126 -1 22 -16 35 -21 -73 -14 125 -18 -13 -35 75 63 87 -7 8 -11 -52 -30 -79 -48 -13 28 30 -79 -17 -56 10 -17 3 -30 -10 2 34 -45 -63 28 -37 39 -66 -9 58 -67 -18 15 -37 25 66 87 8 7 -111 53 -50 44 -36 111 22 72 67 -77 10 -7 42 22 -1 26 3 103 22 -65 -10 69 -48 -44 -30 -21 18 -82 2 -13 -43 1 8 87 -28 -56 66 -58 -10 5 23 -33 47 -48 -46 -46 63 22 -112 -58 -29 -22 -13 106 27 25 -31 21 71 -36 20 9 51 -19 -63 91 -38 -77 5 52 -20 78 27 20 22 -1 -12 -20 33 57 -25 9 39 -49 -28 39 -60 -15 74 35 -35 -14 9 -27 39 -127 -103 19 55 20 73 59 25 -29 42 10 -17 -11 -18 -29 21 40 12 53 -68 -27 -77 -68 67 111 -15 -2 -29 31 -20 5 -128 94 -11 43 37 -31 -35 34 73 33 46 41 85 -85 -42 19 37 -68 -2 5 -2 -3 11 -61 93 -63 23 -106 74 97 -48 -46 -27 -23 31 1 48 -8 33 54 -128 -90 37 -9 -63 44 127 -45 -35 7 -33 16 -2 19 -48 48 48 -71 -62 -63 -65 -38 -83 -5 -95 -32 23 -41 43 -11 50 11 -16 -78 -54 -12 -34 14 -27 57 -49 -18 -2 109 -10 -7 -30 30 -21 -126 -18 84 39 12 7 -38 -40 -34 -8 -16 71 32 -40 -8 74 -11 -47 44 12 14 0 96 33 -17 -51 -9 25 0 -13 42 27 -25 -88 -23 -38 32 -28 47 -3 28 13 80 14 -18 3 -15 4 19 -15 -12 12 -3 -114 -37 -72 13 -3 126 -62 -1 -99 41 56 11 -117 31 12 -12 -21 60 -6 87 13 110 -125 44 -75 5 -7 5 126 53 46 -27 5 2 -2 56 66 -20 -127 -58 21 -70 15 28 45 -25 84 -58 -114 16 -84 -42 -49 -64 92 51 56 36 -77 -53 12 -115 -5 -17 13 23 -25 -25 -14 -123 10 44 126 111 -53 1 -40 38 21 3 1 -107 45 9 69 -36 12 55 93 102 -20 -10 46 -75 24 66 21 7 48 122 19 9 59 69 -37 31 25 -43 -1 -23 30 -46 4 1 -6 -41 23 -93 79 60 77 -60 -77 -23 53 -31 2 -127 7 -25 28 74 8 17 14 -79 -14 -82 32 44 -124 -55 65 -41 -25 21 -56 40 -70 -19 -14 -15 -57 32 66 13 -19 -44 -18 2 -1 48 -22 1 -30 -29 -59 -11 44 -65 4 118 26 53 40 -31 -15 24 -36 24 13 -18 20 -5 -2 12 -36 14 118 10 43 31 -8 3 -28 2 -26 9 -48 89 24 -13 47 55 -48 11 61 -22 -25 45 15 -6 -94 14 37 19 6 46 9 -33 -27 -128 -15 -20 -126 13 -97 21 -45 7 14 37 94 -35 -48 -5 24 -36 -1 38 -93 -82 -39 95 10 8 -68 -27 5 62 8 37 -37 63 -79 -3 -88 -3 -108 -37 -16 45 67 23 -1 44 89 -56 -26 -66 -11 -32 80 -28 42 -31 -67 17 76 32 -50 -36 75 -36 -62 -86 8 12 -62 21 4 73 -15 17 -44 -13 -60 37 -5 1 -11 -8 53 -13 26 -31 101 39 9 -3 -59 1 -27 19 80 -7 39 -16 -15 54 60 -24 -53 106 -128 5 58 -8 53 -19 -16 -2 58 4 -3 40 9 -60 -29 -14 17 -91 -58 -21 -17 -1 -12 32 -94 42 38 18 -61 9 -7 11 38 -35 44 5 -22 42 -17 -18 -35 26 -9 61 80 -10 -5 39 34 44 -100 41 -10 28 103 -30 127 37 80 -31 -34 60 -8 -65 -121 -5 11 53 -30 -18 25 20 37 80 48 -21 -29 -44 -76 23 -15 -112 -88 -108 -53 -41 -116 -22 -2 18 -19 -75 49 22 -12 12 97 -32 -42 90 32 -53 2 42 64 -36 86 45 25 50 -81 32 -27 -15 -115 -8 -90 -6 -13 11 68 42 18 63 -26 40 24 -89 62 69 33 77 40 54 -44 50 49 -68 9 7 16 43 108 -58 -92 16 -15 -57 72 -56 33 9 -31 70 4 -52 -5 -72 -21 -19 -47 42 -30 -39 -24 49 -7 10 -15 25 -6 -68 49 98 -28 86 2 70 -1 75 32 31 4 -6 -91 -13 -59 52 -23 -13 37 68 45 -10 12 9 -22 38 35 38 -71 -24 27 -60 73 -37 28 46 38 -49 43 -120 -4 -70 -40 -75 42 -33 10 26 -78 5 9 -55 17 4 -75 -90 -2 -127 72 -47 -43 -40 -15 -11 -23 -49 -20 -9 -13 66 -8 46 -8 -8 -21 15 30 -111 13 -9 80 -2 -29 18 -38 24 28 63 -21 49 9 23 -14 68 4 14 27 53 -6 -14 25 -33 105 80 -29 78 27 64 -9 -1 38 -31 -10 2 88 -17 55 -91 -39 2 -7 -98 46 -62 -33 59 -71 -127 -47 -91 43 -19 50 2 -79 55 37 -113 26 -12 -17 -17 -23 25 61 3 52 -30 -22 -2 -13 33 -104 48 97 62 11 -32 31 55 14 26 57 53 71 3 -39 -8 -2 -29 -45 -72 21 10 -2 -95 -127 -43 -10 -2 19 -24 -13 -60 -12 14 47 124 -83 13 -34 37 -26 13 9 7 -14 -6 -80 -32 -104 55 9 -77 63 -19 -13 -25 92 -19 -15 70 7 0 -8 -29 -69 -15 18 -36 -11 65 -6 -24 -10 -37 0 -55 -17 27 21 59 -18 -18 -21 -60 -115 74 37 -3 12 -34 116 -12 -77 -57 -3 -95 -11 29 77 -29 -23 37 41 -26 8 -31 -42 -9 -43 40 -50 16 -19 -45 41 110 40 101 -44 -37 52 -18 1 -23 -23 50 -21 5 50 -125 125 0 -121 5 -24 8 -47 -42 58 -36 -96 27 17 9 -58 -20 -2 1 97 11 75 46 33 -15 70 -25 -9 27 1 -58 26 -18 32 29 -100 -25 -68 -42 -72 85 50 -19 -115 -91 -63 8 34 -11 2 -10 -84 -64 33 15 -22 40 -11 -28 67 -12 36 83 -61 -26 29 57 24 -5 30 20 -51 21 90 -98 -48 77 20 0 44 24 49 -113 -3 73 -33 122 10 -76 -1 92 -114 -42 49 -36 99 24 99 -51 -102 51 69 -107 74 90 2 67 9 -6 -48 -98 0 37 52 36 89 0 -39 -8 -58 -70 42 1 -46 42 21 59 -50 36 -15 -77 -32 83 70 -90 -56 -11 -71 1 70 5 22 52 64 51 40 -15 49 -29 -56 46 87 -29 -46 -70 41 -21 -21 -84 -86 43 23 35 -23 22 31 37 -46 37 36 -29 126 -22 30 -72 -22 20 9 50 23 4 46 -64 52 20 -98 22 39 40 50 24 34 -30 -16 65 17 11 -45 17 2 -28 84 46 -12 -13 -7 44 -39 -20 33 54 -6 82 85 55 5 54 53 -18 -108 106 10 11 42 56 -79 -47 -97 -36 -38 96 25 19 5 2 -14 -34 28 53 -46 73 24 -24 -43 28 -33 -9 -10 -18 47 80 38 13 -54 26 -3 61 51 2 4 -19 28 -22 4 -43 24 -34 -105 54 -111 -6 53 -45 76 85 60 -17 6 45 41 12 -48 39 8 64 -43 -23 14 -18 -28 58 -25 -38 -14 -85 81 -86 -15 -71 -46 -22 84 37 -6 17 7 4 -47 54 27 51 58 34 97 34 10 86 18 -46 -75 -30 -29 -15 6 42 -40 30 -34 -29 -46 -8 6 -5 117 -2 45 68 -3 -13 10 6 -16 -105 -128 16 40 -2 -18 77 -53 -18 -41 -44 -17 39 -25 17 -28 37 -19 -5 18 12 19 10 1 -51 -38 89 -61 7 -24 39 37 -29 -7 -88 -18 80 -126 21 49 -64 -44 44 7 -58 -124 -112 86 0 -16 83 -33 -42 -55 -24 -21 -15 -59 11 -44 19 123 -46 47 -25 124 -18 -31 89 -49 46 -29 51 -12 28 46 -14 -33 55 23 6 -37 7 -92 -1 12 -21 41 -8 11 -75 -8 -44 -61 23 -100 94 29 4 -26 32 -4 52 122 20 102 4 -60 29 6 -1 -24 17 27 18 -3 20 66 -7 41 -99 -50 13 -7 25 0 -2 70 -70 -72 36 41 29 -32 -28 114 -39 -22 25 8 -96 25 -19 20 38 -11 -15 27 -32 11 -36 32 -24 -2 -4 15 0 11 -53 21 -65 -1 -34 10 107 23 69 -91 2 -93 107 38 -3 3 13 -13 49 30 2 0 43 -61 25 -55 49 -59 85 -9 -66 -86 127 -47 60 -4 80 24 26 -52 35 -17 118 -81 27 107 1 4 -62 25 -30 18 -12 127 35 -17 -7 -115 63 -89 -2 0 -23 87 38 -7 -53 -30 7 7 -45 60 -80 -30 33 -28 -62 12 36 -10 68 -64 12 -85 9 19 38 20 36 -15 53 2 18 -25 -9 20 62 -27 -38 -13 -42 -53 -6 43 -58 -35 -33 -39 -22 -7 -44 44 -97 -34 -3 11 -76 23 3 8 -59 15 -35 38 -12 -79 8 60 -38 -17 -56 -107 16 -50 6 29 67 -21 -15 -30 72 -18 -29 37 -2 7 25 38 -21 3 -12 -53 -16 14 -58 -4 -121 84 -98 -125 -122 64 -22 2 -46 -64 84 -68 70 7 83 30 50 43 -13 -17 0 52 30 -34 79 60 -27 98 -4 63 72 -126 44 72 49 -28 47 78 73 47 7 87 23 -41 78 10 -47 40 77 -37 -2 115 22 -13 -37 -30 17 44 84 -52 117 8 2 -30 -18 98 50 112 -105 -57 44 -22 44 -8 35 -7 -1 56 26 31 24 26 8 4 49 36 -56 -9 1 45 49 41 -27 75 -33 42 -15 26 -39 39 16 -24 116 -73 17 82 72 -26 -34 12 -26 35 70 -15 -127 36 -48 31 -97 -20 -20 9 28 76 19 -127 95 49 -7 -17 9 19 43 -35 -18 -105 43 54 -95 37 -77 15 -38 11 -78 34 -14 -12 -13 -53 -115 86 -29 20 -33 -38 -113 -2 -98 33 43 54 18 -35 69 0 -15 -39 7 78 -41 29 13 1 72 -28 54 62 37 11 -44 -1 37 59 -127 45 -46 -68 6 68 26 12 97 -46 25 65 -34 53 -46 33 39 18 -76 -18 88 56 34 106 -37 23 -63 -13 11 49 45 14 2 46 -42 -127 28 53 13 22 47 21 30 -12 -69 36 36 13 5 17 -27 -47 46 0 -29 -22 -27 -9 44 -27 5 -15 72 -71 -23 -40 -2 20 18 -1 26 7 -13 -57 21 -46 -58 -8 61 121 -42 -16 -18 -3 43 -39 31 -16 5 4 19 2 46 76 -42 -80 0 49 -76 -127 45 16 -77 -11 -87 33 0 -81 20 18 68 -109 -12 25 -57 -64 -51 -3 76 -49 -68 41 14 -6 -64 65 47 -42 -8 -37 -101 -19 -76 14 -40 -47 -73 109 -32 -90 -55 -23 -17 60 -71 -79 -5 26 2 -10 -29 0 86 -27 70 13 -10 -23 -87 -22 -44 11 20 -54 -58 -92 7 105 3 -20 -53 -27 -10 -33 35 97 -71 20 -17 -37 12 13 61 -78 -12 -11 -10 -49 -1 -113 -3 -9 -46 -41 69 28 -72 -17 16 28 -50 46 45 -17 53 30 -91 24 -53 29 -18 4 32 -48 37 -37 -13 11 -12 47 -18 92 -16 -59 -61 81 17 2 1 -23 -30 -18 27 -13 42 -71 83 65 -5 -70 87 -19 -12 12 49 -41 -12 -20 -12 -88 -27 21 -67 21 29 115 -53 -9 84 -69 -23 -121 -13 -42 -31 -34 31 -123 44 3 13 -21 96 16 -24 53 -44 -45 42 -125 56 91 127 108 49 19 -8 123 26 126 37 -1 95 -77 -63 15 -2 -48 14 80 -25 -47 -26 -64 -18 40 15 -16 4 -32 -3 -54 -60 28 -4 -20 -51 29 7 39 99 -47 -17 -27 -42 30 0 -26 29 -9 2 -48 96 -37 -17 -22 -42 26 23 34 -14 108 -10 9 9 -36 -30 22 -3 56 31 -1 -50 -5 -17 2 -128 -50 -46 36 19 66 33 18 -39 -27 -77 -40 -40 -101 13 -39 -21 5 19 -27 -15 16 -97 22 -29 -55 -6 -7 -29 -8 52 -53 3 7 -19 -32 105 17 -58 -2 46 -43 46 -24 -50 88 -46 -8 94 -50 18 58 4 40 37 -119 -37 -28 -4 -14 8 58 -25 -56 -33 43 -22 18 0 26 -39 33 -39 45 -56 37 16 20 39 -9 65 11 -36 -18 -91 -32 21 -72 16 -31 -124 0 36 27 56 44 12 -59 26 60 -114 26 37 2 -66 32 110 8 23 19 37 -27 -106 -31 -26 -22 66 -13 -118 86 47 62 -13 68 37 50 -33 60 15 -61 -125 24 47 31 1 19 12 8 67 -57 40 -12 93 -27 65 -22 73 5 -70 -10 53 -21 -5 14 52 53 24 77 -40 39 34 -52 31 0 3 36 23 15 -40 124 57 -26 -33 22 73 8 -25 -30 68 -28 -80 62 119 -24 -40 72 -77 102 -54 -64 125 -77 77 65 24 -112 -16 -60 -33 6 -5 -9 95 55 -63 67 21 14 49 64 -4 13 -72 125 46 30 81 77 100 9 -74 72 -79 -33 119 -94 86 51 109 -78 -91 87 -5 3 35 -17 42 56 -27 -21 -111 42 -21 -51 -10 3 -100 7 -3 -72 -25 -31 11 -80 -53 16 -124 47 -3 -40 3 -17 -53 -121 -43 -93 -63 -25 -25 12 8 -10 118 109 82 -2 20 4 29 11 10 57 -24 19 10 -106 -58 46 52 60 16 -28 112 12 -33 -9 11 -33 -18 -125 9 10 26 -31 65 -126 -118 35 -5 -25 -10 56 -78 8 -13 58 -56 -38 44 -21 -71 -64 -73 0 -37 51 -106 -13 -49 -25 -6 -46 -52 -18 -8 -15 63 -75 -8 -2 78 -47 13 -80 18 -16 -33 -20 -14 -3 69 -44 -27 80 -5 0 79 48 -123 -109 -55 114 -49 -59 -33 83 -44 -128 -59 -51 -40 34 28 -121 49 2 39 83 -29 83 21 55 -71 -2 -5 -8 -82 -13 39 -18 -30 -3 -70 62 -14 12 -19 41 17 -44 43 -38 13 8 -27 39 -1 -22 5 4 4 -122 -37 -22 -4 -17 22 -55 78 18 -23 19 -41 14 -38 -42 -5 26 59 -4 -55 -61 -5 -34 -21 -21 14 -12 -11 -26 -4 45 -10 -32 -1 -90 47 2 -13 -14 -69 -38 75 49 -23 -70 -47 16 -73 -56 6 -7 22 -30 61 -8 -8 -58 -24 -6 -44 22 -6 -33 0 51 10 -36 -21 -17 -30 -40 -45 -80 12 70 -16 -60 -59 76 6 -53 -111 -8 4 -55 7 23 38 -25 6 -17 3 -72 -7 -7 53 14 -4 -48 25 65 -37 16 -76 30 -36 7 65 -65 12 -51 2 -48 -128 125 59 -43 -6 65 75 17 -67 -72 -5 -68 19 17 10 23 -32 67 -7 -8 -19 109 -22 37 -43 9 39 -2 -7 -24 -40 -23 9 28 -15 -25 -47 11 65 -5 20 -72 -48 17 69 -33 -18 -66 -41 46 -8 15 -13 -56 -38 -56 95 -45 -29 24 31 35 -28 41 -8 5 -24 11 -5 -107 23 -109 18 27 -59 -13 -14 -35 -59 -99 1 90 -1 -13 -8 16 46 14 3 23 51 -11 48 -25 0 -33 -36 19 -40 -26 -11 -26 60 -20 48 122 -13 11 -43 -1 65 35 4 23 65 72 84 -89 15 19 32 67 -67 -1 -68 54 -29 -8 -65 112 -49 -13 101 -9 42 -46 -7 -68 26 -9 14 -29 -75 -31 -36 5 15 -3 -41 4 38 -22 22 13 -2 -16 3 21 48 -24 -1 40 51 16 73 39 57 -8 -25 -12 -8 -5 -13 -15 22 -29 -86 -5 -39 125 -29 87 3 2 5 13 -84 37 23 35 -21 -88 -4 0 -3 2 19 29 -25 -32 -31 10 -35 53 -37 3 -37 31 -36 -21 -42 19 4 -31 -30 6 -33 -11 -126 33 -26 -52 -54 76 -63 -1 48 6 16 -43 29 1 -70 -32 45 111 -29 47 45 0 -99 92 25 -39 -21 42 -11 -6 -20 122 -122 75 67 72 -115 10 -17 8 73 31 74 7 23 12 103 40 -8 89 19 44 -20 12 23 18 -40 32 61 -5 -68 5 -106 21 -2 -10 96 -55 -78 -67 55 -5 -2 -13 -49 16 -71 113 40 -58 -14 -15 18 -63 18 -74 -55 59 -29 39 37 113 49 19 8 18 -22 6 68 -23 -37 53 16 23 15 -28 14 61 -35 -71 1 30 104 -75 -18 30 -126 -55 -109 -22 -17 -12 15 69 45 -72 -25 -99 -9 66 -16 61 -16 -70 7 -65 -8 41 3 13 38 -66 -41 78 -1 -12 -34 -32 49 -4 16 -37 -18 -9 -92 -24 51 -7 -100 11 -53 46 19 -53 -5 68 36 -31 5 49 8 127 10 -25 -47 -13 -47 -2 27 -8 26 -32 50 126 -22 -6 -66 -45 -52 54 117 57 -15 74 -56 35 21 9 0 -19 65 -31 75 10 39 68 18 -34 -118 66 -20 -29 0 13 25 112 -24 64 48 -64 -17 -4 7 33 -7 17 -45 -20 -33 89 -10 14 25 -55 -58 79 42 29 9 2 -66 18 -21 -22 126 16 -128 2 -12 45 0 31 -93 -45 22 1 50 26 18 22 -5 -94 114 -39 54 -73 -5 3 82 -21 -5 24 -24 -26 21 -21 -37 -9 -1 -21 -64 49 70 9 -80 74 -1 -10 -71 48 77 -30 34 20 -3 12 14 -7 1 -15 20 -15 -58 61 -3 -58 61 42 37 44 67 7 -47 -73 3 -40 -28 -117 67 -65 -3 -33 -65 -23 23 -10 -94 24 95 -80 68 50 -55 -104 59 23 -14 -27 30 50 27 80 -64 77 -59 -19 -28 -125 -19 17 16 -86 42 -37 26 31 36 -4 -68 -31 -106 -11 -47 22 24 -16 -18 -54 10 102 90 48 12 33 75 -2 -25 -94 51 49 25 5 -25 32 -40 12 -33 -11 39 -36 -40 52 -42 -2 -29 75 -53 -125 22 -53 -8 -55 5 -25 -78 -10 -6 22 73 -97 -126 54 -48 -29 59 -73 -58 20 -3 0 22 -48 7 -32 -16 36 -121 34 -32 52 -47 54 -42 -1 -14 -44 -31 22 1 17 -29 -29 -18 -68 -55 -32 -13 -48 -92 -19 24 -15 -66 55 -6 10 -79 -8 10 -103 -123 -83 49 65 52 -27 26 124 12 50 -123 12 -14 -25 -25 68 77 -1 103 55 78 62 -85 67 -8 -27 -34 121 -64 7 17 -52 58 -62 -46 43 0 -35 16 -89 -51 -43 -66 76 -51 35 -81 -112 4 30 -122 14 127 22 -64 19 23 -41 100 -20 54 5 2 -117 -59 -16 70 0 58 39 110 -2 -36 -86 42 40 -59 -41 -68 -45 -79 -80 15 30 79 39 35 -40 59 -87 -11 0 45 -13 66 53 8 -41 -47 -80 -8 23 0 10 25 27 16 -15 -52 -12 26 -40 -38 -44 -8 -8 -9 0 42 15 -15 48 59 74 -75 30 84 -7 -53 -68 -63 125 -29 -114 -34 35 48 -56 -54 -67 9 11 -107 19 8 20 49 -98 -24 31 -57 62 -33 11 22 -38 16 13 -45 -57 -45 -20 80 71 -116 -49 -42 61 -23 -107 -44 -2 -91 -5 -44 -27 -15 80 27 -32 -33 12 44 0 105 -1 13 -32 -1 -40 -40 -43 -101 -30 88 7 -48 -63 16 73 -19 89 -124 78 -48 -125 7 3 34 9 8 -69 -3 4 5 44 52 -108 -55 -75 -40 -6 23 -108 -20 -18 -60 -66 -50 -8 12 -58 40 -50 -37 -59 -41 29 9 -10 -18 -1 -38 15 22 -62 -82 -2 28 71 -49 -91 -108 -21 -4 -46 -38 -68 -8 -88 -25 -30 -72 -22 0 -28 10 -48 -7 15 -6 33 -96 -79 -72 33 14 -68 51 125 -10 -58 -92 -37 85 -101 -122 -1 35 -59 -21 16 -126 -70 58 106 -34 -49 127 51 -25 13 49 -18 -31 -36 -11 41 123 -3 47 57 20 -13 -50 30 14 89 -12 -3 10 15 0 -25 -21 -9 45 1 -38 -17 -82 4 -55 9 6 -15 -12 51 -14 86 -1 -19 10 36 25 68 26 74 60 -31 4 3 0 -10 24 105 21 20 63 13 -22 -85 31 28 -21 -121 46 39 -68 -14 26 16 -8 7 -49 -62 -5 -41 -128 34 -42 -32 15 18 -43 -16 -11 -64 -29 -32 3 13 19 -33 -23 -12 -5 39 52 17 -45 43 -28 24 -25 41 28 -8 8 -10 16 -16 -52 -6 11 18 38 55 85 55 82 63 -10 81 41 -7 -18 54 -66 20 -31 32 -12 29 -106 -17 -9 -74 75 -5 17 -23 75 80 62 58 24 -69 -65 -43 -56 -44 58 13 -36 -16 -64 0 -24 50 66 -43 49 -84 -81 -4 -40 -57 -49 3 -13 -45 44 18 -11 15 -48 35 -1 -32 -124 2 -1 -19 -8 -81 63 41 -85 -52 -43 69 15 4 -2 -13 42 0 34 10 33 -12 -48 -21 29 4 -15 35 -45 30 103 -26 -25 55 2 127 20 31 62 -39 -110 -10 -26 36 67 26 -9 -13 13 -109 -104 -11 -9 2 56 -2 81 -28 33 40 -10 10 22 62 -68 49 -44 48 -43 -122 10 33 -89 -46 -28 -62 -3 -35 61 96 15 34 3 -45 34 -4 44 -42 -45 125 10 34 21 -11 6 -42 -33 23 74 3 3 32 89 -27 -16 15 95 30 -38 4 29 28 -4 40 54 27 -2 7 0 84 0 104 -32 12 34 -3 66 -124 13 4 1 104 -15 -13 -22 -113 -49 16 -58 60 -86 -41 42 43 -94 105 44 14 121 -46 -9 62 37 81 36 86 -19 13 -36 -41 -2 -12 -5 61 50 42 -21 65 -5 32 -34 -111 32 -20 21 38 -5 25 34 -41 -113 19 1 -51 25 -94 5 -65 -15 22 2 -18 -59 -10 33 -12 26 -86 7 -32 -29 -10 -8 -54 22 -57 -85 -11 -14 -87 -24 -27 -22 -14 -57 -47 23 11 1 -121 -74 -122 -113 -25 -34 27 -30 -36 -43 27 35 22 -20 36 -94 58 9 -18 2 -13 -110 70 61 2 -38 4 84 5 -2 -54 69 82 0 24 -41 64 29 -74 87 127 -37 74 42 -18 4 70 -84 12 66 -94 121 16 -6 19 12 9 -67 -13 -11 -33 -125 23 64 -26 -31 -20 20 -4 -10 35 -5 47 -123 11 -59 -3 16 -4 46 34 60 43 -32 61 -24 -60 76 26 39 -114 -7 38 46 12 12 -10 -50 -19 -89 10 5 19 -96 -7 22 -19 18 -30 20 -64 -60 -40 -38 15 -17 -4 -6 7 22 -8 -23 9 0 -42 -41 -41 -70 -73 84 -19 -27 -45 -76 -67 -65 -11 -43 60 36 34 24 53 -63 28 -18 -62 49 16 -35 -61 -65 88 29 37 2 43 -13 -41 -19 44 -42 25 -50 -6 -3 -14 68 22 -44 54 63 40 64 11 24 71 9 -9 18 23 -45 36 27 127 -80 -45 -21 25 -69 -42 -39 40 -98 -30 56 -2 -21 -33 11 -27 -38 5 40 -35 33 -15 18 -44 -2 -23 -64 -11 42 31 -56 -35 16 -32 45 6 -1 44 25 88 -59 -46 -27 17 20 -33 -73 -31 -53 -74 -23 -18 1 48 44 7 -3 29 12 -27 0 -5 30 -44 17 -47 2 -30 -11 24 -38 -7 -77 -70 -13 46 -9 -6 7 -86 24 38 48 66 -29 25 42 75 16 -3 -2 -72 -25 -7 -39 47 -15 -4 -10 1 -43 -3 -23 25 5 10 -21 -21 -55 -8 -12 21 -18 32 -35 -102 38 54 63 14 30 -12 -65 -69 -28 -4 3 -56 30 -24 44 125 59 -7 -14 94 -12 -19 -44 46 -2 48 3 -4 -77 -21 17 54 3 30 -15 78 -79 52 32 32 -65 -86 -12 -6 -90 12 -103 -61 -15 -71 3 31 36 -56 -29 -11 11 8 1 6 19 15 -27 -1 -53 24 95 127 32 34 -32 -28 -32 -13 -22 9 -19 -43 -29 -25 -26 93 10 58 -18 -37 9 8 -125 -23 69 41 91 19 -6 69 53 32 -11 94 -18 -128 23 -14 60 -34 1 -44 -67 27 -9 15 20 -86 1 -46 -79 54 55 -24 -33 -36 18 17 -20 -64 -69 81 48 8 53 4 -45 -7 61 13 -16 27 20 9 7 0 36 2 -8 -97 45 14 -39 10 -5 -39 21 64 54 23 -39 -107 63 50 -42 22 35 28 -13 -47 -45 1 -30 -21 67 -69 -56 42 34 -52 -18 2 -32 18 -52 -15 -8 22 25 -5 -20 -16 -39 -102 -39 19 -126 44 34 -63 -40 38 -20 -73 33 28 87 84 -30 -128 -34 81 50 12 10 -8 -58 27 34 -71 47 -52 15 -8 59 73 24 -98 -86 -12 -44 -128 15 60 -75 -20 44 39 -55 61 1 24 -34 -112 -34 21 21 -19 -8 4 2 -126 -11 1 88 -19 -26 -40 33 11 77 9 -25 9 -126 -48 1 -16 50 30 55 -119 4 -74 44 55 49 28 46 17 -126 6 39 -52 23 41 -84 12 28 81 -12 10 0 54 -36 124 15 -87 -5 4 -105 -40 31 -2 36 -66 5 16 -61 43 0 1 50 83 58 102 -50 1 37 126 -15 -35 -33 12 12 106 -37 7 -31 28 18 -4 89 -38 63 67 -51 -17 65 17 -115 -41 -107 4 5 -12 -39 -22 7 50 26 32 -12 18 -7 -12 29 -4 12 51 83 -36 3 -19 6 -21 -18 -15 22 -16 -69 0 36 -1 -8 69 -58 38 34 -13 -29 -127 1 7 -26 4 -8 -113 -16 42 2 -8 37 -25 59 -10 45 -22 -29 -114 -15 49 22 -37 39 -1 94 -2 32 -18 13 -14 25 -18 -50 59 -36 12 -52 -60 -21 -35 -19 24 -77 -1 44 14 -114 -8 27 45 -105 -39 20 7 -49 62 -30 26 28 9 -34 -104 -101 -27 -63 82 -31 -29 52 20 -7 -30 -28 84 -28 23 -57 53 -20 -10 97 74 -60 -56 -80 -26 -73 9 -10 27 16 -9 -64 2 -59 -15 -72 83 21 10 79 -55 -13 -1 -66 -41 4 9 -55 -32 -102 59 -32 109 1 -43 -60 22 -52 2 -20 -37 80 -24 -36 22 2 -42 45 -66 29 13 37 -36 5 -19 -63 -7 -10 44 56 -33 -50 35 93 -17 62 8 -34 -18 -19 -29 -48 -58 -114 42 18 -73 -8 -11 -100 28 -26 28 69 -2 -2 -31 13 -17 -13 -8 11 0 -51 -24 -5 88 -32 23 0 16 -67 -7 -35 -48 -2 -48 -31 1 58 31 10 -9 11 51 80 17 -11 44 -40 16 2 -22 26 -47 -50 7 31 50 -8 42 44 49 11 -61 34 50 61 36 -24 -5 -124 -34 44 124 41 85 -64 47 -37 118 -113 -20 -79 -79 34 14 -25 -11 -42 -27 34 17 -6 -59 -79 -19 9 -45 -57 -28 -76 -43 58 24 -45 59 -78 23 -18 14 -13 21 45 -42 35 6 -14 -37 45 -13 8 -7 -43 -38 41 4 90 0 -82 -15 56 8 -41 9 45 -77 87 11 7 -49 4 -92 -8 63 -9 37 43 14 77 30 5 -55 -10 -73 69 44 -6 -30 -26 -56 8 4 -1 28 24 127 37 26 -71 37 67 -13 -7 -48 58 -18 -33 -43 28 46 -44 12 -86 -54 46 -60 -28 -125 60 -18 -5 -9 52 7 -2 -42 47 -38 -75 -52 31 12 -43 -67 32 60 -12 -17 27 -17 -9 0 -18 -55 -96 -36 39 50 31 126 -6 45 -27 44 19 53 -31 91 -8 -14 -6 -70 39 52 111 66 33 -13 40 83 -17 16 -54 -27 8 18 111 21 -41 -61 -23 2 79 122 -16 117 25 119 -55 63 13 17 -86 -1 32 31 6 -23 36 107 45 48 -26 -35 43 -18 -81 -18 68 39 -26 -69 -94 78 44 -83 56 2 -43 18 -29 19 -63 -56 54 16 -28 55 -32 66 1 29 -73 -11 -36 -65 31 -26 -76 32 33 3 38 13 18 -106 -33 81 17 -13 37 108 -37 -109 15 26 29 -3 62 17 117 -7 -31 -31 14 26 4 -81 44 -55 -25 53 51 -38 21 5 24 34 21 45 18 59 -19 -52 79 -2 106 -43 102 -34 -56 125 -84 -16 4 25 72 10 -60 -41 7 29 47 11 -78 104 -11 -56 -20 76 22 26 -26 -15 -3 -11 11 -25 -65 46 -13 33 5 -92 -21 -9 -10 -51 -8 4 50 -102 -35 26 26 110 -10 82 51 72 11 22 -26 12 -28 15 -74 -4 45 44 -6 -21 -37 30 36 40 42 18 -35 8 -106 59 75 -24 17 77 -9 -5 5 14 29 25 19 30 5 25 -49 -66 -23 21 -4 23 38 78 -24 85 -51 16 52 -6 55 31 -23 20 4 -15 30 36 -34 -48 48 -27 35 38 79 14 -46 55 30 -54 -45 -23 52 -100 52 -29 -68 7 -32 -23 34 -1 -18 20 14 1 -7 18 -1 25 119 -127 12 -35 -89 17 74 -37 -3 7 42 26 -56 -63 -26 16 43 -64 -23 28 -41 63 102 -116 29 1 -51 -28 -2 -38 -74 64 -33 60 -45 35 -37 23 -4 -29 -94 -27 -20 -72 -4 -32 0 -49 94 -3 -46 58 22 4 -10 89 12 11 -36 113 -25 -48 -7 -9 82 -17 -13 23 -49 70 -11 -24 -48 22 -14 22 37 29 4 116 -21 -52 12 -5 -36 123 -33 -61 -72 26 -6 -95 -18 -45 -24 -32 24 17 15 56 -58 79 2 -80 -1 34 1 -41 -44 -30 23 -8 -38 6 -38 48 -101 89 90 8 -41 22 4 -6 34 45 63 48 65 -39 -62 25 -5 71 31 -9 38 -1 95 -24 -54 -47 37 25 21 -9 87 50 -76 6 78 30 50 72 -2 -8 -3 -18 -87 -24 -58 12 -88 -29 7 -39 98 32 18 -8 43 -45 -28 -20 -81 -124 12 2 23 -23 -77 15 -8 5 37 -63 6 28 98 56 -16 -7 -73 7 -61 -47 -40 42 18 -87 -72 -74 -1 9 21 -54 64 -34 -87 -7 -59 -8 -17 15 -30 -57 0 58 30 85 82 -73 44 -48 -32 -8 -7 59 -93 -52 55 11 -3 -23 -13 -42 -31 54 -6 12 -70 30 -13 -48 21 -41 17 -26 120 16 -35 1 43 -21 -19 45 29 2 -62 -12 51 99 60 11 39 -8 8 -62 3 -32 37 -29 47 23 87 -19 85 36 -87 3 65 67 -2 92 -74 58 31 -24 -1 -78 -1 72 14 15 -69 -29 -21 6 30 57 -43 24 -16 7 41 53 -51 -22 -7 18 -6 14 12 -14 -128 -9 -64 -47 -37 16 -1 -29 31 34 -36 17 -84 -60 -53 -4 51 -28 -58 42 60 41 8 -55 -59 70 -19 66 29 9 -3 -43 -27 -78 -122 12 -12 26 30 -127 100 33 2 44 18 -2 -43 -6 -66 -11 10 16 64 2 10 49 -39 20 18 34 -25 -24 2 4 76 32 39 32 -24 -46 -18 -11 13 95 40 18 45 -51 31 -62 -34 20 42 -29 -97 -9 13 -4 -77 -109 -11 -19 -2 -22 13 27 39 -8 -23 -6 -15 30 -66 -10 7 13 84 40 -88 -8 71 47 -21 -75 6 11 46 -65 62 11 -43 -92 37 -9 43 100 -28 70 -23 -60 -44 -58 89 30 20 -89 12 18 127 62 -20 -1 76 -56 -18 -9 -75 -49 -59 -9 13 -90 -46 14 114 33 -78 -31 92 -17 50 -74 65 22 -29 31 -2 20 20 -41 -78 -18 -28 9 -113 4 25 -17 -24 80 -7 -92 -14 -51 -44 50 11 -77 -14 8 4 -6 41 -121 -76 -11 47 49 68 77 3 -12 4 44 -18 -56 20 -13 65 -34 34 -16 -39 -35 -31 39 33 -82 26 45 -10 63 57 89 11 -17 39 47 11 59 -101 75
41 -15 -66 44 -25 -98 39 -27 -87 -36 -41 -62 6 -27 34 92 -12 -10 -42 -4 -45 -27 59 51 23 38 101 41 61 30 47 7 -82 -12 -31 83 -54 78 94 108 127 50 -56 23 -5 45 5 -44 3 46 7 -17 -30 6 50 13 22 50 32 -13 -26 -6 -8 10 22 -5 54 25 -16 66 20 -22 0 22 -2 -7 13 -10 -37 -8 2 28 10 22 -27 -12 -61 -11 1 11 -77 1 4 -3 53 25 -1 37 24 -19 2 61 -29 21 74 8 -23 -34 18 10 9 -1 21 -17 42 34 -73 -2 -22 39 -42 -15 7 -9 -19 -19 -8 20 65 7 26 61 16 -6 -42 -6 -63 -11 51 -1 -48 -15 47 44
114 96 0
-22 7 -53 -8 -46 -41 27 53 49 -36 25 -42 36 33 20 -8 32 -16 49 2 26 -91 -37 -23 -26 -28 -22 -7 20 25 -15 -41 3 21 6 17 19 -9 -1 -25 37 -43 15 -74 6 -29 2 -8 2 0 -87 -17 -6 12 -14 -25 35 36 -24 19 -4 -14 -22 -18 15 13 -21 -83 56 -20 29 18 -22 -1 10 11 24 -1 23 17 -5 19 -38 -11 -21 -40 -21 18 25 12 -32 -18 -12 30 -40 9 -7 27 1 29 28 -29 -28 12 29 18 21 -8 40 -3 -55 35 -30 -6 -34 -6 14 51 20 -31 -1 41 7 -14 -6 -5 -4 -23 42 14 0 27 14 -30 -1 27 29 0 -40 -19 -22 48 26 12 10 39 34 28 -3 -19 -44 -18 -6 12 32 0 6 17 -15 -27 22 -2 -37 -34 15 35 22 52 -28 4 -44 -13 -15 12 -35 -44 -45 1 -51 1 -3 -3 -8 18 -11 -13 16 -4 -1 45 -38 -14 -19 -3 7 -2 -37 -16 -10 -10 23 -19 -25 4 16 38 2 54 -23 -3 12 -19 0 27 8 -18 -41 16 11 -9 -8 9 24 9 5 -25 9 8 -7 32 7 -5 15 2 16 19 6 0 17 14 -8 36 33 -15 -15 -11 -1 -49 2 -23 -6 -4 -19 2 -2 -3 -13 5 13 10 7 -1 -4 20 7 26 -22 -19 -1 2 -13 0 34 -19 -3 16 -7 0 -21 -17 37 -45 -7 13 10 -14 -10 29 -12 -14 -49 -11 -22 -19 5 8 25 30 28 -8 2 28 -1 21 -4 18 37 -27 -18 -14 0 -4 -10 -4 50 63 -4 -36 4 -1 -11 -29 50 38 6 18 11 -9 1 23 2 -34 5 -2 -6 -30 17 14 -12 48 -14 28 10 -6 78 5 20 -10 4 -5 14 -63 8 -23 0 44 18 16 7 1 -14 12 -7 8 -30 -14 -39 20 -15 39 13 -1 20 -14 -1 0 41 -8 -8 -48 11 48 -17 6 -49 -16 2 6 50 -9 -55 16 -5 -12 16 -15 -12 11 0 6 -13 25 13 -11 -2 -18 9 27 15 32 33 0 -18 -11 26 21 25 18 20 28 -45 20 38 -1 34 -13 -17 29 -23 2 -48 5 14 2 9 -18 -14 15 16 6 -16 23 -17 32 9 -1 44 5 3 6 -12 4 7 26 17 17 -6 -10 -25 5 10 -12 30 -27 -39 -4 6 11 7 -1 21 -14 10 -23 1 -23 5 -8 -3 -19 6 1 34 -8 -17 -4 18 -7 -27 18 23 27 10 -20 -12 -7 -11 -18 0 3 8 -7 -8 -28 18 10 -7 15 -10 50 -28 8 14 1 -13 -52 -2 2 -10 7 -14 22 16 19 -12 20 17 34 -7 -23 3 -39 -6 -27 13 1 -20 8 10 -12 -15 -18 -14 -10 6 -8 12 -11 0 -9 -1 14 3 21 -22 -21 -4 -15 -5 1 22 -1 12 2 -5 -5 -5 -37 24 -5 -21 5 -1 12 15 -4 -39 1 -4 19 81 -25 42 -11 -8 28 2 -34 46 21 14 13 -2 68 -22 16 -30 -23 34 12 -13 -25 39 -45 85 33 -5 40 -35 17 8 1 3 15 32 49 -13 64 -20 -32 -32 114 23 -6 1 -30 92 -10 -20 -9 -33 -25 9 -42 39 24 -24 -40 -17 4 -33 -8 -28 68 71 25 -14 11 3 48 20 29 -5 3 64 68 -7 2 16 -45 25 29 44 -39 -1 18 106 79 15 27 3 -2 22 -9 -11 -42 -7 -44 49 0 13 36 48 13 -14 20 39 -5 12 49 -9 49 -34 4 -31 48 10 20 50 10 -19 8 -16 -25 36 -3 -20 51 53 -1 -18 74 20 -22 -13 14 -13 7 21 -16 -21 17 -8 -36 -27 28 -24 -9 18 -48 14 -7 -2 -7 -31 -30 -19 20 20 3 9 42 -23 -26 17 -16 8 22 -19 10 22 -32 21 8 29 20 -33 43 33 -27 17 -43 -25 -8 15 -56 -39 -4 15 -9 -9 -37 7 52 3 -14 -33 -15 -38 29 8 -27 -18 -7 3 -2 -2 3 35 6 -17 26 -18 41 -22 22 7 28 -7 -3 14 -42 8 -15 -16 -15 14 -26 -4 27 -3 9 0 -39 -2 -23 -19 25 -4 7 -26 -12 -4 1 11 3 18 -12 -18 -40 30 6 -27 -5 -11 15 -20 11 -26 -31 7 -5 1 -5 -38 11 0 -28 -7 14 -12 11 50 -1 7 13 1 -26 12 -29 48 -7 10 -6 52 21 -33 -27 22 27 -21 -34 13 6 -42 10 6 17 2 28 27 -22 15 10 17 2 -20 -7 27 -9 29 -18 5 -3 -13 1 12 33 -41 41 37 -30 -6 -3 -32 -14 4 -1 1 -1 -8 -9 -29 31 12 -34 -14 8 -15 -12 -15 15 -36 -21 -2 6 -29 70 14 -23 -8 -8 -14 -19 -6 7 48 14 82 -9 -9 1 -38 -4 53 59 10 5 -21 -55 -4 -5 -7 -37 36 -18 11 3 -4 15 24 3 9 -30 13 -3 0 -6 13 39 -19 9 14 -7 -3 0 -23 -33 -11 -33 22 -10 20 -1 14 -1 -11 37 2 15 -4 25 -22 4 9 14 -3 34 0 4 -5 -6 27 -36 4 6 20 -4 -12 5 -12 -19 -15 25 -15 51 0 -10 27 -1 -3 2 -33 -21 -14 -2 -17 17 3 -25 2 0 -12 -14 14 20 6 -29 8 -1 -21 -14 0 -17 -15 -17 37 25 -7 1 -29 3 -21 -26 23 44 1 -21 -18 -13 18 2 13 -1 -26 3 -1 -2 13 -17 -9 -11 -19 20 -3 -8 2 -14 -19 27 8 13 -3 20 -7 -28 -23 -11 -11 -19 -15 4 29 2 5 19 -18 -30 9 18 0 0 24 -20 4 -1 -10 16 -9 -25 25 5 -3 10 16 -10 -20 -35 -7 9 1 -16 21 -5 -12 9 -23 -23 0 23 -6 -21 37 14 2 7 12 -9 -24 -21 20 -4 5 1 -10 -26 -16 1 -10 19 -14 -6 -13 -19 -19 -24 25 22 7 -80 30 6 -21 4 10 55 9 31 44 -11 9 4 20 18 -10 -45 -2 1 -21 12 18 -8 3 14 41 -20 -25 -5 -39 30 -27 -9 50 16 50 8 25 70 6 -31 14 26 43 48 -15 -2 -20 -20 9 28 -25 18 14 -4 -15 51 21 27 1 -23 -8 -10 -22 19 0 7 -17 21 9 14 -5 69 40 53 11 -22 -27 11 -7 -17 -10 -21 25 12 -36 49 1 -39 -27 21 9 -1 15 11 0 -16 -4 0 -28 1 11 -23 6 -7 -21 -24 2 -34 -21 25 -6 -1 47 -16 42 -8 -6 -34 14 37 -5 -20 39 10 16 15 -41 0 -19 -12 18 9 -32 23 34 -11 34 12 17 36 -42 3 13 -17 0 -9 -18 -5 -29 -9 -20 21 -37 18 -26 34 -16 1 66 16 20 20 -7 -43 -25 -15 -1 17 30 14 -3 13 -1 -2 -28 10 -26 -49 -6 17 -16 2 7 1 -11 17 13 10 14 11 13 -22 20 15 -22 -23 -14 32 -7 20 -9 2 19 -3 -25 -9 10 26 9 0 -3 -7 -14 11 -33 -3 2 11 -41 3 -42 3 -12 27 -26 -21 8 2 0 -8 14 7 2 14 35 -6 5 -37 14 -36 7 -20 26 -7 -22 10 -9 28 -2 -7 4 -5 -2 -15 -17 0 2 -3 -18 -9 10 4 11 -12 2 13 6 -20 -23 -7 10 -5 -23 -2 -16 -30 -4 26 15 -7 -49 -33 5 -28 -28 -29 5 0 11 48 -14 11 -21 5 57 17 -5 -22 -6 39 4 2 -12 -15 -64 -31 87 4 4 16 -23 -30 -10 -36 15 16 10 12 -51 -24 13 -31 -14 -6 -14 51 -7 -35 14 41 13 17 5 31 -22 26 -27 -1 -8 -2 3 -7 -7 -8 -21 -13 8 -3 51 -41 38 3 -42 -21 7 39 14 7 52 19 -6 17 22 -22 3 8 16 14 3 29 -7 -7 4 27 1 13 39 18 -14 -62 30 28 -5 -40 -44 -21 -21 -36 -19 34 12 -47 -8 -21 7 22 -10 33 -23 41 -13 5 3 24 -31 4 -17 1 37 13 8 -23 -12 -3 -9 22 -27 -15 -26 -9 23 -15 -9 -8 -20 -18 -15 -14 17 -24 28 -1 -35 -7 -20 22 -14 5 -18 28 -12 22 30 -4 -41 24 5 7 -28 8 8 -9 17 25 16 35 -9 -9 5 7 19 10 -18 -26 -39 -16 -8 -2 13 -49 -43 12 13 -1 22 5 24 -14 15 14 -4 2 13 20 -9 -12 -21 -5 0 -29 -7 17 1 26 4 13 -2 17 -18 -15 13 -12 9 13 17 6 8 8 1 -12 9 42 0 -17 1 -3 1 -28 -27 0 -12 -36 1 -2 -11 9 1 15 -5 9 19 6 -27 -9 9 -14 7 -12 29 7 1 -21 11 -9 11 -15 21 -3 -2 -3 6 9 -7 -6 21 31 19 -3 9 -6 23 12 6 -16 -36 -13 7 -10 -23 -2 -2 -8 -5 -11 -17 7 50 24 -18 -22 23 11 -19 -5 -14 12 7 12 13 16 -14 -7 -75 34 34 1 -2 45 27 61 15 17 16 -5 25 38 53 3 51 21 -5 39 21 -33 46 -59 23 25 13 13 11 58 50 23 24 -21 -24 -5 18 -49 -24 -13 11 -20 -8 23 6 -25 -28 57 -33 12 14 14 2 -10 -81 29 -13 -7 -92 6 22 77 -13 -3 16 16 15 65 4 -1 -19 -1 20 42 12 30 29 10 -7 4 -1 20 -1 10 15 -24 -16 28 13 27 29 34 24 20 -2 -8 8 -22 13 44 24 -6 22 4 -12 47 15 -4 -15 -15 -17 13 33 -25 7 -25 15 6 -21 40 -23 -8 -8 38 17 12 15 -2 -19 -8 -1 -6 51 -29 2 -32 -50 -4 12 -7 2 2 15 34 27 23 -42 17 -17 7 -24 -26 16 31 -13 -4 -26 3 -46 30 -16 2 8 18 -9 -22 -27 2 13 3 6 -21 -7 -14 -13 -4 3 11 -18 -35 18 29 -10 16 6 6 12 12 -10 15 -21 8 30 14 -19 -14 37 5 29 -5 -1 1 0 0 -19 -31 4 -16 21 8 -7 -8 -2 4 5 -19 -23 12 17 -25 -7 19 -15 -2 2 42 15 6 2 -18 25 -10 13 8 -11 15 26 18 -3 -10 -17 12 -18 -49 1 -32 -4 -13 14 -2 13 26 8 -2 19 -15 -25 -39 -8 6 30 -15 17 -3 20 54 -3 30 34 15 18 29 -27 22 43 32 2 -33 -74 -2 45 45 14 -41 9 -11 11 -5 -24 -30 -24 45 42 7 -3 -38 18 5 62 -2 -12 37 -2 -14 7 9 -29 32 14 -11 -24 18 70 -29 25 -13 49 -9 25 0 58 -23 0 -41 8 -14 -6 -28 15 -31 -5 41 -6 35 63 -13 -39 13 -7 10 -50 20 -32 10 41 22 -30 -16 -23 -14 3 -38 20 0 -6 -21 -25 -62 21 45 15 3 33 -12 15 -3 -38 12 37 44 -7 -9 28 -13 -3 14 -1 -1 41 -4 47 -7 14 35 -17 6 32 -30 17 -26 -9 21 23 10 10 -21 24 14 13 23 17 -6 52 44 -13 0 -8 -6 0 10 -2 8 19 -17 56 23 5 -39 11 -12 -10 17 51 -1 -24 -4 -34 -15 14 49 0 22 -2 -6 2 4 -7 -30 14 -25 15 25 -40 -19 22 12 -21 13 12 28 -11 -2 8 -2 -14 40 21 -1 18 16 11 -39 16 5 -42 8 28 19 7 -21 -1 8 -3 11 -18 1 12 -22 -27 23 0 -1 -7 -34 16 -47 1 16 -2 -13 4 -11 18 -8 -14 2 -4 -10 25 -16 -10 7 32 16 -34 -8 -18 9 -12 15 -20 2 22 -14 12 -5 16 -10 2 -3 15 4 -21 4 33 -18 12 3 -22 -16 2 37 42 -10 -5 9 -3 -28 24 -2 -15 -1 6 -3 -12 7 6 15 -5 1 -3 32 7 27 17 -1 0 -42 5 22 36 -55 -1 28 -1 -38 -21 -30 21 -2 -31 33 -33 7 -19 -37 49 -22 41 7 -10 10 3 28 -48 6 60 21 27 -18 14 0 -40 -2 35 -16 21 36 16 -22 -24 23 -1 -35 6 -39 -3 -7 -5 49 -2 43 -21 9 -24 0 15 -22 -5 -15 11 11 -26 7 6 3 72 37 17 8 -23 -11 -47 -7 31 45 27 44 -13 11 0 -5 1 -36 48 4 -21 16 42 5 0 -15 10 8 -43 48 -16 8 8 1 18 -5 -2 14 -14 -4 -12 22 1 2 -12 -19 3 -6 -5 -4 -2 12 3 -23 2 23 2 -42 -17 -38 12 -5 4 31 19 -20 -1 18 -15 26 -38 29 28 -7 -9 24 23 -19 11 9 -34 12 8 2 25 -20 19 30 -5 -17 21 -24 -6 23 -12 -23 13 0 22 15 -12 -3 -32 16 9 6 -21 3 11 0 -12 -3 31 4 -12 12 -18 -13 -6 -31 -57 -32 -14 5 -13 -4 0 1 -10 14 6 -6 -7 -13 -32 21 14 8 -13 14 -34 19 23 6 8 -1 -1 19 -27 -4 -16 13 20 -3 0 -8 23 -10 5 -7 -1 12 10 6 -4 -17 6 9 -11 -31 10 -1 -21 8 10 17 -37 13 3 -15 -16 -20 46 11 6 -16 15 13 -8 3 -14 9 -2 -36 -36 21 -15 1 -13 -28 -13 27 -1 -10 -1 -38 -22 1 0 8 19 11 6 0 -4 -70 -64 -2 5 57 23 -74 -85 -112 -39 -88 -11 7 34 9 13 0 -7 -36 -15 -10 36 -1 45 15 10 -8 -21 5 83 3 22 -42 -3 -24 26 -59 -54 16 -22 19 17 -21 34 -41 9 -25 5 -25 -19 11 -4 -54 1 6 -19 43 48 -20 34 -34 -10 32 18 78 58 36 17 -32 -43 0 12 42 11 36 35 11 -48 11 57 41 2 -46 -5 39 -24 11 73 -89 27 95 -9 -24 -22 40 30 -33 9 61 -5 45 -5 21 1 -46 -43 59 10 -9 19 62 38 5 -42 -15 -12 37 106 -10 40 -16 -10 -4 4 -30 4 -4 44 -2 13 75 -23 24 12 16 -12 -12 21 -10 59 48 -42 -24 26 -27 4 -50 -14 -24 -7 -49 -33 19 7 -36 71 -58 -21 -9 -26 28 46 31 -66 -5 -79 -49 17 3 24 -13 30 -16 -4 43 4 -7 59 33 3 2 38 16 23 -11 23 -43 22 16 -22 -25 26 2 -31 -9 12 -48 -11 -34 -25 -47 7 -43 -4 1 14 -23 -4 -9 -7 -3 -8 -3 8 12 15 6 -19 -18 -6 40 -17 -14 2 23 -23 4 -19 28 -3 15 7 -30 -8 -6 11 8 -11 7 -4 -16 8 35 14 -17 -14 15 7 -5 -2 -9 40 -18 -25 12 21 17 -6 -16 12 -28 61 -45 -28 31 0 12 2 1 26 4 -8 -4 17 32 -79 -3 -1 10 13 32 -63 32 28 0 -32 8 -35 38 -11 -6 1 8 -42 -7 31 62 17 6 26 -5 -46 11 -5 20 -4 40 31 -24 5 -8 66 -14 -40 -7 -36 23 67 -9 -40 2 34 -34 18 -21 19 40 -60 70 36 -54 -31 -5 -29 -7 -14 15 -7 -22 -119 1 -20 7 1 -15 31 34 31 0 29 -25 -48 -15 -53 27 0 5 41 18 51 67 2 -36 121 -15 36 67 -4 16 -8 -32 -8 -17 -18 50 6 66 -8 -23 80 -9 69 -2 42 62 3 -13 -65 7 -3 -21 -13 45 49 26 22 -10 30 4 66 -50 -17 -47 5 -5 -56 -19 -15 30 11 -8 40 3 32 8 -10 -72 6 -15 18 -52 21 26 -19 8 34 20 -31 28 1 20 -59 8 17 18 57 10 -14 57 -27 35 -28 12 8 1 15 19 35 -18 24 14 22 8 49 3 -39 31 49 32 1 16 -34 17 43 20 -9 10 -42 -45 10 -62 -19 -52 -7 -8 31 -59 13 -56 -4 -7 -11 12 18 29 -19 -4 -34 -29 -40 -3 -16 -13 -5 -17 13 -5 -15 32 2 23 -38 -48 -6 -15 19 -10 -6 10 28 -2 -29 -9 21 15 11 -3 -8 1 31 -18 -26 -11 -34 3 -12 6 15 42 -34 -5 12 -14 5 -6 -7 1 -22 13 -7 -15 14 2 9 -9 16 14 -46 11 -3 -29 -58 -29 21 23 -20 -10 3 0 -13 -12 7 12 3 -9 31 -26 -8 23 -4 -22 -4 17 -5 -9 13 1 6 -28 20 56 -43 57 -22 -2 2 6 10 -19 46 8 51 36 23 38 13 7 26 6 -50 -35 89 24 -2 8 -50 -49 -20 30 12 22 -55 -62 -51 22 -56 -49 47 19 -17 30 3 -12 49 -58 10 -63 16 30 -75 -48 46 -20 -30 -33 20 48 -63 -21 12 72 -69 51 -2 53 41 -22 -43 -33 41 37 -34 -6 4 -22 -9 -1 29 -6 14 49 -11 -97 -11 59 21 -72 -93 -64 -25 -19 -19 73 -41 -29 -23 6 -86 3 -22 -19 -44 -63 -2 81 -37 6 -5 40 -11 -20 -32 65 53 20 -49 -8 89 -64 56 -50 32 -85 -21 -7 10 -55 -23 -11 41 -17 63 1 -22 42 -14 47 20 16 -8 10 4 65 44 10 -38 47 39 28 -35 80 -26 20 -1 -20 51 -36 -3 -50 -4 58 37 29 20 53 2 -25 -56 25 -7 26 -17 63 -29 -17 45 37 51 -10 -11 29 36 18 9 58 22 25 -14 -14 -33 11 26 -17 -23 30 -3 23 -52 29 -21 -12 -32 -36 -5 -12 8 5 -37 2 5 14 -3 23 -27 -19 11 -32 -4 22 15 -18 -16 6 -26 -32 32 -17 -25 -33 -1 -14 13 -18 -32 21 20 -1 -7 -16 -15 -20 4 -2 -2 -12 -12 3 2 2 4 -23 38 -36 2 14 -23 -14 4 -3 50 5 -14 -11 24 11 23 22 -10 -7 28 22 -17 4 -39 -74 17 -11 66 -2 -46 -4 27 -10 -2 14 -21 -6 -36 52 48 37 -72 41 11 5 45 2 2 36 13 32 -19 -35 -11 -24 -40 -27 -14 17 -7 10 23 22 -15 -25 -13 36 21 -8 46 9 36 55 -13 19 -113 -25 -63 -1 45 -84 5 -26 -6 13 -40 -1 68 -63 -15 -56 -56 -33 -61 -42 -8 11 -20 70 -32 64 30 49 0 -25 -18 53 2 -88 38 1 -1 11 -10 50 -15 -27 -11 8 -41 7 -2 -13 89 32 30 53 37 14 -22 -4 41 -29 -30 -25 -13 -16 -27 43 56 48 40 -46 8 -51 -24 -7 -8 -13 -34 41 -34 35 8 4 81 59 -47 -24 24 31 15 61 -17 -61 44 32 -15 17 37 20 -21 -50 3 -20 -2 16 -37 -4 4 6 -22 7 42 37 32 19 -50 9 -29 11 -5 -69 17 -22 -38 33 44 29 -2 37 -32 25 32 -24 4 49 10 -7 -21 32 -8 12 -70 14 92 8 -31 28 -15 87 -59 -6 3 20 -17 -9 8 -29 -6 41 7 33 -13 41 -30 42 3 15 -53 3 3 11 -1 0 14 -28 -26 -34 -25 26 -24 4 27 30 1 -6 0 -40 -31 -18 -28 -17 24 26 -32 12 -10 0 10 -38 22 26 -28 29 10 -9 -18 48 5 -23 46 -26 28 -5 -6 10 -15 -24 13 -5 -20 -1 -40 -4 -2 41 8 -12 -8 -53 20 17 2 -7 -43 -36 -8 15 24 3 35 11 35 -13 55 -42 -23 -21 12 -27 -19 15 -6 13 -12 23 29 -57 58 10 -15 55 3 36 -20 -21 -56 -35 -43 13 11 -33 -36 19 -20 -4 -16 36 7 124 10 7 57 -8 -79 9 -16 -23 46 -7 -23 -8 38 69 12 -31 -64 -7 -8 -36 27 13 -52 8 -11 19 11 -56 63 -33 18 14 -18 -23 -9 -59 -15 -27 -79 31 -36 1 46 9 58 -32 6 -10 -18 -77 -24 -5 -69 16 10 -52 21 45 -37 23 64 -20 3 -6 46 -39 -36 17 46 7 -8 -90 -9 -12 62 14 5 -4 39 -9 14 54 37 -27 42 -17 -9 -13 -39 18 47 12 57 39 23 20 13 -5 17 -55 -76 7 24 27 11 -63 5 7 0 -28 11 -6 24 32 -3 1 -3 37 8 11 -74 16 -3 20 5 -32 24 14 10 -9 36 27 -59 11 42 -9 -20 4 39 58 1 49 19 -22 23 5 4 -7 -14 33 11 -49 12 -36 -28 12 -20 -5 41 -57 99 -45 -3 -17 29 -23 8 19 -5 24 48 24 -34 35 5 -16 7 -10 -25 14 12 13 15 17 -41 -11 1 -11 12 -50 3 12 0 8 -41 -8 39 19 5 -35 -50 -5 10 -25 -10 -19 14 -25 14 13 -13 -1 -16 45 4 32 19 42 10 -3 -36 37 -1 -16 4 -33 -15 -34 -1 1 -32 47 26 19 22 -34 8 4 6 -6 9 -14 -12 -41 -18 -14 0 6 9 -16 -26 36 16 26 28 -1 -13 -1 -5 -20 -3 17 -29 15 -6 13 24 -26 -42 -9 0 20 11 -2 -26 -3 13 -6 -31 -5 27 5 0 -16 10 -10 42 23 2 20 81 -14 14 22 31 28 24 22 36 -5 5 11 26 -2 -3 9 9 34 27 22 40 14 -18 4 11 9 -9 -4 14 14 0 24 13 31 20 20 15 26 2 48 -59 6 -28 -9 -20 -12 14 -3 -21 -8 -17 50 -3 55 -7 4 15 -5 -20 10 -14 -15 -4 -27 -26 15 -31 -8 5 39 0 19 2 -10 -1 -5 13 -20 41 -19 4 14 10 -22 37 25 8 -28 4 -1 0 5 1 -15 -5 16 -14 -16 -1 15 -32 17 -24 -10 -17 2 -13 -12 -2 -19 -22 -10 37 -7 9 13 -13 3 12 -12 -4 1 8 -19 23 -2 -4 4 6 15 8 -13 -19 -18 -33 -9 30 33 -6 -9 42 6 6 13 26 15 4 9 20 22 -36 26 -21 0 14 28 -12 17 45 20 -9 36 -35 -1 -5 -24 -5 10 20 17 18 7 11 -4 1 -10 16 -16 -30 23 8 3 4 -34 -7 5 1 -12 1 -9 -2 -14 -25 0 13 -12 30 12 22 17 22 3 4 -9 -24 -14 -3 3 -24 2 17 42 -22 -15 3 6 -14 8 -10 -10 -18 1 -14 11 27 -3 -12 2 12 27 -7 9 37 9 -23 -1 -29 19 9 -8 -13 -8 -20 -17 -7 -18 -12 3 24 -9 -20 -2 -20 -33 28 2 10 11 -6 -13 16 -48 -6 4 33 -32 8 -1 11 -38 -40 -29 19 65 -75 -7 3 30 -48 -34 -15 -1 37 21 -20 16 23 13 -38 -21 40 10 75 5 30 22 -14 -21 -10 41 -19 28 -26 -59 -43 -26 -25 -2 -13 -45 -20 -15 -11 3 5 1 -24 -13 -22 -2 -35 19 -19 45 13 -16 -25 -9 29 -26 -29 -5 -8 -16 -17 0 -3 -41 29 2 19 20 0 -28 -14 20 60 -11 6 -18 -9 -7 -47 30 9 -32 -29 9 -12 6 7 7 -42 -8 37 44 26 -1 20 -34 45 73 -11 4 -37 6 52 24 11 2 28 16 10 3 -47 6 30 -24 -33 3 0 3 24 -6 -30 -21 -15 -31 -23 -2 -42 -7 -1 -23 -1 19 3 -32 25 -1 -35 32 0 -17 -4 -3 -15 35 19 21 5 7 5 5 -32 -8 -60 -34 -14 -20 6 -5 -12 -18 -16 -22 12 -31 0 14 -32 38 28 10 47 3 0 27 -14 -5 -27 -22 -37 24 -7 38 3 -26 22 -10 -8 11 6 0 -14 -6 20 4 -4 16 4 -2 -23 29 3 9 -11 16 -17 -10 -10 -10 9 18 -9 7 18 38 -11 3 -9 5 -12 -12 -14 6 -16 -2 19 -17 -18 19 7 -33 -4 1 14 1 -22 -5 -9 12 28 -2 -40 24 6 12 15 38 -24 12 -14 -25 -18 -7 2 11 -13 14 0 6 -21 -14 10 2 -29 2 43 20 -18 -33 32 20 22 11 26 -26 13 -8 -4 13 0 46 -5 7 11 4 17 -32 -19 10 21 29 14 -10 28 50 41 21 -33 -1 -1 -7 5 15 21 -22 -7 24 1 -4 11 -20 14 31 2 22 -32 -14 -3 -21 -36 5 -11 6 24 6 31 35 7 28 -4 2 10 24 11 -16 -9 -35 12 2 1 6 29 34 7 -28 -28 -18 22 -10 -15 -26 10 -26 6 -13 36 34 13 -10 -10 27 -34 -37 37 -56 -31 28 16 -26 12 -1 -2 37 3 6 -32 -15 -28 4 -24 16 -2 34 -1 -24 -27 -7 0 4 23 -32 -28 -29 -20 -4 22 -9 10 -6 3 8 -7 28 -16 5 -27 -24 -11 15 8 39 -20 6 -15 16 22 -8 -35 -34 26 19 -41 -17 -4 29 -3 11 45 -12 36 -8 -1 26 -13 -26 -5 -29 1 -30 -15 -30 1 17 1 -16 16 17 -7 -25 42 12 17 34 -10 22 0 34 -4 -9 36 21 20 0 10 -1 18 16 11 -15 0 -2 9 -6 16 -38 5 -17 -13 -7 5 -6 5 -12 -9 -3 21 -23 30 5 -8 19 -8 -31 -1 31 4 25 -1 -7 4 6 -17 4 -2 31 -2 -7 -7 -15 6 -3 10 -2 -11 21 -10 10 -2 -17 -7 -23 -18 -16 -22 5 7 -10 3 -23 10 -1 0 16 5 -25 -30 -9 -11 19 22 -11 20 24 10 19 -3 11 -20 -5 6 -15 -13 13 14 -3 -26 11 9 -31 -3 -3 3 -42 1 37 -74 14 -4 68 -6 1 7 19 -55 30 -10 -38 17 16 -14 -28 -29 -2 -2 -35 -84 -12 1 -21 6 33 -8 14 -24 20 -49 0 -38 -12 -30 -20 3 -26 54 -27 57 -12 -13 4 -47 -27 17 24 -14 68 -45 -31 22 -7 34 7 6 -7 3 -16 5 -5 37 -50 28 36 37 26 -28 1 -22 -50 -41 35 19 -11 51 -16 3 -84 6 38 -16 6 -52 23 -7 -2 2 33 -32 -15 9 24 -4 -16 71 24 -6 -26 -2 -14 -49 -26 51 12 19 13 43 -51 -3 -2 21 48 12 -49 0 10 29 -6 -10 0 -46 -58 13 -36 -8 -13 -40 -30 -26 -53 28 54 -77 -23 38 -26 -11 10 -27 -13 4 -11 20 29 6 38 21 -4 -46 10 22 -3 -36 4 -5 18 8 -58 15 39 -44 0 -29 -31 22 -1 -12 -4 3 37 -18 -39 21 -25 -16 8 16 -6 -17 14 6 -18 6 -26 -13 -2 30 44 6 -26 -17 -11 5 15 27 1 6 -17 11 15 21 -3 19 10 12 2 -12 -22 25 -30 -10 2 25 9 -13 -30 7 -12 11 -11 37 -17 -12 48 -6 -6 16 36 -5 35 -38 -33 5 18 24 0 6 12 2 20 -1 17 24 -22 11 -5 10 28 13 10 3 -22 8 -18 5 12 -1 -17 3 -15 26 -15 0 -15 -3 23 -5 -5 29 29 -11 24 38 -37 -14 -24 -37 11 -7 -12 -10 -3 -63 31 53 43 48 -36 5 4 1 -6 -39 -25 -44 10 -22 54 63 -13 9 2 24 -10 52 36 71 26 35 -4 52 23 49 10 34 62 52 23 61 16 -12 8 29 -83 5 66 -8 15 0 -13 1 73 -68 -92 12 10 -84 44 5 80 0 -3 33 1 13 39 -49 28 -45 34 29 8 -56 -20 6 50 -2 -12 1 -12 44 -34 72 22 32 95 12 -39 -13 -17 -27 -9 -1 -31 21 -4 21 -53 -13 -31 -2 -5 -30 -11 -1 38 -70 -69 58 10 -25 38 -57 -45 -36 7 17 21 -43 -1 11 -68 18 27 -10 1 -27 22 -19 -1 19 -6 62 12 -38 4 22 31 48 -15 16 39 -42 -14 3 1 3 -14 -43 -6 7 -4 24 -8 26 13 10 13 -21 45 -9 8 -35 7 -2 60 -7 -35 24 -30 -42 -64 0 10 -36 17 -14 -21 23 18 11 18 27 7 16 15 -28 -42 28 37 30 25 -21 16 -16 -27 -14 17 3 16 -6 8 3 -1 -11 23 7 15 -12 -17 -11 -7 30 -11 -29 -15 1 -5 20 8 23 18 18 -3 0 16 4 4 -36 44 -11 -23 -33 11 3 9 -23 -16 9 17 -31 -31 36 -39 14 6 1 -25 32 7 -9 -15 -8 14 -48 11 5 -3 -41 -19 18 -1 3 -35 18 -6 -19 -53 -14 14 11 13 -25 -13 9 -7 3 -29 -19 -55 -26 11 22 21 31 -32 24 16 40 -30 -23 12 37 1 101 53 -3 -96 18 -7 -22 47 -13 -24 24 15 -2 -48 -58 5 -48 -29 -1 -18 9 -2 63 19 -3 -1 47 -2 -23 -10 -6 56 -37 47 -54 37 38 15 26 102 -42 -24 76 -3 25 -27 -59 23 22 -26 127 54 55 6 45 -1 -6 -5 5 19 -56 -74 -9 -40 -47 56 11 -16 -9 23 40 -22 55 19 62 24 -40 -2 -35 -4 -23 -29 -4 19 4 13 33 -42 20 18 -32 -35 23 -13 41 73 9 -14 -29 -60 -18 76 -28 -48 -22 -20 65 -52 -44 -28 22 -37 54 -39 21 20 -15 9 -1 10 -9 28 -7 24 24 -14 -4 18 -75 10 14 -16 -12 -20 73 -14 3 -9 -23 -33 3 28 -47 10 -11 -26 16 -33 -2 4 -22 -1 -2 31 -67 2 -75 12 -28 -53 -3 -1 -37 -22 39 15 44 -23 27 35 49 -13 20 -48 -22 -68 -14 -27 -30 -23 23 -5 20 28 -26 -21 4 -18 -23 4 -5 29 49 -27 91 1 34 31 20 -2 5 2 1 -27 31 15 1 8 -34 -30 -24 1 7 -47 -1 9 -18 -18 -2 2 14 35 16 11 25 1 47 27 9 -11 25 -11 -22 33 6 -39 18 -25 -6 -21 -5 17 15 -4 7 -24 35 -10 23 3 44 -11 9 -11 15 -16 -1 3 -30 45 8 25 -6 -23 9 -10 3 -18 19 -11 -26 36 -18 14 32 0 -49 -5 11 -4 -34 12 17 23 11 -16 5 40 -8 -41 -18 26 -22 23 70 18 2 40 -14 -15 9 30 -7 -47 46 20 21 14 10 31 35 0 13 18 -21 25 -19 -14 11 21 6 -24 47 41 5 -20 -13 31 -11 -48 -2 -2 50 48 12 -23 9 -19 8 -8 -17 43 14 53 18 92 -11 -23 7 -4 -19 61 2 44 -9 29 40 -25 66 7 15 12 8 -12 16 1 -14 -22 17 4 21 -36 7 40 39 37 5 -60 16 -5 27 1 -27 8 -14 12 -6 17 -19 -10 20 8 -29 15 0 30 -28 -39 10 -32 0 1 -18 -42 -5 20 29 -7 -11 -14 -28 -19 -10 10 41 24 -45 23 -35 20 22 23 -7 25 -22 5 -6 9 -33 -28 -7 10 -6 42 -2 18 0 -15 11 44 -51 16 2 -30 -44 -24 13 24 55 -22 21 -45 44 5 -2 40 6 -25 9 -14 -8 -4 -2 1 36 28 32 -12 3 8 -7 29 1 -11 -7 7 -15 2 3 -6 1 0 7 1 -38 -27 -11 34 -20 -14 16 4 21 -2 34 -3 -21 29 26 -8 -16 -21 -30 -17 9 11 -25 -12 3 -1 15 20 -21 2 14 29 4 24 6 -17 -21 8 14 27 39 -12 -2 -1 7 -9 10 -12 -9 -12 -18 -13 23 2 -36 15 19 -9 4 24 -6 -34 -12 1 -5 -13 8 -3 4 17 -1 37 1 -23 14 -4 -10 10 5 -14 41 -6 1 -19 11 -12 9 11 -26 -22 8 -7 -44 16 -26 -11 7 0 10 19 -7 -5 -29 -13 25 9 -12 -40 18 17 -38 28 1 1 -25 22 28 -8 -11 10 -56 16 8 -21 12 -42 -52 -19 29 -34 15 -29 -23 22 -41 -21 6 18 -19 1 22 30 -51 -10 -3 -47 29 8 1 5 -11 12 -3 -4 -44 -7 -9 9 17 -35 27 -28 -20 -7 -30 6 47 -19 -49 12 3 -41 23 -17 -1 12 30 68 2 21 -6 18 27 -54 -25 -29 -11 5 4 19 -42 -26 -6 -7 -28 18 -27 34 30 -19 -25 -18 14 -14 38 2 -25 -29 -5 -34 1 32 12 -34 -5 27 0 -9 -26 -44 -57 -27 1 -24 31 -11 -17 -15 11 2 -16 -21 -16 24 20 -5 -52 -23 -28 -28 1 12 3 38 -10 16 31 2 -5 -30 17 25 27 -16 5 -37 15 -15 -20 48 -15 9 -19 -2 -15 5 9 -8 15 -23 -4 -24 -4 -49 -46 31 -29 -12 11 -11 7 -27 23 -9 17 6 15 22 2 -10 2 26 -17 -15 19 -4 12 -4 -10 -28 5 22 -3 -13 0 -25 -5 18 7 11 44 4 0 -5 37 18 25 15 13 -33 8 -10 -3 12 -1 21 29 -30 -7 -19 -2 -9 12 51 -19 7 -9 0 -4 -19 29 -32 -5 -8 -5 -29 7 -11 -1 -20 9 -6 7 -11 -37 -30 7 23 11 7 44 8 2 1 18 -12 16 1 36 9 27 4 -18 -7 -32 34 -26 35 -16 -7 -19 -29 12 -64 -33 -8 29 -26 -6 8 27 -30 31 49 22 -56 7 23 -2 31 17 -15 37 4 20 1 12 -14 34 -20 54 -9 -6 -24 -3 -6 12 15 36 -26 -8 8 13 14 21 44 4 64 -5 -15 -8 38 20 -11 38 -8 -29 23 11 -8 31 -10 49 2 38 4 6 26 -14 23 4 39 16 28 -12 -12 19 16 -15 -2 38 40 15 56 -23 48 16 -4 2 1 -19 3 11 14 -36 15 10 17 10 -16 48 42 2 -42 -1 11 14 -9 14 14 -13 19 23 -13 20 21 20 -5 22 12 -22 -19 -32 -15 -3 2 9 27 -30 17 23 9 -12 23 4 33 10 22 28 8 31 7 33 -12 3 -41 23 24 -6 -19 22 18 -26 -28 -26 -11 22 -33 -6 14 -28 26 -3 -20 -12 -5 22 31 8 -3 1 -16 -36 -8 -2 17 -26 -1 -24 -34 -6 14 -2 -24 -10 15 -7 -7 -18 -2 24 -24 27 8 15 28 -38 -8 -8 -3 10 13 -14 -4 -19 7 -29 -17 26 -17 -16 11 9 -8 -6 -7 3 26 -18 14 -23 -8 26 20 33 10 -10 -23 -9 -14 -17 12 0 16 -23 19 7 2 -24 -7 6 4 -5 -22 -5 -12 -25 19 -48 -16 5 -8 -30 -17 4 17 19 8 8 11 10 17 -2 32 21 21 -34 -36 1 19 -35 -29 12 36 5 -1 37 -10 -28 6 15 5 -8 -76 40 -49 -7 -50 17 23 13 43 10 13 -48 8 10 -36 -45 24 -74 7 4 7 -15 -18 21 -43 -27 -5 -24 33 -22 13 -27 -16 51 28 2 -4 0 -14 23 19 48 8 22 58 -40 -12 -79 9 -30 58 53 -47 -23 -11 11 -12 -3 -19 -45 22 -32 -9 -70 80 -7 23 6 -6 31 -14 8 -1 -4 1 16 -39 25 -66 -61 -41 34 37 -6 64 -9 24 -11 -24 -35 -53 15 21 -39 50 50 -4 -12 -15 -20 -40 -18 2 -54 2 -12 23 -1 25 -10 -6 -35 -6 -10 71 -34 -1 -26 8 -17 1 -50 26 26 17 -60 -12 0 -16 -9 -58 -49 -34 21 -9 -33 -16 0 -34 -2 27 -23 -22 -37 -29 40 32 26 33 10 -30 5 0 -28 38 1 16 2 -34 13 23 -19 -19 -25 4 -15 3 -48 -38 -19 -5 -12 -30 -2 -9 5 -24 17 -23 42 -18 26 -29 -21 18 4 -18 -18 5 -5 0 -10 -17 3 -5 -8 7 -13 -5 49 -12 24 -3 1 -27 34 -9 27 8 14 -29 22 -3 -2 4 -11 35 12 -50 15 22 -28 16 -1 35 -18 -7 -14 9 -19 -14 1 0 -17 -18 -14 -17 -31 12 -18 -1 -24 -10 -1 20 -73 7 -9 13 -45 14 -20 -32 -45 -3 49 16 -22 -7 -1 13 21 -9 10 -15 -39 -16 3 16 20 -26 7 4 -7 5 11 -4 -37 26 -5 -20 6 -18 14 -9 -25 -13 -37 -22 0 -20 -52 -77 -48 -63 -6 -13 -14 33 52 -44 3 19 10 -63 -8 23 5 -61 -21 -37 13 33 -66 52 -43 5 48 -57 -29 -21 -83 -56 24 -54 5 50 42 -56 28 38 -17 47 -33 39 -23 115 -15 -7 -73 -72 50 1 -106 -48 83 -31 10 -17 9 -96 33 -20 -17 -70 -2 -40 -89 24 37 -24 -28 -30 43 3 -49 63 7 76 19 -9 2 21 -52 30 25 -26 47 20 9 -48 -3 16 -15 -18 -12 4 -43 17 35 41 23 -32 -6 9 4 -9 -49 17 8 -31 -20 43 -21 28 38 -5 4 45 85 4 -3 8 -10 -41 -31 10 -2 33 -33 -55 69 -10 -23 22 -1 -42 -25 -6 44 33 -10 -19 8 -60 63 22 -3 82 7 14 5 -19 -16 9 16 31 10 20 19 45 -42 -9 11 -34 -44 24 -24 -17 -22 1 14 16 -50 -21 55 31 9 29 -59 -22 25 23 -35 -1 -12 -34 -19 35 9 3 -6 10 2 -20 -2 -29 36 36 -6 -17 10 48 41 18 6 -13 0 -15 -39 -17 -15 -30 -4 -16 -23 -2 -10 7 -32 16 -22 -14 -12 11 34 2 0 79 39 21 -8 -6 14 18 -3 12 6 9 30 26 -2 3 -11 13 -11 6 -50 -19 34 46 7 -27 51 -22 44 1 -17 -57 17 -4 14 -50 -17 18 -35 -18 18 -11 13 -50 -6 32 -17 -2 -15 61 6 -32 17 3 -9 -9 -5 39 83 -20 24 -97 -56 -17 -53 -25 19 33 -24 25 -25 62 13 55 9 -91 42 5 51 -62 42 14 66 5 -57 74 -48 -15 -35 14 55 -60 45 -87 -66 6 19 23 -52 1 -89 -81 39 -11 -32 82 -47 31 53 -61 10 44 113 -42 -30 -124 108 66 33 -38 46 -110 0 84 -41 -97 16 -24 79 -28 -36 -63 84 23 -10 -6 -8 6 98 81 61 102 22 -126 -50 -36 19 1 51 -14 1 -59 -55 97 65 -19 -7 -2 -12 43 -16 33 -10 -42 43 8 -92 -106 -89 3 -21 25 -39 -29 -5 -31 2 78 1 26 -15 -12 -9 -61 -93 11 17 -40 -46 10 -41 45 50 66 -19 -10 -6 -13 -33 -52 59 29 -36 2 69 43 -59 -50 2 73 78 -33 10 39 11 47 23 -57 22 30 35 59 -127 -8 33 19 25 10 -94 27 1 -20 13 7 49 15 25 53 -86 -73 13 28 28 -35 39 -21 53 -106 -6 97 -16 54 97 41 -39 -13 43 13 -24 90 73 -45 49 17 40 -14 -37 -13 21 -19 34 -52 -64 15 36 -30 9 -2 -70 -7 -25 50 3 -64 -19 17 94 0 -27 36 -16 -22 -9 -30 -69 61 -22 -10 -30 -8 64 24 12 6 33 76 -87 -51 7 -24 18 39 127 -31 -30 18 49 79 -11 -17 -1 -3 -7 -20 -16 -9 -27 -87 8 -14 -3 7 -16 -38 -36 -36 -12 7 35 -1 -55 -3 -4 -2 -4 13 -3 -2 -7 0 16 48 -19 -60 -29 -13 -77 41 40 12 -84 -1 -35 -35 -41 -17 13 -41 -5 115 7 -17 -127 41 -4 48 108 58 49 53 -111 -67 -19 -47 -17 -38 63 6 72 3 15 7 100 27 16 8 -27 34 -7 -127 36 -47 9 -13 -3 24 67 42 54 64 53 -48 -26 -8 8 4 58 -31 -51 -14 9 -33 98 28 -123 74 -4 -5 -23 38 34 -37 45 41 12 34 44 34 -3 6 9 26 56 50 -54 2 -21 6 20 0 -8 85 -64 13 8 41 -36 -24 35 -10 0 46 3 22 116 -41 6 60 75 39 80 40 28 -3 -30 -78 33 -28 3 -55 124 39 51 -46 75 -84 -17 -48 -53 -81 -7 64 -15 8 -51 -95 -109 41 -12 96 -73 70 29 15 89 -66 60 16 -3 -1 31 10 13 -20 -48 72 70 15 -7 -22 -63 -119 20 32 -82 53 7 29 -61 -23 15 -35 29 16 -28 64 22 127 29 -30 33 -40 -28 6 31 -1 -11 37 -17 16 7 26 -46 2 7 19 -3 -7 -20 -8 -12 5 9 -2 -13 -38 10 6 40 6 28 40 13 -37 22 -50 2 -27 -21 45 21 -27 -3 -14 -12 2 -24 26 -13 -17 -30 -97 68 6 1 22 20 28 -57 28 33 46 55 4 7 8 -2 77 2 30 23 18 -11 16 16 29 48 -33 -22 45 72 -11 -12 -19 12 3 18 -21 38 -5 21 29 0 -17 33 6 2 29 27 65 -7 26 -23 -5 53 19 31 6 -18 77 15 23 -19 6 -30 8 11 17 19 80 -93 -21 2 -1 3 38 -21 -5 -11 -12 -39 -6 78 122 11 35 -31 10 32 34 8 -5 -29 -47 -22 45 67 -35 4 55 -31 46 50 38 -26 -34 -44 37 35 29 -12 -2 -51 -72 20 39 41 68 30 118 21 25 23 -2 -12 79 78 -63 29 -32 47 12 47 26 46 -31 31 -4 15 48 -56 -1 -32 37 -77 -5 -11 90 64 19 55 22 38 -1 -27 33 -17 35 46 62 10 7 18 65 -116 -21 7 -51 49 44 10 8 37 2 4 -38 -4 -55 -19 34 21 -28 -18 0 -5 -21 -1 7 -27 3 -5 6 -2 12 37 45 -29 19 44 1 -13 -65 82 7 46 46 -54 -22 1 11 40 -52 7 73 5 -13 24 -12 -5 10 -34 47 2 -43 2 35 -15 -34 1 43 4 20 69 31 20 -28 29 -2 -14 11 2 -14 -33 2 30 22 35 18 -3 7 3 -16 -20 9 -29 15 -2 -1 -31 -15 -56 17 30 3 59 49 26 20 31 -17 -1 4 -11 24 -23 75 23 -24 -2 -12 -3 -15 13 21 -55 51 37 -25 8 31 4 17 30 15 14 44 16 -35 62 42 28 2 6 -20 0 12 9 -19 27 3 19 -5 -20 15 2 13 2 -10 -25 -30 -16 5 0 -1 15 -3 -15 6 3 -3 19 0 27 27 28 34 55 60 5 -12 21 -21 68 69 -56 39 17 49 33 42 32 25 27 11 40 21 52 33 -81 -32 30 38 -27 22 -46 27 2 33 7 5 122 103 41 86 28 48 3 -5 54 -15 81 97 -46 17 -18 62 33 13 -26 122 -54 16 -90 -2 21 77 -44 -33 6 -73 35 81 8 127 2 83 -4 15 91 -24 -3 -3 -14 20 -25 -6 2 42 19 -12 -3 4 -8 13 29 59 56 -16 31 46 -91 22 -51 -10 -17 -11 55 30 -1 4 17 30 -26 100 7 -46 20 19 -4 31 -8 60 -27 20 8 1 90 41 42 -30 -6 -36 -35 54 38 -32 47 -11 29 57 37 -7 -50 43 -26 4 -43 -9 -10 14 40 7 59 -4 -65 3 -43 24 -7 44 -41 -12 -8 -49 23 -18 29 -4 37 3 40 28 -8 -2 15 53 -28 -17 -9 -66 37 46 -14 54 12 20 -31 -88 9 8 59 63 -32 29 37 -12 -47 -9 -16 3 -27 37 29 -5 -22 -5 10 30 -20 -1 -2 17 -27 13 8 -7 0 5 -8 36 -5 -15 7 2 15 -18 21 21 17 16 -28 14 -24 -1 14 5 12 4 -6 -14 -16 -35 -62 10 -28 7 4 -8 -26 -23 23 90 -25 -15 -16 19 -2 18 -8 17 -11 -9 -14 20 24 -44 11 8 30 -30 25 16 11 -9 7 -47 7 -11 -2 34 -8 2 -2 -20 63 -22 17 39 61 -42 -14 -21 8 -29 -31 35 -90 7 -9 -27 15 -51 -81 27 -2 19 -16 -118 -122 52 18 -40 3 -12 -76 4 -33 53 -12 3 33 -40 34 40 -119 -115 -16 -47 8 -33 -57 -40 -28 68 -12 -108 7 -55 -83 117 100 -35 -28 48 35 21 -23 -32 -34 50 107 8 1 31 13 56 41 -66 18 -13 47 -11 -3 -42 69 -18 -128 -1 -82 -121 39 18 5 6 31 -120 -72 -42 -12 48 -83 36 36 25 -69 115 6 12 -75 -16 -84 -14 -19 -15 -68 68 31 -23 43 23 -8 46 -1 1 -67 10 -9 12 127 35 -31 31 -87 -19 -33 25 -22 -86 -32 -53 1 11 -54 3 81 33 -13 -47 6 -100 -34 -33 -23 -33 -7 51 42 60 -30 -13 28 51 -23 27 -12 55 14 32 95 36 46 -23 29 40 -101 -8 1 -29 -41 26 -66 5 -12 36 77 -1 -23 29 -1 73 60 -17 78 61 27 1 -19 22 62 46 0 26 -85 15 25 -18 -23 -38 8 59 -49 19 33 16 13 -30 41 -34 17 -28 -16 -24 10 -17 30 -15 52 -22 -42 74 -41 -47 -67 7 24 -50 -47 17 80 -7 24 93 0 -19 8 -35 -106 66 -7 -29 25 6 9 6 7 -40 11 60 -86 -55 30 74 -91 69 43 -24 -4 50 0 56 -16 -43 8 -2 36 6 16 31 15 7 -1 -5 60 0 -37 -38 15 6 -29 -25 24 4 37 19 -77 -43 -33 96 36 2 88 11 83 29 -64 -57 -4 -15 -17 32 -73 39 -73 30 38 66 21 -9 0 63 45 31 39 54 -86 -9 27 -52 -38 13 11 -16 -29 74 -23 -5 21 110 63 16 -24 -25 10 -39 104 -5 -34 32 60 125 30 -9 18 -67 64 55 -33 -6 -42 19 56 28 -13 -18 16 -37 41 -7 -53 61 109 47 -52 -73 74 -7 -8 13 23 -43 10 -17 22 5 1 -10 7 -7 69 1 35 37 62 70 -21 -48 -3 26 34 10 -51 35 -28 -19 2 59 4 46 -29 -7 2 17 -22 -54 -33 -19 23 -49 -15 -9 -37 46 -67 18 32 58 17 -93 1 9 6 -12 40 3 40 -48 -23 71 2 4 35 22 18 59 80 -26 77 32 -31 -125 66 -40 30 42 9 76 123 -79 4 -63 45 76 -55 24 39 59 -37 -37 34 -75 17 31 23 -48 -31 -40 44 -3 58 -5 74 5 108 -59 -24 -37 10 4 18 0 -13 23 73 4 -10 32 -31 7 -13 -14 45 2 5 3 3 30 -16 19 12 0 -20 -9 24 10 -10 24 -19 -58 -5 -13 -5 30 30 -23 -10 24 46 -29 19 -11 4 -17 1 7 14 -13 -16 -10 7 -44 22 11 -5 33 6 -19 12 -4 1 -19 -11 7 28 19 -3 19 52 23 42 52 6 14 -48 12 27 -31 -16 -21 -7 17 -1 15 -4 -20 17 37 14 12 28 -34 -15 -27 7 6 19 -2 8 73 1 8 -27 -13 -50 -18 27 12 73 -31 2 57 6 2 -20 55 -33 -9 -5 13 57 42 10 57 -30 -15 -98 -18 44 12 26 16 -18 -22 35 -1 -18 15 16 -16 79 -71 5 -4 -23 -47 19 64 -15 -7 -40 0 30 38 -12 72 23 121 -33 -38 0 25 -9 -50 45 -109 51 -11 -90 17 -74 66 -15 -31 -2 12 14 74 -4 87 33 -45 -25 39 -7 16 30 -8 4 -105 38 35 -25 33 -26 -2 12 -6 16 32 -16 2 27 -6 -41 52 -23 66 -43 28 -32 -6 -10 -9 44 76 15 52 -34 12 17 1 12 -56 42 -16 65 40 71 -8 81 -93 -52 -58 -4 54 -28 64 47 19 112 21 24 9 -51 -6 46 -30 -21 2 53 33 72 44 23 0 -11 -25 -18 -75 40 52 21 3 55 -16 16 -17 33 -75 -18 -17 19 -53 -71 3 -21 20 29 -10 -19 14 38 -49 92 3 24 27 -44 3 15 5 -12 -7 -7 49 -40 46 15 9 -5 35 10 -24 -11 -44 6 -16 13 16 -3 3 21 -80 17 -2 4 33 29 -26 -10 -20 -10 13 -26 -32 5 2 -3 -15 -37 -3 0 26 1 23 17 -38 14 25 -5 42 1 -20 50 16 5 -42 23 7 -25 -15 -28 -22 -13 8 53 5 24 -24 1 -14 -5 -50 26 27 -5 33 41 13 19 -5 49 1 0 -37 -41 -27 29 1 9 7 -6 34 2 -40 -22 25 -4 16 -5 -31 -43 -78 -41 13 9 -31 50 -38 -7 9 27 -21 -118 -11 -10 1 -11 -44 13 -35 -26 -46 -44 75 8 5 -40 -30 72 52 62 -4 -9 -51 -3 -41 -68 12 12 72 12 26 -39 -46 -28 41 -82 7 93 39 -53 8 49 29 33 46 11 64 26 8 -35 -18 -64 56 -12 45 -6 31 -9 11 31 1 -60 -65 33 -19 43 -20 63 -4 -6 -23 -28 36 46 -30 -46 -18 9 2 18 -98 37 -41 40 28 73 33 -43 21 -1 -6 96 -40 62 -48 -33 65 -7 88 22 1 -28 -29 -45 8 11 -13 -36 -19 18 35 18 -48 -6 80 -64 -50 33 32 -20 17 -102 -15 -1 66 -25 -2 -12 -57 24 43 107 42 -24 5 -29 -13 27 -9 -90 -57 1 22 -71 -14 69 7 35 -10 78 -42 -35 7 -9 -38 -17 -36 7 -65 40 67 22 57 0 63 -27 -5 -18 -44 -17 -93 -37 -10 -38 -19 -23 30 -40 -9 9 40 -18 41 -36 22 26 -19 21 -53 -25 48 -4 5 -25 -19 -3 20 1 3 -45 21 -1 -14 -19 23 -34 -6 -20 -68 33 -17 -2 -6 97 -13 5 35 18 11 -34 -41 53 -70 2 39 29 3 44 -1 -7 5 31 -4 -27 26 -1 -26 -2 31 -23 -9 -28 9 -15 29 7 -16 -23 1 8 -12 -66 55 31 20 -17 -7 -34 -66 16 15 10 6 46 45 28 13 11 -19 15 18 -16 13 -52 -19 1 -72 -19 -19 61 -49 19 17 7 -9 16 -1 -46 -18 -52 8 -35 17 98 -35 -32 28 8 0 -22 0 38 -29 -58 34 27 -65 -8 35 -13 4 75 18 -15 -1 58 37 8 -32 -54 -13 14 -15 -25 -9 -5 40 38 9 -38 22 -21 74 67 14 -1 4 81 26 -65 58 -70 -24 -32 -41 -88 -13 19 -7 -1 -27 31 56 110 -19 -39 -31 12 48 -25 -11 62 -2 5 41 -22 1 26 -74 -19 -6 22 12 -50 75 14 2 -43 58 8 -1 22 26 -8 -19 24 10 44 105 -71 52 9 -3 1 -21 26 -2 40 -20 -50 40 -57 7 85 -2 44 -7 -56 8 44 18 10 -69 -39 -15 -26 -42 -28 -39 -14 13 36 -30 1 33 14 13 17 -4 -9 0 -74 -38 2 -27 38 -44 -78 -4 65 35 -7 28 -29 -85 14 3 -39 11 22 5 -52 -12 44 -5 34 -42 -50 -4 25 -15 1 -22 18 10 4 12 13 9 29 8 6 -12 -37 21 26 53 61 20 -12 -5 7 27 -9 -6 63 4 16 7 28 5 8 -14 -58 -14 -20 15 -8 -72 -3 16 -8 13 14 15 -2 20 26 -18 8 7 11 4 6 34 48 -17 -22 41 -31 5 -52 -7 25 -5 22 48 26 -43 -71 -3 -9 13 -17 17 -18 20 11 16 -16 -57 12 20 7 9 -20 -8 -13 -3 16 -4 4 17 -25 12 -27 -5 -44 -20 50 -19 -41 24 11 -40 19 55 4 -46 0 -11 7 31 10 55 -56 2 15 -89 24 0 -19 21 62 50 6 11 16 -50 -20 27 -14 5 -33 -9 -1 -7 -14 -27 12 87 49 -13 -8 -45 20 -73 -77 44 -8 99 6 -20 43 56 -97 39 3 13 -4 -2 -10 -91 -46 -35 13 2 18 -49 -100 18 43 -23 71 95 -57 42 15 -56 2 11 29 -24 -50 -1 -49 58 -9 2 13 -79 27 31 53 59 -15 -127 47 29 23 -69 -14 57 -52 3 -31 37 34 -9 62 -1 -13 -33 28 -2 -8 -32 48 25 -40 27 -15 -59 -25 69 59 64 -30 51 -46 -56 66 -16 70 13 45 23 -48 -1 13 4 5 52 23 32 1 9 -98 10 24 -7 34 23 44 -49 -6 15 3 -7 2 -15 -56 5 38 49 -24 85 7 -7 31 -88 50 7 -85 30 -95 -31 -22 -65 16 -56 70 -38 50 35 38 20 -44 -19 9 -6 14 26 9 23 2 34 -14 -3 22 -39 32 -5 -22 11 15 14 -16 1 16 -4 -24 5 28 -62 36 27 40 14 25 14 44 1 -2 4 -4 9 27 -6 -35 -27 -23 15 -5 21 -9 -14 19 7 8 57 9 -40 2 19 -52 22 0 5 -20 9 6 -41 2 41 -30 6 10 -12 -12 -3 -23 19 -28 -118 4 9 56 -40 -26 18 -33 -37 -24 15 25 -6 42 1 -20 -1 -21 -31 -7 7 20 3 52 -74 -8 29 -52 -20 10 -127 56 4 -28 -8 -62 37 -5 29 9 36 -58 -73 -34 31 -2 -27 19 -13 -42 -82 -77 -25 27 -33 60 13 90 36 5 -84 3 32 3 35 -81 -23 81 -110 20 56 -10 2 -59 34 -57 -31 -61 -22 -56 26 -17 -14 -42 -38 -28 -2 12 -62 55 -20 -18 -11 -8 87 -1 55 14 -10 45 37 -83 35 -42 -68 -73 21 -56 34 -59 88 6 13 -43 29 79 2 -28 -44 40 23 70 30 8 -2 51 -14 -23 6 22 20 32 -31 -97 55 -20 -24 29 99 37 -50 13 2 -46 13 5 -58 -2 46 58 78 -18 44 -28 2 -16 -9 -26 -19 -5 8 18 -28 44 -67 63 -84 11 8 23 86 -70 -83 54 -13 -4 -22 55 40 21 -19 68 65 -11 -50 -19 -19 -6 84 -59 -5 27 50 40 114 44 -49 -111 -35 -17 -28 -26 -79 -3 19 -21 -31 30 -37 -32 -60 7 25 64 104 1 14 -58 -58 -8 -51 -48 -31 -18 -8 -36 25 15 -26 -12 -18 -6 31 7 -11 -26 0 -3 13 3 -31 -16 -19 -27 -13 11 18 19 -24 0 27 3 -7 -57 -46 -6 -33 20 51 -16 -24 -44 -18 -50 23 -12 67 -39 26 31 -29 7 -19 33 -8 -15 22 7 10 -59 23 -4 -42 -14 -23 0 -109 -57 -40 19 14 8 8 26 -46 -14 -27 -8 6 -14 -23 12 -59 33 2 -13 4 42 -48 -5 5 -24 -47 3 33 -15 -13 52 37 -61 80 -28 13 4 51 69 84 -10 28 -17 -6 -13 87 93 0 62 43 23 -17 3 -11 39 32 17 8 102 11 -23 24 84 4 51 23 99 -4 -22 -12 30 55 39 64 -9 -29 -2 -24 70 -30 49 41 -65 28 -11 30 22 -31 79 14 -15 58 1 -34 7 50 -16 17 -32 8 14 19 12 25 17 65 29 71 25 18 9 20 43 61 38 -24 -4 19 12 -57 17 -53 17 17 -88 -22 -14 -38 35 -63 -18 1 -24 -41 -82 42 1 -36 -2 -12 -4 -42 -11 -14 -4 14 -10 16 41 85 13 -70 -22 8 -17 -8 -36 -38 -6 -26 51 10 -35 -50 2 -31 -26 22 20 15 23 -12 4 -19 -25 0 -18 42 -75 56 -56 -29 -38 2 -15 -47 5 -48 14 42 43 -5 34 23 15 -88 22 41 -117 -16 -7 -59 16 23 -5 -47 9 -20 58 2 71 -104 -31 31 12 58 30 14 -11 -27 -9 10 -34 -14 5 9 -5 -24 0 14 -7 -34 -5 38 -16 20 11 -7 -2 -12 26 42 26 -15 48 20 34 10 -17 72 27 22 5 -10 -20 -63 -40 -56 -17 31 -9 8 -10 -3 -33 7 -3 7 -1 -16 -9 -39 33 32 -35 61 -20 16 3 3 19 -16 10 -47 -13 30 13 -7 -20 24 5 -10 -15 20 22 18 -6 -26 13 15 -15 -13 4 -2 -47 28 1 5 8 -3 -4 17 -64 -18 -16 -28 -32 -23 -126 68 32 77 -9 58 -92 -14 5 37 22 -32 -53 -18 0 11 -60 37 12 -10 -54 1 22 -44 -54 -33 12 15 -22 -7 -80 -9 -78 -51 -114 -26 -51 -36 -26 -83 -10 -39 -101 20 -49 -64 30 14 -18 -10 -25 -85 30 6 7 -17 34 -46 62 -74 14 -26 4 -110 -6 -30 -123 -52 52 -91 -10 -44 19 -23 -50 24 33 39 5 -105 -10 -7 -18 12 22 -36 81 1 -34 76 -48 -32 -36 34 -39 -21 -13 -17 -10 -30 -5 54 13 -4 -13 -33 75 -4 112 -42 -34 -6 91 33 -55 -20 -31 -25 6 30 -49 -51 67 -38 -10 -37 -105 -44 -16 5 -22 35 -3 -80 -67 40 34 -23 67 38 -12 -59 -54 -27 -17 36 22 4 49 21 -30 45 127 54 0 -49 5 -36 -62 17 12 -66 2 35 20 -38 67 10 -20 2 53 -5 3 31 11 2 -26 21 86 -27 14 -68 -16 -40 33 52 -10 -12 30 0 30 -34 8 -2 -11 -13 -67 108 -9 12 18 -13 15 -29 19 -8 -14 -27 7 -13 -5 -5 14 -12 -13 -10 13 -18 1 26 1 25 10 28 4 5 -18 -19 11 -28 -20 31 -23 12 47 -14 -45 8 35 -17 31 59 -19 -54 34 86 48 0 127 7 -19 -21 -17 -4 29 10 2 29 23 -7 -4 15 -24 -20 18 11 1 -11 20 23 46 -48 -15 24 16 2 -24 18 -19 -54 -19 26 12 -44 -3 61 -2 29 12 18 59 -35 49 110 -39 -13 -64 21 -37 76 -24 0 -9 71 21 38 49 87 12 28 36 32 124 67 -55 49 103 29 31 71 37 -50 116 39 28 61 -26 50 48 -23 67 32 55 60 51 -19 66 16 44 38 46 -33 -5 -35 34 50 3 2 13 25 -80 48 -12 23 92 82 -34 -40 0 6 27 -57 -14 -19 -38 41 62 6 16 27 26 -48 32 21 0 102 33 -39 -16 116 -19 9 94 12 54 55 -10 -89 -42 -18 -7 -33 19 19 -84 -21 16 38 -78 -25 57 64 29 85 -53 3 -74 9 -5 47 7 -21 -19 114 -40 -60 -24 -35 72 28 -35 -21 -26 68 57 38 1 3 -19 -38 19 54 8 106 28 65 72 13 32 55 -10 -3 -24 17 35 -26 -59 20 -24 -25 -100 37 -6 -42 12 83 -39 -69 -30 -61 18 43 15 12 -72 -38 2 -11 30 -40 2 29 106 -94 -42 14 9 -30 4 -73 10 17 24 19 -4 -49 -25 37 -29 11 -10 45 -30 -6 20 -12 -54 16 4 38 -29 -3 -24 -12 -3 -62 18 -7 -37 13 -26 9 -11 25 26 20 -6 -37 -39 -23 -49 28 16 -8 25 18 -2 -14 74 43 45 32 8 -44 13 23 -34 28 -9 18 -4 -50 -4 -12 -17 -23 29 -31 7 -6 -2 -13 0 -10 18 -21 8 28 38 46 4 10 -71 4 35 -21 -8 6 56 22 -23 -91 127 61 -28 -19 -26 15 -64 -21 -20 11 -69 38 -68 -10 -70 44 -5 -5 -40 105 33 17 -26 51 27 2 19 8 120 34 -35 -18 10 -18 92 -60 61 32 -11 32 2 -24 6 64 -17 71 -11 21 62 26 -47 -2 -39 -53 34 127 48 58 35 8 29 12 1 1 61 -7 25 13 53 23 81 -7 -86 -35 64 33 -50 22 10 -6 -1 -23 41 6 3 -6 5 -28 -50 13 71 74 13 -67 31 -9 -28 -36 12 5 -104 111 -54 -50 -94 13 -56 -26 -20 38 -90 -1 -28 40 -69 -23 28 -31 20 49 -102 42 39 40 16 57 -3 -76 63 -8 -17 18 3 -53 -3 -11 -80 30 44 116 125 -24 81 49 31 -32 77 -26 50 -8 82 -31 10 8 70 35 -23 15 0 -33 27 75 -80 -26 16 -5 -3 -20 -45 -1 -26 62 41 18 17 3 33 10 72 -14 -39 33 64 29 12 -17 -23 62 6 6 -22 7 7 17 -30 44 -14 20 -6 -6 32 21 10 -8 -25 -52 19 -18 -6 -28 -21 37 6 9 29 70 -32 -6 -44 -39 -36 6 -72 -40 -34 20 17 -2 24 10 40 20 12 -12 -3 0 0 -21 -5 66 -19 -14 -1 -27 16 -44 3 -8 29 38 -23 15 25 40 -14 22 -28 15 1 23 20 -11 6 9 12 2 -53 11 6 -9 48 -14 22 -17 -6 39 -20 18 -21 -51 3 11 -27 -53 50 -35 -42 32 0 23 75 46 12 -14 -4 33 88 12 -75 57 20 64 3 23 39 45 -10 -28 6 -57 -49 -67 25 -75 -18 122 -42 11 47 2 -17 2 -29 54 -29 -9 -35 28 8 15 -17 118 42 -68 34 -42 15 100 67 45 24 28 30 64 121 21 -8 33 -5 46 -17 -33 -29 27 2 72 2 12 -1 43 24 55 52 55 -12 -24 -44 -49 48 3 55 21 6 -63 26 -43 66 19 85 4 73 8 6 2 -62 -6 -28 20 -15 -24 88 -52 18 5 99 -58 -26 83 1 8 -75 39 -13 9 0 35 5 47 -55 -59 43 -12 0 8 -13 -9 31 73 28 -38 57 12 -43 -44 57 -29 51 -51 -6 -68 34 33 16 16 20 -21 40 40 2 -16 24 30 -9 -42 -27 5 -49 52 84 -41 20 -21 -15 -29 36 -18 32 -25 -12 -1 -9 56 73 -19 95 22 13 26 -64 12 16 25 -25 10 -30 53 25 14 8 -4 9 -11 1 10 -1 -2 6 0 -77 35 3 24 -17 -26 6 7 17 8 34 -10 2 -23 17 -10 7 4 9 44 21 13 -12 21 7 -6 -16 21 0 -22 37 10 -13 -38 -43 -12 -31 -16 -15 11 -7 -50 -12 12 -32 -1 13 67 -16 12 5 4 22 15 69 -6 -8 5 26 60 -37 -23 23 21 -2 -8 34 34 -1 1 -7 -33 -19 17 -41 23 24 -21 37 5 17 -41 45 -8 11 6 26 21 -12 9 17 8 -12 26 -24 31 21 1 5 13 -24 18 17 47 -26 -19 -2 55 -51 -5 7 85 36 -19 -49 6 124 39 -20 40 85 30 83 -18 -9 38 36 31 28 37 10 -12 -15 -8 -2 44 37 127 -91 40 22 54 -25 98 -9 18 -66 -23 28 46 -2 -11 -33 89 19 18 -30 28 4 19 -24 -21 -52 3 -10 22 -73 4 -7 -28 28 59 3 -7 40 13 79 -65 120 52 41 4 3 33 31 -45 44 33 -18 25 -57 -3 57 8 35 -28 -46 5 88 10 1 -26 -8 -6 -5 -7 -3 -41 -46 27 -44 -20 -42 -57 6 11 7 15 -44 -14 15 19 -15 -6 -9 32 44 3 -79 1 21 -65 -55 15 68 14 -15 99 -57 52 30 8 42 1 -25 -10 8 73 24 -73 -46 28 24 -6 -40 -20 57 45 44 10 72 47 8 -36 27 -43 -26 -57 -16 16 -29 -26 16 -3 53 21 76 77 4 -46 -20 0 27 -13 -17 7 57 -18 -12 -16 -9 -5 -8 42 26 -16 -6 -1 -5 7 69 -40 -37 10 -6 -4 21 57 -20 14 -25 29 14 -10 14 -5 -5 38 27 9 -8 -11 1 -20 -11 -19 -5 10 -12 19 -20 -19 -22 37 48 45 -6 58 -7 -29 -20 -8 9 0 18 -29 40 10 -16 -21 46 -4 -11 -25 9 4 29 -4 16 10 6 -4 -50 33 -30 15 -34 11 -1 3 -95 -18 5 -17 5 44 65 59 37 88 23 -5 45 17 -60 64 -6 -52 0 0 -38 -4 -45 17 0 28 -34 16 13 27 -14 -1 -7 31 49 27 -13 -31 5 -8 35 -88 76 -5 -35 71 33 -10 54 28 2 45 30 120 -12 121 39 -14 10 -16 11 74 47 50 24 73 16 -47 10 -11 -13 7 42 54 8 111 35 43 -9 53 64 -11 -6 -1 -26 -4 36 57 22 57 -6 115 -11 49 -21 43 86 8 2 75 33 -27 -17 66 -29 -10 2 2 7 43 -21 -11 -46 -13 86 32 -27 19 35 -21 28 -20 23 -10 75 76 23 20 -5 20 -21 37 -7 11 -24 0 -33 -6 -53 18 -3 -16 55 32 25 55 73 0 27 -17 48 72 8 36 -4 -14 -1 33 20 53 26 -69 -47 13 31 -34 54 27 -37 15 49 10 83 56 -12 10 20 -4 44 77 107 -29 9 23 29 33 -17 -17 7 47 -11 -25 6 28 63 54 -7 15 -6 -31 -13 -20 33 16 12 -14 8 -21 12 21 16 -21 -22 3 -13 18 2 22 -17 8 43 -31 -6 -2 -3 20 7 -37 36 22 22 1 8 28 -26 3 -49 54 -19 14 -12 -20 5 -31 -36 30 27 42 17 4 3 -22 4 -2 9 -4 24 15 36 69 53 -5 -5 -6 27 -11 1 19 -11 -20 -13 -3 -21 -26 -10 19 -9 31 -36 -25 -52 6 7 35 0 -11 40 -12 1 1 -3 -2 -3 41 -3 -5 -14 31 -8 45 -24 27 -14 -16 -25 38 -39 -22 -5 -1 -25 6 14 6 45 -8 -43 17 -66 -15 -18 -59 52 -52 -9 -7 -46 -8 60 -40 -75 -8 45 -44 70 -75 -25 -37 14 95 -86 23 -42 0 35 -3 -43 74 54 41 -21 2 17 -46 -28 -6 27 4 19 -16 6 -100 31 -92 -86 -23 2 -50 -8 15 -18 2 28 65 57 9 53 -43 -30 -66 12 -56 30 -52 67 -6 -105 69 59 -67 -1 21 -11 -8 -16 -2 -7 42 35 -2 11 59 20 2 -10 -22 2 42 8 29 -2 5 -26 11 -44 -18 -17 -11 -27 -9 12 31 2 9 -81 -32 -12 -60 -13 73 25 19 26 53 50 -46 -18 -37 13 16 27 23 -33 20 18 -35 37 15 -67 17 -25 84 -20 -53 66 43 -47 0 -3 -55 -24 -49 -41 3 -31 -22 22 31 74 15 -17 -27 -8 23 -43 34 7 -75 61 -15 14 3 -101 12 6 0 17 7 -8 -18 0 -39 0 10 1 37 16 3 37 -22 1 -8 10 -34 -40 -42 -29 -18 -3 -39 5 13 12 -7 -32 20 21 11 -8 19 -44 36 -5 82 -4 16 5 -8 6 -18 4 -30 28 -38 34 15 2 -40 -32 18 -34 -42 -7 -6 31 19 8 35 8 9 3 6 32 -22 -17 53 45 34 25 -3 27 -24 3 31 3 -15 -20 -3 3 7 -40 0 -30 -24 -33 17 -3 -21 -8 31 -29 -46 0 22 16 4 -16 13 -43 -17 11 49 27 -6 3 -57 29 -8 47 -6 8 25 48 7 26 -36 22 -65 46 -87 -47 44 -93 -52 -7 13 0 -67 -73 8 -15 -42 -53 -39 27 -30 2 22 -77 127 37 5 59 -19 18 20 -22 0 127 35 -58 33 -5 -20 31 -2 13 -10 15 -39 -63 -26 -3 -22 23 15 -7 5 14 -118 -58 -4 25 -34 21 9 -38 65 78 -89 -2 -22 -1 -23 36 44 -60 18 9 -90 -36 96 64 72 -10 40 74 -110 47 -62 21 -22 64 49 -97 -23 44 63 5 -8 14 -37 46 1 -107 -6 -1 60 -5 22 -24 35 2 12 -106 7 -56 -46 77 -30 42 -31 -107 -16 42 8 -44 -44 -47 -29 26 -58 -72 -3 54 24 -44 66 -5 -47 1 76 61 -35 -24 -52 -4 -39 36 10 18 4 10 6 -9 28 -20 80 66 -56 -33 21 -61 -59 -92 -60 54 -4 -5 -41 -64 20 3 14 -7 -1 -14 -61 59 -18 -9 -15 -86 33 1 -45 17 -32 0 -17 44 4 -35 -7 61 23 59 -40 -4 -83 2 10 -24 48 -15 -19 27 4 8 66 -34 66 -33 -28 -39 8 5 -22 -24 -9 -21 -36 15 -39 6 17 -2 2 6 -48 27 1 21 45 20 -34 -3 -10 -18 -37 65 -3 -20 -14 47 -31 -15 -9 -112 -3 38 -10 -19 7 -31 28 -17 18 5 -10 42 -30 21 -26 10 -53 -18 21 8 58 39 -1 4 64 9 3 106 -18 31 15 -32 -38 -7 70 -27 -6 -96 -17 46 -19 54 40 -7 -14 -20 93 -23 -7 62 -2 -39 -16 100 60 23 -14 88 36 63 48 6 27 19 -10 1 98 54 31 -41 49 -22 -35 29 31 39 91 53 1 87 -15 50 14 70 -11 30 -2 -15 -41 3 91 -16 12 -3 -12 101 28 -29 37 34 -10 73 -44 -3 34 -3 48 77 16 -44 91 83 18 -45 59 10 6 45 -37 10 -2 40 -15 5 17 -19 -30 -17 9 2 -1 -17 65 -35 51 57 63 -4 0 -39 11 -50 -27 -1 33 -23 -9 4 33 -9 32 20 -18 41 -25 56 -10 35 28 31 30 5 9 -10 -33 -6 16 94 -17 -25 -7 53 -31 39 35 35 -18 -4 -19 12 62 35 12 -32 8 22 8 21 3 -54 -4 28 -21 95 -53 42 11 -5 -18 3 32 -47 -10 -32 -18 -16 7 3 -28 -22 56 22 -14 -72 -3 23 -13 30 -26 7 4 6 0 4 -49 20 54 15 5 18 -3 -15 -4 15 9 -51 -9 -5 7 2 -25 13 33 14 8 -16 10 -34 3 -37 13 23 -33 4 19 -27 -4 -23 -30 25 -23 -6 17 6 -40 7 0 -25 52 1 2 12 13 0 -24 -8 16 29 44 -12 10 12 -90 7 -16 -21 16 -59 22 10 15 -2 -11 28 -11 -21 -8 -24 11 -6 -6 12 21 -23 25 9 -11 -8 38 8 5 26 43 -17 27 46 -31 -30 43 -15 32 -36 42 24 26 -37 -8 -10 15 -22 17 -3 -58 -14 37 0 -46 52 2 22 -4 64 12 -22 29 107 -36 50 -13 86 -33 7 19 31 -15 1 54 14 66 -14 -33 31 4 18 -7 26 3 -11 -26 38 -20 15 -27 -13 -26 57 13 44 -19 -37 22 -28 27 32 0 -3 -67 -13 44 24 37 23 1 58 -14 -33 -4 35 -8 52 -13 57 49 19 -64 43 37 -30 -11 37 -1 -93 4 -3 95 16 28 55 51 7 -33 1 12 -57 2 3 47 3 -25 -42 -1 48 107 -70 -38 75 30 72 28 31 4 -5 23 86 -3 -27 -57 54 42 -22 -5 -22 57 -16 43 -24 -43 68 58 -25 34 38 26 -70 69 58 83 45 -63 31 14 27 54 -15 18 -88 -111 28 -64 9 5 -27 -32 -74 33 -28 -4 59 -11 69 22 49 -20 18 -28 55 109 -15 7 -11 -13 -8 28 -18 -13 16 31 70 8 67 -58 19 16 17 -19 -16 0 -29 -15 -8 -11 -11 -11 10 8 20 -17 26 -62 2 -8 24 3 -23 15 -33 6 25 31 -11 -44 34 7 -7 -3 21 9 11 -45 27 8 4 27 -54 8 -7 -29 26 3 4 -11 13 59 -41 -9 -33 -2 46 -40 8 -4 -32 2 -4 -5 9 6 43 22 23 -66 -9 -30 -7 -14 -19 1 2 -12 -9 45 -32 17 2 41 78 51 63 -1 19 7 9 -12 33 24 16 -13 -73 28 -8 5 1 35 11 52 14 20 32 72 42 120 -14 84 25 34 2 22 13 11 -88 21 35 -9 96 39 107 41 -6 -37 54 -6 25 -20 -16 28 23 75 -43 8 66 68 5 52 -1 75 101 -15 91 -79 99 1 24 28 86 -16 -17 68 71 127 21 5 24 41 6 20 111 90 8 33 55 -35 -37 5 40 118 12 72 11 41 1 49 -48 -18 -34 12 -52 -10 -21 37 7 -35 -20 45 10 -66 -8 -37 10 78 14 16 -10 13 34 43 -18 32 6 27 65 -41 -35 -36 -39 13 33 72 -19 40 23 -26 30 -6 6 3 -48 -69 89 -5 -32 -13 -31 -9 15 -37 -87 25 -12 -43 -21 25 -7 -5 41 -24 70 11 -60 11 -89 -42 -9 -16 57 -28 98 -62 -9 40 -9 17 -64 10 45 11 -7 -8 -4 13 12 15 11 -42 -21 25 -40 39 -22 7 -9 36 -24 -19 17 -16 -5 -10 -56 -6 -8 13 -3 -7 13 -2 0 -46 -20 -10 3 57 -27 -17 -27 13 -25 -7 8 15 -23 -34 -9 -8 -22 -23 30 -12 8 28 27 9 -11 19 41 -4 10 39 7 17 -13 -21 20 -14 -29 -27 18 -20 -14 15 -10 55 -18 5 16 18 7 -29 -27 7 13 10 22 42 -3 -2 -19 -4 7 7 -11 17 44 28 2 -43 36 22 -1 -28 -7 25 -3 10 -35 -13 17 57 11 35 47 -55 15 5 39 -56 -7 28 37 -57 15 -4 -16 17 13 -44 39 45 -16 47 -33 51 40 26 10 -15 -57 60 -30 31 3 8 -4 67 26 58 -20 -8 8 -9 -4 -29 -61 4 -7 53 34 55 -20 18 -41 -3 60 -7 -11 30 -3 28 33 -9 13 -32 -22 -31 0 -6 -40 -14 72 -39 85 27 10 -69 29 47 -3 -40 36 -26 -26 -4 -17 -36 3 17 1 21 37 11 25 0 4 -48 18 14 -2 48 23 38 -84 -3 -26 -28 -10 29 -18 -18 -1 -5 15 -33 -45 66 103 -3 15 11 17 98 -18 14 -8 -44 -17 -20 5 40 4 52 -59 -31 -28 -30 -22 -22 -46 -52 -96 -24 44 4 -3 -30 -70 88 -53 44 -38 -16 -111 1 -64 82 -54 -58 71 7 -33 -61 -7 -43 5 67 -74 22 0 -6 24 -25 -32 78 25 -19 47 45 35 -90 -15 45 33 43 -5 69 1 89 -16 14 -57 -17 13 33 18 32 -9 -35 40 -10 -7 25 23 19 4 23 24 27 6 10 12 -25 8 6 8 34 -38 27 21 46 -20 -18 0 21 -70 23 76 -15 7 60 -15 24 -9 -9 -45 8 -8 -40 -5 0 39 -36 -55 -28 12 -27 -27 11 -44 -26 14 37 7 -48 4 18 17 20 13 17 1 46 10 -52 -8 12 -17 1 -34 3 19 -8 -17 32 -8 0 14 -14 0 -25 14 11 12 -17 -67 56 -14 -79 34 -18 26 -66 -12 -32 -38 19 -72 65 -27 -42 26 -22 -58 14 9 -14 24 -71 -14 15 -28 -104 -2 16 -110 3 -7 11 3 59 56 -66 -15 0 -75 -55 -30 23 27 -38 33 -3 10 -65 -41 61 -20 -30 16 31 -3 -31 42 38 23 -65 2 32 19 -6 -4 47 -26 -15 3 19 6 42 -17 -79 -70 22 34 37 -37 -69 -66 -55 -24 3 8 50 37 -63 -35 20 -10 -82 76 51 59 20 15 -10 52 81 9 0 92 39 -86 42 46 -50 -10 -7 -8 14 17 -3 34 88 -63 -34 35 -112 -13 -26 -50 -2 -17 -26 53 83 -11 127 30 -49 3 -39 -86 -66 14 59 36 40 23 18 -22 -63 -14 20 -48 46 -17 50 -3 -73 -35 -36 -62 -19 -34 71 -47 -17 9 33 73 -9 42 47 -24 23 -40 -47 -12 -99 -3 13 27 -38 20 13 5 31 -2 36 -5 -89 -91 8 4 45 52 106 -19 20 -10 5 41 0 6 39 63 20 -76 0 9 -30 23 -3 -6 -3 12 16 11 7 -32 2 1 69 4 59 5 42 -7 24 -20 -30 25 -22 -3 -7 -27 -13 25 16 34 17 30 0 8 -4 -27 -3 -2 -20 10 6 61 20 7 71 -16 1 9 -15 0 5 -2 -36 -32 -30 4 14 -19 -22 -3 -25 -9 3 -14 4 -25 -6 -13 1 3 -33 -38 17 16 -4 4 12 -28 22 -42 -2 -22 22 -39 -11 9 32 70 46 -24 -14 -21 -3 81 49 -25 48 -5 -6 45 21 6 -20 -8 69 55 66 17 33 -8 -68 20 22 13 61 -1 7 -14 56 121 -36 19 68 86 47 -17 36 -16 17 -2 -68 50 42 -34 3 27 23 31 29 11 68 -10 -25 -27 -29 -38 -2 34 -90 3 46 -5 12 -11 127 83 -54 -62 2 58 11 -10 -9 12 -52 47 58 -35 60 52 27 30 20 32 -47 -9 67 38 -16 63 31 15 -45 4 1 20 -10 -7 -18 32 53 9 2 27 -19 -18 -38 -24 -50 -23 -4 -53 3 17 -35 -68 -59 41 30 -23 -29 52 8 26 47 -22 -9 62 11 -38 -29 -29 57 12 -75 4 -46 -36 13 22 47 25 8 -40 27 1 44 -63 18 14 13 -16 14 -29 18 -14 -4 -16 31 -67 0 -61 -56 28 -23 -4 29 10 -9 13 -26 44 3 37 10 49 -18 46 26 -9 16 37 60 24 46 34 -19 -37 2 -18 4 -3 -6 -26 -19 -17 0 0 -4 17 0 8 11 -37 -25 1 26 6 23 -25 -19 12 26 -4 7 -4 23 3 -6 5 -7 -1 17 -12 -5 26 23 14 13 -2 -28 -21 30 -29 18 -40 31 1 0 -12 -30 22 10 17 -29 -8 -10 -42 49 16 18 33 -3 0 -20 0 -54 -70 -10 21 -4 -9 -21 -4 -13 -18 60 12 -41 -4 51 -10 18 -29 -56 -13 -5 -10 -13 47 -5 -30 -67 -27 23 30 41 10 48 -20 51 57 3 98 88 2 37 -81 -12 26 -28 -67 16 5 -3 59 6 4 74 -12 28 4 28 38 20 30 8 24 -35 32 3 33 2 -62 46 19 -28 -50 65 -2 50 -38 27 5 -36 80 63 10 47 -32 -50 21 15 72 -31 51 0 -40 -23 29 18 -47 42 24 -41 36 -3 30 -5 31 -60 28 16 14 -44 87 -28 41 51 26 -13 41 -45 -26 12 -7 85 21 -16 8 40 27 59 78 0 -31 27 18 -82 88 -37 3 5 -8 110 -17 45 -17 35 -53 -17 -11 -56 30 -59 -15 36 -2 21 -25 -46 -25 -57 6 79 119 60 40 -43 21 -56 -20 -53 -30 11 -13 29 -8 -21 -26 -22 -52 9 -53 32 -49 7 11 13 6 52 6 -22 -38 32 1 75 32 48 21 22 -38 23 25 23 -75 -73 -73 26 27 -10 -46 -3 -6 -69 -77 -13 -5 86 14 -64 11 15 22 10 -29 -2 -4 -19 -24 -26 8 -27 -1 24 14 30 -12 30 -13 5 -1 -8 14 -4 20 1 -38 43 26 -14 1 8 4 -16 -12 31 42 -13 -21 -26 -30 2 -11 24 -39 14 -15 -23 -25 19 -39 -2 27 21 -17 4 14 42 25 7 -9 10 -1 10 -1 16 -17 -3 -3 -46 -12 20 -13 -27 0 -32 7 33 -33 -12 -9 12 -28 26 -24 8 -5 26 15 20 -23 23 45 19 9 17 37 -22 43 -14 9 23 -41 -15 -46 43 82 30 -19 64 -55 87 11 32 -54 -14 31 -6 69 -14 31 43 21 20 -128 -14 -55 29 -23 -35 -32 15 90 -22 -6 -63 81 -24 6 2 67 8 -17 0 -15 28 -15 -23 -52 73 -27 11 58 36 -29 -51 67 -4 24 -10 69 15 36 -44 45 13 72 4 32 12 38 46 7 19 44 32 63 10 -8 53 29 39 72 4 -38 14 -54 -13 -46 9 36 39 15 85 0 -47 -37 23 -32 -87 -26 16 105 -30 -33 -11 2 15 40 92 -25 49 60 42 -33 -17 10 42 -6 79 -33 -37 70 -36 43 38 -14 -3 25 21 5 16 1 -25 57 73 -8 4 -34 -5 28 -2 9 -1 8 -10 -65 -13 58 -7 -11 17 24 31 10 55 42 52 -62 -80 22 3 40 9 -4 35 -24 8 34 -74 13 48 -8 34 -45 -47 28 0 62 57 -28 28 64 -50 33 -21 -14 -55 25 -24 2 7 9 10 6 -27 -33 -4 -39 48 22 21 -34 51 -33 21 8 4 -3 1 -33 4 -3 -12 0 -11 9 63 -7 -19 1 16 12 -23 6 -2 0 7 2 14 -28 -17 15 5 -7 13 -16 -40 -17 0 23 30 8 7 -15 -4 -10 -11 -6 -14 6 5 8 -28 9 5 -31 10 -23 -21 0 44 0 32 -4 20 8 -26 -10 21 -11 -12 -31 -8 -10 -10 23 -19 35 21 -12 3 -35 31 0 -4 31 -3 -8 29 -49 15 -73 9 46 15 -24 -4 -7 17 -24 18 -44 -55 -10 -51 41 23 17 44 49 12 -12 25 -14 -33 -26 20 1 26 -54 -32 79 6 2 49 110 115 -50 -5 -36 -25 47 62 -26 28 33 40 -85 29 30 -12 -9 81 -39 -16 -5 -28 49 -34 -31 -52 29 -66 64 -6 10 -25 66 -3 -54 -23 95 20 -2 21 1 -2 -31 -13 63 -71 -31 -13 29 92 48 64 106 76 -18 -14 4 -33 36 48 -17 21 1 -18 26 1 79 28 0 80 -57 40 -7 -12 -71 19 55 -13 -20 -12 -15 12 -54 8 37 51 32 17 26 18 45 68 12 6 -4 -22 -82 34 30 3 -19 -81 13 -25 -22 -17 23 -37 0 -42 -11 9 -16 25 -16 10 25 -27 28 12 57 8 -32 11 46 11 55 2 -104 40 15 11 12 7 -25 -6 -1 24 32 -43 -19 -13 42 35 -33 -6 6 22 -24 99 -34 18 12 -31 -27 -18 -30 -9 -13 16 12 -23 -45 -17 8 -18 5 11 17 4 4 -18 9 33 -1 38 12 -19 -4 -26 -18 22 10 -12 -4 21 14 -18 8 -6 -67 17 -2 -1 14 -23 33 -21 2 4 -11 88 4 55 3 3 6 -22 16 57 2 -1 -2 -36 -25 -17 -23 -9 10 -16 -21 4 -3 -28 -30 40 -3 -18 0 10 6 -2 -6 30 -18 -21 25 47 3 6 2 18 8 1 31 51 17 -10 45 12 31 -20 -19 -11 78 13 23 3 47 44 -23 -53 12 26 -19 30 -59 -41 3 70 -2 3 50 -25 31 9 -14 7 -1 62 24 -45 -24 -27 51 -30 73 54 -10 1 -63 -40 50 -22 -38 49 -20 19 -36 2 -46 44 17 46 -33 28 67 6 -47 10 7 28 -38 -93 6 -15 -9 -18 6 59 87 68 -42 68 -26 2 -19 31 -42 31 12 28 9 19 -1 -27 9 25 -69 1 61 56 -21 -3 -12 75 62 51 -31 -71 28 -13 18 42 39 12 -19 67 43 25 33 33 58 9 37 62 -34 42 -32 -35 -83 46 60 24 45 -36 28 -41 -71 4 -75 28 57 4 -23 39 -104 -30 52 -21 -78 16 51 -19 39 -54 -44 18 12 26 -2 37 -41 11 -22 -43 -19 73 -24 14 13 -15 56 -64 -43 -6 31 84 56 -46 -13 -12 -35 46 -47 -82 36 -47 14 5 44 77 56 23 24 -13 -34 97 -30 54 2 43 30 -36 -48 -38 -66 18 31 7 86 2 33 -3 2 -8 -44 -1 -49 17 24 27 -28 -25 -11 -18 43 -96 82 19 -21 37 -27 23 38 1 14 -1 27 6 20 42 -50 3 24 -34 8 -7 -92 -26 3 28 17 27 -18 -37 39 29 -15 33 -23 7 23 56 18 -25 12 -37 -7 -17 -15 4 -15 70 17 -21 32 -16 23 9 1 1 -31 25 24 79 -4 7 -1 -37 23 7 3 23 45 22 8 -34 4 -12 -20 57 30 -30 -49 32 -52 -11 74 -76 10 1 30 -22 -25 30 47 -30 -1 20 -34 -8 -54 28 -45 -11 7 -24 17 -29 26 15 -84 -61 3 -67 -126 26 -126 23 12 17 16 -97 0 -42 21 -12 93 42 71 101 46 -58 57 57 -36 48 85 1 59 3 12 25 -85 24 -127 20 -11 -39 9 12 -62 -19 27 -127 21 -50 -10 26 94 -4 -6 39 17 30 -26 -57 32 -90 37 83 -124 29 -7 36 34 55 124 -7 -1 39 -58 -66 -84 -112 34 -37 47 10 6 77 63 113 -90 19 -32 15 -31 59 -59 -60 -33 34 -15 60 -32 6 -17 54 40 -43 5 39 71 -10 37 -15 -99 -114 -76 -39 -23 53 29 -63 -91 -18 -40 -24 33 -70 -78 1 -19 -37 13 -36 -29 -65 29 -86 3 68 -7 -54 -17 76 46 -19 17 -33 50 25 -47 15 -35 -23 42 -86 -39 -62 15 47 15 -71 17 -32 2 -9 21 17 -8 44 2 13 -19 -8 11 -48 17 -57 -11 44 14 4 21 33 -4 13 17 -18 -22 -72 15 -21 21 -5 -30 -23 -23 28 62 -17 4 23 -10 40 22 -50 -8 24 18 24 -1 3 -10 -24 10 11 12 -99 55 67 -13 -14 -50 -26 66 16 -4 -36 -76 -5 -4 -13 -60 4 21 5 -17 55 1 0 25 6 17 -3 21 -4 -23 10 1 10 -19 26 31 11 60 -4 19 -21 -37 16 -7 17 -9 -14 0 -4 79 -45 -73 84 -34 99 -35 -83 40 20 7 -25 -83 -40 44 0 83 89 26 54 -55 26 -54 -90 -82 13 -21 -20 68 12 54 -93 50 -2 -35 -19 -26 -72 -10 -7 4 -53 -87 -5 -69 5 -6 -40 51 92 -89 41 42 93 -7 66 69 46 79 -21 5 5 -76 -28 -64 -11 -58 -47 6 48 22 -32 -1 -105 5 22 37 -1 58 -27 -40 7 -34 -17 15 -20 -12 -57 -11 -57 -23 -19 59 40 30 20 48 3 28 32 -49 29 82 -68 -40 -2 -9 65 42 -51 -12 -15 -75 -13 26 11 -21 -17 20 -4 17 -20 21 4 -35 14 52 -6 116 72 -45 -33 41 26 28 -37 44 8 0 -47 3 -42 -22 16 -13 -42 -23 24 -38 -47 -24 -32 -28 -42 -24 6 28 19 13 -19 -26 43 -26 42 -23 37 1 -24 13 2 50 -43 -10 55 -9 16 20 -35 -3 48 -6 -12 -40 -50 -7 -2 9 4 -6 37 40 3 0 15 13 -1 -3 -65 -33 -6 -5 -31 -28 -2 24 12 -3 2 -8 -31 20 -23 40 21 13 56 5 -4 -7 1 45 1 16 -8 20 -30 -46 51 -17 30 8 -40 -22 24 -10 8 25 -2 65 -7 4 -18 10 -30 -15 13 -22 -22 31 -53 -6 -25 17 -25 12 0 -3 39 -25 -33 -5 -23 34 -71 7 14 -8 72 -9 -8 -27 19 -11 8 -2 23 48 7 -3 47 11 -8 52 -72 10 -13 60 -28 -21 25 -53 63 60 -1 15 -22 -3 109 3 -50 -52 -7 61 -5 48 3 42 21 -73 45 2 -46 -44 24 -12 -1 5 -6 -21 2 -43 -31 -35 -19 -25 -36 55 -60 5 -11 43 0 -29 -19 1 -1 50 35 -112 -25 -17 -38 -12 94 -27 -109 26 -29 23 -49 1 -77 28 -3 9 5 -43 38 -39 58 41 -4 -47 125 0 56 -35 53 -4 -6 35 -16 4 -52 -61 -50 21 74 -109 -21 -80 -2 -94 20 33 18 17 75 4 -41 -2 6 -2 -26 -8 26 32 -91 -8 2 7 8 -53 -50 -38 -104 12 -18 -6 -106 47 21 -10 28 51 -27 127 0 -4 -14 42 -22 -70 28 -125 13 17 2 37 8 13 1 20 -16 -26 51 -51 71 -60 -42 30 8 8 -63 -4 -92 67 -18 -9 -17 -44 -40 -16 -11 -9 36 -1 45 -40 54 18 21 -5 -20 -59 21 15 -13 37 9 -32 1 -32 24 -36 -10 35 21 -20 -39 -17 49 -20 -39 39 -24 -49 -14 -10 -16 10 -3 -6 -4 -2 -38 16 -23 -43 -10 18 53 29 4 11 34 -7 44 86 -26 34 -7 12 74 6 -16 -4 -11 -17 10 22 11 -5 -7 3 -24 -1 -6 -54 24 22 -33 40 60 25 -10 58 -12 14 -26 2 -71 10 9 1 -21 9 21 -36 12 -14 -29 -2 20 18 -40 16 -4 -29 -3 10 -27 3 11 58 38 21 -25 -19 0 -49 -12 -19 -48 -47 21 -47 -60 -76 51 32 15 0 -69 -38 93 7 4 -24 -19 5 30 33 -45 16 32 -26 -75 -38 -40 -13 31 8 3 -2 36 48 84 -66 -75 18 11 -3 -20 43 31 -24 29 -64 67 0 -57 -43 22 -50 11 -38 -127 43 7 -22 53 11 -7 -22 -27 -40 -53 -74 -59 -62 -49 -23 -20 -27 -29 -36 26 44 20 -23 -41 -5 24 -7 -62 56 -32 36 -61 19 14 -3 81 -23 26 -13 -43 43 27 33 20 30 30 -72 -25 -1 -5 -32 71 -23 17 14 8 -4 -5 -35 13 4 27 -38 75 -40 -44 25 8 -40 17 -14 -12 -13 86 -48 -39 -36 16 -47 -36 -4 -8 -7 -49 -13 -11 -46 -67 -17 -79 29 -29 40 43 -3 -16 13 -48 23 -57 -23 62 -33 -25 3 59 -13 -41 5 -55 -8 12 3 -70 -64 -65 -9 18 -48 -26 41 22 -14 20 -24 -46 47 -15 51 -66 -31 -7 -39 67 10 8 8 4 -15 -51 37 17 32 -40 -12 -24 -2 26 28 31 11 -8 2 8 -6 17 26 38 17 -23 5 -23 17 5 -59 -5 4 0 -17 18 28 23 37 -13 -32 -28 5 26 -7 46 -51 -3 2 -2 -27 15 15 -55 -4 -5 8 8 -37 9 0 -13 18 46 43 1 21 -5 19 17 -10 -35 -55 -17 13 18 17 -19 20 15 2 17 11 -8 -34 9 -36 56 -18 8 -8 30 10 20 3 28 -13 18 39 -19 -1 15 -49 63 31 -21 28 74 -7 12 23 60 -40 -11 -25 -29 -10 2 37 -13 11 15 -39 -22 17 -3 30 -2 19 -9 -57 40 -7 -9 49 39 42 66 126 26 -5 -26 45 67 20 35 -48 43 -28 -75 71 47 28 -2 92 -32 27 -8 91 2 30 -85 51 -14 33 -72 11 7 47 -4 -16 -23 50 26 -19 -42 -7 79 38 50 18 99 -7 -5 74 -5 60 10 32 70 29 34 18 20 35 7 17 46 -32 64 35 13 -56 -19 26 2 23 22 -52 -5 -2 56 -5 -26 4 2 17 23 -34 -67 48 22 -51 40 6 -15 -12 26 -10 -41 23 -40 -26 29 32 -38 -18 -11 75 -8 -11 -35 -19 66 16 -14 -63 -21 -7 -50 14 -16 15 -37 22 28 -37 19 79 -9 -69 -24 -39 -4 1 69 -4 -10 18 -10 22 -1 6 2 40 -2 -21 7 -8 -23 -11 -5 -27 -11 100 47 -15 54 -5 53 9 -25 -46 -25 -20 -42 11 -4 35 -7 7 16 -9 -30 21 12 -32 -19 -37 46 17 27 2 14 71 -30 45 63 -35 -18 -13 11 34 20 4 -3 -24 44 -19 -10 45 21 -26 34 -7 -6 -24 16 26 -3 22 -6 -22 8 5 -43 -48 13 -28 -30 1 13 -14 -2 -47 -21 40 7 4 2 5 40 -16 29 -17 6 20 14 35 21 -44 -13 -3 -6 -1 19 -38 12 -5 29 30 9 -18 41 31 -53 56 26 25 -12 -13 44 16 -51 -32 43 -5 -35 59 -16 -3 32 38 -12 -25 47 83 -7 23 67 14 -60 30 39 84 46 -68 63 12 29 65 -12 89 40 -24 76 -89 26 54 34 3 -3 44 19 -17 103 -31 -62 33 14 -17 27 95 37 -23 34 37 2 -6 -2 -25 8 -28 15 6 27 82 -43 -15 119 43 -37 37 -69 2 59 44 -1 66 3 63 12 50 48 15 -70 15 -14 -20 49 28 11 -3 -42 -18 7 27 31 45 -49 58 -30 61 20 -49 -15 -16 81 24 90 -15 -21 -110 19 -44 61 48 50 52 46 -14 -10 -11 30 -42 38 -1 -30 0 21 -2 -13 -48 -39 0 -127 -31 -14 -69 27 -76 -52 -66 -51 40 -5 -1 45 0 -3 28 -11 -7 8 -22 -29 -42 20 29 -35 37 25 21 -9 -12 37 -10 57 -31 -73 -36 11 -20 -29 -32 -60 47 -43 23 -56 42 50 -52 -4 11 1 -20 -11 -103 -12 16 78 -42 25 3 10 -31 54 -16 -21 -18 32 -11 -9 -53 15 6 13 -28 20 12 22 32 9 26 39 16 39 46 24 65 5 -16 37 -10 -36 10 -28 -27 28 -6 -27 -47 1 -66 -24 9 8 46 -32 -46 9 26 -32 -50 -2 -14 -8 5 38 34 -17 -29 -46 -33 36 18 -39 1 -25 -1 -15 -10 -19 16 25 -5 -12 -30 -13 -25 44 20 14 5 9 26 7 -8 -30 -4 24 -15 -22 4 31 38 65 3 -28 40 -1 -14 37 -51 -12 -48 -18 13 54 -49 -13 15 -7 -39 21 39 -3 -114 61 -22 34 41 6 -3 -15 -17 -45 81 32 11 2 -27 53 -28 3 49 -7 -22 32 -11 69 -2 38 54 15 59 -17 10 -13 13 -32 -47 -19 72 5 24 50 18 9 37 7 -10 9 -17 17 47 7 106 7 7 -41 -42 41 54 -5 -3 1 -8 -16 39 30 0 20 -1 18 -10 40 19 26 -52 -19 -49 53 5 16 69 -3 -72 -57 100 -80 38 -9 24 38 28 -51 9 -5 15 10 -15 67 -11 25 -32 47 4 -2 22 14 11 -3 -29 -52 -1 14 -13 4 17 7 -17 1 9 18 2 -64 -26 25 -15 6 -52 -24 7 -29 -16 -7 96 -31 48 21 3 1 13 0 -19 37 -90 27 42 25 -28 24 62 13 14 3 -10 -12 23 16 2 -2 -33 -36 -32 77 -47 14 -4 -34 -13 64 12 22 7 17 -37 2 17 -1 0 -13 34 11 6 -39 -5 38 -32 27 -16 10 10 20 15 -7 22 -14 11 -25 -11 57 32 5 -5 -22 42 -3 34 4 -16 28 -51 49 -4 8 -19 -23 -27 -35 -5 14 14 73 2 9 9 -21 -1 13 12 7 3 7 33 -16 -8 -12 -12 -16 16 -7 20 3 14 -22 -36 7 16 -19 -3 20 -24 10 -26 -33 30 25 -4 34 -25 35 -37 16 49 18 4 5 3 -31 14 -54 -9 19 -45 88 15 1 -3 19 -22 24 -74 -33 -42 21 -9 -84 -23 19 23 28 41 75 7 -48 -25 -19 3 32 37 19 5 69 25 33 101 125 35 64 2 13 -23 -79 52 -126 0 35 -119 37 27 -4 -3 -2 -44 88 87 33 -17 -41 2 25 -21 -12 5 -1 -31 -38 -35 -52 72 119 -2 25 2 80 45 -7 -48 37 102 -4 35 47 9 41 -29 33 12 -128 -18 46 -11 10 25 -61 29 87 -84 -52 -54 77 29 64 117 -8 6 39 10 1 37 -119 45 11 -12 -21 -34 -17 25 -6 -1 26 -23 73 9 36 73 -76 -94 -17 29 -59 60 118 -13 13 -4 -36 -2 11 -37 -27 20 4 54 -37 -47 -10 -22 -10 23 13 6 8 20 3 18 3 -27 61 -28 47 27 24 25 -5 -61 39 -27 -23 -27 84 -84 64 -115 -9 49 14 -26 -16 -25 74 126 56 0 70 -37 4 87 -11 -29 -29 -61 6 -16 54 -33 74 14 16 54 -28 31 -8 -2 -13 -12 7 -21 5 25 -6 -15 11 -60 -11 55 41 69 -7 -25 28 -27 38 55 19 18 -27 -72 74 -27 61 -22 12 36 -11 23 -45 -19 6 18 16 17 27 20 37 28 -40 -4 58 15 -19 106 13 -14 -9 53 -49 13 42 -23 19 -8 12 14 -87 9 6 -10 1 -20 3 19 11 -8 12 32 24 -5 -6 -4 26 -26 -11 66 10 -36 6 13 8 34 35 35 0 -11 -45 115 16 -72 36 -88 53 -14 -12 -3 -51 20 42 44 -38 17 41 -49 43 1 -6 -24 50 -49 5 -69 37 -17 13 80 36 -16 -2 30 17 -21 -26 -35 -12 29 -26 -50 97 18 -27 48 -23 -38 39 11 -5 49 -18 10 -25 -7 12 -45 -20 -21 8 -24 -8 69 4 -3 -57 73 7 5 7 -13 -29 5 -31 -14 10 -1 22 6 101 70 -38 104 1 14 13 -72 -6 -21 -16 -23 20 -8 3 -23 41 50 60 -45 -15 5 -17 -47 21 -22 -38 -6 17 -54 -52 -5 2 -11 24 -76 36 16 -90 32 -39 23 -10 21 -11 22 27 -5 28 -53 4 -4 -58 3 30 23 9 10 -12 11 -25 -30 -59 3 43 -51 33 -28 -14 -5 -7 -6 36 -27 5 -9 61 11 -37 -7 34 18 -38 24 41 -5 22 59 -15 -16 -42 -12 38 69 -12 48 -2 -17 9 38 12 17 -10 22 -4 -34 -25 -31 0 -9 -7 1 -18 6 -23 -8 28 -22 45 -26 20 0 -16 8 26 -13 22 11 -10 21 43 2 13 18 48 -2 27 19 -2 13 20 25 30 -1 15 7 12 25 -27 -15 -20 -25 -9 25 16 7 -12 -1 -30 38 28 -8 16 -5 3 12 55 24 -8 -24 -21 -15 34 -2 -11 39 19 1 -59 26 17 11 14 -15 4 -30 15 37 18 7 27 -29 2 11 11 11 -14 55 0 -48 -41 3 -3 10 -51 6 54 10 -5 25 -20 -74 -7 -10 8 -19 -33 2 -24 35 -47 -13 -10 97 -31 -126 -66 -6 68 36 -20 -42 -22 31 43 -27 43 -26 5 -67 23 32 61 -23 -60 14 24 48 30 -15 14 -3 30 78 38 -84 3 25 23 2 -59 53 -25 52 12 -49 -125 2 -57 -47 8 22 -17 11 6 44 21 -78 7 12 47 111 -87 38 24 19 95 -45 41 -16 -61 59 50 -26 29 46 -12 59 -26 -3 -3 27 18 -42 53 -40 -2 -52 -25 17 45 -60 -28 12 -16 42 37 -18 25 10 -57 -4 -86 -5 102 -2 61 26 -21 -79 -4 -3 -48 58 4 -47 17 -69 -33 -69 -50 11 50 -44 5 51 27 2 38 -105 -22 16 -8 34 -59 67 2 7 15 17 29 -14 -6 -4 -19 25 25 23 3 -42 -25 -26 -16 -55 32 17 47 14 26 14 12 69 -31 58 69 34 -33 25 2 17 17 -15 47 66 1 -6 -25 -46 -20 16 19 41 22 1 13 22 6 -13 -10 14 17 -4 -15 -16 5 10 -11 23 16 -4 14 -13 20 8 14 35 25 32 8 -29 26 -42 14 33 9 57 14 -16 -43 -29 2 -29 13 18 48 -51 16 17 -3 5 -33 22 -26 -24 -7 3 -3 -17 -66 7 -15 -15 -24 24 -22 -15 -10 21 -13 34 -10 -36 -24 -48 45 23 18 36 30 -2 18 -11 -7 23 -33 26 24 -26 12 2 30 -6 37 61 21 17 -8 -5 36 -55 56 -4 87 22 42 -2 31 -2 3 -38 70 9 29 -30 34 -60 25 3 22 -10 -56 -91 -14 -15 -9 64 35 -7 -58 35 -26 -37 -42 55 12 1 64 -80 79 4 -33 22 31 -16 35 38 -14 1 19 81 10 7 -41 -27 -24 -14 -60 26 5 -4 107 -1 16 98 17 8 -22 43 -26 -11 90 51 21 -48 -71 24 -26 61 11 74 53 -11 51 20 -71 -1 -2 20 -6 -16 -35 -25 62 14 1 62 89 27 53 9 58 -30 3 -9 -13 -12 -13 82 -29 -16 -34 21 37 -69 26 -21 -95 18 -53 1 56 74 -17 25 -6 -58 -14 -46 24 -56 2 -13 64 27 -18 -18 -42 -3 -55 16 -47 10 -6 92 -4 38 35 14 3 -55 10 38 -36 -99 57 -70 23 -58 3 -5 11 -54 24 41 5 29 10 41 31 44 6 75 90 -42 3 16 -2 -59 54 -3 -1 -38 12 -45 -25 18 7 -9 -11 17 26 23 -8 -12 -19 -4 -18 -21 6 -2 -3 20 40 -45 27 -7 -3 -10 -38 -9 12 -3 -7 -10 -34 -13 7 -36 55 -8 -11 2 1 -8 -22 -2 10 -3 -3 5 25 3 -37 8 -35 -17 10 17 6 -2 2 20 37 -8 -2 0 21 13 -42 15 -11 -20 20 0 1 -23 -15 6 4 -9 31 -16 3 -20 9 4 25 2 -4 -45 8 -17 -15 -5 26 28 71 63 25 16 23 8 -48 43 -20 -67 65 40 -16 94 95 -11 -1 -32 54 -6 14 12 -2 12 11 -10 17 17 16 3 24 78 31 34 8 8 75 27 -61 48 63 20 -52 28 -3 10 -12 26 59 -51 29 65 -20 102 79 -56 -9 121 -16 21 57 65 13 -65 9 -28 27 -101 -1 1 -22 -2 82 14 5 55 14 0 -89 -43 74 106 35 71 36 54 74 -25 26 32 -11 -25 -40 -15 46 -29 62 -127 -27 17 -1 -52 -8 -58 67 -34 -33 41 33 0 47 -47 -5 39 47 -33 25 13 9 0 -6 -37 18 18 -3 28 12 74 13 71 -15 56 -67 3 97 -3 5 -66 -46 72 51 111 -92 -101 -64 -40 86 42 67 -37 34 9 -8 35 -33 -34 -56 43 84 -31 -33 23 -11 99 19 44 95 3 -40 -106 -42 -25 -36 19 -27 -21 -58 12 94 -5 -49 98 -127 -66 -115 -127 -8 38 45 31 -110 22 3 -7 -17 42 33 21 69 11 10 -20 46 10 -24 62 -8 -10 -18 -6 33 2 38 18 20 18 -37 38 -19 25 36 -1 3 -28 38 27 -31 -32 69 3 38 67 16 -36 22 23 -32 4 65 -25 -13 -2 -32 52 -11 -4 24 23 -26 -79 -20 48 14 45 -8 4 -47 -37 -12 10 -4 -30 25 0 -7 -12 4 34 -36 31 7 -37 21 -66 -21 13 8 34 7 -11 43 31 8 18 -22 -31 56 3 37 20 71 13 23 36 52 79 40 5 31 26 10 83 -5 -14 7 6 -7 14 -7 46 88 29 48 -36 54 8 -6 -3 8 13 37 18 33 43 40 13 76 32 -44 -13 -8 22 -15 24 -3 3 20 39 82 52 26 36 37 -14 12 60 32 -12 2 44 -28 -6 35 84 21 45 -53 -46 32 33 19 79 18 -19 8 -8 24 61 6 5 33 40 27 21 22 -35 120 108 24 -30 22 23 55 34 -3 9 -5 -4 21 4 -13 -6 8 22 1 33 26 2 34 12 15 12 60 -6 22 -22 19 -8 78 109 -56 45 -34 42 1 -14 46 -39 56 22 -52 -14 -35 27 4 22 -1 -10 -31 13 -34 25 -2 42 -7 -40 -5 20 -7 54 26 9 55 48 -70 -4 -15 -31 -19 72 -34 8 9 70 -15 -3 91 4 58 -28 45 -12 -42 -2 17 -37 -11 -9 43 10 5 20 -8 10 -5 -52 -16 38 47 -27 -2 -3 -3 -1 11 33 25 32 41 -61 39 18 -5 -36 9 -16 -23 11 -7 4 -41 -14 -5 4 34 -19 -20 -7 51 -16 5 46 -46 4 20 1 -1 -42 -3 14 6 -38 30 -11 1 -2 -6 22 3 -1 16 -17 -14 -1 -8 21 5 68 -10 15 -10 -1 -33 -8 -9 -8 -4 -13 9 6 1 -9 -4 0 2 49 -7 7 5 -41 -10 23 -3 31 18 4 -9 13 6 -20 3 -16 22 20 10 65 0 26 -36 -34 108 -40 -9 -1 18 -12 9 -41 -5 61 31 -56 -5 -55 -7 3 -31 -3 2 -36 31 -2 39 -47 -58 -16 55 65 21 -44 -90 -17 -11 51 28 26 -29 -16 -60 17 -115 4 17 41 10 -24 12 43 -27 -31 20 -54 -35 109 -65 19 13 25 -28 -6 26 13 0 37 -21 29 28 -46 10 21 -54 50 21 -24 -55 -35 -11 38 -42 52 -17 -2 56 4 -49 -7 5 -11 -22 -61 -34 -10 -39 -47 -54 -18 14 -7 -17 -48 -107 -28 -17 22 -44 -10 -10 -44 13 17 58 -1 -27 57 22 -37 -58 -21 -14 47 -32 -15 13 1 -4 0 16 -10 -8 75 -43 36 -49 48 -53 -5 55 -31 -36 15 45 65 3 6 21 46 -16 79 -21 20 21 0 40 48 -22 35 24 32 20 45 -19 28 1 10 -39 32 9 -74 42 2 -13 13 -25 22 38 11 12 -20 25 -13 -5 -46 7 -25 21 53 -19 0 14 45 15 -6 28 -15 -19 18 -1 -47 -2 17 24 19 23 12 -12 12 -3 -21 -38 19 -18 34 26 -20 69 -20 -18 -3 -11 9 -35 -31 26 58 -31 -11 18 -8 26 8 -42 1 -16 19 -52 31 0 -21 -10 -3 -17 34 -9 -12 3 26 -13 20 0 -54 -39 6 0 5 4 -3 -12 -19 -42 17 -26 15 23 -12 1 -31 21 23 -32 -18 -5 -4 -26 29 -9 20 -26 26 24 57 31 -31 -21 35 -11 41 66 -2 45 -8 36 66 56 -72 13 -38 85 -81 125 11 24 62 27 13 39 43 127 63 -56 -48 87 -21 1 16 -4 21 9 77 12 -8 52 108 38 110 78 -109 27 -20 -22 34 1 8 86 12 17 24 -2 112 -5 50 42 65 -35 -10 -37 -70 -29 -10 -22 65 -11 -4 -19 126 28 -60 120 37 17 75 49 24 37 29 15 25 -19 49 30 70 13 34 -52 0 -13 35 -42 -15 113 99 53 67 69 -2 2 54 -28 -62 37 8 16 24 -12 -88 -19 15 -32 35 95 46 50 -11 -22 -19 42 -3 91 17 33 52 60 -6 -16 -13 -37 -16 28 123 -25 63 29 -11 1 -33 8 -15 3 68 65 -69 89 56 -47 -66 54 -23 18 45 -9 -30 61 -31 12 -2 -89 -87 -4 8 67 -6 18 14 27 -4 24 43 -9 -61 -51 -36 -61 29 22 -16 11 -14 44 -22 -25 -34 -13 23 -30 3 32 4 16 -90 -1 9 -2 -27 -5 -14 2 65 22 -15 -49 3 -84 -10 29 8 21 -6 39 -3 -71 -9 -10 -2 -20 -13 -10 6 -1 3 18 15 53 30 -34 -47 14 -32 8 32 19 -44 26 -28 13 0 24 -22 38 7 -6 50 -23 31 21 54 21 2 -9 -16 -13 -37 -18 -25 -44 -55 11 29 -5 36 -48 -1 -23 -6 -26 30 -14 -15 -26 -5 23 -28 16 17 72 -3 -99 -42 14 51 -16 0 9 -6 43 35 60 35 120 -38 38 126 -56 -21 19 25 0 96 17 26 -4 45 -39 30 -38 54 24 -24 36 -67 94 -6 25 -39 31 6 39 -29 23 11 26 84 71 22 -5 -23 31 -32 36 109 -45 48 -32 21 50 30 31 25 43 -13 2 49 12 29 17 41 8 60 9 49 11 -27 -1 -14 27 5 122 -5 -48 -19 13 11 -37 40 88 -29 4 71 2 -40 15 -83 1 62 26 -31 76 14 47 52 34 -40 -11 31 29 44 49 38 -77 46 -22 68 29 81 20 22 65 -36 40 28 -41 -92 6 31 -60 4 -15 -30 -12 90 -30 -18 19 -74 -60 70 19 39 5 -64 3 -32 36 14 -8 4 -10 -48 37 21 6 -68 46 46 0 52 10 -22 40 1 -35 -27 6 -28 1 -19 -49 121 10 -2 8 67 -33 -25 52 -5 36 43 52 20 52 -63 7 41 15 56 -39 15 -30 -53 60 -103 11 49 -52 -13 -44 -21 33 -2 41 -41 53 9 11 -39 24 -1 -16 -49 8 -12 -32 -21 9 -3 -17 -11 27 18 22 -25 43 -9 -31 11 26 -26 -35 7 -49 18 30 13 47 42 30 -13 -6 -12 2 122 -48 5 9 23 26 29 -2 21 4 16 10 -28 0 9 -26 5 -25 -37 -21 23 18 -43 17 -4 30 -17 -43 -45 -32 -13 -27 -16 -8 -2 3 -18 -26 40 -2 11 15 -7 1 3 -6 -43 -17 26 2 -68 -11 53 -63 44 -17 -63 19 -39 3 -28 57 19 -30 14 -54 -54 15 -64 -21 -13 -26 11 -74 -28 15 -20 13 -54 -66 7 21 -10 9 -126 -14 -50 -64 -126 -76 -18 20 21 -29 66 -122 -42 -14 69 35 -25 22 -11 -46 -20 26 -30 -122 11 37 19 -24 116 11 32 -80 25 33 -28 124 -16 22 68 -46 -108 -107 54 19 20 -30 -11 45 -6 43 -11 47 -21 66 -11 -4 -23 -58 -63 10 -43 72 -31 -22 -43 3 -31 21 -11 40 -81 -62 -8 -36 -23 64 -19 -9 25 21 -54 -48 12 -36 3 -68 10 -27 40 -79 -7 -8 55 -36 53 67 -96 78 -52 -32 23 14 28 16 -74 38 116 -33 27 23 45 12 -81 -70 1 -12 34 36 -56 13 34 -67 -2 26 -4 35 33 0 60 -81 36 -14 -27 53 9 -24 16 -25 33 -42 -27 -44 -8 14 21 -41 1 -70 -76 29 35 80 37 6 -37 19 -71 -38 -1 1 42 61 -1 -22 -25 31 -115 -24 32 21 25 -19 17 -6 6 -9 34 4 -43 -38 50 -9 38 -82 -6 9 -42 -55 -21 29 -43 -26 2 -5 26 -2 -2 1 24 3 3 18 -40 -16 -82 -12 53 -55 50 -25 35 32 -56 35 -43 -42 -22 28 -16 29 110 -23 -40 30 24 -50 -15 -41 0 6 15 -26 5 8 -26 -82 21 -1 22 35 -19 30 -16 -16 11 -4 -8 -62 5 -17 -49 -6 25 4 3 4 -3 10 8 9 0 1 1 11 -7 -7 14 6 8 -13 3 5 6 5 -1 -3 4 10 -7 5 36 7 0 24 -16 1 1 8 5 0 0 5 -2 3 -15 -12 -21 2 -11 1 4 -13 7 -21 7 -1 7 10 -7 -5 -3 -6 -14 3 -9 -5 -6 -2 -1 8 1 11 3 11 3 1 -2 2 10 -3 -16 -4 2 3 1 -1 -11 -5 10 -12 -3 -2 -24 9 19 -8 -19 -10 4 -6 1 11 -10 -8 0 -17 5 -16 -22 3 26 -13 8 -1 2 -2 -4 6 1 -3 8 -3 -25 24 -1 -4 23 1 -5 -1 25 -9 -8 12 -8 -19 20 16 -10 -1 5 -1 -17 7 4 -5 5 12 2 18 9 23 -5 9 14 8 14 15 0 6 1 15 -3 -7 9 -6 -22 -11 31 14 8 16 2 -21 3 16 -4 12 2 1 3 13 -14 4 1 -3 4 8 -4 16 1 18 -25 -7 8 -9 -6 -13 -1 0 7 23 0 12 -8 9 -21 12 -1 -10 -13 2 -6 -5 7 4 8 -13 -6 -24 -2 10 -14 12 -9 -4 11 8 2 -12 -2 -6 -5 -4 14 0 2 4 -11 -3 3 -6 17 5 2 1 -6 -22 -7 6 10 0 4 6 12 1 3 -4 -5 -17 -11 -4 11 7 -15 5 -4 8 1 -18 -2 -9 3 3 -5 -6 -10 -8 3 -2 6 3 0 -10 5 -5 14 -12 -2 -2 2 -10 2 26 -7 -4 10 -9 -41 28 14 19 -8 -1 18 -20 4 -2 -6 -21 -15 9 24 -15 15 1 -26 20 32 1 -4 -1 -13 -22 -33 0 23 14 -19 22 3 1 -23 -3 -10 3 -10 1 13 -19 1 -16 -20 1 0 9 -30 -11 -11 -15 34 14 4 16 -16 -4 -14 0 4 7 -15 -2 -12 -14 -33 19 21 -17 0 5 -11 -10 -1 18 36 -26 20 3 11 16 -31 -29 -22 -1 -8 -17 -6 -6 14 17 0 -10 -9 -19 -17 20 5 48 6 12 -5 33 10 -15 -34 -19 20 6 -33 34 -8 72 12 8 20 23 18 -39 -11 -21 16 0 -8 22 32 -38 -2 16 0 7 5 -2 32 5 45 -34 -17 12 -18 -6 -8 -25 -31 16 3 21 36 2 -7 11 2 -15 -16 -4 23 -21 31 18 -15 -7 23 -28 30 -15 1 -13 23 -23 37 -25 -16 5 29 28 -21 -22 -9 -16 -15 -19 -5 -4 3 -5 3 -15 8 7 21 6 -9 29 -31 -1 -5 8 -9 -5 -8 2 -1 -20 12 -2 -5 -18 -18 -11 21 -21 -5 -4 -6 -2 -6 30 -1 -7 -1 4 3 3 5 8 -9 -13 3 25 12 -3 7 -24 9 -16 25 -42 22 -6 -11 19 -5 -10 -5 12 13 -11 19 -24 -18 -12 -28 14 10 2 14 15 14 -30 -11 -17 -6 -14 6 30 -23 -12 -19 -4 25 -10 10 -1 23 8 -6 0 -13 7 -17 30 -7 -2 -27 -14 11 -43 -43 18 19 7 4 -24 -26 13 -2 0 -18 -1 5 -3 9 8 13 -1 -18 30 0 3 2 15 10 -13 -36 2 23 15 -25 4 14 27 -8 -21 6 29 0 -17 -15 3 17 -7 -11 -16 -17 -15 -11 -16 -10 -14 -43 3 2 23 -20 1 23 11 -13 -12 8 -13 -8 -25 -17 3 11 -19 7 12 -3 -12 17 -7 35 -31 9 11 17 -2 -18 48 6 -20 8 -37 -35 -20 -46 -7 -10 13 -28 10 2 26 22 23 33 -13 -19 -5 -27 -29 -43 5 -11 -10 -21 31 9 -6 4 -3 23 -14 31 -32 -86 -43 31 -16 -5 32 -5 4 -4 8 12 -1 -8 -16 17 2 -18 38 -16 18 -67 12 4 -52 -28 0 -13 34 -33 21 -11 24 6 7 -3 1 -17 -52 -20 18 38 -12 -9 -17 -1 -38 -21 13 -37 7 1 -15 -31 -28 1 24 -48 -6 4 -19 22 12 41 -9 -21 -3 16 -30 11 11 13 -30 -16 -6 -9 -18 -13 -19 -4 1 4 -8 -4 -31 9 -14 8 -34 -8 -30 -8 -10 3 -3 -4 -12 -18 34 9 16 13 16 19 -21 -19 -1 -12 -36 -3 32 -7 15 -35 15 10 -10 51 -32 -1 -9 -20 37 -17 -6 20 28 -19 -5 20 -30 -41 -7 -28 -2 22 3 -38 8 33 -24 8 -23 -6 -2 3 6 -11 -13 -5 26 5 -24 -2 1 0 -10 24 27 -28 -21 -1 20 -25 -20 -25 -7 -8 -5 -18 -7 -21 -14 7 -7 -9 -13 -18 2 -22 13 -25 -14 -1 34 14 10 -18 30 -21 -5 19 3 16 18 1 15 8 9 26 7 -15 -5 -5 9 -28 4 -3 0 -17 -17 23 19 16 15 3 14 -17 21 -10 17 30 -9 -14 17 24 21 14 5 9 -31 -3 -2 2 -2 -23 36 3 -13 13 -1 10 24 -7 -18 -31 -32 33 20 -9 -10 23 -6 -33 -9 2 -1 -28 16 25 -16 0 -2 6 25 51 39 0 -62 35 -36 -4 3 -24 -26 -21 -31 -37 12 12 22 2 50 -9 6 -14 -22 4 -7 -28 -16 41 20 -19 -32 -16 12 15 12 -6 -2 0 56 61 -25 10 -26 31 -13 -82 21 13 52 37 44 -5 17 6 29 -19 28 -18 -8 -4 -17 -7 -69 -57 77 -23 -2 6 -13 -11 -8 -32 38 -34 49 -1 11 10 -29 -7 11 -11 -28 -42 27 -28 -20 -4 9 -34 12 9 -5 -9 -11 2 4 9 -2 -34 -4 -23 -8 -19 -3 -26 -2 -4 -12 -3 -11 12 -16 -5 30 1 17 -16 0 -14 -11 -18 -18 2 23 11 -3 8 -5 23 8 -3 4 -13 -9 3 37 -28 -9 -1 -14 7 -16 -14 -6 -5 38 -10 13 0 -9 -24 5 -4 -5 14 -10 47 -34 -27 9 38 -12 26 3 13 -2 5 -4 -13 -25 19 -12 31 45 -16 0 -22 -4 -8 0 -4 12 -5 -11 12 -50 -26 -21 5 13 15 6 12 -24 30 -6 -42 -16 -2 31 6 -18 4 18 0 -14 -13 44 6 31 -44 26 -59 23 -9 -2 5 24 42 0 -35 -2 36 2 53 -14 6 4 -34 -27 -26 12 10 8 12 7 -22 32 4 -9 27 -5 -1 -1 18 -9 -10 -5 39 -11 16 27 13 24 -14 -39 17 16 -41 23 33 -3 9 3 -19 -34 -12 -26 -14 -32 -10 6 -25 22 16 -35 16 16 -16 11 -4 1 -13 -31 8 -21 -13 32 5 -2 -8 -81 48 11 -16 13 -28 20 -49 4 -25 -14 44 -1 28 -10 47 28 -1 14 13 19 9 -55 6 47 19 -1 12 -64 -32 -25 8 0 13 73 22 -14 28 -10 18 1 11 3 -7 76 -17 50 48 21 31 12 6 17 -20 1 -7 -4 18 -51 -21 12 34 2 6 5 -56 60 -30 22 32 -83 -7 34 18 1 19 -57 12 -14 46 -93 27 -26 -16 -42 21 -6 10 9 4 -12 10 1 10 -8 6 28 9 21 -19 -12 14 -9 -20 8 -6 -6 7 -11 -12 14 16 22 -1 -7 1 1 -18 -62 14 8 7 0 -20 -5 -12 20 1 16 -3 -65 -5 -5 22 -19 -1 -4 -26 -7 4 21 -2 27 0 -2 13 -23 29 -2 -56 -5 -5 6 6 -26 -10 -2 -50 23 28 -17 11 8 11 -7 -13 30 72 -27 -4 35 9 24 4 6 -19 37 15 -10 1 -20 -14 -31 -13 17 -11 14 33 8 1 4 -1 32 3 -5 57 10 1 -24 9 14 14 12 -7 12 10 4 -10 45 51 8 -11 -3 -50 30 34 -23 -39 -1 4 -3 34 -15 30 26 -26 0 -24 11 3 19 17 17 -67 0 35 11 17 -13 -11 14 -76 -3 2 -3 29 -11 -8 -19 -19 63 3 -1 18 10 -31 22 51 -9 -13 -19 -21 11 -35 10 30 -45 -30 -33 4 13 4 44 -3 2 -27 -10 30 -15 -18 26 6 -73 -3 -7 -22 -40 20 13 -2 16 21 -25 -55 -13 -55 -15 20 -34 12 26 -7 83 75 48 17 -29 -37 -23 22 -91 -18 -7 12 10 22 28 3 23 28 -22 65 -49 57 -45 58 70 -30 -15 78 27 3 -46 -15 54 15 2 -68 -12 48 -4 -44 24 -10 1 -26 -17 -3 -45 -56 -18 15 -9 -9 -7 -13 -34 -4 -26 28 -49 -56 19 -19 -36 -20 -9 4 97 63 21 -18 -10 70 42 -4 -4 -7 8 15 -7 -16 -9 -2 30 10 -3 10 19 -14 24 -27 19 16 -2 -9 0 4 -10 -21 -3 9 -2 14 14 -23 -63 -9 -29 -1 14 -27 -11 4 9 -8 13 -3 -42 58 -15 35 53 2 -9 -46 -3 14 -14 45 28 13 -33 -9 -26 11 4 -31 6 -5 27 -37 6 -14 -16 46 7 42 -30 -26 -7 5 -14 30 -8 37 21 -18 -1 44 26 31 6 -9 -21 -15 -13 -23 9 -20 13 -80 -12 53 41 75 -13 7 64 59 24 -89 7 -64 -126 99 9 88 118 118 28 -81 114 -12 -38 44 8 14 -126 -111 31 58 -27 101 -49 116 -13 -73 59 61 4 -9 121 -31 -15 -3 34 33 12 13 106 20 -29 110 -105 -118 -50 34 37 127 91 -119 74 -50 -64 26 71 -73 127 -105 7 34 -6 76 69 124 101 -67 -15 -8 127 -81 -117 37 -100 -33 -116 8 11 -58 -69 -5 -27 -27 0 65 -2 91 16 -43 -39 123 -1 126 -72 -127 -13 -33 -118 -4 30 2 5 -127 127 -33 84 -2 89 -10 -101 -44 78 -40 53 -127 -70 127 -28 4 -127 94 -39 -58 17 -64 -45 -109 45 44 -128 122 -93 -28 -128 -3 8 78 127 56 -124 127 127 -118 -44 127 -104 -89 -16 -126 -54 -1 126 96 -43 30 87 77 -120 51 31 -104 48 2 -36 -114 126 40 -42 -10 -38 -25 -2 -58 -24 33 -45 -127 -19 14 -34 22 47 -45 3 -53 24 -20 -14 -128 5 101 93 19 -44 38 41 38 -6 -124 123 49 27 -64 46 13 69 -6 8 85 40 4 44 48 -41 48 55 17 15 -89 59 -20 19 19 50 -34 127 127 47 28 -66 -59 78 -127 44 -1 -16 -73 10 103 -25 -56 -31 -68 -9 -109 -8 7 90 -104 51 -15 35 -125 8 33 67 55 10 85 15 50 -89 -86 20 25 -101 -49 71 42 -51 -45 35 5 -50 11 -15 75 -21 61 -9 73 31 1 -34 124 -50 37 -51 44 -78 -25 2 62 -8 11 85 59 -50 -27 103 -14 -128 18 -52 92 36 122 2 21 -127 68 -82 112 74 -67 -54 -100 -28 25 53 -118 -107 67 36 -81 -125 20 3 83 45 -58 -4 126 -35 -55 91 -108 127 4 -124 67 -54 75 -54 -3 8 118 43 50 76 74 74 91 45 -125 -27 87 -97 39 -34 12 -7 0 -113 -54 127 27 -18 127 -8 25 49 54 -37 127 -82 -121 -66 76 53 121 -59 58 -88 -49 127 -77 71 -93 -57 -127 -37 -127 60 98 80 52 -2 126 18 -45 -43 -126 -55 -56 97 -6 -13 -57 91 64 -69 72 -20 71 6 -117 -100 2 37 73 127 83 -61 28 -95 22 127 -127 124 2 -60 -105 -127 -13 -34 -60 -50 123 32 -8 79 -11 50 117 21 -100 -57 -114 70 -46 -6 4 -125 30 -47 -105 21 44 93 -73 -114 127 -7 127 127 3 -4 -126 -127 -100 27 20 -13 -81 -36 4 -90 -127 -40 44 -9 126 -48 -120 31 -87 127 -10 -55 -85 76 -2 -30 -51 32 -5 0 15 23 9 80 125 50 4 27 -37 -36 22 -51 -25 29 35 127 106 -31 -98 113 -32 7 -125 50 13 93 38 0 66 -78 68 -82 -34 6 -60 -19 -127 14 107 50 -6 11 82 -20 18 11 127 37 51 57 -28 110 -11 -106 33 -92 46 74 -63 82 -56 11 54 -36 49 31 35 32 127 -81 54 97 31 -33 61 -47 -49 -27 13 107 -17 -19 -56 1 45 13 37 3 35 44 63 -37 51 25 41 -126 56 63 54 -5 40 60 -45 -5 -97 -38 -65 89 21 -43 58 50 -87 17 -101 -43 44 43 127 50 75 -128 19 -47 -3 41 93 54 -22 3 12 -5 -108 5 12 -83 -69 -62 63 4 -83 45 -96 16 -106 32 44 -36 25 -63 79 65 -51 -83 32 -87 24 -48 -96 -50 -64 87 -2 13 117 0 -71 58 -2 21 -58 47 29 -123 -44 -126 -30 -115 -123 11 -99 -82 -76 41 13 51 -7 41 103 -1 -60 -34 -93 112 -3 24 -29 -38 90 75 8 9 -63 5 6 2 126 127 56 103 -2 -127 -12 -4 -16 -51 -53 89 48 110 -45 -20 -64 -102 60 -78 -52 48 -121 5 -45 17 13 56 -127 -91 58 46 -71 -1 -88 -31 80 105 30 5 42 -46 -28 11 -4 -55 57 82 -64 11 -5 -2 -14 26 -23 28 -20 -17 -127 45 -12 23 -40 -69 3 -21 19 15 -43 7 -111 125 -125 56 -41 36 7 82 -34 -25 61 -123 75 38 20 3 72 6 67 36 -74 17 -38 11 26 107 9 -21 -17 -52 -67 29 -23 4 -81 -8 22 -1 62 10 60 4 -24 -45 28 25 -33 60 80 -73 -30 -82 49 37 46 23 53 16 127 -33 75 36 -11 -47 -34 57 -7 -61 -49 64 19 -85 -11 18 27 18 13 -29 8 -20 112 10 54 -24 39 29 -15 106 3 -127 92 -38 8 22 -66 54 85 90 -83 41 71 90 -38 -11 -20 36 36 -125 -42 27 -16 9 67 74 -12 33 26 41 0 45 -64 -95 84 116 -109 35 54 125 -47 28 73 63 15 7 -126 -58 -13 74 55 -41 -63 125 -124 36 90 -61 7 -127 104 -108 -92 33 -36 -79 -15 22 -128 4 -79 111 15 -13 4 104 -31 -125 37 -29 57 -45 55 -29 -78 93 31 33 122 -117 -11 -91 -111 -61 -123 -23 40 -38 -76 127 -127 89 -58 78 -85 61 114 126 7 -15 -35 -1 127 52 51 25 51 -126 -58 127 -19 -85 21 19 122 -51 125 24 -127 -128 -125 108 63 -122 87 26 70 -10 41 -46 -80 -60 6 120 73 -75 127 120 -59 -94 -120 59 125 113 -62 -71 69 20 127 67 16 -128 -92 125 -128 -101 -25 -127 44 -75 -109 -80 28 2 -30 -61 4 -50 86 57 -23 -28 45 23 -25 1 9 -18 -127 65 13 32 -72 -107 -28 -93 9 -106 -25 -3 -103 65 -116 111 -84 77 68 -8 -1 -21 -7 27 38 38 -6 -4 -56 -127 -37 83 -98 -1 4 126 48 126 20 -128 -26 -46 3 92 -42 -22 100 68 -31 -3 -44 -103 5 -75 21 6 -16 78 19 18 -110 29 -11 -49 -45 -1 -127 3 -73 -11 127 53 126 28 53 -43 68 -67 -14 -65 24 70 4 2 58 20 -107 -16 -27 38 -32 15 98 -14 -126 -39 -39 -69 -44 -56 90 -26 11 -25 10 -86 -121 74 -71 102 -125 -16 86 -32 -74 81 -65 43 30 1 41 101 39 -97 -82 38 61 7 71 -15 -112 0 -86 75 -127 -46 40 127 104 -79 17 118 122 -68 -69 -12 127 -126 -23 -114 -77 -108 62 40 -47 -42 -102 -86 41 58 -53 -111 -47 -63 127 -41 127 37 116 17 6 -27 -31 -115 -10 112 -34 -123 74 125 36 127 -105 -7 117 53 -59 70 78 -13 111 -103 103 40 -82 127 114 -3 -127 -48 109 -121 -126 -127 -128 83 68 -38 40 -127 37 -24 127 82 49 -127 -113 8 66 117 125 -56 127 -81 84 -21 -86 61 -121 -127 127 26 -82 -121 -112 115 127 -34 127 -66 -18 -78 -60 102 -6 -102 -120 127 -124 -1 36 -126 -121 -28 -103 90 -72 -53 -128 -59 -52 69 -31 95 -128 -78 -126 -45 -32 113 -1 -117 79 127 -126 -119 -68 -58 2 17 123 -88 125 -87 -28 15 126 -58 -127 -13 11 -110 -79 -105 -35 -128 -27 30 -122 38 -26 17 -125 77 -74 91 26 65 -39 -34 -27 25 -62 -66 -58 74 -128 -82 -93 127 -94 -125 -72 -81 71 127 47 -124 28 -128 67 31 -22 44 127 -42 -47 -52 72 -125 -3 47 127 -23 -88 35 46 -29 18 67 -68 125 87 5 127 25 -52 -82 79 87 13 46 -29 -9 -12 -128 42 -38 12 55 -72 127 46 -21 -68 -52 -31 68 -18 -53 120 -34 -22 -45 -77 2 127 -122 -88 -58 -126 30 -5 6 91 23 30 127 8 88 80 -60 -28 10 56 2 123 -37 -34 97 12 -3 44 100 122 60 -10 55 -60 47 -120 -70 8 -122 4 -52 50 27 100 14 29 54 98 -126 -127 -89 -11 -91 80 -66 18 90 -54 -30 37 54 -1 102 3 4 -30 -11 123 -20 118 120 -10 -58 56 6 -50 37 72 127 -1 74 109 -125 -105 -86 -15 -98 63 57 7 22 -55 2 -126 17 -126 66 41 53 24 125 -120 39 33 126 74 40 -125 108 84 85 -16 123 -13 112 -26 -2 -57 127 84 105 -87 125 37 -93 -104 -116 29 -14 124 -57 -86 116 -61 -127 -43 125 43 -127 -126 -29 125 40 90 -105 -12 127 42 -123 71 60 -38 -122 -127 -62 127 -57 125 16 91 125 127 100 -70 -124 -111 -84 124 72 57 -115 42 -57 -4 36 -3 -31 65 50 96 38 -124 82 12 110 111 -24 127 -18 -70 15 -93 -25 -40 51 -3 -95 121 -22 0 13 -40 -10 -32 34 -127 127 10 83 96 7 63 17 98 -77 -65 27 -70 -32 -49 -65 -83 9 -52 100 36 -53 40 -80 -53 126 23 -128 46 -24 -44 -2 35 94 12 45 -40 -91 4 60 -118 12 -69 30 -20 55 -123 9 35 108 9 -27 -127 74 -66 5 -76 -41 -127 -81 -61 25 -46 65 -70 -67 -16 -32 -116 -128 -12 47 -9 6 -35 29 22 43 16 -53 110 -43 -86 -29 -115 -68 118 -93 -7 -20 122 109 -116 -31 -42 -19 -127 44 -59 -28 -120 -128 -52 18 59 81 33 -34 108 -67 43 19 -28 -12 122 -13 106 58 -51 -127 -23 -19 24 8 -15 82 101 32 13 39 -52 -8 78 -128 34 -12 -121 -124 62 111 -52 -106 -102 -29 -37 -32 127 -19 -97 -38 11 -51 -50 -11 -110 -95 0 91 -39 46 -97 127 -80 51 11 -26 -50 119 45 -27 -105 3 -3 -118 -122 -86 -10 -21 -128 19 126 -1 60 -115 -106 -30 -20 -17 -126 54 -126 -112 126 -31 -14 49 126 36 126 14 121 65 90 -126 -55 72 127 52 -125 -75 -125 37 -105 -59 39 -127 123 -128 21 -24 -126 126 127 -17 119 -63 -125 37 53 15 18 37 14 124 -125 -119 120 -81 -119 -25 -125 -73 -15 -22 -127 32 115 -71 73 99 -115 8 127 -128 60 -10 -32 -13 58 -5 -36 -126 48 -22 13 32 93 -79 32 4 127 -74 21 37 -121 -92 67 -114 -71 2 4 -4 54 -52 -63 -18 24 -55 -128 50 -70 67 78 15 -35 -32 -11 -2 -105 -21 -91 106 -22 -83 -87 -13 81 -127 -56 -54 96 57 65 103 -5 13 -100 55 101 -20 -63 -25 -71 -81 -21 -109 -34 24 127 -10 -89 75 -20 38 -111 91 33 25 84 -120 127 -50 -18 -11 -65 -37 -7 37 58 -29 28 -37 45 78 47 -20 -109 82 -25 -40 2 5 -3 95 -60 -57 -62 -26 -63 57 -108 122 42 -99 60 -125 24 8 3 -20 60 -125 -86 6 -105 55 -18 77 -58 122 99 -43 -17 94 35 15 62 -127 24 78 -2 -6 117 -22 40 14 -117 88 -59 127 75 -128 14 19 -9 56 6 -126 -80 87 -124 -104 -1 -100 -8 -127 127 89 -48 -77 -128 -98 18 -128 -60 93 59 40 -41 0 11 -22 123 -84 -80 -100 54 -16 33 110 -61 84 9 62 -39 27 -82 -14 -34 52 101 -52 -78 -127 73 11 -49 102 124 -110 35 -123 -20 -124 49 33 127 -126 -127 124 120 15 90 48 1 126 34 127 104 -61 118 -42 24 -30 117 122 -72 127 45 126 -79 54 125 80 63 -115 -99 -126 25 -85 31 43 58 127 -25 126 21 91 106 -59 -54 111 -80 -33 -125 -79 -5 -1 60 -49 127 118 71 -43 127 47 -43 70 -126 23 33 120 127 -118 -73 -67 -78 127 -117 -122 -1 9 -75 44 -118 -110 11 55 127 54 112 23 -73 -2 -56 109 -19 104 38 8 21 -13 126 113 60 -61 -128 86 -116 86 86 25 37 -127 47 21 6 0 -35 117 64 -21 16 -106 28 95 95 73 -56 83 -53 87 13 99 -89 -50 3 32 -100 -55 -24 -21 41 -117 -42 41 -78 47 -43 127 17 -79 -2 99 -36 -22 20 -124 -128 -83 96 -12 -73 -14 36 -50 54 -23 -62 13 -4 97 -46 -49 12 47 -40 103 127 31 126 118 -101 32 -18 124 -33 -11 -126 -62 69 -125 127 115 -124 69 -61 -38 -123 -45 -80 29 -113 -126 43 -46 -126 -28 126 -1 -16 124 -44 116 127 -44 -40 -10 -117 -52 127 -68 89 114 126 -121 127 27 125 -127 37 127 -117 -77 -47 -54 -61 118 -128 -29 -31 106 -126 -49 107 126 -7 114 -88 -52 -38 -128 -125 -75 -128 -58 -14 -87 -69 -32 -63 99 -66 100 56 -76 -124 127 68 82 -126 28 -50 -50 -92 -22 123 -8 -8 41 -100 -105 126 104 -13 -9 124 -127 127 43 -15 127 -120 67 -81 -60 -123 127 23 126 72 -126 95 -6 125 127 97 74 49 -12 83 53 -61 83 -35 127 74 -35 13 75 -17 127 -113 1 25 52 63 -52 -93 28 117 -6 14 -8 29 114 -15 -97 -24 61 -37 -51 -98 -22 126 68 -85 127 120 -69 -91 75 -75 -111 123 112 -80 -47 -91 -70 69 -106 -124 -1 125 104 -20 -87 9 -73 -23 59 36 64 -123 -127 125 13 -127 -29 -24 -25 55 7 -48 118 73 124 125 13 -48 -6 88 39 -128 -97 -13 -3 72 50 -36 -121 -12 -34 21 -82 78 105 26 -43 -56 -124 23 -26 -64 -4 26 0 -14 -124 22 -2 41 32 -2 64 -81 1 11 23 -50 13 -48 -35 76 60 -66 125 -120 -68 -87 -10 51 -76 22 -20 119 13 -125 -56 -68 -14 64 11 -32 -108 34 -40 36 61 -44 -128 -39 96 0 103 -127 -48 108 49 -88 67 -25 78 73 -106 -66 -127 -125 -57 -100 127 72 -113 111 44 -55 -80 46 -43 -62 20 -48 1 -125 12 12 -27 75 122 -120 -97 -125 10 -76 -127 -114 -78 99 51 92 125 78 -126 11 -126 -33 127 -49 19 -15 57 32 26 -74 64 126 -120 127 35 4 -115 -40 89 -76 -14 12 -6 -102 -127 -5 -15 126 66 -128 4 -7 119 -122 -23 71 -18 50 124 68 76 76 111 -125 -93 12 33 -64 -54 60 125 111 38 -127 -127 127 -97 -118 26 -126 -59 -64 -127 -23 22 -122 -122 -71 -25 52 127 -66 126 -32 90 34 -71 4 -105 127 40 37 2 126 -7 -19 -9 95 -27 -72 23 116 85 -127 -2 40 127 5 -124 103 126 -75 114 -37 40 -2 -84 -28 44 93 -127 -66 58 -49 1 127 45 80 -73 125 79 -19 -84 120 127 83 -128 127 70 -1 -35 -70 -121 -32 74 11 5 45 -125 120 114 120 88 45 44 -15 112 -127 127 35 123 6 21 45 -51 80 81 -107 32 16 -45 127 118 68 -72 90 -42 -2 -73 -85 -65 -5 -59 68 103 -70 69 67 -26 4 48 9 -39 -61 -124 -30 -125 127 -54 7 58 -75 -127 -126 -44 -52 46 -39 59 6 -43 5 -115 65 -3 -107 -39 34 -9 -92 61 13 40 -53 21 -75 -64 32 -15 -23 20 -69 125 -76 77 103 -12 44 0 37 -96 13 127 81 44 76 -1 74 -11 124 30 -99 15 -73 -78 -128 110 77 -127 -72 11 114 -118 -27 -90 -109 20 28 -29 -96 -81 81 -66 -121 73 -3 -42 -89 -93 127 42 38 54 -90 127 -39 -6 -13 -19 -42 -119 124 -128 127 -22 -60 14 121 -19 -22 123 -115 113 -53 56 42 -48 -126 20 -119 55 -38 -101 -21 29 28 46 -126 110 -83 -52 -126 -83 -126 39 -68 -59 -4 -128 41 71 23 -39 111 -45 28 83 -55 25 39 94 -52 127 125 -102 27 127 86 33 -65 76 110 -32 127 -45 -124 -62 104 -54 25 -92 127 105 -127 127 123 127 118 124 -18 57 42 52 -94 108 121 82 126 9 117 -122 76 -128 54 -46 -107 52 -99 127 -126 114 -40 25 13 70 74 125 110 -122 -43 80 -128 -2 -127 -126 -15 68 46 -7 10 44 -44 -91 -94 -49 -99 -97 -18 17 -44 -70 -6 -115 124 56 127 65 -46 72 92 127 126 -114 -72 119 -110 -65 6 -59 -64 -5 -116 -121 29 -50 -119 -126 25 107 -14 -2 -75 6 -79 33 -73 38 -22 -8 91 -4 -73 83 88 -66 92 -39 -23 -81 59 122 106 75 -7 -76 121 18 18 14 -47 52 -68 -128 34 72 24 20 -11 127 -122 92 -93 73 -29 23 86 37 127 21 109 42 68 -23 -1 52 106 -33 -32 -9 112 44 -49 25 -96 -34 -91 -102 61 -5 19 -21 -126 -50 69 -53 51 -99 52 28 -15 -59 -115 -119 67 -118 33 -29 -76 64 -48 83 -3 79 -128 67 -49 -6 -115 4 20 -127 127 -106 -127 120 27 -105 -124 64 -3 50 71 -78 64 127 -119 79 127 -62 -4 40 -63 -57 29 29 48 78 41 -89 127 9 17 -113 -3 9 22 80 -14 24 -87 -15 20 55 50 118 19 83 27 52 41 -5 46 113 -46 -33 -128 27 5 -106 115 78 -77 7 94 126 -104 127 -104 29 102 -110 -8 66 -116 -11 -40 21 -127 127 -78 69 71 66 -35 50 77 34 -74 61 71 -127 -44 -105 -72 118 125 -127 82 -125 -6 73 -14 -128 127 -123 -10 119 -128 -81 -84 127 127 -54 110 127 127 -72 125 -66 -84 -109 -109 115 63 61 11 -100 109 -19 127 -108 -92 -124 40 15 -57 126 65 114 -115 65 126 127 -70 18 16 -6 80 92 79 19 -61 -80 -11 -126 -97 103 -36 -25 -94 49 81 64 125 122 -128 89 116 -81 60 -18 -23 34 112 126 -82 -127 1 -14 28 123 -109 -30 -89 27 35 8 125 35 -25 9 -117 63 28 -30 26 -115 85 -5 4 -36 127 -17 126 61 -2 112 2 25 126 -124 -87 -40 111 -27 -22 110 1 114 50 -89 84 -95 111 -105 -90 89 -63 123 -128 -48 -103 -35 75 17 76 -4 -125 26 -17 32 -117 -2 -32 -70 -50 104 106 -25 30 76 72 -28 50 -128 22 -53 -5 13 -82 112 76 51 -1 8 106 -44 49 -86 -47 -72 -47 67 31 -30 -30 44 -89 -65 -64 -83 -114 -55 24 64 -92 -37 -126 99 49 -89 15 -42 65 -92 93 -10 -10 -6 122 -32 -82 91 -30 -87 126 -14 55 -91 -111 102 -83 44 16 -97 -26 100 43 -46 54 -110 60 -93 -34 -116 -48 -66 -33 88 -109 -121 115 -69 -116 46 99 77 8 -103 -127 31 -118 -126 127 31 -11 -124 -7 -126 -8 -13 -110 -128 109 65 -126 120 -45 -34 -47 -15 53 109 20 -123 -10 127 7 120 31 73 -73 -33 -94 86 -127 -46 -9 -63 98 82 -82 127 55 -8 122 -17 51 -14 127 -115 45 79 60 -49 -126 -50 11 38 -63 -46 87 81 -2 -79 85 57 104 -81 -110 -87 -27 127 122 -20 -123 44 -42 38 -112 127 38 -61 -20 5 -69 -73 -7 -126 -94 -64 -65 108 -8 84 -57 -128 27 -73 -97 -115 -111 -70 2 72 93 -39 -95 127 60 -25 118 -57 -21 64 -49 -127 -60 24 27 36 -79 92 -72 11 104 11 14 -62 20 -112 -111 11 -102 34 107 70 49 -32 -1 -32 -46 -44 -90 -2 -47 70 -33 56 109 33 125 28 89 -60 118 123 70 61 84 -40 107 43 -36 21 13 8 65 33 69 -58 96 -49 -38 -113 -124 29 -9 20 -83 8 -65 3 19 -128 82 4 -15 71 81 35 -66 -83 52 -54 -53 75 7 -8 0 -82 -34 -56 -19 -68 -14 -127 -53 -61 -127 -6 10 -70 -54 -33 -5 -73 58 -30 -29 -48 -128 126 33 55 -41 22 -24 8 -87 -128 127 -27 -73 37 -89 -24 -34 123 -22 23 -126 -127 25 126 1 127 126 24 28 2 -52 -39 -54 -127 62 91 -84 -30 -53 126 -127 -35 43 -57 123 -79 121 -117 24 -35 -104 -60 30 35 30 121 -118 -66 -108 32 -13 94 -117 -127 45 -53 117 2 -92 102 -28 19 -127 -54 -26 127 -127 111 33 -88 7 125 -37 -19 69 -119 -32 21 -92 17 109 -125 -110 127 93 41 6 -128 115 -66 -9 -77 -9 13 127 -90 125 127 -123 -16 114 59 -24 -127 85 102 127 47 -108 116 127 0 -19 -121 10 55 -2 -70 -52 -93 -7 127 27 10 69 37 -127 39 122 48 15 -127 81 127 -127 127 -15 125 -14 -27 5 -126 -124 -67 -7 66 -96 -108 45 62 -85 -1 -102 -128 -3 -25 -66 44 84 -101 -128 64 127 -17 -50 -110 120 95 114 -67 115 -30 112 -9 4 -86 127 -59 68 -128 -16 127 66 -112 38 -127 109 92 -9 -33 -18 34 -74 50 -24 64 34 -15 -117 -85 8 -61 -51 11 -4 -85 96 22 17 47 -124 -15 95 106 113 -45 33 80 123 12 52 -59 -14 -102 18 -127 4 -46 89 -5 0 13 -84 -119 58 -40 91 36 31 -7 33 -52 105 79 -108 124 -29 123 40 -1 -38 -25 19 72 42 -17 -20 -122 126 29 -51 -127 -74 119 -66 -57 -127 -53 -34 -8 9 36 106 -42 -122 3 -69 -127 -41 -60 -8 -89 -54 19 -6 -39 35 -116 -96 -50 -20 -62 -102 57 -73 119 -91 -128 -122 7 126 12 92 -3 124 -72 -5 -39 -77 -78 -11 -19 4 119 -15 -37 -128 96 -60 42 -125 -43 13 -34 -21 -121 66 85 -40 30 124 -18 -117 94 2 1 -25 40 115 40 127 113 7 -42 -108 25 64 68 -38 7 121 -18 10 123 45 21 7 127 -125 28 -126 -82 88 33 126 61 26 -12 -77 -21 16 127 -128 6 53 126 124 -104 117 -75 -44 -10 -24 -84 -48 -73 -15 114 117 62 113 -126 -17 -127 52 -98 -128 -56 127 72 -46 -100 -79 114 -114 -127 -18 125 -28 -127 88 68 -32 22 -113 -20 -128 -123 94 84 -60 63 94 126 -59 15 -9 115 -64 127 -126 -82 1 -92 95 -54 -43 -60 -50 31 -124 -76 71 -128 -62 -125 -92 -22 -28 126 -33 -56 -30 42 25 -93 -105 126 127 89 -128 -69 -28 -27 -94 -54 -123 -125 -43 -5 99 -90 106 78 -24 120 52 -38 -106 -126 58 -9 90 38 -2 21 -115 127 32 70 -9 74 -65 8 102 -99 -96 -31 32 -18 34 -103 51 11 6 -128 98 -70 -29 -106 4 112 11 18 -13 -123 82 5 -37 -127 -125 44 -23 35 -1 -103 81 26 -1 -60 -32 -49 72 72 21 -29 99 -61 -65 52 72 63 -126 54 61 124 -69 -24 4 -67 -126 58 -77 -55 -126 6 50 32 35 91 7 -8 -18 -25 2 127 79 30 126 -12 -10 -78 -26 -49 -36 -128 126 7 -40 40 -14 81 31 83 8 127 26 18 -124 21 6 -54 -108 37 6 -5 89 -43 113 68 -1 -123 -68 127 -93 -98 -29 124 13 -49 -126 -128 109 34 -16 72 97 80 -123 -12 -95 67 -73 -32 120 -128 54 -12 -97 -112 -72 -119 -77 -31 5 -113 -104 -76 40 25 105 -126 -80 88 98 37 104 116 -6 53 127 18 126 -114 100 12 22 103 105 106 99 -81 -55 -103 20 19 37 -94 70 12 53 121 -37 -102 -83 -63 -38 25 9 126 42 -124 -126 -7 122 -117 122 -95 121 127 4 121 68 24 127 127 88 -81 72 45 58 61 102 110 -24 -6 -77 43 -126 18 87 -127 86 -127 127 -27 -120 -54 -4 61 13 -62 -21 127 124 14 124 125 127 -31 -125 -105 0 12 -124 -34 -94 -7 80 127 -5 -6 127 26 72 11 -128 -68 85 39 -30 -3 -110 127 23 126 -45 -126 53 -29 -117 -125 -53 -127 29 48 18 22 127 -3 -103 -9 70 48 -26 96 -5 -50 -68 -9 -122 -5 96 -33 -10 26 -126 127 -50 33 94 127 68 5 125 118 48 96 29 101 61 50 33 35 -78 -31 -89 18 -83 127 -118 31 42 -24 35 -127 -44 -82 27 -2 -23 -69 -7 16 -121 1 127 9 121 -30 67 2 64 -122 -37 -88 83 9 48 -100 47 22 121 0 12 -28 -46 83 -18 80 -77 -125 127 -21 -50 -70 126 68 -65 102 -56 -8 -7 -19 -5 -25 17 -9 -5 59 -43 8 10 -24 -22 60 36 124 -59 -30 86 -6 -21 -31 30 1 36 17 28 76 -18 -12 -42 20 -41 -17 -35 32 -77 -13 -52 -5 2 -5 -15 3 -93 -6 -37 54 -41 23 -3 6 28 -33 -45 -41 -12 -7 -6 -55 2 -36 -6 -11 37 -6 -11 10 37 -84 15 -22 -94 48 0 -31 34 -67 6 -17 11 -40 46 -42 -8 -88 -3 0 36 -19 -28 8 -18 2 15 -41 14 26 26 -24 -66 -88 -11 -100 13 -32 125 1 -53 74 -63 -32 -32 2 -38 -50 14 -17 -64 52 28 -2 112 -82 -33 -25 84 -121 -125 125 -63 -15 127 -32 33 -42 66 13 -61 12 21 -38 19 52 27 124 -20 -26 -119 21 27 56 -45 124 -115 3 -46 126 -48 21 63 -105 -126 20 126 19 19 62 95 -85 63 -11 -33 127 -126 -26 -8 113 -110 -1 39 -37 -18 6 20 2 13 29 -127 36 -51 -34 34 -42 35 -32 26 0 -15 22 4 35 -115 43 -27 9 -26 -2 -22 13 45 26 46 -87 -109 26 32 -77 -26 10 -25 -14 29 38 123 -4 -17 19 -76 25 -80 -26 -5 71 -53 -9 -2 15 79 27 27 -38 -6 -48 -64 5 -58 -1 -7 77 126 -128 24 15 -39 -84 -6 -17 -16 34 -64 36 5 17 -16 2 11 2 -10 20 -128 6 -21 -58 20 55 -9 -19 -13 -17 -61 -32 33 -19 75 -15 0 68 87 -53 11 6 43 -18 -10 54 3 11 -42 33 -88 -53 82 97 20 -81 63 14 -29 -82 88 24 -22 -33 -30 116 -19 2 -46 3 -9 -28 -127 -5 -116 20 -21 91 -76 81 -65 -51 46 -93 21 -98 -4 -29 -94 -3 -52 11 38 35 -72 -14 82 -26 -28 3 -53 56 70 -52 23 -20 3 -58 -127 42 -23 -36 52 -42 7 -64 -9 -63 3 28 73 -124 -44 -92 95 -14 14 6 43 -33 10 -6 64 -23 -56 9 7 -44 -128 -100 -43 10 -1 120 87 69 -21 -93 59 58 -57 -99 -100 51 -125 127 -10 70 -36 -2 87 113 -27 -85 -22 -128 -18 24 45 80 126 -88 -21 7 -97 85 45 -60 -44 24 86 -84 -122 46 -29 -54 127 6 33 83 10 125 124 26 -6 69 -14 12 -47 -80 125 -14 113 30 -89 -120 -26 -9 18 92 -11 127 73 -44 52 -106 113 56 47 117 -54 24 -2 -28 -27 -45 -57 2 -113 -87 46 -105 69 -66 -15 16 -16 66 -17 -48 -97 -34 -29 -92 -71 79 -19 -2 27 -23 94 -122 -48 29 -84 -5 -7 -1 36 5 43 126 67 -43 9 34 -104 -22 18 -17 -86 -16 -8 49 96 -20 -10 -27 12 0 49 -39 127 10 127 -36 -14 64 -126 -86 3 -38 -77 -14 -40 -14 -22 13 50 2 37 51 82 9 -2 -26 65 48 101 57 -7 -24 -16 40 6 -50 -2 -16 -44 37 12 3 23 10 -48 -127 -17 -73 -6 -14 40 24 -27 -50 -2 -41 126 -39 -49 -91 103 4 0 -100 35 31 -87 -92 25 71 -32 4 -4 -87 27 14 15 -51 57 -23 124 40 -30 -75 -43 31 9 1 -37 70 36 25 -76 57 -30 -11 -6 56 -20 34 12 -24 -75 21 -107 26 49 42 3 5 -30 -38 57 23 21 105 125 -33 -96 34 39 12 114 -87 22 21 48 -41 -54 -28 34 -127 126 44 39 -18 15 18 30 -26 127 22 -41 65 -94 15 -127 115 -23 101 121 127 126 28 -5 -1 -64 -95 -89 -54 60 53 -9 101 -37 105 9 61 13 20 -61 -91 -127 -128 122 -127 124 -5 -125 22 11 18 43 -18 -27 39 -46 49 -36 119 -8 -17 -126 39 122 -128 -128 125 -51 126 -100 110 -122 -1 -18 39 96 59 -60 -121 -95 63 85 -19 -126 -89 -89 -39 -116 120 42 -37 -16 -124 -102 -10 6 127 -118 -2 28 -80 -58 35 127 3 -127 94 19 -124 53 -76 20 34 -17 1 16 -47 -76 99 33 -126 -19 -27 -3 -84 10 -56 124 -80 -7 7 -71 -52 -1 -46 12 -4 -25 84 -125 -103 48 70 -34 -27 -83 51 7 103 -15 59 66 39 -29 31 -12 -127 71 -5 27 -90 -91 -116 -18 -27 125 125 -25 -55 -103 -27 -28 -30 85 15 71 94 -57 1 32 -15 16 -54 -15 79 127 15 21 -1 -38 119 -53 -71 -30 9 2 -27 17 117 -12 21 -83 -30 -96 40 -79 -46 9 -27 -44 -28 5 120 55 -72 -28 115 -27 66 -13 -65 -88 -6 -23 -46 8 8 -19 -21 -40 2 104 76 33 -39 -1 42 117 1 8 16 -57 -69 12 24 -49 -25 -62 13 -87 -60 -128 18 127 -58 -87 -39 15 -32 -1 70 26 108 20 -54 -43 118 -46 -15 -81 34 24 -76 -60 -72 4 120 -107 -96 83 -17 -75 45 15 -60 -63 38 79 -126 10 -46 117 35 75 44 -29 -39 127 -10 -81 7 110 -128 -94 84 119 125 -43 -126 27 -112 6 -11 -31 -46 -80 20 -102 52 -29 -12 21 61 -24 32 -124 -32 -3 46 -44 -88 70 127 -116 -34 -68 44 -9 -27 -127 -2 -58 127 40 -97 -121 -29 96 -42 -119 127 -120 91 127 127 -65 109 47 -31 -34 51 -127 4 -30 -44 127 -128 -118 42 -127 -30 -46 -78 -2 -114 -96 72 -14 127 80 -17 -1 -112 -14 -24 44 31 87 104 -19 126 -77 -29 -47 25 8 -3 10 -13 -41 -45 19 23 -63 14 -20 63 -71 127 -110 -59 -28 -19 23 -25 52 -87 43 77 -35 -25 -16 -9 -78 -4 -3 -23 -30 40 18 -31 -69 -1 -57 -22 -46 33 -18 -1 -18 89 -62 -43 -44 0 31 -4 -126 20 125 -60 -9 14 -44 126 -57 32 101 29 -12 -10 18 -82 -115 -43 70 -59 44 -1 31 -6 14 67 -127 -73 5 -23 40 24 2 68 -49 -49 27 60 53 53 86 50 -23 127 -120 9 0 61 34 -10 -115 -50 -3 72 -16 76 118 -29 127 4 74 -59 5 31 9 44 0 8 -2 -61 97 -127 120 -122 72 95 30 121 -61 -40 -10 92 24 126 15 -96 20 -58 -35 50 32 -32 -52 -45 -1 -14 67 -93 12 39 79 20 36 109 -91 -44 -57 -3 101 10 -71 68 -29 74 97 -2 -114 100 -3 -121 -3 -127 -40 -46 47 31 6 61 111 -124 -127 126 -11 41 11 42 20 -48 30 25 -107 127 -85 -109 -92 67 -32 -44 -23 -127 -1 -68 -90 127 36 124 -73 -66 -98 27 -71 2 28 20 31 77 105 15 4 -50 37 -80 33 117 12 35 76 -91 67 26 12 -28 22 44 96 -6 61 -76 42 8 -52 -117 40 127 34 118 -25 69 -16 -103 29 51 -64 77 3 69 61 -126 -14 -111 127 2 -39 4 -127 55 -116 69 114 -127 44 45 42 -97 49 -121 97 -7 17 -127 -61 -111 -41 -60 123 -128 18 37 27 82 -10 1 0 71 93 96 -113 -17 -18 -65 40 25 -39 32 -38 -29 83 -28 -25 -37 77 -85 14 -26 -103 -7 -14 -6 38 66 1 -111 -19 -66 -16 -53 20 -66 -16 -127 -104 -1 59 -11 27 19 12 -18 103 126 -48 88 2 111 -83 9 37 -81 -19 -61 125 22 15 -39 -22 30 -103 24 63 -54 8 64 -31 102 -119 82 8 -24 6 -29 -78 109 9 -22 16 -6 55 -37 -30 12 -14 -126 -120 63 -21 127 -27 46 37 -5 -30 15 67 -24 -10 -24 -70 6 85 -49 -39 -47 39 -10 -33 63 -49 58 20 -38 43 -12 -11 127 -66 9 -76 -75 -69 -98 -128 10 -21 125 -11 88 -57 62 98 64 -74 119 -123 43 -29 126 47 -74 114 9 -127 41 -123 -98 95 -16 13 -17 4 73 22 126 -97 99 -81 52 127 126 92 67 54 41 -43 12 56 -30 122 -88 -18 -85 69 -110 119 15 -53 20 -128 -66 -7 14 127 -60 -27 17 -12 -94 21 38 -42 -15 96 -84 -58 -123 -36 -37 35 80 -23 112 -72 127 115 127 -4 -41 3 -40 -29 -28 -20 -62 -27 -61 50 75 -92 47 104 -102 5 -123 126 -107 55 127 -33 -23 126 94 -35 -128 -128 127 -50 52 -128 -17 -70 -16 -122 -108 -113 92 -112 -22 -52 59 -128 -44 -15 -56 -14 -46 -109 3 -53 -87 5 -124 -62 -24 13 -72 -30 -28 -49 126 81 -54 3 -56 126 70 -59 14 117 122 -36 32 -53 -88 -56 -13 -113 116 35 56 -117 -59 -95 55 21 -4 54 -8 -16 -33 -32 -2 22 -78 -54 13 -41 -128 80 50 -60 26 -111 38 34 68 61 96 -6 -96 -49 33 49 103 -9 23 -74 0 -4 -106 -89 -125 15 -12 126 -13 81 -68 -75 -124 81 49 -86 -22 -2 -41 104 75 64 -41 -37 -72 22 14 127 -9 36 19 -45 -21 -116 53 27 -31 -50 -37 60 -34 40 25 0 97 13 -14 27 -41 -9 1 15 76 33 23 -9 -18 -84 1 -5 -30 -12 -54 119 24 -31 -9 -22 -22 -18 18 -40 -22 -25 30 3 -17 -32 -1 -3 -11 -19 -33 -31 13 -45 52 26 2 -7 5 46 -20 -36 62 2 88 93 -32 -2 -2 -29 53 -80 -52 35 -37 39 -27 16 -30 -3 -3 2 -115 -37 -5 -122 -111 -4 -68 56 -28 -41 29 29 70 -60 -96 -7 14 -29 -36 28 -46 62 1 -31 22 -32 -29 13 25 35 -1 -4 -15 1 12 21 -43 123 45 -63 5 -107 12 4 -13 -118 4 -61 -51 -14 -53 26 65 100 -43 26 -90 39 -62 118 85 -20 -20 124 20 -50 -16 50 1 -58 7 34 -26 -39 25 -21 127 -34 5 -127 13 9 54 50 98 -51 -44 47 109 -49 76 80 -21 -70 26 52 9 1 34 57 -43 -66 -37 -11 -5 48 32 -30 82 -72 -30 -7 16 11 -81 -26 -45 21 29 -118 -6 -126 -35 3 -36 4 -16 23 -38 9 -17 52 -5 -33 45 10 20 -4 79 -13 7 32 8 62 -83 -17 34 20 -115 -17 -21 -6 -4 -3 3 90 37 -27 18 16 14 45 14 -16 94 -41 -1 4 27 51 -22 25 -83 15 8 -100 -9 -40 0 -19 30 3 18 -4 16 56 16 59 -5 -28 26 -39 -10 4 -6 -104 -33 -11 14 -20 32 -16 -8 -7 -39 -17 88 -7 -41 0 -2 -43 -3 8 -5 108 -14 -23 -49 88 -59 -9 2 -27 0 -31 -99 -24 -20 -31 -13 -57 -12 33 -87 5 -85 102 25 -54 -24 -1 104 44 -24 1 -8 -36 10 -20 0 26 25 -38 -4 5 10 -55 -50 51 123 -87 -32 35 -66 29 -62 -20 -1 -93 -34 -55 20 -46 14 -70 -65 37 11 28 40 30 -39 71 10 14 -27 15 -98 34 -5 59 -45 -56 -47 9 -121 18 -12 38 98 68 -70 5 -25 58 44 -12 113 -37 13 24 -5 22 -1 33 5 24 -2 -68 26 51 -20 5 8 27 54 -85 -14 59 25 18 6 -125 20 -12 60 14 -10 13 -45 -60 105 -21 -23 -11 -123 -21 -28 42 106 113 -15 -13 -41 -27 -1 -91 -26 117 9 125 -34 -66 9 61 -78 125 6 41 66 -26 104 89 -17 -72 -40 -18 49 49 -70 125 2 -19 -59 -18 -39 33 -9 -37 57 -17 39 -30 -87 -52 -28 127 24 37 52 2 -33 70 49 -5 38 -45 26 -100 -65 47 -88 58 -65 -32 -122 12 60 34 -17 1 -72 5 -59 -26 52 -5 -9 29 -20 66 -122 38 35 -1 -32 -3 14 33 -11 47 65 -10 39 -16 38 14 -17 -48 -65 -60 68 -16 12 3 -8 2 -13 17 113 40 -2 116 -1 119 11 -40 17 0 1 -15 -27 -56 14 -1 1 91 49 -6 -5 15 13 -14 73 -19 -8 40 39 27 34 9 -17 -4 25 34 -75 -25 -57 -28 -2 15 -5 -18 -9 -13 70 28 -62 57 -67 34 38 -29 59 -76 -61 -53 3 -18 -72 65 -89 51 -63 24 42 -33 31 22 31 -37 43 -60 39 54 97 -36 -42 -12 -22 38 -8 42 9 -18 -79 24 -19 24 78 -19 14 62 -18 -65 21 -21 111 -8 27 -23 116 -23 -37 28 33 17 17 0 116 -15 19 -14 57 -7 -3 57 20 71 -114 56 102 9 -84 -7 43 1 -30 55 -4 -50 -56 58 -3 127 -126 123 -11 0 37 124 -41 -56 64 57 -41 -112 56 -25 10 127 43 90 19 23 -31 -60 -69 -20 23 -20 -51 -82 123 -51 -33 3 82 -76 29 6 -38 -52 -65 -79 -36 115 57 -86 44 -52 5 -17 -66 -23 38 21 45 -75 48 -6 -7 -73 49 126 -125 -50 91 46 127 2 21 -125 -95 0 -19 -12 19 -23 49 -71 111 82 -122 -124 -67 19 19 -6 78 52 49 8 -14 -80 -121 7 6 -35 88 112 -82 13 -73 11 -37 27 -17 0 -72 3 7 2 87 -13 -24 15 50 -4 9 8 -127 10 1 -11 -39 6 -44 61 -87 8 39 -90 -37 5 -13 -5 -9 28 24 -44 -13 25 9 -4 5 10 18 -36 4 -4 9 11 51 -37 -40 5 -110 17 -49 77 -10 -37 -37 -32 -95 11 14 -12 -28 -83 -77 19 -5 25 13 24 91 -22 -9 107 -22 13 -15 -12 44 49 5 29 121 13 64 37 -60 -33 64 -43 -71 22 84 74 -42 -46 -53 -2 -54 23 -15 -42 101 -56 83 -43 -51 116 -94 115 127 -74 -83 -25 -18 7 -13 -36 -46 6 37 3 -80 28 111 41 29 50 29 -13 -3 19 14 -16 -37 -8 -43 84 -3 52 60 -30 56 -52 -106 -123 85 121 -114 17 -44 -32 37 -20 6 6 21 -15 25 -60 -64 9 -22 62 86 -41 -7 -44 -58 19 -12 -41 -93 21 -66 -61 58 29 -2 -59 20 -123 -71 -89 -44 -62 42 -85 29 -46 10 125 5 -46 -65 29 -51 -51 -59 61 -24 -75 -36 80 -21 -9 82 -38 -26 -26 -24 39 69 -120 -46 -1 54 41 -9 -31 -42 31 18 -45 -52 71 57 21 21 -47 28 -105 -18 -11 1 -55 48 48 -21 56 -5 -9 35 -19 21 -127 13 59 92 -3 96 33 82 33 120 -76 82 45 -5 55 6 -65 -89 -112 -33 -84 27 -33 1 -34 98 -18 110 -10 7 -95 -35 -21 -1 99 29 83 -29 28 123 -38 13 64 23 -5 -29 45 45 -34 33 9 -14 -3 65 24 17 -27 127 -49 61 -26 -31 5 -25 25 -34 63 33 15 -14 -16 16 -42 9 -22 4 -70 -84 -1 -26 -52 -5 -98 -81 -106 53 -7 -10 -70 20 64 -18 -29 18 -11 26 -127 -43 55 -3 11 -113 18 33 -82 29 85 61 -12 -3 -107 -17 -60 -65 8 -30 28 73 18 13 -24 -47 -8 -14 10 39 -41 -42 -29 17 -4 -46 63 -36 -3 49 17 -7 -35 93 -1 20 120 52 -11 -113 19 -72 -34 43 -63 -71 24 25 113 6 17 -43 2 40 -14 -38 2 38 20 23 11 -69 71 89 -34 108 6 -7 25 15 20 49 -126 -29 127 55 -59 -39 -12 -24 10 5 -51 36 -77 126 40 -72 43 -1 112 -13 81 -32 61 -25 -127 -29 46 3 45 80 62 40 1 -26 -42 69 -34 -127 -100 -46 -30 -88 20 -11 112 112 122 27 -67 -67 -24 -24 79 -37 123 58 16 -68 -67 85 -7 72 -26 -22 34 127 -18 -53 -27 63 -86 53 22 -13 -26 1 7 -36 25 74 6 -23 -1 21 73 -16 51 7 10 -34 -31 45 -25 -28 44 46 -21 -26 37 6 -52 -33 31 25 65 -57 126 -45 43 -6 76 77 37 28 -31 52 62 -95 -26 -44 -64 56 21 -54 -65 -125 21 127 127 -7 -52 -51 -62 43 -86 31 -60 -38 127 -3 86 -57 9 -111 43 68 126 -41 -49 -105 -36 12 31 -14 38 37 87 -38 -3 -3 21 63 -37 87 -55 -15 29 -7 38 -16 -9 -10 -7 -7 95 -30 -2 -33 14 -48 7 -97 -40 47 15 34 33 -37 -37 61 7 -25 -39 -3 -64 33 -4 -58 -28 -1 -56 -19 11 -120 21 -75 105 28 -78 -87 7 38 -30 -31 45 -58 -29 2 -50 5 22 15 9 74 -13 -21 16 43 5 48 80 -15 -28 45 -68 100 17 -59 -49 25 20 56 6 60 58 -43 -80 49 -1 17 -1 -43 -3 -10 17 1 78 72 27 39 127 20 22 11 -44 10 17 -7 86 70 20 -13 -10 -74 -19 -118 -67 -115 1 -51 34 48 -15 50 -80 -18 -69 -17 60 53 44 -72 65 5 -20 54 58 -5 -28 29 -46 -87 -61 -14 -77 11 75 -102 0 -5 7 -125 52 -57 4 -24 -28 -88 29 125 -34 -34 -30 -97 33 121 7 8 30 97 -7 -75 60 60 27 58 43 69 -72 -42 -18 -62 -125 18 -110 55 -36 -76 -34 -23 -17 73 -54 -78 8 44 39 35 31 -106 -40 -85 -25 -21 64 72 -11 13 15 -74 71 43 33 -7 -90 -48 57 11 -19 -53 -20 69 47 -7 -20 16 -27 21 59 15 113 18 28 45 -65 -16 43 9 -21 -45 -113 102 -1 35 -25 18 27 14 -101 -28 -20 36 29 30 21 13 -101 10 -44 39 54 26 -64 55 67 -40 -126 -34 4 45 29 -90 -29 25 37 -13 54 19 19 -38 -33 46 1 -31 14 88 7 64 30 -97 66 -45 -7 -126 -1 -54 -61 -30 -54 5 10 -14 23 -27 36 -45 -112 -16 -11 -69 -47 -36 -49 -78 18 5 -24 49 -72 3 -123 -6 0 -29 -5 -13 -28 22 68 41 -12 -31 -4 44 -41 -8 -109 -75 21 -27 54 -2 -38 -12 81 11 -75 22 38 -41 -3 -48 28 75 38 17 -34 -35 49 -25 29 -5 24 7 -1 12 0 64 1 -34 -17 -22 102 -30 51 -112 31 59 38 -59 -100 -125 -49 7 56 71 66 -72 -112 -36 44 -101 33 -84 40 10 117 52 70 29 21 16 -111 10 6 1 -97 27 -114 -5 -24 -71 -17 -89 -79 -89 -94 -30 -128 -75 -34 -37 -86 -7 -1 -39 -127 -77 -14 -77 85 62 28 0 4 -122 -23 66 79 -36 99 -40 -17 13 26 126 -60 -128 68 -128 -3 -36 122 87 -42 99 -39 -126 14 30 41 57 29 -123 -50 -60 -24 56 29 -128 6 -127 -127 -22 53 -113 0 127 -32 -39 -85 -1 -26 40 46 25 -97 -61 125 64 95 -69 127 -58 -65 -102 -22 29 31 -65 -18 -30 -117 -70 -34 61 53 -95 13 -98 -127 78 1 36 -52 -17 -15 27 -42 127 -41 0 126 17 14 52 -124 -19 107 89 127 -58 -17 -97 22 36 44 -28 53 28 -26 31 -104 81 -7 -5 5 60 -121 -81 -4 -90 55 120 81 94 -59 114 -34 -44 -13 -12 68 -6 32 -39 124 -126 52 -38 -55 85 117 93 -32 -3 53 -16 42 18 127 37 -49 -32 1 -71 -39 -40 64 14 -109 -48 -62 13 60 -31 7 -13 -43 -113 -86 40 25 59 61 11 94 -38 -4 -1 -124 24 16 -11 -64 10 -14 13 111 -120 -53 -31 52 55 -38 87 -14 -83 83 47 38 -1 76 29 2 -16 -16 19 23 -68 -32 124 6 15 -50 -16 -57 -103 -8 30 28 31 -51 -68 1 -107 -50 -50 43 57 -36 104 -40 -127 -125 3 121 -127 -61 -125 -125 62 -5 119 109 65 -79 12 91 -46 60 32 89 21 -71 -16 -36 77 -24 -62 -125 13 29 -40 -109 3 -125 70 79 -70 47 -123 -126 22 -115 -48 -124 -114 -34 7 84 -1 32 49 123 -126 78 -126 -69 -38 8 4 73 -122 -24 4 88 -71 -13 -124 22 65 65 76 44 -72 14 -3 -14 -61 36 -59 -29 119 -14 119 -25 -15 15 52 43 -124 -89 -14 -19 19 57 -43 25 -127 -100 5 -125 -49 59 -105 127 68 -79 21 -46 39 56 40 -113 -80 41 0 107 -92 127 -116 -77 -124 -26 -14 -33 -114 -24 -30 -97 -21 -96 123 -24 -41 -65 -7 -127 73 50 45 -33 -36 10 -69 38 -2 -30 -32 -37 -2 -4 83 97 -29 -68 53 93 -27 60 -31 -92 -77 127 -115 -25 6 44 30 -60 -78 4 -9 24 104 -71 -21 -29 -110 29 -47 13 15 3 122 -49 -113 -106 -10 81 -13 -29 -2 121 -126 127 123 -60 116 2 72 127 -28 22 -21 68 0 71 -37 1 33 -9 -52 -42 13 7 -26 -70 40 -22 17 93 23 -49 -59 -96 15 -29 13 -3 -13 -6 28 125 8 47 29 -124 -50 14 -38 -86 2 15 45 24 -108 -16 2 -66 -30 -18 91 25 -128 -10 78 -17 17 107 58 13 4 -29 9 -16 -33 5 -49 11 5 12 42 -8 -96 -10 9 -12 -43 65 -16 -28 -128 -32 -77 109 -112 -44 90 1 -125 -125 3 3 -127 -114 75 -127 -41 33 9 62 91 51 -113 125 39 100 127 75 0 -70 -38 -96 69 80 -33 -80 -38 -11 32 -11 78 23 -48 -12 17 66 -33 -126 65 -43 -32 29 -122 124 -52 15 -46 64 90 127 -20 124 -29 -37 -19 49 112 80 94 -8 -32 -68 -126 -76 -98 110 98 57 7 85 72 -96 127 -8 -125 -85 -124 114 110 55 90 -27 -93 22 76 -20 39 16 65 42 -9 127 127 -118 84 127 67 -95 9 -1 -127 127 73 53 -18 -27 60 -101 -32 -113 -125 -3 -37 125 -58 -125 -68 2 -128 -36 -6 -9 -27 -94 -64 -112 84 13 81 34 63 -26 125 11 11 -16 65 18 -55 -65 40 127 -128 36 -15 -124 64 -128 15 43 24 -107 58 -8 -28 46 127 -95 -81 -17 -25 7 -11 122 -125 43 -126 46 47 104 46 120 71 0 62 38 -25 -127 -78 81 127 -25 -125 -115 -59 -43 -103 -49 -21 -48 47 48 126 -6 114 -14 75 125 56 77 -51 60 -26 -84 -89 -14 76 38 -26 -31 10 -18 1 -6 102 127 -24 115 54 -42 -124 -10 79 28 -40 -52 -66 -45 48 123 36 114 26 -84 38 -16 8 4 -28 109 29 14 -45 30 121 -93 -127 -16 23 10 2 -50 -14 -128 91 -72 79 -72 -47 45 -4 1 13 16 -127 -128 -35 59 62 27 -22 8 -35 -50 -92 55 85 -127 -128 29 47 111 7 13 -128 -54 -22 73 -45 -69 38 -101 -12 -82 11 28 4 -50 -122 -37 -109 50 -75 29 -34 0 31 -3 35 -23 11 102 101 -21 -70 54 -68 19 61 126 -68 32 -51 75 14 -36 -80 -127 -44 86 48 1 -11 -127 93 12 -75 -20 68 119 -127 51 96 35 63 -14 127 42 21 92 -121 8 -27 -1 58 -92 10 -43 -126 18 -124 -112 -26 -42 62 -8 122 -41 -127 79 6 22 125 35 94 84 -114 53 58 -28 127 -122 120 126 -24 -39 -43 3 49 127 -56 114 126 -22 47 2 -8 69 112 73 -3 69 40 31 -17 -60 -123 -31 26 -28 75 -99 -39 -128 -76 74 -4 105 -112 109 -25 20 -5 66 91 15 -40 -87 89 45 126 44 37 126 13 -120 -22 -128 5 67 119 79 -19 -74 23 -118 27 -125 60 68 -26 -44 -58 -97 127 -57 53 -83 -3 -41 -119 10 20 -35 125 -35 -12 -69 77 36 48 31 61 -112 -75 -15 -126 14 14 -127 -82 28 43 64 25 18 123 22 -12 87 67 61 27 -60 -78 36 -51 -51 -68 39 12 -83 -11 84 -8 58 -97 45 50 34 60 49 41 27 -23 -55 36 35 -63 95 -26 52 -21 12 42 -17 41 41 -40 127 -77 20 47 112 127 -89 21 7 47 4 -49 -19 26 -57 121 -30 2 87 55 69 -38 8 127 64 0 -33 -44 14 -34 -17 63 -12 33 -70 125 -77 -4 -8 -119 -89 36 0 -126 -124 -7 126 -46 -2 111 123 -23 -124 7 -30 33 29 -52 -29 92 88 12 23 -118 18 -65 -33 -1 11 21 -20 28 52 -42 14 -69 27 -38 69 20 78 -107 25 -35 64 114 -66 -118 50 17 -85 117 -66 -23 25 -17 -30 105 -30 121 -71 -85 126 -74 21 119 -69 50 -55 23 -7 -66 -87 -90 11 -37 110 35 -44 -124 66 -27 23 46 67 110 82 113 109 49 9 123 41 51 1 29 -30 59 -2 -108 118 110 -55 27 -69 -91 12 -127 127 14 116 -109 50 -109 85 -55 -53 119 36 -47 -33 -23 126 7 -117 22 20 -58 -87 27 117 17 -125 -49 -27 6 51 -59 15 -4 -63 45 57 0 56 -12 -49 -43 90 127 57 -3 -11 -58 -53 -9 23 67 -31 75 -45 -56 34 55 -33 -5 -103 81 -61 -15 -51 63 -12 40 4 -124 -72 -31 82 -118 32 39 6 -127 8 39 -107 74 8 60 21 -41 -103 -23 -16 126 66 56 126 -15 13 -79 -108 -34 122 4 10 -36 8 21 19 30 35 6 -6 -63 -1 2 22 -2 -31 35 0 -47 32 63 -21 90 29 7 51 0 0 -28 -13 -121 45 66 -49 5 122 34 -8 -10 -41 32 115 23 127 -17 -30 127 -32 48 123 73 26 71 7 49 127 -15 -118 57 -55 4 -35 7 -34 -67 -18 127 6 17 -20 11 -8 -24 -38 -21 70 -109 -3 127 -35 36 -15 127 -60 -125 -84 127 36 84 -78 83 -16 -18 -126 63 22 -24 126 -56 -75 7 -6 -50 122 -35 -53 64 -36 -48 77 -22 -54 -25 -2 -3 -70 89 49 -57 45 -83 110 31 77 121 23 75 21 52 75 -37 -50 17 30 -1 -127 -27 8 -18 127 -52 59 120 17 51 -71 91 -74 118 47 60 -121 -29 -50 63 85 13 127 39 56 121 -53 127 104 -124 37 -92 127 -19 -12 -25 13 5 4 -19 -18 74 -34 -33 50 -1 36 50 94 101 26 -61 98 -111 58 -95 118 -86 -126 -47 -15 79 -8 35 -118 17 22 84 -87 -117 -51 -52 -127 -88 -1 -75 -64 6 -124 -41 -92 48 22 -4 127 -74 -6 18 32 31 78 -70 38 32 -1 -116 27 -127 20 -6 89 -8 -85 -39 -56 -40 -49 107 62 -6 -13 -41 73 54 -126 110 20 95 63 -23 23 31 -5 105 -32 -102 13 -59 -2 96 -30 92 -114 -61 -23 126 22 48 119 37 -51 -127 13 20 -77 101 116 -57 -28 -45 -5 -103 11 -75 -46 8 22 13 28 -10 -4 98 -32 -14 -18 -35 17 -5 -22 -22 54 -6 72 -18 3 33 25 -81 38 -28 49 -30 20 -127 -20 -39 -97 -80 -126 25 28 -4 46 -25 73 -59 81 5 -29 30 7 -127 -28 54 23 119 -22 -30 25 100 -93 -55 51 29 38 73 23 -14 45 -128 -50 -38 -13 17 77 2 49 -17 -56 -94 6 17 -80 -123 38 -67 -122 34 -14 33 44 101 -34 -33 -3 5 -66 21 45 13 18 -24 78 34 28 -2 -4 26 -54 35 -18 -8 75 -9 16 -12 2 20 -14 127 -53 8 1 -34 27 -16 -17 21 -23 16 21 28 32 -9 18 12 0 -10 -4 -11 -2 -17 12 15 -16 1 12 43 -5 78 21 32 9 3 25 -40 0 30 -16 -12 12 -21 14 -54 37 67 -6 12 -15 -6 -3 -4 1 -2 4 25 25 -2 123 -7 13 17 -5 8 19 1 45 -15 10 -16 85 -61 69 -40 -7 -34 40 45 -31 41 -31 -22 14 -25 -37 14 -52 -6 -27 44 -118 -20 -33 -3 34 120 6 36 -2 19 17 30 -54 3 20 77 4 -20 29 -26 -36 15 -21 10 -31 31 8 -4 -40 -6 18 20 -8 3 -14 -4 12 82 17 21 -7 -15 -85 22 -29 -7 -20 75 23 44 -12 12 6 -15 -12 11 -22 29 -11 5 14 -7 11 44 -37 1 -1 -7 40 -36 -3 -10 -5 -41 30 35 4 -13 17 5 3 8 -7 8 -45 -2 -23 -18 -3 7 -12 39 -10 4 9 4 15 -8 -21 5 31 -50 8 -8 4 15 36 -5 12 -11 10 2 -48 8 -13 -34 -46 26 -5 8 -8 -12 1 -17 -3 6 6 -57 4 -7 -1 20 16 14 18 -19 -28 3 -75 -23 13 -9 1 -5 -1 -11 -7 -72 -22 -49 -8 -19 -2 32 3 -9 -8 -21 -5 -30 14 -45 10 23 22 7 -17 -6 -64 -3 -3 -20 -1 -18 -9 36 -1 6 -2 -21 -12 26 5 -4 -82 -43 11 -5 11 10 -12 35 2 7 1 -34 34 8 35 -18 -15 -10 -50 2 1 -18 -23 16 8 -12 125 51 -35 -8 10 -17 -41 7 19 -22 5 -22 18 -6 6 -31 3 -7 3 -41 45 1 -42 -30 19 -3 30 24 -23 17 -17 33 -21 -17 73 16 -8 -91 4 1 -4 -67 -13 35 1 5 17 -8 4 35 -17 -6 17 -5 -14 8 -102 -7 -1 -32 1 -20 -22 4 5 18 -39 18 -8 -28 -2 5 -22 -101 -1 -13 -12 2 24 34 25 -32 -25 62 -22 36 18 126 -52 8 111 -41 -5 1 15 -65 -30 -18 -55 48 -43 1 -2 26 111 -2 78 32 12 18 24 15 57 -21 32 9 60 -2 -14 84 2 127 22 -18 36 -1 -17 -34 1 -4 -62 23 -44 -38 -5 4 -119 -33 -4 -10 80 -48 27 22 -10 72 109 27 2 22 -30 35 -115 24 18 -8 5 4 -6 -41 -17 9 -31 7 -17 44 -7 -15 1 -38 10 10 3 -14 8 -8 1 0 21 5 -1 -2 7 -12 -35 -11 -2 0 -13 8 -14 -17 79 81 -47 1 26 -5 1 -17 -59 -12 4 -5 10 -7 -22 -18 -22 -22 -14 17 33 1 3 -3 9 5 4 21 7 13 1 -6 -1 -6 85 -1 -2 5 24 79 -8 -5 11 82 5 -9 -35 -2 -16 -39 14 8 15 0 24 0 29 -26
87 -63 39 -93 -29 -26 49 7 -15 -24 -58 -124 70 43 92 95 89 54 -30 25 33 -125 -3 -72 -34 -117 87 -4 -32 -71 -71 -83 75 -45 -18 -65 -11 77 -32 -25 -11 -125 46 -17 77 71 8 -55 75 -40 33 40 79 -85 -102 -100 -79 -119 -39 -58 -45 -44 41 61 -121 1 -48 -44 -78 103 126 8 -18 29 -76 -2 -125 -35 7 -109 5 -4 95 50 -116 -17 58 -16 24 -89 -90 -93 -14 6 -62 -57 -65 81 39 -6 -63 -29 46 -62 33 -22 -9 -24 48 49 30 -24 61 38 -68 75 14 -33 44 47 81 9 -43 102 125 1 -2 74 58 -19 28 -27 23 85 -113 16 5 -63 46 13 86 13 34 -38 53 -66 105 32 -36 65 -4 -8 -2 -87 49 31 -16 24 36 30 34 24 -7 22 -31 -27 77 22 -22 -86 80 63 -49 13 59 48 28 -32 57 -1 -12 83 20 28 60 -27 -82 93 -10 -20 17 -68 -44 64 61 16 -18 -31 126 1 -79 44 -56 5 73 5 -11 -11 -38 -8 121 36 -12 -1 -31 -10 -48 55 -12 -33 -24 -62 -43 -68 1 -67 11 -84 -19 88 -43 -103 64 37 -54 -18 2 77 -37 43 -8 41 76 34 13 -5 -86 53 -128 -3 -26 -32 -20 46 -56 -34 70 18 -49 59 -39 -109 6 52 -55 33 36 -43 1 111 22 2 45 -10 -7 -39 -1 -28 17 -43 102 -50 -13 -64 4 68 -84 -30 -30 -63 127 -128 -74 85 -74 -63 29 -18 -14 -127 110 88 -32 -55 34 -19 -61 18 -101 -125 60 -20 -17 87 41 -7 -3 3 21 -121 -32 39 -117 4 -72 50 0 33 17 21 55 4 -9 -94 107 20 16 47 -18 49 -1 63 75 75 -13 20 25 49 -6 -37 73 4 75 -3 52 -19 3 63 0 31 -44 46 69 -39 -81 39 -45 68 67 -13 57 -18 -31 -41 47 61 78 -36 52 -49 93 82 -25 75 55 52 7 -73 53 34 -24 0 45 -20 -81 5 3 11 4 -21 90 -38 -9 -10 -20 -62 32 8 31 39 -4 9 -38 -111 34 -20 40 3 34 -47 -34 94 19 -111 -15 -32 -15 -15 60 24 25 20 30 12 -70 34 -2 -25 -59 43 127 -86 23 -35 40 24 44 86 -11 42 13 23 -59 45 28 61 3 0 61 58 -1 -41 20 -77 26 -16 61 70 -1 15 -3 55 19 -58 -65 63 1 -19 -77 92 -53 -7 0 -40 35 17 69 25 1 122 1 21 40 -39 -5 52 -23 -122 125 -21 27 -32 -75 -12 -103 -25 -125 80 -36 15 -68 -16 -59 6 -36 -8 51 -41 -21 14 36 20 -83 39 -50 16 8 62 -12 26 -65 56 -50 -72 1 -24 -58 -25 17 -34 14 -14 70 -85 -65 -49 -60 83 -73 -65 -16 16 24 30 -16 12 51 3 21 72 -47 84 -53 48 64 8 22 -14 63 -11 -25 -20 -16 31 -23 4 -84 33 -114 -81 -33 -77 91 8 -95 -23 37 -126 36 5 -75 -36 -21 19 -10 -8 -123 35 27 44 -17 74 17 14 3 34 39 9 -91 -88 -106 -69 -38 -101 -46 -23 44 -63 -14 89 -66 -73 -102 -65 -6 -104 -74 -103 -69 -81 -28 7 -26 15 2 66 -38 64 -86 14 -15 -2 -12 46 -22 -12 13 51 -93 -82 -60 -58 -4 0 32 23 -44 -38 -30 -113 -35 -16 -24 -16 -45 -37 -84 24 -61 17 49 -76 5 45 25 -70 87 -7 -18 -48 -47 12 11 39 61 -60 28 -7 16 -95 -19 -100 2 -36 68 -18 -101 0 59 -35 -75 10 58 -46 19 -12 17 -72 36 -13 -128 17 -13 62 -16 1 27 -47 15 32 -16 21 -6 -58 40 20 -23 9 38 75 -45 -9 -16 57 16 8 25 -30 -35 -42 54 9 -4 -4 59 4 82 25 35 37 69 -23 29 -10 -63 63 9 42 -42 -10 -12 19 4 -27 -84 39 -73 -18 -127 -31 127 9 38 53 19 4 -17 30 -27 -28 27 -82 -10 84 -4 -88 48 -12 -26 -40 83 51 -27 23 7 -20 -54 -54 22 70 23 -16 -6 64 27 29 -33 -23 8 61 -40 56 75 -39 79 -125 127 49 -37 -62 -8 92 75 -119 -115 -91 -74 -3 -32 88 19 64 37 13 17 38 42 11 -39 -10 -21 -65 17 -105 94 76 95 -26 -3 26 -36 -56 -92 -47 15 15 120 90 30 -38 9 -80 -104 -5 -32 20 77 -128 -123 -66 4 -127 37 -77 6 25 -104 -86 -23 -42 -33 -100 28 -46 -52 -123 85 -93 -27 -47 -57 -42 -63 46 58 -85 11 -64 -128 -12 31 17 -58 -17 -59 29 -2 7 58 -41 30 12 50 41 8 -24 -59 -118 97 9 107 71 25 18 -2 1 83 50 -6 13 -11 8 26 -56 4 14 -12 -127 77 -7 -35 110 60 59 4 3 10 -83 -49 -20 -21 23 44 -19 -34 -13 -102 -29 57 51 13 52 23 -35 13 29 25 -29 22 -46 -95 -16 -23 19 -34 -64 16 74 -36 -20 -19 100 49 -31 -15 -9 122 87 1 -22 -33 16 20 44 -67 21 -84 -12 57 -107 8 -42 -78 22 127 55 5 -10 -56 28 75 -50 19 -14 8 -73 -33 17 62 3 11 -74 45 35 -35 73 17 -52 65 -37 -20 -12 28 108 -4 112 -21 8 62 28 35 101 -88 -115 -31 -16 -55 18 -43 -26 -68 -35 -2 26 57 54 -18 22 32 104 121 -15 -32 -11 55 76 59 -26 24 -120 -60 -124 1 -79 41 -66 46 -42 73 65 97 -23 -16 -126 28 -37 -70 -11 -4 32 -27 125 32 -98 50 84 12 -16 7 -17 26 48 -39 -66 -45 -76 -15 -47 -28 -26 -9 -16 -52 -86 32 13 -73 -96 -53 -82 72 -86 -72 2 34 -65 -16 -34 17 -77 -12 52 -125 -4 7 -16 -15 -46 48 63 -78 31 -22 -36 127 67 15 -7 -65 66 -102 -39 -81 -101 53 -119 69 -26 -124 -96 -39 57 67 -7 -99 69 -19 12 -27 65 8 -77 -112 37 -72 -110 -37 40 7 -30 11 -101 -40 -20 -32 49 -17 -49 -26 19 46 -4 50 -7 -87 -99 54 -114 -42 -43 123 -54 -116 -5 -50 54 -24 29 75 -67 -119 -67 -30 50 -37 -96 -72 -85 -66 84 -70 -83 6 -63 -42 -26 11 30 -42 63 -69 -4 19 -70 5 -32 -52 -10 -31 1 -47 -100 61 -51 -70 50 -37 -81 46 10 54 -79 72 4 9 -104 -77 -24 64 22 -38 -26 -92 -53 39 -1 -24 -104 26 25 -54 -10 -91 38 67 32 -85 31 52 24 -69 -32 -105 61 0 77 40 -1 -1 -26 -37 6 88 13 60 18 -63 43 -53 -97 -105 43 90 51 -27 81 -31 -36 -65 30 -1 -38 -39 -29 -9 -23 37 -28 23 26 15 -85 12 89 -8 45 -51 8 30 -58 -34 61 -89 -26 -124 -100 -90 -52 -12 70 -3 51 -45 -32 -40 50 105 112 94 50 14 7 17 -96 -34 1 57 6 59 -36 118 -109 -28 127 -128 -99 5 -41 33 -73 47 127 115 69 28 -85 -4 40 66 84 69 22 53 32 74 28 40 30 -45 -44 30 46 89 34 -43 -101 21 68 22 127 29 -67 -43 -19 -11 99 -40 30 -38 -16 25 -56 -31 19 31 27 24 -48 25 40 18 -106 32 -22 -40 31 -28 124 -21 -42 45 122 -9 51 25 -126 -12 23 -42 39 -36 58 51 -6 72 9 -96 -78 95 -51 94 115 -45 -49 48 54 25 -54 3 6 11 13 -75 39 0 90 -4 106 10 -8 98 -45 -25 11 7 8 9 -41 20 31 -66 -2 -84 -13 34 10 127 50 5 89 -39 -68 5 50 63 90 -104 29 -7 -23 53 83 69 31 21 -36 127 -6 76 -107 -58 -42 -30 2 12 22 89 68 -70 -26 123 38 -112 -61 -55 -103 -108 70 -51 84 -26 39 48 71 -37 36 -18 -4 55 29 -53 38 87 126 18 34 -38 19 39 47 -15 -58 -37 100 16 86 -64 18 65 14 15 12 6 82 10 -39 -126 -20 -5 -29 -109 44 -65 -13 78 11 -123 -108 6 -25 -60 61 -49 -29 -97 -17 -103 -9 -54 13 -80 46 -128 81 25 -84 -11 -66 -42 -33 -11 118 21 -82 30 -14 -66 -125 -107 28 -93 -28 -36 -41 89 -56 79 -16 -87 -43 -43 -11 -21 -57 -44 -30 41 31 9 -69 1 -15 -4 57 25 50 38 -4 17 -127 -46 -33 16 2 52 24 18 23 8 26 -10 -104 -57 -14 -71 63 -43 -49 88 37 61 127 -127 -44 32 98 110 -33 59 -75 -49 6 39 -19 -9 -9 14 -71 -81 -43 -8 -115 45 56 -18 -83 24 89 -36 -100 23 66 -15 -19 -50 89 -23 -89 -19 43 -75 -48 -89 -26 22 -28 60 12 -45 -43 13 -52 17 29 30 32 70 -34 93 53 47 32 15 -58 -127 -41 -10 10 64 17 89 -128 -7 0 -33 54 55 36 -25 119 -57 -46 -16 -25 -23 -31 -117 -49 -10 -122 106 18 -68 -7 -45 64 -45 -89 -124 -25 -17 -57 -71 -62 -74 -33 -79 -83 -33 -52 -64 -36 11 -68 115 -38 -17 121 -42 -19 15 -102 103 40 69 -125 70 76 47 -67 125 14 12 -37 6 -101 15 -102 -89 30 -65 -50 46 -66 -44 1 52 -83 41 67 3 122 76 43 -22 25 50 25 95 27 -30 -11 -3 103 -48 -2 -46 -35 2 91 97 -35 30 59 -37 -33 -71 -75 -27 -30 -16 -25 12 23 27 69 7 53 8 21 105 52 -12 53 21 88 -71 26 -78 43 -33 -36 -23 51 -43 -53 80 37 36 42 13 26 -34 -123 -3 -42 -67 49 31 -54 -17 -39 51 -45 13 -100 74 -37 -12 86 14 -125 3 -15 -26 -48 -44 62 1 36 25 -100 5 26 59 -43 -9 50 -53 -29 -106 -56 43 -69 -7 126 -56 -27 -7 -9 -35 39 30 127 25 -19 -47 -21 -97 4 -3 43 -47 30 8 -107 27 -33 71 68 -87 2 65 -75 89 -109 7 59 35 127 -34 2 13 -77 125 36 112 22 -9 81 73 -86 -31 -10 -89 27 -17 -25 -6 -18 17 -6 85 107 17 82 -2 -107 -74 -11 125 -113 94 -58 40 -110 24 -59 9 20 -13 -23 22 -27 -89 -66 -11 -111 -25 12 -52 7 -20 0 29 36 5 52 95 25 -19 -61 62 -34 10 84 -1 -10 44 -91 -127 127 -3 -13 -3 -53 -54 -33 0 -47 -24 -12 -13 -34 -1 -32 -29 -35 22 5 -28 27 -10 104 -17 33 -89 -59 114 -51 66 14 -54 37 36 -80 51 77 -109 10 119 48 -42 -94 -41 -35 -53 15 62 9 -35 39 109 14 -84 95 82 83 11 -35 -21 50 -100 49 27 67 -126 -3 -31 16 -33 54 46 2 19 -100 107 74 6 61 63 41 101 124 3 -37 55 -15 -9 82 -44 24 -18 -34 -48 -55 -1 46 1 65 68 -4 2 24 -5 -35 24 -32 9 -7 3 -20 47 38 25 56 -40 105 -1 64 -60 -93 -78 27 19 11 79 10 -18 28 13 -17 87 -16 -59 -16 -17 -24 -39 17 -13 -16 12 -47 -8 -33 27 -11 108 -34 -27 -61 8 -6 38 6 28 -36 -53 4 18 -36 49 54 118 -50 -3 44 -31 -26 2 96 52 25 -28 -40 21 39 -62 26 47 49 -31 -54 9 26 10 -69 -23 -19 -31 17 -14 54 6 -50 -8 67 -41 27 67 4 -21 24 48 -50 28 16 -14 -4 21 49 74 -26 -1 48 -76 2 -18 25 -33 45 -61 -14 1 36 34 26 54 -6 5 -47 10 38 49 12 13 23 27 -12 35 -27 -37 10 -20 -5 -82 -15 4 32 -11 4 -54 15 -10 63 33 -22 20 0 6 17 -11 14 -4 30 -27 70 15 40 7 9 15 -26 -25 -35 29 28 53 -78 -46 74 -49 30 63 2 2 -27 -3 63 -40 -53 99 0 66 38 -86 32 -100 -25 -84 -100 -39 -46 14 -49 60 36 -9 30 -39 95 -7 63 -15 -45 -9 -28 53 64 4 -22 -70 -78 13 -55 0 118 -118 -75 -3 -126 45 32 -121 -7 -1 17 44 59 -95 -16 -52 -23 13 6 109 -5 94 29 91 21 65 -28 -127 -11 -26 90 18 -17 -6 -83 4 -17 58 100 -116 -68 83 -14 -123 105 -50 -34 -16 91 -7 -73 -41 125 95 81 -85 -22 16 -9 23 22 2 110 33 126 13 47 -41 -73 -24 22 -41 16 0 -44 -6 0 -19 8 126 77 -28 -38 34 -24 -16 69 -116 -17 102 35 -12 -13 -77 -11 -44 -120 42 -44 5 60 -32 57 78 -95 -74 50 5 127 45 53 66 -40 83 14 -36 30 85 23 -84 -94 119 67 -9 -123 -87 126 109 -3 9 3 27 127 127 -13 -90 25 -15 20 -13 -10 -9 84 -46 58 -30 53 21 -27 -5 -88 13 -55 -14 -12 1 68 83 53 -50 87 30 -45 -125 -80 4 -35 47 15 -25 -54 -87 -93 33 28 -125 92 -58 3 19 80 37 -31 -5 15 -1 -83 36 15 83 49 -64 -4 -1 16 10 32 -8 17 -45 22 -41 -76 89 60 -22 1 21 10 -3 -12 35 -74 -70 67 33 21 -127 -1 67 72 46 -101 59 -27 -16 45 11 -39 -11 -8 -7 39 36 2 -88 88 25 17 20 -24 88 -24 -26 -18 36 15 -7 13 33 82 63 3 22 -66 16 67 52 69 -12 -17 53 11 31 57 101 -107 67 11 -34 56 25 45 -36 25 52 -54 50 1 70 17 -71 -69 30 -2 60 -47 22 7 50 20 109 86 52 -34 -64 91 46 61 14 21 17 19 -34 110 90 -5 -70 82 82 63 30 18 73 70 32 32 96 57 -38 -10 -46 52 49 43 98 20 -2 127 6 47 28 55 42 14 11 77 -39 89 95 96 -5 16 -11 62 -40 -16 -19 -41 -50 0 31 17 34 27 -32 69 9 -24 43 86 35 45 7 -22 47 39 41 -8 -39 11 -43 -57 113 -24 32 -37 -109 91 -6 24 45 40 -101 -41 24 93 19 -9 16 18 55 42 86 17 -28 -41 35 -20 34 -31 42 1 2 -114 -48 -29 28 34 -42 -12 73 80 65 13 -17 127 34 3 24 40 8 -32 24 21 71 29 33 21 73 7 -28 -44 67 10 -1 -23 -54 45 35 -25 -57 -110 -16 18 1 -24 -16 22 70 -24 -42 41 79 -127 -13 -95 -44 -78 -4 5 72 -19 -68 38 -94 -10 -23 78 -14 -63 -86 -77 33 -23 -45 -5 65 -79 5 -42 -96 81 62 -41 -3 11 46 -2 3 -23 -125 -11 -122 58 50 -12 -63 49 70 -22 -31 50 -114 127 85 -27 5 -25 -43 7 17 59 -20 5 67 -18 -12 46 -22 -22 67 -2 -36 14 -34 17 -1 -19 54 -22 -5 127 -108 -26 13 115 53 -44 24 53 52 33 -17 -14 92 66 31 73 -77 40 91 -18 -54 24 1 -117 -28 -11 53 -47 56 20 -125 124 125 52 6 -43 -40 105 52 83 -23 -91 -12 47 -59 -18 44 -126 -19 -30 21 -47 64 -68 -112 4 12 -16 83 34 -89 -18 -61 13 -23 20 -48 39 -64 -70 -35 -14 -13 23 -75 3 -125 -9 21 -23 -118 -73 7 23 -35 46 -33 64 -35 -61 -30 -13 -66 -36 -17 -46 23 69 -2 -63 -8 15 -29 -52 -107 15 57 7 10 -64 -26 21 -110 -76 -32 -18 -17 -22 -25 2 -23 -15 28 -11 2 127 35 -127 -43 6 -33 -3 63 28 51 32 -6 -29 -118 -12 72 3 10 26 39 58 5 72 -47 45 62 -13 87 112 104 -25 49 91 27 -11 32 -58 54 -89 95 125 109 53 -2 -10 72 -85 29 82 7 33 13 -6 -39 10 96 -8 -9 23 -14 -1 32 -5 -66 91 -62 67 -36 -57 21 -37 -73 6 -59 25 -127 -1 43 -58 -39 -25 -58 -37 -9 56 -85 -104 4 21 65 -74 48 60 43 -58 2 -13 47 30 6 -84 20 -20 -4 12 37 -30 10 -3 -35 2 30 -29 -9 15 -91 -60 -35 -1 -5 20 -47 -58 114 23 26 15 29 -50 -20 1 -73 -16 -45 -25 52 88 -3 30 -32 -50 -63 -69 39 -53 10 -33 -9 -37 -49 -46 -7 38 25 -14 -33 -30 9 -69 12 -12 78 -25 10 -65 -45 -65 78 -22 123 30 9 12 -82 21 -33 -63 -112 -1 0 20 85 -91 7 37 31 16 18 35 27 -56 51 -29 1 16 -58 -39 3 -35 58 -3 -18 25 -96 89 -122 108 -2 18 -43 -47 5 65 -71 121 12 -113 81 29 -50 62 20 -48 -108 12 -35 2 20 -12 -125 -60 -127 30 10 -64 86 -9 -27 -67 -81 -8 89 -100 -101 47 35 12 -26 11 -60 126 80 -24 -54 76 75 49 67 -127 -75 -12 61 39 -4 -1 85 -89 37 -35 -87 80 59 -30 113 0 0 99 0 -6 -10 -26 124 28 -22 -7 -43 98 -33 -12 -128 116 -55 -39 107 93 -59 -77 -72 -23 12 24 -4 -42 91 -29 1 123 38 -57 -48 -76 -25 -33 26 18 -40 -9 -10 -106 14 26 -113 36 39 -46 75 97 -128 6 14 -11 -127 31 -36 13 0 -18 -42 41 50 -56 -7 -98 62 -10 32 26 19 -14 -42 -42 127 -43 16 67 -1 -56 4 -19 -75 -28 -44 -41 73 15 35 54 21 48 -14 50 22 76 3 -71 -45 65 39 26 34 -42 47 -53 73 -42 22 -43 -13 -72 27 44 50 -118 50 63 -16 -59 119 8 -12 -14 -56 -113 20 77 65 -82 -14 43 -37 7 -24 -61 116 -6 -36 58 -13 29 3 127 -32 -34 114 34 90 -15 -9 41 59 127 -26 46 68 -28 44 21 35 -19 -81 56 -32 -6 -61 -52 121 5 23 -5 6 27 69 15 87 -127 -117 -4 -8 -100 126 -2 -40 42 -7 -104 -127 -83 -85 12 -123 24 26 -36 84 67 -53 9 67 123 -86 11 -9 -24 72 -5 73 -9 10 -1 90 -98 1 -13 26 -44 69 23 83 -26 -62 115 68 38 7 -4 119 29 81 -21 -40 103 127 18 64 40 123 -8 115 58 98 -30 37 -38 -30 6 23 -79 -22 38 42 -17 122 -63 -48 45 59 22 -76 32 72 116 -3 39 76 70 -97 113 -33 11 39 -126 -11 75 -55 -30 -22 -67 -66 -6 -1 -36 -15 -79 -68 -18 -55 46 127 71 116 10 65 65 -30 23 -39 -75 -42 -6 76 -33 125 -12 46 1 -3 -126 53 22 -53 66 3 -25 0 -18 -6 -11 -17 41 119 -32 -53 -33 126 -83 -4 -3 -14 -37 21 -8 -13 24 21 70 -8 10 47 10 67 -26 -28 126 -50 -65 127 -101 91 86 -32 -26 75 22 -126 44 5 26 20 30 -26 59 -72 -43 -80 -9 126 27 -4 -3 77 -20 -77 -9 43 12 11 -37 -24 43 82 -121 39 11 -76 -34 56 7 17 -121 -116 -7 -73 -125 -92 -47 -37 -52 -127 -89 23 -41 -78 37 25 -101 51 49 -23 -3 53 -5 124 -16 -46 16 -61 -89 127 18 -91 -13 46 -19 20 74 67 -1 -42 35 21 82 23 -121 51 78 0 0 17 127 10 26 12 -12 66 18 34 -63 74 -32 -115 -70 29 -25 12 -5 64 26 -105 -15 60 -22 22 4 51 0 -20 95 -44 -4 -82 -51 11 -8 17 64 30 45 22 35 -30 57 -44 17 -28 49 -41 0 -12 -18 -6 35 -22 -11 9 -89 24 -22 15 22 -13 -28 22 21 46 15 14 58 -49 -36 10 74 -84 87 25 69 -21 -17 -27 1 -15 4 -11 125 46 -75 -64 -2 -14 -17 115 25 74 -43 -22 -12 -72 4 21 -32 22 18 -11 50 49 -66 87 -48 16 126 40 33 122 -44 16 -37 -50 -39 -29 55 79 -3 42 -11 -14 -40 93 -37 125 -16 -30 42 -14 10 44 58 -76 -62 -82 -57 42 20 9 -50 58 67 35 -30 12 -3 0 -42 32 56 -19 49 -10 31 -43 -70 63 -83 -2 -10 37 17 -13 66 92 -9 -13 -13 68 70 19 -61 65 53 0 -64 23 -15 -128 77 42 11 -21 32 -38 36 39 4 15 11 -41 50 -85 -71 40 15 44 23 -4 35 48 -17 -13 24 47 -27 -8 -126 -120 -85 49 -69 -16 3 -71 -81 -55 52 -46 -27 -54 43 13 -15 -40 13 -59 19 -34 17 38 2 -76 -14 -30 4 71 -35 15 29 38 29 18 -30 -34 -51 21 -54 -55 127 5 -1 -29 -15 33 -125 56 -6 39 4 -68 48 -46 -5 -8 64 127 6 -13 122 -22 23 -19 29 80 34 -58 0 -50 61 -49 88 -22 -88 70 -70 3 -36 -37 -16 -3 0 -84 30 21 124 -32 30 92 16 -2 -46 15 17 -47 87 -12 48 10 -123 1 35 -90 74 -32 -53 32 44 -118 28 0 58 1 -113 -18 30 -38 -32 45 -127 -40 25 -26 -101 -22 30 -99 -53 -65 -13 -19 4 -114 -8 51 3 -13 -18 -87 25 42 89 -34 25 -65 82 -126 -63 -90 -40 44 -75 -54 -40 -93 -72 -99 -47 -68 -74 -122 -15 -122 -58 50 68 62 -41 -78 -29 -36 -50 -119 16 -101 -19 29 -84 -61 -8 9 -56 -22 -78 -90 -31 7 -3 51 -6 33 -36 -36 90 44 84 -17 24 -106 -31 2 15 -13 49 23 69 60 -2 61 17 -39 -60 -82 22 55 25 -6 12 80 25 -10 -1 -95 -68 -24 111 40 -7 101 89 -51 69 3 41 -11 9 -12 -3 -89 -53 50 34 -62 13 -42 -12 -114 -15 -39 -76 -50 -39 20 -54 72 48 -16 18 -28 -17 61 -67 38 -48 -46 -122 19 -62 25 -14 -66 -104 19 -6 -39 -23 73 -26 4 -23 18 -24 -5 -1 29 5 -9 -104 -69 7 -92 52 -116 -119 -83 11 62 -2 -49 11 -41 10 -33 89 -107 -52 54 104 -128 119 -64 -30 26 -41 -54 51 97 -49 -15 57 14 -3 -128 127 30 -126 -32 35 -8 -10 77 -44 24 47 -117 -36 -33 15 39 54 -125 -24 100 -89 -124 57 74 -125 76 25 78 -84 9 -41 -45 46 -31 8 -1 22 -22 -72 -75 -32 -30 -20 -66 -42 -27 22 -125 65 28 -11 92 30 -5 -31 99 -18 15 39 -29 44 -44 98 77 -16 -78 43 20 -10 23 -12 -45 123 125 0 -47 38 56 -35 108 76 -11 -75 19 -47 -6 -30 -31 21 30 -79 3 24 104 -44 62 -60 -126 -128 44 -126 -28 90 4 51 30 81 -60 -48 -40 -5 -4 61 93 42 -6 -124 37 -25 -53 29 -35 117 -58 7 -23 -6 18 -62 44 -18 12 42 39 78 -51 -64 60 -21 58 -5 -25 20 -28 37 67 -79 -37 -75 -71 -28 4 -33 -4 56 -37 12 -67 41 17 31 71 -2 29 -4 -24 7 59 51 68 4 -13 106 63 41 -65 24 18 -21 -65 39 -84 66 108 4 40 60 28 -28 11 -48 -14 6 -44 51 -38 27 -18 -74 14 -41 -52 100 44 4 24 -5 -21 23 73 -10 26 -18 -16 53 55 43 6 -68 2 -41 71 -38 -55 28 -36 7 80 71 -43 -29 77 76 -68 -115 -13 -11 20 22 -30 -22 98 -37 46 -124 -2 4 102 -6 -41 -17 31 54 16 -43 38 -34 11 -31 5 -22 70 -44 -4 48 102 42 10 26 -1 37 -29 -33 52 -104 25 0 94 76 40 68 49 89 -56 74 43 43 14 65 -7 -80 57 104 -57 35 -45 37 72 -68 -85 29 2 34 75 90 -56 -9 45 101 1 -52 62 -40 28 9 -30 0 14 -78 53 54 35 -40 -11 -73 8 -5 40 -58 -33 2 4 -8 -79 -78 12 21 -4 124 1 0 -4 10 18 -22 -8 9 -29 1 59 -88 -103 50 79 -29 67 -35 -89 -46 73 -63 -125 -120 68 81 -43 -13 -107 -38 1 102 -53 -75 22 95 -89 -55 56 -18 127 -19 25 52 -70 3 -74 -122 88 71 -5 22 98 -42 -6 11 -30 62 8 7 -86 -50 20 8 95 -72 -125 73 46 15 20 117 11 -56 121 -13 100 45 -16 3 1 -78 95 -115 -13 56 -23 45 40 -14 -52 9 -49 66 -17 5 66 97 16 -27 -94 76 -17 -23 15 69 -3 -100 -100 125 33 -39 123 -77 -81 6 105 -52 0 -47 -3 19 -71 -38 123 -31 25 121 -7 111 73 126 83 -11 -125 53 -12 58 40 62 -20 -56 -43 -72 49 -9 -68 84 -11 126 49 57 -118 -105 14 10 98 -5 -54 35 25 -123 -6 -35 44 -5 36 117 1 66 35 -20 -32 -39 71 -19 41 23 26 -45 42 -4 28 47 57 72 -12 120 9 -56 -107 -53 -64 57 -17 -47 42 -46 -34 -31 -14 -79 -126 12 -127 17 -116 -124 41 -123 -10 -9 -58 -62 15 29 -110 127 -113 -126 127 127 -35 -36 -4 -82 -21 -128 52 56 -25 -8 -3 -67 35 -24 -15 -89 -114 -16 61 53 -1 12 107 -16 -9 42 -128 -33 -28 124 -71 -28 68 -77 126 -12 55 62 7 -127 62 -37 -25 -19 28 12 12 32 -72 12 -40 86 -85 -99 -65 -67 48 -27 -68 60 44 -31 67 108 -58 -36 49 -75 -27 -35 31 55 43 -108 -31 16 -78 121 5 36 127 0 -18 44 -16 -61 -112 -77 24 125 4 78 62 21 78 28 -67 -18 28 54 29 -72 127 91 -1 127 -83 -40 -35 14 119 -4 -56 40 38 23 -4 -16 5 123 63 31 91 -41 102 48 25 -56 124 -39 34 122 18 -4 -86 89 -8 -30 -1 -124 -8 16 -40 127 -110 22 17 -5 -9 -96 41 -116 57 44 -82 58 -12 -55 10 67 37 -104 -18 2 -21 61 -10 87 68 -44 50 13 14 58 78 22 -126 -11 -23 -66 -53 -14 -7 6 -7 -4 21 -83 -107 94 -89 -36 9 -73 -23 -33 -90 -1 66 71 83 -2 -34 -79 83 59 6 -17 1 -39 71 117 34 19 -35 -21 29 -10 63 127 -62 2 126 -11 33 -63 41 -59 -26 13 -10 1 -80 -61 -15 1 83 126 -91 39 22 12 -62 -2 -65 9 -27 -55 -45 -66 18 -118 99 -95 49 76 49 15 65 -25 -24 -44 -59 32 -15 20 17 56 -47 -128 -55 -29 36 -38 99 -7 10 -42 33 -50 -22 37 94 28 -66 4 29 78 51 19 -101 125 -59 -96 -29 -62 33 2 24 -5 -116 -71 8 19 -24 -123 -74 18 -1 -42 109 13 16 -21 -10 -52 48 5 -40 12 25 -126 -63 82 7 -60 -125 89 -127 88 89 123 -1 26 8 62 44 -20 -2 -70 88 -9 -33 122 -11 -43 55 -97 20 43 -118 15 -5 37 -57 -99 48 -9 78 -79 40 -36 -87 -31 10 -128 34 -85 -13 44 -45 -76 -2 28 -3 -19 25 -66 81 77 -14 -24 -14 -37 8 -35 -77 -34 -69 -15 51 -72 -122 -74 19 -5 5 29 -125 28 -94 -83 -78 -92 -1 15 -10 -125 44 -62 77 -12 -64 -103 -1 16 59 -18 72 -124 55 25 -23 -121 117 11 -23 -12 -6 127 21 -14 -22 -98 84 -57 30 -34 -125 6 -19 -57 28 40 50 -37 -48 75 73 57 -4 -29 99 9 -70 -5 71 -45 -34 -49 -50 38 -45 -41 37 -93 11 -25 -64 21 -30 -50 -51 17 118 -3 -70 -120 -62 -36 44 -47 -26 -19 39 -21 -126 -92 17 -127 -37 51 14 1 6 52 -18 -43 -76 39 -27 4 108 22 -42 6 94 78 -67 -53 -34 -53 -15 -13 68 -21 -17 -76 14 125 27 -73 -12 -77 -1 -118 -50 -11 -4 86 53 34 50 53 -19 46 1 -11 7 9 0 70 -83 9 -15 25 -8 -14 -28 47 33 -8 -22 1 4 -3 35 127 -5 -47 126 28 -15 99 -13 52 9 -67 -47 -57 3 -99 -46 -23 -123 -93 45 16 124 -127 -18 80 -62 24 -22 6 17 -126 -68 -126 71 -35 91 127 17 48 -21 -58 -115 57 0 44 125 36 24 -37 1 -80 -18 126 -98 -45 -1 -50 20 73 57 -108 -26 -53 44 90 -24 -124 27 100 54 -31 79 38 127 -99 -37 2 28 45 -39 52 27 -105 -52 -58 -17 -66 -41 96 -91 50 -62 44 -33 49 44 -128 -126 -9 -122 -4 -124 -14 19 -127 78 93 24 25 -11 30 -109 14 17 -122 -58 -51 -95 31 -7 -111 93 35 -98 1 -82 -60 34 23 -31 37 -74 -102 -59 -58 36 97 -46 5 -106 -127 -55 -97 -85 -73 -87 81 -43 44 -84 -105 -126 -77 1 -9 -50 -33 -32 14 -123 -8 -78 -9 111 -21 -80 -65 -20 36 -67 -1 -49 -79 -58 -1 13 -103 -2 -15 52 -18 -61 -38 -42 75 -52 -117 10 -122 65 22 -108 -41 -24 -125 -25 -39 7 9 19 -120 -14 -11 -31 -20 119 -57 91 -58 1 18 -85 -81 18 60 114 3 -36 -20 127 -107 -40 34 -21 -123 71 108 -21 -23 -56 -31 -7 -64 55 -62 -107 -22 78 40 -19 -8 -3 -75 113 -16 -31 -47 -57 -121 -106 67 -77 -100 -5 -126 -127 -115 67 56 -46 85 -39 40 -11 16 -23 -34 -94 30 12 -17 -24 22 -40 98 -12 86 -47 77 6 -26 -23 19 37 -40 -35 1 30 36 -34 50 -27 64 -55 56 -33 95 39 10 -8 -4 15 -76 49 -70 -59 -47 -2 41 35 -31 -16 -62 -9 -128 -47 15 17 23 -56 -28 -33 22 18 -33 -12 -5 -59 -13 19 68 19 -14 127 -85 -22 -126 20 -58 -59 127 -31 20 6 22 -14 127 8 -41 -9 16 -29 -26 18 -46 36 86 28 -16 51 -70 61 -39 61 92 14 -48 -18 87 7 -127 14 -5 39 123 73 91 -90 -122 -66 96 60 43 -128 119 66 1 -47 -50 16 -47 22 15 -33 14 10 -47 112 -110 20 -39 127 68 -52 83 13 -39 -51 16 -71 61 -66 -126 77 -34 -36 -9 -32 71 -44 -89 41 -95 -38 -27 -128 38 31 1 -56 -21 23 -88 -80 26 -30 -57 -22 18 -38 -34 -8 28 -26 -40 -41 15 99 -61 16 21 23 -50 -39 -55 26 107 -45 -47 -53 -24 122 -76 -41 48 -28 11 -32 112 -122 -12 -13 34 -52 -52 -91 4 6 -41 -95 26 -123 -37 -72 25 64 -1 39 15 -58 -74 -32 -39 -103 42 -29 126 -10 -20 4 -13 -2 -44 -62 -1 109 19 -124 124 -77 0 -9 -66 3 -55 17 2 15 16 -35 1 -8 -70 -26 12 -8 -25 20 5 -2 -35 -48 38 -2 22 -32 89 2 7 -4 -33 7 3 -15 58 -52 -5 -11 -17 0 24 -53 -31 0 -6 -3 -22 -33 -57 39 -82 -45 13 50 2 6 -3 -4 -1 1 -127 56 44 -21 19 -86 43 14 -50 126 0 -24 3 -51 17 15 5 -35 -43 -52 55 76 -16 10 -50 -6 -14 62 -56 -39 11 -60 6 -125 -28 -24 4 1 -36 97 -26 24 -18 -3 -102 36 9 47 89 24 11 -46 -103 8 -2 20 -75 7 64 28 -90 -14 13 -2 -32 -10 3 -53 -13 26 -7 -48 -91 18 44 23 -43 16 24 -67 -5 42 -7 64 -118 18 -26 35 -2 -19 52 8 21 -30 37 28 -5 -36 -22 89 23 -25 -18 125 38 38 58 -16 -50 -60 22 -68 47 -86 -8 5 125 -119 52 19 -54 -65 48 92 39 65 22 8 59 -4 80 -124 74 59 -21 70 14 -52 10 61 18 35 74 -71 12 -38 -26 40 -2 35 88 -9 12 41 -21 -51 34 79 -110 -50 -57 -111 117 -3 -27 -75 -22 -81 2 13 84 -12 17 -28 -63 -10 -110 -23 -16 -25 -19 -35 -35 65 -51 -55 -45 -69 -4 -58 37 113 25 0 -63 -50 27 2 12 91 11 -49 -34 30 -5 -38 -9 -62 -1 -61 -21 120 -14 78 110 -73 -43 -20 -56 -14 18 -111 -56 -32 11 31 26 -20 45 32 -13 -15 -51 -35 45 66 -11 84 -5 -83 -3 73 1 41 2 -85 22 60 14 -32 -5 43 -111 -13 127 -7 -27 -3 -33 -10 -12 -22 97 73 30 18 -116 -74 -84 62 53 -58 -127 -90 -61 -30 -61 90 6 -14 55 34 -34 -17 -36 -9 -8 -10 -20 118 42 117 -8 16 -110 45 -83 -65 57 22 21 -125 -81 -17 -4 54 3 63 -40 -9 41 8 89 1 73 -51 103 21 -88 1 -61 -44 -1 -22 65 31 -26 19 23 -21 -98 -88 42 6 27 122 -41 36 -10 99 -21 -45 -47 -11 67 1 -23 -89 61 -5 43 -7 85 7 118 -3 58 16 35 33 -6 -3 41 -15 -32 22 -27 23 118 22 16 -90 -101 -29 15 -52 -127 51 32 -52 10 71 -83 -6 15 -1 -24 30 -43 81 -69 19 -48 -41 125 -72 54 -126 -36 -11 -2 87 32 18 -12 4 -13 55 52 -88 -94 -83 -7 63 -91 -15 -67 8 84 -29 -73 126 -44 -78 35 16 -30 -128 -42 19 -55 -56 46 -69 -17 -15 -65 -7 -52 -18 127 -114 -47 -41 -38 23 5 4 88 -33 18 -128 -128 -117 -15 -127 -35 -26 -37 -17 49 -24 -11 -36 -26 91 53 -128 -121 -10 30 25 102 62 -33 5 -43 -32 -82 -100 -58 3 -110 8 17 76 -51 -30 74 -4 6 -30 -20 -93 -72 14 16 25 39 -25 -127 23 -30 -12 51 53 -99 -10 -14 -22 6 97 -36 -101 -8 4 -54 108 60 -116 26 1 -108 97 -13 -30 114 -3 60 -28 -117 43 -19 -14 16 125 58 18 -55 62 -27 59 26 -48 113 19 -33 -70 -73 100 49 -118 5 -51 27 15 50 -90 -31 15 -28 78 -1 -63 14 112 64 62 45 -46 17 69 -8 50 51 88 50 21 21 65 79 119 -33 -62 -11 -54 71 -51 -86 84 -29 -27 -88 -94 -20 107 -78 -56 -124 -18 -48 119 -9 74 7 -80 -8 -73 -128 127 92 123 -112 -128 29 -125 -46 77 30 -88 36 127 -65 -48 125 119 50 127 105 77 -50 -110 -17 7 -87 -127 51 -77 -14 49 124 -13 -120 31 127 8 123 62 74 64 56 4 -4 81 16 -12 80 14 127 19 -63 117 -51 -101 -61 -127 -98 86 89 41 127 122 -17 -57 64 10 66 22 35 -5 26 -36 4 13 16 48 -108 61 72 44 4 -2 -15 -59 26 -74 19 31 -52 39 -45 -30 27 2 -35 -47 -8 104 34 -30 4 -40 -22 11 11 -68 -23 -64 2 37 -79 7 -11 -91 -19 28 -24 -88 23 38 3 -101 23 -116 2 26 -47 -43 13 48 18 57 -33 -10 -8 38 -16 -60 -74 82 26 -9 -5 20 29 23 66 -21 42 7 -10 -20 -44 -61 2 -8 15 -29 46 30 -44 -35 65 -37 -51 -38 -18 -75 2 27 6 58 -66 -110 -28 12 -21 -79 33 -17 -77 25 34 -44 33 -43 16 93 -19 -12 28 79 -92 27 69 -9 -92 34 -10 5 -46 125 -57 -89 8 -38 58 -7 127 -38 108 42 112 26 30 -14 38 41 96 -22 8 -45 53 39 35 55 -44 -94 -56 86 14 -1 48 0 0 -56 55 -81 17 11 -57 45 122 -66 -27 26 -33 -42 37 -36 52 3 56 -50 -19 13 56 25 -44 22 44 48 47 5 -59 -2 20 -85 22 95 -29 -73 12 0 -49 78 70 -1 -41 26 12 -35 53 -87 -41 -60 -29 -20 56 13 4 10 54 -25 -83 7 4 -54 28 -4 -36 -19 46 22 53 4 -2 -15 -52 -42 8 78 27 -27 -52 91 2 -15 -26 19 -89 38 -6 77 26 -25 -57 -39 27 77 -31 59 -12 21 9 -27 29 14 -20 52 11 26 34 -49 -1 17 -6 126 -15 -22 20 -58 -26 96 93 -75 -39 -39 0 109 -94 30 -76 107 28 10 12 -123 11 112 -23 2 7 -6 -2 -29 -57 83 81 -75 -41 86 -17 56 -27 27 -74 -61 -41 -21 -51 102 88 27 81 -123 48 -58 -87 -57 93 53 60 78 113 -106 -6 46 8 25 85 -27 -16 -52 15 -70 83 8 -127 -22 77 56 102 -72 -6 42 -86 -44 -57 40 -19 52 115 -51 -25 10 -34 -57 -126 -49 125 81 -22 5 -63 0 -23 -17 35 3 14 -65 -94 -59 14 3 -126 32 96 44 93 -22 -91 -11 -44 108 22 -82 39 20 42 61 8 24 9 107 -2 -16 29 -45 6 126 28 16 31 -54 -55 -31 -34 -56 39 -41 -35 34 -66 -6 -70 -31 68 17 102 9 -25 -26 78 74 126 -15 -20 42 62 -78 121 15 -50 -23 52 -48 -55 106 -10 -57 -34 -14 92 -77 3 -19 -90 17 16 -81 -11 63 -1 -104 81 45 22 34 -39 -104 11 51 72 -32 -51 34 4 59 17 35 19 -16 52 -5 22 49 -1 -80 1 -11 -45 51 2 52 -55 14 -8 49 -66 -41 36 9 -66 -27 6 -4 -28 -69 39 54 -128 1 44 86 127 -19 -29 -67 16 -38 -19 89 29 -7 60 -51 -63 -59 40 -107 22 119 42 17 54 -71 114 -82 53 43 16 -60 3 6 -118 -21 13 114 67 114 29 32 -11 70 -86 87 6 -54 -41 -44 67 25 -30 11 -12 16 127 2 -25 25 22 -6 -100 -3 42 -91 30 126 107 37 28 -20 16 -66 126 20 31 -35 28 -5 -98 38 -14 -37 -100 -11 74 -15 -21 79 -47 23 -39 95 29 58 -36 38 -37 83 21 112 106 54 51 -23 107 -61 101 58 -36 -27 -56 -2 -58 -8 17 46 -17 65 -54 35 -13 -11 -66 7 11 53 -26 -4 46 -65 40 -89 126 73 -74 7 -27 59 -4 89 59 59 111 69 -115 48 -65 -110 -19 111 121 -32 91 73 -111 -31 -87 34 65 3 120 83 -3 -122 -67 26 8 48 35 -35 -100 49 45 94 -10 -10 26 -36 45 -98 -105 -35 -21 -106 74 31 -13 77 103 11 20 42 -42 10 32 56 -46 -11 -52 9 -16 28 -63 -9 27 -33 -22 -68 67 11 -127 114 -3 75 43 -4 42 -70 -52 -36 -58 -70 16 -18 17 19 71 -77 -45 5 -91 11 -10 12 -7 -2 -13 71 51 -119 21 -15 53 114 -119 117 97 76 53 4 -16 -6 24 -18 -17 15 -16 -76 0 49 -32 21 -55 6 -3 115 -126 24 21 -128 39 -43 65 28 63 0 -34 -52 -65 -113 -31 0 39 -48 -48 35 -3 -35 88 -92 -8 38 -25 -12 64 9 -42 24 -69 44 27 -2 -19 6 -60 -105 -70 -30 -56 2 89 124 29 12 54 -13 54 15 -117 -31 -14 98 -98 -44 -13 69 9 29 -17 26 37 -38 37 23 -54 38 11 7 41 69 45 -87 27 -85 20 1 43 64 6 -14 -113 48 46 -29 118 -23 44 -98 127 62 16 -107 67 71 -27 -30 -45 -126 -2 0 18 -40 -6 25 70 115 40 -91 -45 122 27 86 54 44 93 -27 87 -31 13 -8 70 -44 -42 45 -17 -122 52 -83 -83 -127 1 -24 35 17 31 25 -71 28 -31 -78 -44 -128 123 -124 -127 -6 29 -61 45 -37 126 103 -30 -57 21 -54 -55 54 -92 -56 -12 31 28 -38 -102 2 -88 127 43 62 -113 19 92 -35 61 -81 63 -11 -7 -66 -48 -63 -43 -6 1 7 44 -29 -68 127 76 -124 -1 119 45 -11 -16 -29 7 7 1 -119 -1 23 -74 125 36 -122 121 -49 15 15 15 75 3 116 13 7 -106 18 -5 -59 -11 -15 -102 -6 97 -46 -125 -37 -20 55 -52 -96 -121 43 -43 127 17 -126 44 -63 -22 -16 -12 -71 -69 -40 -32 48 67 48 -36 100 46 67 66 76 45 -20 28 -14 -121 117 -57 -42 41 -63 55 -83 -82 -33 -124 -22 -23 115 40 96 -127 108 27 0 -97 65 -4 -114 -125 48 -25 10 126 -6 -33 -31 -128 -44 -113 -126 -14 -4 90 -128 70 3 6 -48 46 -12 81 67 -65 25 -19 -121 -38 28 73 11 8 -77 -68 -123 48 9 31 -48 -44 -127 100 -79 124 126 127 -127 119 69 16 -32 -24 -1 -28 120 24 -81 2 16 58 125 48 -60 5 -46 -33 18 13 -108 126 49 -15 -9 38 30 126 -46 12 -15 -32 55 -118 48 -56 107 -45 56 77 -71 -14 -15 33 126 74 112 -50 23 19 -79 -1 -50 39 52 103 5 28 7 24 -76 -112 -47 -6 15 -84 84 61 16 50 1 27 18 49 10 -45 -36 87 -67 6 1 -125 -35 -18 24 49 14 -94 43 26 -52 -18 115 120 -79 44 0 -40 116 -126 12 38 -86 -14 28 -11 -24 44 33 -65 17 -43 -53 3 45 -17 32 -51 64 70 93 21 2 39 -40 -5 38 62 -46 8 -31 4 50 -46 -3 29 48 -29 30 -18 104 21 11 12 -6 -11 106 24 87 33 58 -23 -30 -66 -93 21 -16 -65 10 1 -32 -7 -21 0 30 -61 127 31 0 -7 -12 -127 32 -1 -44 -15 -55 -71 -37 40 13 4 -76 2 26 -15 -40 -82 -12 70 38 -2 -108 -50 -21 -20 19 35 64 37 -72 17 44 42 116 44 49 -13 37 9 66 26 7 20 39 -32 45 -57 -24 16 15 19 24 -11 -62 -74 -8 -81 -5 17 40 -10 1 -16 31 -37 16 -7 -59 -70 -15 -21 16 -67 -19 -31 72 6 1 -13 -95 70 24 31 9 26 20 -1 -127 39 -4 25 -10 -56 -39 13 -48 19 43 -40 19 74 67 -13 -5 3 -40 -13 0 -19 2 -9 16 86 60 63 -47 -2 45 -15 22 -4 64 -31 29 -47 61 -45 27 95 23 71 -43 -33 -19 -31 47 -123 -27 33 -34 72 -102 -40 -29 63 -97 39 9 127 52 -91 -3 22 -96 104 -25 -7 -1 51 5 90 6 8 -3 -13 -10 74 -20 36 0 62 28 -84 10 127 116 24 -106 -2 108 -22 124 -11 89 54 -61 -5 69 -105 2 -22 -45 -43 2 -20 -26 5 -35 30 -89 12 3 31 -4 -65 -33 34 -25 51 3 44 -90 -64 -74 -71 94 -59 98 21 70 25 10 44 18 -13 -123 -126 67 -122 -38 -91 -61 -27 -45 -57 -20 -50 -13 1 -108 -43 19 53 -4 82 30 46 13 33 -37 -55 41 8 -17 -7 62 -20 63 17 -57 44 -29 49 18 -23 -56 -4 -8 -57 -49 -29 -54 -104 -114 16 48 9 -22 54 -46 5 -101 9 73 113 -10 4 -24 16 -57 -84 -125 24 -45 -1 -18 19 -111 -9 33 -65 1 -45 -4 -22 10 -9 37 18 -103 28 -28 -73 -35 -5 -79 -44 23 13 25 -50 -41 4 26 121 32 51 -26 -36 -76 0 44 -34 75 -20 -26 -3 65 -31 -98 -117 -71 -97 -87 24 87 1 35 -125 -35 68 72 125 -8 -7 -26 -21 104 19 15 34 -91 91 44 -118 -37 13 63 54 18 116 4 52 -75 9 21 -113 -81 43 2 -5 39 -6 -57 11 5 54 19 -24 7 0 -22 41 -52 86 -45 -13 -44 27 -96 121 90 75 -30 -29 24 9 0 -27 24 -22 25 -15 25 79 0 23 45 -49 -59 68 -49 12 -6 21 -119 88 55 -6 89 -44 25 -55 8 21 -3 46 -1 -28 0 9 42 18 -25 -4 104 126 -25 62 25 13 43 51 71 -17 1 1 72 63 -45 -20 81 114 -5 68 39 56 125 -62 59 70 45 43 -3 10 71 56 28 16 -67 16 -56 1 31 -30 60 48 -76 -1 -10 -12 65 -37 5 14 -17 105 -35 110 22 -7 3 110 125 31 48 42 -3 83 -26 -30 27 -35 86 5 63 -9 18 -51 100 29 -10 8 1 1 77 -13 35 29 11 88 -52 14 -66 -66 -64 -12 -4 -51 -27 -4 13 -69 -55 60 -2 8 -11 -8 -8 2 26 26 58 -45 22 76 1 -33 10 -58 -15 -40 14 -11 19 23 6 45 -42 31 13 4 31 -27 83 -5 18 65 -2 49 -5 -19 22 -80 8 25 33 -67 -1 57 -19 -4 48 -46 3 -34 18 91 34 -20 -24 -11 -33 -15 -37 8 -37 -67 34 14 27 1 31 3 19 47 14 43 8 -41 -8 -10 -62 -55 20 47 -103 -29 -60 22 -40 64 66 11 77 12 58 -21 -62 -2 42 -29 -32 -92 50 16 10 41 6 38 -27 -62 -1 33 78 62 -17 -73 14 -4 76 31 -126 21 -22 46 16 -29 1 -4 -32 18 -128 76 59 45 -28 -42 3 4 78 53 8 -6 -43 -14 -13 57 16 74 25 -29 -38 -12 -6 -74 84 -5 40 49 -52 3 -12 0 67 -13 1 -5 11 114 -49 116 -113 70 29 -53 125 -9 46 5 -86 -83 -86 41 111 46 -61 127 -37 5 -4 4 -25 64 26 62 56 27 122 37 94 105 2 -19 -16 120 1 -52 35 47 -15 111 -55 17 71 -10 20 78 68 19 23 12 127 -97 -37 126 -89 -126 -19 -125 -17 -28 12 -40 3 -20 -113 121 74 -26 -127 -58 -12 37 16 22 -111 -93 -42 -10 -52 44 0 -25 -84 85 31 -68 -1 -9 -125 62 57 -36 52 18 20 2 -82 20 68 -36 -38 -32 26 -37 6 -25 24 30 34 -125 62 2 -15 -1 -17 15 54 -46 38 73 16 61 -21 83 -14 31 -89 -39 48 50 22 -76 23 120 -112 2 -69 -69 -31 -22 35 1 44 126 -64 83 61 -52 -62 -91 28 44 21 30 -29 -117 -43 23 9 -33 -127 36 -66 -22 -63 32 -92 62 -29 -87 -127 -7 112 127 9 9 -1 4 61 -92 11 10 -128 27 -104 -82 -27 -30 -54 -24 11 -51 59 43 -70 52 13 -7 123 -127 32 -6 44 -59 83 -127 -1 119 1 -80 82 -37 -59 69 35 28 -52 -39 65 117 -126 -64 79 7 -8 100 127 20 125 24 -78 46 -108 -80 124 -5 -9 117 -37 -82 0 14 1 42 -53 -67 -93 -60 44 47 -47 79 127 -25 -126 16 16 -12 -117 -57 -4 95 52 70 -45 -53 -110 -128 126 42 -58 22 -28 22 -80 37 1 -30 127 19 22 33 -126 1 11 26 126 -23 49 -87 38 16 14 -87 2 27 104 -73 -28 15 13 0 -13 -14 47 17 119 103 -116 25 24 10 -119 9 78 -1 88 -63 43 -59 4 42 -1 52 8 -22 -34 -123 -35 31 -1 -82 26 -31 97 47 19 65 53 123 -95 -40 0 89 28 44 -32 51 116 29 101 36 -25 70 100 40 -91 -24 42 36 35 -1 -43 44 -82 61 90 56 6 -72 -70 103 123 -19 -49 -98 -6 28 91 62 -40 125 -83 27 16 6 81 -16 69 59 36 64 -47 -92 41 -50 62 -14 58 -17 -49 123 -23 36 64 49 54 13 -57 56 -28 100 16 38 63 -93 42 100 -39 -74 3 38 10 56 104 9 -52 -18 -1 54 54 -32 -49 -35 -98 -112 29 -63 -26 -15 32 28 28 -18 10 66 43 -51 91 -112 40 -43 -54 59 69 -78 -1 -47 -24 30 3 -42 46 17 -67 51 55 17 -27 -28 77 64 36 5 -51 -36 51 126 123 52 94 48 -31 28 58 54 36 -27 -89 -43 100 61 44 16 80 41 20 33 63 7 62 -17 5 34 68 -121 114 71 -114 -12 4 -75 -7 -12 -44 48 -23 -56 -11 60 45 26 13 -79 116 118 62 16 14 5 20 52 -21 70 8 50 127 55 73 5 27 63 18 45 -127 -9 -85 -10 43 -44 57 -8 -55 -14 24 28 -16 -41 16 125 -16 8 22 67 12 43 14 24 -97 -50 -30 -32 -11 -108 20 -6 91 -1 -28 0 39 8 -66 22 -44 16 -42 20 29 19 38 -25 -10 -110 79 41 42 -122 -41 -39 -46 -29 -16 -50 47 0 27 37 2 44 30 33 -72 -128 -125 -16 -24 31 -125 51 -9 -54 -15 -14 78 37 12 -125 9 7 118 -64 -78 -61 7 32 -102 -98 32 91 -85 26 56 -45 12 57 6 35 40 -111 70 -64 87 -67 -121 50 56 60 52 -81 -34 -46 -26 12 5 30 -1 -22 57 -71 -118 -34 20 -41 -1 63 -53 80 -97 72 124 -14 -89 32 -84 -64 -31 1 -3 -24 84 31 9 9 52 33 -67 -89 -73 83 -69 -25 -77 15 50 9 -97 -85 -62 -52 47 -44 -11 32 57 52 104 10 9 -37 36 6 54 -30 -11 -17 -25 58 20 90 31 -16 -14 -1 6 48 67 53 12 4 -50 -6 37 11 52 -15 -23 33 127 62 0 -19 27 -71 -9 -24 -17 42 -14 4 -62 44 -22 -14 -11 29 113 60 75 -36 5 82 -6 5 -14 13 8 -20 -41 47 17 3 6 -26 96 -23 -20 -29 -26 17 24 -127 -19 56 19 7 42 -6 -3 -5 73 -42 6 0 8 -63 -106 -11 97 -30 -61 -25 -18 41 -19 24 -13 -6 -14 16 77 -52 -30 -88 -29 -89 26 -20 -16 -3 29 104 -4 34 -33 -99 -39 -12 -55 7 -72 10 54 104 0 65 7 49 86 51 -20 35 -52 -12 -9 24 -10 13 33 91 -11 44 24 -2 79 13 -31 -36 -55 -7 -52 15 -85 123 -32 14 -34 -103 -23 -45 -61 -106 2 -98 33 -20 -13 -49 25 45 13 90 42 20 -10 39 -121 22 -75 -12 17 31 41 14 -39 -26 -85 -71 54 -11 -40 -72 -20 -33 -5 -127 55 -26 92 -21 -49 11 92 -12 -52 87 -44 37 33 -31 -56 -126 63 4 27 83 20 -22 63 -22 66 113 41 -86 25 -93 -79 -20 1 -74 -17 62 37 -16 -20 -8 -46 -10 -32 -46 -45 23 -14 81 39 -15 24 -74 31 -57 34 72 -5 30 52 80 53 22 -11 -1 13 -18 -4 51 37 29 -29 12 17 4 19 41 -36 41 -44 -59 91 51 -28 -74 -100 -1 27 -41 -6 -9 58 55 -8 59 12 -32 9 -16 12 -26 41 -35 -37 45 -56 -30 -38 38 -21 -26 -15 6 -28 57 38 -31 -20 74 53 10 -27 56 -53 -9 -73 12 -112 -65 -4 -4 -65 -62 8 -54 -7 -30 -72 6 35 3 -18 47 11 -2 47 -53 9 37 -47 -17 106 50 -25 -26 78 -52 62 68 -25 -32 47 -124 -40 -60 74 40 27 -4 69 -80 -111 66 58 11 -48 55 -24 0 -123 -41 123 -24 -64 -72 4 3 -2 -8 2 -94 19 -34 -3 -38 -66 -84 115 -111 -39 -61 -37 -59 63 -23 -126 21 90 -23 -2 72 -88 9 -3 80 88 93 -128 -113 24 -8 65 -125 86 36 27 -31 -49 -22 69 6 37 66 19 -18 -107 -17 -35 -31 -69 -47 32 24 -21 -32 -55 -40 9 62 74 -101 16 19 -21 -9 72 -26 -16 62 -16 65 58 15 5 -70 14 -46 -112 15 22 8 -123 18 6 47 -60 18 -109 -39 9 44 3 14 68 62 53 1 17 78 -94 -37 -69 -84 12 -43 -47 51 -12 53 51 -22 34 53 18 -80 -30 -53 -29 -83 39 55 -17 0 -54 -45 -29 27 32 45 81 18 30 26 22 55 -105 -17 14 -32 -62 29 44 -20 -5 -78 34 41 -12 -56 -14 -74 13 -12 -11 46 36 -41 -34 -50 17 5 48 9 -22 -31 -2 21 32 51 9 -126 -18 -41 -128 23 71 20 0 25 -21 -7 102 -17 -70 3 -68 2 5 26 -34 46 28 3 -17 85 -10 -8 16 47 -54 -32 8 60 -26 -8 24 -125 -84 20 -19 -86 7 -27 -12 68 -32 -39 -46 -50 85 55 -23 23 -35 89 -30 -55 13 6 -11 -24 54 -9 7 -23 -64 -9 82 -65 -43 30 13 -44 -62 -123 -13 -49 -8 13 77 -36 27 82 -22 15 71 -14 70 -57 -44 -8 40 9 19 60 57 94 -7 45 -127 95 -53 -62 -6 -30 27 120 23 -45 -2 125 -17 122 29 39 -94 -77 30 27 -1 -35 109 30 99 -23 7 105 -8 -124 57 67 -38 43 11 -61 -25 -4 70 -100 24 -94 -75 -25 54 -121 -70 -23 17 -25 3 -121 -42 -15 26 18 51 -63 -60 41 -71 60 15 40 65 67 -127 121 7 -124 -13 -32 -20 -27 3 -65 -34 -52 -74 45 -60 7 5 50 -109 -22 0 -13 -74 -33 -40 -40 67 0 -42 -21 -44 6 -61 0 -61 38 116 -14 -68 -2 -36 72 121 38 -36 -42 91 84 -68 -53 -19 126 -46 -99 -1 13 -2 -36 67 -54 9 17 -108 -16 31 -1 27 25 -114 -42 12 -55 36 -124 -47 82 29 127 -25 -91 -60 81 -101 -90 33 20 -72 14 4 -21 -16 -41 24 4 31 33 -5 99 64 -37 -104 -108 103 4 -5 13 2 -40 34 6 -125 79 -26 50 -10 -30 -4 -88 65 -41 53 -123 -47 -127 13 -14 11 -73 11 -11 16 -56 -46 11 -25 55 44 23 -48 -13 39 -127 -37 -74 45 3 -66 -73 72 65 -19 16 -57 5 -26 -27 -10 31 28 18 74 10 47 7 -2 46 -18 17 -63 43 1 -47 19 81 83 124 58 45 46 65 -74 32 -18 20 -4 30 -82 57 31 52 71 4 -27 -49 -12 -28 -13 -60 1 6 -16 3 23 -30 -6 -40 100 -23 -22 97 79 -116 -4 4 -34 72 -23 -35 93 0 -25 -86 -3 -1 -65 22 -57 14 -128 48 39 124 46 4 -29 -117 -47 30 27 94 -8 35 -22 66 17 31 101 -63 -15 -32 39 -53 -39 68 127 57 -17 33 -5 -21 -12 -51 38 -30 48 -32 37 1 -1 -47 -10 48 -109 -31 41 -14 -18 45 7 -39 -61 4 -68 -36 14 -13 76 28 91 66 -67 14 58 34 39 -15 -74 127 78 -36 -99 -23 -4 -84 85 -100 96 86 -43 44 -76 -6 38 -22 -128 -27 -16 -127 4 117 -76 -21 -42 -28 -18 63 55 -63 21 -16 -110 32 5 -17 46 84 96 125 -90 74 44 -128 94 41 94 127 41 9 -32 21 -77 86 61 71 33 -3 -5 82 -19 29 23 -18 -33 21 61 38 59 -38 24 -23 -65 0 53 -18 31 -24 126 45 30 -49 -33 1 -39 -62 92 38 -15 79 69 107 -35 -5 -50 -7 13 -50 89 60 27 -89 23 -107 -13 53 -60 56 -45 -31 51 -18 -13 -66 4 8 58 -32 -120 17 2 66 63 -68 54 49 72 32 41 23 28 32 -2 -49 4 13 27 -72 26 -22 55 40 72 108 -70 25 -14 0 72 77 31 -23 19 -19 29 -3 -43 15 93 30 28 44 -62 -63 -32 -83 13 126 46 103 3 28 22 13 32 3 -20 -18 54 104 -31 121 24 -44 -12 15 41 -27 -27 -25 -41 -23 123 -43 -16 41 97 47 42 103 -56 44 40 28 29 11 50 -95 31 -46 -83 -47 -58 -83 77 -64 -52 50 -123 18 -27 6 1 -126 -17 44 73 77 88 59 -16 -13 -11 -28 -65 21 61 28 -40 -14 58 -40 -56 40 -39 -31 -60 -21 33 -47 -38 -8 42 -28 -69 -1 34 67 9 3 -43 -10 88 17 62 27 37 9 -64 29 -21 43 -34 60 -5 -51 -23 76 17 68 -25 51 25 -15 -29 -7 -9 50 67 -10 -15 115 -32 32 123 48 34 118 45 52 73 -5 -60 -16 -22 31 -42 42 84 98 -12 33 57 -21 72 8 13 -21 -72 -13 26 -27 77 79 58 34 35 6 61 -14 -43 -10 89 3 -25 -54 27 86 -66 72 -53 121 -31 30 -67 -5 72 -38 48 47 39 1 43 48 18 52 61 35 79 -20 52 114 37 -14 -33 16 23 72 43 43 105 6 32 -101 -12 61 13 52 36 -30 -51 -6 -7 57 -11 -33 26 -23 1 35 70 80 -30 -34 8 -8 42 -17 27 -12 10 23 26 3 -58 45 69 29 0 11 34 1 26 81 -35 -11 19 -64 26 43 2 -2 35 26 7 -42 7 -60 31 -11 19 -24 -11 60 24 -21 12 -21 30 -26 -58 -16 -12 -22 -18 -1 -4 23 -44 -16 87 29 -37 -10 42 33 63 -12 20 -25 -50 9 14 -16 -6 9 -35 -21 34 -30 -5 77 46 36 9 -9 28 -23 -92 7 6 26 4 58 31 89 66 -17 -26 -6 4 64 63 -62 -34 -20 41 88 -1 10 4 -27 91 -63 43 -19 -69 127 -27 -16 22 28 108 -33 -32 -23 -54 21 22 65 -38 71 -23 14 -13 -30 -62 99 8 64 18 -13 -50 65 66 -39 31 70 11 -29 65 -24 14 -122 0 21 -39 21 -35 -22 40 23 -39 -51 30 -78 -35 26 -51 10 4 25 24 58 27 30 75 126 -2 -16 80 29 -19 99 21 -63 -17 -123 -31 -12 -41 102 125 -3 -83 -26 13 -32 -124 16 5 -35 -11 -24 -111 -60 -20 126 -43 -112 -29 51 39 -45 0 14 -17 25 -34 27 -94 15 76 -87 31 120 60 19 -39 54 19 -54 -40 16 -9 45 -43 -100 96 -117 25 58 87 21 72 -12 -60 11 104 62 -18 12 22 28 126 -44 14 -76 -58 -116 66 -3 127 -76 -38 -67 49 1 -2 63 -3 -31 53 106 -101 44 127 -6 78 11 -126 21 27 -29 43 96 -120 -58 39 -16 -92 23 -75 -99 -28 -118 4 -36 3 -27 -30 -77 99 16 -3 67 -125 104 -21 -71 -127 34 -50 6 111 126 -81 -109 -51 -105 27 -26 7 -9 42 75 75 -58 -16 -82 -9 27 47 49 -95 -99 18 -127 -54 -16 -28 -92 -10 75 -51 47 -23 3 -49 -111 -44 -126 -28 116 -85 -23 -13 -10 -48 -28 56 -16 -16 57 13 1 -125 -38 -2 -8 -45 -95 127 -54 2 55 82 101 -33 -17 -21 -107 69 -87 13 -41 -54 63 41 22 35 -44 59 31 17 8 15 127 62 -36 -18 -23 88 -32 -11 70 -59 -110 2 48 31 87 36 -44 -91 60 1 -56 112 -28 -49 68 -54 -30 -22 46 32 63 -23 -55 -32 3 -47 -59 -29 -11 -58 91 -28 55 91 46 -45 -9 56 -83 14 37 22 79 -16 60 -13 47 -15 61 8 -50 -12 103 -80 -26 -33 24 -38 43 12 23 -45 -69 42 71 -14 31 -26 -76 24 13 -5 90 126 70 29 -5 10 38 -126 103 44 -31 18 -3 -33 -101 43 121 9 75 -58 115 76 -14 -58 -7 -1 -47 -36 -11 18 47 108 127 -16 127 -14 -78 12 -55 -7 8 22 51 69 51 -97 -105 11 -21 -65 93 -59 -10 -3 -54 -30 -2 74 0 3 -1 78 8 -8 24 17 55 -16 -109 42 19 29 71 -75 1 -22 41 60 -41 -14 22 1 39 6 55 6 40 58 -42 27 44 -83 -50 -79 -39 -5 -70 89 77 -66 75 -125 -100 -6 -69 22 24 -32 -12 80 20 53 52 32 -17 125 94 -85 -70 -90 -35 -23 43 72 43 -43 -9 -56 -10 -69 -28 26 16 11 -28 106 -26 -19 -28 -17 83 38 -42 -40 26 32 -17 8 -75 11 -11 -112 93 5 103 -35 -28 34 -91 -13 -28 -31 17 4 121 -69 -3 51 42 52 67 -29 30 34 -22 -57 45 -50 97 33 20 -11 -3 -27 -34 89 11 48 21 -58 21 -18 -20 0 0 -36 21 37 -44 -24 -75 127 -64 -8 -90 36 -72 -53 44 38 53 -29 -54 39 42 -20 -81 89 -107 19 7 67 48 18 29 -78 6 107 -52 -23 27 -56 -60 71 52 -19 -65 -37 -58 -22 -35 -60 -52 15 -6 -54 -9 -18 34 3 96 -27 -35 -41 -12 -25 21 55 30 93 22 4 32 27 13 76 -61 -24 -25 10 32 -12 41 -96 117 109 -34 55 -61 75 54 37 -22 39 -78 -69 34 17 -12 -69 76 -21 -27 48 -20 45 21 -35 -11 -17 -24 4 35 -85 65 37 31 -7 6 -34 35 -45 -26 -29 -2 -63 69 -9 69 -7 89 61 18 -84 -17 39 -26 42 -46 16 -39 -90 99 -20 -75 124 -60 -69 -6 28 1 51 65 -91 -20 -3 15 67 8 63 -65 -26 -99 44 82 8 6 -86 37 -48 86 60 110 -47 23 -34 116 -50 16 -49 -30 109 -51 -45 -55 -18 35 7 -24 37 0 109 58 45 71 -31 -45 -52 42 7 57 -94 -21 -52 93 -71 -68 11 88 -72 -14 -59 -62 32 -11 3 -20 7 57 -86 13 -99 -50 -28 52 93 111 31 33 -50 37 89 112 -61 -18 -33 -31 31 -53 -100 10 -16 -75 -16 80 -21 -38 16 -62 -32 -72 -80 55 -70 -28 -9 -2 -56 -100 -104 103 94 -52 78 -32 -74 12 61 -60 -38 -109 -102 16 116 -73 -38 -35 -98 48 14 -8 -18 9 87 127 -22 -55 -16 -54 -59 24 53 -119 3 -46 -83 15 126 31 -74 42 73 107 35 26 14 -120 -122 30 6 8 -14 126 119 -9 -66 -65 112 -84 -59 29 1 -66 74 2 -37 -8 55 -37 124 127 -67 102 -117 -16 82 59 92 93 86 123 32 -17 78 -29 -119 -8 -72 -109 26 -54 -121 111 -40 -81 -73 -12 -21 -48 33 -21 -114 -76 -80 8 -26 -32 -30 2 29 21 -124 -112 -118 20 24 -7 14 -15 56 -126 -124 115 126 116 23 -57 -32 -41 92 59 -15 8 36 36 36 -83 1 1 74 69 -18 119 93 42 -79 -2 20 115 -26 -1 7 15 127 14 112 -81 14 121 -64 -104 53 31 -128 30 97 37 52 3 -87 42 123 36 -17 -23 18 78 27 16 -18 -52 43 -32 125 -62 31 -14 -22 -116 -126 -33 -41 -127 42 -36 14 -42 -14 -60 23 55 -97 -6 43 -25 -18 71 -20 37 65 -2 39 -108 13 80 19 19 -126 25 -106 -22 -62 41 -66 32 70 -29 -53 -125 124 40 34 13 125 119 -69 -102 -21 -15 53 31 5 -101 -85 -18 -27 -73 -4 -65 -40 -54 -2 12 -20 91 -21 82 33 34 123 -16 -4 25 -9 59 -6 -116 -41 93 -38 -7 37 100 -98 111 106 34 -20 -29 -105 -16 14 -32 33 54 19 38 17 -62 7 -61 58 51 0 -109 35 -65 4 -48 -3 -15 106 -102 6 -32 -42 58 -39 40 -4 110 -44 -8 97 -49 127 -21 53 -10 -79 -19 22 58 -87 96 16 79 -36 -15 33 58 122 -89 -6 1 93 18 100 43 66 -28 116 111 3 31 104 7 2 70 -33 -62 5 127 -118 49 -33 16 -20 35 55 -67 -52 -6 67 -66 51 -21 44 14 -48 -13 53 22 -79 90 -33 -35 36 -56 -52 126 -13 17 12 -37 0 -121 127 -50 -46 -85 -12 -126 17 -18 15 -25 46 87 -53 -17 -22 90 77 0 10 54 74 -3 -12 -79 -2 -72 15 -33 108 4 -112 2 9 -28 -125 -25 -36 57 -48 -10 -31 124 -97 48 -18 -72 -31 45 29 -22 126 79 63 -5 -98 68 5 -66 13 6 27 25 65 46 -33 3 -52 61 22 82 74 36 -23 -92 -46 -34 -31 46 6 11 -43 -42 8 6 -26 50 -62 79 -127 -18 103 6 54 60 -88 -28 19 -31 30 -97 -52 -57 15 98 18 16 29 96 11 79 -18 9 21 105 25 -32 -18 1 119 -78 -15 -73 41 3 -33 64 -115 -92 18 -110 23 38 -61 -18 -3 -73 85 -2 90 69 66 -92 -30 88 -71 69 -127 -17 35 39 52 29 -104 -77 -122 -77 4 -22 1 1 -106 -25 79 69 7 -74 21 97 -12 27 -79 -93 27 -79 44 82 29 -34 31 127 -6 79 78 -3 -81 -66 62 -62 -21 -5 47 36 -43 21 11 48 -54 39 14 64 11 -41 -102 86 -10 60 127 -73 105 12 -77 -13 86 54 -77 -101 -55 -35 -33 29 8 1 11 -122 15 -79 57 -22 -32 2 -43 -11 -22 65 12 65 -53 14 83 -85 -5 11 38 -56 -34 46 15 81 -7 1 -99 40 -5 15 2 16 17 -100 11 50 -94 8 10 87 68 56 85 -77 50 -75 -57 4 -50 -96 8 27 -7 11 -32 -73 -25 -5 7 24 -7 109 27 19 64 -5 -69 -8 -49 -18 -88 -4 6 74 47 80 -45 -124 15 -66 -58 -44 40 -86 28 -38 -17 59 22 -116 -70 78 -16 70 1 4 -64 71 28 19 21 -18 16 -26 10 -40 -46 4 -16 109 19 4 14 27 -40 -43 -124 30 77 46 -26 -18 24 7 41 -26 0 -26 -99 78 -60 -71 36 -57 -119 15 60 25 29 -79 -88 61 -57 -83 -22 -48 17 33 -2 -127 -56 103 -45 -40 -42 60 60 34 2 -13 15 -24 -24 30 -25 -90 57 -127 -9 19 -80 -78 -70 -47 13 -24 -14 -49 -120 -4 75 -25 48 33 -43 58 108 2 18 54 26 -38 25 20 13 -60 6 100 96 0 5 62 -127 14 -37 54 121 -3 -3 29 18 -74 -70 52 -127 19 50 -107 -18 -31 -9 -21 48 -38 38 -28 -104 73 -27 -68 -51 -12 -35 -11 16 -11 -126 26 49 -110 8 1 -52 -28 -71 -2 -37 -28 76 78 -10 -14 126 71 4 31 73 -15 -28 -39 37 -3 -48 41 -98 22 123 -128 -54 -4 9 -33 -7 -117 64 8 44 38 -124 -84 50 60 -126 0 11 88 -23 -128 -18 73 5 19 -21 25 -70 28 31 32 13 73 -45 60 32 -58 70 61 98 13 -11 6 127 116 -118 37 7 -62 -46 127 5 79 77 -37 5 39 -56 127 -4 27 -9 16 36 76 26 97 -24 8 62 -11 -55 -5 31 -36 13 -128 -52 74 -35 -1 -23 -65 16 -17 -24 26 67 -57 -127 65 29 -38 -50 -13 92 86 -117 81 -41 -33 116 16 125 48 -70 -49 82 -26 -12 -21 -116 36 15 74 13 -39 79 87 120 -96 -37 -74 -16 -6 97 -45 -27 -4 -20 -79 -49 -45 -15 104 10 -70 -37 -52 29 -60 -53 -24 -61 -48 -4 72 -26 69 80 -51 -32 126 -10 74 54 -43 54 10 -67 -32 -3 -63 -20 18 101 53 66 -65 -78 1 -41 -2 -126 7 -100 -24 -50 -18 -93 -57 57 53 -29 -2 43 -85 -7 99 46 -2 -44 -101 -24 18 -53 -3 3 -36 -7 89 -22 -7 -83 119 -90 -74 23 19 -63 30 -65 -14 56 -21 -14 -17 -87 20 -122 10 -40 17 27 53 79 -98 -32 13 95 10 -27 15 22 10 -66 87 56 -13 34 52 -62 63 -123 -55 -37 -3 -92 26 -125 -32 66 -40 3 -23 40 -90 -98 -6 4 -51 49 -75 42 -68 18 58 -78 -113 46 -83 -9 -50 -4 107 -47 0 124 -44 -101 62 -9 3 23 -18 -11 -71 18 -83 24 8 -53 -24 15 -8 -85 61 -56 -26 57 124 23 -32 -21 -24 56 78 53 -45 -7 -8 58 23 -15 38 -16 -36 46 -1 -65 14 22 -13 12 -56 27 -19 -31 37 1 24 44 33 95 -5 -111 -15 -10 -99 33 38 -22 -14 62 -25 -4 -33 -25 32 -47 25 -50 15 15 -125 14 11 -5 1 -124 39 -21 -68 -21 -12 -4 28 -11 0 -13 98 2 -55 -103 47 25 -10 -30 -101 29 20 6 -6 26 13 -15 53 0 19 101 -39 -32 7 40 -9 29 -67 126 77 76 102 72 -1 -42 46 -24 15 47 33 -19 21 67 65 60 28 119 50 -47 -59 -35 51 20 -88 -20 104 117 24 -122 24 -50 -27 46 -23 29 42 110 28 64 126 -78 -3 69 -18 43 29 79 11 14 55 27 -43 68 25 107 36 22 53 26 -44 -42 -26 -58 92 86 31 -60 96 51 70 -123 74 91 -66 -12 -17 67 103 68 66 94 -5 92 3 -54 46 -58 35 77 -15 -100 43 33 20 50 -18 49 -75 20 0 33 0 -6 -9 16 31 41 -11 -75 -12 25 -24 18 -63 11 42 -10 -12 -2 1 -48 16 19 -28 12 34 35 0 -70 -124 81 11 -18 -12 -62 37 55 -55 67 23 5 103 64 -35 17 -126 125 -55 -42 25 7 88 -61 12 -23 -71 -14 -104 -27 -35 64 49 37 2 -40 -21 -36 -10 -7 -16 25 24 -46 10 14 121 -108 116 55 62 11 -30 -1 55 14 26 -128 73 47 80 26 71 44 -12 -69 -110 121 16 127 -43 -125 -46 16 -48 1 -46 -64 -27 94 -18 -32 28 -70 34 23 -86 -55 65 18 -28 -77 65 22 -30 -58 127 78 -57 -51 32 -88 -77 -50 -44 47 7 10 60 -13 -127 9 81 -18 -42 25 -37 -113 -128 41 23 -70 73 -24 91 46 -104 28 55 25 4 -86 60 -49 -23 -42 5 44 127 101 46 39 24 0 -47 -20 -45 15 -49 -25 9 -19 -117 14 -31 -34 71 -83 -128 -11 -29 -61 -96 -69 -93 -102 106 17 -89 -60 -13 10 -10 42 -1 -99 -124 8 -108 -2 -121 -48 126 -1 -4 -33 41 97 43 -20 -84 -40 5 9 -42 -112 120 44 -103 -112 -10 26 9 -108 -27 21 -14 -32 10 81 -42 -19 -109 88 4 -46 79 -105 37 -110 -27 -23 -40 -3 -29 -5 -21 18 2 84 0 -36 23 46 -68 27 -52 -17 49 -28 116 -6 -30 29 61 13 -41 -100 2 -4 -12 -52 24 56 67 95 66 10 25 -14 -37 0 -26 -23 -9 -51 57 33 -1 -8 71 105 11 -10 -49 -5 -14 -46 -56 -127 -22 -4 8 -55 6 -111 46 37 -12 -6 -78 49 -8 93 -26 -22 5 37 -78 -69 -118 22 -32 -65 13 -98 -37 -62 4 -16 -3 5 -57 45 -7 63 -75 -128 -51 -15 -36 -41 -9 -40 -55 63 -85 -8 -13 -20 10 21 5 -6 -55 51 -67 -54 3 10 -44 127 -7 -50 72 44 22 3 77 41 -127 -20 -31 32 -66 54 -114 -55 -28 -4 66 -11 8 -10 -29 44 37 92 -23 -45 -33 118 19 124 15 -63 50 24 115 81 41 29 -29 3 -61 1 -6 10 19 29 -3 -25 -27 -5 -23 40 -28 5 -42 -41 52 -35 42 -15 56 17 -1 -12 15 58 -53 -9 -127 74 38 -61 -47 39 -19 -8 -37 -25 -20 39 -14 -56 51 42 29 -63 9 70 39 58 71 -35 99 -21 -27 14 37 -9 -48 -61 2 -93 -8 -108 -49 -72 -1 -101 -78 33 -54 91 -19 100 -84 35 72 10 20 61 -67 -37 -61 119 -74 26 14 3 -57 50 -46 103 16 -15 74 -20 -16 -8 -64 -10 57 5 61 -51 18 -7 -42 -46 -35 -21 -60 -125 -63 28 -19 -66 36 14 36 21 -52 -41 -31 -82 14 -103 66 -70 -18 -28 -50 27 41 -32 -10 5 119 -9 -44 -57 33 -96 5 -5 -9 -20 -127 -11 60 -85 8 -47 -108 5 -56 17 12 46 -32 9 -18 -9 57 5 90 17 4 2 32 14 -38 -29 13 22 -31 -39 -37 -5 -8 28 79 52 60 -20 -42 -48 29 -102 -18 11 38 47 115 -24 -6 46 -21 0 2 -38 -85 1 16 44 -76 -3 59 109 12 -127 52 121 -92 -20 -30 53 -5 -45 63 -38 -5 73 -7 -84 -32 33 63 1 18 37 -4 64 -15 36 -18 -1 13 -86 -12 17 -94 28 -60 -33 126 -23 22 23 -43 46 47 -109 -33 110 -68 36 86 109 -73 93 -32 -127 -15 127 -89 -122 52 12 99 -60 17 67 -11 -31 -33 127 -71 121 24 -67 45 -81 71 127 -65 10 35 16 -40 14 -78 -2 36 25 -76 -43 9 -85 -61 0 -73 100 126 -36 -21 125 6 -127 72 28 -31 -27 -31 -17 -127 -52 -97 -61 98 -127 -7 127 -27 -99 -93 6 -93 26 -36 -85 -51 -85 58 -119 23 127 -13 65 -64 -126 81 94 -111 -21 10 -20 9 113 -85 -27 -23 -51 -23 3 31 22 9 -1 -77 -73 -45 -20 -64 -49 -9 -91 -67 46 -34 -32 -11 56 -80 -54 -39 -120 22 29 27 -50 54 5 -60 -90 -116 -54 -98 -40 -79 -82 -82 32 -48 9 25 -23 37 -7 -126 40 32 -53 -124 -23 -75 33 5 -16 -5 -42 -94 29 48 46 -29 -38 -79 -95 -127 -32 -83 -51 20 2 -73 -42 -14 -11 -123 -2 93 -50 28 14 -27 -63 -10 -115 -21 8 40 28 -51 -2 -61 2 27 -3 -62 -25 -24 2 11 35 66 36 -35 68 24 23 28 -43 -26 51 -96 -48 12 -18 -8 -68 -69 -70 -43 39 4 42 8 2 -4 -4 -35 29 26 -15 -28 19 47 6 7 32 20 -46 -90 57 14 4 19 -2 42 5 65 -16 12 -20 17 -57 -14 12 -8 -66 22 -35 -59 -47 14 21 -22 40 34 55 -20 -7 -29 -34 8 -27 -18 44 -9 -19 -10 7 -92 0 54 -48 -15 -40 67 31 126 111 -69 37 -87 85 -23 27 119 26 -61 7 -43 45 31 23 -48 -127 -128 59 -55 112 -84 -106 -36 58 -61 27 15 124 -25 -103 30 -25 -15 17 3 28 21 6 5 -46 -28 51 -78 56 -61 -1 -5 -115 -68 -1 21 21 -44 61 -63 -84 67 -55 127 -65 13 -12 114 57 -126 6 63 40 -120 4 32 -18 19 -67 64 77 38 92 60 -46 -29 -35 -13 108 -22 3 14 -17 -38 -126 51 22 -125 -45 59 4 -115 57 -36 -88 -55 -16 54 -13 82 91 58 12 -39 -24 -60 27 119 -27 31 -16 19 -12 -93 -72 69 -89 106 -40 -30 -30 57 -80 -54 -82 17 -7 -40 -117 -26 -85 24 -27 52 -15 127 -97 19 108 -40 93 83 -28 40 37 -3 -8 -11 127 -65 50 80 32 88 -64 -69 -123 -127 -74 124 120 10 -41 33 77 14 -99 -2 -115 -30 48 11 7 69 -101 28 125 28 -19 -92 -40 48 41 -72 -107 1 -35 -47 90 6 -3 11 6 -30 18 12 -6 15 17 123 70 54 20 44 34 -33 -102 46 55 70 98 -77 -127 37 -88 -49 -117 15 -62 -29 114 26 -36 -52 24 27 -74 36 -24 -23 -67 -60 23 -127 -73 -6 -66 -101 -125 -13 43 -21 -86 18 1 -7 -62 -58 -15 -33 -125 47 117 14 1 48 -82 -12 -32 64 -88 -39 68 -21 -13 -73 22 -26 78 47 -37 -28 -110 -94 116 -91 46 0 60 -89 -126 7 -17 -121 -58 24 110 15 124 127 -70 -53 -77 49 -96 35 36 26 41 -120 23 -96 11 -84 127 111 104 125 125 122 -30 -78 124 -68 -5 -60 -49 91 24 0 36 57 45 -125 -91 -12 -17 125 -106 -72 125 73 -127 6 127 6 -10 93 66 -90 35 -127 -85 -128 -8 -127 96 80 -33 -67 -77 -18 -59 -66 -5 -52 -107 35 -3 15 -128 -44 50 108 96 7 -88 -60 -48 -10 74 22 105 53 93 40 33 91 104 86 51 37 57 26 10 114 -26 12 103 68 -39 -19 34 37 -38 -39 48 -5 4 -11 -98 23 -25 -117 42 -73 126 32 -126 7 -42 -20 85 48 -10 103 10 -68 52 44 123 12 4 120 6 30 86 10 -60 68 23 -29 60 9 33 -62 27 -6 19 50 19 -10 61 -67 36 48 -38 42 -12 -14 45 -24 1 -28 43 53 8 127 99 6 -5 54 55 -41 -17 -5 121 -2 4 127 38 -24 13 24 -123 25 -86 59 -79 13 23 63 -21 -4 -29 6 -13 -79 -36 17 -27 -10 86 29 10 -10 -112 25 57 16 55 61 24 -96 87 44 36 -5 -39 -72 -49 7 -11 27 -53 20 68 -27 -24 46 0 11 6 5 -25 -14 118 -5 2 77 -12 -15 26 -5 23 -14 97 99 -9 -68 80 12 -56 -66 -55 -61 23 54 60 70 -23 -1 6 10 2 42 -33 72 20 -41 -28 42 28 77 -25 -26 -57 -14 53 42 22 60 126 21 -85 -9 -13 -39 70 67 -16 -67 -9 -126 84 -18 -26 -14 125 52 -90 -56 2 -17 -72 32 -56 55 70 14 -63 -97 -39 -8 3 125 35 -41 -10 -69 -15 95 59 -34 32 20 -27 53 12 -13 -29 6 -128 40 -22 -26 -13 82 82 -28 22 32 14 88 -37 -72 -16 66 11 0 -37 35 -95 39 6 -3 67 14 8 28 -16 -19 -1 48 116 -30 34 60 -38 3 -105 35 -29 30 -39 6 81 98 -41 84 -10 107 21 22 87 30 45 -33 -10 0 -7 24 38 42 127 71 -48 125 -104 -23 -120 12 -30 21 -25 73 24 22 0 97 47 -23 -117 -91 -125 -123 -8 2 -20 18 92 -124 -11 108 -1 -14 -31 71 -64 -104 47 93 -37 -14 98 5 -37 60 17 48 64 -49 58 1 -7 48 -2 -73 9 51 -9 -25 51 30 10 -31 44 -92 6 -38 -125 41 95 -37 -17 -125 -31 28 41 -51 -28 -7 -58 -55 35 27 -81 -16 43 28 -16 7 -9 -26 -126 -49 20 -1 15 -4 -103 -42 -91 1 93 107 -39 -61 81 -127 -26 64 -40 -14 126 -19 74 -23 -94 60 -41 94 14 -15 30 -23 -43 64 -27 -27 6 47 86 122 126 126 47 0 -111 74 -38 38 -23 -45 23 -117 127 42 -107 -30 -5 -96 98 7 -61 -28 80 91 96 2 -46 26 -7 -3 46 30 -37 22 9 -34 -124 -36 25 -20 14 -62 31 20 64 117 -71 83 20 12 8 35 -102 -31 -80 -5 -75 -60 27 30 -7 -112 -73 -21 26 24 -59 -13 -14 86 30 75 3 -8 -5 -17 -78 3 45 -30 52 -11 -68 30 75 -23 95 16 39 24 -61 -50 18 -14 -11 -12 78 -24 -51 70 25 -123 -36 -87 -52 -117 2 22 -79 58 -63 -3 -122 -21 -69 -64 22 -62 7 -23 -83 -105 -21 13 89 77 1 -126 55 35 -63 -113 -2 2 -62 -34 10 0 91 -35 8 1 116 102 98 75 20 -6 -10 80 123 -11 24 71 13 117 61 10 -17 -47 -47 38 1 11 -30 13 12 9 -62 52 14 61 27 84 25 -3 46 33 6 31 29 -4 -12 -108 -29 5 -51 42 86 62 23 -16 37 -62 -16 11 -5 2 48 103 -80 59 -119 -2 -72 48 5 81 -25 -15 0 126 11 -13 -18 -77 20 73 48 0 -10 34 98 -6 -52 -3 74 -99 -5 12 25 -54 -7 -28 9 9 56 19 15 56 29 -7 -9 48 -21 -15 50 63 -26 50 17 -60 7 -50 -111 48 42 -23 -56 18 19 -9 63 17 8 -14 13 19 15 37 17 41 -98 37 -16 64 35 32 -8 71 -70 -80 43 3 76 5 -28 -58 -23 3 -86 -89 25 -27 -27 -39 -60 -33 4 19 94 -8 -26 -4 27 -6 88 -29 45 -47 23 -18 0 -23 22 -28 -30 40 126 -51 -23 30 69 2 13 -52 11 -58 40 50 6 34 49 44 46 33 -16 -4 -19 -58 -2 123 110 20 -39 -82 40 68 0 -38 -24 18 3 55 102 -9 48 89 37 -27 -11 -3 4 -5 -33 125 -42 -34 49 6 -24 19 1 9 19 59 -93 56 71 41 126 38 -115 -8 -7 -13 -56 -46 0 -20 -34 -9 6 -72 -43 20 -12 36 -83 -19 93 125 -29 -71 20 15 46 6 -79 2 -63 -21 -3 59 89 96 29 57 44 -37 63 -3 -19 79 -128 56 23 -7 29 -15 6 -15 -100 -50 -108 -33 33 -11 -3 -9 47 18 16 15 -8 14 -102 -66 17 -9 9 -80 -11 -6 -95 3 -29 -28 -1 16 11 -22 0 -44 -59 -10 10 88 -3 5 -72 -95 -2 -27 -111 -44 22 19 -122 -35 -16 -51 46 -17 -127 31 -13 -25 -27 13 -124 -33 -45 -23 28 7 43 -6 -20 2 -44 -103 39 -99 -18 -55 -20 -76 -27 -8 97 28 -57 -50 -106 -19 -68 31 -12 -76 44 -32 -7 60 -73 -46 -18 3 34 38 76 -9 13 75 69 -14 20 -64 47 20 -56 -16 -34 -13 -2 13 69 48 61 80 -6 -31 40 4 -68 4 30 -73 0 47 -3 -7 8 -30 33 -25 -62 32 96 31 -34 -47 -87 23 34 98 -83 36 3 -90 9 50 -18 -31 45 17 -69 5 21 21 -22 67 4 42 -25 -5 -19 49 -65 13 -64 -25 -20 -1 -7 32 43 -23 35 -2 33 7 83 73 -29 -4 60 14 29 -49 19 -90 -79 48 54 -36 105 -38 -67 61 92 16 -13 42 -75 94 -41 -55 -102 7 13 10 127 -14 -12 96 -11 -27 -15 -7 62 -5 -26 47 -8 -128 -20 -113 -54 4 66 -86 59 41 -126 -33 108 -2 76 47 -90 10 -22 69 69 -27 -15 -36 5 36 -24 -77 24 -21 86 92 -62 -32 -29 -67 -54 -94 -38 -8 126 -54 -128 4 -124 27 -30 -31 127 -29 26 42 -7 -42 -67 -36 39 45 -51 41 27 -105 -36 -123 -111 -47 16 -3 -80 3 -22 -18 91 30 65 -17 39 123 35 39 -123 -68 -12 -11 0 -74 -47 -9 71 -44 -23 -46 97 -35 2 95 -24 46 25 14 -3 28 -50 56 10 -38 -33 -12 -75 -125 -126 -36 -127 50 -12 -48 -124 -9 -73 -30 -50 14 -69 14 -85 -70 -43 51 116 -6 23 -98 19 30 -57 0 17 59 80 -27 74 -68 -99 56 5 -126 -40 -125 -109 82 47 50 3 -20 64 27 -40 47 -63 46 99 120 -9 28 -90 -11 -103 69 -116 -19 -34 -15 -24 33 -66 116 97 -27 -95 38 2 -5 118 -31 -78 -10 -23 19 31 -2 -82 -27 -51 -112 -3 -8 125 48 104 90 -25 -127 -29 -31 -51 35 109 21 127 35 10 -67 38 -18 12 -19 36 -121 -22 63 126 -42 -46 5 -126 -40 5 -91 10 52 -8 -9 37 121 98 38 37 12 102 103 39 -86 -24 -102 5 72 42 -45 -93 21 -52 13 34 -25 -7 -55 -126 -127 -30 16 -61 -124 25 -127 -11 29 111 125 2 -112 -17 29 43 -34 -69 26 -128 71 -32 -29 -6 -125 43 83 -124 39 -59 127 -5 32 126 3 -56 -19 -112 19 12 -31 -6 -93 28 68 -128 -29 127 -25 22 86 -37 -31 35 33 71 9 96 8 -75 -2 -22 -127 99 -33 53 -5 84 19 5 45 -122 50 111 -12 127 69 -25 25 -127 -128 17 24 -128 -33 17 -56 80 -61 14 -59 103 -37 -75 32 91 -57 -126 -50 -101 -17 -21 -29 -52 -106 70 -40 62 -13 68 34 -78 43 127 -32 0 46 -57 -41 69 -74 38 -31 -74 0 28 46 -89 -13 4 -69 -75 -35 20 124 -14 -118 -16 29 99 -22 -31 110 25 -104 101 37 -25 97 106 -66 -47 5 -12 -18 108 -119 79 42 33 26 98 -26 33 44 89 -24 -57 -53 -2 4 -83 117 52 -22 -60 126 9 -39 -3 117 -18 56 -18 21 92 -68 39 2 120 5 -117 23 -45 -2 -27 24 48 -81 114 77 -51 6 -40 18 -5 -107 14 1 -34 -34 -75 -10 -16 53 127 127 86 -60 38 -35 -19 -12 70 4 30 -12 -96 2 -65 124 69 94 -78 -35 101 -49 -88 65 37 -92 23 5 121 36 -7 -128 51 -113 -60 56 43 127 -13 48 16 -9 -44 16 67 21 122 -13 75 70 -106 63 86 -28 -101 -101 124 -48 53 -6 -52 123 -120 -126 33 39 9 26 -30 -62 -127 -27 -47 -109 48 126 -78 11 -58 -47 87 1 -125 127 -126 -120 127 127 19 21 32 -108 59 -11 -43 -33 -26 23 -31 19 -68 -7 24 -35 -23 -127 54 -5 -62 14 3 -104 -78 74 -72 -22 57 -112 -48 -43 57 58 127 35 -74 -25 45 -115 -7 7 58 -90 22 -14 38 126 67 -8 -48 5 -41 -124 -9 -50 -5 -1 -30 -102 27 -127 49 113 -55 5 72 6 -32 -29 70 -49 29 -32 51 89 -40 107 115 29 52 108 -28 -7 -66 21 47 42 49 93 32 43 31 27 89 19 -53 -41 87 28 -81 9 59 94 -47 99 -35 30 124 85 -6 59 96 54 3 58 -34 -14 -35 95 -22 -29 126 -61 -110 0 55 -2 -28 19 114 58 35 8 81 75 -125 -4 -42 69 19 28 -40 37 -49 75 84 57 83 89 42 30 43 -18 -33 -16 45 -64 -56 -10 -8 1 -53 10 113 -11 -6 -34 4 -75 14 -10 -49 19 14 -5 -40 31 -7 -41 2 -22 -2 2 -67 3 -39 7 35 15 -68 20 -91 -6 -14 -6 -25 69 -8 28 -22 21 -81 -37 -49 34 12 -49 12 61 -10 42 19 -72 -30 -42 -21 -16 -22 -38 41 -69 -47 -22 47 -35 19 28 2 12 14 -45 41 -67 -14 17 4 30 68 18 -32 -15 -13 -28 -33 -66 49 7 -79 -76 32 5 -61 43 -15 -23 34 -92 -6 -21 -12 6 1 -72 21 -22 67 -69 -54 -34 -54 98 -50 99 9 125 28 48 -49 -30 -40 -65 29 26 -56 49 26 67 -106 -9 55 54 -41 -18 -57 37 17 43 -76 -22 4 39 12 86 53 26 -67 -5 2 11 75 3 77 16 55 20 -38 -112 51 36 36 61 -25 -15 -39 86 108 -23 26 -62 -9 -114 97 13 -9 44 -4 93 74 -67 45 -59 -23 -65 -22 9 -86 -27 -78 -51 49 -36 -75 0 -88 51 24 -39 10 -59 -66 -16 4 17 -10 98 45 -103 27 -16 -124 -7 -124 -115 16 13 104 -39 17 95 55 40 12 127 -41 -127 13 9 44 -103 -42 63 58 52 -51 7 73 -21 -71 25 -127 -128 -15 -93 81 19 62 60 -87 -17 -11 -21 -22 37 -14 -4 58 -5 30 -31 70 -8 -24 -20 50 2 -78 -65 -126 -32 -59 3 15 -57 67 -78 -100 81 61 -71 7 -13 45 -62 43 43 13 50 91 -37 -21 -47 -9 -97 -37 8 -13 -26 61 -54 26 -13 75 12 97 106 -47 -2 60 -111 77 40 39 3 -55 -99 -24 51 -28 87 -19 31 -57 1 -92 -114 -17 123 45 22 68 -88 -77 -17 8 -26 64 127 -11 75 5 -20 -34 60 -80 16 0 -36 45 -45 46 55 -46 31 -39 16 -87 87 -39 14 82 -26 -16 -64 -42 27 -32 99 -78 105 92 -126 30 -127 70 67 -51 0 -67 -104 46 23 9 -7 107 -67 45 -123 -31 -25 -61 -7 -84 -54 49 -118 -6 -64 -78 -122 -91 -31 -100 -11 70 -64 -65 -5 61 43 -55 81 -57 -15 0 98 58 -24 28 -77 63 30 33 -23 81 -8 -12 11 -58 2 -82 2 -52 -127 55 -7 -22 -13 81 -115 43 -6 -28 -4 -17 36 -2 42 6 -22 97 109 23 53 21 54 41 61 -26 19 4 -44 76 2 -32 -38 -69 83 3 -87 -10 -56 -1 40 30 -36 -23 -104 38 61 1 -39 -60 -49 -103 13 51 28 61 32 5 72 86 -40 -39 -31 -28 -82 118 62 72 -44 -110 -33 -94 -2 -65 -31 16 -30 67 -39 -94 -31 79 -69 -27 -4 -3 32 -87 -10 21 -14 65 10 22 -61 -4 -45 39 35 -34 51 22 -42 9 66 45 -69 45 28 91 -17 107 -37 44 -1 118 -17 -87 48 -53 -34 44 -65 -30 43 70 49 72 51 30 -69 28 -42 -101 -50 -9 -41 3 41 -1 -11 -44 -65 29 54 95 124 40 -32 -39 -14 -9 42 -65 -18 69 -109 -37 5 -64 27 29 29 76 10 73 70 127 74 -9 34 -1 -71 117 30 88 27 -114 38 -44 -101 -68 79 64 29 64 68 44 -46 41 -91 -31 -7 24 -55 -8 -91 25 -36 64 126 0 21 7 -3 -54 68 38 59 -50 32 7 17 101 -22 -25 126 96 13 -55 11 -3 -23 -5 -17 -16 -100 105 -85 -5 -38 -112 -47 -14 -13 -115 -72 -12 -46 -112 80 -3 74 80 -5 18 -19 -9 19 56 3 20 -92 52 -32 7 -21 67 -34 29 127 -46 81 84 111 -70 22 27 32 8 -76 -88 73 2 -55 61 -75 25 -11 91 -12 -54 27 2 47 -9 -27 23 39 -28 -51 39 -25 22 -7 -46 -128 -40 -5 12 5 -12 127 -55 98 47 83 127 -21 -83 -25 -64 -73 78 -41 12 -59 11 56 -63 15 -13 43 -33 3 7 14 46 -127 -91 -96 -21 12 -9 2 50 95 -15 54 50 41 8 34 30 14 66 67 -79 127 82 -83 -12 62 -57 -48 -83 -75 31 1 -84 -33 42 14 23 79 -8 36 -118 -66 -74 -14 -60 2 57 109 127 62 13 1 122 -7 49 -42 -57 -3 43 -31 -56 40 -14 -38 -90 106 7 27 -55 -29 -12 22 -47 -26 -10 65 49 -18 -23 -52 -97 -7 -71 47 -81 52 -42 -88 46 -27 32 -16 121 -54 48 4 -83 -15 -125 -109 -54 14 -70 -23 52 37 -55 23 -33 -22 79 -29 62 -25 47 -4 -109 -3 -84 90 126 76 -30 -11 75 23 45 -5 3 20 -36 70 41 -6 28 99 43 42 -17 -13 31 1 77 86 -32 90 -24 -72 -127 -48 -93 -3 35 86 -25 -72 29 -83 65 18 -4 31 -98 -113 98 -62 45 39 -58 72 -125 51 37 55 23 -121 5 -50 -7 106 101 -120 -127 9 71 -49 13 43 19 -82 26 -83 80 36 64 -5 61 -17 -32 -31 94 -106 -60 -62 -13 -24 54 -127 -18 50 -20 -60 -29 -16 -60 1 -103 23 80 11 -14 54 -9 52 -4 77 -14 64 -71 16 -26 22 -57 17 -9 -117 20 59 53 127 15 -94 -25 23 117 14 -32 71 10 -127 -8 3 -27 -11 68 -23 -4 26 -85 115 -67 -11 -41 58 8 -9 72 33 5 54 89 -60 32 93 6 -75 74 -127 -26 68 -34 -75 5 -24 26 21 -43 13 22 -12 -80 9 62 -2 -47 127 33 -10 -82 20 16 23 76 53 117 -16 1 -8 -84 42 16 -87 65 26 -92 -25 -71 -125 13 100 1 -36 2 33 42 -40 7 116 -77 0 34 -11 -18 -55 17 -4 88 -28 -16 8 71 -11 -37 1 -121 65 84 -23 -43 121 -50 -18 -124 -91 22 -70 -17 -8 -73 9 -24 -48 -18 19 -108 50 -126 50 -56 78 48 -29 -111 -12 -2 27 75 17 69 -42 -81 57 39 12 -7 127 -69 -101 21 -23 -104 -19 79 -72 -28 23 -26 35 -34 -54 -25 -83 31 64 -17 69 3 -19 65 -14 59 -52 -18 -1 -71 76 -15 -36 51 40 59 -67 18 49 -115 8 69 -42 -31 -18 -19 65 28 82 -19 -4 -96 -32 -31 40 3 88 70 0 -33 -15 14 -27 -50 1 61 -56 -39 -9 36 -102 -76 -53 -66 2 2 -38 -16 -10 -53 -47 -12 -62 45 -25 -127 28 105 84 -32 4 -49 9 -50 18 -122 21 2 -33 38 13 -28 -47 52 -39 33 46 4 -10 48 12 23 76 -9 -7 -10 -17 -70 -30 -118 -55 -4 29 49 67 9 45 -38 -2 22 72 -41 3 30 -20 -1 -75 -32 26 112 51 23 65 39 -83 36 52 42 61 -55 14 99 -17 -3 -26 33 51 -36 43 -30 11 -59 -23 -41 -70 -47 35 14 -68 64 24 -3 2 -77 40 -2 67 -50 17 9 -50 -31 35 64 -35 14 -24 -10 18 21 -21 118 -25 -8 19 35 27 -80 10 42 -11 -100 23 -29 37 -34 -73 107 -1 71 3 -19 -109 -34 14 -42 -119 -14 -4 -81 41 60 -13 -76 -16 34 -42 -126 -69 -92 -64 23 42 -79 38 52 5 -42 -68 28 -25 -38 -36 -105 31 -22 -35 -125 -110 101 12 25 5 -85 -63 67 16 -83 84 36 -57 -86 -36 31 24 -106 -9 41 -44 27 -127 75 -34 4 60 -19 -79 29 -45 29 -44 -13 -33 -113 -96 45 -24 12 -86 43 -12 7 -58 66 -86 -69 2 62 -10 -46 25 -4 -3 -36 55 -73 -1 39 -5 43 9 64 -108 -18 -83 8 -48 40 -51 5 -1 88 16 20 -7 -4 -10 66 -80 74 2 -124 -91 -43 -42 -62 -74 56 -7 85 -22 13 59 -116 -101 -16 45 50 19 5 -43 -68 -51 85 28 -47 -62 81 10 39 39 34 -41 -11 90 -18 -11 -38 7 -18 -73 -10 25 -37 -10 4 26 68 -66 23 -17 -14 9 -38 -62 -31 -79 21 58 86 40 -123 33 36 -14 -25 10 -7 14 -49 42 59 19 41 -45 82 -17 127 12 -62 -24 75 44 70 -76 53 35 104 -112 61 25 -126 -25 127 23 30 -127 -32 -79 -122 -14 -96 58 11 -15 -77 109 29 -48 -24 -32 34 70 61 -23 -26 -7 -2 -51 52 -85 1 104 -38 -40 13 -4 -92 -96 48 -70 -41 -79 20 10 51 68 7 125 19 -54 6 -39 16 -26 38 121 74 82 39 -60 21 -3 87 101 -49 -48 7 35 64 -3 48 -2 -13 7 -98 -16 -126 -60 -14 -19 81 45 16 3 -38 -119 -107 -83 38 -46 -27 -89 82 110 -22 51 -87 46 54 -38 -68 -87 33 12 29 -38 -64 125 68 54 119 70 -19 100 -46 -15 94 74 123 122 -22 4 -56 -110 1 63 7 -26 100 -106 -1 -57 41 44 -31 -7 -126 -52 49 13 13 59 -62 58 -24 126 103 25 14 -30 -17 127 -96 -127 114 -121 -127 -117 115 -96 65 57 99 -73 54 -61 19 80 -74 20 42 -32 56 36 -41 -22 4 -100 59 -42 82 80 33 40 -8 93 66 -26 -47 29 -35 82 -29 5 -104 -50 14 72 107 22 35 110 2 57 -70 -10 57 -123 28 -52 -30 126 74 25 98 -127 3 -77 -42 -26 72 63 21 -24 -14 34 34 115 -57 -79 17 -17 52 91 -81 12 71 -72 -59 -79 -19 39 -87 81 -1 -48 -56 19 -19 46 -113 -15 61 19 -19 -50 -13 13 -10 67 -10 42 27 -36 -38 32 17 58 42 -113 -127 -126 -84 -43 -123 -61 40 -125 -19 -30 -125 -126 34 47 18 127 -126 -49 -14 126 -111 -48 51 78 78 75 119 59 109 22 4 44 127 -21 82 26 -34 -70 -37 28 119 -47 4 -127 -56 53 -59 95 -123 -81 -3 127 62 -126 127 29 1 87 82 -75 -6 78 -45 -70 25 -127 4 101 -45 -112 56 29 5 -65 38 -21 -7 -17 14 50 24 -78 -18 42 -23 -25 -127 -62 -48 -8 61 16 126 6 43 40 47 16 -79 31 -39 86 96 8 13 32 -47 -75 -77 21 1 -27 -40 1 38 45 24 51 31 28 -6 7 19 107 20 -29 42 18 106 42 16 -40 102 95 46 -19 -20 -40 14 84 59 72 -11 36 59 126 29 -38 31 120 -51 65 111 -43 -2 -41 96 -14 94 -19 5 53 87 84 14 13 19 21 -51 -7 -5 -22 -10 -10 0 36 -28 33 87 -9 -26 42 -29 125 30 20 48 -95 4 109 -85 43 -28 9 80 47 1 66 3 -11 -12 7 -15 4 49 52 51 30 46 52 12 -12 107 -40 74 -79 -9 -23 34 -100 -48 -6 -3 -82 60 7 -22 11 -57 -59 28 43 -33 120 -52 79 -7 -37 -93 44 -52 56 87 6 -24 52 43 -67 9 49 26 -19 -29 26 15 40 74 78 -116 7 18 -52 -64 -86 -34 -36 45 4 30 -80 -21 -38 46 38 73 10 31 66 -9 -3 -43 -14 19 -37 11 -25 67 -15 6 47 -3 -3 70 -4 46 25 -40 33 33 -62 -26 -64 39 -61 61 -34 -9 19 -31 9 -7 -42 -88 6 -57 41 -51 26 -14 -5 -30 -6 122 -31 -18 31 32 13 -3 -27 -41 61 -35 -55 66 8 32 20 -59 -37 -19 -62 -26 -14 10 25 -50 4 -1 -44 41 48 -30 -7 -17 -93 -40 15 40 60 32 31 -34 76 8 -16 56 -35 31 64 31 -37 -60 -1 37 -58 12 -10 31 83 -14 -60 97 38 12 19 19 -2 -37 23 60 87 113 -41 -55 49 -9 15 -18 48 -31 -34 -37 -12 7 26 14 14 -68 101 -40 -23 48 -86 -50 -5 -54 69 -17 12 2 -23 -23 16 22 -8 -12 -34 66 56 50 -58 -29 -12 -107 65 23 8 41 -37 -16 -25 99 -27 53 2 27 -47 121 33 41 35 127 45 0 -36 -20 57 -51 -19 -34 -59 80 -88 -17 18 -66 30 -66 56 -19 11 -20 11 -35 -15 1 28 -35 102 -33 -68 -36 29 1 18 69 79 -1 -91 -18 14 -88 -60 11 -29 -53 -76 22 -26 -19 3 -64 0 -15 -40 29 63 -99 -35 -6 40 11 3 -6 -1 -39 -46 114 -12 -53 -6 -44 76 -18 45 -52 3 66 37 -2 -42 -64 73 91 -33 22 -16 33 15 22 79 60 55 -128 -13 125 -9 -75 -81 -70 12 -70 25 -118 -41 15 -21 -84 -31 -54 -35 -68 33 -31 42 -8 26 4 -13 2 -5 -11 -38 -29 -71 97 63 -63 -2 -1 68 -62 -10 -49 61 62 80 7 -18 73 -73 40 -36 -47 -64 -82 28 -63 -102 -117 47 5 -50 -66 -44 -30 6 -62 100 -21 -50 -40 20 -78 -33 40 -6 -58 17 58 -96 78 -64 73 4 -46 13 18 -28 -126 -15 88 84 -11 14 -57 46 124 58 110 127 5 -35 127 38 51 -16 -14 51 46 -19 -9 41 78 -25 64 -6 -26 -90 -101 -122 94 4 57 -5 -40 7 -89 -29 15 -19 61 -47 -94 71 -119 -67 127 -21 9 118 -83 -97 -117 -45 -44 -15 -34 -112 2 -53 109 74 -84 55 28 126 -72 -45 89 -32 107 -11 -125 60 68 -87 -23 -25 13 52 28 -8 60 -125 43 40 -37 124 40 24 -69 -107 28 118 9 -20 80 20 -60 61 104 31 97 -18 49 67 87 -78 -32 20 49 20 -17 -64 49 13 71 48 -9 -49 -35 80 74 -19 -75 101 98 -15 -20 8 26 86 8 127 -4 -8 40 -26 17 38 2 -4 -5 85 -52 6 123 38 -13 1 -54 -47 -8 75 58 -1 101 15 53 56 -19 -100 -16 -28 -9 -24 24 -25 59 16 34 -25 -19 20 22 -1 9 -128 -35 -35 9 26 -27 -10 7 -17 -6 72 -2 80 69 -39 70 109 16 2 47 57 25 57 11 -7 7 -24 100 -10 18 -33 99 18 -44 -26 21 -16 69 -77 -36 -10 58 -8 -61 -39 52 5 14 -29 7 50 -43 49 30 -19 18 14 23 17 -3 13 55 -35 10 -43 -40 -41 -13 -22 -43 -54 13 8 31 35 72 -43 -30 -13 2 12 26 -115 84 14 -43 -18 105 -45 -11 -6 67 39 10 -54 -58 11 55 -68 -23 82 -24 -49 -5 -27 49 55 19 -59 10 24 -10 17 11 -15 22 -56 -43 -59 50 -89 4 -5 -46 22 17 -15 -38 -22 -4 5 -75 -72 -3 0 -77 -8 57 9 36 60 -1 -48 10 2 8 47 35 -54 -27 6 -23 36 18 -127 -40 -30 50 58 -43 -43 -3 75 41 36 -34 -69 -19 -6 25 38 -39 -98 58 35 -24 -94 -32 -31 125 43 54 75 -47 18 -17 46 48 16 -48 -80 -58 -26 -40 13 31 101 27 60 -21 18 20 -71 -62 -47 -7 -23 -72 61 99 66 -34 -19 -80 -79 32 -9 -127 -52 -20 80 110 22 95 16 1 69 -83 47 -34 -109 -26 -22 -51 31 85 123 12 34 7 42 -23 13 -74 -45 -22 -53 -39 -16 -34 80 -9 53 50 60 -7 95 7 48 -13 9 -62 71 33 91 -72 56 125 -65 -33 12 33 124 -17 29 -127 -89 -16 -127 -41 43 -103 -10 21 127 -78 -40 -31 -35 5 72 47 -30 -87 -48 46 -57 -3 -72 -125 59 -101 14 83 -77 2 -54 43 -93 21 115 77 -33 -127 -50 122 -127 -16 74 46 0 -115 14 19 31 26 -21 -99 -21 -68 5 46 -90 3 -69 87 13 127 -39 8 -9 55 -26 10 0 53 -91 13 27 -32 39 104 -125 13 61 62 -5 -34 5 -17 33 27 9 23 -4 45 -18 127 53 114 116 -59 -13 -38 3 1 -1 -13 66 -20 -36 40 22 59 42 55 -33 -51 -15 -25 91 -27 -37 127 12 53 3 23 19 -70 2 -24 -85 57 -75 45 -56 -90 -8 124 65 -98 -36 -3 -60 -7 -11 10 -53 94 -29 -28 92 -127 -6 -7 32 127 96 21 69 24 59 -85 15 -33 37 59 -75 -34 -28 -50 13 18 -34 -41 47 34 11 -75 -36 -35 39 18 -26 12 14 -38 60 124 -38 14 -48 50 -9 -50 -79 19 -6 127 39 -126 49 33 -16 28 -35 -13 26 30 -82 9 -22 8 -33 27 -3 -24 16 4 13 -8 -13 -128 -66 -47 1 11 -25 36 -73 23 -72 19 -55 62 3 25 -126 8 45 -33 -8 -47 -31 -35 -89 37 -63 -49 119 -11 51 3 -16 30 -8 -33 -13 24 -44 -9 -19 15 -11 19 10 50 -61 29 -60 -17 76 -19 -22 39 14 0 -9 0 -22 -87 66 -28 -28 42 -46 -15 -14 -74 -38 14 45 46 -33 64 -17 45 -21 79 -40 -8 -75 -15 68 -7 -123 -44 -49 -12 -48 44 36 29 -96 18 24 -22 -1 81 -28 0 90 -29 -4 48 -5 62 -3 -11 -6 46 -82 16 18 -15 -8 43 1 12 0 58 15 -29 -28 2 33 -20 15 -64 43 40 -2 -66 11 -38 127 -98 15 29 -37 -22 67 30 -62 9 3 -36 -12 10 57 0 -2 -14 -33 -52 -40 24 -4 -39 -57 87 -13 17 2 -31 12 -58 -109 -81 119 8 -117 -74 21 77 20 124 81 8 -66 -2 -26 -53 -5 32 5 -16 -65 82 90 5 24 -28 27 -57 -30 64 -22 -5 -16 42 36 -26 56 -17 23 68 -40 -28 -24 1 -5 -27 -12 34 -52 -39 -48 53 82 -47 73 -5 -60 2 19 85 23 33 127 -41 33 -37 40 -34 -9 -87 104 54 15 -24 79 -59 -6 -21 8 -2 101 -60 20 -57 40 16 -99 -51 75 103 -20 44 33 67 -85 20 7 25 81 -29 -43 38 30 -13 -4 72 -30 20 -9 93 -29 -82 21 -126 3 -4 -5 -2 103 44 32 65 114 3 -8 120 -9 -127 10 -33 -21 61 -24 -15 -33 -104 -46 0 24 1 50 33 -36 -52 -20 29 68 -127 -13 127 51 113 106 42 72 -25 -87 -79 -57 -44 -79 35 61 11 -38 80 -25 30 22 -69 16 -16 2 -8 -30 119 -44 38 71 -79 -120 -68 -103 81 12 2 -15 95 20 -96 -35 -80 -16 71 46 -5 -41 -35 11 87 -13 35 26 55 52 -85 -16 -73 -84 50 121 57 9 47 -36 -31 84 45 64 62 18 25 50 -34 76 56 50 -2 -47 -59 -60 -30 123 -41 127 49 41 -25 -86 32 -9 -46 21 -83 -52 18 61 64 -38 -23 -37 59 -3 41 -70 -47 67 -57 21 -68 24 -49 35 -5 -124 23 -128 34 -91 37 -8 -38 -45 -8 -36 -46 89 -27 56 -56 72 58 44 -33 48 88 -59 80 -1 -35 -110 -62 113 103 30 -9 -92 -23 -22 66 -17 -34 16 56 -97 -121 25 9 -8 -58 -12 -52 39 2 56 125 -27 110 -2 -2 34 52 -12 30 -60 -73 -127 -4 19 26 -79 -1 11 -55 43 6 -14 69 -61 32 46 69 -4 -104 42 65 -85 -21 -88 -16 40 41 -32 68 -63 -15 37 -48 127 -25 16 -32 119 -7 72 35 -65 -70 127 104 123 37 -54 43 -12 -34 20 -90 -10 107 -10 -32 -17 8 45 53 48 -83 -113 77 76 -13 31 123 126 30 -19 -33 -45 -52 50 -99 -35 19 -64 -27 68 -19 51 -104 -97 -15 118 -22 -92 -9 -55 -122 -29 -20 -89 -122 -33 -115 -12 -45 80 -64 121 69 17 92 -24 -37 18 -118 -25 11 -43 -59 3 -28 -24 -17 9 29 41 1 -59 17 -128 121 51 -7 15 -17 -10 -57 67 0 50 77 5 -74 31 -75 33 8 -8 -62 -6 -101 7 -24 -60 3 -40 110 61 125 -12 4 -21 -60 42 -14 -42 71 36 123 -37 2 -13 40 -53 -31 -122 0 55 -29 -5 96 -13 38 -38 -38 32 1 124 53 -67 83 -6 44 5 68 31 -76 55 -12 -54 44 -124 -38 5 -10 -30 62 61 9 28 -22 38 -49 22 -63 -59 98 -75 -57 -57 55 21 -24 9 -31 45 37 12 -50 -125 5 39 -37 18 67 -26 0 -44 -8 103 61 35 -26 67 -15 11 90 -29 -41 49 -67 49 48 -80 8 82 5 43 19 8 28 -97 -66 16 -67 -86 41 10 -32 -33 93 50 27 98 -128 116 46 16 -22 87 -94 3 17 69 -14 9 -43 -17 -77 -49 11 -29 -12 -7 -49 44 0 -81 17 83 30 -71 16 20 50 -73 -34 -78 -17 -3 -29 20 -27 110 -76 6 -35 24 12 -18 10 -46 -26 -21 38 -48 -48 77 52 6 96 -52 -51 -57 -41 -15 -54 -54 -8 24 -73 74 -94 -18 10 5 -55 -36 -18 125 -35 -92 23 -15 46 -2 -78 30 60 -93 29 -70 38 -76 16 56 33 -87 19 -90 19 25 126 -62 -73 61 100 54 19 -20 -96 -6 -12 60 69 -24 62 62 71 2 41 -36 127 -46 118 -31 -31 -96 10 -3 39 -43 68 -5 -46 -9 33 8 -41 44 49 86 122 -30 -12 10 -5 -35 36 -88 50 -15 1 60 22 -79 -15 3 -39 15 -59 -37 -26 13 63 28 -86 -19 17 0 74 0 10 13 5 -30 -53 -23 -2 22 10 8 -9 -14 36 -4 15 -26 17 -2 -24 22 40 65 20 31 -9 -24 17 -45 93 -3 4 -10 75 47 9 22 56 -33 8 29 -79 -44 3 6 27 -11 127 15 -60 -83 31 66 -25 -19 69 -63 -25 -36 -41 28 57 -30 73 27 27 -18 -7 81 28 -1 -5 -69 -13 -60 92 86 -46 52 18 -128 -73 -68 -22 67 65 -2 -111 -49 41 -1 -13 -20 -20 36 -18 -86 -12 -28 -127 104 -67 -93 60 11 56 -58 -45 -18 2 -128 -5 23 22 -4 44 -1 -78 -15 32 -56 26 -3 -77 23 -127 -26 73 -31 19 -28 124 42 0 88 42 -7 -52 62 72 19 -35 1 -79 -6 -49 31 1 61 17 8 1 -97 38 1 118 -36 60 9 -128 53 13 -126 -50 -35 -4 32 16 -127 10 -21 51 -122 -83 -28 98 50 -14 -30 29 20 21 -126 -122 -88 -17 -45 -42 52 -86 -82 72 -51 -67 -18 -116 -124 0 -5 28 7 2 -107 -30 -38 -50 113 9 -92 -17 -21 1 -81 -68 -111 -38 30 -9 92 45 27 -70 -39 20 -17 -25 -100 -52 -10 10 -52 -81 108 39 -40 14 17 48 25 77 0 -17 -5 -33 -2 44 75 -22 8 9 8 -61 -64 -11 119 -46 103 123 -23 -73 -48 47 9 25 -1 4 73 42 -3 55 0 -86 -23 25 37 -26 126 -63 -71 -28 -56 -99 -34 -31 51 -49 11 23 59 -49 -20 -55 68 -9 -74 -10 -98 55 30 41 43 -111 -49 0 -28 -1 -40 -64 -29 -24 124 43 -16 -44 19 -84 89 65 53 -20 -111 40 2 -52 -27 16 -80 -50 102 90 85 -9 12 -51 20 2 -88 -59 -79 -26 -57 24 -56 55 -37 37 4 -38 -2 -22 11 -98 29 0 -92 7 -27 64 -16 15 -24 -17 4 9 12 -73 -88 -13 -85 -55 -63 23 28 25 -92 -109 -84 37 3 -61 -112 32 60 9 91 10 -48 -98 -13 22 17 -17 -45 117 79 -77 40 -77 -46 -15 -31 -26 68 43 -62 21 46 6 -27 38 -54 -15 35 -53 -107 -2 77 -94 36 42 17 -80 2 -12 56 68 70 -104 90 110 -33 90 16 -18 38 -45 -50 -39 36 -19 81 27 -56 102 31 30 25 -30 -41 14 -4 67 50 -121 34 6 58 -71 32 42 38 -30 -72 34 -69 -21 -37 91 14 -38 20 -41 -78 -26 -62 -47 -11 -75 -55 -11 -39 41 -15 -124 -81 4 -33 60 25 -16 -63 -20 -34 47 93 5 32 24 -2 38 -11 53 -108 -46 57 -99 25 100 -23 -68 -26 -119 6 19 38 -18 -76 31 27 35 29 -76 10 -48 37 63 48 96 -52 24 -26 23 -56 -14 10 -26 -13 44 -11 -13 27 -31 -31 -33 -33 -83 -64 -20 38 19 -6 10 37 -68 -18 -13 12 73 -17 -12 -123 74 18 -40 -33 104 2 9 -30 -19 10 -100 -23 52 66 124 19 -25 69 28 28 54 111 -56 -6 48 22 126 -66 -67 -47 -50 -64 104 10 -5 -46 10 123 89 -60 -30 33 -2 56 8 -2 -4 -36 59 -45 -61 25 100 -14 -20 14 15 47 53 39 -18 -89 30 32 17 -19 6 6 -14 -40 90 102 103 35 -49 -36 7 -16 -25 74 31 23 5 -18 -14 68 -74 55 43 -35 68 -3 3 -68 27 91 13 32 49 48 27 -79 -58 -17 81 -66 -20 36 -28 51 36 55 58 -79 -28 126 70 -124 -75 -30 33 15 -78 -83 -16 -5 -12 57 -33 58 3 -57 -67 39 -16 -71 51 70 -7 41 -118 -7 47 97 -49 22 81 -30 -3 5 29 -11 66 68 -52 42 15 -117 -41 -47 -3 39 17 98 127 55 -41 88 64 114 88 54 -3 -35 -82 -128 -39 35 -25 45 -126 42 -27 -25 -1 -22 -123 68 40 79 13 64 -12 25 26 35 64 -6 59 -14 123 39 28 30 33 63 31 95 -83 77 -74 12 -29 -4 11 45 -23 -10 37 52 -57 -41 23 18 -26 77 1 28 -111 -7 -59 -22 75 -51 -81 -106 -37 45 24 -31 -35 -3 -71 -64 -31 -126 -15 -12 -25 75 -22 92 13 10 7 15 -44 -19 -1 -15 -27 11 16 -19 -27 -1 17 -38 100 -93 -32 -41 -50 16 30 -62 -107 -14 5 24 -36 -18 18 79 24 -45 35 -83 51 76 -8 16 107 5 39 -21 -87 21 15 87 -68 43 -37 -31 11 -91 7 -47 55 -67 125 -45 22 38 -3 -45 -12 -16 -78 -36 35 -17 -46 35 47 -42 -5 35 -19 63 16 52 17 -28 1 -18 20 86 -62 77 -87 36 -16 -18 59 -18 -63 3 36 -2 -11 37 -50 -16 66 -19 7 18 30 29 -13 -1 2 47 9 6 67 29 39 -31 27 27 -76 -4 48 -33 -22 -68 -2 21 73 9 19 45 -8 30 -65 74 -83 13 -53 0 -126 -47 67 11 127 -128 -50 -126 -17 -103 11 62 26 12 56 83 -3 1 28 -26 -66 64 32 -82 16 -3 -66 -25 61 -29 126 48 -10 4 -20 -16 -5 31 -6 52 10 -11 55 46 31 -25 -47 -102 28 -13 29 22 -27 58 32 36 6 -81 9 -74 -44 -23 -1 25 -57 -128 -5 -15 76 59 -26 -36 -38 -42 -81 -57 45 2 -39 -12 29 77 -31 -42 -125 22 -77 -27 10 -11 6 53 87 -27 4 -73 -17 -50 -60 7 44 -95 -7 53 -95 37 61 -74 5 11 71 49 -84 -9 13 -43 -25 -63 -37 -7 23 -74 -15 -77 9 -37 0 127 -7 -17 82 -20 -47 48 -46 66 -41 45 -79 9 21 45 -1 -52 75 -47 1 -48 59 113 79 -78 -19 -1 14 -41 -15 -21 3 39 86 85 -47 -58 53 27 2 -50 -25 -62 -19 -76 -62 -6 -2 -38 49 -23 59 -45 -28 -22 -23 10 -24 26 -13 -43 7 51 -80 -49 -44 -103 41 56 74 73 35 -8 19 -61 17 -103 -39 -76 -74 -52 32 2 60 -65 -10 10 -28 16 -11 -52 3 7 -64 31 -101 -43 91 39 -89 -7 32 -43 -7 40 44 -30 -3 -33 -17 29 -6 -47 -41 59 24 52 -9 -13 3 32 76 -60 86 -18 -91 -54 103 -44 29 19 -6 37 3 70 -11 55 -14 14 62 103 92 38 -77 26 -71 19 85 61 25 -5 32 56 -119 84 -124 -1 53 -29 -53 -86 49 -93 8 -15 17 -98 -47 -61 -8 -64 -98 117 -117 -54 -61 87 -27 -98 -74 -115 124 -39 9 25 2 104 -43 -10 6 14 -2 -41 35 5 40 27 -45 -125 2 91 -109 -9 41 19 -61 97 -50 72 6 -42 13 39 -14 -91 -10 -90 -14 -118 -61 75 100 22 19 1 11 59 -28 1 45 -57 -4 -12 26 -48 -82 -12 -4 26 -59 1 31 47 127 -8 -103 9 118 -8 103 -62 -69 103 -24 -122 36 64 -45 44 -45 -24 8 8 53 43 20 -71 21 57 2 62 126 10 -9 9 127 5 58 4 -26 57 -21 86 7 24 121 -46 75 116 51 0 83 127 29 3 -81 104 63 -19 127 37 22 54 78 49 123 127 81 46 48 43 81 86 127 86 -4 127 -28 98 39 99 108 60 65 23 22 14 52 60 76 28 68 -41 -71 -29 52 79 -60 6 15 -128 82 118 36 51 3 53 -104 2 27 1 124 -50 37 71 40 -20 127 10 56 7 -73 125 50 -7 -82 -37 -126 38 -53 80 55 47 45 -27 16 -95 -82 -88 21 -94 -16 102 12 22 -109 -108 -22 105 124 97 -67 5 91 -86 73 -10 48 -81 10 124 -44 66 41 -83 -33 71 67 12 69 -44 84 24 -76 -115 47 -115 20 85 -114 -2 -73 -125 -36 -19 -33 79 87 44 93 -15 56 54 53 -19 1 -87 -77 7 -80 -20 -69 -34 20 65 -11 0 -4 24 -44 46 -28 11 0 41 -74 -106 -29 -53 -51 72 7 50 42 -23 -70 -15 43 -4 -51 -22 8 3 13 86 16 23 -107 70 44 -5 -114 61 12 13 -9 -57 -42 44 124 -1 50 -44 -42 17 20 -12 -123 -7 28 -22 -1 92 -61 -41 -88 58 -18 -4 56 -13 -59 17 -38 81 27 45 87 40 10 27 -51 -112 -75 20 -84 109 46 -124 -14 41 -64 -67 10 38 -15 13 63 -7 2 36 20 -77 6 17 15 -51 26 45 -28 45 -14 93 71 -45 -39 46 54 124 54 53 -34 -44 41 -126 45 -72 38 26 -13 -61 39 -108 -128 -12 -28 -10 -26 -88 30 -67 45 79 1 -62 19 45 108 72 39 -68 -118 64 51 -68 2 52 -60 -26 -77 -23 -18 -128 -53 -127 66 -42 23 -44 -55 -67 -49 98 62 1 21 -11 -36 -14 -73 -57 69 11 35 -55 -36 26 -127 30 -91 -125 15 110 -29 55 4 -18 -92 -123 50 38 69 -47 62 8 -65 -39 -55 -35 -13 -67 -109 69 -2 14 -65 12 71 -37 37 9 36 95 51 125 -47 119 -21 33 123 -8 54 58 -70 -68 50 -9 -35 105 -74 -53 10 94 -5 51 88 -119 -2 -15 -47 19 -50 -32 9 -29 79 -76 65 39 6 -65 63 49 -58 21 -27 -120 -40 23 2 -7 -39 -91 47 88 24 -94 -25 58 -45 16 36 -34 56 -59 -17 -41 -62 -3 -60 -56 -3 13 -126 50 110 53 -62 127 -107 -34 97 126 23 -126 -85 -8 65 32 91 110 33 49 -12 31 97 -14 30 2 -101 -96 19 81 -68 21 56 -55 8 -56 -128 18 -19 -20 67 41 -14 -59 116 -6 46 -23 20 -80 -6 83 -92 -127 -1 -45 32 71 -24 -14 3 127 -120 -127 71 -33 48 -28 -27 -121 9 -27 -3 -33 101 -82 24 -128 -44 -11 28 -5 42 -21 -17 -66 -24 -127 -121 107 -19 -51 29 -29 52 33 -13 -126 -98 -40 -31 -117 -119 29 -125 -113 96 62 -59 46 27 122 -85 -65 -10 -44 30 -29 -83 -9 -3 28 -50 -78 9 -45 110 -75 -18 -117 -8 -71 -123 -26 -5 -27 -18 70 61 48 -31 -21 73 69 -39 79 125 87 71 76 117 -57 81 11 60 15 -37 -40 10 -121 -35 39 16 12 -88 -18 41 -28 88 -5 3 97 87 55 -127 -35 -21 5 28 42 89 10 36 -12 57 19 -15 5 -34 -68 -115 81 -70 41 22 -127 33 -26 -122 -65 124 -32 -7 -58 -2 -54 -46 20 -75 -125 -83 17 11 -21 69 125 41 -44 -43 -118 45 3 -13 49 -17 102 39 -8 14 -58 -60 -3 22 -4 32 -41 68 10 66 -7 16 65 -57 108 23 -10 49 -13 -52 -18 -1 29 20 -31 -23 26 -19 23 53 65 40 -5 44 -36 31 50 -79 30 -44 -27 60 -50 -76 94 -111 3 -36 42 71 58 57 73 126 -22 -13 -65 -115 3 20 10 46 -54 29 -32 120 86 -90 -66 6 19 -68 -8 -29 -29 -89 -72 -58 -89 -50 12 -44 0 -15 -11 16 21 32 -109 -61 25 -60 57 -24 58 47 -51 -59 -16 22 -27 72 37 -115 -125 -55 -22 -37 22 -108 -21 53 -17 -12 -35 -49 -62 -7 67 -75 14 -77 94 30 19 -8 -11 77 64 11 11 80 -79 -25 16 22 -24 -13 9 23 -6 -117 -100 -36 12 71 -8 -13 4 -26 -80 -75 104 -112 -9 -8 49 -16 50 39 -75 -67 5 -16 73 -42 35 10 80 -32 87 -92 34 127 -107 -79 -7 38 13 44 1 67 67 -67 20 -75 75 16 73 -117 126 26 127 -110 -42 -61 127 -32 -110 -41 102 27 -8 18 20 49 37 -20 -79 -113 -94 -127 44 48 51 -53 21 43 53 69 14 -110 84 23 53 95 -16 84 -4 127 64 -27 -71 65 43 113 11 -25 -44 -6 -21 85 -26 5 124 -8 125 -6 59 -7 82 21 -3 -18 105 -8 -29 13 43 -18 56 33 -13 20 39 100 5 91 -10 50 11 83 -70 -80 39 -29 -16 13 70 -76 73 -10 -55 50 30 19 42 -59 -44 37 15 -23 37 -40 105 -9 77 121 44 8 8 -35 2 -17 58 63 -10 -128 -39 65 -36 3 -5 68 92 -42 -45 67 -2 -17 -66 -100 126 -40 24 76 -15 9 43 -65 -11 -10 -10 -30 56 47 36 -52 -11 3 57 1 -55 -19 -19 79 -128 -57 30 31 72 -16 -38 -19 59 -76 -19 -28 44 -55 -40 77 -32 -47 111 -29 -10 56 -42 -15 64 118 -73 -51 -35 -44 -97 38 48 26 8 70 33 -70 -34 41 -99 127 91 -9 -16 6 -84 -19 126 16 -9 13 -99 7 -23 -49 22 42 57 14 -9 -67 -29 -25 44 -120 -78 126 -25 -103 9 -127 -28 -15 -40 99 -23 60 81 17 -34 -20 -17 -19 79 18 -117 -63 56 -3 126 -27 123 90 -67 -25 -6 94 33 -51 64 -6 31 -41 10 11 -12 -21 -79 34 -72 98 -118 -21 -33 -36 96 67 46 -18 19 -53 -13 -85 -16 13 -34 45 5 63 -108 28 27 55 21 90 20 96 -86 0 -34 -70 -2 3 -90 -8 -59 -46 26 -69 82 25 67 44 -40 42 -66 -2 62 -75 -28 -52 -12 44 -30 58 -3 -7 35 -9 -54 -11 -62 -40 113 -19 -2 103 -33 -40 50 -43 47 -19 35 26 21 31 -75 -6 -33 74 -6 35 47 73 -37 7 -40 -65 49 -71 -11 126 -56 -107 19 -48 -7 -18 9 81 24 34 5 34 -33 -38 35 -54 -46 79 -10 -35 103 -37 17 43 -71 19 49 -32 10 124 2 33 -37 89 9 13 1 34 74 46 34 -18 -51 30 -9 -41 -13 71 10 -97 -9 -16 9 -51 127 -35 64 39 32 90 -5 96 28 -66 67 22 -26 -27 -34 -3 104 49 17 -94 32 107 44 -61 -22 -60 48 -93 -12 -88 -99 127 -100 -127 -15 24 -53 -26 -124 15 3 44 -128 -55 16 -128 46 -42 -100 -18 -5 30 -27 -127 8 -40 -128 -34 22 -2 -45 -103 -49 -52 -45 35 41 7 -41 -90 -6 -128 -127 126 -112 -15 40 88 35 17 81 78 -13 -90 127 -79 53 109 -94 -22 -81 -44 6 87 70 -94 22 84 -118 127 80 97 -5 73 59 -96 -23 -28 -52 -67 -79 -50 92 6 33 125 -92 12 -61 2 48 45 19 39 -6 -41 -72 36 -21 -41 59 -76 18 43 16 -23 -63 123 -62 4 -48 -19 126 -46 7 -46 -2 -22 23 87 67 -35 -93 29 -15 -2 11 21 120 -15 -29 15 8 12 42 110 31 -56 -17 108 90 -70 -6 48 48 -61 10 -42 7 -5 -18 7 21 -3 65 -32 -23 39 -3 -97 -66 -29 -5 90 113 22 53 46 84 30 44 86 12 127 12 -9 -34 -36 38 84 126 4 47 36 -27 -63 -108 18 -51 89 119 -59 -6 -6 -12 -15 29 11 -53 -44 23 65 11 -116 5 76 93 -83 -77 -39 32 110 94 38 4 -10 -3 -37 14 -80 -26 121 -33 80 6 15 47 -55 4 14 -66 83 24 121 -75 -17 -117 125 -66 -23 96 60 85 71 63 68 1 12 30 127 6 40 28 -29 -128 73 0 34 -28 2 -40 -6 4 6 -77 17 -33 -59 62 59 39 -2 46 18 75 -45 28 -17 -17 33 -7 -9 127 47 124 -47 127 -29 48 31 -24 -35 -2 29 -63 29 57 -70 4 -16 -13 24 15 -79 -27 -33 -125 116 126 0 -115 -98 77 -40 -20 -17 18 64 44 -64 126 67 -17 -29 -2 -34 22 -31 -41 -5 18 101 -46 37 34 -45 45 21 -12 68 -44 -48 -46 53 79 -121 36 25 5 70 11 -55 12 42 -25 28 8 -95 54 -16 -71 57 -36 80 -83 54 50 45 -31 108 -36 12 -37 0 70 47 -116 -25 87 38 100 82 121 -5 -45 -8 68 -33 -21 23 13 70 -37 -83 43 -5 -47 -14 -19 26 48 66 -18 66 3 27 64 93 9 -61 121 127 5 49 70 -56 -1 -25 -47 -20 -2 14 -87 -17 -15 33 -4 -15 7 8 6 -119 46 -49 73 -40 -87 -27 -15 35 -16 53 100 56 84 32 126 27 -33 -22 -41 -2 101 -58 63 27 -9 72 33 80 93 14 -79 -30 -61 30 67 47 -62 -8 65 47 -107 16 -36 -4 -65 55 52 69 -29 61 123 58 -1 -30 -126 71 -63 -9 18 -34 50 126 107 46 54 42 76 -18 -22 6 -33 61 -12 48 39 -20 -16 70 -73 49 -7 27 85 32 57 61 2 7 119 16 42 -1 90 54 9 87 -69 18 122 51 11 35 -32 -55 -61 124 26 125 34 123 61 10 -36 -77 18 -41 45 9 8 -91 102 48 49 -103 -122 40 86 37 8 -49 52 18 -27 16 35 -1 -119 44 103 -58 4 67 -40 -61 20 -52 31 -8 69 -43 126 -27 56 -40 85 -39 -45 5 48 11 54 -13 30 38 3 -25 -14 0 -8 -106 23 -12 -44 24 -36 -90 -2 -19 -66 29 112 -10 120 -90 -37 2 96 11 28 68 51 14 16 45 -11 16 -66 -128 -25 -3 -3 -66 50 -22 -73 -65 -22 -57 -11 34 -48 -17 -67 -43 66 -10 9 4 -26 62 65 6 28 -46 13 113 -4 -6 -29 -23 21 -78 -40 -20 50 4 -11 -5 1 3 -92 -102 -126 -109 -92 -27 46 21 -13 46 -47 -117 21 -17 -2 36 -106 7 9 -42 69 -19 54 10 -70 6 -44 -25 -18 68 45 -35 1 -39 -95 -79 -1 -32 -64 -88 -85 -3 29 73 -66 11 -120 59 -43 66 -60 -97 23 -20 -37 -122 29 99 -33 54 25 59 -16 4 -126 -23 9 107 13 25 -43 -128 -55 -5 6 -85 -37 -38 28 2 34 -53 -64 104 -9 -27 5 127 -54 -22 34 -87 -58 -23 -46 -79 -69 -105 19 18 -14 18 44 -25 -27 49 46 87 20 -122 19 3 -88 -8 52 -18 -9 37 54 24 48 11 -98 -28 -108 106 -68 37 77 -112 42 35 -60 -3 66 -112 90 42 29 92 68 49 9 60 72 -55 7 -16 71 55 -6 27 74 -41 -13 -20 -19 -14 -77 -38 65 -19 -23 52 -127 -59 38 18 -31 34 0 -65 11 28 28 -37 -3 -80 -10 31 38 53 34 6 -15 -18 -5 -35 28 -41 -29 -50 15 31 -60 -67 25 30 -25 -15 -7 8 -94 27 21 13 -4 -9 44 3 -12 -31 35 35 -11 -7 49 16 2 27 105 -12 -64 31 -23 -44 -63 23 -73 -14 -96 31 -7 -126 14 -39 37 7 29 111 14 -48 33 10 -34 59 57 13 15 -3 67 -27 24 -34 -50 70 84 39 63 -21 -61 -2 -67 52 -17 -63 -17 -32 -32 34 -38 -2 -26 -126 -5 -20 -14 39 -1 -31 -77 83 63 -72 -51 33 -12 123 35 -30 16 6 -62 -12 -91 -21 49 11 15 58 42 59 100 9 75 -87 -128 -62 8 89 -42 -42 -12 -109 6 -119 -6 3 -4 18 -15 115 -40 53 20 -82 -28 42 8 14 46 2 81 -4 -126 30 26 29 54 123 -7 17 -16 48 -122 17 -62 -24 -79 4 29 19 -102 6 55 48 -14 38 -76 -44 77 75 55 5 -11 18 11 -40 -58 -115 74 2 59 -48 56 94 -15 65 19 -76 14 16 33 9 -19 -27 -96 -46 -25 -12 -101 19 -49 4 -21 -43 -5 -58 2 -56 61 -127 -17 -43 9 43 4 78 25 13 -17 -62 -39 0 -10 -18 35 25 51 32 9 28 68 -4 -11 52 44 -12 77 43 17 17 0 -1 101 2 6 8 -70 -16 60 -70 22 36 -19 -5 -20 -69 10 9 -48 -47 -12 31 -98 32 3 45 76 -42 -6 109 33 -27 62 -52 14 -82 -26 -44 6 91 127 16 -47 82 29 53 98 -28 40 50 -64 5 -112 20 -54 86 32 -24 -14 3 12 68 40 -11 33 9 -45 -69 -23 -18 -40 -25 37 52 -5 6 124 -47 -105 -39 -6 -34 70 19 33 12 -82 74 -45 -36 33 51 103 -107 -65 27 -30 -23 11 -41 4 75 -31 0 53 17 -40 20 4 51 10 22 67 -36 -118 3 -13 49 104 -1 -15 61 -66 3 -2 124 13 -22 93 -15 -30 -48 -43 6 -33 21 31 57 127 26 -89 67 72 119 125 43 54 55 3 -37 30 62 31 -15 42 3 53 -73 121 -48 76 53 34 -48 36 -25 56 15 -30 -14 7 54 43 92 52 -59 98 -6 -54 73 -13 26 43 6 121 5 -113 74 125 0 15 28 4 -72 16 127 -123 127 117 66 60 125 38 88 -61 -4 13 3 6 126 3 58 66 9 35 -98 3 121 -102 -15 -101 -11 111 -1 10 37 55 35 127 15 -44 -84 39 16 -52 8 -50 -44 -61 45 -20 28 77 7 -15 -9 52 -4 30 -25 -56 -36 28 -71 -38 30 -15 -56 4 36 23 -56 5 -98 -50 -41 33 103 33 -104 -74 -2 -39 -36 -75 -42 -27 -65 47 -41 -36 -81 -34 123 7 -105 -35 -51 -101 -22 -3 -22 -22 60 73 -64 -88 89 -35 21 11 -20 47 25 21 37 48 -57 20 43 22 44 -102 -23 -44 33 69 -19 38 2 21 -47 -51 -25 43 -48 -54 -53 7 51 58 12 24 -41 50 -41 -31 -54 -30 -4 -7 -85 -36 31 49 59 -77 -47 -25 -66 11 15 43 -12 113 -20 53 -51 16 85 -22 87 111 2 19 126 18 -126 6 42 -5 14 33 -108 71 -55 23 -14 16 76 68 63 27 -47 4 -6 -62 6 106 -64 -42 15 -110 -91 21 -24 -18 15 51 53 -43 -23 3 -85 -49 5 -6 -29 51 62 22 111 -94 -62 -18 -7 -26 9 -14 39 -34 -17 83 3 6 -93 -25 -11 47 22 22 12 31 -27 -45 -1 9 9 77 -76 -14 73 75 -42 -20 -3 -24 -53 9 -38 -10 -12 38 37 21 4 -17 25 -29 -19 73 56 -34 -55 -101 81 113 86 74 40 24 82 -13 4 -15 31 -1 127 44 31 -12 44 -42 -52 -42 -16 76 26 78 -72 0 -53 36 68 62 -76 49 -30 -6 25 3 0 97 -78 86 -14 124 -77 6 -44 25 26 -8 49 -71 -35 36 -39 80 -50 23 -43 -10 -5 26 -3 -52 -61 -4 31 -29 -9 0 -4 5 -22 20 6 53 -68 22 10 -29 74 37 26 -4 -11 -13 -27 -31 55 22 5 -66 1 72 36 -27 70 33 -36 -80 -6 -15 -32 -70 -6 -43 -74 1 9 -59 -26 -6 69 -46 1 -65 18 -1 -19 47 -28 31 49 -67 49 -44 15 -12 23 20 -33 -2 -58 -61 69 24 -41 -74 -6 4 -8 -19 15 -16 12 1 10 -8 -12 2 33 -120 -33 -67 -42 -13 8 59 -29 -6 -39 14 12 25 53 8 -25 3 -39 -19 -15 3 -58 -17 -47 -9 37 -19 47 126 9 -33 -41 56 66 -18 -89 2 29 -24 73 12 34 -3 27 -65 -22 21 -18 107 16 -20 31 72 -6 -5 61 25 -3 33 33 -87 -85 -31 20 -1 -25 -37 -8 74 -22 24 -2 114 -35 -17 -51 -30 9 -6 -24 -41 2 11 48 51 -8 28 -80 -38 20 28 23 43 -14 68 -84 -119 -7 24 21 -16 -85 -123 18 -38 -10 59 -62 127 97 125 0 1 2 -63 30 91 -7 40 60 0 -52 25 -57 126 79 -100 -102 84 -11 -37 -31 9 125 122 2 108 50 57 -51 6 48 -26 -97 32 -27 78 0 32 17 41 -69 70 -60 9 -52 -6 0 -15 -29 -53 -60 -8 -116 -87 -127 38 11 58 -17 88 127 94 -65 -31 42 41 84 -16 7 -93 -125 -77 89 -78 5 94 22 22 -30 88 65 -32 -120 -28 68 16 49 79 23 12 125 -33 118 12 -8 36 104 43 -41 95 -97 -19 -57 -34 -39 -30 -7 77 12 99 1 51 43 -50 -59 35 -20 -21 -35 126 -22 -32 -4 -128 3 -52 69 -6 -59 -70 -15 -36 -101 21 2 22 -107 14 74 -78 32 17 -1 -70 -51 102 21 -126 29 -109 4 17 33 15 40 40 31 -49 -91 54 42 -28 -75 68 18 -15 -67 -128 -92 16 -75 -32 91 -33 -42 45 -12 -107 -118 -75 24 -75 32 -42 102 -83 32 -110 -16 121 80 127 -94 42 -8 33 102 87 -77 -17 -128 14 98 -84 73 97 -36 9 48 127 23 55 -44 30 -21 -96 127 95 -26 76 53 -128 -11 24 -60 59 76 9 8 -21 -117 76 34 -20 -62 15 -74 -44 5 42 -3 -31 -127 -4 106 -40 10 -108 57 58 -79 -128 39 -11 -13 76 -36 -89 -49 88 -78 10 -23 122 -15 30 -7 98 15 62 -10 116 80 77 74 -15 1 54 -84 -38 63 -24 26 89 -67 41 9 29 50 -84 -34 -49 47 -47 -47 69 56 32 -81 98 4 42 -41 23 125 63 15 26 -9 11 87 71 29 87 16 29 21 -19 89 19 8 16 -45 23 34 38 42 -44 -39 11 107 127 127 56 91 11 69 9 39 -47 -87 -100 -39 -13 -18 33 1 -10 79 10 79 -58 127 39 -75 43 124 32 -18 82 -33 25 80 81 15 -64 17 45 2 -8 -26 -18 65 4 45 10 -6 16 -6 -15 -25 -54 -49 3 -8 22 80 29 -12 -24 -66 35 -52 25 -4 63 -31 9 3 34 13 15 -37 44 72 90 -2 -12 -101 -10 -17 -4 -26 -43 17 -5 -23 -21 -12 42 15 3 64 22 36 4 3 -63 21 -37 24 36 -20 27 -13 -31 52 -16 1 -30 18 26 3 0 -84 33 42 79 29 23 -2 53 -12 -28 -9 48 39 16 -9 10 19 -42 61 5 -44 -1 -39 -5 36 76 -61 48 43 -15 -72 86 -76 49 18 -6 17 74 3 50 31 69 -35 -56 20 -34 23 -128 -1 38 90 14 -30 -51 82 -48 47 40 43 121 -18 99 -31 21 88 7 29 -29 -41 -16 0 -29 35 -10 -7 49 127 -61 0 -61 11 -54 -25 -37 -60 -106 45 -33 -40 41 -30 9 -38 66 -46 55 2 -17 20 -94 -69 63 -76 1 27 39 75 82 75 50 -15 -99 34 26 71 -14 -16 -19 -100 -112 -19 -92 7 51 25 -37 -17 -128 -13 48 -42 2 -2 38 -78 -53 97 16 -83 -78 -33 -34 10 -126 -68 -32 14 3 3 -102 25 36 -46 3 12 -67 99 -118 -53 51 67 5 -34 -17 42 -108 8 -57 -4 72 -29 1 79 -122 -66 20 -38 26 -127 51 -58 11 -49 25 -18 33 65 48 82 14 -11 9 -107 51 -31 3 6 -127 76 100 -123 88 -26 7 -27 -120 -35 -94 -37 -16 32 -116 -26 -36 -4 -31 -29 -14 -3 -96 -9 52 -3 35 15 -40 6 12 15 -80 -36 -82 4 124 15 -12 47 -1 -8 -63 3 25 -26 42 34 -57 -22 16 16 93 58 -50 102 -74 -39 -36 63 46 -10 29 -12 13 39 40 -16 -58 -42 -33 57 53 55 49 -84 103 56 -70 63 -104 -11 28 -21 -46 59 43 -1 -29 19 -2 4 -84 14 3 -88 -28 9 37 50 21 -42 9 -2 50 5 63 54 83 17 50 -46 18 90 69 -28 34 55 -103 8 -33 -38 -55 -24 -11 -10 -71 -32 -58 -4 6 -6 0 95 77 11 42 -35 -32 -10 -81 -47 -25 -12 55 -59 29 4 14 9 68 -31 -77 -5 -24 -1 42 -6 24 42 -66 22 17 -9 -49 -18 40 -39 -23 12 13 -16 -5 -47 -44 39 -14 -15 -20 36 -42 -30 28 -71 -36 -36 6 -89 -46 36 -28 10 26 12 30 -127 -94 22 -54 82 14 -51 46 -78 -68 -38 -33 14 19 -47 102 25 -17 -18 -2 -20 81 102 -114 71 68 -44 47 -39 7 4 -52 42 -13 26 54 36 -42 -63 126 18 114 8 51 -3 49 63 14 11 -84 12 -22 -56 48 -99 88 69 46 58 116 -4 -38 0 -9 -84 -14 81 -90 -48 51 -14 -30 75 -63 18 -10 118 -48 37 -11 85 31 -106 23 -18 85 3 -31 7 -41 0 70 18 61 -36 -10 36 20 16 85 -18 127 125 30 18 0 -32 50 20 16 -33 15 35 8 9 47 19 16 84 43 82 -7 54 43 13 33 8 0 -25 13 21 19 71 98 68 32 -20 -31 17 -31 -18 -30 15 -24 18 -36 51 54 -32 21 64 -63 -3 -98 20 18 30 53 -39 10 -71 -34 -61 -48 11 27 32 5 18 14 -23 -19 -27 -21 -68 -39 -38 67 36 72 -40 108 -39 13 13 42 -49 -77 115 33 -22 21 18 17 -88 -9 17 60 56 -95 1 -62 -7 90 -81 12 64 48 -5 29 -20 -12 15 -6 -12 49 58 33 -45 110 39 -2 -15 -29 9 -23 -33 46 -8 18 -51 9 -22 30 73 27 80 -23 117 98 7 -128 1 56 -14 63 24 -9 -39 -58 12 -127 -77 -20 -13 -47 -71 45 45 16 81 -30 127 21 -59 -23 -5 -19 -61 -14 77 2 8 19 83 21 31 -6 -11 25 -21 -58 26 -37 22 -69 -8 -31 -20 -5 5 9 5 -52 126 8 -8 44 -9 66 10 -3 28 -20 25 91 46 -23 54 -53 23 67 -57 -77 -122 1 -81 -1 -115 19 -61 -1 -15 43 3 -16 -43 50 22 4 -17 31 0 -37 5 15 38 -105 -22 -28 87 -32 37 42 72 -20 36 57 -1 85 49 21 -89 97 -17 104 102 78 36 5 12 63 38 74 119 3 104 -27 -39 -23 -42 46 87 29 10 3 76 9 37 -32 -34 14 6 -10 17 -12 -42 -37 84 51 -113 19 28 57 20 48 -30 -35 34 -45 -19 71 -24 19 48 5 -95 -19 5 -37 69 19 25 -61 -45 -58 30 -29 122 37 15 5 -102 -6 -15 3 -33 77 -32 -3 89 -93 -69 -58 -55 -4 -7 -12 60 32 -45 -6 -67 6 -30 -18 28 59 65 -15 -25 68 -18 -35 -25 -22 -34 -13 12 33 -70 5 -46 -25 -12 -34 -8 -88 11 -31 41 -48 -16 -45 56 45 6 17 -28 3 37 -7 -23 1 -11 -28 -2 -125 100 9 -47 9 29 33 41 3 -71 -28 24 -84 -51 -52 -28 -62 107 22 -27 44 66 32 12 -93 -39 66 -52 -38 56 50 -51 -104 12 -5 -75 -76 -70 -62 -40 33 104 -68 20 52 -23 -101 121 10 -12 48 -11 -105 32 -49 10 127 -36 -27 44 -13 -41 -84 25 0 -63 85 9 47 38 74 21 10 21 -25 34 39 9 87 54 79 43 50 54 36 100 26 60 -43 30 23 -28 59 41 -51 -39 25 14 55 -41 -8 53 -94 -50 66 82 -68 96 -38 -54 -65 3 -12 -19 -8 34 18 -25 5 15 -17 23 26 -73 3 34 61 35 -45 -16 1 -42 -10 45 -26 -102 46 -24 60 -28 -50 17 2 12 -84 41 32 -48 9 38 -45 -44 35 107 -60 -39 -57 -1 -10 -26 24 15 -60 70 -66 -60 8 -22 9 -77 -23 -115 -10 -83 11 21 18 -97 -29 9 7 -60 -26 15 -27 -36 -71 -1 95 -7 13 -50 -120 10 -3 -29 -16 -36 -34 57 41 47 29 -109 9 2 -25 44 20 56 22 -6 68 89 -22 -14 16 27 -101 84 -50 43 -23 -18 -46 -34 -21 75 -18 4 -3 -98 -19 50 6 44 38 34 18 -54 -59 19 -14 -3 14 30 12 35 -85 -86 25 47 4 42 24 31 21 18 8 49 43 -15 -24 -12 -39 24 -54 46 39 81 11 8 -64 7 -36 -82 73 -56 -28 40 -50 -88 50 -68 -8 17 -11 -24 9 -96 39 8 99 58 4 -127 -16 78 -122 14 39 19 -128 -52 -29 -43 -13 -31 -27 21 -15 33 54 11 -2 57 39 -46 65 75 -45 5 -7 48 -8 43 -63 34 -113 -51 78 -16 -9 127 32 -93 -15 49 -69 -67 3 -70 25 -21 2 39 85 -12 -26 7 41 -12 -37 10 -104 -22 -127 -1 -30 51 -13 -52 101 -19 3 -16 -18 22 -61 87 13 -31 -79 -23 -4 -91 84 34 84 52 22 24 -10 4 24 48 -31 -3 -24 31 -115 -30 124 -12 -89 12 5 -128 -7 18 -70 59 124 126 -70 -6 36 127 -21 29 77 39 -125 -50 -16 10 -123 -2 117 -44 -52 -74 3 123 44 6 31 -126 -3 -67 -5 25 36 -7 75 -117 -75 46 7 -44 -51 103 -26 -18 -125 20 18 2 -47 -29 24 -75 25 -109 115 -97 24 -80 90 -72 -31 51 23 30 61 -79 -4 -8 54 -77 76 89 -55 1 2 17 127 -22 -122 75 -47 -124 -65 -24 -42 44 -19 -40 -59 -34 -44 119 31 -127 39 -1 -74 44 -5 12 -35 -39 4 51 54 17 127 9 -12 8 16 37 30 -5 105 -10 38 3 83 -67 -127 -7 25 42 -21 -12 -43 63 30 37 -101 -125 -84 38 75 -44 -12 -33 -69 -79 104 -94 42 -54 6 20 -8 57 -84 -21 -59 71 -39 -40 42 46 113 79 -50 -20 -40 -59 -13 17 0 -15 -3 -9 2 83 -11 79 8 -45 57 43 9 12 111 27 92 -55 17 -66 4 0 -5 -37 15 124 99 45 -1 38 9 -97 57 7 -117 50 -112 3 -128 -6 -36 15 -56 -93 -50 -34 -126 25 25 1 -88 -101 -60 -24 -42 0 -7 31 10 40 -33 27 61 59 43 83 123 4 0 -107 -59 -8 -61 -55 81 25 -35 -43 44 -41 -100 16 109 -26 102 -48 -9 6 -39 45 -26 61 36 -10 16 -57 58 29 12 96 -32 19 24 -126 43 -14 36 -39 -54 8 16 -116 -20 -48 -106 103 13 -34 -51 -7 -31 31 -59 90 90 75 67 62 -11 14 -34 -71 -45 -77 -26 -62 110 71 47 -92 -103 -15 122 -17 35 37 30 127 -33 17 -55 -39 4 67 -17 -30 -24 16 11 -22 -8 -20 -24 18 29 -53 40 37 -1 -11 19 53 -14 44 23 45 14 46 15 7 72 -39 -114 -10 -52 -60 -73 67 73 -12 29 -6 72 -47 42 -44 -24 -11 -9 -67 74 -115 31 103 -38 -64 7 -95 28 -16 -29 -108 15 -21 22 66 -39 -3 -123 39 74 -32 -48 4 -59 0 66 103 -63 22 -27 16 -8 -87 59 31 21 -15 -112 -57 -25 -11 30 -68 -5 -20 -39 83 49 -79 0 -40 36 79 -98 -4 -34 -31 -36 39 3 35 21 -14 49 -85 119 25 -59 -10 -97 -29 21 19 59 -3 -128 -17 0 76 9 45 -44 120 -6 11 2 -39 16 50 21 -1 -8 -7 -66 58 -49 -25 -15 63 -67 62 11 15 1 123 -17 -13 -109 -15 -90 -80 98 -97 -14 8 69 -87 7 3 29 -40 -33 42 32 42 -5 -35 105 14 50 5 -97 32 127 70 -35 27 -55 82 11 43 -92 56 -50 9 51 27 8 -22 -21 -48 -43 -108 -28 12 -21 -46 53 -3 29 122 58 72 -62 41 -1 -11 -120 -51 -101 -32 -109 42 87 22 67 -55 -13 -85 13 81 -26 -45 23 -72 -52 45 67 18 47 30 -47 -32 60 -55 -32 -41 41 124 59 -60 29 7 127 -6 0 -95 57 -7 36 34 -42 30 22 8 93 -23 85 39 -1 46 121 -46 45 57 27 -7 17 48 19 78 0 -42 -80 75 -39 98 38 41 118 14 72 46 127 56 96 -12 6 -55 59 93 11 -81 55 38 9 -19 120 -44 -11 -69 125 -82 -21 84 40 -12 17 67 52 44 55 77 53 -72 91 127 75 -35 62 -20 -68 -9 -97 51 -35 -81 -29 -86 5 15 38 74 60 9 11 -57 110 -42 -5 54 -9 -35 1 9 7 24 -8 10 35 35 36 -43 -45 -12 -31 8 -3 2 -1 23 -86 2 -60 70 47 20 72 11 -22 3 -9 -25 -58 -42 -7 -16 7 16 -66 -36 94 74 -2 -31 -39 -40 52 93 7 9 -7 -78 -41 9 81 -57 -81 -33 64 50 47 58 51 -10 -18 -2 -30 -58 3 22 -127 47 45 -48 -88 -39 -46 7 85 40 -35 25 9 -63 6 -22 -68 41 -6 30 -24 62 28 -111 -106 25 4 -80 28 67 24 -35 -43 -44 -15 -7 96 -28 97 -105 13 88 75 9 46 -99 105 -38 -67 63 90 45 -45 18 47 81 77 -26 -12 -29 -16 51 37 7 15 53 -47 11 -4 -76 57 -31 -24 -63 5 -11 -71 40 66 5 -61 18 16 -83 46 103 55 -64 -98 -5 68 -4 -20 45 98 17 0 -87 51 -12 -17 -10 -116 48 55 -45 127 -29 -16 -113 31 -16 -85 85 -60 7 -45 -74 -67 -100 105 123 79 58 -21 -10 -103 72 -17 7 -71 29 78 -44 125 -101 -9 -2 46 -51 -105 28 52 -49 -27 22 96 5 28 15 -63 6 -52 82 7 72 43 -47 -27 75 -66 -34 -79 -91 19 35 27 127 69 -75 75 36 35 32 80 -99 -77 -48 -21 119 40 13 -59 107 -104 127 -72 -106 63 40 88 9 -8 76 -56 4 125 91 39 123 -93 -36 -7 -97 -94 -7 20 122 -42 -87 -32 26 -23 -52 -46 4 -45 110 -53 -70 -28 91 -39 57 5 -44 90 118 -33 44 112 4 -48 25 37 2 31 -34 97 -50 -94 -63 3 126 17 -49 7 33 -63 -36 -100 51 -60 95 -12 -15 123 -26 -5 93 65 34 62 -128 112 -24 127 121 127 -17 66 -31 68 -20 -58 -127 126 87 -107 -69 -58 -112 126 -70 41 32 -93 -8 -111 -79 114 -72 -119 -111 3 110 -23 86 -26 99 -11 -52 127 -92 -106 -80 22 -22 -14 -74 8 84 -54 -40 61 -90 31 -61 -127 -26 8 22 -91 -9 81 -57 112 -86 -36 76 31 53 42 55 7 -61 -11 34 -99 63 -46 -119 127 37 -22 -85 -107 55 61 -31 45 1 -109 -65 -52 -37 -52 10 -96 -31 10 -124 -45 44 26 55 -31 79 -32 -32 42 -91 34 46 123 83 -127 18 36 49 -69 11 -1 -67 99 -64 2 -45 14 18 -84 125 -101 -101 67 -126 -72 -47 54 113 -10 -56 51 127 7
84 77 1 12 35 67 -54 -6 22 52 45 34 -39 25 -34 44 -87 -53 -33 45 96 -32 99 23 29 74 -82 97 4 -35 -30 11 7 22 -69 54 20 0 36 -10 15 66 12 -97 44 75 40 37 -110 105 -1 20 -59 75 68 125 -127 37 16 44 65 -7 105 -6 26 -126 42 -51 -54 -6 21 48 0 30 10 29 21 11 -2 -40 119 48 29 63 103 -56 35 -15 30 54 55 -70 56 8 25 105 10 4 -16 -26 -1 31 59 34 25 37 -45 13 -20 -25 -7 -12 11 56 -10 46 42 -7 -62 32 -21 58 34 36 3 -9 -51 26 -26 -6 20 41 15 40 22 23 -33 -1 -20 18 -19 -29 55 28 -52 -36 -6 50 11 -14 -42 34 22 5 -5 -35 -9 -27 -4 29 -14 10 25 16 11 -62 26 -21 -26 -10 34 17 -21 -46 4 -33 41 16 -33 -25 -8 -13 -22 29 -6 15 31 19 14 -49 11 2 -45 9 -22 6 12 87 10 54 7 31 -37 17 85 -10 -16 -9 1 -13 18 30 25 2 -70 9 11 -7 36 30 4 58 -24 -6 -34 13 52 -32 22 127 -2 29 25 -14 24 68 -23 2 -1 -71 -29 27 26 43 58 -70 20 -25 78 -32 -12 23 -33 3 11 46 6 -92 23 -24 -76 -10 -40 14 7 5 47 47 -26 -1 20 -2 -4 -6 -29 -30 29 61 -27 49 -5 51 27 -115 -7 31 -14 16
96 22 1
-9 4 -9 -1 78 86 70 58 52 37 21 15 11 14 16 7 -6 -5 2 8 23 43 85 124 126 123 121 106 103 88 62 35 29 18 11 -4 -5 2 -2 -31 1 14 2 41 110 82 44 28 19 12 6 3 9 7 0 -7 -1 2 4 42 58 59 73 68 49 -25 20 48 61 56 41 40 28 16 12 8 -1 3 6 10 8 7 4 8 10 9 24 3 74 111 114 69 16 5 -19 -34 -29 -31 -25 -29 -30 -36 -36 -48 -45 -45 -40 -29 -27 12 -32 -25 -24 -50 -64 -52 -50 -67 -62 -61 -55 -47 -48 -54 -58 -77 -73 -26 -18 -42 -67 -62 12 19 36 10 -2 1 -31 -11 -6 -1 -4 -6 -15 -22 -39 -39 -37 -36 -40 -37 -28 -9 34 36 43 40 42 31 31 45 32 25 15 17 12 3 -18 -31 -33 -29 -24 -39 -45 3 46 16 27 20 11 -1 -8 -17 -30 -32 -19 -13 -10 -16 -17 -34 -39 -16 -5 -32 -122 -128 -22 -19 -9 19 52 50 21 23 14 10 3 4 6 10 10 12 22 29 8 -6 -30 -71 58 48 35 21 10 6 -1 -3 12 19 15 7 -7 4 24 11 -3 17 26 25 33 44 6 -15 -22 -12 6 11 -15 -32 -31 -31 -35 -19 -12 0 15 5 14 89 124 116 125 123 19 78 73 67 78 3 3 20 30 48 58 46 52 63 59 27 16 11 -18 -29 -30 -23 -3 -6 -12 4 10 6 4 -3 -14 -26 -40 -57 -61 -57 -52 -46 -35 -21 -4 15 53 53 10 -28 -43 -43 -15 -37 -32 -30 -16 -33 -42 -28 -26 -33 -29 -29 -33 -40 -25 -22 -35 -38 -13 -36 -22 -25 -16 -21 -10 -6 -15 -21 -23 -24 -7 -1 -13 9 28 26 -1 0 2 9 127 110 -16 1 7 40 36 44 45 40 35 27 27 33 27 35 47 31 10 10 14 1 -90 -90 -79 -63 -68 -79 -72 -83 -70 -76 -78 -76 -55 -38 -29 -10 0 -8 -2 9 13 -11 44 1 0 74 40 -5 16 -24 1 17 25 16 1 -6 -10 -1 1 -2 0 4 7 5 57 96 53 -45 -81 -11 -9 -80 -73 -76 -79 -75 -80 -88 -90 -82 -71 -64 -61 -70 -93 -84 -128 -128 -77 -21 13 37 41 20 10 14 15 19 33 38 18 7 6 -4 0 -4 -16 -39 -64 -125 -122 -79 -66 -54 -31 -21 -25 -26 -24 -18 -12 -10 -9 -5 -1 7 -1 8 21 33 34 53 57 59 67 63 56 42 39 46 47 44 50 48 28 1 6 44 28 -3 -49 -20 -5 -7 0 0 -5 -9 -15 -1 3 15 21 8 6 3 7 18 40 27 19 11 25 -3 31 -4 6 18 37 35 39 33 24 31 34 27 28 30 24 24 20 35 44 41 -15 -5 75 22 25 34 26 10 18 18 0 -1 9 -4 6 7 -8 19 37 19 -4 -12 18 -29 -27 -1 5 7 -11 15 -24 -34 -12 -7 -11 -26 -42 -38 -48 -58 -66 -72 -70 -66 -51 -27 37 3 -41 -57 -49 -47 -49 -50 -40 -32 -32 -32 -38 -54 -67 -55 -39 -66 -78 -81 -72 -67 5 11 -18 -37 -104 -123 -85 -49 -36 -18 1 9 0 -10 -24 -27 -18 -8 1 -1 10 23 -18 -64 -94 -114 -127 -120 -121 -127 -125 -111 -117 -115 -108 -90 -36 9 12 -1 6 14 26 37 -34 -52 -47 -49 -48 -57 -51 -36 -37 -37 -33 -33 -34 -36 -33 -27 -27 -38 -26 -6 2 -21 -39 -8 34 85 127 127 103 67 8 -28 -22 0 30 33 15 11 -1 -8 -2 16 24 -21 20 3 11 20 17 7 3 30 43 34 24 18 8 8 6 10 11 22 16 2 -13 2 -31 -51 -47 -49 -49 -60 -48 -38 -42 -23 -18 -31 -34 -40 -36 -23 -12 -13 -25 -12 -16 -38 -29 -38 -82 -92 -113 -125 -125 -126 -126 -127 -126 -110 -95 -75 -56 -43 -33 -1 2 -12 -20 -26 10 36 39 6 23 54 46 0 -33 -37 0 32 49 50 48 38 25 21 25 26 28 9 36 61 62 40 28 36 32 19 22 19 17 29 32 29 25 17 6 -12 -25 -19 9 9 50 40 44 33 38 21 9 1 -7 2 25 32 16 -20 -56 -98 -128 -128 -127 -127 -59 28 1 17 17 27 15 0 -2 19 21 18 17 24 34 40 47 45 25 32 65 80 113 127 78 44 40 44 29 32 37 46 64 66 54 31 41 29 10 20 36 26 13 5 32 45 -36 -14 -13 -17 -25 -21 -35 -39 -22 -11 -8 0 -1 4 7 -9 -22 -33 -36 -30 -35 -119 -103 -86 -68 -56 -43 -47 -55 -42 -22 -23 -18 -25 -13 -8 11 -9 -18 -9 -11 2 -19 -124 88 34 59 19 36 37 50 45 61 46 36 39 41 35 46 58 62 80 105 127 127 126 -25 -27 -49 -70 -66 -56 -68 -85 -94 -89 -97 -89 -85 -79 -64 -37 -26 -29 -35 -31 -32 -22 -93 -46 -8 -3 -15 -14 -17 -38 -54 -57 -48 -46 -46 -54 -71 -73 -65 -65 -74 -76 -59 43 10 23 47 63 70 62 43 65 77 58 47 57 57 45 39 31 29 35 31 30 34 17 -31 -12 -17 -26 -33 -40 -53 -77 -95 -83 -63 -50 -48 -34 -24 -29 -45 -33 -18 -10 -5 -53 -27 -25 -28 -20 -19 -15 -17 -16 -23 -28 -30 -31 -38 -37 -39 -33 -44 -70 -94 -107 -120 -49 127 127 89 22 -7 -11 -21 -13 10 60 113 119 104 107 73 62 44 51 50 39 34 11 -20 -24 -38 -47 -42 -36 -25 -14 -11 -12 -12 -17 -10 -7 -10 -9 -15 -29 -32 -40 -84 -128 -8 -12 4 16 7 29 90 82 61 55 54 51 40 31 33 31 20 15 9 19 33 32 19 18 10 11 9 4 -9 -5 3 3 -5 1 6 5 -7 -30 -41 -35 -34 -33 12 1 -8 22 16 13 -14 -30 -40 -54 -70 -69 -61 -68 -81 -103 -126 -127 -128 -127 -110 -94 -38 -6 8 -1 -22 -17 -19 -43 -40 -39 -49 -75 -104 -126 -128 -128 -70 -58 -41 21 36 17 20 72 13 15 31 27 18 7 0 -9 -15 -25 -31 -21 -9 2 16 2 -47 -128 -128 -120 -79 -36 -81 -78 -42 -7 -14 -13 -9 -13 -18 -22 -15 -10 -5 -6 -21 -37 -52 -41 -9 -21 -49 -51 -19 -121 -128 -128 -128 -122 -89 -50 -20 -13 -22 -41 -61 -61 -54 -26 -32 -42 -52 -56 -38 -33 -6 -14 -30 -38 -44 -47 -51 -47 -41 -42 -45 -52 -57 -53 -39 -39 -48 -49 -24 -9 26 12 7 10 2 9 14 13 13 11 3 8 6 3 5 17 24 49 88 127 127 127 111 70 -25 -37 -45 -62 -57 -55 -56 -47 -49 -47 -38 -28 -24 -22 -15 -11 0 2 -9 -10 -8 15 -11 -34 -35 -37 -37 -41 -35 -39 -54 -89 -104 -79 -71 -55 -15 -3 1 -43 -47 -14 -9 -4 66 54 30 17 33 26 23 50 53 39 29 25 36 44 47 46 46 52 38 24 16 11 37 15 -11 -27 -32 -24 -22 -17 -18 -11 -6 -12 -8 -12 -14 -18 -15 -51 -54 -21 11 50 58 21 11 11 5 11 7 -11 2 17 14 14 10 17 30 25 14 7 27 31 33 32 62 37 18 14 15 29 26 19 4 -17 -24 1 17 22 20 11 -28 -4 63 120 127 117 50 86 121 127 125 127 77 33 45 66 81 111 100 79 77 93 88 60 52 47 34 26 12 -7 -8 -13 -14 -5 2 10 18 1 -36 -53 -76 -73 -61 -56 -51 -35 -48 -79 -101 -19 26 12 36 57 65 92 122 127 127 90 36 28 32 30 18 7 -5 5 15 6 3 8 25 22 16 10 13 22 30 37 57 62 70 82 81 90 105 117 125 111 126 127 127 127 -5 -31 -31 -31 -28 -30 -20 -6 -13 -16 -10 -17 -29 -32 -26 -15 -20 -26 -28 -17 -20 -24 21 30 37 45 40 34 37 50 50 54 51 54 54 61 57 51 51 71 112 127 127 127 -5 47 58 40 22 10 2 2 18 35 52 62 60 51 43 32 21 25 34 43 11 -53 16 32 41 21 13 16 23 14 20 28 35 37 34 39 34 20 10 1 10 20 18 7 -38 -12 -30 -31 -12 -18 -5 2 -10 -10 -18 -1 -9 -2 4 20 13 11 9 0 5 66 20 34 70 67 9 7 46 93 90 68 44 38 19 17 19 34 35 12 -4 -3 -4 0 104 118 109 84 67 61 78 68 48 46 52 46 37 36 41 61 60 44 43 33 13 -8 28 4 -24 -29 -30 -35 -52 -48 -15 4 7 -16 -16 -10 -8 -17 -16 -1 13 -7 -25 -47 60 67 83 59 40 31 30 53 65 59 51 55 45 51 63 49 36 37 32 41 44 -1 -15 -23 -13 -12 -14 -11 -6 -8 -21 -49 -69 -71 -71 -70 -49 -26 -2 10 18 16 23 39 -12 -7 11 8 6 22 13 -2 14 35 42 40 58 82 104 123 124 107 75 66 39 79 41 41 64 103 117 127 127 117 61 28 24 35 58 74 95 104 118 110 53 27 12 -2 95 63 54 38 26 25 30 30 28 19 21 26 33 42 21 -2 -21 -12 12 19 19 -64 -15 -29 -30 -20 -36 -39 -52 -51 -30 2 33 60 85 97 107 103 103 80 68 51 26 -8 8 17 20 -3 32 50 39 37 26 14 6 2 4 8 13 24 21 10 22 26 15 2 -38 -26 -21 -32 -27 -23 -21 -33 -25 -33 -28 -24 -25 -20 -17 9 2 -60 -71 -42 -37 -26 -128 -61 -69 -77 -78 -61 -60 -58 -33 -12 8 42 16 24 44 24 3 -2 6 5 -8 -2 26 5 -25 -2 7 -43 -37 -13 -80 -104 -120 -114 -100 -93 -87 -66 -50 -44 -52 -52 -46 -30 1 15 34 23 7 4 -11 -14 -10 4 7 -18 12 5 -64 -122 -128 25 127 53 -20 27 -7 -7 -6 17 31 26 31 36 25 14 12 17 17 18 24 15 8 -1 2 14 28 56 -31 -14 -7 -7 -4 1 1 -2 7 -4 -3 -9 -11 -9 -10 21 48 94 125 76 -22 -125 13 9 4 1 7 22 9 7 12 22 20 18 10 10 6 -1 -5 34 76 58 13 -57 -41 -16 4 25 45 57 94 100 118 126 117 105 71 37 1 -10 -13 -31 -30 -14 13 36 -36 -14 -32 -38 -37 -35 -31 -40 -48 -54 -62 -53 -55 -60 -62 -47 -55 -69 -41 -25 -21 -27 -37 -50 -47 -48 -55 -59 -66 -46 -31 -31 -25 -29 -32 -37 -34 -39 -14 0 -1 12 45 127 43 13 -2 2 2 0 -22 -74 -111 -110 -72 -37 -9 7 33 34 21 15 11 8 19 31 31 4 -21 -18 -16 -13 -17 13 21 11 -3 11 27 59 76 70 76 102 51 -50 -102 -59
-30 48 50 38 8 -6 -39 -35 32 45 35 31 17 13 1 14 40 -7 -38 -9 -14 -28
24 1 1
127 -128 98 -128 127 -128 -128 127 127 83 127 46 96 127 127 -128 127 127 -128 -128 -128 127 -128 -128
76"##;
const MODEL_BD: &str = r##"rnnoise-nu model file version 1
42 24 0
3 -3 3 4 20 1 1 4 4 6 2 -9 2 8 2 -3 8 0 -11 4 9 12 -4 3 -31 -2 17 -3 21 -9 -4 -26 18 -6 1 -16 -4 34 -2 15 14 -5 -18 -20 0 7 -63 -21 37 -58 36 6 49 -19 16 -31 -10 -1 1 -40 -43 24 -3 12 -10 6 -18 -47 -10 -21 23 -19 9 -40 6 4 27 5 -24 -36 40 65 6 -52 -21 4 -31 -71 -63 7 -11 11 7 21 50 11 20 121 37 12 -106 17 37 -12 -16 59 17 17 49 -6 16 -57 -97 40 8 14 1 11 -78 9 -68 61 -4 -1 59 -12 1 10 44 7 1 -7 24 -16 -4 49 -30 17 -8 34 33 -10 19 23 -111 -98 -114 40 -104 -81 119 88 -54 -64 71 -118 -30 -127 -34 127 -16 83 -35 -90 116 -14 -51 -8 -106 107 -116 -15 101 23 -128 9 100 40 95 2 29 -126 12 -76 -43 -30 -14 80 80 45 14 -119 -99 2 -111 4 -83 41 69 -21 -107 11 127 47 11 -125 -27 -20 -62 -75 -32 6 113 51 127 -126 29 -24 -122 39 -55 22 -26 59 127 -20 23 -33 -73 -128 -84 12 -46 7 -8 -24 32 116 -83 16 -27 88 -81 83 93 -8 98 61 -40 91 -54 83 -124 -2 -39 -40 123 -9 24 -3 38 -25 -124 42 -24 -9 -37 -76 -122 -58 -11 127 26 -13 -92 87 63 127 -66 -50 57 -80 5 -77 65 106 -11 -124 45 -43 67 127 -40 89 122 78 -122 25 -60 28 -23 65 0 124 6 -50 36 -30 -34 -21 55 -70 -15 113 88 -28 38 -1 113 75 100 -20 15 -22 -93 78 41 68 -59 -71 -18 125 -36 -66 -5 -97 -27 55 20 81 67 80 -54 36 -69 -24 126 38 26 65 63 2 120 -35 66 -62 31 -125 54 111 31 -84 61 80 9 71 -109 62 26 73 123 41 -68 43 -20 -99 116 -75 -19 7 -30 -48 -59 106 127 85 9 91 127 23 19 38 -28 -29 127 105 -102 -100 127 28 -23 -26 -30 50 -85 -127 -128 -32 -26 -128 97 127 -115 127 32 121 32 114 -119 -126 -43 -23 93 54 -120 9 -109 10 -128 -51 38 127 28 77 -60 117 -26 -24 126 11 -45 21 114 38 -119 -51 68 118 -118 -45 -19 -69 75 103 33 23 88 -122 -45 -11 127 -107 -126 -15 -2 -20 127 -6 -32 -61 -79 -101 0 -68 84 -101 118 92 -41 -34 -127 -124 92 107 -97 -117 8 -110 -46 -54 8 2 -6 8 -31 21 -120 -111 37 -44 96 -98 -126 -66 124 127 78 -44 127 -18 -40 4 13 -128 15 20 -128 -107 110 118 -51 79 -112 62 -32 -96 -128 -32 -103 -100 36 4 -116 33 -11 117 24 127 -31 -127 85 35 127 -78 -24 -119 -116 127 -32 47 61 127 23 114 81 -70 34 -79 16 -128 11 89 72 -127 -7 75 127 -65 85 -128 -60 127 -126 -24 -54 68 19 -82 127 45 -78 -120 -8 -38 0 -2 -94 -128 -94 44 101 -120 -17 -20 -127 -47 7 -18 -22 -52 74 -127 70 27 -121 -13 -88 36 18 63 -57 -123 64 -51 -67 -116 -128 113 -24 -6 11 27 -45 93 -123 120 51 64 -64 -51 33 -72 1 35 127 -19 74 -14 125 -117 -54 26 -92 -119 -34 105 -28 -22 106 -26 -35 -33 7 99 -15 4 2 -34 100 -41 62 -83 -33 120 75 127 -21 12 31 -46 52 9 88 26 16 44 96 -127 18 -117 1 -121 -77 50 112 31 -29 -5 14 68 -13 49 43 -8 -106 107 11 -67 43 -30 -5 -68 34 0 -20 7 2 -89 13 44 65 -44 -10 -45 -38 122 22 45 -80 -51 -116 96 59 10 71 83 9 -104 -15 19 -127 -27 -11 25 -45 -17 -52 8 37 -10 -30 -50 -8 -5 -17 -91 4 -54 -42 76 60 -103 53 -41 -47 -33 8 27 -106 -18 -25 58 16 67 -66 19 30 56 110 4 16 73 -27 -55 8 -95 -105 75 108 -8 48 -29 26 80 79 34 63 -23 49 -77 -123 37 -128 -12 32 -35 -106 18 50 -102 14 7 -81 -98 71 -38 -17 -21 -62 -30 1 -118 31 95 -33 58 -79 -102 84 -4 -49 127 -126 59 -65 74 -20 -7 127 127 -90 127 124 80 -128 125 -128 -45 127 26 -100 -119 107 100 8 127 -113 103 -104 57 -124 -128 108 110 -65 127 122 -79 -128 125 -128 -77 17 122 -46 -119 127 17 -5 -1 50 92 53 5 53 -31 -81 -23 73 -35 -65 -78 -6 42 -34 -100 -95 120 -55 68 94 -43 98 -55 -7 -32 -28 21 109 22 127 7 119 -128 -116 76 -62 -111 -23 -58 33 -74 52 102 96 58 -58 27 -85 47 -36 -51 3 -36 127 48 37 -65 -62 64 -50 -38 -54 -34 -20 -9 77 -25 -4 66 10 -34 81 -3 60 -64 27 10 44 -120 19 -122 -44 -28 97 -7 111 127 -101 -56 101 85 -55 -48 12 -25 25 -21 25 -50 27 -82 -47 -35 -10 -37 -2 -22 2 51 29 10 76 -39 94 -6 -47 61 77 43 -19 4 -27 70 9 71 86 -16 1 -33 -62 -50 -23 -51 14 -26 -15 108
-56 125 -87 -127 -85 -91 -20 -124 120 68 -125 -68 2 21 -43 -27 -80 -13 -3 34 -33 -108 46 63
24 24 0
-6 96 -13 -69 77 84 21 -48 21 22 -4 -128 35 -47 39 37 -69 79 35 -35 -31 42 100 -108 20 29 46 -18 2 40 42 -82 -40 -42 51 -30 -36 72 -39 -25 -28 -76 -18 -13 51 10 1 -84 66 55 20 11 25 -9 -42 -3 49 -48 -18 -6 -28 -9 38 -8 59 -4 -35 57 12 -39 27 -25 105 -41 59 -34 35 52 -22 46 126 119 -46 77 67 48 10 -95 -87 -73 66 -39 -73 -97 -60 -128 41 78 119 109 97 10 -2 -50 -9 0 34 -79 -27 39 -30 11 72 40 15 -3 27 20 83 42 8 -52 -81 51 32 80 -20 -34 11 72 -23 -51 23 -18 23 -8 32 -7 -1 -75 -14 60 -39 56 -86 72 -31 41 69 -8 -38 -104 -69 69 63 67 -101 -35 -69 -1 41 38 107 127 -25 -39 -9 27 -19 -48 -5 -102 -125 29 -67 -54 25 102 -13 55 54 62 -13 37 8 -113 -10 -113 45 -24 -41 -30 41 75 125 -69 45 -82 -3 -38 -40 -15 108 -53 66 -1 -24 101 97 28 -83 62 125 -116 -36 10 -123 109 37 -53 -12 54 -12 -123 -37 5 100 -106 -118 -62 30 92 -83 87 73 28 42 -24 -108 -9 -85 65 -28 -2 -76 32 3 -84 -97 92 57 -8 -66 0 -72 -33 -120 -2 19 88 8 -40 27 -101 6 -45 116 -59 107 16 -89 51 -18 7 32 54 19 -54 -94 73 -10 96 19 90 48 3 -29 -24 -71 114 -41 115 105 96 42 -84 -37 66 -57 46 -13 -2 -56 88 -109 -14 81 30 50 5 62 29 -4 -6 -25 -55 -33 12 96 -58 -105 57 64 -54 -7 57 49 75 -24 45 -28 -32 32 -1 -58 -11 0 65 -6 27 -19 -38 -68 12 17 8 10 -55 -33 -77 18 91 -11 -2 -12 26 59 49 -17 28 -128 70 -64 -31 -83 127 -76 -45 -44 112 -67 -116 -115 -19 -39 -69 -111 -128 -118 -94 -3 57 -112 -98 -115 68 12 -26 54 -26 21 82 -67 40 -67 -87 -84 -45 -65 -73 -100 -43 -105 93 44 28 5 -95 -8 9 9 -106 -45 34 -59 77 1 74 -51 25 41 28 -30 32 56 69 -17 19 -36 -56 -17 60 16 -13 42 -7 -5 -54 -38 -30 -26 73 49 -26 -60 -103 78 123 114 122 114 105 61 66 -53 62 93 -31 9 92 32 -1 12 -98 94 51 98 109 -59 55 -29 -46 -5 18 76 66 99 -16 19 75 -18 -37 -51 58 61 41 -11 -25 -57 98 -105 -25 -13 43 -7 -75 -67 -87 37 -110 -57 19 20 -87 -66 114 77 -31 28 -65 -15 71 -28 118 124 -81 -44 -90 5 15 -52 -62 25 24 37 -39 -34 17 35 76 -78 -33 2 19 2 -53 37 -52 82 20 -29 94 92 -26 -68 31 86 73 69 -88 51 -11 20 11 1 20 -14 -49 -22 88 -19 7 9 83 52 15 -26 54 -14 105 -79 58 65 -69 7 -8 67 118 9 -47 79 82 127 -109 102 -26 -64 -31 127 47 39 -44 -82 80 41 -94 -101 7 24 41 40 46 -27 -22 -74 118 112 -42 -22 127 21 -3 38 -60 75 99 -65 97 41 17 26 18 -50 -45 50 30 89 0 -14 12 0 38 26 -58 54 0 -31 24 -20 63 -4 81 -127 120 89 -85 -34 -5 89 -29 -125 5 21 37 -23 41 -12 9 -116 -65 -100 -55 -61 -127 88 -124 -24 -108 -87 -5 14 85 -1 -72 -91 -78 -76 0 -4 47 71 38 -128 -60 24 -46 -60 -85 12 -123 -23 -95 -51 -29 43 -67 -15 96 51 -118 9 -9 52 65 36 -43 46 16 -36 -47 -40 50 -24 -39 8 41 122 -72 -66 57 -128 101 127 82 -21 25 76 47 40 50 -65 18 98 31 112 116 35 117 119 86 68 127 -51 -32 -17 49 10 109 -15 35 58 -91 -34 59 104 76 52 106 -125 54 -45 -40 -19 12 8 43 -10 -64 62 -21 -40 -43 -21 97 4 12 30 52 -22 3 -69 -37 57 -22 59 7 -21 0 -55 20 63 51 -23 -120 47 -112 -108 16 14 -82 -100 68 -128 -101 40 -9 87 33 64 18 -128 66 2 80 60 35 -14 -128 -47 35 92 -120 -121 15 9 -117 -39 -64 -103 9 54 -121 -123 19 -108 -28 46 -75 23 -63 10 -4 -73 -13 -27 33 -8 -35 29 -27 -52 -22 -38 -18 -13 -26 -67 51 81 -15 13 34 7 20 -63 -119 116 -48 46 17 -78 0 -36 -31 87 45 -127 -124 2 79 -25 54 -46 -71 126 -72 -27 -68 -23 -117 -77 20 13 -61 11 40 73 -28 -106 -72 -12 45 127 66 -35 13 11 -56 44 28 81 85 -17 127 -25 -86 -67 -70 52 -49 -12 -110 89 -9 28 14 -118 38 25 71 37 19 21 0 -57 82 -44 -40 -5 37 95 -38 -17 -68 -120 -82 3 42 -98 -58 -128 -67 -69 -120 -64 -19 50 29 7 -128 -30 -96 -38 -128 -2 127 -47 -18 -68 113 -85 -60 24 -43 -60 -70 -98 -101 -96 -121 -57 -103 -48 66 -5 67 109 -105 -17 -27 15 -14 -4 -77 125 -54 0 -56 -91 73 107 106 -55 71 88 -95 -28 42 -56 96 3 81 27 -81 94 116 -6 -29 -78 110 127 -12 80 125 94 0 127 6 60 65 51 -26 7 88 -124 29 -63 16 -57 -78 55 13 -35 103 80 8 58 106 68 79 67 -78 -18 -8 -33 -15 58 -71 1 -10 48 -61 1 73 -7 -20 27 60 35 -33 29 -35 54 -20 -11 -8 46 11 69 63 -116 118 99 60 101 1 -74 -61 -115 102 125 -88 -112 -36 -112 -30 -125 -127 19 78 57 -55 117 -96 8 -50 -110 -38 30 43 -44 -40 -128 55 21 27 -42 -22 43 -61 -127 -31 11 -74 8 -33 -20 -4 -15 -58 32 -113 16 -54 -14 -56 7 66 0 9 62 16 -51 61 52 74 13 115 45 -103 29 60 -50 -55 127 120 1 -117 -70 88 -100 -8 42 -56 -56 26 -117 -22 36 -5 -13 77 119 36 75 -46 -70 -61 -36 -128 70 -105 -35 -57 -14 -65 23 -44 -128 4 -52 7 -55 -45 2 -55 5 -20 7 -37 44 -16 -7 -78 -59 -5 -4 -45 -23 -33 124 65 -27 -91 -65 84 28 86 -37 23 26 0 22 54 46 4 -126 -49 44 59 -8 -4 -3 117 81 -46 -95 9 64 -49 -27 6 127 118 -54 -64 -23 -12 56 105 5 126 -46 32 8 -74 -24 0 42 28 87 -17 39 87 -114 46 -90 21 -31 -32 -10 -92 29 -11 14 -58 -87 -32 37 -42 -64 53 35 -1 62 51 46 -29 -18 76 -10 69 27 -85 -44 -84 96 119 91 -44 -24 -13 75 -13 47 81 -56 -38 108 27 48 -67 56 -18 -34 -36 -113 102 52 17 76 4 -76 107 106 -60 -118 61 -26 -117 52 85 -18 -38 -59 -30 -95 -26 -64 50 -53 -9 66 25 -59 -124 -43 -63 -51 -42 35 -112 21 108 -47 34 -57 58 75 -46 -114 -66 -14 -1 27 -18 -75 -54 13 33 33 -66 6 11 24 23 115 -21 -27 29 -85 -95 -120 -8 -24 -125 -11 -127 -106 17 -98 -128 48 94 -10 -56 119 28 -41 -60 -54 67 17 -31 14 -115 110 60 -62 -47 73 -2 2 -26 -19 8 0 10 41 -120 14 -71 1 -25 -49 -18 90 91 13 79 -55 26 31 42 -86 77 38 -27 48 64 33 0 29 -13 -57 -28 28 -127 37 14 91 -101 93 -2 85 127 24 127 80 -26 110 22 -12 119 -18 83 20 127 -117 -112 59 -94 -40 -124 48 111 88 97 83 11 -115 51 -29 70 -35 106 -39 -92 52 39 -81 30 40 48 -7 51 41 -15 0 22 -76 -6 37 5 -127 30 4 11 -100 92 -9 -67 -92 18 96 -122 36 12 127 -37 26 53 110 -85 4 -99 -31 97 -17 -25 18 16 118 124 -75 -5 5 127 -108 99 3 15 69 -98 -3 -39 66 26 125 -52 -3 36 -122 -38 -15 88 78 6 1 46 48 81 -10 -79 -42 -13 -29 55 -7 -31 27 62 46 -26 -63 20 -74 -36 -119 23 25 32 24 -48 40 113 -86 48 78 87 46 79 -11 0 -75 -26 -60 40 -10 -51 -126 -67 64 -88 -119 -94 21 -42 68 36 49 -62 -19 -47 5 -44 31 -70 -33 -29 43 -52 12 -15 37 97 -1 55 39 -20 -60 58 -20 1 -15 37 -62 37 -12 -53 -34 67 -29 41 24 47 -45 -54 -19 -25 -28 -93 -3 5 12 56 -46 -105 -87 -84 70 -54 43 32 11 -97 -87 -36 95 -20 8 -79 63 -54 -111 -119 -86 -77 89 36 -100 -112 -122 -125 -65 0 -85 127 106 -74 -127 114 -76 3 19 -38 -68 -106 115 -127 -57 -73 4 -79 -29 60 118 -112 23 -51 13 47 -31 -47 120 67 -83 8 4 118 -22 9 96 102 115 -67 -11 35
122 19 -128 -30 127 33 127 39 -112 96 -21 -106 7 14 -28 -109 -90 -57 39 -128 -96 -125 105 -29 75 -28 57 89 63 -36 -113 118 -29 -18 -72 37 -108 -99 -113 79 115 94 119 70 -25 -27 111 -6 47 -127 -117 127 -117 24 -82 -126 115 101 -82 -98 10 -47 58 -37 -126 -110 121 -128 -94 105 -120 -121 42 -103 61 127 -26 48 67 -22 -61 -115 34 -15 73 104 72 73 61 76 114 65 87 46 -22 93 76 -37 -32 -36 -117 65 113 -105 -33 60 -5 -48 45 32 43 -8 38 -21 -31 -12 -87 -1 -88 -36 107 127 25 -33 -77 -128 -82 13 101 -128 50 -77 -14 -65 46 -36 -25 -60 -36 8 -40 -28 -13 -103 -79 47 -59 31 -79 -12 -127 21 -103 -10 2 -10 -127 2 20 -6 25 -8 -128 15 -2 10 -40 32 36 -26 68 -2 7 52 -68 53 -11 -10 29 4 33 13 -46 11 62 8 4 -11 -18 32 96 37 -7 81 2 -100 -40 -84 101 -20 2 -22 35 69 111 -33 -20 -1 16 107 -5 60 88 -53 -7 31 122 -108 -127 -101 72 42 125 11 123 9 -106 99 118 -20 -60 -65 -103 -128 -26 -113 -121 -126 60 -70 34 -43 -47 -31 -33 0 99 -17 75 -20 -80 -7 118 -62 15 28 93 -25 -49 29 32 77 -60 20 31 -25 -128 72 57 127 6 10 18 56 -125 6 5 58 -3 -118 -24 -95 38 -128 -87 53 -63 10 -126 51 -85 -44 -61 124 -127 -77 17 126 -33 -55 -127 -109 -115 -16 22 17 -70 30 -32 -128 30 -59 -7 -55 -68 -24 37 43 -14 21 6 34 -76 35 -42 63 56 -67 -35 -87 -98 -127 51 39 -21 101 -75 -27 40 0 29 14 -92 50 50 30 0 -25 -66 10 -79 -23 12 -6 -10 -1 117 -128 77 88 -55 -63 -115 -92 88 123 -127 -74 -13 36 -107 62 -25 -92 -121 -128 -89 -117 -88 -106 -116 -54 -44 -1 19 -14 23 -54 9 51 25 -100 -25 83 -26 -33 -16 -13 63 -71 1 -120 -89 -59 -65 33 39 41 -41 -16 66 -29 102 -4 30 67 30 53 -22 -80 44 112 -89 -8 65 -19 -39 15 102 -11 15 97 127 -103 -53 5 -26 -100 126 -115 62 -128 -128 37 124 107 -30 -125 7 -20 -23 -125 -120 51 4 53 41 -103 -5 9 -37 7 84 -43 15 -67 -83 -26 64 5 -83 -25 -6 -32 91 105 -63 -6 35 38 49 24 52 -105 -108 37 46 29 22 18 91 74 77 119 -21 120 46 86 -123 103 76 -58 -63 -3 -128 112 77 97 -89 56 -78 -37 -18 -34 -22 -92 95 -60 -122 -31 -41 49 -60 -96 5 24 -110 -80 -71 70 15 12 -102 19 29 -36 -121 123 10 -55 3 -24 14 -123 -117 -119 -73 -16 -127 -36 -98 -7 -18 121 119 -117 15 57 -80 118 -51 -106 127 117 -28 27 -77 120 101 76 -119 127 108 -128 99 105 -106 14 -97 -127 119 113 127 99 64 118 -114 93 -42 -62 -28 -103 85 -36 37 -91 -95 -74 61 -23 3 -100 27 40 -81 11 -30 113 44 -12 -118 16 21 -1 16 37 112 54 117 -10 46 74 -15 55 118 -2 -96 80 -113 -37 -82 -81 -2 -19 -91 -30 -75 -114 76 -115 -35 -18 21 -88 -86 127 -128 -39 19 -20 -126 -126 51 109 -42 -118 46 22 -108 -8 -21 -101 -85 -124 -119 -128 -110 -128 -127 -126 16 -79 40 -16 29 -82 22 5 67 -38 -68 23 23 13 -7 -53 -3 -88 -37 -73 -74 -21 50 -2 56 83 -127 30 97 -69 68 -41 52 26 -13 48 89 -23 -17 15 -108 88 29 17 5 82 45 -69 -84 95 57 49 -41 31 25 -114 -22 7 -102 -105 40 -57 42 34 -41 127 9 -6 -46 39 -70 16 -42 -47 -8 32 60 1 -17 0 -78 -8 -55 -11 3 39 4 -16 -13 -18 66 82 -4 59 -51 30 -18 99 3 63 2 -52 11 -32 78 -33 45 -101 36 -34 28 -66 24 87 43 38 28 46 127 44 -26 -5 81 -18 -55 -16 -124 -120 -27 -44 27 -128 -55 -38 127 -37 126 -41 -127 -30 -103 -75 4 65 -118 52 -26 52 5 -62 20 -27 61 6 -57 15 42 26 -23 -11 -99 -17 -52 -90 85 33 -22 10 -101 -94 7 58 127 -108 -54 -32 14 69 -53 -68 126 40 42 13 -30 125 24 99 -122 125 125 -52 -67 107 127 -70 -128 -91 -10 -125 120 -121 67 -127 -128 -46 127 52 112 -45 -113 -123 -120 -127 -119 -90 -82 -39 125 3 88 -52 -9 18 -34 55 3 47 16 23 82 50 34 -5 -42 60 127 126 -8 66 20 0 -43 20 31 -3 -46 17 116 13 -50 90 31 107 28 112 -71 125 20 42 -75 51 44 -67 -63 -28 127 -102 -116 16 -87 -42 -35 6 115 -114 -109 64 115 84 101 -72 -99 -88 -64 -94 -118 99 -53 16 61 -128 3 37 -11 -11 51 -75 -6 3 -113 66 77 -9 19 43 -47 6 -28 88 -31 82 -32 31 -28 62 29 -7 30 -62 78 50 -98 -1 72 71 32 62 11 58 58 66 -116 82 65 -11 -34 45 -41 12 -126 -100 34 50 98 -74 61 109 11 108 102 34 -71 114 -22 107 127 102 -25 -113 127 14 -98 -18 33 29 21 36 9 -35 -48 85 35 -5 36 -64 12 13 55 -17 -106 -63 -70 -70 -27 -10 -80 -80 -88 94 -18 127 -77 17 80 125 -105 -70 -83 -84 103 -37 -8 -87 94 -101 -32 124 61 -64 20 -2 -27 12 -58 -111 -1 -39 -59 -114 16 47 26 71 12 123 -35 -63 -14 -11 -31 -10 -77 -19 22 75 22 20 26 -25 -38 -27 -62 86 21 -8 82 7 -34 -64 33 11 39 33 -25 33 19 -12 25 44 97 33 -27 67 28 20 -8 -52 127 -19 111 -26 -9 63 -44 -12 3 9 75 -110 -54 44 -118 62 127 89 -44 69 -127 -29 -124 9 85 41 -126 -63 -96 120 59 121 -58 127 124 122 -33 31 -26 -48 99 -41 32 -11 -17 -6 -102 44 92 -23 -19 19 -1 77 42 25 -51 -23 -31 -27 4 61 57 75 115 -122 -38 -66 14 47 -124 -116 127 71 48 -5 -83 62 124 123 -108 127 8 -72 -10 110 51 0 126 117 -114 -45 -69 -18 -115 19 112 1 -127 46 38 117 124 55 -22 118 120 119 -37 124 -90 9 -5 32 -10 -93 -58 -9 -14 -64 77 -5 -51 -2 -14 -4 -4 121 46 61 -47 6 -13 10 42 103 127 -120 -80 -66 102 4 -93 -94 126 48 36 20 2 120 47 50 -76 127 101 -37 -6 9 -123 -119 -78 -118 -39 57 -99 -23 4 51 -94 127 -104 -114 -77 -73 -20 -25 -75 -66 -47 -31 1 -98 -38 -59 -40 -43 -23 12 -50 36 -6 1 -5 24 -68 21 -39 -91 37 -26 3 1 -59 -42 32 49 29 -116 -125 111 123 91 -14 47 30 84 -118 -90 -90 22 15 -127 -81 -43 122 -74 -126 14 66 -74 40 59 83 59 -59 -112 51 -29 -46 -11 28 -22 -7 105 -6 4 17 31 -69 60 77 118 5 25 38 3 37 -7 -4 -43 41 32 -74 74 -9 -28 23 70 75 10 14 61 89 32 -10 -31 -4 -47 11 82 70 -58 -20 -122 49 6 -57 -84 124 -2 105 -53 20 127 -4 55 -45 42 127 -75 -15 3 -1 66 13 -27 -16 -26 -104 -16 -26 -66 38 3 8 -5 -34 -42 0 -28 -20 10 -5 -32 -4 32 37 14 24 -5 70 21 -123 70 -30 84 37 -43 -34 6 -7 -23 -33 63 64 -3 -32 53 72 102 -49 -22 75 -25 5 -17 -12 -43 -30 13 43 -37 48 21 -103 19 36 37 74 -24 53 -9 -38 45 -9 -83 -42 14 65 -55 126 32 100 41 -33 58 100 -23 -34 -55 8 95 94 -38 -67 -44 48 -33 -39 17 -58 -6 26 -8 39 -27 19 -6 14 30 -6 -59 -19 16 -4 30 -10 40 -88 46 17 -125 19 -72 -63 40 18 96 -36 -41 108 13 -128 -39 -118 50 100 -9 -13 -90 25 -104 -126 110 19 -43 -128 103 88 118 32 102 -127 -40 13 126 69 18 -123 -58 -26 124 106 122 73 127 120 -11 -33 -23 -85 45 -6 62 -36 46 -83 -62 24 101 22 -90 -38 -20 -40 -95 -24 -60 -126 -87 -14 -111 -38 -120 -32 -27 44 34 51 30 -123 103 -13 -46 25 -9 3 -13 37 36 65 -37 74 -52 68 -26 65 40 -75 -10 58 -10 -37 -30 -127 35 -48 -29 -128 115 -102 -64 -29 -9 -9 -41 -118 9 -64 117 -80 44 -19 -68 54 12 72 -48 49 6 7 86 -27 -54 -92 26 -29 -105 27 -12 -53 -24 124 56 -69 -2 17 127 106 -127 -46 -39 71 66 -80 13 127 88 34 53 -9 45 112 112 -113 71 40 -86 -117 66
123 19 -128 -127 119 3 125 67 125 -23 -128 98 127 49 -25 -123 -100 -121 -103 -127 -128 -123 78 -97 121 42 -13 -24 61 40 95 36 118 27 -19 102 115 51 67 22 6 34 78 36 -14 88 75 31 6 40 27 5 -65 -59 80 13 39 -15 34 26 21 31 -20 48 -12 44 -50 32 24 3 -127 25
90 48 2
42 35 23 3 6 -38 61 47 45 37 31 -16 -31 58 -75 35 -4 -13 84 47 25 20 0 -67 32 -40 48 -60 14 25 -10 -17 -21 -2 -12 17 -16 -78 16 31 -70 -12 -2 -34 42 32 102 -85 77 -61 -63 91 -33 35 50 25 -66 -15 16 5 1 21 -38 19 -43 -14 35 -18 29 -70 13 45 3 -40 -12 -10 5 21 -2 -57 32 12 -8 -17 51 51 83 -16 29 13 25 -57 38 32 -49 -27 51 -33 -51 23 -14 19 9 -15 15 25 11 -20 -11 12 -66 9 -14 -22 -24 30 -11 4 -4 -23 52 -27 21 23 2 24 24 80 1 -7 -2 12 10 33 22 -31 -18 37 47 4 -19 46 61 -37 -83 61 -34 29 28 -123 -2 -25 96 57 83 -9 -27 -32 -4 -78 -85 26 -89 106 14 -61 26 -22 38 94 -41 -12 0 -59 13 17 55 47 -47 114 28 87 31 84 123 -72 -1 1 14 -26 6 -76 1 -54 7 -60 -16 -87 -22 -73 -41 5 -92 7 -15 -82 65 -88 5 -48 1 -24 45 -42 -26 33 9 124 -103 -105 121 64 18 -25 4 22 5 -21 21 -13 24 25 -14 75 2 28 53 -15 16 30 31 30 29 36 -2 14 18 -26 4 0 -27 44 43 -64 29 19 -77 27 -98 -10 -125 13 29 -13 -91 22 47 34 8 70 -10 -35 -33 -84 53 -11 37 17 1 -7 11 36 -1 13 42 -9 15 2 77 110 63 -38 7 -20 -16 -27 -38 -14 4 45 -127 -45 -100 -3 43 -86 -17 27 -4 -1 -71 -21 37 -125 6 50 41 -2 -42 -11 -10 27 -3 -50 13 57 36 -127 -17 12 -5 41 -97 54 -8 96 31 -2 26 24 -38 35 -39 15 -84 -12 84 31 28 -40 125 -56 -4 -45 20 -29 -42 -18 0 70 -20 -33 66 22 -33 42 15 54 70 43 39 20 55 42 20 -10 -58 -27 -22 9 -49 15 20 -51 -19 41 11 -34 -20 37 6 17 -1 -50 9 -47 -78 -39 -16 6 11 -16 43 23 6 -19 -26 18 -35 -64 -31 41 -43 22 -38 -57 54 -73 -51 -74 -54 -32 -42 -12 -34 46 20 -14 -59 13 -9 -11 -42 39 -6 -4 30 -32 -38 -36 -101 -27 -6 -20 -69 -75 60 18 -63 -11 -29 -56 -49 71 31 -35 13 -25 6 -41 -62 2 -61 -61 -1 18 10 -18 -60 -81 62 18 -11 -8 1 10 45 -19 14 39 15 17 -20 30 51 62 -92 15 -1 -31 86 -49 -11 -10 -23 7 -24 -54 20 -20 47 8 -23 -69 -103 -1 21 -15 1 -50 72 -34 -5 -8 4 -62 -3 11 66 -2 -8 20 -8 28 12 68 -48 -71 -1 -35 -7 -47 -20 -6 8 -23 34 -22 59 -6 -10 11 -59 -29 -2 19 -27 45 -60 3 -16 26 -1 38 -3 -45 -27 9 6 -43 47 -31 10 34 -9 24 -32 -9 -23 -35 11 0 11 -27 37 -19 -11 17 -27 -26 31 13 20 20 -33 9 -29 -79 -52 83 80 -43 -30 62 -20 -8 -38 99 -42 -94 -41 2 -3 -11 -17 -78 -42 -41 22 -2 -61 70 -11 -4 10 92 12 -8 88 14 79 -30 39 -22 21 1 -54 98 15 2 -103 1 76 -61 40 -24 -19 -17 -38 23 -27 -50 54 -28 10 -79 9 -33 -20 -25 -13 -11 -4 19 0 -58 -47 -6 53 -37 15 26 28 -26 -19 -8 13 60 23 44 9 30 -4 -7 24 10 25 -46 47 10 30 19 -7 -38 8 -2 -62 -6 8 57 16 -5 -86 -10 -17 8 9 -28 15 -17 49 51 16 12 -3 -31 9 9 -15 -4 7 -37 31 21 10 -57 -6 -29 55 -16 32 5 72 43 50 -80 -48 -7 100 26 -15 13 20 -31 78 1 -56 -32 -43 -52 -43 64 -92 0 -68 -35 3 90 -43 -11 89 -77 46 -21 -18 -59 -102 -63 -24 -51 -63 63 47 40 -54 27 -8 -58 -36 38 -4 6 -11 64 12 50 26 -26 31 -21 29 36 -1 -41 -20 -59 -69 -25 88 29 56 62 -63 46 31 45 -69 18 24 -38 82 -28 11 14 -91 -11 -45 24 6 6 -57 -25 34 5 -41 -92 50 32 -14 -11 -23 21 -29 -28 -19 8 42 -4 -43 -24 -55 -73 32 64 -20 62 18 30 29 31 47 42 0 -41 10 37 5 -50 11 -47 -59 -60 65 26 12 54 8 17 -8 -63 49 16 -42 -15 -7 -113 25 -8 -12 19 -18 12 72 23 8 22 58 -81 -56 37 29 -33 -12 92 -47 5 37 108 31 15 -40 -23 3 34 10 -20 1 17 22 -85 80 -65 19 -57 -2 92 -117 -10 -25 12 85 59 -28 -38 50 -23 -28 90 6 36 -39 31 15 -2 20 -37 37 -33 -21 8 90 -13 65 22 -9 3 86 11 95 32 -12 -5 -14 67 87 47 27 31 5 -27 24 53 -12 -47 17 -20 -13 2 -1 -16 42 -11 33 15 -1 -4 -51 27 25 -36 -59 36 23 32 -7 70 26 -14 -12 -19 26 -3 -13 -39 31 23 16 58 34 2 7 -18 -39 52 -66 59 -9 12 3 -34 -29 -30 38 29 10 18 8 -2 21 -76 54 -79 -41 -7 24 67 23 39 -43 -92 77 50 -109 -31 10 8 34 23 -31 44 -49 6 -38 -52 -3 -9 11 3 0 -120 87 39 -38 -7 -30 -35 17 -40 49 -18 58 -38 -73 -8 -67 -21 116 52 4 22 12 37 -2 63 34 52 33 -21 16 59 35 -5 -36 -77 8 75 9 -35 -70 -22 18 46 37 -51 65 -51 40 44 -7 -46 -16 -17 12 -49 50 -58 25 40 -22 -16 80 39 15 41 -16 -61 -18 -33 -22 25 5 -15 36 -23 18 -36 -20 6 37 17 42 34 -23 8 -16 -54 -27 51 38 30 -2 -52 -1 -29 2 -29 -20 30 24 -1 14 -10 7 51 18 -9 10 19 16 -69 57 19 8 70 -9 70 -10 -35 91 51 -39 33 4 38 -5 26 -97 49 86 63 -20 109 93 46 -4 16 -13 50 7 18 14 51 -22 -29 -27 78 -12 -9 4 53 29 20 57 -124 45 55 110 22 11 -47 26 25 -10 76 39 -40 -1 5 63 -20 -69 -2 32 -4 24 42 54 -33 -30 -22 -13 25 -10 -61 -3 37 -31 21 -5 -14 -19 4 14 4 -8 49 34 21 -16 -65 -102 46 -78 58 37 -10 37 14 36 -9 -15 -64 -4 -24 2 21 2 -4 -38 -42 -9 52 -51 -17 -26 -32 -22 -73 -34 -24 0 -1 40 -24 13 -10 20 45 -17 -36 17 18 -29 -20 59 10 36 23 23 34 -13 -15 -12 28 0 8 -13 -88 -75 30 -17 29 -85 34 -35 -61 -58 -13 -65 -125 52 20 32 -49 82 -42 -33 7 6 -105 -61 13 -5 23 29 83 -21 -63 110 50 -5 -109 -122 -68 39 -126 -119 57 48 60 -48 -102 -7 42 -63 27 33 23 17 -14 14 57 6 9 16 -30 -33 -25 -3 -70 39 -55 -49 -79 -9 -116 75 -19 49 24 25 80 -25 -33 32 78 26 -125 48 37 -89 -91 -2 29 -81 56 -35 10 -114 -67 15 19 -5 -7 26 -31 -27 16 -39 -34 40 15 17 13 0 -24 -9 65 22 -34 39 21 33 -13 -67 -25 -20 16 -29 30 -15 -125 5 20 47 -19 -78 38 24 -44 58 32 75 10 -10 -29 13 47 -35 -31 39 -53 30 24 -6 -13 -56 -7 115 -21 20 -14 80 -35 91 52 53 -36 -32 -70 -53 91 30 59 -71 -52 -19 41 36 9 -82 -62 39 -12 42 53 -105 -46 -114 -55 21 -52 -20 -6 53 88 33 -39 -88 -57 -54 44 105 -18 -8 -41 55 -64 88 -1 9 24 36 87 -5 -35 115 44 -5 71 17 21 43 82 23 -14 -6 47 -13 -78 -1 -28 56 -57 -75 50 19 65 95 46 70 55 52 3 14 -92 15 21 -15 39 66 34 7 15 15 -22 65 23 34 61 -51 -26 -16 -9 -5 -24 -34 -37 34 -65 25 19 43 -8 44 -29 25 -42 41 -18 -5 1 22 37 -24 -65 8 -18 26 -34 -12 13 -24 -23 -87 -48 -8 -26 22 -19 -2 -37 -30 8 -46 23 -74 43 -27 -1 35 30 83 -8 20 -38 -40 17 22 28 -2 23 36 -50 -59 15 -85 79 9 -81 0 -27 1 57 -4 43 -31 -1 -55 97 5 32 44 -6 2 -43 26 22 58 99 -99 -29 15 -53 -47 -25 -27 19 2 -51 47 -5 -42 -3 27 55 -64 37 -66 -34 28 49 -2 21 -42 65 -110 42 43 43 -1 -35 5 -4 -16 51 -22 56 26 11 43 -58 5 -40 9 -52 -17 -29 9 -40 26 35 -3 9 25 -32 -57 49 -5 -49 22 21 -9 3 12 -2 -2 14 -51 -2 29 -13 -23 7 21 1 -37 14 -16 -7 6 25 -66 7 6 -68 55 -24 -94 -104 -46 23 -5 -24 11 -88 -7 26 26 60 -25 -46 -6 14 24 -22 58 50 -63 -7 8 -25 -66 23 31 11 -5 -15 58 -125 -20 13 22 -39 -11 47 64 56 -123 -3 19 60 -105 54 -49 48 -22 35 35 -40 26 -19 68 33 -11 56 -35 -78 22 7 126 -35 91 10 3 29 -121 -29 0 73 -60 -4 12 0 -71 -28 115 72 15 -27 -110 34 -7 -18 69 -7 -81 78 2 69 -31 -11 -21 -94 -9 -37 -7 -82 -26 2 14 -31 -3 -28 -28 29 9 -11 -27 69 -80 13 6 25 -29 11 -18 2 -77 10 -46 127 45 -28 -62 -3 -14 14 13 -38 -12 14 68 79 12 -24 19 -12 10 -16 -73 -53 -56 32 20 1 -7 -50 35 -13 -38 51 -31 53 -78 17 -84 -121 97 -11 -13 -18 -76 -28 -117 31 54 -108 -60 74 -5 -2 23 -19 -107 45 84 -126 55 34 93 -71 -33 -23 2 -20 -63 58 -104 41 26 50 47 57 2 -38 6 -10 -89 25 1 90 1 -109 74 -71 -29 -55 -47 -23 -92 25 7 118 -67 -107 -70 -11 32 33 -10 83 46 56 2 51 22 65 41 -24 -55 -1 73 41 56 37 14 -29 7 56 67 -26 -10 49 101 -32 16 8 31 4 -7 -64 -16 -13 -56 91 17 20 74 23 -52 29 -84 -72 -14 37 -2 38 -29 84 86 -58 -15 -89 -67 -31 -69 -4 -63 89 82 -20 11 7 7 -26 6 67 -23 -3 57 -17 -18 49 73 27 -2 -3 64 19 14 48 52 20 -55 -4 52 32 -49 21 -26 -11 55 -27 28 37 25 -69 80 38 8 101 31 8 51 34 10 31 92 5 32 82 20 -35 51 -37 6 39 32 -2 -70 50 -120 -54 75 1 1 38 -21 93 -5 -12 -67 -45 25 4 51 34 84 80 10 66 3 -29 -16 54 -16 -9 39 27 -4 -94 89 20 9 -33 -72 79 30 -43 33 -37 -38 -51 -4 -66 -37 5 56 9 66 -33 31 -46 23 -39 -18 44 41 22 8 -62 -19 38 34 -13 -2 24 17 40 -31 -14 6 13 22 -16 40 28 18 -2 -31 9 -6 40 27 1 -9 -10 -1 34 -7 -27 30 -14 -47 4 -58 -5 126 -21 -28 20 -49 -55 27 -80 43 -36 -43 -83 -95 31 -70 18 48 -118 -22 70 24 59 32 5 -1 65 12 -127 -35 18 63 76 -91 -105 -2 -29 32 -51 -31 -63 -38 -37 -27 17 -43 15 78 33 28 -15 64 38 39 30 -47 7 -49 -5 18 -39 29 -12 -107 -50 -9 -60 -24 -16 -2 -3 44 2 30 32 38 -75 -19 19 37 -100 -39 24 -35 -19 18 -3 -72 22 -4 -29 59 -48 -16 -19 48 44 11 0 -15 33 8 68 2 -24 -25 18 32 71 22 -75 -56 2 -45 4 -25 14 0 -9 -16 -54 5 27 -92 -69 -36 22 44 -45 -19 45 17 -25 -59 43 -67 -62 95 49 -14 -14 14 41 -31 94 -12 34 -16 -106 -4 -9 -41 -61 -4 -50 -3 -9 -58 3 17 13 53 -117 -41 -48 5 54 -32 38 79 16 53 41 19 -87 5 15 11 79 2 74 -82 31 53 78 -24 -29 -3 87 2 0 31 -56 11 -18 19 66 7 -41 -68 -60 -78 -20 -5 -123 -18 -45 -96 47 -9 34 35 -75 31 5 -3 -27 5 41 -35 -17 116 29 22 -39 -63 -10 28 52 127 -82 -60 -10 2 -17 21 -50 -45 20 -4 57 47 -12 22 35 41 -26 15 -3 -67 8 10 26 57 -49 -46 28 -113 25 -45 -16 39 -31 -60 -44 39 11 26 -100 -36 48 -20 49 13 51 26 -37 -2 -10 -49 -76 17 -45 79 41 12 -27 -19 16 -32 -109 -40 57 45 -22 11 16 11 -71 -70 25 -24 33 -22 14 31 28 -72 -70 6 56 -25 51 -113 24 10 72 80 58 -67 44 59 -56 -47 19 28 26 -34 -21 -9 31 -11 39 33 10 -62 30 85 29 -42 -108 -89 25 74 -9 12 72 32 40 -32 -34 8 20 -13 52 -40 3 -44 69 -39 -68 36 27 -5 -47 -27 73 6 -48 29 -73 7 -30 -31 -20 -33 83 -67 59 -1 61 34 7 13 14 -26 24 1 -33 -29 87 3 -35 -8 -50 -12 25 -90 -61 -38 15 35 15 -78 -90 0 20 -8 16 21 -48 -76 -88 -39 24 87 1 51 32 -50 -6 -64 78 32 18 47 4 44 -31 25 -60 6 115 24 -6 75 122 23 88 -16 -43 25 20 -93 47 -30 5 67 -7 80 10 105 -20 65 -2 -10 56 -127 47 -31 30 65 5 -47 118 127 -41 16 -16 -12 -44 106 -19 7 -99 -35 -25 104 -12 11 6 -40 -39 1 -77 -37 22 -15 -19 53 5 -29 -1 -6 105 -6 -42 -61 109 -16 -79 -53 61 15 -63 -96 30 -42 81 -15 27 54 57 29 -55 22 -54 -67 9 6 16 26 21 -30 40 40 -56 -10 -14 49 19 -22 -32 -19 -40 -12 -26 36 28 -41 -23 -25 34 30 -57 -12 -32 71 -6 -10 50 24 14 15 56 10 64 4 -8 -8 5 -52 14 9 -38 33 -12 58 29 120 -105 78 -25 68 -31 112 -39 -66 92 -19 -61 -13 18 -123 21 -86 -49 -35 -45 -3 -124 13 -95 -17 27 34 -36 37 -25 -69 -71 123 56 6 52 94 32 1 17 -84 -77 93 -51 -80 6 -21 -39 13 28 -43 -24 56 -45 -21 66 -41 -72 -26 44 -3 26 37 -65 35 -33 -9 -89 18 -87 -38 8 -90 -70 -43 98 90 -55 2 -14 122 -4 -71 2 -18 -82 -1 -77 -74 2 -2 -29 25 39 -55 -19 -55 1 -44 -23 4 34 -110 -50 -26 -42 29 11 14 -58 16 33 25 50 36 53 86 -34 -99 52 53 -50 -37 67 19 29 -2 25 -1 17 3 14 -40 25 50 7 1 11 50 -31 -23 46 -10 12 -54 -53 -26 -32 -54 41 -43 -49 0 -10 6 23 70 18 -72 19 -11 24 36 53 62 66 91 16 61 70 25 -60 29 -29 -39 4 -2 -17 -14 34 66 19 -24 29 113 -21 26 12 22 -39 118 56 -24 -9 38 1 14 -72 -25 -15 66 26 -13 -13 -37 25 -88 -22 -59 13 14 52 44 -76 -50 -67 6 45 53 -59 54 78 -2 -65 -128 -25 -20 9 2 11 -49 36 12 -5 -10 -44 58 -71 33 -27 -15 -55 -36 21 48 -19 3 27 -52 -28 -14 8 -55 100 8 -49 -12 5 -13 -16 -51 -25 -13 -24 3 -32 92 25 -12 -1 -35 -15 7 13 32 62 -8 86 -39 -3 12 -35 -7 -12 -11 -39 14 -11 -38 -101 60 -29 56 39 -19 18 52 6 -16 40 -50 18 -48 25 -38 -11 -21 -44 -11 -71 60 -70 -79 29 12 -5 20 14 22 -29 4 8 24 9 4 -56 -64 95 -24 -60 23 -2 -26 33 -12 -29 109 -42 54 -11 109 31 -5 6 24 28 61 -32 49 29 34 43 81 -79 -6 36 -120 -13 7 5 -41 -4 10 -12 90 21 43 -14 -66 -36 -25 -33 29 -24 97 -17 30 3 -34 19 -63 89 15 -23 -25 -35 -44 -59 21 -15 21 -46 15 -49 -6 -6 -42 1 20 -26 6 -14 -9 2 -49 -48 -24 -25 -18 27 25 -7 1 14 18 7 59 -43 -9 -4 -14 51 -5 22 52 3 41 -18 -44 18 -13 -10 -26 -6 40 -31 -39 -6 29 -16 -33 49 8 16 9 14 -61 -61 11 17 -24 25 -8 -13 -41 -3 4 56 17 -6 58 48 -84 -55 25 30 53 -47 -19 -93 -8 -18 -3 29 -3 -75 -54 -23 5 -14 -48 67 -26 18 -34 16 -21 62 -49 -29 -51 48 9 -33 23 68 29 122 -6 -45 27 14 -58 25 33 36 -17 -75 48 -35 1 -42 12 -48 39 51 -55 -53 23 49 -108 6 -64 35 -10 -17 -111 -7 -7 23 -2 18 -5 60 30 23 -33 2 0 -49 -26 -9 -9 21 -9 48 -20 -1 -72 17 -12 -32 20 -16 13 -32 -53 7 35 70 14 -39 20 38 -37 32 98 8 54 -8 -10 -27 -91 8 -6 6 -52 -57 15 -48 -26 -24 13 -122 -126 8 21 -111 -25 -126 -99 71 -77 -122 -24 53 49 27 13 62 -80 -124 116 -28 -99 3 31 -111 104 38 44 1 27 -14 116 9 -124 58 10 -60 -18 -11 -4 8 73 1 14 -7 -31 41 43 -47 -74 34 -91 24 21 66 68 -86 56 71 -15 -38 34 -16 26 126 -75 26 30 14 -30 -79 -126 77 -103 -21 -121 127 24 -122 27 -90 -115 88 -10 17 100 33 -15 -21 105 -32 68 -13 -65 -4 -12 1 26 -28 0 -38 59 -66 16 98 -20 66 11 13 45 4 -55 -1 19 19 -63 111 -4 9 -12 29 -21 31 45 -27 -6 2 68 -7 -18 -5 16 10 11 -43 -6 -20 62 58 -28 88 -85 10 -66 44 -11 54 -38 -38 -91 75 -21 -29 5 71 -106 76 30 -16 89 -21 -2 36 -18 -26 79 51 12 -71 32 11 -84 -55 79 23 32 39 -11 -19 89 122 78 -25 124 -25 1 -26 -90 27 15 8 82 28 10 24 -5 19 -7 -19 42 56 -22 -18 68 -51 -58 -14 -40 11 -14 23 -13 14 -52 -38 11 16 -60 9 17 20 24 6 -19 -44 -73 10 1 46 19 44 -13 16 26 -17 -57 29 0 67 55 -10 14 -28 13 -40 0 -74 -39 20 -15 -3 32 -15 -29 -6 8 -28 -32 -49 7 -4 36 -94 52 -48 -5 -25 23 -57 84 -5 -18 -17 2 -67 -14 4 -122 12 -14 75 -45 1 35 17 122 8 22 -35 -13 -18 -24 -36 -23 26 18 55 65 -40 72 62 124 48 -7 11 -72 11 -10 55 -25 -14 12 -59 9 -26 35 3 -8 -51 -32 43 -52 17 15 7 -9 -33 -42 4 32 9 -58 -26 21 -26 -80 51 3 -55 -9 -29 -24 -3 -71 -25 -15 3 -34 60 -30 -33 -2 -45 43 -40 45 50 35 33 31 -17 -47 -33 7 -25 24 -8 -2 -34 -35 -31 -52 18 -31 -19 -40 -27 3 13 -26 30 -44 23 32 1 0 -16 -3 5 3 54 -4 -9 41 -15 20 26 14 13 30 1 -7 -9 0 31 33 10 -62 -4 3 0 -7 -15 65 0 -34 -9 36 -26 -50 36 5 -17 -5 -3 -2 4 -25 24 62 -31 -42 -46 -62 10 1 -23 33 4 -55 34 6 -13 -59 -24 26 28 1 13 24 -17 -19 -27 20 -14 -17 7 26 -50 6 -17 -42 14 -19 -65 -53 11 -30 -26 -2 12 -31 0 57 34 -69 39 -11 -32 -27 -21 -35 27 31 -2 18 -24 -48 7 56 -33 -14 -10 -76 2 60 26 18 -33 -22 -5 -3 -40 -20 25 33 -8 -22 -48 25 45 -34 20 -7 15 14 -8 -33 2 -76 -43 -53 2 21 7 21 26 -26 34 -22 32 -32 20 -22 8 4 -34 -1 -14 20 30 3 28 -21 -21 40 86 26 -15 14 31 -1 14 -14 9 6 13 27 -18 -13 -33 1 12 -31 10 -76 0 -20 17 28 -14 -52 -1 56 -2 -24 16 -23 -29 3 -32 14 -17 -59 -23 7 -41 39 -73 5 -12 -60 37 -32 32 -59 -19 52 11 -60 -32 -34 33 37 53 16 31 14 11 37 22 69 -52 73 -37 12 -48 -18 23 -5 13 12 12 16 18 28 -44 16 10 41 19 -5 4 -10 32 -40 -12 18 11 -20 -7 6 -15 25 -11 31 -3 37 -8 10 -16 35 51 2 14 -22 24 -10 -41 -32 -22 12 -12 -13 30 -34 13 1 17 -43 0 37 16 -38 -8 31 5 -42 -22 42 -3 19 -8 27 -15 -12 30 21 -12 45 8 -1 27 -36 13 54 11 -9 6 12 7 28 -50 -40 -13 -7 1 26 6 12 -1 -6 23 -7 -77 -17 -24 -6 23 -32 -5 -21 -6 -12 -12 2 -100 36 -60 -45 2 -14 -74 23 63 29 -30 11 24 73 44 -29 0 -48 -21 37 -31 -50 36 23 -47 44 -21 21 -24 8 -18 -64 45 -64 -5 41 -7 43 14 -28 -10 23 50 -30 -5 -31 19 50 -5 16 -60 40 7 38 -13 26 -33 -31 -25 -16 -30 57 13 34 -6 -30 -2 -39 -5 4 9 -28 -70 -27 73 46 17 -10 32 -30 52 14 9 -17 20 -30 25 -8 16 25 0 27 -2 -15 16 1 -26 4 3 27 -23 53 -13 28 21 13 2 -14 -9 -3 -5 -5 21 12 11 20 18 16 10 -45 -23 -38 25 21 -3 26 18 -13 -26 -27 8 -86 32 25 1 20 46 -30 -78 -14 54 10 -38 72 -27 15 -4 55 24 -3 -39 13 -16 19 33 8 88 107 -4 51 3 -44 8 -33 35 21 16 79 -33 -8 -41 -2 -5 13 11 -33 2 7 10 -55 -26 27 5 -24 15 3 0 -38 -28 17 -5 44 34 1 -18 -5 22 3 -14 12 20 -13 -15 -24 25 25 2 -12 64 23 5 -15 1 32 31 -5 -16 -52 -19 24 -25 -38 32 -25 -23 -9 -85 -1 -6 12 -13 -7 -17 -38 -8 -1 -16 14 -40 -27 -13 -31 9 -6 -61 -2 16 -15 -17 15 14 -48 52 -9 -4 -3 35 -10 -24 -21 9 23 23 -26 5 8 -19 -7 -22 14 7 -46 -43 1 -12 41 48 -54 61 34 -14 -19 6 -37 22 10 21 34 -76 29 41 35 11 107 -1 35 26 39 10 24 32 36 38 -5 31 -15 -23 -23 6 -5 91 0 -45 11 -16 48 19 3 66 -11 -80 -24 8 24 -1 -22 22 37 7 -45 2 -37 34 24 -25 -9 -106 -43 17 -26 1 -85 -72 -34 -5 46 31 84 -40 -51 -45 24 30 -36 43 39 -17 4 18 4 -19 -13 9 8 -33 -20 -35 5 -38 3 69 53 12 8 -42 2 -33 -30 0 -42 25 19 47 17 13 -25 -16 20 -22 16 -33 -12 -17 20 3 -20 13 -24 16 16 13 -33 -11 -30 21 -3 -4 7 -50 -57 -32 -36 33 19 -3 30 -12 -10 -72 -18 -58 -28 15 -53 0 34 77 -5 -31 15 -18 35 -30 49 -62 -21 -74 -17 0 -27 38 14 -111 -49 2 60 -44 -31 -33 -43 -42 119 -33 -20 1 -48 16 -39 -72 74 32 6 -11 -109 71 -52 -50 20 -19 37 -21 -67 -37 52 53 8 -47 43 -26 47 -1 -8 -7 30 -36 63 -21 -11 -74 27 -40 1 -74 52 66 -1 19 16 45 54 -12 12 -50 27 -27 -36 -20 80 45 -111 -60 56 -29 -69 -47 25 17 35 -10 -2 16 5 11 19 20 8 -30 29 37 4 29 -15 -20 -7 -4 16 -9 1 5 -40 0 -18 36 51 -15 10 46 -48 6 -30 25 -53 4 11 -19 30 -42 -3 -14 50 -10 20 26 -28 2 70 -16 -43 -47 -94 -43 -65 -16 -15 -69 41 -53 11 -29 51 31 13 -82 64 5 89 51 -18 7 -31 52 45 -72 -15 -14 -61 21 -8 -60 20 98 -50 20 -120 18 -74 127 62 32 98 -35 75 37 -38 8 11 -90 56 24 -63 0 -45 -2 -19 -5 -12 -12 0 14 -60 45 23 19 -15 47 -69 58 8 -16 -27 -66 -13 38 -122 -38 1 -16 -29 97 36 -38 -33 23 -4 90 -12 36 22 -62 0 -46 -31 -22 -34 -3 -9 -31 15 -34 57 -17 6 6 -45 -12 -53 1 32 62 -47 -26 -26 28 3 -63 3 9 8 -21 -13 -39 -7 -19 12 -44 15 -27 -4 -9 20 -14 10 10 0 9 -79 23 -21 39 34 -10 37 -2 12 26 -60 23 -19 -11 2 -43 -7 -74 20 0 -8 -42 -41 38 6 -57 55 -50 66 11 35 6 -51 -48 -18 39 -19 -10 -20 22 -34 20 15 13 4 -67 -28 -4 -10 -36 -5 -38 -12 -1 8 34 24 -10 -38 -12 -12 -58 12 26 -5 21 -12 34 32 -34 33 -21 -41 11 -25 42 -43 -22 22 72 45 11 14 -47 24 42 -3 0 33 17 12 3 30 -58 -17 -5 -4 -23 -2 -24 -19 -22 -50 6 -43 16 16 7 36 -3 25 17 -54 -46 -15 -21 -19 43 -29 9 -30 -10 20 5 -45 -10 -47 18 9 -37 -2 -12 -24 4 7 -5 7 6 18 -17 32 9 -12 12 -49 5 21 -29 1 -25 -8 -7 0 -24 3 28 28 -30 19 18 -43 -51 9 25 49 5 16 -32 40 32 -9 25 -14 -9 19 11 14 39 -34 -14 14 -36 28 -1 -23 17 41 0 1 16 11 6 40 8 41 36 -67 -7 1 -38 -46 21 32 15 -30 -15 17 -14 -27 -55 4 6 -1 4 29 13 -1 44 -13 26 0 -44 13 -33 -19 8 32 4 -32 4 38 31 -11 6 9 13 46 14 -12 -11 0 21 13 -17 13 -29 -26 -9 -34 -11 27 1 6 34 26 -14 7 29 -17 -28 13 -9 27 -25 2 1 -13 -5 -11 28 21 -5 14 -38 -23 -1 27 28 -26 14 -6 37 13 -27 20 6 -1 -25 1 22 -28 109 -59 -21 -60 42 26 41 28 55 6 15 76 36 -54 17 35 -11 -55 79 37 -15 11 53 17 19 112 29 41 -2 24 61 -43 11 -12 -34 13 29 9 -52 27 31 -26 -30 -40 26 16 -21 15 -65 3 0 11 9 6 6 -2 40 -16 27 25 39 -22 -36 18 -44 -24 21 43 -19 -5 -26 67 -11 35 -55 -2 35 30 0 32 -23 15 17 12 25 5 -22 71 -26 -109 -86 17 -42 -43 -11 44 -49 5 28 -20 -17 31 30 -12 -4 1 14 -8 14 27 -60 -19 37 3 -34 26 26 -30 -8 39 46 -11 12 -34 15 -51 32 35 67 -31 -46 -1 -14 -31 25 12 -4 -10 6 -40 -25 4 8 60 46 26 -24 -37 -4 15 -4 44 18 80 44 -1 25 -16 8 -8 91 -21 25 -2 -42 -26 -2 54 5 -30 -3 57 8 -23 -52 30 73 -11 -33 79 -51 78 -4 90 25 -2 -31 20 9 -4 -39 -82 -1 -16 -27 -50 21 -47 -15 30 4 -14 -34 -42 -22 -24 -24 -41 -40 20 11 -24 -86 -7 71 5 43 28 20 -29 -4 67 79 23 -57 59 -43 36 -74 25 -89 -2 -16 -24 2 6 28 11 -7 -27 53 -12 -9 -14 -19 42 -5 40 1 14 7 -35 -4 -11 27 4 -2 -15 23 -21 24 4 -20 -31 6 -26 27 7 -15 46 -7 7 8 -25 -5 -34 -2 15 -49 0 -6 -2 4 4 28 -5 -30 -109 50 -13 9 -56 95 8 33 17 1 56 24 73 -30 23 -11 -79 -83 77 -31 -40 -125 -21 -13 34 -3 57 19 99 -59 82 -14 -11 9 58 -22 47 -53 -71 -32 -14 84 18 -3 -28 11 -69 36 81 49 45 -12 14 32 82 8 -13 41 -4 -71 -48 -23 -3 -8 45 28 -39 -46 59 -20 52 20 30 -47 -20 -33 37 15 -29 -46 68 -41 -25 93 24 -46 -59 12 14 31 9 -55 66 -54 -7 -31 14 44 -5 25 4 -20 -73 -29 35 23 -45 36 28 65 -41 -11 -12 -10 8 6 -2 -18 11 -22 5 -22 0 -28 -7 23 18 -2 -9 35 -12 -4 27 -15 52 -2 6 43 -8 3 21 18 -72 -63 20 13 41 7 -57 -57 55 0 10 65 33 65 46 -2 57 -36 -49 41 -65 28 2 64 94 -46 43 56 30 -40 51 23 -7 46 121 13 -86 -24 51 28 8 -26 124 3 2 -25 30 -52 13 -61 -85 -90 7 1 -62 67 23 -25 -74 -18 -71 79 39 23 -24 20 -44 36 67 18 70 3 25 -13 0 23 16 34 -10 55 -91 25 8 -10 -82 61 -97 7 -5 -60 33 25 90 1 6 14 -9 27 1 -30 -49 52 52 26 -12 -1 -23 -21 -32 10 27 -1 1 12 -14 -10 6 12 -21 -8 -11 54 -35 27 34 31 6 36 -24 22 34 -1 1 14 -25 25 -2 19 0 -40 23 21 -27 0 11 -36 -8 16 -7 40 -56 -13 -28 9 -42 -10 -20 26 2 -32 32 2 -61 8 0 -18 -15 33 49 -21 0 -3 -15 6 -60 -4 -37 1 -16 -16 -39 12 7 2 1 9 -1 7 19 19 29 51 -11 5 -11 26 -26 21 -26 7 4 9 3 -29 1 -21 -10 21 -5 -26 35 4 55 9 -11 11 -1 -24 -2 48 -14 -21 45 34 11 -38 -23 25 -3 -43 7 -20 -78 -29 -21 -17 -22 -4 17 -30 -35 -12 -31 -26 -30 12 -38 5 23 24 -16 -25 1 -12 -15 11 -23 -45 -28 4 9 31 35 29 16 25 -18 -18 -18 8 -7 39 39 -15 -28 -34 -33 9 -36 -24 6 22 -1 -23 19 8 -16 16 17 28 -31 51 -67 6 52 -72 -13 43 120 18 -15 58 -30 -60 41 -12 26 -65 -28 48 -4 25 -87 -12 18 -61 -40 -11 -30 -39 24 24 -31 -40 42 -49 -120 24 -5 -34 -94 56 -16 5 -42 75 -120 9 -21 -35 -6 -14 -5 18 -2 -22 -17 -13 25 -5 -5 -56 6 1 -2 10 7 -11 -26 -12 51 -9 -12 -16 12 0 -27 -5 13 17 58 5 15 16 11 69 4 -17 34 28 68 -57 39 0 -19 -42 36 71 27 38 24 44 54 3 1 -24 16 -6 19 2 37 -2 45 -44 -29 -49 -42 -23 -9 -6 -10 26 -20 -31 25 16 26 -27 30 33 -19 24 -34 -32 -25 24 -9 35 18 -7 41 -24 13 -51 -29 27 -14 -60 75 73 -14 3 37 -19 -29 -46 -43 43 45 -19 -5 -29 -33 58 -33 72 -35 -17 -45 -31 -3 -28 11 -3 0 -4 -35 -28 86 -14 -13 -17 11 74 -42 17 -27 62 -12 27 -2 62 -2 16 25 46 38 33 5 -22 33 5 25 -12 -44 7 32 -17 -5 -14 92 31 -28 23 -36 29 -14 41 24 5 40 -8 -17 -60 48 25 -40 -62 -51 38 5 -26 22 -24 -18 -10 56 -51 -51 -20 6 28 -16 -21 -35 -22 -25 12 8 -15 2 25 -23 21 -34 -17 -5 -40 -38 -11 11 -7 -30 10 2 -47 -17 -19 -10 35 11 21 -23 -20 -55 -20 -1 -34 -18 -15 -32 -1 26 -11 23 3 -13 6 -42 -2 -5 -61 19 50 9 10 -11 -18 -14 -11 4 -40 64 32 -118 15 28 -24 6 17 -65 5 58 -18 16 -10 41 65 -57 8 -1 -10 -11 21 21 39 -41 -53 55 2 -31 35 64 25 42 55 -13 -6 36 -41 -49 19 37 -16 -52 11 -21 5 -4 -32 45 15 -20 -6 99 -13 23 13 -39 -14 -15 -9 33 -12 -19 -15 -18 22 27 0 -26 -19 -14 -14 5 -8 23 -6 22 63 -21 32 -11 -27 9 40 -24 -14 -6 -31 58 -7 -8 -29 6 -39 -17 34 -7 -27 10 -17 -4 22 14 38 37 -15 4 65 -13 21 -8 23 51 -43 19 40 1 10 -32 12 8 -24 25 -25 -5 -11 -24 7 -27 5 18 25 26 -60 -36 -69 23 75 2 22 24 -2 -13 -6 -16 -20 20 10 22 20 8 68 -36 15 -32 16 42 0 25 -7 73 17 6 -3 2 -11 16 -38 26 40 -10 -14 35 48 26 1 30 -28 -6 14 -16 -31 6 -26 -38 -48 30 44 -22 -5 12 43 -16 -31 -30 3 -16 18 0 -42 -40 33 -35 -33 44 42 22 22 45 14 8 -18 -25 -6 -33 53 -8 2 -31 38 -10 24 -6 29 22 -9 -24 25 2 -33 -26 32 -3 -17 0 14 -24 -16 -6 17 23 14 -60 8 -2 1 28 -29 -9 -32 25 12 -39 29 32 10 8 -6 -24 -23 -19 -12 7 27 2 -6 23 -30 22 6 60 -7 -8 0 1 9 6 47 -3 -25 -18 3 -19 4 14 -33 4 -57 -29 -20 16 1 -27 -21 -5 15 -14 -3 4 -13 -33 5 20 -1 3 0 -6 -43 35 12 5 -37 -34 -22 -1 -45 24 25 9 3 34 9 45 12 -4 16 26 -6 -3 -11 -2 4 10 -25 -2 -19 -36 -18 18 -12 18 43 -63 -35 10 41 -11 24 -30 23 42 -11 -50 -35 1 0 24 30 43 -9 0 22 -38 17 0 61 -5 37 -17 -47 -27 -18 -20 23 -2 53 -36 -39 27 -33 39 -7 -23 -25 -7 17 -6 -34 -19 -16 -55 26 6 -2 -6 64 -7 -15 24 15 43 -8 -12 22 14 26 15 26 -39 -12 -19 16 18 -15 -15 -2 22 -12 -19 -12 -26 14 -26 50 12 -16 17 48 24 -43 -50 0 9 -11 -44 -32 38 3 -7 -27 8 48 -23 -10 39 -32 5 -44 24 -8 10 33 -74 43 -3 25 57 64 12 31 42 16 17 -32 -13 19 -2 51 24 -1 -14 -27 -10 -2 -6 -51 -6 -2 4 1 -5 8 -44 38 -10 -12 56 -36 11 38 20 27 36 49 24 30 16 -27 -4 -2 -37 21 -30 -24 16 -30 63 -35 3 -8 -37 -11 10 -2 -19 -25 4 -3 -21 -21 -5 -7 -25 -17 3 6 -25 -8 -5 -10 -37 -14 -11 11 47 17 -16 28 -9 5 28 19 16 30 41 -23 -26 -25 -44 -16 -8 20 -5 -30 -25 -52 4 -14 43 19 -1 35 1 -51 -14 -10 106 9 -54 48 15 35 -62 18 50 -80 -47 4 -14 35 9 -35 16 -25 48 18 12 -5 -43 -25 -45 2 -15 24 58 -4 -57 -8 -26 -54 -73 -2 -33 32 -30 -60 -46 9 -33 -36 -30 0 28 27 5 15 56 28 4 10 27 42 58 25 -43 53 10 27 11 1 46 -43 16 -76 -26 -70 67 40 33 -35 -60 16 38 9 -70 0 0 6 -17 6 113 -23 44 33 8 55 -13 -58 -44 38 25 5 25 20 -19 2 -45 22 -18 59 32 -13 -8 -2 -45 -29 -30 36 60 38 -4 17 11 17 48 -23 -29 30 0 27 13 47 2 12 2 4 44 -8 -29 0 3 -32 9 26 27 -28 -93 -12 -99 -53 95 -50 9 -60 -25 -28 3 -18 16 -92 53 5 8 -69 38 -20 -21 -8 -113 -40 -44 36 -80 -5 -86 -6 -25 4 -38 -20 11 -52 -95 -45 -52 24 -31 8 -7 -5 -25 100 -40 3 21 19 47 -15 32 31 37 15 -65 18 16 -45 2 -76 61 -18 41 -52 -38 31 12 2 7 -29 39 28 -30 -30 -50 21 -10 8 37 25 8 54 15 4 65 3 33 -26 -46 -12 58 -14 -9 -43 41 49 -1 -30 4 -18 -62 -27 -13 -25 17 -9 25 40 -4 13 -6 -11 -76 17 -33 -14 22 37 56 -8 47 -28 35 -40 33 -12 21 -42 -25 -10 12 2 15 -14 -42 39 41 -32 73 11 5 -23 -45 -22 -5 -5 -3 14 1 7 11 9 4 13 22 -10 2 4 0 -21 6 9 10 -1 -20 3 0 4 57 -1 8 -32 6 10 -13 -9 12 11 -24 -21 59 2 17 16 -28 -7 -47 -9 -28 20 -14 -39 18 -7 1 16 -15 -15 -3 13 -18 34 -14 -23 -1 -15 -4 34 -12 15 9 8 16 6 11 13 -2 -14 22 1 -1 10 -50 10 -5 18 -9 -10 17 21 15 5 -4 53 3 -10 17 6 12 14 0 13 9 -8 -17 2 1 10 -16 11 11 9 10 -2 8 -22 8 -13 15 3 6 -4 9 7 -8 -3 10 -1 4 16 -6 27 -5 10 -11 -8 -7 -4 -12 12 8 4 20 -11 -4 -2 76 -17 -5 1 -51 -23 -24 -4 23 -15 -3 38 -53 -12 1 -5 -17 -21 12 9 21 33 -2 -36 32 24 -33 -3 -22 20 12 10 25 36 32 -10 -19 41 -8 -7 -7 11 62 -21 -28 -23 -13 -5 -37 15 6 2 -38 2 33 5 24 -18 -24 31 24 19 17 62 -1 -54 11 22 -31 17 -33 -40 9 -18 -42 36 26 -15 10 25 -2 41 52 -16 -24 -1 -26 -45 -31 -41 4 -33 2 -40 83 13 16 29 41 -22 -18 -19 38 10 -6 34 -18 -16 -19 -22 -25 5 -39 -25 -36 15 -25 28 -11 17 21 20 18 -3 25 39 -11 -32 4 38 -22 13 -1 -22 2 -8 -10 5 -13 -13 2 -29 24 -13 -5 32 -18 0 -40 1 -31 17 43 -42 -29 -37 -59 2 -59 -2 -20 -4 44 -1 25 110 6 -13 16 15 -16 37 -35 41 -49 95 38 41 21 7 19 31 37 -29 -37 11 0 -6 33 -19 18 13 13 -20 -25 112 -54 -50 -18 -43 53 7 -14 33 12 -46 17 64 5 65 -108 -15 0 11 -10 18 22 -77 31 -21 24 8 14 51 16 5 86 -17 -16 -38 5 19 -16 -26 -1 20 5 -91 -21 -14 -24 29 0 8 6 -14 60 -18 3 35 -3 -24 57 -35 30 -16 -47 2 4 45 -1 47 -20 -24 0 16 34 26 19 18 20 44 44 23 -12 -25 10 -46 -9 -45 3 -11 7 39 -22 -29 -31 -1 12 -6 48 -8 20 28 12 16 -29 11 43 -14 -38 -42 -103 14 -42 21 -16 -19 -20 -65 -33 -33 -14 -37 21 0 47 -37 19 -82 -49 -26 23 -18 -4 41 2 -11 25 5 41 -14 -22 -51 38 46 12 25 44 -46 -18 51 35 -18 49 -13 6 22 -27 22 -62 -1 26 -34 51 -4 17 -42 69 26 -26 -41 87 -31 -14 53 35 11 23 -37 5 -35 24 -30 -38 -22 -4 9 31 -89 -69 47 17 -4 -45 27 -28 -4 27 -18 -54 -54 -5 -46 23 20 36 -18 -19 -11 20 -15 37 4 -3 -9 10 4 -7 -8 -28 -5 -6 18 68 -34 21 -12 -36 -19 -12 -7 -1 -19 -39 10 -19 -31 -44 -11 -22 36 -69 8 -12 -78 40 -11 -3 -17 53 52 22 31 -3 -8 -6 7 24 47 55 -23 -21 -8 -31 -2 33 -82 58 14 23 44 -33 65 31 5 28 -34 -1 -9 -47 16 60 -17 -57 56 -84 48 -22 28 -9 -5 28 -39 63 37 -1 12 73 -49 42 -23 -25 -47 117 -120 53 -20 47 28 -53 -30 2 -3 -73 6 27 -41 -8 -20 54 63 -22 -31 -21 -61 27 2 -9 22 116 35 -22 -52 -77 39 49 15 8 -10 26 -21 37 -40 30 -71 5 -56 54 4 -33 -1 49 -13 20 24 28 -4 -69 31 -10 28 -2 -1 -70 -23 -18 -4 -33 -7 -9 -45 2 40 9 -24 -10 -3 -9 38 -35 72 7 -22 1 -11 19 -33 -28 26 -22 -58 -40 19 1 -23 2 7 24 -36 66 -4 -1 29 22 2 -61 42 11 -125 68 -42 27 -1 27 44 62 -79 35 -26 -80 -2 6 13 86 49 -9 -29 -10 126 -54 71 -4 -26 -80 -20 56 9 -27 -68 2 -43 48 -36 38 -22 -11 -62 56 -31 -51 52 -61 -44 61 -70 -122 -67 -93 11 -50 64 15 0 -33 -61 -23 -34 -12 30 -97 -16 -47 38 -41 43 0 -27 5 -16 28 -71 -43 3 -5 -8 17 20 23 -11 -40 29 12 -54 12 51 25 -15 -24 1 -49 -26 -52 -13 6 41 -11 7 -28 -29 16 41 -75 20 -21 8 -55 -17 55 -11 29 32 -18 -8 -2 -70 15 -9 -17 -23 -54 -87 95 127 -125 17 -118 -127 61 -77 -12 6 -42 -30 -114 111 -83 69 -102 -45 -125 -14 110 -53 -2 -15 -17 -25 42 71 97 51 127 -74 -51 116 9 -63 -80 -32 99 41 -6 15 57 47 -19 3 -125 -26 82 -127 -101 126 95 121 123 121 123 -88 -78 125 -26 104 -126 3 125 17 94 21 -123 -73 127 83 126 127 -91 72 -40 -125 -20 -16 105 -59 64 -55 79 -64 85 -35 -22 13 -112 -38 107 28 -77 26 -83 109 115 126 -25 127 -120 -8 38 106 13 127 126 7 15 53 62 -85 88 38 -7 -116 103 126 111 -22 -38 -74 27 -76 35 54 -100 75 33 24 82 -56 30 -127 -68 126 -46 -83 62 5 11 -3 -1 60 -115 -61 -9 -116 92 -73 50 32 -34 91 111 125 -42 121 -122 70 127 -35 -10 74 10 72 -57 -78 53 34 -24 4 62 -33 -92 39 9 16 117 -27 112 12 15 -83 82 -104 6 81 -31 64 1 124 3 -121 -128 -41 125 -98 127 -32 6 7 -84 53 -66 9 -112 62 -12 -111 -69 -127 126 105 64 21 -41 -101 127 -17 66 47 -119 -88 -128 -9 -49 79 -88 -31 37 113 -37 -51 -45 -46 -66 -81 -112 116 36 -30 -128 124 -126 -70 22 -46 -85 125 127 -68 64 -90 -10 99 72 -124 76 48 71 114 103 -2 5 5 19 17 13 9 -53 45 -3 -45 123 127 -18 -87 12 -126 50 24 115 125 105 -128 -102 72 -19 124 -88 -77 127 -5 -21 -121 -40 -117 53 127 -70 -49 120 -119 48 -60 76 8 60 56 125 -47 -37 71 -4 98 -67 -87 -29 5 38 -64 -75 21 51 37 -90 39 70 -47 31 124 -27 -7 49 -126 -20 12 -63 -125 115 -42 126 42 -82 122 1 39 25 16 112 68 16 100 9 -104 29 35 26 -124 1 -63 69 -125 123 -72 60 66 69 -24 -106 19 127 -127 -15 -58 -91 -100 33 -128 36 19 -12 -40 125 -2 45 -127 -27 -43 64 -29 -36 124 17 -84 34 65 -60 53 -98 58 122 -18 70 85 61 -18 -73 -28 93 -2 86 101 -14 72 24 -39 13 75 53 45 10 57 -20 -49 42 -19 16 -11 -109 -70 -103 55 22 126 -41 62 -61 -71 -83 -95 0 127 40 -56 127 94 -65 -3 -99 -79 -117 105 33 -5 -117 -44 54 63 98 124 -99 -123 14 -99 -127 97 -53 16 119 59 -128 -103 42 -48 120 17 127 -119 127 -63 -45 -98 127 124 32 126 126 102 -16 -35 127 -22 -128 -84 23 108 -30 -121 -127 116 -57 -128 24 -127 -16 -125 -117 47 125 12 -126 120 -107 -7 -90 -102 -30 69 -46 -59 73 -128 22 16 16 -28 94 -62 -69 -128 -61 -38 6 50 -125 126 125 -127 127 29 -72 -48 8 123 -36 -127 -124 78 33 -25 58 -24 -3 -48 -21 -13 -128 -84 36 127 30 -41 43 -128 57 39 -80 -64 86 -123 48 65 -52 30 79 127 67 67 -118 72 -125 -4 -127 -86 -120 84 12 12 -26 -52 -4 -62 -21 127 16 -111 -112 7 117 46 -114 127 99 -28 5 -54 -67 -33 33 125 127 12 6 -109 -64 -108 99 65 -26 13 100 -102 38 -11 17 100 8 -2 63 -75 46 -123 3 -122 -20 -37 -27 -125 100 -8 -126 25 -8 123 95 -126 127 73 -128 56 -121 -88 23 102 69 26 -128 -61 -15 98 11 18 127 127 125 -88 -38 27 90 -51 124 49 -64 51 48 52 -18 76 84 83 3 -125 80 54 12 -91 92 -61 17 117 -101 -106 117 20 -55 -67 -97 -91 -128 74 126 -25 -10 53 -105 14 -126 -3 54 12 93 30 20 -101 -128 -98 -111 -59 -5 15 4 -43 127 4 -65 49 49 -107 -44 -128 14 102 84 -32 -62 41 -2 -73 46 13 -58 93 -4 -24 -109 -50 -128 -43 -23 -90 34 -43 8 -60 75 -15 -50 127 -114 -128 120 119 63 41 127 87 -127 -121 120 -64 30 64 116 10 55 -125 57 -116 -117 42 101 96 109 127 -128 80 8 -122 85 126 -78 -6 127 126 -126 -128 -14 35 21 -63 24 -37 -107 122 -123 -46 126 -56 106 125 -90 -127 71 25 -11 -29 -113 121 -80 110 15 -125 -18 71 -116 127 -124 63 98 -43 -9 -66 -37 -63 -35 -4 120 2 -124 82 8 75 -128 -50 52 69 -8 -74 -127 -13 55 92 84 127 0 12 -54 69 -95 -69 74 -128 -29 -10 -91 127 -94 59 -33 127 77 -35 67 -82 -121 52 18 62 45 1 -128 -84 57 -50 64 88 -108 -13 -80 -26 -20 18 92 -81 -10 -92 13 -75 34 1 -127 -128 -58 -24 127 -26 11 17 -47 -103 -127 68 -127 53 -126 19 127 65 39 -1 -87 70 121 -110 -90 -38 44 -29 -65 -15 69 123 127 68 10 -127 120 126 70 44 76 124 -127 50 117 11 -121 77 65 -34 -125 -42 -36 69 -46 -39 109 -42 -20 -125 43 -37 11 -33 -37 -127 40 127 8 127 101 101 -115 13 83 -118 -47 -68 127 -69 36 -10 27 -5 125 -2 -126 102 -128 -3 50 -103 124 30 -87 -126 76 -121 12 -53 -24 127 -123 -124 108 -125 88 88 0 -77 -126 127 -23 124 127 36 -68 -106 -78 127 125 78 82 -128 -48 127 -43 127 -41 60 13 -4 -128 -97 38 85 -73 -84 -38 41 115 2 -41 -119 105 -128 30 -128 -32 91 127 104 -102 43 92 126 19 -123 44 -30 118 -27 127 8 -7 123 124 -59 126 -127 44 -119 90 -121 94 -10 122 -40 69 2 93 95 -21 104 122 -53 48 119 51 117 -127 -42 -28 127 -52 68 -83 127 48 38 74 116 90 -128 10 56 127 -97 88 -128 -126 122 9 -111 113 -108 53 34 75 126 64 77 127 -10 127 -38 -50 -35 124 103 -75 15 -126 88 -89 -126 -6 6 6 -56 -104 127 -71 -53 70 31 88 -65 2 -54 -12 30 -20 -60 -127 124 124 21 125 115 13 -4 10 105 -29 -126 -103 -105 -40 127 -13 -127 -46 90 -60 23 126 -127 -71 3 -14 56 -63 -125 78 -78 -55 -127 86 72 -82 -85 39 16 -31 62 -102 37 114 -90 127 -14 -50 -21 16 9 94 84 56 -62 91 1 9 -63 99 -2 -76 83 -117 -48 -93 -89 110 124 -110 119 99 82 -13 -51 -111 125 18 102 -49 49 -68 5 125 -91 77 94 3 2 5 12 95 124 -93 126 125 -120 0 -98 -70 -46 -85 -117 -75 57 79 -52 100 94 -84 16 -104 -83 64 96 22 69 -126 -39 109 -124 94 29 -55 125 -118 -71 -72 -125 120 -116 104 -98 61 -127 127 -30 125 -110 127 70 62 126 -120 -73 -28 -40 118 -13 -90 69 51 81 -127 -107 -128 -44 127 122 42 -128 0 -33 56 76 29 -79 18 -103 100 -35 -108 -125 108 -12 -74 48 126 49 -86 20 51 102 5 -51 -91 -126 127 -89 -128 52 120 -90 69 46 66 -99 119 -122 -38 -66 -109 -126 65 127 -49 64 -116 -49 -127 -128 123 59 -115 53 -50 -40 -13 126 -113 -68 127 -72 -91 125 -55 -74 126 -125 96 -1 -96 52 53 -114 123 127 30 71 4 -36 55 -118 42 94 -45 -103 2 -21 -117 24 35 82 -123 25 -102 -125 126 -63 -120 -8 -126 76 127 70 125 126 -18 126 -128 -3 -126 -6 67 121 125 -127 18 -83 117 -45 120 14 76 71 127 122 -72 80 -60 -104 49 -106 31 8 -56 -26 43 -58 126 -76 63 49 36 -128 -62 -103 46 -122 84 -53 -124 103 -57 127 127 7 117 -128 -12 -128 60 16 127 33 5 127 50 31 11 69 4 33 -32 -121 17 -105 51 19 -18 115 -127 -42 -124 20 66 -32 127 127 26 124 59 25 -8 102 -128 -27 -11 106 -38 -23 -81 10 -116 73 32 -122 123 120 -50 116 69 4 114 44 32 66 62 127 80 38 42 -55 100 -46 124 111 -67 119 28 65 -13 46 127 -51 108 123 47 -93 60 -118 23 -123 -114 109 126 -124 -124 11 79 7 -26 -67 -13 -116 -7 117 -102 -117 57 -128 22 -68 -124 17 -83 -79 36 125 -61 7 -125 -16 56 75 50 -122 -18 107 -13 126 123 36 126 -82 -85 -20 89 122 2 127 -128 -87 127 25 -125 69 8 90 56 -29 -48 -17 125 19 -104 49 -29 -24 -56 -70 30 -14 66 -128 -69 120 79 126 -116 64 15 -39 -66 -6 -127 117 57 63 -123 19 126 63 127 -4 98 -124 28 -104 20 -113 125 123 23 127 118 125 -128 -66 84 -32 91 47 28 -78 -128 -36 -2 38 -86 127 36 -49 121 -116 -127 -22 53 -106 109 -92 -53 118 73 -43 118 -3 -76 39 -29 126 50 -42 70 -27 89 119 40 -115 -97 -39 -74 51 -59 123 23 -31 126 -7 -127 -24 -60 99 11 -92 19 29 -104 123 46 20 124 122 -128 -1 -23 -124 127 53 -91 -51 106 5 110 31 121 -111 -33 -55 -61 83 -128 127 -11 124 -36 -68 52 -128 127 54 111 123 -123 -44 92 -100 -82 3 -109 38 126 58 -26 44 89 20 8 -127 -48 126 -48 120 -58 -70 93 -96 116 -60 -54 -83 20 -21 -127 30 -54 108 46 26 -26 -7 4 -128 -60 127 26 67 -56 40 69 30 -61 120 -4 -16 81 23 72 -47 104 55 84 -13 56 -80 6 117 116 -6 -62 -68 -59 -114 16 -50 -31 20 -9 -122 -122 24 -52 -1 -125 127 -78 127 116 51 -7 -52 -3 114 -127 121 56 108 55 2 90 127 -34 87 72 9 124 -105 126 79 -24 44 11 97 65 46 51 -117 -127 125 -126 -7 -123 -109 -93 79 126 -25 71 -58 -35 -22 -102 112 127 -62 -125 -126 -52 11 24 -113 -101 -9 -16 -15 -120 44 123 -35 -2 -115 -92 14 118 -19 127 127 124 -127 56 -122 59 -34 127 40 -47 -127 126 -89 127 80 -63 82 -37 -12 -127 1 10 -57 -79 120 -60 109 -121 15 60 -96 2 127 -68 13 53 90 119 15 115 102 -125 111 112 124 123 -102 -93 -16 119 -117 76 -18 3 -95 127 126 -94 -91 -87 -37 97 125 -39 -42 127 -120 127 -84 96 -126 -1 97 37 17 -97 106 50 -85 30 -3 -72 -101 127 32 125 -4 -68 68 -119 2 -49 120 54 36 126 -128 -33 -112 -110 124 79 -2 55 79 -17 20 -125 -128 -69 -127 -67 74 -11 -23 -2 -126 16 113 -128 -124 -3 -109 100 63 48 124 -16 -4 81 127 -100 73 24 -48 13 126 10 -21 -84 -51 30 124 105 48 63 111 48 -73 -6 -43 103 -49 -23 66 -103 -6 127 34 -127 -80 81 98 69 -19 -123 21 -3 -17 -13 -102 -4 -102 15 -38 125 67 -5 65 -33 -39 -75 -113 80 -5 -103 103 91 -106 117 -117 -122 -8 10 63 127 -127 -100 47 78 -20 -58 33 62 -33 103 127 56 -22 -116 5 -55 -15 55 -17 90 -19 -104 58 105 -12 109 74 -12 111 -53 114 29 -58 40 36 -26 87 -83 -122 -108 16 29 -38 -99 51 -115 36 -84 -111 49 -103 -128 97 -20 -109 1 -48 -61 -76 125 115 112 127 -112 -105 -44 95 -66 -123 -109 -85 86 47 -80 -8 112 127 1 78 127 -110 -98 103 -75 124 47 -16 -120 37 -41 39 38 -127 -77 -88 127 18 -19 -30 -128 61 -14 -80 -90 -53 -99 106 -10 124 -69 127 -127 13 124 122 26 -126 -116 -127 88 -26 126 -9 32 -126 48 127 -32 -86 -52 -125 -119 -5 13 -46 94 -42 32 -26 -11 17 -14 126 31 125 55 -24 -126 -124 -119 125 75 -123 -79 22 63 -47 -128 127 -41 -6 127 116 122 -100 62 -40 127 -45 121 -50 -122 29 125 86 -128 -18 -115 64 127 -128 126 -10 -78 -122 13 -48 89 127 -27 125 -16 -10 1 2 46 53 15 -76 -22 -10 -40 18 50 -22 -78 -26 -31 -53 31 -6 87 8 -53 9 -91 -57 -51 -53 2 19 -51 40 46 50 -23 7 -67 13 -66 -126 -106 49 9 -26 30 -11 -77 -47 -18 16 34 -63 -18 45 -84 68 -46 54 23 -29 -22 14 -9 10 27 80 18 74 -77 -53 16 -16 12 -119 56 66 -24 -50 3 125 30 -126 -56 72 23 -128 19 -23 -84 103 -89 -5 27 62 -28 26 -32 -32 50 -126 -128 10 29 -29 -121 -128 5 59 10 30 57 101 10 -40 -30 -21 69 62 -26 41 57 71 -16 15 -31 -33 12 -13 -34 -14 39 40 -19 -52 -20 27 5 -125 -4 6 51 -48 -34 61 95 15 -6 -7 43 -10 -99 90 -36 4 33 49 -85 -79 -5 44 32 -20 -6 16 -69 -3 -61 -5 81 -3 43 -85 -26 -31 -26 -83 126 -24 -40 5 -23 49 4 -23 -127 -46 -15 -10 -1 24 94 -27 87 -128 -33 -1 -25 -12 -10 -4 -10 -5 13 90 115 -118 75 56 78 -123 9 50 118 38 -47 -17 127 51 -19 43 83 -101 127 -28 44 114 40 95 83 8 92 64 -110 115 75 2 47 -69 26 18 121 22 83 -2 -77 -72 76 55 53 69 27 44 94 -57 -24 66 -84 -85 -7 103 -87 61 119 -73 -56 102 18 30 -37 -19 38 -125 -58 -41 -105 2 17 -89 9 -14 19 -4 115 -29 20 40 46 67 -33 10 -63 -29 -50 -103 -48 -99 22 103 -68 -26 -71 47 12 -42 24 -124 56 -49 -13 36 -25 7 -34 12 -26 9 5 -105 4 7 -84 43 40 73 -34 1 9 -43 40 -2 66 106 -55 -25 26 67 30 127 59 107 -124 56 -1 -54 -49 127 -37 27 -39 27 -57 -60 19 68 -32 78 -107 -5 21 1 46 -13 -46 45 83 -75 119 -15 118 127 4 -75 -26 10 -78 37 29 5 84 45 125 -102 38 -46 72 74 19 31 21 88 8 10 52 126 -62 -13 50 -5 127 57 -96 -44 -124 56 -124 -48 31 -73 -32 -31 -12 -13 -16 -36 45 23 106 30 -61 -26 30 81 70 -12 71 -6 -60 67 6 -19 -23 29 94 116 -83 58 105 -107 124 116 -28 -94 -126 127 -58 127 40 43 60 -120 -45 -83 -49 88 114 73 14 -37 -84 57 -19 20 60 112 7 -35 64 -94 75 -53 -109 -24 -47 57 14 -9 39 -66 -119 10 9 -50 -101 -82 82 -62 -17 -35 10 -128 -92 -127 -89 44 23 -82 91 -34 10 -20 48 126 -2 67 -118 23 122 -89 121 58 105 94 21 30 34 5 71 -127 97 99 1 -81 124 -88 -117 93 -14 -9 2 -54 -27 -43 -39 22 4 -128 63 -30 -74 -23 107 -58 -126 59 47 -71 86 -72 47 -50 -17 62 -84 -47 40 69 20 82 70 -34 115 -20 10 -114 -27 -48 -19 -76 103 -78 -40 -100 0 -47 39 -40 -127 27 -70 0 36 -53 -123 -21 -126 4 -10 65 -27 -124 8 -83 -18 -122 -19 60 23 116 35 -21 -15 -86 -7 -3 -88 -67 -89 -3 81 -71 -99 15 -96 72 -38 -55 -38 -9 -5 112 -106 126 -28 -125 127 25 78 -36 127 -17 -124 -124 -69 -109 46 15 -67 33 118 122 0 -40 -107 122 -116 127 103 -100 119 71 77 56 113 127 127 -41 5 -124 -21 -54 -74 -19 69 -2 127 5 -29 92 -127 94 -68 11 -54 86 80 -11 -77 -36 -47 -121 127 37 0 63 44 -3 118 -21 -12 103 72 44 -128 -93 -23 70 71 10 -23 -44 125 -45 -108 6 71 -126 32 -32 -21 44 14 80 21 6 11 126 24 -15 30 94 -19 -18 -58 68 -118 -53 -64 -12 -27 -19 50 10 121 27 29 17 -29 -41 9 -127 88 8 93 -127 64 -74 -60 2 12 87 -14 -119 126 126 -98 49 11 6 -44 -82 -13 -34 -85 41 -80 -96 59 73 -125 -6 28 126 -9 -36 -99 -101 -92 127 19 -2 74 19 126 -52 38 121 47 104 -13 -39 38 -44 -72 -38 -106 -3 -36 -125 -127 -80 95 1 -94 -74 -126 47 45 117 -6 -120 79 -55 -28 -81 -64 -47 -6 -90 3 -33 34 61 92 21 -66 82 57 -54 5 33 6 10 50 -27 -104 -19 -29 12 -115 94 94 12 -39 22 -22 25 -85 79 -18 61 -115 -127 31 63 16 -53 -27 -89 84 -126 -3 23 32 -70 -77 38 -24 49 -32 32 8 -36 70 4 -47 -48 51 -20 -94 -49 -19 16 55 34 -48 40 -27 -34 39 12 55 -113 -94 4 -19 -58 13 -14 -28 2 40 21 65 127 -26 50 -60 26 22 -22 -7 56 -21 -64 8 11 -20 -2 -73 -57 -18 -3 -82 16 -52 -94 -24 -36 35 25 -25 -28 -102 -57 -59 -3 7 -19 45 -17 10 77 29 78 -22 125 -86 -67 -5 -123 -59 -85 -15 -23 39 -12 73 0 -74 4 -22 2 -16 -83 -92 34 36 8 -110 -125 4 13 -56 38 13 -45 -116 9 66 11 23 -2 -68 40 -29 -3 39 108 -62 87 34 -56 32 85 43 -36 -31 58 72 -1 -52 -12 41 7 32 -8 -6 73 36 22 -54 25 -64 36 12 81 77 55 -52 -64 0 5 3 -17 -54 -14 -61 -71 28 45 34 65 59 21 31 -49 87 -117 80 -36 48 -22 -33 -36 89 -13 24 13 -18 11 73 73 62 -98 38 -14 -48 -56 -51 -27 -119 -7 -30 -88 -16 75 58 -26 124 107 23 -38 -91 -9 6 -44 111 -49 -52 -47 9 112 76 -54 -23 -50 -118 -46 -11 20 123 -111 25 29 0 41 -100 -30 36 80 -37 10 -10 31 50 -28 -34 -44 56 -77 13 44 5 119 -18 64 14 44 -64 -16 81 115 87 22 -12 -29 51 -29 45 23 -63 93 57 16 107 -34 -113 -38 -12 47 91 41 11 118 101 2 88 -4 -24 -40 30 81 44 -46 -100 -25 -36 -26 76 -88 -37 40 8 -45 -116 8 -8 -28 49 29 31 70 82 -50 -58 88 78 51 -45 82 44 -4 -34 -66 -67 89 40 16 -43 84 46 -128 -80 -42 -23 -61 35 4 -23 -24 -25 -22 90 57 21 -7 -22 2 -28 20 -6 21 85 -69 -35 47 -44 34 -55 21 94 -21 115 26 10 -12 -18 -105 31 16 73 -27 -31 -61 100 17 92 111 53 51 -6 -86 -85 38 41 -89 12 -74 22 50 -16 -23 20 82 20 4 11 11 2 85 -63 -40 23 49 74 44 -89 3 0 10 88 -40 -80 25 -4 -59 -92 11 61 22 -6 -4 -27 15 3 59 28 27 43 54 -43 9 74 -33 -9 -44 42 -34 -52 -28 6 23 -18 -83 60 58 -88 1 -39 38 -71 8 44 -128 37 126 109 -2 -24 68 127 -127 116 74 62 7 -82 -30 -103 120 10 28 4 42 30 1 -102 26 0 86 24 -126 116 96 -25 87 94 -72 55 -56 97 -42 5 -19 -51 -48 -76 -46 -18 -37 -78 8 -17 50 -26 -50 123 55 -68 53 62 -74 21 71 -34 127 83 -2 36 41 -17 51 123 12 23 53 38 20 12 -11 -64 53 -37 -9 44 65 -78 58 18 -92 -36 53 -39 -43 42 25 -28 107 -52 83 -23 50 -9 4 -24 -20 -36 -13 28 -37 -31 9 -39 4 98 -96 88 73 -52 53 29 -72 17 30 -12 -29 44 47 -40 -61 88 47 -128 -36 -10 19 96 -6 10 -6 72 -58 126 101 16 48 66 64 -10 126 91 54 38 17 -31 -4 53 -16 -35 -41 -120 -56 -107 -104 -35 -22 60 31 -85 33 -21 23 -19 -32 -87 29 64 -127 -126 67 95 -1 -14 27 118 -27 71 52 -61 -61 111 50 16 -117 127 -35 -2 97 -75 -45 53 5 67 35 29 -7 82 -60 10 -41 46 -127 -38 13 -8 31 39 127 21 -104 29 -124 -73 -128 12 -65 48 -49 24 44 -50 68 -28 -30 67 12 49 23 54 35 56 -13 127 -39 31 25 -27 0 92 39 19 16 -39 -25 11 -18 -8 53 -24 6 -52 113 67 70 39 0 88 -116 -69 51 -125 -41 -99 51 10 -72 -9 -14 11 -99 16 -128 4 63 -128 10 -33 -121 -40 16 73 -60 54 121 -80 -69 -14 127 76 10 5 29 37 -67 52 12 -57 -127 -67 5 29 -45 26 -61 -71 -119 -67 -75 51 64 2 -9 -73 3 75 46 -47 3 -16 -30 -58 117 -105 -17 0 -67 -93 -42 124 125 -50 -70 40 4 69 48 117 -16 -127 35 7 -35 27 -9 -104 27 74 15 -50 36 28 -80 -54 124 -12 -20 -3 -34 -34 -40 -70 -51 98 40 69 73 60 -9 33 -66 21 74 5 35 24 -3 -9 70 -78 47 35 -24 -119 -15 -61 -26 38 -42 93 48 26 -23 -37 33 -13 -35 37 61 28 -122 -48 108 -4 -23 32 -25 -62 -49 4 -18 28 5 -97 -24 -127 -26 -63 81 91 69 -128 41 9 -34 -32 1 -72 -118 -124 -45 -126 -109 -123 -47 -50 127 21 -61 123 12 -65 26 84 -106 -57 7 41 -66 -114 126 80 -2 -12 12 -124 60 -4 107 -67 -80 15 13 58 0 124 15 -71 41 -45 -59 -81 -83 -124 -21 -29 117 -23 -90 -67 38 44 -126 -126 24 14 67 82 -19 127 -28 26 -88 -125 93 -125 -87 127 102 16 -14 -11 70 -43 -10 5 98 -40 1 57 10 99 -8 -127 -20 5 10 -35 0 -2 -124 19 73 36 127 90 10 -69 127 15 -60 -127 -124 -26 -78 68 -58 125 8 -58 -123 -88 -59 122 7 49 104 -26 5 -98 125 -126 -120 -24 11 120 -23 51 -26 -28 74 -31 107 44 -86 -128 -65 80 -8 -39 -82 5 -50 -127 -61 -126 -88 -116 -119 -38 115 -81 25 106 -53 64 -28 55 -128 -57 98 58 -27 -63 126 29 -73 -5 -49 -126 27 25 104 -21 16 -112 -125 68 -54 124 48 -125 124 -2 2 53 -72 -53 38 -53 96 13 -124 -67 50 13 -127 -15 48 -46 -100 8 -76 -18 -25 -27 -125 -9 74 -86 -126 -25 18 24 -39 -9 43 -48 74 44 69 19 71 -61 -123 66 20 -90 7 -16 -45 -122 -10 46 -117 -8 62 5 126 -22 -117 -126 127 -37 -126 -84 -57 24 -7 70 17 -80 -100 -84 -125 -75 27 125 3 -41 58 13 -54 36 126 -31 35 101 71 20 63 9 -52 116 92 45 58 0 -77 -108 -53 -68 93 -97 -14 -70 123 121 125 64 -23 51 -28 -14 46 -49 27 -41 -35 114 -67 60 20 97 26 -1 106 105 -30 -17 3 -44 36 -3 28 -34 14 -58 127 -127 -103 2 53 -71 56 -6 93 -111 -62 125 127 26 -6 -102 -87 -20 -108 -78 -127 -75 -68 66 22 -21 -127 2 34 -119 112 36 22 88 -126 -82 15 -126 -123 37 45 52 -2 82 56 86 -97 -59 51 113 -32 9 -8 -38 89 71 -66 -106 -10 -49 -28 -13 31 12 4 -123 13 -17 -78 -68 -44 82 72 49 13 84 -88 -45 -60 119 69 28 32 27 -15 -124 -58 45 16 -72 -13 55 100 88 -40 6 24 104 -40 28 -27 66 -61 69 93 26 123 -121 86 44 41 42 94 56 125 -11 8 -34 -37 16 16 95 -46 -64 -68 -12 7 -26 -76 -25 64 -43 100 25 -125 120 -126 -1 84 -7 -29 -105 -22 -29 -13 50 48 32 123 -94 37 51 -86 -124 -127 127 10 -87 -18 104 127 -73 -117 5 121 60 -94 -18 -14 -30 -2 -51 47 10 65 -2 99 31 -75 -49 46 104 -36 -6 89 -105 24 44 -56 -52 31 -60 11 103 76 -11 8 45 -50 -6 45 -6 27 -52 9 -22 -44 -33 -18 -108 -44 -22 18 -35 -18 -67 43 31 -37 61 -29 53 -124 -6 -43 -122 -112 -33 8 51 82 -110 8 -72 -20 -20 -11 -16 18 47 40 -16 -120 54 8 54 99 118 61 113 69 -50 42 8 50 62 -31 -12 17 52 116 -19 31 -124 -35 96 66 114 -46 21 -53 81 54 -118 54 7 -94 112 -4 25 -126 66 25 1 17 -128 -127 113 -88 42 -91 -11 30 -97 122 125 -96 -108 14 125 -124 25 2 122 119 69 -56 122 95 -47 -26 -120 73 -56 47 33 -49 -106 81 60 -2 64 93 13 -54 -81 -56 -95 -87 -3 -82 -60 -94 34 73 -19 -37 55 -63 -2 32 -64 4 125 -24 6 -24 -24 -1 -14 -128 -48 -24 -117 -69 -114 -34 -29 -6 -61 -10 11 -43 -12 -30 86 10 -21 -22 -128 6 -10 -12 -125 -2 21 -30 102 -90 -40 46 -44 -70 -58 58 -42 -76 -10 57 34 -61 74 96 126 -13 -36 -43 26 -81 26 -28 64 32 -12 54 -57 104 -125 -66 -54 101 -49 -39 94 -5 121 108 44 125 61 37 28 3 94 90 31 46 -27 30 -113 -126 43 -2 -95 -95 78 2 75 127 -84 -24 -95 26 124 126 1 8 41 52 -33 -45 -27 38 -19 51 64 125 126 -126 126 62 -55 45 7 37 85 59 28 26 126 122 26 -52 73 -27 10 3 78 -124 -58 -65 -10 -46 81 -19 -24 96 -15 78 47 -40 76 75 -23 -126 -104 105 -125 111 127 45 -8 46 -90 63 10 -19 -8 -121 -128 32 -15 117 -127 -20 117 -51 88 -99 13 -28 28 -8 2 76 25 -81 17 12 27 -106 -1 -17 -82 8 -19 25 -3 -2 110 5 -8 126 -15 -126 -4 15 26 33 -117 2 -31 -2 0 -39 -62 81 -73 -49 33 -33 19 14 -52 39 2 57 6 -67 -12 -26 -104 -4 -73 12 -122 -20 -68 49 65 127 13 -8 -34 -77 -34 -5 -85 43 -8 23 -17 44 -121 0 -1 -2 -59 -93 17 -41 96 -57 37 37 -78 -32 -50 -10 -69 58 -66 57 55 122 -55 -60 18 119 -47 -83 -30 37 -124 -22 -6 -71 -34 -3 -51 -9 0 -27 19 -2 -13 35 2 40 -27 16 -65 44 83 -33 -71 32 -29 -10 -9 19 -4 -36 -16 5 -2 57 55 -17 18 25 33 0 1 1 -33 -54 -36 42 40 -8 16 46 -3 10 18 -90 5 43 -37 -61 73 -51 -71 29 50 12 6 -55 99 36 -29 -48 3 -4 39 -14 -33 28 38 13 -30 27 -53 -78 21 -14 38 -39 -89 11 -13 -50 -9 23 2 16 -27 -6 -15 -32 5 61 35 -93 -1 -1 -3 6 21 -5 -97 -3 -67 16 -7 16 73 -67 85 -33 -12 -31 81 -57 5 27 63 -20 -93 55 -40 -64 13 15 -8 -27 -13 62 5 8 -46 -10 -43 10 39 -44 -34 -29 7 61 15 11 21 20 -8 2 24 6 10 -17 5 -42 31 12 -20 59 -14 4 -22 0 -8 -27 -5 36 -7 17 -21 -25 7 -59 13 -33 -1 -40 -39 -46 20 -1 10 24 28 -92
-22 54 -85 -9 -67 -31 65 25 -26 3 16 -60 -100 21 23 31 24 33 -22 -17 -57 9 72 30 36 -3 47 52 -17 47 -39 16 13 36 19 13 73 97 -5 66 -33 1 70 -23 52 67 65 -22 -23 3 -32 -64 -73 22 -95 57 5 31 -96 66 -23 16 -64 99 -66 114 -5 73 10 63 67 -46 2 30 -44 -39 -21 -24 6 -7 -21 18 48 20 7 -34 88 35 2 -15 84 -6 31 -52 17 24 7 1 12 7 -85 -11 -31 -19 60 -45 -23 -3 -26 27 -119 -76 -59 49 -3 41 -31 -95 29 34 35 -43 42 -3 47 92 -8 24 -17 -126 26 -4 43 -50 -32 -14 22 -7 -20 124 -85 -2 92 -31 31 37 47 19 4 -77 -24 25 -20 -14 72 31 -94 119 5 66 98 127 26 26 -44 -56 74 -22 41 -18 44 -28 23 -39 -113 -24 4 60 -3 -3 44 90 122 -76 52 -115 37 -125 15 -40 43 -50 -22 -9 3 11 10 -6 -30 53 -65 74 -30 69 -56 -46 14 34 -49 52 23 -29 -48 -35 -3 106 67 -24 15 -19 -48 -14 -7 82 24 -14 120 17 -33 27 44 -36 1 28 67 -19 -35 8 11 5 6 -70 -112 -37 -10 39 -25 17 -20 -56 38 21 -22 -49 -17 -91 -39 20 -28 67 -20 10 55 40 43 -14 -29 -49 16 -82 1 -43 3 -31 83 -8 -9 -69 -38 -47 34 -10 61 -24 -30 -21 11 -50 42 -69 11 -127 -8 -81 107 38 32 -33 13 -45 59 -44 -37 23 121 8 -42 -9 -38 14 -59 -6 -26 28 -32 -6 22 12 84 50 49 -28 -15 43 41 -30 8 -44 -11 -62 0 21 -24 -23 -23 56 6 32 -25 121 61 13 -63 57 2 -37 24 9 119 -4 -41 -14 64 49 28 -9 49 6 -21 -15 67 4 3 20 94 -14 -36 108 27 7 -38 7 19 92 -57 4 21 -17 60 -13 -113 -3 44 -87 -48 18 -31 79 15 53 44 -15 -61 80 21 -3 86 40 87 17 -124 -39 -32 -2 66 16 2 -95 25 -61 28 -79 21 -29 -12 -5 4 20 23 -26 43 22 -63 -27 -38 -38 -38 -7 29 -36 17 -57 51 75 8 15 -43 -57 -15 -82 -69 -25 67 -35 70 -2 -44 -28 -27 22 -57 -1 -28 -21 -25 -50 -49 14 -7 43 35 96 -18 -102 -80 -24 -108 26 87 127 -11 57 74 -18 11 -58 2 32 56 29 42 70 -128 -35 -8 -6 74 30 -8 18 -35 44 78 6 17 31 16 -2 -50 45 15 -64 -33 -24 -10 -27 -11 42 -11 -102 -19 -33 -5 6 38 -7 -32 42 30 -80 -12 -42 0 34 -59 -12 -28 -39 4 -8 -43 10 -66 -105 60 73 -64 48 102 9 -38 -117 -3 -40 -127 29 -126 23 -17 4 -7 37 2 -85 17 -44 64 -82 -60 -59 20 -25 4 -41 -35 7 13 -100 -21 6 -20 -58 -23 51 -107 -38 -6 -54 44 4 -42 13 5 -93 18 7 2 80 43 -22 32 -9 14 -20 -5 -120 -28 -21 87 -57 -38 -12 20 -44 -35 22 -69 -81 -54 15 -52 -13 101 74 37 24 -12 -46 6 10 -28 35 -46 48 -39 41 -59 -32 -40 18 83 103 108 15 -31 -10 1 8 85 5 41 46 0 57 -49 -33 -20 -19 13 -4 -35 -11 37 -25 -32 -82 1 15 29 -98 -34 94 117 46 18 -11 -1 -50 -59 -120 37 34 36 16 -11 -62 35 41 -84 -39 -20 33 26 -5 -83 16 -43 31 -2 -8 0 116 -21 12 -24 65 -127 -123 44 38 25 -10 -102 -50 59 -44 38 -124 23 -18 -4 -24 -17 43 31 -4 -19 -58 126 -62 -23 86 87 -1 27 -38 -49 -13 -21 -19 12 -20 -68 -54 33 -29 -77 -30 -23 -57 -68 55 52 -30 -73 29 69 -27 -23 39 -32 -87 -25 -61 -58 -15 59 -27 -27 13 43 -125 -8 -16 8 -83 -37 -3 -14 36 -94 62 27 -21 -6 -50 32 -16 9 24 -3 -98 -7 -37 -31 -27 34 23 18 68 14 21 3 -51 -67 59 -74 64 -85 -72 -22 -37 3 -96 -25 34 97 -18 23 -110 2 57 59 -5 -8 36 56 31 18 -28 -35 -13 -18 15 7 12 -11 -55 33 31 45 -111 30 6 1 -27 -93 -16 22 -82 26 45 -33 19 22 7 30 -3 -9 26 -35 26 56 65 -117 19 31 31 34 68 26 -43 -14 -3 28 -97 -29 78 47 -26 -10 65 -35 -99 -38 -49 -28 13 -4 69 -38 -14 -6 38 18 -61 10 28 -25 -57 13 28 27 -15 76 45 -44 -26 46 13 -2 -25 -62 57 6 -12 35 -10 82 -32 -11 83 22 17 5 34 -4 -25 -39 -27 -24 -29 -3 -52 124 -68 17 -96 -1 -3 65 56 -31 1 -7 -34 32 0 -45 -46 18 -85 8 106 39 -118 27 -53 53 16 -70 24 -20 -48 -68 -33 -27 77 -79 -48 17 27 -46 -25 -68 13 -80 43 3 0 -19 57 98 51 42 -5 -25 29 12 41 -64 -68 3 -13 -14 -15 -99 -23 13 5 -37 -12 -42 -113 -37 60 -35 1 5 -50 24 20 -21 34 -93 -41 -88 -41 104 7 12 -43 51 -121 83 -126 -25 52 15 -125 -46 126 -1 14 86 10 87 32 -22 39 5 2 -37 -29 -1 38 -27 75 47 -77 124 36 -61 -19 37 44 83 33 71 -14 -59 -21 -26 -109 33 8 -17 26 -1 51 -1 -23 -1 8 -6 15 -76 20 -16 -15 -128 26 -80 18 1 -6 -30 123 -98 40 57 0 -29 85 33 28 -1 39 -46 20 -123 -53 98 29 61 -8 -74 -32 -59 97 62 -14 -102 125 -73 21 30 -1 -86 40 -56 55 78 -1 -88 -3 -65 15 49 -55 -127 20 47 20 -8 -75 -9 3 -69 -21 -1 16 24 -79 -16 -48 -5 -4 -98 -43 -42 -41 6 -12 59 16 0 47 -110 44 -7 -21 -65 62 -85 -33 14 -54 77 -53 -13 -8 -19 -52 84 -30 -79 -28 103 9 -48 -59 -4 -25 -18 -9 88 -42 -30 -77 -83 -23 -18 29 -36 37 -1 -118 -20 65 -69 35 21 -102 -29 -45 -20 -103 2 94 11 -11 -17 75 17 -5 14 45 -9 45 -38 33 60 22 86 79 72 -3 -7 4 -38 -3 8 -85 91 -46 123 19 -6 -13 -37 -68 -67 -33 2 -88 0 31 90 36 28 -22 -39 7 -91 -9 16 -51 -113 0 38 28 -5 32 -10 -122 -33 -37 -5 -63 25 -65 46 -125 22 -46 23 -21 55 -34 19 -46 109 77 12 24 -53 -70 34 5 25 -43 21 30 -10 -101 -66 -5 62 12 -48 -19 70 10 -114 6 -14 97 73 5 -2 -14 1 -81 7 -22 -6 33 -65 -96 -63 11 -47 16 -24 19 77 17 -18 11 41 -6 67 -7 56 -21 45 14 -27 -44 -51 -73 34 -17 17 -59 -6 -29 74 -9 114 -64 76 44 42 79 27 -13 1 -20 -31 22 37 -10 41 102 62 7 12 62 -34 -42 -29 46 16 -26 -50 -39 0 -38 47 25 -46 -109 -41 6 25 -12 24 -83 -3 23 62 -30 5 -69 92 -20 -65 20 -61 32 52 30 31 -43 23 -60 40 14 -67 20 27 -31 -33 62 12 -105 7 -27 -23 51 -111 35 13 -30 -26 2 25 -101 -9 8 -26 -24 -4 -40 26 13 40 -101 -2 35 -25 -30 -46 50 -73 -11 -57 -22 26 48 18 -21 18 -83 82 19 38 -24 31 66 7 -11 39 52 -2 -13 -62 22 21 8 14 -101 -59 31 -17 -70 46 -64 -7 -38 -51 36 -28 -18 -34 2 6 70 1 38 84 -12 -42 -41 17 9 -54 48 15 -14 -35 -25 -36 7 -44 -12 -39 -20 -84 -118 0 -18 -19 -22 -3 46 -66 -9 -20 22 25 -29 14 -34 -126 -20 -22 34 37 1 32 -7 -56 -23 -5 9 29 -22 20 -51 -28 -32 -7 19 -7 70 15 -27 45 -9 -5 7 60 66 49 -49 2 50 31 -14 -16 -7 3 -42 11 12 -84 -7 114 -4 26 -38 -13 -4 -39 -35 9 -2 -96 11 20 6 -17 50 -6 44 48 22 53 -94 15 -27 71 29 42 -70 -9 -52 9 -67 81 -35 -87 -26 -103 41 6 -46 36 -56 -71 -92 -29 -110 12 -15 -8 -17 -34 -22 75 -96 -2 -9 80 -18 23 3 24 -32 -5 -5 -33 -97 11 -124 49 -10 -29 -22 14 -13 4 -20 -8 56 58 -25 2 98 39 5 -9 68 -38 59 29 12 48 -70 -27 -45 -60 -1 8 25 12 28 23 -18 -60 -17 87 37 -24 -27 34 32 -46 -20 27 -42 -27 -49 -75 34 59 -47 -74 8 -14 -70 -24 34 -49 4 -45 -35 22 -38 -9 -51 -24 -76 17 12 -53 76 -1 16 -43 -14 5 30 1 11 -32 26 -68 -70 -29 -5 -22 -29 -13 67 -26 29 40 -72 -5 4 -37 31 26 57 0 -13 113 23 27 -92 9 -65 -25 34 -27 60 -50 -84 -50 -37 -83 36 46 -29 41 -72 -126 -99 -1 26 -71 23 9 64 0 -3 66 -75 -3 -50 34 7 56 11 -19 43 -23 -109 52 -19 18 12 -1 -2 -27 25 11 -66 -30 -7 -34 -10 -34 -111 41 -16 13 99 -9 -105 41 -82 -44 1 12 10 15 44 21 -2 -115 84 -29 -17 25 45 83 -3 -4 107 -2 28 54 62 40 -25 -3 -1 -77 26 101 -13 71 10 59 82 54 14 14 41 5 -116 -43 -48 -7 -108 -10 -23 -95 20 -30 -33 -66 126 19 18 -80 -4 53 -66 -33 -5 -92 15 16 15 64 24 -78 -24 67 -45 51 6 -20 -49 -39 4 37 -87 126 64 -63 -19 -31 30 -3 12 -32 42 -8 -120 -7 23 2 57 -73 -126 -41 -42 17 -18 4 -2 -4 12 27 -28 -73 -5 -42 54 -26 11 52 1 -58 24 52 2 14 57 38 85 16 12 -12 29 123 19 -42 -51 23 -25 65 39 53 -9 33 22 10 70 11 -16 114 46 7 21 -56 -54 32 41 -31 -36 -7 -14 -39 -7 126 -5 2 -41 13 -24 58 26 -5 89 4 -19 17 -21 16 -1 16 -59 -43 42 3 -23 7 23 -32 39 -4 36 -29 34 -21 -128 -20 -8 37 11 11 4 -75 11 10 28 71 10 50 -66 -16 89 10 -43 -74 -38 -19 36 -18 -14 27 -104 123 61 38 68 42 25 49 -39 122 -12 -76 54 19 -41 -35 -8 -29 30 20 -21 15 -71 -47 13 56 -58 42 -58 40 -36 1 20 -42 -26 -4 30 -7 29 105 -47 3 -30 -8 127 -49 93 68 5 -16 13 25 46 -54 -59 47 37 100 -27 -10 -32 -123 -8 37 54 25 55 -60 74 -31 95 23 93 -28 -6 18 -16 -93 33 -27 20 -15 -65 -82 -77 28 -21 12 6 -2 75 -106 30 26 -53 -45 127 -14 -34 -19 -54 -3 -37 -50 -12 44 24 96 -63 14 49 -53 -60 39 -19 -58 32 7 19 -107 -43 -87 7 -124 -1 -13 64 30 -35 80 102 5 -118 -126 12 -39 25 -91 -55 -32 -78 -58 -126 -85 -68 12 29 -34 28 43 32 -33 -53 -80 -112 21 -10 76 127 -27 52 70 55 47 0 102 24 0 -104 -35 28 35 -102 -109 -17 -22 1 -6 -30 -73 -56 62 -2 -107 39 87 -19 -30 -43 25 -9 -99 -11 -28 -127 -8 -27 -28 -21 -11 -32 30 2 23 3 -11 -56 -28 124 -13 -123 -7 -40 -39 -64 -14 -53 55 -34 79 -8 -57 101 39 18 20 10 -44 -121 -2 30 66 -22 -23 -15 -25 -28 85 44 66 1 -127 -39 0 20 -27 93 3 -43 5 -51 -13 -85 29 33 50 69 10 49 99 58 23 22 -10 43 11 33 41 1 12 -125 120 33 -34 2 32 -64 119 -29 -125 22 18 41 47 16 43 -8 -49 -40 1 -17 -89 43 51 -101 30 4 -23 33 -35 69 -47 -19 -9 1 -93 8 -31 -9 24 -17 -55 -9 -90 -92 -5 -53 -33 22 -58 -54 -9 -13 106 -58 76 32 -112 22 -40 -35 52 -74 78 45 -63 -73 -17 -42 35 126 -18 -22 70 54 -128 -42 -66 51 18 126 38 -37 16 23 15 50 -9 -10 34 -92 8 -123 -4 4 -21 -52 51 -29 44 -36 12 -33 -22 -82 29 -35 15 -51 14 78 -62 93 27 54 16 -37 -101 123 0 -54 13 65 -37 -6 -36 -46 -59 -121 -13 -56 -36 -26 -75 17 -36 -34 -13 69 -14 14 1 -101 -79 19 -96 -67 31 -3 -71 12 -10 54 1 -45 14 -32 8 24 -107 -81 -65 12 -15 -68 -115 -4 28 21 -56 30 -70 55 -94 -125 19 33 65 14 -7 53 74 -60 -38 -60 -40 5 -13 -28 -101 36 -34 12 -98 56 -54 -25 61 31 39 -14 -67 8 14 -59 68 -54 -51 17 53 16 3 -115 -63 32 -47 38 -74 106 80 -24 -12 0 -91 10 48 27 29 103 4 -51 -85 -89 -69 -18 -52 84 -26 9 -93 4 13 -115 8 -8 8 -45 3 80 104 -17 41 -72 39 60 51 -4 -8 -65 -83 -56 -14 8 -12 -23 -44 34 -75 62 -66 22 -64 47 -128 7 -60 -98 -85 16 15 -5 10 -127 42 -78 83 46 -67 14 40 -36 -78 33 7 -42 12 93 -33 17 32 -106 -40 -7 4 40 -24 39 -17 -23 39 -59 -69 -10 -30 -2 -24 65 5 11 65 121 20 8 35 -73 -14 -4 -10 26 -55 0 10 37 8 -91 23 35 23 -65 -10 -9 30 10 41 44 -24 -20 -48 -67 -14 27 85 -26 -41 -38 -50 -115 32 -98 -2 44 -13 17 -108 22 -2 2 -68 -123 8 -72 -59 45 49 1 -69 25 -49 26 -11 -31 -67 -34 -16 -32 55 -59 23 -37 -18 -28 -25 -5 -46 -13 -32 -20 12 51 -9 -85 -35 -38 25 11 -79 110 33 40 59 9 28 11 -87 37 -33 -52 -1 -64 -2 -18 95 -12 6 -56 18 78 -5 -5 -36 -93 28 -54 31 24 -35 -124 58 -1 17 -76 -126 -27 -119 24 32 -24 -28 52 35 20 14 57 -17 14 22 10 6 73 -25 -15 -91 -26 -19 -126 -21 47 79 -54 -18 -118 -123 -8 64 -32 23 37 12 -18 -20 -58 -71 -44 -18 -26 79 46 4 -64 31 -14 -9 45 91 36 -24 45 109 72 -41 -82 -20 -21 -30 -40 -14 -8 -50 -23 -8 -69 38 -15 -1 -23 -24 60 -41 -74 -96 35 93 7 -32 9 -70 80 -4 59 6 -62 43 -42 -3 -88 12 -28 -51 -70 -27 17 32 11 12 80 -63 35 -49 -21 -21 -49 -50 27 -12 -64 26 49 -32 17 -20 23 99 -15 -62 -17 -10 127 12 28 52 -44 -3 32 -70 -15 -37 17 -6 92 -101 -52 11 -13 54 31 -39 -21 4 -10 -107 77 38 -112 17 -4 26 -11 -64 -36 47 -28 -115 -33 -63 -25 -78 -45 1 11 45 -36 11 72 -3 -1 14 -37 -7 65 49 37 10 -15 -45 -2 39 -82 64 -47 28 -1 -56 84 -30 7 35 -51 7 61 -25 -25 60 46 76 84 17 60 54 23 21 85 -62 5 -66 -52 -48 -52 110 16 -9 77 -8 -107 1 4 -58 81 -22 10 -28 6 81 22 109 -68 -34 -116 -6 -128 -47 -40 -93 9 51 -13 -18 26 10 31 -18 -13 -19 125 -8 -50 35 42 37 -33 30 -33 -21 -16 -19 45 -24 23 42 -56 91 12 -87 -20 -20 77 11 23 28 -11 28 -21 20 36 -123 -61 -38 -13 -60 -119 -50 -15 -67 -76 31 51 -127 -14 5 -20 3 -44 47 72 -7 -58 5 27 -31 19 23 24 22 -26 -73 63 82 -17 -28 39 2 -34 -4 75 -20 -34 14 -4 -76 -26 39 17 42 36 78 -1 40 -46 -31 19 85 19 28 15 62 -64 -91 55 -49 -118 -34 -116 19 -80 -41 39 -37 63 18 -13 -6 76 37 -46 -49 9 -32 -3 17 28 38 -16 1 -32 -28 27 -34 74 -17 -27 7 -67 -36 79 -29 71 79 13 27 -9 -60 76 -42 -29 -18 52 45 -12 10 2 29 37 -59 12 52 41 -85 -41 -20 -43 -70 -3 41 9 20 31 16 -72 95 -32 7 1 126 43 -8 -21 -90 53 49 -28 15 -44 55 -28 37 93 -20 68 -38 119 -17 -36 -4 -11 3 -16 -4 -26 -26 -36 35 23 29 31 -88 34 -44 -125 26 34 -11 -33 26 10 -11 18 -17 104 41 -93 -8 -36 -10 -2 -23 7 104 -72 79 117 -50 -86 37 -20 -109 32 127 29 72 8 -82 -51 4 -42 -83 -50 -1 -22 13 -2 -127 71 -13 27 36 -1 -3 78 -13 -50 32 -18 -15 43 -32 90 -54 -26 -91 -17 -30 33 72 47 -89 46 -8 25 34 -20 18 -38 -98 49 -4 54 30 -40 26 80 -54 -17 -20 34 -44 -40 72 45 -80 27 -27 -61 62 -28 -13 22 16 29 39 -55 3 28 25 31 30 66 -97 26 19 35 -71 60 28 43 -8 -78 18 21 53 18 -9 23 53 -10 99 -44 -54 36 16 3 -3 -40 19 31 75 -12 14 -74 38 -28 -1 38 22 57 49 37 -34 -68 -90 -32 24 -7 -22 -53 -7 -8 -43 36 66 -6 -55 23 56 17 35 -7 55 86 -30 -67 -32 -8 -13 -84 -34 123 42 -26 42 25 -32 58 -24 64 -19 22 -18 67 -21 -5 19 -19 73 -29 -80 -70 54 7 61 95 -55 69 26 -54 31 -50 -47 69 3 -15 69 9 37 -89 22 -126 -46 31 -8 -16 -19 -6 31 11 -22 119 -1 8 -13 31 11 7 17 9 -40 6 -21 18 20 51 22 105 -19 -107 -19 8 -16 -18 38 25 -14 -51 5 -112 -50 -33 21 10 43 -105 14 94 11 -88 33 -112 -53 17 91 -82 18 124 -44 -36 48 -51 25 -49 -9 -10 17 -51 29 34 104 20 47 21 51 56 -46 22 -127 -11 22 -22 -29 32 -19 -113 -101 49 -15 18 -90 -14 59 34 -29 13 -72 54 -42 -68 -43 48 123 1 -114 8 -63 -43 -3 -62 65 72 -5 17 -39 9 -9 -46 -48 -21 72 -15 67 92 -46 73 20 1 -74 -19 -13 77 32 -74 -59 -25 -86 47 75 35 -37 -106 1 -59 47 34 113 -28 -58 70 32 -6 -53 -74 -18 20 -39 -37 -60 8 -11 -54 -38 -88 -55 10 25 66 -51 31 32 -45 3 -18 73 4 -81 -15 -13 51 -39 -33 -19 -42 46 -6 1 -87 -6 -17 22 -23 -18 -4 -95 3 73 -9 91 8 40 -56 -12 49 -1 -34 -29 35 -28 28 -8 15 -46 -39 70 -63 21 -43 -52 -4 -74 -120 -86 -24 32 22 -49 -41 49 -51 -86 -21 11 -15 -41 -12 2 -3 -1 -36 -35 13 -23 -98 57 31 59 -17 -80 -33 -25 -46 -76 -112 -123 29 -48 -45 -26 12 -95 27 28 -111 23 75 60 2 0 -24 33 2 -47 0 -16 5 -51 -20 3 31 -6 -9 50 -28 -94 -28 42 -79 39 6 -4 -33 7 39 -54 48 -41 -89 103 -40 -67 -3 14 -68 -50 -42 -60 -27 34 118 -34 -11 -23 37 78 39 -45 51 32 58 113 -38 28 -39 -36 42 6 27 -22 -50 106 53 59 -3 64 -23 17 20 14 4 48 64 63 53 31 -119 26 -58 6 102 37 96 -123 -49 12 96 -117 84 59 36 -5 -55 8 27 -118 5 -102 -9 93 2 33 8 -66 -19 89 -102 20 -5 -49 22 42 -16 24 -87 14 17 -58 -59 23 61 13 51 -2 14 10 29 -9 -47 44 81 -41 -8 -22 -70 57 9 48 -5 12 20 -32 111 77 -31 28 -33 63 -22 -35 22 -120 -69 -51 25 -11 25 24 -17 -29 20 38 -5 15 -117 5 -29 -55 13 -20 123 -10 0 -50 89 3 -24 63 -12 -127 -40 19 18 -20 -29 47 73 42 6 20 -117 -124 -23 7 -10 18 52 54 -42 -66 -1 29 -22 -13 39 20 16 -33 35 20 -23 -49 -31 -56 5 -3 20 -88 5 41 -66 67 -11 19 -61 -69 21 122 -25 -40 32 13 4 19 -3 -18 72 68 -46 -94 12 18 -17 -5 -86 -55 61 -55 -44 -33 25 -32 41 4 -8 9 7 -7 -5 -57 127 62 3 43 -45 -25 -60 -69 -2 2 34 -92 6 -88 19 41 13 -67 -11 -35 81 -9 -11 -14 -28 -19 35 54 35 27 46 -1 38 -29 -34 -54 3 78 30 -16 62 -15 -52 -78 -5 21 -45 -37 -39 1 73 -1 -20 -42 62 -79 -48 1 62 69 54 -21 -19 7 30 9 7 98 2 -5 47 -37 -19 8 6 -38 33 14 -16 44 42 70 -24 -14 -65 52 -12 114 48 -30 -7 42 -44 43 -13 -61 -111 -31 21 -4 -34 43 22 -36 100 110 10 1 -5 -63 -128 -14 125 18 -12 11 -119 41 5 -98 -25 23 -46 -112 108 4 49 59 127 -61 2 92 15 127 64 10 8 -2 -18 46 58 36 42 76 -24 -78 -80 123 68 1 -10 19 -89 114 104 65 16 44 -3 1 -47 3 101 4 -101 -1 37 -3 8 -40 81 9 7 -8 97 18 66 -45 -42 -63 6 -116 17 -8 -62 72 7 -5 -11 85 -32 35 -92 53 -53 -52 40 60 -60 -70 23 -58 -27 30 -29 -50 63 -21 -68 39 15 4 51 63 -69 29 23 14 -7 -61 -69 56 -27 3 72 -19 17 -112 11 -11 -1 -26 -23 -4 6 -47 -9 1 24 48 -36 0 11 -55 -6 50 55 80 -33 -18 19 -26 -6 27 46 96 -99 -6 20 18 5 114 25 57 38 42 -12 109 -57 -81 24 -44 66 107 -35 59 42 53 -17 -19 9 23 72 37 20 52 -126 -49 55 22 6 18 31 41 -1 -17 43 -27 -16 -44 2 20 9 -51 66 16 -119 -51 -49 -4 -63 -49 11 -44 -25 -21 -12 35 -44 126 -30 -87 9 61 65 -4 -21 -16 56 35 -10 -77 29 -21 12 -49 -40 -12 -11 -29 79 15 82 -104 4 51 -42 -16 35 54 -100 -128 48 -126 -72 6 47 -62 76 -16 24 -35 -39 44 -56 -119 -64 3 11 88 -26 14 2 52 117 -127 -126 2 50 -64 21 -3 116 68 53 23 -53 -26 59 8 -113 24 39 12 19 46 -45 -62 -85 -36 -78 -38 -28 3 7 51 -54 21 -19 -21 15 -51 -20 0 18 -76 -86 41 37 52 -87 -103 7 -20 -13 -32 14 31 4 -111 -70 37 96 9 63 44 4 -26 67 -36 28 -95 89 41 -19 5 -27 20 24 16 83 -32 5 74 60 -49 115 34 28 -93 33 -58 73 -60 68 85 -20 83 -18 7 55 -2 -24 50 53 -32 -35 7 92 35 42 -13 6 61 71 -55 32 50 -59 -7 -7 -21 -49 -104 11 74 1 12 -55 12 -14 54 122 5 -77 15 14 -99 7 9 -78 -55 -24 -28 75 15 48 -2 -15 -107 -5 10 41 -39 -121 -14 54 57 -66 -8 -21 -55 -23 -54 -93 26 33 55 -11 -97 -20 -7 -72 -71 -62 55 -20 -61 -30 -2 -37 -44 50 -30 3 44 6 35 -16 -120 47 19 -12 -61 -9 66 -2 -11 -4 51 16 34 -40 73 37 -70 -88 -28 -94 59 78 35 -37 72 -45 25 33 -4 84 -7 40 -58 127 -8 9 9 -103 -84 42 -34 -13 32 117 41 9 -8 -4 -10 -54 6 115 29 13 -65 -41 23 -3 -15 -30 -25 21 -79 -3 -51 -35 -20 -86 25 58 73 -66 -15 69 -31 -45 12 76 -3 -72 -79 10 -24 -81 -13 -30 -30 -23 -54 44 -19 38 -13 -67 -75 124 -50 17 -16 46 39 -17 -71 -37 22 -53 5 -31 52 -123 25 -119 -31 -61 26 -8 16 5 -47 2 -67 -40 22 -46 12 126 -126 -51 -57 14 -21 -38 18 -86 2 -127 -33 30 0 -123 -66 -118 -97 -87 102 -39 -39 -45 21 99 -84 36 30 35 -41 -39 -3 -56 -88 -127 18 -32 -110 47 -97 -89 12 -125 93 39 19 -35 49 25 17 7 -52 -5 -49 33 -6 -17 75 -2 76 -23 97 -4 -57 -110 -80 -25 -78 11 -8 -43 127 25 46 65 -32 -8 -79 -40 12 28 -50 -118 36 -53 83 -71 -2 19 35 34 -3 -5 -74 -57 -77 10 -39 19 30 24 2 -51 86 39 7 35 1 -53 6 35 -5 1 -57 -127 -51 -14 29 1 14 -68 44 -43 4 43 48 -63 -29 6 23 -86 50 -90 32 -30 17 -17 -41 109 15 4 43 4 -127 -13 59 -57 -6 -43 127 16 98 11 6 -28 -24 -40 -21 -4 -15 28 71 -14 -36 4 -49 -39 12 4 69 50 21 -39 -1 31 9 -37 16 22 -7 -80 13 26 78 56 104 5 113 33 4 -127 25 16 127 -55 -41 -13 1 -38 -52 -52 -18 20 -83 -33 67 54 35 18 22 27 -32 -34 44 127 6 5 -76 -31 -2 8 115 43 -44 -1 -77 -28 56 3 7 -69 44 -76 40 18 44 47 68 -57 -2 87 39 -35 33 66 0 -1 35 51 -63 -17 25 29 4 -1 65 84 68 55 23 54 36 14 -18 68 -3 -14 -57 -9 66 6 78 42 52 -113 61 28 -108 56 -111 10 4 -57 15 15 10 28 -76 -28 14 23 13 -7 -7 -79 -27 -36 14 -63 13 -1 57 -54 63 1 0 2 18 -42 -44 -106 -5 -63 -9 -6 -97 -15 -18 -52 126 -67 46 58 -37 126 31 8 36 -119 -20 -80 12 -5 4 24 -18 -30 -17 62 -11 74 69 25 -23 -56 35 12 -1 98 -7 -52 -60 -1 36 20 -2 32 -23 30 20 -4 -74 71 -21 4 -34 -43 -14 -13 -64 44 45 -23 -44 -24 -33 -14 -4 78 30 8 0 -55 50 36 30 -2 24 38 -12 66 64 14 -13 -20 -8 -57 -6 -61 -46 -23 32 -100 7 -76 40 -31 -98 50 45 -47 9 2 14 -128 66 11 8 -79 37 -27 -34 36 21 0 -97 -54 -50 10 -81 79 36 25 121 -67 32 -26 26 69 -5 14 -19 12 -57 8 6 -24 -12 50 5 -5 -65 -6 -17 -42 5 -95 -24 -120 49 41 94 16 44 -12 -101 51 -36 33 -81 -1 50 -44 9 51 21 54 91 -108 11 29 24 -3 -72 7 20 -14 -62 40 29 88 -35 -4 -15 13 36 29 87 -25 -55 6 8 -49 86 9 -18 -23 -17 31 42 -54 -62 45 -7 -31 19 -26 -32 -32 -105 25 -39 34 35 -52 -69 14 -32 41 44 -14 23 -7 -45 -52 31 -54 -13 -18 -9 3 10 48 -1 52 -1 70 -41 14 -97 -20 -20 93 -24 9 -47 35 40 56 24 -20 12 5 -29 46 20 -9 68 20 29 97 56 0 -31 -40 -11 -27 -34 -25 38 57 -9 -9 -47 10 74 29 15 28 82 -52 94 -5 -39 -37 -51 111 -125 9 -10 -116 24 -4 -16 13 116 -28 115 21 -16 18 -81 65 -38 30 35 -39 19 6 35 123 -11 -16 -15 -31 -75 68 16 -16 -14 -51 -26 -39 -6 29 -6 124 -29 -128 -37 73 -51 -2 -60 113 -11 -1 86 -62 -57 -68 85 -16 14 4 22 -26 -10 -36 67 -9 -5 71 -79 -29 35 -8 -92 97 31 2 -5 -20 21 -5 51 101 -1 88 26 -44 -16 -14 -69 93 43 33 40 -11 23 23 -52 -40 99 -95 30 31 -16 -42 -7 102 -43 -88 12 -20 -4 21 -43 38 -25 56 37 -60 -61 46 -61 -23 -32 17 88 -47 -23 -98 1 95 10 -10 -29 -3 28 -12 55 25 16 -81 -98 -76 2 -11 20 35 -63 19 -50 -14 -47 -127 -82 -61 -27 -35 -13 -15 108 -72 14 22 -49 -95 79 -61 -8 -27 -7 5 41 -67 30 -14 44 102 61 -13 -1 0 41 58 43 -16 4 21 -56 28 127 52 41 -88 51 46 25 38 27 50 -45 -7 -4 -54 -44 17 18 -19 -24 -39 67 -64 -22 -66 24 -53 -69 -26 -23 111 -69 2 71 44 32 -48 -31 123 36 11 66 -127 -42 15 77 57 18 -89 58 -2 -6 -128 -26 15 -53 -4 -23 -40 -41 -47 -32 -17 -17 -89 17 0 -90 2 -10 -5 -32 -1 -115 -55 -42 -5 18 -24 22 -1 1 -56 2 -40 75 34 38 -31 0 -39 -50 -54 -41 67 24 -36 -73 41 22 56 9 -2 125 74 4 -26 -33 19 -116 -52 -8 13 125 41 44 22 26 -36 48 -81 104 -9 -37 -81 38 -50 79 -36 68 98 1 -72 -47 11 10 -96 54 5 24 -10 11 -34 -27 45 -10 29 34 70 -97 23 -39 -15 17 -20 14 35 58 71 54 21 49 -37 82 -32 110 -92 -1 -18 29 -59 -1 16 -18 -5 2 73 -57 -43 14 74 40 -89 93 -5 -105 23 20 15 107 -58 -20 120 3 -13 -34 37 -23 -8 -37 9 -40 57 -11 -127 11 -98 57 13 -68 -108 54 -24 -3 59 52 -11 -33 12 19 -33 -16 -86 -24 19 46 -38 18 -101 -44 50 50 18 12 51 -40 -35 -11 13 -70 53 22 -33 -33 -7 -42 -5 -20 -42 -33 -19 8 126 -21 20 13 5 126 -6 18 -53 -12 92 -5 -126 30 -43 40 -34 20 39 20 8 -74 -12 0 -35 21 13 39 111 55 -55 13 -23 25 -19 -44 -95 -30 -21 -73 -9 -34 -89 -12 34 -40 -85 -1 -18 27 -41 -44 -12 -48 6 60 75 79 -4 1 -43 -22 21 64 -3 8 -16 -22 -66 -1 -90 11 59 -28 -18 -76 -56 16 -15 -65 -34 2 49 -2 -24 39 7 20 19 22 70 22 -55 -39 -28 44 -75 18 41 15 21 -69 46 -5 49 48 67 -14 13 73 -20 -29 23 16 28 41 29 19 -89 35 -11 -30 61 -78 -94 -18 13 41 99 -13 34 29 -22 -9 -117 50 10 55 40 8 -8 -1 64 89 66 -40 20 -55 49 66 9 -42 69 -9 114 -46 -40 -4 -46 90 9 -4 4 -38 -25 -18 -35 15 -2 -8 4 17 -58 -27 27 54 -26 22 -6 -57 26 -36 -18 -21 26 -54 18 0 1 -21 -38 -30 -62 4 12 -37 60 -11 -9 25 -1 -126 -33 -19 -1 8 -86 -13 41 -8 -59 -87 73 41 42 -47 -22 -55 -73 -122 31 37 57 -83 -18 125 21 -70 -11 24 -78 67 -117 -44 95 -19 -28 5 56 1 2 14 -58 -68 -35 -7 6 53 -42 -25 9 20 -9 -7 -57 -30 -16 27 25 -79 35 22 4 -41 -86 5 0 40 -125 23 25 10 -71 44 -13 26 36 -23 125 -81 -67 -9 -25 33 -19 -36 46 31 -40 -14 -2 21 -41 7 3 -55 21 25 -11 -36 -116 50 54 109 41 79 -30 20 28 29 -121 92 -4 -61 -4 30 20 18 38 -47 -10 21 99 87 -1 -9 -67 85 -5 111 127 -31 13 -25 -33 -97 40 13 -79 -79 -23 -60 -88 -73 14 4 -26 103 74 48 127 31 -29 -13 -8 55 6 13 17 9 9 72 -55 -11 24 -18 48 89 30 24 41 -37 8 6 13 -51 -61 -46 88 52 12 -11 -15 -22 19 33 24 -118 -33 37 -2 -11 26 -37 19 56 7 61 -50 64 -48 76 1 -35 46 -80 31 15 -75 -25 16 46 22 -55 48 -73 40 -18 -47 -8 3 -13 -56 -20 -8 17 27 11 -15 -27 -36 -6 -51 48 1 58 43 13 -29 47 24 25 -9 -59 -15 31 30 -93 39 20 -14 -11 -29 -23 -56 50 2 58 28 -14 41 25 -32 52 35 -9 36 -60 7 40 -54 -69 87 -41 11 21 -93 43 -4 5 35 -6 -37 31 -89 -46 -32 -12 -7 -40 7 71 -58 -18 -22 -31 -10 24 47 -83 67 -15 72 -45 50 41 48 -65 25 14 -100 9 -55 -26 -5 -51 -1 8 -29 29 -17 -23 8 22 50 -14 -47 44 18 31 16 -1 1 42 -69 42 -55 92 -41 50 88 101 -30 36 51 -5 -15 12 -5 -18 -74 -91 -53 67 3 0 26 -35 8 55 -128 -71 -16 44 16 69 -49 37 24 -65 20 27 -88 -10 -4 -15 -18 23 -47 34 26 56 -12 -53 30 -41 -35 -32 -13 4 16 64 83 5 24 -41 -56 -22 -52 59 -67 41 -55 60 20 -50 18 -72 -121 51 80 33 123 -4 64 -12 -22 -39 45 32 -10 -25 32 -53 -67 101 -58 3 37 -18 81 33 11 60 -7 72 -1 -79 -113 -25 -50 42 -4 10 8 -70 -65 19 7 -46 10 37 30 -56 -97 38 -18 -35 -34 53 -65 -35 -43 -35 -40 -37 122 -14 46 -16 -2 -4 -18 -82 12 44 6 12 78 -6 28 -33 6 11 6 65 67 16 6 115 3 -59 20 -4 -67 46 37 -4 127 -46 -36 54 -1 6 12 -3 8 51 -51 -56 -47 -24 -6 -23 -5 -5 -19 -66 3 63 -5 52 -47 18 -40 21 -29 48 -1 -69 -102 3 -33 -3 93 -62 11 11 -19 -98 -41 60 100 47 -14 -39 20 22 -60 19 -20 -69 -20 8 12 -8 -44 7 -29 -98 -16 42 21 35 9 -17 11 48 -22 -91 -17 -72 -92 7 -70 -46 10 41 37 -17 -3 -53 63 -45 -2 -101 38 17 75 -35 -11 97 -51 30 15 8 -67 -21 84 74 51 13 -8 36 -40 21 -63 -33 101 -85 -60 -59 -32 71 38 -37 37 -44 -111 63 -95 31 94 -61 -45 -48 -36 57 -86 -10 46 -47 -13 -56 -11 30 -18 52 -20 53 79 3 57 -12 0 -54 49 54 -18 105 -2 20 9 -9 8 -81 19 -18 -75 -2 29 118 -13 7 -1 45 14 -81 18 30 -95 -63 -19 4 -31 78 78 43 -69 57 66 31 68 8 -75 -18 -35 -12 0 -38 64 -1 -11 -30 -15 -23 -14 57 -62 -17 -43 -79 -128 33 18 4 13 -53 9 -39 55 -57 51 -22 43 29 -12 -53 -8 -9 -47 27 31 -5 13 53 -6 38 -6 -31 -107 17 -17 -56 2 34 -14 59 31 -10 27 -23 -51 8 4 -28 6 13 107 33 -45 71 -1 -18 -19 14 15 125 -46 -21 44 100 -18 -102 -14 -36 1 49 -29 -40 66 -77 -20 -56 -37 -30 -39 -37 81 -14 18 -73 -66 49 -35 23 -38 53 2 -49 -68 33 -116 -61 -79 -39 -39 37 -55 3 -35 20 74 -6 -71 -27 -18 -15 -50 -8 15 -72 12 81 -24 82 -12 -11 -15 -63 -28 71 -44 -57 14 88 5 -6 78 12 -35 -2 74 16 -3 -18 64 -16 4 6 -42 16 -43 -1 -23 36 48 -31 -28 17 -18 41 -45 88 -46 -35 -61 -85 -68 -45 -13 30 -10 -103 -58 41 -13 -19 -10 -11 -23 52 10 -23 19 -25 -72 12 44 51 -124 1 -9 -68 64 40 -41 -19 19 -7 48 48 -83 -80 67 60 -56 -22 -9 -2 2 -68 -18 19 -47 28 -44 57 53 -49 -27 -54 -77 67 39 2 -37 36 -17 6 6 41 -89 51 -19 -36 21 -83 -8 1 11 -19 -31 -15 -29 8 -59 -57 7 -21 -18 50 73 97 -19 -41 2 -20 -9 -23 -90 85 -72 -14 -29 31 67 82 62 -75 -48 85 81 12 -29 56 -11 -58 -85 123 109 123 -77 120 23 38 -30 98 -29 -78 -11 20 -2 -121 -45 -18 15 -16 18 31 3 5 -38 62 -10 5 29 -28 -62 36 37 120 -55 33 -12 4 19 67 60 23 13 14 10 -70 23 15 37 -51 67 -50 -93 -28 -93 105 24 -71 3 -22 23 -70 -29 -69 77 31 7 -21 -37 -114 -52 -109 102 -32 -29 -3 57 -46 67 -24 65 -28 -6 28 -13 -68 47 15 -14 -8 -60 21 12 -21 -78 56 -25 -87 37 44 19 -47 19 4 -71
-2 86 -18 -32 -14 2 93 -53 -75 57 65 7 -1 19 -124 -9 -1 0 19 -25 2 -67 -31 -21 -5 35 34 10 82 -29 -30 -78 7 52 -6 63 92 58 42 32 43 -28 25 -55 71 -27 15 -27 59 43 -6 41 -3 -34 -20 -15 -14 24 -46 -16 12 34 8 11 -26 46 -30 -18 9 -24 -46 0 50 15 -9 -2 14 25 -26 -21 9 -68 19 -22 -16 -9 -10 -1 -14 40 -52 1 5 -8 49 63 15 -37 -26 38 1 -11 -12 78 -1 12 -23 -59 -68 13 -15 -34 -28 64 32 -8 -7 20 -22 19 31 -69 -4 3 19 15 20 21 -17 -27 -8 12 10 -11 2 -2 6 46 -10 48 -37 53 -1 36
114 96 0
61 -72 -112 20 -47 54 30 45 -13 -16 -5 28 4 -32 30 -82 127 16 -15 -7 -2 76 -16 99 22 43 -34 77 40 75 3 42 74 2 51 -45 -16 37 -13 -58 52 7 24 55 87 -56 20 96 26 -59 26 -9 24 18 -32 -6 -21 -29 47 -11 31 35 90 4 -55 21 34 7 -103 37 35 93 -59 48 28 93 -7 27 3 94 -29 86 -5 3 -14 1 61 58 70 55 -20 68 23 -65 40 55 27 7 -14 22 -8 7 -16 5 -39 -42 -71 12 20 -19 -19 -111 -67 -65 4 -11 -34 32 -7 2 -19 29 15 40 75 -12 -49 23 -20 32 50 2 12 66 17 16 -30 1 -96 15 68 13 29 -3 25 42 -4 38 -15 -47 29 -26 34 -12 6 8 60 -79 -51 68 14 -12 33 49 -18 -3 -90 -39 40 -6 56 12 15 34 -8 -49 -14 -36 5 16 -19 2 28 -44 -4 -14 11 -46 10 16 -7 -127 5 30 23 -61 -18 -7 -12 -19 -48 14 55 6 -19 -11 4 4 -18 -17 11 46 25 -22 2 9 37 0 -60 -48 -85 26 -23 -15 33 -52 -20 -13 1 33 -41 -55 -4 -36 20 -54 8 36 -16 -4 11 54 24 -17 -27 -4 1 14 -38 13 -16 12 -5 12 9 -28 34 -23 21 -18 -33 7 9 100 -32 -36 21 -8 -40 3 -2 -6 -12 -27 -24 -15 -49 6 -6 -24 13 45 2 -77 -21 -22 -28 -5 0 1 26 -12 -2 44 0 -13 36 -3 10 -21 61 11 -5 40 3 30 -25 -20 1 -33 55 16 41 -35 9 -12 19 31 -7 -31 47 -12 35 -11 6 -18 -46 2 33 20 14 -28 30 -33 -10 31 -20 35 -15 40 27 31 23 31 44 19 -59 50 30 17 57 -20 46 -66 26 3 -27 -13 69 47 18 -36 -13 -8 -24 -3 -8 28 -24 77 -52 22 23 0 -18 5 -18 0 -21 1 18 9 -7 -29 -26 -7 11 5 20 -58 -47 64 -5 -28 -11 -26 12 -24 28 -1 30 -5 -33 -12 -12 1 -42 -31 -3 9 7 22 -33 36 16 27 -1 1 -28 27 9 36 -77 6 -15 -53 -23 4 -13 -27 -36 28 6 -4 -23 -26 22 24 -20 -34 -18 22 -19 14 12 -1 -44 -52 -12 1 -1 31 61 -7 7 -41 -7 46 -2 15 -15 -3 17 5 9 35 3 19 -25 -51 -37 -6 35 -13 -16 3 -38 3 -20 19 53 -19 -3 30 -31 18 -1 17 -12 -1 -53 -25 16 19 -2 15 -17 6 10 8 -13 5 -16 9 40 -24 -7 -3 -18 15 -13 9 4 12 -13 16 -9 6 9 -4 -30 12 3 32 15 -15 -5 3 -19 1 35 0 -24 -32 17 -25 10 -7 -2 9 -4 -16 -3 7 15 7 -35 -9 19 -6 -10 -28 -16 -19 10 19 14 -6 8 -26 5 21 15 27 7 -16 4 7 -1 -7 9 15 -5 3 -8 8 -3 1 -46 58 28 24 -22 17 -21 23 -13 -81 7 8 -21 -28 32 -15 -91 16 14 11 43 -12 6 -31 -20 9 -42 1 2 6 -17 31 -7 36 20 22 -34 14 -18 16 32 -1 -6 -19 27 19 -59 -10 -26 -35 24 20 19 12 -1 -23 1 -11 -30 -24 0 8 -9 22 17 8 -33 45 -39 -9 -5 49 -36 -20 22 -20 26 -17 -65 -37 -13 67 28 23 18 -18 15 -15 -6 -3 5 32 -33 -6 -17 -27 40 -41 40 -8 1 -8 -17 8 1 0 7 -25 -7 -8 14 16 -8 18 15 8 -36 13 -6 -37 -3 13 -11 -16 4 14 13 -33 9 -7 -1 -52 35 -15 -27 6 -16 17 -52 17 21 2 -10 -43 36 3 8 -33 -17 32 -35 0 -8 17 -31 35 -37 65 2 7 -10 4 6 -32 -15 -6 -19 -8 -39 -47 -48 6 20 -35 -4 -18 -11 39 -4 -24 30 -38 8 -31 -8 31 -20 -36 -16 8 -12 25 31 -59 -6 2 -13 -33 -8 3 36 -21 8 -19 37 4 -25 19 0 -17 0 11 -12 -13 -17 -8 -3 28 2 17 -2 -40 12 -7 15 3 -4 -5 -7 7 10 48 9 7 2 -3 -18 -1 20 -21 14 -15 -14 29 -5 21 -19 1 23 0 19 -41 -20 2 -3 18 10 -21 -24 -7 -14 -8 -22 22 8 37 -3 21 6 17 17 24 -5 14 14 -11 26 35 -37 -1 -3 14 26 -12 10 -10 1 -6 -18 -56 12 0 -24 2 -50 11 30 -100 -6 36 61 24 -21 31 -39 -20 6 -42 17 37 27 2 -32 -34 -1 21 10 20 -39 18 25 2 29 -1 34 -14 38 -4 -37 -69 3 15 20 -4 9 20 13 -14 -5 19 -29 -8 -15 -20 19 -58 1 4 -19 -28 -27 -22 12 11 11 -49 -17 34 -22 -31 -1 25 38 -1 17 -39 -12 22 -29 11 -30 -30 -58 36 -28 -6 17 -32 34 6 -11 -2 -17 -11 10 31 -26 15 -9 -6 -31 -45 12 15 16 -29 54 -14 -13 30 -1 -9 13 -10 25 -4 35 -32 8 -19 20 15 -12 22 19 -17 -6 19 -27 -19 -18 -6 -22 -28 8 -18 33 -3 9 21 12 -6 -17 40 -3 18 31 -17 22 65 46 13 4 -8 -65 4 33 -10 -29 30 34 -29 33 3 -32 -23 32 -23 -7 4 12 6 -27 9 3 22 37 45 -22 -35 7 -68 25 29 -7 -5 -7 6 23 -30 -22 -10 -19 3 21 45 -7 2 -17 -3 18 -10 30 23 -16 27 1 9 -4 20 27 6 35 36 -49 21 -31 -11 -23 27 30 2 -6 3 -17 -17 4 -6 -25 -37 3 -30 22 -26 -19 3 -24 13 23 -49 -49 -22 -2 1 14 22 11 3 0 -1 -16 -46 -31 -6 -13 32 19 -6 -4 -43 5 0 35 -23 23 0 -27 14 2 16 -18 9 2 -1 20 15 -30 -26 13 -15 6 -43 -12 21 43 25 5 -5 29 -42 -12 26 6 10 -16 -14 -48 -44 3 -55 32 -42 29 -15 -24 55 -81 -6 63 -5 -78 -12 2 -10 25 -28 -11 -62 -29 33 44 10 42 10 -31 5 8 -5 -41 -44 -18 11 -41 28 68 -37 33 19 -32 -28 -4 -28 26 -61 -59 90 -19 13 -34 23 17 9 -10 14 -4 -47 -10 37 -4 -27 -25 -8 4 80 -25 6 -4 -18 14 4 -35 -14 18 48 -18 -25 3 66 -76 -17 35 67 20 27 -7 23 29 -37 -64 19 9 12 -42 1 -28 12 17 -74 -16 4 -29 43 -32 -9 -32 36 -13 32 -16 -10 39 20 -54 29 -33 -42 -41 -12 25 12 3 -33 8 4 12 34 34 6 1 -7 44 -27 40 46 -35 -5 29 7 6 27 -31 55 -33 -12 9 40 8 10 -59 -8 6 -30 -10 6 -21 -19 -12 -34 26 -1 -26 -31 -7 -10 5 -29 5 52 31 35 -55 26 9 35 3 6 -4 64 25 17 1 -16 -12 32 23 19 -26 -28 -1 15 17 -1 39 8 -21 12 4 -29 1 12 -27 31 32 14 4 3 41 20 -12 -12 24 -25 21 6 -8 15 53 -1 1 -8 -13 21 -6 -2 18 20 16 13 -2 5 -32 -24 46 5 22 -5 9 -24 28 10 62 5 -12 -29 7 25 11 -1 -7 20 0 2 3 36 -14 -6 -4 9 18 -4 -11 -2 5 0 5 18 -2 14 -21 33 -23 23 45 41 -53 30 20 -6 -6 30 32 -12 18 -14 25 -42 14 -110 28 19 -45 -5 -10 -10 2 -37 -4 -23 -5 17 -47 -4 -23 -18 1 -27 11 -13 -16 -28 -19 -27 17 15 -49 59 -45 -29 -34 59 -23 -21 35 -8 42 -27 -31 22 -40 -6 -49 -37 -47 7 21 -29 13 -16 15 -11 11 20 31 -14 6 2 21 -2 48 -30 32 -37 -54 4 18 25 37 -23 8 24 -38 -11 -64 42 -4 -4 -17 -31 14 -14 -32 30 6 28 3 16 -24 0 -19 -7 -5 -15 38 2 -3 -40 -21 -12 -36 6 40 -46 -7 -7 6 30 1 -53 -32 -4 -33 27 -28 -15 13 4 24 0 -8 14 -24 -15 -9 1 32 33 -43 -49 14 -10 6 16 22 -54 -4 11 -35 -13 3 16 -50 10 19 -2 -32 -1 -18 38 -29 -22 16 1 17 -37 -53 -28 14 -27 -11 -20 2 -23 -15 -17 -5 0 -30 -6 -24 35 12 4 -33 16 -8 0 38 -9 -15 36 10 -51 15 6 -49 -7 -12 -17 47 9 -23 -20 -5 5 -3 -20 25 4 23 10 5 24 -6 33 -18 -2 -19 -6 -17 -15 15 -14 -5 14 1 -18 20 -11 -29 11 -3 -23 -12 1 13 -16 29 -22 -17 -4 -34 -18 24 13 33 18 10 -5 -11 12 -3 -25 -27 19 2 20 -10 22 18 2 20 7 9 10 -11 -30 28 5 -8 5 8 -9 -27 2 11 -12 15 17 23 -12 31 -3 15 1 1 15 -76 8 17 -9 16 32 14 10 -19 -8 -125 -48 -32 56 20 -14 72 5 -10 -9 26 -77 -29 35 59 -25 28 59 -50 56 38 -12 17 7 6 -70 6 -12 -58 -43 -10 -38 -64 0 -30 -28 4 -20 32 29 46 17 -59 11 19 44 17 -11 -54 -31 -24 -29 -19 -28 58 35 0 -67 -50 -36 29 -15 -7 -3 1 34 -58 16 53 15 -72 -9 9 -36 -28 12 -19 7 -1 -9 6 -39 21 17 -68 -63 55 19 92 -1 49 -29 -39 40 -19 9 -6 67 2 -5 48 -62 51 -23 -16 25 55 0 -24 5 -41 -11 11 -4 -23 5 -26 -31 -67 -7 15 3 -11 9 -10 -14 16 -15 -37 1 -12 -24 8 -88 26 -71 5 -11 14 -4 -49 16 -11 -28 -8 11 -8 -15 32 -14 19 -48 9 14 12 -20 -34 -8 14 -27 14 50 7 -66 -57 -6 8 4 2 -49 -29 -26 -22 -5 -4 -8 12 -56 24 6 8 -9 -12 9 14 -13 -56 -26 -12 -30 -37 -4 -5 41 24 -32 21 7 8 -1 -2 -1 30 42 20 -10 -4 -29 -28 45 21 18 -32 -12 47 -8 -46 42 18 37 3 -9 19 51 4 -57 19 5 -27 -21 22 -9 -22 22 42 26 27 -7 -14 -12 -57 36 11 -9 45 12 5 -1 -9 30 5 -9 -12 -1 19 2 7 22 8 -19 8 -34 17 15 -14 -42 -23 7 5 -19 11 -10 13 29 -26 -91 21 -31 2 23 12 -28 -33 -1 13 -10 9 28 -21 -13 -30 -49 44 18 -23 32 -3 9 25 35 -43 -9 20 14 -2 -36 -9 28 20 4 -19 56 -22 2 -32 -19 14 -13 17 17 -31 41 -73 -21 14 -4 -37 -13 32 42 10 -35 -32 -41 50 -25 76 56 14 34 54 -47 37 39 -61 -23 -11 25 -39 -55 -14 -9 14 4 -107 53 -57 45 7 19 -27 0 59 -41 -49 -4 65 -60 -14 23 -46 11 46 37 30 21 -2 16 27 47 15 -42 4 27 -7 -29 -19 -15 -69 -45 14 -73 -9 -76 -11 -23 46 -18 -5 49 8 16 -39 5 23 -28 11 0 97 13 61 12 -14 19 99 70 -1 -71 -41 76 54 -14 -8 8 -8 -26 -43 -21 -10 -69 6 -71 -10 14 25 20 -62 -11 -19 -63 -53 -15 -40 26 29 -8 -12 11 -7 -24 -15 68 -25 -68 -4 39 -32 2 -66 4 4 -7 15 57 -18 41 31 -1 8 -6 12 -6 -7 13 5 -16 -15 -3 36 -14 6 27 5 29 10 -14 -8 38 -51 58 -25 25 -28 -2 -40 -20 -5 -26 1 -6 14 0 34 3 15 -3 -10 -44 -31 0 12 6 23 -5 20 9 -27 2 8 -52 2 -11 8 -5 9 1 -3 -5 -4 8 19 2 -4 -13 11 36 -3 39 -13 12 -38 27 37 -17 -2 50 -15 19 2 -11 -10 -38 24 27 25 -44 63 61 -20 35 3 -14 -44 -19 -2 65 -6 -19 90 25 17 -72 -26 20 -37 13 44 -42 -15 10 -67 -27 -38 70 2 -11 39 -12 0 17 -35 -40 7 15 8 -88 -54 -9 39 49 40 -43 9 4 23 -16 8 19 -52 2 -53 43 -19 8 29 -124 -19 -4 -34 -3 32 -31 16 7 58 -32 -19 19 20 -13 -72 -22 -11 64 10 30 84 -49 44 -47 40 38 -18 19 46 -62 12 -8 80 -40 -76 61 -48 4 -38 -22 -34 78 -8 9 -74 19 -45 1 -40 -28 -11 -6 9 -9 51 10 72 -26 -20 82 4 38 -22 12 -42 -19 -27 -28 17 46 -37 -12 5 8 19 34 -27 24 11 14 -64 -11 10 93 -20 41 9 20 2 -5 29 -47 -15 32 -60 18 5 -4 5 -43 -33 -24 0 25 60 -12 -23 -13 -20 -38 -91 27 -1 13 49 91 -2 -54 40 -19 -27 -66 -30 -12 6 1 27 -12 -32 24 -31 6 42 -31 77 -14 -38 54 43 5 32 23 -7 16 0 13 -7 -27 -10 -22 3 -6 -8 5 7 -19 -19 -44 -51 29 2 -21 -16 -17 57 54 -22 -15 -48 -23 -17 24 1 -4 15 -23 -27 4 19 13 -29 28 -36 2 5 4 58 -7 -48 -6 0 12 5 -41 32 36 -25 -23 -2 39 -8 1 -31 -4 -46 -9 30 58 -18 16 -63 35 -14 11 -27 15 -15 16 -21 9 -16 4 -46 -29 10 43 17 -3 17 -17 -12 -38 -2 40 -56 1 21 -21 13 8 2 39 -14 -88 -6 -19 -37 -30 -28 -53 -2 36 -64 27 -8 -11 42 -3 -82 -39 3 -1 46 -49 15 -36 9 44 7 11 -28 25 -36 8 -48 -41 -24 -52 10 -20 -1 4 16 -10 -5 50 -15 22 -17 -7 -66 -11 -63 -32 -60 60 -19 -19 -5 -20 -7 -34 -11 1 -17 0 29 -42 -21 -31 31 61 13 3 17 32 3 27 -13 28 24 8 -46 -7 21 13 -34 -38 11 -27 -4 26 -35 -17 0 -37 -32 14 -3 -1 36 -4 -20 32 25 21 -5 13 12 22 1 0 -44 -22 13 -47 -31 -6 18 -32 -38 16 -7 11 -32 20 9 -2 -17 -7 0 24 2 21 48 -2 -23 -4 -46 -30 -12 -33 -15 -1 -7 -1 13 13 -23 25 35 8 54 15 2 -22 -25 30 9 3 -28 -5 13 -6 -12 -24 18 -25 -3 2 -22 -11 -23 -29 1 -9 -8 4 -21 4 9 -10 -9 26 -12 18 39 9 -25 -27 -5 -11 -1 8 10 -21 -11 -4 5 0 -20 4 -19 -14 24 11 -20 23 -19 9 0 21 32 -1 13 23 21 6 9 -20 22 9 28 16 17 23 6 24 9 -11 -5 11 11 42 -8 12 53 5 -4 19 -21 -14 6 -1 1 9 -3 -1 -11 8 0 -6 -9 3 -38 49 -5 7 -14 5 -12 -3 22 -32 11 -4 10 13 7 -5 -7 -8 -21 -28 7 -4 -20 27 7 -11 16 -19 -3 35 30 -3 2 -19 -1 16 12 -57 -24 -31 19 -12 36 -10 -4 -9 23 4 3 0 8 21 14 -35 -32 33 -21 6 -21 -34 33 -10 6 29 1 1 -5 -3 -6 4 -27 63 -10 6 26 9 14 -21 0 14 17 -5 -4 16 -23 -15 -21 21 -16 7 -12 13 9 39 -31 7 40 0 -9 -5 9 -29 -1 16 33 21 28 8 15 44 6 -12 -58 7 -9 29 -28 -27 -5 12 34 -1 24 37 -7 -8 -17 -6 1 -3 -12 -14 -19 7 5 27 -3 -1 35 35 -19 1 -11 13 5 23 13 13 -15 -9 0 16 2 -14 -5 12 -1 -46 10 27 43 20 -43 0 8 23 3 49 24 -10 -38 14 6 -11 -6 -32 -49 10 -20 25 -12 14 7 -6 17 33 24 32 -47 -32 -13 -9 9 -11 -15 -7 1 5 30 5 15 -30 -21 9 9 7 5 19 15 -10 -13 3 -2 8 6 -40 -17 -15 -16 -27 2 -18 27 30 17 -13 -7 -30 -28 -11 9 -20 -5 9 36 7 18 -6 10 14 22 0 -9 45 -9 -18 34 -13 -17 18 0 5 2 -28 -1 11 1 6 25 18 24 5 3 -10 -19 -11 -6 8 16 15 9 23 -7 16 -15 12 12 3 -4 9 8 -10 10 1 5 14 -2 -14 -8 47 16 26 -4 -27 -2 -16 -16 10 -15 -42 9 24 -20 -15 3 4 -2 33 1 -9 -34 -11 -5 -38 37 83 25 5 -23 -4 44 -22 33 -23 -24 124 -24 -21 -46 23 11 0 -5 -8 -49 3 20 15 -1 66 77 -19 11 -42 26 10 -24 44 13 10 13 -5 -47 -36 -19 0 14 -2 11 -31 1 -14 2 -31 40 -22 -46 11 -37 16 -7 -32 -28 -22 -14 -17 25 -33 28 81 -50 -35 -24 24 -18 -43 14 46 38 25 -54 8 -31 46 -11 19 65 15 -10 26 37 39 22 -11 -27 42 38 -31 25 -9 -15 13 16 4 33 13 71 24 3 20 39 23 -23 -3 36 5 -43 6 56 16 -27 24 42 2 1 -8 1 -23 -10 30 14 25 -7 34 -31 -21 -10 -39 15 32 86 71 -8 34 11 24 -9 12 31 81 32 -9 12 62 -10 -4 -5 -29 15 -10 -11 -42 52 12 -13 -10 15 -62 12 34 49 -14 40 14 21 -58 20 -17 17 -4 14 -20 33 -16 7 -31 -1 -14 -45 33 7 -16 -3 -27 12 10 30 42 -9 70 5 -14 19 21 -16 7 11 28 12 17 29 15 -26 16 8 -14 -14 45 -14 3 20 -12 34 -4 24 3 -24 -12 25 14 -1 35 -2 -5 -13 -7 -10 10 -28 26 -37 18 16 -18 3 10 -14 -16 14 -5 5 -8 13 -12 15 -1 -4 -7 -1 -12 1 -39 8 12 -3 -11 12 10 17 10 17 -30 -39 -25 15 -7 5 7 -8 -8 7 -6 -10 -3 -21 3 -16 21 -3 24 -23 11 29 34 -67 -39 -46 0 38 24 13 25 21 55 -2 -8 44 -34 -31 -43 -14 -37 19 42 10 -22 37 35 -26 -25 -31 75 21 32 -9 39 -34 -15 -47 -35 -39 -89 -1 -33 -47 2 31 -6 15 46 19 -96 22 -11 14 -20 -4 12 13 35 26 5 -27 28 43 24 -41 5 50 -4 -52 66 26 38 -39 22 -11 70 28 -3 -38 36 -49 -7 17 19 53 56 -10 80 13 -41 2 62 -24 -10 -17 -59 10 -29 -6 -26 10 -36 23 -9 -58 33 -24 -8 -18 -5 -62 -10 -35 8 45 -7 -34 -7 16 7 -17 16 14 35 -7 -26 1 -32 -21 -22 9 18 -1 11 -12 -45 -28 0 -7 4 59 -10 7 23 -40 -20 -41 32 14 -35 47 -13 0 -23 -18 12 23 -76 -24 52 0 29 -10 -24 7 23 -26 -48 -3 7 23 -1 -1 -15 -40 -15 -15 -3 -91 21 11 27 -3 -12 7 -67 -13 44 25 17 -13 -16 45 -1 2 1 -2 13 -2 12 1 -9 4 6 -9 -42 -24 5 -29 14 19 31 9 0 26 8 23 12 7 -13 -19 28 -13 19 -25 -12 -29 -20 -8 -11 -9 -14 11 3 12 12 -26 0 19 2 6 -23 26 27 12 -12 7 -32 11 16 13 12 6 -7 -38 5 21 11 -2 -3 10 22 -6 1 18 -4 4 -6 38 36 -1 -32 -7 16 32 -8 15 17 -13 42 7 -23 -30 15 19 -31 0 23 9 2 64 -67 -25 6 12 7 100 -23 -30 24 -6 -58 12 -5 -48 20 13 74 39 15 33 -87 -92 -35 23 8 -94 -6 -17 29 32 -14 -22 61 54 -21 18 -8 -44 6 8 7 -43 -41 5 4 -22 2 -26 -37 -27 -33 24 5 14 10 48 24 -34 26 -3 -10 3 -60 21 0 -4 -57 -11 16 21 15 -49 9 28 -2 -15 -103 29 -27 31 23 81 34 -51 -102 -50 49 -23 -14 -8 -17 -39 2 36 -68 -36 30 52 31 25 -49 27 25 45 14 42 11 -21 23 43 22 -1 38 43 -48 -42 -26 -12 7 -18 -19 46 -15 -5 18 48 -6 -46 31 3 -9 -56 2 25 -27 60 -24 -23 -23 10 -12 1 -15 -37 31 12 2 37 -43 9 -36 30 -14 18 15 -6 -42 16 52 30 12 51 6 4 15 -22 -17 -7 31 -40 -64 43 24 8 -22 46 -48 -35 -10 19 -38 -39 2 -55 -4 -31 6 13 59 14 -42 31 -22 -3 25 1 -16 17 -1 -16 0 10 11 -2 -36 20 -4 0 -21 22 -5 3 -6 -6 -3 25 2 -26 -24 0 1 -25 30 -4 -34 17 32 -16 -17 -8 -15 26 -29 5 -20 -38 15 38 -8 -5 4 15 5 8 -21 36 6 0 -19 13 -36 18 32 -44 1 -24 -19 12 -19 -16 -79 -15 3 11 -26 18 -4 14 -6 12 6 0 8 8 4 6 -1 1 -44 -6 13 -45 20 5 -47 15 -2 55 25 34 15 27 4 76 12 13 79 -74 -1 -10 51 31 59 -1 44 -8 -9 34 76 64 -12 35 63 48 25 -14 68 14 25 -49 22 29 56 3 51 24 -59 -12 58 0 -2 41 -77 16 -41 25 -7 40 44 -32 49 13 20 -27 48 22 47 31 10 -41 -28 -41 32 31 63 3 63 13 -2 29 4 -66 17 -15 36 59 43 77 19 38 -54 48 -11 74 -27 89 -13 -6 1 -3 -84 46 -48 18 -11 10 19 1 -34 -7 -50 53 -39 50 -15 -70 14 -14 -25 93 43 17 32 -13 -26 -20 46 -12 -18 10 -42 20 10 -33 -26 0 -11 9 18 -1 -25 83 0 16 14 40 -37 -8 13 -4 9 -39 -103 23 -36 26 63 -2 40 -7 -36 16 -34 65 28 -23 23 35 29 14 42 87 41 1 28 -46 46 -4 33 -26 -43 -5 -50 -16 63 -3 24 -3 9 -31 53 -54 -91 25 -5 -19 -12 -11 -30 16 -8 12 11 -24 -32 23 -1 -15 34 -9 8 -10 51 21 -29 30 -33 4 -10 15 38 -57 10 51 2 -40 13 -25 -7 3 -1 -13 -21 8 15 -34 -10 -28 23 -33 26 -20 0 14 10 -13 12 -10 1 3 21 -19 15 -16 6 -40 8 -36 17 15 15 -1 -7 5 -19 -15 32 -3 22 17 -20 32 2 -15 -11 -32 -3 17 -4 5 -7 4 -3 -29 7 26 31 -15 -31 -7 -32 33 29 -4 -15 -69 -45 26 -29 -11 3 -4 4 32 -38 -16 30 -22 5 16 17 10 32 -9 3 0 7 -8 -19 -6 22 16 11 10 -24 -5 -12 9 -26 0 -31 8 20 50 -19 -4 12 5 20 -13 18 7 -2 19 11 18 21 -20 3 -6 3 -13 40 36 -28 -36 10 23 -1 -4 -22 1 47 17 17 -19 12 4 -9 -24 3 2 31 67 22 22 86 6 -1 -17 6 -40 10 4 -18 2 -3 -17 2 -15 -3 -24 -9 -26 -13 -9 -27 -22 -11 -21 1 -9 16 -2 29 14 36 23 -5 6 -3 -32 -15 47 -11 12 -23 -23 2 21 37 -10 12 3 -14 -3 -15 -2 -15 -37 41 7 11 -27 40 -18 18 7 12 -39 6 -6 11 -1 23 -38 -13 -1 -50 16 21 28 -2 53 -6 5 9 19 24 5 22 36 -4 -35 16 36 -11 -7 21 -8 10 -29 -5 -2 -32 -30 19 3 11 24 -3 -22 -11 14 2 -10 17 20 0 -8 -9 9 13 -13 10 8 -2 19 -3 -2 18 8 0 -30 -5 6 -8 -14 -29 11 -8 8 36 10 -5 9 -7 24 -1 -3 -60 26 8 22 13 -24 -11 -10 -8 24 -6 28 -2 1 -10 25 -15 -8 15 -17 -7 -55 -9 -9 -8 13 32 -15 5 -6 -7 -9 18 -22 13 14 20 24 2 -22 5 -1 -27 13 1 1 7 -6 7 -7 22 -35 4 -8 -20 -4 -22 16 21 18 -11 -79 30 -57 -45 -1 -48 15 -5 35 -41 -32 -22 -34 -19 -29 -40 21 -20 -21 19 35 23 37 -19 1 16 -87 -3 -32 25 -13 -3 5 64 50 99 68 60 17 58 -35 25 -31 84 -47 -5 -17 92 -2 29 -21 -27 43 -19 4 -84 -49 67 -8 20 17 33 -19 -11 35 -64 -3 -13 44 95 -6 -7 45 24 -47 -24 69 6 3 -63 46 -73 81 38 62 -24 23 14 26 -18 62 -6 -37 -3 -57 -34 17 -98 8 -39 -12 -5 -44 90 -40 -40 -44 -10 43 -31 -4 -33 -10 -69 -47 31 -31 -29 -7 5 -52 47 -53 -38 18 -16 -18 -19 33 -1 5 5 43 -82 -3 34 81 13 -55 -28 -29 -65 4 -6 -43 -30 -9 -50 -28 29 23 12 -65 -5 -60 -19 13 -50 11 21 -9 8 8 39 -41 -84 -25 -15 5 -14 -59 4 -93 34 20 19 2 11 -1 16 -51 64 -25 58 11 -41 1 4 -68 -25 -14 -31 -43 29 42 -16 -2 10 -6 39 27 -6 68 -23 -19 38 34 -30 -6 -1 -6 42 15 -50 13 -38 0 43 -38 47 -7 42 -1 56 0 -12 13 -13 -31 -22 7 7 -7 -9 6 0 23 -15 -32 -30 -2 -2 -25 -48 -11 3 35 -20 15 32 -4 4 6 19 -4 8 44 29 1 -10 -44 2 -15 40 -8 -28 1 25 -26 -32 10 -24 -17 -25 2 -10 13 -1 -9 -6 6 -7 21 0 -12 25 -1 20 -22 -63 56 -21 6 -60 28 -24 -12 20 -17 -106 -14 -40 9 -21 29 30 26 -32 -28 -4 -37 26 -4 32 -37 -14 -27 -19 -18 5 29 12 -10 -41 -19 -3 40 -10 18 -48 -37 17 3 13 -19 -68 -3 -55 6 -2 16 -28 49 -47 -21 -29 -14 -20 -29 2 -3 50 8 -19 -13 -18 32 -8 -22 -17 0 36 -12 -20 -28 9 -27 2 34 -11 -3 -24 9 18 -13 23 -11 42 31 -48 -33 -28 -39 20 21 -11 9 -28 16 43 23 4 13 10 6 46 0 11 -40 -14 -35 -39 -8 -21 8 -28 -17 28 -11 27 -10 20 -10 40 -7 -24 1 5 8 -23 4 41 -12 25 22 -11 -26 34 3 -15 -1 -13 19 -2 39 31 10 11 -23 29 -8 -26 -11 4 -9 6 7 -14 -17 2 1 -18 0 -9 -5 36 -10 -1 -23 43 41 -4 -47 -15 0 -28 -41 -28 29 27 -23 20 2 2 -56 -23 -6 -26 -18 4 -23 -2 -35 20 20 1 5 3 26 -10 30 -22 -19 -47 20 -3 38 -6 -4 -11 11 -9 -26 0 0 -15 40 7 21 2 -1 3 -1 -14 -17 -11 21 7 -35 38 1 -1 -9 -18 -28 -21 -14 2 1 24 -7 14 -18 9 7 15 1 -16 18 8 17 -32 1 -14 9 0 2 -34 -3 22 -15 -8 -3 21 9 4 8 -21 14 35 18 -17 28 -8 9 -6 -10 -41 -3 37 26 -32 28 31 -9 17 3 5 13 9 32 35 -22 -32 -43 -29 -23 13 -27 7 -29 0 -34 29 1 1 18 12 -34 -24 30 -8 -28 14 -59 -2 14 -26 -7 61 9 46 35 29 -79 -1 -17 -10 3 -46 -27 13 -12 -33 -22 -20 -36 -23 12 -29 -17 25 -55 8 38 31 -28 -17 -5 -51 -31 -27 37 -25 -14 62 31 29 -15 20 33 16 -7 -49 -6 11 2 -28 15 36 30 15 38 11 -25 12 -69 -42 0 1 -13 5 59 18 2 14 9 -2 14 -29 -1 3 -64 -5 25 -22 -13 -27 0 -2 12 -63 -8 10 -16 -13 -20 -27 12 -12 -4 -3 -25 -36 50 -32 5 16 -23 8 10 5 -17 -4 63 0 35 -19 -7 -33 16 31 -30 -23 -11 16 26 2 14 14 14 -17 -20 -19 51 91 -16 -12 5 -13 -56 12 -16 21 -24 -15 42 20 23 44 -16 -18 7 -21 17 3 22 -29 -10 2 -20 -10 -15 -20 18 22 15 -35 20 5 4 -40 -12 -2 -5 -12 -1 -29 16 6 -6 14 16 -24 13 -16 20 -10 2 9 -14 7 1 5 -1 18 5 -25 -24 2 -13 8 -14 11 14 6 -11 -21 -24 8 -11 -13 -8 5 39 -5 5 -8 -11 -5 34 32 -7 -2 4 -9 15 -26 -6 14 -4 -2 31 -19 3 -9 -4 9 -4 14 -25 -11 15 26 -15 -7 33 -27 10 15 -10 -14 17 -17 -17 13 3 -37 -7 6 -25 66 15 -18 7 15 27 25 48 -25 7 16 19 4 7 -1 -16 -16 47 10 30 -13 15 -7 -24 28 -2 44 -2 -17 -23 5 -19 4 -8 -6 21 5 -17 4 18 -1 -14 -5 18 -13 -5 -41 27 -55 28 45 -2 45 2 17 -23 -9 36 17 0 8 -4 -8 -7 -47 -6 30 -20 -26 12 0 45 -43 56 30 -3 -23 40 0 14 3 -26 9 19 -10 -8 64 -24 -20 -13 30 51 10 4 9 -8 -36 -49 11 15 22 -27 -5 17 14 -27 34 -14 30 -24 15 -2 -29 18 23 8 3 -23 44 14 13 -41 -7 -5 33 8 14 6 16 9 25 -30 -1 -16 -31 -12 5 19 0 17 -7 -18 -16 10 -42 -9 11 -3 -5 -26 -7 -13 13 -23 -11 33 20 16 7 26 -21 0 -23 -5 27 6 -11 6 33 -23 -15 10 33 -15 -14 60 18 23 -24 32 -34 16 -21 18 -24 8 -11 10 7 -22 -24 6 4 22 17 17 25 -11 0 -44 2 -6 -42 8 24 -3 8 -35 13 -13 15 10 -13 5 -26 -36 18 22 1 35 24 10 -3 13 -27 -39 33 9 5 -5 -25 -4 -12 7 -19 8 -7 -7 2 -14 14 -8 -4 -7 21 10 -16 -27 -1 -16 0 -18 10 -4 -22 4 11 -13 7 23 -17 -5 -12 -12 -8 16 33 -21 -13 3 27 11 58 26 0 22 -2 -4 26 -17 33 -2 -9 -22 -10 17 0 -2 39 10 -17 -2 9 -45 17 -36 9 9 20 -1 6 30 -25 54 -1 8 -9 22 14 -1 37 -27 28 -44 -17 26 -7 -14 14 -21 -14 6 -19 -23 -8 0 2 -7 11 -16 18 -23 25 -32 3 -11 14 -19 -52 -42 7 -25 -4 -34 7 -42 -5 4 -14 21 7 -29 17 6 -16 -23 -13 -2 3 16 -9 -29 5 20 52 17 -28 -21 -1 58 -16 -39 -35 9 33 15 2 13 2 -19 -11 -76 -2 25 47 23 45 -23 -6 10 -39 -17 7 32 33 -32 28 -26 32 -16 -15 -8 14 23 -17 2 -15 15 -2 -1 17 -23 -27 4 -29 -37 5 -1 4 -9 -27 -19 22 21 21 -26 5 15 -22 -6 -1 -52 40 -26 13 -2 -22 -47 -21 19 -2 -12 4 6 19 25 -4 -16 32 -31 22 -12 -4 -15 -22 -11 -16 -13 -3 7 32 5 -1 -23 -3 8 -12 -25 20 -28 -19 -31 5 -6 5 -35 5 -23 -1 15 -33 6 7 -23 -22 38 -5 8 -36 -2 1 7 -13 6 -9 19 33 48 -13 2 -6 -4 33 7 -22 -8 36 -40 -2 -37 -14 7 -4 20 10 -8 31 -7 4 32 4 27 4 13 0 13 -23 -23 23 -10 -2 -7 15 32 7 -6 -14 21 -14 25 -26 27 -21 26 -13 21 -6 -9 12 20 -14 3 18 -14 -11 -30 22 -31 -33 -11 33 -14 -17 -17 -12 -7 2 1 21 25 -13 7 15 -7 23 -8 -12 9 -10 -12 -14 35 50 -17 15 -8 -39 9 3 29 0 22 -42 -18 15 14 4 9 -35 40 -46 15 -11 31 52 68 -30 -9 -8 9 -8 16 -2 13 9 71 17 -30 21 -4 17 13 -37 21 7 -18 -17 1 7 -19 -22 36 1 11 33 -24 -8 7 -23 -27 2 18 -13 31 -40 28 12 -38 43 0 75 47 -18 -7 -13 -47 5 -40 -43 16 -2 10 -18 57 9 -22 -1 56 18 38 -13 -19 -30 -8 7 21 19 -6 0 12 1 12 -6 24 -17 6 -25 29 18 -36 6 2 7 14 -12 -14 25 -17 -25 25 11 13 9 43 -24 -27 13 20 -13 -9 54 57 4 -12 14 18 17 -31 3 6 -20 -6 5 -13 -11 -23 30 13 -13 19 -4 8 -8 13 -13 4 -60 5 -30 12 2 4 19 -7 37 -4 -31 46 32 22 63 29 12 -34 0 -19 1 8 -4 -40 -16 28 57 30 -20 32 15 1 15 -4 -5 26 -8 -8 -5 24 -24 11 -8 -22 -10 -34 11 5 0 -41 -1 -4 -3 10 23 -7 -21 -14 11 52 -16 3 -22 41 -10 26 18 -1 24 -14 -25 30 2 3 -11 -11 4 16 15 -15 -20 -1 -15 -5 -19 -44 15 8 40 4 -34 -4 -6 20 19 -3 -5 4 -25 42 9 -12 9 -6 -16 12 -10 -13 -4 7 -10 -29 19 16 -9 -13 3 -16 12 -28 14 11 -4 17 18 -14 32 27 11 16 9 2 -21 -8 -36 0 -26 14 -28 12 -66 19 15 -65 -8 -20 -40 48 14 11 5 -20 74 -21 12 3 7 40 7 -41 7 17 3 -20 -22 6 33 -60 -4 -20 -9 55 1 48 -9 2 -9 -1 -59 -21 21 -30 -17 -14 -1 3 -1 24 -39 -16 -29 -20 31 52 39 0 5 -25 7 35 -7 -12 -54 34 32 46 -38 -37 -12 12 30 0 -47 28 8 18 35 6 18 12 -13 60 -6 -58 41 -9 -19 2 34 -7 7 19 71 57 -21 14 40 3 61 -25 -36 -38 14 4 -36 17 3 -31 9 -34 -10 -1 14 -113 -10 6 10 40 -40 -23 15 7 44 50 37 10 22 -5 -26 -55 0 0 -13 13 5 23 -31 35 -31 -22 -2 -14 18 13 -16 -21 49 9 35 -33 -53 -37 13 -9 -12 -8 20 20 14 -27 23 4 14 -33 -32 -11 10 55 -15 18 25 4 -34 -31 -4 -28 28 -29 -17 -39 -14 5 -11 -5 -3 17 -8 4 25 -4 8 -15 8 33 -33 -6 -42 30 4 14 -4 -5 11 -13 21 -30 9 -39 -15 3 54 12 -32 -10 13 5 4 -14 -23 0 29 -2 -4 -27 -49 8 9 1 -2 -14 -27 -8 3 0 3 10 30 23 22 11 7 7 -19 -17 -12 -43 -4 46 2 7 6 -3 46 -35 40 -12 31 19 -39 -16 -2 -29 -12 9 20 19 5 4 -14 -42 -19 6 38 -43 1 -13 16 -15 8 -43 -12 -33 -71 3 11 -21 -42 35 30 -22 -27 -30 2 -17 55 1 -24 -39 -29 -69 -44 63 -73 -35 -76 -3 -49 -5 13 23 -49 34 55 -1 -63 -35 -15 51 22 -33 -3 -30 -119 8 2 -11 -56 -13 2 -35 -6 5 -36 -29 0 -71 -4 -103 -38 -63 30 21 -44 17 -58 13 -17 93 -125 24 -29 -26 62 -28 39 -26 -14 30 -20 -8 18 -18 65 32 -16 -9 -6 -17 -13 -92 -24 -1 13 3 23 -35 20 2 -35 -2 -16 -23 44 -21 -11 -1 38 -18 25 40 0 27 -19 -66 -27 -57 -18 -11 25 1 -49 -3 -5 -27 -9 19 8 -23 71 -74 13 33 -46 -19 -28 28 46 -4 -5 -37 -72 38 32 -23 -20 -33 36 -55 -30 -7 -53 -12 29 -11 29 65 -30 -31 -40 120 -46 27 11 -21 -77 -3 -27 -24 44 63 4 -17 -32 16 18 -7 26 47 -62 -3 -51 9 -21 -51 35 -23 32 44 -8 1 50 16 20 22 1 17 26 24 56 -4 7 -17 -21 7 -63 7 -12 18 1 -21 17 -5 -19 12 4 17 -21 9 5 22 -20 48 10 -28 14 8 -14 -16 -2 8 -6 23 -15 25 17 -16 0 -35 23 6 -6 -29 -34 -20 -64 3 -31 17 -19 29 8 -4 -2 -7 -17 7 -22 18 31 21 1 -35 4 -19 33 26 -3 -4 -37 7 17 -28 23 -8 -11 -14 -17 37 -32 10 -11 -24 11 -23 36 35 3 14 -51 -23 12 8 22 88 -24 66 -34 46 -39 -38 -23 39 -37 -25 -32 -28 97 -11 18 8 62 -17 49 -13 21 -14 60 28 21 -76 26 46 -32 -26 38 57 20 35 31 23 -8 9 3 -11 -18 0 6 -40 -19 91 56 14 38 82 -16 -14 -3 12 -73 50 11 -8 25 2 13 39 20 -9 26 10 56 64 -5 -17 82 -27 84 -18 26 12 -46 -22 -19 6 0 56 34 9 45 -33 116 28 127 12 -3 44 31 0 -16 -40 4 -60 -11 21 44 37 -24 19 -9 44 1 -9 -13 -8 -12 50 14 24 -19 52 -32 -76 56 -35 -29 -33 -55 19 -29 14 32 -1 8 -10 30 -6 0 123 3 -14 -40 30 37 5 38 0 -2 27 -36 -14 25 -44 -8 112 63 -2 33 -41 -39 7 -53 -9 32 -17 4 17 24 -22 -15 25 62 -16 26 -49 62 21 16 26 67 -6 8 68 -21 30 -9 -26 -18 50 -18 12 -10 -31 36 -11 -7 -2 -7 -29 6 31 -2 -14 12 -69 -7 -8 -15 0 -34 7 2 -31 13 17 21 -5 -19 -59 25 -32 6 -11 -34 -11 -11 -4 -8 9 32 19 18 -13 3 15 -2 13 -23 -13 -31 -7 18 2 -10 -27 20 -114 -1 -8 15 -24 56 4 -19 -14 -32 -24 -28 -3 -7 16 12 -18 0 13 46 3 -15 -12 19 19 31 -7 6 1 -42 -17 -43 11 26 8 -40 -60 -88 1 12 21 2 61 26 5 22 -44 5 39 16 34 4 18 33 43 -32 54 -26 8 51 40 48 -103 42 25 14 -54 -3 58 -1 -66 74 11 10 39 -43 -70 -1 -23 76 -6 -43 16 57 20 20 59 12 5 -6 43 -25 63 -19 -1 -24 88 -56 53 32 22 2 -9 12 -2 52 3 65 -55 32 30 31 -58 -13 5 1 -19 -8 35 12 29 0 9 -27 -32 -2 -21 78 31 6 -9 66 -11 6 -9 -16 73 -1 30 -51 32 -35 -41 8 -48 13 59 -5 49 40 47 -23 3 27 -9 8 -3 -11 24 -23 -45 0 -35 -34 -12 -39 -19 57 -44 21 31 -69 1 28 -30 -70 -18 -8 -13 -28 35 6 27 -21 5 -14 -6 -88 -10 -63 78 22 51 -73 -35 7 42 -17 1 127 -29 -11 55 49 -49 -65 -74 -43 -39 43 -20 11 46 43 21 5 -26 18 14 5 -26 -18 25 29 -12 -31 14 -68 35 69 -38 40 -50 14 47 26 18 -6 -32 -11 31 -27 20 18 27 32 -51 2 22 11 53 14 11 63 -4 31 4 -17 -29 -51 15 15 -3 25 25 12 28 24 -17 21 -26 -18 44 -15 22 0 -15 -4 -32 25 -18 -56 30 -6 30 65 -18 5 -55 -7 -20 12 21 46 -8 -5 -10 -12 -32 -2 12 -22 36 -47 6 -38 40 18 -10 51 -11 -24 -17 9 -21 -13 16 -48 -33 26 51 22 8 -28 7 1 10 1 -19 8 -64 -30 -40 -8 35 40 1 28 -17 -3 39 -76 10 81 -7 2 19 56 16 74 33 45 19 37 -43 14 72 12 19 25 44 42 16 31 85 113 124 34 21 94 25 -11 22 13 28 13 19 34 26 41 45 22 11 28 93 0 -27 -43 -16 22 47 22 -12 51 -11 -9 25 -15 -63 3 42 1 -67 -40 16 27 16 122 30 -67 -56 40 11 125 22 -45 -17 71 -13 4 26 -45 45 -8 41 -3 29 -71 -78 43 -12 74 -36 20 6 -42 -70 15 63 3 -34 127 1 45 31 -30 -10 36 23 -28 -59 18 -24 8 53 53 9 -13 30 119 -55 -36 -17 92 48 21 34 29 20 28 -9 -23 27 2 72 16 -19 -22 23 -30 31 -91 14 -40 12 -41 30 12 7 33 -3 -42 3 37 25 -48 21 29 59 -12 22 109 -13 -51 57 -56 16 54 -40 17 -34 12 47 -21 4 -53 100 0 26 27 42 18 -59 17 -10 14 41 19 -10 -3 -69 10 -4 35 32 60 -21 -20 41 -26 8 -27 8 17 6 -17 13 -26 -32 3 -9 -31 -27 -17 -43 -15 -5 28 29 -11 -67 -26 -42 1 7 -26 43 -16 -29 -26 31 35 -26 103 -14 22 -26 25 -51 28 26 -10 17 -15 -60 15 -13 -5 -3 -7 40 -35 27 0 -21 -13 15 -13 42 -121 -16 -16 15 23 -27 8 21 -3 -51 34 -12 18 -47 -30 29 14 58 39 -32 24 -21 40 61 -2 74 -23 5 -20 13 -80 35 5 -12 -28 -8 -67 1 21 9 110 -92 46 -7 -29 35 103 -16 -11 54 -14 1 -16 -21 12 -35 -80 24 47 -56 -13 23 -14 95 -3 -40 37 -42 52 46 44 -11 25 -12 -3 -79 -75 -5 18 -40 37 39 28 -30 98 41 -18 31 23 -41 52 23 85 -15 40 21 -6 -48 -26 -26 81 10 30 -20 6 66 -19 14 72 42 33 -24 11 8 20 69 55 0 23 -13 10 -5 10 -12 45 -1 42 -10 11 -24 7 7 57 -37 23 35 -16 -43 50 2 61 12 7 -25 32 -13 -7 69 8 -16 41 20 -46 -20 -49 -12 56 15 41 33 25 25 38 -15 71 -17 30 4 -43 -21 -26 -24 -44 -35 -50 32 -3 2 11 5 -1 36 6 12 2 11 -43 -1 30 17 39 41 -26 -23 6 68 -17 22 13 14 -51 26 -24 36 28 0 56 16 0 -15 -16 14 -26 2 -25 -18 -4 -31 -12 -16 5 -42 -27 -40 9 -30 32 40 45 -16 32 40 -22 20 25 -23 16 47 22 -8 30 66 -19 13 13 -34 -32 -6 -4 44 -24 2 20 32 -3 -29 -11 7 -33 77 22 -20 8 6 16 15 -3 -18 17 10 70 -20 -9 -33 -22 -1 13 6 -35 29 -15 8 -19 -36 -30 52 13 39 16 -35 -39 -28 -17 24 55 -8 19 32 5 -5 -1 21 -42 -11 7 24 -94 51 6 23 -13 44 50 -45 38 62 -75 34 -18 -5 10 -15 15 -27 34 -62 45 -79 127 -24 22 -69 6 4 7 -7 2 -25 -21 11 13 -62 40 -15 -6 127 75 -60 10 15 -41 1 5 -14 -25 26 35 121 11 7 19 -2 -1 -17 -56 25 2 86 9 8 -9 -3 61 22 -48 3 -64 -35 19 9 85 55 -11 28 77 -41 14 -80 4 0 70 -29 69 -45 -45 -53 40 -31 26 31 11 41 11 -21 65 -37 -14 44 60 48 20 32 77 65 -79 -56 18 -8 8 -3 25 6 -42 45 24 -13 -21 -54 -17 32 67 -28 12 1 -33 50 -35 -12 -56 -11 -33 -54 21 -2 37 19 9 -5 21 10 -35 -27 8 62 50 -39 11 51 -9 21 28 24 -9 -62 -75 -79 -51 -48 68 59 20 -58 -20 32 15 31 -38 57 25 -17 17 35 20 -33 -25 47 22 -7 21 -38 -22 24 -49 -6 -38 -14 20 61 -14 21 -15 -21 8 59 -35 50 -16 -35 3 -6 -14 -35 -40 -19 23 14 19 -4 15 8 -54 82 -46 -20 -38 21 -63 9 3 -24 -2 11 -18 -8 24 -28 -17 30 36 -27 3 45 3 -20 -22 -45 16 -6 14 -6 16 10 8 8 -26 -5 -4 38 -20 0 -1 -25 -37 7 -20 23 8 2 14 -11 5 23 -2 36 26 11 -1 -11 -8 30 -38 -92 12 25 47 29 -25 20 -31 69 26 -26 24 40 44 18 15 54 -40 -14 -39 -47 31 -93 -17 -27 -45 46 16 -27 57 -50 55 -84 -37 -10 -69 -104 7 30 -16 44 41 -12 -15 3 -87 0 -21 -92 18 -5 -37 -6 81 -36 -12 44 1 -5 -61 50 38 91 29 -38 -67 -32 -23 52 -11 -40 44 -18 -30 -62 -34 -21 16 9 12 22 68 -10 -36 -28 16 -1 -19 -16 -31 45 24 4 21 38 27 -20 -68 22 22 -31 -84 -78 27 -77 -5 1 -90 -29 37 28 71 -27 29 113 -14 33 10 36 -78 24 89 -48 13 -47 -51 0 -44 -6 -67 -17 -34 83 -69 -100 0 25 -64 6 7 63 22 -28 -40 -57 -26 -43 -13 42 -10 70 -41 1 3 -8 -21 -113 47 -52 -44 -42 40 -38 -81 34 56 19 -20 -72 -43 0 -75 68 49 16 -74 -23 48 17 -80 35 83 -38 -30 29 40 56 -58 32 5 -7 -48 -55 77 3 17 -9 -27 3 -5 -42 -58 -58 -2 -18 -47 25 -25 49 10 48 14 30 64 21 17 -15 3 -21 -17 8 -12 -23 -68 22 46 26 2 -29 -14 7 4 58 -32 -94 -5 -111 -11 21 14 29 6 -15 -4 -25 -46 -13 14 -47 -8 -42 10 -26 -6 17 32 34 35 26 -8 -14 1 -3 7 -19 17 16 -11 5 -17 14 21 7 6 -60 35 -3 -18 -51 -18 -6 -73 6 -42 14 39 18 -10 16 -49 -13 -14 -32 -19 4 36 36 -56 -13 -29 7 2 3 81 26 73 -8 18 -87 -42 -1 -17 -38 -3 29 45 -21 -46 20 13 41 42 -3 -4 -36 35 -6 -33 3 -31 -14 44 -20 -63 -53 -45 45 13 33 -26 -41 32 -10 -77 -16 -23 27 -40 -4 18 -19 -26 29 45 19 -11 1 -7 -5 14 15 6 -30 -22 -1 -33 40 -23 82 -11 31 -6 -17 38 -28 33 15 -51 27 26 26 63 7 8 -19 18 -55 55 -6 71 -60 2 33 38 10 -9 -40 20 4 -41 9 -15 -5 -27 75 -15 9 6 -90 14 16 -7 19 4 25 -38 -56 -9 60 -2 -22 -61 -60 -58 -33 -12 -7 42 25 5 -2 -6 -25 -47 -7 -30 64 6 69 41 53 -32 -20 27 92 13 -22 50 31 -77 45 -20 -31 -70 15 58 94 -11 16 34 3 59 -26 113 -39 8 127 -56 12 -42 37 -4 38 -9 25 23 24 15 -18 -37 45 4 12 71 38 -15 -29 -8 43 79 -1 17 38 36 -13 8 16 -25 43 0 19 -2 -10 10 -13 -44 9 -9 -10 28 21 -27 14 -15 -4 -32 3 9 33 -43 30 8 -7 -14 -5 25 22 33 7 30 6 28 44 7 -25 20 -14 14 -51 -8 -14 -53 -4 -58 -1 62 -14 -56 1 -10 3 -8 -16 -46 -10 14 31 50 3 33 47 22 2 78 34 -35 6 38 -8 26 42 -15 25 -16 19 16 33 -2 31 42 54 -31 11 11 10 -30 47 14 -14 7 5 31 5 -21 72 -38 -89 32 -20 35 56 127 39 -27 65 16 80 5 -30 41 -14 -89 -43 46 -50 -66 -11 62 10 -14 23 -22 20 -72 -49 -25 3 82 44 -36 -21 35 -34 4 22 81 18 -46 37 55 -75 45 -21 3 -4 11 32 103 8 30 -35 114 52 111 63 69 -7 -20 -18 -21 -111 38 30 124 76 5 57 127 0 -100 29 33 22 52 38 -32 14 54 -32 -7 17 2 13 31 -71 36 -49 21 57 -111 28 -29 -24 -2 -74 24 -27 -47 70 44 48 -40 98 -58 -122 -100 90 2 109 15 -19 -57 31 20 -20 -70 26 126 105 9 -74 14 108 3 47 82 -4 79 71 -26 7 -28 -2 -59 -16 2 70 83 36 51 -30 31 -70 -79 53 15 -67 -16 -2 -70 127 53 73 -114 -34 -20 91 38 30 42 122 -2 34 3 3 -48 39 5 -6 -41 -112 -57 -22 51 36 -13 -31 21 -14 54 101 11 -13 35 -16 42 36 8 3 -16 31 -15 63 -120 -1 -23 27 -46 -25 -24 9 -51 -14 22 -27 119 14 -4 37 -56 7 -17 -53 5 11 -16 37 42 39 12 66 24 70 20 44 33 -16 -34 17 51 -20 -42 -17 -26 -30 2 -62 -24 48 -47 11 9 -72 81 17 -49 0 47 -38 27 -18 2 -29 -84 -43 46 -7 3 10 49 -10 -4 44 25 -35 21 -15 -15 4 -41 21 15 3 -48 -5 35 47 6 37 -49 -2 37 98 -16 10 71 27 61 -18 38 -6 95 -42 -12 108 -21 -68 -34 69 -70 -73 91 46 29 37 -24 24 -1 16 -5 -31 -5 -64 25 51 11 127 -15 -73 -37 91 -32 15 -37 7 -38 59 99 -28 94 -1 70 -56 -34 -54 7 -3 -3 -13 -24 16 7 30 39 -91 34 -79 -23 9 12 118 -8 82 -5 -14 -28 17 13 1 -38 85 54 30 -35 15 81 -18 11 55 -46 8 -24 -28 50 23 -4 -15 -44 14 -54 -33 -33 -50 29 12 -15 25 -19 11 75 -41 -2 -96 -56 52 -20 35 36 83 -20 -25 77 -17 -71 26 -54 32 99 51 24 -18 -20 32 22 6 -42 -8 -40 -54 0 6 25 -39 19 -25 -99 -50 41 16 45 -32 -74 88 13 -1 17 -32 33 88 71 5 31 2 -94 8 51 -25 12 77 -33 -40 42 -57 -42 -23 37 -127 -48 -9 52 -2 10 80 -1 -52 -7 -1 -16 22 -19 23 -20 -28 59 -28 30 -19 20 -9 74 -26 -22 11 21 61 16 59 -21 23 -3 -33 36 52 -43 -10 -57 -75 -29 -95 -27 -43 31 26 9 -26 19 -23 -14 45 13 -37 -20 -4 -22 -24 -51 -34 53 -10 -57 45 -19 -52 39 -11 3 -8 -13 -41 9 58 -15 0 -61 16 30 4 3 51 36 11 12 34 3 50 -18 -27 -35 19 -21 -19 -27 -52 4 6 34 -11 -35 -2 23 -7 39 28 -14 71 -31 26 50 -5 56 -7 31 -36 72 -26 13 54 58 34 28 79 -17 -8 93 -30 117 83 14 -18 58 24 5 33 63 -31 -3 65 66 103 -67 -23 12 19 51 59 -8 -29 51 60 -58 26 55 -44 -31 61 -57 120 58 90 -39 -15 -12 -25 -6 60 -8 27 16 0 -12 -28 60 11 27 -30 66 28 -35 66 122 49 1 -27 7 45 31 -34 -66 -2 11 47 34 -48 52 -61 68 41 36 19 21 -61 -19 5 -58 11 -18 -46 -12 -2 35 0 45 21 -49 48 -9 40 37 -38 -11 -71 36 -5 -21 45 5 -3 -19 -33 -11 -36 -6 63 -16 36 74 -18 -8 -27 52 -23 22 -31 -33 -10 25 -21 -9 24 12 -9 1 16 -5 -74 41 27 21 18 -6 -16 -28 -78 4 0 -77 36 29 14 -7 -91 -26 -44 -7 29 -14 -13 36 88 2 32 16 -1 15 17 33 6 -3 43 -30 -26 62 -16 4 50 18 -11 -14 -15 7 -3 12 4 -53 -1 31 19 8 -17 -12 46 -21 -21 -9 78 17 0 56 3 22 -1 37 -32 -34 5 -15 3 -13 -97 -59 -22 -15 8 4 -69 4 -44 -11 1 5 13 -1 29 -15 -29 19 40 -4 -89 6 12 31 -26 -26 -21 -19 -16 -10 26 12 5 -25 -4 -17 19 -16 23 12 -15 -21 -50 24 47 -52 -8 -30 -34 0 5 -5 21 23 -30 -41 45 18 67 -24 -1 19 17 -33 -22 -10 44 62 31 -16 37 -12 36 26 6 -27 -3 19 27 5 52 3 7 12 -34 3 58 28 66 51 23 -12 12 14 82 -23 -11 -19 1 43 59 -22 82 1 2 48 35 20 -1 2 -36 21 -32 23 -49 11 43 57 -28 -19 21 4 -53 51 -10 -30 16 -25 55 17 21 31 70 -23 88 -55 21 64 3 -28 17 19 29 28 3 -18 -3 26 28 54 -7 42 -25 40 -1 45 32 73 -17 28 18 54 -36 11 13 -35 10 -26 16 83 1 -3 96 18 9 -11 63 32 -7 26 -37 -4 11 15 43 41 -8 -48 10 24 -4 -14 -37 29 -66 -14 49 19 -27 27 17 1 89 12 26 -2 -25 77 7 -42 -25 10 35 -70 27 -34 42 -22 -12 -22 25 -6 -5 -31 16 17 25 19 -102 45 47 14 -1 5 16 -8 54 17 21 3 9 46 -11 17 0 48 -31 41 -38 62 -31 68 37 -19 33 45 21 5 42 22 -4 -8 -16 30 26 15 19 -2 17 32 -32 -12 36 -26 -33 -27 -29 7 3 -65 -30 45 6 49 -16 -39 -13 -9 15 26 51 12 26 -7 41 1 4 1 35 -16 -56 16 8 0 42 -48 21 -5 -13 -21 7 25 7 16 20 -9 55 -1 -11 24 -10 31 13 -1 -3 21 5 -46 -13 15 31 -8 -27 7 -26 16 -16 -7 8 5 17 25 13 31 -7 -21 -34 -21 27 10 -4 21 57 -29 28 -37 -8 -14 49 -23 0 67 22 -39 25 12 26 102 54 -11 -18 58 -33 45 17 47 2 78 31 3 -91 107 3 34 31 -5 30 -51 -75 -15 63 107 34 10 -68 -42 -3 -56 47 29 27 -3 102 92 59 40 55 -79 15 -43 32 -18 21 12 -48 98 -7 40 -34 -10 -24 -46 -61 76 -2 4 26 45 19 -66 -56 -6 7 37 52 -37 5 40 -27 -35 31 -5 71 62 -19 19 -30 36 -99 -10 46 43 62 -43 -99 36 -20 27 68 -5 34 23 2 -33 39 -18 8 21 -43 17 -16 37 -57 -11 56 -3 -9 26 -6 -54 -46 10 -31 -15 6 50 -41 -30 42 18 54 0 34 24 8 -10 -18 -38 -28 -55 18 -4 -53 -6 57 99 -12 65 78 -6 -77 4 -72 -91 11 43 -32 103 -25 11 -1 21 9 14 55 70 17 -90 -19 27 41 12 -5 -82 -32 10 -27 -4 -1 25 -9 24 -22 30 57 -24 19 98 51 13 -59 -40 -1 4 1 12 7 -10 -23 20 -8 1 -22 0 5 -33 -26 0 -2 0 4 -23 -57 10 41 15 -15 49 5 -21 26 25 -31 23 -25 12 -11 17 1 3 -19 3 5 20 -30 8 -16 6 -26 -18 12 -30 -8 13 -39 15 4 -40 -21 -35 -46 -16 -25 -22 -1 29 -5 -48 44 -2 -17 -8 30 16 -25 23 -4 14 -8 -4 29 14 -6 -3 -8 -35 1 50 -27 35 127 -14 -54 22 -24 -10 -21 -49 -64 12 33 -36 56 -1 -31 36 -11 14 -82 -21 -5 98 8 2 72 7 20 61 57 49 9 13 65 -68 38 -12 43 124 -16 30 12 39 -78 7 101 13 44 63 -23 -17 71 89 -48 -7 53 -4 44 2 19 -78 123 0 52 -4 25 -8 32 12 -81 -46 18 75 16 -7 44 -17 59 -35 34 -1 40 127 44 -27 38 -80 7 12 29 -32 -39 -52 28 2 35 4 -29 -22 -12 -20 4 -62 124 19 28 -34 48 -46 37 34 46 -14 -19 11 -18 -67 24 -66 15 -21 42 -41 66 23 8 48 -40 27 -28 24 32 29 21 55 -21 -61 26 105 21 -35 33 2 -23 10 7 -17 28 82 23 36 36 3 -19 30 -28 -11 59 -42 -82 69 -112 -21 26 36 -26 75 -1 -22 43 74 -20 22 -9 38 -34 -39 9 27 60 -5 -61 -41 -49 62 37 -1 10 -23 -37 -25 -15 26 -13 -17 -42 -45 -32 -12 10 20 -11 15 17 47 -15 -7 -8 13 -19 -35 49 41 17 13 -19 3 -22 -4 0 -65 42 -58 -44 -12 -51 -20 0 45 4 15 -4 -8 -35 -33 -26 43 28 3 -4 -3 -36 -11 -41 -28 -26 -13 -20 20 -26 5 -12 13 -15 56 58 -45 -12 28 -33 26 -44 -25 -8 43 5 -9 -4 -69 20 -32 27 4 -27 -16 -31 0 55 21 36 -18 16 17 16 41 26 -11 26 -21 48 26 -15 10 24 -15 18 18 40 -13 -54 36 -4 102 24 -15 88 -45 71 80 28 32 21 57 22 -33 33 -21 57 -3 20 -37 -31 -14 28 -27 29 52 1 58 25 -12 42 76 85 -8 24 -49 33 -66 39 29 127 46 22 127 32 -35 62 -94 2 23 103 73 -46 21 35 26 -39 -4 -88 -72 90 21 76 -26 32 -38 -16 83 45 9 -4 -123 -61 -50 19 -28 -54 -19 51 48 93 -31 38 -18 -63 117 -25 -38 44 122 107 42 -110 3 -71 -8 -68 -10 14 -14 -64 7 84 -8 -14 -37 16 18 37 -60 -41 -79 -53 29 33 -29 74 105 37 89 -17 26 60 -21 30 25 -35 75 31 -52 -32 34 -17 66 66 -33 57 -34 -43 77 44 -10 107 -113 18 5 26 -90 -16 -2 34 -37 -8 85 126 -24 -24 -39 105 -4 -19 -22 102 -26 31 14 35 3 42 19 -2 -10 -35 -16 95 18 94 30 24 18 102 40 -7 58 -31 -1 16 -75 -12 -16 -52 17 7 -9 27 35 -26 17 27 -9 4 -64 23 45 13 -29 24 -3 -22 -24 6 31 -59 6 9 15 -20 5 -46 21 -4 -9 27 1 60 12 55 -29 -77 53 60 63 6 19 -13 25 -36 9 4 -14 54 7 48 -57 -7 -26 -5 -11 38 12 17 26 18 -12 39 -9 19 -62 -22 -42 -6 -13 -11 3 -62 -8 -47 -11 23 17 -24 27 -25 7 -38 -12 72 48 -44 -44 -36 39 10 -52 4 49 38 -39 68 63 57 38 29 -27 65 -49 -36 -29 -30 71 -108 34 63 -25 40 18 -14 19 -29 -2 59 25 -12 21 -8 -6 33 -90 3 33 -22 16 50 -122 84 -28 96 36 111 81 37 -23 -4 9 35 -50 47 62 -31 23 -115 31 -43 -51 -46 76 -62 120 3 101 21 55 69 0 74 10 87 -41 60 -29 4 68 -83 81 38 36 6 5 65 30 -12 53 21 -124 49 18 -55 -75 -43 74 -23 2 20 30 27 -19 2 -9 10 22 1 20 -76 -8 22 48 27 -12 47 -37 -60 10 9 10 42 29 42 19 25 19 18 60 -22 42 -66 22 103 22 47 -3 18 66 -9 -7 75 -84 83 18 127 -16 20 -57 -17 -69 38 -73 -24 -27 -34 35 70 68 -3 23 21 9 -15 11 -83 70 66 14 -20 26 53 42 -55 -63 8 -41 11 -24 -6 112 44 10 0 -30 -89 -24 -42 -49 53 5 -46 -20 -14 -38 -31 8 -31 5 45 20 -22 -14 23 -1 19 -68 40 -8 -37 48 20 -24 14 -7 -40 -16 -18 16 -8 21 -20 28 3 -31 -47 13 -6 26 24 -11 -35 -4 -86 -4 48 5 -34 43 22 32 -63 17 -22 -2 -25 7 6 -38 -8 25 -19 -39 -40 -33 -4 38 27 54 2 22 -8 -4 -12 -49 -5 3 -21 -15 17 0 -33 42 3 66 1 -1 13 -34 35 -29 -29 -4 102 17 -56 -52 28 -88 7 89 21 -34 39 -14 95 81 3 -9 3 -70 -83 39 4 -69 23 9 49 3 -28 15 23 30 1 19 -49 -72 -109 13 53 -104 -5 -31 -33 -32 -33 -27 25 29 8 -52 -44 67 17 -24 79 -6 -48 -2 -108 46 -17 -11 -4 -73 18 -90 -64 0 67 -63 46 -72 -122 19 -31 -6 -19 7 11 -35 -53 65 0 -9 11 45 -14 -3 -69 15 -95 60 68 20 25 -19 -97 11 41 67 -34 -112 -45 86 -39 23 -4 -13 31 60 16 113 39 90 47 7 -5 24 81 107 4 120 68 -24 20 18 18 -46 18 97 -55 -32 -70 60 -41 72 -79 53 -13 24 -28 0 15 -44 -97 -24 -71 -47 3 -36 -2 -115 -40 -13 -10 -50 25 23 -38 93 -32 -34 65 29 81 -33 -13 -79 -15 19 34 10 -6 16 87 46 -20 -33 -22 5 -58 -49 -12 -49 8 -63 -34 1 5 -8 -10 -39 -36 13 25 9 -14 -26 14 -23 23 14 -29 -13 20 42 -98 -6 28 -4 -105 -16 3 -15 -33 8 66 70 64 -7 -12 73 68 23 17 99 65 -19 -20 38 121 29 3 0 24 1 26 12 58 15 35 68 43 -9 28 -61 14 -26 32 -7 13 1 27 -50 -16 71 -63 -56 -28 0 22 -17 -52 -53 -20 -26 -48 13 -78 7 -28 51 31 -82 2 -27 59 18 22 -19 45 -1 -12 -22 -10 -3 35 13 -24 29 -17 2 -51 80 -13 4 39 81 81 18 7 30 10 23 18 -47 42 90 -48 55 -40 69 -21 24 51 97 -78 -16 40 22 -4 -63 -10 -7 -104 23 -35 -78 35 45 16 -17 126 16 28 -70 6 1 32 4 123 11 14 46 21 5 2 -81 -26 -63 22 3 26 -86 -18 28 32 -39 -19 60 21 92 28 42 -8 30 -55 -18 4 -11 -14 37 -20 23 3 -4 -6 51 -53 31 26 -31 -11 64 66 49 41 -22 15 17 4 0 35 -21 13 79 -32 -28 26 -44 -46 55 53 17 -16 4 29 23 -46 -68 17 65 -11 28 45 29 71 -30 106 7 -10 -68 27 4 5 -39 1 -62 -2 -57 -7 33 39 117 11 47 9 20 -28 -18 55 -45 -17 78 4 -33 -43 77 50 39 -37 40 69 23 -87 8 24 4 -29 31 -10 13 35 1 3 10 76 -57 24 -24 -27 35 1 17 32 22 -73 -52 42 34 20 -15 -14 35 2 25 64 -3 14 1 22 -17 13 2 -8 -11 -38 -9 -33 21 8 10 18 21 68 -22 -68 5 -15 20 -128 -9 4 -5 19 16 -4 88 -9 -27 22 55 -23 -17 -21 5 -24 6 4 -16 -16 -12 -26 -51 28 12 -11 9 -24 9 13 1 47 -1 -11 19 35 -21 33 -19 22 -4 -9 -3 0 -49 17 33 -17 9 18 -4 -4 23 -15 -31 -31 26 2 22 -11 25 -52 50 18 11 75 34 -12 42 32 24 47 37 -2 9 18 34 14 10 35 27 17 43 50 0 63 64 67 2 9 2 53 32 67 12 33 1 93 22 -12 50 34 -40 6 -2 6 69 12 32 -15 -24 65 71 4 22 54 32 45 35 31 -1 27 4 48 6 77 72 -65 37 81 65 5 48 84 39 -10 51 11 29 37 -33 47 54 21 14 -7 76 -22 48 53 33 -6 -27 -28 -7 -18 10 44 89 23 -74 -44 -81 -91 6 14 -36 23 -49 -72 94 -56 -5 124 36 54 -48 13 34 -48 -22 104 3 34 36 -52 18 -49 -11 -56 36 -56 19 -29 -23 3 83 6 0 18 8 49 45 -53 -34 18 24 25 5 34 19 -1 15 -8 -12 27 -19 15 9 -6 -12 69 15 29 14 -6 13 -11 -38 -13 8 31 -27 -73 -36 -32 -63 -29 -5 -52 6 -23 11 -25 -48 -24 39 3 79 28 -26 -3 37 -35 -29 45 -42 6 -20 13 12 17 -9 -4 14 26 26 -37 -20 52 8 -57 -24 4 49 22 -8 -5 28 28 -22 -18 11 28 71 11 -29 -113 -21 -56 39 -18 -44 -7 2 16 5 6 40 23 41 -35 -25 4 59 41 -15 -36 -47 55 13 18 -13 74 35 -2 -21 -2 -23 -3 -19 -24 29 19 -2 -1 1 -41 11 25 4 -24 -28 9 33 58 -16 -7 -58 26 14 17 0 34 -10 -30 -26 -42 2 37 -2 8 4 121 42 37 39 1 -18 -22 -12 24 52 -28 -46 -4 26 -65 62 74 -26 0 86 14 12 -30 -67 -37 -27 0 -10 -19 47 48 -25 16 11 -39 -50 11 -31 24 -25 43 51 -21 -46 38 29 -23 27 -48 -28 7 5 52 -47 14 -11 10 -22 -16 -9 -53 -39 -28 86 -33 49 -25 -38 -24 47 -17 -40 21 2 11 48 37 -13 9 -45 77 1 35 41 57 -35 -11 73 6 -57 70 47 51 78 -24 61 -36 20 -54 19 12 2 -3 53 -46 -19 67 12 -40 27 -14 -26 -17 17 8 2 38 -51 4 89 -18 -71 -15 -41 13 29 -23 33 47 9 24 -3 -51 -7 9 27 -3 29 0 -20 -71 -18 -30 -34 -24 -12 -53 14 33 68 -23 -7 32 -39 -6 -19 5 -27 -40 125 -16 28 37 -36 -51 -27 -19 -76 6 80 -10 -9 26 13 127 -60 18 -18 23 3 -52 -46 9 16 0 -57 0 38 -116 -31 40 5 -38 48 -47 -16 -28 -11 22 -3 -36 23 52 -5 -5 -29 34 -23 -7 -7 37 2 35 16 51 -36 -22 11 -9 -30 -8 -9 -27 -24 26 -14 -11 9 3 -42 -47 -32 51 -10 -18 26 -8 -5 -17 -10 -22 27 -48 -9 -6 49 -11 -17 -31 36 -5 -12 12 -3 -5 -54 18 -24 -30 38 -41 4 22 -16 -6 -14 11 44 12 -44 62 -5 33 25 32 3 1 -11 -62 46 7 -67 -3 -27 18 36 -11 -55 -20 1 25 -25 20 6 18 9 123 4 24 -39 16 -45 -5 -64 22 -26 4 15 -66 5 -83 16 120 -12 0 -15 25 37 118 16 -28 7 49 31 -34 -94 2 54 -62 -41 -20 -52 -44 -38 -8 37 -30 -42 -20 -9 68 87 21 -21 14 -40 45 -32 15 1 -67 -55 1 -51 35 39 -20 5 -14 -38 -67 14 -53 56 16 -14 4 21 -52 -19 -45 -33 6 -17 -38 -22 56 25 -47 -30 34 -10 -19 -13 8 -7 -54 57 15 71 -4 -14 1 -16 28 68 48 81 -54 -74 -35 -13 -17 2 -43 -17 -7 8 -9 3 -11 -92 32 27 -28 1 -60 67 60 -15 13 -42 48 -37 0 86 2 53 56 -22 43 10 54 -31 -8 -13 2 37 -19 0 66 33 -23 21 49 -16 -11 36 38 4 57 125 -66 -9 -10 92 55 -51 -84 43 28 -20 -5 63 -56 0 -32 79 8 -5 -31 39 37 3 43 -46 -41 -27 -4 -26 6 -5 28 39 13 23 -1 -25 15 -3 -18 -39 19 19 -15 -19 36 -15 -29 4 -5 -22 39 8 -30 44 -13 49 -52 -51 20 -1 35 -9 15 -7 -40 -23 25 3 55 -10 42 14 -34 10 -68 9 13 -15 -34 13 47 20 41 -15 64 -10 44 -29 31 -8 -20 26 7 -65 -9 29 -27 -3 2 25 5 -49 -111 27 -9 2 22 -7 -22 -33 -1 -2 20 -6 5 17 28 -12 -23 33 -50 -50 -5 -5 -30 1 14 111 -24 -52 31 47 4 30 -10 39 -16 76 -122 -6 34 -23 -23 -59 22 59 -26 -127 32 45 -34 -63 34 -43 -1 -44 108 37 29 2 13 -80 23 -5 -90 -28 -24 -12 78 -2 32 13 19 121 41 46 -86 48 -12 -16 -72 -20 -21 12 31 59 48 4 101 31 -14 -28 17 -33 -11 32 112 22 -53 -3 -13 33 28 124 -50 -60 -54 -57 -46 -8 55 35 -2 -60 36 0 -49 18 -27 -18 3 26 29 -36 -11 -57 116 127 -13 28 -43 -101 -35 -39 -98 -1 2 -40 -28 26 105 -7 0 43 88 -53 16 85 -29 -89 -18 48 -34 64 26 10 -65 0 -14 13 32 41 -22 -15 22 7 40 -36 -15 -61 4 38 -73 13 -11 30 16 45 -55 -32 -3 -52 16 -40 -33 -59 -20 5 -40 -110 -78 -68 -16 17 54 41 30 -48 125 -18 53 9 -8 17 -12 -30 57 69 -8 -32 -95 64 21 49 37 2 -12 20 21 -64 36 -16 27 0 19 -26 55 3 17 13 -15 33 21 -26 18 32 -4 27 -3 -15 1 22 11 2 41 4 -44 13 76 -12 -33 -12 -4 -8 26 -6 -10 -26 -18 -21 -30 -5 20 -12 25 -13 -35 -37 -64 23 -20 23 23 0 12 -6 -30 1 69 11 -49 -4 -44 -58 -33 4 10 21 -15 -26 -39 34 41 -24 -7 50 -25 6 18 18 15 -5 19 -42 72 -28 -34 14 3 -56 -24 -37 27 26 5 46 19 101 62 95 32 78 -4 -29 22 42 -20 -14 14 85 93 66 44 -10 -49 29 7 8 27 -44 11 54 53 16 20 -77 -7 17 12 35 -16 -9 77 57 -6 15 38 -6 23 41 -54 11 -41 74 -5 117 25 32 63 -21 -34 -53 -63 -11 73 54 11 15 2 23 -17 -5 21 24 -69 11 -7 -14 0 -47 41 -43 5 2 -15 -11 2 101 -39 65 5 -9 7 52 43 -31 -14 -1 50 67 -52 -1 -75 22 33 -13 -16 8 15 -50 28 71 1 31 35 27 -25 101 -27 -5 31 -78 -37 -77 31 24 -34 69 29 49 -52 11 -95 15 82 -35 -31 2 7 54 81 -86 41 -12 1 16 65 91 4 -24 44 43 70 -12 -1 -45 -39 9 -22 -46 13 10 2 11 20 70 30 -80 12 -39 67 123 -24 -15 88 -12 107 17 57 -32 -3 -33 -93 -27 -1 -5 39 53 39 -57 -16 82 -2 -66 18 -12 -12 103 -14 33 10 12 -1 -13 -35 30 27 -3 -3 -4 -28 1 -13 -26 -18 76 5 -71 -31 10 -25 -39 -78 60 35 -28 -25 28 -18 -2 2 55 3 -18 -17 -18 7 34 64 8 -18 32 20 41 15 -12 14 -114 3 -28 23 6 3 -4 15 -37 -41 -33 -26 -26 -14 -22 14 -28 34 43 8 41 24 1 -44 46 13 -30 -25 -12 -25 14 -43 22 -13 28 -19 6 9 33 52 -8 7 -15 101 -3 17 0 -45 54 -15 14 40 -82 69 59 2 25 88 87 48 -42 -2 4 0 13 -13 46 -75 61 69 110 125 69 20 65 -9 1 -20 -41 29 70 26 65 47 -15 -6 38 48 -21 63 -4 -6 9 67 47 31 64 -24 30 25 -12 30 9 41 107 -7 43 13 -71 -32 19 -24 67 -36 -97 89 -21 35 21 21 -10 35 45 79 -21 14 -17 0 -19 42 63 110 33 -16 112 2 24 87 24 -24 61 49 -3 -66 -33 14 -28 -31 -7 9 -39 19 56 16 -68 -26 5 36 -31 34 -42 22 -17 -68 25 1 41 -1 7 22 -66 85 31 31 -17 14 39 -4 -48 8 -69 -2 -46 67 -35 -10 -31 18 38 23 33 2 -49 -37 -17 22 -23 -9 -5 6 11 126 8 20 -17 38 0 6 13 40 76 35 20 37 62 -12 -12 53 -10 -57 -21 -46 28 -17 -43 56 -46 -12 18 41 -32 27 49 12 22 -25 0 0 35 -1 11 22 -5 13 1 7 38 11 -3 20 2 7 13 -18 6 5 -3 26 25 15 31 31 -39 -22 22 -18 -27 7 5 16 30 -24 33 -5 -6 -29 37 6 -14 -13 -6 44 -16 -16 12 16 24 24 -26 -2 41 -46 5 -1 13 -69 18 -18 -3 34 -28 6 -7 -13 9 -22 2 11 -25 19 8 -12 23 -9 24 -12 -1 -14 1 -2 11 51 31 10 25 -4 -6 13 -5 21 14 68 -11 -12 7 20 -59 34 -38 16 -22 30 -24 -9 -72 25 -34 -12 22 -43 36 -45 60 23 4 -27 2 -77 -60 5 81 44 -30 40 -7 50 5 -87 -51 9 -23 -91 38 -2 -19 23 -44 -4 57 -77 -29 49 -61 -1 36 -7 39 -43 -2 -71 -20 -63 -38 8 77 25 83 -57 33 44 -31 43 22 -59 8 -67 -10 -7 10 7 64 4 -65 -9 36 47 65 -28 -16 5 -5 -20 28 14 70 -124 -45 69 18 15 38 -36 9 27 -12 -6 16 39 37 16 38 23 -51 8 -91 -40 62 -100 2 10 31 1 -21 7 4 -6 48 10 12 -47 1 24 -75 -49 -26 17 -25 -30 -25 30 41 -11 13 82 -40 71 -27 -32 10 51 54 -68 -46 -58 -37 -70 13 7 -21 1 25 41 -2 45 -14 -16 -2 23 -10 22 -17 -44 -51 2 1 13 45 -35 -32 -5 -45 -34 -17 -70 -37 26 62 50 -17 -77 19 -11 -102 23 -5 39 59 -3 13 -1 -32 16 -55 -27 -41 -10 -8 15 1 -42 -44 34 -21 17 0 47 -6 69 -14 3 31 44 32 30 -4 -10 22 -31 39 -16 -5 -15 4 -33 33 -4 -32 -21 14 -38 13 4 22 9 -5 -59 12 8 13 14 -17 3 -15 -33 16 -12 -5 22 10 -16 -18 -21 -8 31 26 -22 30 -36 36 20 24 29 29 29 -7 19 34 1 6 -15 7 -11 8 -18 -13 -16 -45 -31 13 -12 54 -1 21 -22 62 3 -28 58 13 -47 -76 -8 25 -89 41 -16 25 -14 7 63 52 20 -74 -35 -48 -16 46 -62 26 11 23 48 -11 -2 -8 12 -42 49 -25 -46 -20 -99 -54 25 -9 -11 -44 6 24 74 86 -5 37 54 11 97 -10 10 -16 14 15 -28 1 69 -112 -2 0 -14 -21 -19 45 8 -19 -43 -17 -3 26 28 -57 -8 70 3 23 35 66 -79 52 -5 91 22 7 -63 68 -32 -15 40 -81 11 -26 -9 19 32 2 10 -3 -44 -49 76 -26 24 7 -13 -24 -12 -64 56 -1 7 3 -4 47 46 35 -50 -52 -24 -16 -42 20 13 39 -64 24 -1 -13 -44 38 36 -22 114 -41 44 -38 -16 67 -75 -77 -10 -26 -23 -41 -14 27 35 -63 -32 -48 88 50 5 55 7 -69 1 -49 -8 13 -87 80 -6 -39 -56 32 84 -24 16 30 -54 -52 50 -52 53 87 8 -31 62 20 -67 52 -13 6 11 -16 -33 -61 29 -36 30 9 29 40 39 -3 24 33 -47 -14 -27 1 24 -5 12 32 62 13 15 -8 -4 40 -49 13 21 -3 -6 25 -45 60 -54 -3 35 -16 4 3 1 -42 -26 8 -15 -8 -46 -76 24 29 6 -1 -21 97 -22 10 17 59 -51 -34 -38 26 -9 11 -32 43 -9 -29 51 25 10 -14 13 27 -17 0 44 6 1 -20 -1 -2 -37 32 21 13 -64 8 -16 -3 37 -59 16 -20 45 78 -22 47 -55 -9 -18 66 -26 -31 -7 -63 89 8 50 -41 35 20 29 50 -8 -49 -31 -49 36 24 58 35 6 20 14 28 -42 -114 -2 17 6 2 127 -39 -8 83 14 -62 11 -21 4 -14 -6 55 7 28 105 -2 -4 38 58 0 -1 -108 31 -31 -56 47 -23 -16 2 0 -54 8 -32 74 -85 69 -41 -91 102 -10 -52 2 -13 0 34 -50 -8 -59 1 5 -81 45 75 73 12 -1 -49 36 -82 0 31 -4 48 47 -127 -30 37 -41 -15 -31 58 -127 -1 -23 61 -5 -52 -41 0 -37 -28 -57 3 101 -73 32 -126 -8 15 -29 35 -59 49 -3 62 39 -61 -41 -3 -35 -19 24 13 -70 -39 79 -27 -6 29 -1 29 -127 18 -47 3 75 17 53 10 -37 61 19 -105 -3 53 -41 -9 29 -15 -57 36 55 79 35 -6 -26 127 -46 -101 -36 83 -7 -42 10 106 -9 -10 -57 -36 12 18 0 55 -21 13 7 -60 -9 45 12 -37 7 1 5 20 15 13 -46 -43 53 11 -13 -41 18 31 5 -18 37 2 -30 -32 -20 -45 -7 -10 -30 -1 7 -1 10 1 -23 -53 -36 9 3 -30 8 26 -11 3 0 -62 -10 28 -28 -3 90 23 -17 21 15 -49 41 -21 30 24 -47 43 8 2 -10 -8 -50 31 -46 14 -1 21 -11 -26 -66 3 -11 0 1 -21 -22 8 5 -13 55 -43 39 -19 72 50 -28 -1 16 23 84 50 -51 36 -94 41 -27 -14 -19 6 -22 36 -79 46 38 -11 -19 -57 -35 28 30 0 -60 13 83 3 -30 7 -3 35 23 17 -10 -38 39 -54 -8 -29 -14 68 -5 31 8 23 16 26 61 -6 -7 47 22 54 43 23 26 82 3 -55 -47 -32 30 41 18 -12 -86 63 -10 -12 -23 56 122 -15 3 -21 -36 0 -20 -2 -17 -41 7 85 -54 -12 -47 39 -37 -29 40 -40 -4 47 -31 66 67 51 45 28 21 -70 -34 7 -1 24 2 -13 -56 -42 42 -10 6 -38 38 3 54 21 -54 33 -73 -17 -30 -42 8 -60 0 -13 6 -42 63 49 -12 -24 14 27 -44 15 20 -18 -53 69 79 46 -18 15 -9 -5 76 92 -21 13 -24 39 23 -21 -35 -6 -22 -20 0 -24 25 31 69 14 14 26 -4 20 99 -58 29 119 94 46 7 -5 57 26 59 0 -5 33 5 13 -60 21 44 40 26 -40 -10 29 8 -24 24 -15 3 -19 13 2 12 -45 19 11 -27 3 7 27 -26 -14 -16 -1 65 -7 54 -14 35 -36 25 18 29 -42 -61 -58 -7 27 -27 -38 18 -5 -18 -18 17 9 -10 33 -1 -4 -12 23 -7 -20 20 -43 59 -20 53 -64 -14 8 -5 31 28 -8 45 15 -53 12 -18 23 -34 7 -71 -2 15 -6 82 21 44 -3 35 -27 43 -12 -14 24 14 33 32 -7 -11 35 -42 79 -6 41 -11 -3 -33 13 -36 98 31 102 26 62 48 71 -128 -35 -29 -24 -21 70 34 -66 15 -73 -39 -30 -42 -44 9 -69 21 -50 -1 -54 -40 -1 -29 -37 -69 -76 41 -19 -25 -33 50 6 -7 -46 -66 -12 -9 -128 4 30 2 -1 26 -7 124 -82 9 -128 -38 58 -42 -43 2 2 68 -10 -18 7 -31 -11 -38 -104 31 -11 3 -8 15 -15 25 -15 6 -107 -2 36 -14 -41 -18 36 39 -83 -7 77 -2 -99 -20 -84 9 49 -2 33 29 11 -63 -54 18 -27 12 -23 -34 -5 2 -22 41 -44 0 -8 36 -52 -36 -4 21 14 28 -33 31 -27 10 14 -67 -117 -14 15 -73 -44 -9 57 -48 -73 53 37 -22 38 -41 15 -48 49 51 -39 -43 9 -110 29 -21 -55 -26 -19 1 38 3 -37 59 -38 81 -82 8 23 9 -75 -35 65 -40 33 79 19 23 -73 49 46 -23 -51 39 14 1 55 65 -53 -23 53 49 -28 30 33 -29 22 8 -10 -6 19 26 -16 -56 18 -30 -34 -29 22 12 61 -3 5 4 9 13 78 -22 94 -12 -39 45 36 -44 -22 38 -25 4 63 11 12 -30 6 3 55 -44 31 17 -22 -5 -23 -24 27 -60 -56 -31 -11 8 0 -40 13 -19 9 10 56 26 33 26 6 -50 4 19 5 38 -19 -14 -23 41 -27 -40 -13 -32 33 -8 -7 38 20 13 2 -23 23 -1 8 -27 17 33 34 -76 27 5 68 -22 -6 64 37 27 62 8 19 14 78 31 27 54 10 26 82 5 -29 60 14 76 81 13 99 26 -67 45 61 4 80 37 55 15 -11 -62 -31 -15 66 97 59 0 -30 -34 92 2 -2 -8 -48 -21 27 10 106 39 39 47 76 7 6 -27 60 35 33 -5 -2 2 43 50 45 -19 -49 62 23 74 72 33 55 32 63 22 22 69 -6 -27 -1 7 91 124 79 -10 -38 125 28 43 19 68 -23 39 -41 -16 -24 -1 -10 -12 7 42 8 29 63 -87 1 7 -57 -42 21 -19 -10 -13 -3 63 -13 -69 46 24 65 -40 -55 -10 20 5 4 -15 -44 42 -34 -3 5 8 7 22 -52 -5 -34 9 51 20 -51 57 -10 53 -31 -15 56 27 -95 -1 -12 1 -29 -27 -20 -27 -47 -9 35 51 19 18 -84 -48 42 17 24 6 -30 -51 12 -32 27 23 -28 -12 -38 -4 1 27 34 17 -50 -11 6 -8 15 13 -22 -5 -13 -8 -2 0 -8 -10 12 42 -30 9 22 9 -1 -11 45 -4 -6 -8 -6 13 14 23 -8 -66 -30 58 -3 2 -12 21 2 -1 20 -7 1 -4 -24 -15 3 -2 11 15 -1 -32 -37 13 5 9 -49 27 4 13 17 8 -13 -4 -19 34 -8 1 0 -14 -24 0 0 -4 27 22 0 -45 8 29 14 36 5 36 -6 -64 -9 -6 10 -8 -22 -16 10 -11 0 -1 -24 -30 -12 19 21 19 21 -19 -7 52 43 -60 65 28 3 2 6 21 24 23 17 -14 -9 -19 15 28 -91 10 -5 -7 22 14 8 11 -35 27 -31 -8 8 84 -28 -8 63 34 42 -1 66 22 19 -10 42 -72 -36 -46 -30 43 38 38 -51 25 -105 44 -46 15 55 44 -33 -7 -41 -94 41 -31 4 5 1 -5 -5 5 -13 -29 -13 24 34 -127 -16 32 -109 -34 -49 12 52 -1 -13 11 -41 25 63 56 23 -78 56 43 24 41 39 15 -32 -53 7 34 -17 -12 75 -6 54 -34 -19 86 -11 -61 66 25 -11 56 -41 -18 23 39 -96 11 16 -42 8 1 15 4 27 27 -52 -22 -37 -35 -2 41 48 57 27 8 6 -49 1 -22 15 -24 -58 -10 -16 31 3 -26 -9 -35 -9 59 -45 -5 -16 14 15 8 -23 32 26 34 21 -15 -31 23 31 -18 -17 52 16 34 3 59 25 -3 10 10 -4 59 6 17 10 -24 1 -16 -41 -23 -2 -25 7 -19 -5 21 -75 7 26 9 -9 23 1 23 20 17 0 -19 86 -51 27 17 -17 18 -2 -11 -50 19 -2 6 3 -9 -5 -15 -20 -27 -45 9 11 20 -7 -9 -21 25 -15 -5 0 0 2 48 -15 17 -1 15 -13 9 -27 28 -24 22 -26 31 26 4 -21 -14 -14 -14 12 -3 2 -22 35 -10 -14 13 -13 -44 -5 7 32 -12 34 22 17 -56 -4 -17 43 34 15 32 12 -15 -38 -28 -21 -9 -13 14 -29 -14 5 55 38 18 38 29 -30 64 -7 -17 -5 12 -48 -3 27 -26 -30 -49 -4 21 44 -60 40 93 25 -9 53 -26 72 30 10 -20 -10 10 48 -17 -50 -37 -31 -20 39 -21 14 5 6 -13 66 37 1 -64 81 61 0 -38 -4 -26 -26 35 53 29 -74 49 72 56 42 -8 34 21 -6 57 77 46 -28 -65 -12 4 84 -92 71 42 65 59 41 78 28 65 -25 10 14 53 0 33 42 125 29 -11 17 29 -8 -48 6 5 25 -78 0 -5 10 -31 0 8 -45 11 38 -45 -34 22 -36 9 0 -18 41 48 -123 -4 -45 -3 -33 37 -9 35 -49 -71 10 -5 26 37 89 40 -7 23 3 11 -50 -25 32 15 16 37 -14 -21 -52 -38 25 0 -49 -97 -21 39 -111 13 42 3 42 22 40 -29 -8 18 -15 9 -36 5 45 -63 -20 6 49 -12 25 44 121 27 -11 -24 6 31 -39 37 -16 23 -34 5 25 9 -2 0 -4 7 -28 -12 74 0 -5 -23 3 -53 14 -39 17 13 11 -57 3 10 -17 -30 24 26 -74 -8 3 -1 -6 -39 -5 -24 -12 0 -49 9 19 16 0 3 43 26 8 16 -6 16 -27 -26 -21 12 -9 -22 -38 -16 33 18 21 -1 -13 -43 26 -8 -10 -1 5 -64 58 -31 12 -23 2 20 -8 7 -65 0 17 -43 -44 -6 -12 36 -30 -26 91 -45 2 26 96 29 79 40 17 57 56 1 39 -41 91 38 82 -3 7 -42 46 57 -124 54 -6 0 11 -1 -40 97 50 19 -45 46 18 -9 52 5 21 -61 -36 76 27 55 11 8 -3 -20 35 -36 38 12 67 110 -75 57 -7 -47 -40 -40 47 89 -45 -20 -20 9 35 94 59 1 18 68 4 18 59 -26 -13 2 26 61 -47 -128 -122 -15 5 46 -43 -25 36 31 42 1 86 -2 42 66 -119 38 24 53 12 17 5 13 11 15 1 2 -32 36 33 -8 -39 59 65 44 9 31 -11 0 12 10 10 9 -37 0 117 25 41 49 -13 15 -24 -19 26 33 -18 23 -75 75 -77 30 13 -13 25 28 1 31 72 2 26 -9 21 3 9 -28 12 -41 38 14 11 -25 -36 -10 -53 2 -38 40 -8 -10 -14 29 26 -4 114 -22 46 -58 63 17 14 -56 1 -22 -24 -8 -6 51 64 69 -5 -53 -35 -9 10 65 -16 -17 -13 -50 6 -22 2 -15 -19 11 5 23 -1 -33 5 -30 -17 64 -27 -26 25 -16 3 14 33 40 39 31 33 -29 9 -6 -9 -6 4 26 38 -10 -4 -22 -23 3 2 6 -4 -59 28 -8 -6 21 -18 62 21 -21 -11 48 20 -10 -1 -33 -49 15 28 18 -10 4 2 5 22 5 -3 51 -4 26 37 -60 20 15 11 77 0 12 -28 35 -29 15 15 -25 3 -65 -17 -14 -111 54 23 -40 7 26 70 126 5 19 -58 12 -13 13 -33 -23 16 -123 -5 24 -15 46 63 -81 -123 57 -58 33 122 -41 70 35 121 49 -14 -40 -67 68 29 31 76 39 -28 -17 57 -76 -13 -62 34 -120 67 23 -9 80 -58 84 -66 10 -60 -54 -9 71 -67 92 -7 -124 -20 11 -88 -19 -19 -28 -17 46 -13 -9 10 104 86 -51 99 -58 46 -42 25 49 15 49 -30 55 5 31 -6 -36 -72 -7 17 -31 10 54 -28 1 21 57 -12 15 46 21 66 -40 -26 6 -57 -69 42 106 -128 19 72 -12 -48 24 -126 -20 -44 44 49 66 22 -81 -49 -24 -49 -67 39 -53 79 127 46 -3 51 -127 -36 28 0 -33 5 -24 15 31 -73 -30 31 12 40 -22 52 59 2 28 90 -27 -39 67 -32 -1 -33 11 124 7 -18 37 -32 -91 105 36 -71 94 -77 75 10 -34 -5 -2 -71 96 2 -4 -23 109 -82 -1 19 -3 21 49 -111 19 -27 -9 32 -16 -6 -12 11 24 -12 -36 35 24 -82 -39 8 58 -9 30 17 -13 8 1 -124 -46 -19 -22 -44 -47 -25 -55 -2 -8 -33 -27 57 11 29 -3 -16 0 -87 -4 9 13 -17 -43 13 2 -21 -51 -50 4 -16 -55 -6 -46 -25 68 49 -74 37 -16 -11 9 -23 36 -30 -23 0 37 -8 -63 28 24 37 -35 3 23 29 17 -53 -33 73 22 9 -67 52 -45 -30 -13 0 31 84 -36 -16 13 85 72 10 73 12 26 -107 -6 -43 71 4 30 0 -31 22 25 -61 24 -12 5 -22 -12 -34 52 -12 1 -120 -30 -14 36 12 50 -7 -24 -34 1 -10 -2 31 6 42 26 -46 -23 -2 36 17 48 44 90 -24 -1 -18 38 45 9 -47 13 39 26 -39 54 -63 -38 -25 -63 -16 14 36 50 -32 -7 23 44 -26 -23 0 1 66 45 51 19 15 21 42 64 24 -21 3 21 -102 3 15 10 18 28 -26 3 -90 82 -1 45 15 8 6 11 26 -118 -27 19 16 -9 61 30 55 -49 -9 4 57 4 10 30 3 44 9 57 -27 60 16 6 18 -8 38 -6 10 39 -26 -10 33 71 31 37 22 -8 -30 32 73 -17 11 -63 -31 -47 -56 -5 -35 -4 30 21 -92 38 19 4 -123 27 10 -22 70 69 6 -42 10 -8 93 111 -19 14 36 -16 21 -34 27 12 26 -44 82 60 7 0 28 27 15 -16 -37 -27 -10 33 80 23 -9 -17 90 38 -13 -22 44 -2 -1 55 52 5 0 10 51 -26 -2 32 28 -13 -31 -19 3 0 -4 -19 -18 25 -20 -14 -13 -49 28 5 -36 1 3 -2 49 -31 -2 3 -12 65 -34 6 -22 15 -21 -43 22 -57 -34 -21 21 11 -29 -24 10 10 12 -5 -23 15 9 -40 -28 16 15 6 -8 4 3 29 18 -9 11 -48 -5 -20 8 69 15 34 63 24 14 5 25 -29 52 -11 5 31 57 22 -17 -17 61 31 18 19 -67 -56 -10 2 65 60 77 5 56 -2 0 60 -13 0 -60 -17 29 25 -22 16 5 -20 75 126 -4 -44 -12 -52 -45 27 -45 21 59 -9 -46 2 30 -29 48 7 -55 -80 0 -54 -28 4 61 69 -1 -6 24 7 57 -45 -32 59 8 -64 37 -24 -51 -21 22 42 -67 -16 -3 14 56 -8 -9 19 64 -57 58 -12 -26 -4 -69 36 59 13 -26 -17 -53 -50 16 -33 -3 -5 -57 -47 82 -21 -32 -39 0 36 -6 33 41 13 -60 20 -4 32 65 -34 36 13 101 3 -90 -45 96 37 19 80 -19 -48 -12 -9 21 37 -94 47 -28 10 12 -60 -23 -41 82 -30 -2 7 26 34 -43 -36 13 41 -19 73 -30 21 -22 26 -45 4 61 116 -17 -6 82 -11 43 11 -45 -44 -19 -50 17 21 13 5 -18 88 -71 -103 -26 -50 1 -47 4 -6 -20 26 16 -13 -3 6 -4 -23 47 -5 30 13 48 -7 38 4 -44 -25 -6 22 -16 11 43 13 13 -10 -16 34 12 -31 -6 -4 -28 -38 -8 33 37 4 14 -42 49 4 -14 3 13 12 -7 -3 9 14 18 2 -15 -12 -19 13 36 -57 12 -9 19 -43 7 12 25 17 -7 37 -5 -34 18 -20 -5 -10 3 -27 3 57 -5 19 9 11 29 -5 -13 -6 -49 -25 20 -55 -1 2 5 -37 48 28 -8 24 -20 87 -32 0 38 28 35 63 -1 0 112 34 -12 -17 -3 -1 30 23 8 122 21 -3 47 26 48 81 33 47 104 -23 -26 -10 51 32 23 42 15 58 45 31 97 -33 74 -110 47 58 107 65 -22 21 -34 92 41 20 26 -23 46 7 34 -35 65 32 72 41 4 18 -6 57 43 45 38 24 43 64 19 51 23 45 -15 -63 -17 31 14 21 55 67 -5 99 55 -17 57 -11 7 51 1 -10 30 5 45 -28 20 38 -21 20 -51 89 65 16 -57 52 58 -22 -14 -26 18 -28 -21 22 -40 3 15 15 4 -45 -20 -30 0 52 8 26 -9 1 29 -59 -7 7 7 -29 15 18 12 57 39 47 -9 -53 23 -15 17 13 48 6 1 -18 -50 -7 -36 17 -5 -65 -12 -15 19 25 -27 76 27 15 52 -11 7 -10 47 -1 -37 -6 52 -10 -12 -42 34 60 13 25 12 -3 -27 -13 -6 4 -61 -39 -31 -16 19 -32 -43 29 -30 47 12 -9 -13 6 -24 12 -1 49 -8 -15 10 -17 -5 -2 -13 -10 -18 41 -28 4 -40 8 4 48 -29 31 5 -44 -76 -45 -34 -16 36 -3 62 11 -8 -24 14 -17 -22 -57 -13 7 -5 -14 -14 25 -66 -50 -19 -32 0 10 48 35 13 2 -3 -36 -20 38 49 -2 4 25 -23 57 31 52 2 16 -27 4 51 10 -31 -7 -5 10 6 17 32 -37 75 22 9 121 14 -27 -25 22 38 78 66 33 -19 52 81 49 24 66 26 80 32 47 -101 75 -58 54 44 33 52 6 -15 11 36 -30 28 52 12 7 35 -28 60 -73 -42 5 91 -17 29 -8 7 27 4 22 43 51 17 92 -48 45 -41 -42 -46 37 -60 19 51 8 42 18 -35 73 -33 26 -10 74 59 58 101 64 36 -43 48 123 62 58 46 31 -6 15 64 33 8 -79 83 -15 -3 6 20 -84 24 -1 33 6 12 -62 55 14 9 -19 -27 45 76 6 -18 2 -42 84 16 16 17 -13 -57 56 -65 -38 -16 -43 -33 -40 -33 -45 -2 -25 32 16 -28 90 -6 -46 3 -86 15 -11 60 15 17 -61 -12 10 20 -47 91 66 20 -47 2 37 -29 16 -3 43 -21 16 16 49 18 -34 35 2 13 -92 9 -40 -15 -75 127 6 -7 -3 -34 27 -5 -6 39 -8 -68 -15 -55 25 -19 -40 21 -89 58 20 5 -24 8 -24 -6 -20 10 -9 -35 5 7 10 -34 -30 -27 -28 -3 4 7 19 35 -16 2 -1 4 32 -83 58 -9 14 -5 -15 -9 -29 8 -57 8 21 -27 -8 -16 -7 6 13 26 21 -2 -9 51 40 24 -26 30 -3 27 -3 10 -21 -25 1 -17 21 13 8 13 -5 -4 24 -22 -34 11 -24 9 -36 -6 18 -22 -22 12 3 26 7 26 -19 21 43 -41 -16 -17 0 -21 -6 8 -2 40 -7 -16 10 40 -34 28 7 14 63 90 0 -35 -43 56 -16 79 29 -71 22 -45 44 6 43 -18 19 -29 -25 118 3 34 38 20 19 -25 -75 -22 -2 -25 -29 28 66 12 93 24 -18 -9 10 14 -15 13 10 96 59 -45 93 51 10 21 11 26 -27 17 -15 11 16 -9 5 70 -27 64 40 29 31 -2 32 18 -10 -11 -21 16 52 -13 50 107 93 -22 -44 40 -2 -65 46 13 -20 56 -12 12 52 -46 -17 57 48 -6 -14 -50 49 40 25 37 -23 -19 30 40 3 10 10 -24 -1 -19 -29 -11 6 -70 -30 6 28 9 36 26 21 -72 39 25 -12 -11 -15 2 67 32 0 -27 -7 -2 3 41 72 11 -23 3 38 -38 33 -9 84 -20 4 7 -7 -128 -1 61 -30 -16 26 -1 63 -80 4 -13 40 -3 12 -4 -26 -6 -25 2 -43 15 26 -23 43 -69 1 21 52 6 -19 -44 -55 12 16 -3 16 -22 15 30 34 14 26 -23 -43 19 -30 1 -14 -16 -21 24 7 48 -62 4 -28 -46 3 -15 -1 -1 49 -30 -60 -6 35 -35 3 1 -1 3 -2 32 -28 6 19 27 -9 -43 13 -43 -11 17 14 -32 -22 31 15 28 -95 -8 -13 52 -24 23 14 -2 -33 10 -8 -7 -3 -28 8 -10 8 -5 -9 -23 3 -29 -31 53 -27 11 -9 35 15 19 -22 0 -16 -32 -19 -10 26 -8 44 -39 -13 -61 49 -5 -87 10 -44 27 7 10 26 -18 -44 37 13 15 16 -9 -6 38 2 -23 19 -24 43 15 3 -1 -1 -61 28 -17 -28 -15 34 78 108 -17 -9 -9 -86 4 5 -62 36 -39 10 17 -9 -16 -47 6 24 -42 8 71 -36 34 6 33 -59 -7 -1 -38 -38 -1 -25 -6 -34 -11 23 -61 15 33 127 -54 13 36 52 -38 -110 35 -6 32 -28 11 45 -44 102 -9 75 -61 -22 39 93 11 66 28 -40 -25 32 7 -59 0 46 -28 -71 44 74 69 79 -35 16 13 -1 -43 -13 28 -21 5 -10 -4 12 82 1 -38 51 -6 -55 -15 -6 -55 49 -15 -1 -12 50 5 48 9 42 -11 -64 -26 -41 20 13 -2 70 -10 -11 61 2 9 71 -19 -14 62 66 29 26 -61 27 13 81 20 48 37 -10 -75 -7 -15 -32 46 57 5 -8 10 54 -42 74 2 -36 -11 63 28 39 6 -56 71 -31 -30 9 -25 -17 14 17 25 -7 -25 30 -5 8 -14 -9 18 -12 -33 -30 72 3 38 -23 18 41 24 36 1 42 -8 -18 45 -16 -45 -44 66 3 21 15 -10 -27 -9 -9 26 22 -2 -5 -37 -11 -12 -28 15 -12 -57 -27 65 72 -18 -2 -14 -2 3 24 16 -42 -7 4 -41 -5 22 17 -10 -27 -13 -13 10 -13 -22 -12 -23 -24 29 -3 -5 -2 -4 -21 18 3 20 51 28 -10 24 -9 20 33 -8 -25 -34 -14 75 -71 24 35 -49 27 -61 60 7 -10 38 17 103 13 39 -81 22 5 54 -35 80 -23 124 -30 11 -37 35 -21 71 63 26 -21 29 27 19 43 49 7 41 -23 -69 -19 -86 -12 6 -11 22 17 18 -63 21 32 83 38 53 59 48 -56 32 75 -12 68 -18 -77 -8 11 -34 69 20 47 28 -67 -6 6 1 -8 0 -128 -5 8 11 -21 -55 46 -34 59 -9 -9 -56 45 47 24 32 39 42 -14 -3 -17 -103 49 -18 -40 12 89 -8 16 32 12 -8 18 -24 -5 -45 33 -10 -7 29 55 13 -25 50 -12 -11 -12 -7 -35 -20 -42 -6 -24 11 37 -1 -71 18 -37 80 -3 22 -8 -13 -12 -17 7 -12 19 -97 7 20 -10 6 44 16 -67 6 -9 69 -32 -8 24 -11 -46 24 -33 -75 -51 -8 -14 22 17 1 31 -20 -4 -59 68 -43 -14 -24 15 -69 2 17 -12 17 77 5 61 6 -16 9 -17 9 -23 1 23 -22 -22 -18 -11 -3 -17 -18 -25 17 21 11 24 27 -33 17 7 21 -5 -16 -4 26 22 9 34 42 -8 2 -30 -13 -3 -17 4 0 -23 -34 20 19 16 52 -19 -22 46 10 -43 31 16 -18 11 50 -28 6 28 -4 1 -14 12 -22 -27 -42 31 -6 -33 11 -52 1 3 5 -17 8 -13 -6 62 12 -60 8 19 -6 -1 9 -44 5 53 -17 43 -8 -41 -22 -18 -29 -43 -13 63 15 48 -20 15 73 27 47 11 76 14 50 10 39 18 -17 -16 49 15 -4 29 -4 0 -33 62 4 13 30 -66 -20 -3 -6 31 42 -22 16 -2 19 19 13 -15 72 0 51 10 7 -3 34 -41 -51 41 101 37 23 23 80 -6 -24 -22 16 7 11 10 82 21 40 16 82 -36 -6 89 88 83 -9 14 37 20 -25 16 8 72 69 -30 49 66 -22 61 -22 -8 -51 -54 39 110 26 -37 40 -50 12 36 27 -4 43 -81 -35 10 30 -50 42 46 4 15 -6 -27 -36 -26 51 -28 -23 18 -31 -19 56 -30 -31 2 5 3 2 -55 4 15 23 -4 -50 4 26 -7 57 -21 11 -38 -6 18 -61 28 -39 -9 -41 -34 -6 -26 -4 27 -62 -48 25 6 43 -18 -61 48 10 4 -32 24 43 -17 11 -42 -29 -34 6 10 1 -6 -15 3 13 26 -36 -19 8 75 31 -9 24 48 38 -43 -18 -4 -8 -17 22 69 -18 18 -5 -12 11 -14 -40 44 -5 2 18 -15 2 10 -10 -24 13 -1 -12 -2 -31 7 22 11 -43 5 -60 8 28 10 41 -5 22 -12 38 12 13 3 4 10 -56 12 -8 27 15 -32 0 -6 -60 -30 -23 4 1 4 2 -21 54 -38 12 1 -20 -20 -40 10 1 -11 -16 16 4 -4 -17 -7 -42 11 -3 33 21 -33 11 -10 35 -3 -6 15 -18 -25 19 -3 -2 -23 52 -25 51 16 -10 39 49 93 71 1 54 -29 53 0 30 -3 -59 -122 16 14 118 68 -17 -31 -11 -107 -21 35 12 -26 38 59 -25 23 30 5 -107 64 30 41 -12 9 -49 52 -27 69 67 -22 -25 -10 50 -97 19 25 109 37 57 78 21 -53 28 -65 16 65 -94 52 27 -44 -3 8 -98 -25 -35 51 63 33 72 54 19 25 10 66 35 22 -12 -22 67 19 -46 39 -31 5 80 29 -11 17 -22 46 42 11 17 3 46 -5 60 125 -24 -24 -57 -8 -31 -39 19 -58 -24 -80 -8 -7 -43 -44 118 3 -1 -76 -61 -15 39 3 -19 -9 33 8 25 84 -28 -3 -46 -11 50 45 22 -5 22 -13 -74 -31 0 -84 -14 6 -30 1 23 19 -36 33 -71 3 -15 3 -61 -24 -67 20 36 10 -50 -49 -21 -56 21 -14 -60 29 -17 41 62 39 -81 -34 14 5 -8 51 -25 26 112 -70 56 15 -74 7 110 6 -30 -62 -71 38 19 -4 38 40 72 -53 106 7 -27 -32 23 23 11 -14 57 60 8 -12 34 -8 -13 17 -27 -6 51 38 -6 1 -63 2 -6 43 21 -14 -25 -22 50 39 -7 -5 24 -3 -3 22 5 50 3 -54 -14 20 11 7 -21 16 -52 18 9 -22 18 66 95 -50 -8 65 -20 -22 -10 -13 15 -64 -45 -33 40 6 12 -14 -29 5 -23 -8 5 51 0 47 0 -31 -22 -4 17 14 9 -34 70 10 -17 73 -24 56 56 33 16 30 -70 -41 10 -7 7 -23 -20 35 -40 32 -10 -24 -4 47 -25 54 18 -30 49 34 -3 49 -56 -20 48 -21 -105 -40 62 3 -11 40 -21 -18 15 -10 -13 -108 3 -1 -84 -37 109 12 -12 -14 16 0 -12 -95 -31 43 -49 -42 42 0 0 -16 -59 -65 30 -13 -66 29 -25 80 12 -23 -21 74 -25 37 41 12 30 12 -38 17 -20 62 -66 24 54 -50 -52 3 -11 -22 89 -37 -16 -5 -15 33 45 -79 21 22 17 -52 20 9 -12 -127 0 83 -29 24 1 25 -70 -27 -53 67 127 -39 -68 30 15 56 23 23 31 -22 21 55 -10 9 -86 56 -36 47 24 -2 52 63 -31 -100 7 71 -7 23 32 -20 -60 -21 -33 -76 -83 -40 -6 -11 36 49 -94 24 16 -70 -42 38 11 -33 -17 14 1 -16 -14 -4 -46 -2 19 -31 26 0 -69 51 -4 4 -19 71 24 77 -64 8 33 54 19 -19 4 3 26 -11 -75 -17 -7 -10 25 -9 4 -24 22 -13 -17 32 -18 16 10 25 -66 -6 -7 14 -43 49 -18 -19 0 25 0 1 24 -28 19 -13 9 16 -22 4 -22 37 -29 32 4 -12 -38 66 -4 -9 39 -2 2 4 50 -2 -19 -2 57 13 -24 -14 37 -12 23 24 -13 -29 -24 -10 -8 -42 1 8 -17 10 23 14 -19 76 -8 41 14 17 3 -63 3 8 -23 -67 15 77 -17 75 -43 15 17 20 -61 -41 -19 -36 -48 18 -4 -3 18 -2 29 -10 32 68 28 18 39 13 53 -17 12 27 -14 -24 78 79 51 42 -2 75 3 73 38 -30 7 19 41 9 48 3 7 3 70 49 89 57 11 -10 22 59 92 76 89 83 2 30 7 -62 46 61 -20 31 38 -98 -12 9 19 17 56 -47 41 -38 66 72 -7 -40 -3 -86 70 63 4 5 4 10 -8 -12 54 10 0 93 37 -51 -11 -34 -102 -37 -53 -52 27 -33 80 -104 54 -30 -60 12 -54 19 -19 -51 3 -75 -4 6 -28 52 35 -29 -20 -22 -73 -64 2 -60 27 16 -13 -29 -53 -22 121 18 126 35 -16 1 39 88 11 -7 -51 -31 19 -55 78 24 28 -66 -11 -128 39 49 -67 -85 69 58 26 -16 -71 99 18 76 -3 44 29 -79 84 -9 -25 -12 -7 125 55 -126 83 -52 -33 28 58 -40 55 -13 26 32 -5 35 -20 29 44 -39 -26 -73 -5 -7 -18 21 46 26 1 5 -23 -20 8 10 4 69 -14 74 45 14 -39 -21 -36 68 -51 7 -31 -24 -63 8 9 -24 21 -106 -59 -23 -10 21 31 -13 10 -3 -40 -7 6 27 13 21 42 52 13 45 -28 -8 20 -24 -14 -28 33 -44 10 17 -12 -30 -62 38 10 5 13 -9 14 3 19 -27 -33 6 -43 -16 -14 108 -26 41 7 -11 11 0 13 -25 1 -67 -75 5 -29 -36 25 -18 76 -15 -16 12 77 -30 -1 -69 -87 -23 -40 -6 -61 -65 18 -10 57 30 91 18 -8 3 -58 -42 -48 69 -42 -6 -18 18 -6 28 0 17 3 4 -56 9 0 -11 11 18 -29 -8 64 22 -30 40 6 52 -27 -38 -9 45 -11 -13 1 13 29 -7 27 122 15 4 -15 -39 -7 -4 16 1 -55 -37 -21 10 -4 -19 13 -116 -7 10 -45 26 -7 12 68 -72 49 52 21 76 -70 42 35 14 -41 -31 6 55 6 16 -46 31 27 -2 -77 14 42 -80 -12 -56 78 4 21 26 -7 -22 46 15 53 -16 50 4 -74 -16 -41 -1 -15 25 -10 -1 14 -4 125 2 36 52 -53 17 -45 93 -16 -56 -24 -8 4 -42 21 -52 -55 -38 -50 13 18 -38 63 -55 -31 2 -54 -55 25 -39 -26 31 17 -12 63 63 61 -27 -75 27 -27 3 -27 10 54 1 -34 59 4 12 11 -47 -45 -34 -41 -7 0 22 48 -28 -31 -64 17 -18 93 -9 -9 32 -31 73 -12 9 6 12 -4 40 13 -27 33 -38 -41 -13 -11 31 22 16 -34 22 24 -12 4 -15 -13 8 -40 -23 3 19 32 4 1 13 -8 48 11 -42 -17 64 15 18 -16 -10 -14 -7 -22 70 -10 -32 -27 10 38 7 9 -13 -3 5 -17 4 -3 3 7 -22 23 16 -42 15 -3 -12 -5 -9 -25 35 -12 11 28 -43 37 2 -2 -19 -62 -25 -5 -29 -4 30 72 53 -4 48 9 -32 25 11 15 26 27 37 -29 3 -18 4 -69 -60 28 4 -31 -33 -9 15 46 -6 37 35 -1 -44 -15 -76 35 -45 33 37 3 55 -29 -14 36 15 -64 4 23 -21 -14 -1 -6 10 44 -19 12 -121 -25 36 -28 -36 -33 22 -30 -33 -87 56 22 -127 -76 73 -32 2 39 7 33 -56 -24 -20 -13 -13 54 -65 -12 10 -23 52 33 -93 -42 -51 -46 -82 14 -70 -78 43 -65 -14 -9 19 15 63 -30 -12 1 19 67 -21 -32 13 -19 0 24 -6 14 -23 -1 -74 23 2 42 -18 -31 17 -27 -15 -8 -53 -16 19 69 -15 -52 10 2 17 12 -44 -58 -30 58 -27 -26 -63 7 3 31 -9 65 -10 78 -10 25 -12 21 -6 -15 11 21 9 -33 -43 56 38 22 -52 -10 10 -19 4 6 12 -28 -6 -50 -33 -73 9 -39 37 60 -1 7 -55 -2 20 39 -9 11 -60 -8 68 4 24 -28 40 25 11 -42 -24 36 8 1 -32 -16 -4 34 28 4 -45 -12 -31 34 27 6 0 65 4 17 30 -28 -39 29 -36 21 -50 42 15 -34 -14 26 44 -14 -17 -3 47 -5 -30 -39 19 32 -3 -6 -42 -20 16 -24 16 48 20 33 6 3 -6 6 32 5 24 18 -15 36 -51 -37 -19 22 -65 20 29 -25 -19 13 -6 40 12 -4 19 -17 5 -9 -29 0 13 0 -1 -44 -17 -38 -13 -36 45 -22 36 9 -7 8 70 41 -36 60 27 -12 39 19 64 11 36 2 47 -55 27 50 24 -46 -5 97 1 19 -16 9 -28 44 -1 -39 28 39 49 55 19 46 16 -37 -44 58 -17 -9 -1 8 26 -2 82 22 32 46 37 29 31 -15 41 -3 15 -2 4 9 61 41 0 -18 2 23 -27 16 82 61 -37 22 35 16 -45 -41 -25 69 10 17 10 6 -6 1 -7 62 42 -2 -46 15 30 0 21 15 -23 59 -4 9 -21 -25 -24 -25 -2 -15 -7 42 12 -5 -90 -2 37 -6 -44 -54 -71 -17 -20 -5 35 -29 26 -24 13 -2 27 -21 9 -2 -38 39 29 42 89 -33 10 47 68 -2 22 34 -7 -17 16 38 -27 1 -70 4 44 67 41 -7 6 52 -15 -29 -9 17 16 -22 53 60 1 4 41 55 19 39 9 7 -14 1 -31 -40 33 31 23 -57 -17 92 44 56 76 -18 16 -10 40 0 -31 33 -25 21 2 -20 9 -46 5 -73 25 -44 -4 -3 -5 11 -51 -27 40 -32 -34 -3 -42 14 44 -39 -24 -45 12 38 21 -3 -31 -10 19 -39 -15 17 10 -52 2 88 4 3 10 48 7 0 40 -34 9 -27 8 -38 39 22 -2 18 -16 -5 -32 -17 -81 3 -5 10 -94 10 -42 11 -13 -18 -3 17 -4 7 18 -4 17 1 -14 41 37 -19 -26 -15 -68 -49 -1 6 -4 53 -4 -33 20 31 23 26 69 57 35 -2 -51 22 -10 10 -58 35 -64 47 4 14 82 127 61 127 17 -64 -7 -81 68 -75 -23 -46 31 28 14 6 61 43 -18 -18 59 -21 55 84 11 26 -37 -71 -29 37 16 -16 65 26 -12 -4 27 -78 -89 64 -53 33 -48 38 5 28 -2 30 15 67 -18 24 44 -19 54 -43 -10 -1 25 3 -38 -128 16 51 3 30 89 26 20 53 32 21 33 -4 7 24 -17 24 37 48 -16 0 7 4 8 41 8 -18 8 -15 -11 -30 5 -53 5 -1 -3 3 -28 18 12 -29 29 4 -61 7 20 22 -39 17 34 -22 -36 3 28 28 -34 -14 9 -14 23 59 12 -13 -36 5 -47 -19 13 -18 57 65 50 8 50 -6 -12 20 31 -34 25 75 46 -77 14 42 41 -72 -81 -82 -7 70 88 -14 1 -18 -14 -25 -32 -20 4 25 49 30 15 -46 3 -18 -17 -18 -11 -6 18 -24 45 5 -51 -24 46 -24 -5 28 2 -7 -3 63 -19 20 32 56 29 13 24 10 43 47 -11 13 19 48 70 6 55 11 -12 27 -7 -24 3 -3 -37 -59 -8 9 2 -32 -13 -8 15 20 22 102 2 -5 13 28 -14 -13 4 6 13 -3 16 -13 -21 -3 -2 -21 14 51 7 30 10 1 48 25 -58 0 -27 22 -13 -13 -12 12 -4 38 -20 -30 -37 46 38 35 -33 5 -47 -17 -53 -8 2 15 -21 -1 -10 -7 5 12 -7 8 6 -7 -6 13 9 -23 4 11 7 -1 -17 20 -15 11 -13 6 -10 -3 -20 2 -6 -9 1 -15 21 1 -5 2 -4 -11 -3 6 -3 -22 -7 -6 -2 -1 11 -11 -7 -23 -12 1 -2 1 5 -6 2 -11 -1 -5 -11 1 -11 -3 -11 11 6 3 0 -3 -4 -22 -24 3 20 -10 -19 3 1 12 11 1 4 -12 -18 -17 10 -7 -14 -6 -13 -1 -21 16 -26 6 -10 3 0 28 -1 7 2 10 -10 -17 11 -11 11 11 18 -6 9 16 -13 10 0 11 0 -9 -6 -30 12 40 -1 -18 -10 -18 9 5 -7 -28 8 22 -1 14 3 24 -19 0 11 -3 -3 -1 -14 3 -29 12 -12 30 -8 5 1 5 0 4 -2 -3 30 -1 -5 -5 3 32 -5 2 -13 -2 -23 -15 2 28 17 -8 23 -4 -6 -22 2 -5 19 -14 6 4 -7 7 7 -4 24 11 -5 8 3 4 5 5 6 16 -2 -19 -3 14 -3 -18 -12 4 7 -8 -12 2 -1 5 -7 -13 3 10 9 9 -8 22 -2 -21 14 11 -2 1 -3 16 2 -3 7 0 8 -19 -10 0 5 7 -9 -11 -7 18 -5 8 -15 6 6 5 -2 9 -12 0 7 -12 14 7 2 17 6 -13 -21 2 5 3 -11 -4 1 6 1 6 9 7 -1 14 -11 11 8 -18 -23 -8 11 -1 -28 4 14 24 9 5 6 -5 -14 5 12 17 0 15 -1 6 17 -25 2 -24 -4 2 -33 8 21 12 -9 15 -19 29 -16 -11 -12 -19 -35 -15 12 1 -10 8 -11 -4 -3 -22 -13 -22 16 -31 1 4 23 -3 15 -9 -3 19 13 -2 5 -5 11 -18 -13 8 -1 -1 4 18 -19 -20 -13 -6 7 17 -15 15 -1 -17 2 -21 3 -25 11 -1 7 -35 11 14 -24 -17 -17 -6 -6 6 -10 13 -4 9 -23 14 -5 -19 -31 31 -42 -42 -6 35 -21 26 -3 -3 -15 1 -5 -2 56 -28 43 21 26 10 -7 16 20 -29 36 5 -11 -13 -10 8 34 -15 28 27 0 -18 -44 27 -3 -26 -9 19 13 15 27 -15 -23 15 7 45 -2 -25 6 -2 45 -22 23 -7 -25 -2 -1 -52 6 29 -7 -4 -25 -13 34 11 1 -4 -6 -20 48 29 -51 -36 -5 3 -8 5 4 32 -42 -26 -29 12 -8 3 36 19 42 1 -21 14 8 27 2 -29 -1 10 19 -6 -10 17 19 -6 -6 11 13 -1 -6 -4 29 -17 3 -12 19 20 26 -3 -14 -14 8 0 14 4 -23 -16 2 26 3 7 16 27 -1 -13 -2 -12 5 21 -6 -10 -14 7 -5 30 -25 28 1 17 -4 16 25 3 -15 -21 -20 -18 22 -2 -4 5 7 4 6 -15 -18 -4 13 18 17 -15 -4 7 -21 13 24 -7 -28 -24 0 -2 5 38 -16 -17 26 20 5 -4 -7 -12 -6 -20 -14 4 9 -19 13 -8 25 -26 2 -42 -35 -56 -9 -13 18 -12 -13 -24 -15 6 10 -9 22 -37 5 -25 -20 -2 -28 19 -12 -16 2 -18 -25 -9 34 -42 18 25 37 -15 -14 -3 -31 0 7 15 10 -2 14 -19 29 20 -31 1 14 33 -26 -17 -36 5 32 -5 -21 50 -39 -5 -42 -19 -28 -16 -10 -8 -9 -2 23 5 -36 -16 52 10 -10 -8 9 -30 -29 12 -5 11 -34 -49 -39 -47 -77 -49 -5 64 -47 8 -2 -4 12 17 -36 36 -36 -29 8 28 54 -19 -6 13 15 -2 40 -9 -26 -76 -12 -23 23 -8 3 -18 11 7 19 6 -13 -17 18 12 64 12 30 -17 -67 48 -24 -15 43 -46 7 32 2 -39 8 -5 22 15 18 -38 -7 -51 -4 4 -34 -36 -2 -19 6 -33 -33 -6 -21 -26 60 -35 28 -68 37 6 17 -32 47 9 -26 1 1 35 -24 -8 -28 6 -5 -7 -34 -1 3 -40 4 0 24 -2 -5 -11 50 -7 -13 -4 -19 4 5 6 36 -36 24 13 20 14 -3 -9 18 0 0 -7 14 -9 -22 -33 11 0 -25 -14 27 15 -19 -10 17 -4 15 27 -20 5 14 1 11 12 -25 18 -1 5 3 -9 27 8 -10 -8 -24 -1 -68 -22 -13 24 1 2 -7 2 0 -3 22 16 -9 -7 17 11 -6 -5 -25 14 4 -23 7 8 -26 40 12 -21 -5 10 32 -4 -34 -46 23 24 -9 -5 4 8 -14 13 8 17 -1 -35 16 -90 -8 15 53 -10 52 10 16 -13 6 7 31 4 78 -3 -60 -15 -12 -3 24 -7 21 -13 35 21 -26 -3 -14 14 2 -44 26 -2 -35 23 19 30 4 6 18 -25 16 12 9 35 -7 -8 26 2 -6 -7 12 11 4 9 -12 17 -36 0 20 39 -9 -23 -36 -5 7 -12 22 28 61 11 26 -36 -21 10 8 -14 10 47 7 -23 6 13 4 31 45 12 -9 27 7 -28 27 57 -17 31 26 7 -45 -6 -29 -15 -2 -43 -27 34 24 -20 6 29 40 -35 -38 2 -2 -20 -71 12 -22 47 -30 41 19 23 1 -5 55 -15 -38 22 1 42 8 -2 -11 -17 -1 -6 37 15 -39 48 78 -20 -11 -38 -11 50 34 15 -39 -45 26 5 -8 4 75 15 -30 36 46 76 -68 -25 21 3 24 -33 20 -31 88 42 19 -5 29 -26 8 -16 17 -37 -10 35 29 5 -8 -26 -4 -14 61 16 -41 -11 -12 21 5 -14 23 2 17 56 -15 4 -14 12 45 0 0 10 -28 -22 -12 8 3 -8 34 -8 -10 -18 21 -7 17 16 31 -5 -41 10 31 11 8 -10 -10 -23 2 -10 -8 14 -22 10 28 -4 -5 33 -12 -4 1 26 -4 0 8 5 36 23 25 15 19 -14 18 3 25 2 -21 24 -28 -2 -9 39 48 21 19 30 19 -9 17 23 -31 -26 15 7 -23 8 -39 5 -13 16 -34 0 -15 -11 41 -55 52 -12 68 24 29 8 11 -40 17 58 18 -40 39 -37 -24 9 -33 -82 -4 -9 4 16 7 -28 1 15 0 -2 -7 -41 -23 -1 -40 41 4 28 1 -23 11 26 23 -12 3 -18 -28 17 -5 -33 -19 -32 -11 -17 5 -22 13 11 -19 -5 30 -19 10 4 -11 -32 -11 -10 2 11 -27 0 6 -13 -28 22 1 -79 -13 90 5 -23 21 3 26 46 22 -50 6 41 37 -4 -7 -21 15 29 3 -4 -46 -8 -20 8 -18 -64 -25 57 11 67 -15 -10 15 57 -74 15 -23 -35 -72 29 28 -9 30 -8 15 -25 -55 7 -6 7 -51 3 -19 52 14 -14 26 58 23 0 -5 25 -57 28 25 -20 -7 118 -17 5 30 -7 0 -46 17 -33 -10 -10 1 -74 -50 -18 26 15 42 -10 -91 -18 -80 -34 33 -1 -11 -39 -36 -55 6 -32 -7 23 0 -34 16 21 12 36 -72 -2 3 -5 24 8 -27 0 -3 -5 -10 -4 1 20 -3 36 -28 6 -12 47 4 -2 0 20 0 -17 8 69 0 -12 -44 14 -14 28 -28 -14 -8 -3 0 1 -8 6 19 -3 13 10 19 -20 1 12 2 4 10 -1 23 -6 -10 -30 17 7 17 -5 10 -8 50 12 -6 13 4 19 16 -17 -7 -5 11 -2 41 -25 -58 13 -10 22 22 26 16 37 14 16 -14 37 47 -34 -1 39 -13 -22 -27 34 5 17 -31 -31 15 12 14 36 17 3 15 -22 22 1 10 -15 5 22 70 42 -47 70 28 17 -13 -28 -20 -3 -9 15 -46 0 -10 -8 -8 -1 0 -19 -15 39 -4 -7 -7 36 -2 11 -4 59 -40 -47 26 10 -2 10 -28 23 -1 -21 3 -32 -20 -51 39 15 -25 18 22 -42 15 23 9 -53 21 -5 8 17 -14 -4 28 11 13 -3 23 -41 -25 80 11 -13 -49 -5 7 -21 16 -83 -16 25 21 78 -38 -7 45 -24 -42 -3 41 -4 2 -33 17 49 32 -13 39 -49 -38 -21 -30 -73 -9 16 1 -27 -11 9 -76 5 18 -79 15 15 -22 22 -77 59 -24 18 26 -90 -20 0 -10 -15 28 27 4 -6 24 52 21 -2 -16 -3 10 -9 44 -6 -25 23 34 29 -29 1 73 -22 57 -9 23 -37 -42 45 115 -18 97 -3 -14 -28 -15 23 -45 -59 56 -29 -18 17 -1 10 -6 -5 -7 56 -47 15 6 35 8 -34 35 26 8 -23 -20 2 15 -26 -12 -27 3 -2 8 12 -17 -28 -4 -25 27 -12 13 56 -2 34 28 -7 29 19 26 11 -34 3 -37 -10 6 20 -6 27 19 12 6 12 11 16 43 14 28 2 -34 -2 -12 -3 -36 -57 -12 0 -4 -12 33 0 -31 -15 37 -10 -34 9 23 -6 12 -4 -3 -27 50 -8 14 -15 -56 2 42 42 55 80 -84 96 74 -73 -17 -3 48 -99 -59 8 -4 -2 126 -40 125 62 4 64 -18 -6 118 3 43 -127 -12 47 44 29 84 42 -32 -34 45 33 -29 123 -17 -23 75 28 -58 5 -98 17 -14 52 -55 -51 -122 64 5 -3 -127 127 29 -67 50 63 -125 45 -45 -40 -11 -53 -99 22 -80 -45 127 -102 33 127 -16 24 3 98 -104 -29 61 20 40 124 -70 -22 -50 -68 -35 -117 -36 -2 -2 -119 27 18 -18 112 -22 -43 7 125 -11 -20 -80 42 -120 6 58 127 -77 55 82 -113 54 -23 39 8 -14 -83 19 73 90 -16 84 1 32 -36 -77 -45 111 61 -87 -127 27 -73 124 -35 -111 -53 -67 58 73 51 -8 -53 49 12 94 125 39 36 -11 -6 -46 98 -19 119 -128 39 -25 -62 -87 -127 -84 24 -39 -43 -40 6 -21 114 57 -71 -46 -10 -128 43 33 -49 -127 127 -128 127 -124 -128 -5 -59 127 -99 -74 36 -86 -19 20 7 -61 40 -15 29 -59 46 86 33 38 -3 -65 28 97 21 -62 3 -25 -3 29 60 -1 -127 58 -50 -32 34 -23 -40 40 -1 58 -25 90 -31 -9 41 -99 -32 -2 -126 73 -26 -66 13 -112 -108 -28 63 53 -6 43 -26 30 -20 127 -54 127 50 -16 -11 -23 27 17 95 -28 10 -10 -47 -6 -28 127 23 -56 -3 -3 -33 19 65 6 66 -20 -33 83 87 -71 68 25 0 75 18 -11 26 63 52 -7 50 -61 -79 33 -125 -16 90 122 -57 -70 -101 114 111 17 124 -10 4 -49 -25 -26 111 3 -2 -30 33 2 -100 66 32 20 -72 -56 -60 64 127 26 -89 -92 34 -62 8 -11 -28 9 -40 -63 -91 50 55 -70 -126 -14 -1 -44 64 -41 0 -127 116 -31 42 -74 -56 -37 -1 36 77 120 49 15 22 0 28 80 28 2 -123 -22 -21 9 -45 63 -127 123 -90 38 -4 -99 -40 -76 -59 66 93 -25 40 -126 99 -125 -101 70 -60 28 30 77 -44 42 -128 124 -15 -42 -81 -80 86 -85 -71 -26 -125 123 -26 57 -1 113 57 -95 44 31 58 78 17 -128 -116 -20 8 -76 3 -45 6 -52 14 -2 124 37 -54 -122 52 67 -99 -35 104 -92 125 -51 60 127 -16 -75 125 -57 121 123 21 21 -73 -13 -77 43 -54 77 127 -114 10 27 40 127 -94 92 -21 -108 58 127 -123 101 -20 41 -127 -100 -68 108 115 48 40 3 35 -24 9 -41 -21 18 -78 -66 -2 11 -56 -123 11 -50 -24 -81 -11 -32 -66 3 96 6 -35 -55 34 -40 61 61 -27 53 117 -127 -23 127 -127 29 -6 44 -19 45 -75 -58 27 -86 81 -32 -122 -85 35 76 -63 78 -107 -26 127 -57 -61 -20 34 13 -51 11 118 34 13 -83 -37 90 125 -42 85 72 1 45 -41 0 64 52 -63 106 -32 61 -59 -61 71 35 -8 7 87 -114 -51 -11 -42 80 -110 82 101 -3 -95 52 -14 -13 -13 -124 -28 41 -43 -62 61 -82 22 -3 123 14 -44 -6 -36 12 -38 44 -37 69 -5 35 -27 -123 14 107 58 7 55 -122 -53 -29 55 -14 2 -25 28 81 -49 -54 -91 -31 -21 -21 98 -55 89 125 -118 28 -103 48 -88 -57 71 -48 -46 -51 -96 -105 -98 27 -63 -59 -68 18 104 74 58 -50 -62 -9 32 -40 58 -90 -128 -13 -23 -33 -118 -16 109 -117 19 -77 125 -24 -54 -7 126 37 3 22 105 -112 -45 -41 75 75 65 124 -44 -68 -77 -123 -55 -128 -76 38 0 -29 119 -103 -125 97 43 -111 -8 -30 -57 -13 53 -82 -78 -43 -101 -49 -46 -29 27 35 85 -67 127 75 47 68 -126 -6 -49 -27 -68 60 -128 -82 87 -39 77 -30 4 55 15 32 -95 -6 16 -2 -102 -57 -66 -48 -34 -4 61 -80 -11 -122 -66 -73 -105 -37 124 -38 47 62 -40 -84 -34 -40 -66 26 116 58 -15 25 -48 -104 -32 46 31 -68 -103 4 36 24 -30 -127 80 -74 -25 62 -6 21 89 25 14 66 -34 -81 -6 -34 -52 -19 -14 -11 39 -47 -38 95 -1 43 -36 3 -20 -63 -38 85 40 -88 -17 -25 -77 22 46 70 -7 89 42 20 -118 -21 -97 28 -22 57 71 5 69 -69 119 -21 46 11 -14 -24 45 69 18 -27 -32 -28 -25 6 -36 20 3 33 -81 44 -65 91 89 37 8 33 55 42 -65 53 -123 -104 109 -51 36 12 61 -3 -109 7 -125 35 60 -91 -23 -8 92 -26 124 105 -65 21 -126 -122 -54 96 -48 1 -121 72 45 -29 109 57 15 -92 -127 -106 -73 28 86 -125 73 -1 127 50 -16 31 -80 -127 16 -43 20 -125 8 -65 122 -23 -73 -50 -9 -40 127 -18 -32 -58 -52 -8 -45 -117 -92 -18 -101 -35 116 125 10 80 28 -10 47 66 61 -28 -128 -105 43 -31 -125 98 -63 -98 20 -125 60 -85 32 -50 -127 29 97 127 16 -128 -83 77 -128 -3 112 9 -126 11 24 -7 -71 74 -51 102 -20 18 75 -128 11 52 -126 7 36 27 -127 58 11 123 126 -127 43 127 7 -28 -27 -61 4 -56 122 -58 -72 60 8 127 124 -36 117 122 127 -72 5 42 58 54 -122 -92 -71 82 27 -57 12 -21 -46 -41 17 -99 -36 57 22 49 -11 36 -103 61 86 -4 126 12 125 -54 -120 -87 -67 65 101 35 33 1 -125 62 37 30 -89 55 16 -17 -49 -111 -43 64 77 -126 -80 -1 -34 65 21 44 39 32 -71 67 -10 -121 -65 34 -59 75 -44 -119 -66 27 -46 -56 81 4 56 -126 5 43 -20 51 -33 -10 -49 -37 -118 67 126 101 -5 6 33 57 87 -56 -45 -121 -41 -36 105 22 -19 -59 125 55 -20 -9 56 81 58 55 20 -115 -38 45 -121 -63 23 4 -28 71 -46 86 -104 71 85 18 31 -25 18 58 -53 64 -53 10 75 77 -31 125 46 -127 -118 -5 -27 74 16 8 -122 103 115 22 -71 95 -32 -86 10 -25 42 -105 -6 55 -6 123 74 22 123 91 -7 -26 -127 8 -31 -33 -58 37 107 -22 127 74 77 -119 37 -8 -15 -115 61 92 -111 118 -72 28 49 30 -64 -25 127 78 -98 102 -89 118 -28 -75 43 -27 -79 -34 19 -13 -59 60 -92 -82 17 109 -57 82 -128 120 -50 121 -114 -30 -93 48 -67 116 25 30 -28 -104 32 28 30 76 118 -128 -88 -120 -76 39 -24 -127 -126 79 28 127 -63 22 -117 -85 39 99 96 -128 113 -21 93 -52 106 116 -128 127 -20 -47 99 -120 14 -128 -29 -1 -91 -61 -118 127 106 -9 32 127 10 57 -105 -28 127 44 57 -7 -68 123 -10 -92 -123 -109 51 91 -25 116 -114 120 -39 -127 125 0 20 -56 -24 -13 -22 -74 -128 68 -25 -128 102 11 -127 76 -25 126 49 -51 -82 40 -115 -125 -80 -16 -21 31 24 36 -24 53 -69 -9 82 -2 27 -103 -70 73 -64 40 -54 39 -26 83 -103 22 13 -109 16 36 13 59 45 -28 -116 51 -5 80 97 60 58 96 10 96 -55 -65 64 0 79 -20 -69 -26 25 110 124 6 -77 48 -96 -60 -26 -127 -23 67 127 61 76 -66 115 -22 -23 105 -15 40 -68 117 14 116 8 105 -43 45 12 -12 -53 17 -127 -109 105 127 -8 -24 81 19 -17 65 -54 5 -14 69 122 -30 1 -121 -126 -81 -121 -110 -90 -35 -50 -1 19 62 -7 80 -30 -12 21 82 -103 56 121 -37 76 -87 -125 -121 -87 -128 -91 127 -37 -79 114 -21 -96 -122 73 -52 -125 82 36 -45 50 -126 109 -91 -126 -42 101 -69 -3 103 89 68 55 123 53 120 -5 -63 -99 -15 -28 101 -72 -69 127 -32 35 95 -127 -123 -126 105 3 -124 44 -79 -127 -33 -127 -101 -6 42 -87 34 75 -36 -111 -47 22 -26 -123 127 127 20 -122 76 45 68 120 46 -114 -114 -27 -99 27 115 -52 -102 -38 -115 10 -29 127 -92 99 18 -60 -29 82 50 62 -65 76 -46 53 74 14 127 -100 124 -127 -115 71 -21 -28 -23 31 101 73 81 126 -110 -53 121 80 -45 125 -1 27 -128 -56 -124 -48 -40 45 44 67 -43 -12 1 -11 66 127 -48 -62 35 116 -85 -21 117 -118 11 -15 20 17 -47 41 -12 -128 -96 -83 127 -14 21 127 83 46 66 -69 -84 69 45 103 52 -128 -5 -55 49 44 92 -19 40 42 -30 8 87 52 -88 -36 14 98 32 -2 -2 125 -43 41 28 -15 70 -10 20 26 -89 -23 -125 24 -27 65 127 60 30 -1 -101 -2 64 -29 52 -37 39 58 12 127 43 79 -100 104 -20 65 54 -22 -72 -53 -11 32 20 -9 5 5 102 3 127 48 4 28 59 -19 -18 -8 19 -128 123 17 -15 60 29 -20 26 126 -97 -119 -69 -98 -8 124 41 23 -69 -36 -99 -98 -15 -45 -32 -120 104 9 22 55 -24 45 127 -15 -2 10 127 94 -55 -54 31 -40 -107 52 113 126 -79 6 -5 127 127 8 -128 -38 -92 -53 -7 -28 -60 -127 -88 115 -44 -44 33 5 -60 -116 -2 78 -52 88 111 95 -66 93 127 -55 25 -128 36 -58 68 -127 -67 122 -101 11 -63 -125 38 -22 103 9 6 -39 -71 -127 -27 13 17 -117 15 -79 -49 -126 26 29 69 -39 -28 8 -53 -2 127 -8 -27 60 -92 -125 -116 48 70 -64 -8 113 11 -103 -62 71 112 88 44 -71 127 127 -111 -5 -30 -103 -80 -75 18 -65 127 -127 29 36 -37 -70 4 59 -74 91 -53 127 -22 66 -27 35 127 13 41 127 5 33 57 -43 -127 -73 73 36 81 126 0 -94 -4 -73 -128 -121 7 -128 8 54 27 11 -49 -32 -108 126 -72 -123 -19 -87 125 125 77 5 -123 -119 40 105 -87 -74 -52 -122 109 -8 -78 -127 69 102 -41 23 -61 67 38 -30 29 -111 29 -95 -17 39 53 -15 17 -89 31 7 65 -33 71 116 51 44 114 -75 22 36 110 -88 19 -43 122 47 91 2 -61 -54 38 8 0 11 -11 26 -37 43 -89 -95 91 -15 -96 4 -17 79 30 31 73 122 19 34 -6 40 0 127 21 7 0 -25 12 77 72 -125 -71 91 -100 40 54 -128 -83 -13 32 -1 87 121 -93 82 125 -11 -69 -100 -119 68 120 -100 4 50 41 127 39 107 -126 -111 18 39 -54 69 -100 116 15 67 11 -46 25 38 -128 -61 -102 -126 -8 54 53 8 -90 24 6 125 127 16 127 -38 -108 -50 -124 73 -96 -86 -120 124 -114 18 68 76 -19 61 127 -92 41 127 -3 45 -11 127 126 -123 -73 -127 -43 -30 123 -125 8 98 43 70 95 -28 -85 20 -124 -16 92 0 -5 -128 -55 99 123 -40 -23 -80 39 -68 -4 -59 -12 27 -12 19 -36 -47 2 127 -123 121 -124 -113 -120 -125 117 -127 -123 -54 86 33 117 11 -1 127 119 -99 4 41 -114 -63 -2 58 -30 -127 -125 -127 8 -125 -128 54 20 -55 20 11 -128 -122 0 127 125 127 127 94 118 -50 -128 127 -17 119 -52 -97 -111 13 -128 125 127 127 98 -70 111 101 -127 112 -47 -69 -64 47 65 -84 4 -66 78 14 19 -91 20 -44 -82 16 -26 -59 121 116 -66 -14 55 -127 -47 -34 24 8 2 -18 -127 -18 48 -124 -49 -15 37 43 9 -46 63 -30 -16 -18 46 42 9 31 -65 51 92 -52 81 -104 107 -101 -46 117 100 -4 -6 -126 -6 -56 -127 42 -14 -42 99 -16 8 -64 21 47 126 46 -89 -27 -107 113 120 -1 35 34 -96 -72 40 -33 4 51 38 -45 92 43 -92 13 35 9 5 25 -14 -5 127 -65 47 -98 4 55 -25 -128 -89 -63 36 -64 44 87 -6 124 -83 -23 -45 -69 -37 -25 23 73 114 -82 -128 -32 98 -89 -93 0 127 -126 -103 -85 -23 13 114 -63 -115 -106 -41 23 -12 106 -46 127 -30 46 -121 -118 46 82 31 -128 22 -120 -121 78 106 39 35 29 -33 -125 -126 123 123 -128 -34 -119 -94 -127 127 -2 -128 70 28 41 -88 124 -13 -67 122 -98 -71 -21 35 -127 70 -65 2 124 -38 -40 -85 -40 20 -23 -12 61 56 -128 11 49 127 -127 118 -125 -82 67 127 -26 96 -72 52 -63 -11 -111 -126 -15 105 20 26 16 -87 -29 108 84 47 -99 121 127 47 -13 54 126 -25 -6 73 41 56 -31 -46 33 125 -122 -89 82 127 23 -63 127 126 -105 -46 -91 -117 39 123 126 82 125 65 24 127 127 -89 127 -54 70 -122 125 5 16 127 -13 20 127 -127 121 -2 4 10 6 -97 99 48 -127 31 109 -31 53 -125 101 -125 -16 -98 -65 -65 -125 -126 74 92 -100 -25 59 0 -128 19 38 -39 -122 -127 -75 -123 -17 111 -124 -121 -9 64 34 49 -123 40 -3 16 23 66 -16 -123 -26 -36 125 102 89 -34 -123 52 -2 -116 -1 100 57 -128 126 -87 -74 124 57 -116 6 16 15 20 -44 28 81 99 6 9 62 55 -92 82 77 -2 -36 -122 -72 -127 75 12 96 59 6 -55 77 58 64 -49 -122 -42 126 121 -54 64 -52 126 79 -46 28 -33 -128 -50 127 -127 -128 -38 100 -75 23 53 96 -107 21 -6 -13 -107 -50 -67 -67 -128 111 127 -127 -107 60 65 -106 81 95 127 12 -52 -81 50 127 45 117 18 -10 70 -104 36 30 57 -32 51 16 80 -128 -21 21 124 70 85 12 100 -41 -28 -126 -128 111 70 89 -32 -69 -90 100 125 -101 41 8 -3 68 -125 33 94 11 -44 49 -5 52 -121 56 118 -125 -98 127 -79 -4 -17 3 109 -70 119 -57 122 -125 10 -93 -93 15 38 -108 127 -3 91 -104 -105 -23 51 -23 -42 -92 63 -67 -66 20 -108 -35 73 -122 -125 41 93 -71 88 122 101 -13 -98 66 55 -120 -128 40 0 58 -81 56 124 96 13 90 22 127 -61 125 -117 -105 68 -91 -112 5 96 119 121 108 -67 -89 -5 -40 -7 8 -113 66 -92 4 -66 17 -58 -90 -127 127 76 -72 -61 83 -21 -128 -57 118 66 -127 46 -54 36 103 127 30 92 -128 54 -97 80 112 62 -51 38 -13 47 -127 -107 -125 -79 -106 -66 -118 20 -11 -18 63 92 62 -17 -117 -29 -4 29 -74 20 66 -41 -42 -107 -40 -37 40 60 7 -62 -96 100 124 15 -30 -39 -103 112 -40 -95 126 -33 -110 -86 4 -91 68 67 9 -27 -127 -121 50 -77 40 22 -26 -31 -58 105 125 -7 61 -124 14 84 -45 112 44 31 41 71 -113 52 -44 14 -124 -18 -27 3 -1 85 -72 -29 -26 -11 -32 9 -128 -32 36 -4 37 -30 33 39 -20 71 -49 -101 -64 75 -21 -38 41 -128 20 11 -20 123 -89 -86 -115 41 54 -62 127 -20 -42 -16 122 -116 -123 1 -29 -81 65 -82 122 127 -125 -112 -93 -128 -88 -112 117 -127 -27 -42 125 73 -121 -126 57 37 -105 -127 69 -77 122 122 124 -94 -105 83 -34 0 126 81 52 99 -14 127 -128 -127 -81 86 -26 -47 -87 -128 127 -116 127 10 38 -25 -6 125 127 -90 126 -3 -128 121 -59 -124 -126 -4 -23 -20 15 -12 -84 127 -15 98 23 -82 -44 18 -28 48 -52 67 -126 -114 -127 120 53 -39 -33 62 120 108 127 127 -128 127 -94 127 54 61 -94 -14 -54 -103 -121 119 -126 127 -127 26 120 -69 127 73 86 -67 117 95 123 38 36 126 11 112 55 35 82 -16 62 51 -3 -126 -58 -124 58 127 127 86 -71 10 37 11 126 -115 6 -49 -114 15 31 -98 13 -32 -9 -124 37 -126 15 43 -60 -61 -3 -43 -9 97 -113 97 -126 -47 -70 -6 -28 -22 -123 24 -46 -38 47 -19 104 -17 59 -4 -85 19 -13 64 -116 90 56 -122 76 43 -126 124 -98 -97 -19 13 -110 -81 106 29 101 -128 -89 -97 -101 52 -11 -34 15 1 12 7 -96 -22 111 -80 27 -34 1 -127 96 69 127 32 61 -57 -42 0 -121 -10 20 -5 54 -7 77 2 73 -51 30 -128 -23 67 -71 -31 69 -106 -26 -119 30 -30 -127 -52 -39 -36 69 86 7 33 -48 65 -6 73 82 -15 23 90 -123 -21 40 80 9 -45 -24 -18 -128 -72 73 -114 92 26 -37 126 10 50 14 35 -13 127 -14 127 127 92 -127 -52 67 -127 122 24 125 15 -68 20 47 -110 -60 115 -22 -128 41 -126 -111 13 113 86 -97 -79 -110 127 -70 -60 127 6 125 -30 98 -17 -107 93 -126 -46 -63 89 -127 -127 -1 -7 116 -91 8 -54 -114 54 -31 -10 -1 -36 -128 80 110 125 -110 -62 -127 -67 126 -74 57 -92 47 103 -12 -104 88 -15 -35 29 -128 125 30 -9 74 127 74 120 -97 -28 113 14 19 10 32 -91 -124 127 -60 20 44 -57 -42 127 -127 -59 -127 127 -128 -128 124 127 69 92 21 -25 36 -126 127 127 68 33 122 92 28 22 126 -52 -20 9 23 -123 119 -111 92 127 115 -24 19 53 -15 -125 107 -126 -125 76 52 -23 -70 -8 43 -121 112 124 -120 -59 -23 -128 -128 51 -124 116 127 127 115 68 -125 -93 6 119 31 -73 -124 -109 -1 -127 101 -126 35 -6 -100 44 70 -40 -20 -91 -17 -20 40 113 64 -28 -115 126 -76 19 -14 45 124 -36 118 -24 98 -127 -128 42 -122 26 102 -8 5 -21 106 81 47 -124 -14 -73 -62 -72 -33 -64 -117 -24 122 -123 -30 -32 -64 -123 -103 119 119 10 97 100 -59 -114 2 124 -24 -109 55 83 -30 123 -38 -79 28 83 45 28 -127 -59 8 35 -91 -119 100 112 68 -62 68 -85 7 6 -65 -41 -127 79 6 -46 74 -128 111 4 -10 -38 64 -55 59 12 -9 -115 14 -122 39 127 -105 71 127 113 34 98 115 123 -61 -42 55 -7 36 -97 56 -111 -41 -103 -76 14 -125 90 62 -44 37 25 -119 -102 -41 68 -62 127 123 3 36 47 18 40 127 -89 16 102 -96 -37 16 82 -7 125 -52 -98 52 25 126 -64 40 -123 -71 -101 7 -18 -127 -119 20 48 -124 -83 -55 127 90 -34 -51 -18 127 0 -8 29 -101 35 48 66 -27 90 74 -128 65 123 -1 -44 -17 -101 -111 126 48 35 -96 -103 -23 -5 -53 -50 -31 99 25 33 25 -38 -48 117 -55 -29 34 -69 59 -47 -95 10 -112 76 109 127 -128 -92 -86 -128 75 -66 42 -78 51 24 -35 107 9 -126 43 104 127 7 -33 127 -37 -29 -34 21 82 -27 118 -125 -123 100 -107 -4 -44 -125 88 -66 -51 125 -74 -39 -105 -61 108 30 29 -33 -21 22 127 32 -69 4 -87 -30 -100 -126 -7 35 -128 17 -105 -103 46 -11 -10 -20 73 4 43 15 127 -5 85 -124 -27 -69 12 72 72 76 13 -57 64 -15 -68 47 -128 27 38 57 -55 -21 -17 -74 111 64 -4 -7 -75 -127 5 -21 40 -12 20 -75 26 9 -21 45 -50 -55 -17 78 -41 -49 60 -36 33 -8 -11 29 42 33 -94 4 44 42 -14 104 -65 -19 -128 72 -28 121 -51 -98 -79 -38 -38 -8 -13 -104 -23 24 112 118 89 -117 22 -73 -1 116 127 -2 103 125 -68 -89 127 -26 -101 69 -112 101 34 -114 -35 126 -80 -124 125 88 -4 126 41 -47 43 -127 -126 -74 -96 110 -1 -44 -32 -10 37 96 -127 -127 121 -101 88 65 103 -123 70 22 -26 27 -44 120 -62 80 40 125 -34 16 -41 -88 -108 38 -93 121 -58 -78 40 76 41 -18 -125 126 52 2 0 -63 -99 64 -43 70 -126 -127 -47 121 -104 -121 -41 119 8 -10 62 -91 -126 -99 70 82 120 -1 -46 -128 -11 -127 -2 80 81 49 -76 15 -66 111 4 19 -102 -126 -128 127 -78 -108 58 -16 127 -55 -57 -105 127 112 -25 -32 106 2 -86 -126 39 105 -127 126 -110 -126 -128 -127 -39 -40 -79 -35 110 -110 95 -122 -70 35 37 -125 117 101 -40 -127 3 81 -121 84 127 127 33 102 -13 -17 23 -32 49 62 -44 -108 -124 -124 121 -41 -99 58 49 -66 37 108 -51 127 127 -43 -113 -25 126 127 -36 15 -114 -12 -126 -63 -110 -118 43 -43 -59 7 -63 18 -35 127 55 24 125 -126 -32 -128 -124 77 -115 66 -110 56 -56 -127 127 48 -72 -118 -122 -88 5 49 -88 -76 54 0 31 -128 127 -127 -48 8 30 46 -16 11 -76 25 -26 41 6 -123 127 17 61 -20 56 20 -20 53 -115 -127 -9 -55 -46 98 22 23 -109 115 -35 -111 -127 -83 0 -22 39 -57 -125 -87 124 -103 35 -69 127 -96 -85 127 -110 -115 -72 -128 92 54 10 24 56 -17 37 88 116 106 -44 36 -13 60 62 -128 126 110 -6 -17 24 30 19 -108 70 10 118 -73 82 -71 -31 66 -112 -114 127 48 127 16 -31 -108 120 106 114 -24 105 11 -17 -89 -19 -25 112 116 19 -121 -17 1 -22 -75 -24 46 127 -71 -69 86 5 19 44 -94 -107 -70 -128 -112 -106 112 -105 -86 -102 67 -31 6 50 -33 -7 -125 -119 4 -21 -80 113 -43 -68 -12 -54 6 -128 -80 -72 -20 126 39 127 -102 126 126 -114 -122 -126 52 -73 12 15 -94 -87 82 120 -127 -9 106 104 56 124 -74 -97 88 -119 -34 -66 -43 90 -42 -45 -121 -84 4 82 107 -7 -118 127 -4 -58 70 -65 -124 -85 -68 -30 18 -31 -110 -126 -126 127 15 45 -126 -40 48 20 70 -125 8 103 -126 10 -18 16 27 55 127 110 -85 -125 21 -113 72 127 37 124 -127 101 -10 127 96 126 106 -77 116 -62 -21 -52 50 -121 -2 -46 -44 -70 3 -17 48 -102 -32 -36 36 12 -49 103 -20 126 -89 45 -115 -58 -99 76 -9 8 -45 59 -29 -52 10 -118 -121 -54 -57 -30 -28 -127 72 81 -125 -41 -110 -128 -121 -16 118 31 -128 -61 -18 79 -62 -118 14 66 -126 -23 -101 -112 -68 -62 -53 14 -127 107 -115 121 127 84 -47 79 -26 81 22 58 -63 -120 -61 107 32 -127 94 -128 -128 126 -93 7 -125 126 7 42 -21 -125 52 -128 -87 10 89 11 11 74 119 -14 -14 70 76 126 39 120 12 -74 -127 102 127 6 -8 -125 67 45 -11 117 38 81 -36 27 34 121 -128 -120 -25 -127 -58 -64 -111 53 -15 -128 67 -16 -19 127 -11 -108 68 108 -10 114 87 94 57 -81 -92 28 -128 99 79 -74 65 109 -18 -37 63 51 88 -93 -54 -122 -42 123 -126 -64 -126 -64 -69 -47 -83 -40 -127 10 -123 -120 62 125 -13 115 -128 -128 -21 -118 -125 127 77 -4 118 -38 -34 109 127 -127 65 -12 29 -11 123 -2 90 -118 73 23 125 1 -127 109 -128 -128 -96 -126 -14 -41 37 -127 127 -19 127 -22 -12 -62 2 -123 -127 127 -128 -125 120 -128 -126 127 -3 108 99 78 -80 39 -99 113 -111 127 124 11 1 -11 -24 110 -110 127 -66 -80 66 17 -119 127 -53 -3 -5 -26 126 -127 -28 25 -98 34 118 -17 -127 127 127 38 -19 83 -128 -25 5 39 -35 -121 -127 -2 -70 -52 28 127 48 15 127 -94 -82 39 65 58 92 19 121 126 127 50 86 14 -51 27 56 47 127 126 32 33 124 -103 21 50 110 -118 -97 67 29 -84 8 127 18 -28 -19 -37 -8 119 1 58 -103 -59 -34 -27 43 -43 107 -77 127 119 -96 108 33 -5 12 -62 40 46 124 125 -39 22 -19 -4 126 -53 -38 -59 5 -118 102 60 -21 124 67 -19 121 123 127 0 33 -19 0 -32 -7 -1 -72 -58 -44 -5 23 3 35 -5 31 77 11 -23 -37 -3 -22 -10 10 -41 -22 33 19 22 16 -16 -60 -24 14 8 -25 41 3 -91 20 54 -51 -40 33 -71 -94 -10 -25 -26 5 -77 39 13 38 18 22 31 -75 4 -24 -61 -7 11 39 -33 -21 20 3 0 -8 13 48 -33 60 -8 60 1 -65 -65 -60 26 18 27 16 7 -8 -17 50 24 -3 31 -32 -55 -2 -52 63 4 36 -52 -127 -35 -63 -76 32 73 31 -37 33 12 -89 -94 -57 -69 -12 50 -10 -85 11 -52 108 -44 77 -81 -2 -66 -13 -123 31 -2 -17 -9 16 -128 39 -42 -3 -117 35 127 9 123 -71 81 -26 16 79 -108 67 41 -80 2 -128 -14 -41 72 -8 -128 -41 -43 17 11 -65 -41 127 -27 -73 -64 -5 114 -126 -25 22 76 -84 49 127 101 59 -67 61 55 -51 -127 4 -17 60 -39 63 7 -19 51 109 13 90 -30 125 -28 36 13 15 -77 -13 -24 127 37 0 35 121 6 -20 39 -128 -19 -50 6 -56 -18 52 -16 -12 -13 4 51 28 -48 -18 -67 123 43 -11 -47 39 127 -23 8 30 -16 -108 12 -25 40 10 58 -6 19 52 -17 -19 37 -8 57 36 1 -3 21 -4 67 7 -119 2 40 -39 36 44 -35 -55 40 25 -12 -20 -128 18 -126 9 127 6 -14 -36 -50 -63 -16 29 -34 57 -12 62 -29 -47 -18 -42 26 25 -70 16 -8 -22 -3 -17 2 27 -78 -2 -12 -23 -11 -43 38 -126 37 65 22 37 3 -4 -17 -34 -41 25 27 -11 39 65 -72 0 -57 -34 -49 62 55 37 -1 -39 -43 101 -27 41 -69 15 -113 -19 16 -39 11 26 70 -118 48 -4 -62 17 -10 42 4 -35 -8 -99 -14 38 36 9 27 32 -66 23 -9 21 -51 5 -10 -2 -16 127 -18 -28 -89 6 -12 39 -41 -49 3 -14 38 -62 65 -7 -30 88 -47 -121 83 -47 -99 -60 -84 -38 55 -125 101 32 -48 -33 -16 45 -123 52 98 13 116 -24 46 78 -96 32 64 -27 -43 -92 10 112 -79 -26 23 4 22 -127 126 89 -92 52 42 -23 95 39 -42 9 -78 42 102 21 12 -18 1 -9 -126 -30 -54 -90 -82 -83 -62 -121 126 -77 -83 -34 -36 127 127 -8 -25 -28 -125 29 52 -128 -128 11 41 -54 117 -52 125 -77 -119 125 84 102 -63 102 61 71 -29 -89 41 40 29 79 67 46 -89 54 11 -11 -2 12 -3 12 18 65 -39 -1 -17 -70 -67 -34 -90 -48 36 52 14 12 124 -58 49 55 -7 -17 -30 20 126 23 -97 51 126 127 4 -5 55 40 127 10 75 127 56 9 0 -20 3 8 54 -50 -22 -7 47 -116 71 -22 37 -73 -11 30 30 11 16 90 127 -78 -128 13 -60 20 -128 104 26 -101 17 124 50 -21 77 -55 2 -93 -83 30 -54 -128 -23 52 -126 -46 14 -35 -34 -58 43 125 -29 1 -71 -41 126 -18 -11 103 -125 68 -12 26 -120 76 13 -77 -25 -13 -5 87 29 42 19 -39 35 -30 127 18 -6 127 54 55 3 60 6 72 -34 25 -106 78 78 -2 -42 123 -51 -98 -45 8 -15 -25 85 -34 -29 -26 -29 52 -4 14 16 127 46 101 21 -96 30 -37 63 -13 64 -50 37 -105 46 24 -102 -8 -64 61 35 57 45 108 12 -44 84 2 -2 124 -95 39 -96 -125 -91 99 14 127 82 -126 73 25 117 -127 58 3 -97 -98 79 14 -20 44 23 51 61 105 98 -125 -125 82 0 -71 110 -8 -76 26 -63 126 107 49 -70 -63 20 127 59 17 -66 -124 127 -49 13 127 -50 -57 84 -120 -14 2 -69 1 47 -12 -84 -128 -77 55 125 -97 -20 -64 99 25 -127 -122 -118 -18 -86 127 -3 74 -112 124 64 45 -91 118 -19 -96 86 86 126 -25 47 -6 30 -127 -88 16 10 -70 -18 -22 -69 -3 5 -20 108 109 0 8 -1 124 -34 43 -9 26 -86 19 95 25 15 -13 16 50 -90 14 17 -22 -20 -80 0 9 -93 -82 40 -33 16 -119 14 44 25 69 126 -62 -39 125 37 50 29 -64 -31 -3 0 41 -6 82 75 -71 -22 11 -5 78 -114 -127 21 -81 91 -20 76 -30 67 -47 70 -26 -89 52 9 -12 4 9 21 -14 -45 -43 91 -28 -41 33 -50 54 -80 -55 -121 9 -30 17 125 -57 101 -14 -43 44 18 -6 18 -80 114 15 -108 25 39 -78 -18 50 5 21 -22 47 9 -21 -64 127 -108 40 43 36 75 73 -81 -126 12 127 -8 42 -14 26 -5 0 58 27 -40 -53 -116 61 -58 -38 -42 -47 123 -59 127 24 80 -93 -28 -10 5 35 -65 58 3 116 -27 -9 -127 -127 15 -43 -68 -60 -63 -67 -82 77 -127 33 26 25 -117 -28 108 -23 61 104 45 -28 52 54 -68 -27 -58 57 125 7 1 -81 72 -66 38 126 -14 -68 39 40 99 -54 -13 -30 55 -35 -128 -111 73 20 -41 -109 -66 127 -62 -56 -36 -18 -104 -127 57 -93 126 -45 127 -70 24 10 88 81 -104 -118 -50 127 71 67 15 -125 -45 127 -38 127 -36 17 127 127 -118 64 -125 12 -66 -20 -18 -126 -125 -72 -125 -66 -52 125 18 -123 104 62 127 -121 -23 99 -65 -17 -55 -53 -120 114 50 18 -123 69 -128 127 1 -7 -109 9 -101 29 -60 9 117 -1 47 85 89 50 29 -10 -44 -15 -35 127 18 -19 125 -55 11 7 27 11 66 -71 35 -113 90 24 4 -73 13 127 15 -73 -118 -12 -5 38 93 54 41 -33 38 117 -8 -77 2 52 96 51 -60 8 97 23 109 92 20 -43 46 -57 96 5 8 0 -27 124 45 48 127 19 -45 67 127 21 -8 36 43 56 91 -65 27 16 52 10 127 -37 46 -54 -127 42 -41 -96 -4 43 127 13 -90 -106 -116 92 -13 -46 42 -49 -32 -27 6 -22 -31 -22 125 -30 30 8 -78 65 -13 -63 43 -15 -36 127 -55 -79 -99 127 -55 127 -82 56 20 38 -46 -24 -106 43 -16 -128 -54 -54 -2 104 86 -83 92 -83 30 -28 127 127 -96 -66 -33 -64 -87 -51 -65 -52 42 28 -75 -33 6 -45 10 -106 -14 100 34 126 31 -2 -67 38 106 -13 60 2 -56 -37 45 -50 -8 -55 -89 46 -23 -126 -81 31 81 117 -121 51 73 -82 88 19 -116 30 20 18 -9 2 -7 -32 -42 -113 126 -101 127 -10 87 -52 -109 -49 -50 -128 53 -20 53 -125 45 96 -14 3 -104 114 -35 -71 126 -118 -122 -9 -83 -115 53 -23 42 32 120 44 -122 -45 37 -120 -27 59 -12 -71 127 49 -45 28 -40 95 -75 8 54 28 -128 91 21 14 -98 46 -47 127 5 -127 50 -124 -43 12 26 -14 57 -100 -128 -29 -22 58 45 32 -57 107 -55 9 17 -85 48 16 29 127 94 -94 5 -103 16 7 -30 43 -7 -29 -18 -71 -33 -13 11 12 87 -45 127 8 -19 41 127 -122 20 -125 -76 -85 126 124 127 -43 89 -28 28 63 -55 -6 -3 13 -51 30 -118 43 14 -34 56 -70 3 57 -64 71 -32 -43 114 86 -27 81 1 -26 -29 59 90 -101 48 -25 -108 28 23 19 -40 -25 31 26 -94 -52 14 -47 -113 -125 29 61 -125 -36 -4 51 -59 60 107 127 -128 94 28 86 35 -44 -26 24 23 119 33 64 -47 67 -6 -120 -79 64 6 120 100 0 -127 65 127 76 57 -127 -37 127 -2 51 -122 43 51 -45 4 44 15 84 -17 -39 -115 -15 -126 43 -23 -117 12 -33 88 4 74 -112 -35 -13 -84 -68 -122 71 -19 25 -85 91 -126 -67 81 18 -9 -19 90 73 70 -89 119 -29 -86 126 27 50 53 -110 103 -28 117 -88 19 -10 124 116 -128 -121 127 -6 46 -36 -121 62 113 110 -58 -104 -12 -17 19 -104 127 98 -56 17 -91 87 -122 73 -79 84 -102 -116 30 -23 -59 -51 -7 -30 123 -1 -15 -128 39 117 -22 -34 123 -1 126 -75 -85 -80 78 85 -51 14 -50 2 16 48 -118 -2 -68 27 124 0 -73 4 -50 -56 29 46 22 -13 70 -45 -110 -50 -26 -56 -77 107 101 53 -123 -66 97 127 -53 94 18 -121 16 3 110 17 -126 108 -33 -127 -61 -18 -15 48 -6 -22 127 2 68 12 21 -71 29 -6 -4 -127 50 66 -5 -67 48 -15 -2 -48 122 0 -13 11 1 -6 -55 -41 -19 107 74 -118 49 93 -30 -41 41 -125 51 -55 24 -126 -58 -78 -41 56 -37 22 -22 127 -58 -11 -14 127 -3 127 1 -26 -43 84 -111 64 -123 13 27 -74 -70 75 -127 -17 26 -78 7 9 32 -35 58 85 -9 65 -56 -127 53 -128 -26 -16 99 118 36 -62 97 15 -31 22 14 7 -29 -25 -43 -40 -48 -47 20 -34 -4 -50 22 -53 -11 8 -36 -42 -37 -32 -56 11 7 20 -7 -9 -5 -68 13 66 25 -15 -23 34 -8 13 -13 -56 -43 -30 -29 3 2 -18 -64 -27 89 112 -40 10 -26 -34 -45 -37 -26 -2 44 -65 -67 19 -53 -16 -33 -1 -17 70 -74 -27 -33 -72 -12 -60 -34 -11 -33 -123 25 -15 11 -42 -34 -33 28 23 -32 -35 -70 -13 -7 0 64 47 58 -81 -49 50 -49 -4 72 30 -3 51 -12 -57 -49 11 -38 14 30 -21 -128 42 6 77 -79 -57 -61 13 -34 3 -21 35 14 -37 -5 19 -87 58 -29 -13 -59 -23 88 44 13 -56 20 23 24 -10 -10 78 -3 -17 -2 -112 -6 6 36 40 -31 6 6 -28 17 -35 -72 127 -28 -121 -62 -46 80 -50 -60 97 49 -78 55 -14 120 38 -60 38 3 -25 -44 -45 37 11 -8 -8 -35 54 10 61 7 64 -18 65 4 35 -49 -25 -32 22 59 4 -17 25 8 -10 17 11 -13 9 75 -27 13 7 -29 112 -13 0 -15 -21 -12 11 -29 -20 33 -3 -47 -6 -18 74 -5 -4 -17 -67 -22 1 53 -4 1 5 40 14 39 -41 -120 56 3 -8 1 15 -2 23 3 -33 62 42 -33 -42 71 9 37 50 -5 18 11 107 -25 -64 -61 3 29 -49 76 -19 -15 -18 -22 -39 -1 19 -14 56 5 91 -43 43 15 -23 125 -47 -64 -2 -6 -26 -105 81 93 -56 82 -69 -47 -40 46 -35 72 73 -8 -1 4 120 -51 101 -34 12 54 5 19 -123 53 87 29 58 15 24 -126 72 3 52 -50 -7 12 28 -42 1 34 35 -99 -7 105 6 27 -109 -19 -74 -34 -10 -57 -34 -10 89 -6 -31 34 -91 59 -17 -33 60 -28 8 -16 7 -22 -39 -49 -56 -3 67 -8 -94 -22 -18 -10 -2 -20 -27 -103 3 -76 11 22 71 47 51 -95 30 -3 -128 126 3 -79 -13 28 -65 24 -117 49 86 9 8 52 119 -126 -10 77 -33 34 -70 11 16 71 39 -107 24 45 -107 -49 -2 -21 -3 17 8 23 -10 95 58 -30 14 21 12 -18 -43 -30 -8 -2 20 30 53 50 -117 -13 -36 -112 -96 2 25 -35 -78 -8 -58 64 -50 34 22 71 103 99 93 -48 -49 59 34 -31 -34 -48 14 56 -117 -38 -3 -10 -39 -25 -16 26 92 -10 82 8 8 -99 -30 25 -7 -31 2 28 63 12 -126 -18 23 20 2 -15 7 -69 -37 19 -44 -18 -125 10 -116 -73 -37 2 -11 -61 -95 -44 -65 -42 -32 -24 30 -53 68 19 13 -28 23 49 -42 -91 1 -30 46 86 -2 127 1 93 123 -5 -117 -4 -14 14 -26 -104 2 34 -15 70 48 17 -26 11 13 -22 -33 37 80 95 43 -48 13 101 37 -77 -13 -4 -18 23 -7 14 83 116 -19 -22 -27 97 -30 34 33 -20 52 -56 52 -6 31 -11 -123 -65 61 10 -47 10 43 71 -22 14 24 70 17 72 -41 19 -23 46 67 22 85 23 -62 69 -65 -19 80 14 2 121 -75 52 84 -30 -42 12 -71 88 58 -6 54 11 14 -58 1 -47 39 10 48 6 -8 89 -8 -67 -36 -67 -5 -62 -43 -16 22 -37 0 22 1 63 -55 -125 -38 51 -69 -23 -68 -47 68 -2 -20 -31 -36 47 -9 -39 26 -96 -22 -89 -68 -23 33 -1 97 -24 113 -50 -62 -22 58 -2 -20 52 -41 -2 -70 1 -81 18 22 15 36 -96 -34 16 -55 51 20 50 43 10 -78 80 41 3 27 -6 127 -2 -19 2 96 51 100 -25 -34 1 3 48 9 -64 -73 35 14 -4 26 58 -44 49 -20 121 58 -80 -7 51 25 -63 -95 44 5 -60 -23 -31 44 29 -20 -47 -42 -2 60 -112 73 -1 32 -17 124 40 -1 46 46 -42 -37 61 30 68 -117 -43 6 -28 -96 7 -34 81 2 -6 -73 41 67 27 13 70 41 44 27 89 20 -6 81 4 58 -20 -26 75 48 32 34 34 -19 -66 31 -38 -25 29 -31 30 32 14 -59 -5 -115 1 40 -3 7 20 0 38 -42 -60 89 -34 63 -36 7 -5 -1 0 32 49 51 48 3 -4 56 58 89 13 -111 34 13 19 -101 84 -78 17 62 112 -36 -28 66 9 -3 -19 37 -56 -61 -28 -33 17 31 -1 127 6 -44 -92 -40 -19 -90 44 -41 22 99 13 41 -125 -58 58 -4 -84 -35 70 -1 -82 -28 -25 38 71 40 108 -39 -88 34 67 -69 69 -60 127 118 -1 61 8 60 -98 -106 -55 -5 7 25 45 15 -34 29 80 -103 -16 56 -37 -123 -77 114 -20 14 -19 46 -52 31 -13 0 16 -81 -57 43 -28 32 -114 -84 -16 -3 -79 -24 109 -15 50 1 -32 -17 -116 -87 -42 -9 -102 121 -6 25 55 20 44 126 31 7 62 31 45 -96 -71 -9 87 -45 107 -32 -9 -54 -62 -5 113 -1 -2 -9 21 -58 -49 43 38 -33 -128 13 -43 56 -96 -89 -65 -4 -40 4 -67 23 -12 -85 -33 -79 73 -109 -50 35 10 52 14 -1 63 -79 68 38 62 55 4 -85 -42 42 -68 40 24 23 16 122 20 29 -64 111 -26 10 46 -123 75 -24 10 -104 19 -41 -15 -27 -67 39 85 -7 25 22 -3 -31 17 9 -32 50 52 -101 1 43 -9 102 -12 35 0 -59 -61 15 -15 65 -33 58 82 -11 125 32 -10 -57 -7 -104 3 39 -69 -32 -27 18 57 10 16 47 -41 67 127 2 0 44 23 -5 40 107 -103 23 -14 -77 35 26 7 -14 38 -19 -13 22 -92 -13 -1 75 125 20 -6 18 -6 96 37 16 6 -70 63 83 -8 46 20 32 -44 -126 47 -54 -3 64 33 93 101 -127 20 31 -43 1 85 -57 -8 37 -28 -123 64 18 -46 -125 123 7 -16 103 70 -65 51 -5 10 50 -27 -66 -51 -48 121 -13 125 -30 93 -54 49 -72 -3 10 -76 101 5 -78 43 105 124 2 -17 114 -2 -44 -33 88 -38 126 -112 -4 -62 -25 -128 -10 -89 63 63 -51 125 -40 126 -33 56 -48 -77 -70 -43 -105 44 12 -60 16 -45 -13 60 -16 3 -84 33 -24 -25 -8 -17 -95 14 13 -12 -116 30 18 23 -107 -128 67 -21 -102 97 34 -49 26 -107 -106 121 94 -66 54 -101 33 -4 6 14 27 -92 -43 68 -35 -6 39 -113 15 31 109 -5 24 15 -20 13 20 121 -57 77 -53 -26 -48 -66 -86 -14 -13 -46 -77 51 -4 40 126 -31 72 14 82 4 -61 81 -2 -63 -19 -77 -101 39 52 -97 11 7 -119 -126 -37 -13 -79 -39 74 -7 -68 119 53 91 14 0 87 -33 37 -11 -4 -41 25 -68 -2 -7 11 21 122 14 -84 20 59 -62 -58 -10 86 14 -119 -78 -4 -33 74 29 123 -51 -29 86 -24 -6 127 94 -1 -17 52 17 30 -81 20 -68 -37 -6 -33 -28 -65 18 -4 13 -3 -39 -64 -12 27 105 65 56 9 53 -70 40 -49 -121 43 54 74 -78 -11 -43 -10 38 -52 0 -30 -57 -40 -18 -12 -60 3 -17 -35 -82 -4 -9 6 -4 41 24 -33 -4 29 -30 49 -16 116 117 -7 -5 -32 -122 -8 -46 -15 9 2 -38 -4 75 -8 -37 0 -2 57 82 -11 -69 79 -75 40 -32 -31 -22 70 44 16 -82 31 -46 -98 69 127 -111 -42 -16 -46 -80 22 -47 70 62 -50 -56 56 45 109 52 -94 -47 90 75 25 9 -40 -9 42 14 -82 8 21 -27 -50 -110 -3 -28 -72 -56 -81 85 -86 -66 27 2 9 40 -28 -60 -7 30 -34 -5 71 51 -2 -121 117 -8 19 42 -20 -64 31 -3 -68 34 -68 31 121 13 -83 -32 -92 -40 -31 -12 71 -26 -90 37 -121 -28 80 3 -19 -21 44 -59 7 -19 25 13 -7 -6 102 22 8 25 -16 -48 30 -52 -16 63 -10 6 66 -26 -69 -76 53 -40 4 111 -44 -64 -17 22 -34 69 -26 59 9 1 -118 29 40 -57 -105 7 -25 69 -19 -43 -67 -29 28 -57 3 -25 -31 -64 8 113 -13 -44 40 83 -107 -36 -21 -41 1 -43 124 -67 -10 127 -82 -55 -62 -99 -69 24 80 6 16 10 104 -46 47 33 -47 -16 -13 11 -78 -4 -102 5 51 -54 17 -23 -67 -5 49 95 -13 -60 24 -3 71 -11 -1 54 -30 20 2 6 126 -20 -10 1 65 -14 -64 9 -5 59 -13 11 67 -70 -78 -47 29 22 -59 -53 29 57 -18 12 -55 47 -4 -57 -16 -19 -7 -95 -51 -124 38 -45 26 28 9 4 81 124 -17 35 7 26 39 71 14 -42 51 51 -30 -27 -124 -82 -47 -7 -109 7 6 -9 23 29 27 -25 14 28 16 -97 -128 13 53 62 74 -9 -16 4 65 -117 23 68 -128 -36 4 42 43 -10 -128 -78 7 -125 -124 -31 -34 126 -67 53 13 -59 -100 122 -104 -125 -85 23 -49 30 -119 -1 -11 93 23 39 -85 -27 101 -128 -42 -127 -29 -44 -30 -34 57 43 -22 -69 -102 2 -47 18 -104 -42 48 -79 -127 -126 18 -77 30 -16 16 124 25 -38 -61 -86 -119 -25 60 -105 51 122 15 -25 -61 57 -62 15 76 33 -1 -124 5 -65 52 -45 -127 -124 126 -128 -17 79 -124 -125 79 -73 -11 19 48 -83 -69 34 123 81 45 19 -90 -73 -93 -127 -125 -64 36 4 11 -102 -79 38 -120 67 -32 77 34 4 23 107 -126 -118 31 58 24 -89 50 -18 0 -71 5 127 -119 89 -42 -36 86 50 127 -5 -87 90 -56 -63 112 83 34 68 -83 22 -3 -32 21 -40 -81 -84 -12 -65 -127 -127 58 -44 21 36 53 -71 -15 61 84 -109 24 23 60 -114 -124 127 37 88 -67 126 -68 -23 -110 45 -5 37 117 -51 127 31 -21 30 -127 -50 14 49 -128 -12 11 57 -41 25 -27 -16 -90 15 -8 -127 100 19 -58 15 52 -20 -44 44 -18 32 -100 -41 -47 79 10 33 -13 -11 -40 -106 82 39 3 -12 -2 -23 7 25 -56 -23 6 50 -71 67 -12 -33 -42 -36 -16 -16 76 -79 38 49 77 -20 -23 28 88 50 18 106 -4 -36 25 -76 -87 -116 27 -100 17 -21 18 -26 -7 17 35 -126 -49 106 58 -45 -31 -12 -33 85 5 90 25 93 -128 40 -11 -64 -93 36 5 73 -22 7 -22 -14 -126 37 -99 -123 -73 -3 -9 67 -89 -13 107 45 46 -4 -55 48 -99 -97 -18 126 104 -109 -8 61 122 74 -119 -126 -32 -44 32 -101 -128 20 2 22 -126 -31 -27 -66 107 11 80 124 74 -11 -24 -94 37 -73 81 -74 58 126 12 -8 -13 -55 -117 78 69 51 115 -63 18 14 4 70 -12 127 97 -127 114 64 -72 -112 43 105 73 -41 65 -33 -90 15 127 56 -25 25 -47 -33 17 -92 -41 -113 5 32 62 93 -58 22 -15 127 14 -2 108 -18 106 52 -40 48 -39 30 125 -59 96 -85 101 -42 24 -33 -126 127 -48 -26 23 1 116 -11 -5 8 -128 39 8 78 21 -43 -20 14 -5 -27 45 -16 -128 61 -9 -44 -96 -127 72 16 -63 -21 11 -12 -8 -66 114 52 -57 64 -45 61 -38 -20 -2 -7 10 127 -60 -75 5 66 34 -27 -24 24 75 28 -55 72 -127 88 11 118 -46 62 4 84 -20 21 45 33 -49 -40 125 -127 40 -8 -56 -2 127 33 24 -7 64 32 -124 53 -19 79 -7 -82 15 -102 10 -50 56 90 -30 -19 -40 102 12 32 -125 -24 9 -19 -10 76 28 -15 70 21 5 -23 1 16 13 35 -104 12 15 -51 26 28 -14 34 -62 0 -108 80 19 -4 -52 -52 42 75 -25 -6 28 -125 -22 -127 -24 79 3 -108 -104 17 127 6 59 59 126 -31 119 -58 41 69 -48 66 -35 -76 113 28 -106 80 -87 -118 -46 126 108 55 127 -67 53 39 -21 63 63 -48 14 -19 -120 117 103 120 21 -121 -82 127 3 70 3 12 18 127 9 -117 -25 69 -33 85 89 127 61 -119 -26 122 116 59 26 126 -41 33 117 -126 113 125 -6 68 -126 95 -45 -44 -3 84 8 -112 39 126 -58 70 -127 28 127 127 -23 95 127 110 -42 -7 -34 64 -21 -36 -39 -27 -56 -52 127 -91 -94 33 126 73 110 68 -51 -127 -71 44 -51 64 37 59 85 70 -23 -2 36 -38 -6 -57 127 127 -29 -58 117 -13 -16 -16 127 15 29 -84 -55 117 -34 -124 -101 32 -113 -102 -125 -12 -128 112 -46 -127 -114 -41 38 -114 67 -17 40 127 -128 126 -89 118 57 63 -65 102 -57 -118 26 68 -69 -126 -121 84 -61 105 -66 87 124 -127 -13 108 -11 -60 -127 -41 126 126 1 -107 -126 20 -127 -121 127 48 -128 -53 124 -74 -45 51 89 46 121 -2 126 -41 -40 17 127 30 -23 -18 126 -14 3 31 -45 37 -13 -49 -22 -106 76 33 -4 -74 -60 -98 20 121 -17 56 -47 -1 -73 35 17 -10 -128 -92 11 -126 33 8 -88 -85 11 126 -44 79 -42 31 -42 -20 -94 -46 -54 -66 4 -25 9 85 38 58 -44 29 -53 85 49 77 74 63 7 45 -65 -125 -124 -58 125 -126 37 -128 24 109 20 -80 2 13 67 -124 71 -41 117 46 -120 -15 -62 41 -67 -9 1 127 104 15 35 27 17 -54 -30 -88 93 -62 -116 -26 84 74 123 91 34 -2 119 -128 -22 75 60 127 64 78 39 -23 -128 122 -59 -21 80 -56 17 -8 -4 52 89 -103 -95 94 -93 19 -8 6 50 99 49 -34 124 76 -96 -84 -122 8 50 125 -1 65 59 81 -123 -128 -14 39 52 12 10 -3 32 91 66 29 -119 -93 52 -123 -15 -98 30 74 -126 -12 127 107 -45 -15 49 -31 47 -21 29 -116 7 -40 18 -105 54 56 -127 79 23 28 -93 -41 44 -48 -3 57 -15 66 -35 47 -81 127 -35 -61 -30 127 -21 -128 -3 32 13 1 43 75 -85 49 82 -56 125 -84 34 126 4 -27 -28 8 -16 127 76 -32 10 92 -66 126 27 33 40 -10 -19 -63 10 126 -117 19 27 -14 20 -90 -58 36 -42 -2 56 -18 -33 -28 -124 127 42 -61 -62 22 -16 45 8 -108 -128 -123 89 -127 27 104 49 -46 48 -26 -61 -1 65 37 -59 -58 -18 95 11 8 -126 1 16 -47 -35 -16 18 -2 -2 18 -126 35 -3 45 -22 124 66 -9 -3 -113 -28 22 -109 35 -127 0 -10 -3 29 87 -67 23 -23 33 -35 -22 -1 112 29 30 59 10 -61 24 85 -43 -68 56 -3 0 42 -44 44 55 -30 -127 77 -29 -29 38 123 6 -6 127 18 -128 -1 -17 78 64 -57 118 -63 -82 -53 49 58 -14 33 85 -106 126 112 -16 -8 51 -111 126 24 76 -2 -112 -75 107 -128 -70 11 -127 -92 50 -56 -34 118 5 -66 6 108 -4 97 111 -17 120 -41 124 0 -62 21 112 -24 -125 126 -69 -29 -29 75 95 -38 -18 42 27 -78 -38 81 -39 54 -96 69 -44 -6 -105 15 -24 -47 -115 -4 -120 -40 30 -21 -104 37 -128 -122 116 125 -3 96 8 -33 27 -46 54 27 -61 -10 -32 -78 -103 0 -80 -101 30 127 65 -9 17 37 8 -127 65 -128 -89 -37 29 -31 -23 47 -8 -107 -38 -41 74 74 8 12 -13 53 -124 -101 71 -5 -14 -58 27 -94 -72 -16 57 -8 -123 5 -44 -7 -41 -8 127 -53 -27 109 23 34 -4 -44 3 22 28 -59 21 -58 -4 119 -96 31 1 -73 115 86 17 63 14 -9 70 -74 79 126 17 -39 -127 -25 -50 -88 -16 -2 -58 80 -75 108 -44 -2 2 -61 16 111 -128 -5 81 -28 -41 -71 29 60 -126 -31 -4 -67 -3 14 49 11 -42 21 -42 -120 -56 -14 -89 -86 -90 -91 -33 -106 48 41 47 10 -26 -30 16 -124 25 -13 9 12 -37 30 -14 99 78 -16 52 101 39 -27 -88 -48 9 63 124 47 -2 7 21 35 -101 39 -7 -17 -15 -66 -16 -83 -74 -35 20 80 -86 35 9 -105 9 19 1 -4 -124 -96 103 120 18 -71 9 -81 125 0 -64 -128 -66 92 -119 51 112 74 -71 42 124 123 -1 -52 -3 91 95 47 -107 122 45 -121 43 127 62 14 27 -24 37 100 57 59 -9 2 -58 -27 53 83 39 86 59 117 32 -69 -24 -13 26 125 -11 -4 -99 57 126 -4 -80 81 64 -22 20 -4 92 -3 5 -121 -68 -43 -15 3 126 -5 -22 -19 80 22 12 12 -67 55 -87 -54 43 -102 49 -8 -43 -84 111 -41 76 67 -34 -6 -19 28 -36 -60 106 59 -125 54 -4 49 -27 -52 -119 -24 24 127 -15 9 -82 -63 83 -67 44 -45 -25 -35 -74 37 15 115 42 -97 -1 31 -19 -91 -55 46 -66 -12 -73 -49 -57 21 51 -43 -27 58 16 54 72 -7 -85 8 43 117 49 -25 -27 -128 -10 41 -79 127 -31 20 -57 -30 -99 -31 82 77 84 119 43 -14 -43 -128 -9 -54 -21 -53 -31 -54 35 53 125 58 90 40 126 26 -2 50 -2 33 45 -12 29 68 -112 37 102 24 67 -127 21 -41 16 71 -37 49 16 -21 -112 83 126 -127 34 -93 -27 -1 24 32 46 88 -50 -76 -10 -64 -16 75 -1 -34 -59 -6 31 121 -15 88 -63 -86 -11 -37 107 33 116 -48 -57 21 -126 87 23 18 -16 -82 11 -4 37 59 -73 -22 60 -34 62 -49 24 -43 17 -18 -84 -21 -19 -11 -98 -126 -2 30 -43 76 -6 49 25 67 103 -20 126 58 113 88 11 95 -95 57 101 36 5 -5 -3 5 64 39 19 -27 47 33 124 2 -25 -1 -49 -2 -28 5 -56 17 -27 -50 7 -21 13 34 29 26 24 19 14 -18 -7 -29 13 -16 23 13 5 38 5 21 1 -3 74 -17 125 39 41 1 -14 -11 21 26 26 9 37 -17 -15 -71 73 8 -22 -30 50 30 -48 4 11 -4 17 -10 -14 68 5 72 -16 45 -83 21 -8 -11 -16 10 21 15 31 13 44 -2 25 17 89 -5 22 27 -32 5 48 -7 98 -11 -13 -42 40 -70 -6 121 32 25 -53 -53 4 41 15 -12 -9 -17 16 -3 28 22 46 -11 52 -32 -4 1 -47 -16 -22 9 48 -23 -43 -18 17 -95 0 -29 17 -44 60 -54 104 -32 48 22 10 -16 55 -74 33 -1 -37 123 3 -41 12 -34 -35 11 -18 18 -9 5 13 -14 6 37 15 0 69 35 -9 2 -12 7 17 50 -6 -8 -16 -22 7 -26 -30 1 -7 48 -58 3 14 2 -18 8 53 -18 21 -12 -16 16 9 16 -22 -30 13 -18 -30 4 -26 -17 15 26 6 25 15 -8 -33 6 -59 79 -17 47 -4 1 3 1 -7 15 0 6 -8 -95 -9 -10 60 2 -19 -1 8 -17 -17 -77 -5 1 26 -62 -10 -5 -10 9 4 18 -1 -9 3 -14 30 -4 2 -20 -9 -37 1 80 27 40 -6 -9 -38 -32 4 24 11 3 3 -15 17 54 -81 0 6 22 -44 -12 16 16 48 -22 -22 -25 -24 59 50 55 -27 1 -14 -73 1 10 -12 -26 13 -21 -12 26 -81 31 60 -13 -59 -3 -80 5 -11 3 28 -9 39 -73 -26 -23 40 2 -2 5 6 15 -26 5 1 16 -5 9 12 -13 22 53 -6 1 -13 68 -45 2 -41 13 -18 54 27 -64 -16 14 -26 -6 -22 -45 2 -44 -6 -12 20 9 -3 -23 43 4 1 -8 31 -9 46 -6 -13 -23 20 4 -90 -30 54 -36 11 -21 31 7 -10 8 -16 -19 19 -11 -16 88 124 -11 22 -9 -23 -3 55 -24 22 -127 28 9 31 -44 -15 -4 61 7 -13 79 -41 31 -12 -22 45 7 -9 -16 -35 -34 -34 101 11 47 -29 24 -7 -67 97 52 12 18 3 -16 -1 -54 1 -46 -74 -35 -48 20 12 25 32 -46 -19 43 12 -26 -3 -19 11 126 42 -13 50 -7 -62 13 -127 15 -3 -128 -69 -8 -4 25 -19 -22 17 56 -98 -42 -7 -19 18 -3 -16 2 -1 -5 23 -24 2 -47 -2 1 -43 11 41 7 9 -26 8 -126 0 15 -13 43 -10 38 -22 14 27 -17 -40 16 25 78 -10 7 -2 -13 -15 2 25 35 -6 -9 -47 -1 29 -32 12 -3 -6 -24 16 7 3 -96 -78 -9 3 4 -9 -18 6 15 -1 -77 2 -3 0 -2 -20 21 -1 19 -30 -8 -2 -7 -57 21 0 -21 19 -23 -5 27 39 -15 -28 -10 -4 2 21 -1 4 6
-10 83 36 6 48 -72 76 19 -45 82 52 -64 32 1 -34 109 55 -33 -54 -104 -30 -45 -127 50 126 -50 41 62 69 125 -75 22 41 -19 126 15 5 105 65 -39 77 127 11 -7 33 74 -59 -24 -18 47 70 30 17 118 20 16 126 35 39 -3 127 122 -15 37 15 -26 76 6 -97 32 -44 -59 125 42 -22 124 35 32 -2 67 45 -125 19 46 4 108 47 -47 -128 65 121 48 52 120 37 41 -28 -28 123 30 6 31 -11 -95 -82 35 -1 79 23 -33 40 65 24 -42 -58 25 -74 13 -31 -74 119 -94 44 23 -123 50 102 38 65 -5 36 -40 -17 -56 14 -126 -67 83 59 -23 21 15 -2 46 8 -22 39 2 -1 29 -112 74 44 111 5 20 77 111 3 46 -47 28 -8 11 -62 2 -53 -61 -92 -42 -107 48 32 -75 101 32 20 58 62 -18 5 57 38 116 42 19 -74 -43 23 58 11 11 35 34 -105 8 -64 -123 -12 43 63 63 -110 20 22 -5 127 -124 -28 47 -19 125 -25 -91 -15 -9 -21 27 23 50 -70 21 -14 70 -90 10 88 -4 7 -107 -115 -33 25 -19 -16 -22 62 -31 1 -77 -42 35 -29 -2 6 125 -70 -52 20 18 -45 5 -2 -74 59 8 -2 4 40 -54 -35 -19 34 79 -126 -12 -105 -40 15 120 32 20 -9 -120 7 30 -78 72 -42 91 -59 28 11 1 38 36 109 -40 -81 -26 -98 -77 -68 64 30 -67 -57 17 -84 -127 -10 -62 11 10 54 -43 24 -27 -87 -43 18 -99 30 -43 -73 15 -31 40 4 -47 -90 -81 -98 -45 -83 14 120 -35 -79 32 47 5 6 -124 45 -17 -99 -84 -126 -96 31 43 -53 -25 81 -112 -124 -46 -90 -127 18 -105 74 -45 -50 116 -34 -127 -41 12 -127 24 27 -40 -51 -60 114 47 -17 -98 -58 -63 -73 6 -55 -96 4 -19 -127 -123 62 -103 28 25 13 -11 -7 -80 99 32 17 -42 -42 20 10 1 43 47 90 -38 29 74 86 4 -118 43 -52 -41 -17 13 24 -126 13 15 -45 11 21 95 -26 1 -100 -26 37 -67 23 -23 -25 26 16 -69 3 87 -16 -25 -21 14 64 -72 -74 -84 -14 -78 -100 31 -10 -68 21 61 125 -16 0 -17 -33 -24 -76 -59 -10 51 2 -25 -59 28 8 -28 11 0 125 -57 -19 30 -71 -52 -31 17 -29 -22 -44 -15 46 24 13 126 5 11 -72 67 91 8 -49 -5 11 -12 23 -31 103 -52 92 -56 14 26 6 17 -42 -2 -39 48 -31 -84 -13 -36 30 -42 -26 13 28 -7 -42 58 -51 -16 17 12 -38 15 20 4 -18 -50 41 -16 -118 -92 -53 -127 58 -47 19 -24 73 -19 61 37 82 73 91 21 36 24 -28 9 98 -10 37 -33 -63 21 -77 7 18 41 53 -22 56 108 30 12 -72 84 78 75 73 101 47 26 -21 -101 91 -20 -99 -78 8 -110 52 -42 102 120 30 98 66 -30 -7 -91 63 18 -15 13 -30 42 -59 20 87 5 79 -42 106 -24 86 91 15 92 48 71 76 -14 69 -72 -6 13 32 -90 75 -52 61 6 -35 -1 113 10 7 -17 -72 -20 -58 -20 -30 -26 -26 47 -30 69 79 53 8 98 13 42 -26 22 35 42 -13 66 -35 -1 78 100 -59 31 -53 -18 97 -15 60 -83 59 30 -33 24 45 41 24 82 96 -21 -34 -21 21 85 52 121 -35 20 -52 40 105 -62 47 73 38 21 0 88 -50 17 -72 -81 -9 -49 -22 -83 -10 -4 17 0 -55 32 47 25 21 -29 126 -2 -13 96 49 -43 -46 -92 22 57 -36 -2 -32 25 -16 2 -83 -94 78 -31 11 -85 34 -53 14 -30 35 10 -54 -39 -20 59 57 -35 13 -122 68 -52 -46 -79 -14 -22 37 21 93 -15 70 44 54 -46 32 29 92 32 -84 51 -7 77 67 41 -110 -122 28 33 -7 22 42 5 60 20 4 -8 7 30 17 20 112 86 17 64 -127 -60 -49 -37 18 37 9 -109 53 41 29 -127 -14 16 -44 -49 -20 -26 106 7 -55 -11 -28 6 -36 118 -30 74 -9 -30 -69 -44 -79 -25 90 51 -90 111 17 -34 42 -31 54 -26 -125 22 -38 -31 40 89 93 -19 -55 -4 51 -45 77 -33 35 0 -7 -9 6 67 -46 76 5 10 -127 -13 -19 59 -38 34 31 41 57 -46 69 23 35 60 23 -39 16 13 18 68 93 3 40 23 11 41 -55 118 -9 87 -27 -17 59 39 49 125 19 9 -7 31 42 -27 21 3 -8 -94 109 -8 19 46 113 14 -3 17 45 -19 118 67 19 9 -35 86 -26 -27 -11 10 46 38 -28 20 2 -56 82 18 38 -21 21 -33 7 -3 75 17 -21 78 18 56 -75 96 10 -47 41 -23 2 -3 127 -17 23 9 84 44 -1 21 127 -70 -18 4 -40 -17 85 -32 -7 7 86 23 61 -2 -44 72 6 -38 -10 63 42 -12 -52 -31 46 24 44 38 26 -25 19 26 -73 33 24 -26 -26 20 14 6 -17 -24 9 -12 -26 -18 -18 -5 12 -33 -2 -40 -16 53 -65 0 4 25 24 -15 -13 -26 -61 17 46 71 6 -18 9 -53 -64 25 -56 -67 -46 -13 -12 -19 118 50 -27 -16 -86 48 -49 -31 -36 31 28 -33 -90 -20 -10 9 38 66 -4 -16 6 19 30 30 -55 19 -3 19 25 -11 12 -64 46 -22 -31 -14 -16 -84 21 -27 -15 -16 67 -35 48 60 50 -2 -12 -38 -33 15 68 -43 43 -32 -34 -24 25 -30 0 -51 3 30 -2 43 6 54 22 -44 -56 42 -36 -63 11 -30 14 -39 -33 -28 -44 35 21 -39 5 -28 -65 25 26 50 -76 -1 -19 -1 1 57 24 -30 -15 -3 61 51 -17 50 33 37 -33 -44 2 47 -22 33 -23 -10 -22 -70 -24 114 -20 59 -39 1 -53 20 39 55 66 -108 -56 69 -96 -95 -116 53 55 15 -13 54 -42 0 56 29 -47 -52 -72 46 103 -126 115 84 -12 19 -123 2 -98 -84 28 36 -97 -17 -22 95 -60 37 -45 -14 -35 -42 -11 -59 -96 16 42 -3 78 -17 24 -124 -124 25 -113 -127 -61 85 -32 -66 -79 -54 -38 -68 10 20 -32 -4 -59 -101 53 97 -127 -15 -34 -112 -67 -79 -32 -41 -93 -117 -52 -64 61 -102 -19 -7 1 13 113 -15 -30 -12 29 68 -28 101 71 -47 24 -60 -76 -70 62 -45 21 -12 -2 -34 101 30 -120 -65 -4 32 123 -118 40 -47 42 -75 -43 -19 19 5 3 36 -76 25 0 -80 56 11 -47 -3 -54 117 103 1 -11 -57 -58 8 -21 -15 0 53 36 12 -61 -128 27 11 4 -42 -101 -62 -37 4 70 26 2 82 2 70 18 -36 21 18 -97 28 -69 -13 64 20 -19 -24 -9 -8 -7 -5 2 -8 12 17 -64 -73 -45 -32 -40 48 -59 31 -115 -78 -40 -39 -59 -3 -56 25 31 -42 -51 42 -81 -31 115 78 35 -126 -5 -72 -125 51 -104 52 -78 42 30 38 -70 48 -47 -50 -71 127 -60 -61 -45 -82 11 75 -23 -22 -47 19 -124 -1 -81 47 20 5 15 8 -59 -128 -23 -100 -23 -6 21 -34 -24 11 62 12 36 55 -23 127 -9 37 -26 -42 1 69 -86 58 -52 69 123 -54 11 64 -86 -92 -104 25 -47 -63 102 69 -56 109 39 -19 -119 38 -5 -38 -40 60 -127 -119 -22 51 -25 -59 71 57 24 -48 76 127 -51 -27 19 -10 -2 -121 -110 -92 -77 -71 50 115 37 12 44 9 23 80 45 25 -3 -80 -52 42 -63 -89 35 -58 -54 -39 -65 -126 56 -118 60 98 -70 15 119 -107 68 68 -77 15 96 -9 -89 28 7 111 -14 31 -10 73 -3 95 -77 37 24 19 -126 -24 -18 -35 -22 32 -11 26 85 -1 -58 11 40 -71 11 16 43 -11 55 18 41 -54 -37 8 -39 -99 -13 23 -114 23 -28 55 -31 -24 -8 64 -41 5 63 -5 6 -50 -64 13 25 -74 23 6 -75 56 110 -29 8 -12 27 -39 20 117 32 127 3 68 -83 25 44 45 -28 2 -13 14 0 -38 0 51 12 85 -38 6 5 -8 24 32 68 -48 -21 -27 7 8 87 38 10 30 2 -20 -37 9 -52 51 33 59 27 -19 -99 98 -99 -92 -3 4 40 75 19 30 55 7 -44 -27 -46 15 -93 -114 31 -24 -98 1 -49 -82 86 -49 72 -8 8 69 49 -27 4 -35 89 -49 89 62 -12 3 27 -45 126 -33 19 122 -92 -2 106 15 31 -34 64 -21 -56 -51 -5 -25 127 -36 66 -68 -58 -9 125 -50 -73 6 -7 116 53 127 21 14 49 30 16 33 -111 6 -16 -14 89 115 18 73 -64 -78 29 72 126 -75 94 44 -57 105 66 26 -33 -36 -27 -110 42 -69 -74 -23 93 -6 54 -67 -36 43 14 -76 26 -39 88 103 65 -6 -36 -25 -2 37 15 124 40 -38 1 109 125 -60 79 -23 90 123 -32 -117 -128 4 -111 21 0 34 42 -118 -118 -12 -47 22 33 -19 15 65 64 -22 -90 85 -109 77 -127 -10 124 -76 -123 126 -19 -21 117 -128 -116 -14 51 75 -88 108 127 -63 91 -86 39 -87 -118 0 -45 34 119 -83 -52 117 22 46 16 -49 41 37 -66 -52 -128 1 -58 4 -87 55 27 -27 -35 -99 42 -2 65 51 20 104 69 53 114 44 51 97 -9 -39 14 -4 125 -32 126 -36 43 127 -6 9 -71 93 -36 36 6 109 13 34 -16 -21 65 110 -22 25 -7 115 -71 40 6 121 -15 60 108 78 -105 -59 -35 76 13 -33 -3 86 -80 -12 -27 23 78 -65 -48 43 -128 -67 -123 89 -35 -15 97 18 52 -122 26 -127 -8 -21 49 -127 -27 -127 -17 -11 41 -123 -54 -36 -38 -1 -55 12 -21 7 24 -4 -18 16 12 -54 127 40 -13 50 -14 41 73 -82 -107 58 9 -54 44 81 -66 9 -63 -30 -40 -98 -9 -8 -29 39 -36 -84 -7 25 22 7 60 -22 25 -7 51 2 21 118 -49 26 -88 127 -81 -15 -16 3 -97 -98 23 -73 -72 -78 65 -102 62 10 10 -18 -7 14 -128 -54 -123 -125 104 31 114 75 -45 -25 -3 -22 32 -5 -11 96 -68 -38 7 -70 -72 74 -116 -13 -32 -14 -14 94 67 -34 -124 76 -13 -73 5 5 64 -61 100 1 -67 -22 42 40 50 -83 -4 32 35 127 -25 -40 -85 -53 11 -72 5 -80 10 -50 83 31 30 -2 21 -15 -47 95 17 -122 20 -31 -39 -55 15 111 21 23 -65 29 -80 -127 -94 -2 -6 60 -24 -89 -50 -76 54 19 -9 5 -45 47 -32 64 58 -121 -59 -103 13 18 -47 -59 -75 83 8 -120 127 -9 -40 -74 70 -2 3 -123 13 42 -1 -9 -11 13 7 -34 -75 10 -13 -14 -122 35 48 -10 62 90 69 2 5 -31 14 30 -53 -59 -5 50 -47 -19 -18 109 -86 52 94 18 -40 69 -9 -31 -107 -34 18 2 -23 -52 -111 -121 9 45 7 -61 -50 -72 -52 8 -91 -37 -95 11 58 -25 3 -20 64 -1 65 47 114 56 -29 -40 -2 -38 -71 22 51 63 -125 3 -61 0 29 -63 105 -85 13 -3 41 -35 34 -35 -37 108 -36 26 28 47 -39 62 -46 47 81 18 37 10 -89 41 108 -54 11 27 44 9 -78 -3 -21 -124 35 48 -57 -83 -36 3 6 23 -73 47 26 -8 -59 60 -21 64 -47 -102 -8 9 -71 52 27 -110 -127 -46 75 -32 -44 55 -61 -48 -105 -42 41 -126 -60 40 41 35 -68 -90 -21 -99 54 -38 -4 51 4 41 20 20 -38 -105 -52 -44 11 -9 -11 77 -94 29 -121 -12 -6 4 47 -71 82 22 89 -4 21 38 -15 54 -127 24 -47 20 89 113 -34 93 91 -14 59 -1 7 35 37 40 86 50 45 -87 0 76 -73 29 -4 21 59 -63 54 38 -55 28 -24 -75 -17 43 36 49 -37 -27 63 55 71 114 -65 -49 9 50 25 -24 116 -4 2 -49 -93 83 -127 66 -92 -64 -71 -11 79 0 90 -24 96 25 -80 56 35 -64 14 -58 106 -123 -55 -34 127 -101 23 -56 81 -45 -9 -70 26 -73 -13 41 -70 -32 -116 32 -42 -57 -3 -38 -38 35 -55 -127 -26 -87 -15 22 59 -47 -1 11 -63 -8 -26 -78 10 -22 24 57 54 -66 -18 17 66 57 -67 39 102 15 -124 -8 -35 -46 43 -10 13 -44 103 -51 77 57 17 125 59 123 86 6 55 64 117 92 -108 18 15 -107 -78 -73 -9 17 -121 72 -124 -31 -56 105 122 -11 -109 -18 84 54 78 -49 127 -3 54 13 10 -63 -82 -17 29 23 126 -36 2 12 -51 19 -66 9 31 57 -82 -49 111 -4 11 -23 57 77 -109 49 9 76 -72 -49 25 -50 27 45 -60 53 -75 -10 10 -50 32 34 -12 85 -11 -40 -61 51 57 82 -26 15 52 92 18 -3 90 -28 47 -19 -66 100 27 0 9 -49 17 1 -4 7 42 26 90 -82 3 44 -3 60 126 83 -31 -77 12 9 -55 79 -47 -11 -21 -40 115 59 1 -36 20 -103 -21 32 125 47 40 1 -91 15 -125 -92 13 -19 -15 51 65 -5 126 89 -9 -38 54 -109 -38 -79 -5 60 -17 38 -71 -87 -4 -97 114 -20 -50 -83 34 68 -59 -42 -54 -66 45 41 -115 -68 -117 -90 -36 14 -126 -54 2 44 -23 -82 11 -5 -7 -51 116 51 -68 -41 -114 -117 87 -59 20 -47 -60 -127 122 10 119 -29 -11 -106 -10 -127 -119 119 -32 17 -91 11 -97 -52 -68 -66 4 79 -60 83 -114 -8 -41 -21 -59 -12 -19 -24 -63 -17 -90 23 19 -26 -4 -124 9 -29 73 -9 -41 -52 1 -69 3 -50 -31 -71 -73 -38 34 -126 32 54 26 -127 41 -10 -128 -83 -51 -45 44 58 -1 20 60 26 75 62 -25 -88 -74 5 13 105 75 -85 -59 101 -72 -27 67 -19 20 -128 -3 -56 -64 -17 -61 102 81 -91 29 14 -20 14 -128 0 11 -41 47 -127 -92 -24 -4 -65 -4 114 -39 -55 -128 33 81 -108 -97 -102 78 54 61 -34 96 -6 -118 29 11 21 18 53 23 -53 -52 -14 -22 -1 -29 -21 -28 67 58 66 24 22 -42 18 -31 44 -25 -98 -54 -1 -30 47 0 -29 -19 -9 29 -12 -39 18 88 -35 -22 39 76 -47 -15 0 -25 19 84 18 7 64 -99 -9 -40 90 35 16 25 -43 88 82 68 -78 -3 7 98 -49 49 -60 -7 123 12 105 23 62 -59 26 -17 -29 36 113 52 68 -62 47 -29 -4 47 -113 -29 48 -18 -15 -29 12 -37 -3 -51 20 -69 60 -81 -39 15 37 -70 44 86 3 -12 20 45 -86 -66 -34 -12 -1 28 4 -12 33 35 -121 -5 -45 -35 -19 -1 -36 -5 62 -44 75 16 -29 0 -76 -119 -76 -16 -70 17 -40 31 127 28 -18 -33 58 124 -2 40 -40 50 51 -25 0 -98 -110 42 -24 106 -48 -48 -21 -28 49 -80 -40 15 -47 -89 -52 18 95 -20 4 -11 20 21 123 -71 -70 -47 31 13 -109 -8 -47 -128 -68 -6 -38 -4 -39 -63 -6 -37 25 23 -31 -16 -30 -7 -18 48 -5 -118 -38 -39 -44 3 -72 -21 -27 -2 64 74 2 67 -68 -19 -5 0 8 6 -19 36 96 4 -14 -56 59 94 -55 -6 -41 41 -122 -88 -7 -80 89 -75 93 -11 -88 41 -77 -84 -104 -1 -89 52 7 13 49 -11 -5 17 9 -81 -72 89 26 -29 -47 117 -21 -38 60 -52 -3 -16 -36 9 -38 -4 3 95 23 93 -80 -8 -47 -6 -101 -54 29 -32 9 -16 56 38 -17 3 -56 -31 -3 39 -35 -9 -30 -2 46 21 33 57 23 34 -6 5 23 -10 -25 8 -16 -93 11 -70 -85 40 -20 -5 6 -16 -21 48 -8 -27 0 -53 42 -64 -126 28 53 34 -27 -32 42 70 -3 39 -4 -16 2 -77 72 -43 -7 103 8 -35 38 -29 20 2 17 -31 -2 62 87 43 41 27 -6 -31 -29 -12 36 -26 -65 55 -63 77 23 95 17 -36 -31 -3 -9 -61 89 -55 -12 61 51 -88 35 2 -31 -125 -50 43 -125 -26 76 69 126 -79 -78 20 123 -31 -65 57 78 -22 -4 118 -38 2 -55 55 8 39 -18 23 58 -4 127 -112 -47 72 -30 -49 8 50 43 7 -23 127 61 -21 91 83 23 -62 125 32 52 -56 40 85 59 87 15 -105 44 -38 -78 3 -45 -42 29 94 -101 70 15 -55 -36 -38 14 26 79 25 55 -55 3 88 85 30 -8 41 89 21 -9 -112 -28 -6 -25 -56 -20 -58 -67 -18 -45 86 67 -11 -1 -28 41 -49 -16 -70 87 21 2 -13 9 56 -23 18 65 -23 -20 -48 -29 -40 -44 -1 15 12 -7 2 -10 -43 7 -65 -80 -23 -8 -10 -65 -42 -18 74 112 -13 29 -9 -28 -13 25 4 30 -45 -4 38 25 65 16 -34 -26 41 1 11 41 -41 59 45 2 27 101 85 -30 51 1 6 -26 75 46 -25 -22 -12 -55 51 1 74 27 44 27 21 29 68 -18 -128 73 13 -16 -44 -79 19 60 -98 79 87 -68 -34 127 -84 -84 16 -74 -44 37 -66 10 -16 -2 127 -64 41 68 14 -122 23 32 -26 34 -45 11 60 19 -116 111 48 -16 -32 80 4 52 -68 -12 20 77 26 21 -110 -19 -88 127 -38 37 -108 -33 118 -91 -93 -21 -66 18 -1 28 59 11 118 -3 50 -47 10 63 -73 0 -38 -19 2 -62 54 21 -34 127 23 -29 -44 16 5 38 21 38 -80 38 -26 -125 80 -11 -40 8 28 -45 57 66 -58 38 -13 -29 10 62 88 53 -7 33 -64 -11 127 -96 -15 41 -57 -12 -1 -54 80 50 6 -55 16 72 63 -45 83 79 -61 -45 26 -6 59 10 86 118 -8 25 -120 -55 62 -34 6 22 -11 62 19 -81 20 -11 93 -9 14 86 49 41 41 1 21 -38 34 60 85 -76 -16 -24 75 -33 -45 -27 62 35 -20 59 -13 12 85 97 58 -14 -35 -6 -59 49 -121 -37 37 -47 -12 -47 -52 26 0 -85 -44 24 5 26 39 -84 105 1 -11 111 -70 -113 -16 21 -35 13 2 23 0 52 -35 -4 -31 -27 -14 -40 -31 -22 -46 26 88 83 -77 -1 26 -38 49 -21 -29 33 -7 63 116 44 54 53 86 -19 3 -7 -26 76 -90 18 33 -6 -103 -91 5 7 53 -31 -10 75 48 -61 25 37 36 20 42 58 -5 15 -37 -14 17 -88 -41 -11 126 4 18 -26 -69 37 -33 9 55 31 53 -13 27 6 27 -28 -92 -24 42 69 39 -17 2 -27 -30 24 30 4 -44 -51 -63 -9 59 -30 80 34 50 7 -56 9 95 -28 -17 -59 -4 -61 21 -124 -76 110 -4 -36 56 26 -23 19 -10 -75 -28 5 -37 51 51 28 11 17 -43 41 14 -60 35 4 -20 72 25 -98 -12 -20 49 61 63 -40 -11 -88 28 -50 98 -29 12 23 -44 36 69 21 -8 16 -6 16 -23 -47 -64 9 69 36 -26 -89 -10 14 49 -23 -61 54 -53 -37 -37 -64 -18 -11 -114 -125 -4 -3 -15 -127 57 -58 41 -86 -24 -60 -33 -88 60 -65 -63 48 57 -51 -10 36 -124 32 8 -16 -71 25 26 -13 104 -50 7 -121 14 122 44 -97 50 -13 -7 -56 -110 -127 -66 -66 -73 -9 33 63 69 -119 58 -32 -72 13 -93 30 75 -29 85 -123 12 -103 -33 43 2 69 8 -7 -63 32 -14 -125 25 -97 27 25 50 -39 -39 -55 6 70 70 11 42 -71 34 5 124 20 -51 25 40 17 12 38 -68 22 -21 107 -110 -56 58 -109 78 -75 23 123 34 7 11 -54 43 -50 89 57 18 -5 119 3 -66 47 101 69 -85 -124 43 -124 81 37 -13 72 -16 49 -49 -56 -60 16 54 123 15 -23 7 21 1 21 103 -42 64 57 -48 41 -41 27 -65 40 -37 -76 30 47 -103 -30 -38 -2 -35 60 1 24 125 -59 4 -58 -127 20 -61 123 -43 97 3 67 101 12 -95 -116 -13 42 -81 -3 -8 -113 -127 -128 66 -33 72 -63 -42 53 68 81 90 -116 43 -13 93 125 37 -12 82 -39 -68 16 85 -113 41 11 -112 51 -103 -64 99 59 -14 -24 -11 91 -43 127 21 -32 49 -28 127 -5 -30 30 12 -85 -18 60 24 37 -86 74 -67 -123 -127 57 7 -33 61 58 39 -111 26 -15 -65 -13 -38 -127 38 -21 38 58 62 -65 -56 33 -33 -88 65 -77 -35 19 -50 -4 -47 -62 -5 -21 -108 -120 41 39 -128 -1 48 -60 -90 -52 38 -53 -110 -32 84 -30 -15 -65 -85 -5 4 -89 -86 13 32 -49 -29 -71 -57 -121 17 35 -12 -14 5 -36 -13 122 -127 -41 51 -14 -68 -5 -121 37 -21 -78 -79 -120 -48 6 -70 -36 -15 -54 -53 -76 66 -27 11 -127 -96 -116 -12 64 -45 121 -51 -30 18 117 20 -44 26 -15 -128 20 17 -38 -60 -54 -90 -116 -26 -70 15 -41 30 37 51 -15 112 56 -32 1 -124 31 -50 75 69 11 79 28 125 -33 -29 -15 73 -55 -76 48 -43 -29 21 21 32 -83 -29 70 29 -100 -83 32 -48 45 11 -33 -64 2 7 18 62 53 2 -13 94 -126 -42 -9 -4 -72 -4 51 -56 -18 10 84 17 97 -87 -125 -66 -55 117 -40 -52 -38 -51 -61 -121 23 65 34 15 13 -48 -34 -35 -51 -66 -72 43 -5 28 -26 74 -81 22 63 -46 -45 68 -29 -20 -26 84 -14 42 -31 -44 -59 43 -21 37 -124 -1 2 -52 63 -72 35 67 -51 -67 16 -96 31 46 123 84 10 -72 64 37 23 1 18 64 -6 -62 35 -19 8 18 -73 -14 -53 45 -68 13 -65 14 -15 24 -60 121 -34 59 -22 10 9 -73 53 -56 61 122 3 -36 28 73 39 -33 62 1 -51 -78 20 8 -49 -8 59 127 23 14 -65 86 -61 -44 -73 26 -81 37 -98 31 19 29 -44 1 124 28 -126 -18 -17 13 -20 -76 -7 -5 67 -106 -10 40 -14 -26 -1 -30 56 -17 -35 -47 110 -18 40 -27 9 -107 -102 -51 -48 7 125 18 -70 -31 53 -79 44 -109 -57 32 -29 -88 -77 33 -100 -71 -92 27 39 101 -16 -102 -4 -37 -14 -126 33 127 -60 29 -81 -47 -39 17 -61 105 43 -7 -30 -77 -116 -48 -74 -74 -83 -7 -103 29 -68 -92 -56 77 50 16 -105 24 -25 65 10 -1 20 -68 110 -42 -42 -80 42 36 16 48 67 -116 -26 -15 6 98 -28 17 15 37 -122 -16 -100 17 96 -121 -11 -66 39 -112 115 -39 -88 -68 -68 -119 -45 84 98 9 -53 -102 30 98 4 5 24 7 91 -114 69 85 -70 46 108 53 -30 -62 15 -73 -18 33 -29 2 -125 -19 -97 64 120 -107 106 30 17 16 -41 59 39 -61 111 -30 15 -53 19 4 -33 119 -3 -77 -22 -122 110 21 58 109 -58 38 -5 46 -19 56 27 -19 66 -90 -125 -114 21 -66 33 53 85 -3 50 27 -13 -48 -47 -114 -34 114 -125 36 93 -89 86 19 -91 -74 119 -64 -22 85 -5 31 -126 -22 -35 86 3 84 -9 -53 86 1 -23 -7 -70 -14 -125 53 64 -40 -10 -21 -62 127 -38 110 -52 -15 -35 -32 9 23 11 -18 9 91 69 -66 -37 -21 -26 -4 37 28 3 38 -81 -1 5 28 47 -20 -84 53 2 73 115 -34 -24 -63 -15 13 -82 -28 -15 -82 -12 -4 14 38 -57 -24 108 82 -6 -51 -5 -115 21 35 55 22 -66 38 -73 0 111 53 8 -111 -36 -56 -44 -105 13 -16 -15 -28 -2 -46 -73 -38 -57 -71 -5 -103 -122 14 17 -26 46 -34 35 32 -14 66 -66 -44 5 -17 -87 36 0 -6 -14 89 14 -82 -128 42 47 64 124 -63 -25 13 -58 -71 -24 -22 -71 -46 32 -17 -25 1 4 10 -33 -98 -100 -39 -60 93 -49 48 -27 -15 70 -23 28 -50 10 13 -41 -23 -8 -9 -5 16 9 -24 31 15 -75 89 83 -124 -14 -37 -2 -53 58 98 -21 2 61 -38 13 -54 39 -28 31 55 7 -9 -5 46 65 3 -1 14 -50 -24 28 -38 -15 15 -77 126 -23 -62 9 -29 19 17 -31 49 74 4 4 42 -23 -80 22 -31 76 -121 9 0 23 7 29 108 40 -9 23 95 55 27 11 -1 -12 -24 -78 4 24 12 -3 8 30 -2 -10 37 115 119 39 31 -44 -45 -35 -6 118 -85 -65 24 57 34 -4 127 99 -42 -33 -82 -95 100 -93 -44 88 12 42 34 -54 5 -52 19 55 -84 18 4 75 50 4 -28 -101 -14 74 10 76 7 -79 52 -23 -88 125 125 70 -61 -14 -8 -54 115 -78 39 -78 -28 14 71 48 43 -44 -116 76 39 63 -77 122 -27 -12 -122 85 -118 50 -31 -51 -40 77 -33 -33 -125 -16 -49 126 -62 -11 -100 31 -84 -109 -41 38 -108 -105 7 33 -58 -51 -40 -48 -93 -105 -33 -45 30 -9 12 -126 -112 -24 5 76 11 74 57 8 36 51 4 -43 -47 -15 -68 -122 52 -87 76 80 -112 -17 73 -59 -7 -109 -48 38 -4 -26 8 -41 54 -8 -33 -11 -30 15 -51 18 5 40 21 54 -69 70 -39 -77 -9 -47 -56 40 -128 8 79 -23 64 -4 -62 -124 17 13 -23 -54 68 33 -11 -110 57 110 -28 -33 68 51 -52 -126 -75 12 -41 0 27 -10 -16 -16 -10 -22 -42 -56 -63 22 -52 -15 -19 15 -37 -49 46 29 23 -15 0 -49 31 54 3 63 -68 -44 -15 23 -72 -3 12 1 -18 -25 127 -98 23 -70 -61 3 57 96 3 -91 106 27 -41 -116 -59 127 -9 -3 21 3 12 -12 -25 -35 -72 -70 53 -38 38 -33 -38 -24 -79 -3 1 -28 -70 2 60 -100 -34 -10 39 -32 -103 -18 123 -13 -36 -40 3 -25 -45 46 -93 2 36 -107 5 10 61 -15 26 -49 -31 -48 -36 45 18 -41 -98 44 31 1 -7 -58 -16 103 -15 13 -71 41 -56 -28 96 54 0 17 -69 7 47 14 -79 -3 -18 -37 -128 -61 17 12 29 -37 48 -34 42 18 84 26 -73 13 -27 86 -30 40 61 52 29 27 -44 28 -62 -8 82 35 -48 -57 22 -67 8 -53 16 -73 -50 -71 20 48 -14 44 -90 67 41 -49 -21 19 13 -46 -69 59 34 -54 -6 -7 -68 0 28 -48 122 1 22 31 -11 69 -23 27 127 -19 -38 -125 -30 61 -19 -21 -39 5 -47 -73 -82 69 67 31 103 -2 59 -70 62 -11 64 21 -4 52 -127 53 -14 -19 124 -19 89 -127 44 -34 23 -20 -47 -41 75 77 -27 8 79 35 82 98 -14 -43 36 86 17 121 -124 -51 16 -76 69 2 -6 127 -3 -3 45 98 -127 20 15 -51 -68 45 -17 4 21 66 56 40 103 -8 -4 20 10 -24 68 73 79 -88 59 28 -18 119 27 -11 -48 22 4 44 -87 -29 -32 -37 -51 4 -1 28 -21 -62 32 -34 -9 -57 -20 55 8 -63 72 -49 68 -10 72 71 -35 19 -30 -49 35 -84 3 2 -22 -33 -110 -99 11 37 11 -16 -82 -73 -22 92 -10 88 30 -24 -2 8 -71 -56 31 49 -125 0 99 -60 9 0 -56 4 -8 -15 52 27 16 13 -20 54 15 3 -54 29 -2 28 -50 -18 22 6 -38 26 48 30 25 -33 -19 35 106 -3 21 60 -18 7 -25 38 -20 -43 24 5 -2 -15 33 -28 36 -12 53 -11 -65 -26 -122 -20 32 -21 -40 -73 20 -20 -64 -54 -69 43 23 -62 -69 58 -69 38 34 -59 -16 56 8 -36 42 -38 16 -38 40 25 -19 -25 -107 98 -53 -4 -6 -128 -63 103 21 44 17 -101 -50 27 63 -18 58 -43 104 -1 18 -1 37 -85 0 -16 26 13 28 30 -74 -62 -126 -35 19 -38 41 8 24 37 -21 59 -39 -112 -13 68 75 30 -22 -61 -81 -21 36 21 26 -115 59 95 -11 -49 65 6 -2 -123 63 -19 -87 -44 -126 32 -82 -99 -92 -73 127 -2 -117 31 -115 -73 75 -68 -50 -6 -110 63 -24 -21 -53 -71 -10 -11 -33 -57 -24 58 -30 94 -21 67 -74 89 -46 -40 -29 -42 -18 -32 -44 -51 -62 4 -76 44 -10 -60 13 18 -125 -58 46 4 13 -16 -38 -47 -28 -27 -39 -81 -51 -43 -41 -68 -82 33 82 -83 20 1 23 -8 -66 -72 73 -19 11 53 -101 -105 -24 74 26 7 96 -48 -24 39 -44 -47 9 -1 -121 -89 49 -84 41 -1 -11 55 3 -57 8 -92 46 -12 -64 -25 -123 -5 -70 -126 26 -49 -91 -30 4 -43 -24 -32 36 57 -84 -42 -24 -36 71 3 23 -6 -99 9 -17 77 76 -87 7 87 -7 -35 -31 -59 -59 -66 51 32 63 29 19 -4 -95 -128 97 -5 109 -24 -33 38 -61 0 -92 21 4 -123 87 -63 -64 99 27 -2 48 4 33 55 10 -122 -100 7 12 -50 -32 109 43 -33 -39 -55 91 44 17 -61 75 -33 9 -15 -76 -35 -15 34 58 8 -18 -10 -40 54 -73 -75 -54 61 99 -45 -107 38 73 40 31 -57 82 75 11 14 -78 60 -3 -72 -80 51 76 30 32 -13 -37 -71 14 115 -38 -31 -32 42 0 61 -38 -30 -29 -6 81 -38 49 26 -68 -50 -28 20 -31 60 -10 -61 39 -122 -62 -23 -66 41 -63 -72 11 -41 31 7 81 -38 24 -84 21 -56 121 25 -61 34 -26 -62 106 121 -37 -78 -26 -18 88 -70 -58 -47 124 16 51 -2 17 118 23 -19 -113 -128 -68 -44 98 -63 -117 -109 15 -63 -59 -116 -16 -44 -21 95 52 3 -123 60 -99 78 -67 -125 98 34 107 -7 -38 -25 125 113 56 93 25 -35 60 -37 15 19 26 20 -19 20 88 -13 31 1 17 64 65 85 80 121 99 26 -47 34 -101 29 -5 -89 -126 26 -83 101 34 53 60 -89 -125 -92 -11 -57 -15 -100 65 127 -112 -7 13 -18 49 -15 28 -108 -96 -75 123 -43 -32 4 -43 -87 -31 14 -121 -112 -56 47 -17 -70 -39 -5 -3 83 -80 113 88 85 -32 8 -123 -67 -3 -9 35 103 -55 -128 -32 59 86 -115 -90 38 -125 84 123 65 -55 -58 -59 49 -82 -87 -64 54 80 -60 59 -63 -76 -52 -28 30 100 -10 37 -116 -80 68 -14 58 -4 51 -128 -45 -43 115 -23 -70 34 44 41 -82 8 -85 5 -94 -75 -38 40 38 115 40 7 -34 -71 21 -126 -124 55 66 -123 -16 -8 32 18 -27 50 -70 102 -22 18 104 -20 -46 11 25 39 57 44 126 -21 67 -24 79 97 -44 -86 7 -86 -71 13 -122 -21 -117 -107 -16 82 124 63 -38 -1 16 0 100 95 -12 -65 3 8 -29 -3 122 -85 30 -69 125 17 78 35 -2 -10 -104 40 67 127 17 -14 7 103 7 19 113 -1 -62 -4 88 -9 -30 30 103 92 -29 82 -15 -92 25 70 -107 -33 57 -8 2 77 -16 -12 -32 -27 19 -56 13 14 -46 -15 127 52 -37 86 68 126 55 -6 1 -71 -38 -16 59 -61 -5 63 11 -20 -11 -15 1 -56 6 6 4 120 120 36 -4 -43 -111 68 107 -82 14 98 17 83 45 19 -125 -5 -22 2 91 -21 20 18 -48 53 27 30 66 -36 92 -45 52 -6 -42 -86 -108 -1 -5 -19 61 -53 -26 77 49 -25 -67 -39 -52 -16 -52 13 18 -17 -2 3 -23 65 15 -6 -23 6 -68 5 34 20 20 34 25 -4 -4 -80 -92 67 -7 -46 67 -29 -7 -88 3 -65 103 -27 -80 104 43 -54 -25 -18 -2 -33 40 18 26 25 17 33 -125 -29 -42 38 7 -54 -17 36 32 -19 -11 31 -32 38 -24 49 7 -14 -29 13 10 -6 37 14 82 -106 -8 67 7 -30 -79 65 -28 25 -27 -37 65 -56 -52 -18 -18 -22 -100 -16 -60 -55 48 50 79 33 124 60 44 65 -58 -65 -81 -51 70 66 22 10 37 24 -68 -85 -3 17 58 -1 8 -41 -50 6 -99 66 69 -36 -39 45 12 3 -127 72 -27 -3 -2 -87 22 72 108 -84 77 -1 9 10 17 46 -26 18 -68 -11 -28 -6 -14 -38 -61 32 -17 -19 15 -88 28 -49 -14 23 18 83 -59 2 47 42 -97 -57 -58 76 -50 7 32 126 -28 -3 -14 122 91 -1 -23 39 1 101 -61 42 123 39 -2 -24 -4 -2 4 29 -11 -8 -1 -22 54 51 -19 34 127 24 51 37 -56 73 13 68 94 29 37 50 20 86 43 5 96 -20 -49 -15 18 -24 10 74 -24 -23 0 -46 -31 -85 55 50 36 53 92 126 -55 20 64 -17 75 16 45 -28 -15 60 -29 -13 16 -84 -61 69 -31 31 -2 55 22 -28 43 67 69 -55 76 -38 14 -21 18 -49 -28 30 10 5 37 8 -19 -11 -29 -32 24 -25 -5 33 25 -4 9 -23 -24 -11 -45 10 0 -23 -22 16 -12 -74 64 -6 -26 87 5 42 46 -53 18 15 -2 -2 92 26 6 14 4 13 -5 27 68 -59 -27 22 -34 -21 43 -54 50 -10 2 68 -5 -4 -1 -7 -31 73 20 -21 -15 -27 -7 -47 12 55 42 -33 -14 46 -8 23 13 58 -39 -33 42 -95 -4 -8 56 9 21 29 21 40 21 12 33 12 -15 -15 -39 1 -43 21 34 13 -47 59 -29 -15 36 -22 -26 14 -76 3 19 -24 125 15 -13 -17 33 -10 64 33 16 25 -37 15 40 48 -9 61 14 -46 64 2 -18 74 -21 30 17 5 43 25 -3 8 -30 127 -44 -10 -24 -29 30 -16 -9 28 -4 6 74 3 11 -72 -30 -18 -6 -46 38 -18 60 6 -38 94 37 31 -31 -59 -10 16 -20 63 -18 9 27 -30 -33 -49 41 -21 76 -45 15 -24 -70 -53 -107 -42 -33 12 -40 19 -18 -78 41 25 -90 45 -38 105 -74 -89 64 -75 -29 -67 -115 -40 81 -60 41 68 -18 -5 -79 -8 16 -74 50 38 -56 -125 6 -78 -16 -50 11 -126 -50 -60 -27 49 -68 -63 48 -1 60 15 33 42 26 -61 -18 -52 3 -61 -33 -18 -103 86 -47 -81 -55 64 18 -29 -22 -7 -113 69 -6 47 11 -19 -102 33 -8 54 27 -84 27 -4 -86 -46 -92 109 26 -123 32 -97 -76 48 -32 13 -20 -126 -2 -21 -126 -107 -11 10 47 -113 9 46 42 -65 -57 54 126 -11 -111 -33 31 -48 -51 -11 18 -12 41 -25 71 43 -81 60 28 -101 -25 -93 16 96 97 -57 -13 2 -105 66 10 27 66 30 53 105 65 -47 31 -53 44 -41 12 6 102 -51 -25 -89 -41 10 -118 6 126 -40 -56 -49 -39 -4 -32 -16 -75 38 80 -28 23 57 -128 -3 -9 -99 -40 -75 -27 -12 25 -21 36 71 15 -4 -63 26 -102 -25 -36 -97 96 75 -32 45 -6 60 -8 8 102 -3 8 -19 -1 -90 -17 86 -56 116 89 -74 -42 37 -4 -24 -36 32 72 -2 60 127 83 -24 46 15 88 4 48 -101 -20 96 -9 114 42 -64 18 -87 -24 -6 -32 48 38 -124 -15 42 6 -51 -66 27 -127 92 34 47 -68 40 -54 -22 -117 33 -86 36 3 -41 42 -11 -6 -35 72 48 -128 18 96 27 -15 92 43 65 -27 123 24 43 58 -11 -57 -30 48 17 10 61 46 40 -1 -7 37 -23 2 18 -29 13 -13 59 72 98 -19 33 91 39 22 38 -66 22 26 32 36 -3 43 99 -11 44 23 55 76 45 58 24 29 31 1 -28 -9 -10 -40 -27 20 -28 29 7 -11 96 127 54 -60 28 14 -49 36 14 25 -26 52 65 6 33 31 -117 39 -9 62 92 -23 63 40 64 42 0 76 -38 64 -29 -2 19 42 0 -43 32 -3 47 17 22 -29 9 -21 -6 13 -12 52 31 38 -23 47 8 -6 87 -24 -24 39 18 0 43 -10 -88 38 -25 -11 44 89 -2 10 -17 -23 59 -9 4 -28 -12 -13 21 26 -6 -17 20 30 -49 -36 -37 -6 23 18 -66 -6 -14 -21 -14 16 16 -15 18 -3 -22 -32 75 -2 -37 22 -60 -16 65 -27 -68 -21 -62 5 -41 8 11 -63 -2 8 27 61 41 20 -2 76 -13 -116 2 25 37 -120 7 -22 69 -31 -26 -4 102 -46 -1 49 20 46 38 -14 -51 33 46 -38 15 -46 -3 37 -25 -17 -50 78 -86 127 109 -21 82 -105 76 19 21 32 127 1 67 54 -96 63 7 -1 40 -20 -8 -17 -9 9 -45 -35 39 18 -8 -61 -1 -35 -19 -20 4 50 -13 43 23 -77 -2 6 15 -60 8 -10 -15 -17 16 88 -24 35 61 -13 27 73 -5 -42 81 21 59 -92 -48 -4 -23 60 -16 -6 62 38 -25 12 -82 -50 43 -56 -44 -61 -13 20 36 0 -55 -45 -38 -13 122 80 -7 16 96 65 27 24 -3 -27 21 21 -84 -2 25 -36 -37 -33 79 91 37 -10 93 34 1 11 23 26 -24 -4 71 33 5 -54 121 -25 -9 -9 -9 16 2 -15 7 66 92 42 -34 -38 4 6 28 108 0 -30 -45 68 -19 47 8 111 -16 2 31 117 36 60 -52 -49 63 51 -59 16 -7 73 -60 16 -32 1 -71 -15 0 67 54 -15 97 34 -35 58 15 13 -7 -15 76 16 -29 15 -113 -36 85 -61 127 58 91 -15 -27 33 46 -46 120 -50 -101 -45 87 18 -29 29 40 -29 20 26 -54 -16 23 5 31 26 31 48 -45 -4 -91 85 -23 82 68 -11 42 110 33 -50 -14 51 -18 33 -9 -82 -63 -41 24 75 82 57 51 -22 23 122 73 -52 21 60 49 -14 39 85 -46 2 8 -60 53 -120 -47 61 56 -11 -56 -41 58 -111 -67 4 95 -45 102 114 -30 45 101 -95 -103 -32 -48 -44 -27 -127 -80 123 86 35 -65 -3 34 19 19 -44 51 -6 38 -106 -18 -10 41 -48 64 -84 11 44 11 -118 43 88 -116 -13 -92 2 -124 -14 32 -94 51 6 16 -94 -30 87 -6 -47 53 -36 -109 37 86 25 70 -15 -5 127 -28 -100 -40 86 43 18 51 -75 23 -9 -56 26 -23 -43 21 -58 26 -69 29 22 124 -92 100 -29 -25 56 60 14 11 105 61 -1 61 120 -7 87 16 19 -7 -32 22 68 9 1 61 126 -123 1 72 53 85 36 64 50 33 53 14 124 31 -40 -11 75 -54 -6 62 -7 -38 -7 79 -53 116 97 -31 17 -2 55 105 50 61 4 82 -32 -22 -54 -23 74 39 108 126 -46 -41 127 91 10 109 29 48 2 35 -35 8 119 -97 -34 -14 116 48 80 117 -21 91 16 50 43 39 110 -41 50 -6 -30 -25 -80 23 -29 -95 53 11 -111 -31 -51 17 -10 -75 -13 58 -37 -85 -66 54 -19 27 82 10 123 13 51 54 -11 31 -18 89 -34 16 96 42 16 -10 -43 -15 46 43 52 -12 -35 -1 39 88 75 -15 -25 -27 30 -67 75 60 -98 40 19 127 14 -124 -52 28 -14 -44 113 -84 31 47 -11 70 36 42 -51 35 59 16 13 -14 0 3 -17 -4 51 10 53 -33 36 61 97 47 -51 7 19 -59 33 -38 -52 -24 -64 -42 31 -10 85 -70 20 18 69 21 44 -61 33 -5 -18 -12 -34 119 19 -39 -50 -26 -30 -9 21 -15 -5 -37 -54 -5 -98 -34 -7 9 3 -89 -12 89 -48 126 -33 -92 -20 19 109 67 63 -95 42 -118 -46 -60 12 -48 71 16 -33 5 0 -13 -85 -23 6 -43 -107 -29 7 44 101 -7 109 -107 11 3 -64 -80 21 -44 -63 -64 38 44 25 32 -86 39 -1 30 -89 -88 -50 -29 -60 72 -4 45 31 75 71 -38 10 -48 -40 -88 -127 -52 116 -99 -122 -26 27 -34 -126 -42 -39 -8 -5 -7 -62 27 17 27 -32 -124 109 -74 -125 15 -33 -126 67 -75 97 -46 -54 9 116 21 60 7 -44 57 -31 37 -122 49 61 28 -36 -127 -28 -17 -82 122 98 -5 35 86 -85 49 -11 -78 117 -126 -24 12 -15 21 15 36 27 -78 -82 54 80 -54 -91 -42 -1 24 -67 -69 34 -14 34 -73 -22 -24 51 -9 0 43 -28 -15 -20 27 -72 9 -110 -17 124 2 -124 -124 -19 -43 -41 -16 0 3 -53 -54 7 28 -19 22 94 -30 6 1 40 -79 -87 -10 -73 119 -40 -13 24 -35 -59 36 -70 -70 42 -72 0 -72 -51 -52 -28 3 -126 47 -115 -80 50 -8 -127 7 93 25 -56 -127 -97 59 9 -80 4 58 -4 -128 44 14 44 -55 37 14 26 6 76 4 60 -30 -52 -26 62 -33 29 -89 94 -46 -62 -16 6 71 -11 42 112 19 -31 65 -14 -57 -59 27 -66 28 -1 49 -10 85 -53 -112 -125 -72 -25 27 -28 8 13 53 9 34 32 -11 -58 -64 -47 1 -13 127 -5 -6 44 -19 -82 -127 64 1 80 41 -46 -8 -17 -20 55 49 70 -86 2 48 17 -56 -12 35 110 -44 43 -11 -43 -47 -43 75 -31 -127 54 60 -74 124 -42 25 8 -20 -71 -8 10 38 -66 23 -15 -127 19 1 -58 -20 24 -33 44 100 -22 23 -59 -101 -26 -122 -63 -4 52 45 10 -126 22 -95 -12 6 14 50 -22 -122 -27 -12 -23 26 13 56 -87 -15 57 5 20 76 43 122 28 -80 79 -107 -124 -28 58 -11 50 -78 -37 -28 -51 -48 -31 28 -79 -67 -32 -53 84 65 -5 -60 -120 83 -41 -40 -9 -89 -35 -81 19 64 -98 67 -11 -9 1 16 -73 -54 -81 -3 -90 10 -10 -26 -124 46 -52 -64 -118 -7 -7 -44 -10 -7 -21 -34 28 9 -87 -72 83 18 -41 53 17 59 23 76 15 16 -39 4 0 -6 4 -41 8 2 17 -82 -8 73 -16 36 -15 -47 -38 11 -34 -34 -7 7 -15 15 -5 -36 0 -125 4 40 12 24 -16 46 9 12 39 4 99 -62 53 -10 1 20 32 27 -65 -50 -26 32 -64 4 -45 -24 -11 -123 73 2 10 11 78 -25 65 -47 -25 76 -23 -126 42 20 3 28 8 -124 -8 69 104 -32 -35 43 -27 -91 34 -12 0 -43 -18 -26 -50 -55 31 39 91 -60 20 -43 48 31 57 -11 -11 -21 41 -93 114 -23 -64 -26 -37 92 -42 -67 65 -6 -60 -50 -15 -17 5 -47 25 -102 -5 15 -44 -79 -28 21 -26 -12 84 53 35 14 23 -13 -19 -15 -28 -69 -32 -25 -20 -11 23 112 12 35 37 -64 23 -5 24 -15 -11 53 -13 -12 63 -63 28 3 63 -39 -66 -81 66 -51 -17 13 45 26 -52 -19 40 13 7 -9 29 65 24 -116 79 16 -6 -82 62 -9 -56 72 -99 -75 23 -29 -107 -40 6 -28 14 46 37 -55 -64 16 14 21 -71 -29 -119 94 -102 -63 10 -34 41 -21 -39 -40 87 -84 -37 -19 36 124 90 49 -123 32 79 -18 114 37 -23 -39 -32 -5 -54 -22 38 -106 -102 7 -24 27 48 -91 88 -117 -35 -7 86 -75 79 124 13 31 54 42 52 62 -94 4 99 38 32 -13 -42 -93 24 -88 -54 -41 -48 59 -29 22 68 -84 20 -72 21 78 -2 22 -37 9 44 -32 -125 -56 41 17 23 55 35 40 -39 -58 23 75 18 9 18 -25 -28 -5 -36 -35 -25 7 77 -103 16 -48 -85 0 -25 20 67 8 -14 -88 23 -23 -78 -38 -74 111 -19 63 -54 -18 9 8 -33 37 46 -49 -11 -79 -89 9 11 39 47 -35 -32 30 -17 11 15 -66 -11 -27 -15 -43 6 -51 13 -10 -30 26 -43 -5 83 -124 -108 19 -64 -101 -63 -17 52 10 -120 -32 6 -125 31 -5 27 -38 -7 -96 -30 -55 1 7 25 -53 32 3 74 -95 -90 -66 -89 3 98 37 0 -2 84 30 115 5 -17 -67 -19 -86 127 -126 4 12 -117 71 31 -44 66 81 -31 -126 -43 124 -22 -33 9 -111 -1 -121 -23 -25 28 -39 47 22 -27 -46 31 -66 46 -7 42 -12 93 -8 -69 -53 -42 -25 45 -101 -53 41 -64 125 84 36 24 -63 -19 13 6 127 33 -33 9 -31 -34 -74 -3 1 -49 -50 -37 -26 23 16 -31 -123 -63 -19 -39 -68 -54 48 -55 21 -10 37 17 -28 25 -56 -27 -17 -28 6 -4 36 -113 -45 -7 -57 -41 -4 -42 -5 -110 25 21 -71 51 27 -25 -38 -86 -45 38 -25 -24 -68 3 -10 -7 8 -111 34 -1 -7 97 -116 -48 -69 24 -36 -41 37 -83 -2 -22 3 -18 -1 -113 16 -126 19 -16 -49 -107 -25 19 -15 -71 35 -69 -41 -46 0 -52 -69 26 -36 -73 3 9 -97 -8 -8 -58 3 5 110 -36 1 -69 -38 -60 53 -49 34 -9 12 41 -58 -10 22 10 -30 -7 -31 -37 -7 -29 0 11 -35 -20 127 -51 -82 9 -62 -77 -1 65 -66 -24 -32 -38 -56 53 -20 63 4 95 -19 71 -20 4 -1 10 38 80 38 -90 -62 -19 32 22 -80 89 -10 2 4 31 41 -59 -41 -102 16 -84 48 -11 126 68 28 -36 -54 -64 -47 2 -70 -49 5 -59 18 -42 -3 -44 -34 -11 -21 -14 -10 7 -1 -10 -26 36 31 60 51 30 62 43 106 13 -5 -52 66 -2 -15 0 27 -5 53 -13 90 -60 -120 13 -75 21 29 -40 -6 1 -15 20 -49 16 66 1 -26 101 -9 60 11 -28 -17 31 81 -6 -71 11 38 77 -11 54 47 -40 -25 -13 -16 -44 -16 8 21 1 22 -38 14 -35 -2 -89 -40 -16 -39 48 11 -13 -28 -30 -15 98 29 35 25 26 37 -15 34 -3 -3 -127 -22 28 -81 33 -69 -92 58 11 -128 26 12 -23 -46 -15 -72 -125 120 -99 -17 -75 -40 -113 -28 50 -3 88 -47 -89 23 74 -102 -14 15 -126 -9 -66 -72 -89 11 113 -76 -6 71 48 -64 53 47 -45 60 -37 -69 -38 -39 44 12 22 -127 6 -62 90 97 -110 58 -16 -124 3 -10 123 -63 10 -10 -26 33 39 35 -21 5 -108 -47 -93 -5 -36 54 37 56 -126 -29 38 29 -17 23 -33 -85 12 -21 -29 -26 13 -34 32 -5 -2 -31 17 42 -79 -34 15 49 -79 47 -32 -89 -19 -12 -68 36 -32 -26 -46 51 -29 -93 -97 78 -45 27 100 -24 60 -13 34 19 65 18 -38 -11 83 102 41 24 -36 -19 -67 68 -26 -38 -48 -2 -86 24 -35 -29 -66 5 -41 16 42 -28 49 -27 -1 -36 -8 -35 59 -68 -11 40 -41 6 -14 -21 -12 -15 -7 -72 80 74 -33 -49 -42 -19 -39 50 -12 -29 -8 -59 21 19 -1 -98 -23 -6 7 38 79 63 4 -60 -48 17 69 52 65 101 67 -8 -6 -9 44 97 -8 -56 -73 25 -29 30 66 41 27 -127 -51 -91 9 34 16 -4 -113 -120 21 -17 -43 -19 45 10 0 -39 91 -34 3 2 -59 32 76 65 107 -67 -2 2 -23 101 66 52 54 -10 -5 30 -28 21 85 123 -96 5 124 -31 -82 -25 87 -60 47 -17 -49 11 -22 20 4 46 31 -67 109 -28 -58 18 -27 73 -34 -32 14 -17 -7 -16 36 -10 10 -96 21 -3 76 -106 -7 67 33 8 -61 69 -96 -3 -12 25 -24 -81 -123 -106 17 -61 82 41 -33 5 30 -47 -35 -92 -57 55 -41 -107 -29 -93 80 -50 22 -126 36 26 -57 -8 -39 48 55 -33 22 -29 20 25 -3 38 28 -47 22 18 66 -41 4 52 50 -69 -115 2 84 -112 27 39 -115 35 -42 -20 60 -19 -67 -84 -72 29 -57 -1 -64 89 -47 -28 -92 117 -17 22 -43 73 76 76 -27 -103 25 -11 45 -34 92 23 28 -15 48 16 -9 60 125 110 10 38 -6 -26 105 29 -123 -17 -1 8 48 -28 99 -126 66 124 56 32 33 24 -25 -127 80 -56 23 58 -40 -84 -127 -2 2 -27 -30 -35 -108 16 -48 -3 -11 -127 125 6 -49 -18 -83 94 -59 41 48 70 -42 1 72 -5 73 -55 84 33 113 -116 -45 -25 -69 -56 58 127 53 42 23 1 55 49 46 2 -116 23 40 4 5 -29 51 -128 60 52 -47 -126 27 84 -4 -25 -11 80 24 23 46 -65 14 12 -53 -65 -19 -18 -24 30 125 -13 6 22 -7 -6 -23 -66 4 -44 101 -111 -53 -32 8 22 86 -44 -23 -27 -3 88 -33 72 53 -30 90 10 -56 43 20 -106 24 -25 -7 -10 -25 -93 -18 25 -69 -39 10 -20 -30 7 58 70 -56 -66 -60 -79 -30 48 46 30 51 -95 4 -42 -30 -11 -22 -54 32 -3 -8 23 -110 83 -28 109 76 49 -71 -11 72 2 -73 10 38 -9 -95 -64 -94 114 -119 -31 -125 48 -62 -24 -22 62 21 45 6 -42 10 124 -127 127 53 -126 43 26 -10 -31 3 -72 22 -15 7 -5 115 85 26 24 -112 66 9 -29 13 -80 112 -30 17 54 -97 0 127 34 -16 -14 122 -8 127 -128 42 -2 67 89 15 56 -94 -82 -68 60 26 11 -41 -20 -21 59 16 -25 29 -56 55 -127 -16 -98 5 2 -21 -32 -94 43 -38 -5 -75 -57 1 -39 40 55 1 14 127 -91 125 -91 73 -33 19 -62 19 51 64 64 83 -9 75 2 -35 92 41 -67 -13 36 -52 75 11 -51 -54 70 126 4 -80 62 -68 47 -16 51 -14 13 69 27 -33 -59 24 -12 -11 59 -60 -11 17 -16 -33 -6 11 56 -11 97 54 -25 22 53 32 -125 45 -39 126 -33 -15 124 -13 42 80 -19 -33 127 64 66 18 -18 69 18 54 -49 -36 51 106 74 -58 -31 -33 26 22 25 -46 29 35 -58 -10 -83 -123 -18 -92 -32 84 4 109 49 14 55 -24 -36 20 45 1 97 -117 -47 47 64 -97 27 -36 -46 66 -64 40 56 1 28 47 -37 -42 8 25 -64 -22 30 -2 28 2 -46 45 -32 -8 -34 48 -41 39 6 9 -94 -47 -119 127 -9 -128 60 53 -20 29 35 -9 -57 43 -42 34 50 30 49 58 84 30 -77 -38 116 124 63 -93 -5 69 50 95 20 -19 -85 -43 -71 31 11 66 22 -9 126 19 42 88 71 -2 21 5 40 36 9 -40 -10 7 88 105 29 105 98 73 127 -70 -82 49 -2 127 62 82 0 -62 106 113 58 -29 104 94 48 38 20 62 22 22 66 53 -105 116 36 -28 123 93 -42 111 31 5 126 118 49 43 96 25 3 -50 118 38 59 69 87 111 -17 -47 -6 66 124 -85 62 -25 55 66 -66 -59 -53 -29 -108 98 -58 44 40 90 69 105 21 -55 11 124 127 -60 98 19 -2 98 -126 -104 -1 24 58 -68 -17 53 80 112 -75 -30 33 45 -127 -21 -52 -58 40 64 -8 47 52 7 27 101 28 -58 19 13 78 -13 -122 81 -44 -109 34 -32 -27 42 -55 31 -46 -19 41 -51 -12 -29 75 -42 -89 -81 -128 53 -7 3 59 -101 -52 44 -65 51 -67 -51 34 41 27 -58 -95 33 47 87 86 -49 34 -3 53 -15 -53 26 39 -37 36 -1 47 -25 4 -14 120 -46 -77 77 34 73 -31 -2 -18 7 18 2 62 87 39 -6 15 75 -124 29 55 -41 72 -22 -128 40 21 -70 39 -15 18 69 -39 -49 94 12 45 -62 -88 -104 -7 93 -118 2 75 6 106 -23 -85 17 58 -18 82 -60 -54 14 -5 -4 -9 -128 -56 5 8 78 63 -35 16 -53 75 116 -105 88 25 -83 14 12 90 -87 31 -68 8 16 -30 -101 -32 123 126 -3 -21 11 -11 -84 9 -4 -1 81 -74 -43 -59 -52 -3 18 -12 -43 -20 -34 62 10 19 -7 -114 -96 -35 -77 -14 95 49 -91 120 45 -125 38 52 -5 93 20 -4 24 -55 93 -124 -58 -16 -48 -79 -89 -76 -47 -18 -22 -60 3 16 -124 65 -32 -29 100 45 -47 57 -23 50 -27 -16 -31 -82 8 37 -24 2 114 -49 -100 -51 -19 24 -88 47 -27 20 -125 -68 40 7 -2 32 28 -63 -15 -61 -19 63 -37 41 53 26 32 -7 -51 12 20 -28 11 -9 44 20 -17 34 115 -55 25 -27 52 -22 -70 14 -68 -42 -118 -105 -8 4 30 7 20 81 38 -97 -62 -12 60 -5 32 47 -72 -99 30 17 -1 65 127 70 21 -16 -8 6 22 -14 -9 64 -11 63 -68 -12 17 1 66 -73 1 -88 -1 -40 78 21 -29 -27 5 83 -31 -41 -87 87 17 40 -17 5 117 -43 -22 -4 31 15 -30 14 29 -11 -31 9 1 26 35 -55 12 -41 42 11 24 -39 20 -20 3 -76 8 -32 -69 0 8 -22 4 -17 30 8 -36 15 -11 -26 15 -11 -11 65 -71 -25 30 11 30 -20 -14 -15 70 -55 -30 73 -22 -37 77 -7 66 -29 -49 19 -20 68 -61 21 0 -53 103 92 -71 16 -18 -19 122 -9 0 -66 52 -15 -62 -28 40 -29 62 54 -7 86 41 -47 7 51 -6 26 127 43 62 -68 20 -46 52 1 111 -44 -43 65 24 74 126 47 8 -54 94 -116 53 12 -122 55 23 4 -55 -8 53 -76 -124 5 -125 -48 -80 3 53 4 49 -32 -32 -113 -37 -100 -123 78 -16 -124 47 -54 38 -23 23 -66 56 38 -4 69 -18 -10 106 16 16 122 -55 49 -23 -50 -116 -63 8 61 97 35 98 11 -10 -10 -90 -31 124 -38 127 -42 -25 -52 42 -49 -78 87 -71 -19 126 -89 -35 -51 60 -111 1 84 9 9 81 34 82 -17 -11 121 86 13 -32 38 52 -61 -97 48 -87 3 89 90 18 127 5 -108 54 -17 -62 23 -65 111 -122 39 110 -113 75 -20 124 42 -113 76 -23 62 -39 -7 116 52 73 51 -4 27 31 -96 -59 -20 -89 109 62 -23 88 -80 -27 -29 20 15 21 -123 -16 -28 -5 83 91 -14 -1 -19 -23 90 -95 -81 37 -10 51 17 -3 -1 12 9 17 22 -75 9 -34 -106 98 109 -105 -5 -39 -20 67 -104 -13 5 29 40 80 127 57 122 -127 -50 -5 109 -73 75 -25 127 90 -5 -122 -7 -127 -16 19 -55 118 32 78 77 -127 39 104 -79 63 82 -57 97 -127 10 121 114 -114 64 -28 48 -2 47 -31 35 17 -38 -122 -59 32 -39 91 -53 -59 33 -62 104 -65 -48 127 64 -32 -68 83 -57 127 -44 19 -97 -17 -38 116 57 -82 76 66 31 70 60 76 6 33 -80 -45 23 -61 60 57 34 -37 72 49 77 -42 -66 13 9 -69 7 107 -11 -41 34 -123 11 127 6 86 -20 30 31 41 -45 -127 125 -45 127 34 -11 -38 -128 -3 3 124 -125 -49 105 -26 -59 51 69 60 51 -38 0 -48 -74 69 -92 -24 30 70 -94 127 15 43 -99 50 -85 60 -61 63 -15 -22 102 67 29 96 -78 -108 51 57 -55 -55 21 -25 83 -8 -12 1 -23 120 16 -64 -20 80 -95 63 63 -26 -72 -35 58 122 32 -27 5 -28 112 81 47 -39 17 -105 27 7 -25 62 -81 7 -39 26 -84 -82 -17 6 27 -124 -60 -9 117 -50 111 -10 -77 49 33 -19 12 -70 50 -9 7 82 -54 67 30 -35 32 -97 51 62 4 1 22 36 55 -49 -40 -29 34 17 30 -128 15 -8 -62 83 59 23 -29 -34 64 57 0 2 -46 120 25 -34 15 -55 79 -66 30 -66 -67 54 19 17 -11 63 -70 -11 -95 13 -33 72 57 -63 -6 64 -65 116 -29 -37 -57 -31 -4 -47 24 50 -31 15 -80 103 -11 -17 -101 104 46 -5 -7 -80 59 114 -2 14 -19 49 123 -114 -54 -2 2 -116 -9 87 -3 52 6 108 4 -7 -5 59 -78 32 -7 -114 127 41 -122 17 49 -20 70 -27 64 -20 -25 96 -128 38 -125 86 65 -83 -31 24 78 -41 23 -77 -99 -88 96 -38 80 21 1 27 -120 -59 -7 -7 -118 -8 42 -15 -20 71 87 36 -73 72 51 -53 61 -29 53 -27 -102 16 126 -11 18 -53 126 33 -15 -17 -60 -104 -99 -58 -54 99 -67 -28 -20 125 -107 -25 71 41 -19 66 29 -27 119 44 124 -100 -96 56 -30 29 -94 39 73 81 -48 95 -63 99 -94 125 16 39 57 -32 -3 -40 -96 -28 71 -19 50 120 -96 -122 -7 107 123 75 59 127 126 -53 127 122 30 54 13 26 -127 -86 99 50 -40 41 -64 -26 118 62 -30 25 -37 41 126 -44 -1 39 -14 17 -27 -85 -77 -2 -32 20 125 55 -23 -17 -7 -66 -33 -71 -57 -21 -127 -70 -116 -35 52 -62 69 67 -19 -15 -125 69 63 -48 33 -96 92 79 -15 69 -69 39 -20 -18 100 -56 -6 -9 -101 28 35 -127 -123 89 -88 26 -84 -83 22 64 90 7 -66 -102 -46 15 -87 -52 -127 78 99 -67 -97 -79 -4 20 21 55 10 7 -83 3 -52 -72 -34 -66 50 52 -13 -29 -34 -1 -10 4 127 -47 3 38 9 118 -40 -69 -83 -127 -16 71 -31 20 24 -41 41 0 -88 -25 24 60 -86 54 123 121 127 55 4 29 42 -63 81 -44 -106 -58 -54 -81 72 -84 -104 29 13 60 13 -67 110 35 -38 87 61 -92 -16 100 23 85 65 7 32 123 37 51 -11 69 -128 127 11 87 41 -56 -35 -123 -17 -39 6 -58 60 -12 125 121 29 -70 28 -60 -59 -40 26 -28 65 16 -17 -9 105 -21 -13 0 93 -42 -54 -51 -1 -49 45 83 35 -124 54 1 -30 49 -38 -29 -1 51 -64 19 81 6 34 24 -3 80 -66 -26 -7 -66 33 -63 45 48 21 25 -63 48 -50 -16 -113 43 4 -125 2 -38 -38 -26 17 103 45 -13 -47 -108 3 -24 37 32 -22 104 -22 -22 -52 -54 29 91 11 -72 -128 -105 54 21 -21 116 85 15 -17 79 -104 -55 -16 -36 61 5 -19 112 105 80 -44 -23 -6 -62 -33 69 43 -23 -8 -58 71 26 -43 17 -21 -106 -54 -50 10 14 17 21 8 95 -9 -49 -3 72 -29 94 70 8 126 -34 12 89 -2 -1 61 72 56 -25 19 124 -49 30 -27 51 4 -45 -52 35 46 36 -22 -55 -15 125 41 -42 82 -13 23 -98 -60 -83 18 41 25 -18 -33 -126 34 -22 -19 32 -36 24 -51 108 -29 38 44 -93 -38 3 17 -25 -93 -15 8 0 29 3 -68 -24 -36 -34 -14 -19 46 -42 -15 71 -40 -42 -37 81 -32 -22 59 34 -12 -90 -53 -23 127 -26 0 -47 -109 50 -55 -72 -48 -43 125 55 -12 33 -62 -53 -40 -28 -16 5 33 10 -12 47 43 23 -46 -92 30 70 56 -60 -49 47 -27 14 -29 -102 -69 61 17 -72 -54 21 28 54 -96 -17 -97 3 -71 -61 48 -49 -23 -126 27 126 32 -97 9 -4 -57 95 64 68 -5 -27 39 9 7 -10 -46 122 61 71 60 45 -81 -128 42 -21 71 -9 82 3 79 35 48 -19 -126 -4 -33 -41 23 48 67 63 28 28 30 -21 -65 -80 117 -28 -42 21 79 45 10 51 49 58 76 20 58 53 120 64 127 33 -40 15 -7 -7 -66 -63 70 -50 69 38 54 85 122 -39 2 -25 -73 54 42 0 39 86 -108 72 53 -57 -45 57 -93 28 -24 -17 28 -8 -94 107 63 -43 -84 48 -82 124 51 58 -35 10 112 42 -28 123 17 121 18 81 -52 125 -40 -16 25 16 110 5 -3 79 35 41 -119 15 87 29 -16 73 32 -56 91 35 49 -35 -73 127 45 -118 1 -99 115 89 -127 -55 -125 50 55 -30 -10 -20 17 22 82 -24 0 31 -2 -120 91 -7 -74 7 -62 -123 -79 87 32 -24 -21 32 48 9 45 91 65 -59 36 -64 -70 26 -119 64 -127 124 127 25 -74 22 94 -102 25 -49 24 51 -41 -54 -12 -100 68 28 -76 -79 -128 -8 62 -37 47 -42 -1 -26 -88 65 7 -103 30 19 -15 29 127 -39 21 78 -52 57 -35 56 -11 -44 -28 47 75 -53 -70 42 39 -9 -64 22 127 -68 66 57 -56 124 -65 -46 87 20 -54 1 122 -23 21 -69 127 -71 81 -64 -23 -26 -109 39 -17 11 124 -69 -24 -83 105 15 15 -42 -27 -30 19 -7 105 -22 -63 15 -127 47 89 84 -37 15 51 22 -36 11 -40 -76 -70 42 -24 -53 40 89 110 127 15 38 -102 19 -9 -17 93 13 50 92 -62 -62 13 71 25 20 -122 -27 39 -62 -112 14 -60 -41 102 -24 1 18 11 32 -17 48 19 39 -76 -18 -40 40 -42 -1 36 68 30 -10 13 -55 -22 21 63 -16 61 114 59 126 2 -22 -11 -8 85 -13 22 -117 10 -12 -66 -23 1 29 -34 63 106 56 9 69 27 81 -23 24 -51 9 42 41 -28 -42 120 90 -37 113 34 -87 17 72 32 -34 62 -77 50 47 71 -16 60 -48 21 -14 -22 84 -2 105 20 -43 -17 -6 99 2 -16 91 -29 72 -45 34 69 24 24 7 -102 -11 -69 43 117 -39 14 -12 -102 -63 53 54 76 7 -2 12 61 -71 51 3 -30 -26 -31 27 -94 15 15 -4 15 -6 22 -113 -50 68 -73 31 -45 -1 52 121 -12 7 96 -61 28 24 6 102 -99 2 119 94 48 -45 -20 -67 -88 54 -104 78 -56 18 -14 97 -59 -84 10 78 -54 -17 50 55 27 -13 46 47 -76 18 -35 -123 31 -50 -127 -65 65 38 29 90 12 -61 -2 109 -83 -22 -24 41 -118 -99 116 60 45 0 -56 123 -45 71 42 -81 95 37 -32 -89 2 -72 -77 -33 -34 70 2 10 -3 119 -21 44 -10 -76 -126 9 -79 -47 -6 -5 -62 -62 -72 -15 -50 -4 -124 -76 -65 -11 -8 -81 -32 16 -49 84 6 -128 1 111 54 -63 61 104 58 -6 46 -11 -59 -65 -54 -77 18 -20 -77 57 53 -51 -20 39 71 17 103 18 10 -34 9 43 62 -55 75 74 40 70 -21 46 -13 32 19 84 30 93 -20 11 -2 -7 -4 -34 -6 56 -18 26 -10 89 -17 109 -21 83 -19 -4 52 -108 -9 -56 4 9 3 56 -83 -15 32 126 59 41 31 55 22 57 92 50 109 16 63 -18 34 -46 75 -57 -23 92 1 126 126 -35 127 -42 19 -62 46 -35 59 122 -1 50 -42 32 -44 -95 -47 58 -38 16 61 70 60 8 55 28 39 52 -7 0 -20 -23 -52 -1 13 72 -58 -48 38 -90 27 -23 6 78 122 -29 45 35 -51 71 -36 -12 -36 73 63 5 52 16 -44 5 -95 63 49 -83 40 24 42 95 3 19 27 75 19 -56 105 92 -104 -66 -13 -19 -23 24 -124 16 -13 -37 38 -15 47 24 -16 54 -27 -11 -82 35 -17 52 -12 -36 44 -37 -58 -2 -33 -89 43 -11 66 -24 45 60 -15 -31 -53 14 -121 31 -25 -14 62 35 -10 5 -19 70 16 -38 -19 -7 16 -3 5 -112 29 42 27 -57 -32 -30 63 -25 12 1 -26 -63 -19 -14 22 -31 72 -20 48 -33 81 -13 -74 -14 115 -83 48 -30 51 60 34 -24 35 -14 67 17 23 2 -92 12 31 -89 32 -86 -95 -14 47 -64 -24 64 71 -40 16 127 29 6 -41 81 65 81 27 -102 10 -89 -31 55 80 -11 -1 -10 58 39 63 12 -5 -56 -91 -38 88 -60 2 -10 95 -89 15 -1 -31 88 37 50 45 44 -85 -62 6 -70 10 -55 -50 -68 -27 -52 -64 -102 2 -16 -29 52 -4 -8 -5 -3 -13 19 -21 18 -109 -15 -127 72 51 -50 -61 40 2 126 93 -114 -47 -61 -33 50 87 14 -48 -71 27 -3 34 -63 -21 23 -101 86 -31 55 33 18 57 125 -121 -19 -15 -63 -108 3 102 21 20 -3 40 86 6 -97 61 12 6 19 72 7 76 -127 21 57 9 -57 -38 51 -1 -117 44 -76 2 91 9 -8 -33 15 -24 -53 -13 -65 39 66 4 30 25 -123 -46 39 -84 -62 57 -114 51 -73 -62 -58 -13 -67 -61 -40 -72 -71 19 -27 11 -33 -18 -16 98 -82 -21 10 79 -25 0 -14 28 -11 108 -42 -24 53 5 115 99 16 -36 126 -40 -4 48 -81 47 -19 42 -17 105 14 -23 101 -44 120 -10 -7 -29 126 100 -32 -63 -66 -5 9 14 69 15 -54 76 19 -30 -43 -29 2 87 -49 39 -16 52 12 -25 8 44 -22 -17 62 13 -40 19 -2 52 37 -12 8 -41 -55 40 59 6 82 75 30 90 46 -59 -51 -49 103 -118 -51 34 53 -55 -75 59 71 -120 -85 28 4 -22 61 5 5 -5 -18 24 -81 46 -1 122 39 40 35 -120 -41 54 -49 16 126 -10 -26 -27 38 -66 -14 -73 -39 -27 21 17 -66 -51 -128 -26 27 59 -95 -79 -127 38 -67 -49 -57 -69 -111 39 44 8 39 -41 25 67 -19 20 90 120 21 -31 -47 16 100 -29 65 85 50 62 -39 54 117 -128 57 60 31 27 -85 -8 -61 -50 95 5 -61 -59 -55 65 23 55 -10 -20 88 -67 -11 -64 47 4 -36 86 -20 -118 -38 -27 27 39 -66 69 33 -94 -47 5 78 -4 39 -29 -71 -29 79 60 43 -5 -45 1 -85 122 23 -94 23 39 -51 25 -28 64 29 -106 5 49 14 122 -66 -57 2 48 -120 0 -120 -36 -13 -11 -100 30 -61 18 -124 4 52 -58 96 0 -33 69 -54 109 -6 -116 81 -86 -78 -8 8 -94 55 -50 -89 40 -80 24 -34 -97 2 -52 2 54 -6 29 -29 -64 126 60 -82 -67 28 126 -56 123 95 59 -115 -4 26 17 60 -29 14 -61 -127 45 -43 34 -13 45 -18 66 -6 -35 -96 -94 82 51 -45 -52 -32 88 -102 -42 -24 -50 -68 55 15 -64 113 17 127 61 41 -108 -47 20 -29 92 -67 126 8 -60 -82 78 49 33 -24 22 22 45 43 -22 48 121 -33 0 37 73 -30 38 48 49 37 41 -9 51 10 -35 34 -102 -16 25 -23 5 2 -31 -48 57 30 36 6 -48 5 84 -12 -36 -45 -57 83 17 -123 -18 63 -42 12 37 -73 27 21 126 -45 16 87 -67 3 6 -63 85 25 -60 52 -15 -56 127 -1 -103 -100 93 44 -7 -55 -30 -46 49 -59 6 -46 -16 44 51 -76 67 -29 -42 -128 -77 23 -118 -32 -26 -1 85 99 37 -52 127 -75 126 -17 106 120 -19 126 -128 36 2 -51 49 106 -45 29 -65 69 -47 -39 121 -78 -35 66 62 109 123 -2 -108 15 -121 -16 -119 -62 -120 -54 -56 31 72 120 26 24 -67 6 102 86 39 -31 2 117 -68 -8 80 -87 46 37 -91 -67 -76 81 65 127 51 127 126 -128 87 -67 -75 29 -52 -114 -34 -4 44 72 -45 -105 -89 -9 -30 124 -124 17 64 17 63 -50 16 65 -127 97 -86 33 -65 104 119 -60 -53 48 0 6 35 -122 16 -100 -76 126 52 -9 74 -1 -102 106 52 -55 48 58 3 28 44 -12 -2 112 40 120 26 80 -62 -16 127 122 -125 -8 69 23 -25 2 81 51 16 6 -26 -30 62 73 1 63 -10 -30 98 26 -51 70 32 -90 69 69 49 125 -7 -53 126 71 93 -44 -59 4 -62 -114 17 5 -116 -45 27 51 -32 66 -124 97 -37 -100 102 -46 4 -40 -99 41 -13 -82 45 -35 49 -127 79 91 -41 -19 58 40 -123 -88 48 9 35 23 55 102 121 17 -30 39 44 2 87 -17 87 -68 64 -20 9 25 -24 29 -68 -118 -43 -88 41 -78 -117 -14 127 -128 95 48 -38 124 85 102 -31 6 -9 -3 52 60 -124 60 -38 23 94 -27 91 -42 -10 -30 -64 -9 -61 -26 -63 -66 -5 125 3 -55 29 -60 -75 -21 -93 20 -16 -13 35 -58 -63 -13 -100 -120 -28 -52 -10 -3 -65 -22 46 81 -14 -38 0 -119 -43 13 -24 -123 49 -67 -68 -89 -18 -121 38 120 -85 88 27 -44 15 12 -116 -71 14 -105 58 51 55 11 20 56 126 -1 42 9 -30 -27 28 -13 -31 44 114 124 -126 -56 -14 -29 49 91 -63 1 12 -58 -51 -58 11 33 33 -18 56 -82 -39 -100 -119 31 -126 -80 -23 64 -66 95 -8 -120 -43 -11 -16 23 -48 3 -3 -64 67 -1 17 -59 -83 -10 88 77 -125 -7 37 32 -50 -82 -30 21 -30 -25 -47 -87 1 56 4 119 -58 -128 17 -124 -12 90 -30 -10 21 29 -91 -75 23 -7 6 14 -74 -47 -123 -48 -75 -126 -39 -27 -33 2 27 -9 -103 -127 10 74 45 38 32 -65 86 -116 26 -18 -30 -38 53 56 -126 90 -89 34 87 71 40 4 4 -109 -53 -37 30 -93 -38 -29 -7 -70 -21 44 8 -23 -35 -17 -128 -3 42 -17 51 -72 -12 22 44 4 -123 -92 -12 -107 7 44 124 127 21 -103 31 -73 -43 -28 -4 -127 -34 33 30 -127 -3 -7 4 58 -48 36 121 -57 -128 7 -128 -12 18 54 124 36 -86 29 50 -26 31 51 -61 -34 96 -117 -4 -94 62 -66 101 -95 121 9 -101 -32 26 -22 127 32 49 -94 68 -85 8 72 -106 74 53 -28 -34 -23 14 -50 -64 -10 -92 19 1 -23 -38 -70 7 -19 -27 87 -11 20 -71 -64 -33 -3 54 -42 46 20 85 50 -52 44 -36 1 5 99 -45 -51 -73 56 -48 -26 118 30 18 -64 4 14 -114 -7 45 -4 -2 -55 -17 17 11 -12 -7 -24 -98 -14 -51 -70 83 20 56 53 53 -94 33 34 -32 -58 -2 -61 -87 6 -13 127 -90 48 -29 58 -26 -66 39 59 -11 -69 -16 54 61 124 41 127 -84 -84 36 -126 67 -11 -59 -58 46 -11 -12 12 3 61 -25 45 60 78 -4 -30 -52 -72 -76 24 49 -48 -27 45 -104 32 41 -54 9 -96 -37 55 41 38 64 -65 23 -38 -25 105 -65 36 -13 -23 -15 -52 -128 -29 92 -18 73 -6 -63 -3 -32 9 -39 -3 -81 -126 29 -48 -54 49 89 14 -120 18 3 -14 -8 -8 -67 12 -21 41 3 22 -79 20 -115 -6 127 51 53 -11 -35 17 -32 27 -93 -17 -77 -8 33 4 4 -110 29 -28 -89 88 56 -56 42 -87 -34 -8 77 -51 51 -58 13 13 64 12 -6 -86 -28 -46 32 -17 41 55 48 -28 -59 3 127 -46 -70 68 123 6 -43 54 33 89 -117 98 -80 -104 0 -30 -41 -44 -60 12 -88 -31 14 -67 -30 -41 -3 -90 49 48 -1 12 -33 70 69 -13 5 127 14 -16 -128 -126 -66 43 9 0 8 -28 105 -52 45 24 50 33 -108 11 -127 -122 68 -46 -127 115 -45 20 20 -110 -87 -5 90 54 11 6 -17 4 39 18 9 -22 -57 -71 75 127 23 65 0 -91 -126 19 -28 -36 25 108 -48 124 19 -47 78 -23 108 -40 -3 86 -56 -67 -126 2 -81 -114 40 -54 -128 -95 12 51 103 -127 122 -104 -59 -12 78 -34 -30 -67 -8 -126 -119 -40 -82 -113 122 64 -124 115 -5 -15 -49 -18 1 105 -32 39 -68 -96 8 23 6 -48 26 -38 29 -61 -125 -24 -88 -100 15 -13 80 124 -22 -19 -91 -56 -58 73 -61 -19 80 30 56 -22 -109 3 -15 40 61 41 -26 -63 -25 37 50 18 60 34 -111 76 -65 108 4 2 -6 6 1 2 30 -123 71 -73 -6 -53 39 -3 124 32 7 -9 40 -12 -68 -42 -86 -19 5 -15 -44 21 33 103 27 28 -73 58 -79 -59 43 -71 76 39 33 -19 -46 56 6 14 0 -61 23 21 44 -6 3 -96 1 -55 23 60 -50 -5 -92 -4 33 -1 75 36 -74 -69 -21 -45 -36 -1 -93 -21 -125 -19 -22 -15 2 92 14 -27 -20 29 -54 -8 33 -55 -21 74 32 -29 4 29 20 78 37 -33 4 86 16 78 67 -9 46 -45 -9 29 -55 -28 67 16 -24 80 41 17 43 -11 2 -22 -15 127 127 -75 23 102 -19 40 37 -80 -2 -79 -58 -38 24 -116 -52 -19 -19 -23 -63 78 82 68 -64 -8 -1 -48 89 43 57 11 23 36 61 28 29 1 79 72 22 -34 14 37 -36 8 -80 -58 -60 -24 -33 -49 117 -8 -56 -98 12 -23 27 -4 6 -106 -16 35 92 -57 44 28 -120 -19 27 19 15 -46 -127 -25 -37 -60 -109 -89 -73 -14 65 25 -124 -19 -37 -50 54 9 2 -8 87 -15 -32 33 -71 41 -19 -90 -83 -19 4 -6 95 39 -55 -45 -88 -69 -54 -121 -49 -16 -98 -33 25 -68 -47 -19 -13 -8 35 -38 -8 -18 -118 10 41 11 29 65 1 32 -90 -91 -38 -123 -125 11 -79 -107 0 -93 -8 40 29 -57 -67 -26 -29 -118 93 -41 -127 -127 -45 -36 0 -63 -27 -65 -8 -126 -41 -1 -31 -28 50 -6 -18 -50 33 -10 -107 -48 -34 58 -56 61 10 -16 2 -111 26 -57 25 -64 2 17 29 83 49 -11 1 -16 -8 -18 25 -40 -10 27 -45 66 -53 -6 38 18 -41 -57 -57 -22 3 -9 -5 -22 -36 -95 0 -29 36 -52 17 -17 13 -70 -34 -3 21 13 -17 -23 -66 -22 -18 -101 15 19 27 -23 77 19 -23 39 -17 -57 -26 -10 -26 5 -20 12 12 -42 7 -67 -52 -33 -22 -33 14 57 -32 -4 -31 105 31 12 -4 -7 -13 32 34 -13 -9 -12 39 -3 -34 39 12 8 22 -82 22 7 18 -35 -98 -70 35 10 -14 -4 1 -79 -32 52 -78 -4 -62 -20 -60 74 -77 -6 6 -80 11 49 -70 -67 -77 -30 34 126 -21 69 -9 63 -86 1 25 -36 72 -11 20 20 -17 -19 -98 -91 38 44 93 -4 41 -91 49 -20 -37 -54 -28 -8 -58 -7 -2 3 57 -36 36 62 20 -33 1 19 -11 -22 -20 -17 3 82 13 -93 39 -8 50 83 -20 123 53 -69 53 -22 -25 20 122 101 -1 -72 55 32 57 -49 -54 -127 -20 -83 58 -25 92 36 16 85 37 -24 -8 -64 -3 58 5 -125 -106 -30 104 74 113 23 53 32 64 -95 85 -30 39 -22 27 -14 2 -41 -3 -17 38 9 20 104 -95 35 -38 8 28 52 -115 51 54 -7 48 48 114 -38 6 -78 41 66 -38 -40 17 25 79 77 -39 85 52 55 12 -45 -54 65 -52 12 -8 11 -86 20 -2 -127 -63 -74 -37 -32 -44 127 -34 2 95 -14 47 -30 33 -53 -127 -8 -5 -5 -9 -44 -16 16 -45 -55 41 84 -49 99 10 -104 40 -24 -42 -57 -11 -26 -127 -5 -36 -80 -43 -38 110 -18 -23 -7 -16 -33 -51 -36 -29 56 -55 -6 29 -71 -63 -72 50 -61 39 -34 91 -7 -39 -11 41 -122 -4 -13 27 37 45 -47 22 -17 47 -70 34 -7 -18 -58 100 29 -102 -55 9 -18 31 -27 -16 85 -3 -1 47 46 56 -47 -29 124 -66 19 -34 44 45 40 -21 35 4 -13 -37 -12 -42 64 -71 -41 33 42 -40 -20 -60 12 63 -46 32 1 -55 -36 4 -41 -73 127 14 3 118 29 -12 27 -26 82 34 75 -95 33 -1 -18 71 -47 -74 -18 -44 24 40 -28 10 -45 44 12 40 -27 37 -30 26 -103 22 -6 -62 -68 22 -93 111 99 12 -77 -53 -4 50 5 18 24 -35 -11 122 46 -11 -52 9 -20 -116 -30 -21 18 67 36 -18 -60 -106 36 123 -84 -7 -110 -94 -90 -61 16 -34 -125 -81 -57 -83 -35 1 25 118 19 47 109 110 41 -70 -83 -127 102 -50 -54 -16 -115 117 -40 -29 -28 -25 -6 119 -6 -43 -16 21 -37 -9 81 -123 -95 80 -27 -17 35 -57 7 99 49 15 1 38 -79 2 8 -110 10 68 -33 67 -49 -108 5 -12 -121 5 9 107 -16 -33 -41 117 -36 71 -30 72 104 -99 -4 29 -19 55 -104 21 -21 24 -55 90 36 -30 19 5 107 -68 -87 57 126 44 43 -69 36 -73 74 61 8 -89 34 103 -24 -32 118 -69 -47 -39 -8 126 34 -58 -70 -76 60 -56 22 28 14 -36 -89 80 105 -28 18 31 -107 34 73 125 -93 -125 -35 26 52 -90 2 -42 -45 114 -18 81 127 39 27 -53 49 6 65 -48 12 -74 9 17 60 116 42 46 58 26 96 -33 81 64 -71 -59 71 -59 49 26 -14 -3 -44 -34 115 -5 -28 -21 64 118 -16 -48 -37 46 5 -75 36 -53 47 95 9 -29 -52 -12 -78 16 76 12 -47 -8 -24 0 -56 -53 -19 22 -42 29 -70 -55 9 -53 39 30 98 58 -14 -90 77 -41 -7 -125 42 -13 -53 -1 -53 3 29 -36 87 27 -45 -51 -13 72 18 -23 35 9 -34 -88 -19 18 -12 -125 -124 -19 -30 -17 -8 -59 11 -75 5 64 -48 36 19 -96 -127 7 -67 25 30 -25 21 -46 76 -24 31 45 98 -8 -2 26 32 26 -22 -65 74 -109 -16 34 42 -16 31 -2 -40 75 50 -24 39 27 -119 7 -27 -25 -13 46 -27 57 18 -20 20 -26 -55 19 69 -66 15 12 -9 33 9 -34 -53 -38 18 -56 107 55 22 -19 51 34 -33 -16 -55 9 -84 26 3 58 2 -7 -87 56 46 -125 15 -37 19 36 -1 -11 16 -55 -121 9 -32 58 -59 -30 -27 59 11 -33 -4 78 -24 -81 -51 48 -14 13 29 97 -14 -121 10 36 -25 41 7 -40 38 -17 -35 -71 -41 -122 33 -38 74 44 5 17 11 -46 -47 -40 -21 89 -7 -44 -1 -23 125 21 51 -30 -1 16 35 -38 -50 34 33 -117 119 -25 -126 48 -11 44 34 4 17 4 6 87 11 -7 43 53 -14 32 -29 -31 41 72 -9 41 -23 71 -4 56 -89 123 -62 20 -100 4 -21 29 -43 73 40 -23 -18 34 68 -47 -58 -78 42 -30 -22 -60 17 0 15 -48 -18 7 20 23 -4 -11 18 -85 -9 70 10 101 -5 -17 28 70 -19 1 72 95 -35 1 66 -10 44 -14 -4 44 -50 28 -35 -101 97 46 -108 -33 -84 -3 -45 34 -54 -69 49 -62 -69 102 -20 -3 33 -21 10 66 -40 79 -35 -75 22 46 -16 10 52 2 -44 1 57 -71 35 12 -37 57 55 -40 14 -50 30 -17 50 39 -34 13 33 -57 -40 14 32 -37 61 37 -97 124 8 75 125 -14 64 -16 -33 -14 9 63 4 9 2 -41 40 126 126 51 26 -32 -81 67 86 41 35 29 3 -19 15 0 13 56 -33 75 45 -23 0 36 19 57 80 -16 83 82 55 15 38 -74 46 66 -24 -18 55 -9 53 -30 8 64 -10 22 127 112 43 -39 33 -79 126 28 109 17 3 58 52 -2 78 -10 64 -14 72 62 40 111 123 -16 47 127 81 -30 -29 46 -11 -45 11 -26 -29 42 44 -56 3 25 -24 1 -43 22 -79 -49 15 -24 -65 -8 -45 1 26 -12 -43 -52 126 -19 -64 42 7 -15 59 9 -25 -25 -10 58 -27 8 22 11 -58 -81 17 64 63 -26 51 -40 31 -62 74 12 -63 3 71 -45 38 -25 -95 25 2 -23 13 0 -22 -2 -25 -20 11 1 -18 21 -49 -55 -34 7 -95 -55 -19 -55 6 42 20 -11 -3 -72 3 75 15 -74 11 -5 9 90 -125 122 62 -108 -93 -17 18 49 -2 19 -6 -128 -39 28 -93 -32 73 46 58 127 -23 92 -127 -50 -63 93 -60 -87 -128 -56 -70 -19 -21 -37 -49 -7 -21 -44 -63 125 -59 26 -12 86 -119 38 -46 -29 -11 -27 37 -2 124 -38 -25 20 122 -128 18 2 68 -66 -74 32 -127 -6 -28 -69 -128 8 -65 8 -92 -15 26 123 39 64 19 -85 -127 -126 38 -30 10 94 51 27 -21 54 40 108 53 -34 -59 -29 -12 -44 36 6 -107 -97 6 46 -10 -41 -28 -36 0 32 -86 22 -41 -33 -60 2 -31 -20 -17 -120 -42 -5 3 -22 -65 -45 -64 54 -70 -15 -48 -21 -127 -117 26 -101 -60 -31 -124 -11 -23 25 -99 -102 -98 -40 -58 29 -68 21 -59 14 -47 5 -63 -40 50 -83 -49 -125 -78 32 4 -12 -64 29 -101 -22 -73 -29 -31 -31 -88 27 -80 -59 67 -99 -29 22 -67 -70 3 -60 -82 -58 -27 -5 -114 -72 15 59 -57 -69 -19 -38 10 99 -66 127 -10 32 54 31 -29 -87 -18 -44 41 -8 21 -19 12 -66 52 -8 20 -85 -21 20 -67 3 42 10 -50 -47 -21 74 61 -100 -65 65 -14 127 -59 -26 -30 -24 31 26 31 -27 -21 14 -73 49 -52 31 52 -72 7 -24 -14 -1 -79 -30 39 5 -2 -93 -10 37 -17 -53 -106 36 -8 -46 22 -26 -1 -28 12 81 -2 -105 34 16 -19 -54 -111 -12 19 72 -30 64 7 11 -33 113 47 109 75 -94 -84 106 34 -22 -103 13 127 50 -125 -23 -74 -13 75 49 108 -85 103 5 6 53 57 28 43 -38 -8 -29 76 6 -6 11 59 29 -25 15 -76 79 -73 -1 25 -101 77 27 84 14 0 -23 2 22 107 35 30 71 24 -36 90 -75 -28 -47 -106 -127 56 44 -64 -16 31 13 -23 -81 -4 -7 7 121 -55 -58 78 45 -44 61 31 -6 -23 -38 8 -94 24 85 -39 -69 19 -82 -69 -47 97 24 -128 -26 72 62 44 -78 -108 3 12 -28 37 -127 -126 124 -57 3 -85 -58 -43 109 -76 -59 -36 -83 -6 -39 -123 -36 -41 -46 5 -42 -32 -67 10 -127 -71 16 -47 -98 -25 -87 -51 -15 92 -36 32 53 55 -18 -60 123 -35 -4 -27 -64 14 10 37 -31 52 127 -40 -17 109 21 1 -1 -2 -78 56 2 40 79 -66 -54 -121 -8 40 39 -82 -46 18 -60 -18 -11 -57 -42 -76 -58 49 -6 -62 19 21 25 49 46 103 46 16 66 -127 -100 -3 -85 12 4 61 2 25 126 17 1 8 18 -27 56 60 -115 28 -100 18 35 77 -39 22 47 8 56 15 40 11 -96 10 24 18 46 -43 -94 12 -83 9 16 -20 27 -13 -61 -71 122 45 -58 -80 27 3 -44 48 66 -29 -2 0 126 111 27 -8 -36 40 -52 61 -68 -73 54 49 36 -9 -16 20 -1 49 -55 0 -116 65 85 -76 123 20 -13 27 60 -13 62 84 -3 0 71 11 -29 -100 -124 -111 -11 30 17 -8 77 -31 -17 95 58 -19 63 66 -21 0 25 -37 -82 -39 109 26 79 -2 21 -31 26 11 63 -38 4 -30 51 64 -50 127 127 4 -111 -33 -11 26 115 -40 12 45 60 52 48 -66 85 -73 36 -28 -108 15 -57 40 -24 47 100 87 -83 10 61 2 -50 -5 4 -36 38 38 77 52 10 -20 -128 4 97 -35 -5 -29 -63 -11 11 70 -88 -9 -106 -3 -30 54 -34 -28 -51 -35 -22 38 -40 35 -13 -66 4 -24 24 -51 -52 -59 36 29 -9 -26 -77 -115 17 -5 5 -50 -44 -59 -30 22 -112 -64 -29 -31 97 49 22 -28 -20 -3 -45 4 -26 25 -6 -21 62 -35 -22 116 58 -18 -55 -4 22 -6 -125 -10 -120 -36 -73 31 31 -38 -24 -123 24 -66 39 -33 -50 -31 11 -106 -8 -5 85 -9 30 -99 -34 -26 -46 7 -38 -67 18 26 -73 15 -76 -113 -9 28 39 -15 33 -15 -33 36 3 17 24 -20 -20 -21 8 -20 15 -22 -22 127 -40 -16 9 -10 58 30 -48 10 -19 -45 -7 78 -23 13 -18 14 86 77 21 -34 15 -108 -8 -2 52 10 -1 39 47 11 16 8 24 -15 -23 20 40 -20 27 6 -12 -62 54 14 71 28 -53 -29 39 33 16 17 90 14 -40 -121 83 0 127 98 5 -10 -26 -121 -14 -18 106 92 53 -53 -31 18 5 9 22 11 -69 -8 3 -36 73 -38 8 -5 49 46 46 32 28 -60 -25 23 120 10 41 40 28 9 -66 -96 -39 -51 -34 -54 24 70 -29 -16 -43 18 -8 -107 -119 -42 -19 50 7 -32 -36 5 -37 42 17 27 -19 -47 24 -62 48 106 -37 44 -40 -8 43 -84 -43 2 -35 -19 93 11 -64 -62 27 17 66 -17 36 -56 5 -66 42 -17 -41 5 46 -29 80 33 31 12 -40 79 -8 -25 30 -17 114 -121 67 124 17 56 -44 58 -104 -54 83 70 -14 5 57 123 -102 -37 -93 2 -39 75 -73 122 77 79 102 23 -116 26 -49 25 43 49 116 -17 20 73 23 82 124 47 -70 -127 19 -39 -74 59 -38 -84 -10 68 0 -125 75 -57 -2 -8 24 -52 102 124 127 -55 -95 -42 -19 -23 11 -123 -98 53 124 -41 31 32 -123 8 8 38 13 50 -80 9 83 64 124 25 -69 -52 61 48 -84 50 -86 -104 -63 -123 5 40 50 -37 -21 -15 23 -71 -94 -46 6 -67 78 -85 -99 88 -121 -4 94 -2 6 126 -51 18 -40 61 21 -7 -35 -113 110 -63 124 -44 29 88 -102 20 102 -13 -36 -45 3 94 -61 -93 -26 12 -26 76 7 81 79 -2 10 -12 -30 6 -34 -119 35 13 -125 -36 -126 18 9 -16 7 65 -76 66 15 -2 -18 -33 1 -102 11 -30 -47 14 -67 -117 126 -39 -12 21 -40 67 23 20 81 -45 79 58 -50 41 29 52 -103 91 -29 126 -16 20 -75 58 -47 72 -126 -35 30 -34 -47 34 -66 20 -77 12 88 -92 -97 -25 -104 -125 82 -7 -125 32 97 127 52 21 -89 66 23 -125 58 24 125 -18 30 9 8 31 29 119 8 -34 -55 -46 90 -74 -88 -53 54 -124 -49 -128 30 -18 11 -9 65 -7 78 9 12 -7 -46 53 -49 127 34 -70 38 -96 -24 126 23 91 -99 46 -25 68 -14 -1 63 13 -16 25 -37 -34 21 -19 26 -27 2 55 -3 -87 -111 -125 -51 -108 14 73 -128 50 -91 58 -28 -56 30 -29 -69 -68 -18 7 -75 39 -10 -101 -127 26 -57 -60 8 -40 -50 44 -113 -41 -53 -3 9 15 -70 3 -27 1 -37 23 -114 -4 -66 -23 33 108 -127 -32 8 -62 18 19 122 44 62 -115 3 -58 -64 5 5 10 30 -33 -45 -72 -126 35 -125 -31 80 -89 -59 40 55 -34 -55 -47 -22 -20 -122 -19 -59 68 -4 36 -43 51 1 53 -37 -23 21 -78 -65 -15 -18 0 30 -41 -33 9 2 -10 17 -122 -5 -4 -65 6 47 -30 -101 65 7 40 -30 95 -127 -34 119 4 -26 43 24 -3 -39 99 36 -36 -63 4 8 -17 -76 65 -12 -82 53 40 -39 32 -57 13 6 -45 58 -7 106 -13 -56 -94 -57 1 -68 -54 -73 -44 -29 -86 -57 4 -24 -16 32 31 53 37 -60 -49 -41 -6 -47 54 -18 -25 -36 59 -70 13 -128 -27 0 35 -73 1 17 29 115 99 -47 58 34 -71 -71 -74 -60 -52 30 34 -91 98 75 -45 83 42 68 -1 30 119 3 -20 -88 -90 -12 -27 -51 -116 66 18 11 77 -28 13 -26 75 -24 72 64 48 -8 7 -26 -12 68 56 37 43 -24 127 59 -58 -1 34 -63 -64 -6 1 -29 15 39 43 -49 -15 -25 -30 41 86 -15 -54 3 -76 -32 56 -75 -77 42 89 -80 -12 127 -11 96 -31 60 -97 -119 33 -59 9 24 33 22 -61 98 -96 28 -42 127 63 -44 -4 91 63 24 -63 -18 124 -1 18 -4 -42 22 27 31 -23 53 -35 68 -80 -21 26 -100 86 44 86 51 -50 -30 -54 13 -36 -125 1 -7 56 3 -57 -33 47 -42 11 -74 -10 56 126 -112 -31 36 -36 107 -46 23 74 -52 69 12 46 49 -22 -25 88 34 38 47 53 -96 73 -36 -81 -5 -83 28 78 -90 76 127 64 -104 13 17 -57 -52 111 78 34 31 25 -19 -3 10 33 -48 19 -41 -47 -84 -24 -47 -4 37 -40 -35 76 23 73 -27 87 -2 -84 48 -54 2 -88 -9 31 62 34 -82 -36 46 -81 -9 6 -38 -33 -49 -68 -46 56 -11 0 -52 -115 35 -66 45 31 63 -38 -95 53 121 20 -65 48 -76 -8 -5 -50 3 -6 -24 -23 109 -14 1 15 -39 11 -12 34 -63 -28 -7 -24 71 -2 3 -90 14 20 0 64 -5 16 -37 14 -65 76 57 122 -24 -34 6 -8 -6 9 -74 32 -18 55 -99 -105 127 46 -19 74 -45 85 26 -111 54 -109 -25 25 -72 -12 -13 -25 -34 1 -63 23 5 -83 5 -26 -4 -50 -2 -59 23 14 -97 -118 0 42 41 119 -68 -57 32 10 -108 36 -76 7 49 -100 -71 55 -16 -2 15 6 12 -62 110 43 39 -68 78 13 -38 -8 -34 -65 -23 -31 38 -24 15 63 -37 62 -49 5 19 20 23 -17 -62 -19 14 -68 -31 -32 2 -66 18 -46 -74 -48 -39 -52 117 -117 55 -57 68 -89 -19 58 -64 -43 19 -22 -121 -12 7 122 38 -40 -110 -57 -123 -30 40 -106 116 -68 9 30 4 49 31 69 24 -47 -102 -19 -3 -1 83 5 -15 65 -52 -4 -37 -10 -76 -125 -83 58 -2 -1 45 65 44 -42 -47 -7 -32 93 -55 39 -70 -112 6 116 -39 -21 -27 -79 17 127 -84 -1 -54 17 3 41 15 -5 -44 48 11 -19 -76 -66 87 25 34 -3 -8 -10 -32 -9 -61 -19 72 119 6 -58 52 -29 22 -4 -90 9 62 14 127 -127 58 -38 58 11 -104 20 -39 54 25 18 -28 -47 -117 62 -108 27 -12 58 45 -76 -59 -47 -83 -39 12 -32 -8 25 -50 4 116 -90 -40 6 16 -11 82 27 5 72 115 4 -69 53 95 -35 -59 19 -8 9 77 24 -4 53 -39 -6 89 -32 54 36 -35 27 -101 39 45 48 2 -30 -4 63 33 -9 -22 10 -94 -3 -15 18 77 -78 -15 35 72 41 -22 -1 -26 110 -11 10 21 29 90 -116 -42 99 24 -123 -79 114 -61 -33 -54 -15 -30 0 -68 3 27 -128 -9 -55 -123 62 -24 45 74 12 -61 -34 14 37 -43 90 -25 -70 80 12 16 13 -25 23 -20 57 -1 -5 -40 28 19 -33 -14 40 33 -123 -31 23 -54 -119 79 80 59 67 -62 -14 -21 -26 44 114 41 -52 -24 99 -91 -115 -83 25 -53 48 -88 -26 -66 -84 30 -36 12 -44 31 -14 -23 -7 -2 -22 20 -28 18 -65 -24 39 -123 -106 -17 31 -45 46 92 38 -11 38 39 -89 -1 -2 26 127 62 -29 121 -23 2 11 -24 27 -98 -25 -87 -35 74 -103 74 -41 -25 67 -85 38 9 86 92 -95 -6 -94 49 -21 20 9 70 50 -3 43 -84 -16 -30 53 49 -92 -2 1 -12 -11 -18 -111 9 -30 -120 41 -96 72 -50 -127 4 -2 -16 47 0 -34 -30 16 -30 -30 91 -82 -19 56 -50 75 -53 -98 -28 73 -74 -65 63 -34 -44 77 17 -61 4 -90 -20 -79 0 9 24 -78 12 -66 9 16 -17 22 -10 -72 125 -12 -39 48 -64 -36 42 -64 -53 -5 31 -30 56 -128 85 96 -94 3 110 53 31 92 -17 8 -31 100 -24 119 -16 22 -97 39 124 -6 -21 -7 10 15 14 -99 6 -70 -115 -81 -28 59 -67 75 123 -1 16 91 -34 12 74 -35 -15 -85 0 -51 -29 7 -47 -9 -49 53 49 44 -59 -48 71 35 65 5 60 106 113 48 -76 -62 40 -62 13 -27 35 -63 -128 -13 -9 -35 -3 70 -20 93 -3 -8 -22 93 -62 -89 43 37 -86 27 4 40 81 71 -37 -33 -66 90 -97 69 -26 115 -14 -35 -55 126 -60 24 -84 -87 -107 -75 16 -68 97 73 38 -52 -25 -127 -89 -72 -128 -126 -3 -86 14 64 -79 71 -113 10 -56 17 92 15 -120 41 -15 120 44 49 -84 -65 -116 -61 -53 -73 85 -90 26 103 -119 38 -2 125 -21 17 -6 32 45 -60 -20 -37 -35 -64 -40 24 2 -1 109 79 -84 93 -48 -64 -2 -28 118 32 -12 5 -28 -95 -24 -16 -21 51 17 -33 6 115 -17 -30 -45 -31 125 17 89 54 -43 -126 43 -6 -9 55 -73 -39 93 -29 91 1 -36 -111 0 -60 40 20 30 -27 -48 123 47 -89 80 35 7 -9 -43 -54 -24 -127 -98 -100 65 89 8 -95 -26 -19 66 -47 -10 -57 10 -78 -31 -50 -7 25 -95 87 4 -69 108 94 90 -50 55 89 -90 36 28 -66 -48 -119 -60 33 85 -51 -62 -101 16 -81 -9 -4 -103 -59 11 -16 44 120 -26 8 -95 33 2 -14 -38 19 -21 74 -52 81 -50 -106 -125 7 -62 49 22 114 8 -20 -3 -6 63 69 60 58 32 33 94 65 -27 20 -18 61 -17 60 69 -8 29 58 63 8 58 46 56 4 -128 59 -12 65 45 127 -29 46 40 59 -12 32 -5 127 -114 92 31 117 -14 122 59 126 123 -87 -6 30 -122 55 -114 -110 26 69 -93 44 -27 72 61 -19 -127 -27 -107 83 78 -32 98 127 -38 -101 13 126 -50 93 -38 82 -120 16 -36 41 -95 -46 95 -127 -40 108 19 5 -55 -76 -37 33 60 25 5 -39 -119 -8 -96 -52 43 -71 -57 -28 38 -84 62 78 -36 58 -78 -83 -64 13 49 -17 65 -10 -120 -81 -105 117 35 -43 -10 -18 -37 30 -1 -11 59 -123 14 33 125 126 12 126 -19 -20 -127 58 112 102 -47 68 3 -14 -22 15 -119 16 1 -46 71 -122 31 56 -40 127 -2 -27 72 -50 72 -118 6 -27 -46 37 53 -8 80 -29 -44 57 -94 -124 -55 16 20 -5 18 47 84 -30 -74 51 -66 39 -37 -10 -20 -44 20 -59 -3 -4 -57 27 5 65 62 17 4 9 -119 -3 60 -29 113 25 27 76 -52 -30 52 -86 -3 55 -10 68 0 -29 91 0 -99 80 8 80 126 -18 -81 57 -41 -80 44 52 12 -61 -41 83 -74 8 -35 126 -12 -10 10 -14 42 98 -28 67 79 67 22 4 -14 -5 -14 15 -22 -26 100 10 -35 6 -51 112 -31 -41 -78 -17 -1 -20 89 -36 53 -17 69 92 -17 32 13 -10 -38 15 -54 -25 -32 0 -21 -60 -20 -66 9 -57 -38 -39 12 -26 -58 47 48 -24 63 -41 -86 0 -12 -60 22 -33 -9 -31 22 11 84 -29 8 20 -46 107 76 -13 29 -29 3 -60 -30 25 -40 70 127 -86 22 45 118 123 -5 -9 -21 22 80 -28 -4 49 -64 3 -4 15 24 67 -1 -41 -32 -12 11 -25 -27 -50 -27 -37 -34 18 42 6 36 48 -60 41 14 41 38 31 -7 81 42 -36 -8 -21 28 74 15 5 -37 -5 -11 101 35 6 -34 6 -29 -76 87 -21 53 16 11 14 -8 -52 4 37 -7 -1 -128 11 80 8 -120 -6 -6 42 125 -63 38 -45 -31 -104 -41 14 2 -83 103 20 -79 -30 28 9 -49 -59 -44 -48 -80 53 60 -4 -62 -42 -56 11 -68 -62 -63 -120 43 -106 -104 -23 10 -20 -44 -11 75 47 92 -31 -33 -83 -36 -80 -25 106 59 -89 -119 -124 -31 -66 -126 -38 -23 -81 -127 17 -63 43 9 -51 -43 -46 44 9 94 -30 -125 -123 53 51 21 23 -25 68 -30 -76 -16 -75 12 47 -2 22 -124 85 -60 -30 -40 -29 -28 3 23 18 14 -9 61 -64 11 29 -73 -9 0 -4 -22 35 -18 -99 14 39 -69 -17 -50 -16 -39 -51 122 119 37 19 -46 23 30 -41 -5 -124 -12 28 0 -42 -14 -22 80 13 -5 -94 -32 -39 -70 39 19 9 99 -34 -28 -41 -63 11 1 -7 -12 80 62 27 1 -30 -16 -41 -31 -3 36 10 55 30 -61 44 42 -32 -17 -42 16 47 35 -71 -6 -17 -28 60 127 39 -3 6 58 -94 -83 67 -20 -124 36 47 -33 -121 127 39 -128 8 -55 -69 20 -17 -70 34 -121 72 127 49 94 63 -90 98 53 1 -18 35 -127 51 -77 -126 62 22 -17 -62 91 10 123 15 -21 48 70 -64 127 -50 8 -50 92 -87 48 -13 -123 127 127 35 25 -16 -51 11 42 25 -106 -44 77 -72 -121 63 69 97 -69 -40 22 2 64 81 -35 12 -47 127 -47 23 114 125 8 27 -69 -22 5 11 -127 76 -115 8 -46 -124 -15 -86 91 -83 -91 -73 -34 -25 14 44 116 -10 -49 -5 -33 -35 -60 -26 -62 -26 -126 -1 -16 -68 34 116 25 -79 -29 43 -3 -77 -61 -3 -47 25 -41 -49 -67 20 -59 -36 -73 -15 68 -11 -98 98 41 13 16 21 61 -3 33 -72 -124 -84 -125 75 127 -71 50 -73 -17 -22 -52 -22 -48 -126 31 1 -12 -11 -84 -125 -29 26 -44 -92 58 28 -78 -78 -97 -81 19 -18 9 -15 -25 -33 1 52 -25 -44 -16 -6 -72 -12 12 -7 -35 -31 -25 79 34 -46 40 1 -53 31 -37 50 -79 -13 -22 20 -18 5 -14 -1 25 -22 -62 -19 -7 -34 68 -7 -11 -62 35 40 -30 13 -16 57 -51 -88 11 45 22 118 -8 22 -8 4 -3 1 -38 -27 64 25 -53 -41 -5 -89 18 -16 22 6 18 28 -64 -64 9 30 47 57 11 -38 5 37 35 -109 -29 42 15 -12 2 -10 15 -110 -5 25 29 -1 -51 -67 36 71 26 -34 -89 125 -17 28 3 -19 -29 29 54 18 -34 -24 -17 -72 -74 24 126 -35 -15 56 80 -48 -128 -4 -110 8 -66 -59 -50 69 24 38 -17 -52 -7 -25 2 -8 -32 45 77 -112 64 -28 -52 79 -50 14 2 53 34 -14 109 19 -78 -127 -64 -127 -9 39 83 25 32 -10 21 19 -48 -72 -127 -86 -127 -96 40 98 18 24 -34 107 -128 -5 24 -24 2 73 -46 -89 -61 -53 127 8 30 -93 126 63 -58 -33 -85 1 -36 -124 28 34 -84 -87 18 57 -6 -41 13 -77 96 -2 18 -72 -84 -72 -91 -55 2 -63 5 -50 3 57 -41 108 -109 103 9 -2 -17 16 -36 -8 -18 -50 -38 118 -112 44 -5 -77 40 15 -124 -105 -97 -34 123 35 -14 -7 6 -110 104 38 -37 66 -10 -44 -56 -29 59 126 -114 33 -77 -14 41 -55 -93 38 4 -47 21 9 14 119 -118 7 -14 39 -52 67 107 23 1 -58 23 33 8 79 53 5 -55 74 24 -49 74 114 -30 87 -36 -67 -82 -19 -60 52 96 -2 -13 22 1 127 -122 16 76 -76 30 53 -40 -37 -94 19 -18 110 37 67 68 -43 1 -50 9 34 -76 -7 -15 -80 0 5 -37 10 8 13 -7 -32 126 -23 4 12 -97 8 47 -41 -40 -57 -93 -17 105 3 -103 -2 -28 0 42 -37 93 -61 14 -22 -6 -113 -10 -33 -14 8 -35 -13 72 -29 29 39 64 18 39 -68 58 -55 0 -59 8 -72 -4 -8 -55 31 -62 -46 -4 49 15 -10 14 107 34 -14 29 3 -16 29 8 -24 79 45 -4 -80 25 63 127 -47 -19 84 -73 51 66 18 -5 -40 78 -35 -53 -8 26 -57 127 -9 -66 34 -110 104 68 -8 -49 123 -32 127 19 97 -75 79 -66 -3 -90 -18 28 75 -56 -54 107 -37 22 122 3 28 -75 -39 98 -67 78 65 4 -6 5 -77 73 -52 35 -31 -6 -65 38 72 -127 -34 -99 -37 1 95 -34 -93 69 -80 -110 0 12 -33 77 20 -25 -11 -46 126 88 -5 42 0 42 59 55 -48 -72 23 86 62 29 119 41 21 98 -80 -30 -71 -30 -23 -32 -80 47 17 17 -19 -29 99 16 -13 72 100 -118 13 56 -2 -4 80 -9 -17 36 37 18 -28 29 -3 38 118 79 -119 31 96 -22 8 -8 64 -40 -77 31 5 -4 6 -33 22 4 -79 -56 -54 -72 0 38 8 21 73 41 69 27 -43 -8 4 -13 -126 -16 -6 121 -73 -32 19 20 -67 83 48 -21 -127 19 62 124 69 44 2 -120 6 19 80 -122 1 -113 56 -68 125 -12 -31 80 1 63 37 -1 122 95 -16 11 -111 -77 -5 19 33 49 -103 103 -53 -128 -47 47 28 -121 -21 -101 -12 -88 -31 -10 70 -59 126 47 96 -5 12 -12 -16 -124 54 38 13 21 45 -15 -37 9 -120 12 -24 84 -127 20 -66 -34 -14 -20 38 -62 77 -98 -45 -14 3 -96 -23 -56 57 75 -34 10 -55 -7 23 10 -123 54 74 -50 21 -15 -10 -82 112 -87 20 -25 -122 -10 88 -91 -59 -84 -29 25 20 -48 85 -40 17 -77 37 -64 -30 -6 9 -105 -18 -56 -92 -65 -30 62 -39 -50 -124 -29 -126 -8 44 -14 0 79 32 3 -8 64 127 -39 127 -6 31 -21 45 72 75 -39 -22 -22 20 -23 97 5 -30 -51 -29 -79 86 67 -3 -32 -43 -45 10 -58 -23 -60 0 -53 -51 67 -123 -9 -15 1 26 -35 -40 26 74 -28 -39 12 22 75 21 68 -21 76 47 -32 -39 -127 5 73 -21 36 68 5 39 15 -47 -86 -71 6 17 -65 48 56 -25 -8 9 49 61 -14 -73 56 64 -44 56 126 -28 -18 79 110 -72 -5 -3 22 74 12 33 41 125 -26 -72 6 -20 23 -60 80 21 55 -3 -21 5 18 -2 78 69 -6 25 -124 -15 -87 -56 -108 -32 -71 15 -42 0 -36 -48 5 -15 -49 -45 -64 -59 -7 -32 -88 -50 -50 -45 43 63 120 -94 37 10 60 87 22 -11 8 -61 103 0 -61 57 -85 7 -9 127 -14 -100 -13 -95 -23 71 -8 127 48 47 -22 127 -23 15 5 77 -57 3 35 -128 -16 0 -35 -30 -128 111 12 24 -27 37 -44 -61 -79 -29 115 -32 -78 16 127 54 -1 -53 -13 -55 -122 6 -12 1 -5 -45 25 -2 -24 5 -118 71 -39 -18 -6 24 74 -51 -32 57 71 68 -15 -3 21 36 71 30 -59 115 125 32 -67 -47 7 -17 -30 -4 17 -74 -41 17 -55 80 -39 -7 -68 -10 -16 -25 -12 30 -5 14 -3 44 -112 -23 -9 125 -98 20 3 -22 -26 4 31 78 28 -2 11 -47 -56 -101 -100 -97 24 122 18 -28 -15 35 32 121 65 -79 -46 -12 -69 20 -35 36 -28 65 -4 56 49 -41 -9 -8 -22 10 -56 79 21 -121 110 12 70 -54 -56 126 -13 17 -48 60 -71 51 31 19 4 -104 2 -16 44 -75 21 -30 -52 23 -61 -55 12 -24 43 38 -108 -35 -119 -38 -26 -73 -65 15 -66 126 45 -119 -21 25 79 -82 -22 -50 -5 22 -115 -103 -2 -50 66 -7 -108 -17 -50 30 50 -51 100 124 99 -54 -68 -6 -28 83 -82 23 116 -25 -43 11 89 -47 37 -35 21 4 -49 -79 -28 52 -116 -122 -40 53 113 -32 -31 -17 -74 9 -10 -16 44 22 67 16 13 -68 43 -89 2 89 40 -19 81 18 -126 68 4 -11 59 -31 7 -50 22 83 -28 76 50 118 40 -32 -86 -13 79 -79 -72 18 -23 23 -21 99 42 20 -55 48 -28 -107 17 36 -26 -15 -32 -57 127 -40 27 19 33 -108 61 94 86 -10 -45 18 35 19 72 -72 31 -61 -34 -22 50 17 -128 0 -32 94 -32 -54 -112 74 -17 98 48 -42 -63 7 -64 20 -71 10 -48 22 -3 -58 99 93 16 -70 54 53 92 -76 8 -56 90 -8 61 -99 14 -112 -70 -100 -75 59 20 88 86 -19 51 68 -47 10 48 -86 -15 -67 21 -20 84 10 21 64 -46 34 -21 5 57 61 -32 -13 -31 -99 -31 -36 -45 -19 22 -41 45 -13 42 37 39 -42 10 12 4 51 -44 -3 13 -1 -71 13 -42 -49 89 -56 17 -33 -26 14 16 26 -86 -127 -8 6 -32 26 11 36 -128 -35 77 -98 5 -35 31 11 35 52 31 59 10 19 -12 -58 106 -19 75 -2 -124 14 -81 -31 57 43 8 -1 -71 24 38 -4 2 23 -17 17 -66 -38 51 5 -6 3 46 47 -1 21 -6 -39 62 -49 9 -18 2 48 -26 38 -10 42 -20 -64 5 95 -58 -20 47 -36 36 123 -16 92 79 -59 -49 38 -62 68 -20 -33 -11 26 -22 47 -107 107 43 32 113 -17 49 34 31 20 -82 -90 8 55 44 -19 5 -15 23 -62 -44 57 43 29 47 20 6 -101 -68 -25 23 53 52 25 71 -20 32 120 -20 -47 -6 -51 -36 -94 73 39 -78 5 -126 -1 -25 60 -44 -27 62 9 -126 29 -66 63 -76 59 45 2 -59 -13 5 -42 48 126 -55 28 -97 -67 -5 -28 -36 -1 -5 8 53 -6 -49 121 60 -41 32 74 -40 23 -126 16 -21 11 58 1 21 -2 -23 -63 -41 -39 -55 -5 -53 101 -33 42 11 29 -38 -17 -51 77 9 -18 -11 -17 102 -10 57 22 55 3 4 -37 -35 -6 33 15 -45 6 -45 -19 49 14 35 35 23 -25 -9 10 38 61 43 23 69 -32 16 -2 64 113 10 28 61 -7 47 57 4 3 60 -87 100 28 -59 -46 -27 -68 47 -6 102 -12 6 -5 -16 67 63 -18 75 78 42 127 -124 -66 -83 -50 3 -48 -34 -34 56 43 71 63 61 58 39 -99 76 -124 23 -14 45 -49 20 -8 -22 -37 -124 14 68 -57 0 -50 6 -12 43 20 23 27 -28 87 75 6 -36 113 -12 -1 -26 -92 91 91 -25 -98 42 -39 -14 -78 -32 46 -109 39 28 60 -7 -12 48 60 10 -47 -25 27 26 47 -7 -49 -12 125 -59 -23 -2 22 12 -4 21 47 -54 -65 -20 124 63 -61 6 -71 -94 -20 -124 -14 -61 -71 79 2 -44 -72 16 62 -22 15 55 -104 21 31 -39 -57 -24 -26 17 55 86 -72 0 -57 -64 -123 -59 -9 28 14 48 47 67 6 49 10 35 -66 -45 -9 48 120 41 -48 -6 55 26 35 3 -10 55 -25 -32 -15 -42 -15 52 -56 -44 -21 -87 68 -46 -23 -37 79 104 -2 31 30 -40 -64 54 73 -3 0 -104 -25 58 -66 33 41 19 -125 68 57 -55 -86 -77 -22 -10 127 -52 56 5 -11 127 -77 -14 -59 0 -90 -40 -18 -46 -4 -53 24 -58 35 18 118 54 121 -55 20 -20 10 23 38 -51 117 -14 79 4 -48 9 -56 31 50 -15 43 -16 8 -6 24 6 -52 24 -20 -67 -60 -100 -17 -81 -66 -15 -29 -47 -3 -48 15 23 -21 6 -4 119 -70 14 -8 51 54 -42 -10 -8 -91 46 -125 13 78 -29 93 -91 12 -20 43 -54 -10 8 -4 -114 5 75 -37 67 13 -51 122 38 -13 -19 26 -8 74 56 -6 -64 11 10 1 -11 51 68 18 9 -83 25 -61 97 -3 -68 13 21 -105 -51 23 17 71 21 38 72 38 -67 127 -7 26 -91 -22 -1 64 15 -8 -19 5 -125 -48 -42 16 -28 -15 40 21 -88 69 -31 22 -126 -17 -24 -67 -18 16 21 5 34 123 -114 -54 105 -76 -74 -40 12 -51 -43 39 0 -40 -53 98 11 -3 92 31 -46 20 31 51 126 91 -6 -44 15 -71 -114 -47 -80 50 -79 61 -61 -103 80 -124 -93 34 81 -114 42 67 18 89 -124 -55 80 -46 58 14 -22 14 -90 -81 -7 -100 -32 -97 -3 42 -27 23 -57 67 33 -67 -15 -76 -37 -68 78 -35 -104 28 -121 33 30 -85 122 126 -2 -74 5 60 -120 -8 -67 -120 -6 -33 -45 50 66 116 -124 -49 124 7 18 127 -36 -80 -66 -32 -12 38 -92 -70 45 -65 89 44 16 -103 -48 -27 -13 9 70 33 -120 77 3 98 36 43 29 4 54 -45 126 -99 39 3 -30 56 54 101 37 125 53 20 25 -40 -61 -81 -15 -20 -48 127 1 -59 -18 -8 46 85 57 17 -98 16 -24 -14 -64 20 -99 -56 -22 68 -128 40 46 104 22 58 74 75 -10 18 -50 -56 1 13 20 -88 127 10 -10 21 -122 19 84 0 -67 127 1 80 -52 -41 121 68 82 -78 -99 -23 97 -4 125 -17 33 24 -47 65 64 -4 -34 -5 -99 100 -91 52 95 -128 -94 -88 65 0 -33 -89 82 -69 -4 -75 18 -80 -26 6 97 20 39 72 -79 -67 -89 -12 -43 -29 -49 -16 -60 -93 -63 -117 123 -51 19 73 -57 -55 -103 5 -89 -13 -119 13 -72 -31 12 -57 22 -117 54 5 58 -77 16 13 -105 -63 44 -2 0 9 -6 91 34 34 -127 -123 -86 -112 122 27 -121 11 -51 41 31 102 -94 27 -74 -48 -123 -104 -18 -21 -66 -78 -91 13 -122 -31 -93 127 127 -109 94 3 -57 5 6 -127 -7 -72 -41 -33 47 -94 -41 -70 -80 76 123 7 -54 -32 9 -23 74 -40 -18 -36 -10 -126 -29 -55 -125 29 -5 -40 16 -5 7 -26 -3 -125 38 11 -106 0 -72 50 64 115 47 47 -70 -4 51 73 -78 82 -16 -15 12 -70 -10 95 -68 34 -10 40 24 95 46 -73 -16 -96 -128 -25 -44 -96 85 -21 -86 -74 -45 70 45 -49 -23 13 9 2 -46 6 1 -63 -40 -67 -99 -32 67 -46 -43 48 126 88 -1 80 -8 -46 40 79 66 -123 41 -7 7 -19 -85 15 63 -25 -26 30 96 -61 -12 4 -23 -8 32 23 -28 -13 31 3 -20 17 61 -116 -35 9 9 28 45 13 15 -13 -1 -44 60 45 1 68 -76 29 -46 -17 -9 6 12 13 2 31 -100 -104 3 42 29 -22 -35 -7 -70 74 -88 64 127 7 50 42 -5 43 78 -17 -19 -62 97 66 -5 -89 -8 28 45 -71 -2 -47 -63 48 90 -36 -29 63 -123 7 19 -53 7 50 54 -17 61 73 125 -11 60 -69 -85 -14 47 16 -105 49 -80 -90 -2 -49 116 89 -43 28 36 -116 -12 35 1 34 17 -41 -71 31 16 -16 -31 -23 17 -61 -112 72 -95 -10 -121 -71 -64 -40 -42 -86 -25 -13 120 14 41 12 -5 64 30 40 -33 -54 -108 4 -35 45 -121 -38 -104 -46 -41 35 125 9 8 -20 -99 -90 -49 -27 49 80 -51 -32 -99 -49 -61 -22 27 -66 33 77 -127 -56 29 -117 -27 13 56 -64 -68 -52 -80 -54 21 -52 41 -15 -33 -8 -59 -37 -70 20 124 42 51 38 -20 -21 6 11 9 57 -70 -40 -28 9 3 -124 -86 124 -2 -31 -81 -3 126 16 -9 6 34 -8 -64 -64 83 -80 -46 -14 52 -118 82 119 18 29 -30 -59 47 -40 -75 -15 -81 -9 69 51 -11 -28 61 -93 124 93 29 0 29 72 34 81 122 -96 -125 8 6 18 -62 19 81 15 -52 -26 30 -92 40 44 -61 -12 -21 -56 116 -31 14 65 24 12 -31 -56 25 -60 -107 69 -4 -3 -111 3 26 7 103 54 94 30 76 -2 23 -62 -124 5 72 84 124 -24 47 126 95 49 -3 27 -28 -26 -14 -30 -15 -26 24 20 -15 -55 -127 -22 57 69 -58 12 -1 -32 -71 20 21 -77 -13 17 21 1 -76 102 125 -3 21 99 -44 -34 0 29 -124 72 34 16 59 -48 -58 11 32 -36 38 -28 35 -5 90 -37 89 33 -13 120 -53 57 28 -22 -13 -29 -31 -43 -116 30 -42 -127 72 34 -51 23 -37 -26 64 4 8 39 -51 2 89 -5 22 13 118 -58 13 9 54 5 27 -28 82 -31 119 34 -125 4 3 15 -17 29 -37 -27 66 111 14 -40 74 26 124 38 31 28 -70 -40 77 -78 11 -72 -37 -49 8 28 71 27 24 -62 58 14 34 7 -2 50 34 -27 63 -95 -69 33 43 95 -102 114 78 -14 -30 114 38 71 -33 4 127 127 33 -6 60 127 -22 47 124 29 -95 91 -30 125 39 23 9 84 77 -24 -53 -12 27 10 44 53 126 -20 -63 8 25 -49 13 42 83 -60 -3 37 23 -10 19 15 -6 -68 124 125 66 61 -34 -39 -43 -80 -69 -8 -90 21 67 80 80 18 39 -89 42 19 -13 20 37 -121 36 -67 82 -31 -36 -8 -36 -22 25 96 -26 77 -57 58 25 64 -79 26 22 -8 -100 29 -27 19 -5 50 -13 55 -126 73 26 -76 -91 35 -42 54 -34 15 -24 96 -13 43 -9 42 52 -121 -88 -26 -19 -38 1 -7 85 29 -42 38 42 16 -36 -16 -18 -42 59 -6 56 32 -19 16 -77 47 54 -3 -31 47 9 -41 -26 0 -40 -67 -2 52 39 46 -11 68 -2 87 67 -125 114 -22 -110 4 28 40 -97 -41 -21 42 -21 50 -92 18 -64 -18 -12 -29 -46 29 -97 -54 -7 -62 48 25 41 -38 44 66 48 32 -43 120 -5 89 -127 -65 -8 44 3 -40 12 20 -117 -18 64 -126 95 -1 44 35 110 105 8 13 -12 13 -83 -29 14 123 117 -46 31 36 -16 41 -10 123 8 40 -22 123 -61 52 12 84 -34 118 63 8 -27 42 118 -27 -32 101 -111 60 125 -100 84 26 33 8 3 -100 127 -24 108 46 -80 26 28 76 24 3 113 37 102 91 64 72 -119 101 -33 -102 16 127 -97 21 91 -122 120 -70 -73 -11 -40 93 65 -21 127 -42 -51 -78 28 36 76 45 15 -19 11 -71 123 -127 61 -3 -6 17 30 -67 -9 90 -101 -36 23 43 -24 -95 41 42 -93 24 -31 -2 126 -58 124 -2 -21 9 5 19 -48 29 33 -105 -25 -5 70 -18 10 73 117 -16 65 -23 95 20 57 -10 27 -55 -69 -31 47 53 -26 60 -40 51 42 47 -72 -52 -33 -78 21 1 -80 -7 -22 57 79 111 32 -77 -7 84 -87 17 25 -114 -44 6 123 -4 26 98 17 41 -71 47 15 -5 -32 34 43 -31 -50 31 -40 24 -66 60 -62 18 -34 53 -20 69 3 79 -26 28 -1 -6 -61 76 63 -39 -39 -77 -18 86 -15 45 -92 -114 -20 90 12 -127 -37 -50 -61 -43 -36 11 39 9 -28 58 -57 26 44 70 91 -39 -26 -21 64 65 -22 101 -66 -90 -101 27 -61 30 -80 2 0 -39 16 43 19 -25 -33 2 62 42 74 55 -14 -54 97 57 -91 29 -1 -9 -35 31 2 24 -33 60 -123 -2 47 127 -56 -120 92 -41 20 20 38 6 124 -58 117 11 18 125 -71 -25 -52 -45 126 -57 111 35 -37 -22 -17 -38 -104 127 124 32 15 20 65 -7 65 -6 79 -48 55 -17 -13 10 119 72 21 107 28 91 68 -16 0 122 2 -25 52 -57 92 125 -6 1 124 -26 -68 -22 -98 45 -59 20 73 79 41 124 67 -59 122 -68 80 99 25 -23 -23 -102 119 90 -19 44 120 -72 127 88 53 70 80 124 -84 23 -39 123 -85 64 119 18 -127 19 -52 73 1 19 28 -23 0 -8 15 -21 -108 13 48 -69 37 86 -118 3 -14 -13 -86 33 -24 -29 2 69 31 15 -88 -19 125 -10 20 52 89 -68 -56 -9 -6 -70 42 2 9 0 58 -10 92 107 53 60 -45 103 -49 -93 -43 -28 56 86 59 -14 87 5 -14 -8 -26 -34 -111 14 92 38 -24 59 112 -98 82 4 -25 37 4 9 52 -14 17 -111 -65 50 2 13 42 28 -55 -44 -45 58 17 -40 -50 32 -32 27 64 47 23 19 -37 -33 55 -20 71 -77 -78 -5 85 -59 1 -8 100 9 2 29 69 -103 23 31 -56 15 18 -18 26 -37 -7 1 57 -60 -11 -34 5 55 -16 -9 49 21 71 27 -46 -48 -46 121 17 -44 13 30 56 68 -9 -4 -24 -4 55 22 -58 69 -1 45 -29 -5 4 -5 -1 91 -43 93 70 -25 17 26 -13 13 10 17 46 -20 -10 -15 70 9 -28 -89 -45 -47 61 -63 -61 -12 -27 -75 10 26 67 53 -19 41 2 24 67 -15 -67 -14 -82 -26 -45 74 -58 92 -40 -7 15 9 -14 -27 60 11 18 20 13 60 -40 -125 51 35 -106 -41 92 53 68 -72 81 -94 -30 120 55 -7 72 41 46 -94 114 -45 111 52 -4 28 -37 62 -19 -4 -31 92 -123 -53 -100 -4 21 87 23 -3 10 -95 -52 -24 71 -49 -94 40 -16 24 57 15 -48 -3 46 26 69 101 32 -84 -86 -28 2 -37 -34 -23 51 48 14 -34 65 2 -11 4 -53 -77 -39 -77 -7 13 -34 -85 22 -107 78 -11 5 -8 -27 29 60 2 99 -27 71 11 24 -33 8 -5 74 -76 28 126 51 5 97 53 -36 0 -4 63 89 -72 -10 -40 -71 29 53 51 0 -20 43 -25 -55 -65 15 17 55 85 43 29 52 -48 78 9 -55 8 26 14 -69 -90 64 1 -57 -13 81 -80 61 -70 31 -60 0 -9 -41 -19 20 -31 -30 -9 -13 74 -5 -25 -29 110 8 -24 -36 116 -48 -47 -10 -54 -66 47 -2 -41 42 40 -38 -97 8 37 -19 -14 62 -121 -61 21 0 21 -125 -20 22 -84 -67 15 -6 29 -82 44 -71 -8 -37 -25 22 41 -45 -71 -4 38 -42 0 -61 49 61 -15 78 -20 17 -30 -5 -23 -21 60 -39 -82 -16 32 19 36 -50 17 -29 -59 -3 71 -23 55 -73 -3 -22 102 -15 -46 53 -47 92 8 99 43 22 15 65 -23 -27 -23 95 64 9 37 -28 10 50 -22 67 -52 -25 46 -53 -30 -22 -5 -25 -59 -42 -23 -59 37 -34 -13 20 55 -23 15 50 27 20 72 24 28 -49 29 42 11 100 -4 14 -56 117 -38 15 10 76 1 73 -25 42 44 -15 -4 -38 -92 27 12 72 78 75 5 -125 125 -69 6 49 -3 58 16 107 15 33 -3 -75 26 36 113 8 -49 0 14 -62 96 27 122 20 76 -31 52 -56 -75 -11 37 -86 22 35 89 62 -34 8 20 -58 21 49 -17 48 -44 26 97 -94 -37 -12 22 -50 -56 101 54 -16 -16 27 27 20 1 -27 12 110 -60 -101 -47 -56 49 67 106 -15 -17 -39 -50 126 -23 82 111 -112 -17 -113 -114 -31 27 68 91 59 -8 65 -64 -49 31 -84 -33 -73 121 -15 -113 -93 17 -30 43 -112 124 38 -2 17 47 -45 32 -81 -64 30 127 -28 83 -36 -9 -1 -81 -61 127 -42 -113 -31 32 14 -76 56 -16 64 -17 -125 -87 -40 -54 87 -68 -48 65 -127 -6 -101 21 -95 -38 26 -17 -70 28 75 23 -83 -90 33 50 113 25 5 127 -18 -23 127 -123 29 126 56 -94 20 -100 -93 54 10 13 -127 45 25 -127 111 -111 19 -13 4 127 123 -122 -124 10 6 127 124 105 34 -31 10 98 -17 11 -16 127 100 88 126 36 32 13 -22 -71 38 -45 95 -77 121 90 13 -34 -114 32 -100 -47 68 -54 48 13 116 113 -86 -82 -31 64 -57 19 -30 106 19 -38 -7 17 -83 -5 92 -25 -65 21 -127 -49 80 72 42 19 -124 19 76 2 45 -127 -72 -41 -33 6 -50 -1 -22 -8 -108 27 -41 68 54 31 -117 -11 -1 -18 -78 26 -15 -94 44 -55 125 127 -49 123 116 9 -59 64 -109 -28 11 -105 119 36 -32 18 53 -112 -100 4 81 125 -90 56 -59 41 -91 -119 12 19 -57 -15 -84 -101 -104 -23 71 74 76 127 24 28 -39 -38 -11 -13 22 117 23 12 126 -25 -99 123 -49 13 33 41 -7 -106 21 69 -26 83 -27 -65 -110 27 -65 -39 -56 -19 73 47 -6 74 -23 28 24 -13 24 -33 37 -26 104 -51 37 -91 -32 -127 127 -100 -25 0 64 -8 83 127 -123 -126 -15 -26 65 -114 47 -126 93 11 -49 20 53 31 15 17 -47 14 -35 -87 -31 -52 79 68 -30 -67 25 -6 28 13 -27 127 -31 76 16 -27 123 66 5 -110 -65 47 -15 -62 -36 -3 52 -128 -83 -128 -88 -123 -89 -14 -62 57 -13 -17 54 -107 17 90 -100 -24 127 9 61 -21 82 124 -17 1 46 -96 -29 -36 -30 -18 -85 -68 -78 -41 -97 -127 -113 12 6 -86 39 54 100 -127 69 127 -37 110 77 18 -29 112 -27 -7 127 -41 -45 -10 13 -127 -22 -52 126 -8 99 114 -1 -21 -26 -112 127 -31 95 127 54 -1 48 -121 -68 -4 27 122 14 104 42 44 -15 52 68 -23 3 -104 0 -126 48 -4 -67 47 -38 9 -111 50 16 59 10 54 114 27 -38 52 -105 -5 -8 -88 67 2 -126 85 83 -48 -68 -38 31 31 79 93 34 -118 103 -19 39 -75 -23 25 -108 -35 57 -56 3 3 -29 -24 49 60 -128 7 30 -77 -8 108 -3 -23 92 55 -96 -97 126 67 -32 125 -40 63 6 -39 19 48 127 43 -23 121 10 -7 29 60 103 87 -127 -41 15 117 73 -127 53 -87 90 83 61 10 3 -35 55 -91 -30 -128 -17 117 -42 -70 -54 -5 1 -107 94 1 -74 36 -127 -67 20 -18 -14 -14 108 -122 -127 -20 -124 -105 -45 87 -59 -38 -94 33 22 -54 1 127 -92 -23 87 -23 -105 -54 -48 -10 -35 -62 -52 -118 46 37 4 29 -125 126 41 -7 -23 79 48 -126 3 -43 4 -77 -85 -1 78 -127 -14 -109 5 89 -63 100 42 -3 13 103 -80 17 126 -13 6 65 -38 -9 -66 6 108 -74 -38 49 -69 53 -79 73 12 -20 -105 27 -25 -66 21 9 -114 87 11 -42 -50 8 39 -56 -42 -27 -19 93 -82 34 116 -46 49 6 -14 121 1 -86 65 -22 -3 75 -89 -14 -35 21 49 -38 83 -90 -12 -26 -79 -22 115 -51 -20 13 -46 6 127 48 -96 -17 -98 114 -69 49 4 127 -28 76 -5 21 -75 98 24 -103 61 61 54 -34 14 19 -75 49 7 121 -13 -126 69 -79 97 91 121 71 96 14 -123 -63 28 -71 55 50 -63 -51 50 1 88 -12 20 -122 -82 97 21 -54 52 57 57 8 -125 16 34 -124 -13 -92 -89 52 49 125 -45 107 -34 121 -67 108 -64 41 -12 97 -118 3 94 -51 -42 -52 -93 -121 -36 19 126 108 58 122 95 30 20 11 -70 66 -74 11 18 56 118 79 -77 -73 -48 36 60 78 -92 42 -89 23 58 -83 35 118 -87 70 -32 95 -126 -52 78 89 11 80 69 21 12 -2 33 -86 -37 127 120 -39 123 96 78 117 -53 -120 18 46 -65 -12 51 31 -79 39 -13 106 -97 -17 -57 90 44 52 68 9 -17 31 -34 41 9 122 -20 44 -4 -72 65 23 -27 -5 -69 -107 -11 -45 -59 0 -90 42 112 44 -15 -7 48 -42 127 -27 39 82 -84 -53 -122 -48 -41 13 27 12 -59 41 42 -69 -18 0 -72 92 -41 -28 -4 -85 20 -21 -87 127 67 -99 83 -33 95 -65 21 -87 77 -44 22 5 44 -110 109 -49 -34 56 -91 0 -18 -35 17 -39 -76 46 102 -8 116 79 -74 -48 110 -71 3 9 -22 15 47 -9 87 -53 -16 66 -27 35 8 -51 -57 -63 14 -109 -52 -59 46 -125 37 36 54 7 -82 37 79 45 56 11 -58 64 66 -8 -30 -46 -67 42 32 -8 78 125 -18 21 -35 52 42 11 -30 -19 -23 -14 117 -40 39 -16 -36 36 59 68 41 15 116 -7 -18 58 47 -5 58 7 -52 94 59 -35 33 67 109 24 3 23 24 58 25 -65 52 89 21 -104 81 0 119 78 -22 108 17 2 50 -44 22 110 -27 123 -21 -72 31 -61 47 82 -11 -12 -42 87 -16 16 -23 -35 45 -41 -45 19 -6 -44 59 -11 30 100 18 71 8 76 109 69 18 9 29 64 59 69 59 117 -30 -57 125 22 -30 -20 54 60 -43 55 56 120 -46 9 7 28 -75 -12 18 94 118 2 56 39 60 -53 91 -49 -60 5 12 -58 48 -22 5 88 -22 -25 16 46 -13 -39 -31 32 30 28 10 26 33 -23 0 -16 -7 64 -9 -65 59 -3 37 -67 -15 6 -16 1 66 34 2 68 20 10 36 -26 8 4 25 62 3 -11 56 29 -9 -27 40 -60 100 -41 -16 -24 -15 -13 -103 2 12 21 -61 5 77 -31 9 80 30 31 22 -50 -44 39 -22 37 -5 -57 32 -125 85 -32 24 25 -33 71 22 -47 15 -37 -13 -15 27 -20 -7 63 74 -15 -24 20 46 -122 118 -6 -9 123 13 -99 -94 58 -10 29 42 -2 38 -62 -41 -46 11 -55 -12 100 -32 5 -100 -4 21 19 -126 -65 -51 10 126 -13 -8 -12 -5 -10 40 -8 -22 68 79 -4 -87 58 56 34 9 -126 -82 -46 -115 -63 1 7 27 -24 -119 -33 33 -21 79 27 -40 31 12 -31 64 4 -46 -3 -23 -52 89 -58 -77 3 103 105 20 31 -101 55 41 -118 16 11 36 28 38 13 -38 8 22 37 -102 11 34 8 -30 -39 -6 -63 9 -53 124 -68 103 32 -84 -2 -125 13 88 -55 4 -45 -50 -20 -81 47 -53 26 -58 11 17 50 -113 16 -4 94 127 -65 59 14 -16 117 -128 19 81 4 14 -60 -27 19 18 62 55 46 16 4 -12 -25 -50 -45 73 -80 -93 -21 20 -11 50 -93 52 -46 -44 -7 -37 53 -28 14 14 -4 -3 -21 -50 -76 -7 -46 -66 40 -21 -3 -45 -127 -24 -94 -9 -128 93 -14 14 53 34 36 -15 27 -29 -8 2 -120 17 -101 -10 -20 48 41 127 -46 -65 -11 -34 -39 -12 13 -55 -121 53 -5 39 52 -125 -34 126 16 -61 -3 50 83 -10 52 34 18 16 -55 -38 -5 -3 -29 43 -58 -15 -48 -22 26 1 2 -88 -72 -65 -102 18 26 36 62 -77 -9 9 -12 -49 -82 -80 -31 14 -69 -49 -46 -67 94 -26 79 -5 16 -3 33 21 112 -44 48 -33 63 -115 5 90 80 70 -52 5 -6 49 -16 126 -77 -98 -11 -51 57 114 -50 -82 124 -50 19 -124 -10 33 84 10 46 9 47 -94 127 -127 -34 -15 43 10 52 -103 -14 24 119 -92 83 -89 34 21 -71 94 -64 -24 -76 -49 -43 28 38 -2 28 79 -126 126 -15 -52 -30 -80 -128 -67 45 26 37 39 -39 -53 48 5 41 -33 28 55 61 8 -13 39 51 -78 16 -39 47 -6 -51 23 22 69 -46 121 -8 76 37 -47 -31 -45 -67 -103 17 63 8 15 18 8 61 77 42 16 -29 -10 83 43 -38 103 -128 51 61 -36 75 -13 -45 -20 -37 -25 20 61 -80 58 12 -70 5 -39 -95 -25 -35 -8 127 62 -50 114 -37 55 44 -41 -25 -83 124 -19 9 -1 51 17 21 -37 -8 47 82 31 38 28 -23 -85 -5 45 37 -43 73 0 71 -15 56 27 -71 -115 4 39 73 63 -71 38 98 -60 78 -58 35 52 47 52 -7 -32 41 -2 54 -124 -24 19 -15 40 38 79 17 70 -4 -29 -39 46 -110 -52 0 73 -47 7 21 -48 39 -12 -111 -10 -73 97 -83 35 -96 50 29 -21 -13 -57 -122 43 15 -22 49 27 62 50 127 -127 7 26 43 6 -59 -41 -59 -13 -68 31 -30 65 109 -52 -27 -117 -125 -92 127 -113 9 35 31 -110 68 61 22 50 118 14 48 66 -59 62 -46 64 41 -59 -6 -23 -9 -25 -73 -18 -75 -27 -64 -6 0 -128 -11 73 -54 -51 -33 -65 125 8 20 32 46 18 -30 34 -83 60 -9 12 103 -39 32 93 -123 4 127 29 -18 15 -57 -49 -44 -127 65 -98 52 20 -128 98 -55 -10 -67 8 27 97 96 22 -10 -64 87 18 77 -17 -42 -19 122 -28 23 43 114 74 64 81 86 31 -41 27 70 -88 -29 55 -78 16 47 46 63 47 -17 18 64 -56 -30 -73 -19 -79 -111 -4 -46 8 70 -101 -30 -10 -126 120 -50 5 -42 -44 -11 77 -50 -10 -57 22 -96 -28 -42 37 117 1 -15 35 81 -25 -40 -83 42 42 -66 -39 61 -64 34 37 -17 -118 101 -39 -8 -70 -74 5 -23 -6 2 61 10 82 -20 -63 -56 -53 -39 -6 34 -100 -127 55 4 -33 13 -16 -34 -100 -47 -66 42 -42 -114 -36 18 67 -63 2 70 27 16 -57 107 -52 126 -76 -62 65 4 -12 -124 -31 -2 18 -38 -76 41 -76 84 20 -62 -64 34 -48 -128 38 -95 22 38 1 -28 68 125 -36 -38 79 18 127 13 -46 -17 17 45 -111 -50 75 -127 -42 -61 8 7 -20 -60 93 30 -68 -65 -10 -49 10 -92 63 83 24 23 -47 -94 42 -45 -40 -9 9 -45 -37 -127 80 18 -4 -90 -9 -69 -71 -98 76 -27 24 8 -95 -23 43 -21 -2 -25 112 -85 79 43 -59 16 -55 -24 -10 -53 -11 47 1 4 -43 41 -9 79 -57 12 36 31 -56 54 -57 13 36 -2 88 108 -32 1 34 55 44 15 -54 -4 -98 -9 28 58 -4 -35 -64 -9 43 -70 29 -36 -30 44 -28 -44 -64 33 -11 13 82 -22 -28 59 83 29 17 48 -18 4 -47 36 13 -92 -41 11 25 -9 -1 -75 -54 7 18 57 -35 45 -29 -43 30 -36 -109 14 -127 -75 1 -1 -17 -36 -45 -24 -42 -24 -22 -7 -73 80 -15 -14 109 126 -123 36 67 15 64 15 81 -12 80 -29 4 -49 17 -15 48 119 1 119 21 87 -9 -10 34 37 50 8 26 26 -99 28 73 -82 -14 44 83 22 52 102 -65 -57 114 -25 84 -12 -33 -93 71 42 9 73 60 59 -7 37 3 -27 54 61 -38 24 -21 13 -76 6 -35 23 -75 25 70 58 58 118 -4 -32 7 92 -38 89 32 -83 -25 123 -10 -100 105 55 -48 14 68 35 -55 81 89 -17 -79 31 13 10 -91 24 55 -41 36 98 29 -65 36 27 0 -10 -96 10 -3 57 -5 -3 -48 -25 -1 -30 6 11 28 15 -7 38 -27 -33 54 21 45 -66 2 17 -45 -83 41 -17 5 26 -64 -6 -7 -10 11 67 -36 79 -9 -14 5 37 21 -60 -95 30 -106 -75 73 -1 46 6 -6 26 -59 -39 -29 39 -27 30 -35 76 -50 -38 13 26 22 -7 53 -10 -43 19 -46 12 -9 -16 56 -37 27 4 50 54 -47 54 -18 -79 29 28 -26 -21 -66 22 -54 49 -67 18 -51 -35 -106 24 22 -10 34 46 -21 126 25 -6 -62 -35 17 -37 26 -61 18 -14 27 -3 74 -29 80 -86 37 59 -24 1 19 -91 46 13 -33 14 -13 36 4 -31 84 -2 16 17 -72 42 -51 -106 -7 46 7 36 36 18 -36 -30 -75 31 16 -17 -16 76 23 -14 102 16 -9 3 -89 -28 36 -27 55 -31 52 -30 -23 7 119 11 29 8 -25 -127 -25 -10 95 27 -9 55 23 -86 101 -50 -71 -11 65 46 25 -5 71 4 -40 -85 -69 -88 -56 -115 45 -39 -34 15 -26 75 -5 -4 51 3 -66 -27 -92 47 40 -49 -47 -72 10 28 6 10 12 5 116 17 44 31 21 76 -122 -79 -32 -33 27 -90 33 116 90 17 71 125 -85 101 -88 -30 6 22 11 -94 47 2 -21 59 24 31 38 12 29 76 -2 101 6 122 69 -28 30 -19 -116 -10 -79 -2 81 -35 -21 33 65 -45 -76 -89 38 46 60 127 -43 30 67 63 32 -4 -23 -13 -100 -50 2 23 20 38 12 -38 -79 18 41 -6 -116 -30 36 -38 121 -82 -80 -70 15 3 -107 33 -48 1 5 -21 18 -9 46 79 -14 73 -92 89 29 -73 -79 59 33 -20 28 83 6 35 21 -57 35 -64 -77 -21 21 -17 -60 63 64 -105 8 -17 -18 127 -3 -5 -6 30 31 -54 11 126 2 -37 58 113 -2 49 52 27 127 -29 -72 8 -4 -54 -55 38 -15 36 35 -74 98 53 7 -124 41 -37 77 -33 -15 -42 -47 -48 -109 24 9 -27 -67 -56 84 58 -3 8 -41 51 -29 -99 -36 37 -30 -69 -11 21 23 -29 47 -98 103 88 -4 61 2 -2 46 -13 -110 76 10 25 11 42 -10 75 25 -27 -10 0 42 -4 -10 -16 -4 105 -33 -46 -10 -126 -33 66 -60 -45 -73 89 42 -5 -27 44 -36 40 4 23 -49 17 -87 -26 20 -66 -8 -21 -5 21 -1 -40 68 -24 -7 41 9 31 32 -18 26 -17 21 35 -17 19 -116 60 -101 45 79 -10 0 27 -5 71 -27 6 -15 -7 55 -52 -54 -6 34 67 -11 -47 95 -31 37 -9 -106 -38 -11 -73 47 100 -125 -116 -113 -31 -116 -99 -127 -22 -25 -127 6 -108 32 -122 5 -48 -113 45 31 27 2 -24 10 -86 -9 -12 -29 -26 -74 38 -81 -104 14 -50 0 45 74 0 -35 31 76 -23 123 -36 -3 -17 -77 47 -32 -50 82 14 33 11 -41 37 13 33 -46 8 -41 -93 -127 102 -34 -55 -43 -54 -54 -71 61 56 -80 51 40 -27 -11 -16 75 -10 -63 49 60 19 39 -31 77 -104 -9 -45 -35 -9 20 36 38 -21 38 -10 14 73 13 1 -48 93 -4 -13 99 -38 -3 -51 72 60 -7 87 -22 66 -28 23 -16 -48 72 -2 -65 -6 57 9 74 -48 -27 -12 66 -4 26 -11 8 80 1 -53 -2 24 33 15 -23 -4 3 -33 66 -24 -23 -33 -127 -70 -10 13 -35 33 -26 28 0 -55 1 27 -6 -33 -19 63 56 6 -88 11 19 44 27 9 -46 -5 15 -72 -1 23 -39 -20 79 0 -110 -37 -46 27 37 -69 45 -38 -30 -5 42 29 -11 34 -69 27 -39 83 22 14 -21 12 44 34 -34 36 21 11 20 -16 17 78 -80 19 -126 107 29 8 16 29 28 17 56 89 54 -41 127 4 103 -17 127 122 -11 -4 -77 72 -45 -104 43 35 39 62 -39 27 -11 -16 124 -83 -56 37 112 70 5 32 -5 18 -107 -53 21 -78 33 30 -126 115 -1 127 61 94 114 30 -11 92 -59 -45 -46 120 -40 11 2 27 62 14 -114 -36 -31 95 16 -1 104 121 86 54 11 1 -10 124 -27 -26 53 27 -16 19 52 -127 125 47 122 57 -36 35 -9 -13 123 -11 13 85 -33 18 -127 29 -47 -77 25 10 67 -21 8 -34 55 8 21 -29 -2 127 107 65 122 -29 3 105 -44 -24 -1 -2 1 -54 46 56 13 17 -73 66 -17 30 2 11 61 24 -21 -12 -64 4 45 54 84 52 -18 -80 22 15 60 15 -83 10 -19 -83 -46 -28 -31 37 55 -63 46 -16 51 53 14 -61 47 65 4 64 -127 47 -128 14 31 10 77 23 -56 -68 -111 -84 -43 45 -45 32 35 -33 -25 -14 14 22 -29 -34 115 -22 7 101 103 15 30 -50 -40 -110 -75 55 -3 -72 14 39 42 4 22 -27 59 13 -15 15 -97 63 97 -11 127 96 -95 63 -28 -19 40 -30 63 -4 -38 -96 34 -42 8 79 -71 30 84 -31 -89 -58 -8 47 112 -46 59 -89 127 -86 79 -3 -62 44 45 52 61 121 -25 96 -19 -19 -99 -8 -49 78 -65 38 60 45 22 122 125 8 61 32 -25 -64 21 -42 15 -24 61 -15 -17 -61 -126 -2 -27 -127 52 -29 64 52 -125 122 -128 6 -37 -50 1 0 57 -72 -52 -2 58 71 -106 -78 52 30 -89 28 6 114 53 41 -52 -5 57 69 -55 92 -61 -21 122 62 31 110 51 -34 46 60 -11 -53 126 3 -57 43 65 -31 105 45 45 -48 75 1 42 -16 -4 -127 -39 11 100 28 79 -91 -38 74 76 14 24 -126 36 23 -8 -123 36 19 -53 7 44 63 78 79 10 -76 29 49 -3 126 89 -54 112 2 -3 31 -9 -30 -30 -97 -18 84 7 63 91 -27 -2 -51 -8 38 -49 -6 -27 66 -111 127 102 -68 -9 18 -75 -46 -126 1 3 -75 -80 127 70 21 19 69 -14 120 67 -45 -30 -98 115 -6 106 78 -57 15 11 117 1 41 -31 -11 83 93 -6 73 127 -56 62 -57 84 57 -121 -102 127 67 -25 -110 120 54 -51 110 -57 68 91 119 38 21 -21 97 0 44 3 0 -87 55 -16 -95 -50 71 14 52 -35 40 -62 -14 -1 -19 -55 14 -45 -36 -34 35 -33 -39 -20 -74 -35 15 -80 -33 83 32 -15 -47 58 12 -25 -46 -27 -44 33 22 29 -31 -64 3 28 87 121 -41 36 63 11 -34 -2 -105 33 39 -73 -8 -49 -44 -14 -24 8 -53 17 45 0 13 34 35 28 -85 -56 22 96 -35 30 -98 -54 32 -75 26 -15 -128 2 -83 36 67 18 -68 -80 24 6 93 32 -2 -29 17 -5 -38 62 -14 -54 126 5 104 112 -26 38 18 66 -17 14 -8 1 2 69 72 -60 -10 10 15 1 58 50 -6 -76 7 -14 63 124 39 29 39 93 42 -52 48 50 73 89 65 111 28 73 48 2 37 57 -26 30 29 19 73 42 -103 126 -14 16 -70 -16 48 14 114 108 43 30 127 119 -37 25 106 21 78 52 99 46 47 68 21 -13 -3 -79 45 -23 57 100 65 72 85 102 11 81 73 55 -13 -59 23 -6 -57 -21 -3 -60 3 -11 31 -16 -67 -121 -50 63 -62 -29 75 54 -47 -61 65 0 -68 -32 -64 -31 -84 82 9 73 -49 81 34 4 -19 85 56 94 -41 -59 -40 69 126 0 -93 -49 17 -76 -101 12 12 -47 -73 47 30 30 -90 10 -70 31 64 -127 24 22 54 -10 -14 -22 19 -26 -118 54 -41 43 -7 -33 46 1 53 -11 -6 4 8 -24 32 -31 4 -18 89 -51 66 37 24 -8 -17 -21 40 -2 34 -56 38 65 34 25 8 28 57 -93 -122 -69 -86 -40 -21 85 5 -54 -33 -44 -78 24 27 26 5 22 -17 -11 -34 -6 -126 9 23 -35 25 43 86 94 44 -75 -22 -43 -128 -22 92 -100 75 22 -10 6 -44 -125 -3 -6 47 -99 80 21 8 63 -74 -1 74 -71 8 42 38 33 0 82 -27 1 126 110 -6 8 25 81 -21 -124 2 59 -62 -12 44 -110 42 -73 -32 52 6 29 -9 -46 -29 1 -87 79 -31 -41 36 109 -25 34 47 -125 26 57 34 9 60 36 19 10 -61 126 86 6 -66 8 -2 54 -107 -2 -3 -4 21 -28 61 -21 38 94 26 41 24 36 39 -42 23 33 -40 -18 110 -38 -10 24 -33 -27 -12 32 -72 -7 45 -3 -123 -42 -93 -45 9 -128 -16 -2 -7 42 60 -38 -15 -72 -12 -32 108 -1 -85 -29 39 45 37 -30 67 -123 -18 15 21 11 -2 37 121 -35 -63 17 -29 54 -22 79 15 127 18 126 17 111 -56 -89 -7 -47 126 66 34 32 75 41 7 3 -31 65 -7 -39 23 -110 23 74 43 -87 25 -26 -47 -15 -45 -127 -38 -61 9 58 51 -81 -55 -42 40 83 37 -18 -117 52 -119 -32 -15 113 -128 63 27 -113 -38 26 -2 -40 127 -62 -47 -31 58 122 30 22 -17 -59 -96 -66 100 12 118 -60 20 -115 65 -64 -90 -15 74 -33 13 -28 53 55 -15 22 115 6 -53 35 -8 45 25 21 -38 72 4 -107 -15 32 -7 -24 10 -30 46 -49 -49 -41 -18 63 -25 -7 -16 5 46 79 -52 10 26 -97 9 82 -4 -33 -31 40 22 -36 -16 -22 22 -19 -47 -25 -66 41 -71 55 -44 32 -43 32 28 -20 32 13 2 38 -72 -57 33 -4 81 113 26 -42 31 -13 -14 28 40 19 -68 -34 56 -64 65 31 0 17 8 -12 6 -15 13 -42 -74 4 -20 -19 104 -6 33 12 -92 39 86 -87 27 -34 16 77 28 44 39 126 -13 45 87 -47 -5 17 101 -40 35 -23 127 -101 33 5 -30 61 28 33 25 -70 -127 108 63 15 126 5 15 70 -34 14 -58 -3 28 53 -23 -3 25 20 -15 75 -6 -40 100 23 -20 18 27 79 -23 13 -30 -62 36 17 -96 -3 -51 51 60 -75 -59 118 -20 -11 -66 -10 79 -54 125 76 69 84 -19 28 33 45 26 -88 13 36 -46 25 46 -1 35 63 7 70 -78 5 -20 11 23 -42 33 29 125 -88 -9 -90 31 96 -6 20 -30 78 -16 -12 64 23 -26 -37 29 34 -20 -11 -16 -10 -39 127 43 -39 -14 3 -84 3 -10 38 -16 -9 -59 91 -4 -68 36 10 -109 -7 18 -24 126 -44 16 68 -51 59 72 -39 26 -29 -31 26 124 -47 60 62 -17 -11 -20 84 26 12 -80 -31 -38 56 -82 19 13 -26 -66 42 -25 60 8 -60 -7 23 10 56 11 74 -100 41 24 -7 -93 -50 48 -112 33 -29 -32 -67 127 -35 -13 -9 14 35 89 44 75 -62 -19 -15 -73 -46 81 11 -9 49 -44 -85 39 -87 127 24 -24 -91 127 -47 62 -8 -69 97 -16 -128 -14 93 -39 -3 -21 23 20 -53 -60 -69 82 -105 -31 34 -33 -29 56 -7 5 17 -83 37 -48 113 31 103 -55 -21 22 -33 16 35 26 -38 -68 61 -7 5 36 -47 -19 -65 -90 -42 33 37 -20 -20 30 -30 59 -12 61 -87 -2 -122 36 -78 17 -43 126 -90 -21 107 -74 10 -17 -7 -103 -127 -96 15 52 -115 73 1 22 -2 41 -50 16 46 -93 124 -22 -118 54 88 -39 -27 52 -3 13 -120 64 63 -102 13 51 30 -23 0 -73 -58 4 32 -25 -41 36 -55 32 -44 40 12 -66 -127 -24 -4 -124 77 -46 12 -20 100 -76 -53 22 10 -57 41 -112 -77 -85 -94 51 126 -111 90 -110 -126 -105 -29 -99 -24 30 -121 -39 -103 -16 -125 -88 37 -40 -81 -54 19 -47 2 -76 -70 -85 -62 -22 -62 69 -39 80 -37 1 50 -28 -51 -2 29 33 18 -58 75 -38 15 127 92 4 -72 -76 0 -61 31 55 -117 -62 55 -70 -27 51 -54 28 54 75 -15 -43 31 -5 33 -34 39 -53 -21 -45 -85 76 -40 13 32 4 25 -78 13 90 28 2 -40 84 64 -23 8 28 17 -78 -61 -42 120 -34 -26 9 -51 -49 20 -92 24 7 -26 46 -57 -30 -58 -18 -126 -12 60 57 -62 -12 53 73 -26 -71 70 71 75 -55 -9 37 33 -30 -24 -23 15 58 -17 -126 54 -63 -40 66 -15 -40 -127 -12 8 -34 -105 13 -4 -11 -43 -23 -35 77 59 -8 -20 71 -18 63 -7 46 -114 11 -60 28 31 -77 124 -62 18 -86 -67 -14 -55 50 21 -52 28 -62 10 -33 -10 14 -37 -78 -77 -23 -79 28 7 -30 -12 127 -66 -2 -50 52 -11 1
54 -38 -3 -3 93 5 69 -11 54 96 29 -38 35 -46 23 -11 -2 107 28 -16 111 22 -57 -2 16 -4 -6 -25 18 66 16 -10 -13 69 26 -28 71 -9 56 -25 51 86 18 21 71 -10 60 -4 -20 23 30 31 3 17 27 -13 -37 -23 -41 -92 4 76 9 52 -41 -43 55 82 54 -61 54 62 -27 113 -4 35 -11 10 61 -15 -13 74 -100 36 5 34 19 36 5 97 67 15 83 38 -27 70 20 -10 3 16 -27 -20 25 2 3 13 33 -22 23 -1 -2 17 -26 46 5 23 8 43 -2 -34 75 -37 0 71 44 -29 19 13 3 41 -5 9 -14 -34 -9 10 -31 -40 23 11 -5 18 18 1 31 26 -12 7 -5 63 -20 -8 23 4 31 21 -13 -27 -48 -13 -14 29 -2 11 18 14 4 19 -41 -21 -10 6 -6 1 65 17 -63 -1 -55 -19 -7 28 2 13 40 6 -17 1 15 18 16 47 11 -87 -10 21 9 -14 12 8 14 -22 -17 10 1 -23 1 -20 -22 -6 44 -5 6 37 44 -11 62 13 0 -35 -63 20 -32 -27 -30 20 35 -25 -35 -20 40 -30 16 11 63 -25 -13 -55 -14 45 -13 -27 25 -10 -10 17 1 14 -17 -30 -68 41 -9 -5 -19 -33 -61 -34 24 59 28 -32 43 -40 11 0 -18 14 28 -3 25 6 -37 14 10 51 43 26 4 19 12 -35 70 -10 49 -33 -14 -22
96 22 1
18 8 16 3 3 7 30 28 20 15 0 4 -4 -6 -8 10 9 -12 -38 -34 -31 2 29 14 12 11 5 12 22 26 48 61 67 81 91 99 98 91 84 39 -3 11 16 -4 127 127 115 60 25 13 13 15 5 2 11 2 -1 -1 14 20 14 8 8 10 -10 -36 28 29 35 32 32 36 31 24 24 27 12 13 14 8 8 25 27 0 -8 -3 -6 32 -18 -13 -22 -46 -63 -70 -72 -81 -70 -41 -13 -17 -15 -7 -3 -6 -6 4 1 -9 -35 -52 -48 -25 -1 18 12 -2 -5 5 32 49 65 67 50 43 37 20 13 11 -16 -11 -11 -68 -13 24 27 28 34 35 26 15 8 8 10 2 -4 -12 -36 -68 -72 -21 28 47 54 126 -10 -30 -24 -33 -22 -20 -25 -28 -30 -34 -41 -44 -40 -37 -32 -23 -15 -12 -6 -13 -28 -1 -51 -70 -62 -27 -6 -8 -3 -26 -47 -46 -39 -18 -7 -1 -7 -7 3 -18 -37 -18 -1 2 -22 -23 -38 -37 -42 -38 -38 -32 -8 15 24 22 12 -12 -39 -53 -42 23 113 126 121 107 -12 -6 6 19 17 9 6 9 5 -9 -8 -7 -2 10 36 43 26 -2 -2 3 -12 -45 -71 -128 -128 -110 -67 -62 -44 -38 -50 -64 -60 -60 -55 -53 -38 -18 -14 -21 -33 -36 -38 11 -48 -24 22 40 56 60 77 97 108 86 46 30 23 9 -10 -27 -39 -50 -62 -60 -44 -14 21 31 40 30 35 43 37 22 12 20 28 24 19 19 18 11 8 1 2 17 29 27 14 21 9 7 15 22 28 21 7 -8 -14 1 3 -3 -9 -22 -24 -30 -29 -17 1 23 -86 -106 -101 -89 -77 -71 -58 -52 -50 -61 -67 -65 -67 -75 -71 -68 -73 -92 -96 -82 -66 -55 23 60 82 58 26 13 14 16 20 21 28 32 28 24 43 44 34 -1 -40 -16 24 40 27 21 6 -8 -5 8 19 5 -25 -47 -52 -37 -27 -20 -10 -4 7 17 21 31 64 52 -29 -34 -26 -33 -29 -30 -36 -37 -33 -27 -19 -35 -38 -27 -41 -44 -38 -44 -70 -81 -72 -90 3 -4 -13 -23 -31 -32 -32 -42 -62 -66 -53 -42 -26 -19 -9 -8 -9 -9 -21 -23 -20 -21 -17 -26 -63 -104 -127 -126 -108 -113 -111 -118 -125 -118 -116 -113 -125 -127 -128 -122 -126 -126 -127 -121 -65 -54 -59 -55 -49 -36 -25 -24 -26 -29 -28 -9 5 0 -9 -19 -29 -77 -115 -94 -79 -82 57 76 61 101 85 47 24 29 29 24 21 11 -4 -13 -20 -24 -17 -4 -23 -30 -33 -18 -37 -34 -32 -26 -27 -34 -40 -40 -44 -40 -33 -32 -37 -36 -26 -26 -31 -26 -10 -8 18 46 -4 15 19 36 55 81 84 88 70 43 27 20 18 22 22 6 -3 4 0 -8 -31 22 46 55 69 56 42 48 71 71 27 -10 -20 -34 -20 -14 -20 -8 2 2 3 -4 -17 0 -121 -96 -63 -46 -36 -27 -35 -37 -43 -53 -47 -30 -29 -30 -22 -32 -39 -44 -34 -20 -4 -4 -38 -13 25 41 55 58 59 57 51 48 46 39 40 35 25 21 19 12 16 34 59 39 33 -6 -22 8 21 20 27 37 31 17 12 24 37 39 45 30 21 28 12 11 35 36 -33 -19 -6 -12 -9 -4 -6 -10 -9 -19 -22 -8 -12 -19 -23 -20 -4 12 9 5 -2 -35 -20 -6 -10 2 8 3 -6 -5 8 15 27 24 7 6 8 5 -1 -47 -45 -54 -104 -128 13 15 9 17 36 58 83 92 76 52 34 16 9 -5 -6 23 45 10 -3 -2 15 28 -64 -53 -37 -14 0 -15 -19 -10 -10 -24 -29 -57 -59 -49 -30 -12 12 49 48 14 -32 -43 1 12 10 8 27 30 26 27 16 0 -10 -13 -11 -13 -16 -15 -18 -22 -24 -25 -27 -38 13 12 16 18 19 34 30 14 21 33 30 29 26 20 12 13 13 15 9 12 -1 -27 -44 -41 3 -11 -9 6 -14 -26 -24 -19 -20 -18 -14 -2 6 18 17 16 38 43 27 -6 22 11 23 44 40 43 44 54 61 62 55 51 51 48 43 30 25 33 36 31 19 -18 2 -22 -45 -60 -61 -56 -44 -35 -24 -10 -3 -4 -6 0 -3 -1 6 18 20 18 27 26 -52 -47 -41 -41 -46 -49 -42 -40 -40 -33 -34 -33 -29 -27 -20 -5 1 -6 -20 -22 -30 -23 21 10 16 30 40 38 44 40 33 31 35 32 38 46 48 49 56 88 101 127 127 116 38 29 36 30 25 30 29 32 38 44 40 39 45 50 44 35 34 38 27 32 38 59 -39 -21 -7 -14 -34 -38 -41 -40 -25 -19 -16 -13 -11 -8 8 27 23 -24 -43 -18 32 117 -14 -6 17 21 35 48 45 37 27 41 56 65 92 120 127 127 123 119 112 111 100 87 -1 1 2 -12 -9 -6 -3 -4 -7 -12 -14 -15 -24 -35 -51 -71 -81 -98 -116 -99 -68 -25 -23 -37 -52 -45 -49 -60 -65 -58 -38 -21 -14 -9 -1 5 -5 -14 -6 -11 -20 -13 -25 -127 54 0 -9 23 76 113 125 127 120 127 127 127 123 105 84 59 43 26 14 12 12 -14 46 -4 -23 -13 0 -2 -9 -10 -23 -27 -18 -34 -17 -15 -25 -28 -22 -2 -7 -14 -15 4 -44 -78 -88 -80 -65 -49 -33 -17 -2 -26 -42 -42 -52 -53 -47 -38 -35 -45 -32 -17 0 -20 58 101 107 107 90 69 48 38 40 43 42 36 38 34 14 7 13 15 18 17 5 0 20 -23 -38 -58 -37 -31 -47 -44 -36 -47 -48 -39 -38 -40 -28 -38 -28 22 41 33 39 85 -74 -29 -27 -27 -22 -13 -15 -17 -11 1 5 11 8 3 -2 2 -7 -50 -80 -89 -108 -65 7 -1 9 -11 -5 10 19 16 15 11 8 5 -6 -16 -16 -3 2 -10 -9 -11 -1 5 6 0 -1 -3 2 5 7 9 10 7 7 3 5 2 3 5 5 -12 -30 -21 4 -1 4 22 36 49 44 23 5 -8 -1 6 2 -1 -2 -12 -38 -68 -62 -7 33 9 -24 -44 64 88 66 29 1 1 -12 -21 -25 -23 -18 -27 -36 -53 -76 -92 -103 -83 -68 -84 -89 -50 -79 -50 -32 -23 -36 -32 -14 7 8 6 0 -17 -28 -22 -5 -2 -3 -19 -25 -28 -58 -57 -18 -20 -26 -32 -46 -57 -43 -34 -31 -19 4 -11 2 17 19 43 71 47 -35 -103 -101 -3 -104 -100 -40 4 45 33 8 -15 -50 -65 -79 -93 -109 -123 -111 -116 -115 -67 -70 -75 -82 -56 71 84 102 115 107 110 127 127 127 127 125 103 87 80 52 50 59 52 33 34 31 38 -37 -74 -49 -19 -35 -49 -56 -57 -32 -30 -36 -29 -27 -35 -50 -58 -62 -57 -45 -35 -24 -13 20 22 13 9 18 21 22 26 29 38 38 32 25 25 26 23 21 23 16 13 -4 25 28 2 -20 -30 -19 -15 -22 -23 -21 -26 -49 -54 -59 -68 -83 -82 -70 -88 -62 -40 7 44 -85 -78 -47 -51 -41 -22 -14 -12 -24 -32 -25 -23 -14 -4 -5 -9 -9 -11 -9 -8 -3 -18 59 66 67 38 31 35 31 38 45 46 62 62 65 61 73 87 88 74 68 68 63 14 33 38 33 45 48 43 43 54 62 66 51 42 38 50 70 85 86 78 86 102 112 126 -15 -7 -11 -9 -4 -10 -21 -26 -22 -28 -31 -35 -42 -47 -51 -40 -39 -59 -81 -87 -78 -59 33 47 48 29 -3 -5 13 25 35 47 43 32 21 8 -15 -31 -35 -27 7 41 39 -16 37 -5 -39 -34 -25 -18 -11 -9 -22 -40 -48 -50 -58 -57 -41 -16 10 16 62 98 110 121 -10 -20 -43 -53 -61 -66 -64 -51 -39 -57 -80 -92 -91 -84 -62 -40 -20 0 -8 -44 -65 -114 -18 -2 50 77 75 74 70 77 84 93 94 89 84 76 64 48 41 41 35 32 25 23 -7 20 45 50 44 37 33 45 67 62 64 67 73 76 78 79 88 83 70 86 106 106 5 16 29 42 52 56 58 52 49 48 39 35 39 41 45 51 60 60 64 68 71 42 -91 -97 -81 -71 -80 -73 -58 -43 -43 -33 -23 -23 -17 -6 9 4 -8 -24 -40 -44 -57 -41 -94 -47 -7 -7 -16 -26 -24 -24 -28 -31 -29 -35 -33 -31 -21 -7 10 16 16 -10 -45 -82 -50 -61 -49 -34 -18 -11 -14 -23 -32 -28 -32 -32 -35 -38 -37 -31 -17 1 1 -2 -39 -65 42 40 43 30 31 30 26 15 7 6 18 11 7 -4 -7 2 22 28 28 19 20 -35 -27 -25 -56 -83 -86 -73 -80 -76 -67 -49 -43 -42 -36 -22 -11 -7 -7 -14 -12 -6 -14 -27 12 26 14 15 23 21 10 6 6 11 17 12 18 24 24 28 27 34 55 64 66 82 8 -27 -50 -35 -29 -22 -7 4 24 36 25 2 -1 -7 -30 -36 -18 39 70 23 -43 -37 15 30 37 42 36 28 28 32 34 31 24 30 23 22 22 25 28 43 49 72 103 121 26 7 -6 -8 7 17 26 29 21 26 31 32 49 68 88 97 101 107 94 73 32 -32 26 13 -25 -35 -24 -18 -31 -35 -22 -11 -17 -3 9 16 11 17 29 77 110 120 127 110 -30 7 24 39 54 37 9 18 33 44 56 64 66 72 78 66 67 72 76 41 11 -24 22 59 92 78 72 63 69 50 21 -1 -9 -18 -21 -23 -34 -44 -54 -60 -65 -64 -59 -25 -128 -126 -23 -22 -42 -50 -42 -34 -33 -36 -18 -21 -14 -25 -31 -27 -39 -35 -34 -51 -52 0 -1 14 27 19 13 5 3 -7 -5 0 2 16 23 28 24 42 82 127 127 115 2 -112 -25 -36 -34 -42 -43 -39 -30 -21 -39 -54 -66 -76 -67 -59 -46 -23 -3 19 17 18 27 27 9 2 -10 -8 -5 -11 -16 -13 -12 -20 -18 -25 -15 -8 -1 6 21 35 52 37 16 -3 69 9 -24 -28 -18 -9 -10 -2 4 8 10 15 14 5 6 7 -6 -44 -47 -46 -28 13 -7 16 38 36 39 44 43 32 31 33 29 44 62 60 34 8 4 18 21 14 16 71 10 37 71 59 64 55 56 53 67 75 70 60 47 44 41 47 41 38 11 -1 -12 2 12 -5 -25 -23 -33 -40 -45 -33 -30 -36 -34 -43 -25 -11 13 27 19 -56 -118 -94 -55 -75 -71 -51 -25 -20 -15 -6 2 11 13 15 16 26 35 50 51 44 41 32 29 45 67 46 15 4 14 11 20 32 33 32 31 21 13 16 21 20 14 20 23 18 24 28 54 75 26 37 -7 -83 -128 -128 -119 -69 -22 14 23 3 -23 -21 -1 11 17 15 19 19 29 40 -96 -80 -53 -36 -31 -36 -34 -34 -33 -32 -21 -23 -17 -18 -19 -12 -6 -4 12 14 18 66
-14 10 25 43 1 -20 -26 -40 -33 -23 7 18 17 2 4 0 13 -11 -42 -54 -3 34
24 1 1
-125 127 127 -128 -65 -128 74 103 -128 -128 127 108 89 -127 -128 127 127 127 -123 127 127 -128 -73 127
-127"##;
// __MODELS_END__

// =====================================================================================
//  File I/O via ffmpeg (decode anything, encode WAV/FLAC/MP3/OGG/M4A) + WAV writer
// =====================================================================================

fn probe_file(path: &Path) -> Result<(u32, usize, f32), String> {
    let ffprobe = ffprobe_path().ok_or("ffprobe not found — install ffmpeg (sudo pacman -S ffmpeg).")?;
    let out = run_capture(&ffprobe, &["-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate,channels", "-of", "csv=p=0", &path.to_string_lossy()])?;
    let s = String::from_utf8_lossy(&out).trim().to_string();
    let mut parts = s.split(',');
    let sr: u32 = parts.next().and_then(|v| v.trim().parse().ok()).unwrap_or(44100);
    let ch: usize = parts.next().and_then(|v| v.trim().parse().ok()).unwrap_or(1);
    let out2 = run_capture(&ffprobe, &["-v", "error", "-show_entries", "format=duration",
        "-of", "csv=p=0", &path.to_string_lossy()])?;
    let dur: f32 = String::from_utf8_lossy(&out2).trim().parse().unwrap_or(0.0);
    Ok((sr, ch.max(1), dur))
}

fn decode_file(path: &Path) -> Result<AudioBuffer, String> {
    let ffmpeg = ffmpeg_path().ok_or("ffmpeg not found — install ffmpeg (sudo pacman -S ffmpeg).")?;
    let (sr, ch, _dur) = probe_file(path).unwrap_or((44100, 1, 0.0));
    let ch = ch.min(8);
    let raw = run_capture(&ffmpeg, &["-loglevel", "error", "-i", &path.to_string_lossy(), "-vn",
        "-ac", &ch.to_string(), "-ar", &sr.to_string(), "-f", "f32le", "-"])?;
    if raw.is_empty() { return Err("Could not decode that file (no audio stream?).".to_string()); }
    let n = raw.len() / 4;
    let mut all: Vec<f32> = Vec::with_capacity(n);
    for i in 0..n {
        all.push(f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]));
    }
    let frames = all.len() / ch;
    let mut channels: Vec<Vec<f32>> = vec![Vec::with_capacity(frames); ch];
    for (i, &v) in all.iter().take(frames * ch).enumerate() {
        channels[i % ch].push(v);
    }
    Ok(AudioBuffer { sr, channels })
}

fn decode_mono_at(path: &Path, sr: u32) -> Result<Vec<f32>, String> {
    let ffmpeg = ffmpeg_path().ok_or("ffmpeg not found")?;
    let raw = run_capture(&ffmpeg, &["-loglevel", "error", "-i", &path.to_string_lossy(), "-vn",
        "-ac", "1", "-ar", &sr.to_string(), "-f", "f32le", "-"])?;
    let n = raw.len() / 4;
    let mut out = Vec::with_capacity(n);
    for i in 0..n { out.push(f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]])); }
    Ok(out)
}

fn temp_path(tag: &str, ext: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    std::env::temp_dir().join(format!("tls_{}_{}_{}.{}", std::process::id(), tag, n, ext))
}

/// Streaming-friendly PCM WAV writer (16 or 24 bit). Writes header on finish.
struct WavWriter {
    file: std::fs::File,
    sr: u32, channels: u16, bits: u16,
    data_bytes: u64,
}
impl WavWriter {
    fn create(path: &Path, sr: u32, channels: u16, bits: u16) -> Result<Self, String> {
        let mut file = std::fs::File::create(path).map_err(|e| format!("Could not create {}: {e}", path.display()))?;
        let header = wav_header_bytes(sr, channels, bits, 0, true);
        file.write_all(&header).map_err(|e| e.to_string())?;
        Ok(Self { file, sr, channels, bits, data_bytes: 0 })
    }
    fn write_frames(&mut self, interleaved: &[f32]) -> Result<(), String> {
        let bytes_per = (self.bits / 8) as usize;
        let mut buf: Vec<u8> = Vec::with_capacity(interleaved.len() * bytes_per);
        if self.bits == 16 {
            for &v in interleaved {
                let s = (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                buf.extend_from_slice(&s.to_le_bytes());
            }
        } else {
            for &v in interleaved {
                let s = (v.clamp(-1.0, 1.0) * 8388607.0).round() as i32;
                buf.push((s & 0xff) as u8); buf.push(((s >> 8) & 0xff) as u8); buf.push(((s >> 16) & 0xff) as u8);
            }
        }
        self.file.write_all(&buf).map_err(|e| e.to_string())?;
        self.data_bytes += buf.len() as u64;
        Ok(())
    }
    fn write_buffer(&mut self, buf: &AudioBuffer) -> Result<(), String> {
        let frames = buf.frames();
        let mut inter = Vec::with_capacity(frames * buf.nch());
        for i in 0..frames {
            for c in 0..buf.nch() { inter.push(buf.channels[c][i]); }
        }
        self.write_frames(&inter)
    }
    fn finish(mut self) -> Result<(), String> {
        let header = wav_header_bytes(self.sr, self.channels, self.bits, self.data_bytes as u32, false);
        std::io::Seek::seek(&mut self.file, std::io::SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        self.file.write_all(&header).map_err(|e| e.to_string())?;
        Ok(())
    }
}
fn wav_header_bytes(sr: u32, channels: u16, bits: u16, data_bytes: u32, placeholder: bool) -> [u8; 44] {
    let byte_rate = sr * channels as u32 * (bits as u32 / 8);
    let block_align = channels * (bits / 8);
    let riff_size = if placeholder { 0xFFFFFFFF } else { 36 + data_bytes };
    let data_size = if placeholder { 0xFFFFFFFF } else { data_bytes };
    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&riff_size.to_le_bytes());
    h[8..12].copy_from_slice(b"WAVE");
    h[12..16].copy_from_slice(b"fmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    h[22..24].copy_from_slice(&channels.to_le_bytes());
    h[24..28].copy_from_slice(&sr.to_le_bytes());
    h[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    h[32..34].copy_from_slice(&block_align.to_le_bytes());
    h[34..36].copy_from_slice(&bits.to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..44].copy_from_slice(&data_size.to_le_bytes());
    h
}
fn write_wav_file(path: &Path, buf: &AudioBuffer, bits: u16) -> Result<(), String> {
    let mut w = WavWriter::create(path, buf.sr, buf.nch() as u16, bits)?;
    w.write_buffer(buf)?;
    w.finish()
}

fn encode_audio(dest: &Path, buf: &AudioBuffer) -> Result<(), String> {
    let ffmpeg = ffmpeg_path().ok_or("ffmpeg not found")?;
    let ext = dest.extension().and_then(|e| e.to_str()).unwrap_or("wav").to_lowercase();
    let tmp = temp_path("enc", "wav");
    write_wav_file(&tmp, buf, 16)?;
    let codec: Vec<&str> = match ext.as_str() {
        "flac" => vec!["-c:a", "flac"],
        "mp3" => vec!["-c:a", "libmp3lame", "-b:a", "320k"],
        "ogg" => vec!["-c:a", "libvorbis", "-q:a", "8"],
        "m4a" => vec!["-c:a", "aac", "-b:a", "256k"],
        _ => vec!["-c:a", "pcm_s24le"],
    };
    let args: Vec<String> = std::iter::once("-y").chain(std::iter::once("-loglevel")).chain(std::iter::once("error"))
        .chain(std::iter::once("-i")).chain(std::iter::once(tmp.to_string_lossy().as_ref()))
        .chain(codec.iter().copied())
        .chain(std::iter::once(dest.to_string_lossy().as_ref()))
        .map(|s| s.to_string()).collect();
    let refargs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
    let r = run_capture(&ffmpeg, &refargs);
    let _ = std::fs::remove_file(&tmp);
    r.map(|_| ())
}

/// Speed change through ffmpeg's atempo (pitch-preserving), like the original.
fn speed_change_ffmpeg(seg: &AudioBuffer, factor: f64) -> Result<AudioBuffer, String> {
    let ffmpeg = ffmpeg_path().ok_or("ffmpeg not found")?;
    let tmp_in = temp_path("spd_in", "wav");
    let tmp_out = temp_path("spd_out", "wav");
    write_wav_file(&tmp_in, seg, 16)?;
    let mut f = factor;
    let mut parts: Vec<String> = Vec::new();
    while f > 2.0 { parts.push("atempo=2.0".to_string()); f /= 2.0; }
    while f < 0.5 { parts.push("atempo=0.5".to_string()); f /= 0.5; }
    parts.push(format!("atempo={f:.4}"));
    let chain = parts.join(",");
    let r = run_capture(&ffmpeg, &["-y", "-loglevel", "error", "-i", &tmp_in.to_string_lossy(),
        "-vn", "-af", &chain, "-c:a", "pcm_s16le", &tmp_out.to_string_lossy()]);
    let _ = std::fs::remove_file(&tmp_in);
    match r {
        Ok(_) => { let b = decode_file(&tmp_out); let _ = std::fs::remove_file(&tmp_out); b }
        Err(e) => { let _ = std::fs::remove_file(&tmp_out); Err(e) }
    }
}

// =====================================================================================
//  The voice-cleanup chain (offline enhance) — the "cheap mic → pro" pipeline
// =====================================================================================

#[derive(Clone, PartialEq)]
enum HumMode { Auto, Off, F0(f32) }

#[derive(Clone)]
struct EnhanceOptions {
    strength: String,       // light | normal | strong
    ai: bool,
    hum: HumMode,
    deess: bool,
    gate: bool,
    loudnorm: Option<f32>,  // target LUFS (offline enhance: -16)
    classic_profile: Option<(f32, f32)>, // seconds range for the classic NR noise profile
    mono: bool,
    // --- enhancements over the original Python chain ---
    pre_gain: bool,  // bring quiet/loud recordings into the RNNoise sweet spot first
    excite: bool,    // subtle harmonic exciter ("air" presence cheap mics lack)
    declick: bool,   // gentle click cleanup before everything (original had it only as a separate effect)
    close: bool,     // Close Mic: echo reduction, close-up tone, tighter dynamics
}
impl Default for EnhanceOptions {
    fn default() -> Self {
        Self { strength: "normal".to_string(), ai: true, hum: HumMode::Auto, deess: true,
               gate: false, loudnorm: Some(-16.0), classic_profile: None, mono: false,
               pre_gain: true, excite: true, declick: true, close: false }
    }
}

impl EnhanceOptions {
    /// Dry, close, centred voice at YouTube loudness.
    fn close_mic() -> Self {
        Self { close: true, loudnorm: Some(-14.0), mono: true, ..Self::default() }
    }
}

/// Reduces room echo: estimates the late reflections from the sound ~32 ms
/// earlier and turns down the parts of the spectrum they dominate.
fn dereverb_channel(x: &[f32], sr: u32) -> Vec<f32> {
    const N: usize = 1024;
    const HOP: usize = 256;
    let delay = ((0.032 * sr as f32 / HOP as f32).round() as usize).max(1);
    let decay = (-13.8 * (delay * HOP) as f32 / sr as f32 / 0.45).exp();
    let win: Vec<f32> = (0..N).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / N as f32).cos()).collect();
    let mut padded = vec![0.0f32; N];
    padded.extend_from_slice(x);
    padded.extend(vec![0.0f32; N]);
    let mut out = vec![0.0f32; padded.len()];
    let mut weight = vec![0.0f32; padded.len()];
    let mut history: VecDeque<Vec<f32>> = VecDeque::new();
    let mut gains = vec![1.0f32; N / 2 + 1];
    let mut pos = 0usize;
    while pos + N <= padded.len() {
        let frame: Vec<f32> = (0..N).map(|i| padded[pos + i] * win[i]).collect();
        let mut spec = rfft_half(&frame);
        let power: Vec<f32> = spec.iter().map(|c| c.re * c.re + c.im * c.im).collect();
        if history.len() >= delay {
            let past = &history[history.len() - delay];
            for k in 0..spec.len().min(gains.len()) {
                let late = decay * past[k];
                let g = (1.0 - 1.2 * late / (power[k] + 1e-12)).max(0.06).sqrt();
                gains[k] = if g > gains[k] { g } else { 0.6 * gains[k] + 0.4 * g };
                spec[k] = Cpx::new(spec[k].re * gains[k], spec[k].im * gains[k]);
            }
        }
        history.push_back(power);
        if history.len() > delay { history.pop_front(); }
        let t = irfft_half(&spec, N);
        for i in 0..N {
            out[pos + i] += t[i] * win[i];
            weight[pos + i] += win[i] * win[i];
        }
        pos += HOP;
    }
    (0..x.len()).map(|i| {
        let j = i + N;
        if weight[j] > 1e-6 { out[j] / weight[j] } else { 0.0 }
    }).collect()
}

fn level_params(level: &str) -> (f32, f32, f32) {
    match level {
        "light" => (-18.0, 2.0, 1.0),
        "strong" => (-26.0, 4.0, 2.0),
        _ => (-22.0, 3.0, 1.5),
    }
}
fn nr_db_for(level: &str) -> f32 {
    match level { "light" => 10.0, "strong" => 24.0, _ => 16.0 }
}
fn frame_noise_floor_db(mono: &[f32], sr: u32) -> f32 {
    let hop = ((sr as f32 * 0.02) as usize).max(1);
    let n = mono.len() / hop;
    if n == 0 { return -50.0; }
    let mut db: Vec<f32> = (0..n).map(|i| lin_to_db(rms_of(&mono[i * hop..(i + 1) * hop]).max(1e-9))).collect();
    percentile_of(db, 10.0)
}

fn enhance_buffer(buf: &AudioBuffer, opts: &EnhanceOptions) -> AudioBuffer {
    let sr = buf.sr as f32;
    let mut chans = buf.channels.clone();
    // noise floor of the ORIGINAL (for the optional gate)
    let orig_mono = buf.mono_mix();
    let noise_db = frame_noise_floor_db(&orig_mono, buf.sr);
    // 1) DC offset + gentle click cleanup (only mild — conservative thresholds)
    remove_dc(&mut chans);
    if opts.declick {
        for ch in chans.iter_mut() { declick_channel(ch); }
    }
    // 2) high-pass 80 Hz (rumble / handling noise out)
    run_biquads(&mut chans, &[Coeffs::highpass(80.0, sr, 0.7071)]);
    // 3) hum notches (auto-detected 50/60 Hz harmonics)
    let f0 = match &opts.hum {
        HumMode::Auto => detect_hum(&orig_mono, buf.sr),
        HumMode::Off => None,
        HumMode::F0(f) => Some(*f),
    };
    if let Some(f0) = f0 {
        let hc = hum_coeffs(f0, sr);
        run_biquads(&mut chans, &hc);
    }
    // 3.5) ENHANCEMENT over the original: level-match into the RNNoise sweet spot.
    // RNNoise treats frames below an absolute energy threshold as silence and
    // skips cleanup entirely — exactly what happens with quiet cheap mics.
    // Bringing the long-term RMS to about −20 dBFS first makes the AI work on
    // every recording (the final loudness stage re-balances the level anyway).
    if opts.pre_gain {
        let mono_now: Vec<f32> = AudioBuffer { sr: buf.sr, channels: chans.clone() }.mono_mix();
        let r = rms_of(&mono_now);
        if r > 1e-6 {
            let gain_db = (-20.0 - lin_to_db(r)).clamp(-24.0, 30.0);
            if gain_db.abs() > 0.5 {
                let g = db_to_lin(gain_db);
                for ch in chans.iter_mut() { for v in ch.iter_mut() { *v *= g; } }
            }
        }
    }
    // 4) noise removal: RNNoise AI (embedded models) or classic spectral NR
    let mut done_ai = false;
    if opts.ai {
        let kind = if opts.strength == "strong" { "bd" } else { "sh" };
        let mix = if opts.strength == "light" { 0.6 } else { 1.0 };
        if let Some(out) = rnnoise_process(&chans, buf.sr, kind, mix) {
            chans = out;
            done_ai = true;
        }
    }
    if !done_ai {
        let nr = nr_db_for(&opts.strength);
        let profile_range = opts.classic_profile;
        let mut new_chans: Vec<Vec<f32>> = Vec::with_capacity(chans.len());
        for (ci, ch) in chans.iter().enumerate() {
            let prof: Option<Vec<f32>> = profile_range.map(|(a, b)| {
                let a_i = ((a * buf.sr as f32) as usize).min(ch.len());
                let b_i = ((b * buf.sr as f32) as usize).min(ch.len()).max(a_i);
                ch[a_i..b_i].to_vec()
            });
            new_chans.push(spectral_nr_channel(ch, nr, prof.as_deref()));
        }
        chans = new_chans;
    }
    // 4.5) Close Mic: a second gentle pass for leftover hiss, then room echo
    if opts.close {
        for ch in chans.iter_mut() {
            let quieter = spectral_nr_channel(ch, 10.0, None);
            *ch = dereverb_channel(&quieter, buf.sr);
        }
    }
    // 5) de-esser (soften harsh S sounds)
    if opts.deess {
        let mut d = Deesser::preset(sr, &opts.strength);
        apply_deesser_buffer(&mut chans, &mut d);
    }
    // 6) Clear-voice EQ (without repeating the 80 Hz high-pass)
    if opts.close {
        // warmth of a near microphone, less box, more presence
        run_biquads(&mut chans, &[
            Coeffs::highpass(75.0, sr, 0.7071),
            Coeffs::peaking(140.0, sr, 0.9, 2.5),
            Coeffs::peaking(380.0, sr, 1.1, -3.5),
            Coeffs::peaking(3200.0, sr, 0.9, 4.0),
            Coeffs::highshelf(9000.0, sr, 2.0),
        ]);
    } else {
        run_biquads(&mut chans, &[
            Coeffs::peaking(250.0, sr, 1.0, -2.0),
            Coeffs::peaking(3500.0, sr, 1.0, 2.5),
            Coeffs::highshelf(9000.0, sr, 1.5),
        ]);
    }
    // 6.5) ENHANCEMENT: gentle harmonic exciter. Cheap mics roll off above
    // ~8–12 kHz and sound dull/boxy; adding a little soft-saturated top-end
    // energy back gives that expensive "studio mic air" without harshness.
    if opts.excite {
        for ch in chans.iter_mut() {
            let mut hp = Biquad::new(Coeffs::highpass(6000.0, sr, 0.7071));
            for v in ch.iter_mut() {
                let h = hp.process(*v);
                *v += 0.16 * (2.0 * h).tanh();
            }
        }
    }
    // 7) compressor (normal preset, like the original voice_chain)
    {
        let mut comp = if opts.close {
            Compressor::new(sr, -24.0, 3.5, 8.0, 160.0, 2.0)
        } else {
            Compressor::preset(sr, "normal")
        };
        apply_dynamics_buffer(&mut chans, &mut comp);
    }
    // 8) noise gate (silences the gaps); Close Mic measures the cleaned floor
    if opts.gate || opts.close {
        let floor_db = if opts.close {
            let mono = AudioBuffer { sr: buf.sr, channels: chans.clone() }.mono_mix();
            frame_noise_floor_db(&mono, buf.sr)
        } else { noise_db };
        let mut gate = Gate::new(sr, floor_db);
        if opts.close {
            gate.thr_open = gate.thr_open.max(0.007);
            gate.thr_close = gate.thr_open / 1.6;
            gate.floor = 0.06;
        }
        apply_gate_buffer(&mut chans, &mut gate, sr);
    }
    // 9) loudness: one fixed gain to the target, exactly like classic two-pass loudnorm
    if let Some(target) = opts.loudnorm {
        if let Some(lufs) = integrated_lufs(&chans, buf.sr) {
            let gain_db = (target - lufs).clamp(-20.0, 30.0);
            if gain_db.abs() > 0.05 {
                let g = db_to_lin(gain_db);
                for ch in chans.iter_mut() { for v in ch.iter_mut() { *v *= g; } }
            }
        }
    }
    // 10) look-ahead limiter at -1 dB
    limiter_offline(&mut chans, sr, if opts.close { -1.5 } else { -1.0 });
    // Close Mic: the limiter takes a little level away, so top it up once
    if opts.close {
        if let (Some(target), Some(lufs)) = (opts.loudnorm, integrated_lufs(&chans, buf.sr)) {
            let g = db_to_lin((target - lufs).clamp(0.0, 6.0));
            for ch in chans.iter_mut() { for v in ch.iter_mut() { *v *= g; } }
            limiter_offline(&mut chans, sr, -1.5);
        }
    }
    if opts.mono && chans.len() > 1 {
        let mono = AudioBuffer { sr: buf.sr, channels: chans }.mono_mix();
        chans = vec![mono];
    }
    AudioBuffer { sr: buf.sr, channels: chans }
}

// =====================================================================================
//  Individual effects (Audio tab) — each transforms a segment buffer
// =====================================================================================

#[derive(Clone)]
enum FxKind {
    Enhance(EnhanceOptions),
    AiNr { strength: String },
    HumAuto,
    Declick,
    Declip,
    ClassicNr { nr_db: f32, profile: Option<Arc<AudioBuffer>> },
    EqPreset(String),
    Tone { bass: f32, treble: f32 },
    Deess { level: String },
    DePop,      // ENHANCEMENT: tames plosive "pop" bursts (new)
    Excite,     // ENHANCEMENT: presence/air exciter (new)
    LowCut,
    NormalizeLufs(f32),
    NormalizePeak,
    Amplify(f32),
    Speed(f64),
    Compress { level: String },
    Gate,
    Limit,
    Reverse,
    FadeIn(f32),
    FadeOut(f32),
}
impl FxKind {
    fn label(&self) -> String {
        match self {
            FxKind::Enhance(_) => "Enhance my voice".into(),
            FxKind::AiNr { .. } => "AI noise removal".into(),
            FxKind::HumAuto => "Remove hum".into(),
            FxKind::Declick => "Click removal".into(),
            FxKind::Declip => "Clipping repair".into(),
            FxKind::ClassicNr { .. } => "Noise reduction".into(),
            FxKind::EqPreset(n) => format!("EQ \"{n}\""),
            FxKind::Tone { bass, treble } => format!("Bass {bass:+.1} dB / treble {treble:+.1} dB"),
            FxKind::Deess { .. } => "De-esser".into(),
            FxKind::DePop => "De-pop (plosives)".into(),
            FxKind::Excite => "Presence / air".into(),
            FxKind::LowCut => "Low cut".into(),
            FxKind::NormalizeLufs(t) => format!("Normalize ({t:+.0} LUFS)"),
            FxKind::NormalizePeak => "Normalize (peak −1 dB)".into(),
            FxKind::Amplify(db) => format!("Amplify {db:+.1} dB"),
            FxKind::Speed(p) => format!("Speed {p:.0}%"),
            FxKind::Compress { .. } => "Compressor".into(),
            FxKind::Gate => "Noise gate".into(),
            FxKind::Limit => "Limiter".into(),
            FxKind::Reverse => "Reverse".into(),
            FxKind::FadeIn(_) => "Fade in".into(),
            FxKind::FadeOut(_) => "Fade out".into(),
        }
    }
    fn is_speed(&self) -> bool { matches!(self, FxKind::Speed(_)) }
}

fn process_fx_segment(seg: &AudioBuffer, kind: &FxKind) -> Result<AudioBuffer, String> {
    let sr = seg.sr as f32;
    let mut chans = seg.channels.clone();
    match kind {
        FxKind::Enhance(opts) => return Ok(enhance_buffer(seg, opts)),
        FxKind::AiNr { strength } => {
            let model_kind = if strength == "strong" { "bd" } else { "sh" };
            let mix = if strength == "light" { 0.6 } else { 1.0 };
            match rnnoise_process(&chans, seg.sr, model_kind, mix) {
                Some(out) => return Ok(AudioBuffer { sr: seg.sr, channels: out }),
                None => {
                    let nr = nr_db_for(strength);
                    let out: Vec<Vec<f32>> = chans.iter().map(|c| spectral_nr_channel(c, nr, None)).collect();
                    return Ok(AudioBuffer { sr: seg.sr, channels: out });
                }
            }
        }
        FxKind::HumAuto => {
            let mono = seg.mono_mix();
            match detect_hum(&mono, seg.sr) {
                Some(f0) => run_biquads(&mut chans, &hum_coeffs(f0, sr)),
                None => return Err("No mains hum (50/60 Hz) found in this audio.".to_string()),
            }
        }
        FxKind::Declick => {
            for ch in chans.iter_mut() { declick_channel(ch); }
        }
        FxKind::Declip => {
            for ch in chans.iter_mut() { declip_channel(ch); }
        }
        FxKind::DePop => {
            // ENHANCEMENT: plosive ("p"/"b" pop) control. A pop is a very fast
            // burst of low-frequency energy. We watch a 300 Hz low-band with a
            // fast (2 ms) and a slow (80 ms) envelope; when the fast envelope
            // jumps well above the slow one, duck the sample briefly. Speech
            // fundamentals move both envelopes together, so normal vowels pass
            // through untouched.
            let a_fast = (-1.0 / (0.002 * sr)).exp();
            let a_slow = (-1.0 / (0.080 * sr)).exp();
            let a_g = (-1.0 / (0.030 * sr)).exp();
            for ch in chans.iter_mut() {
                let mut lp = Biquad::new(Coeffs::lowpass(300.0, sr, 0.7071));
                let mut env_f = 0.0f32;
                let mut env_s = 0.0f32;
                let mut g_sm = 1.0f32;
                for v in ch.iter_mut() {
                    let low = lp.process(*v).abs();
                    env_f = a_fast * env_f + (1.0 - a_fast) * low;
                    env_s = a_slow * env_s + (1.0 - a_slow) * low;
                    let target = if env_f > 2.2 * env_s.max(1e-5) && env_f > 0.02 {
                        (env_s / env_f).clamp(0.15, 1.0)
                    } else { 1.0 };
                    g_sm = a_g * g_sm + (1.0 - a_g) * target;
                    *v *= g_sm;
                }
            }
        }
        FxKind::Excite => {
            // ENHANCEMENT (standalone version of the enhance-chain exciter):
            // soft-saturated high frequencies add "air" and clarity that cheap
            // microphones lose above ~8-12 kHz.
            for ch in chans.iter_mut() {
                let mut hp = Biquad::new(Coeffs::highpass(6000.0, sr, 0.7071));
                for v in ch.iter_mut() {
                    let h = hp.process(*v);
                    *v += 0.20 * (2.0 * h).tanh();
                }
            }
        }
        FxKind::ClassicNr { nr_db, profile } => {
            let prof_mono = profile.as_ref().map(|p| p.mono_mix());
            let mut out: Vec<Vec<f32>> = Vec::with_capacity(chans.len());
            for (ci, ch) in chans.iter().enumerate() {
                let prof: Option<&[f32]> = match profile {
                    Some(p) => {
                        if let Some(pc) = p.channels.get(ci) { Some(pc.as_slice()) }
                        else { prof_mono.as_deref() }
                    }
                    None => None,
                };
                out.push(spectral_nr_channel(ch, *nr_db, prof));
            }
            return Ok(AudioBuffer { sr: seg.sr, channels: out });
        }
        FxKind::EqPreset(name) => {
            let c = eq_coeffs(Some(name), sr, 0.0, 0.0);
            run_biquads(&mut chans, &c);
        }
        FxKind::Tone { bass, treble } => {
            let c = eq_coeffs(None, sr, *bass, *treble);
            run_biquads(&mut chans, &c);
        }
        FxKind::Deess { level } => {
            let mut d = Deesser::preset(sr, level);
            apply_deesser_buffer(&mut chans, &mut d);
        }
        FxKind::LowCut => run_biquads(&mut chans, &[Coeffs::highpass(80.0, sr, 0.7071)]),
        FxKind::NormalizeLufs(target) => {
            let tmp = AudioBuffer { sr: seg.sr, channels: chans.clone() };
            let gain = match integrated_lufs(&tmp.channels, tmp.sr) {
                Some(l) => target - l,
                None => return Err("Not enough audio to measure.".to_string()),
            };
            if gain.abs() < 0.05 { return Err("ALREADY".to_string()); }
            let g = db_to_lin(gain);
            for ch in chans.iter_mut() { for v in ch.iter_mut() { *v *= g; } }
            limiter_offline(&mut chans, sr, -1.0);
            return Ok(AudioBuffer { sr: seg.sr, channels: chans });
        }
        FxKind::NormalizePeak => {
            let peak_db = lin_to_db(seg.peak().max(1e-9));
            let gain = -1.0 - peak_db;
            if gain.abs() < 0.05 { return Err("ALREADY".to_string()); }
            let g = db_to_lin(gain);
            for ch in chans.iter_mut() { for v in ch.iter_mut() { *v *= g; } }
            limiter_offline(&mut chans, sr, -1.0);
            return Ok(AudioBuffer { sr: seg.sr, channels: chans });
        }
        FxKind::Amplify(db) => {
            let g = db_to_lin(*db);
            for ch in chans.iter_mut() { for v in ch.iter_mut() { *v *= g; } }
            if *db > 0.0 { limiter_offline(&mut chans, sr, -0.3); }
        }
        FxKind::Speed(pct) => {
            return speed_change_ffmpeg(seg, pct / 100.0);
        }
        FxKind::Compress { level } => {
            let mut comp = Compressor::preset(sr, level);
            apply_dynamics_buffer(&mut chans, &mut comp);
        }
        FxKind::Gate => {
            let mono = seg.mono_mix();
            let noise_db = frame_noise_floor_db(&mono, seg.sr);
            let mut gate = Gate::new(sr, noise_db);
            apply_gate_buffer(&mut chans, &mut gate, sr);
        }
        FxKind::Limit => limiter_offline(&mut chans, sr, -1.0),
        FxKind::Reverse => {
            for ch in chans.iter_mut() { ch.reverse(); }
        }
        FxKind::FadeIn(d) => {
            let n = ((d.min(seg.seconds())) * sr) as usize;
            for ch in chans.iter_mut() {
                for i in 0..n.min(ch.len()) { ch[i] *= i as f32 / n.max(1) as f32; }
            }
        }
        FxKind::FadeOut(d) => {
            let total = ((seg.seconds()) * sr) as usize;
            let n = ((d.min(seg.seconds())) * sr) as usize;
            for ch in chans.iter_mut() {
                let len = ch.len().min(total).max(1);
                let start = len.saturating_sub(n);
                for i in start..len {
                    let t = (i - start) as f32 / n.max(1) as f32;
                    ch[i] *= 1.0 - t;
                }
            }
        }
    }
    Ok(AudioBuffer { sr: seg.sr, channels: chans })
}

/// How timeline times (markers, part-to-use) remap after an edit (like the Python app).
#[derive(Clone, Copy)]
enum TimeMap {
    Identity,
    Cut { a: f32, b: f32 },
    Trim { a: f32, b: f32 },
    Speed { a: f32, b: f32, f: f32 },
    Insert { at: f32, dur: f32 },
}
impl TimeMap {
    fn map(&self, t: f32) -> Option<f32> {
        match *self {
            TimeMap::Identity => Some(t),
            TimeMap::Cut { a, b } => Some(if t <= a { t } else if t < b { a } else { t - (b - a) }),
            TimeMap::Trim { a, b } => if a <= t && t <= b { Some(t - a) } else { None },
            TimeMap::Speed { a, b, f } => Some(if t <= a { t } else if t < b { a + (t - a) / f } else { t - (b - a) + (b - a) / f }),
            TimeMap::Insert { at, dur } => Some(if t < at { t } else { t + dur }),
        }
    }
}

// =====================================================================================
//  The talking <A> mascot — same 12 moods, same design, rendered natively in Rust
// =====================================================================================

#[derive(Clone, Copy)]
struct Mood {
    name: &'static str,
    y_l: f32, y_r: f32, rot_l: f32, rot_r: f32,
    speed: f32, amp: f32, base: f32, jit: f32, bob: f32, sw: f32,
    col: &'static str,
    glitch: bool,
}
const MOODS: &[Mood] = &[
    Mood { name: "neutral",   y_l: 0.0,   y_r: 0.0,   rot_l: 0.0,   rot_r: 0.0,   speed: 1.0, amp: 1.0,  base: 0.82, jit: 0.0, bob: 0.0, sw: 0.0, col: "#ffffff", glitch: false },
    Mood { name: "happy",     y_l: -30.0, y_r: -30.0, rot_l: -4.0,  rot_r: -4.0,  speed: 1.3, amp: 1.15, base: 0.9,  jit: 0.0, bob: 1.0, sw: 0.0, col: "#ffd93b", glitch: false },
    Mood { name: "angry",     y_l: 35.0,  y_r: 35.0,  rot_l: 26.0,  rot_r: 26.0,  speed: 1.15,amp: 1.25, base: 0.78, jit: 2.5, bob: 0.0, sw: 0.0, col: "#ff4a4a", glitch: false },
    Mood { name: "nervous",   y_l: -45.0, y_r: -45.0, rot_l: -18.0, rot_r: -18.0, speed: 1.8, amp: 0.7,  base: 0.85, jit: 6.0, bob: 0.0, sw: 1.0, col: "#5fd7e8", glitch: false },
    Mood { name: "tired",     y_l: 60.0,  y_r: 60.0,  rot_l: -10.0, rot_r: -10.0, speed: 0.5, amp: 0.55, base: 0.68, jit: 0.0, bob: 0.0, sw: 0.0, col: "#a99bff", glitch: false },
    Mood { name: "surprised", y_l: -80.0, y_r: -80.0, rot_l: 0.0,   rot_r: 0.0,   speed: 0.9, amp: 1.3,  base: 1.0,  jit: 0.0, bob: 0.0, sw: 0.0, col: "#ffa94d", glitch: false },
    Mood { name: "sad",       y_l: 25.0,  y_r: 25.0,  rot_l: -24.0, rot_r: -24.0, speed: 0.7, amp: 0.6,  base: 0.75, jit: 0.8, bob: 0.0, sw: 0.0, col: "#6b9bff", glitch: false },
    Mood { name: "confused",  y_l: -55.0, y_r: 15.0,  rot_l: -14.0, rot_r: 22.0,  speed: 0.8, amp: 0.7,  base: 0.8,  jit: 0.0, bob: 0.0, sw: 0.0, col: "#ff9ec7", glitch: false },
    Mood { name: "thinking",  y_l: -15.0, y_r: -38.0, rot_l: 6.0,   rot_r: -10.0, speed: 0.5, amp: 0.3,  base: 0.7,  jit: 0.0, bob: 0.0, sw: 0.0, col: "#6ee7b7", glitch: false },
    Mood { name: "skeptical", y_l: 30.0,  y_r: -48.0, rot_l: 14.0,  rot_r: -8.0,  speed: 0.8, amp: 0.7,  base: 0.78, jit: 0.0, bob: 0.0, sw: 0.0, col: "#b0b8c4", glitch: false },
    Mood { name: "hyped",     y_l: -55.0, y_r: -55.0, rot_l: -6.0,  rot_r: -6.0,  speed: 1.7, amp: 1.4,  base: 0.95, jit: 0.0, bob: 1.8, sw: 0.0, col: "#7cff4f", glitch: false },
    Mood { name: "glitch",    y_l: 0.0,   y_r: 0.0,   rot_l: 0.0,   rot_r: 0.0,   speed: 1.6, amp: 1.2,  base: 0.8,  jit: 12.0,bob: 0.0, sw: 0.0, col: "#ffffff", glitch: true },
];
fn mood_by_name(name: &str) -> &'static Mood {
    MOODS.iter().find(|m| m.name == name).unwrap_or(&MOODS[0])
}
const GLITCH_COLORS: [&str; 4] = ["#ff2bd6", "#20f0ff", "#ffffff", "#ffffff"];

fn mood_dims(size: u32, aspect: &str) -> (u32, u32) {
    let size = (size & !1).max(2); // codecs want even dimensions
    let long_ = ((size as f32 * 16.0 / 9.0 / 2.0).round() as u32) * 2;
    match aspect {
        "wide" => (long_, size),
        "tall" => (size, long_),
        _ => (size, size),
    }
}
fn mascot_viewbox(w: f32, h: f32) -> (f32, f32, f32, f32) {
    let base = 1410.0;
    let (vw, vh) = if w >= h { (base * w / h, base) } else { (base, base * h / w) };
    (830.0 - vw / 2.0, 955.0 - vh / 2.0, vw, vh)
}

#[derive(Clone, Debug)]
struct FrameState {
    mx: f32, my: f32,
    y_l: f32, y_r: f32, r_l: f32, r_r: f32,
    jx: f32, jy: f32, bob: f32, sw: f32, swd: f32,
    col: (f32, f32, f32),
    mdx: f32,
}

/// Small deterministic RNG (splitmix64) — the Python version used random.Random;
/// the exact stream differs but the animation behaviour is the same.
struct Rng { state: u64 }
impl Rng {
    fn seeded_from_str(s: &str) -> Self {
        let mut h: u64 = 0xcbf29ce484222325;
        for b in s.bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); }
        Self { state: h }
    }
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 { lo + (hi - lo) * self.next_f32() }
    fn choice<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[(self.next_u64() as usize) % items.len()]
    }
}

fn hex_rgb255(h: &str) -> (f32, f32, f32) {
    match hex_to_rgb(h) {
        Some((r, g, b)) => (r as f32, g as f32, b as f32),
        None => (255.0, 255.0, 255.0),
    }
}

fn build_states(mood: &str, n_frames: usize, env: Option<&[f32]>, seed: u64, intensity: f32,
                track: Option<&[(f32, String)]>, color_override: Option<&str>, fps: u32) -> Vec<FrameState> {
    let fps_f = fps.max(1) as f32;
    let mut track_v: Vec<(f32, String)> = match track {
        Some(t) if !t.is_empty() => t.to_vec(),
        _ => vec![(0.0, mood.to_string())],
    };
    track_v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    track_v[0].0 = 0.0;
    let first = track_v[0].1.clone();
    let mut rnd = Rng::seeded_from_str(&format!("{first}{seed}"));
    let kk = |a: f32| -> f32 { 1.0 - (1.0 - a).powf(60.0 / fps_f) };
    let m0 = mood_by_name(&first);
    let mut cur = [m0.y_l, m0.y_r, m0.rot_l, m0.rot_r, m0.speed, m0.amp, m0.base, m0.jit, m0.bob, m0.sw];
    let mut crgb = hex_rgb255(m0.col);
    let (mut open_, mut target, mut brow, mut brow_t) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut nxt, mut nxt_b) = (0.0f32, 0.0f32);
    let mut hold: i32 = 0;
    let mut ti = 0usize;
    let mut gcol: Option<String> = None;
    let mut gdx = 0.0f32;
    let mut states: Vec<FrameState> = Vec::with_capacity(n_frames);
    for i in 0..n_frames {
        let t = i as f32 * 1000.0 / fps_f;
        let ts = i as f32 / fps_f;
        while ti + 1 < track_v.len() && track_v[ti + 1].0 <= ts { ti += 1; }
        let tp = mood_by_name(&track_v[ti].1);
        let tpv = [tp.y_l, tp.y_r, tp.rot_l, tp.rot_r, tp.speed, tp.amp, tp.base, tp.jit, tp.bob, tp.sw];
        let k8 = kk(0.08);
        for k in 0..10 { cur[k] += (tpv[k] - cur[k]) * k8; }
        let tc = hex_rgb255(tp.col);
        crgb.0 += (tc.0 - crgb.0) * k8;
        crgb.1 += (tc.1 - crgb.1) * k8;
        crgb.2 += (tc.2 - crgb.2) * k8;
        let forced = color_override.map(|c| hex_rgb255(c));
        let mut col = forced.unwrap_or((crgb.0.round(), crgb.1.round(), crgb.2.round()));
        match env {
            None => {
                if t > nxt {
                    let r = rnd.next_f32();
                    target = if r < 0.18 { 0.0 } else { (0.35 + rnd.next_f32() * 0.65) * cur[5] * intensity };
                    nxt = t + (if r < 0.18 { 160.0 } else { 90.0 + rnd.next_f32() * 150.0 }) / cur[4];
                }
                if t > nxt_b {
                    brow_t = if rnd.next_f32() < 0.4 { 1.0 } else { 0.0 };
                    nxt_b = t + (300.0 + rnd.next_f32() * 700.0) / cur[4];
                }
                open_ += (target - open_) * kk(0.28);
            }
            Some(env) => {
                let e = env.get(i).copied().unwrap_or(0.0);
                let prev = if i > 0 { env.get(i - 1).copied().unwrap_or(0.0) } else { 0.0 };
                target = e * cur[5] * intensity;
                open_ += (target - open_) * if target > open_ { kk(0.6) } else { kk(0.3) };
                if e - prev > 0.35 { hold = 8; }
                brow_t = if hold > 0 || e > 0.85 { 1.0 } else { 0.0 };
                hold = (hold - 1).max(0);
            }
        }
        brow += (brow_t - brow) * kk(0.15);
        let jx = cur[7] * (t / 23.0).sin();
        let jy = cur[7] * (t / 31.0).cos();
        let up = -open_ * 12.0 - brow * 30.0;
        let mut rb = brow * 8.0;
        let bob = cur[8] * (t / 180.0).abs().sin() * -18.0;
        let sw = cur[9] * (0.6 + 0.4 * (t / 250.0).sin());
        let swd = cur[9] * ((t / 12.0) % 30.0);
        let mut mdx = 0.0f32;
        if tp.glitch {
            if rnd.next_f32() < 0.22 {
                let c = *rnd.choice(&GLITCH_COLORS);
                gcol = Some(c.to_string());
                gdx = rnd.uniform(-60.0, 60.0);
                // (jx += uniform(-50,50) applied below via extra jitter var)
            } else {
                gcol = None;
                gdx = 0.0;
            }
            let extra_jx = if gcol.is_some() { rnd.uniform(-50.0, 50.0) } else { 0.0 };
            if let Some(gc) = &gcol {
                if color_override.is_none() { col = hex_rgb255(gc); }
            }
            mdx = gdx;
            rb += *rnd.choice(&[0.0f32, 0.0, 0.0, 25.0, -25.0]);
            states.push(FrameState {
                mx: 1.04 - open_ * 0.1, my: cur[6] + open_ * 0.5,
                y_l: cur[0] + up, y_r: cur[1] + up, r_l: cur[2] + rb, r_r: cur[3] + rb,
                jx: jx + extra_jx, jy, bob, sw, swd, col, mdx,
            });
            continue;
        }
        states.push(FrameState {
            mx: 1.04 - open_ * 0.1, my: cur[6] + open_ * 0.5,
            y_l: cur[0] + up, y_r: cur[1] + up, r_l: cur[2] + rb, r_r: cur[3] + rb,
            jx, jy, bob, sw, swd, col, mdx,
        });
    }
    states
}

/// Mouth envelope (0..1 per frame) from 16 kHz mono samples — same math as the original.
fn audio_envelope(x16k: &[f32], n_frames: usize, fps: u32, sensitivity: f32) -> Vec<f32> {
    let fps = fps.max(1) as usize;
    let hop = 16000 / fps;
    let n = (x16k.len() / hop).max(1);
    let mut rms: Vec<f32> = Vec::with_capacity(n);
    if x16k.len() >= hop {
        for i in 0..n {
            let seg = &x16k[i * hop..(i + 1) * hop];
            rms.push(rms_of(seg));
        }
    } else {
        rms.push(0.0);
    }
    let floor = percentile_of(rms.clone(), 15.0);
    let top = percentile_of(rms.clone(), 95.0);
    let fm = 1.3 * (1.0 - (sensitivity - 1.0).max(0.0));
    let denom = (top - floor * fm).max(1e-6);
    let mut v: Vec<f32> = rms.iter().map(|&r| ((r - floor * fm) / denom).clamp(0.0, 1.0)).collect();
    if sensitivity > 1.0 {
        let boost = 1.0 + (sensitivity - 1.0) * 3.0;
        for x in v.iter_mut() { *x = (*x * boost).clamp(0.0, 1.0); }
    }
    let gate = 0.6 * (1.0 - sensitivity).max(0.0);
    let mut out: Vec<f32> = v.iter().map(|&x| ((x - gate) / (1.0 - gate).max(1e-6)).clamp(0.0, 1.0).sqrt()).collect();
    out.resize(n_frames, 0.0);
    out.truncate(n_frames);
    out
}

fn envelope_from_buffer(buf: &AudioBuffer, start_s: f32, secs: f32, fps: u32, sensitivity: f32) -> Vec<f32> {
    let n_frames = (secs * fps as f32).max(1.0) as usize;
    let seg = buf.slice(start_s, start_s + secs + 0.25);
    let mono = seg.mono_mix();
    let x16 = resample_sinc(&mono, seg.sr, 16000);
    audio_envelope(&x16, n_frames, fps, sensitivity)
}

// ---------- software rasteriser (for video export; supersampled coverage) ----------

fn seg_dist(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let dx = bx - ax;
    let dy = by - ay;
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 { (((px - ax) * dx + (py - ay) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
    let cx = ax + dx * t;
    let cy = ay + dy * t;
    ((px - cx) * (px - cx) + (py - cy) * (py - cy)).sqrt()
}
fn coverage_at(dist: f32, half_width: f32) -> f32 {
    let d = half_width + 0.6 - dist;
    if d <= 0.0 { return 0.0; }
    if d >= 1.2 { return 1.0; }
    let t = (d / 1.2).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Render one frame. `bg=None` → transparent (alpha = coverage); Some → opaque background.
fn render_frame(st: &FrameState, w: usize, h: usize, bg: Option<(u8, u8, u8)>) -> Vec<u8> {
    let mut cov = vec![0.0f32; w * h];
    let (x0, y0, vw, _vh) = mascot_viewbox(w as f32, h as f32);
    let k = w as f32 / vw;
    let x_map = |x: f32| (x - x0) * k;
    let y_map = |y: f32| (y - y0 + st.bob) * k;
    let mut stamp_segment = |ax: f32, ay: f32, bx: f32, by: f32, half_w: f32, cov: &mut Vec<f32>| {
        let minx = (ax.min(bx) - half_w - 2.0).floor().max(0.0) as i32;
        let maxx = (ax.max(bx) + half_w + 2.0).ceil().min(w as f32) as i32;
        let miny = (ay.min(by) - half_w - 2.0).floor().max(0.0) as i32;
        let maxy = (ay.max(by) + half_w + 2.0).ceil().min(h as f32) as i32;
        for py in miny..maxy {
            for px in minx..maxx {
                let d = seg_dist(px as f32 + 0.5, py as f32 + 0.5, ax, ay, bx, by);
                let c = coverage_at(d, half_w);
                if c > 0.0 {
                    let idx = py as usize * w + px as usize;
                    if c > cov[idx] { cov[idx] = c; }
                }
            }
        }
    };
    // brows (chevrons)
    let brow_pts = |cx: f32, cy: f32, ang_deg: f32| -> Vec<(f32, f32)> {
        let a = ang_deg.to_radians();
        let (ca, sa) = (a.cos(), a.sin());
        [(-115.0f32, 30.0f32), (0.0, -30.0), (115.0, 30.0)].iter().map(|&(x, y)| {
            (x_map(cx + x * ca - y * sa), y_map(cy + x * sa + y * ca))
        }).collect()
    };
    let bl = brow_pts(560.0 + st.jx, 660.0 + st.y_l + st.jy, st.r_l);
    let br = brow_pts(1070.0 - st.jx, 660.0 + st.y_r - st.jy, -st.r_r);
    let brow_hw = 62.0 * k / 2.0;
    for pts in [&bl, &br] {
        stamp_segment(pts[0].0, pts[0].1, pts[1].0, pts[1].1, brow_hw, &mut cov);
        stamp_segment(pts[1].0, pts[1].1, pts[2].0, pts[2].1, brow_hw, &mut cov);
    }
    // mouth "A"
    let m_map = |x: f32, y: f32| -> (f32, f32) {
        (x_map(825.0 + (x - 825.0) * st.mx + st.mdx), y_map(1310.0 + (y - 1310.0) * st.my))
    };
    let mouth_hw = 78.0 * k / 2.0;
    for (a, b) in [((890.0, 815.0), (615.0, 1305.0)), ((890.0, 815.0), (1015.0, 1310.0)), ((665.0, 1140.0), (940.0, 1095.0))] {
        let (ax, ay) = m_map(a.0, a.1);
        let (bx, by) = m_map(b.0, b.1);
        stamp_segment(ax, ay, bx, by, mouth_hw, &mut cov);
    }
    // sweat drop
    if st.sw > 0.02 {
        let raw: [(f32, f32); 6] = [(1260.0, 640.0), (1232.0, 695.0), (1236.0, 722.0), (1260.0, 732.0), (1284.0, 722.0), (1288.0, 695.0)];
        let pts: Vec<(f32, f32)> = raw.iter().map(|&(x, y)| (x_map(x), y_map(y + st.swd))).collect();
        let minx = pts.iter().map(|p| p.0).fold(f32::INFINITY, f32::min).floor().max(0.0) as i32;
        let maxx = pts.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max).ceil().min(w as f32) as i32;
        let miny = pts.iter().map(|p| p.1).fold(f32::INFINITY, f32::min).floor().max(0.0) as i32;
        let maxy = pts.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max).ceil().min(h as f32) as i32;
        let alpha = st.sw.min(1.0);
        for py in miny..maxy {
            for px in minx..maxx {
                let cxp = px as f32 + 0.5;
                let cyp = py as f32 + 0.5;
                // even-odd fill
                let mut inside = false;
                let mut min_dist = f32::INFINITY;
                for i in 0..pts.len() {
                    let (ax, ay) = pts[i];
                    let (bx, by) = pts[(i + 1) % pts.len()];
                    let d = seg_dist(cxp, cyp, ax, ay, bx, by);
                    if d < min_dist { min_dist = d; }
                    if (ay > cyp) != (by > cyp) {
                        let xint = ax + (cyp - ay) * (bx - ax) / (by - ay);
                        if cxp < xint { inside = !inside; }
                    }
                }
                let fill = if inside { 1.0 } else if min_dist < 1.0 { (1.0 - min_dist).clamp(0.0, 1.0) } else { 0.0 };
                let c = (fill * alpha).min(1.0);
                if c > 0.0 {
                    let idx = py as usize * w + px as usize;
                    if c > cov[idx] { cov[idx] = c; }
                }
            }
        }
    }
    let (cr, cg, cb) = (st.col.0.clamp(0.0, 255.0) as u8, st.col.1.clamp(0.0, 255.0) as u8, st.col.2.clamp(0.0, 255.0) as u8);
    let mut out = vec![0u8; w * h * 4];
    for i in 0..w * h {
        let c = cov[i];
        let o = i * 4;
        match bg {
            Some((br_, bg_, bb)) => {
                out[o] = (br_ as f32 * (1.0 - c) + cr as f32 * c).round() as u8;
                out[o + 1] = (bg_ as f32 * (1.0 - c) + cg as f32 * c).round() as u8;
                out[o + 2] = (bb as f32 * (1.0 - c) + cb as f32 * c).round() as u8;
                out[o + 3] = 255;
            }
            None => {
                // Players that ignore alpha show the RGB underneath, so keep the
                // empty area black (the buffer is already zeroed). The face colour
                // extends 2 px past the shape so VP9's 2x2 chroma keeps clean edges.
                let (px, py) = (i % w, i / w);
                let near = c > 0.0 || (py.saturating_sub(2)..=(py + 2).min(h - 1)).any(|y| {
                    (px.saturating_sub(2)..=(px + 2).min(w - 1)).any(|x| cov[y * w + x] > 0.0)
                });
                if near { out[o] = cr; out[o + 1] = cg; out[o + 2] = cb; }
                out[o + 3] = (c * 255.0).round() as u8;
            }
        }
    }
    out
}

// =====================================================================================
//  Tiny JSON reader/writer (project + settings files, compatible with the Python app)
// =====================================================================================

#[derive(Clone, Debug)]
enum Json { Null, Bool(bool), Num(f64), Str(String), Arr(Vec<Json>), Obj(Vec<(String, Json)>) }
impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        if let Json::Obj(pairs) = self { pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v) } else { None }
    }
    fn as_str(&self) -> Option<String> {
        match self {
            Json::Str(s) => Some(s.clone()),
            Json::Num(n) => Some(if n.fract() == 0.0 { format!("{}", *n as i64) } else { format!("{n}") }),
            Json::Bool(b) => Some(b.to_string()),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            Json::Str(s) => s.trim().parse().ok(),
            Json::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            Json::Str(s) => Some(s == "true" || s == "True" || s == "1"),
            Json::Num(n) => Some(*n != 0.0),
            _ => None,
        }
    }
    fn write(&self, out: &mut String, indent: usize) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Num(n) => {
                if n.fract() == 0.0 && n.abs() < 9.0e15 { out.push_str(&format!("{}", *n as i64)); }
                else { out.push_str(&format!("{n}")); }
            }
            Json::Str(s) => { out.push('"'); for c in s.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            } out.push('"'); }
            Json::Arr(items) => {
                out.push('[');
                for (i, it) in items.iter().enumerate() {
                    if i > 0 { out.push_str(", "); }
                    it.write(out, indent + 1);
                }
                out.push(']');
            }
            Json::Obj(pairs) => {
                out.push('{');
                for (i, (k, v)) in pairs.iter().enumerate() {
                    if i > 0 { out.push(','); }
                    out.push('\n');
                    out.push_str(&"  ".repeat(indent + 1));
                    Json::Str(k.clone()).write(out, indent + 1);
                    out.push_str(": ");
                    v.write(out, indent + 1);
                }
                out.push('\n');
                out.push_str(&"  ".repeat(indent));
                out.push('}');
            }
        }
    }
    fn to_string_pretty(&self) -> String { let mut s = String::new(); self.write(&mut s, 0); s }
}

struct JsonParser { chars: Vec<char>, pos: usize }
impl JsonParser {
    fn parse(text: &str) -> Option<Json> {
        let mut p = Self { chars: text.chars().collect(), pos: 0 };
        p.skip_ws();
        p.value()
    }
    fn skip_ws(&mut self) { while self.pos < self.chars.len() && self.chars[self.pos].is_whitespace() { self.pos += 1; } }
    fn peek(&self) -> Option<char> { self.chars.get(self.pos).copied() }
    fn value(&mut self) -> Option<Json> {
        self.skip_ws();
        match self.peek()? {
            '{' => { self.pos += 1; let mut pairs = Vec::new();
                loop { self.skip_ws(); if self.peek() == Some('}') { self.pos += 1; break; }
                    let k = match self.value()? { Json::Str(s) => s, _ => return None };
                    self.skip_ws(); if self.peek() != Some(':') { return None; } self.pos += 1;
                    let v = self.value()?; pairs.push((k, v));
                    self.skip_ws(); if self.peek() == Some(',') { self.pos += 1; } }
                Some(Json::Obj(pairs)) }
            '[' => { self.pos += 1; let mut items = Vec::new();
                loop { self.skip_ws(); if self.peek() == Some(']') { self.pos += 1; break; }
                    items.push(self.value()?);
                    self.skip_ws(); if self.peek() == Some(',') { self.pos += 1; } }
                Some(Json::Arr(items)) }
            '"' => Some(Json::Str(self.string()?)),
            't' => { self.lit("true")?; Some(Json::Bool(true)) }
            'f' => { self.lit("false")?; Some(Json::Bool(false)) }
            'n' => { self.lit("null")?; Some(Json::Null) }
            _ => self.number(),
        }
    }
    fn lit(&mut self, s: &str) -> Option<()> {
        for c in s.chars() { if self.peek() != Some(c) { return None; } self.pos += 1; }
        Some(())
    }
    fn string(&mut self) -> Option<String> {
        if self.peek() != Some('"') { return None; }
        self.pos += 1;
        let mut out = String::new();
        while let Some(c) = self.peek() {
            self.pos += 1;
            match c {
                '"' => return Some(out),
                '\\' => {
                    let e = self.peek()?; self.pos += 1;
                    match e {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'n' => out.push('\n'), 't' => out.push('\t'), 'r' => out.push('\r'),
                        'b' => out.push('\u{8}'), 'f' => out.push('\u{c}'),
                        'u' => {
                            let mut code = 0u32;
                            for _ in 0..4 { let h = self.peek()?; self.pos += 1; code = code * 16 + h.to_digit(16)?; }
                            out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                        }
                        _ => out.push(e),
                    }
                }
                c => out.push(c),
            }
        }
        None
    }
    fn number(&mut self) -> Option<Json> {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E') { self.pos += 1; } else { break; }
        }
        let s: String = self.chars[start..self.pos].iter().collect();
        s.parse::<f64>().ok().map(Json::Num)
    }
}

// =====================================================================================
//  Settings (mirrors the Python app's S dict + a few live-mode additions)
// =====================================================================================

#[derive(Clone)]
struct Settings {
    mood: String, inten: f64, sens: f64, vol: f64,
    start: String, dur: String, clean: bool, closemic: bool, cstr: String, cnoise: String, cut: bool,
    fmt: String, aspect: String, size: String, fps: String, bgsel: String, bghex: String, wav: bool,
    outdir: String, colmode: String, colhex: String, lead: String, loop_: bool,
    mic: String, tlmood: String, fxlevel: String, ai: bool, nr: f64, eqpre: String,
    bass: String, treble: String, normt: String, ampdb: String, spd: String,
    view: String, prev: bool, pvlen: String,
    // live-mode additions
    live_gain_db: f64, live_hum: bool, live_auto_level: bool,
}
impl Default for Settings {
    fn default() -> Self {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        Self {
            mood: "neutral".into(), inten: 1.0, sens: 1.0, vol: 1.0,
            start: "0".into(), dur: "10".into(), clean: false, closemic: false, cstr: "normal".into(),
            cnoise: "2".into(), cut: false,
            fmt: "webm".into(), aspect: "square".into(), size: "1080".into(), fps: "30".into(),
            bgsel: "Black".into(), bghex: "#00b140".into(), wav: false,
            outdir: format!("{home}/talking-logo-out"), colmode: "mood".into(), colhex: "#ffffff".into(),
            lead: "2".into(), loop_: false,
            mic: "default".into(), tlmood: "angry".into(), fxlevel: "normal".into(), ai: true,
            nr: 16.0, eqpre: "Clear voice".into(), bass: "0".into(), treble: "0".into(),
            normt: "-16".into(), ampdb: "3".into(), spd: "100".into(),
            view: "wave".into(), prev: true, pvlen: "8".into(),
            live_gain_db: 0.0, live_hum: true, live_auto_level: true,
        }
    }
}
impl Settings {
    fn f(&self, s: &str, default: f64) -> f64 { s.trim().parse().unwrap_or(default) }
    fn voice_on(&self) -> bool { self.clean || self.closemic }
    fn start_s(&self) -> f32 { self.f(&self.start, 0.0) as f32 }
    fn dur_s(&self) -> f32 { self.f(&self.dur, 10.0) as f32 }
    fn fps_u(&self) -> u32 { (self.f(&self.fps, 30.0) as u32).max(1) }
    fn size_u(&self) -> u32 { (self.f(&self.size, 1080.0) as u32).max(16) }

    fn to_json_obj(&self, keys_only: Option<&[&str]>) -> Json {
        let mut pairs: Vec<(String, Json)> = Vec::new();
        let mut put = |pairs: &mut Vec<(String, Json)>, k: &str, v: Json| {
            if keys_only.map(|ks| ks.contains(&k)).unwrap_or(true) { pairs.push((k.to_string(), v)); }
        };
        put(&mut pairs, "mood", Json::Str(self.mood.clone()));
        put(&mut pairs, "inten", Json::Num(self.inten));
        put(&mut pairs, "sens", Json::Num(self.sens));
        put(&mut pairs, "vol", Json::Num(self.vol));
        put(&mut pairs, "start", Json::Str(self.start.clone()));
        put(&mut pairs, "dur", Json::Str(self.dur.clone()));
        put(&mut pairs, "clean", Json::Bool(self.clean));
        put(&mut pairs, "closemic", Json::Bool(self.closemic));
        put(&mut pairs, "cstr", Json::Str(self.cstr.clone()));
        put(&mut pairs, "cnoise", Json::Str(self.cnoise.clone()));
        put(&mut pairs, "cut", Json::Bool(self.cut));
        put(&mut pairs, "fmt", Json::Str(self.fmt.clone()));
        put(&mut pairs, "aspect", Json::Str(self.aspect.clone()));
        put(&mut pairs, "size", Json::Str(self.size.clone()));
        put(&mut pairs, "fps", Json::Str(self.fps.clone()));
        put(&mut pairs, "bgsel", Json::Str(self.bgsel.clone()));
        put(&mut pairs, "bghex", Json::Str(self.bghex.clone()));
        put(&mut pairs, "wav", Json::Bool(self.wav));
        put(&mut pairs, "outdir", Json::Str(self.outdir.clone()));
        put(&mut pairs, "colmode", Json::Str(self.colmode.clone()));
        put(&mut pairs, "colhex", Json::Str(self.colhex.clone()));
        put(&mut pairs, "lead", Json::Str(self.lead.clone()));
        put(&mut pairs, "loop", Json::Bool(self.loop_));
        put(&mut pairs, "mic", Json::Str(self.mic.clone()));
        put(&mut pairs, "tlmood", Json::Str(self.tlmood.clone()));
        put(&mut pairs, "fxlevel", Json::Str(self.fxlevel.clone()));
        put(&mut pairs, "ai", Json::Bool(self.ai));
        put(&mut pairs, "nr", Json::Num(self.nr));
        put(&mut pairs, "eqpre", Json::Str(self.eqpre.clone()));
        put(&mut pairs, "bass", Json::Str(self.bass.clone()));
        put(&mut pairs, "treble", Json::Str(self.treble.clone()));
        put(&mut pairs, "normt", Json::Str(self.normt.clone()));
        put(&mut pairs, "ampdb", Json::Str(self.ampdb.clone()));
        put(&mut pairs, "spd", Json::Str(self.spd.clone()));
        put(&mut pairs, "view", Json::Str(self.view.clone()));
        put(&mut pairs, "prev", Json::Bool(self.prev));
        put(&mut pairs, "pvlen", Json::Str(self.pvlen.clone()));
        put(&mut pairs, "live_gain_db", Json::Num(self.live_gain_db));
        put(&mut pairs, "live_hum", Json::Bool(self.live_hum));
        put(&mut pairs, "live_auto_level", Json::Bool(self.live_auto_level));
        Json::Obj(pairs)
    }
    fn from_json(&mut self, obj: &Json) {
        let mut s = |k: &str| obj.get(k);
        if let Some(v) = s("mood").and_then(|v| v.as_str()) { self.mood = v; }
        if let Some(v) = s("inten").and_then(|v| v.as_f64()) { self.inten = v; }
        if let Some(v) = s("sens").and_then(|v| v.as_f64()) { self.sens = v; }
        if let Some(v) = s("vol").and_then(|v| v.as_f64()) { self.vol = v; }
        if let Some(v) = s("start").and_then(|v| v.as_str()) { self.start = v; }
        if let Some(v) = s("dur").and_then(|v| v.as_str()) { self.dur = v; }
        if let Some(v) = s("clean").and_then(|v| v.as_bool()) { self.clean = v; }
        if let Some(v) = s("closemic").and_then(|v| v.as_bool()) { self.closemic = v; }
        if let Some(v) = s("cstr").and_then(|v| v.as_str()) { self.cstr = v; }
        if let Some(v) = s("cnoise").and_then(|v| v.as_str()) { self.cnoise = v; }
        if let Some(v) = s("cut").and_then(|v| v.as_bool()) { self.cut = v; }
        if let Some(v) = s("fmt").and_then(|v| v.as_str()) { self.fmt = v; }
        if let Some(v) = s("aspect").and_then(|v| v.as_str()) { self.aspect = v; }
        if let Some(v) = s("size").and_then(|v| v.as_str()) { self.size = v; }
        if let Some(v) = s("fps").and_then(|v| v.as_str()) { self.fps = v; }
        if let Some(v) = s("bgsel").and_then(|v| v.as_str()) { self.bgsel = v; }
        if let Some(v) = s("bghex").and_then(|v| v.as_str()) { self.bghex = v; }
        if let Some(v) = s("wav").and_then(|v| v.as_bool()) { self.wav = v; }
        if let Some(v) = s("outdir").and_then(|v| v.as_str()) { self.outdir = v; }
        if let Some(v) = s("colmode").and_then(|v| v.as_str()) { self.colmode = v; }
        if let Some(v) = s("colhex").and_then(|v| v.as_str()) { self.colhex = v; }
        if let Some(v) = s("lead").and_then(|v| v.as_str()) { self.lead = v; }
        if let Some(v) = s("loop").and_then(|v| v.as_bool()) { self.loop_ = v; }
        if let Some(v) = s("mic").and_then(|v| v.as_str()) { self.mic = v; }
        if let Some(v) = s("tlmood").and_then(|v| v.as_str()) { self.tlmood = v; }
        if let Some(v) = s("fxlevel").and_then(|v| v.as_str()) { self.fxlevel = v; }
        if let Some(v) = s("ai").and_then(|v| v.as_bool()) { self.ai = v; }
        if let Some(v) = s("nr").and_then(|v| v.as_f64()) { self.nr = v; }
        if let Some(v) = s("eqpre").and_then(|v| v.as_str()) { self.eqpre = v; }
        if let Some(v) = s("bass").and_then(|v| v.as_str()) { self.bass = v; }
        if let Some(v) = s("treble").and_then(|v| v.as_str()) { self.treble = v; }
        if let Some(v) = s("normt").and_then(|v| v.as_str()) { self.normt = v; }
        if let Some(v) = s("ampdb").and_then(|v| v.as_str()) { self.ampdb = v; }
        if let Some(v) = s("spd").and_then(|v| v.as_str()) { self.spd = v; }
        if let Some(v) = s("view").and_then(|v| v.as_str()) { self.view = v; }
        if let Some(v) = s("prev").and_then(|v| v.as_bool()) { self.prev = v; }
        if let Some(v) = s("pvlen").and_then(|v| v.as_str()) { self.pvlen = v; }
        if let Some(v) = s("live_gain_db").and_then(|v| v.as_f64()) { self.live_gain_db = v; }
        if let Some(v) = s("live_hum").and_then(|v| v.as_bool()) { self.live_hum = v; }
        if let Some(v) = s("live_auto_level").and_then(|v| v.as_bool()) { self.live_auto_level = v; }
    }
}

const SETTINGS_SAVE_KEYS: &[&str] = &[
    "mic", "outdir", "fmt", "aspect", "size", "fps", "bgsel", "bghex", "colmode", "colhex",
    "lead", "cstr", "fxlevel", "ai", "nr", "eqpre", "normt", "view", "inten", "sens", "vol",
    "prev", "pvlen", "live_gain_db", "live_hum", "live_auto_level", "closemic",
];
fn settings_path() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(format!("{home}/.config/talking-logo/settings.json"))
}
fn load_settings_file(s: &mut Settings) {
    if let Ok(text) = std::fs::read_to_string(settings_path()) {
        if let Some(j) = JsonParser::parse(&text) { s.from_json(&j); }
    }
}
fn save_settings_file(s: &Settings) {
    let p = settings_path();
    if let Some(parent) = p.parent() { let _ = std::fs::create_dir_all(parent); }
    let obj = s.to_json_obj(Some(SETTINGS_SAVE_KEYS));
    let _ = std::fs::write(&p, obj.to_string_pretty());
}

fn script_path() -> PathBuf { settings_path().with_file_name("script.txt") }
fn load_script_file() -> String { std::fs::read_to_string(script_path()).unwrap_or_default() }
fn save_script_file(text: &str) {
    let p = script_path();
    if let Some(parent) = p.parent() { let _ = std::fs::create_dir_all(parent); }
    let _ = std::fs::write(&p, text);
}

// =====================================================================================
//  Native file dialogs via zenity/kdialog when available (the GUI also has a
//  built-in path-entry fallback window, so dialogs work everywhere).
// =====================================================================================

fn dialog_run(args: &[&str]) -> Option<PathBuf> {
    for tool in ["zenity", "kdialog"] {
        let Some(prog) = find_on_path(tool) else { continue };
        let mut full: Vec<String> = Vec::new();
        if tool == "kdialog" {
            // translate the common zenity flags we use
            let mut i = 0;
            while i < args.len() {
                match args[i] {
                    "--file-selection" => { full.push("--getopenfilename".into()); }
                    "--save" => { full = vec!["--getsavefilename".into()]; }
                    "--directory" => { full = vec!["--getexistingdirectory".into()]; }
                    "--filename" => { if i + 1 < args.len() { full.push(args[i + 1].to_string()); i += 1; } }
                    a if a.starts_with("--file-filter=") => {
                        let f = &a["--file-filter=".len()..];
                        // "Audio files | *.wav *.mp3" -> kdialog pattern "Audio files (*.wav *.mp3)"
                        if let Some((label, pat)) = f.split_once('|') {
                            full.push(format!("{} ({})", label.trim(), pat.trim()));
                        }
                    }
                    a if a.starts_with("--title=") => { full.push("--title".into()); full.push(a["--title=".len()..].to_string()); }
                    _ => full.push(args[i].to_string()),
                }
                i += 1;
            }
        } else {
            full = args.iter().map(|s| s.to_string()).collect();
        }
        if let Ok(out) = Command::new(&prog).args(&full).output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !s.is_empty() { return Some(PathBuf::from(s)); }
            }
        }
    }
    None
}
fn dialog_open(title: &str, filter: &str) -> Option<PathBuf> {
    let t = format!("--title={title}");
    let f = format!("--file-filter={filter}");
    dialog_run(&["--file-selection", &t, &f])
}
fn dialog_save(title: &str, default_name: &str, filter: &str) -> Option<PathBuf> {
    let t = format!("--title={title}");
    let f = format!("--file-filter={filter}");
    let fnm = format!("--filename={default_name}");
    dialog_run(&["--file-selection", "--save", "--confirm-overwrite", &t, &f, &fnm])
}
fn dialog_dir(initial: &str) -> Option<PathBuf> {
    let t = "--title=Choose output folder".to_string();
    let init = format!("--filename={initial}");
    dialog_run(&["--directory", &t, &init])
}

const AUDIO_FILTER: &str = "Audio / video files | *.wav *.mp3 *.m4a *.ogg *.flac *.opus *.aac *.mp4 *.mkv *.webm";
const PROJECT_FILTER: &str = "Talking Logo project | *.tlproj";

// =====================================================================================
//  Timeline data: waveform peaks + spectrogram (from the 8 kHz mono overview)
// =====================================================================================

fn peaks_for_view(wave8k: &[f32], v0: f32, v1: f32, audio_len: f32, px: usize) -> Vec<f32> {
    if px == 0 || wave8k.is_empty() { return Vec::new(); }
    let sr = 8000.0f32;
    let i0 = ((v0.max(0.0) * sr) as usize).min(wave8k.len());
    let i1 = (((v1.min(audio_len).max(0.0)) * sr) as usize).min(wave8k.len()).max(i0);
    let seg = &wave8k[i0..i1];
    if seg.len() < 2 { return vec![0.0; px]; }
    let mut out = vec![0.0f32; px];
    if seg.len() >= px {
        for p in 0..px {
            let a = p * seg.len() / px;
            let b = ((p + 1) * seg.len() / px).max(a + 1);
            let mut m = 0.0f32;
            for &v in &seg[a..b.min(seg.len())] { m = m.max(v.abs()); }
            out[p] = m;
        }
    } else {
        for (p, o) in out.iter_mut().enumerate() {
            let idx = (p as f32 / px as f32 * (seg.len() - 1) as f32).round() as usize;
            *o = seg[idx].abs();
        }
    }
    out
}

fn cmap(t: f32) -> (u8, u8, u8) {
    const STOPS: [(f32, (u8, u8, u8)); 5] = [
        (0.0, (8, 10, 22)), (0.25, (28, 36, 120)), (0.5, (24, 160, 170)),
        (0.75, (240, 210, 60)), (1.0, (255, 255, 255)),
    ];
    let t = t.clamp(0.0, 1.0);
    for w in STOPS.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if t >= t0 && t <= t1 {
            let f = (t - t0) / (t1 - t0).max(1e-6);
            return (
                (c0.0 as f32 + (c1.0 as f32 - c0.0 as f32) * f).round() as u8,
                (c0.1 as f32 + (c1.1 as f32 - c0.1 as f32) * f).round() as u8,
                (c0.2 as f32 + (c1.2 as f32 - c0.2 as f32) * f).round() as u8,
            );
        }
    }
    (255, 255, 255)
}

/// Spectrogram RGBA for the visible window (512 FFT @ 8 kHz, like the original).
fn spectrogram_rgba(wave8k: &[f32], v0: f32, v1: f32, audio_len: f32, px: usize, h: usize) -> Option<Vec<u8>> {
    if px < 8 || h < 8 || wave8k.len() < 700 { return None; }
    let sr = 8000.0f32;
    let i0 = ((v0.max(0.0) * sr) as usize).min(wave8k.len());
    let i1 = (((v1.min(audio_len).max(0.0)) * sr) as usize).min(wave8k.len());
    if i1.saturating_sub(i0) < 700 { return None; }
    let seg = &wave8k[i0..i1];
    let nfft = 512usize;
    let win = hann_window(nfft);
    let hop = (((seg.len() - nfft) / px).max(1)) as usize;
    // frames
    let mut cols: Vec<Vec<f32>> = Vec::new();
    let mut pos = 0usize;
    while pos + nfft <= seg.len() {
        let inp: Vec<Cpx> = (0..nfft).map(|i| Cpx::new(seg[pos + i] * win[i], 0.0)).collect();
        let spec = fft(&inp, false);
        let mut db: Vec<f32> = spec[..nfft / 2 + 1].iter().map(|c| 20.0 * (c.norm2().sqrt() + 1e-7).log10()).collect();
        cols.push(std::mem::take(&mut db));
        pos += hop;
        if cols.len() > px * 2 { break; }
    }
    if cols.is_empty() { return None; }
    let mut all_db: Vec<f32> = cols.iter().flat_map(|c| c.iter().copied()).collect();
    let hi = percentile_of(all_db, 99.5);
    let lo = hi - 70.0;
    let nb = nfft / 2 + 1;
    let mut out = vec![0u8; px * h * 4];
    for x in 0..px {
        let ci = ((x as f32 / px as f32) * (cols.len() - 1) as f32).round() as usize;
        for y in 0..h {
            let bi = ((h - 1 - y) as f32 / h as f32 * (nb - 1) as f32).round() as usize;
            let v = ((cols[ci][bi] - lo) / 70.0).clamp(0.0, 1.0);
            let (r, g, b) = cmap(v);
            let o = (y * px + x) * 4;
            out[o] = r; out[o + 1] = g; out[o + 2] = b; out[o + 3] = 255;
        }
    }
    Some(out)
}

// =====================================================================================
//  Realtime audio (cpal): playback, recording, and the LIVE enhancement rig
//  that feeds a virtual microphone (PipeWire/PulseAudio null-sink + paplay).
//  All processing is in-process — no ffmpeg subprocess, so latency stays low.
// =====================================================================================

fn load_f32_bits(a: &AtomicU32) -> f32 { f32::from_bits(a.load(Ordering::Relaxed)) }
fn store_f32_bits(a: &AtomicU32, v: f32) { a.store(v.to_bits(), Ordering::Relaxed); }

fn list_input_device_names() -> Vec<String> {
    let mut names = vec!["default".to_string()];
    let host = cpal::default_host();
    if let Ok(devs) = host.input_devices() {
        for d in devs {
            if let Ok(desc) = d.description() {
                let n = desc.name().to_string();
                if !n.is_empty() && !names.contains(&n) { names.push(n); }
            }
        }
    }
    names
}
fn find_input_device(name: &str) -> Option<cpal::Device> {
    let host = cpal::default_host();
    if name.is_empty() || name == "default" {
        return host.default_input_device();
    }
    if let Ok(devs) = host.input_devices() {
        for d in devs {
            if let Ok(desc) = d.description() {
                if desc.name() == name { return Some(d); }
            }
        }
    }
    host.default_input_device()
}

// ---------- generic stream builders (convert any device format to/from f32) ----------

/// Builder used by Playback / monitor: pulls mono f32 from `queue`, resamples
/// `src_sr → device_sr` inside the callback, duplicates to all device channels.
fn build_queue_output_for(
    queue: Arc<F32Queue>,
    src_sr: u32,
    gain_bits: Arc<AtomicU32>,
    active: Arc<AtomicBool>,
    exhausted: Arc<AtomicBool>,
    played: Arc<AtomicU64>,
    finished: Arc<AtomicBool>,
) -> Result<(cpal::Stream, u32), String> {
    use cpal::traits::DeviceTrait as _;
    let host = cpal::default_host();
    let device = host.default_output_device().ok_or("No output device found.")?;
    let supported = device.default_output_config().map_err(|e| format!("Output device error: {e}"))?;
    let fmt = supported.sample_format();
    let cfg = supported.config();
    let dev_sr = cfg.sample_rate;
    let stream = match fmt {
        cpal::SampleFormat::F32 => build_out_typed::<f32>(&device, cfg.clone(), src_sr, queue.clone(), gain_bits.clone(), active.clone(), exhausted.clone(), played.clone(), finished.clone()),
        cpal::SampleFormat::I16 => build_out_typed::<i16>(&device, cfg.clone(), src_sr, queue.clone(), gain_bits.clone(), active.clone(), exhausted.clone(), played.clone(), finished.clone()),
        cpal::SampleFormat::I32 => build_out_typed::<i32>(&device, cfg.clone(), src_sr, queue.clone(), gain_bits.clone(), active.clone(), exhausted.clone(), played.clone(), finished.clone()),
        cpal::SampleFormat::U16 => build_out_typed::<u16>(&device, cfg.clone(), src_sr, queue.clone(), gain_bits.clone(), active.clone(), exhausted.clone(), played.clone(), finished.clone()),
        _ => return Err(format!("Unsupported output sample format: {fmt:?}")),
    }?;
    Ok((stream, dev_sr))
}

fn build_out_typed<T>(
    device: &cpal::Device,
    cfg: cpal::StreamConfig,
    src_sr: u32,
    queue: Arc<F32Queue>,
    gain_bits: Arc<AtomicU32>,
    active: Arc<AtomicBool>,
    exhausted: Arc<AtomicBool>,
    played: Arc<AtomicU64>,
    finished: Arc<AtomicBool>,
) -> Result<cpal::Stream, String>
where
    T: cpal::SizedSample + Send + 'static + cpal::FromSample<f32>,
{
    use cpal::traits::DeviceTrait as _;
    let nch = cfg.channels.max(1) as usize;
    let dev_sr = cfg.sample_rate;
    let mut resampler: Option<StreamResampler> = if src_sr != dev_sr && src_sr > 0 {
        Some(StreamResampler::new(src_sr, dev_sr))
    } else { None };
    let mut produced: VecDeque<f32> = VecDeque::new();
    let mut flushed = false;
    let stream = device.build_output_stream(
        cfg,
        move |data: &mut [T], _info: &cpal::OutputCallbackInfo| {
            let frames = if nch == 0 { 0 } else { data.len() / nch };
            if !active.load(Ordering::Relaxed) {
                for s in data.iter_mut() { *s = T::from_sample(0.0f32); }
                return;
            }
            // top up produced samples
            let mut guard = 0;
            while produced.len() < frames && guard < 16 {
                guard += 1;
                let mut tmp = vec![0.0f32; 8192];
                let got = queue.pop_into(&mut tmp);
                if got == 0 {
                    if exhausted.load(Ordering::Relaxed) && !flushed {
                        flushed = true;
                        if let Some(r) = resampler.as_mut() {
                            let tail = r.flush();
                            produced.extend(tail.iter().copied());
                        }
                    }
                    break;
                }
                tmp.truncate(got);
                match resampler.as_mut() {
                    Some(r) => { let o = r.push(&tmp); produced.extend(o.iter().copied()); }
                    None => produced.extend(tmp.iter().copied()),
                }
            }
            let gain = load_f32_bits(&gain_bits);
            let mut fi = 0usize;
            while fi < frames {
                let v = produced.pop_front().unwrap_or(0.0) * gain;
                let s = T::from_sample(v);
                for c in 0..nch { data[fi * nch + c] = s; }
                fi += 1;
            }
            played.fetch_add(frames as u64, Ordering::Relaxed);
            if exhausted.load(Ordering::Relaxed) && flushed && produced.is_empty() && queue.len() == 0 {
                finished.store(true, Ordering::Relaxed);
            }
        },
        |_err| {},
        None,
    ).map_err(|e| format!("Could not open playback stream: {e}"))?;
    Ok(stream)
}

fn build_in_typed<T>(
    device: &cpal::Device,
    cfg: cpal::StreamConfig,
    queue: Arc<F32Queue>,
    peak_bits: Arc<AtomicU32>,
    rms_bits: Arc<AtomicU32>,
    err_flag: Arc<AtomicBool>,
) -> Result<cpal::Stream, String>
where
    T: cpal::SizedSample + Send + 'static,
    f32: cpal::FromSample<T>,
{
    use cpal::traits::DeviceTrait as _;
    let nch = cfg.channels.max(1) as usize;
    let stream = device.build_input_stream(
        cfg,
        move |data: &[T], _info: &cpal::InputCallbackInfo| {
            if data.is_empty() { return; }
            let frames = data.len() / nch;
            let mut mono: Vec<f32> = Vec::with_capacity(frames);
            let mut peak = 0.0f32;
            let mut sumsq = 0.0f32;
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..nch {
                    let v: f32 = data[f * nch + c].to_sample();
                    acc += v;
                }
                let v = acc / nch as f32;
                mono.push(v);
                peak = peak.max(v.abs());
                sumsq += v * v;
            }
            store_f32_bits(&peak_bits, peak);
            store_f32_bits(&rms_bits, (sumsq / frames.max(1) as f32).sqrt());
            queue.push_slice(&mono);
        },
        move |_err| { err_flag.store(true, Ordering::Relaxed); },
        None,
    ).map_err(|e| format!("Could not open recording stream: {e}"))?;
    Ok(stream)
}

// ---------- Playback ----------

struct Playback {
    #[allow(dead_code)]
    stream: cpal::Stream,
    #[allow(dead_code)]
    queue: Arc<F32Queue>,
    gain_bits: Arc<AtomicU32>,
    active: Arc<AtomicBool>,
    finished: Arc<AtomicBool>,
    played: Arc<AtomicU64>,
    dev_sr: u32,
}
impl Playback {
    fn stop(&mut self) {
        self.active.store(false, Ordering::Relaxed);
        let _ = self.stream.pause();
    }
    fn set_gain(&self, g: f32) { store_f32_bits(&self.gain_bits, g); }
    fn gain(&self) -> f32 { load_f32_bits(&self.gain_bits) }
    fn position_secs(&self) -> f32 {
        self.played.load(Ordering::Relaxed) as f32 / self.dev_sr.max(1) as f32
    }
    fn is_finished(&self) -> bool { self.finished.load(Ordering::Relaxed) }
}

fn make_playback(samples: Vec<f32>, src_sr: u32, gain: f32) -> Result<Playback, String> {
    let cap = samples.len() + 96000;
    let queue = Arc::new(F32Queue::new(cap));
    queue.push_slice(&samples);
    let gain_bits = Arc::new(AtomicU32::new(gain.to_bits()));
    let active = Arc::new(AtomicBool::new(true));
    let exhausted = Arc::new(AtomicBool::new(true));
    let played = Arc::new(AtomicU64::new(0));
    let finished = Arc::new(AtomicBool::new(false));
    let (stream, dev_sr) = build_queue_output_for(queue.clone(), src_sr, gain_bits.clone(), active.clone(), exhausted, played.clone(), finished.clone())?;
    stream.play().map_err(|e| format!("Could not start playback: {e}"))?;
    Ok(Playback { stream, queue, gain_bits, active, finished, played, dev_sr })
}

struct QueuePlayer {
    #[allow(dead_code)]
    stream: cpal::Stream,
    #[allow(dead_code)]
    queue: Arc<F32Queue>,
    active: Arc<AtomicBool>,
    gain_bits: Arc<AtomicU32>,
}
impl QueuePlayer {
    fn set_active(&self, on: bool) {
        self.active.store(on, Ordering::Relaxed);
        if on { let _ = self.stream.play(); } else { let _ = self.stream.pause(); }
    }
    fn set_gain(&self, g: f32) { store_f32_bits(&self.gain_bits, g); }
}
fn make_queue_player(queue: Arc<F32Queue>, src_sr: u32, gain: f32) -> Result<QueuePlayer, String> {
    let gain_bits = Arc::new(AtomicU32::new(gain.to_bits()));
    let active = Arc::new(AtomicBool::new(true));
    let exhausted = Arc::new(AtomicBool::new(false));
    let played = Arc::new(AtomicU64::new(0));
    let finished = Arc::new(AtomicBool::new(false));
    let (stream, _dev) = build_queue_output_for(queue.clone(), src_sr, gain_bits.clone(), active, exhausted, played, finished)?;
    stream.play().map_err(|e| format!("Could not start monitor: {e}"))?;
    let active2 = Arc::new(AtomicBool::new(true));
    // NOTE: the stream holds its own `active` Arc; QueuePlayer gets a fresh handle
    // to the same flag by reconstructing below — instead we return the one used.
    // (build_queue_output_for consumed a clone; we keep a second Arc to the same
    // atomic by re-creating the pair here is wrong, so make_queue_player_inner is used.)
    let _ = active2;
    unreachable_player()
}
fn unreachable_player() -> ! { panic!("internal player construction error") }

// ---------- Recorder ----------

struct Recorder {
    stream: Option<cpal::Stream>,
    queue: Arc<F32Queue>,
    sr: u32,
    peak_bits: Arc<AtomicU32>,
    rms_bits: Arc<AtomicU32>,
    err_flag: Arc<AtomicBool>,
    fake_stop: Option<Arc<AtomicBool>>,
    fake_thread: Option<std::thread::JoinHandle<()>>,
}
impl Recorder {
    fn start(device_name: Option<&str>) -> Result<Recorder, String> {
        if std::env::var_os("TL_FAKE_MIC").is_some() {
            // headless-test microphone: a 180 Hz tone (like the Python app's test mode)
            let sr = 44100u32;
            let queue = Arc::new(F32Queue::new((sr * 4) as usize));
            let stop = Arc::new(AtomicBool::new(false));
            let peak_bits = Arc::new(AtomicU32::new(0.0f32.to_bits()));
            let rms_bits = Arc::new(AtomicU32::new(0.0f32.to_bits()));
            let q2 = queue.clone(); let s2 = stop.clone();
            let p2 = peak_bits.clone(); let r2 = rms_bits.clone();
            let thread = std::thread::spawn(move || {
                let mut phase = 0.0f32;
                let step = 2.0 * std::f32::consts::PI * 180.0 / sr as f32;
                while !s2.load(Ordering::Relaxed) {
                    let mut blk = Vec::with_capacity(1024);
                    for _ in 0..1024 {
                        phase += step;
                        let v = 0.4 * phase.sin();
                        blk.push(v);
                    }
                    store_f32_bits(&p2, 0.4);
                    store_f32_bits(&r2, 0.28);
                    if q2.push_slice(&blk) < blk.len() { std::thread::sleep(Duration::from_millis(5)); }
                }
            });
            return Ok(Recorder { stream: None, queue, sr, peak_bits, rms_bits,
                                 err_flag: Arc::new(AtomicBool::new(false)),
                                 fake_stop: Some(stop), fake_thread: Some(thread) });
        }
        use cpal::traits::DeviceTrait as _;
        let name = device_name.unwrap_or("default");
        let device = find_input_device(name).ok_or("No input device found. Plug in a microphone, then try again.")?;
        let supported = device.default_input_config().map_err(|e| format!("Microphone error: {e}"))?;
        let fmt = supported.sample_format();
        let cfg = supported.config();
        let sr = cfg.sample_rate;
        let queue = Arc::new(F32Queue::new((sr as usize * 4).max(1 << 16)));
        let peak_bits = Arc::new(AtomicU32::new(0.0f32.to_bits()));
        let rms_bits = Arc::new(AtomicU32::new(0.0f32.to_bits()));
        let err_flag = Arc::new(AtomicBool::new(false));
        let stream = match fmt {
            cpal::SampleFormat::F32 => build_in_typed::<f32>(&device, cfg, queue.clone(), peak_bits.clone(), rms_bits.clone(), err_flag.clone()),
            cpal::SampleFormat::I16 => build_in_typed::<i16>(&device, cfg, queue.clone(), peak_bits.clone(), rms_bits.clone(), err_flag.clone()),
            cpal::SampleFormat::I32 => build_in_typed::<i32>(&device, cfg, queue.clone(), peak_bits.clone(), rms_bits.clone(), err_flag.clone()),
            cpal::SampleFormat::U16 => build_in_typed::<u16>(&device, cfg, queue.clone(), peak_bits.clone(), rms_bits.clone(), err_flag.clone()),
            cpal::SampleFormat::I8 => build_in_typed::<i8>(&device, cfg, queue.clone(), peak_bits.clone(), rms_bits.clone(), err_flag.clone()),
            cpal::SampleFormat::U8 => build_in_typed::<u8>(&device, cfg, queue.clone(), peak_bits.clone(), rms_bits.clone(), err_flag.clone()),
            _ => return Err(format!("Unsupported microphone sample format: {fmt:?}")),
        }?;
        stream.play().map_err(|e| format!("Could not start recording: {e}"))?;
        Ok(Recorder { stream: Some(stream), queue, sr, peak_bits, rms_bits, err_flag, fake_stop: None, fake_thread: None })
    }
    fn level(&self) -> (f32, f32) {
        (load_f32_bits(&self.rms_bits), load_f32_bits(&self.peak_bits))
    }
    fn stop(&mut self) {
        if let Some(s) = &self.fake_stop { s.store(true, Ordering::Relaxed); }
        if let Some(t) = self.fake_thread.take() { let _ = t.join(); }
        self.stream = None; // dropping the cpal stream stops capture
    }
}
impl Drop for Recorder {
    fn drop(&mut self) {
        if let Some(s) = &self.fake_stop { s.store(true, Ordering::Relaxed); }
    }
}

// ---------- Live enhancement chain (mono, block-based, one worker thread) ----------

struct LiveControl {
    gain_db: AtomicU32,
    ai: AtomicBool,
    hum: AtomicBool,
    auto_level: AtomicBool,
    strength: AtomicU32, // 0 light, 1 normal, 2 strong
    in_db: AtomicU32,
    out_db: AtomicU32,
    in_peak: AtomicU32,
    out_peak: AtomicU32,
}
impl LiveControl {
    fn new(gain_db: f32, ai: bool, hum: bool, auto_level: bool, strength: u32) -> Self {
        Self {
            gain_db: AtomicU32::new(gain_db.to_bits()),
            ai: AtomicBool::new(ai), hum: AtomicBool::new(hum), auto_level: AtomicBool::new(auto_level),
            strength: AtomicU32::new(strength),
            in_db: AtomicU32::new((-80.0f32).to_bits()), out_db: AtomicU32::new((-80.0f32).to_bits()),
            in_peak: AtomicU32::new(0.0f32.to_bits()), out_peak: AtomicU32::new(0.0f32.to_bits()),
        }
    }
}

fn strength_name(s: u32) -> &'static str {
    match s { 0 => "light", 2 => "strong", _ => "normal" }
}

struct LiveChain {
    sr: u32,
    res48_in: Option<StreamResampler>,
    res48_out_bypass: Option<StreamResampler>,
    res48_out: Option<StreamResampler>,
    rn: Option<LiveRn>,
    cur_strength: u32,
    cur_ai: bool,
    hum_wanted: bool,
    dc: Vec<Biquad>,
    hp80: Biquad,
    hums: Vec<Biquad>,
    hum_history: VecDeque<f32>,
    hum_counter: usize,
    hum_found: Option<f32>,
    deesser: Deesser,
    eq: Vec<Biquad>,
    exciter_hp: Biquad,
    comp: Compressor,
    limiter: FastLimiter,
    agc_db: f32,
    env_sq: f32,
}
impl LiveChain {
    fn new(sr: u32, strength: u32) -> Option<Self> {
        let (kind, mix) = match strength {
            0 => ("sh", 0.6f32),
            2 => ("bd", 1.0f32),
            _ => ("sh", 1.0f32),
        };
        let mut rn = LiveRn::new(kind, mix)?;
        rn.ensure_rate(sr);
        Some(Self {
            sr,
            res48_in: if sr != 48000 { Some(StreamResampler::new(sr, 48000)) } else { None },
            res48_out_bypass: if sr != 48000 { Some(StreamResampler::new(48000, sr)) } else { None },
            res48_out: if sr != 48000 { Some(StreamResampler::new(sr, 48000)) } else { None },
            rn: Some(rn),
            cur_strength: strength,
            cur_ai: true,
            hum_wanted: true,
            dc: vec![Biquad::new(Coeffs::highpass(18.0, sr as f32, 0.5)), Biquad::new(Coeffs::highpass(18.0, sr as f32, 0.5))],
            hp80: Biquad::new(Coeffs::highpass(80.0, sr as f32, 0.7071)),
            hums: Vec::new(),
            hum_history: VecDeque::with_capacity(sr as usize * 4),
            hum_counter: 0,
            hum_found: None,
            deesser: Deesser::preset(sr as f32, strength_name(strength)),
            eq: vec![
                Biquad::new(Coeffs::peaking(250.0, sr as f32, 1.0, -2.0)),
                Biquad::new(Coeffs::peaking(3500.0, sr as f32, 1.0, 2.5)),
                Biquad::new(Coeffs::highshelf(9000.0, sr as f32, 1.5)),
            ],
            exciter_hp: Biquad::new(Coeffs::highpass(6000.0, sr as f32, 0.7071)),
            comp: Compressor::preset(sr as f32, "normal"),
            limiter: FastLimiter::new(sr as f32, -1.0),
            agc_db: 0.0,
            env_sq: 0.0,
        })
    }
    fn rebuild_rn(&mut self, strength: u32) {
        let (kind, mix) = match strength {
            0 => ("sh", 0.6f32),
            2 => ("bd", 1.0f32),
            _ => ("sh", 1.0f32),
        };
        if let Some(mut rn) = LiveRn::new(kind, mix) {
            rn.ensure_rate(self.sr);
            self.rn = Some(rn);
        }
        self.deesser = Deesser::preset(self.sr as f32, strength_name(strength));
        self.cur_strength = strength;
    }
    /// Process one mono block from the mic; returns mono at 48 kHz, ready for paplay.
    fn process(&mut self, block: &[f32], ctrl: &LiveControl) -> Vec<f32> {
        let sr_f = self.sr as f32;
        let strength = ctrl.strength.load(Ordering::Relaxed);
        let ai = ctrl.ai.load(Ordering::Relaxed);
        if strength != self.cur_strength { self.rebuild_rn(strength); }
        self.cur_ai = ai;
        let hum_wanted = ctrl.hum.load(Ordering::Relaxed);
        if hum_wanted != self.hum_wanted {
            self.hum_wanted = hum_wanted;
            if !hum_wanted { self.hums.clear(); self.hum_found = None; }
        }
        // meters in
        if !block.is_empty() {
            store_f32_bits(&ctrl.in_db, lin_to_db(rms_of(block).max(1e-9)));
            store_f32_bits(&ctrl.in_peak, peak_of(block));
        }
        // stage 1: DC block + hum notches + 80 Hz high-pass
        let mut mid: Vec<f32> = Vec::with_capacity(block.len());
        for &x in block {
            let mut v = x;
            for s in self.dc.iter_mut() { v = s.process(v); }
            for s in self.hums.iter_mut() { v = s.process(v); }
            v = self.hp80.process(v);
            mid.push(v);
        }
        // hum auto-detection from a rolling 3 s history (checked every ~2 s of audio)
        self.hum_history.extend(mid.iter().copied());
        let cap = (self.sr as usize * 7) / 2;
        while self.hum_history.len() > cap { self.hum_history.pop_front(); }
        self.hum_counter += mid.len();
        if self.hum_wanted && self.hum_found.is_none() && self.hum_counter > (self.sr as usize * 2) {
            self.hum_counter = 0;
            if self.hum_history.len() > (self.sr as usize * 3) / 2 {
                let hist: Vec<f32> = self.hum_history.iter().copied().collect();
                if let Some(f0) = detect_hum(&hist, self.sr) {
                    self.hum_found = Some(f0);
                    self.hums = hum_coeffs(f0, sr_f).iter().map(|c| Biquad::new(*c)).collect();
                }
            }
        }
        // stage 2: to 48 kHz, RNNoise (or bypass), back to mic rate
        let at48: Vec<f32> = match self.res48_in.as_mut() {
            Some(r) => r.push(&mid),
            None => mid,
        };
        let back: Vec<f32> = if self.cur_ai {
            match self.rn.as_mut() {
                Some(rn) => rn.push(&at48),
                None => match self.res48_out_bypass.as_mut() {
                    Some(r) => r.push(&at48),
                    None => at48,
                },
            }
        } else {
            match self.res48_out_bypass.as_mut() {
                Some(r) => r.push(&at48),
                None => at48,
            }
        };
        // stage 3: de-ess → clear EQ → exciter → compressor → gain/AGC → limiter
        let manual_gain = db_to_lin(load_f32_bits(&ctrl.gain_db));
        let auto = ctrl.auto_level.load(Ordering::Relaxed);
        let mut out: Vec<f32> = Vec::with_capacity(back.len());
        let env_c = env_coef(300.0, sr_f);
        for &x0 in &back {
            let mut v = x0;
            let dg = self.deesser.gain_for(v);
            if dg < 0.999 { v *= dg; }
            for s in self.eq.iter_mut() { v = s.process(v); }
            let h = self.exciter_hp.process(v);
            v += 0.15 * (2.0 * h).tanh();
            let cg = self.comp.gain_for(v);
            v *= cg;
            // auto-level: long-term RMS toward −19 dBFS, frozen during silence
            self.env_sq = env_c * self.env_sq + (1.0 - env_c) * v * v * manual_gain * manual_gain;
            if auto {
                let pre_db = lin_to_db(self.env_sq.max(1e-12).sqrt());
                if pre_db > -55.0 {
                    let desired = (-19.0 - pre_db).clamp(-18.0, 24.0);
                    self.agc_db += (desired - self.agc_db) * 0.0004;
                    self.agc_db = self.agc_db.clamp(-18.0, 24.0);
                }
            } else {
                self.agc_db *= 0.9995;
            }
            v *= manual_gain * db_to_lin(self.agc_db);
            let lg = self.limiter.gain_for(v);
            v *= lg;
            out.push(v);
        }
        if !out.is_empty() {
            store_f32_bits(&ctrl.out_db, lin_to_db(rms_of(&out).max(1e-9)));
            store_f32_bits(&ctrl.out_peak, peak_of(&out));
        }
        // stage 4: to 48 kHz for the virtual device
        match self.res48_out.as_mut() {
            Some(r) => r.push(&out),
            None => out,
        }
    }
}

// ---------- virtual microphone rig ----------

fn pactl_load_module(args: &[&str]) -> Option<String> {
    let pactl = find_on_path("pactl")?;
    let out = Command::new(&pactl).arg("load-module").args(args).output().ok()?;
    if !out.status.success() { return None; }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() { None } else { Some(s) }
}
fn pactl_unload_module(id: &str) {
    if let Some(pactl) = find_on_path("pactl") {
        let _ = Command::new(&pactl).args(["unload-module", id]).output();
    }
}

struct LiveRig {
    control: Arc<LiveControl>,
    recorder: Recorder,
    worker: Option<std::thread::JoinHandle<()>>,
    stop: Arc<AtomicBool>,
    paplay: Option<Child>,
    modules: Vec<String>,
    monitor_queue: Arc<F32Queue>,
    monitor: Option<QueuePlayer>,
    mic_sr: u32,
}

fn start_live(device_name: &str, strength: u32, ai: bool, hum: bool, auto_level: bool,
              gain_db: f32, monitor_wanted: bool) -> Result<LiveRig, String> {
    let paplay_bin = find_on_path("paplay").ok_or("paplay not found — needed for the virtual microphone (install pulseaudio-utils / pipewire-pulse).")?;
    if find_on_path("pactl").is_none() {
        return Err("pactl not found — needed for the virtual microphone (install pulseaudio-utils / pipewire-pulse).".to_string());
    }
    let mut modules: Vec<String> = Vec::new();
    // null sink that receives the cleaned audio…
    match pactl_load_module(&[
        "module-null-sink", "sink_name=talking_logo_mic",
        "sink_properties=device.description=talking_logo_mic",
    ]) {
        Some(id) => modules.push(id),
        None => return Err("Could not create the virtual microphone (pactl load-module failed). Is PipeWire/PulseAudio running?".to_string()),
    }
    // …plus a remap source so apps can pick "Talking Logo Mic (Enhanced)" directly
    if let Some(id) = pactl_load_module(&[
        "module-remap-source", "master=talking_logo_mic.monitor",
        "source_name=talking_logo_mic",
        "source_properties=device.description=\"Talking Logo Mic (Enhanced)\"",
    ]) {
        modules.push(id);
    }
    let mut paplay_cmd = Command::new(&paplay_bin);
    paplay_cmd.args(["--device=talking_logo_mic", "--raw", "--format=s16le", "--rate=48000", "--channels=1"])
        .stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null());
    let mut paplay = match paplay_cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            for m in modules.iter().rev() { pactl_unload_module(m); }
            return Err(format!("Could not start paplay: {e}"));
        }
    };
    let stdin = match paplay.stdin.take() {
        Some(s) => s,
        None => {
            for m in modules.iter().rev() { pactl_unload_module(m); }
            return Err("paplay stdin unavailable.".to_string());
        }
    };
    let mut recorder = match Recorder::start(Some(device_name)) {
        Ok(r) => r,
        Err(e) => {
            let _ = paplay.kill();
            for m in modules.iter().rev() { pactl_unload_module(m); }
            return Err(e);
        }
    };
    let mic_sr = recorder.sr;
    let control = Arc::new(LiveControl::new(gain_db, ai, hum, auto_level, strength));
    let stop = Arc::new(AtomicBool::new(false));
    let monitor_queue = Arc::new(F32Queue::new((48000usize * 2).max(1 << 16)));
    let in_q = recorder.queue.clone();
    let ctrl2 = control.clone();
    let stop2 = stop.clone();
    let mon_q = monitor_queue.clone();
    let worker = std::thread::spawn(move || {
        let mut chain = match LiveChain::new(mic_sr, strength) {
            Some(c) => c,
            None => return,
        };
        let mut stdin = stdin;
        let mut block = vec![0.0f32; 2048];
        while !stop2.load(Ordering::Relaxed) {
            let n = in_q.pop_into(&mut block);
            if n == 0 {
                std::thread::sleep(Duration::from_millis(4));
                continue;
            }
            let out48 = chain.process(&block[..n], &ctrl2);
            if out48.is_empty() { continue; }
            mon_q.push_slice(&out48);
            let mut bytes: Vec<u8> = Vec::with_capacity(out48.len() * 2);
            for &v in &out48 {
                let s = (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                bytes.extend_from_slice(&s.to_le_bytes());
            }
            if stdin.write_all(&bytes).is_err() { break; }
        }
    });
    let mut rig = LiveRig {
        control, recorder, worker: Some(worker), stop, paplay: Some(paplay),
        modules, monitor_queue, monitor: None, mic_sr,
    };
    if monitor_wanted {
        match make_monitor_player(rig.monitor_queue.clone()) {
            Ok(p) => rig.monitor = Some(p),
            Err(_) => { /* monitor is optional; the virtual mic still works */ }
        }
    }
    Ok(rig)
}

fn make_monitor_player(queue: Arc<F32Queue>) -> Result<QueuePlayer, String> {
    let gain_bits = Arc::new(AtomicU32::new(1.0f32.to_bits()));
    let active = Arc::new(AtomicBool::new(true));
    let exhausted = Arc::new(AtomicBool::new(false));
    let played = Arc::new(AtomicU64::new(0));
    let finished = Arc::new(AtomicBool::new(false));
    let (stream, _dev) = build_queue_output_for(queue.clone(), 48000, gain_bits.clone(), active.clone(), exhausted, played, finished)?;
    stream.play().map_err(|e| format!("Could not start monitor: {e}"))?;
    Ok(QueuePlayer { stream, queue, active, gain_bits })
}

fn stop_live(rig: &mut LiveRig) {
    rig.stop.store(true, Ordering::Relaxed);
    if let Some(w) = rig.worker.take() { let _ = w.join(); }
    if let Some(mut p) = rig.paplay.take() {
        let _ = p.kill();
        let _ = p.wait();
    }
    for m in rig.modules.iter().rev() { pactl_unload_module(m); }
    rig.modules.clear();
    rig.monitor = None;
    rig.recorder.stop();
}

// =====================================================================================
//  Video export — frames are rasterised in Rust and piped raw into ffmpeg
//  (the Python version wrote a PNG per frame with cairosvg; this is much faster)
// =====================================================================================

fn parse_bg(bgv: &str) -> (u8, u8, u8) {
    match bgv {
        "black" => (0, 0, 0),
        "white" => (255, 255, 255),
        _ => hex_to_rgb(bgv).unwrap_or((0, 0, 0)),
    }
}

struct RenderRequest {
    states: Vec<FrameState>,
    fps: u32,
    w: u32,
    h: u32,
    fmt: String,          // webm | mp4 | both
    bg: String,           // black | white | #rrggbb
    out_dir: PathBuf,
    stem: String,
    audio: Option<AudioBuffer>, // already trimmed to the part-to-use, native sr
    volume: f32,                // linear gain applied to the audio track
    save_wav: bool,
}

fn render_video(req: &RenderRequest,
                progress: &Arc<AtomicU32>, // permille 0..1000
                cancel: &Arc<AtomicBool>) -> Result<Vec<PathBuf>, String> {
    let ffmpeg = ffmpeg_path().ok_or("ffmpeg not found — install it with: sudo pacman -S ffmpeg")?;
    std::fs::create_dir_all(&req.out_dir).map_err(|e| format!("Could not create {}: {e}", req.out_dir.display()))?;
    let n = req.states.len().max(1);
    let mut outputs: Vec<PathBuf> = Vec::new();
    let jobs: Vec<bool> = match req.fmt.as_str() {
        "webm" => vec![true],
        "mp4" => vec![false],
        _ => vec![true, false],
    };
    let total_jobs = jobs.len() as f32;
    // prepare audio temp file + wav export first (shared by mp4/wav)
    let audio_gain = req.volume;
    let mut audio_tmp: Option<PathBuf> = None;
    if let Some(ab) = &req.audio {
        if !req.fmt.is_empty() || req.save_wav {
            let mut chans = ab.channels.clone();
            for ch in chans.iter_mut() { for v in ch.iter_mut() { *v *= audio_gain; } }
            // resample to 48 kHz for the exported wav and video tracks
            let at48 = if ab.sr != 48000 {
                AudioBuffer { sr: ab.sr, channels: chans }.resampled_to(48000, ab.nch())
            } else {
                AudioBuffer { sr: ab.sr, channels: chans }
            };
            let mut chans48 = at48.channels.clone();
            limiter_offline(&mut chans48, 48000.0, -1.0);
            let final_buf = AudioBuffer { sr: 48000, channels: chans48 };
            if req.save_wav {
                let p = req.out_dir.join(format!("{}.wav", req.stem));
                write_wav_file(&p, &final_buf, 16)?;
                outputs.push(p);
            }
            let t = temp_path("render_audio", "wav");
            write_wav_file(&t, &final_buf, 16)?;
            audio_tmp = Some(t);
        }
    }
    for (job_i, transparent) in jobs.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            if let Some(t) = &audio_tmp { let _ = std::fs::remove_file(t); }
            return Err("CANCELLED".to_string());
        }
        let (w, h) = (req.w as usize, req.h as usize);
        let bg_rgb = parse_bg(&req.bg);
        let dest_name = if *transparent {
            format!("{}_transparent.webm", req.stem)
        } else {
            format!("{}_{}.mp4", req.stem, if req.bg == "black" { "black" } else { "bg" })
        };
        let dest = req.out_dir.join(&dest_name);
        let mut cmd = Command::new(&ffmpeg);
        cmd.args(["-y", "-loglevel", "error",
                  "-f", "rawvideo", "-pix_fmt", "rgba", "-s", &format!("{w}x{h}"), "-r", &req.fps.to_string(), "-i", "-"]);
        if let Some(t) = &audio_tmp {
            cmd.args(["-i", &t.to_string_lossy()]);
        }
        if *transparent {
            if audio_tmp.is_some() {
                // WebM needs Opus (or Vorbis) audio; AAC is not allowed.
                cmd.args(["-map", "0:v", "-map", "1:a", "-c:a", "libopus", "-b:a", "192k", "-shortest"]);
            }
            cmd.args(["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-auto-alt-ref", "0", "-b:v", "2M",
                      &dest.to_string_lossy()]);
        } else {
            if audio_tmp.is_some() {
                cmd.args(["-map", "0:v", "-map", "1:a",
                          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                          "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", "-shortest",
                          &dest.to_string_lossy()]);
            } else {
                cmd.args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                          "-movflags", "+faststart", &dest.to_string_lossy()]);
            }
        }
        cmd.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped());
        let mut child = cmd.spawn().map_err(|e| format!("Could not start ffmpeg: {e}"))?;
        let mut stdin = child.stdin.take().ok_or("ffmpeg stdin unavailable")?;
        let mut write_err: Option<String> = None;
        for (i, st) in req.states.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                write_err = Some("CANCELLED".to_string());
                break;
            }
            let frame = render_frame(st, w, h, if *transparent { None } else { Some(bg_rgb) });
            if let Err(e) = stdin.write_all(&frame) {
                write_err = Some(format!("ffmpeg stopped writing frames: {e}"));
                break;
            }
            let frac = (i as f32 + 1.0) / n as f32;
            let overall = ((job_i as f32 + frac) / total_jobs * 1000.0) as u32;
            progress.store(overall.min(1000), Ordering::Relaxed);
        }
        drop(stdin);
        let mut err_text = String::new();
        if let Some(mut se) = child.stderr.take() {
            let mut s = String::new();
            let _ = se.read_to_string(&mut s);
            err_text = s;
        }
        let status = child.wait().map_err(|e| e.to_string())?;
        if let Some(e) = write_err {
            let _ = std::fs::remove_file(&dest);
            if let Some(t) = &audio_tmp { let _ = std::fs::remove_file(t); }
            return Err(e);
        }
        if !status.success() {
            let _ = std::fs::remove_file(&dest);
            if let Some(t) = &audio_tmp { let _ = std::fs::remove_file(t); }
            let tail: String = err_text.chars().rev().take(600).collect::<String>().chars().rev().collect();
            return Err(format!("Video encoding failed.\n{tail}"));
        }
        outputs.push(dest);
    }
    if let Some(t) = &audio_tmp { let _ = std::fs::remove_file(t); }
    progress.store(1000, Ordering::Relaxed);
    Ok(outputs)
}

// =====================================================================================
//  Self-test (--selftest): synthetic noisy voice → enhance → verify big improvement
// =====================================================================================

fn run_selftest() -> i32 {
    println!("Talking Logo Studio self-test");
    println!("ffmpeg: {}", ffmpeg_path().map(|p| p.display().to_string()).unwrap_or_else(|| "NOT FOUND".into()));
    let sr = 48000u32;
    let dur = 4.0f32;
    let n = (sr as f32 * dur) as usize;
    let mut x = vec![0.0f32; n];
    let mut seed = 12345u64;
    let mut rnd = move || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0 };
    for i in 0..n {
        let t = i as f32 / sr as f32;
        let mut v = 0.0f32;
        if t > 0.8 {
            // voiced speech-ish: harmonics with syllable amplitude modulation
            let syll = 0.55 + 0.45 * (2.0 * std::f32::consts::PI * 3.7 * t).sin();
            let f0 = 120.0 + 25.0 * (2.0 * std::f32::consts::PI * 0.4 * t).sin();
            let ph = 2.0 * std::f32::consts::PI * f0 * t;
            v += syll * (0.5 * ph.sin() + 0.25 * (2.0 * ph).sin() + 0.12 * (3.0 * ph).sin() + 0.06 * (5.0 * ph).sin());
            v *= 0.35;
        }
        // noise everywhere: fan hum + hiss
        v += 0.05 * (2.0 * std::f32::consts::PI * 50.0 * t).sin();
        v += 0.02 * (2.0 * std::f32::consts::PI * 150.0 * t).sin();
        v += 0.03 * rnd();
        x[i] = v;
    }
    let buf = AudioBuffer { sr, channels: vec![x.clone()] };
    let noise_before = rms_of(&x[(0.1 * sr as f32) as usize..(0.7 * sr as f32) as usize]);
    let speech_before = rms_of(&x[(1.5 * sr as f32) as usize..(3.0 * sr as f32) as usize]);
    let opts = EnhanceOptions::default();
    let t0 = Instant::now();
    let out = enhance_buffer(&buf, &opts);
    let elapsed = t0.elapsed();
    let y = &out.channels[0];
    let noise_after = rms_of(&y[(0.1 * sr as f32) as usize..(0.7 * sr as f32) as usize]);
    let speech_after = rms_of(&y[(1.5 * sr as f32) as usize..(3.0 * sr as f32) as usize]);
    let noise_db = lin_to_db(noise_after.max(1e-9)) - lin_to_db(noise_before.max(1e-9));
    let speech_db = lin_to_db(speech_after.max(1e-9)) - lin_to_db(speech_before.max(1e-9));
    println!("noise floor:  {:.1} dBFS -> {:.1} dBFS  ({noise_db:+.1} dB)", lin_to_db(noise_before), lin_to_db(noise_after));
    println!("speech level: {:.1} dBFS -> {:.1} dBFS  ({speech_db:+.1} dB)", lin_to_db(speech_before), lin_to_db(speech_after));
    println!("processed {:.1} s in {:.2} s ({:.0}x realtime)", dur, elapsed.as_secs_f32(), dur / elapsed.as_secs_f32().max(1e-6));
    if let Some(m) = measure_buffer(&out) {
        println!("output: loudness {:?} LUFS, peak {:.1} dBFS, true peak {:.1} dBFS",
            m.lufs.map(|v| (v * 10.0).round() / 10.0), m.peak_db, m.tp_db);
    }
    // noise relative to speech, so overall loudness does not affect the result
    let ok = noise_db - speech_db < -8.0 && speech_after > 0.02;
    println!("{}", if ok { "SELF-TEST PASSED" } else { "SELF-TEST FAILED" });
    if ok { 0 } else { 1 }
}

// =====================================================================================
//  GUI (egui via eframe) — dark purple theme, same layout as the original app
//  with usability improvements: a Live Mic tab, bigger transport controls,
//  swatches for colours, native file dialogs when available, progress/status bar.
// =====================================================================================

use std::sync::mpsc;

fn now_stamp() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64).unwrap_or(0);
    let days = secs.div_euclid(86400);
    let sod = secs.rem_euclid(86400);
    let (hh, mm, ss) = (sod / 3600, (sod % 3600) / 60, sod % 60);
    // civil-from-days (Howard Hinnant's algorithm)
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}{m:02}{d:02}_{hh:02}{mm:02}{ss:02}")
}

fn have_native_dialog() -> bool {
    find_on_path("zenity").is_some() || find_on_path("kdialog").is_some()
}

// ---------- widget helpers ----------
/// Compatibility shim: egui 0.38 removed `Ui::close_menu` and `Ui::set_enabled`.
/// Menus now close on outside click / Esc / title click, so `close_menu` is a
/// no-op. Our controls guard themselves (fx_region, has_audio checks), so
/// `set_enabled` being a no-op is safe.
trait UiCompat {
    fn close_menu(&mut self);
    fn set_enabled(&mut self, enabled: bool);
}
impl UiCompat for egui::Ui {
    fn close_menu(&mut self) {}
    fn set_enabled(&mut self, _enabled: bool) {}
}

fn pbtn(ui: &mut egui::Ui, text: &str, accent: bool) -> egui::Response {
    let fill = if accent { COL_ACC } else { COL_PANEL };
    let fg = if accent { COL_ACC_DARK } else { COL_FG };
    ui.add(egui::Button::new(egui::RichText::new(text).color(fg)).fill(fill)
        .stroke(egui::Stroke::new(1.0, COL_LINE)).corner_radius(egui::CornerRadius::same(6)))
}
fn seg(ui: &mut egui::Ui, cur: &mut String, opts: &[(&str, &str)]) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::Vec2::new(3.0, 3.0);
        for (val, label) in opts {
            let on = cur.as_str() == *val;
            let fill = if on { COL_ACC } else { COL_PANEL };
            let fg = if on { COL_ACC_DARK } else { COL_FG };
            if ui.add(egui::Button::new(egui::RichText::new(*label).color(fg)).fill(fill)
                .corner_radius(egui::CornerRadius::same(6))).clicked() {
                *cur = val.to_string();
            }
        }
    });
}
fn switch_w(ui: &mut egui::Ui, val: &mut bool, label: &str) -> bool {
    let (rect, resp) = ui.allocate_exact_size(egui::Vec2::new(38.0, 20.0), egui::Sense::click());
    if resp.clicked() { *val = !*val; }
    let p = ui.painter();
    let r = egui::Rect::from_min_size(rect.min, egui::Vec2::new(38.0, 20.0));
    p.rect_filled(r, egui::CornerRadius::same(10), if *val { COL_ACC } else { COL_PANEL });
    let cx = if *val { r.right() - 11.0 } else { r.left() + 11.0 };
    p.circle_filled(egui::Pos2::new(cx, r.center().y), 7.0, if *val { egui::Color32::WHITE } else { COL_DIM });
    if resp.clicked() { ui.ctx().request_repaint(); }
    ui.label(egui::RichText::new(label).color(COL_FG));
    resp.clicked()
}
fn slider_w(ui: &mut egui::Ui, label: &str, val: &mut f64, range: std::ops::RangeInclusive<f64>) -> egui::Response {
    ui.add(egui::Slider::new(val, range).text(label))
}
fn num_drag(ui: &mut egui::Ui, label: &str, val: &mut String, range: std::ops::RangeInclusive<f64>, speed: f64) {
    let mut v: f64 = val.trim().parse().unwrap_or(*range.start());
    ui.label(egui::RichText::new(label).color(COL_DIM));
    if ui.add(egui::DragValue::new(&mut v).range(range).speed(speed)).changed() {
        *val = if (v - v.round()).abs() < 0.001 { format!("{}", v.round() as i64) } else { format!("{v:.2}") };
    }
}
fn combo_w(ui: &mut egui::Ui, id: &str, cur: &mut String, options: &[String]) -> egui::Response {
    let mut resp = ui.scope(|ui| {}).response; // placeholder replaced below
    let cb = egui::ComboBox::from_id_salt(id)
        .selected_text(egui::RichText::new(cur.clone()).color(COL_FG))
        .width(180.0);
    let out = cb.show_ui(ui, |ui| {
        for o in options {
            ui.selectable_value(cur, o.clone(), egui::RichText::new(o.clone()).color(COL_FG));
        }
    });
    resp = out.response;
    resp
}
fn card(ui: &mut egui::Ui, title: &str, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new().fill(COL_CARD).stroke(egui::Stroke::new(1.0, COL_LINE))
        .corner_radius(egui::CornerRadius::same(8))
        .inner_margin(egui::Margin::same(12))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(title.to_uppercase()).color(COL_ACC).size(11.0).strong());
            ui.add_space(4.0);
            add(ui);
        });
    ui.add_space(8.0);
}
fn swatches(ui: &mut egui::Ui, cur_hex: &mut String) {
    const PRESETS: [&str; 10] = ["#ffffff", "#ffd93b", "#ff4a4a", "#ffa94d", "#7cff4f", "#5fd7e8", "#6b9bff", "#ff9ec7", "#a99bff", "#00b140"];
    ui.horizontal_wrapped(|ui| {
        for c in PRESETS {
            let col = col32_hex(c);
            let (rect, resp) = ui.allocate_exact_size(egui::Vec2::new(22.0, 22.0), egui::Sense::click());
            ui.painter().rect_filled(rect, egui::CornerRadius::same(5), col);
            ui.painter().rect_stroke(rect, egui::CornerRadius::same(5), egui::Stroke::new(1.0, COL_LINE), egui::StrokeKind::Inside);
            if resp.clicked() { *cur_hex = c.to_string(); }
            resp.on_hover_text(c);
        }
    });
}
fn meter_bar(ui: &mut egui::Ui, label: &str, db: f32, peak01: f32) {
    ui.label(egui::RichText::new(label).color(COL_DIM).size(11.0));
    let (rect, _resp) = ui.allocate_exact_size(egui::Vec2::new(ui.available_width(), 10.0), egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, egui::CornerRadius::same(5), COL_PANEL);
    let frac = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
    let col = if peak01 > 0.97 { COL_RED } else { COL_ACC };
    if frac > 0.002 {
        let mut r = rect;
        r.set_width(rect.width() * frac);
        p.rect_filled(r, egui::CornerRadius::same(5), col);
    }
}

// ---------- async job messages ----------
#[derive(Clone)]
enum AfterClean { Play, PlaySelection, ExportVideo, ExportAudio(PathBuf) }

enum Msg {
    EditDone { result: Result<AudioBuffer, String>, timemap: TimeMap, clear_markers: bool,
               new_mood_at: Option<f32>, turn_off_clean: bool, label: String },
    PreviewDone { fx: AudioBuffer, orig: AudioBuffer, span: (f32, f32),
                  kind: FxKind, region: (f32, f32, bool), timemap: TimeMap },
    PreviewFailed(String),
    CleanDone { key: String, buf: AudioBuffer, after: AfterClean },
    CleanFailed(String),
    ExportDone(Result<Vec<PathBuf>, String>),
    AudioExportDone(Result<PathBuf, String>),
    AnalyzeDone(String),
}

struct Snap {
    path: Option<PathBuf>,
    buf: Option<Arc<AudioBuffer>>,
    buf_dirty: bool,
    markers: Vec<(f32, String)>,
    start: String,
    dur: String,
    mood: String,
}

struct PendingPreview {
    kind: FxKind,
    region: (f32, f32, bool),
    timemap: TimeMap,
    fx_buf: Arc<AudioBuffer>,
    orig_buf: Arc<AudioBuffer>,
    span: (f32, f32),
    which: u8, // 0 fx, 1 orig
}

struct PlayInfo {
    from: f32,
    to: f32,
    started: Instant,
    mode: u8, // 0 main, 1 preview-fx, 2 preview-orig
}

#[derive(Clone, Copy, PartialEq)]
enum DragState {
    None,
    Pending { anchor_t: f32, start_px: f32 },
    Esel { anchor_t: f32 },
    Seek,
    StartTrim,
    EndTrim,
    Marker(usize),
    ScrollBar { grab_dx: f32 },
}

#[derive(Clone, Copy, PartialEq)]
enum Dialog { None, OpenAudio, OpenProject, SaveProjectAs, SaveAudioAs, InsertFile, PickFolder, FadeIn, FadeOut, Pauses }

#[derive(Clone)]
enum ConfirmKind { ClearMarkers, RemovePauses(f32), CloseApp }

#[derive(Clone)]
struct MoodMenu {
    pos: egui::Pos2,
    time: f32,
    block: i32, // -1 base, >=0 marker idx
}

struct App {
    S: Settings,
    tab: usize,
    script: String,
    script_size: f32,
    status: String,
    project: Option<PathBuf>,
    dirty: bool,
    buf_dirty: bool,
    audio_path: Option<PathBuf>,
    buf: Option<Arc<AudioBuffer>>,
    audio_len: f32,
    wave8k: Option<Arc<Vec<f32>>>,
    wscale: f32,
    markers: Vec<(f32, String)>,
    sel_marker: Option<i32>,
    esel: Option<(f32, f32)>,
    playhead: f32,
    v0: f32,
    v1: f32,
    fit_mode: bool,
    vz: f32,
    undo: Vec<Snap>,
    redo: Vec<Snap>,
    clipboard: Option<Arc<AudioBuffer>>,
    noise_prof: Option<Arc<AudioBuffer>>,
    noise_prof_label: String,
    cache_clean: Option<(String, Arc<AudioBuffer>)>,
    pending: Option<PendingPreview>,
    pending_sel_play: Option<(f32, f32)>,
    playback: Option<Playback>,
    play_info: Option<PlayInfo>,
    play_states: Option<Vec<FrameState>>,
    recorder: Option<Recorder>,
    rec_path: Option<PathBuf>,
    rec_started: Instant,
    rec_lead: f32,
    rec_wav: Option<WavWriter>,
    rec_disp_rms: f32,
    rec_disp_peak: f32,
    live: Option<LiveRig>,
    live_monitor: bool,
    mic_devices: Vec<String>,
    mic_refresh_at: Instant,
    tx: mpsc::Sender<Msg>,
    rx: mpsc::Receiver<Msg>,
    busy: bool,
    cleaning: bool,
    pbusy: bool,
    exporting: bool,
    export_progress: Arc<AtomicU32>,
    export_cancel: Arc<AtomicBool>,
    dialog: Dialog,
    path_text: String,
    confirm: Option<(String, String, ConfirmKind)>,
    analyze_text: Option<String>,
    error_text: Option<String>,
    help_open: bool,
    close_requested: bool,
    drag: DragState,
    mood_menu: Option<MoodMenu>,
    spec_texture: Option<egui::TextureHandle>,
    spec_key: Option<String>,
    smoke_start: Option<Instant>,
    pending_open: Option<PathBuf>,
    exit_after_save: bool,
    just_saved: bool,
    vf: f64,
    va: f64,
    vb: f64,
    vt: f64,
    vlog: String,
    frame_current: FrameState,
}

impl App {
    fn new(S: Settings, pending_open: Option<PathBuf>) -> Self {
        let (tx, rx) = mpsc::channel();
        let m0 = mood_by_name(&S.mood);
        let frame_current = FrameState {
            mx: 1.04, my: m0.base, y_l: m0.y_l, y_r: m0.y_r, r_l: m0.rot_l, r_r: m0.rot_r,
            jx: 0.0, jy: 0.0, bob: 0.0, sw: 0.0, swd: 0.0, col: hex_rgb255(m0.col), mdx: 0.0,
        };
        Self {
            S, tab: 0, script: load_script_file(), script_size: 22.0,
            status: "Ready. Drop a voice file, press R to record, or open the Live Mic tab to clean your mic in real time.".into(),
            project: None, dirty: false, buf_dirty: false,
            audio_path: None, buf: None, audio_len: 0.0, wave8k: None, wscale: 1.0,
            markers: Vec::new(), sel_marker: None, esel: None, playhead: 0.0,
            v0: 0.0, v1: 10.0, fit_mode: true, vz: 1.0,
            undo: Vec::new(), redo: Vec::new(),
            clipboard: None, noise_prof: None, noise_prof_label: "noise sample: automatic".into(),
            cache_clean: None, pending: None, pending_sel_play: None,
            playback: None, play_info: None, play_states: None,
            recorder: None, rec_path: None, rec_started: Instant::now(), rec_lead: 0.0,
            rec_wav: None, rec_disp_rms: 0.0, rec_disp_peak: 0.0,
            live: None, live_monitor: false,
            mic_devices: list_input_device_names(),
            mic_refresh_at: Instant::now(),
            tx, rx,
            busy: false, cleaning: false, pbusy: false,
            exporting: false, export_progress: Arc::new(AtomicU32::new(0)), export_cancel: Arc::new(AtomicBool::new(false)),
            dialog: Dialog::None, path_text: String::new(),
            confirm: None, analyze_text: None, error_text: None, help_open: false, close_requested: false,
            drag: DragState::None, mood_menu: None,
            spec_texture: None, spec_key: None,
            smoke_start: None, pending_open,
            exit_after_save: false, just_saved: false,
            vf: 0.5, va: 3.0, vb: 0.0, vt: 0.0, vlog: String::new(),
            frame_current: build_states("neutral", 1, None, 1, 1.0, None, None, 30).into_iter().next().unwrap(),
        }
    }

    // ---------- undo ----------
    fn snap(&self) -> Snap {
        Snap {
            path: self.audio_path.clone(), buf: self.buf.clone(), buf_dirty: self.buf_dirty,
            markers: self.markers.clone(), start: self.S.start.clone(), dur: self.S.dur.clone(), mood: self.S.mood.clone(),
        }
    }
    fn push_undo(&mut self) {
        self.undo.push(self.snap());
        if self.undo.len() > 60 { self.undo.remove(0); }
        self.redo.clear();
        self.dirty = true;
    }
    fn restore(&mut self, s: Snap) {
        self.stop_playback();
        self.pv_cancel(true);
        match &s.buf {
            Some(b) => self.load_buffer((**b).clone(), s.path.clone(), false),
            None => {
                self.buf = None; self.wave8k = None; self.audio_len = 0.0; self.audio_path = None;
            }
        }
        self.buf_dirty = s.buf_dirty;
        self.markers = s.markers;
        self.S.start = s.start; self.S.dur = s.dur; self.S.mood = s.mood;
        self.sel_marker = None; self.esel = None;
        self.spec_key = None;
    }
    fn do_undo(&mut self) {
        if self.busy { return; }
        match self.undo.pop() {
            Some(s) => { self.redo.push(self.snap()); self.restore(s); self.status = "Undone.".into(); }
            None => self.status = "Nothing to undo.".into(),
        }
    }
    fn do_redo(&mut self) {
        if self.busy { return; }
        match self.redo.pop() {
            Some(s) => { self.undo.push(self.snap()); self.restore(s); self.status = "Redone.".into(); }
            None => self.status = "Nothing to redo.".into(),
        }
    }

    // ---------- loading ----------
    fn load_buffer(&mut self, buf: AudioBuffer, path: Option<PathBuf>, reset: bool) {
        self.audio_len = buf.seconds();
        let mono = buf.mono_mix();
        let w = resample_sinc(&mono, buf.sr, 8000);
        self.wscale = {
            let mut vals: Vec<f32> = w.iter().step_by(3).map(|v| v.abs()).collect();
            if vals.is_empty() { 1.0 } else { percentile_of(vals, 99.5).max(1e-4) }
        };
        self.wave8k = Some(Arc::new(w));
        if reset {
            self.S.start = "0".into();
            self.S.dur = format!("{:.1}", self.audio_len);
            self.markers.clear();
            self.playhead = 0.0;
            self.fit_mode = true;
        }
        self.buf = Some(Arc::new(buf));
        self.audio_path = path;
        self.esel = None;
        self.sel_marker = None;
        self.spec_key = None;
        self.cache_clean = None;
    }
    fn open_audio_file(&mut self, path: &Path) {
        match decode_file(path) {
            Ok(buf) => {
                let before = self.snap();
                self.stop_playback();
                self.pv_cancel(true);
                self.load_buffer(buf, Some(path.to_path_buf()), true);
                self.buf_dirty = false;
                self.undo.push(before);
                if self.undo.len() > 60 { self.undo.remove(0); }
                self.redo.clear();
                self.dirty = false; // a fresh load is the clean baseline
                self.status = format!("Audio loaded: {} ({}) — press Space to preview.", path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(), fmt_t(self.audio_len));
            }
            Err(e) => self.error_text = Some(format!("Could not read that file.\n{e}")),
        }
    }
    fn has_audio(&self) -> bool { self.buf.is_some() }

    fn sil_secs(&self) -> f32 { self.S.f(&self.S.cnoise, 0.0).max(0.0) as f32 }
    fn get_window(&mut self, quiet: bool) -> Option<(f32, f32)> {
        let s = self.S.f(&self.S.start, -1.0);
        let d = self.S.f(&self.S.dur, -1.0);
        if s < 0.0 || d < 0.5 {
            if !quiet { self.error_text = Some("Start must be ≥ 0 and Length at least 0.5 s.".into()); }
            return None;
        }
        let (mut s, mut d) = (s as f32, d as f32);
        if self.S.cut && self.sil_secs() > 0.0 {
            let ns = s.max(self.sil_secs());
            let nd = d - (ns - s);
            if nd < 0.5 {
                if !quiet { self.error_text = Some("Nothing is left after cutting the silent seconds. Increase Length.".into()); }
                return None;
            }
            s = ns; d = nd;
        }
        Some((s, d))
    }

    // ---------- mood track ----------
    fn mood_at(&self, t: f32) -> String {
        let mut cur = self.S.mood.clone();
        let mut mk = self.markers.clone();
        mk.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for (mt, m) in mk { if mt <= t + 1e-6 { cur = m; } }
        cur
    }
    fn track_rel(&self, t0: f32) -> Vec<(f32, String)> {
        let mut v = vec![(0.0, self.mood_at(t0))];
        let mut mk = self.markers.clone();
        mk.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for (t, m) in mk { if t > t0 + 0.01 { v.push((t - t0, m)); } }
        v
    }
    fn color_override(&self) -> Option<String> {
        match self.S.colmode.as_str() {
            "white" => Some("#ffffff".into()),
            "custom" => {
                let c = self.S.colhex.trim();
                if hex_to_rgb(c).is_some() { Some(c.to_string()) } else { None }
            }
            _ => None,
        }
    }
    fn bg_value(&self) -> String {
        match self.S.bgsel.as_str() {
            "Black" => "black".into(),
            "Green screen" => "#00b140".into(),
            "White" => "white".into(),
            "Blue screen" => "#0047bb".into(),
            _ => {
                let c = self.S.bghex.trim();
                if c.starts_with('#') && c.len() == 7 { c.to_string() } else { "black".into() }
            }
        }
    }
    fn bg_rgb(&self) -> (u8, u8, u8) { parse_bg(&self.bg_value()) }

    fn add_marker(&mut self, t: f32, mood: &str) {
        self.push_undo();
        let t = (t.max(0.1) * 100.0).round() / 100.0;
        self.markers.retain(|(x, _)| (*x - t).abs() > 0.15);
        self.markers.push((t, mood.to_string()));
        self.markers.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        self.sel_marker = self.markers.iter().position(|(x, _)| *x == t).map(|i| i as i32);
        self.S.tlmood = mood.to_string();
        self.dirty = true;
        self.status = format!("Mood change to “{mood}” at {}", fmt_t(t));
    }
    fn set_marker_mood(&mut self, idx: i32, mood: &str) {
        self.push_undo();
        if idx == -1 {
            self.S.mood = mood.to_string();
        } else if idx >= 0 && (idx as usize) < self.markers.len() {
            self.markers[idx as usize].1 = mood.to_string();
        }
        self.S.tlmood = mood.to_string();
    }
    fn del_marker(&mut self) {
        if let Some(i) = self.sel_marker {
            if i >= 0 && (i as usize) < self.markers.len() {
                self.push_undo();
                self.markers.remove(i as usize);
                self.sel_marker = None;
                self.status = "Mood change deleted.".into();
                return;
            }
        }
        self.status = "Click a mood block (not the first one) to select it, then Delete.".into();
    }

    // ---------- selection / regions ----------
    fn need_sel(&mut self) -> Option<(f32, f32)> {
        if !self.has_audio() { self.status = "Load or record some audio first.".into(); return None; }
        match self.esel {
            Some((a, b)) if b - a >= 0.05 => Some((a.max(0.0), b.min(self.audio_len))),
            _ => { self.status = "Select some audio first: drag over the waveform.".into(); None }
        }
    }
    fn fx_region(&mut self) -> Option<(f32, f32, bool)> {
        if !self.has_audio() { self.status = "Load or record some audio first.".into(); return None; }
        if self.busy || self.pbusy || self.cleaning { self.status = "Please wait — still processing…".into(); return None; }
        match self.esel {
            Some((a, b)) if b - a >= 0.05 => Some((a.max(0.0), b.min(self.audio_len), true)),
            _ => Some((0.0, self.audio_len, false)),
        }
    }

    fn finish_edit(&mut self, new_buf: AudioBuffer, timemap: TimeMap, clear_markers: bool,
                   new_mood_at: Option<f32>, label: String) {
        self.push_undo();
        let new_mood_val = new_mood_at.map(|t| self.mood_at(t));
        let (s_old, d_old) = (self.S.start_s(), self.S.dur_s());
        let mut new_markers: Vec<(f32, String)> = Vec::new();
        if !clear_markers {
            let mut mk = self.markers.clone();
            mk.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            for (t, m) in mk {
                match timemap.map(t) {
                    Some(nt) if nt > 0.05 => {
                        let nt = (nt * 100.0).round() / 100.0;
                        if let Some(last) = new_markers.last_mut() {
                            if (last.0 - nt).abs() < 0.05 { last.0 = nt; continue; }
                        }
                        new_markers.push((nt, m));
                    }
                    _ => {}
                }
            }
        }
        if let Some(m) = new_mood_val { self.S.mood = m; }
        let new_len = new_buf.seconds();
        let mut ns = timemap.map(s_old).unwrap_or(0.0);
        let mut ne = timemap.map(s_old + d_old).unwrap_or(0.0);
        ns = ns.clamp(0.0, (new_len - 0.5).max(0.0));
        ne = ne.clamp(ns + 0.5, new_len.max(ns + 0.5));
        if clear_markers || ne - ns < 0.5 { ns = 0.0; ne = new_len; }
        self.load_buffer(new_buf, None, false);
        self.buf_dirty = true;
        self.markers = new_markers;
        self.S.start = format!("{ns:.2}");
        self.S.dur = format!("{:.2}", (ne - ns).max(0.5));
        self.sel_marker = None;
        self.esel = None;
        self.playhead = self.playhead.min(self.audio_len);
        self.status = label;
        self.dirty = true;
    }

    fn commit_edit_sync(&mut self, new_buf: AudioBuffer, timemap: TimeMap, clear_markers: bool,
                        new_mood_at: Option<f32>, label: String) {
        self.stop_playback();
        self.pv_cancel(true);
        self.finish_edit(new_buf, timemap, clear_markers, new_mood_at, label);
    }

    fn apply_edit_async<F>(&mut self, work: F, timemap: TimeMap, clear_markers: bool,
                           new_mood_at: Option<f32>, turn_off_clean: bool, label: String)
    where F: FnOnce(Arc<AudioBuffer>) -> Result<AudioBuffer, String> + Send + 'static {
        if self.busy { self.status = "Please wait — still processing…".into(); return; }
        let buf = match &self.buf { Some(b) => b.clone(), None => return };
        self.stop_playback();
        self.pv_cancel(true);
        self.busy = true;
        self.status = "Processing…".into();
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let result = work(buf);
            let _ = tx.send(Msg::EditDone { result, timemap, clear_markers, new_mood_at, turn_off_clean, label });
        });
    }

    // splice processed segment back into a copy of the buffer
    fn splice_segment(buf: &AudioBuffer, a: f32, b: f32, processed: &AudioBuffer) -> AudioBuffer {
        let p = processed.resampled_to(buf.sr, buf.nch());
        let ai = ((a.max(0.0) * buf.sr as f32) as usize).min(buf.frames());
        let bi = ((b.max(0.0) * buf.sr as f32) as usize).min(buf.frames()).max(ai);
        let mut chans: Vec<Vec<f32>> = Vec::with_capacity(buf.nch());
        for ci in 0..buf.nch() {
            let src = &buf.channels[ci.min(buf.channels.len() - 1)];
            let mut v: Vec<f32> = Vec::with_capacity(src.len() + p.frames());
            v.extend_from_slice(&src[..ai]);
            if let Some(pc) = p.channels.get(ci) { v.extend_from_slice(pc); }
            v.extend_from_slice(&src[bi..]);
            chans.push(v);
        }
        AudioBuffer { sr: buf.sr, channels: chans }
    }

    fn fx_timemap(&self, kind: &FxKind, a: f32, b: f32) -> TimeMap {
        match kind {
            FxKind::Speed(pct) => TimeMap::Speed { a, b, f: (pct / 100.0) as f32 },
            _ => TimeMap::Identity,
        }
    }

    fn commit_fx_now(&mut self, kind: FxKind, region: (f32, f32, bool)) {
        let (a, b, sel) = region;
        let timemap = self.fx_timemap(&kind, a, b);
        let is_enhance = matches!(kind, FxKind::Enhance(_));
        let label = format!("{} applied to {}. (Ctrl+Z to undo){}",
            kind.label(), if sel { "the selection" } else { "the whole audio" },
            if is_enhance { " “Clean my voice first” was turned off so it is not applied twice." } else { "" });
        self.apply_edit_async(move |buf: Arc<AudioBuffer>| {
            let total = buf.seconds();
            let pad = if matches!(kind, FxKind::Enhance(_) | FxKind::AiNr { .. }) && sel { 0.5f32 } else { 0.0 };
            let (ca, cb) = ((a - pad).max(0.0), (b + pad).min(total));
            let seg = buf.slice(ca, cb);
            let processed_full = process_fx_segment(&seg, &kind)?;
            let processed = if pad > 0.0 {
                let front = ((ca - a).abs() * seg.sr as f32) as usize;
                let keep_len = ((b - a) * seg.sr as f32) as usize;
                let end = (front + keep_len).min(processed_full.frames());
                let chans: Vec<Vec<f32>> = processed_full.channels.iter()
                    .map(|c| c[front.min(c.len())..end.max(front.min(c.len()))].to_vec()).collect();
                AudioBuffer { sr: processed_full.sr, channels: chans }
            } else { processed_full };
            Ok(Self::splice_segment(&buf, a, b, &processed))
        }, timemap, false, None, is_enhance, label);
    }

    fn fx_apply(&mut self, kind: FxKind) {
        let region = match self.fx_region() { Some(r) => r, None => return };
        if self.S.prev {
            self.start_preview(kind, region);
        } else {
            self.commit_fx_now(kind, region);
        }
    }

    fn pv_window(&self, tail: bool, region: (f32, f32, bool)) -> (f32, f32) {
        let (a, b, sel) = region;
        let l = self.audio_len;
        let n = (self.S.f(&self.S.pvlen, 8.0) as f32).max(2.0);
        if sel {
            if tail { ((b - n).max(a), b) } else { (a, (a + n).min(b)) }
        } else if tail {
            ((l - n).max(0.0), l)
        } else {
            let ph = if self.playhead >= 0.0 && self.playhead < l - 0.5 { self.playhead } else { 0.0 };
            (ph, (ph + n).min(l))
        }
    }

    fn start_preview(&mut self, kind: FxKind, region: (f32, f32, bool)) {
        if self.pbusy { return; }
        self.pv_cancel(true);
        self.stop_playback();
        let tail = matches!(kind, FxKind::FadeOut(_));
        let (pa, pb) = self.pv_window(tail, region);
        if pb - pa < 0.2 {
            self.status = "Nothing to preview here — move the cursor earlier or select some audio.".into();
            return;
        }
        let buf = match &self.buf { Some(b) => b.clone(), None => return };
        let timemap = self.fx_timemap(&kind, region.0, region.1);
        self.pbusy = true;
        self.status = format!("Rendering a preview of {}…", kind.label());
        let tx = self.tx.clone();
        let span = (pa, pb);
        std::thread::spawn(move || {
            let orig = buf.slice(pa, pb);
            let seg = buf.slice(pa, pb);
            match process_fx_segment(&seg, &kind) {
                Ok(fx) => { let _ = tx.send(Msg::PreviewDone { fx, orig, span, kind, region, timemap }); }
                Err(e) => { let _ = tx.send(Msg::PreviewFailed(e)); }
            }
        });
    }

    fn pv_play(&mut self, which: u8) {
        let pend = match &mut self.pending { Some(p) => p, None => return };
        pend.which = which;
        let src: Arc<AudioBuffer> = if which == 0 { pend.fx_buf.clone() } else { pend.orig_buf.clone() };
        self.stop_playback();
        let samples = src.mono_mix().to_vec();
        let gain = self.S.vol as f32;
        match make_playback(samples, src.sr, gain) {
            Ok(pb) => {
                self.playback = Some(pb);
                self.play_info = Some(PlayInfo { from: 0.0, to: src.seconds(), started: Instant::now(), mode: if which == 0 { 1 } else { 2 } });
            }
            Err(e) => self.status = format!("Preview playback failed: {e}"),
        }
    }
    fn pv_cancel(&mut self, silent: bool) {
        if self.pending.is_some() {
            self.pending = None;
            if let Some(info) = &self.play_info {
                if info.mode == 1 || info.mode == 2 {
                    self.stop_playback();
                }
            }
            if !silent { self.status = "Preview cancelled — nothing was changed.".into(); }
        }
    }
    fn pv_apply(&mut self) {
        let pend = match self.pending.take() { Some(p) => p, None => return };
        self.stop_playback();
        self.commit_fx_now(pend.kind, pend.region);
    }

    // ---------- playback ----------
    fn stop_playback(&mut self) {
        if let Some(mut pb) = self.playback.take() { pb.stop(); }
        self.play_info = None;
        self.play_states = None;
    }
    fn playing(&self) -> bool { self.play_info.is_some() }

    fn start_play_with(&mut self, source: &Arc<AudioBuffer>, sel_override: Option<(f32, f32)>) {
        self.pv_cancel(true);
        let (s, e) = if let Some((a, b)) = sel_override {
            (a.max(0.0), b.min(source.seconds()))
        } else {
            let (ws, wd) = match self.get_window(false) { Some(w) => w, None => return };
            (ws, ws + wd)
        };
        if e - s < 0.05 { return; }
        let ph = if sel_override.is_some() { s }
            else if self.playhead >= s && self.playhead < e - 0.1 { self.playhead } else { s };
        let seg = source.slice(ph, e);
        // animation states for the mascot during playback
        let fps = self.S.fps_u();
        let env = envelope_from_buffer(&seg, 0.0, seg.seconds(), fps, self.S.sens as f32);
        let track = self.track_rel(ph);
        let states = build_states(&self.S.mood.clone(), (seg.seconds() * fps as f32) as usize + 1,
            Some(&env), 1, self.S.inten as f32, Some(&track), self.color_override().as_deref(), fps);
        let samples = seg.mono_mix().to_vec();
        let gain = self.S.vol as f32;
        drop(seg);
        match make_playback(samples, source.sr, gain) {
            Ok(pb) => {
                self.playback = Some(pb);
                self.play_info = Some(PlayInfo { from: ph, to: e, started: Instant::now(), mode: 0 });
                self.play_states = Some(states);
            }
            Err(err) => self.status = format!("Playback failed: {err}"),
        }
    }

    fn toggle_play(&mut self) {
        if self.pending.is_some() {
            if self.playing() { self.stop_playback(); } else {
                let w = self.pending.as_ref().map(|p| p.which).unwrap_or(0);
                self.pv_play(w);
            }
            return;
        }
        if self.playing() {
            self.stop_playback();
            return;
        }
        if self.S.voice_on() {
            self.pending_sel_play = None;
            self.ensure_clean(AfterClean::Play);
            return;
        }
        if let Some(b) = self.buf.clone() {
            self.start_play_with(&b, None);
        } else {
            self.status = "Load or record some audio first.".into();
        }
    }

    fn play_selection(&mut self) {
        let sel = match self.esel {
            Some(s) if s.1 - s.0 >= 0.05 => Some(s),
            _ => { self.status = "Select some audio first: drag over the waveform.".into(); return; }
        };
        self.stop_playback();
        if self.S.voice_on() {
            self.pending_sel_play = sel;
            self.ensure_clean(AfterClean::PlaySelection);
            return;
        }
        if let Some(b) = self.buf.clone() {
            self.start_play_with(&b, sel);
        }
    }

    // ---------- clean-my-voice-first cache ----------
    fn clean_key(&self) -> String {
        let frames = self.buf.as_ref().map(|b| b.frames()).unwrap_or(0);
        format!("{:?}|{}|{}|{}|{}|{}", self.audio_path, frames, self.S.cstr, self.S.cnoise, self.S.ai, self.S.closemic)
    }
    fn enhance_opts_from_settings(&self, buf: &AudioBuffer) -> EnhanceOptions {
        let mut o = EnhanceOptions::default();
        o.strength = self.S.cstr.clone();
        o.ai = self.S.ai;
        if self.S.closemic { o = EnhanceOptions::close_mic(); o.ai = self.S.ai; }
        if !o.ai {
            let cnoise = self.S.f(&self.S.cnoise, 0.0) as f32;
            o.classic_profile = if cnoise > 0.05 { Some((0.0, cnoise)) } else { quietest_range(buf, 0.6) };
        }
        o
    }
    fn ensure_clean(&mut self, after: AfterClean) {
        if !self.has_audio() { return; }
        let key = self.clean_key();
        if let Some((k, b)) = &self.cache_clean {
            if *k == key {
                let bb = b.clone();
                self.dispatch_after_clean(bb, after);
                return;
            }
        }
        if self.cleaning { return; }
        let buf = self.buf.clone().unwrap();
        let opts = self.enhance_opts_from_settings(&buf);
        self.cleaning = true;
        self.stop_playback();
        self.status = "Cleaning your voice…".into();
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let out = enhance_buffer(&buf, &opts);
            let _ = tx.send(Msg::CleanDone { key, buf: out, after });
        });
    }
    fn dispatch_after_clean(&mut self, buf: Arc<AudioBuffer>, after: AfterClean) {
        match after {
            AfterClean::Play => self.start_play_with(&buf, None),
            AfterClean::PlaySelection => {
                let sel = self.pending_sel_play.take();
                self.start_play_with(&buf, sel);
            }
            AfterClean::ExportVideo => self.start_export_with(buf),
            AfterClean::ExportAudio(p) => {
                let sel_len = self.audio_len;
                let _ = sel_len;
                self.do_export_audio(buf, &p);
            }
        }
    }

    // ---------- direct edit operations ----------
    fn op_cut(&mut self) {
        let (a, b) = match self.need_sel() { Some(r) => r, None => return };
        if let Some(buf) = &self.buf { self.clipboard = Some(Arc::new(buf.slice(a, b))); }
        let label = format!("Cut out {:.1} s. (Ctrl+Z to undo)", b - a);
        if let Some(buf) = self.buf.clone() {
            let total = buf.seconds();
            let new_buf = if a <= 0.02 {
                buf.slice(b, total)
            } else if b >= total - 0.02 {
                buf.slice(0.0, a)
            } else {
                buf.slice(0.0, a).concat(&buf.slice(b, total))
            };
            self.commit_edit_sync(new_buf, TimeMap::Cut { a, b }, false, None, label);
        }
    }
    fn op_silence(&mut self) {
        let (a, b) = match self.need_sel() { Some(r) => r, None => return };
        if let Some(buf) = self.buf.clone() {
            let mut chans = buf.channels.clone();
            let ai = ((a * buf.sr as f32) as usize).min(buf.frames());
            let bi = ((b * buf.sr as f32) as usize).min(buf.frames()).max(ai);
            for ch in chans.iter_mut() { let end = bi.min(ch.len()); for v in &mut ch[ai..end] { *v = 0.0; } }
            let label = format!("Silenced {:.1} s. (Ctrl+Z to undo)", b - a);
            self.commit_edit_sync(AudioBuffer { sr: buf.sr, channels: chans }, TimeMap::Identity, false, None, label);
        }
    }
    fn op_trim(&mut self) {
        let (a, b) = match self.need_sel() { Some(r) => r, None => return };
        if let Some(buf) = self.buf.clone() {
            let nb = buf.slice(a, b);
            let label = format!("Kept only {:.1} s. (Ctrl+Z to undo)", b - a);
            self.commit_edit_sync(nb, TimeMap::Trim { a, b }, false, Some(a), label);
        }
    }
    fn op_insert_silence(&mut self) {
        if !self.has_audio() { return; }
        let p = self.playhead.clamp(0.0, self.audio_len);
        if let Some(buf) = self.buf.clone() {
            let sil = AudioBuffer::silence(buf.sr, buf.nch(), 1.0);
            let nb = buf.slice(0.0, p).concat(&sil).concat(&buf.slice(p, buf.seconds()));
            let label = format!("Inserted 1 s of silence at {}. (Ctrl+Z to undo)", fmt_t(p));
            self.commit_edit_sync(nb, TimeMap::Insert { at: p, dur: 1.0 }, false, None, label);
        }
    }
    fn op_copy(&mut self) {
        if let Some((a, b)) = self.need_sel() {
            if let Some(buf) = &self.buf {
                self.clipboard = Some(Arc::new(buf.slice(a, b)));
                self.status = format!("Copied {:.1} s. Move the playhead and press Ctrl+V to paste.", b - a);
            }
        }
    }
    fn op_paste(&mut self) {
        let clip = match &self.clipboard { Some(c) => c.clone(), None => { self.status = "Nothing copied yet (select audio, then Ctrl+C).".into(); return; } };
        self.insert_buffer_at_playhead((*clip).clone(), "Paste".to_string());
    }
    fn insert_buffer_at_playhead(&mut self, ins: AudioBuffer, label: String) {
        let p = self.playhead.clamp(0.0, self.audio_len);
        let dur = ins.seconds();
        let lbl = format!("{label}: inserted {dur:.1} s at {p:.1} s. (Ctrl+Z to undo)");
        self.apply_edit_async(move |buf: Arc<AudioBuffer>| {
            let ins2 = ins.resampled_to(buf.sr, buf.nch());
            Ok(buf.slice(0.0, p).concat(&ins2).concat(&buf.slice(p, buf.seconds())))
        }, TimeMap::Insert { at: p, dur }, false, None, false, lbl);
    }
    fn insert_file_at_playhead(&mut self, path: PathBuf) {
        let label = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "Insert".into());
        let p = self.playhead.clamp(0.0, self.audio_len);
        let dur = probe_file(&path).map(|(_, _, d)| d).unwrap_or(0.0);
        let lbl = format!("{label}: inserted {dur:.1} s at {p:.1} s. (Ctrl+Z to undo)");
        self.apply_edit_async(move |buf: Arc<AudioBuffer>| {
            let ins = decode_file(&path)?;
            let ins2 = ins.resampled_to(buf.sr, buf.nch());
            Ok(buf.slice(0.0, p).concat(&ins2).concat(&buf.slice(p, buf.seconds())))
        }, TimeMap::Insert { at: p, dur }, false, None, false, lbl);
    }

    fn remove_pauses(&mut self, max_pause: f32) {
        let buf = match &self.buf { Some(b) => b.clone(), None => return };
        let mono = buf.mono_mix();
        let sr = buf.sr as f32;
        let hop = (sr * 0.02) as usize;
        let n = mono.len() / hop;
        if n < 10 { self.status = "Not enough audio.".into(); return; }
        let mut rms: Vec<f32> = (0..n).map(|i| rms_of(&mono[i * hop..(i + 1) * hop])).collect();
        let lo = percentile_of(rms.clone(), 10.0);
        let hi = percentile_of(rms.clone(), 95.0);
        let thr_lin = (lo + 0.15 * (hi - lo)).max(1e-5);
        // find silent runs longer than max_pause; cut all but the first 0.2 s of each
        let frame_s = 0.02f32;
        let mut keep: Vec<(f32, f32)> = Vec::new();
        let mut run_start: Option<usize> = None;
        let mut i = 0usize;
        while i <= n {
            let silent = i < n && rms[i] < thr_lin;
            if silent {
                if run_start.is_none() { run_start = Some(i); }
            } else if let Some(rs) = run_start.take() {
                let run_dur = (i - rs) as f32 * frame_s;
                if run_dur > max_pause {
                    // keep rs .. rs+0.2s, cut the middle of the run
                    let cut_a = rs as f32 * frame_s + 0.2;
                    let cut_b = i as f32 * frame_s;
                    keep.push((cut_a, cut_b)); // ranges to REMOVE
                }
            }
            i += 1;
        }
        if keep.is_empty() {
            self.status = "No pauses longer than that found.".into();
            return;
        }
        // build kept ranges (complement of removals), preserving a silent intro if set
        let sil = self.sil_secs();
        let mut ranges: Vec<(f32, f32)> = Vec::new();
        if sil > 0.05 {
            ranges.push((0.0, sil));
            let mut cur = sil;
            for (ca, cb) in &keep {
                if *ca > cur { ranges.push((cur, *ca)); }
                cur = cb.max(cur);
            }
            if cur < buf.seconds() { ranges.push((cur, buf.seconds())); }
        } else {
            let mut cur = 0.0f32;
            for (ca, cb) in &keep {
                if *ca > cur { ranges.push((cur, *ca)); }
                cur = cb.max(cur);
            }
            if cur < buf.seconds() { ranges.push((cur, buf.seconds())); }
        }
        let mut nb: Option<AudioBuffer> = None;
        for (a, b) in ranges {
            if b - a < 0.01 { continue; }
            let seg = buf.slice(a, b);
            nb = Some(match nb { None => seg, Some(prev) => prev.concat(&seg) });
        }
        if let Some(nb) = nb {
            let label = format!("Long pauses removed: {:.1} s → {:.1} s. (Ctrl+Z to undo)", buf.seconds(), nb.seconds());
            self.commit_edit_sync(nb, TimeMap::Identity, true, None, label);
        }
    }

    // ---------- recording ----------
    fn toggle_record(&mut self) {
        if self.recorder.is_some() { self.stop_recording(true); }
        else { self.start_recording(); }
    }
    fn start_recording(&mut self) {
        if self.exporting || self.cleaning || self.busy || self.live.is_some() { return; }
        self.stop_playback();
        self.pv_cancel(true);
        self.mic_devices = list_input_device_names();
        match Recorder::start(Some(&self.S.mic)) {
            Ok(rec) => {
                let sr = rec.sr;
                let dir = PathBuf::from(format!("{}/talking-logo-recordings", std::env::var("HOME").unwrap_or_else(|_| ".".into())));
                let _ = std::fs::create_dir_all(&dir);
                let path = dir.join(format!("rec_{}.wav", now_stamp()));
                match WavWriter::create(&path, sr, 1, 16) {
                    Ok(w) => {
                        self.recorder = Some(rec);
                        self.rec_path = Some(path);
                        self.rec_wav = Some(w);
                        self.rec_started = Instant::now();
                        self.rec_lead = (self.S.f(&self.S.lead, 0.0) as f32).max(0.0);
                        self.rec_disp_rms = 0.0; self.rec_disp_peak = 0.0;
                        self.status = "Recording…".into();
                    }
                    Err(e) => self.error_text = Some(format!("Could not create the recording file.\n{e}")),
                }
            }
            Err(e) => self.error_text = Some(format!("Could not record from that microphone.\n{e}")),
        }
    }
    fn poll_recording(&mut self) {
        if self.recorder.is_none() { return; }
        let elapsed = self.rec_started.elapsed().as_secs_f32();
        let (rms, peak) = self.recorder.as_ref().map(|r| r.level()).unwrap_or((0.0, 0.0));
        self.rec_disp_rms = self.rec_disp_rms.max(rms).max(rms * 0.85);
        self.rec_disp_peak = (self.rec_disp_peak * 0.92).max(peak);
        // drain audio into the WAV file
        if let (Some(rec), Some(w)) = (&self.recorder, &mut self.rec_wav) {
            let mut chunk = vec![0.0f32; 8192];
            loop {
                let n = rec.queue.pop_into(&mut chunk);
                if n == 0 { break; }
                let _ = w.write_frames(&chunk[..n]);
            }
        }
        let err = self.recorder.as_ref().map(|r| r.err_flag.load(Ordering::Relaxed)).unwrap_or(false);
        if err && elapsed > 0.3 {
            self.stop_recording(false);
            self.error_text = Some("Could not record from that microphone (device error).".into());
            return;
        }
        if elapsed < self.rec_lead {
            self.status = format!("🤫 Stay quiet… {:.1} s  (this teaches the cleaner your room noise)", self.rec_lead - elapsed);
        } else {
            let warn = if self.rec_disp_peak > 0.97 { "   ⚠ too loud, lower your mic volume" } else { "" };
            self.status = format!("🎤 Recording… {} — speak!{warn}", fmt_t(elapsed - self.rec_lead));
        }
    }
    fn stop_recording(&mut self, save: bool) {
        if let Some(mut rec) = self.recorder.take() { rec.stop(); }
        if let Some(w) = self.rec_wav.take() { let _ = w.finish(); }
        let path = self.rec_path.take();
        self.rec_disp_rms = 0.0; self.rec_disp_peak = 0.0;
        if save {
            if let Some(p) = &path {
                if std::fs::metadata(p).map(|m| m.len() > 44 + 40000).unwrap_or(false) {
                    if let Ok(buf) = decode_file(p) {
                        let before = self.snap();
                        self.load_buffer(buf, Some(p.clone()), true);
                        self.buf_dirty = false;
                        self.undo.push(before);
                        if self.undo.len() > 60 { self.undo.remove(0); }
                        self.redo.clear();
                        self.dirty = true;
                        let lead = self.rec_lead;
                        self.S.cnoise = if (lead - lead.round()).abs() < 0.01 { format!("{}", lead.round() as i64) } else { format!("{lead:.1}") };
                        self.S.clean = true;
                        self.status = format!("Saved {}  (“Clean my voice first” is on, silent seconds = {})", p.display(), self.S.cnoise);
                        return;
                    }
                }
            }
            self.status = "Recording was too short — nothing saved.".into();
        }
    }

    // ---------- live enhancement ----------
    fn toggle_live(&mut self) {
        if self.live.is_some() {
            if let Some(mut rig) = self.live.take() { stop_live(&mut rig); }
            self.status = "Live enhancement off — virtual microphone removed.".into();
            return;
        }
        if self.recorder.is_some() { self.status = "Stop recording first.".into(); return; }
        let strength: u32 = match self.S.fxlevel.as_str() { "light" => 0, "strong" => 2, _ => 1 };
        match start_live(&self.S.mic, strength, self.S.ai, self.S.live_hum,
                         self.S.live_auto_level, self.S.live_gain_db as f32, self.live_monitor) {
            Ok(rig) => {
                self.live = Some(rig);
                self.status = "LIVE — other apps can now use “Talking Logo Mic (Enhanced)” (or talking_logo_mic.monitor) as their microphone.".into();
            }
            Err(e) => self.error_text = Some(format!("Live enhancement could not start.\n{e}")),
        }
    }
    fn sync_live_controls(&mut self) {
        if let Some(rig) = &self.live {
            store_f32_bits(&rig.control.gain_db, self.S.live_gain_db as f32);
            rig.control.ai.store(self.S.ai, Ordering::Relaxed);
            rig.control.hum.store(self.S.live_hum, Ordering::Relaxed);
            rig.control.auto_level.store(self.S.live_auto_level, Ordering::Relaxed);
            let s = match self.S.fxlevel.as_str() { "light" => 0, "strong" => 2, _ => 1 };
            rig.control.strength.store(s, Ordering::Relaxed);
        }
    }
    fn set_live_monitor(&mut self, on: bool) {
        self.live_monitor = on;
        if let Some(rig) = &mut self.live {
            if on && rig.monitor.is_none() {
                match make_monitor_player(rig.monitor_queue.clone()) {
                    Ok(p) => rig.monitor = Some(p),
                    Err(e) => { self.status = format!("Monitor failed: {e}"); self.live_monitor = false; }
                }
            } else if !on {
                rig.monitor = None;
            }
        }
    }

    // ---------- export ----------
    fn export_video(&mut self) {
        if self.exporting {
            self.export_cancel.store(true, Ordering::Relaxed);
            self.status = "Cancelling export…".into();
            return;
        }
        if self.recorder.is_some() { self.status = "Stop recording first.".into(); return; }
        if self.S.voice_on() {
            self.ensure_clean(AfterClean::ExportVideo);
            return;
        }
        if let Some(b) = self.buf.clone() {
            self.start_export_with(b);
        } else if self.has_audio() {
            return;
        } else {
            // free-talk animation without audio (like the original)
            let b = AudioBuffer { sr: 48000, channels: vec![vec![0.0; 48000]] };
            self.start_export_with(Arc::new(b));
        }
    }
    fn start_export_with(&mut self, source: Arc<AudioBuffer>) {
        let w = match self.get_window(false) { Some(w) => w, None => return };
        let (s, d) = w;
        self.stop_playback();
        let fps = self.S.fps_u();
        let (width, height) = mood_dims(self.S.size_u(), &self.S.aspect);
        let n_frames = (d * fps as f32).max(1.0) as usize;
        let segment = source.slice(s, s + d);
        let audio_opt = if self.buf.is_some() || self.S.voice_on() { Some(segment.clone()) } else { None };
        let env = envelope_from_buffer(&segment, 0.0, d, fps, self.S.sens as f32);
        let track = self.track_rel(s);
        let states = build_states(&self.S.mood.clone(), n_frames, Some(&env), 1,
            self.S.inten as f32, Some(&track), self.color_override().as_deref(), fps);
        let stem_base = self.audio_path.as_ref()
            .and_then(|p| p.file_stem()).map(|x| x.to_string_lossy().to_string())
            .unwrap_or_else(|| "talk".to_string());
        let moods: Vec<String> = track.iter().map(|(_, m)| m.clone()).collect();
        let label = if moods.iter().all(|m| *m == moods[0]) { moods[0].clone() } else { "animated".into() };
        let req = RenderRequest {
            states, fps, w: width, h: height,
            fmt: self.S.fmt.clone(), bg: self.bg_value(),
            out_dir: PathBuf::from(&self.S.outdir),
            stem: format!("{stem_base}_{label}"),
            audio: audio_opt, volume: self.S.vol as f32, save_wav: self.S.wav,
        };
        self.exporting = true;
        self.export_progress = Arc::new(AtomicU32::new(0));
        self.export_cancel = Arc::new(AtomicBool::new(false));
        let prog = self.export_progress.clone();
        let cancel = self.export_cancel.clone();
        self.status = "Rendering…".into();
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let r = render_video(&req, &prog, &cancel);
            let _ = tx.send(Msg::ExportDone(r));
        });
    }
    fn export_audio_to(&mut self, path: PathBuf) {
        if self.S.voice_on() {
            self.ensure_clean(AfterClean::ExportAudio(path));
            return;
        }
        if let Some(b) = self.buf.clone() {
            self.do_export_audio(b, &path);
        }
    }
    fn do_export_audio(&mut self, source: Arc<AudioBuffer>, dest: &Path) {
        let w = match self.get_window(false) { Some(w) => w, None => return };
        let (s, d) = w;
        let seg = source.slice(s, s + d);
        let vol = self.S.vol as f32;
        let dest2 = dest.to_path_buf();
        self.busy = true;
        self.status = "Exporting audio…".into();
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let mut chans = seg.channels.clone();
            for ch in chans.iter_mut() { for v in ch.iter_mut() { *v *= vol; } }
            limiter_offline(&mut chans, seg.sr as f32, -0.3);
            let buf2 = AudioBuffer { sr: seg.sr, channels: chans };
            let res = encode_audio(&dest2, &buf2).map(|_| dest2.clone());
            let _ = tx.send(Msg::AudioExportDone(res));
        });
    }

    // ---------- projects ----------
    fn project_json(&self) -> Json {
        let mut obj = match self.S.to_json_obj(None) { Json::Obj(p) => p, _ => Vec::new() };
        let audio = Json::Str(self.audio_path.clone().map(|p| p.to_string_lossy().to_string()).unwrap_or_default());
        obj.push(("audio".into(), audio));
        let mk: Vec<Json> = self.markers.iter().map(|(t, m)| Json::Arr(vec![Json::Num(*t as f64), Json::Str(m.clone())])).collect();
        obj.push(("markers".into(), Json::Arr(mk)));
        obj.push(("version".into(), Json::Num(2.0)));
        Json::Obj(obj)
    }
    fn save_project_to(&mut self, path: &Path) {
        // if the buffer was edited in memory, keep a copy of the audio next to the project
        if self.buf_dirty {
            if let Some(buf) = &self.buf {
                let stem = path.with_extension("").to_string_lossy().to_string();
                let dst = PathBuf::from(format!("{stem}_audio.wav"));
                if write_wav_file(&dst, buf, 16).is_ok() {
                    self.audio_path = Some(dst);
                    self.buf_dirty = false;
                }
            }
        }
        let text = self.project_json().to_string_pretty();
        match std::fs::write(path, text) {
            Ok(_) => {
                self.project = Some(path.to_path_buf());
                self.dirty = false;
                self.status = format!("Project saved: {}", path.display());
                if self.exit_after_save {
                    self.exit_after_save = false;
                    self.just_saved = true;
                }
            }
            Err(e) => self.error_text = Some(format!("Could not save the project.\n{e}")),
        }
    }
    fn open_project_file(&mut self, path: &Path) {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => { self.error_text = Some(format!("Could not read that project file.\n{e}")); return; }
        };
        let json = match JsonParser::parse(&text) {
            Some(j) => j,
            None => { self.error_text = Some("Could not read that project file.".into()); return; }
        };
        self.S.from_json(&json);
        let audio_s = json.get("audio").and_then(|v| v.as_str()).unwrap_or_default();
        let mut loaded = false;
        if !audio_s.is_empty() {
            let ap = PathBuf::from(&audio_s);
            if ap.is_file() {
                if let Ok(buf) = decode_file(&ap) {
                    self.load_buffer(buf, Some(ap), false);
                    self.buf_dirty = false;
                    loaded = true;
                }
            }
        }
        if !loaded && !audio_s.is_empty() {
            self.error_text = Some(format!("The audio file was not found:\n{audio_s}"));
        }
        let mut mk: Vec<(f32, String)> = Vec::new();
        if let Some(Json::Arr(items)) = json.get("markers") {
            for it in items {
                if let Json::Arr(pair) = it {
                    if pair.len() == 2 {
                        if let (Some(t), Some(m)) = (pair[0].as_f64(), pair[1].as_str()) {
                            if MOODS.iter().any(|mm| mm.name == m) { mk.push((t as f32, m)); }
                        }
                    }
                }
            }
        }
        mk.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        self.markers = mk;
        self.project = Some(path.to_path_buf());
        self.undo.clear(); self.redo.clear();
        self.fit_mode = true;
        self.dirty = false;
        self.status = format!("Project opened: {}", path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default());
    }

    fn update_title(&self, ctx: &egui::Context) {
        let name = self.project.as_ref()
            .map(|p| p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default())
            .unwrap_or_else(|| "untitled".into());
        let dot = if self.dirty { "  •" } else { "" };
        ctx.send_viewport_cmd(egui::ViewportCommand::Title(format!("Talking Logo Studio — {name}{dot}")));
    }

    fn request_close(&mut self) {
        if self.recorder.is_some() { self.stop_recording(true); }
        if self.exporting { self.export_cancel.store(true, Ordering::Relaxed); }
        if self.dirty && (!self.undo.is_empty() || !self.markers.is_empty()) && !self.busy && !self.exporting {
            self.confirm = Some((
                "Unsaved work".into(),
                "Save your project before closing?\n(Edited or recorded audio that isn't saved is lost.)".into(),
                ConfirmKind::CloseApp,
            ));
            self.close_requested = true;
            return;
        }
        self.exit_app();
    }
    fn exit_app(&mut self) {
        if self.recorder.is_some() { self.stop_recording(true); }
        if self.live.is_some() {
            if let Some(mut rig) = self.live.take() { stop_live(&mut rig); }
        }
        save_settings_file(&self.S);
        save_script_file(&self.script);
    }
}

impl App {
    // ---------- async message polling ----------
    fn poll_msgs(&mut self) {
        loop {
            match self.rx.try_recv() {
                Ok(Msg::EditDone { result, timemap, clear_markers, new_mood_at, turn_off_clean, label }) => {
                    self.busy = false;
                    if turn_off_clean { self.S.clean = false; self.S.closemic = false; }
                    match result {
                        Ok(buf) => self.finish_edit(buf, timemap, clear_markers, new_mood_at, label),
                        Err(e) => {
                            if e == "ALREADY" { self.status = "Already at the target level.".into(); }
                            else { self.error_text = Some(format!("Edit failed.\n{e}")); self.status = "Edit failed.".into(); }
                        }
                    }
                }
                Ok(Msg::PreviewDone { fx, orig, span, kind, region, timemap }) => {
                    self.pbusy = false;
                    let label = kind.label();
                    self.pending = Some(PendingPreview {
                        kind, region, timemap,
                        fx_buf: Arc::new(fx), orig_buf: Arc::new(orig),
                        span, which: 0,
                    });
                    self.status = format!("Preview: {label} ({:.1} s from {:.1} s) — nothing changes until you press Apply.", span.1 - span.0, span.0);
                    self.pv_play(0);
                }
                Ok(Msg::PreviewFailed(e)) => {
                    self.pbusy = false;
                    self.error_text = Some(format!("Preview failed.\n{e}"));
                    self.status = "Preview failed.".into();
                }
                Ok(Msg::CleanDone { key, buf, after }) => {
                    self.cleaning = false;
                    let b = Arc::new(buf);
                    self.cache_clean = Some((key, b.clone()));
                    self.status = "Voice cleaned.".into();
                    self.dispatch_after_clean(b, after);
                }
                Ok(Msg::CleanFailed(e)) => {
                    self.cleaning = false;
                    self.error_text = Some(format!("Cleanup failed.\n{e}"));
                }
                Ok(Msg::ExportDone(res)) => {
                    self.exporting = false;
                    match res {
                        Ok(_) => {
                            self.status = format!("Done! Saved in {}", self.S.outdir);
                            if let Some(xo) = find_on_path("xdg-open") {
                                let _ = Command::new(xo).arg(&self.S.outdir).stdout(Stdio::null()).stderr(Stdio::null()).spawn();
                            }
                        }
                        Err(e) => {
                            if e == "CANCELLED" { self.status = "Export stopped.".into(); }
                            else { self.error_text = Some(format!("Export failed.\n{e}")); self.status = "Export failed.".into(); }
                        }
                    }
                }
                Ok(Msg::AudioExportDone(res)) => {
                    self.busy = false;
                    match res {
                        Ok(p) => self.status = format!("Audio saved: {}", p.display()),
                        Err(e) => self.error_text = Some(format!("Audio export failed.\n{e}")),
                    }
                }
                Ok(Msg::AnalyzeDone(s)) => {
                    self.analyze_text = Some(s);
                    self.status = "Analysis done.".into();
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        }
    }

    fn poll_playback_frame(&mut self) {
        let info = match &self.play_info { Some(i) => (i.from, i.to, i.started, i.mode), None => return };
        let (from, to, started, mode) = info;
        let elapsed = started.elapsed().as_secs_f32();
        if mode == 0 {
            self.playhead = from + elapsed;
            let finished = self.playback.as_ref().map(|p| p.is_finished()).unwrap_or(false);
            if elapsed >= (to - from).max(0.0) || finished {
                if self.S.loop_ {
                    self.stop_playback();
                    self.restart_main_playback();
                } else {
                    self.stop_playback();
                    self.playhead = self.S.start_s();
                }
                return;
            }
            if !self.fit_mode {
                let span = (self.v1 - self.v0).max(0.05);
                if !(self.v0 <= self.playhead && self.playhead <= self.v1 - span * 0.05) {
                    let t = self.t_current();
                    self.v0 = (self.playhead - span * 0.1).clamp(0.0, (t - span).max(0.0));
                    self.v1 = self.v0 + span;
                }
            }
        } else {
            if elapsed >= (to - from).max(0.0) {
                if self.S.loop_ {
                    let w = if mode == 1 { 0 } else { 1 };
                    self.stop_playback();
                    self.pv_play(w);
                } else {
                    self.stop_playback();
                }
            }
        }
    }

    fn poll_frame_state(&mut self) {
        const PFPS: u32 = 30;
        if self.recorder.is_some() {
            let elapsed = self.rec_started.elapsed().as_secs_f32();
            let (rms, _) = self.recorder.as_ref().map(|r| r.level()).unwrap_or((0.0, 0.0));
            let e = if elapsed >= self.rec_lead { ((rms / 0.06).sqrt()).min(1.0) } else { 0.0 };
            let env = [e; 4];
            let states = build_states(&self.mood_at(0.0), 4, Some(&env), 1, self.S.inten as f32, None,
                self.color_override().as_deref(), PFPS);
            if let Some(s) = states.last() { self.frame_current = s.clone(); }
            return;
        }
        if self.playing() {
            if let (Some(info), Some(states)) = (&self.play_info, &self.play_states) {
                if info.mode == 0 {
                    let idx = (info.started.elapsed().as_secs_f32() * PFPS as f32) as usize;
                    if let Some(s) = states.get(idx.min(states.len().saturating_sub(1))) {
                        self.frame_current = s.clone();
                        return;
                    }
                }
            }
        }
        let env = [0.55f32; 8];
        let m = self.mood_at(self.playhead);
        let states = build_states(&m, 8, Some(&env), 1, self.S.inten as f32, None,
            self.color_override().as_deref(), PFPS);
        if let Some(s) = states.last() { self.frame_current = s.clone(); }
    }

    // ---------- helpers for keyboard ----------
    fn t_current(&self) -> f32 {
        (self.audio_len.max(self.S.start_s() + self.S.dur_s()).max(self.sil_secs())).max(1.0)
    }
    fn seek(&mut self, t: f32) {
        self.playhead = t.clamp(0.0, self.t_current());
    }
    fn restart_main_playback(&mut self) {
        if self.S.voice_on() {
            if let Some((_, b)) = self.cache_clean.clone() {
                self.start_play_with(&b, None);
                return;
            }
        }
        if let Some(b) = self.buf.clone() {
            self.start_play_with(&b, None);
        }
    }
    fn zoom(&mut self, factor: f32) {
        let t = self.t_current();
        let span = (self.v1 - self.v0).max(0.05);
        let anchor = if self.playhead >= self.v0 && self.playhead <= self.v1 { self.playhead } else { (self.v0 + self.v1) / 2.0 };
        let ns = (span * factor).clamp(0.5, t.max(0.5));
        let fr = (anchor - self.v0) / span;
        self.v0 = (anchor - fr * ns).clamp(0.0, (t - ns).max(0.0));
        self.v1 = self.v0 + ns;
        self.fit_mode = ns >= t - 1e-6;
    }
    fn zoom_at(&mut self, factor: f32, anchor: f32) {
        let t = self.t_current();
        let span = (self.v1 - self.v0).max(0.05);
        let ns = (span * factor).clamp(0.5, t.max(0.5));
        let fr = (anchor - self.v0) / span;
        self.v0 = (anchor - fr * ns).clamp(0.0, (t - ns).max(0.0));
        self.v1 = self.v0 + ns;
        self.fit_mode = ns >= t - 1e-6;
    }
    fn select_all(&mut self) {
        if self.has_audio() {
            self.esel = Some((0.0, self.audio_len));
        }
    }
    fn set_in(&mut self) {
        let s = self.S.start_s(); let d = self.S.dur_s();
        self.push_undo();
        let nsv = self.playhead.min(s + d - 0.5).max(0.0);
        self.S.dur = format!("{:.2}", (s + d - nsv).max(0.5));
        self.S.start = format!("{nsv:.2}");
    }
    fn set_out(&mut self) {
        self.push_undo();
        let s = self.S.start_s();
        self.S.dur = format!("{:.2}", (self.playhead - s).max(0.5));
    }
    fn to_start(&mut self) {
        let w = self.get_window(true);
        self.seek(w.map(|(s, _)| s).unwrap_or(0.0));
        if self.playing() { self.restart_main_playback(); }
    }

    fn process_keys(&mut self, ctx: &egui::Context) {
        let events = ctx.input(|i| i.events.clone());
        let focused = ctx.memory(|m| m.focused().is_some());
        for ev in events {
            let (key, mods) = match ev {
                egui::Event::Key { key, pressed: true, modifiers, .. } => (key, modifiers),
                _ => continue,
            };
            let ctrl = mods.ctrl || mods.command;
            if key == egui::Key::F1 {
                self.help_open = true;
                continue;
            }
            if ctrl {
                match key {
                    egui::Key::Z if mods.shift => { if !focused { self.do_redo(); } }
                    egui::Key::Z => { if !focused { self.do_undo(); } }
                    egui::Key::Y => { if !focused { self.do_redo(); } }
                    egui::Key::X => { if !focused { self.op_cut(); } }
                    egui::Key::C => { if !focused { self.op_copy(); } }
                    egui::Key::V => { if !focused { self.op_paste(); } }
                    egui::Key::A => { if !focused { self.select_all(); } }
                    egui::Key::S => self.flow_save_project(false),
                    egui::Key::O => {
                        if mods.shift { self.flow_open_project(); } else { self.flow_open_audio(); }
                    }
                    egui::Key::E => self.export_video(),
                    _ => {}
                }
                continue;
            }
            if key == egui::Key::Escape {
                if self.mood_menu.is_some() { self.mood_menu = None; }
                else if self.dialog != Dialog::None { self.dialog = Dialog::None; }
                else if self.pending.is_some() { self.pv_cancel(false); }
                else { self.esel = None; }
                continue;
            }
            if focused { continue; }
            match key {
                egui::Key::Space => {
                    if mods.shift { self.play_selection(); } else { self.toggle_play(); }
                }
                egui::Key::Enter => { if self.pending.is_some() { self.pv_apply(); } }
                egui::Key::R => self.toggle_record(),
                egui::Key::M => self.add_marker(self.playhead, &self.S.tlmood.clone()),
                egui::Key::Delete | egui::Key::Backspace => {
                    if let Some(i) = self.sel_marker { if i >= 0 { self.del_marker(); } else if self.esel.is_some() { self.op_cut(); } }
                    else if self.esel.is_some() { self.op_cut(); }
                }
                egui::Key::ArrowLeft => {
                    let d = if mods.shift { 5.0 } else { 1.0 };
                    let was = self.playing();
                    self.seek(self.playhead - d);
                    if was { self.restart_main_playback(); }
                }
                egui::Key::ArrowRight => {
                    let d = if mods.shift { 5.0 } else { 1.0 };
                    let was = self.playing();
                    self.seek(self.playhead + d);
                    if was { self.restart_main_playback(); }
                }
                egui::Key::Home => self.to_start(),
                egui::Key::End => {
                    let t = self.S.start_s() + self.S.dur_s();
                    let was = self.playing();
                    self.seek(t);
                    if was { self.restart_main_playback(); }
                }
                egui::Key::I => self.set_in(),
                egui::Key::O => self.set_out(),
                egui::Key::Plus | egui::Key::Equals => self.zoom(0.6),
                egui::Key::Minus => self.zoom(1.0 / 0.6),
                egui::Key::Num0 => { self.fit_mode = true; }
                _ => {}
            }
        }
    }

    // ---------- file-dialog flows (native when available, built-in otherwise) ----------
    fn flow_open_audio(&mut self) {
        if have_native_dialog() {
            if let Some(p) = dialog_open("Choose audio", AUDIO_FILTER) { self.open_audio_file(&p); }
        } else {
            self.dialog = Dialog::OpenAudio;
            self.path_text.clear();
        }
    }
    fn flow_open_project(&mut self) {
        if have_native_dialog() {
            if let Some(p) = dialog_open("Open project", PROJECT_FILTER) { self.open_project_file(&p); }
        } else {
            self.dialog = Dialog::OpenProject;
            self.path_text.clear();
        }
    }
    fn flow_save_project(&mut self, as_new: bool) {
        if !as_new {
            if let Some(p) = self.project.clone() {
                self.save_project_to(&p);
                return;
            }
        }
        if have_native_dialog() {
            if let Some(p) = dialog_save("Save project", "my_video.tlproj", PROJECT_FILTER) {
                self.save_project_to(&p);
            }
        } else {
            self.dialog = Dialog::SaveProjectAs;
            self.path_text = "my_video.tlproj".into();
        }
    }
    fn flow_save_audio_as(&mut self) {
        if !self.has_audio() { return; }
        if have_native_dialog() {
            if let Some(p) = dialog_save("Export audio", "my_voice.wav", "WAV audio | *.wav") {
                self.export_audio_to(p);
            }
        } else {
            self.dialog = Dialog::SaveAudioAs;
            self.path_text = "my_voice.wav".into();
        }
    }
    fn flow_insert_file(&mut self) {
        if have_native_dialog() {
            if let Some(p) = dialog_open("Insert audio file at the playhead", "Audio files | *.wav *.mp3 *.m4a *.ogg *.flac *.opus *.aac *.mp4") {
                self.insert_file_at_playhead(p);
            }
        } else {
            self.dialog = Dialog::InsertFile;
            self.path_text.clear();
        }
    }
    fn flow_pick_dir(&mut self) {
        if have_native_dialog() {
            if let Some(p) = dialog_dir(&self.S.outdir) {
                self.S.outdir = p.to_string_lossy().to_string();
            }
        } else {
            self.dialog = Dialog::PickFolder;
            self.path_text = self.S.outdir.clone();
        }
    }

    fn dialog_confirm_path(&mut self) {
        let p = PathBuf::from(self.path_text.trim());
        match self.dialog {
            Dialog::OpenAudio => self.open_audio_file(&p),
            Dialog::OpenProject => self.open_project_file(&p),
            Dialog::SaveProjectAs => {
                let p = if p.extension().is_none() { p.with_extension("tlproj") } else { p };
                self.save_project_to(&p);
            }
            Dialog::SaveAudioAs => self.export_audio_to(p),
            Dialog::InsertFile => self.insert_file_at_playhead(p),
            Dialog::PickFolder => { self.S.outdir = self.path_text.trim().to_string(); }
            Dialog::FadeIn | Dialog::FadeOut | Dialog::Pauses => {
                let v: f32 = self.path_text.trim().parse().unwrap_or(0.0);
                let dlg = self.dialog;
                self.dialog = Dialog::None;
                match dlg {
                    Dialog::FadeIn => { if v > 0.0 { if let Some(r) = self.fx_region() { self.fx_apply_region(FxKind::FadeIn(v.min(r.1 - r.0)), r); } } }
                    Dialog::FadeOut => { if v > 0.0 { if let Some(r) = self.fx_region() { self.fx_apply_region(FxKind::FadeOut(v.min(r.1 - r.0)), r); } } }
                    Dialog::Pauses => {
                        if v >= 0.2 {
                            if !self.markers.is_empty() {
                                self.confirm = Some(("Remove long pauses".into(),
                                    "This changes the timing of everything after the first pause, so your mood changes will be removed. Continue?".into(),
                                    ConfirmKind::RemovePauses(v)));
                            } else {
                                self.remove_pauses(v);
                            }
                        } else {
                            self.status = "Minimum pause is 0.2 s.".into();
                        }
                    }
                    _ => {}
                }
                return;
            }
            Dialog::None => {}
        }
        self.dialog = Dialog::None;
    }

    fn fx_apply_region(&mut self, kind: FxKind, region: (f32, f32, bool)) {
        if self.S.prev {
            self.start_preview(kind, region);
        } else {
            self.commit_fx_now(kind, region);
        }
    }

    fn fx_analyze(&mut self) {
        let region = match self.fx_region() { Some(r) => r, None => return };
        let buf = self.buf.clone().unwrap();
        let title = if region.2 { "Audio report — selection".to_string() } else { "Audio report — whole audio".to_string() };
        self.status = "Analyzing…".into();
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let seg = if region.2 { buf.slice(region.0, region.1) } else { (*buf).clone() };
            let m = measure_buffer(&seg);
            let txt = report(m, &title);
            let _ = tx.send(Msg::AnalyzeDone(txt));
        });
    }

    // ---------- mascot preview painter ----------
    fn draw_mascot(&self, ui: &mut egui::Ui) {
        let avail_w = ui.available_width().max(120.0);
        let (mut pw, ph) = match self.S.aspect.as_str() {
            "wide" => (480.0f32, 270.0f32),
            "tall" => (260.0f32, 462.0f32),
            _ => (400.0f32, 400.0f32),
        };
        let nat_w = pw;
        if pw > avail_w { let s = avail_w / pw; pw *= s; }
        let rect_h = ph * (pw / nat_w);
        let (rect, _resp) = ui.allocate_exact_size(egui::Vec2::new(pw, rect_h), egui::Sense::hover());
        let p = ui.painter();
        let st = &self.frame_current;
        let col = egui::Color32::from_rgb(st.col.0.clamp(0.0, 255.0) as u8, st.col.1.clamp(0.0, 255.0) as u8, st.col.2.clamp(0.0, 255.0) as u8);
        if self.S.fmt == "webm" {
            let cs = 16.0f32;
            let mut yy = rect.top();
            let mut row = 0;
            while yy < rect.bottom() {
                let mut xx = rect.left();
                let mut cix = 0;
                while xx < rect.right() {
                    let c = if (row + cix) % 2 == 0 { COL_CHK_A } else { COL_CHK_B };
                    let cell = egui::Rect::from_min_size(egui::Pos2::new(xx, yy), egui::Vec2::new(cs, cs));
                    p.rect_filled(cell.intersect(rect), egui::CornerRadius::same(0), c);
                    xx += cs; cix += 1;
                }
                yy += cs; row += 1;
            }
        } else {
            let (r, g, b) = self.bg_rgb();
            p.rect_filled(rect, egui::CornerRadius::same(4), egui::Color32::from_rgb(r, g, b));
        }
        let (x0, y0, vw, _vh) = mascot_viewbox(rect.width(), rect.height());
        let k = rect.width() / vw;
        let xm = |x: f32| rect.left() + (x - x0) * k;
        let ym = |y: f32| rect.top() + (y - y0 + st.bob) * k;
        let seg = |p: &egui::Painter, a: egui::Pos2, b: egui::Pos2, wdt: f32, c: egui::Color32| {
            p.add(egui::Shape::line_segment([a, b], egui::Stroke::new(wdt, c)));
            p.circle_filled(a, wdt / 2.0, c);
            p.circle_filled(b, wdt / 2.0, c);
        };
        if st.sw > 0.02 {
            let ctrl: [(f32, f32); 6] = [(1260.0, 640.0), (1232.0, 695.0), (1236.0, 722.0), (1260.0, 732.0), (1284.0, 722.0), (1288.0, 695.0)];
            let mut pts: Vec<egui::Pos2> = Vec::new();
            let n = ctrl.len();
            for i in 0..n {
                let p0 = ctrl[(i + n - 1) % n];
                let p1 = ctrl[i];
                let p2 = ctrl[(i + 1) % n];
                let p3 = ctrl[(i + 2) % n];
                for sidx in 0..6 {
                    let t = sidx as f32 / 6.0;
                    let t2 = t * t; let t3 = t2 * t;
                    let x = 0.5 * ((2.0 * p1.0) + (-p0.0 + p2.0) * t + (2.0 * p0.0 - 5.0 * p1.0 + 4.0 * p2.0 - p3.0) * t2 + (-p0.0 + 3.0 * p1.0 - 3.0 * p2.0 + p3.0) * t3);
                    let y = 0.5 * ((2.0 * p1.1) + (-p0.1 + p2.1) * t + (2.0 * p0.1 - 5.0 * p1.1 + 4.0 * p2.1 - p3.1) * t2 + (-p0.1 + 3.0 * p1.1 - 3.0 * p2.1 + p3.1) * t3);
                    pts.push(egui::Pos2::new(xm(x), ym(y + st.swd)));
                }
            }
            p.add(egui::Shape::convex_polygon(pts, col.gamma_multiply(st.sw.min(1.0)), egui::Stroke::NONE));
        }
        let brow = |cx: f32, cy: f32, ang: f32| -> Vec<egui::Pos2> {
            let a = ang.to_radians();
            let (ca, sa) = (a.cos(), a.sin());
            [(-115.0f32, 30.0f32), (0.0, -30.0), (115.0, 30.0)].iter()
                .map(|&(x, y)| egui::Pos2::new(xm(cx + x * ca - y * sa), ym(cy + x * sa + y * ca))).collect()
        };
        let bl = brow(560.0 + st.jx, 660.0 + st.y_l + st.jy, st.r_l);
        let br = brow(1070.0 - st.jx, 660.0 + st.y_r - st.jy, -st.r_r);
        let bw = 62.0 * k;
        seg(&p, bl[0], bl[1], bw, col);
        seg(&p, bl[1], bl[2], bw, col);
        seg(&p, br[0], br[1], bw, col);
        seg(&p, br[1], br[2], bw, col);
        let mm = |x: f32, y: f32| egui::Pos2::new(xm(825.0 + (x - 825.0) * st.mx + st.mdx), ym(1310.0 + (y - 1310.0) * st.my));
        let mw = 78.0 * k;
        for (a, b) in [((890.0, 815.0), (615.0, 1305.0)), ((890.0, 815.0), (1015.0, 1310.0)), ((665.0, 1140.0), (940.0, 1095.0))] {
            seg(&p, mm(a.0, a.1), mm(b.0, b.1), mw, col);
        }
        p.rect_stroke(rect, egui::CornerRadius::same(4), egui::Stroke::new(1.0, COL_LINE), egui::StrokeKind::Inside);
    }

    // ---------- timeline ----------
    fn draw_timeline(&mut self, ui: &mut egui::Ui) {
        const PAD: f32 = 14.0;
        const RULER_H: f32 = 18.0;
        const W0: f32 = 22.0;
        const W1: f32 = 104.0;
        const M0: f32 = 112.0;
        const M1: f32 = 150.0;
        const HH: f32 = 160.0;
        let avail_w = ui.available_width().max(200.0);
        let (rect, resp) = ui.allocate_exact_size(egui::Vec2::new(avail_w, HH), egui::Sense::click_and_drag());
        let tw = rect.width();
        let s_part = self.S.start_s();
        let d_part = self.S.dur_s().max(0.5);
        let t_total = self.t_current();
        if self.fit_mode {
            self.v0 = 0.0; self.v1 = t_total;
        } else {
            let span = (self.v1 - self.v0).clamp(0.05, t_total);
            self.v0 = self.v0.clamp(0.0, (t_total - span).max(0.0));
            self.v1 = self.v0 + span;
        }
        let (v0, v1) = (self.v0, self.v1);
        let span = (v1 - v0).max(0.05);
        let t2x = |t: f32| rect.left() + PAD + (t - v0) / span * (tw - 2.0 * PAD).max(1.0);
        let x2t = |x: f32| (v0 + (x - rect.left() - PAD) / (tw - 2.0 * PAD).max(1.0) * span).clamp(0.0, t_total);
        let p = ui.painter();
        p.rect_filled(rect, egui::CornerRadius::same(6), egui::Color32::from_rgb(0x12, 0x0b, 0x1e));
        p.rect_stroke(rect, egui::CornerRadius::same(6), egui::Stroke::new(1.0, COL_LINE), egui::StrokeKind::Inside);
        let steps = [0.1f32, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0];
        let step = steps.iter().copied().find(|&x| (v1 - v0) / x <= (tw - 2.0 * PAD) / 80.0).unwrap_or(1200.0);
        let mut tick = (v0 / step).ceil() * step;
        while tick <= v1 + 1e-6 {
            let x = t2x(tick);
            p.line_segment([egui::Pos2::new(x, rect.top() + RULER_H - 6.0), egui::Pos2::new(x, rect.top() + RULER_H)],
                egui::Stroke::new(1.0, egui::Color32::from_rgb(0x5a, 0x4a, 0x7d)));
            let lbl = if step >= 1.0 { fmt_t(tick).trim_end_matches(".0").to_string() } else { fmt_t(tick) };
            p.text(egui::Pos2::new(x + 3.0, rect.top() + 8.0), egui::Align2::LEFT_CENTER, lbl,
                egui::FontId::proportional(10.0), COL_FAINT);
            tick += step;
        }
        p.line_segment([egui::Pos2::new(rect.left() + PAD, rect.top() + RULER_H), egui::Pos2::new(rect.right() - PAD, rect.top() + RULER_H)],
            egui::Stroke::new(1.0, COL_LINE));
        let sil = self.sil_secs();
        if sil > 0.0 {
            let r = egui::Rect::from_min_max(
                egui::Pos2::new(t2x(0.0), rect.top() + W0),
                egui::Pos2::new(t2x(sil.min(t_total)), rect.top() + W1));
            p.rect_filled(r, egui::CornerRadius::same(2), egui::Color32::from_rgb(0x24, 0x17, 0x42));
            p.rect_stroke(r, egui::CornerRadius::same(2), egui::Stroke::new(1.0, egui::Color32::from_rgb(0x5a, 0x4a, 0x7d)), egui::StrokeKind::Inside);
        }
        let mid = rect.top() + (W0 + W1) / 2.0;
        let half = (W1 - W0) / 2.0 - 3.0;
        p.line_segment([egui::Pos2::new(rect.left() + PAD, mid), egui::Pos2::new(rect.right() - PAD, mid)],
            egui::Stroke::new(1.0, egui::Color32::from_rgb(0x35, 0x27, 0x56)));
        let xa = t2x(v0.max(0.0));
        let xb = t2x(v1.min(self.audio_len.max(v1)));
        let px = (xb - xa).max(0.0) as usize;
        if let Some(wave) = &self.wave8k {
            if self.S.view == "spec" && px >= 8 {
                let hgt = (W1 - W0) as usize;
                let key = format!("{:?}|{}|{}|{}|{}", self.audio_path, v0.to_bits(), v1.to_bits(), px, hgt);
                let mut drew = false;
                if self.spec_key.as_deref() == Some(key.as_str()) {
                    if let Some(tex) = &self.spec_texture {
                        let r = egui::Rect::from_min_max(egui::Pos2::new(xa, rect.top() + W0), egui::Pos2::new(xb, rect.top() + W1));
                        p.image(tex.id(), r, egui::Rect::from_min_max(egui::Pos2::ZERO, egui::Pos2::new(1.0, 1.0)), egui::Color32::WHITE);
                        drew = true;
                    }
                }
                if !drew {
                    if let Some(rgba) = spectrogram_rgba(wave, v0, v1, self.audio_len, px, hgt) {
                        let img = egui::ColorImage::from_rgba_unmultiplied([px, hgt], &rgba);
                        match &mut self.spec_texture {
                            Some(tex) => tex.set(img, egui::TextureOptions::LINEAR),
                            None => {
                                self.spec_texture = Some(ui.ctx().load_texture("spectrogram", img, egui::TextureOptions::LINEAR));
                            }
                        }
                        self.spec_key = Some(key);
                        if let Some(tex) = &self.spec_texture {
                            let r = egui::Rect::from_min_max(egui::Pos2::new(xa, rect.top() + W0), egui::Pos2::new(xb, rect.top() + W1));
                            p.image(tex.id(), r, egui::Rect::from_min_max(egui::Pos2::ZERO, egui::Pos2::new(1.0, 1.0)), egui::Color32::WHITE);
                            drew = true;
                        }
                    }
                }
                if !drew {
                    self.draw_wave_peaks(&p, rect, xa, xb, mid, half, v0, v1);
                }
            } else {
                self.draw_wave_peaks(&p, rect, xa, xb, mid, half, v0, v1);
            }
        } else {
            p.text(egui::Pos2::new(rect.center().x, mid), egui::Align2::CENTER_CENTER,
                "No audio yet — drop a file or press R to record", egui::FontId::proportional(14.0), COL_FAINT);
        }
        if sil > 0.0 {
            let txt = if self.S.cut { "silent intro (cut)" } else { "silent intro (kept)" };
            p.text(egui::Pos2::new(t2x(0.0) + 5.0, rect.top() + W0 + 8.0), egui::Align2::LEFT_CENTER, txt,
                egui::FontId::proportional(10.0), COL_DIM);
        }
        let xs = t2x(s_part);
        let xe = t2x(s_part + d_part);
        let dim = egui::Color32::from_rgba_unmultiplied(0, 0, 0, 110);
        if xs > rect.left() + PAD {
            p.rect_filled(egui::Rect::from_min_max(egui::Pos2::new(rect.left() + PAD, rect.top() + W0), egui::Pos2::new(xs, rect.top() + W1)), egui::CornerRadius::same(0), dim);
        }
        if xe < rect.right() - PAD {
            p.rect_filled(egui::Rect::from_min_max(egui::Pos2::new(xe, rect.top() + W0), egui::Pos2::new(rect.right() - PAD, rect.top() + W1)), egui::CornerRadius::same(0), dim);
        }
        if self.S.cut && sil > s_part {
            let r = egui::Rect::from_min_max(egui::Pos2::new(xs, rect.top() + W0), egui::Pos2::new(t2x(sil.min(s_part + d_part)), rect.top() + W1));
            p.rect_filled(r, egui::CornerRadius::same(0), egui::Color32::from_rgba_unmultiplied(196, 68, 68, 60));
        }
        if let Some((a, b)) = self.esel {
            let r = egui::Rect::from_min_max(egui::Pos2::new(t2x(a), rect.top() + W0), egui::Pos2::new(t2x(b), rect.top() + W1));
            p.rect_filled(r, egui::CornerRadius::same(0), egui::Color32::from_rgba_unmultiplied(91, 141, 239, 55));
            p.rect_stroke(r, egui::CornerRadius::same(0), egui::Stroke::new(2.0, COL_SEL), egui::StrokeKind::Inside);
        }
        for hx in [xs, xe] {
            p.line_segment([egui::Pos2::new(hx, rect.top() + W0 - 2.0), egui::Pos2::new(hx, rect.top() + W1 + 2.0)],
                egui::Stroke::new(2.0, COL_ACC));
            let hr = egui::Rect::from_min_size(egui::Pos2::new(hx - 5.0, rect.top() + W0 - 5.0), egui::Vec2::new(10.0, 14.0));
            p.rect_filled(hr, egui::CornerRadius::same(3), COL_ACC);
        }
        p.text(egui::Pos2::new(rect.left() + PAD, rect.top() + M0 - 6.0), egui::Align2::LEFT_CENTER, "MOOD",
            egui::FontId::proportional(10.0), COL_FAINT);
        let mut track: Vec<(f32, String)> = vec![(0.0, self.S.mood.clone())];
        let mut mk = self.markers.clone();
        mk.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        track.extend(mk.iter().cloned());
        for i in 0..track.len() {
            let t0 = track[i].0;
            let t1 = if i + 1 < track.len() { track[i + 1].0 } else { t_total };
            let name = &track[i].1;
            let mcol = col32_hex(mood_by_name(name).col);
            let on = (self.sel_marker == Some(-1) && i == 0) || (self.sel_marker == Some(i as i32 - 1) && i > 0);
            let bx0 = t2x(t0);
            let bx1 = t2x(t1);
            if bx1 < rect.left() + PAD - 5.0 || bx0 > rect.right() { continue; }
            let r = egui::Rect::from_min_max(
                egui::Pos2::new(bx0 + 1.0, rect.top() + M0),
                egui::Pos2::new(bx1 - 1.0, rect.top() + M1));
            let fillc = mix_col(mcol, egui::Color32::from_rgb(0x12, 0x0b, 0x1e), 0.45);
            p.rect_filled(r, egui::CornerRadius::same(7), fillc);
            p.rect_stroke(r, egui::CornerRadius::same(7),
                egui::Stroke::new(if on { 2.0 } else { 1.0 }, if on { egui::Color32::WHITE } else { mcol }),
                egui::StrokeKind::Inside);
            if r.width() > 34.0 {
                p.text(egui::Pos2::new(r.left() + 8.0, r.center().y), egui::Align2::LEFT_CENTER, name.clone(),
                    egui::FontId::proportional(12.0), egui::Color32::WHITE);
            }
        }
        let phx = t2x(self.playhead);
        if phx >= rect.left() && phx <= rect.right() {
            p.line_segment([egui::Pos2::new(phx, rect.top()), egui::Pos2::new(phx, rect.bottom())],
                egui::Stroke::new(2.0, COL_RED));
            let tri = vec![
                egui::Pos2::new(phx - 6.0, rect.top()),
                egui::Pos2::new(phx + 6.0, rect.top()),
                egui::Pos2::new(phx, rect.top() + 10.0),
            ];
            p.add(egui::Shape::convex_polygon(tri, COL_RED, egui::Stroke::NONE));
        }
        // ---- interaction ----
        let mods = ui.ctx().input(|i| i.modifiers);
        if resp.hovered() {
            let delta = ui.ctx().input(|i| i.smooth_scroll_delta());
            if delta.y != 0.0 {
                if mods.ctrl {
                    let f = if delta.y > 0.0 { 1.0 / 1.25 } else { 1.25 };
                    self.vz = (self.vz * f).clamp(1.0, 16.0);
                } else if mods.shift {
                    let d = span * 0.15 * if delta.y > 0.0 { -1.0 } else { 1.0 };
                    self.v0 = (self.v0 + d).clamp(0.0, (t_total - span).max(0.0));
                    self.v1 = self.v0 + span;
                    self.fit_mode = false;
                } else if let Some(mp) = resp.interact_pointer_pos() {
                    let anchor = x2t(mp.x);
                    let f = (-delta.y * 0.0012).exp().clamp(0.75, 1.35);
                    self.zoom_at(f, anchor);
                }
            }
        }
        if resp.drag_started() {
            if let Some(mp) = resp.interact_pointer_pos() {
                let lp = mp - rect.min;
                let t = x2t(mp.x);
                if lp.y >= M0 && lp.y <= M1 {
                    let mut grabbed = false;
                    let mut sorted = self.markers.clone();
                    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                    for (i, (mt, _)) in sorted.iter().enumerate() {
                        if (mp.x - t2x(*mt)).abs() < 7.0 {
                            self.push_undo();
                            self.drag = DragState::Marker(i);
                            self.sel_marker = Some(i as i32);
                            self.S.tlmood = sorted[i].1.clone();
                            grabbed = true;
                            break;
                        }
                    }
                    if !grabbed {
                        let mut sel: i32 = -1;
                        for (i, (mt, _)) in sorted.iter().enumerate() {
                            if *mt <= t { sel = i as i32; }
                        }
                        self.sel_marker = Some(sel);
                        self.S.tlmood = if sel == -1 { self.S.mood.clone() } else { sorted[sel as usize].1.clone() };
                        self.drag = DragState::None;
                    }
                } else {
                    let ns = (mp.x - t2x(s_part)).abs() < 9.0;
                    let ne = (mp.x - t2x(s_part + d_part)).abs() < 9.0;
                    if (ns || ne) && !mods.shift {
                        self.push_undo();
                        self.drag = if ns { DragState::StartTrim } else { DragState::EndTrim };
                    } else if lp.y >= W0 && lp.y <= W1 {
                        if mods.shift {
                            self.drag = DragState::Esel { anchor_t: t };
                            self.esel = Some((t, t));
                        } else {
                            self.drag = DragState::Pending { anchor_t: t, start_px: lp.x };
                        }
                    } else {
                        self.drag = DragState::Seek;
                        self.seek(t);
                    }
                }
            }
        }
        if resp.dragged() {
            if let Some(mp) = resp.interact_pointer_pos() {
                let lp = mp - rect.min;
                let t = x2t(mp.x);
                match self.drag {
                    DragState::Pending { anchor_t, start_px } => {
                        if (lp.x - start_px).abs() >= 4.0 {
                            self.drag = DragState::Esel { anchor_t };
                            self.esel = Some((anchor_t.min(t), anchor_t.max(t)));
                        }
                    }
                    DragState::Seek => self.seek(t),
                    DragState::StartTrim => {
                        let s = self.S.start_s(); let d = self.S.dur_s();
                        let nsv = t.clamp(0.0, (s + d - 0.5).max(0.0));
                        self.S.dur = format!("{:.2}", (s + d - nsv).max(0.5));
                        self.S.start = format!("{nsv:.2}");
                    }
                    DragState::EndTrim => {
                        let s = self.S.start_s();
                        self.S.dur = format!("{:.2}", (t - s).max(0.5));
                    }
                    DragState::Esel { anchor_t } => {
                        self.esel = Some((anchor_t.min(t), anchor_t.max(t)));
                    }
                    DragState::Marker(idx) => {
                        let mut mk = self.markers.clone();
                        mk.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                        if idx < mk.len() {
                            let lo = if idx > 0 { mk[idx - 1].0 + 0.1 } else { 0.1 };
                            let hi = if idx + 1 < mk.len() { mk[idx + 1].0 - 0.1 } else { t_total - 0.1 };
                            let nt = ((t.clamp(lo, hi.max(lo))) * 100.0).round() / 100.0;
                            mk[idx].0 = nt;
                            self.markers = mk;
                        }
                    }
                    _ => {}
                }
            }
        }
        if resp.drag_stopped() {
            match self.drag {
                DragState::Seek => {
                    if self.playing() { self.restart_main_playback(); }
                }
                DragState::Pending { anchor_t, .. } => {
                    self.esel = None;
                    self.seek(anchor_t);
                    if self.playing() { self.restart_main_playback(); }
                }
                DragState::Esel { .. } => {
                    if let Some((a, b)) = self.esel {
                        if b - a < 0.05 { self.esel = None; }
                    }
                }
                _ => {}
            }
            self.drag = DragState::None;
        }
        if resp.secondary_clicked() {
            if let Some(mp) = resp.interact_pointer_pos() {
                let lp = mp - rect.min;
                if lp.y >= M0 && lp.y <= M1 {
                    let t = x2t(mp.x);
                    let mut sel: i32 = -1;
                    let mut mk = self.markers.clone();
                    mk.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                    for (i, (mt, _)) in mk.iter().enumerate() {
                        if *mt <= t { sel = i as i32; }
                    }
                    self.sel_marker = Some(sel);
                    self.mood_menu = Some(MoodMenu { pos: mp, time: t, block: sel });
                }
            }
        }
        if resp.double_clicked() {
            if let Some(mp) = resp.interact_pointer_pos() {
                let lp = mp - rect.min;
                if lp.y >= W0 && lp.y <= W1 && self.has_audio() {
                    self.select_all();
                }
            }
        }
    }

    fn draw_wave_peaks(&self, p: &egui::Painter, rect: egui::Rect, xa: f32, xb: f32, mid: f32, half: f32, v0: f32, v1: f32) {
        let wave = match &self.wave8k { Some(w) => w, None => return };
        let px = (xb - xa) as usize;
        if px < 2 { return; }
        let peaks = peaks_for_view(wave, v0, v1, self.audio_len, px);
        let step = (xb - xa) / px.max(1) as f32;
        for (i, pk) in peaks.iter().enumerate() {
            let a = (pk * self.vz / self.wscale).clamp(0.0, 1.0) * half + 0.6;
            let x = xa + i as f32 * step;
            let r = egui::Rect::from_min_max(egui::Pos2::new(x, mid - a), egui::Pos2::new(x + step.max(1.0), mid + a));
            p.rect_filled(r, egui::CornerRadius::same(0), COL_WAVE);
        }
        let _ = rect;
    }

    fn draw_scrollbar(&mut self, ui: &mut egui::Ui) {
        let t = self.t_current();
        let (rect, resp) = ui.allocate_exact_size(egui::Vec2::new(ui.available_width(), 12.0), egui::Sense::click_and_drag());
        let p = ui.painter();
        p.rect_filled(rect, egui::CornerRadius::same(6), COL_PANEL);
        let span = (self.v1 - self.v0).max(0.05);
        let tx0 = rect.left() + (self.v0 / t) * rect.width();
        let tx1 = rect.left() + (self.v1 / t) * rect.width();
        let thumb = egui::Rect::from_min_max(egui::Pos2::new(tx0, rect.top() + 2.0), egui::Pos2::new(tx1.max(tx0 + 8.0), rect.bottom() - 2.0));
        p.rect_filled(thumb, egui::CornerRadius::same(6), COL_ACC);
        if resp.drag_started() {
            if let Some(mp) = resp.interact_pointer_pos() {
                self.drag = DragState::ScrollBar { grab_dx: mp.x - tx0 };
            }
        }
        if resp.dragged() {
            if let (Some(mp), DragState::ScrollBar { grab_dx }) = (resp.interact_pointer_pos(), self.drag) {
                let frac = ((mp.x - grab_dx - rect.left()) / rect.width()).clamp(0.0, 1.0);
                self.v0 = (frac * t).clamp(0.0, (t - span).max(0.0));
                self.v1 = self.v0 + span;
                self.fit_mode = false;
            }
        }
        if resp.drag_stopped() { self.drag = DragState::None; }
        if resp.clicked() {
            if let Some(mp) = resp.interact_pointer_pos() {
                let frac = ((mp.x - rect.left()) / rect.width()).clamp(0.0, 1.0);
                self.v0 = (frac * t - span / 2.0).clamp(0.0, (t - span).max(0.0));
                self.v1 = self.v0 + span;
                self.fit_mode = false;
            }
        }
    }
}

const MOOD_NAMES: [&str; 12] = ["neutral", "happy", "angry", "nervous", "tired", "surprised",
    "sad", "confused", "thinking", "skeptical", "hyped", "glitch"];

fn db_of(p: f32) -> f32 { 20.0 * p.max(1e-6).log10() }

impl App {
    fn fx_button(&mut self, ui: &mut egui::Ui, label: &str, kind: FxKind) {
        if pbtn(ui, label, false).clicked() {
            match self.fx_region() {
                Some(r) => self.fx_apply_region(kind, r),
                None => {}
            }
        }
    }

    fn draw_windows(&mut self, ctx: &egui::Context) {
        // ---- path / numeric dialog ----
        if self.dialog != Dialog::None {
            let (title, btn, lbl) = match self.dialog {
                Dialog::OpenAudio => ("Open audio file", "Open", "File:"),
                Dialog::OpenProject => ("Open project", "Open", "File:"),
                Dialog::SaveProjectAs => ("Save project", "Save", "File:"),
                Dialog::SaveAudioAs => ("Export audio (WAV)", "Export", "File:"),
                Dialog::InsertFile => ("Insert audio at playhead", "Insert", "File:"),
                Dialog::PickFolder => ("Output folder", "Use folder", "Folder:"),
                Dialog::FadeIn => ("Fade in", "Apply", "Seconds:"),
                Dialog::FadeOut => ("Fade out", "Apply", "Seconds:"),
                Dialog::Pauses => ("Remove pauses longer than", "Remove", "Seconds (min 0.2):"),
                Dialog::None => ("", "", ""),
            };
            let mut do_confirm = false;
            let mut do_cancel = false;
            egui::Window::new(title).collapsible(false).resizable(false).show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(lbl);
                    let r = ui.add(egui::TextEdit::singleline(&mut self.path_text).desired_width(380.0));
                    if r.lost_focus() && ui.ctx().input(|i| i.key_pressed(egui::Key::Enter)) {
                        do_confirm = true;
                    }
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if pbtn(ui, btn, true).clicked() { do_confirm = true; }
                    if pbtn(ui, "Cancel", false).clicked() { do_cancel = true; }
                });
            });
            if do_confirm { self.dialog_confirm_path(); }
            else if do_cancel { self.dialog = Dialog::None; }
        }
        // ---- confirm ----
        if let Some((title, msg, kind)) = self.confirm.clone() {
            let mut act = 0u8; // 1 ok/save, 2 alt (don't save/delete), 3 cancel
            egui::Window::new(title).collapsible(false).resizable(false).show(ctx, |ui| {
                ui.label(msg);
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    match kind {
                        ConfirmKind::CloseApp => {
                            if pbtn(ui, "Save project", true).clicked() { act = 1; }
                            if pbtn(ui, "Don't save", false).clicked() { act = 2; }
                            if pbtn(ui, "Cancel", false).clicked() { act = 3; }
                        }
                        _ => {
                            if pbtn(ui, "OK", true).clicked() { act = 1; }
                            if pbtn(ui, "Cancel", false).clicked() { act = 3; }
                        }
                    }
                });
            });
            if act == 1 {
                self.confirm = None;
                match kind {
                    ConfirmKind::ClearMarkers => { self.push_undo(); self.markers.clear(); }
                    ConfirmKind::RemovePauses(v) => self.remove_pauses(v),
                    ConfirmKind::CloseApp => {
                        self.exit_after_save = true;
                        self.flow_save_project(false);
                    }
                }
            } else if act == 2 {
                self.confirm = None;
                self.exit_app();
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            } else if act == 3 {
                self.confirm = None;
                self.close_requested = false;
            }
        }
        // ---- error ----
        if let Some(txt) = self.error_text.clone() {
            let mut close = false;
            egui::Window::new("Something went wrong").collapsible(false).resizable(false).show(ctx, |ui| {
                egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                    ui.label(txt);
                });
                ui.add_space(8.0);
                if pbtn(ui, "OK", true).clicked() { close = true; }
            });
            if close { self.error_text = None; }
        }
        // ---- analyze report ----
        if let Some(txt) = self.analyze_text.clone() {
            let mut close = false;
            egui::Window::new("Audio report").collapsible(false).show(ctx, |ui| {
                egui::ScrollArea::vertical().max_height(420.0).max_width(520.0).show(ui, |ui| {
                    ui.label(egui::RichText::new(txt).monospace().size(12.5));
                });
                ui.add_space(6.0);
                if pbtn(ui, "Close", true).clicked() { close = true; }
            });
            if close { self.analyze_text = None; }
        }
        // ---- help ----
        if self.help_open {
            let mut close = false;
            egui::Window::new("Talking Logo Studio — Help").collapsible(false).show(ctx, |ui| {
                egui::ScrollArea::vertical().max_height(460.0).max_width(560.0).show(ui, |ui| {
                    ui.label(egui::RichText::new(HELP_TEXT).size(13.0));
                });
                ui.add_space(6.0);
                if pbtn(ui, "Close", true).clicked() { close = true; }
            });
            if close { self.help_open = false; }
        }
        // ---- mood context menu ----
        if let Some(mm) = self.mood_menu.clone() {
            let mut chosen: Option<String> = None;
            let mut del = false;
            let mut close = false;
            egui::Window::new(format!("Mood at {:.1} s", mm.time))
                .fixed_pos(mm.pos).collapsible(false).resizable(false).show(ctx, |ui| {
                    ui.label(egui::RichText::new("Set mood from here:").color(COL_DIM).size(12.0));
                    ui.horizontal_wrapped(|ui| {
                        for name in MOOD_NAMES {
                            let c = col32_hex(mood_by_name(name).col);
                            let fill = mix_col(c, COL_PANEL, 0.45);
                            if ui.add(egui::Button::new(egui::RichText::new(name).color(egui::Color32::WHITE)).fill(fill)).clicked() {
                                chosen = Some(name.to_string());
                            }
                        }
                    });
                    ui.add_space(4.0);
                    if mm.block >= 0 && pbtn(ui, "Delete this marker", false).clicked() { del = true; }
                    if pbtn(ui, "Close", false).clicked() { close = true; }
                });
            if let Some(name) = chosen {
                self.push_undo();
                if mm.block == -1 {
                    self.add_marker(mm.time, &name);
                } else {
                    let mut mk = self.markers.clone();
                    mk.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                    if (mm.block as usize) < mk.len() {
                        mk[mm.block as usize].1 = name;
                        self.markers = mk;
                    }
                }
                self.mood_menu = None;
            }
            if del {
                self.sel_marker = Some(mm.block);
                self.del_marker();
                self.mood_menu = None;
            }
            if close { self.mood_menu = None; }
        }
    }

    fn draw_voice_tab(&mut self, ui: &mut egui::Ui) {
        card(ui, "Audio", |ui| {
            if pbtn(ui, "Open audio file…  (or drop it anywhere)", false).clicked() {
                self.flow_open_audio();
            }
            match &self.audio_path {
                Some(p) => { ui.label(egui::RichText::new(p.display().to_string()).color(COL_DIM).size(11.5)); }
                None => { ui.label(egui::RichText::new("No audio loaded yet.\nRecord yourself or open a voice file.").color(COL_DIM).size(12.0)); }
            }
            if self.has_audio() {
                ui.label(format!("Duration: {:.1} s", self.audio_len));
            }
        });
        ui.add_space(8.0);
        card(ui, "Microphone", |ui| {
            ui.label(egui::RichText::new("Input device").color(COL_DIM).size(12.0));
            let mut mic = self.S.mic.clone();
            let devices = self.mic_devices.clone();
            egui::ComboBox::from_id_salt("mic")
                .selected_text(if mic == "default" { "default (system default)".to_string() } else { mic.clone() })
                .width(260.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut mic, "default".to_string(), "default (system default)");
                    for d in &devices {
                        ui.selectable_value(&mut mic, d.clone(), d.clone());
                    }
                });
            if mic != self.S.mic { self.S.mic = mic; }
            ui.add_space(4.0);
            let rec = self.recorder.is_some();
            if pbtn(ui, if rec { "Stop recording" } else { "Record (R)" }, rec).clicked() {
                self.toggle_record();
            }
            if rec {
                let el = self.rec_started.elapsed().as_secs_f32();
                ui.label(egui::RichText::new(format!("Recording… {el:.0} s")).color(COL_RED));
            }
            meter_bar(ui, "Mic level", db_of(self.rec_disp_peak), self.rec_disp_peak);
            num_drag(ui, "Lead-in quiet (s)", &mut self.S.lead, 0.0..=30.0, 0.1);
            ui.label(egui::RichText::new("The lead-in is measured, then skipped as the silent intro when you export with “cut” on.").color(COL_FAINT).size(11.0));
        });
        ui.add_space(8.0);
        card(ui, "Clean voice", |ui| {
            if switch_w(ui, &mut self.S.closemic, "Close Mic") {
                self.dirty = true;
                if self.S.closemic { self.ensure_clean(AfterClean::Play); }
            }
            ui.label(egui::RichText::new(
                "Very clean, direct voice for YouTube: removes hum and noise, reduces room echo, centres you and aims for -14 LUFS. Overrides the settings below.").color(COL_DIM).size(11.5));
            if switch_w(ui, &mut self.S.clean, "Enhance my voice ⓘ") {
                self.dirty = true;
                if self.S.clean { self.ensure_clean(AfterClean::Play); }
            }
            ui.label(egui::RichText::new(
                "AI noise removal (level-matched for quiet mics) → de-ess → clear EQ → presence air → gentle compression → loudness match → limiter.").color(COL_DIM).size(11.5));
            seg(ui, &mut self.S.cstr, &[("light", "Light"), ("normal", "Normal"), ("strong", "Strong")]);
            num_drag(ui, "Silent intro (s, 0 = auto)", &mut self.S.cnoise, 0.0..=30.0, 0.1);
            if switch_w(ui, &mut self.S.cut, "Cut the silent intro") { self.dirty = true; }
            if self.cleaning {
                ui.horizontal(|ui| { ui.spinner(); ui.label("Cleaning voice…"); });
            }
        });
        ui.add_space(8.0);
        card(ui, "Levels", |ui| {
            slider_w(ui, "Mouth sensitivity", &mut self.S.sens, 0.0..=2.0);
            slider_w(ui, "Playback volume", &mut self.S.vol, 0.0..=2.0);
            ui.label(egui::RichText::new("Sensitivity: how wide the mouth opens for quiet/loud speech. Volume affects playback (and the exported soundtrack).").color(COL_FAINT).size(11.0));
        });
    }

    fn draw_audio_tab(&mut self, ui: &mut egui::Ui) {
        card(ui, "Effects (selection or whole audio)", |ui| {
            let has = self.has_audio();
            ui.set_enabled(has);
            if has {
                match self.esel {
                    Some((a, b)) => { ui.label(format!("Selection: {a:.1}–{b:.1} s ({:.1} s)", b - a)); }
                    None => { ui.label("No selection — effects apply to the whole audio. Drag on the waveform to select a region."); }
                }
            }
            ui.horizontal_wrapped(|ui| {
                let opts = self.enhance_opts_from_settings(self.buf.as_deref().unwrap_or(&EMPTY_BUF));
                self.fx_button(ui, "Enhance my voice", FxKind::Enhance(opts));
            });
            ui.horizontal_wrapped(|ui| {
                let st = self.S.cstr.clone();
                self.fx_button(ui, "AI noise removal", FxKind::AiNr { strength: st });
            });
            ui.horizontal_wrapped(|ui| {
                let prof = if let Some((a, b)) = self.esel {
                    self.buf.as_ref().map(|buf| Arc::new(buf.slice(a, b)))
                } else { self.noise_prof.clone() };
                let nr = self.S.nr as f32;
                self.fx_button(ui, "Noise reduction (classic)", FxKind::ClassicNr { nr_db: nr, profile: prof });
                self.fx_button(ui, "Remove hum", FxKind::HumAuto);
                self.fx_button(ui, "De-click", FxKind::Declick);
                self.fx_button(ui, "De-clip", FxKind::Declip);
            });
            ui.horizontal_wrapped(|ui| {
                self.fx_button(ui, "De-pop", FxKind::DePop);
                self.fx_button(ui, "Presence / air", FxKind::Excite);
                let lvl = self.S.fxlevel.clone();
                self.fx_button(ui, "De-esser", FxKind::Deess { level: lvl });
                self.fx_button(ui, "Low cut 80 Hz", FxKind::LowCut);
            });
            ui.horizontal_wrapped(|ui| {
                let lvl = self.S.fxlevel.clone();
                self.fx_button(ui, "Compress", FxKind::Compress { level: lvl });
                self.fx_button(ui, "Gate", FxKind::Gate);
                self.fx_button(ui, "Limit", FxKind::Limit);
                self.fx_button(ui, "Reverse", FxKind::Reverse);
            });
            seg(ui, &mut self.S.fxlevel, &[("light", "Light"), ("normal", "Normal"), ("strong", "Strong")]);
            ui.end_row();
        });
        ui.add_space(8.0);
        card(ui, "EQ & tone", |ui| {
            let has = self.has_audio();
            ui.set_enabled(has);
            let presets: Vec<String> = EQ_PRESETS.iter().map(|p| p.name.to_string()).collect();
            ui.horizontal(|ui| {
                combo_w(ui, "eqpre", &mut self.S.eqpre, &presets);
                let preset = self.S.eqpre.clone();
                self.fx_button(ui, "Apply EQ preset", FxKind::EqPreset(preset));
            });
            self.vb = self.S.f(&self.S.bass, 0.0);
            slider_w(ui, "Bass (dB)", &mut self.vb, -12.0..=12.0);
            self.S.bass = format!("{:.1}", self.vb);
            self.vt = self.S.f(&self.S.treble, 0.0);
            slider_w(ui, "Treble (dB)", &mut self.vt, -12.0..=12.0);
            self.S.treble = format!("{:.1}", self.vt);
            let (b, t) = (self.vb as f32, self.vt as f32);
            self.fx_button(ui, "Apply bass/treble", FxKind::Tone { bass: b, treble: t });
        });
        ui.add_space(8.0);
        card(ui, "Level & speed", |ui| {
            let has = self.has_audio();
            ui.set_enabled(has);
            num_drag(ui, "Loudness target (LUFS)", &mut self.S.normt, -40.0..=0.0, 0.5);
            let t = self.S.f(&self.S.normt, -16.0) as f32;
            self.fx_button(ui, "Normalize loudness", FxKind::NormalizeLufs(t));
            self.fx_button(ui, "Normalize peak (−1 dB)", FxKind::NormalizePeak);
            self.va = self.S.f(&self.S.ampdb, 3.0);
            slider_w(ui, "Amplify (dB)", &mut self.va, -24.0..=24.0);
            self.S.ampdb = format!("{:.1}", self.va);
            let a = self.va as f32;
            self.fx_button(ui, "Amplify", FxKind::Amplify(a));
            num_drag(ui, "Speed (%)", &mut self.S.spd, 50.0..=200.0, 1.0);
            let sp = self.S.f(&self.S.spd, 100.0).clamp(25.0, 400.0);
            self.fx_button(ui, "Change speed", FxKind::Speed(sp));
        });
        ui.add_space(8.0);
        card(ui, "Fades, profile & analysis", |ui| {
            let has = self.has_audio();
            ui.set_enabled(has);
            ui.horizontal_wrapped(|ui| {
                if pbtn(ui, "Fade in…", false).clicked() {
                    self.path_text = format!("{:.1}", self.vf);
                    self.dialog = Dialog::FadeIn;
                }
                if pbtn(ui, "Fade out…", false).clicked() {
                    self.path_text = format!("{:.1}", self.vf);
                    self.dialog = Dialog::FadeOut;
                }
                if pbtn(ui, "Capture noise profile", false).clicked() {
                    if let (Some(buf), Some((a, b))) = (self.buf.clone(), self.esel) {
                        self.noise_prof = Some(Arc::new(buf.slice(a, b)));
                        self.noise_prof_label = format!("{a:.1}–{b:.1} s");
                        self.status = format!("Noise profile captured ({:.1}–{:.1} s).", a, b);
                    }
                }
                if pbtn(ui, "Analyze…", false).clicked() { self.fx_analyze(); }
            });
            if !self.noise_prof_label.is_empty() {
                ui.label(egui::RichText::new(format!("Noise profile: {}", self.noise_prof_label)).color(COL_DIM).size(11.5));
            }
            ui.label(egui::RichText::new("Classic NR uses the captured profile, else the selection, else the silent intro, else the quietest part. With “Preview effects” on (Audio tab, top) you hear before/after first.").color(COL_FAINT).size(11.0));
        });
    }
}

const EMPTY_BUF: AudioBuffer = AudioBuffer { sr: 48000, channels: Vec::new() };

const HELP_TEXT: &str = "Talking Logo Studio — a talking-face video maker.\n\
\n\
GETTING STARTED\n\
1. Record with the Record button (or press R), or open an existing voice file (Ctrl+O).\n\
2. Turn on “Clean voice” to remove noise, hum and harshness, then press Export.\n\
3. Drag on the timeline to select audio; right-click the MOOD row to change the face's mood over time.\n\
\n\
KEYBOARD\n\
Space — play/pause  ·  Shift+Space — play selection  ·  R — record/stop\n\
M — add mood marker at playhead  ·  Delete — delete marker or cut selection\n\
←/→ — seek 1 s (Shift: 5 s)  ·  Home/End — window start/end\n\
I / O — set window in/out at playhead  ·  + / − — zoom  ·  0 — fit timeline\n\
Ctrl+Z / Ctrl+Y — undo/redo  ·  Ctrl+X/C/V — cut/copy/paste  ·  Ctrl+A — select all\n\
Ctrl+O open audio  ·  Ctrl+Shift+O open project  ·  Ctrl+S save project  ·  Ctrl+E export video\n\
Enter — apply previewed effect  ·  Esc — cancel preview/dialog/clear selection  ·  F1 — this help\n\
\n\
TIMELINE\n\
Drag on a green handle to trim the exported window. Mouse wheel zooms (at the cursor), Shift+wheel scrolls, Ctrl+wheel makes the waveform taller. Double-click selects all. Drag markers in the MOOD row to move them.\n\
\n\
EFFECTS\n\
With “Preview effects” enabled you hear the effect looped on the selection and can switch between effect/original before applying (Enter applies, Esc cancels). Effects without a selection apply to the whole audio.\n\
\n\
LIVE MIC (Live tab)\n\
Publishes an enhanced virtual microphone (“Talking Logo Mic (Enhanced)”) that any app can record from. Needs PulseAudio/PipeWire tools (pactl + paplay).";

impl App {
    fn draw_look_tab(&mut self, ui: &mut egui::Ui) {
        card(ui, "Face", |ui| {
            let names: Vec<String> = MOOD_NAMES.iter().map(|s| s.to_string()).collect();
            ui.label(egui::RichText::new("Opening mood").color(COL_DIM).size(12.0));
            combo_w(ui, "mood", &mut self.S.mood, &names);
            slider_w(ui, "Intensity", &mut self.S.inten, 0.0..=3.0);
            ui.label(egui::RichText::new("Face colour").color(COL_DIM).size(12.0));
            seg(ui, &mut self.S.colmode, &[("mood", "Each mood"), ("white", "White"), ("custom", "Custom")]);
            if self.S.colmode == "custom" {
                swatches(ui, &mut self.S.colhex);
                let c = col32_hex(&self.S.colhex);
                let mut rgb = [c.r(), c.g(), c.b()];
                if ui.color_edit_button_srgb(&mut rgb).changed() {
                    self.S.colhex = format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2]);
                }
                ui.label(egui::RichText::new(self.S.colhex.clone()).color(COL_DIM).size(11.5));
            }
        });
        ui.add_space(8.0);
        card(ui, "Mood timeline", |ui| {
            let names: Vec<String> = MOOD_NAMES.iter().map(|s| s.to_string()).collect();
            ui.label(egui::RichText::new("Mood to drop at the playhead").color(COL_DIM).size(12.0));
            combo_w(ui, "tlmood", &mut self.S.tlmood, &names);
            ui.horizontal_wrapped(|ui| {
                if pbtn(ui, "+ Add marker at playhead (M)", false).clicked() {
                    let mood = self.S.tlmood.clone();
                    self.add_marker(self.playhead, &mood);
                }
                if pbtn(ui, "Delete selected marker", false).clicked() {
                    match self.sel_marker {
                        Some(i) if i >= 0 => self.del_marker(),
                        _ => { self.status = "Click a mood block on the timeline first, then Delete. (Del key works too.)".into(); }
                    }
                }
                if pbtn(ui, "Clear all markers…", false).clicked() {
                    if !self.markers.is_empty() {
                        self.confirm = Some(("Clear mood markers".into(),
                            "Remove every mood change from the timeline? The opening mood stays.".into(),
                            ConfirmKind::ClearMarkers));
                    }
                }
            });
            ui.label(egui::RichText::new("Tip: right-click a block in the MOOD row to set its mood. Drag blocks to move them; colours ease between moods over a few frames.").color(COL_FAINT).size(11.0));
            let now = self.mood_at(self.playhead);
            ui.label(format!("Mood at playhead ({:.1} s): {now}", self.playhead));
        });
    }

    fn draw_live_tab(&mut self, ui: &mut egui::Ui) {
        card(ui, "Live enhanced microphone", |ui| {
            ui.label(egui::RichText::new(
                "Publishes a virtual microphone — “Talking Logo Mic (Enhanced)” — cleaned in real time (hum, clicks, AI noise removal, level matching, gentle compression, limiter). Pick it as your mic in Discord/OBS/your editor.\nHuman delay is a few tens of milliseconds. Needs PulseAudio/PipeWire tools: pactl + paplay.").color(COL_DIM).size(12.0));
            let is_live = self.live.is_some();
            if pbtn(ui, if is_live { "Stop live mic" } else { "Start live mic" }, is_live).clicked() {
                self.toggle_live();
            }
            if is_live {
                let (rms, peak) = self.live.as_ref().map(|r| r.recorder.level()).unwrap_or((0.0, 0.0));
                meter_bar(ui, "Mic input level", db_of(peak), peak.max(rms));
                ui.label(egui::RichText::new("Live — other apps can now record from “Talking Logo Mic (Enhanced)”, or monitor the talking_logo_mic sink.").color(COL_ACC).size(12.0));
            }
        });
        ui.add_space(8.0);
        card(ui, "Live processing", |ui| {
            ui.label(egui::RichText::new("Strength (applies on next start)").color(COL_DIM).size(12.0));
            seg(ui, &mut self.S.cstr, &[("light", "Light"), ("normal", "Normal"), ("strong", "Strong")]);
            if ui.add(egui::Slider::new(&mut self.S.live_gain_db, -12.0..=24.0).text("Live gain (dB)")).changed() {
                self.sync_live_controls();
            }
            if switch_w(ui, &mut self.S.live_hum, "Hum removal") { self.sync_live_controls(); }
            if switch_w(ui, &mut self.S.live_auto_level, "Auto-level (match loudest voice)") { self.sync_live_controls(); }
            if switch_w(ui, &mut self.live_monitor, "Monitor output (hear it through speakers)") {
                let on = self.live_monitor;
                self.set_live_monitor(on);
            }
            ui.label(egui::RichText::new("Auto-level slowly rides the gain toward a consistent loudness, so quiet and loud passages come through even.").color(COL_FAINT).size(11.0));
        });
    }

    /// A place to paste a script and read it while recording.
    fn draw_script_tab(&mut self, ui: &mut egui::Ui) {
        ui.add(egui::Slider::new(&mut self.script_size, 14.0..=48.0).step_by(1.0).text("Text size"));
        ui.label(egui::RichText::new("Paste with Ctrl+V. Drag the panel's left edge to make it wider.").color(COL_FAINT).size(11.0));
        let edit = egui::TextEdit::multiline(&mut self.script)
            .font(egui::FontId::proportional(self.script_size))
            .hint_text("Paste or type your script here…")
            .desired_width(f32::INFINITY)
            .desired_rows(14);
        if ui.add(edit).lost_focus() { save_script_file(&self.script); }
    }

    fn draw_export_tab(&mut self, ui: &mut egui::Ui) {
        card(ui, "Video", |ui| {
            ui.label(egui::RichText::new("Format").color(COL_DIM).size(12.0));
            seg(ui, &mut self.S.fmt, &[("webm", "Transparent WebM"), ("mp4", "MP4 + background"), ("both", "Both")]);
            ui.label(egui::RichText::new("Shape").color(COL_DIM).size(12.0));
            seg(ui, &mut self.S.aspect, &[("square", "1:1 square"), ("wide", "16:9 wide"), ("tall", "9:16 tall")]);
            ui.label(egui::RichText::new("Quality (long side)").color(COL_DIM).size(12.0));
            seg(ui, &mut self.S.size, &[("480", "480"), ("720", "720"), ("1080", "1080"), ("1440", "1440")]);
            ui.label(egui::RichText::new("Frame rate").color(COL_DIM).size(12.0));
            seg(ui, &mut self.S.fps, &[("24", "24 fps"), ("30", "30 fps"), ("60", "60 fps")]);
            if self.S.fmt != "webm" {
                ui.label(egui::RichText::new("MP4 background").color(COL_DIM).size(12.0));
                let bgs = vec!["Black".to_string(), "Green".to_string(), "White".to_string(), "Blue".to_string(), "Custom".to_string()];
                combo_w(ui, "bgsel", &mut self.S.bgsel, &bgs);
                if self.S.bgsel == "Custom" {
                    swatches(ui, &mut self.S.bghex);
                    let c = col32_hex(&self.S.bghex);
                    let mut rgb = [c.r(), c.g(), c.b()];
                    if ui.color_edit_button_srgb(&mut rgb).changed() {
                        self.S.bghex = format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2]);
                    }
                }
            }
            if switch_w(ui, &mut self.S.wav, "Also save the cleaned WAV") { self.dirty = true; }
        });
        ui.add_space(8.0);
        card(ui, "Part to use & output", |ui| {
            num_drag(ui, "Start (s)", &mut self.S.start, 0.0..=10800.0, 0.1);
            num_drag(ui, "Length (s)", &mut self.S.dur, 0.5..=10800.0, 0.1);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Folder").color(COL_DIM));
                ui.add(egui::TextEdit::singleline(&mut self.S.outdir).desired_width(220.0));
                if pbtn(ui, "Browse…", false).clicked() { self.flow_pick_dir(); }
            });
            if self.exporting {
                let permille = self.export_progress.load(std::sync::atomic::Ordering::Relaxed);
                ui.add(egui::ProgressBar::new(permille as f32 / 1000.0).text(format!("Exporting… {}%", permille / 10)));
                if pbtn(ui, "Cancel export", false).clicked() {
                    self.export_cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            } else if pbtn(ui, "Export video (Ctrl+E)", true).clicked() {
                self.export_video();
            }
            if self.S.wav && pbtn(ui, "Just save the WAV…", false).clicked() {
                self.flow_save_audio_as();
            }
            ui.label(egui::RichText::new("WebM keeps the background transparent (great for overlays). MP4 composites your chosen background. “Both” renders both.").color(COL_FAINT).size(11.0));
        });
    }

    fn draw_edit_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            let has = self.has_audio();
            ui.set_enabled(has && !self.busy);
            let btn = |ui: &mut egui::Ui, label: &str, tip: &str| -> bool {
                pbtn(ui, label, false).on_hover_text(tip).clicked()
            };
            if btn(ui, "Cut", "Cut the selection to the clipboard (Ctrl+X)") { self.op_cut(); }
            if btn(ui, "Silence", "Replace the selection with silence") { self.op_silence(); }
            if btn(ui, "Keep only", "Delete everything except the selection") { self.op_trim(); }
            if btn(ui, "+1 s gap", "Insert one second of silence at the playhead") { self.op_insert_silence(); }
            if btn(ui, "Remove pauses…", "Shorten every pause longer than the given length") {
                self.path_text = "0.8".into();
                self.dialog = Dialog::Pauses;
            }
            if btn(ui, "Select all", "Select the whole audio (Ctrl+A, or double-click the waveform)") { self.select_all(); }
            ui.separator();
            ui.set_enabled(has && !self.busy && !self.undo.is_empty());
            if btn(ui, "Undo", "Undo (Ctrl+Z)") { self.do_undo(); }
            ui.set_enabled(has && !self.busy && !self.redo.is_empty());
            if btn(ui, "Redo", "Redo (Ctrl+Y)") { self.do_redo(); }
            ui.set_enabled(has && !self.busy);
            ui.separator();
            if btn(ui, "Paste", "Paste the clipboard at the playhead (Ctrl+V)") { self.op_paste(); }
            if btn(ui, "Insert file…", "Insert an audio file at the playhead") { self.flow_insert_file(); }
            if btn(ui, "📋 Copy", "Copy the selection (Ctrl+C)") { self.op_copy(); }
        });
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_msgs();
        self.process_keys(ctx);
        self.poll_playback_frame();
        self.poll_recording();
        self.poll_frame_state();
        if let Some(p) = self.pending_open.take() {
            self.open_audio_file(&p);
        }
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|d| d.path().to_path_buf()).collect());
        if let Some(p) = dropped.into_iter().next() {
            self.open_audio_file(&p);
        }
        if self.mic_devices.is_empty() && self.mic_refresh_at.elapsed().as_secs() > 5 {
            self.mic_devices = list_input_device_names();
            self.mic_refresh_at = Instant::now();
        }
        if ctx.input(|i| i.viewport().close_requested()) {
            self.request_close();
            if self.confirm.is_none() {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
        if self.just_saved {
            self.just_saved = false;
            self.exit_app();
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        if let Some(st) = self.smoke_start {
            if st.elapsed().as_secs_f32() > 1.5 {
                self.exit_app();
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
        self.update_title(ctx);
        ctx.request_repaint();
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        // ---- top menu bar ----
        egui::Panel::top("topbar").exact_size(30.0).show(ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.menu_button("File", |ui| {
                    if ui.button("Open audio…  (Ctrl+O)").clicked() { self.flow_open_audio(); ui.close_menu(); }
                    if ui.button("Open project…  (Ctrl+Shift+O)").clicked() { self.flow_open_project(); ui.close_menu(); }
                    ui.separator();
                    if ui.button("Save project  (Ctrl+S)").clicked() { self.flow_save_project(false); ui.close_menu(); }
                    if ui.button("Save project as…").clicked() { self.flow_save_project(true); ui.close_menu(); }
                    if ui.button("Export audio (WAV)…").clicked() { self.flow_save_audio_as(); ui.close_menu(); }
                    ui.separator();
                    if ui.button("Exit").clicked() {
                        self.request_close();
                        if self.confirm.is_none() { ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close); }
                        ui.close_menu();
                    }
                });
                ui.menu_button("Edit", |ui| {
                    if ui.button("Undo  (Ctrl+Z)").clicked() { self.do_undo(); ui.close_menu(); }
                    if ui.button("Redo  (Ctrl+Y)").clicked() { self.do_redo(); ui.close_menu(); }
                    ui.separator();
                    if ui.button("Cut  (Ctrl+X)").clicked() { self.op_cut(); ui.close_menu(); }
                    if ui.button("Copy  (Ctrl+C)").clicked() { self.op_copy(); ui.close_menu(); }
                    if ui.button("Paste  (Ctrl+V)").clicked() { self.op_paste(); ui.close_menu(); }
                    ui.separator();
                    if ui.button("Select all  (Ctrl+A)").clicked() { self.select_all(); ui.close_menu(); }
                    if ui.button("Remove pauses…").clicked() {
                        self.path_text = "0.8".into();
                        self.dialog = Dialog::Pauses;
                        ui.close_menu();
                    }
                });
                ui.menu_button("View", |ui| {
                    if ui.button("Fit timeline  (0)").clicked() { self.fit_mode = true; ui.close_menu(); }
                    if ui.button("Waveform").clicked() { self.S.view = "wave".into(); ui.close_menu(); }
                    if ui.button("Spectrogram").clicked() { self.S.view = "spec".into(); ui.close_menu(); }
                    ui.separator();
                    if ui.button("Help  (F1)").clicked() { self.help_open = true; ui.close_menu(); }
                });
                ui.menu_button("Help", |ui| {
                    if ui.button("Keyboard shortcuts & help").clicked() { self.help_open = true; ui.close_menu(); }
                    if ui.button("About").clicked() {
                        self.error_text = Some("Talking Logo Studio\nA talking-face video maker with a voice-cleaning audio editor.\n\nIt cleans your voice (AI noise removal, hum / click / plosive control, de-ess, EQ, presence air, level matching, compression, limiter), animates a simple face that talks along, and exports transparent WebM or MP4. Everything runs natively — no Python, effects are previewed before they touch your audio.".into());
                        ui.close_menu();
                    }
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if self.busy || self.cleaning || self.pbusy {
                        ui.spinner();
                        ui.label("Working…");
                    }
                    if self.dirty {
                        ui.label(egui::RichText::new("● unsaved").color(COL_ACC).size(12.0));
                    }
                });
            });
        });
        // ---- bottom: edit bar + timeline ----
        egui::Panel::bottom("bottom").show(ui, |ui| {
            self.draw_edit_bar(ui);
            ui.add_space(4.0);
            self.draw_timeline(ui);
            self.draw_scrollbar(ui);
        });
        // ---- left: preview + transport ----
        egui::Panel::left("left").resizable(true).default_size(440.0).min_size(300.0).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.label(egui::RichText::new("PREVIEW").strong().color(COL_DIM).size(12.0));
                self.draw_mascot(ui);
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if pbtn(ui, "|<", false).on_hover_text("Back to the start of the window (Home)").clicked() {
                        self.to_start();
                    }
                    let playing = self.playing();
                    if pbtn(ui, if playing { "Pause" } else { "Play" }, playing).on_hover_text("Play / pause (Space)").clicked() {
                        self.toggle_play();
                    }
                    let rec = self.recorder.is_some();
                    if pbtn(ui, "Record", rec).on_hover_text("Record (R)").clicked() {
                        self.toggle_record();
                    }
                    ui.label(format!("{:.1} / {:.1} s", self.playhead, self.t_current()));
                });
                if self.recorder.is_some() {
                    meter_bar(ui, "Recording level", db_of(self.rec_disp_peak), self.rec_disp_peak);
                }
                ui.horizontal(|ui| {
                    switch_w(ui, &mut self.S.loop_, "Loop");
                    ui.label(egui::RichText::new(format!("window {:.1}–{:.1} s", self.S.start_s(), self.S.start_s() + self.S.dur_s())).color(COL_DIM).size(11.5));
                });
                ui.horizontal_wrapped(|ui| {
                    if pbtn(ui, "Set in (I)", false).clicked() { self.set_in(); }
                    if pbtn(ui, "Set out (O)", false).clicked() { self.set_out(); }
                    let m = self.mood_at(self.playhead);
                    ui.label(egui::RichText::new(format!("Mood here: {m}")).color(COL_DIM).size(11.5));
                });
                if self.S.voice_on() {
                    ui.label(egui::RichText::new("Playing the cleaned voice.").color(COL_FAINT).size(11.0));
                }
            });
        });
        // ---- right: tabs ----
        egui::Panel::right("right").resizable(true).default_size(400.0).min_size(300.0).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                for (i, name) in ["Voice", "Audio", "Look", "Live", "Script", "Export"].iter().enumerate() {
                    if pbtn(ui, name, self.tab == i).clicked() { self.tab = i; }
                }
            });
            ui.separator();
            let h = (ui.available_height() - 76.0).max(120.0);
            egui::ScrollArea::vertical().max_height(h).show(ui, |ui| {
                match self.tab {
                    0 => self.draw_voice_tab(ui),
                    1 => self.draw_audio_tab(ui),
                    2 => self.draw_look_tab(ui),
                    3 => self.draw_live_tab(ui),
                    4 => self.draw_script_tab(ui),
                    _ => self.draw_export_tab(ui),
                }
            });
            ui.separator();
            if self.exporting {
                let permille = self.export_progress.load(std::sync::atomic::Ordering::Relaxed);
                ui.horizontal(|ui| {
                    ui.add(egui::ProgressBar::new(permille as f32 / 1000.0).desired_width(210.0));
                    ui.label(format!("{}%", permille / 10));
                });
            }
            ui.label(egui::RichText::new(self.status.clone()).color(COL_DIM).size(11.5));
        });
        // ---- central ----
        egui::CentralPanel::default().show(ui, |ui| {
            let info = self.pending.as_ref().map(|p| (p.kind.label(), p.span, p.which));
            if let Some((label, span, which)) = info {
                egui::Frame::group(ui.style()).fill(COL_PANEL).show(ui, |ui| {
                    ui.label(egui::RichText::new(format!("Preview: {label}")).strong());
                    ui.label(egui::RichText::new(format!("{:.1}–{:.1} s ({:.1} s) — nothing changes until you press Apply.", span.0, span.1, span.1 - span.0)).color(COL_DIM).size(12.0));
                    ui.horizontal_wrapped(|ui| {
                        if pbtn(ui, "Play effect", which == 0).clicked() { self.pv_play(0); }
                        if pbtn(ui, "Play original", which == 1).clicked() { self.pv_play(1); }
                        if pbtn(ui, "Apply (Enter)", true).clicked() { self.pv_apply(); }
                        if pbtn(ui, "Cancel (Esc)", false).clicked() { self.pv_cancel(false); }
                    });
                    ui.label(egui::RichText::new("Tip: with Preview on, effects play looped so you can compare. Turn it off in the Audio tab to apply instantly.").color(COL_FAINT).size(11.0));
                });
            } else if !self.has_audio() {
                ui.add_space(18.0);
                ui.label(egui::RichText::new("Talking Logo Studio").strong().size(26.0));
                ui.label("Make a simple face talk along with your voice — and clean the voice up first.");
                ui.add_space(8.0);
                ui.label(egui::RichText::new("•  Press Record (R), or drag & drop / open an audio file (Ctrl+O).\n•  Turn on “Clean voice” in the Voice tab, drag on the timeline to select parts, and use the Audio tab effects — every effect is previewed before it changes anything.\n•  Right-click the MOOD row to change the face's mood over time (press M to stamp the mood at the playhead).\n•  Export a transparent WebM for overlays, or an MP4 with a background.\n•  The Live tab turns your mic into a cleaned virtual microphone for calls and recording apps.").color(COL_DIM));
                ui.add_space(8.0);
                if pbtn(ui, "Open audio…  (Ctrl+O)", true).clicked() { self.flow_open_audio(); }
            } else {
                let sel_txt = match self.esel {
                    Some((a, b)) => format!("Selection {a:.1}–{b:.1} s ({:.1} s) — effects apply here.", b - a),
                    None => "No selection — effects apply to the whole audio. Drag on the waveform to select.".to_string(),
                };
                ui.label(egui::RichText::new(sel_txt).color(COL_DIM).size(12.5));
                ui.add_space(6.0);
                ui.label(egui::RichText::new("Shortcuts: Space play · Shift+Space play selection · R record · M mood marker · I/O set in/out · Ctrl+Z undo · F1 help").color(COL_FAINT).size(11.5));
            }
        });
        let ctx = ui.ctx().clone();
        self.draw_windows(&ctx);
    }
}

// ---------- theme & entry point ----------
fn apply_theme(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.panel_fill = COL_BG;
    v.window_fill = COL_PANEL;
    v.faint_bg_color = COL_CARD;
    v.extreme_bg_color = COL_BG;
    v.override_text_color = Some(COL_FG);
    v.selection.bg_fill = COL_ACC;
    v.selection.stroke = egui::Stroke::new(1.0, COL_ACC_DARK);
    v.hyperlink_color = COL_ACC;
    v.widgets.noninteractive.bg_fill = COL_PANEL;
    v.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0, COL_LINE);
    v.widgets.inactive.bg_fill = COL_PANEL;
    v.widgets.inactive.weak_bg_fill = COL_PANEL;
    v.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, COL_LINE);
    v.widgets.hovered.bg_fill = COL_CARD;
    v.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, COL_ACC);
    v.widgets.active.bg_fill = COL_ACC;
    ctx.set_visuals(v);
}

fn print_usage() {
    println!("Talking Logo Studio");
    println!("Usage:");
    println!("  talking-logo-studio                open the GUI");
    println!("  talking-logo-studio --gui [file]   open the GUI (with a file loaded)");
    println!("  talking-logo-studio <audio> [options]   render a talking-face video, headless");
    println!("Options:");
    println!("  --mood <name>        neutral|happy|angry|nervous|tired|surprised|sad|confused|thinking|skeptical|hyped|glitch");
    println!("  --format <fmt>       webm (transparent) | mp4 | both");
    println!("  --aspect <shape>     square | wide | tall");
    println!("  --size <px>          short side in pixels (480/720/1080/1440); wide 1080 = 1920x1080");
    println!("  --fps <n>            frames per second (24/30/60)");
    println!("  --start <sec>        start offset");
    println!("  --secs <sec>         length to render");
    println!("  --bg <color>         black | white | green | blue | #rrggbb (MP4 only)");
    println!("  --clean              run the voice cleanup chain first");
    println!("  --closemic           Close Mic: very clean, direct voice (-14 LUFS)");
    println!("  --gain <db>          soundtrack gain");
    println!("  --intensity <0..3>   expression intensity");
    println!("  --sensitivity <0..2> mouth sensitivity");
    println!("  --wav                also save the (cleaned) WAV");
    println!("  -o <dir>             output folder (default ~/talking-logo-out)");
    println!("  --selftest           run the built-in DSP self-check and exit");
}

fn batch_main(args: &[String]) -> i32 {
    let path = PathBuf::from(&args[1]);
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let mut mood = "neutral".to_string();
    let mut fmt = "webm".to_string();
    let mut aspect = "square".to_string();
    let mut bg = "#000000".to_string();
    let mut outdir = PathBuf::from(format!("{home}/talking-logo-out"));
    let mut start = 0.0f32;
    let mut secs: Option<f32> = None;
    let mut fps = 30u32;
    let mut size = 1080u32;
    let mut gain_db = 0.0f32;
    let mut inten = 1.0f32;
    let mut sens = 1.0f32;
    let mut clean = false;
    let mut closemic = false;
    let mut wav = false;
    let mut i = 2usize;
    while i < args.len() {
        let a = args[i].as_str();
        let mut next = |i: &mut usize| -> String {
            *i += 1;
            args.get(*i).cloned().unwrap_or_default()
        };
        match a {
            "--mood" => mood = next(&mut i),
            "--format" => fmt = next(&mut i),
            "--aspect" => aspect = next(&mut i),
            "--bg" => {
                let v = next(&mut i);
                bg = match v.to_ascii_lowercase().as_str() {
                    "black" => "#000000".into(),
                    "white" => "#ffffff".into(),
                    "green" => "#00b140".into(),
                    "blue" => "#0047bb".into(),
                    other => other.to_string(),
                };
            }
            "-o" | "--out" => outdir = PathBuf::from(next(&mut i)),
            "--start" => start = next(&mut i).parse().unwrap_or(0.0),
            "--secs" | "--dur" => secs = next(&mut i).parse().ok(),
            "--fps" => fps = next(&mut i).parse().unwrap_or(30),
            "--size" => size = next(&mut i).parse().unwrap_or(1080),
            "--gain" => gain_db = next(&mut i).parse().unwrap_or(0.0),
            "--intensity" => inten = next(&mut i).parse().unwrap_or(1.0),
            "--sensitivity" => sens = next(&mut i).parse().unwrap_or(1.0),
            "--clean" => clean = true,
            "--closemic" => closemic = true,
            "--wav" => wav = true,
            "--help" | "-h" => { print_usage(); return 0; }
            other => {
                eprintln!("Unknown option: {other}");
                print_usage();
                return 2;
            }
        }
        i += 1;
    }
    let raw = match decode_file(&path) {
        Ok(b) => b,
        Err(e) => { eprintln!("Could not decode {}: {e}", path.display()); return 1; }
    };
    let buf = if closemic { enhance_buffer(&raw, &EnhanceOptions::close_mic()) }
        else if clean { enhance_buffer(&raw, &EnhanceOptions::default()) } else { raw };
    let total = buf.seconds();
    let end = secs.map(|s| (start + s).min(total)).unwrap_or(total);
    if end - start <= 0.05 {
        eprintln!("Nothing to render: empty range {start:.1}–{end:.1} s of {total:.1} s.");
        return 1;
    }
    let part = buf.slice(start, end);
    let env = envelope_from_buffer(&part, 0.0, part.seconds(), fps, sens);
    let nframes = env.len().max(1);
    let track: Vec<(f32, String)> = vec![(0.0, mood.clone())];
    let states = build_states(&mood, nframes, Some(&env), 424242, inten, Some(&track), None, fps);
    let (w, h) = mood_dims(size, &aspect);
    let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "talking_logo".into());
    let req = RenderRequest {
        states, fps, w, h, fmt, bg,
        out_dir: outdir.clone(),
        stem,
        audio: Some(part),
        volume: 10f32.powf(gain_db / 20.0),
        save_wav: wav,
    };
    let progress = Arc::new(AtomicU32::new(0));
    let cancel = Arc::new(AtomicBool::new(false));
    let p2 = progress.clone();
    let done = Arc::new(AtomicBool::new(false));
    let done_w = done.clone();
    let watcher = std::thread::spawn(move || {
        let mut last = 0u32;
        loop {
            if done_w.load(std::sync::atomic::Ordering::Relaxed) { break; }
            let v = p2.load(std::sync::atomic::Ordering::Relaxed);
            if v >= 1000 { break; }
            if v / 50 != last / 50 {
                eprint!("\rRendering… {}%", v / 10);
                last = v;
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        eprintln!("\rRendering… 100%");
    });
    let res = render_video(&req, &progress, &cancel);
    done.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = watcher.join();
    match res {
        Ok(paths) => {
            for p in &paths { println!("Saved: {}", p.display()); }
            0
        }
        Err(e) => { eprintln!("\nExport failed: {e}"); 1 }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--selftest") {
        std::process::exit(run_selftest());
    }
    let want_gui = args.iter().any(|a| a == "--gui") || std::env::var("TL_SMOKE").is_ok();
    if !want_gui && args.len() > 1 && !args[1].starts_with('-') {
        std::process::exit(batch_main(&args));
    }
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        return;
    }
    let pending_open = args.iter().skip(1)
        .find(|a| !a.starts_with('-') && Path::new(a.as_str()).exists())
        .map(|a| PathBuf::from(a));
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 740.0])
            .with_min_inner_size([920.0, 560.0])
            .with_title("Talking Logo Studio"),
        ..Default::default()
    };
    let res = eframe::run_native("Talking Logo Studio", opts, Box::new(|cc| {
        apply_theme(&cc.egui_ctx);
        let mut settings = Settings::default();
        load_settings_file(&mut settings);
        let mut app = App::new(settings, pending_open);
        if std::env::var("TL_SMOKE").is_ok() {
            app.smoke_start = Some(Instant::now());
        }
        Ok(Box::new(app))
    }));
    if let Err(e) = res {
        eprintln!("Could not start the GUI: {e}");
        std::process::exit(1);
    }
}























