# Talking Logo Studio (Rust)

A talking-face video maker with a full voice-cleaning audio editor — rewritten
natively in Rust from the Python app, with the copied parts *enhanced* rather
than photocopied. One source file (`src/main.rs`), no Python at runtime.

## Build

```sh
cargo build --release   # binary: target/release/talking-logo-studio
```

Requirements: an `ffmpeg` on PATH (decode/encode), ALSA or PulseAudio/PipeWire
for recording/playback/live-mic, and `pactl`+`paplay` for the virtual
microphone. File dialogs use `zenity`/`kdialog` when present, with a built-in
fallback dialog otherwise.

## Run

```sh
talking-logo-studio                  # GUI
talking-logo-studio --gui file.wav   # GUI with a file loaded
talking-logo-studio file.wav --clean --mood happy --format both -o ~/out   # headless render
talking-logo-studio --selftest       # DSP self-check
```

Headless options: `--mood`, `--format webm|mp4|both`, `--aspect square|wide|tall`,
`--size`, `--fps`, `--start`, `--secs`, `--bg black|white|green|blue|#rrggbb`,
`--clean`, `--gain`, `--intensity`, `--sensitivity`, `--wav`, `-o`.
Run with `--help` for details.

## What it does

- **Records** voice (cpal, native — no ffmpeg subprocess), with a lead-in
  measurement the export can skip as the silent intro.
- **Cleans the voice** with an enhanced chain: DC removal + de-click →
  high-pass → hum notches → **input level-matching for the AI model** →
  **native in-process RNNoise** (both models embedded; no ffmpeg arnndn spawn)
  → de-ess → clear EQ → **presence/air exciter** → compression → noise gate →
  single-gain **loudness match (−16 LUFS BS.1770)** → **look-ahead limiter**.
- **Edits audio in memory**: cut/silence/keep/gap/paste/insert file, remove
  long pauses, undo/redo, all sample-accurate with mood-marker time remapping.
- **Effects with preview**: Enhance, AI NR, classic spectral NR (with noise
  profile), hum removal, de-click, de-clip, **de-pop (plosive control)**,
  **presence/air**, de-ess, EQ presets, bass/treble, normalize (LUFS/peak),
  amplify, speed, compress, gate, limit, reverse, fades. With *Preview
  effects* on you hear before/after looped and apply with Enter.
- **Animates the face**: 12 moods with markers on the timeline (right-click to
  change, drag to move), envelope-driven mouth, blinking/browsing idle motion,
  glitch mood, per-mood or custom colors.
- **Exports** transparent WebM (VP9 alpha — needs an ffmpeg/libvpx build with
  VP9 alpha support, e.g. distro packages) or MP4 with a background, frames
  piped raw to ffmpeg (no temp PNGs). Also exports the cleaned WAV.
- **Live mic**: turns your microphone into an enhanced virtual microphone
  (“Talking Logo Mic (Enhanced)”) for calls/recording apps, with hum removal,
  AI NR, auto-leveling and optional monitoring.
- **Projects**: `.tlproj` JSON (compatible with the Python app's format);
  settings in `~/.config/talking-logo/settings.json`.

Keyboard: Space play, Shift+Space play selection, R record, M mood marker,
I/O window in/out, arrows seek, +/− zoom, 0 fit, Ctrl+Z/Y/X/C/V/A/O/S/E, F1 help.

## Notes vs. the Python original

Everything from the Python app is reimplemented natively and improved:
RNNoise runs in-process with level normalization (quiet cheap mics get cleaned
properly), editing is lossless in-memory instead of temp-WAV re-encodes,
recording/playback use cpal instead of ffmpeg/ffplay subprocesses, loudness is
measured with a proper BS.1770 implementation, and there are two new effects
(de-pop, presence/air).

## License

MIT — see [LICENSE](LICENSE).
