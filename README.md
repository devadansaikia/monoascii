<h1 align="center">MonoASCII</h1>

<p align="center">
  <b>Bless your desktop with the beauty of ASCII</b><br />
  C99 CLI · GPU studio · runs locally · no accounts, no telemetry
</p>

<!-- Add your showcase here: a short looping clip first, then a before/after. -->

## Why does this exist?

Because a normal wallpaper just wasn't made of enough text. MonoASCII takes an image or a video and redraws it in ASCII, monochrome or color, sharp enough to actually sit behind your windows.

It comes in two flavors: `monoascii` for the terminal folks, and **MonoASCII Studio** for when you'd rather drag sliders until it looks right. Studio has a **Copy CLI** button, so you can tune by eye and script it later.

## What's in it

- Images and videos in; `.png`, `.jpg`, `.webp`, `.ppm`, `.svg`, `.txt`, `.ansi`, `.mp4`, `.mkv`, `.webm`, and `.mov` out.
- Monochrome by default. `vivid` and `mask` color modes plus bloom, if you're feeling fancy.
- 9 themes, 8 CLI presets, and your own hex colors, fonts, and characters.
- Batch mode, for converting that whole wallpaper folder you've been hoarding.
- Terminal preview, because of course.
- A tiny CLI: about 328 KiB stripped, with no GPU or VM needed.
- Quick Save never overwrites your originals.

## Installation

You'll need a few libraries first.

- **Linux (Debian/Ubuntu):**
  `sudo apt install build-essential pkg-config libfreetype6-dev libfontconfig1-dev libpng-dev libjpeg-dev libwebp-dev zlib1g-dev`
  *(For MonoASCII Studio, also install: `libxkbcommon-dev libxkbcommon-x11-dev libwayland-dev libxcb1-dev libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev libx11-dev libvulkan-dev` and Rust via `rustup`.)*
- **macOS (Homebrew + Xcode CLT):**
  `xcode-select --install && brew install freetype libpng jpeg-turbo webp pkg-config` *(add `fontconfig` optionally if you want Fontconfig matching in the CLI)*
- **Windows (MSVC + vcpkg):**
  Install `freetype`, `libpng`, `libjpeg-turbo`, `libwebp`, and `zlib` via `vcpkg` (plus `pkgconf` on `PATH` so `studio/build.rs` discovers include/link flags cleanly).
- **Optional (video):** `ffmpeg` and `ffprobe` on `PATH` for video probing, live preview playback, thumbnails, and video export.

### CLI

```bash
git clone https://github.com/devadansaikia/monoascii.git
cd monoascii
```

```bash
make              # portable build with runtime x86-64 AVX2+FMA dispatch
make NATIVE=1     # optimize specifically for host CPU (-march=native)
make PORTABLE=1   # disable host vector extensions explicitly
make install      # installs to ~/.local/bin/monoascii
```

### Studio

```bash
cd studio && cargo build --release
./target/release/monoascii-studio [file-or-folder]
```

Install both release binaries to `~/.local/bin/`:

```bash
install -m 755 build/monoascii ~/.local/bin/monoascii
install -m 755 studio/target/release/monoascii-studio ~/.local/bin/monoascii-studio
```

## Usage

```bash
# Default obsidian monochrome wallpaper at native screen resolution
monoascii input.jpg wallpaper.png

# Pure 2-color binary ink wallpaper
monoascii input.jpg wallpaper.png --preset crisp

# Fine 8px lattice for dense photography
monoascii input.jpg wallpaper.png --preset fine

# Directional etched line-art for anime, manga, sketches
monoascii input.png wallpaper.png --preset etching

# Monochrome CRT phosphor green or archival paper print
monoascii input.jpg crt.png --preset crt
monoascii input.jpg print.png --preset print

# Editorial color preset (14px, editorial charset, line-height 0.92, --color mask, --bloom 0.25)
monoascii input.jpg editorial.png --preset editorial

# Override any preset default with explicit flags
monoascii input.jpg custom.png --preset editorial --font-size 16 --color vivid --bloom 0

# Color modes with optional saturation and hue-preserving glow
monoascii input.jpg mask.png --color mask --bloom 0.25 --color-sat 1.15
monoascii input.jpg vivid.png --color vivid --bloom 0.20

# Custom palette & font
monoascii input.jpg out.png --fg '#e4e0d8' --bg '#101010' --font "Hack" --font-size 12

# Batch convert a folder
monoascii --batch ~/Pictures/Wallpapers/Nature --outdir ~/Pictures/ASCII

# Vector SVG or ANSI terminal preview
monoascii input.jpg wall.svg
monoascii input.jpg --preview
```

## Keyboard Shortcuts

Mouse users, you can stay this time. There are sliders.

| Shortcut | Action |
|---|---|
| `Open` dropdown / `Ctrl+O` | Open image or video |
| `Ctrl+Shift+O` | Open folder (indexes images & videos naturally with lazy thumbnails) |
| `[` / `]` | Previous / next file in active folder |
| `Ctrl+[` or `Ctrl+B` / `Ctrl+]` | Toggle Left (Presets/Style) / Right (Color/Tone/Export) panel |
| `Ctrl+\` | Toggle Zen Mode |
| `Ctrl+K` | Focus preset search / open Quick Preset Palette |
| `Ctrl+S` | Quick Save non-destructive copy to `<dir>/monoascii/` |
| `Ctrl+Shift+S` | Export dialog (PNG / Video) |
| `Space` | Play / pause video |
| Hold `C` | Compare original source image / frame |
| `Ctrl+=` / `Ctrl+-` / `Ctrl+0` | Scale UI up / down / reset to 100% |

## Nerd Stuff

Open these if you want to know what's going on under the hood.

<details>
<summary><b>How it picks characters</b></summary>

Linear-light Mitchell resampling (`cover`, `contain`, `stretch`) and CIE `L*` perceptual tone mapping.
- Tile-based CLAHE local contrast with noise-floor gating and pre-quantize unsharp detail boost.
- Full-resolution Scharr structure-tensor edge orientation, 12-zone staggered Gaussian shape calibration with external directional contrast enhancement, and 2x2x4-orientation HOG stroke/corner/curve matching across the full ASCII vocabulary.
- Edge-aware serpentine Floyd-Steinberg dithering + Interleaved Gradient Noise micro-stippling + smooth-region isotropy preference (eliminates banding and letter-soup artifacts in smooth skies and gradients).
- True character opacity shading (`--floor`) paired with pure-black shadow preservation (`--black-floor`) and Weber-contrast + DoG outline priority (`--edge-focus`, `--edge-boost`).
- Automatic light-paper ink detection (`--mode auto`) so manga/ink sketches render cleanly on dark or light backgrounds without white-block blowout.

</details>

<details>
<summary><b>GPU backend and benchmarks</b></summary>

- Runs the full interactive & video pipeline (`resample → CIE L* → histogram/Auto-Tone → 48-tile CLAHE → Scharr/ink → 12-zone/HOG glyph match → glyph blit → hue-safe bilinear bloom → direct BGRA8`) in a single `wgpu` command submission using baseline `Features::empty()` / `Limits::default()`.
- FreeType rasterization stays 100% C99-authoritative (`ma_session_get_atlas`) and is uploaded once per font/size/charset change.
- Automatically rejects software rasterizers (`Lavapipe` / `llvmpipe` / `SwiftShader` / `WARP`) and falls back seamlessly to CPU `MaSession` if no hardware GPU is available or on any runtime validation/OOM error.
- Override backend selection anytime with `MONOASCII_BACKEND=auto|gpu|cpu` (default: `auto`).
- Unlocks **native full-res `2560×1440` live video playback** on GPU (zero `6px` downscale dimming or scanline shift) and keeps `1080p` scaling on CPU fallback. Exact serpentine error diffusion stays enabled for settled still images; paused video frames match live playback and exported video (`fast = true`).

**Verified AC-power performance** (`Intel(R) Graphics (RPL-P)` integrated Vulkan, `65.9 GB/s` memcpy RW, `balanced` profile):

| Preset | CPU Fast | CPU Exact | WGSL Full GPU | Live 1440p Playback |
|---|---:|---:|---:|---|
| `1080p Editorial Mono` | 16.99 ms | 24.53 ms | **9.98 ms (~100 FPS)** | — |
| `1080p CRT` (`8px`, `mask`, `bloom 0.30`) | 21.82 ms | 34.92 ms | **15.54 ms (~64 FPS)** | — |
| `1440p CRT` (`8px`, `mask`, `bloom 0.30`) | 40.41 ms | 62.65 ms | **19.96 ms (~50 FPS)** | **34.3 FPS @ 33.1% CPU** *(vs. 15.4 FPS @ 481.0% CPU — 14.5× less CPU)* |

</details>

<details>
<summary><b>Cross-platform notes</b></summary>

- The default C99 build is portable across older x86-64 CPUs and ARM64 (no unconditional `-mavx2 -mfma` flags) and uses runtime CPUID AVX2+FMA dispatch on modern x86-64 hosts; pass `NATIVE=1` to `make` for `-march=native`.
- `studio/build.rs` compiles the C engine directly via `cc` (no GNU `make` required for `cargo build`), using OS-native config paths (`~/.config`, `~/Library/Application Support`, `%APPDATA%`) and a recursive monospace font fallback scanner when `fc-list` is unavailable.

</details>

<details>
<summary><b>Running the tests</b></summary>

```bash
make test                                              # C unit tests
make asan                                              # AddressSanitizer + UndefinedBehaviorSanitizer checks
cd studio && cargo test --release                      # Rust unit + GPU fidelity/smoke tests (skips GPU test cleanly on CPU-only runners)
cd studio && MONOASCII_BACKEND=cpu cargo test --release
python3 tests/eval_visual.py
```

</details>

## License

MonoASCII is made for personal use and community work, under the [MonoASCII Non-Commercial License](LICENSE).

- You're free to use, fork, modify, and contribute.
- Commercial use of the software is not allowed, even with credit.
- What you make with it (from your own or properly licensed source material) is yours, and you can use it however you like, including commercially.
- Forks and rebrands must stay non-commercial, with their source publicly available under the same license.
- Rebranded versions need meaningful changes, plus credit to the developer and a link to this repo.

Third-party libraries keep their own licenses. Portions of this software are copyright © The FreeType Project (www.freetype.org). All rights reserved. This software is based in part on the work of the Independent JPEG Group.