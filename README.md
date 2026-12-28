<p align="center">
  <img src="assets/icon.svg" width="96" height="96" alt="MonoASCII icon" />
</p>
<h1 align="center">MonoASCII</h1>

<p align="center">
  <b>Bless your desktop with the beauty of ASCII</b><br />
  C99 CLI · GPU studio · runs locally · no accounts, no telemetry
</p>
<br>

<p align="center">
  <img src="assets/demo.webp" width="100%" alt="An ASCII live wallpaper made with MonoASCII, running on a desktop" />
</p>
<p align="center"><sub>(Here's my rice, if you care)</sub></p>

## A little demo

<table>
  <tr>
    <td align="center" width="50%"><img src="assets/before.webp" width="100%" alt="Original artwork of a king raising a crown" /><br /><sub>Before</sub></td>
    <td align="center" width="50%"><img src="assets/after.webp" width="100%" alt="The same artwork redrawn in ASCII characters" /><br /><sub>After</sub></td>
  </tr>
</table>

<p align="center"><sub>Demo art comes from third-party wallpapers and belongs to its original creators. The MonoASCII license doesn't cover it.</sub></p>
<br>

## One video, many looks

Same frame, different presets. Of course you can tweak every value and save your own presets.

<table>
  <tr>
    <td align="center"><img src="assets/editorial-color.webp" alt="Editorial Color preset" /><br /><sub>Editorial Color</sub></td>
    <td align="center"><img src="assets/editorial-mono.webp" alt="Editorial Mono preset" /><br /><sub>Editorial Mono</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/fine-color.webp" alt="Fine Color preset" /><br /><sub>Fine Color</sub></td>
    <td align="center"><img src="assets/fine-mono.webp" alt="Fine Mono preset" /><br /><sub>Fine Mono</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/coarse-16px.webp" alt="Coarse 16px preset" /><br /><sub>Coarse 16px</sub></td>
    <td align="center"><img src="assets/vivid-poster.webp" alt="Vivid Poster preset" /><br /><sub>Vivid Poster</sub></td>
  </tr>
</table>

## Why does this exist?

Generic wallpapers start feeling boring at some point, and it's a hassle to find genuinely good ASCII ones, especially live wallpapers. MonoASCII takes an image or a video and redraws it in ASCII, monochrome or color, sharp enough to actually sit behind your windows.

It comes in two flavors: **`monoascii`** is the CLI tool for quick generation, and **`monoascii-studio`** is a desktop app for editing with a real-time preview until it matches exactly to your taste. You can then export it as an image or a video.

## What's in it

- Images and videos in; `.png`, `.jpg`, `.webp`, `.ppm`, `.svg`, `.txt`, `.ansi`, `.mp4`, `.mkv`, `.webm`, and `.mov` out.
- Monochrome by default. `vivid` and `mask` color modes plus bloom, if you're feeling fancy.
- 9 themes, 8 CLI presets, and your own hex colors, fonts, and characters.
- Batch mode, for converting that whole wallpaper folder you've been hoarding.
- Terminal preview, because of course.
- A tiny CLI: about 328 KiB stripped, with no GPU or VM needed.
- Quick Save never overwrites your originals.

## Installation

### Download (Recommended)

Grab prebuilt binaries from the [latest GitHub Release](https://github.com/devadansaikia/monoascii/releases/latest):

- **Windows:** Download `monoascii-windows-x86_64.zip`, unzip, and double-click `monoascii-studio.exe` (or run `monoascii.exe` from PowerShell). No extra libraries needed. For video support, run `winget install Gyan.FFmpeg`.
  *Heads-up: `v0.1.0` Windows binaries are currently unsigned (see our [Code signing policy](SIGNING.md)). On SmartScreen, click **More info** → **Run anyway**; if Smart App Control blocks them, build from source or wait for signed releases.*
- **Linux (x86-64):** Download `monoascii-linux-x86_64.tar.gz` and extract `monoascii` and `monoascii-studio` into `~/.local/bin/` (plus `ffmpeg` for video).
- **macOS (Apple Silicon):** Download `monoascii-macos-arm64.tar.gz`, install runtime libs via `brew install freetype libpng jpeg-turbo webp` (plus `ffmpeg` for video), and run `xattr -cr monoascii monoascii-studio` once since the binaries are unsigned.

### Build from source

Optional: `ffmpeg` and `ffprobe` on `PATH` for video support. For Studio, install Rust via [`rustup`](https://rustup.rs).

<details>
<summary><b>Arch Linux</b></summary>

```bash
# CLI
sudo pacman -S --needed base-devel pkgconf freetype2 fontconfig libpng libjpeg-turbo libwebp zlib

# Studio extras
sudo pacman -S --needed libxkbcommon libxkbcommon-x11 wayland libxcb libx11 vulkan-icd-loader vulkan-headers
```

</details>

<details>
<summary><b>Fedora</b></summary>

```bash
# CLI
sudo dnf install gcc make pkgconf-pkg-config freetype-devel fontconfig-devel libpng-devel libjpeg-turbo-devel libwebp-devel zlib-devel

# Studio extras
sudo dnf install libxkbcommon-devel libxkbcommon-x11-devel wayland-devel libxcb-devel libX11-devel vulkan-loader-devel
```

</details>

<details>
<summary><b>Debian / Ubuntu</b></summary>

```bash
# CLI
sudo apt install build-essential pkg-config libfreetype6-dev libfontconfig1-dev libpng-dev libjpeg-dev libwebp-dev zlib1g-dev

# Studio extras
sudo apt install libxkbcommon-dev libxkbcommon-x11-dev libwayland-dev libxcb1-dev libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev libx11-dev libvulkan-dev
```

</details>

<details>
<summary><b>macOS (Homebrew + Xcode CLT)</b></summary>

```bash
xcode-select --install
brew install freetype libpng jpeg-turbo webp pkg-config
# Optional: add `fontconfig` if you want Fontconfig matching in the CLI
```

</details>

<details>
<summary><b>Windows (MSVC + vcpkg)</b></summary>

Install `freetype`, `libpng`, `libjpeg-turbo`, `libwebp`, and `zlib` via `vcpkg`, and make sure `pkgconf` is on `PATH` so `studio/build.rs` discovers include and link flags cleanly.

</details>

```bash
git clone https://github.com/devadansaikia/monoascii.git
cd monoascii
```

#### CLI

```bash
make              # portable build with runtime x86-64 AVX2+FMA dispatch
make NATIVE=1     # optimize specifically for host CPU (-march=native)
make PORTABLE=1   # disable host vector extensions explicitly
make install      # installs to ~/.local/bin/monoascii
```

#### Studio

```bash
cargo build --release --manifest-path studio/Cargo.toml
./studio/target/release/monoascii-studio [file-or-folder]
```

Install both release binaries to `~/.local/bin/` (run `make` first if you haven't built the CLI yet):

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

# Directional etched line-art for anime, manga, and sketches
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

## Using the Studio

If you don't wanna mess with the CLI, there's a desktop app too—a full editor where you can open a file or folder, tweak settings, and preview everything live:

1. Hit **Open** and pick an image, video, or folder (or just drag it in).
2. Click a preset until something looks good.
3. Fiddle with sliders until it looks *right*.
4. **Export**, or **Copy CLI** to repeat the same look from the terminal.

Presets and type are on the left, color and tone are on the right, and your art sits in the middle.

<p align="center">
  <img src="assets/studio.webp" width="100%" alt="MonoASCII Studio with presets on the left, the preview in the middle, and color and tone controls on the right" />
</p>

<!-- ### From Studio to desktop

<p align="center">
  <img src="assets/studio-to-desktop.webp" width="100%" alt="Switching from MonoASCII Studio to the finished live wallpaper on the desktop" />
</p> -->

<details>
<summary><b>Top bar and playback</b></summary>

<p align="center">
  <img src="assets/open-menu.webp" width="495" alt="The Open menu with image, video, and folder options" />
</p>

<p align="center">
  <img src="assets/file-picker.webp" width="700" alt="Picking a video in the file dialog" />
</p>

<p align="center">
  <img src="assets/folder-browser.webp" width="457" alt="Browsing the files in a folder with thumbnails" />
</p>

<p align="center">
  <img src="assets/zen-mode.webp" width="100%" alt="Playing a video and switching into Zen Mode" />
</p>

| Control | What it does |
| :--- | :--- |
| Panel buttons (both corners) | Show or hide the left and right panels. |
| **Open** | Open an image, video, or folder. *(The dialog filters PNG/JPG/WebP/BMP; `.ppm`/`.pgm` still work via CLI or drag-and-drop.)* |
| Save icon | Quick Save a copy into a `monoascii/` folder next to the original. |
| `<` `16 / 18` `>` | Step through the files in a folder, or click the number to browse thumbnails. |
| Info strip | Videos show source resolution, FPS, length, ASCII grid size, and render time; stills show ASCII grid size, output target size, and render time (both append `· GPU` when running on GPU). |
| **Fit** / **1:1** | Fit to the window, or view actual pixels. |
| Eye icon | Compare with the original. |
| Full-screen icon | Zen Mode, which hides everything but the art. |
| Play button and timeline | Play, pause, and scrub through videos. |

</details>

<details>
<summary><b>Presets</b></summary>

<p align="center">
  <img src="assets/preset-search.webp" width="346" alt="Searching presets and pinning them" />
</p>

<p align="center">
  <img src="assets/save-preset.webp" width="425" alt="Saving a new preset and pinning it to the grid" />
</p>

- **Pinned** holds six one-click looks. **Library** holds the rest, including your own.
- Search by name, or filter by **All**, **Mine**, and **Built-in**. The pin icon keeps a preset in the grid.
- A `*` next to the preset name means you've changed something since loading it.
- Use the buttons next to the name to save a new preset, revert your changes, or find more options such as import and export.

</details>

<details>
<summary><b>Grid and type</b></summary>

| Setting | What it does |
| :--- | :--- |
| **Grid Size** (6 to 24 px) | Size of each character. Smaller means more detail, bigger means chunkier. |
| **Line Height** (0.75 to 1.20) | Space between rows. Lower packs them tighter. |
| **Charset** | Which characters get used. **Std** is the standard set, **Edt** an editorial one, **Min** a pared-back one, **Blk** mixes ASCII characters with Unicode block shades and half-blocks, and **Full** is all printable ASCII. |
| **Render Mode** | How characters are picked. **Auto** decides for you. **Hyb** mixes shading and shapes, **Pure** is strict two-color, **Tone** is smooth shading, **Edge** is etched line art, and **Ink** suits sketches and bright drawings. |
| **Font** | Any installed monospace font. |

</details>

<details>
<summary><b>Color and glow</b></summary>

| Setting | What it does |
| :--- | :--- |
| **Mono** | One ink color on one background. |
| **Mask** | Characters take their colors from the original. |
| **Vivid** | Like Mask, but brighter, so dark areas don't get muddy. |
| **Bloom** (0 to 0.80) | Glow around the characters. |
| **Color Sat** (0 to 2) | How saturated the colors are in Mask and Vivid. |
| **FG Ink** / **BG Surface** | Character color and background color. |

</details>

<details>
<summary><b>Tone</b></summary>

| Setting | What it does |
| :--- | :--- |
| **Contrast** (0.50 to 2.50) | Difference between lights and darks. |
| **Brightness** (-0.40 to +0.40) | Makes the whole thing lighter or darker. |
| **Gamma** (0.50 to 2.00) | Adjusts the midtones. |
| **Edge Focus** (0 to 1) | How strongly outlines stand out. |
| **Black Floor** (0 to 0.300) | Anything darker than this turns clean black. Raise it to get rid of noisy shadows. |
| **Auto Tone** | Balances the tones for you. |
| **Invert** | Flips light and dark. |

</details>

<details>
<summary><b>Output and export</b></summary>

<p align="center">
  <img src="assets/export.webp" width="456" alt="The video export dialog" />
</p>

| Control | What it does |
| :--- | :--- |
| **1080p** / **1440p** / **Source** | Size of the exported file. |
| Camera icon | Save the current video frame as a PNG. |
| **Copy CLI** | Copy the matching `monoascii` command. |
| **Export** | Save a PNG or a video. For video, pick the format, **Quality (CRF)** (`Crisp 24`, `Balanced 31`, or `Small 36`), pixel format, and **Mute audio (wallpaper)** (hidden when the source has no audio or when exporting WebM). `yuv444p` keeps colored text sharper, while `yuv420p` plays in more places. |

</details>

**Slider tricks:** scroll over one to adjust it, click its number to type a value, and double-click to reset it.

## Keyboard Shortcuts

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

## Some nerd stuff

If you wanna see what's going on under the hood... here you go:

<details>
<summary><b>How it picks characters</b></summary>

- Linear-light Mitchell resampling (`cover`, `contain`, `stretch`) and CIE `L*` perceptual tone mapping.
- Tile-based CLAHE local contrast with noise-floor gating and pre-quantize unsharp detail boost.
- Full-resolution Scharr structure-tensor edge orientation, 12-zone staggered Gaussian shape calibration with external directional contrast enhancement, and 2×2×4-orientation HOG stroke/corner/curve matching across the full ASCII vocabulary.
- Edge-aware serpentine Floyd-Steinberg dithering + Interleaved Gradient Noise micro-stippling + smooth-region isotropy preference (eliminates banding and letter-soup artifacts in smooth skies and gradients).
- True character opacity shading (`--floor`) paired with pure-black shadow preservation (`--black-floor`) and Weber-contrast + DoG outline priority (`--edge-focus`, `--edge-boost`).
- Automatic light-paper ink detection (`--mode auto`) so manga/ink sketches render cleanly on dark or light backgrounds without white-block blowout.

</details>

<details>
<summary><b>GPU backend and benchmarks</b></summary>

- Runs the full interactive & video pipeline (`resample → CIE L* → histogram/Auto-Tone → 48-tile CLAHE → Scharr/ink → 12-zone/HOG glyph match → glyph blit → hue-safe bilinear bloom → direct BGRA8`) in a single `wgpu` command submission using baseline `Features::empty()` / `Limits::default()`.
- FreeType rasterization stays 100% C99-authoritative (`ma_session_get_atlas`) and is uploaded once per font/size/charset change.
- Automatically rejects CPU/software rasterizers via `wgpu::DeviceType::Cpu` (e.g., Lavapipe, llvmpipe, SwiftShader, WARP) and falls back seamlessly to CPU `MaSession` if no hardware GPU is available or on any runtime validation/OOM error.
- Override backend selection anytime with `MONOASCII_BACKEND=auto|gpu|cpu` (default: `auto`).
- Unlocks **native full-res 2560×1440 live video playback** on GPU (no preview downscaling or brightness shift) and keeps 1080p scaling on CPU fallback. Exact serpentine error diffusion stays enabled for settled still images; paused video frames match live playback and exported video (`fast = true`).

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
- `studio/build.rs` compiles the C engine directly via `cc` (no GNU `make` required for `cargo build`), using OS-native config paths (`~/.config`, `~/Library/Application Support`, `%APPDATA%`). For font discovery, Studio uses `fc-list` with a recursive monospace directory fallback when unavailable; the C engine uses Fontconfig (`MA_HAS_FONTCONFIG`) with its own OS font directory-scan fallback when built without Fontconfig.

</details>

<details>
<summary><b>Running the tests</b></summary>

```bash
make test                                              # C unit tests
make asan                                              # AddressSanitizer + UndefinedBehaviorSanitizer checks
cd studio && cargo test --release                      # Rust unit + GPU fidelity/smoke tests (skips GPU test cleanly on CPU-only runners)
cd studio && MONOASCII_BACKEND=cpu cargo test --release
python3 tests/eval_visual.py                           # requires numpy, Pillow, ffmpeg; set MONOASCII_WALL_ROOT to your wallpapers dir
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

See the [Code signing policy](SIGNING.md) for binary provenance, verification, and release signing details.
