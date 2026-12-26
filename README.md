# monoascii

A very lightweight local C99 engine that turns any wallpaper into high-quality monochrome ASCII artwork.

## Highlights

- **Tiny native footprint**: ~208 KiB unstripped (~195 KiB stripped; ~200 KiB unstripped with `PORTABLE=1`) C99 binary using standard system libraries (`freetype2`, `fontconfig`, `libpng`, `libjpeg-turbo`, `libwebp`), zero VM or heavy runtime dependencies.
- **Hybrid structural + tonal + directional edge engine**:
  - Linear-light Mitchell resampling (`cover`, `contain`, `stretch`) and CIE `L*` perceptual tone mapping.
  - Tile-based CLAHE local contrast with noise-floor gating and pre-quantize unsharp detail boost.
  - Full-resolution Scharr structure-tensor edge orientation, 12-zone staggered Gaussian shape calibration with external directional contrast enhancement, and 2x2x4-orientation HOG (AISS-inspired) stroke/corner/curve matching across the full ASCII vocabulary (`b d p q L 7 J Y V r c u n m w`, diagonals, punctuation, and fills).
  - Edge-aware serpentine Floyd-Steinberg dithering + Interleaved Gradient Noise micro-stippling + smooth-region isotropy preference (eliminates banding and letter-soup artifacts in smooth skies and gradients).
  - True character opacity shading (`--floor`) paired with pure-black shadow preservation (`--black-floor`) and Weber-contrast + DoG outline priority (`--edge-focus`, `--edge-boost`).
  - Automatic light-paper ink detection (`--mode auto`) so manga/ink sketches render cleanly on dark or light backgrounds without white-block blowout.
- **Optional color & glow**: `--color none` (default monochrome fast path), `--color vivid` (peak-normalized per-cell color with no double-darkening), and `--color mask` (per-pixel source RGB stenciled through glyph alpha), paired with tunable `--color-sat` and half-res hue-preserving `--bloom` (parallelized on video).
- **Multiple exports**: `.png` (default), `.jpg`, `.webp`, `.svg`, `.txt`, `.ansi`, `.ppm`, plus `--preview` in terminal and `--batch` directory conversion.
- **Auto screen resolution**: Reads primary connected display from `/sys/class/drm` (or specify `--size WxH`).

## Build & Install

```bash
make              # portable build with runtime x86-64 AVX2+FMA dispatch
make NATIVE=1     # optimize specifically for host CPU (-march=native)
make install      # installs to ~/.local/bin/monoascii
```

## Usage

```bash
# Default obsidian monochrome wallpaper at native screen resolution
monoascii input.jpg wallpaper.png

# Pure 2-color binary ink wallpaper
monoascii input.jpg wallpaper.png --preset crisp

# Fine 8px lattice (~384x98 cells) for dense photography
monoascii input.jpg wallpaper.png --preset fine

# Directional etched line-art for anime, manga, sketches
monoascii input.png wallpaper.png --preset etching

# Monochrome CRT phosphor green or archival paper print
monoascii input.jpg crt.png --preset crt
monoascii input.jpg print.png --preset print

# Editorial color preset (14px, editorial charset, line-height 0.92, --color mask, --bloom 0.25)
monoascii input.jpg editorial.png --preset editorial

# Override any preset default with explicit flags (e.g. vivid color, larger grid, no bloom)
monoascii input.jpg custom.png --preset editorial --font-size 16 --color vivid --bloom 0

# Experimental color modes with optional saturation and hue-preserving glow
monoascii input.jpg mask.png --color mask --bloom 0.25 --color-sat 1.15
monoascii input.jpg vivid.png --color vivid --bloom 0.20

# Custom monochrome palette & font
monoascii input.jpg out.png --fg '#e4e0d8' --bg '#101010' --font "Hack" --font-size 12

# Batch convert a folder
monoascii --batch ~/Pictures/Wallpapers/Nature --outdir ~/Pictures/ASCII

# Vector SVG or ANSI terminal preview
monoascii input.jpg wall.svg
monoascii input.jpg --preview
```

## monoascii-studio

A native, dark-mode desktop studio built with standalone `gpui` and linked directly to the C99 `monoascii` engine (`MaSession`, fused direct BGRA output) for live-grading stills and looping video wallpapers with full CLI parity (`Copy CLI` emits exact reproducible `monoascii` flags).

### Build & Run

```bash
make
cd studio && cargo build --release
./target/release/monoascii-studio [file-or-folder]
```

Or install both binaries to `~/.local/bin/`:

```bash
install -m 755 build/monoascii ~/.local/bin/monoascii
install -m 755 studio/target/release/monoascii-studio ~/.local/bin/monoascii-studio
```

### Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl+O` | Open image or video |
| `Ctrl+Shift+O` | Open folder (indexes images & videos naturally) |
| `[` / `]` | Previous / next file in active folder |
| `Ctrl+[` / `Ctrl+]` | Toggle Left (Presets/Style) / Right (Color/Tone/Export) panel |
| `Ctrl+\` | Toggle Zen Mode |
| `Ctrl+K` | Focus preset search / open Quick Preset Palette |
| `Ctrl+S` | Quick Save non-destructive copy to `<dir>/monoascii/` |
| `Ctrl+Shift+S` | Export dialog (PNG / Video) |
| `Space` | Play / pause video |
| Hold `C` | Compare original source image / frame |
| `Ctrl+=` / `Ctrl+-` / `Ctrl+0` | Scale UI up / down / reset to 100% |

### Cross-Platform Notes

- The default C99 build is portable across older x86-64 CPUs and ARM64 (no unconditional `-mavx2 -mfma` flags) and uses runtime CPUID AVX2+FMA dispatch on modern x86-64 hosts; pass `NATIVE=1` to `make` for `-march=native`.
- `studio/build.rs` compiles the C engine directly via `cc` (no GNU `make` required for `cargo build`), using OS-native config paths (`~/.config`, `~/Library/Application Support`, `%APPDATA%`) and a recursive monospace font fallback scanner when `fc-list` is unavailable.
- Video probing, playback, thumbnails, and export require `ffmpeg` and `ffprobe` on `PATH` (preview decoding caps at `fps=30` and `-threads 2` for lower CPU/thermal load).

## Testing

```bash
make test          # C unit tests
make asan          # AddressSanitizer + UndefinedBehaviorSanitizer checks
python3 tests/eval_visual.py
```
