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
make
make PORTABLE=1   # build without host -mavx2 -mfma auto-detection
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

## Testing

```bash
make test          # C unit tests
make asan          # AddressSanitizer + UndefinedBehaviorSanitizer checks
python3 tests/eval_visual.py
```
