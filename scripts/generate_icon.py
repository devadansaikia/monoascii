#!/usr/bin/env python3
"""Deterministic generator for the unified MonoASCII Halftone / Dot-Matrix '#' app icon.

Single vector master rendered identically to:
  - assets/icon.svg  (1024x1024 transparent pure-<circle> vector SVG, zero <filter>/<text>)
  - assets/icon.png  (1024x1024 transparent RGBA PNG, 4x supersampled anti-aliased)
  - assets/icon.ico  (multi-res PNG-encoded ICO: 16, 24, 32, 48, 64, 128, 256 px)
"""

from __future__ import annotations

import math
import struct
from io import BytesIO
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageDraw

SIZE = 1024
SS = 4  # 4x supersampling (4096x4096 -> 1024x1024 Lanczos) for silk-smooth dots.

GRID_N = 13
BAR_A = 3
BAR_B = 9
SKEW_DEG = -8.0  # Continuous affine skewX(-8deg) around canvas center (512, 512).
FOOTPRINT = 0.84  # ~84% of canvas so visual weight matches tileless launcher icons.

# High-contrast stepped halftone tiers (all opacity 1.0 so small icons stay bright).
# (diameter_fraction_of_pitch, hex_color)
TIER_CORE = (0.84, "#F5F3EE")      # bone-white bar spines & 4 intersections
TIER_SHOULDER = (0.64, "#DCDAD4")  # crisp light silver shoulders
TIER_ACCENT = (0.43, "#A8A6A0")    # clean outer halftone accents / arm tapers

TIERS = {
    3: TIER_CORE,
    2: TIER_SHOULDER,
    1: TIER_ACCENT,
}


def build_tier_matrix() -> List[List[int]]:
    """Build strictly H- and V-symmetric 13x13 halftone tier matrix (0 = empty)."""
    mat = [[0 for _ in range(GRID_N)] for _ in range(GRID_N)]
    for r in range(GRID_N):
        for c in range(GRID_N):
            dv = min(abs(c - BAR_A), abs(c - BAR_B))
            dh = min(abs(r - BAR_A), abs(r - BAR_B))
            on_v = dv == 0
            on_h = dh == 0
            adj_v = dv == 1
            adj_h = dh == 1
            in_r_tip = r in (0, GRID_N - 1)
            in_c_tip = c in (0, GRID_N - 1)

            if on_v and on_h:
                mat[r][c] = 3
            elif (on_v and not in_r_tip) or (on_h and not in_c_tip):
                mat[r][c] = 3
            elif (on_v and in_r_tip) or (on_h and in_c_tip):
                mat[r][c] = 2
            elif (adj_v and not in_r_tip) or (adj_h and not in_c_tip):
                # Soften exact outer tips of the 3-dot bar shoulders into Tier 1.
                mat[r][c] = 2
            elif (adj_v and in_r_tip) or (adj_h and in_c_tip):
                mat[r][c] = 1

    # Enforce strict mathematical symmetry (horizontal & vertical mirrors).
    mirror_h = [list(reversed(row)) for row in mat]
    mirror_v = list(reversed(mat))
    assert mat == mirror_h == mirror_v, "Halftone matrix failed H/V symmetry invariant!"
    return mat


def collect_dots(mat: List[List[int]]) -> Tuple[List[Tuple[float, float, float, str]], float]:
    """Return unskewed dot list (cx, cy, radius, hex_color) in 1024x1024 coords + cell pitch."""
    span = SIZE * FOOTPRINT
    pitch = span / GRID_N
    origin = (SIZE - span) * 0.5
    dots: List[Tuple[float, float, float, str]] = []
    for r in range(GRID_N):
        for c in range(GRID_N):
            tier = mat[r][c]
            if tier == 0:
                continue
            diam_frac, color = TIERS[tier]
            cx = origin + (c + 0.5) * pitch
            cy = origin + (r + 0.5) * pitch
            radius = 0.5 * pitch * diam_frac
            dots.append((cx, cy, radius, color))
    return dots, pitch


def _skew_point(x: float, y: float, tan_a: float) -> Tuple[float, float]:
    half = SIZE * 0.5
    return (half + (x - half) + (y - half) * tan_a, y)


def _hex_rgba(hx: str) -> Tuple[int, int, int, int]:
    hx = hx.lstrip("#")
    return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16), 255)


def write_svg(dots: List[Tuple[float, float, float, str]], out_path: Path) -> None:
    """Write pure <circle> vector SVG with continuous skewX transform around (512, 512)."""
    circles = [
        f'    <circle cx="{cx:.2f}" cy="{cy:.2f}" r="{rad:.2f}" fill="{color}"/>'
        for cx, cy, rad, color in dots
    ]
    svg = "\n".join([
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" viewBox="0 0 {SIZE} {SIZE}">',
        f'  <g transform="translate(512 512) skewX({SKEW_DEG:g}) translate(-512 -512)">',
        *circles,
        "  </g>",
        "</svg>",
        "",
    ])
    out_path.write_text(svg, encoding="utf-8")


def render_png(dots: List[Tuple[float, float, float, str]]) -> Image.Image:
    """4x supersampled exact rasterization of the skewed circular halftone dots."""
    hi = SIZE * SS
    canvas = Image.new("RGBA", (hi, hi), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    tan_a = math.tan(math.radians(SKEW_DEG))
    segs = 48  # Smooth polygon approximation of a sheared circle in 4096x4096 space.

    for cx, cy, rad, color in dots:
        rgba = _hex_rgba(color)
        pts = []
        for i in range(segs):
            ang = (2.0 * math.pi * i) / segs
            ux = cx + rad * math.cos(ang)
            uy = cy + rad * math.sin(ang)
            sx, sy = _skew_point(ux, uy, tan_a)
            pts.append((sx * SS, sy * SS))
        draw.polygon(pts, fill=rgba)

    return canvas.resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def write_ico(master: Image.Image, out_path: Path) -> None:
    """Write unified multi-res PNG-encoded ICO (16, 24, 32, 48, 64, 128, 256 px)."""
    sizes = [16, 24, 32, 48, 64, 128, 256]
    entries = []
    blobs = []
    for s in sizes:
        frame = master.resize((s, s), Image.Resampling.LANCZOS)
        buf = BytesIO()
        frame.save(buf, format="PNG", optimize=True)
        blob = buf.getvalue()
        blobs.append(blob)
        entries.append((s, len(blob)))

    header = struct.pack("<HHH", 0, 1, len(entries))
    offset = 6 + 16 * len(entries)
    directory = bytearray()
    for s, length in entries:
        dim_byte = 0 if s >= 256 else s
        directory += struct.pack(
            "<BBBBHHII",
            dim_byte, dim_byte, 0, 0, 1, 32, length, offset
        )
        offset += length

    out_path.write_bytes(header + bytes(directory) + b"".join(blobs))


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    assets_dir = repo_root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    mat = build_tier_matrix()
    dots, pitch = collect_dots(mat)
    tier_counts = {t: sum(row.count(t) for row in mat) for t in (3, 2, 1)}

    svg_path = assets_dir / "icon.svg"
    png_path = assets_dir / "icon.png"
    ico_path = assets_dir / "icon.ico"

    write_svg(dots, svg_path)
    master = render_png(dots)
    master.save(png_path, format="PNG", optimize=True)
    write_ico(master, ico_path)

    print(f"Unified halftone master: {GRID_N}x{GRID_N} grid (pitch={pitch:.2f}px, skewX={SKEW_DEG:g}deg)")
    print(f"Symmetry check: mat == mirror_h == mirror_v PASSED")
    print(f"Total dots: {len(dots)} (core={tier_counts[3]}, shoulder={tier_counts[2]}, accent={tier_counts[1]})")
    print(f"  {svg_path} ({svg_path.stat().st_size:,} bytes)")
    print(f"  {png_path} ({png_path.stat().st_size:,} bytes)")
    print(f"  {ico_path} ({ico_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
