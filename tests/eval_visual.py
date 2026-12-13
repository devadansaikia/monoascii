#!/usr/bin/env python3
"""Quantitative & structural evaluation harness for monoascii across real wallpapers."""
import os
import subprocess
import sys
import tempfile
import time
import numpy as np
from PIL import Image, ImageOps

BIN = "/home/adan/Projects/monoascii/build/monoascii"
WALL_ROOT = "/home/adan/Pictures/Wallpapers"

REPRESENTATIVE = [
    ("Nature/iceland", "Nature & Landscapes/iceland-vestrahorn-black-sand-reflection.jpg", []),
    ("Nature/fuji", "Nature & Landscapes/mount-fuji-dusk-lake-kawaguchi.jpg", []),
    ("Nature/hallstatt_75mp", "Nature & Landscapes/hallstatt-village-austria-mist.jpg", []),
    ("Nature/dolomites", "Nature & Landscapes/dolomites-passo-giau-sunset.jpg", []),
    ("Anime/anime_ink", "Anime & Manga/anime-girl-glasses-monochrome.png", []),
    ("Anime/berserk", "Anime & Manga/berserk-guts-eclipse-wasteland.jpg", []),
    ("Anime/punpun", "Anime & Manga/oyasumi-punpun-void-eye.jpeg", []),
    ("Abstract/sunset", "Abstract & Dark Art/minimal-vector-sunset-highway.png", []),
    ("Abstract/beksinski", "Abstract & Dark Art/dark-art-beksinski-skeletal-reach.png", []),
    ("Abstract/sakura_webp", "Abstract & Dark Art/sakura-monochrome-life-death.webp", []),
    ("Gradient/tahoe_6k", "macos-tahoe-26-5k-6016x6016-22672.jpg", []),
    ("Theme/paper_print", "Nature & Landscapes/mount-fuji-dusk-lake-kawaguchi.jpg", ["--preset", "print"]),
    ("Theme/crisp_pure", "Nature & Landscapes/iceland-vestrahorn-black-sand-reflection.jpg", ["--preset", "crisp"]),
    ("Theme/crt_green", "Nature & Landscapes/mount-fuji-dusk-lake-kawaguchi.jpg", ["--preset", "crt"]),
    ("Preset/fine_10px", "Nature & Landscapes/dolomites-passo-giau-sunset.jpg", ["--preset", "fine"]),
]


def pearson_corr(a, b):
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = np.sqrt((a0 * a0).sum() * (b0 * b0).sum())
    if denom < 1e-9:
        return 0.0
    return float((a0 * b0).sum() / denom)


def main():
    with tempfile.TemporaryDirectory(prefix="monoascii_eval_") as tmp:
        # 1. Verify CLI metadata commands
        for flag in ["--help", "--version", "--list-themes", "--list-presets"]:
            r = subprocess.run([BIN, flag], capture_output=True, text=True)
            assert r.returncode == 0 and len(r.stdout) > 10, f"failed {flag}"

        # 2. Verify missing input fails cleanly with exit != 0
        r_bad = subprocess.run([BIN, "/tmp/nonexistent_wall_xyz.png", os.path.join(tmp, "x.png")],
                               capture_output=True, text=True)
        assert r_bad.returncode != 0

        # 3. Evaluate visual fidelity across representative wallpapers
        times = []
        corrs = []
        print(f"{'Case':<22} {'Size':<10} {'Time(ms)':>9} {'Corr(r)':>8} {'MonoMaxDiff':>12}  Status")
        print("-" * 76)

        for label, rel, extra in REPRESENTATIVE:
            src_path = os.path.join(WALL_ROOT, rel)
            if not os.path.exists(src_path):
                print(f"{label:<22} SKIP (missing {rel})")
                continue

            out_path = os.path.join(tmp, label.replace("/", "_") + ".png")
            t0 = time.perf_counter()
            res = subprocess.run([BIN, "-s", "1920x1080", "-v", src_path, out_path] + extra,
                                 capture_output=True, text=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert res.returncode == 0, f"{label} failed: {res.stderr}"
            times.append(dt_ms)

            out_img = Image.open(out_path).convert("RGB")
            assert out_img.size == (1920, 1080), f"bad size {out_img.size}"
            out_arr = np.asarray(out_img, dtype=np.float32)

            # Neutral monochrome themes must have R==G==B everywhere
            ch_diff = int(max(np.abs(out_arr[..., 0] - out_arr[..., 1]).max(),
                              np.abs(out_arr[..., 1] - out_arr[..., 2]).max()))
            if "--preset" not in extra or extra[1] in ("crisp", "fine", "print"):
                if "print" not in label:
                    assert ch_diff == 0, f"{label} leaked color diff={ch_diff}"
                else:
                    assert ch_diff <= 15, f"{label} warm paper diff={ch_diff}"

            # Compute coarse structural luminance correlation against source
            src_im = Image.open(src_path).convert("L")
            src_fit = ImageOps.fit(src_im, (1920, 1080), method=Image.Resampling.LANCZOS)
            src_small = np.asarray(src_fit.resize((80, 45), Image.Resampling.BOX), dtype=np.float32)
            out_small = np.asarray(out_img.convert("L").resize((80, 45), Image.Resampling.BOX), dtype=np.float32)

            r = pearson_corr(src_small, out_small)
            if "anime_ink" in label or "paper_print" in label:
                # Light-paper / inverted dark-ink should match inverted polarity tightly
                r_inv = pearson_corr(255.0 - src_small, out_small)
                r = max(r, r_inv)

            corrs.append(r)
            status = "OK" if r >= 0.80 else "LOW_CORR"
            print(f"{label:<22} 1920x1080  {dt_ms:8.1f}  {r:8.4f} {ch_diff:12d}  {status}")
            assert r >= 0.80, f"{label} correlation too low: {r:.4f}"

        # 4. Verify SVG, TXT, ANSI, JPEG, WebP output formats
        sample = os.path.join(WALL_ROOT, "Abstract & Dark Art/minimal-vector-sunset-highway.png")
        for ext in ["svg", "txt", "ansi", "jpg", "webp"]:
            p = os.path.join(tmp, f"fmt.{ext}")
            r = subprocess.run([BIN, "-s", "1280x720", sample, p], capture_output=True, text=True)
            assert r.returncode == 0 and os.path.getsize(p) > 256, f"bad export {ext}"

        print("-" * 76)
        print(f"Tested {len(corrs)} renders: mean_corr={np.mean(corrs):.4f}, "
              f"min_corr={np.min(corrs):.4f}, p50_ms={np.median(times):.1f}, max_ms={np.max(times):.1f}")
        print("ALL VISUAL & CONTRACT CHECKS PASSED.")


if __name__ == "__main__":
    main()
