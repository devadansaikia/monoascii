#!/usr/bin/env python3
"""Quantitative & structural evaluation harness for monoascii across real wallpapers."""
import os
import subprocess
import sys
import tempfile
import time
import numpy as np
from PIL import Image, ImageOps

from pathlib import Path

BIN = os.environ.get(
    "MONOASCII_BIN",
    str(Path(__file__).resolve().parent.parent / "build" / "monoascii"),
)
WALL_ROOT = os.environ.get(
    "MONOASCII_WALL_ROOT",
    str(Path.home() / "Pictures" / "Wallpapers"),
)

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

        # 4. Multi-mode & full-preset coverage on still wallpapers
        print("-" * 76)
        print("Multi-mode & preset still coverage (1280x720):")
        sample = os.path.join(WALL_ROOT, "Abstract & Dark Art/minimal-vector-sunset-highway.png")
        fuji = os.path.join(WALL_ROOT, "Nature & Landscapes/mount-fuji-dusk-lake-kawaguchi.jpg")
        manga = os.path.join(WALL_ROOT, "Anime & Manga/anime-girl-glasses-monochrome.png")
        mode_cases = [
            ("Mode/auto",    fuji,   ["--mode", "auto"],   0.85, True),
            ("Mode/hybrid",  fuji,   ["--mode", "hybrid"], 0.85, True),
            ("Mode/pure",    fuji,   ["--mode", "pure"],   0.78, True),
            ("Mode/tonal",   fuji,   ["--mode", "tonal"],  0.85, True),
            ("Mode/edge",    manga,  ["--mode", "edge"],   0.25, True),
            ("Mode/ink",     manga,  ["--mode", "ink"],    0.75, True),
            ("Preset/wallpaper", fuji, ["--preset", "wallpaper"], 0.85, True),
            ("Preset/crisp",     fuji, ["--preset", "crisp"],     0.78, True),
            ("Preset/fine",      fuji, ["--preset", "fine"],      0.85, True),
            ("Preset/bold",      fuji, ["--preset", "bold"],      0.80, True),
            ("Preset/etching",   manga, ["--preset", "etching"],  0.25, True),
            ("Preset/crt",       fuji, ["--preset", "crt"],       0.80, False),
            ("Preset/print",     fuji, ["--preset", "print"],     0.85, False),
        ]
        for label, sp, extra, min_r, check_mono in mode_cases:
            out_path = os.path.join(tmp, label.replace("/", "_") + ".png")
            t0 = time.perf_counter()
            res = subprocess.run([BIN, "-s", "1280x720", sp, out_path] + extra,
                                 capture_output=True, text=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert res.returncode == 0, f"{label} failed: {res.stderr}"
            out_img = Image.open(out_path).convert("RGB")
            assert out_img.size == (1280, 720), f"{label} bad size {out_img.size}"
            out_arr = np.asarray(out_img, dtype=np.float32)
            ch_diff = int(max(np.abs(out_arr[..., 0] - out_arr[..., 1]).max(),
                              np.abs(out_arr[..., 1] - out_arr[..., 2]).max()))
            if check_mono:
                assert ch_diff == 0, f"{label} leaked color diff={ch_diff}"
            # Verify non-degenerate output (has actual dark/bright contrast)
            luma = np.asarray(out_img.convert("L"), dtype=np.float32)
            std_l = float(luma.std())
            assert std_l > 8.0, f"{label} output nearly flat std={std_l:.2f}"
            src_im = Image.open(sp).convert("L")
            src_fit = ImageOps.fit(src_im, (1280, 720), method=Image.Resampling.LANCZOS)
            src_small = np.asarray(src_fit.resize((80, 45), Image.Resampling.BOX), dtype=np.float32)
            out_small = np.asarray(out_img.convert("L").resize((80, 45), Image.Resampling.BOX), dtype=np.float32)
            r = pearson_corr(src_small, out_small)
            if "ink" in label or "print" in label or "edge" in label or "etching" in label:
                r = max(r, pearson_corr(255.0 - src_small, out_small))
            if "edge" in label or "etching" in label:
                # Edge modes highlight outlines rather than broad fill; verify strong edge correlation
                src_dx = np.abs(np.diff(np.asarray(src_fit.resize((160, 90), Image.Resampling.BOX), dtype=np.float32), axis=1))
                out_dx = np.abs(np.diff(np.asarray(out_img.convert("L").resize((160, 90), Image.Resampling.BOX), dtype=np.float32), axis=1))
                er = pearson_corr(src_dx, out_dx)
                print(f"{label:<22} 1280x720   {dt_ms:8.1f}  {er:8.4f} {ch_diff:12d}  OK (edge_r)")
                assert er >= min_r, f"{label} edge corr too low: {er:.4f}"
            else:
                print(f"{label:<22} 1280x720   {dt_ms:8.1f}  {r:8.4f} {ch_diff:12d}  OK")
                assert r >= min_r, f"{label} correlation too low: {r:.4f}"

        # 5. Multi-mode video stability & --pix-fmt verification on a tiny synthetic clip
        print("-" * 76)
        print("Multi-mode video stability & --pix-fmt checks (640x360, 18f):")
        synth_mp4 = os.path.join(tmp, "synth_static_edge.mp4")
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=0x101010:s=640x360:r=30:d=0.6",
            "-vf", "drawbox=x=220:y=100:w=200:h=160:color=0xd8d8d8:t=fill,"
                   "drawbox=x=250:y=130:w=140:h=100:color=0x303030:t=4",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", synth_mp4
        ], check=True)
        for m in ["auto", "hybrid", "pure", "tonal", "edge", "ink"]:
            v_out = os.path.join(tmp, f"vid_{m}.mp4")
            r = subprocess.run([BIN, synth_mp4, "-o", v_out, "-s", "640x360", "--mode", m, "--crf", "26"],
                               capture_output=True, text=True)
            assert r.returncode == 0 and os.path.getsize(v_out) > 256, f"video mode {m} failed: {r.stderr}"
            raw = subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", v_out,
                "-vf", "crop=160:100:20:20,format=gray", "-fps_mode", "passthrough", "-f", "rawvideo", "-"
            ])
            stride = 160 * 100
            nfr = len(raw) // stride
            assert nfr >= 10, f"video mode {m} too few frames: {nfr}"
            mdiffs = []
            for k in range(nfr - 1):
                a = np.frombuffer(raw[k*stride:(k+1)*stride], dtype=np.uint8).astype(np.float32)
                b = np.frombuffer(raw[(k+1)*stride:(k+2)*stride], dtype=np.uint8).astype(np.float32)
                mdiffs.append(float(np.abs(a - b).mean()))
            avg_d = float(np.mean(mdiffs))
            print(f"Video/{m:<16} 640x360    frames={nfr:2d}  static_diff={avg_d:.4f}/255  OK")
            assert avg_d < 0.25, f"video mode {m} static region flickered: {avg_d:.4f}/255"

        # Verify --pix-fmt yuv444p on tinted phosphor theme and CLI rejects invalid value
        v444 = os.path.join(tmp, "vid_444.mp4")
        r444 = subprocess.run([BIN, synth_mp4, "-o", v444, "-s", "640x360", "--theme", "phosphor", "--pix-fmt", "yuv444p"],
                              capture_output=True, text=True)
        assert r444.returncode == 0, f"yuv444p failed: {r444.stderr}"
        pf = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=pix_fmt", "-of", "csv=p=0", v444
        ], text=True).strip()
        assert pf == "yuv444p", f"expected yuv444p, got {pf}"
        rbad = subprocess.run([BIN, synth_mp4, "-o", v444, "--pix-fmt", "nv12"], capture_output=True, text=True)
        assert rbad.returncode == 2, f"expected exit 2 for invalid pix-fmt, got {rbad.returncode}"
        print(f"Video/pix_fmt_444      640x360    pix_fmt={pf}  invalid_rejected=OK")

        # 6. Experimental --color checks (none mono regression + vivid/mask/bloom still & video stability)
        print("-" * 76)
        print("Color mode checks (still + video + bloom + CLI validation):")
        r_cbad1 = subprocess.run([BIN, fuji, os.path.join(tmp, "x.png"), "--color", "true"], capture_output=True, text=True)
        r_cbad2 = subprocess.run([BIN, fuji, os.path.join(tmp, "x.png"), "--color", "vivid", "--color-sat", "3.0"], capture_output=True, text=True)
        assert r_cbad1.returncode == 2 and r_cbad2.returncode == 2, "invalid --color/--color-sat not rejected"

        c_none_p = os.path.join(tmp, "col_none.png")
        assert subprocess.run([BIN, "-s", "1280x720", "--color", "none", fuji, c_none_p], capture_output=True).returncode == 0
        c_none_arr = np.asarray(Image.open(c_none_p).convert("RGB"), dtype=np.float32)
        none_diff = int(max(np.abs(c_none_arr[..., 0] - c_none_arr[..., 1]).max(),
                            np.abs(c_none_arr[..., 1] - c_none_arr[..., 2]).max()))
        assert none_diff == 0, f"--color none leaked color diff={none_diff}"
        print(f"Color/none_still       1280x720   MonoMaxDiff={none_diff}  OK")

        color_wall = os.path.join(WALL_ROOT, "Anime & Manga/demon-warrior-girl-katana-color.webp")
        if not os.path.exists(color_wall):
            color_wall = sample
        synth_col = os.path.join(tmp, "synth_color.mp4")
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=0x121212:s=640x360:r=30:d=0.6",
            "-vf", "drawbox=x=80:y=80:w=180:h=200:color=0xb0b0b0:t=fill,"
                   "drawbox=x=360:y=80:w=180:h=200:color=0x20d0ff:t=fill",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", synth_col
        ], check=True)
        for lbl, extra in [
            ("vivid",      ["--color", "vivid"]),
            ("mask",       ["--color", "mask"]),
            ("mask_bloom", ["--color", "mask", "--bloom", "0.25"]),
        ]:
            cp = os.path.join(tmp, f"col_{lbl}.png")
            assert subprocess.run([BIN, "-s", "1280x720", color_wall, cp] + extra, capture_output=True).returncode == 0
            carr = np.asarray(Image.open(cp).convert("RGB"), dtype=np.float32)
            cdiff = int(max(np.abs(carr[..., 0] - carr[..., 1]).max(),
                            np.abs(carr[..., 1] - carr[..., 2]).max()))
            assert cdiff > 40, f"Color/{lbl} still had too little chroma diff={cdiff}"
            vp = os.path.join(tmp, f"col_{lbl}.mp4")
            assert subprocess.run([BIN, synth_col, "-o", vp, "-s", "640x360", "--pix-fmt", "yuv444p"] + extra,
                                  capture_output=True).returncode == 0
            raw = subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", vp,
                "-vf", "crop=120:100:380:120,format=rgb24", "-fps_mode", "passthrough", "-f", "rawvideo", "-"
            ])
            stride = 120 * 100 * 3
            nfr = len(raw) // stride
            mdiffs = []
            for k in range(nfr - 1):
                a = np.frombuffer(raw[k*stride:(k+1)*stride], dtype=np.uint8).astype(np.float32)
                b = np.frombuffer(raw[(k+1)*stride:(k+2)*stride], dtype=np.uint8).astype(np.float32)
                mdiffs.append(float(np.abs(a - b).mean()))
            avg_d = float(np.mean(mdiffs))
            print(f"Color/{lbl:<16} still_chroma={cdiff:3d}  vid_frames={nfr:2d}  static_rgb_diff={avg_d:.4f}/255  OK")
            assert avg_d < 0.25, f"Color/{lbl} video flickered: {avg_d:.4f}/255"

        # 7. Verify SVG, TXT, ANSI, JPEG, WebP output formats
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
