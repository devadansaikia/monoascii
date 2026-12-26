// Full GPU preprocessing pipeline: resample -> L* -> histogram + Auto-Tone/detect_light_paper
// -> CLAHE (8x6 tiles, 128 bins) -> tone LUT -> fused 5x5 blur + conditional Scharr + ink.
// Also supports MA_MODE_INK and MA_MODE_EDGE via compact optional passes reusing `tmp_ya`.
// Strict baseline WGSL: <= 8 storage buffers, <= 256 threads/wg, <= 16 KiB workgroup mem,
// zero `enable f16;`, every workgroupBarrier() strictly in uniform control flow.

struct PrepParams {
    sw: u32,
    sh: u32,
    grid_w: u32,
    grid_h: u32,
    cols: u32,
    rows: u32,
    cell_w: u32,
    cell_h: u32,
    mode: u32,          // 0=auto, 1=hybrid, 2=pure, 3=tonal, 4=edge, 5=ink
    color_mode: u32,    // 0=none, 1=vivid, 2=mask
    auto_tone: u32,
    invert: u32,
    light_theme: u32,
    is_1to1: u32,
    need_fit_rgb: u32,
    fit_contain: u32,
    glyph_count: u32,
    n_calm: u32,
    hist_step: u32,
    paper_step: u32,
    bw_paper: u32,
    bh_paper: u32,
    bw_ink: u32,
    bh_ink: u32,
    bg_r: u32,
    bg_g: u32,
    bg_b: u32,
    fg_r: u32,
    fg_g: u32,
    fg_b: u32,
    sx0: f32,
    sy0: f32,
    s_span_w: f32,
    s_span_h: f32,
    dx0: f32,
    dy0: f32,
    d_span_w: f32,
    d_span_h: f32,
    inv_sx: f32,
    rad_x: f32,
    inv_sy: f32,
    rad_y: f32,
    contrast: f32,
    brightness: f32,
    gamma: f32,
    clahe: f32,
    sharpness: f32,
    dither: f32,
    shape_weight: f32,
    edge_weight: f32,
    tone_floor: f32,
    edge_boost: f32,
    black_floor: f32,
    edge_focus: f32,
    color_sat: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
    _pad4: f32,
    s2l: array<vec4<f32>, 64>,
};

struct ToneMeta {
    // 16-way striped histogram eliminates serialized L2 atomic contention on large frames.
    hist: array<atomic<u32>, 16 * 256>,
    border_hist: array<atomic<u32>, 256>,
    top_hist: array<atomic<u32>, 256>,
    ink_b_hist: array<atomic<u32>, 256>,
    ink_c_hist: array<atomic<u32>, 256>,
    // 0:op_cnt, 1:dark_cnt, 2:bright_cnt, 3:border_tot, 4:top_tot, 5:total_paper, 6:ink_b_tot, 7:ink_c_tot
    stats: array<atomic<u32>, 8>,
    tone_lut: array<f32, 1024>,
};

struct ClaheBuf {
    cdfs: array<f32, 6 * 128 * 8>,
    tile_gain: array<f32, 48>,
    lo_anchor: f32,
    inv_span: f32,
    stretch_blend: f32,
    clahe_amt: f32,
    resolved_mode: u32,
    is_light_paper: u32,
    do_stretch: u32,
    full_box: u32,
    paper_l: f32,
    ink_ref_paper: f32,
    ink_dark_paper: u32,
    ink_light_span: f32,
    ink_dark_span: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> params: PrepParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<u32>;
@group(0) @binding(2) var<storage, read_write> tmp_ya: array<u32>;
@group(0) @binding(3) var<storage, read_write> fit_luma: array<u32>;
@group(0) @binding(4) var<storage, read_write> fit_rgb: array<u32>;
@group(0) @binding(5) var<storage, read_write> tone_meta: ToneMeta;
@group(0) @binding(6) var<storage, read_write> clahe_buf: ClaheBuf;
@group(0) @binding(7) var<storage, read_write> work_a: array<f32>;
@group(0) @binding(8) var<storage, read_write> ink_edge: array<u32>;

fn s2l_u8(u: u32) -> f32 {
    let i = min(u, 255u);
    return params.s2l[i >> 2u][i & 3u];
}

fn lum_to_lstar(lum_in: f32) -> f32 {
    // Match C's g_lstar_lut[(int)(lum * 2047.0f + 0.5f)] quantization exactly (register-only!).
    let lum = floor(clamp(lum_in, 0.0, 1.0) * 2047.0 + 0.5) * (1.0 / 2047.0);
    let ls = select(
        1.16 * exp2(log2(max(lum, 1e-10)) * (1.0 / 3.0)) - 0.16,
        9.03296 * lum,
        lum <= 0.008856,
    );
    return clamp(ls, 0.0, 1.0);
}

fn smooth01(v: f32, lo: f32, hi: f32) -> f32 {
    if (hi <= lo) {
        return select(0.0, 1.0, v >= hi);
    }
    let t = clamp((v - lo) / (hi - lo), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn mitchell(x_in: f32) -> f32 {
    let x = abs(x_in);
    if (x < 1.0) {
        return ((7.0 / 6.0) * x - 2.0) * x * x + (8.0 / 9.0);
    }
    if (x < 2.0) {
        return (((-7.0 / 18.0) * x + 2.0) * x - (10.0 / 3.0)) * x + (16.0 / 9.0);
    }
    return 0.0;
}

fn accum_luma_hists(x: u32, y: u32, lstar: f32, a: f32) {
    let b = min(u32(floor(clamp(lstar, 0.0, 1.0) * 255.0 + 0.5)), 255u);
    let hs = params.hist_step;
    if ((x % hs) == 0u && (y % hs) == 0u && a >= 0.2) {
        let stripe = ((x ^ (y >> 1u)) & 15u) * 256u;
        atomicAdd(&tone_meta.hist[stripe + b], 1u);
        atomicAdd(&tone_meta.stats[0], 1u);
        if (lstar < 0.08) {
            atomicAdd(&tone_meta.stats[1], 1u);
        }
        if (lstar > 0.92) {
            atomicAdd(&tone_meta.stats[2], 1u);
        }
    }
    let ps = params.paper_step;
    if ((x % ps) == 0u && (y % ps) == 0u && a >= 0.5) {
        atomicAdd(&tone_meta.stats[5], 1u);
        let is_top = (y < params.bh_paper);
        let is_by = is_top || (y >= params.grid_h - params.bh_paper);
        let is_bx = (x < params.bw_paper) || (x >= params.grid_w - params.bw_paper);
        if (is_by || is_bx) {
            atomicAdd(&tone_meta.border_hist[b], 1u);
            atomicAdd(&tone_meta.stats[3], 1u);
        }
        if (is_top || (y < (params.grid_h >> 1u) && is_bx)) {
            atomicAdd(&tone_meta.top_hist[b], 1u);
            atomicAdd(&tone_meta.stats[4], 1u);
        }
    }
}

@compute @workgroup_size(256, 1)
fn clear_hists(@builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lid.x;
    for (var s = 0u; s < 16u; s++) {
        atomicStore(&tone_meta.hist[s * 256u + i], 0u);
    }
    atomicStore(&tone_meta.border_hist[i], 0u);
    atomicStore(&tone_meta.top_hist[i], 0u);
    atomicStore(&tone_meta.ink_b_hist[i], 0u);
    atomicStore(&tone_meta.ink_c_hist[i], 0u);
    if (i < 8u) {
        atomicStore(&tone_meta.stats[i], 0u);
    }
}

@compute @workgroup_size(16, 16)
fn luma_1to1_hist(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.grid_w || gid.y >= params.grid_h) {
        return;
    }
    let idx = gid.y * params.grid_w + gid.x;
    let p = src_rgba[idx];
    let r = s2l_u8(p & 255u);
    let g = s2l_u8((p >> 8u) & 255u);
    let b = s2l_u8((p >> 16u) & 255u);
    let a = f32((p >> 24u) & 255u) * (1.0 / 255.0);
    let ls = lum_to_lstar(0.2126 * r + 0.7152 * g + 0.0722 * b);
    fit_luma[idx] = pack2x16unorm(vec2<f32>(ls, a));
    accum_luma_hists(gid.x, gid.y, ls, a);
}

@compute @workgroup_size(16, 16)
fn resample_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.grid_w || gid.y >= params.sh) {
        return;
    }
    let fx = f32(gid.x) + 0.5;
    if (fx < params.dx0 || fx >= params.dx0 + params.d_span_w) {
        tmp_ya[gid.y * params.grid_w + gid.x] = pack2x16unorm(vec2<f32>(0.0, 0.0));
        return;
    }
    let cx = params.sx0 + ((fx - params.dx0) / params.d_span_w) * params.s_span_w - 0.5;
    let ix0 = max(0, i32(floor(cx - params.rad_x)));
    let ix1 = min(i32(params.sw) - 1, i32(ceil(cx + params.rad_x)));
    let row_off = gid.y * params.sw;
    var ay = 0.0;
    var aa = 0.0;
    var wsum = 0.0;
    for (var ix = ix0; ix <= ix1; ix++) {
        let w = mitchell((f32(ix) - cx) * params.inv_sx);
        if (w == 0.0) {
            continue;
        }
        let p = src_rgba[row_off + u32(ix)];
        let r = s2l_u8(p & 255u);
        let g = s2l_u8((p >> 8u) & 255u);
        let b = s2l_u8((p >> 16u) & 255u);
        let a = f32((p >> 24u) & 255u) * (1.0 / 255.0);
        let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        ay += lum * a * w;
        aa += a * w;
        wsum += w;
    }
    if (abs(wsum) > 1e-6) {
        let inv_w = 1.0 / wsum;
        ay *= inv_w;
        aa *= inv_w;
    }
    tmp_ya[gid.y * params.grid_w + gid.x] = pack2x16unorm(vec2<f32>(clamp(ay, 0.0, 1.0), clamp(aa, 0.0, 1.0)));
}

@compute @workgroup_size(16, 16)
fn resample_v_luma_hist(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.grid_w || gid.y >= params.grid_h) {
        return;
    }
    let idx = gid.y * params.grid_w + gid.x;
    let fy = f32(gid.y) + 0.5;
    let fx = f32(gid.x) + 0.5;
    if (params.need_fit_rgb != 0u) {
        if (fx < params.dx0 || fx >= params.dx0 + params.d_span_w ||
            fy < params.dy0 || fy >= params.dy0 + params.d_span_h) {
            fit_rgb[idx] = 0u;
        } else {
            let sx = clamp(i32(floor(params.sx0 + ((fx - params.dx0) / params.d_span_w) * params.s_span_w)), 0, i32(params.sw) - 1);
            let sy = clamp(i32(floor(params.sy0 + ((fy - params.dy0) / params.d_span_h) * params.s_span_h)), 0, i32(params.sh) - 1);
            fit_rgb[idx] = src_rgba[u32(sy) * params.sw + u32(sx)];
        }
    }
    if (fy < params.dy0 || fy >= params.dy0 + params.d_span_h) {
        fit_luma[idx] = pack2x16unorm(vec2<f32>(0.0, 0.0));
        return;
    }
    let cy = params.sy0 + ((fy - params.dy0) / params.d_span_h) * params.s_span_h - 0.5;
    let iy0 = max(0, i32(floor(cy - params.rad_y)));
    let iy1 = min(i32(params.sh) - 1, i32(ceil(cy + params.rad_y)));
    var ay = 0.0;
    var aa = 0.0;
    var wsum = 0.0;
    for (var iy = iy0; iy <= iy1; iy++) {
        let w = mitchell((f32(iy) - cy) * params.inv_sy);
        if (w == 0.0) {
            continue;
        }
        let ya = unpack2x16unorm(tmp_ya[u32(iy) * params.grid_w + gid.x]);
        ay += ya.x * w;
        aa += ya.y * w;
        wsum += w;
    }
    if (abs(wsum) > 1e-6) {
        let inv_w = 1.0 / wsum;
        ay *= inv_w;
        aa *= inv_w;
    }
    let a = clamp(aa, 0.0, 1.0);
    let lum = select(0.0, clamp(ay / a, 0.0, 1.0), a > 1e-4);
    let ls = lum_to_lstar(lum);
    fit_luma[idx] = pack2x16unorm(vec2<f32>(ls, a));
    accum_luma_hists(gid.x, gid.y, ls, a);
}

var<workgroup> wg_hist: array<u32, 256>;
var<workgroup> wg_bhist: array<u32, 256>;
var<workgroup> wg_thist: array<u32, 256>;
var<workgroup> wg_tone_f: array<f32, 16>; // [0]=eff_con, [1]=eff_bri, [2]=c_piv, [3]=auto_gam, [4]=toe_lo, [5]=toe_hi, [6]=bf_guard

fn hist_pct_wg(which: u32, total: u32, q: f32) -> u32 {
    if (total == 0u) {
        return 128u;
    }
    let tgt = max(1u, u32(q * f32(total)));
    var acc = 0u;
    for (var i = 0u; i < 256u; i++) {
        var v = wg_hist[i];
        if (which == 1u) {
            v = wg_bhist[i];
        } else if (which == 2u) {
            v = wg_thist[i];
        }
        acc += v;
        if (acc >= tgt) {
            return i;
        }
    }
    return 255u;
}

@compute @workgroup_size(256, 1)
fn compute_tone_params(@builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lid.x;
    var hsum = 0u;
    for (var s = 0u; s < 16u; s++) {
        hsum += atomicLoad(&tone_meta.hist[s * 256u + i]);
    }
    wg_hist[i] = hsum;
    wg_bhist[i] = atomicLoad(&tone_meta.border_hist[i]);
    wg_thist[i] = atomicLoad(&tone_meta.top_hist[i]);
    workgroupBarrier();

    if (i == 0u) {
        let op_cnt = atomicLoad(&tone_meta.stats[0]);
        let dark_cnt = atomicLoad(&tone_meta.stats[1]);
        let border_tot = atomicLoad(&tone_meta.stats[3]);
        let top_tot = atomicLoad(&tone_meta.stats[4]);
        let paper_tot = atomicLoad(&tone_meta.stats[5]);

        // detect_light_paper (uses top/border/full histograms sampled at paper_step;
        // note wg_hist is sampled at hist_step, closely matching full distribution).
        var paper_l = 1.0;
        var is_light_paper = 0u;
        if (paper_tot >= 64u && op_cnt >= 64u) {
            let ref_which = select(select(0u, 1u, border_tot > 0u), 2u, top_tot >= 16u);
            let ref_tot = select(select(op_cnt, border_tot, border_tot > 0u), top_tot, top_tot >= 16u);
            let t25_b = hist_pct_wg(ref_which, ref_tot, 0.25);
            let t50_b = hist_pct_wg(ref_which, ref_tot, 0.50);
            let t75_b = hist_pct_wg(ref_which, ref_tot, 0.75);
            let b50 = select(0.5, f32(hist_pct_wg(1u, border_tot, 0.50)) / 255.0, border_tot > 0u);
            let t25 = f32(t25_b) / 255.0;
            let t50 = f32(t50_b) / 255.0;
            let t75 = f32(t75_b) / 255.0;
            let p02 = f32(hist_pct_wg(0u, op_cnt, 0.02)) / 255.0;
            let near_lo = i32(t50_b) - 31;
            let near_hi = i32(t50_b) + 31;
            var near_cnt = 0u;
            var dk_cnt = 0u;
            var mid_cnt = 0u;
            var bright_leg = 0u;
            var dark_leg = 0u;
            var mid_leg = 0u;
            for (var b = 0; b < 256; b++) {
                let c = wg_hist[u32(b)];
                if (b >= near_lo && b <= near_hi) {
                    near_cnt += c;
                }
                if (b <= 89) {
                    dk_cnt += c;
                } else if (b < near_lo && b > 76) {
                    mid_cnt += c;
                }
                if (b >= 210) {
                    bright_leg += c;
                } else if (b <= 70) {
                    dark_leg += c;
                } else {
                    mid_leg += c;
                }
            }
            let inv_t = 1.0 / f32(op_cnt);
            let near_paper = f32(near_cnt) * inv_t;
            let f_dark = f32(dk_cnt) * inv_t;
            let f_mid = f32(mid_cnt) * inv_t;
            let f_bright_leg = f32(bright_leg) * inv_t;
            let f_dark_leg = f32(dark_leg) * inv_t;
            let f_mid_leg = f32(mid_leg) * inv_t;
            paper_l = t50;
            let uniform_lp = (t50 >= 0.76 && (t75 - t25) <= 0.085 && near_paper >= 0.48 &&
                              f_mid <= 0.32 && (f_dark > 0.003 || (t50 - p02) > 0.22));
            let legacy_lp = (b50 > 0.84 && f_bright_leg > 0.55 && f_dark_leg > 0.004 && f_mid_leg < 0.32);
            is_light_paper = select(0u, 1u, uniform_lp || legacy_lp);
        }

        var rmode = params.mode;
        if (rmode == 0u) {
            rmode = select(1u, 5u, is_light_paper != 0u);
        }

        var p01 = 0.0;
        var p05 = 0.0;
        var p50 = 0.5;
        var p75 = 0.75;
        var p95 = 0.95;
        var p99 = 1.0;
        if (op_cnt > 64u) {
            let t0 = u32(f32(op_cnt) * 0.01);
            let t1 = u32(f32(op_cnt) * 0.05);
            let t2 = u32(f32(op_cnt) * 0.50);
            let t3 = u32(f32(op_cnt) * 0.75);
            let t4 = u32(f32(op_cnt) * 0.95);
            let t5 = u32(f32(op_cnt) * 0.99);
            var acc = 0u;
            var got = 0u;
            for (var b = 0u; b < 256u; b++) {
                acc += wg_hist[b];
                let fv = f32(b) / 255.0;
                if (got == 0u && acc >= t0) { p01 = fv; got = 1u; }
                if (got == 1u && acc >= t1) { p05 = fv; got = 2u; }
                if (got == 2u && acc >= t2) { p50 = fv; got = 3u; }
                if (got == 3u && acc >= t3) { p75 = fv; got = 4u; }
                if (got == 4u && acc >= t4) { p95 = fv; got = 5u; }
                if (got == 5u && acc >= t5) { p99 = fv; got = 6u; }
            }
        }
        let dark_frac = select(0.0, f32(dark_cnt) / f32(op_cnt), op_cnt > 0u);
        let lo_anchor = select(min(0.05, max(0.0, p01 - 0.03)), 0.0, p05 < 0.04 || dark_frac > 0.22 || p50 < 0.32);
        let hi_anchor = select(1.0, mix(1.0, max(p99, 0.38), 0.65), (p99 - lo_anchor) > 0.14 && p99 < 0.94);
        let span = hi_anchor - lo_anchor;
        let stretch_blend = select(select(0.45, 0.60, params.auto_tone != 0u), 0.22, rmode == 5u);

        var auto_contrast = 1.0;
        var auto_gamma = 1.0;
        var auto_brightness = 0.0;
        if (params.auto_tone != 0u && op_cnt > 64u && rmode != 5u) {
            let dyn90 = p95 - p05;
            if (dyn90 > 0.10 && dyn90 < 0.56) {
                auto_contrast *= clamp(0.62 / dyn90, 1.0, 1.32);
            }
            if (dyn90 > 0.07 && p50 < 0.34 && is_light_paper == 0u) {
                if (p05 < 0.015 && p50 < 0.05) {
                    auto_gamma *= 0.88;
                } else {
                    let t = clamp((p50 - 0.07) / 0.27, 0.0, 1.0);
                    auto_gamma *= mix(0.72, 0.94, t);
                }
            } else if (p50 > 0.54 && p75 > 0.68 && is_light_paper == 0u) {
                let hk = clamp((p50 - 0.54) / 0.24, 0.0, 1.0);
                auto_gamma *= mix(1.10, 1.30, hk);
                auto_brightness -= 0.03 * hk;
            }
        }
        let eff_con = clamp(params.contrast * auto_contrast, 0.40, 2.50);
        let eff_bri = clamp(params.brightness + auto_brightness, -0.50, 0.50);
        let bf_guard = clamp(params.black_floor, 0.0, 0.45);
        let c_piv = select(0.50, clamp(mix(0.20, 0.50, smooth01(p50, 0.12, 0.55)), 0.18, 0.50), params.auto_tone != 0u);

        clahe_buf.lo_anchor = lo_anchor;
        clahe_buf.inv_span = select(1.0, 1.0 / span, span > 0.10);
        clahe_buf.stretch_blend = stretch_blend;
        clahe_buf.clahe_amt = select(params.clahe, params.clahe * 0.25, rmode == 5u);
        clahe_buf.resolved_mode = rmode;
        clahe_buf.is_light_paper = is_light_paper;
        clahe_buf.do_stretch = select(0u, 1u, span > 0.10);
        clahe_buf.full_box = select(0u, 1u, params.fit_contain == 0u);
        clahe_buf.paper_l = paper_l;

        wg_tone_f[0] = eff_con;
        wg_tone_f[1] = eff_bri;
        wg_tone_f[2] = c_piv;
        wg_tone_f[3] = auto_gamma;
        wg_tone_f[4] = bf_guard * 0.70;
        wg_tone_f[5] = max(bf_guard * 2.20, 0.10);
        wg_tone_f[6] = bf_guard;
    }
    workgroupBarrier();

    let eff_con = wg_tone_f[0];
    let eff_bri = wg_tone_f[1];
    let c_piv = wg_tone_f[2];
    let auto_gam = wg_tone_f[3];
    let toe_lo = wg_tone_f[4];
    let toe_hi = wg_tone_f[5];
    let bf_guard = wg_tone_f[6];
    for (var k = 0u; k < 4u; k++) {
        let idx = i + k * 256u;
        let vb = f32(idx) / 1023.0;
        let w_con = select(1.0, smooth01(vb, 0.035, 0.16), eff_con > 1.0 && vb > 0.001);
        let c_loc = mix(1.0, eff_con, w_con);
        var v = clamp((vb - c_piv) * c_loc + c_piv + eff_bri, 0.0, 1.0);
        let w_auto = select(1.0, smooth01(v, toe_lo, toe_hi), auto_gam < 1.0 && bf_guard > 0.005);
        let eff_gamma = clamp(params.gamma * mix(1.0, auto_gam, w_auto), 0.20, 4.00);
        if (abs(eff_gamma - 1.0) > 1e-3 && v > 0.0) {
            v = exp2(log2(max(v, 1e-10)) * eff_gamma);
        }
        tone_meta.tone_lut[idx] = clamp(v, 0.0, 1.0);
    }
}

// 48 workgroups (8x6 tiles), 128 threads each -> exact C clahe_tile_worker.
var<workgroup> cl_hist: array<atomic<u32>, 128>;
var<workgroup> cl_cnt: atomic<u32>;
var<workgroup> cl_vals: array<u32, 128>;

@compute @workgroup_size(128, 1)
fn clahe_tiles(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tile = wid.x;
    let ty = tile / 8u;
    let tx = tile % 8u;
    let i = lid.x;

    atomicStore(&cl_hist[i], 0u);
    if (i == 0u) {
        atomicStore(&cl_cnt, 0u);
    }
    workgroupBarrier();

    let clahe_amt = clahe_buf.clahe_amt;
    if (clahe_amt <= 0.001 || params.grid_w < 32u || params.grid_h < 32u) {
        if (i == 0u) {
            clahe_buf.tile_gain[tile] = 0.0;
        }
        clahe_buf.cdfs[ty * (128u * 8u) + i * 8u + tx] = f32(i) / 127.0;
        return;
    }

    let y0 = (ty * params.grid_h) / 6u;
    let y1 = ((ty + 1u) * params.grid_h) / 6u;
    let x0 = (tx * params.grid_w) / 8u;
    let x1 = ((tx + 1u) * params.grid_w) / 8u;
    let st = select(1u, 5u, params.grid_w >= 960u && params.grid_h >= 540u);
    let ds = clahe_buf.do_stretch != 0u;
    let lo = clahe_buf.lo_anchor;
    let invs = clahe_buf.inv_span;
    let sb = clahe_buf.stretch_blend;
    let fb = clahe_buf.full_box != 0u;

    let nx = (x1 - x0 + st - 1u) / st;
    let ny = (y1 - y0 + st - 1u) / st;
    let n_samples = nx * ny;
    var local_cnt = 0u;
    for (var s = i; s < n_samples; s += 128u) {
        let sy = y0 + (s / nx) * st;
        let sx = x0 + (s % nx) * st;
        let la = unpack2x16unorm(fit_luma[sy * params.grid_w + sx]);
        if (!fb && la.y < 0.2) {
            continue;
        }
        var v = la.x;
        if (ds) {
            v = mix(v, clamp((v - lo) * invs, 0.0, 1.0), sb);
        }
        let b = min(u32(floor(clamp(v, 0.0, 1.0) * 127.0 + 0.5)), 127u);
        atomicAdd(&cl_hist[b], 1u);
        local_cnt += 1u;
    }
    if (local_cnt > 0u) {
        atomicAdd(&cl_cnt, local_cnt);
    }
    workgroupBarrier();

    cl_vals[i] = atomicLoad(&cl_hist[i]);
    workgroupBarrier();

    if (i == 0u) {
        let cnt = atomicLoad(&cl_cnt);
        if (cnt < 16u) {
            clahe_buf.tile_gain[tile] = 0.0;
            for (var b = 0u; b < 128u; b++) {
                clahe_buf.cdfs[ty * 1024u + b * 8u + tx] = f32(b) / 127.0;
            }
            return;
        }
        let t_lo = u32(f32(cnt) * 0.02);
        let t_hi = u32(f32(cnt) * 0.98);
        var acc_s = 0u;
        var b_lo = 0u;
        var b_hi = 127u;
        var got_lo = false;
        for (var b = 0u; b < 128u; b++) {
            acc_s += cl_vals[b];
            if (!got_lo && acc_s >= t_lo) { b_lo = b; got_lo = true; }
            if (acc_s >= t_hi) { b_hi = b; break; }
        }
        let tspan = f32(b_hi - b_lo) / 127.0;
        clahe_buf.tile_gain[tile] = clamp((tspan - 0.03) / 0.14, 0.0, 1.0);

        let clip = u32(max(2.0, 2.0 * f32(cnt) / 128.0));
        var excess = 0u;
        for (var b = 0u; b < 128u; b++) {
            if (cl_vals[b] > clip) {
                excess += cl_vals[b] - clip;
                cl_vals[b] = clip;
            }
        }
        let add = excess / 128u;
        let rem = excess % 128u;
        var acc = 0u;
        let inv_cnt = 1.0 / f32(cnt);
        let base_off = ty * 1024u + tx;
        for (var b = 0u; b < 128u; b++) {
            let h = cl_vals[b] + add + select(0u, 1u, b < rem);
            acc += h;
            clahe_buf.cdfs[base_off + b * 8u] = f32(acc) * inv_cnt;
        }
    }
}

fn clahe_cdf_lookup(ty: u32, tx: u32, b: u32) -> f32 {
    return clahe_buf.cdfs[ty * 1024u + b * 8u + tx];
}

@compute @workgroup_size(16, 16)
fn clahe_tone_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.grid_w || gid.y >= params.grid_h) {
        return;
    }
    let idx = gid.y * params.grid_w + gid.x;
    let la = unpack2x16unorm(fit_luma[idx]);
    var v = la.x;
    if (clahe_buf.do_stretch != 0u) {
        v = mix(v, clamp((v - clahe_buf.lo_anchor) * clahe_buf.inv_span, 0.0, 1.0), clahe_buf.stretch_blend);
    }
    let str_amt = clahe_buf.clahe_amt;
    if (str_amt > 0.001 && params.grid_w >= 32u && params.grid_h >= 32u) {
        let tile_w = f32(params.grid_w) / 8.0;
        let tile_h = f32(params.grid_h) / 6.0;
        let fx = (f32(gid.x) + 0.5) / tile_w - 0.5;
        let fy = (f32(gid.y) + 0.5) / tile_h - 0.5;
        var tx0 = i32(floor(fx));
        var tx1 = tx0 + 1;
        var wx = fx - f32(tx0);
        if (tx0 < 0) { tx0 = 0; tx1 = 0; wx = 0.0; }
        if (tx1 >= 8) { tx1 = 7; tx0 = min(tx0, 7); wx = 0.0; }
        var ty0 = i32(floor(fy));
        var ty1 = ty0 + 1;
        var wy = fy - f32(ty0);
        if (ty0 < 0) { ty0 = 0; ty1 = 0; wy = 0.0; }
        if (ty1 >= 6) { ty1 = 5; ty0 = min(ty0, 5); wy = 0.0; }

        let u0 = u32(tx0);
        let u1 = u32(tx1);
        let v0 = u32(ty0);
        let v1 = u32(ty1);

        let g00 = clahe_buf.tile_gain[v0 * 8u + u0];
        let g10 = clahe_buf.tile_gain[v0 * 8u + u1];
        let g01 = clahe_buf.tile_gain[v1 * 8u + u0];
        let g11 = clahe_buf.tile_gain[v1 * 8u + u1];
        let gain = mix(mix(g00, g10, wx), mix(g01, g11, wx), wy);
        let fb = clahe_buf.full_box != 0u;
        if ((fb || la.y >= 0.05) && v > 0.06) {
            let dark_g = clamp((v - 0.06) * (1.0 / 0.18), 0.0, 1.0);
            let b = min(u32(round(clamp(v, 0.0, 1.0) * 127.0)), 127u);
            let c00 = clahe_cdf_lookup(v0, u0, b);
            let c10 = clahe_cdf_lookup(v0, u1, b);
            let c01 = clahe_cdf_lookup(v1, u0, b);
            let c11 = clahe_cdf_lookup(v1, u1, b);
            var eq = mix(mix(c00, c10, wx), mix(c01, c11, wx), wy);
            eq = min(eq, v * 1.45 + 0.05);
            v = clamp(v + (eq - v) * (str_amt * gain * dark_g), 0.0, 1.0);
        }
    }
    let li = min(u32(round(clamp(v, 0.0, 1.0) * 1023.0)), 1023u);
    work_a[idx] = tone_meta.tone_lut[li];
}

// Fused 5x5 separable blur + 3x3 Scharr + Weber + unsharp + black_floor + light_theme/invert.
// Workgroup tile: 20x20 work_a (1.6 KiB) + 20x16 blur_h (1.28 KiB) = 2.88 KiB total!
// All workgroupBarrier() calls are strictly in uniform control flow.
var<workgroup> wa_tile: array<f32, 400>;   // 20 rows x 20 cols
var<workgroup> bh_tile: array<f32, 320>;   // 20 rows x 16 cols

@compute @workgroup_size(16, 16)
fn blur_scharr_ink(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let gw = i32(params.grid_w);
    let gh = i32(params.grid_h);
    let base_x = i32(wid.x * 16u) - 2;
    let base_y = i32(wid.y * 16u) - 2;
    let lidx = lid.y * 16u + lid.x;

    // Load 20x20 tile collaboratively (400 elements across 256 threads).
    for (var k = lidx; k < 400u; k += 256u) {
        let ty = i32(k / 20u);
        let tx = i32(k % 20u);
        let sy = u32(clamp(base_y + ty, 0, gh - 1));
        let sx = u32(clamp(base_x + tx, 0, gw - 1));
        wa_tile[k] = work_a[sy * params.grid_w + sx];
    }
    workgroupBarrier();

    // Horizontal 5-tap blur [1, 4, 6, 4, 1]/16 for 20x16 = 320 elements.
    let inv16 = 1.0 / 16.0;
    for (var k = lidx; k < 320u; k += 256u) {
        let ty = k / 16u;
        let tx = k % 16u;
        let r = ty * 20u + tx;
        bh_tile[k] = (wa_tile[r] + 4.0 * wa_tile[r + 1u] + 6.0 * wa_tile[r + 2u]
                    + 4.0 * wa_tile[r + 3u] + wa_tile[r + 4u]) * inv16;
    }
    workgroupBarrier();

    let gx_p = wid.x * 16u + lid.x;
    let gy_p = wid.y * 16u + lid.y;
    if (gx_p >= params.grid_w || gy_p >= params.grid_h) {
        return;
    }
    let lx = lid.x;
    let ly = lid.y;
    let local_b = (bh_tile[ly * 16u + lx]
                 + 4.0 * bh_tile[(ly + 1u) * 16u + lx]
                 + 6.0 * bh_tile[(ly + 2u) * 16u + lx]
                 + 4.0 * bh_tile[(ly + 3u) * 16u + lx]
                 + bh_tile[(ly + 4u) * 16u + lx]) * inv16;

    let rm = (ly + 1u) * 20u + (lx + 1u);
    let r0 = (ly + 2u) * 20u + (lx + 1u);
    let rp = (ly + 3u) * 20u + (lx + 1u);
    let c0 = wa_tile[r0 + 1u];

    let idx = gy_p * params.grid_w + gx_p;
    let a = unpack2x16unorm(fit_luma[idx]).y;
    let rmode = clahe_buf.resolved_mode;

    // Compute Scharr grad_mag in all modes (CPU still uses grad_mag for edge_lift in Tonal mode).
    let sx = (3.0 * (wa_tile[rm + 2u] - wa_tile[rm])
            + 10.0 * (wa_tile[r0 + 2u] - wa_tile[r0])
            + 3.0 * (wa_tile[rp + 2u] - wa_tile[rp])) * inv16;
    let sy = (3.0 * (wa_tile[rp] - wa_tile[rm])
            + 10.0 * (wa_tile[rp + 1u] - wa_tile[rm + 1u])
            + 3.0 * (wa_tile[rp + 2u] - wa_tile[rm + 2u])) * inv16;
    let gm = sqrt(sx * sx + sy * sy);
    let weber = gm / (local_b + 0.18);
    let e_raw = max(gm * 2.5, weber * 0.90);
    let edge_norm = select(clamp((e_raw - 0.085) / 0.85, 0.0, 1.0), 0.0, local_b < 0.03 && gm < 0.025);

    let wc = clamp(c0 + params.sharpness * (c0 - local_b), 0.0, 1.0);
    if (rmode == 5u) {
        // INK mode: stash work_c in tmp_ya, grad_mag in ink_edge
        tmp_ya[idx] = bitcast<u32>(wc);
        ink_edge[idx] = pack2x16unorm(vec2<f32>(0.0, edge_norm * a));
        return;
    }
    if (rmode == 4u) {
        // EDGE mode: stash (work_b, work_a) in tmp_ya for DoG passes
        tmp_ya[idx] = pack2x16unorm(vec2<f32>(local_b, c0));
        ink_edge[idx] = pack2x16unorm(vec2<f32>(0.0, edge_norm * a));
        return;
    }

    let flip = (params.light_theme != params.invert);
    var v = select(wc, 1.0 - wc, flip);
    v = clamp(v, 0.0, 1.0);
    if (params.black_floor > 0.001) {
        let bf = clamp(params.black_floor, 0.0, 0.45);
        let lo = bf * 0.65;
        let hi = bf * 1.65;
        if (v <= lo) {
            v = 0.0;
        } else if (v < hi) {
            let t = (v - lo) / max(1e-4, hi - lo);
            v = hi * (t * t * (3.0 - 2.0 * t));
        }
    }
    ink_edge[idx] = pack2x16unorm(vec2<f32>(v * a, edge_norm * a));
}

// Optional MA_MODE_INK passes (early-exit if resolved_mode != 5u).
@compute @workgroup_size(16, 16)
fn ink_hists(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (clahe_buf.resolved_mode != 5u || gid.x >= params.grid_w || gid.y >= params.grid_h) {
        return;
    }
    let idx = gid.y * params.grid_w + gid.x;
    let a = unpack2x16unorm(fit_luma[idx]).y;
    if (a < 0.5) {
        return;
    }
    let is_top = (gid.y < params.bh_ink);
    let is_side = (gid.x < params.bw_ink) || (gid.x >= params.grid_w - params.bw_ink);
    if (is_top || (gid.y < (params.grid_h >> 1u) && is_side)) {
        let bb = min(u32(floor(clamp(work_a[idx], 0.0, 1.0) * 255.0 + 0.5)), 255u);
        atomicAdd(&tone_meta.ink_b_hist[bb], 1u);
        atomicAdd(&tone_meta.stats[6], 1u);
    }
    let st = select(1u, 2u, params.grid_w >= 960u);
    if ((gid.x % st) == 0u && (gid.y % st) == 0u) {
        let wc = bitcast<f32>(tmp_ya[idx]);
        let cb = min(u32(floor(clamp(wc, 0.0, 1.0) * 255.0 + 0.5)), 255u);
        atomicAdd(&tone_meta.ink_c_hist[cb], 1u);
        atomicAdd(&tone_meta.stats[7], 1u);
    }
}

@compute @workgroup_size(1, 1)
fn ink_params() {
    if (clahe_buf.resolved_mode != 5u) {
        return;
    }
    let cnt_b = atomicLoad(&tone_meta.stats[6]);
    var ref_paper = clahe_buf.paper_l;
    if (cnt_b > 0u) {
        let tb = max(1u, u32(0.50 * f32(cnt_b)));
        var acc = 0u;
        for (var i = 0u; i < 256u; i++) {
            acc += atomicLoad(&tone_meta.ink_b_hist[i]);
            if (acc >= tb) {
                ref_paper = f32(i) / 255.0;
                break;
            }
        }
    }
    let cnt_c = atomicLoad(&tone_meta.stats[7]);
    var p01_c = 0.0;
    if (cnt_c > 0u) {
        let tc = max(1u, u32(0.01 * f32(cnt_c)));
        var acc = 0u;
        for (var i = 0u; i < 256u; i++) {
            acc += atomicLoad(&tone_meta.ink_c_hist[i]);
            if (acc >= tc) {
                p01_c = f32(i) / 255.0;
                break;
            }
        }
    }
    clahe_buf.ink_ref_paper = ref_paper;
    clahe_buf.ink_dark_paper = select(0u, 1u, ref_paper < 0.40);
    clahe_buf.ink_light_span = max(0.32, ref_paper - min(p01_c, ref_paper * 0.65));
    clahe_buf.ink_dark_span = max(0.20, 1.0 - ref_paper);
}

@compute @workgroup_size(16, 16)
fn ink_finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (clahe_buf.resolved_mode != 5u || gid.x >= params.grid_w || gid.y >= params.grid_h) {
        return;
    }
    let idx = gid.y * params.grid_w + gid.x;
    let a = unpack2x16unorm(fit_luma[idx]).y;
    let wc = bitcast<f32>(tmp_ya[idx]);
    let e = unpack2x16unorm(ink_edge[idx]).y;
    let ref_p = clahe_buf.ink_ref_paper;
    var raw_ink = select(
        clamp((ref_p - wc) / clahe_buf.ink_light_span, 0.0, 1.0),
        clamp((wc - ref_p) / clahe_buf.ink_dark_span, 0.0, 1.0),
        clahe_buf.ink_dark_paper != 0u,
    );
    if (raw_ink < 0.028) {
        raw_ink = 0.0;
    }
    var v = clamp(max(raw_ink, e * 0.85), 0.0, 1.0);
    if (params.invert != 0u) {
        v = 1.0 - v;
    }
    ink_edge[idx] = pack2x16unorm(vec2<f32>(v * a, e));
}

// Optional MA_MODE_EDGE DoG passes (reusing work_a as blur scratch; tmp_ya preserves (work_b, orig_a)).
@compute @workgroup_size(16, 16)
fn edge_dog_blur1(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    if (clahe_buf.resolved_mode != 4u) {
        return;
    }
    let gw = i32(params.grid_w);
    let gh = i32(params.grid_h);
    let base_x = i32(wid.x * 16u) - 2;
    let base_y = i32(wid.y * 16u) - 2;
    let lidx = lid.y * 16u + lid.x;
    for (var k = lidx; k < 400u; k += 256u) {
        let ty = i32(k / 20u);
        let tx = i32(k % 20u);
        let sy = u32(clamp(base_y + ty, 0, gh - 1));
        let sx = u32(clamp(base_x + tx, 0, gw - 1));
        wa_tile[k] = unpack2x16unorm(tmp_ya[sy * params.grid_w + sx]).x;
    }
    workgroupBarrier();
    let inv16 = 1.0 / 16.0;
    for (var k = lidx; k < 320u; k += 256u) {
        let ty = k / 16u;
        let tx = k % 16u;
        let r = ty * 20u + tx;
        bh_tile[k] = (wa_tile[r] + 4.0 * wa_tile[r + 1u] + 6.0 * wa_tile[r + 2u]
                    + 4.0 * wa_tile[r + 3u] + wa_tile[r + 4u]) * inv16;
    }
    workgroupBarrier();
    let gx_p = wid.x * 16u + lid.x;
    let gy_p = wid.y * 16u + lid.y;
    if (gx_p >= params.grid_w || gy_p >= params.grid_h) {
        return;
    }
    let lx = lid.x;
    let ly = lid.y;
    let b1 = (bh_tile[ly * 16u + lx]
            + 4.0 * bh_tile[(ly + 1u) * 16u + lx]
            + 6.0 * bh_tile[(ly + 2u) * 16u + lx]
            + 4.0 * bh_tile[(ly + 3u) * 16u + lx]
            + bh_tile[(ly + 4u) * 16u + lx]) * inv16;
    work_a[gy_p * params.grid_w + gx_p] = b1;
}

@compute @workgroup_size(16, 16)
fn edge_dog_blur2_finalize(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    if (clahe_buf.resolved_mode != 4u) {
        return;
    }
    let gw = i32(params.grid_w);
    let gh = i32(params.grid_h);
    let base_x = i32(wid.x * 16u) - 2;
    let base_y = i32(wid.y * 16u) - 2;
    let lidx = lid.y * 16u + lid.x;
    for (var k = lidx; k < 400u; k += 256u) {
        let ty = i32(k / 20u);
        let tx = i32(k % 20u);
        let sy = u32(clamp(base_y + ty, 0, gh - 1));
        let sx = u32(clamp(base_x + tx, 0, gw - 1));
        wa_tile[k] = work_a[sy * params.grid_w + sx];
    }
    workgroupBarrier();
    let inv16 = 1.0 / 16.0;
    for (var k = lidx; k < 320u; k += 256u) {
        let ty = k / 16u;
        let tx = k % 16u;
        let r = ty * 20u + tx;
        bh_tile[k] = (wa_tile[r] + 4.0 * wa_tile[r + 1u] + 6.0 * wa_tile[r + 2u]
                    + 4.0 * wa_tile[r + 3u] + wa_tile[r + 4u]) * inv16;
    }
    workgroupBarrier();
    let gx_p = wid.x * 16u + lid.x;
    let gy_p = wid.y * 16u + lid.y;
    if (gx_p >= params.grid_w || gy_p >= params.grid_h) {
        return;
    }
    let lx = lid.x;
    let ly = lid.y;
    let b2 = (bh_tile[ly * 16u + lx]
            + 4.0 * bh_tile[(ly + 1u) * 16u + lx]
            + 6.0 * bh_tile[(ly + 2u) * 16u + lx]
            + 4.0 * bh_tile[(ly + 3u) * 16u + lx]
            + bh_tile[(ly + 4u) * 16u + lx]) * inv16;
    let idx = gy_p * params.grid_w + gx_p;
    let ba = unpack2x16unorm(tmp_ya[idx]);
    let wb = ba.x;
    let orig_a = ba.y;
    let e = unpack2x16unorm(ink_edge[idx]).y;
    let a = unpack2x16unorm(fit_luma[idx]).y;
    let dog = clamp((abs(wb - b2) - 0.015) * 5.0, 0.0, 1.0);
    var base = select(orig_a, 1.0 - orig_a, params.light_theme != 0u);
    if (base < params.black_floor) {
        base = 0.0;
    }
    let tone_mix = clamp((1.0 - params.edge_focus) * 0.35, 0.0, 0.16);
    var v = clamp(max(e, dog) * 0.92 + base * tone_mix, 0.0, 1.0);
    if (params.invert != 0u) {
        v = 1.0 - v;
    }
    ink_edge[idx] = pack2x16unorm(vec2<f32>(v * a, e));
}
