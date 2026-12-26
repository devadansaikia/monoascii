// Full GPU parallel cell feature extraction + glyph matching + VIVID cell stylization.
// Exact match of C99 `extract_cell_features` + `match_one_cell` + `stylize_cell_color`.
// Strict baseline WGSL: 8 storage buffers (<= 8), 64 threads/wg (<= 256), 0 KiB shared mem.

struct PrepParams {
    sw: u32,
    sh: u32,
    grid_w: u32,
    grid_h: u32,
    cols: u32,
    rows: u32,
    cell_w: u32,
    cell_h: u32,
    mode: u32,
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

// 240 bytes/glyph (aligned to 16 bytes), uploaded once per atlas_gen.
struct GlyphData {
    // x: density, y: pure_density, z: ux, w: uy
    d_u: vec4<f32>,
    // x: coherence, y: shading_safe (0/1), z: unused, w: unused
    coh_ss: vec4<f32>,
    hog: array<vec4<f32>, 4>,
    // 3 shifted variants (-1, 0, +1), each 12 floats packed as 3 vec4s.
    sh_m: array<vec4<f32>, 3>,
    sh_0: array<vec4<f32>, 3>,
    sh_p: array<vec4<f32>, 3>,
};

@group(0) @binding(0) var<uniform> params: PrepParams;
@group(0) @binding(1) var<storage, read> ink_edge: array<u32>;
@group(0) @binding(2) var<storage, read> fit_luma: array<u32>;
@group(0) @binding(3) var<storage, read> src_px: array<u32>;
@group(0) @binding(4) var<storage, read> glyphs: array<GlyphData>;
@group(0) @binding(5) var<storage, read> zone_w: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> clahe_buf: ClaheBuf;
@group(0) @binding(7) var<storage, read_write> cells: array<vec2<u32>>;
// Layout: [sorted_idx (ng), sorted_pure_idx (ng), calm_idx (n_calm)]
@group(0) @binding(8) var<storage, read> order_buf: array<u32>;

fn frac01(x: f32) -> f32 {
    return x - floor(x);
}

fn smooth_edge(v: f32, lo: f32, hi: f32) -> f32 {
    if (hi <= lo) {
        return select(0.0, 1.0, v >= hi);
    }
    let t = clamp((v - lo) / (hi - lo), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn pow01(x: f32, e: f32) -> f32 {
    if (x <= 1e-6) { return 0.0; }
    if (x >= 1.0) { return 1.0; }
    return clamp(exp2(log2(x) * e), 0.0, 1.0);
}

fn lut_pow01(x: f32, e: f32) -> f32 {
    if (x <= 0.0) { return 0.0; }
    if (x >= 1.0) { return 1.0; }
    let xq = floor(x * 1023.0 + 0.5) * (1.0 / 1023.0);
    if (xq <= 0.0) { return 0.0; }
    return clamp(exp2(log2(xq) * e), 0.0, 1.0);
}

fn fast_atan_pi(sx: f32, sy: f32) -> f32 {
    let ax = abs(sx);
    let ay = abs(sy);
    var q = 0.0;
    if (ax <= ay) {
        let t = ax / (ay + 1e-12);
        q = 0.25 * t + 0.0869 * t * (1.0 - t);
    } else {
        let t = ay / (ax + 1e-12);
        q = 0.5 - (0.25 * t + 0.0869 * t * (1.0 - t));
    }
    let neg = (sx >= 0.0) != (sy >= 0.0);
    let ang = select(q, 1.0 - q, neg);
    return select(ang, ang - 1.0, ang >= 1.0);
}

fn read_ink(x: i32, y: i32) -> f32 {
    let cx = u32(clamp(x, 0, i32(params.grid_w) - 1));
    let cy = u32(clamp(y, 0, i32(params.grid_h) - 1));
    return unpack2x16unorm(ink_edge[cy * params.grid_w + cx]).x;
}

fn sample_ext_patch(cx: i32, cy: i32) -> f32 {
    var sum = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            sum += read_ink(cx + dx, cy + dy);
        }
    }
    return sum * (1.0 / 9.0);
}

fn glyph_d(gi: u32, pure_binary: bool) -> f32 {
    return select(glyphs[gi].d_u.x, glyphs[gi].d_u.y, pure_binary);
}

fn stylize_vivid_cell(px0: u32, py0: u32, intensity: u32) -> vec3<u32> {
    let bg = vec3<u32>(params.bg_r, params.bg_g, params.bg_b);
    if (intensity == 0u) {
        return bg;
    }
    var sr = 0u;
    var sg = 0u;
    var sb = 0u;
    var sa = 0u;
    for (var cy = 0u; cy < params.cell_h; cy++) {
        let row = (py0 + cy) * params.grid_w + px0;
        for (var cx = 0u; cx < params.cell_w; cx++) {
            let p = src_px[row + cx];
            let a = (p >> 24u) & 255u;
            sr += (p & 255u) * a;
            sg += ((p >> 8u) & 255u) * a;
            sb += ((p >> 16u) & 255u) * a;
            sa += a;
        }
    }
    var mean_r = 0.0;
    var mean_g = 0.0;
    var mean_b = 0.0;
    if (sa > 0u) {
        let half = sa >> 1u;
        mean_r = f32((sr + half) / sa) * (1.0 / 255.0);
        mean_g = f32((sg + half) / sa) * (1.0 / 255.0);
        mean_b = f32((sb + half) / sa) * (1.0 / 255.0);
    }
    let fg_t = f32(intensity) * (1.0 / 255.0);
    let fgr = f32(params.fg_r) * (1.0 / 255.0);
    let fgg = f32(params.fg_g) * (1.0 / 255.0);
    let fgb = f32(params.fg_b) * (1.0 / 255.0);
    let bgr = f32(params.bg_r) * (1.0 / 255.0);
    let bgg = f32(params.bg_g) * (1.0 / 255.0);
    let bgb = f32(params.bg_b) * (1.0 / 255.0);
    let max_c = max(mean_r, max(mean_g, mean_b));
    let min_c = min(mean_r, min(mean_g, mean_b));
    let chroma = max_c - min_c;
    var fr = fgr;
    var fg = fgg;
    var fb = fgb;
    if (max_c > 0.004 && chroma > 0.012) {
        let inv_m = 1.0 / max_c;
        let nr = mean_r * inv_m;
        let ng = mean_g * inv_m;
        let nb = mean_b * inv_m;
        let l_n = 0.2126 * nr + 0.7152 * ng + 0.0722 * nb;
        var cr = clamp(mix(l_n, nr, params.color_sat), 0.0, 1.0);
        var cg = clamp(mix(l_n, ng, params.color_sat), 0.0, 1.0);
        var cb = clamp(mix(l_n, nb, params.color_sat), 0.0, 1.0);
        let pk = max(cr, max(cg, cb));
        if (params.light_theme == 0u && pk > 0.01) {
            let renorm = 1.0 / pk;
            cr *= renorm;
            cg *= renorm;
            cb *= renorm;
        } else if (params.light_theme != 0u) {
            cr *= 0.80;
            cg *= 0.80;
            cb *= 0.80;
        }
        let cw = smooth_edge(chroma, 0.012, 0.055);
        fr = mix(fgr, cr, cw);
        fg = mix(fgg, cg, cw);
        fb = mix(fgb, cb, cw);
    }
    return vec3<u32>(
        u32(floor(clamp(mix(bgr, fr, fg_t), 0.0, 1.0) * 255.0 + 0.5)),
        u32(floor(clamp(mix(bgg, fg, fg_t), 0.0, 1.0) * 255.0 + 0.5)),
        u32(floor(clamp(mix(bgb, fb, fg_t), 0.0, 1.0) * 255.0 + 0.5)),
    );
}

fn shape_sq_dist(st0: vec4<f32>, st1: vec4<f32>, st2: vec4<f32>,
                 a0: vec4<f32>, a1: vec4<f32>, a2: vec4<f32>) -> f32 {
    let d0 = st0 - a0;
    let d1 = st1 - a1;
    let d2 = st2 - a2;
    return dot(d0, d0) + dot(d1, d1) + dot(d2, d2);
}

fn pack_cell(glyph_idx: u32, intensity: u32, rgb: vec3<u32>) -> vec2<u32> {
    let w0 = (glyph_idx & 0xFFFFu) | ((intensity & 255u) << 16u) | ((rgb.x & 255u) << 24u);
    let w1 = (rgb.y & 255u) | ((rgb.z & 255u) << 8u);
    return vec2<u32>(w0, w1);
}

@compute @workgroup_size(64, 1)
fn match_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cell_idx = gid.x;
    let total_cells = params.cols * params.rows;
    if (cell_idx >= total_cells) {
        return;
    }
    let gy = cell_idx / params.cols;
    let gx = cell_idx - gy * params.cols;
    let cw = params.cell_w;
    let ch = params.cell_h;
    let px0 = gx * cw;
    let py0 = gy * ch;
    let cell_px = f32(cw * ch);
    let inv_cell = 1.0 / cell_px;

    let rmode = clahe_buf.resolved_mode;
    let pure_binary = (rmode == 2u);
    let tonal_only = (rmode == 3u);
    let light_theme = (params.light_theme != 0u);
    let ef = clamp(params.edge_focus, 0.0, 1.0);
    let black_gate = select(
        max(0.012, params.black_floor * 0.32),
        max(0.022, params.black_floor * 0.30),
        pure_binary,
    );
    let fb = (clahe_buf.full_box != 0u);

    var sum_ink = 0.0;
    var sum_a = 0.0;
    var sum_g = 0.0;
    var peak_g = 0.0;
    var min_ink = 1.0;
    var max_ink = 0.0;
    for (var cy = 0u; cy < ch; cy++) {
        let roff = (py0 + cy) * params.grid_w + px0;
        for (var cx = 0u; cx < cw; cx++) {
            let ie = unpack2x16unorm(ink_edge[roff + cx]);
            let v = ie.x;
            let gm = ie.y;
            sum_ink += v;
            sum_g += gm;
            peak_g = max(peak_g, gm);
            min_ink = min(min_ink, v);
            max_ink = max(max_ink, v);
            if (!fb) {
                sum_a += unpack2x16unorm(fit_luma[roff + cx]).y;
            }
        }
    }
    let alpha_c = select(clamp(sum_a * inv_cell, 0.0, 1.0), 1.0, fb);
    let t_raw = clamp(sum_ink * inv_cell, 0.0, 1.0);
    let mean_g = sum_g * inv_cell;
    let edge_str = clamp(0.60 * peak_g + 0.40 * min(1.0, mean_g * 1.6), 0.0, 1.0);
    let edge_gate = clamp((edge_str - 0.08) * 1.45, 0.0, 1.0);

    let bg_u32 = vec3<u32>(params.bg_r, params.bg_g, params.bg_b);
    if (alpha_c < 0.08 || (t_raw < black_gate && edge_gate < 0.22)) {
        cells[cell_idx] = pack_cell(0u, 0u, bg_u32);
        return;
    }

    let ng = params.glyph_count;
    let n_calm = params.n_calm;
    let calm_base = ng * 2u;
    let s_base = select(0u, ng, pure_binary);

    let fast_smooth = (!tonal_only && rmode != 4u && edge_gate <= 0.22 && (max_ink - min_ink) <= 0.085);

    var shape12_0 = vec4<f32>(t_raw);
    var shape12_1 = vec4<f32>(t_raw);
    var shape12_2 = vec4<f32>(t_raw);
    var shape_enh0 = shape12_0;
    var shape_enh1 = shape12_1;
    var shape_enh2 = shape12_2;
    var hog0 = vec4<f32>(0.0);
    var hog1 = vec4<f32>(0.0);
    var hog2 = vec4<f32>(0.0);
    var hog3 = vec4<f32>(0.0);
    var hog_gate = 0.0;
    var shape_gate = 0.0;
    var coh = 0.0;
    var ux = 1.0;
    var uy = 0.0;

    if (!fast_smooth) {
        let need_orient_hog = !tonal_only;
        var sum_xx = 0.0;
        var sum_xy = 0.0;
        var sum_yy = 0.0;
        var z0 = vec4<f32>(0.0);
        var z1 = vec4<f32>(0.0);
        var z2 = vec4<f32>(0.0);
        var hog = array<f32, 16>();
        let x_split = cw >> 1u;
        let inv16 = 1.0 / 16.0;

        for (var cy = 0u; cy < ch; cy++) {
            let y = i32(py0 + cy);
            let ym = max(0, y - 1);
            let yp = min(i32(params.grid_h) - 1, y + 1);
            let qy = select(0u, 1u, (2u * cy + 1u) >= ch);
            let zrow = cy * cw * 3u;
            for (var cx = 0u; cx < cw; cx++) {
                let x = i32(px0 + cx);
                let v = read_ink(x, y);
                let zb = zrow + cx * 3u;
                z0 += v * zone_w[zb];
                z1 += v * zone_w[zb + 1u];
                z2 += v * zone_w[zb + 2u];
                if (need_orient_hog) {
                    let xm = max(0, x - 1);
                    let xp = min(i32(params.grid_w) - 1, x + 1);
                    let tl = read_ink(xm, ym);
                    let tc = read_ink(x, ym);
                    let tr = read_ink(xp, ym);
                    let ml = read_ink(xm, y);
                    let mr = read_ink(xp, y);
                    let bl = read_ink(xm, yp);
                    let bc = read_ink(x, yp);
                    let br = read_ink(xp, yp);
                    let gx_i = (3.0 * (tr - tl) + 10.0 * (mr - ml) + 3.0 * (br - bl)) * inv16;
                    let gy_i = (3.0 * (bl - tl) + 10.0 * (bc - tc) + 3.0 * (br - tr)) * inv16;
                    sum_xx += gx_i * gx_i;
                    sum_xy += gx_i * gy_i;
                    sum_yy += gy_i * gy_i;
                    let mag2 = gx_i * gx_i + gy_i * gy_i;
                    if (mag2 > 1e-8) {
                        let mag_i = sqrt(mag2);
                        let qx = select(0u, 1u, cx >= x_split);
                        let bin_f = fast_atan_pi(gx_i, -gy_i) * 4.0;
                        let bi = u32(bin_f);
                        let b0 = bi & 3u;
                        let b1 = (b0 + 1u) & 3u;
                        let frac = bin_f - f32(bi);
                        let qb = (qy * 2u + qx) * 4u;
                        hog[qb + b0] += mag_i * (1.0 - frac);
                        hog[qb + b1] += mag_i * frac;
                    }
                }
            }
        }

        if (need_orient_hog) {
            var h2 = 0.0;
            for (var i = 0u; i < 16u; i++) {
                h2 += hog[i] * hog[i];
            }
            let h_energy = sqrt(h2) / max(1.0, cell_px * 0.15);
            hog_gate = clamp((h_energy - 0.04) * 2.2, 0.0, 1.0);
            if (h2 > 1e-6) {
                let ih = inverseSqrt(h2);
                hog0 = vec4<f32>(hog[0], hog[1], hog[2], hog[3]) * ih;
                hog1 = vec4<f32>(hog[4], hog[5], hog[6], hog[7]) * ih;
                hog2 = vec4<f32>(hog[8], hog[9], hog[10], hog[11]) * ih;
                hog3 = vec4<f32>(hog[12], hog[13], hog[14], hog[15]) * ih;
            }
        }

        shape12_0 = clamp(z0, vec4<f32>(0.0), vec4<f32>(1.0));
        shape12_1 = clamp(z1, vec4<f32>(0.0), vec4<f32>(1.0));
        shape12_2 = clamp(z2, vec4<f32>(0.0), vec4<f32>(1.0));
        let vmin = min(shape12_0, min(shape12_1, shape12_2));
        let vmax = max(shape12_0, max(shape12_1, shape12_2));
        let smin = min(min(vmin.x, vmin.y), min(vmin.z, vmin.w));
        let smax = max(max(vmax.x, vmax.y), max(vmax.z, vmax.w));
        shape_gate = clamp((smax - smin - 0.012) * 3.5, 0.0, 1.0);

        let trace = sum_xx + sum_yy;
        if (trace > 0.0012 || edge_str > 0.15) {
            let diff = sum_xx - sum_yy;
            let disc = sqrt(diff * diff + 4.0 * sum_xy * sum_xy);
            let l1 = 0.5 * (trace + disc);
            let l2 = 0.5 * (trace - disc);
            coh = (l1 - l2) / (l1 + l2 + 1e-9);
            if (disc > 1e-9) {
                ux = -diff / disc;
                uy = -(2.0 * sum_xy) / disc;
            } else {
                coh = 0.0;
            }
        }

        let mx = i32(max(1.0, f32(cw) * 0.35));
        let my = i32(max(1.0, f32(ch) * 0.25));
        let cx_m = i32(px0 + cw / 2u);
        let cy_m = i32(py0 + ch / 2u);
        let ext_n = sample_ext_patch(cx_m, i32(py0) - my);
        let ext_s = sample_ext_patch(cx_m, i32(py0 + ch - 1u) + my);
        let ext_w = sample_ext_patch(i32(px0) - mx, cy_m);
        let ext_e = sample_ext_patch(i32(px0 + cw - 1u) + mx, cy_m);
        let ext_nw = sample_ext_patch(i32(px0) - mx, i32(py0) - my);
        let ext_ne = sample_ext_patch(i32(px0 + cw - 1u) + mx, i32(py0) - my);
        let ext_sw = sample_ext_patch(i32(px0) - mx, i32(py0 + ch - 1u) + my);
        let ext_se = sample_ext_patch(i32(px0 + cw - 1u) + mx, i32(py0 + ch - 1u) + my);

        let g_exp = 1.0 + 1.3 * max(shape_gate, edge_gate);
        let d_exp = 1.0 + 1.8 * edge_gate * ef;
        var se = array<f32, 12>(
            shape12_0.x, shape12_0.y, shape12_0.z, shape12_0.w,
            shape12_1.x, shape12_1.y, shape12_1.z, shape12_1.w,
            shape12_2.x, shape12_2.y, shape12_2.z, shape12_2.w,
        );
        for (var z = 0u; z < 12u; z++) {
            var v = se[z];
            if (smax > 0.01) {
                v = pow01(clamp(v / smax, 0.0, 1.0), g_exp) * smax;
            }
            let zx = z % 3u;
            let zy = z / 3u;
            var ext_ref = smax;
            if (zy == 0u && zx == 0u) { ext_ref = max(ext_n, max(ext_w, ext_nw)); }
            else if (zy == 0u && zx == 2u) { ext_ref = max(ext_n, max(ext_e, ext_ne)); }
            else if (zy == 3u && zx == 0u) { ext_ref = max(ext_s, max(ext_w, ext_sw)); }
            else if (zy == 3u && zx == 2u) { ext_ref = max(ext_s, max(ext_e, ext_se)); }
            else if (zy == 0u) { ext_ref = ext_n; }
            else if (zy == 3u) { ext_ref = ext_s; }
            else if (zx == 0u) { ext_ref = ext_w; }
            else if (zx == 2u) { ext_ref = ext_e; }
            let ref_v = max(v, ext_ref);
            if (ref_v > 0.03 && d_exp > 1.01) {
                v = pow01(clamp(v / ref_v, 0.0, 1.0), d_exp) * ref_v;
            }
            se[z] = clamp(v, 0.0, 1.0);
        }
        shape_enh0 = vec4<f32>(se[0], se[1], se[2], se[3]);
        shape_enh1 = vec4<f32>(se[4], se[5], se[6], se[7]);
        shape_enh2 = vec4<f32>(se[8], se[9], se[10], se[11]);
    }

    var structured = false;
    if (!fast_smooth && !tonal_only) {
        let sum12 = dot(shape12_0 + shape12_1 + shape12_2, vec4<f32>(1.0));
        let mean12 = vec4<f32>(sum12 * (1.0 / 12.0));
        let d0 = shape12_0 - mean12;
        let d1 = shape12_1 - mean12;
        let d2 = shape12_2 - mean12;
        let shape_std = sqrt((dot(d0, d0) + dot(d1, d1) + dot(d2, d2)) * (1.0 / 12.0));
        structured = (edge_gate > 0.22 || shape_std > 0.072 * (t_raw + 0.08) || hog_gate > 0.32);
    }

    let ign_raw = frac01(52.9829189 * frac01(0.06711056 * f32(gx) + 0.00583715 * f32(gy)));
    let r2 = frac01(0.7548776662 * f32(gx) + 0.5698402910 * f32(gy));
    let detail_gate = max(edge_gate, shape_gate);
    let smooth_mask = clamp(1.0 - detail_gate * 1.15, 0.0, 1.0);
    let smooth_dither = clamp(max(params.dither * 1.85, select(0.0, 0.72, params.dither > 0.05)), 0.0, 1.0);
    var t_match = clamp(t_raw + (ign_raw - 0.5) * 0.045 * params.dither * smooth_mask, 0.0, 1.0);

    if (!structured && !tonal_only && n_calm >= 2u) {
        let d_ref = select(clamp(0.08 + 0.80 * lut_pow01(t_raw, 0.82), 0.0, 1.0), t_raw, pure_binary);
        var lo_b = 0u;
        var hi_b = n_calm;
        while (lo_b < hi_b) {
            let mid = (lo_b + hi_b) >> 1u;
            let gd = glyph_d(order_buf[calm_base + mid], pure_binary);
            if (gd < d_ref) { lo_b = mid + 1u; } else { hi_b = mid; }
        }
        let k_lo = select(0u, lo_b - 1u, lo_b > 0u);
        let k_hi = select(n_calm - 1u, lo_b, lo_b < n_calm);
        let d_lo = glyph_d(order_buf[calm_base + k_lo], pure_binary);
        let d_hi = glyph_d(order_buf[calm_base + k_hi], pure_binary);
        let d_prev = select(d_lo, glyph_d(order_buf[calm_base + max(1u, k_lo) - 1u], pure_binary), k_lo > 0u);
        let d_next = select(d_hi, glyph_d(order_buf[calm_base + min(n_calm - 1u, k_hi + 1u)], pure_binary), k_hi + 1u < n_calm);
        var j_width = clamp(1.40 * max(d_hi - d_lo, 0.5 * (d_next - d_prev)), 0.12, 0.28);
        if (k_lo == 0u) {
            j_width = min(j_width, max(0.035, 1.6 * d_ref));
        }
        let u_noise = 0.72 * ign_raw + 0.28 * r2;
        t_match = clamp(t_raw + (u_noise - 0.5) * j_width * smooth_dither, 0.0, 1.0);
    }

    var fg_t = 1.0;
    var b_target = t_match;
    var st0 = shape12_0;
    var st1 = shape12_1;
    var st2 = shape12_2;

    if (!pure_binary) {
        let fl = clamp(params.tone_floor, 0.0, 1.0);
        let flat_cap = select(0.86, 1.00, light_theme);
        let op_exp = select(0.58, 0.44, light_theme);
        let base_op = select(0.0, clamp(fl + (flat_cap - fl) * lut_pow01(t_raw, op_exp), 0.0, 1.0), t_raw > 0.005);
        let edge_lift = base_op + edge_gate * params.edge_boost * 0.36;
        let strong_edge = edge_gate * (0.28 + 0.44 * params.edge_boost) * clamp(0.35 + t_raw * 1.15, 0.0, 1.0);
        fg_t = clamp(max(base_op, max(edge_lift, strong_edge)), 0.08, 1.0);

        let b_lo = select(0.08, 0.12, light_theme);
        let b_hi = select(0.88, 1.00, light_theme);
        let b_exp = select(0.82, 0.72, light_theme);
        let b_base = clamp(b_lo + (b_hi - b_lo) * lut_pow01(t_match, b_exp), 0.0, b_hi);
        let b_raw = clamp(t_match / fg_t, 0.0, 1.0);
        b_target = mix(b_base, b_raw, edge_gate * 0.70);

        if (structured) {
            let vmax = max(shape_enh0, max(shape_enh1, shape_enh2));
            let vmin = min(shape_enh0, min(shape_enh1, shape_enh2));
            let s_peak = max(max(vmax.x, vmax.y), max(vmax.z, vmax.w));
            let s_min = min(min(vmin.x, vmin.y), min(vmin.z, vmin.w));
            let inv_op = 1.0 / fg_t;
            let inv_pk = 1.0 / max(0.28, s_peak);
            let inv_rel = 1.0 / max(0.22, s_peak - s_min * 0.70);
            let edge_blend = 0.60 * edge_gate * ef;
            let rel_blend = 0.70 * clamp(edge_gate + shape_gate * 0.50, 0.0, 1.0);
            let min_sub = vec4<f32>(s_min * 0.70);

            let v_op0 = clamp(shape_enh0 * inv_op, vec4<f32>(0.0), vec4<f32>(1.0));
            let v_pk0 = clamp(shape_enh0 * inv_pk, vec4<f32>(0.0), vec4<f32>(1.0));
            let v_rl0 = clamp((shape_enh0 - min_sub) * inv_rel, vec4<f32>(0.0), vec4<f32>(1.0));
            st0 = mix(v_op0, mix(v_pk0, v_rl0, rel_blend), edge_blend);

            let v_op1 = clamp(shape_enh1 * inv_op, vec4<f32>(0.0), vec4<f32>(1.0));
            let v_pk1 = clamp(shape_enh1 * inv_pk, vec4<f32>(0.0), vec4<f32>(1.0));
            let v_rl1 = clamp((shape_enh1 - min_sub) * inv_rel, vec4<f32>(0.0), vec4<f32>(1.0));
            st1 = mix(v_op1, mix(v_pk1, v_rl1, rel_blend), edge_blend);

            let v_op2 = clamp(shape_enh2 * inv_op, vec4<f32>(0.0), vec4<f32>(1.0));
            let v_pk2 = clamp(shape_enh2 * inv_pk, vec4<f32>(0.0), vec4<f32>(1.0));
            let v_rl2 = clamp((shape_enh2 - min_sub) * inv_rel, vec4<f32>(0.0), vec4<f32>(1.0));
            st2 = mix(v_op2, mix(v_pk2, v_rl2, rel_blend), edge_blend);
        }
    } else if (structured) {
        let vmax = max(shape_enh0, max(shape_enh1, shape_enh2));
        let s_peak = max(0.20, max(max(vmax.x, vmax.y), max(vmax.z, vmax.w)));
        let inv_pk = 1.0 / s_peak;
        let rn = array<f32, 12>(
            clamp(shape_enh0.x * inv_pk, 0.0, 1.0), clamp(shape_enh0.y * inv_pk, 0.0, 1.0),
            clamp(shape_enh0.z * inv_pk, 0.0, 1.0), clamp(shape_enh0.w * inv_pk, 0.0, 1.0),
            clamp(shape_enh1.x * inv_pk, 0.0, 1.0), clamp(shape_enh1.y * inv_pk, 0.0, 1.0),
            clamp(shape_enh1.z * inv_pk, 0.0, 1.0), clamp(shape_enh1.w * inv_pk, 0.0, 1.0),
            clamp(shape_enh2.x * inv_pk, 0.0, 1.0), clamp(shape_enh2.y * inv_pk, 0.0, 1.0),
            clamp(shape_enh2.z * inv_pk, 0.0, 1.0), clamp(shape_enh2.w * inv_pk, 0.0, 1.0),
        );
        var o = array<f32, 12>();
        for (var zy = 0u; zy < 4u; zy++) {
            for (var zx = 0u; zx < 3u; zx++) {
                let s = rn[zy * 3u + zx];
                let lv = select(s, rn[zy * 3u + zx - 1u], zx > 0u);
                let rv = select(s, rn[zy * 3u + zx + 1u], zx < 2u);
                let uv = select(s, rn[(zy - 1u) * 3u + zx], zy > 0u);
                let dv = select(s, rn[(zy + 1u) * 3u + zx], zy < 3u);
                o[zy * 3u + zx] = 0.72 * s + 0.07 * (lv + rv + uv + dv);
            }
        }
        st0 = vec4<f32>(o[0], o[1], o[2], o[3]);
        st1 = vec4<f32>(o[4], o[5], o[6], o[7]);
        st2 = vec4<f32>(o[8], o[9], o[10], o[11]);
    }

    var best_idx = 0u;
    var best_cost = 1e30;

    if (!tonal_only && !structured && n_calm > 0u) {
        var lo_c = 0u;
        var hi_c = n_calm;
        while (lo_c < hi_c) {
            let mid = (lo_c + hi_c) >> 1u;
            if (glyph_d(order_buf[calm_base + mid], pure_binary) < b_target) {
                lo_c = mid + 1u;
            } else {
                hi_c = mid;
            }
        }
        if (lo_c < n_calm) {
            let gi = order_buf[calm_base + lo_c];
            best_cost = abs(b_target - glyph_d(gi, pure_binary));
            best_idx = gi;
        }
        if (lo_c > 0u) {
            let gi = order_buf[calm_base + lo_c - 1u];
            let dt = abs(b_target - glyph_d(gi, pure_binary));
            if (dt < best_cost) {
                best_idx = gi;
            }
        }
    } else {
        var w_tone = select(mix(0.70, 0.06, edge_gate * ef), mix(1.45, 0.72, edge_gate * ef), pure_binary);
        var w_shape = select(
            params.shape_weight * (0.35 + 1.30 * max(shape_gate, edge_gate * ef)),
            params.shape_weight * (0.45 + 0.85 * max(shape_gate, edge_gate * ef)),
            pure_binary,
        );
        var w_hog = select(0.45, 0.42, pure_binary) * params.edge_weight * hog_gate * max(edge_gate, shape_gate * 0.70) * (0.6 + 0.8 * ef);
        var w_orient = select(0.50, 0.45, pure_binary) * params.edge_weight * edge_gate * coh * (0.5 + ef);
        if (tonal_only) {
            w_tone = 1.0;
            w_shape = 0.12;
            w_hog = 0.0;
            w_orient = 0.0;
        } else if (rmode == 4u) {
            w_tone *= 0.30;
            w_shape *= 1.35;
            w_hog *= 1.40;
            w_orient *= 1.40;
        }

        // Binary search into sorted density list for bidirectional early-exit search.
        var l = 0u;
        var r = ng;
        while (l < r) {
            let m = (l + r) >> 1u;
            if (glyph_d(order_buf[s_base + m], pure_binary) < b_target) {
                l = m + 1u;
            } else {
                r = m;
            }
        }
        var hi_s = i32(l);
        var lo_s = i32(l) - 1;
        let ng_i = i32(ng);
        let check_shift = (pure_binary || (structured && edge_gate > 0.25));

        while (lo_s >= 0 || hi_s < ng_i) {
            var gi = 0u;
            if (hi_s < ng_i && (lo_s < 0 ||
                (glyph_d(order_buf[s_base + u32(hi_s)], pure_binary) - b_target <=
                 b_target - glyph_d(order_buf[s_base + u32(lo_s)], pure_binary)))) {
                gi = order_buf[s_base + u32(hi_s)];
                let dt = b_target - glyph_d(gi, pure_binary);
                if (w_tone * dt * dt >= best_cost) {
                    hi_s = ng_i;
                    continue;
                }
                hi_s += 1;
            } else {
                gi = order_buf[s_base + u32(lo_s)];
                let dt = b_target - glyph_d(gi, pure_binary);
                if (w_tone * dt * dt >= best_cost) {
                    lo_s = -1;
                    continue;
                }
                lo_s -= 1;
            }

            if (gi == 0u && edge_gate > 0.22) {
                continue;
            }
            let gd = glyphs[gi];
            let g_dens = select(gd.d_u.x, gd.d_u.y, pure_binary);
            let dt = b_target - g_dens;
            var cost = w_tone * dt * dt;
            if (cost >= best_cost) {
                continue;
            }
            if (!pure_binary && smooth_mask > 0.32) {
                if (gd.coh_ss.y < 0.5) {
                    cost += 0.030 * smooth_mask;
                }
                if (gi > 0u) {
                    cost += 0.014 * smooth_mask * gd.coh_ss.x;
                }
                if (cost >= best_cost) {
                    continue;
                }
            }
            if (w_orient > 0.02) {
                let dot2 = ux * gd.d_u.z + uy * gd.d_u.w;
                let align = 0.5 + 0.5 * dot2;
                cost += w_orient * (1.0 - gd.coh_ss.x * align);
                if (cost >= best_cost) {
                    continue;
                }
            }
            if (w_hog > 0.01) {
                let hdot = dot(hog0, gd.hog[0]) + dot(hog1, gd.hog[1])
                         + dot(hog2, gd.hog[2]) + dot(hog3, gd.hog[3]);
                cost += w_hog * (0.5 * max(0.0, 1.0 - hdot));
                if (cost >= best_cost) {
                    continue;
                }
            }
            if (w_shape > 0.01) {
                var best_ds = shape_sq_dist(st0, st1, st2, gd.sh_0[0], gd.sh_0[1], gd.sh_0[2]) * (1.0 / 12.0);
                if (check_shift && (cost + w_shape * 0.058 < best_cost)) {
                    let c_m = 0.058 + shape_sq_dist(st0, st1, st2, gd.sh_m[0], gd.sh_m[1], gd.sh_m[2]) * (1.0 / 12.0);
                    let c_p = 0.058 + shape_sq_dist(st0, st1, st2, gd.sh_p[0], gd.sh_p[1], gd.sh_p[2]) * (1.0 / 12.0);
                    best_ds = min(best_ds, min(c_m, c_p));
                }
                cost += w_shape * best_ds;
            }
            if (cost < best_cost) {
                best_cost = cost;
                best_idx = gi;
            }
        }
    }

    let intensity = u32(floor(clamp(fg_t, 0.0, 1.0) * 255.0 + 0.5));
    var out_rgb: vec3<u32>;
    if (params.color_mode == 1u) {
        out_rgb = stylize_vivid_cell(px0, py0, intensity);
    } else if (params.color_mode == 0u) {
        let fg_q = f32(intensity) * (1.0 / 255.0);
        out_rgb = vec3<u32>(
            u32(floor(mix(f32(params.bg_r), f32(params.fg_r), fg_q) + 0.5)),
            u32(floor(mix(f32(params.bg_g), f32(params.fg_g), fg_q) + 0.5)),
            u32(floor(mix(f32(params.bg_b), f32(params.fg_b), fg_q) + 0.5)),
        );
    } else {
        out_rgb = bg_u32;
    }
    cells[cell_idx] = pack_cell(best_idx, intensity, out_rgb);
}
