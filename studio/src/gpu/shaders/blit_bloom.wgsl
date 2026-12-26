struct Params {
    out_w: u32,
    out_h: u32,
    cols: u32,
    rows: u32,
    cell_w: u32,
    cell_h: u32,
    pad_x: i32,
    pad_y: i32,
    grid_w: u32,
    grid_h: u32,
    bloom_w: u32,
    bloom_h: u32,
    color_mode: u32,   // 0=none, 1=vivid, 2=mask
    light_theme: u32,
    px_is_rgba: u32,   // 1=RGBA8 packed u32, 0=RGB24 packed bytes
    has_bloom: u32,
    bg_r: u32,
    bg_g: u32,
    bg_b: u32,
    bg_bgra: u32,
    bg_lr: f32,
    bg_lg: f32,
    bg_lb: f32,
    color_sat: f32,
    bloom_amt: f32,
    bloom_toe: f32,
    vignette: f32,
    _pad1: f32,
    // Precomputed 256-entry exact LUTs (vec4-packed to 64 vec4s each = 2 KiB total, zero pow()!).
    s2l: array<vec4<f32>, 64>,
    mask_gain: array<vec4<f32>, 64>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cells: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> atlas_u32: array<u32>;
@group(0) @binding(3) var<storage, read> src_px: array<u32>;
// Half-precision packed linear RGB: vec2<u32> = (pack2x16float(r,g), pack2x16float(b,0)) -> 8 B/px (2x less DRAM!)
@group(0) @binding(4) var<storage, read_write> lin_buf: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> bloom_lo: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> bloom_tmp: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> out_bgra: array<u32>;
// Precomputed exact 4096-entry C rc->l2s[] LUT (packed 4 bytes/u32 = 4 KiB) -> zero pow() and 100% bit-exact!
@group(0) @binding(8) var<storage, read> l2s_u32: array<u32>;

fn lut_f(tbl: ptr<function, array<vec4<f32>, 64>>, idx: u32) -> f32 {
    let v = (*tbl)[idx >> 2u];
    return v[idx & 3u];
}

fn srgb_to_lin(u: u32) -> f32 {
    let i = min(u, 255u);
    return params.s2l[i >> 2u][i & 3u];
}

fn mask_gain_lut(mx: u32) -> f32 {
    let i = min(mx, 255u);
    return params.mask_gain[i >> 2u][i & 3u];
}

fn lin_to_srgb_u8(l_in: f32) -> u32 {
    let qi = min(u32(clamp(l_in, 0.0, 1.0) * 4095.0), 4095u);
    return read_u8_from_u32(l2s_u32[qi >> 2u], qi);
}

fn pack_rgb16(c: vec3<f32>) -> vec2<u32> {
    return vec2<u32>(pack2x16float(c.xy), pack2x16float(vec2<f32>(c.z, 0.0)));
}

fn unpack_rgb16(p: vec2<u32>) -> vec3<f32> {
    let xy = unpack2x16float(p.x);
    let z0 = unpack2x16float(p.y);
    return vec3<f32>(xy.x, xy.y, z0.x);
}

fn pack_bgra(r: u32, g: u32, b: u32) -> u32 {
    return (b & 255u) | ((g & 255u) << 8u) | ((r & 255u) << 16u) | (255u << 24u);
}

fn read_u8_from_u32(buf_val: u32, byte_idx: u32) -> u32 {
    return (buf_val >> ((byte_idx & 3u) * 8u)) & 255u;
}

fn read_atlas_alpha(idx: u32) -> u32 {
    return read_u8_from_u32(atlas_u32[idx >> 2u], idx);
}

fn read_src_rgb(px_idx: u32) -> vec3<u32> {
    if (params.px_is_rgba != 0u) {
        let p = src_px[px_idx];
        return vec3<u32>(p & 255u, (p >> 8u) & 255u, (p >> 16u) & 255u);
    }
    let bi = px_idx * 3u;
    let r = read_u8_from_u32(src_px[bi >> 2u], bi);
    let g = read_u8_from_u32(src_px[(bi + 1u) >> 2u], bi + 1u);
    let b = read_u8_from_u32(src_px[(bi + 2u) >> 2u], bi + 2u);
    return vec3<u32>(r, g, b);
}

fn lift_mask_pixel_rgb(sp: vec3<u32>, mask_t: f32) -> vec3<u32> {
    let mx = max(sp.x, max(sp.y, sp.z));
    if (mx < 2u) {
        return vec3<u32>(params.bg_r, params.bg_g, params.bg_b);
    }
    let gain = mask_gain_lut(mx);
    let lr = clamp(f32(sp.x) * gain, 0.0, 1.0);
    let lg = clamp(f32(sp.y) * gain, 0.0, 1.0);
    let lb = clamp(f32(sp.z) * gain, 0.0, 1.0);
    let l_n = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
    let s = mask_t * 255.0;
    let cr = clamp(mix(l_n, lr, params.color_sat), 0.0, 1.0);
    let cg = clamp(mix(l_n, lg, params.color_sat), 0.0, 1.0);
    let cb = clamp(mix(l_n, lb, params.color_sat), 0.0, 1.0);
    return vec3<u32>(u32(floor(cr * s + 0.5)), u32(floor(cg * s + 0.5)), u32(floor(cb * s + 0.5)));
}

fn eval_pixel_linear(px: u32, py: u32, is_bg: ptr<function, bool>) -> vec3<f32> {
    let bg_l = vec3<f32>(params.bg_lr, params.bg_lg, params.bg_lb);
    let rx = i32(px) - params.pad_x;
    let ry = i32(py) - params.pad_y;
    if (rx < 0 || ry < 0 || u32(rx) >= params.grid_w || u32(ry) >= params.grid_h) {
        *is_bg = true;
        return bg_l;
    }
    let gx = u32(rx) / params.cell_w;
    let gy = u32(ry) / params.cell_h;
    let cx = u32(rx) - gx * params.cell_w;
    let cy = u32(ry) - gy * params.cell_h;
    let cell = cells[gy * params.cols + gx];
    let glyph_idx = cell.x & 0xFFFFu;
    let intensity = (cell.x >> 16u) & 255u;
    if (intensity == 0u || glyph_idx == 0u) {
        *is_bg = true;
        return bg_l;
    }
    let a_idx = (glyph_idx * params.cell_h + cy) * params.cell_w + cx;
    let a = read_atlas_alpha(a_idx);
    if (a == 0u) {
        *is_bg = true;
        return bg_l;
    }
    *is_bg = false;
    let af = f32(a) * (1.0 / 255.0);
    var fg_rgb: vec3<u32>;
    if (params.color_mode == 2u) {
        let mask_t = 0.48 + 0.52 * (f32(intensity) * (1.0 / 255.0));
        let sp = read_src_rgb(u32(ry) * params.grid_w + u32(rx));
        fg_rgb = lift_mask_pixel_rgb(sp, mask_t);
    } else {
        let r = (cell.x >> 24u) & 255u;
        let g = cell.y & 255u;
        let b = (cell.y >> 8u) & 255u;
        fg_rgb = vec3<u32>(r, g, b);
    }
    let fg_l = vec3<f32>(srgb_to_lin(fg_rgb.x), srgb_to_lin(fg_rgb.y), srgb_to_lin(fg_rgb.z));
    return mix(bg_l, fg_l, af);
}

fn add_bloom_hue_safe(base: vec3<f32>, glow: vec3<f32>, amt: f32) -> vec3<f32> {
    var n = base + glow * amt;
    let pk = max(n.x, max(n.y, n.z));
    if (pk > 0.90) {
        let excess = pk - 0.90;
        let compressed = 0.90 + excess / (1.0 + excess * 2.5);
        n *= compressed / pk;
    }
    return clamp(n, vec3<f32>(0.0), vec3<f32>(1.0));
}

@compute @workgroup_size(16, 16)
fn blit_srgb_bgra(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.out_w || gid.y >= params.out_h) {
        return;
    }
    var is_bg = false;
    let col = eval_pixel_linear(gid.x, gid.y, &is_bg);
    if (is_bg) {
        out_bgra[gid.y * params.out_w + gid.x] = params.bg_bgra;
        return;
    }
    let r = lin_to_srgb_u8(col.x);
    let g = lin_to_srgb_u8(col.y);
    let b = lin_to_srgb_u8(col.z);
    out_bgra[gid.y * params.out_w + gid.x] = pack_bgra(r, g, b);
}

@compute @workgroup_size(16, 16)
fn blit_lin(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.out_w || gid.y >= params.out_h) {
        return;
    }
    var is_bg = false;
    let col = eval_pixel_linear(gid.x, gid.y, &is_bg);
    lin_buf[gid.y * params.out_w + gid.x] = pack_rgb16(col);
}

@compute @workgroup_size(16, 16)
fn bloom_down(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.bloom_w || gid.y >= params.bloom_h) {
        return;
    }
    let x0 = gid.x * 2u;
    let y0 = gid.y * 2u;
    let x1 = min(x0 + 1u, params.out_w - 1u);
    let y1 = min(y0 + 1u, params.out_h - 1u);
    let c00 = unpack_rgb16(lin_buf[y0 * params.out_w + x0]);
    let c01 = unpack_rgb16(lin_buf[y0 * params.out_w + x1]);
    let c10 = unpack_rgb16(lin_buf[y1 * params.out_w + x0]);
    let c11 = unpack_rgb16(lin_buf[y1 * params.out_w + x1]);
    let bg_toe = vec3<f32>(params.bg_lr, params.bg_lg, params.bg_lb) + vec3<f32>(params.bloom_toe);
    let g = max(0.25 * (c00 + c01 + c10 + c11) - bg_toe, vec3<f32>(0.0));
    bloom_lo[gid.y * params.bloom_w + gid.x] = pack_rgb16(g);
}

var<workgroup> tile_h: array<vec3<f32>, 136>; // 128 + 2*4 halo
@compute @workgroup_size(128, 1)
fn bloom_blur_h(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let bw = params.bloom_w;
    let y = wid.y;
    if (y >= params.bloom_h) {
        return;
    }
    let base_x = i32(wid.x * 128u);
    let row = y * bw;
    let lx = i32(lid.x);
    let max_x = i32(bw) - 1;
    tile_h[lid.x + 4u] = unpack_rgb16(bloom_lo[row + u32(clamp(base_x + lx, 0, max_x))]);
    if (lid.x < 4u) {
        tile_h[lid.x] = unpack_rgb16(bloom_lo[row + u32(clamp(base_x + lx - 4, 0, max_x))]);
        tile_h[lid.x + 132u] = unpack_rgb16(bloom_lo[row + u32(clamp(base_x + lx + 128, 0, max_x))]);
    }
    workgroupBarrier();
    let gx = base_x + lx;
    if (gx >= i32(bw)) {
        return;
    }
    let c = lid.x + 4u;
    let acc = tile_h[c] * 0.227027
        + (tile_h[c - 1u] + tile_h[c + 1u]) * 0.194594
        + (tile_h[c - 2u] + tile_h[c + 2u]) * 0.121622
        + (tile_h[c - 3u] + tile_h[c + 3u]) * 0.054054
        + (tile_h[c - 4u] + tile_h[c + 4u]) * 0.016216;
    bloom_tmp[row + u32(gx)] = pack_rgb16(acc);
}

var<workgroup> tile_v: array<array<vec3<f32>, 16>, 24>; // 16 cols x (16 rows + 2*4 halo)
@compute @workgroup_size(16, 16)
fn bloom_blur_v(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let bw = params.bloom_w;
    let bh = i32(params.bloom_h);
    let gx = wid.x * 16u + lid.x;
    if (gx >= bw) {
        return;
    }
    let base_y = i32(wid.y * 16u);
    let ly = i32(lid.y);
    let max_y = bh - 1;
    tile_v[lid.y + 4u][lid.x] = unpack_rgb16(bloom_tmp[u32(clamp(base_y + ly, 0, max_y)) * bw + gx]);
    if (lid.y < 4u) {
        tile_v[lid.y][lid.x] = unpack_rgb16(bloom_tmp[u32(clamp(base_y + ly - 4, 0, max_y)) * bw + gx]);
        tile_v[lid.y + 20u][lid.x] = unpack_rgb16(bloom_tmp[u32(clamp(base_y + ly + 16, 0, max_y)) * bw + gx]);
    }
    workgroupBarrier();
    let gy = base_y + ly;
    if (gy >= bh) {
        return;
    }
    let r = lid.y + 4u;
    let acc = tile_v[r][lid.x] * 0.227027
        + (tile_v[r - 1u][lid.x] + tile_v[r + 1u][lid.x]) * 0.194594
        + (tile_v[r - 2u][lid.x] + tile_v[r + 2u][lid.x]) * 0.121622
        + (tile_v[r - 3u][lid.x] + tile_v[r + 3u][lid.x]) * 0.054054
        + (tile_v[r - 4u][lid.x] + tile_v[r + 4u][lid.x]) * 0.016216;
    bloom_lo[u32(gy) * bw + gx] = pack_rgb16(acc);
}

@compute @workgroup_size(16, 16)
fn bloom_composite_bgra(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.out_w || gid.y >= params.out_h) {
        return;
    }
    let bg_l = vec3<f32>(params.bg_lr, params.bg_lg, params.bg_lb);
    var col = unpack_rgb16(lin_buf[gid.y * params.out_w + gid.x]);
    if (params.has_bloom != 0u) {
        let bx = min(gid.x >> 1u, params.bloom_w - 1u);
        let by = min(gid.y >> 1u, params.bloom_h - 1u);
        let g = unpack_rgb16(bloom_lo[by * params.bloom_w + bx]);
        if (g.x + g.y + g.z > 1e-4) {
            col = add_bloom_hue_safe(col, g, params.bloom_amt);
        }
    }
    if (params.vignette > 0.005) {
        let half_w = 0.5 * f32(params.out_w);
        let half_h = 0.5 * f32(params.out_h);
        let dx = (f32(gid.x) + 0.5 - half_w) / half_w;
        let dy = (f32(gid.y) + 0.5 - half_h) / half_h;
        let r2 = (dx * dx + dy * dy) * 0.5;
        let fade = clamp(1.0 - params.vignette * 0.55 * exp2(log2(max(r2, 1e-6)) * 1.3), 0.25, 1.0);
        col = mix(bg_l, col, fade);
    }
    let r = lin_to_srgb_u8(col.x);
    let g = lin_to_srgb_u8(col.y);
    let b = lin_to_srgb_u8(col.z);
    out_bgra[gid.y * params.out_w + gid.x] = pack_bgra(r, g, b);
}
