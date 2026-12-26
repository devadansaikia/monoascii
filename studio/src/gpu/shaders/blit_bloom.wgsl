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
// Half-precision packed linear RGB: vec2<u32> = (pack2x16float(r,g), pack2x16float(b,0)) -> 8 B/px.
@group(0) @binding(4) var<storage, read_write> lin_buf: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> out_bgra: array<u32>;
@group(0) @binding(6) var bloom_in_tex: texture_2d<f32>;
@group(0) @binding(7) var bloom_out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var bloom_sampler: sampler;

fn srgb_to_lin(u: u32) -> f32 {
    let i = min(u, 255u);
    return params.s2l[i >> 2u][i & 3u];
}

fn mask_gain_lut(mx: u32) -> f32 {
    let i = min(mx, 255u);
    return params.mask_gain[i >> 2u][i & 3u];
}

// Register-only exact match for C's rc->l2s[(int)(clampf(l, 0.0f, 1.0f) * 4095.0f)]
// (zero 4 KiB storage-buffer stall, zero scattered reads!).
fn lin_to_srgb_u8(l_in: f32) -> u32 {
    let l = floor(clamp(l_in, 0.0, 1.0) * 4095.0) * (1.0 / 4095.0);
    let s = select(
        1.055 * exp2(log2(max(l, 1e-10)) * (1.0 / 2.4)) - 0.055,
        12.92 * l,
        l <= 0.0031308,
    );
    return u32(floor(clamp(s, 0.0, 1.0) * 255.0 + 0.5));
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

// Fused blit_lin + 2x2 bloom downsample into rgba16float storage texture!
// Saves one full-res lin_buf read pass (~29.5 MB @ 1440p) + one compute dispatch.
// Workgroup barrier is strictly in uniform control flow across all 256 threads.
var<workgroup> wg_rgb: array<vec3<f32>, 256>;

@compute @workgroup_size(16, 16)
fn blit_lin_down(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let bg_l = vec3<f32>(params.bg_lr, params.bg_lg, params.bg_lb);
    let in_bounds = (gid.x < params.out_w && gid.y < params.out_h);
    var col = bg_l;
    if (in_bounds) {
        var is_bg = false;
        col = eval_pixel_linear(gid.x, gid.y, &is_bg);
        lin_buf[gid.y * params.out_w + gid.x] = pack_rgb16(col);
    }
    let lidx = lid.y * 16u + lid.x;
    wg_rgb[lidx] = col;
    workgroupBarrier();

    if (params.has_bloom != 0u && lid.x < 8u && lid.y < 8u) {
        let bx = (gid.x - lid.x) / 2u + lid.x;
        let by = (gid.y - lid.y) / 2u + lid.y;
        if (bx < params.bloom_w && by < params.bloom_h) {
            let lx = lid.x * 2u;
            let ly = lid.y * 2u;
            let c00 = wg_rgb[ly * 16u + lx];
            let x1 = min(lx + 1u, 15u);
            let y1 = min(ly + 1u, 15u);
            // Clamp odd right/bottom image edge exactly like C's still_bloom_down_worker.
            let odd_x = (bx * 2u + 1u >= params.out_w);
            let odd_y = (by * 2u + 1u >= params.out_h);
            let sx1 = select(x1, lx, odd_x);
            let sy1 = select(y1, ly, odd_y);
            let c01 = wg_rgb[ly * 16u + sx1];
            let c10 = wg_rgb[sy1 * 16u + lx];
            let c11 = wg_rgb[sy1 * 16u + sx1];
            let bg_toe = bg_l + vec3<f32>(params.bloom_toe);
            let g = max(0.25 * (c00 + c01 + c10 + c11) - bg_toe, vec3<f32>(0.0));
            textureStore(bloom_out_tex, vec2<i32>(i32(bx), i32(by)), vec4<f32>(g, 1.0));
        }
    }
}

// Mathematically identical 9-tap Gaussian via 5 hardware bilinear taps on rgba16float:
// w0=0.227027 @ 0, w1+w2=0.316216 @ +-1.38461538, w3+w4=0.070270 @ +-3.23076923.
// Zero workgroupBarrier(), uses hardware 2D spatial texture cache + ClampToEdge.
@compute @workgroup_size(16, 16)
fn bloom_blur_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.bloom_w || gid.y >= params.bloom_h) {
        return;
    }
    let tdim = vec2<f32>(textureDimensions(bloom_in_tex));
    let inv = vec2<f32>(1.0) / tdim;
    let max_uv = (vec2<f32>(f32(params.bloom_w), f32(params.bloom_h)) - vec2<f32>(0.5)) * inv;
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) * inv;
    let dx1 = vec2<f32>(1.38461538 * inv.x, 0.0);
    let dx2 = vec2<f32>(3.23076923 * inv.x, 0.0);
    let acc = textureSampleLevel(bloom_in_tex, bloom_sampler, uv, 0.0).rgb * 0.227027
        + (textureSampleLevel(bloom_in_tex, bloom_sampler, clamp(uv - dx1, vec2<f32>(0.5) * inv, max_uv), 0.0).rgb
         + textureSampleLevel(bloom_in_tex, bloom_sampler, clamp(uv + dx1, vec2<f32>(0.5) * inv, max_uv), 0.0).rgb) * 0.316216
        + (textureSampleLevel(bloom_in_tex, bloom_sampler, clamp(uv - dx2, vec2<f32>(0.5) * inv, max_uv), 0.0).rgb
         + textureSampleLevel(bloom_in_tex, bloom_sampler, clamp(uv + dx2, vec2<f32>(0.5) * inv, max_uv), 0.0).rgb) * 0.070270;
    textureStore(bloom_out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(acc, 1.0));
}

@compute @workgroup_size(16, 16)
fn bloom_blur_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.bloom_w || gid.y >= params.bloom_h) {
        return;
    }
    let tdim = vec2<f32>(textureDimensions(bloom_in_tex));
    let inv = vec2<f32>(1.0) / tdim;
    let max_uv = (vec2<f32>(f32(params.bloom_w), f32(params.bloom_h)) - vec2<f32>(0.5)) * inv;
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) * inv;
    let dy1 = vec2<f32>(0.0, 1.38461538 * inv.y);
    let dy2 = vec2<f32>(0.0, 3.23076923 * inv.y);
    let acc = textureSampleLevel(bloom_in_tex, bloom_sampler, uv, 0.0).rgb * 0.227027
        + (textureSampleLevel(bloom_in_tex, bloom_sampler, clamp(uv - dy1, vec2<f32>(0.5) * inv, max_uv), 0.0).rgb
         + textureSampleLevel(bloom_in_tex, bloom_sampler, clamp(uv + dy1, vec2<f32>(0.5) * inv, max_uv), 0.0).rgb) * 0.316216
        + (textureSampleLevel(bloom_in_tex, bloom_sampler, clamp(uv - dy2, vec2<f32>(0.5) * inv, max_uv), 0.0).rgb
         + textureSampleLevel(bloom_in_tex, bloom_sampler, clamp(uv + dy2, vec2<f32>(0.5) * inv, max_uv), 0.0).rgb) * 0.070270;
    textureStore(bloom_out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(acc, 1.0));
}

@compute @workgroup_size(16, 16)
fn bloom_composite_bgra(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.out_w || gid.y >= params.out_h) {
        return;
    }
    let bg_l = vec3<f32>(params.bg_lr, params.bg_lg, params.bg_lb);
    var col = unpack_rgb16(lin_buf[gid.y * params.out_w + gid.x]);
    if (params.has_bloom != 0u) {
        let bx = i32(min(gid.x >> 1u, params.bloom_w - 1u));
        let by = i32(min(gid.y >> 1u, params.bloom_h - 1u));
        let g = textureLoad(bloom_in_tex, vec2<i32>(bx, by), 0).rgb;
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
