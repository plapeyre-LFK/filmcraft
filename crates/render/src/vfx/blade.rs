//! Energy Blade: turns a plastic-looking light tube into a blade made of light.
//!
//! The effect works in three stages, each a function that can be read on its own:
//!
//! 1. **Detection** ([`detect`]): which pixels are the blade? A lit tube *emits* light, so its
//!    strongest colour channel is close to the maximum whatever its hue, and it is more colourful
//!    than the room around it. Pixels that are both bright and coloured are *seeds*. A white-hot
//!    centre is bright but almost colourless, so the seeds are followed, along their whole length,
//!    through *thin* structures that are clearly brighter than their surroundings (a white top-hat:
//!    the picture minus its grey opening, which keeps only what is narrower than a blade can be; a
//!    white shirt or wall is too wide to qualify). Thin lines (the edge of a coloured wall) and
//!    small spots (reflections, prints on clothes) are then removed. Every step works on each frame
//!    alone, so the blade is found again whatever the camera or the actor does.
//! 2. **Colour** ([`colour_field`]): the blade keeps its own hue. The colour at a blade pixel is the
//!    average colour of the blade around it (so a white core takes the hue of its coloured edges),
//!    made more vivid by a chosen amount.
//! 3. **Light** ([`energy_blade`]): the blade pixels are re-lit (coloured body, whiter core) and a
//!    multi-scale halo of the blade's own colour is added, in linear light, with a slight flicker.
//!
//! Conventions match [`crate::vfx`]: the image is premultiplied linear f32, sizes are full-resolution
//! clip pixels scaled by `FxCtx::px_scale`, and detection reads display-encoded (sRGB) values, which
//! is how a person judges "bright" and "coloured".

use filmcraft_project::EffectInstance;
use rayon::prelude::*;

use super::{FxCtx, Image, blur_plane, bv, chv, cv, dec, enc, fv, lerp3, lin, noise1, smoothstep};
use crate::effects::gaussian;

/// How much brighter than the grey opening (display brightness) a pixel must be to count as part
/// of the white-hot core of a blade.
const CORE_CONTRAST: f32 = 0.10;
/// A core pixel may be this much dimmer than the seed threshold (a core is white, not always clipped).
const CORE_FLOOR_SLACK: f32 = 0.06;
/// With Detect White Blades, a pixel this bright and this much brighter than the grey opening is a
/// seed even without any colour (a fully white blade has none).
const WHITE_SEED_BRIGHTNESS: f32 = 0.97;
const WHITE_SEED_CONTRAST: f32 = 0.20;
/// The halo is a blurred copy of the blade, so it is much dimmer than the blade it comes from.
/// This gain brings it back up at the default Glow Intensity; the soft saturation in [`glow_screen`]
/// keeps a thick blade from running away to white.
const GLOW_GAIN: f32 = 5.4;
/// Radius multipliers and weights of the three halo scales (tight halo, glow, ambient wash).
const HALO_SCALES: [(f32, f32); 3] = [(0.25, 0.45), (1.0, 0.35), (3.0, 0.2)];

// ------------------------------------------------------------------ binary masks

/// 3×3 dilation: a pixel is set when it or any of its 8 neighbours is. Two 1-D passes.
fn dilate(m: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut horizontal = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            horizontal[i] = m[i] || (x > 0 && m[i - 1]) || (x + 1 < w && m[i + 1]);
        }
    }
    let mut out = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            out[i] = horizontal[i] || (y > 0 && horizontal[i - w]) || (y + 1 < h && horizontal[i + w]);
        }
    }
    out
}

/// 3×3 erosion, as the dilation of the background (the frame edge never erodes a blade).
fn erode(m: &[bool], w: usize, h: usize) -> Vec<bool> {
    let background: Vec<bool> = m.iter().map(|&b| !b).collect();
    dilate(&background, w, h).into_iter().map(|b| !b).collect()
}

/// Grow `seed` through every 8-connected pixel where `allowed` is set, however far that goes. It is
/// one flood fill, so the cost does not depend on the length of the blade.
fn flood_from(seed: &[bool], allowed: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut m = seed.to_vec();
    let mut stack: Vec<usize> = (0..m.len()).filter(|&i| m[i]).collect();
    while let Some(i) = stack.pop() {
        visit_neighbours(i, w, h, |j| {
            if allowed[j] && !m[j] {
                m[j] = true;
                stack.push(j);
            }
        });
    }
    m
}

/// Square window filter on a grey plane: each pixel becomes the `keep`-combination (`f32::min` =
/// erosion, `f32::max` = dilation) of the `(2·radius + 1)²` window around it. Rows first, then
/// columns; both passes run in parallel.
fn square_filter(plane: &[f32], w: usize, h: usize, radius: usize, keep: fn(f32, f32) -> f32) -> Vec<f32> {
    let mut rows = vec![0.0f32; w * h];
    rows.par_chunks_mut(w).zip(plane.par_chunks(w)).for_each(|(out, src)| {
        for (x, o) in out.iter_mut().enumerate() {
            let (lo, hi) = (x.saturating_sub(radius), (x + radius).min(w - 1));
            *o = src[lo..=hi].iter().copied().reduce(keep).unwrap_or(src[x]);
        }
    });
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let (lo, hi) = (y.saturating_sub(radius), (y + radius).min(h - 1));
        row.copy_from_slice(&rows[lo * w..(lo + 1) * w]);
        for yy in lo + 1..=hi {
            for (o, &v) in row.iter_mut().zip(&rows[yy * w..(yy + 1) * w]) {
                *o = keep(*o, v);
            }
        }
    });
    out
}

/// Grey opening (erosion then dilation): removes every bright structure narrower than
/// `2·radius + 1` pixels and keeps everything wider.
fn grey_open(plane: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    square_filter(&square_filter(plane, w, h, radius, f32::min), w, h, radius, f32::max)
}

/// White top-hat: by how much each pixel is brighter than the opening. It is high on thin bright
/// structures (a blade) and zero inside and along the edge of wide ones (a shirt, a wall).
fn thin_bright(brightness: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    let opened = grey_open(brightness, w, h, radius);
    brightness.iter().zip(&opened).map(|(b, o)| (b - o).max(0.0)).collect()
}

/// Opening: erosion then dilation, `radius` times. Removes structures thinner than `2·radius + 1`
/// pixels (the bright edge of a coloured wall) and keeps the rest.
fn open(mut m: Vec<bool>, w: usize, h: usize, radius: usize) -> Vec<bool> {
    for _ in 0..radius {
        m = erode(&m, w, h);
    }
    for _ in 0..radius {
        m = dilate(&m, w, h);
    }
    m
}

/// Clear every 8-connected group of set pixels smaller than `min_px` pixels.
fn remove_small(m: &mut [bool], w: usize, h: usize, min_px: usize) {
    if min_px <= 1 {
        return;
    }
    let mut seen = vec![false; w * h];
    let mut stack: Vec<usize> = Vec::new();
    let mut group: Vec<usize> = Vec::new();
    for start in 0..w * h {
        if !m[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        group.clear();
        while let Some(i) = stack.pop() {
            group.push(i);
            visit_neighbours(i, w, h, |j| {
                if m[j] && !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            });
        }
        if group.len() < min_px {
            group.iter().for_each(|&i| m[i] = false);
        }
    }
}

/// Call `f` with the index of each of the (up to 8) neighbours of pixel `i`.
fn visit_neighbours(i: usize, w: usize, h: usize, mut f: impl FnMut(usize)) {
    let (x, y) = ((i % w) as isize, (i / w) as isize);
    for dy in -1isize..=1 {
        for dx in -1isize..=1 {
            let (nx, ny) = (x + dx, y + dy);
            if (dx != 0 || dy != 0) && nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
                f(ny as usize * w + nx as usize);
            }
        }
    }
}

// ------------------------------------------------------------------ stage 1: detection

/// Display-referred brightness (strongest channel) and colourfulness (strongest minus weakest
/// channel) of every pixel, both 0…1. Transparent pixels are neither bright nor coloured.
fn brightness_and_colour(img: &Image) -> (Vec<f32>, Vec<f32>) {
    let n = img.w * img.h;
    let (mut brightness, mut colour) = (vec![0.0f32; n], vec![0.0f32; n]);
    brightness.par_iter_mut().zip(colour.par_iter_mut()).zip(img.px.par_chunks(4)).for_each(|((b, c), p)| {
        if p[3] <= 1e-6 {
            return;
        }
        let e = enc(Image::unpremul([p[0], p[1], p[2], p[3]])).map(|q| q.clamp(0.0, 1.0));
        let (hi, lo) = (e[0].max(e[1]).max(e[2]), e[0].min(e[1]).min(e[2]));
        *b = hi;
        *c = hi - lo;
    });
    (brightness, colour)
}

/// The blade matte, 0…1 per pixel (soft edges), from the Detection parameters.
fn detect(img: &Image, e: &EffectInstance, cx: &FxCtx) -> Vec<f32> {
    let (w, h) = (img.w, img.h);
    let s = cx.px_scale.max(0.05);
    let min_brightness = fv(e, "min_brightness", cx) / 100.0;
    let min_colour = fv(e, "min_color", cx) / 100.0;
    let follow = bv(e, "follow_cores");
    let white_blades = bv(e, "white_blades");
    let radius = (fv(e, "max_width", cx).max(2.0) * 0.5 * s).round().max(1.0) as usize;
    let thin = (fv(e, "ignore_thin", cx).max(0.0) * s).round() as usize;
    let min_px = (fv(e, "min_size", cx).max(0.0) * s * s) as usize;

    let (brightness, colour) = brightness_and_colour(img);
    let top_hat = if follow || white_blades { thin_bright(&brightness, w, h, radius) } else { Vec::new() };
    let seed: Vec<bool> = (0..w * h)
        .map(|i| {
            let coloured = brightness[i] >= min_brightness && colour[i] >= min_colour;
            coloured || (white_blades && brightness[i] >= WHITE_SEED_BRIGHTNESS && top_hat[i] >= WHITE_SEED_CONTRAST)
        })
        .collect();
    if !seed.contains(&true) {
        return vec![0.0; w * h];
    }
    let mut mask = if follow {
        // a white-hot core: bright, and part of a thin structure that stands out from its surroundings
        let floor = (min_brightness - CORE_FLOOR_SLACK).max(0.0);
        let allowed: Vec<bool> = (0..w * h).map(|i| seed[i] || (brightness[i] >= floor && top_hat[i] >= CORE_CONTRAST)).collect();
        flood_from(&seed, &allowed, w, h)
    } else {
        seed
    };
    mask = open(mask, w, h, thin);
    remove_small(&mut mask, w, h, min_px);

    // soft edge, so the blade is anti-aliased when it is re-lit
    let hard: Vec<f32> = mask.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    blur_plane(&hard, w, h, 0.7 * s)
}

// ------------------------------------------------------------------ stage 2: colour

/// Make a (linear) colour more vivid: raise its HSV saturation towards 1 by `vividness` (0…1) with
/// its brightest channel set to 1. Colourless input stays white: its hue would only be noise.
fn vivid(linear: [f32; 3], vividness: f32) -> [f32; 3] {
    let e = enc(linear).map(|q| q.clamp(0.0, 1.0));
    let brightest = e[0].max(e[1]).max(e[2]);
    if brightest <= 1e-4 {
        return [1.0; 3];
    }
    let n = e.map(|q| q / brightest);
    let saturation = 1.0 - n[0].min(n[1]).min(n[2]);
    if saturation < 1e-4 {
        return [1.0; 3];
    }
    let trust = smoothstep(0.03, 0.12, saturation);
    let target = saturation + (1.0 - saturation) * vividness * trust;
    let k = target / saturation;
    dec(n.map(|c| 1.0 - (1.0 - c) * k))
}

/// The colour of the blade around every pixel: matte-weighted average of the picture, blurred over
/// `sigma` pixels (so a white core inherits the hue of its edges), then made vivid.
fn colour_field(img: &Image, matte: &[f32], sigma: f32, vividness: f32) -> Vec<[f32; 3]> {
    let mut sum = Image::new(img.w, img.h);
    sum.px.par_chunks_mut(4).zip(img.px.par_chunks(4)).zip(matte.par_iter()).for_each(|((o, p), &m)| {
        if m <= 0.0 || p[3] <= 1e-6 {
            return;
        }
        let c = Image::unpremul([p[0], p[1], p[2], p[3]]);
        o.copy_from_slice(&[c[0] * m, c[1] * m, c[2] * m, m]);
    });
    gaussian(&mut sum, sigma, sigma, false);
    sum.px.par_chunks(4).map(|q| if q[3] <= 1e-6 { [1.0; 3] } else { vivid([q[0] / q[3], q[1] / q[3], q[2] / q[3]], vividness) }).collect()
}

// ------------------------------------------------------------------ stage 3: light

fn blurred(src: &Image, sigma: f32) -> Image {
    let mut g = src.clone();
    gaussian(&mut g, sigma, sigma, false);
    g
}

/// Multi-scale halo of the coloured matte (premultiplied by the matte), before gain.
fn halo(coloured_matte: &Image, sigma: f32) -> Image {
    let scales: Vec<(Image, f32)> = HALO_SCALES.par_iter().map(|&(k, weight)| (blurred(coloured_matte, sigma * k), weight)).collect();
    let mut out = Image::new(coloured_matte.w, coloured_matte.h);
    for (layer, weight) in &scales {
        out.px.par_iter_mut().zip(layer.px.par_iter()).for_each(|(a, b)| *a += b * weight);
    }
    out
}

/// Lay halo light `halo` (linear RGB, may be large) over pixel `p` as a *screen*: each channel is
/// first saturated softly (`1 − e^−x`, so small values pass almost unchanged and large ones tend to
/// 1), then screened. The halo can brighten a pixel but never push it past 1, so it keeps the hue
/// instead of clipping towards white.
fn glow_screen(p: &mut [f32], halo: [f32; 3]) {
    let h = halo.map(|x| 1.0 - (-x.max(0.0)).exp());
    for k in 0..3 {
        p[k] += h[k] - p[k].min(1.0) * h[k];
    }
    let strongest = h[0].max(h[1]).max(h[2]);
    p[3] += (1.0 - p[3]) * strongest;
}

/// "Detected Blade" (matte as grey) and "Overlay" (matte in magenta over the picture) views, for
/// tuning the Detection parameters.
fn show_matte(img: &mut Image, matte: &[f32], view: u32) {
    img.px.par_chunks_mut(4).zip(matte.par_iter()).for_each(|(p, &m)| {
        if view == 1 {
            p.copy_from_slice(&[m, m, m, 1.0]);
        } else {
            let k = 0.7 * m;
            p[0] += (1.0 - p[0]) * k;
            p[1] -= p[1] * k;
            p[2] += (1.0 - p[2]) * k;
        }
    });
}

/// Energy Blade: detect the blade, keep its hue, re-light it and add a halo.
pub fn energy_blade(img: &mut Image, e: &EffectInstance, cx: &FxCtx) {
    let (w, h) = (img.w, img.h);
    let s = cx.px_scale.max(0.05);
    let matte = detect(img, e, cx);
    let view = chv(e, "view");
    if view != 0 {
        show_matte(img, &matte, view);
        return;
    }
    if !matte.iter().any(|&m| m > 1e-4) {
        return; // no blade in this frame: leave the picture exactly as it is
    }

    // colour of the blade, per pixel
    let custom = chv(e, "color_mode") == 1;
    let custom_colour = lin(cv(e, "color", cx));
    let field = if custom { Vec::new() } else { colour_field(img, &matte, 4.0 * s, fv(e, "vividness", cx) / 100.0) };
    let colour_at = |i: usize| if custom { custom_colour } else { field[i] };

    // brightness: flickers slightly, smoothly over time and the same on every render
    let flicker = fv(e, "flicker", cx) / 100.0;
    let seed = fv(e, "seed", cx).max(0.0) as u64;
    let flick = 1.0 + flicker * 0.35 * noise1(cx.seconds * 18.0, 0, seed);
    let body = fv(e, "body", cx) / 100.0;
    let core_white = fv(e, "core_white", cx) / 100.0;
    let core_start = 1.0 - 0.95 * (fv(e, "core_size", cx) / 100.0).clamp(0.0, 1.0);
    let core_amount = blur_plane(&matte, w, h, 1.5 * s);

    // halo of the blade's own colour
    let mut coloured = Image::new(w, h);
    coloured.px.par_chunks_mut(4).zip(matte.par_iter()).enumerate().for_each(|(i, (o, &m))| {
        if m > 0.0 {
            let c = colour_at(i);
            o.copy_from_slice(&[c[0] * m, c[1] * m, c[2] * m, m]);
        }
    });
    let sigma = fv(e, "glow_size", cx) * s * 0.5;
    let intensity = fv(e, "glow_intensity", cx) / 100.0 * GLOW_GAIN * flick;
    let halo_light = if intensity > 0.0 && sigma > 0.3 { Some(halo(&coloured, sigma)) } else { None };

    img.px.par_chunks_mut(4).enumerate().for_each(|(i, p)| {
        let (m, alpha) = (matte[i], p[3]);
        if m > 0.0 {
            let hue = colour_at(i);
            let core = smoothstep(core_start, core_start + 0.3, core_amount[i]);
            let light = lerp3(hue, lerp3(hue, [1.0; 3], core_white), core);
            for k in 0..3 {
                p[k] = p[k] * (1.0 - m) + light[k] * body * alpha * m;
            }
        }
        if let Some(halo_light) = &halo_light {
            let l = &halo_light.px[i * 4..i * 4 + 3];
            glow_screen(p, [l[0] * intensity, l[1] * intensity, l[2] * intensity]);
        }
    });
}
