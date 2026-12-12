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
//! 2. **Colour** ([`blade_colours`]): the blade keeps its own hue. Where the blade has colour, its
//!    hue is the chroma-weighted mean hue of the blade around the pixel (white pixels weigh nothing,
//!    so a clipped core does not wash the hue out), made more vivid by a chosen amount. Every other
//!    blade pixel (a white core, a washed-out stretch) takes the colour of the nearest coloured one
//!    *along the blade*. A blade whose hue is close to one of four colour slots takes that slot's
//!    colour and glow instead, which is how each kind of blade gets its own settings.
//! 3. **Light** ([`energy_blade`]): a multi-scale halo of the blades' colours is added in linear
//!    light with a slight flicker, then the blade pixels are re-lit over it (coloured body, whiter
//!    core). The body is drawn last so one blade's halo never tints another blade.
//!
//! Conventions match [`crate::vfx`]: the image is premultiplied linear f32, sizes are full-resolution
//! clip pixels scaled by `FxCtx::px_scale`, and detection reads display-encoded (sRGB) values, which
//! is how a person judges "bright" and "coloured".

use std::collections::VecDeque;

use filmcraft_project::EffectInstance;
use filmcraft_project::effect::ENERGY_BLADE_SLOT_IDS;
use rayon::prelude::*;

use super::{FxCtx, Image, blur_plane, bv, chv, cv, dec, enc, fv, lerp3, lin, noise1, smoothstep};
use crate::effects::gaussian;

/// How much brighter than the grey opening (display brightness) a pixel must be to count as part
/// of the white-hot core of a blade.
const CORE_CONTRAST: f32 = 0.10;
/// A core pixel may be this much dimmer than the seed threshold (a core is white, not always clipped).
const CORE_FLOOR_SLACK: f32 = 0.06;
/// Radius (px) of the closing that smooths the outline of the detected blade.
const CLOSE_RADIUS: f32 = 2.0;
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

/// Closing: dilation then erosion, `radius` times. Fills the small notches along the edge of a
/// blade (and the gaps of a pixel or two inside it), so its outline is smooth.
fn close(mut m: Vec<bool>, w: usize, h: usize, radius: usize) -> Vec<bool> {
    for _ in 0..radius {
        m = dilate(&m, w, h);
    }
    for _ in 0..radius {
        m = erode(&m, w, h);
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
    mask = close(mask, w, h, (CLOSE_RADIUS * s).round() as usize);
    remove_small(&mut mask, w, h, min_px);

    // soft edge, so the blade is anti-aliased when it is re-lit
    let hard: Vec<f32> = mask.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    blur_plane(&hard, w, h, 0.7 * s)
}

// ------------------------------------------------------------------ stage 2: colour

/// "No colour slot" in [`BladeColour::slot`].
const NO_SLOT: u8 = u8::MAX;
/// Least blurred chroma mass (display chroma times matte, averaged over the window) for the blade
/// to count as coloured around a pixel.
const COLOUR_MASS: f32 = 0.003;
/// Matte value from which a pixel may start the colour of its neighbours (the soft edge may not).
const SOURCE_MATTE: f32 = 0.5;

/// The colour of the blade at one pixel.
#[derive(Clone, Copy)]
struct BladeColour {
    /// The tube's own colour in the footage, made vivid (linear RGB).
    own: [f32; 3],
    /// Index of the colour slot it matched, or [`NO_SLOT`].
    slot: u8,
}

/// An enabled colour slot: blades whose hue is within `range` degrees of `hue` become `to`.
struct Slot {
    hue: f32,
    range: f32,
    to: [f32; 3],
    glow: f32,
}

/// Hue angle (degrees, 0…360) of a display-encoded colour; `None` for a grey, which has none.
fn hue_degrees(c: [f32; 3]) -> Option<f32> {
    let (hi, lo) = (c[0].max(c[1]).max(c[2]), c[0].min(c[1]).min(c[2]));
    if hi - lo < 1e-4 {
        return None;
    }
    Some((3.0f32.sqrt() * (c[1] - c[2])).atan2(2.0 * c[0] - c[1] - c[2]).to_degrees().rem_euclid(360.0))
}

/// Shortest distance between two hue angles, in degrees (0…180).
fn hue_distance(a: f32, b: f32) -> f32 {
    ((a - b + 180.0).rem_euclid(360.0) - 180.0).abs()
}

/// The display-encoded colour of hue `hue` and saturation `saturation`, at full brightness (HSV).
fn hue_colour(hue: f32, saturation: f32) -> [f32; 3] {
    let channel = |n: f32| {
        let k = (n + hue / 60.0).rem_euclid(6.0);
        1.0 - saturation * k.min(4.0 - k).clamp(0.0, 1.0)
    };
    [channel(5.0), channel(3.0), channel(1.0)]
}

/// The vivid (linear) colour of a blade of hue `hue` and saturation `saturation` (that of its
/// coloured pixels): saturation raised towards 1 by `vividness`, but not for a blade that is nearly
/// white, whose hue would only be noise.
fn vivid_colour(hue: f32, saturation: f32, vividness: f32) -> [f32; 3] {
    let trust = smoothstep(0.03, 0.12, saturation);
    dec(hue_colour(hue, (saturation + (1.0 - saturation) * vividness * trust).clamp(0.0, 1.0)))
}

/// The enabled colour slots, by index (`None` for a slot that is off or whose colour is a grey).
fn read_slots(e: &EffectInstance, cx: &FxCtx) -> Vec<Option<Slot>> {
    ENERGY_BLADE_SLOT_IDS
        .iter()
        .map(|ids| {
            if !bv(e, ids[0]) {
                return None;
            }
            let from = cv(e, ids[1], cx);
            Some(Slot {
                hue: hue_degrees([from[0], from[1], from[2]])?,
                range: fv(e, ids[2], cx).clamp(1.0, 180.0),
                to: lin(cv(e, ids[3], cx)),
                glow: fv(e, ids[4], cx) / 100.0,
            })
        })
        .collect()
}

/// The slot whose hue is closest to `hue`, if `hue` is within its range.
fn match_slot(slots: &[Option<Slot>], hue: f32) -> u8 {
    slots
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.as_ref().map(|s| (i, hue_distance(hue, s.hue), s.range)))
        .filter(|&(_, distance, range)| distance <= range)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(NO_SLOT, |(i, ..)| i as u8)
}

/// For every pixel, the hue and saturation of the blade around it, or `None` where no coloured blade
/// pixel is near enough. Both are weighted by chroma: hue as a vector sum, saturation as the mean
/// chroma of the coloured pixels. A white pixel (chroma 0) counts for nothing, so a clipped core
/// neither drags the hue nor dilutes the saturation.
fn hue_evidence(img: &Image, matte: &[f32], sigma: f32) -> Vec<Option<(f32, f32)>> {
    let mut sum = Image::new(img.w, img.h); // per pixel: Σ c·cos h, Σ c·sin h, Σ c, Σ c² (all times matte)
    sum.px.par_chunks_mut(4).zip(img.px.par_chunks(4)).zip(matte.par_iter()).for_each(|((o, p), &m)| {
        if m <= 0.0 || p[3] <= 1e-6 {
            return;
        }
        let e = enc(Image::unpremul([p[0], p[1], p[2], p[3]])).map(|q| q.clamp(0.0, 1.0));
        let chroma = e[0].max(e[1]).max(e[2]) - e[0].min(e[1]).min(e[2]);
        let (cos, sin) = hue_degrees(e).map_or((0.0, 0.0), |h| (h.to_radians().cos(), h.to_radians().sin()));
        o.copy_from_slice(&[chroma * m * cos, chroma * m * sin, chroma * m, chroma * chroma * m]);
    });
    gaussian(&mut sum, sigma, sigma, false);
    sum.px
        .par_chunks(4)
        .map(|q| (q[2] >= COLOUR_MASS && q[0].hypot(q[1]) > 1e-6).then(|| (q[1].atan2(q[0]).to_degrees().rem_euclid(360.0), (q[3] / q[2]).clamp(0.0, 1.0))))
        .collect()
}

/// The colour of the blade at every pixel of the matte (`None` elsewhere, and on blades with no
/// colour at all). Pixels with colour evidence of their own take it; every other blade pixel takes the
/// colour of the nearest such pixel *along the blade* (a breadth-first fill, so a crossing blade of
/// another colour only reaches the pixels that are closer to it).
fn blade_colours(img: &Image, matte: &[f32], slots: &[Option<Slot>], sigma: f32, vividness: f32) -> Vec<Option<BladeColour>> {
    let (w, h) = (img.w, img.h);
    let evidence = hue_evidence(img, matte, sigma);
    let mut out: Vec<Option<BladeColour>> = vec![None; w * h];
    let mut queue: VecDeque<usize> = VecDeque::new();
    for i in 0..w * h {
        if let (true, Some((hue, chroma))) = (matte[i] >= SOURCE_MATTE, evidence[i]) {
            out[i] = Some(BladeColour { own: vivid_colour(hue, chroma, vividness), slot: match_slot(slots, hue) });
            queue.push_back(i);
        }
    }
    while let Some(i) = queue.pop_front() {
        let colour = out[i];
        visit_neighbours(i, w, h, |j| {
            if out[j].is_none() && matte[j] > 0.02 {
                out[j] = colour;
                queue.push_back(j);
            }
        });
    }
    out
}

/// How blade pixels are coloured: slots first, then Color Source for the other blades.
struct Look<'a> {
    custom: bool,
    custom_colour: [f32; 3],
    slots: &'a [Option<Slot>],
}

impl Look<'_> {
    /// Colour (linear RGB) and glow multiplier of a blade pixel.
    fn resolve(&self, colour: Option<BladeColour>) -> ([f32; 3], f32) {
        let slot = colour.and_then(|c| self.slots.get(c.slot as usize)).and_then(Option::as_ref);
        match (slot, colour) {
            (Some(s), _) => (s.to, s.glow),
            (None, Some(c)) if !self.custom => (c.own, 1.0),
            (None, _) if self.custom => (self.custom_colour, 1.0),
            _ => ([1.0; 3], 1.0), // a blade with no colour at all stays white
        }
    }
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

/// "Detected Color" view: every blade in the colour it has in the footage (made vivid), before any
/// colour slot or Color Source, on black. It shows which colour to pick for a slot.
fn show_colours(img: &mut Image, matte: &[f32], colours: &[Option<BladeColour>]) {
    img.px.par_chunks_mut(4).enumerate().for_each(|(i, p)| {
        let c = colours.get(i).copied().flatten().map_or([0.0; 3], |c| c.own.map(|v| v * matte[i]));
        p.copy_from_slice(&[c[0], c[1], c[2], 1.0]);
    });
}

/// Energy Blade: detect the blades, give each its colour, light it and add a halo.
pub fn energy_blade(img: &mut Image, e: &EffectInstance, cx: &FxCtx) {
    let (w, h) = (img.w, img.h);
    let s = cx.px_scale.max(0.05);
    let matte = detect(img, e, cx);
    let view = chv(e, "view");
    if view == 1 || view == 2 {
        show_matte(img, &matte, view);
        return;
    }
    let any_blade = matte.iter().any(|&m| m > 1e-4);
    let slots = read_slots(e, cx);
    let colours = if any_blade { blade_colours(img, &matte, &slots, 5.0 * s, fv(e, "vividness", cx) / 100.0) } else { Vec::new() };
    if view == 3 {
        show_colours(img, &matte, &colours);
        return;
    }
    if !any_blade {
        return; // no blade in this frame: leave the picture exactly as it is
    }
    let look = Look { custom: chv(e, "color_mode") == 1, custom_colour: lin(cv(e, "color", cx)), slots: &slots };

    // brightness: flickers slightly, smoothly over time and the same on every render
    let flicker = fv(e, "flicker", cx) / 100.0;
    let seed = fv(e, "seed", cx).max(0.0) as u64;
    let flick = 1.0 + flicker * 0.35 * noise1(cx.seconds * 18.0, 0, seed);
    let body = fv(e, "body", cx) / 100.0;
    let core_white = fv(e, "core_white", cx) / 100.0;
    let core_start = 1.0 - 0.95 * (fv(e, "core_size", cx) / 100.0).clamp(0.0, 1.0);
    let core_amount = blur_plane(&matte, w, h, 1.5 * s);

    // halo of the blades' own colours (each colour slot has its own glow)
    let mut coloured = Image::new(w, h);
    coloured.px.par_chunks_mut(4).zip(matte.par_iter()).enumerate().for_each(|(i, (o, &m))| {
        if m > 0.0 {
            let (c, glow) = look.resolve(colours[i]);
            o.copy_from_slice(&[c[0] * m * glow, c[1] * m * glow, c[2] * m * glow, m]);
        }
    });
    let sigma = fv(e, "glow_size", cx) * s * 0.5;
    let intensity = fv(e, "glow_intensity", cx) / 100.0 * GLOW_GAIN * flick;
    let halo_light = if intensity > 0.0 && sigma > 0.3 { Some(halo(&coloured, sigma)) } else { None };

    img.px.par_chunks_mut(4).enumerate().for_each(|(i, p)| {
        let alpha = p[3];
        // the halo goes first and the blade's body is drawn over it, so a blade is never tinted
        // by the halo of its neighbour
        if let Some(halo_light) = &halo_light {
            let l = &halo_light.px[i * 4..i * 4 + 3];
            glow_screen(p, [l[0] * intensity, l[1] * intensity, l[2] * intensity]);
        }
        let m = matte[i];
        if m > 0.0 {
            let (hue, _) = look.resolve(colours[i]);
            let core = smoothstep(core_start, core_start + 0.3, core_amount[i]);
            let light = lerp3(hue, lerp3(hue, [1.0; 3], core_white), core);
            for k in 0..3 {
                p[k] = p[k] * (1.0 - m) + light[k] * body * alpha * m;
            }
        }
    });
}
