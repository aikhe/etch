//! Linear and radial gradient fills.
//!
//! Two stages run on the segmentation before the mesh is built:
//! 1. Smooth bands merge. Neighbors whose shared border is soft (the step across it is small
//!    next to their palette step) and not crisp in the source link up when one gradient explains
//!    both. Each linked group fits one gradient to the source pixels of its union and merges
//!    when that gradient explains its bands: it clearly beats the flat bands, or it fits every
//!    band within a small perceptual budget, which a dense palette's nearly flat bands need. A
//!    group that fails seeks a core of explained members, else splits at its costliest
//!    spanning link and its halves retry, so separate shaded objects never fuse.
//! 2. Single regions with smooth shading upgrade from a flat fill when a gradient clearly cuts
//!    their error and its stops differ visibly.
//!
//! Fits weigh pixels by how far they sit from crisp edges: the 1–2 px anti-aliased rim against
//! a contrasting neighbor would otherwise dominate the error of thin bands and fake shading on
//! flat shapes. Each fit tries a linear axis (principal direction of the color slope) and radial
//! centers at the brightest and darkest spots (elliptical and circular), then solves 2–6
//! piecewise-linear stops exactly by least squares over binned moments.

use crate::color::Oklab;
use crate::curves::P;
use crate::par;
use crate::preprocess::Raster;
use crate::segment::{NONE, Region, Segmentation};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Geometry {
    /// `t` runs from 0 at `from` to 1 at `to`, constant across the perpendicular.
    Linear { from: P, to: P },
    /// `t` is the elliptical radius: 1 on `center + u * axes[0] + v * axes[1]` with
    /// `u² + v² = 1`.
    Radial { center: P, axes: [P; 2] },
}

impl Geometry {
    /// Unclamped gradient parameter at `p`.
    pub fn t(&self, p: P) -> f32 {
        Param::new(*self).at(p)
    }
}

/// A geometry's parameter as a linear map from `origin`, with its divisions done once so
/// evaluating many pixels costs a few multiplies each.
#[derive(Clone, Copy)]
struct Param {
    origin: P,
    /// Linear: the first row maps to `t`. Radial: the rows map to ellipse coordinates `(u, v)`
    /// and `t` is their length.
    rows: [P; 2],
    radial: bool,
}

impl Param {
    fn new(g: Geometry) -> Self {
        match g {
            Geometry::Linear { from, to } => {
                let d = [to[0] - from[0], to[1] - from[1]];
                let inv = 1.0 / (d[0] * d[0] + d[1] * d[1]).max(1e-12);
                Self {
                    origin: from,
                    rows: [[d[0] * inv, d[1] * inv], [0.0; 2]],
                    radial: false,
                }
            }
            Geometry::Radial {
                center,
                axes: [a, b],
            } => {
                let det = a[0] * b[1] - a[1] * b[0];
                // A degenerate ellipse puts every pixel at its center.
                let inv = if det.abs() < 1e-12 { 0.0 } else { 1.0 / det };
                Self {
                    origin: center,
                    rows: [[b[1] * inv, -b[0] * inv], [-a[1] * inv, a[0] * inv]],
                    radial: true,
                }
            }
        }
    }

    fn at(&self, p: P) -> f32 {
        let q = [p[0] - self.origin[0], p[1] - self.origin[1]];
        let u = q[0] * self.rows[0][0] + q[1] * self.rows[0][1];
        if !self.radial {
            return u;
        }
        let v = q[0] * self.rows[1][0] + q[1] * self.rows[1][1];
        // Pixel-scale coordinates cannot overflow, so no `hypot` library call is needed.
        (u * u + v * v).sqrt()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stop {
    pub offset: f32,
    /// sRGB, 0..=255.
    pub color: [f32; 3],
}

impl Stop {
    /// The color as written to SVG.
    pub fn rgb(&self) -> [u8; 3] {
        rgb8(self.color)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Gradient {
    pub geometry: Geometry,
    /// Ascending offsets within 0..=1.
    pub stops: Vec<Stop>,
}

impl Gradient {
    /// Color at a parameter, padded beyond the end stops as SVG does.
    pub fn color_at_t(&self, t: f32) -> [f32; 3] {
        let s = &self.stops;
        if t <= s[0].offset {
            return s[0].color;
        }
        for pair in s.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if t <= b.offset {
                let f = if b.offset > a.offset {
                    (t - a.offset) / (b.offset - a.offset)
                } else {
                    1.0
                };
                return [0, 1, 2].map(|k| a.color[k] + (b.color[k] - a.color[k]) * f);
            }
        }
        s[s.len() - 1].color
    }

    pub fn color_at(&self, p: P) -> [f32; 3] {
        self.color_at_t(self.geometry.t(p))
    }

    fn shader(&self) -> Shader<'_> {
        Shader {
            gradient: self,
            param: Param::new(self.geometry),
        }
    }

    /// Largest Oklab distance between any two stops.
    pub fn span(&self) -> f32 {
        let labs: Vec<Oklab> = self
            .stops
            .iter()
            .map(|s| Oklab::from_rgb8(rgb8(s.color)))
            .collect();
        let mut best = 0f32;
        for (i, a) in labs.iter().enumerate() {
            for b in &labs[i + 1..] {
                best = best.max(a.dist(*b));
            }
        }
        best
    }
}

/// `Gradient::color_at` for many points, with the geometry's divisions done once.
struct Shader<'a> {
    gradient: &'a Gradient,
    param: Param,
}

impl Shader<'_> {
    fn at(&self, p: P) -> [f32; 3] {
        self.gradient.color_at_t(self.param.at(p))
    }
}

pub fn rgb8(c: [f32; 3]) -> [u8; 3] {
    c.map(|v| v.round().clamp(0.0, 255.0) as u8)
}

/// Gradient and band thresholds.
const BINS: usize = 64;
const MAX_STOPS: usize = 6;
/// An extra stop must cut the error by this factor, by the stricter `EXTRA_STOP_GAIN` once a
/// gradient has `COMPACT_STOPS`, and always by `STOP_MIN` per unit of pixel weight (sRGB²,
/// summed), so near-perfect fits do not spend stops on grain.
const STOP_GAIN: f64 = 0.9;
const COMPACT_STOPS: usize = 4;
const EXTRA_STOP_GAIN: f64 = 0.75;
const STOP_MIN: f64 = 0.5;
/// Pixel pairs straddling a soft crack step less than this fraction of the palette step.
const SOFT_STEP: f32 = 0.4;
/// Fraction of soft cracks for two regions to link.
const SOFT_LINKS: f32 = 0.5;
/// A crack is crisp when the source steps at least `CRISP_MIN` (Oklab) from the pixel before
/// it to the pixel after it, and `CRISP_SHARP` times as far as over the three pixels just
/// outside on either side, where a smooth ramp steps the same. Equal spans keep row or column
/// stripes from posing as steps.
const CRISP_MIN: f32 = 0.02;
const CRISP_SHARP: f32 = 2.0;
/// Fraction of crisp cracks that keeps two regions from linking.
const CRISP_LINKS: f32 = 0.3;
/// Fit weights of pixels on a crisp crack, which carry its anti-aliasing, and of the rings
/// inside them, by depth. Stage 2 drops the rim and discounts a deeper crust: a flat shape's
/// resampled edge can blend and ring over four pixels, which its own fit would read as shading.
const CRUST: [f32; 2] = [0.125, RING_WEIGHT];
const SINGLE_CRUST: [f32; 4] = [0.0, 0.125, 0.25, 0.5];
/// Weight of the first ring inside a crisp rim; radial centers come from pixels at least this
/// heavy.
const RING_WEIGHT: f32 = 0.8;
/// A region whose mean weight falls below this, too thin for much interior, lifts its weights
/// toward 1 in proportion.
const MIN_INTERIOR: f32 = 0.5;
/// Shared border, as a fraction of the smaller perimeter, for two regions to link. Bands of
/// one gradient share most of their outline; an object's rim meets a backdrop band briefly.
const MIN_SHARE: f32 = 0.05;
/// Per-pixel squared error (sRGB², summed) under which a neighbor counts as near a gradient.
const EXPLAINED: f64 = 24.0;
/// Fits run on at most this many pixels of a group, spread evenly over its members.
const SAMPLES: usize = 12_000;
/// Palette steps above this (Oklab) never link.
const MAX_BAND_STEP: f32 = 0.25;
/// Perceptual error budget per unit of pixel weight (sRGB², summed): a gradient that fits every
/// member within it above the grain explains them however little it gains on flat bands, and a
/// neighbor may join a merged gradient when neither side rises by more than it (or by
/// `GIVE_BACK` of what that side's gradient gained on its flat bands).
const MERGE_BUDGET: f64 = 4.0;
const GIVE_BACK: f64 = 0.25;
/// A linked pair's own gradient must cut their flat error by this factor, unless it fits both
/// within `MERGE_BUDGET`.
const PAIR_RATIO: f64 = 0.7;
/// Pixels sampled for a pair check, geometries searched, and stop cap. Two adjacent bands
/// need neither six stops nor a third candidate geometry to show they share one ramp.
const PAIR_SAMPLES: usize = 512;
const PAIR_TOP: usize = 2;
const PAIR_STOPS: usize = 4;
/// Top two-stop geometries that receive the full knot search on group and single fits.
const FIT_TOP: usize = 3;
/// Flat error above the noise floor, as a multiple of the floor, at which merge tests take
/// their full ratios; below it they relax in proportion.
const GRAIN_SIGNAL: f64 = 0.5;
/// A merged group's gradient must cut the squared error of its flat bands by this factor,
/// unless it fits every member within `MERGE_BUDGET`.
const GROUP_RATIO: f64 = 0.5;
/// Fits one linked group may spend on splitting before its remaining parts stay flat.
const GROUP_FITS: usize = 24;
/// Fits a group's core search runs before the group splits.
const CORE_PASSES: usize = 3;
/// A passing core drops members whose error above the grain exceeds this multiple of their
/// flat error above it.
const MISFIT: f64 = 2.0;
/// Huber reweighting of fitted stops: the outlier cut in robust standard deviations, the
/// smallest squared error (sRGB², summed) that counts as an outlier, the share of a fit's
/// error its outliers' excess must carry to be worth a refit, and the pixels probed for that.
const HUBER: f32 = 3.0;
const MIN_OUTLIER: f32 = 300.0;
const ROBUST_SHARE: f64 = 0.1;
const ROBUST_PROBE: usize = 1024;
/// Failed fits after which a passing core stops widening.
const GROW_MISSES: usize = 3;
/// A neighbor is worth a widening fit when the core's gradient misses its pixels by at most
/// this factor of its flat error (floored at `EXPLAINED` per pixel); pixels sampled for that.
const SCREEN: f64 = 4.0;
const SCREEN_SAMPLES: usize = 256;
/// Sample cap for the color slopes that locate radial centers.
const SLOPE_SAMPLES: usize = 512;
/// Single-region upgrade: minimum area, required error ratio, and per-pixel gain (sRGB²).
const SINGLE_AREA: u32 = 64;
const SINGLE_RATIO: f64 = 0.7;
const SINGLE_GAIN: f64 = 6.0;
/// Minimum perceptual span of an accepted gradient's stops.
const MIN_SPAN: f32 = 0.05;

/// Pixel indices of each region, as offsets into one flat list.
struct Members {
    start: Vec<u32>,
    pixels: Vec<u32>,
}

impl Members {
    fn new(seg: &Segmentation) -> Self {
        let n = seg.regions.len();
        let mut start = vec![0u32; n + 1];
        for &r in &seg.region {
            if r != NONE {
                start[r as usize + 1] += 1;
            }
        }
        for i in 0..n {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut pixels = vec![0u32; start[n] as usize];
        for (i, &r) in seg.region.iter().enumerate() {
            if r != NONE {
                pixels[fill[r as usize] as usize] = i as u32;
                fill[r as usize] += 1;
            }
        }
        Self { start, pixels }
    }

    fn of(&self, r: u32) -> &[u32] {
        &self.pixels[self.start[r as usize] as usize..self.start[r as usize + 1] as usize]
    }
}

/// Source pixels a fit runs over, the region of each pixel, each pixel's fit weight, and
/// whether it lies in the crust inside a crisp rim.
struct Samples<'a> {
    w: usize,
    rgb: &'a [[u8; 3]],
    region: &'a [u32],
    weight: &'a [f32],
    crust: &'a [bool],
}

impl Samples<'_> {
    fn pos(&self, i: u32) -> P {
        // 32-bit division: pixel indices fit, and it is several times faster than 64-bit.
        let w = self.w as u32;
        [(i % w) as f32 + 0.5, (i / w) as f32 + 0.5]
    }

    fn color(&self, i: u32) -> [f32; 3] {
        self.rgb[i as usize].map(f32::from)
    }

    fn weight(&self, i: u32) -> f32 {
        self.weight[i as usize]
    }
}

/// Runs both gradient stages. Merged regions are renumbered in `seg`; returns each region's
/// gradient, if any. `filtered` judges boundary softness; `source` judges crispness and is
/// what fills fit.
pub fn apply(
    seg: &mut Segmentation,
    palette: &[[u8; 3]],
    filtered: &Raster,
    source: &Raster,
) -> Vec<Option<Gradient>> {
    let crisp = crisp_cracks(seg, source);
    let region = seg.region.clone();
    let (weight, crust) = weights(seg, &crisp, &CRUST, None);
    let sm = Samples {
        w: seg.width,
        rgb: &source.rgb,
        region: &region,
        weight: &weight,
        crust: &crust,
    };
    let members = Members::new(seg);
    let ctx = Ctx::new(&members, &sm, seg, palette, None);

    // Stage 1: soft borders whose two sides share one gradient link up; linked groups merge.
    let candidates = soft_links(seg, palette, filtered, &crisp);
    let checked: Vec<Option<Link>> = par::map_range(candidates.len(), |k| {
        let (a, b, _) = candidates[k];
        let pair = [a.min(b), a.max(b)];
        let g = ctx.gather(&pair, PAIR_SAMPLES);
        let f = fit_with(&g.px, &g.pts, &sm, &pair, PAIR_TOP, PAIR_STOPS)?;
        let t = ctx.tally(&g, &pair, &f.gradient);
        let both = t[0] + t[1];
        explains(&g, &f, &t, PAIR_RATIO).then(|| (a, b, ((both.fit - both.flat) / both.n) as f32))
    });
    let links: Vec<Link> = checked.into_iter().flatten().collect();
    let groups = linked_groups(seg.regions.len(), &links);
    // Soft borders that failed their pair check still guide a merged part to unlinked regions:
    // a band whose own pair fit drowns in a neighbor's outliers can join a gradient that
    // already explains that neighbor.
    let mut free = vec![true; seg.regions.len()];
    for (rs, _) in &groups {
        for &r in rs {
            free[r as usize] = false;
        }
    }
    let ctx = Ctx {
        loose: candidates
            .iter()
            .copied()
            .filter(|&(a, b, _)| free[a as usize] || free[b as usize])
            .collect(),
        free,
        ..ctx
    };
    let settled: Vec<Vec<(Vec<u32>, Gradient)>> = par::map_range(groups.len(), |g| {
        let (regions, links) = &groups[g];
        let mut out = Vec::new();
        let mut budget = GROUP_FITS;
        settle(
            regions.clone(),
            links.clone(),
            &ctx,
            &mut budget,
            &mut Vec::new(),
            &mut out,
        );
        out
    });
    let mut owner: Vec<u32> = (0..seg.regions.len() as u32).collect();
    let mut claimed = vec![false; seg.regions.len()];
    let mut fills: Vec<Option<Gradient>> = vec![None; seg.regions.len()];
    for (group, gradient) in settled.into_iter().flatten() {
        // Groups settle in parallel, so two may take the same unlinked region; the first keeps it.
        let group: Vec<u32> = group
            .into_iter()
            .filter(|&r| !std::mem::replace(&mut claimed[r as usize], true))
            .collect();
        let Some(&head) = group.first() else {
            continue;
        };
        for &r in &group {
            owner[r as usize] = head;
        }
        fills[head as usize] = Some(gradient);
    }
    let fills = merge(seg, &owner, fills);

    // Stage 2: single-region upgrades, weighted by the merged regions' own rims.
    let active: Vec<bool> = seg
        .regions
        .iter()
        .enumerate()
        .map(|(r, reg)| fills[r].is_none() && reg.area >= SINGLE_AREA)
        .collect();
    if !active.iter().any(|&a| a) {
        return fills;
    }
    let members = Members::new(seg);
    let (weight, crust) = weights(seg, &crisp, &SINGLE_CRUST, Some(&active));
    let sm = Samples {
        region: &seg.region,
        weight: &weight,
        crust: &crust,
        ..sm
    };
    let ctx = Ctx::new(&members, &sm, seg, palette, Some(&active));
    let upgrades: Vec<Option<Gradient>> = par::map_range(seg.regions.len(), |r| {
        if !active[r] {
            return None;
        }
        let mut g = ctx.gather(&[r as u32], SAMPLES);
        // A rim's blend can pull the palette color off a flat interior, which recolor fixes
        // without a gradient: the region's own mean color bounds its flat error too.
        g.flat = g.flat.min(mean_sse(&g.pts));
        // Too little error above the grain for any gradient to gain enough.
        if g.flat - g.floor.min(g.flat) < SINGLE_GAIN * g.n {
            return None;
        }
        let first = fit(&g.px, &g.pts, &sm, &[r as u32])?;
        (g.beats(first.sse, SINGLE_RATIO)
            && g.flat - first.sse >= SINGLE_GAIN * g.n
            && first.gradient.span() >= MIN_SPAN)
            .then_some(first.gradient)
    });
    fills
        .into_iter()
        .zip(upgrades)
        .map(|(a, b)| a.or(b))
        .collect()
}

/// Crisp flags for every crack between two regions of `seg`: bit 0 for the crack to a pixel's
/// right neighbor, bit 1 for the one below. A crack is crisp when the source completes its
/// step within a pixel or two on each side, well above the slope beside it, so it marks an
/// object edge rather than a contour of smooth shading however small the step. Transparent
/// neighbors always make crisp cracks. Merging regions only removes cracks, so the flags serve
/// every coarser segmentation too.
fn crisp_cracks(seg: &Segmentation, source: &Raster) -> Vec<u8> {
    let (w, h) = (seg.width, seg.height);
    // `at(k)` is the pixel `k` steps along the crack's normal from the near side.
    let crisp = |a: u32, b: u32, at: &dyn Fn(i64) -> usize| {
        if a == NONE || b == NONE {
            return true;
        }
        let p = |k: i64| Oklab::from_rgb8(source.rgb[at(k)]);
        let (m1, p2) = (p(-1), p(2));
        let step = m1.dist(p2);
        step >= CRISP_MIN && step >= CRISP_SHARP * p(-4).dist(m1).max(p2.dist(p(5)))
    };
    let mut bits = vec![0u8; w * h];
    par::chunks_mut(&mut bits, w, |y, row| {
        for (x, b) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let r = seg.region[i];
            if x + 1 < w && seg.region[i + 1] != r {
                let at = |k: i64| y * w + (x as i64 + k).clamp(0, w as i64 - 1) as usize;
                *b |= u8::from(crisp(r, seg.region[i + 1], &at));
            }
            if y + 1 < h && seg.region[i + w] != r {
                let at = |k: i64| (y as i64 + k).clamp(0, h as i64 - 1) as usize * w + x;
                *b |= u8::from(crisp(r, seg.region[i + w], &at)) << 1;
            }
        }
    });
    bits
}

/// Fit weight of each pixel: `crust[d]` at `d` steps inside a crisp crack to another region
/// (0 on the crack), 1 deeper. A region whose mean weight is under `MIN_INTERIOR` lifts its
/// weights toward 1, all the way for a region that is all rim. Also flags the crust pixels,
/// the ones within `crust.len()` steps, of regions with enough interior to go unlifted.
/// When `active` is `Some`, inactive regions skip crust expansion and keep weight 1.
fn weights(
    seg: &Segmentation,
    crisp: &[u8],
    crust: &[f32],
    active: Option<&[bool]>,
) -> (Vec<f32>, Vec<bool>) {
    let (w, h) = (seg.width, seg.height);
    let mut depth = vec![u8::MAX; w * h];
    let rim_rows: Vec<Vec<u32>> = par::map_range(h, |y| {
        let mut out = Vec::new();
        for x in 0..w {
            let i = y * w + x;
            let r = seg.region[i];
            if r == NONE || active.is_some_and(|a| !a[r as usize]) {
                continue;
            }
            // Whether the crack whose flags sit on pixel `at` leads to another region.
            let across = |j: usize, at: usize, bit: u8| seg.region[j] != r && crisp[at] & bit != 0;
            if (x + 1 < w && across(i + 1, i, 1))
                || (x > 0 && across(i - 1, i - 1, 1))
                || (y + 1 < h && across(i + w, i, 2))
                || (y > 0 && across(i - w, i - w, 2))
            {
                out.push(i as u32);
            }
        }
        out
    });
    let mut frontier: Vec<u32> = Vec::with_capacity(rim_rows.iter().map(Vec::len).sum());
    for row in rim_rows {
        for i in row {
            depth[i as usize] = 0;
            frontier.push(i);
        }
    }
    let mut crust_px = frontier.clone();
    let mut next = Vec::new();
    for d in 1..crust.len() as u8 {
        next.clear();
        for &idx in &frontier {
            let i = idx as usize;
            let r = seg.region[i];
            let (x, y) = (i % w, i / w);
            let mut push = |j: usize| {
                if depth[j] == u8::MAX && seg.region[j] == r {
                    depth[j] = d;
                    next.push(j as u32);
                }
            };
            if x + 1 < w {
                push(i + 1);
            }
            if x > 0 {
                push(i - 1);
            }
            if y + 1 < h {
                push(i + w);
            }
            if y > 0 {
                push(i - w);
            }
        }
        crust_px.extend_from_slice(&next);
        std::mem::swap(&mut frontier, &mut next);
    }
    // Every non-crust pixel has weight 1; subtract the crust shortfall from each region's area.
    let mut deficit = vec![0f64; seg.regions.len()];
    for &idx in &crust_px {
        let i = idx as usize;
        let r = seg.region[i] as usize;
        deficit[r] += 1.0 - crust[depth[i] as usize] as f64;
    }
    let lift: Vec<f32> = seg
        .regions
        .iter()
        .enumerate()
        .map(|(r, reg)| {
            let n = reg.area.max(1) as f64;
            let mean = ((n - deficit[r]) / n) as f32;
            (1.0 - mean / MIN_INTERIOR).max(0.0)
        })
        .collect();
    let mut weight = vec![1f32; w * h];
    let mut in_crust = vec![false; w * h];
    for &idx in &crust_px {
        let i = idx as usize;
        let r = seg.region[i] as usize;
        let base = crust[depth[i] as usize];
        weight[i] = base + (1.0 - base) * lift[r];
        if lift[r] == 0.0 {
            in_crust[i] = true;
        }
    }
    (weight, in_crust)
}

/// A pixel's squared error (sRGB², summed) under its region's flat paint, and its grain: half
/// the squared step to the right neighbor in the same region, the per-pixel noise variance for
/// uncorrelated grain. Both are integers or halves of them, exact in `f32`.
#[derive(Clone, Copy, Default)]
struct PixelErr {
    flat: f32,
    grain: Option<f32>,
}

/// What group fits share: region pixels, source colors and weights, each pixel's flat error and
/// grain, and each region's total weight.
struct Ctx<'a> {
    members: &'a Members,
    sm: &'a Samples<'a>,
    errs: Vec<PixelErr>,
    mass: Vec<f64>,
    /// Soft borders that touch a region in no linked group, and which regions those are.
    loose: Vec<Link>,
    free: Vec<bool>,
}

impl<'a> Ctx<'a> {
    fn new(
        members: &'a Members,
        sm: &'a Samples<'a>,
        seg: &Segmentation,
        palette: &[[u8; 3]],
        active: Option<&[bool]>,
    ) -> Self {
        let paint: Vec<[f32; 3]> = seg
            .regions
            .iter()
            .map(|r| palette[r.label as usize].map(f32::from))
            .collect();
        let w = sm.w;
        let mut errs = vec![PixelErr::default(); sm.region.len()];
        par::chunks_mut(&mut errs, w, |y, row| {
            for (x, e) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let r = sm.region[i];
                if r == NONE || active.is_some_and(|a| !a[r as usize]) {
                    continue;
                }
                let c = sm.color(i as u32);
                *e = PixelErr {
                    flat: sq_dist(c, paint[r as usize]) as f32,
                    grain: (x + 1 < w && sm.region[i + 1] == r)
                        .then(|| (0.5 * sq_dist(c, sm.color(i as u32 + 1))) as f32),
                };
            }
        });
        let mass = par::map_range(seg.regions.len(), |r| {
            if active.is_some_and(|a| !a[r]) {
                return 0.0;
            }
            members
                .of(r as u32)
                .iter()
                .map(|&i| sm.weight(i) as f64)
                .sum()
        });
        Self {
            members,
            sm,
            errs,
            mass,
            loose: Vec::new(),
            free: Vec::new(),
        }
    }

    fn flat(&self, i: u32) -> f64 {
        self.errs[i as usize].flat as f64
    }

    fn grain(&self, i: u32) -> Option<f64> {
        self.errs[i as usize].grain.map(f64::from)
    }

    /// Total pixel weight of a set of regions.
    fn mass(&self, regions: &[u32]) -> u64 {
        regions.iter().map(|&r| self.mass[r as usize] as u64).sum()
    }

    /// Evenly spread sample pixels of the regions, with their points and their weighted squared
    /// error as flat fills.
    fn gather(&self, regions: &[u32], cap: usize) -> Gathered {
        let total: usize = regions.iter().map(|&r| self.members.of(r).len()).sum();
        let stride = total.div_ceil(cap).max(1);
        let mut px = Vec::with_capacity(total / stride + regions.len());
        let (mut flat, mut n) = (0f64, 0f64);
        let mut noise = [0f64; 2];
        for &r in regions {
            let own = self.members.of(r);
            for &i in own.iter().step_by(stride) {
                px.push(i);
                let w = self.sm.weight(i) as f64;
                n += w;
                flat += w * self.flat(i);
                if let Some(d) = self.grain(i) {
                    noise[0] += w * d;
                    noise[1] += w;
                }
            }
        }
        let floor = noise[0] / noise[1].max(1e-9) * n;
        let pts = points(&px, self.sm);
        Gathered {
            px,
            pts,
            flat,
            floor,
            n,
        }
    }

    /// Per region of the sorted `regions`: the weight, flat error and error under `gradient` of
    /// its pixels among `g`'s samples.
    fn tally(&self, g: &Gathered, regions: &[u32], gradient: &Gradient) -> Vec<Tally> {
        let mut out = vec![Tally::default(); regions.len()];
        // Grain sum and grain weight per region.
        let mut grain = vec![[0f64; 2]; regions.len()];
        let shade = gradient.shader();
        let mut k = 0;
        for (&i, s) in g.px.iter().zip(&g.pts) {
            let r = self.sm.region[i as usize];
            // Samples come region by region, so the lookup rarely moves.
            if regions[k] != r {
                k = regions.binary_search(&r).expect("sampled region");
            }
            let w = s.w as f64;
            let t = &mut out[k];
            let (flat, fit) = (self.flat(i), sq_dist(s.c, shade.at(s.p)));
            t.n += w;
            t.flat += w * flat;
            t.fit += w * fit;
            if self.sm.crust[i as usize] {
                t.crust += w * flat;
            }
            if let Some(d) = self.grain(i) {
                grain[k][0] += w * d;
                grain[k][1] += w;
            }
        }
        // Means per unit weight, scaled to each region's whole weight.
        for ((t, &r), gr) in out.iter_mut().zip(regions).zip(&grain) {
            let mass = self.mass[r as usize];
            let scale = mass / t.n.max(1e-9);
            *t = Tally {
                n: mass,
                flat: t.flat * scale,
                fit: t.fit * scale,
                floor: gr[0] / gr[1].max(1e-9) * mass,
                crust: t.crust * scale,
            };
        }
        out
    }
}

/// Weight, flat error, gradient error, noise floor and the flat error on its crisp rim of a
/// region or part (weighted sRGB², summed).
#[derive(Clone, Copy, Default)]
struct Tally {
    n: f64,
    flat: f64,
    fit: f64,
    floor: f64,
    crust: f64,
}

impl std::ops::Add for Tally {
    type Output = Tally;
    fn add(self, o: Tally) -> Tally {
        Tally {
            n: self.n + o.n,
            flat: self.flat + o.flat,
            fit: self.fit + o.fit,
            floor: self.floor + o.floor,
            crust: self.crust + o.crust,
        }
    }
}

/// Whether two sides may share one gradient, given each side's tally under it and its current
/// mean error per unit weight (`INFINITY` for a flat band). Neither side's mean error may rise
/// over the better of its current fill and its flat bands by more than `MERGE_BUDGET`, or by
/// `GIVE_BACK` of its gradient's gain on the flat bands, so repeated joins cannot drift.
fn joins(sides: [(Tally, f64); 2]) -> bool {
    sides.into_iter().all(|(t, current)| {
        let flat = t.flat / t.n;
        let base = flat.min(current);
        t.n > 0.0 && t.fit / t.n - base <= MERGE_BUDGET.max(GIVE_BACK * (flat - base))
    })
}

/// Sample pixels of a region set, their points, their weighted squared error as flat fills,
/// the noise floor (the squared error any smooth fill leaves, from differences between
/// neighboring pixels), and their total weight.
#[derive(Clone)]
struct Gathered {
    px: Vec<u32>,
    pts: Vec<Pt>,
    flat: f64,
    floor: f64,
    n: f64,
}

impl Gathered {
    /// Whether `sse` cuts the flat error above the noise floor by `ratio`.
    fn beats(&self, sse: f64, ratio: f64) -> bool {
        let excess = |e: f64| (e - self.floor).max(0.0);
        excess(sse) <= ratio * excess(self.flat).max(1e-9 * self.n)
    }

    /// `beats` with `ratio` relaxed for faint bands. Bands whose flat error barely rises above
    /// the grain are steps of a smooth field cut by noise, where the excess is a small difference
    /// of large sums; there the cut eases toward merely not losing to the flat bands.
    fn relaxed(&self, sse: f64, ratio: f64) -> bool {
        let signal = (self.flat - self.floor).max(0.0);
        let clear = if self.floor > 0.0 {
            (signal / (GRAIN_SIGNAL * self.floor)).min(1.0)
        } else {
            1.0
        };
        self.beats(sse, 1.0 - (1.0 - ratio) * clear)
    }
}

fn sq_dist(a: [f32; 3], b: [f32; 3]) -> f64 {
    (0..3).map(|k| ((a[k] - b[k]) as f64).powi(2)).sum()
}

/// A soft border between two regions: `(a, b, cost)` with `a < b`, the cost being the pair's
/// mean error change per unit weight under one gradient against its flat bands. A group that
/// splits cuts its costliest spanning link.
type Link = (u32, u32, f32);

/// One crack between two regions: their pair key, whether their palette step may link, and
/// whether the crack is soft and crisp.
struct Crack {
    key: u64,
    eligible: bool,
    soft: bool,
    crisp: bool,
}

/// Region pairs whose shared border is mostly soft in the filtered raster, seldom crisp in the
/// source, and long relative to the smaller region's perimeter.
fn soft_links(
    seg: &Segmentation,
    palette: &[[u8; 3]],
    filtered: &Raster,
    crisp: &[u8],
) -> Vec<Link> {
    let (w, h) = (seg.width, seg.height);
    let pal: Vec<Oklab> = palette.iter().map(|&c| Oklab::from_rgb8(c)).collect();
    let label = |r: u32| seg.regions[r as usize].label as usize;
    let rows: Vec<Vec<Crack>> = par::map_range(h, |y| {
        let mut out = Vec::new();
        let mut visit = |i: usize, j: usize, bit: u8| {
            let (a, b) = (seg.region[i], seg.region[j]);
            if a == b || a == NONE || b == NONE {
                return;
            }
            let key = ((a.min(b) as u64) << 32) | a.max(b) as u64;
            let step = pal[label(a)].dist(pal[label(b)]);
            let jump = Oklab::from_rgb8(filtered.rgb[i]).dist(Oklab::from_rgb8(filtered.rgb[j]));
            out.push(Crack {
                key,
                eligible: step <= MAX_BAND_STEP,
                soft: jump < SOFT_STEP * step,
                crisp: crisp[i] & bit != 0,
            });
        };
        for x in 0..w {
            let i = y * w + x;
            if x + 1 < w {
                visit(i, i + 1, 1);
            }
            if y + 1 < h {
                visit(i, i + w, 2);
            }
        }
        out
    });
    let mut cracks: Vec<Crack> = rows.into_iter().flatten().collect();
    cracks.sort_unstable_by_key(|c| c.key);
    let runs: Vec<&[Crack]> = cracks.chunk_by(|a, b| a.key == b.key).collect();
    let mut perimeter = vec![0u32; seg.regions.len()];
    for run in &runs {
        let key = run[0].key;
        perimeter[(key >> 32) as usize] += run.len() as u32;
        perimeter[key as u32 as usize] += run.len() as u32;
    }
    let mut links = Vec::new();
    for run in runs {
        let key = run[0].key;
        let (a, b) = ((key >> 32) as u32, key as u32);
        if !run[0].eligible || run.len() < 4 {
            continue;
        }
        let share_of = |f: fn(&Crack) -> bool| run.iter().filter(|c| f(c)).count() as f32;
        let len = run.len() as f32;
        let soft = share_of(|c| c.soft) / len;
        let crisp = share_of(|c| c.crisp) / len;
        let share = len / perimeter[a as usize].min(perimeter[b as usize]).max(1) as f32;
        if soft >= SOFT_LINKS && crisp < CRISP_LINKS && share >= MIN_SHARE {
            links.push((a, b, 0.0));
        }
    }
    links
}

fn find(uf: &mut [u32], mut i: u32) -> u32 {
    while uf[i as usize] != i {
        uf[i as usize] = uf[uf[i as usize] as usize];
        i = uf[i as usize];
    }
    i
}

/// Connected groups of two or more linked regions, with all their links.
fn linked_groups(n: usize, links: &[Link]) -> Vec<(Vec<u32>, Vec<Link>)> {
    let mut uf: Vec<u32> = (0..n as u32).collect();
    for l in links {
        let (ra, rb) = (find(&mut uf, l.0), find(&mut uf, l.1));
        uf[ra.max(rb) as usize] = ra.min(rb);
    }
    let mut slot = vec![usize::MAX; n];
    let mut groups: Vec<(Vec<u32>, Vec<Link>)> = Vec::new();
    for &l in links {
        let root = find(&mut uf, l.0) as usize;
        if slot[root] == usize::MAX {
            slot[root] = groups.len();
            groups.push((Vec::new(), Vec::new()));
        }
        groups[slot[root]].1.push(l);
    }
    for r in 0..n as u32 {
        let root = find(&mut uf, r) as usize;
        if slot[root] != usize::MAX {
            groups[slot[root]].0.push(r);
        }
    }
    groups
}

/// Splits sorted `regions` into the connected components of `links` restricted to each part
/// of `part_of` (a part index per region).
fn components(
    regions: &[u32],
    links: &[Link],
    part_of: impl Fn(u32) -> usize,
) -> Vec<(Vec<u32>, Vec<Link>)> {
    let index = |r: u32| regions.binary_search(&r).expect("group member") as u32;
    let mut uf: Vec<u32> = (0..regions.len() as u32).collect();
    for l in links.iter().filter(|l| part_of(l.0) == part_of(l.1)) {
        let (a, b) = (find(&mut uf, index(l.0)), find(&mut uf, index(l.1)));
        uf[a.max(b) as usize] = a.min(b);
    }
    let mut slot = vec![usize::MAX; regions.len()];
    let mut out: Vec<(Vec<u32>, Vec<Link>)> = Vec::new();
    for &r in regions {
        let root = find(&mut uf, index(r)) as usize;
        if slot[root] == usize::MAX {
            slot[root] = out.len();
            out.push((Vec::new(), Vec::new()));
        }
        out[slot[root]].0.push(r);
    }
    for &l in links {
        let (a, b) = (find(&mut uf, index(l.0)), find(&mut uf, index(l.1)));
        if a == b {
            out[slot[a as usize]].1.push(l);
        }
    }
    out
}

/// Whether one gradient explains a set of regions (with `t` their tallies under it): it cuts
/// their flat error above the grain by `ratio`, or it fits every member to within
/// `MERGE_BUDGET` per unit weight above that member's grain and the anti-aliasing its flat
/// fill already misses on its rim. The second catches bands too faint for a ratio to show, as
/// when a dense palette slices a ramp into nearly flat steps.
fn explains(g: &Gathered, f: &Fit, t: &[Tally], ratio: f64) -> bool {
    let sum = t.iter().fold(Tally::default(), |s, &v| s + v);
    g.relaxed(f.sse, ratio)
        || (sum.fit <= sum.flat
            && t.iter()
                .all(|t| t.n > 0.0 && (t.fit - t.floor - t.crust) / t.n <= MERGE_BUDGET))
}

/// Fits a linked group and merges it when one gradient explains its bands. Otherwise a robust
/// core is sought: members the fit explains (or the best-explained half) refit, and membership
/// updates a few times. A core that passes merges, widens, and the rest retries; with no core,
/// the group splits at the costliest link of its minimum-cost spanning tree.
fn settle(
    regions: Vec<u32>,
    links: Vec<Link>,
    ctx: &Ctx,
    budget: &mut usize,
    taken: &mut Vec<u32>,
    out: &mut Vec<(Vec<u32>, Gradient)>,
) {
    if regions.len() < 2 || *budget == 0 {
        return;
    }
    let index = |r: u32| regions.binary_search(&r).expect("group member");
    let all = ctx.gather(&regions, SAMPLES);
    let mut core = regions.clone();
    for pass in 0..CORE_PASSES {
        if *budget == 0 {
            return;
        }
        *budget -= 1;
        let g = if core == regions {
            all.clone()
        } else {
            ctx.gather(&core, SAMPLES)
        };
        let Some(f) = fit(&g.px, &g.pts, ctx.sm, &core) else {
            break;
        };
        let tt = ctx.tally(&g, &core, &f.gradient);
        if explains(&g, &f, &tt, GROUP_RATIO) {
            let mut f = robust(f, &g.pts);
            if let Some((pruned, pf)) = prune(&core, &f, &g, &regions, &links, ctx) {
                (core, f) = (pruned, pf);
            }
            for &r in &core {
                taken.insert(taken.partition_point(|&x| x < r), r);
            }
            grow(&mut core, &mut f, &links, taken, ctx);
            let mut group = core.clone();
            // The largest member first: it keeps its id and lends its label to the union.
            group.sort_by_key(|&r| std::cmp::Reverse(ctx.members.of(r).len()));
            out.push((group, f.gradient));
            let left: Vec<bool> = regions
                .iter()
                .map(|r| taken.binary_search(r).is_err())
                .collect();
            let parts = components(&regions, &links, |r| usize::from(left[index(r)]));
            for (rs, ls) in parts {
                if rs.iter().all(|&r| left[index(r)]) {
                    settle(rs, ls, ctx, budget, taken, out);
                }
            }
            return;
        }
        // The last pass has no next core to pick.
        if pass + 1 == CORE_PASSES {
            break;
        }
        // Outliers caught in a few members would tilt the fit that judges every member.
        let f = robust(f, &g.pts);
        // Each member's error under this fit against its own flat band, over the whole group,
        // above its noise floor.
        let err = ctx.tally(&all, &regions, &f.gradient);
        let total: f64 = err.iter().map(|e| e.n).sum();
        let mut order: Vec<usize> = (0..regions.len()).collect();
        // A narrow band's flat error is tiny, so a small absolute miss still counts as explained.
        let ratio = |k: usize| {
            let e = err[k];
            (e.fit - e.floor).max(0.0) / (e.flat - e.floor).max(EXPLAINED * e.n).max(1.0)
        };
        order.sort_by(|&a, &b| ratio(a).total_cmp(&ratio(b)));
        let mut keep = vec![false; regions.len()];
        let mut mass = 0.0;
        for &k in &order {
            // Everything the fit explains, and at least the best-explained half.
            if ratio(k) > 1.0 && mass >= 0.5 * total {
                break;
            }
            keep[k] = true;
            mass += err[k].n;
        }
        // The heaviest linked component of the kept members becomes the next core.
        let parts = components(&regions, &links, |r| usize::from(keep[index(r)]));
        let Some(next) = parts
            .into_iter()
            .filter(|(rs, _)| keep[index(rs[0])])
            .max_by_key(|(rs, _)| ctx.mass(rs))
            .map(|(rs, _)| rs)
        else {
            break;
        };
        if next.len() < 2 || next == core {
            break;
        }
        core = next;
    }
    let mut tree = spanning_tree(&regions, &links);
    let Some(costliest) = (0..tree.len()).max_by(|&a, &b| tree[a].2.total_cmp(&tree[b].2)) else {
        return;
    };
    tree.swap_remove(costliest);
    let halves = components(&regions, &tree, |_| 0);
    let mut side = vec![0usize; regions.len()];
    for (k, (rs, _)) in halves.iter().enumerate() {
        for &r in rs {
            side[index(r)] = k;
        }
    }
    for (rs, ls) in components(&regions, &links, |r| side[index(r)]) {
        settle(rs, ls, ctx, budget, taken, out);
    }
}

/// A passing core without the members its gradient clearly misses (a faint wisp a noisy group
/// swept up), refit, when what remains still passes.
fn prune(
    core: &[u32],
    f: &Fit,
    g: &Gathered,
    regions: &[u32],
    links: &[Link],
    ctx: &Ctx,
) -> Option<(Vec<u32>, Fit)> {
    let err = ctx.tally(g, core, &f.gradient);
    let keep = |r: u32| {
        core.binary_search(&r).is_ok_and(|k| {
            let e = err[k];
            (e.fit - e.floor).max(0.0) <= MISFIT * (e.flat - e.floor).max(EXPLAINED * e.n)
        })
    };
    if core.iter().all(|&r| keep(r)) {
        return None;
    }
    let next = components(regions, links, |r| usize::from(keep(r)))
        .into_iter()
        .filter(|(rs, _)| keep(rs[0]))
        .max_by_key(|(rs, _)| ctx.mass(rs))?
        .0;
    if next.len() < 2 {
        return None;
    }
    let g = ctx.gather(&next, SAMPLES);
    let refit = fit(&g.px, &g.pts, ctx.sm, &next)?;
    explains(
        &g,
        &refit,
        &ctx.tally(&g, &next, &refit.gradient),
        GROUP_RATIO,
    )
    .then(|| (next, robust(refit, &g.pts)))
}

/// Minimum-cost spanning tree (Kruskal) of a group's links.
fn spanning_tree(regions: &[u32], links: &[Link]) -> Vec<Link> {
    let index = |r: u32| regions.binary_search(&r).expect("group member") as u32;
    let mut sorted = links.to_vec();
    sorted.sort_by(|a, b| a.2.total_cmp(&b.2));
    let mut uf: Vec<u32> = (0..regions.len() as u32).collect();
    let mut tree = Vec::new();
    for l in sorted {
        let (a, b) = (find(&mut uf, index(l.0)), find(&mut uf, index(l.1)));
        if a != b {
            uf[a.max(b) as usize] = a.min(b);
            tree.push(l);
        }
    }
    tree
}

/// Widens a passing core with soft neighbors no core took: members of its group its first fit
/// left out (often bands past its end, where a pad reads wrong) and regions in no linked group.
/// A neighbor, largest first, joins when the core's gradient restopped over both `joins` them;
/// one the core's gradient misses by far (another object) is passed over without a fit.
fn grow(core: &mut Vec<u32>, f: &mut Fit, links: &[Link], taken: &mut Vec<u32>, ctx: &Ctx) {
    let mut rejected: Vec<u32> = Vec::new();
    let mut misses = 0;
    while misses < GROW_MISSES {
        let inside = |r: u32| core.binary_search(&r).is_ok();
        let across = |&(a, b, _): &Link| match (inside(a), inside(b)) {
            (true, false) => Some(b),
            (false, true) => Some(a),
            _ => None,
        };
        let ours = links
            .iter()
            .filter_map(across)
            .filter(|r| taken.binary_search(r).is_err());
        let loose = ctx
            .loose
            .iter()
            .filter_map(across)
            .filter(|&r| ctx.free[r as usize]);
        let Some(next) = ours
            .chain(loose)
            .filter(|r| !rejected.contains(r))
            .max_by_key(|&r| (ctx.members.of(r).len(), r))
        else {
            break;
        };
        let own = ctx.members.of(next);
        let (mut near, mut flat) = (0f64, 0f64);
        let shade = f.gradient.shader();
        for &i in own.iter().step_by(own.len().div_ceil(SCREEN_SAMPLES)) {
            let w = ctx.sm.weight(i) as f64;
            near += w * sq_dist(ctx.sm.color(i), shade.at(ctx.sm.pos(i)));
            flat += w * ctx.flat(i).max(EXPLAINED);
        }
        if near > SCREEN * flat {
            rejected.push(next);
            continue;
        }
        let mut union = core.clone();
        union.insert(union.partition_point(|&r| r < next), next);
        let g = ctx.gather(&union, SAMPLES);
        let Some(joined) = restop(f.gradient.geometry, &g.pts) else {
            rejected.push(next);
            misses += 1;
            continue;
        };
        let k = union.binary_search(&next).expect("union member");
        let side = |t: &[Tally]| {
            let core = t
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != k)
                .fold(Tally::default(), |s, (_, &v)| s + v);
            (core, t[k])
        };
        let (core_now, _) = side(&ctx.tally(&g, &union, &f.gradient));
        let (core_after, own_after) = side(&ctx.tally(&g, &union, &joined.gradient));
        let current = core_now.fit / core_now.n.max(1e-9);
        if joins([(core_after, current), (own_after, f64::INFINITY)]) {
            *core = union;
            *f = joined;
            taken.insert(taken.partition_point(|&r| r < next), next);
        } else {
            rejected.push(next);
            misses += 1;
        }
    }
}

/// Builds the merged segmentation: each region joins `owner[r]` (a group head or itself).
fn merge(
    seg: &mut Segmentation,
    owner: &[u32],
    fills: Vec<Option<Gradient>>,
) -> Vec<Option<Gradient>> {
    let n = seg.regions.len();
    if owner.iter().enumerate().all(|(r, &o)| o as usize == r) {
        return fills;
    }
    let mut remap = vec![NONE; n];
    let mut regions: Vec<Region> = Vec::new();
    let mut out = Vec::new();
    for r in 0..n {
        if owner[r] as usize == r {
            remap[r] = regions.len() as u32;
            let mut reg = seg.regions[r].clone();
            reg.area = 0;
            regions.push(reg);
            out.push(fills[r].clone());
        }
    }
    for r in 0..n {
        let head = remap[owner[r] as usize];
        remap[r] = head;
        let (src, dst) = (&seg.regions[r], &mut regions[head as usize]);
        dst.area += src.area;
        dst.touches_border |= src.touches_border;
        dst.bbox = [
            dst.bbox[0].min(src.bbox[0]),
            dst.bbox[1].min(src.bbox[1]),
            dst.bbox[2].max(src.bbox[2]),
            dst.bbox[3].max(src.bbox[3]),
        ];
    }
    let w = seg.width;
    par::chunks_mut(&mut seg.region, w, |_, row| {
        for id in row {
            if *id != NONE {
                *id = remap[*id as usize];
            }
        }
    });
    seg.regions = regions;
    out
}

/// A fitted gradient and its squared error (sRGB², summed over channels).
#[derive(Clone, Debug)]
pub struct Fit {
    pub gradient: Gradient,
    pub sse: f64,
}

/// A sample's position, source color and fit weight, packed so fits stream through memory.
#[derive(Clone, Copy)]
struct Pt {
    p: P,
    c: [f32; 3],
    w: f32,
}

/// Best linear or radial gradient through the pixels `px` (with their `points`) of the sorted
/// `regions`. Its error is weighted by the points' weights.
fn fit(px: &[u32], pts: &[Pt], sm: &Samples, regions: &[u32]) -> Option<Fit> {
    fit_with(px, pts, sm, regions, FIT_TOP, MAX_STOPS)
}

fn fit_with(
    px: &[u32],
    pts: &[Pt],
    sm: &Samples,
    regions: &[u32],
    top: usize,
    max_stops: usize,
) -> Option<Fit> {
    if px.len() < 8 {
        return None;
    }
    let mut cands: Vec<Geometry> = linear_axis(pts).into_iter().collect();
    cands.extend(radial_axes(pts));
    cands.extend(radial_from_slopes(px, sm, regions, pts));
    // Two-stop fits rank the geometries; the best `top` get the full stop search.
    let cc = sum_cc(pts, None);
    let mut base = Moments::default();
    for s in pts {
        base.add(s.c, 0.0, s.w as f64);
    }
    let big = pts.len() >= 4096;
    let mut ranked: Vec<(f64, Spread)> = each(big, cands.len(), |k| {
        let spread = Spread::new(cands[k], pts)?;
        Some((spread.line_sse(pts, base, cc)?, spread))
    })
    .into_iter()
    .flatten()
    .collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    each(big, ranked.len().min(top), |k| {
        ranked[k].1.binned(pts, None, cc).stops(max_stops)
    })
    .into_iter()
    .flatten()
    .min_by(|a, b| a.sse.total_cmp(&b.sse))
}

/// Maps `0..n` across threads for big fits; small ones run inside parallel callers.
fn each<T: Send>(big: bool, n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    if big {
        par::map_range(n, f)
    } else {
        (0..n).map(f).collect()
    }
}

fn points(px: &[u32], sm: &Samples) -> Vec<Pt> {
    px.iter()
        .map(|&i| Pt {
            p: sm.pos(i),
            c: sm.color(i),
            w: sm.weight(i),
        })
        .collect()
}

/// Robust stops along a known geometry, stretched so all of `pts` fall in `t` 0..=1 (the range
/// SVG stop offsets cover).
fn restop(geometry: Geometry, pts: &[Pt]) -> Option<Fit> {
    let (lo, hi) = pts
        .iter()
        .map(|s| geometry.t(s.p))
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), t| {
            (a.min(t), b.max(t))
        });
    let geometry = match geometry {
        Geometry::Linear { from, to } => {
            let at = |t: f32| [0, 1].map(|k| from[k] + (to[k] - from[k]) * t);
            Geometry::Linear {
                from: at(lo),
                to: at(hi),
            }
        }
        Geometry::Radial { center, axes } => {
            let s = hi.max(1.0);
            Geometry::Radial {
                center,
                axes: axes.map(|a| [a[0] * s, a[1] * s]),
            }
        }
    };
    profile(geometry, pts, MAX_STOPS, None).map(|f| robust(f, pts))
}

/// Huber reweighting of a fit's stops: pixels far off it (a neighbor's halo or highlight caught
/// in a member) lose weight, so they cannot claim a stop the bulk of the pixels needs. The
/// returned error stays the squared error over every pixel at its own weight.
fn robust(best: Fit, pts: &[Pt]) -> Fit {
    let shade = best.gradient.shader();
    let miss = |s: &Pt| sq_dist(s.c, shade.at(s.p)) as f32;
    // A strided probe decides whether outliers matter; most fits keep their stops.
    let probe: Vec<(f32, f32)> = pts
        .iter()
        .step_by(pts.len().div_ceil(ROBUST_PROBE))
        .map(|s| (miss(s), s.w))
        .collect();
    let mut sorted: Vec<f32> = probe.iter().map(|p| p.0).collect();
    let median = *sorted
        .select_nth_unstable_by(probe.len() / 2, f32::total_cmp)
        .1;
    let limit = (HUBER * HUBER * median).max(MIN_OUTLIER);
    // Outliers carrying little of the error cannot pull a stop far; rim pixels already carry
    // little weight.
    let excess: f64 = probe
        .iter()
        .map(|&(e, w)| (w * (e - limit).max(0.0)) as f64)
        .sum();
    let total: f64 = probe.iter().map(|&(e, w)| (w * e) as f64).sum();
    if excess <= ROBUST_SHARE * total {
        return best;
    }
    let wts: Vec<f32> = pts
        .iter()
        .map(|s| (limit / miss(s)).sqrt().min(1.0))
        .collect();
    let Some(f) = profile(best.gradient.geometry, pts, MAX_STOPS, Some(&wts)) else {
        return best;
    };
    let shade = f.gradient.shader();
    let sse = pts
        .iter()
        .map(|s| s.w as f64 * sq_dist(s.c, shade.at(s.p)))
        .sum();
    Fit {
        sse,
        gradient: f.gradient,
    }
}

/// Linear axis along the principal direction of the weighted least-squares color slope.
fn linear_axis(pts: &[Pt]) -> Option<Geometry> {
    let mut n = 0f64;
    let (mut mx, mut my) = (0f64, 0f64);
    let mut mc = [0f64; 3];
    for &Pt { p, c, w } in pts {
        let w = w as f64;
        n += w;
        mx += w * p[0] as f64;
        my += w * p[1] as f64;
        for k in 0..3 {
            mc[k] += w * c[k] as f64;
        }
    }
    if n <= 0.0 {
        return None;
    }
    mx /= n;
    my /= n;
    mc = mc.map(|v| v / n);
    let (mut sxx, mut sxy, mut syy) = (0f64, 0f64, 0f64);
    let (mut sxc, mut syc) = ([0f64; 3], [0f64; 3]);
    for &Pt { p, c, w } in pts {
        let w = w as f64;
        let (dx, dy) = (p[0] as f64 - mx, p[1] as f64 - my);
        sxx += w * dx * dx;
        sxy += w * dx * dy;
        syy += w * dy * dy;
        for k in 0..3 {
            let dc = w * (c[k] as f64 - mc[k]);
            sxc[k] += dx * dc;
            syc[k] += dy * dc;
        }
    }
    let det = sxx * syy - sxy * sxy;
    if det < 1e-6 * (sxx + syy).powi(2) || det <= 0.0 {
        return None;
    }
    // Per-channel slope g_k = S⁻¹ [sxc, syc]; the axis is the top eigenvector of Σ g gᵀ.
    let mut m = [0f64; 3];
    for k in 0..3 {
        let gx = (syy * sxc[k] - sxy * syc[k]) / det;
        let gy = (sxx * syc[k] - sxy * sxc[k]) / det;
        m[0] += gx * gx;
        m[1] += gx * gy;
        m[2] += gy * gy;
    }
    let d = top_eigenvector(m)?;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &Pt { p, .. } in pts {
        let t = (p[0] as f64 - mx) * d[0] + (p[1] as f64 - my) * d[1];
        lo = lo.min(t);
        hi = hi.max(t);
    }
    if hi - lo < 1.0 {
        return None;
    }
    let at = |t: f64| [(mx + d[0] * t) as f32, (my + d[1] * t) as f32];
    Some(Geometry::Linear {
        from: at(lo),
        to: at(hi),
    })
}

/// Unit eigenvector of the largest eigenvalue of the symmetric `[[a, b], [b, c]]`.
fn top_eigenvector([a, b, c]: [f64; 3]) -> Option<[f64; 2]> {
    let half = 0.5 * (a - c);
    let lambda = 0.5 * (a + c) + (half * half + b * b).sqrt();
    if lambda <= 1e-12 {
        return None;
    }
    let v = if b.abs() > 1e-12 * lambda {
        [b, lambda - a]
    } else if a >= c {
        [1.0, 0.0]
    } else {
        [0.0, 1.0]
    };
    let len = v[0].hypot(v[1]);
    Some([v[0] / len, v[1] / len])
}

/// Radial geometries centered on the brightest and darkest spots: the ellipse of the
/// pixels nearest in color to the extreme, and a circle with the same center. Spots and
/// ellipses come from interior pixels when there are enough: an anti-aliased rim against a
/// dark or bright neighbor would otherwise pose as the extreme.
fn radial_axes(all: &[Pt]) -> Vec<Geometry> {
    let interior: Vec<Pt> = all.iter().filter(|s| s.w >= RING_WEIGHT).copied().collect();
    let pts = if interior.len() >= 16 { &interior } else { all };
    // Non-negative floats order like their bit patterns, and integers select faster.
    let lumas: Vec<u32> = pts
        .iter()
        .map(|s| (0.299 * s.c[0] + 0.587 * s.c[1] + 0.114 * s.c[2]).to_bits())
        .collect();
    let mut sorted = lumas.clone();
    let k = (pts.len() / 50).max(1);
    let (below, &mut hi, _) = sorted.select_nth_unstable(pts.len() - k);
    // The low quantile lies among the values below the high one.
    let lo = *below.select_nth_unstable(k - 1).1;
    // Positions relative to one pixel keep the moments below well conditioned.
    let origin = pts[0].p.map(f64::from);
    let mut d2: Vec<u32> = Vec::with_capacity(pts.len());
    let mut out = Vec::new();
    for bright in [true, false] {
        let extreme = |l: u32| if bright { l >= hi } else { l <= lo };
        let mut cc = [0f64; 3];
        let mut cnt = 0f64;
        for (s, _) in pts.iter().zip(&lumas).filter(|&(_, &l)| extreme(l)) {
            let c = s.c;
            for j in 0..3 {
                cc[j] += c[j] as f64;
            }
            cnt += 1.0;
        }
        if cnt == 0.0 {
            continue;
        }
        let cc = cc.map(|v| (v / cnt) as f32);
        // The quarter of pixels nearest in color outline the innermost iso-contours.
        d2.clear();
        d2.extend(pts.iter().map(|s| (sq_dist(s.c, cc) as f32).to_bits()));
        sorted.clone_from(&d2);
        let limit = *sorted.select_nth_unstable((pts.len() / 4).max(1) - 1).1;
        // Count, Σx, Σy, Σxx, Σxy, Σyy of those pixels.
        let mut m = [0f64; 6];
        for (s, &d) in pts.iter().zip(&d2) {
            let w = f64::from(u8::from(d <= limit));
            let (x, y) = (s.p[0] as f64 - origin[0], s.p[1] as f64 - origin[1]);
            m[0] += w;
            m[1] += w * x;
            m[2] += w * y;
            m[3] += w * x * x;
            m[4] += w * x * y;
            m[5] += w * y * y;
        }
        if m[0] < 8.0 {
            continue;
        }
        let (cx, cy) = (m[1] / m[0], m[2] / m[0]);
        let cov = [
            0.25 + m[3] / m[0] - cx * cx,
            m[4] / m[0] - cx * cy,
            0.25 + m[5] / m[0] - cy * cy,
        ];
        out.extend(radials([origin[0] + cx, origin[1] + cy], cov, all));
    }
    out
}

/// Radial geometries from the color slope. For an elliptical gradient `f((p-c)ᵀA(p-c))` the
/// slope at `p` points along `A(p-c)`, so the center is the least-squares meeting point of
/// the slope lines and `A` follows from the slope directions; the two refine in turn. Works
/// on rings, where no extreme spot marks the center. `None` for parallel (linear) slopes.
fn radial_from_slopes(px: &[u32], sm: &Samples, regions: &[u32], pts: &[Pt]) -> Vec<Geometry> {
    let axis = color_axis(pts);
    let (w, h) = (sm.w as i64, (sm.rgb.len() / sm.w) as i64);
    // Whether a pixel lies in the region set; most share the region of the pixel they neighbor.
    let inside = |x: i64, y: i64, own: u32| {
        x >= 0 && y >= 0 && x < w && y < h && {
            let r = sm.region[(y * w + x) as usize];
            r == own || regions.binary_search(&r).is_ok()
        }
    };
    let value = |x: i64, y: i64| {
        let c = sm.rgb[(y * w + x) as usize];
        axis[0] * c[0] as f64 + axis[1] * c[1] as f64 + axis[2] * c[2] as f64
    };
    // Interior slopes only: a neighbor across a region border would read the edge instead.
    // Position, slope, slope length, and the pixel's weight squared: slopes beside a rim read
    // its anti-aliasing.
    let mut slopes: Vec<([f64; 2], [f64; 2], f64, f64)> = Vec::new();
    // Neighbor reads scatter across the image; a few hundred slopes pin the center well.
    for &i in px.iter().step_by(px.len().div_ceil(SLOPE_SAMPLES)) {
        let (x, y) = ((i % w as u32) as i64, (i / w as u32) as i64);
        let own = sm.region[i as usize];
        if !(inside(x - 1, y, own)
            && inside(x + 1, y, own)
            && inside(x, y - 1, own)
            && inside(x, y + 1, own))
        {
            continue;
        }
        let g = [
            0.5 * (value(x + 1, y) - value(x - 1, y)),
            0.5 * (value(x, y + 1) - value(x, y - 1)),
        ];
        let len2 = g[0] * g[0] + g[1] * g[1];
        if len2 > 0.25 * 0.25 {
            let w = sm.weight(i) as f64;
            slopes.push(([x as f64 + 0.5, y as f64 + 0.5], g, len2.sqrt(), w * w));
        }
    }
    if slopes.len() < 16 {
        return Vec::new();
    }
    let mut shape = [1.0, 0.0, 1.0];
    let mut center = None;
    for _ in 0..3 {
        // Lines through p along A⁻¹g (the direction of p - c), weighted by slope strength.
        let inv = inverse_sym(shape);
        let mut m = [0f64; 3];
        let mut rhs = [0f64; 2];
        for &(p, g, len, wt) in &slopes {
            let wgt = len * wt;
            let d = [inv[0] * g[0] + inv[1] * g[1], inv[1] * g[0] + inv[2] * g[1]];
            // The line's normal is perp(d) / |d|; its square folds into one weight, unrooted.
            let k = wgt / (d[0] * d[0] + d[1] * d[1]).max(1e-24);
            let n = [-d[1], d[0]];
            m[0] += k * n[0] * n[0];
            m[1] += k * n[0] * n[1];
            m[2] += k * n[1] * n[1];
            let np = n[0] * p[0] + n[1] * p[1];
            rhs[0] += k * n[0] * np;
            rhs[1] += k * n[1] * np;
        }
        let det = m[0] * m[2] - m[1] * m[1];
        let tr = m[0] + m[2];
        // Nearly parallel lines: a linear gradient, with no center to find.
        if det <= 0.02 * tr * tr {
            return Vec::new();
        }
        let c = [
            (m[2] * rhs[0] - m[1] * rhs[1]) / det,
            (m[0] * rhs[1] - m[1] * rhs[0]) / det,
        ];
        center = Some(c);
        // A from directions: (A q) × g = 0 is linear in (a, b, d).
        let mut n3 = [[0f64; 3]; 3];
        for &(p, g, len, wt) in &slopes {
            let q = [p[0] - c[0], p[1] - c[1]];
            // Each row is normalized by |q| |g|; its square scales the outer product, unrooted.
            let s2 = (q[0] * q[0] + q[1] * q[1]) * (len * len);
            if s2 < 1e-18 {
                continue;
            }
            let k = wt / s2;
            let r = [q[0] * g[1], q[1] * g[1] - q[0] * g[0], -q[1] * g[0]];
            for a in 0..3 {
                for b in a..3 {
                    n3[a][b] += k * r[a] * r[b];
                }
            }
        }
        mirror(&mut n3);
        match smallest_eigenvector(n3) {
            Some([a, b, d]) => {
                let (a, b, d) = if a < 0.0 { (-a, -b, -d) } else { (a, b, d) };
                if a > 0.0 && d > 0.0 && a * d - b * b > 0.05 * (a + d).powi(2) {
                    shape = [a, b, d];
                }
            }
            None => break,
        }
    }
    let Some(c) = center else {
        return Vec::new();
    };
    radials(c, inverse_sym(shape), pts)
}

/// Fills the lower triangle of a symmetric matrix from its upper one.
fn mirror(m: &mut [[f64; 3]; 3]) {
    m[1][0] = m[0][1];
    m[2][0] = m[0][2];
    m[2][1] = m[1][2];
}

/// Principal axis of the pixels' weighted colors (unit length).
fn color_axis(pts: &[Pt]) -> [f64; 3] {
    let mut n = 0f64;
    let mut mean = [0f64; 3];
    for &Pt { c, w, .. } in pts {
        n += w as f64;
        for k in 0..3 {
            mean[k] += w as f64 * c[k] as f64;
        }
    }
    let mean = mean.map(|v| v / n.max(1e-9));
    let mut cov = [[0f64; 3]; 3];
    for &Pt { c, w, .. } in pts {
        let d = [0, 1, 2].map(|k| c[k] as f64 - mean[k]);
        for a in 0..3 {
            for b in a..3 {
                cov[a][b] += w as f64 * d[a] * d[b];
            }
        }
    }
    mirror(&mut cov);
    let mut v = [0.577, 0.577, 0.577];
    for _ in 0..24 {
        let nv = [0, 1, 2].map(|a| cov[a][0] * v[0] + cov[a][1] * v[1] + cov[a][2] * v[2]);
        let len = (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]).sqrt();
        if len < 1e-12 {
            break;
        }
        v = nv.map(|x| x / len);
    }
    v
}

/// Inverse of the symmetric `[[a, b], [b, d]]`, as `[a, b, d]`.
fn inverse_sym([a, b, d]: [f64; 3]) -> [f64; 3] {
    let det = (a * d - b * b).max(1e-12);
    [d / det, -b / det, a / det]
}

/// Unit eigenvector of the smallest eigenvalue of a symmetric 3×3 matrix (Jacobi rotations).
fn smallest_eigenvector(mut m: [[f64; 3]; 3]) -> Option<[f64; 3]> {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let (mut p, mut q, mut big) = (0, 1, 0f64);
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            if m[a][b].abs() > big {
                (p, q, big) = (a, b, m[a][b].abs());
            }
        }
        if big < 1e-14 {
            break;
        }
        let theta = 0.5 * (2.0 * m[p][q]).atan2(m[q][q] - m[p][p]);
        let (s, c) = theta.sin_cos();
        let mut r = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        r[p][p] = c;
        r[q][q] = c;
        r[p][q] = s;
        r[q][p] = -s;
        // m = rᵀ m r, v = v r
        let mul = |x: &[[f64; 3]; 3], y: &[[f64; 3]; 3]| {
            let mut z = [[0f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    z[i][j] = (0..3).map(|k| x[i][k] * y[k][j]).sum();
                }
            }
            z
        };
        let rt = [0, 1, 2].map(|i| [0, 1, 2].map(|j| r[j][i]));
        m = mul(&mul(&rt, &m), &r);
        v = mul(&v, &r);
    }
    let k = (0..3).min_by(|&a, &b| m[a][a].total_cmp(&m[b][b]))?;
    let e = [v[0][k], v[1][k], v[2][k]];
    e.iter().all(|x| x.is_finite()).then_some(e)
}

/// The ellipse of a covariance and the circle, both centered at `c` and scaled so the farthest
/// pixel sits at `t = 1`. One pass over the pixels sizes both.
fn radials(c: [f64; 2], [a, b, cc]: [f64; 3], pts: &[Pt]) -> Vec<Geometry> {
    // Unit major axis and both axis lengths; the circle's are the plain unit axes.
    let circle = ([1.0, 0.0], 1.0, 1.0);
    let ellipse = top_eigenvector([a, b, cc]).map(|v1| {
        let half = 0.5 * (a - cc);
        let root = (half * half + b * b).sqrt();
        let (l1, l2) = (0.5 * (a + cc) + root, (0.5 * (a + cc) - root).max(1e-6));
        (v1, l1.sqrt(), l2.sqrt())
    });
    let (v1, s1, s2) = ellipse.unwrap_or(circle);
    let v2 = [-v1[1], v1[0]];
    // Ellipse coordinates scale the eigenvectors by the inverse axis lengths.
    let (w1, w2) = (v1.map(|x| x / s1), v2.map(|x| x / s2));
    // The farthest squared radii, rooted once.
    let (mut e2, mut r2) = (0f64, 0f64);
    for &Pt { p, .. } in pts {
        let q = [p[0] as f64 - c[0], p[1] as f64 - c[1]];
        let u = q[0] * w1[0] + q[1] * w1[1];
        let v = q[0] * w2[0] + q[1] * w2[1];
        e2 = e2.max(u * u + v * v);
        r2 = r2.max(q[0] * q[0] + q[1] * q[1]);
    }
    let center = [c[0] as f32, c[1] as f32];
    let radial = |(v1, s1, s2): ([f64; 2], f64, f64), dmax: f64| {
        let v2 = [-v1[1], v1[0]];
        let axis = |v: [f64; 2], s: f64| [(v[0] * s * dmax) as f32, (v[1] * s * dmax) as f32];
        Geometry::Radial {
            center,
            axes: [axis(v1, s1), axis(v2, s2)],
        }
    };
    let (e, r) = (e2.sqrt(), r2.sqrt());
    let mut out = Vec::with_capacity(2);
    out.extend(ellipse.filter(|_| e >= 1e-6).map(|el| radial(el, e)));
    out.extend((r >= 1e-6).then(|| radial(circle, r)));
    out
}

/// Per-bin moments over the normalized parameter `u`: count, Σu, Σu², Σc, Σuc.
#[derive(Clone, Copy, Default)]
struct Moments {
    n: f64,
    u: f64,
    uu: f64,
    c: [f64; 3],
    uc: [f64; 3],
}

impl Moments {
    fn add(&mut self, c: [f32; 3], u: f64, w: f64) {
        self.n += w;
        self.u += w * u;
        self.uu += w * u * u;
        for (k, &ck) in c.iter().enumerate() {
            let ck = ck as f64;
            self.c[k] += w * ck;
            self.uc[k] += w * u * ck;
        }
    }
}

impl std::ops::Add for Moments {
    type Output = Moments;
    fn add(self, o: Moments) -> Moments {
        Moments {
            n: self.n + o.n,
            u: self.u + o.u,
            uu: self.uu + o.uu,
            c: [0, 1, 2].map(|k| self.c[k] + o.c[k]),
            uc: [0, 1, 2].map(|k| self.uc[k] + o.uc[k]),
        }
    }
}

impl std::ops::Sub for Moments {
    type Output = Moments;
    fn sub(self, o: Moments) -> Moments {
        Moments {
            n: self.n - o.n,
            u: self.u - o.u,
            uu: self.uu - o.uu,
            c: [0, 1, 2].map(|k| self.c[k] - o.c[k]),
            uc: [0, 1, 2].map(|k| self.uc[k] - o.uc[k]),
        }
    }
}

/// Fits piecewise-linear stops along `g` over the pixels' parameter range, choosing 2 up to
/// `max_stops` stops, with optional extra per-pixel weights on top of the points' own. The
/// error is the weighted one.
fn profile(g: Geometry, pts: &[Pt], max_stops: usize, wts: Option<&[f32]>) -> Option<Fit> {
    Spread::new(g, pts)?
        .binned(pts, wts, sum_cc(pts, wts))
        .stops(max_stops)
}

/// Weighted squared error of `pts` about their weighted mean color.
fn mean_sse(pts: &[Pt]) -> f64 {
    let mut m = Moments::default();
    for s in pts {
        m.add(s.c, 0.0, s.w as f64);
    }
    sum_cc(pts, None) - m.c.iter().map(|c| c * c).sum::<f64>() / m.n.max(1e-9)
}

/// Weighted sum of squared color channels: the part of every stop solve's error that does not
/// depend on the geometry, so one pass serves all of a fit's candidates.
fn sum_cc(pts: &[Pt], wts: Option<&[f32]>) -> f64 {
    let mut total = 0f64;
    for (i, s) in pts.iter().enumerate() {
        let w = s.w as f64 * wts.map_or(1.0, |w| w[i] as f64);
        for &ck in &s.c {
            let ck = ck as f64;
            total += w * ck * ck;
        }
    }
    total
}

/// Ridge that keeps empty spans of a stop solve continuous, for a total pixel weight `n`.
fn ridge(n: f64) -> f64 {
    1e-6 * n + 1e-9
}

/// The pixels' parameters along a geometry, and the span `lo..lo + range` its stops cover.
struct Spread {
    geometry: Geometry,
    ts: Vec<f32>,
    lo: f32,
    range: f32,
}

impl Spread {
    fn new(g: Geometry, pts: &[Pt]) -> Option<Self> {
        let param = Param::new(g);
        let ts: Vec<f32> = pts.iter().map(|s| param.at(s.p)).collect();
        let (lo, hi) = ts
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &t| {
                (a.min(t), b.max(t))
            });
        let span = hi - lo;
        if span.is_nan() || span <= 1e-4 {
            return None;
        }
        // Linear axes span exactly 0..1; radial ones start where the data does.
        let lo = if matches!(g, Geometry::Radial { .. }) {
            lo.max(0.0)
        } else {
            0.0
        };
        let hi = hi.max(lo + 1e-4);
        Some(Self {
            geometry: g,
            ts,
            lo,
            range: hi - lo,
        })
    }

    /// Each pixel's parameter normalized to `u` in 0..=1.
    fn us(&self) -> impl Iterator<Item = f64> + '_ {
        let scale = 1.0 / self.range;
        self.ts
            .iter()
            .map(move |&t| ((t - self.lo) * scale).clamp(0.0, 1.0) as f64)
    }

    /// Error of the best two-stop (straight) fit, from the pixels' totals alone: geometries
    /// are ranked by it before the best get bins and the full stop search. `base` holds the
    /// geometry-free totals (count and colors) of `pts`.
    fn line_sse(&self, pts: &[Pt], base: Moments, total_cc: f64) -> Option<f64> {
        let mut sum = base;
        for (s, u) in pts.iter().zip(self.us()) {
            let wu = s.w as f64 * u;
            sum.u += wu;
            sum.uu += wu * u;
            for k in 0..3 {
                sum.uc[k] += wu * s.c[k] as f64;
            }
        }
        let sse = Normal::new(&[0, BINS], |_, _| sum, ridge(base.n)).sse(total_cc)?;
        Some(sse.max(0.0))
    }

    /// `total_cc` is `sum_cc` of the same pixels and weights.
    fn binned(&self, pts: &[Pt], wts: Option<&[f32]>, total_cc: f64) -> Binned {
        let mut bins = [Moments::default(); BINS];
        let bin = |u: f64| ((u * BINS as f64) as usize).min(BINS - 1);
        match wts {
            Some(wts) => {
                for ((s, u), &w) in pts.iter().zip(self.us()).zip(wts) {
                    bins[bin(u)].add(s.c, u, (s.w * w) as f64);
                }
            }
            None => {
                for (s, u) in pts.iter().zip(self.us()) {
                    bins[bin(u)].add(s.c, u, s.w as f64);
                }
            }
        }
        let mut prefix = [Moments::default(); BINS + 1];
        for b in 0..BINS {
            prefix[b + 1] = prefix[b] + bins[b];
        }
        Binned {
            geometry: self.geometry,
            lo: self.lo,
            range: self.range,
            prefix,
            total_cc,
            ridge: ridge(prefix[BINS].n),
        }
    }
}

/// Pixels binned along a geometry's normalized parameter `u` (0..=1 over `lo..lo + range`):
/// all a stop solve needs, so one pass over the pixels serves any number of knot sets.
struct Binned {
    geometry: Geometry,
    lo: f32,
    range: f32,
    /// Moments of bins `0..b` at index `b`.
    prefix: [Moments; BINS + 1],
    total_cc: f64,
    ridge: f64,
}

impl Binned {
    fn normal(&self, knots: &[usize]) -> Normal {
        Normal::new(knots, |a, b| self.prefix[b] - self.prefix[a], self.ridge)
    }

    fn sse(&self, knots: &[usize]) -> Option<f64> {
        self.normal(knots).sse(self.total_cc)
    }

    /// Greedy knots: each added stop goes where it helps most, then earlier knots re-settle.
    /// The search compares errors alone; the chosen knots get their colors at the end.
    fn stops(&self, max_stops: usize) -> Option<Fit> {
        let mut best = self.sse(&[0, BINS])?;
        let mut best_knots = vec![0, BINS];
        // Knot sets are tried in one scratch buffer.
        let mut trial: Vec<usize> = Vec::with_capacity(MAX_STOPS);
        while best_knots.len() < max_stops {
            let mut cand: Option<(usize, f64)> = None;
            for k in 1..BINS {
                if best_knots.contains(&k) {
                    continue;
                }
                trial.clone_from(&best_knots);
                trial.insert(trial.partition_point(|&x| x < k), k);
                if let Some(s) = self.sse(&trial)
                    && cand.is_none_or(|c| s < c.1)
                {
                    cand = Some((k, s));
                }
            }
            let Some((added, mut s)) = cand else {
                break;
            };
            let mut knots = best_knots.clone();
            let at = knots.partition_point(|&x| x < added);
            knots.insert(at, added);
            // One coordinate pass over the interior knots. The added knot is already the best
            // among the others as they stand, so its scan only runs once an earlier knot moved.
            let mut moved = false;
            for j in 1..knots.len() - 1 {
                if j == at && !moved {
                    continue;
                }
                for k in knots[j - 1] + 1..knots[j + 1] {
                    trial.clone_from(&knots);
                    trial[j] = k;
                    if let Some(t) = self.sse(&trial)
                        && t < s
                    {
                        s = t;
                        knots[j] = k;
                        moved = true;
                    }
                }
            }
            let gain = if best_knots.len() >= COMPACT_STOPS {
                EXTRA_STOP_GAIN
            } else {
                STOP_GAIN
            };
            if s >= gain * best || best - s < STOP_MIN * self.prefix[BINS].n {
                break;
            }
            best = s;
            best_knots = knots;
        }
        let colors = self.normal(&best_knots).colors()?;
        let stops = best_knots
            .iter()
            .zip(colors)
            .map(|(&k, color)| Stop {
                offset: self.lo + self.range * k as f32 / BINS as f32,
                color: color.map(|v| v.clamp(0.0, 255.0) as f32),
            })
            .collect();
        Some(Fit {
            gradient: Gradient {
                geometry: self.geometry,
                stops,
            },
            sse: best.max(0.0),
        })
    }
}

/// `BINS / span` for spans of `0..=BINS` bins.
const INV_SPAN: [f64; BINS + 1] = {
    let mut t = [0.0; BINS + 1];
    let mut i = 1;
    while i <= BINS {
        t[i] = BINS as f64 / i as f64;
        i += 1;
    }
    t
};

/// Normal equations of least-squares stop colors for knots at bin boundaries (hat basis): a
/// symmetric tridiagonal matrix and one right-hand side per channel, with a tiny smoothness
/// ridge so empty spans stay continuous.
struct Normal {
    m: usize,
    diag: [f64; MAX_STOPS],
    off: [f64; MAX_STOPS],
    rhs: [[f64; 3]; MAX_STOPS],
}

impl Normal {
    /// `span(a, b)` sums the moments of bins `a..b`.
    fn new(knots: &[usize], span: impl Fn(usize, usize) -> Moments, ridge: f64) -> Self {
        let m = knots.len();
        let mut diag = [0f64; MAX_STOPS];
        let mut off = [0f64; MAX_STOPS];
        let mut rhs = [[0f64; 3]; MAX_STOPS];
        for j in 0..m - 1 {
            let s = span(knots[j], knots[j + 1]);
            let k0 = knots[j] as f64 / BINS as f64;
            // Local coordinate v = (u - k0) / len: φ_j = 1 - v, φ_{j+1} = v.
            let inv = INV_SPAN[knots[j + 1] - knots[j]];
            let sv = (s.u - s.n * k0) * inv;
            let svv = (s.uu - 2.0 * k0 * s.u + s.n * k0 * k0) * (inv * inv);
            diag[j] += s.n - 2.0 * sv + svv + ridge;
            off[j] += sv - svv - ridge;
            diag[j + 1] += svv + ridge;
            for (k, (&uc, &c)) in s.uc.iter().zip(&s.c).enumerate() {
                let svc = (uc - k0 * c) * inv;
                rhs[j][k] += c - svc;
                rhs[j + 1][k] += svc;
            }
        }
        Self { m, diag, off, rhs }
    }

    /// Squared error of the least-squares colors: `total_cc` less `rhsᵀ A⁻¹ rhs`. An LDLᵀ
    /// factorization in continuants (`f[j + 1] / f[j]` is the j-th pivot) leaves no chain of
    /// divisions, and no colors are solved for. `None` for a singular system.
    fn sse(&self, total_cc: f64) -> Option<f64> {
        let (diag, off, rhs) = (&self.diag, &self.off, &self.rhs);
        let mut f = [0f64; MAX_STOPS + 1];
        (f[0], f[1]) = (1.0, diag[0]);
        // Forward-substituted right-hand sides, scaled by `f[j]`.
        let mut z = rhs[0];
        let mut sse = total_cc;
        for j in 0..self.m {
            if j > 0 {
                f[j + 1] = diag[j] * f[j] - off[j - 1] * off[j - 1] * f[j - 1];
                z = [0, 1, 2].map(|k| rhs[j][k] * f[j] - off[j - 1] * z[k]);
            }
            if f[j + 1].abs() < 1e-12 * f[j].abs() {
                return None;
            }
            sse -= (z[0] * z[0] + z[1] * z[1] + z[2] * z[2]) / (f[j] * f[j + 1]);
        }
        Some(sse)
    }

    /// The least-squares stop colors (Thomas algorithm). `None` for a singular system.
    fn colors(&self) -> Option<[[f64; 3]; MAX_STOPS]> {
        let (m, diag, off, rhs) = (self.m, &self.diag, &self.off, &self.rhs);
        let mut cp = [0f64; MAX_STOPS];
        let mut dp = [[0f64; 3]; MAX_STOPS];
        for j in 0..m {
            let denom = if j == 0 {
                diag[0]
            } else {
                diag[j] - off[j - 1] * cp[j - 1]
            };
            if denom.abs() < 1e-12 {
                return None;
            }
            let inv = 1.0 / denom;
            cp[j] = if j + 1 < m { off[j] * inv } else { 0.0 };
            dp[j] = if j == 0 {
                rhs[0].map(|v| v * inv)
            } else {
                [0, 1, 2].map(|k| (rhs[j][k] - off[j - 1] * dp[j - 1][k]) * inv)
            };
        }
        let mut x = [[0f64; 3]; MAX_STOPS];
        x[m - 1] = dp[m - 1];
        for j in (0..m - 1).rev() {
            x[j] = [0, 1, 2].map(|k| dp[j][k] - cp[j] * x[j + 1][k]);
        }
        Some(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raster(w: usize, h: usize, f: impl Fn(f32, f32) -> [u8; 3]) -> Raster {
        Raster {
            width: w,
            height: h,
            rgb: (0..w * h)
                .map(|i| f((i % w) as f32 + 0.5, (i / w) as f32 + 0.5))
                .collect(),
            opaque: vec![true; w * h],
        }
    }

    fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [u8; 3] {
        let t = t.clamp(0.0, 1.0);
        [0, 1, 2].map(|k| (a[k] + (b[k] - a[k]) * t).round() as u8)
    }

    fn fit_all(r: &Raster) -> Fit {
        let px: Vec<u32> = (0..(r.width * r.height) as u32).collect();
        let region = vec![0u32; px.len()];
        let weight = vec![1f32; px.len()];
        let crust = vec![false; px.len()];
        let sm = Samples {
            w: r.width,
            rgb: &r.rgb,
            region: &region,
            weight: &weight,
            crust: &crust,
        };
        fit(&px, &points(&px, &sm), &sm, &[0]).expect("fit")
    }

    #[test]
    fn recovers_linear_gradient() {
        let (a, b) = ([20.0, 40.0, 200.0], [240.0, 160.0, 40.0]);
        let r = raster(80, 60, |x, y| mix(a, b, (0.6 * x + 0.8 * y - 10.0) / 60.0));
        let f = fit_all(&r);
        assert!(
            matches!(f.gradient.geometry, Geometry::Linear { .. }),
            "{:?}",
            f.gradient
        );
        let rms = (f.sse / (80.0 * 60.0 * 3.0)).sqrt();
        assert!(rms < 1.5, "rms {rms}");
        let c = f.gradient.color_at([40.0, 30.0]);
        let want = mix(a, b, (0.6 * 40.0 + 0.8 * 30.0 - 10.0) / 60.0);
        for k in 0..3 {
            assert!((c[k] - want[k] as f32).abs() < 3.0, "{c:?} vs {want:?}");
        }
    }

    #[test]
    fn recovers_radial_gradient() {
        let (white, red, dark) = ([255.0; 3], [220.0, 40.0, 60.0], [60.0, 10.0, 40.0]);
        let r = raster(90, 90, |x, y| {
            let d = ((x - 35.0).powi(2) + (y - 40.0).powi(2)).sqrt() / 60.0;
            if d < 0.5 {
                mix(white, red, d / 0.5)
            } else {
                mix(red, dark, (d - 0.5) / 0.5)
            }
        });
        let f = fit_all(&r);
        let Geometry::Radial { center, .. } = f.gradient.geometry else {
            panic!("expected radial, got {:?}", f.gradient);
        };
        assert!(
            (center[0] - 35.0).abs() < 2.0 && (center[1] - 40.0).abs() < 2.0,
            "{center:?}"
        );
        assert!(f.gradient.stops.len() >= 3);
        let rms = (f.sse / (90.0 * 90.0 * 3.0)).sqrt();
        assert!(rms < 3.0, "rms {rms}");
    }

    /// Splits a raster into palette bands by quantizing luma into `levels`.
    fn banded(r: &Raster, levels: u16, split_x: Option<usize>) -> (Segmentation, Vec<[u8; 3]>) {
        let (w, h) = (r.width, r.height);
        let key = |i: usize| {
            let c = r.rgb[i];
            let l = (0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32) / 256.0;
            let band = (l * levels as f32) as u16;
            match split_x {
                Some(sx) if i % w >= sx => band + levels,
                _ => band,
            }
        };
        let labels: Vec<u16> = (0..w * h).map(key).collect();
        segmented(r, &labels)
    }

    /// Connected regions of per-pixel labels, with each label's mean color as its palette entry.
    fn segmented(r: &Raster, labels: &[u16]) -> (Segmentation, Vec<[u8; 3]>) {
        let (w, h) = (r.width, r.height);
        let (region, regions) = crate::segment::components(labels, w, h);
        let mut sums = vec![[0f64; 4]; *labels.iter().max().expect("labels") as usize + 1];
        for (i, &l) in labels.iter().enumerate() {
            let s = &mut sums[l as usize];
            for (acc, &v) in s.iter_mut().zip(&r.rgb[i]) {
                *acc += v as f64;
            }
            s[3] += 1.0;
        }
        let palette = sums
            .iter()
            .map(|s| [0, 1, 2].map(|k| (s[k] / s[3].max(1.0)).round() as u8))
            .collect();
        (
            Segmentation {
                width: w,
                height: h,
                region,
                regions,
            },
            palette,
        )
    }

    #[test]
    fn smooth_bands_merge_into_one_gradient_region() {
        let r = raster(120, 80, |_, y| {
            mix([30.0, 50.0, 120.0], [250.0, 180.0, 110.0], y / 80.0)
        });
        let (mut seg, palette) = banded(&r, 8, None);
        assert!(seg.regions.len() >= 6);
        let fills = apply(&mut seg, &palette, &r, &r);
        assert_eq!(seg.regions.len(), 1);
        assert!(matches!(
            fills[0].as_ref().map(|g| g.geometry),
            Some(Geometry::Linear { .. })
        ));
    }

    /// Coverage of pixel `(x, y)` by the disk at `c` with radius `rad`, its edge blended
    /// over `soft` pixels.
    fn coverage(x: usize, y: usize, c: [f32; 2], rad: f32, soft: f32) -> f32 {
        let d = (x as f32 + 0.5 - c[0]).hypot(y as f32 + 0.5 - c[1]);
        ((rad - d) / soft + 0.5).clamp(0.0, 1.0)
    }

    #[test]
    fn ramp_bands_behind_contrasting_rims_merge() {
        // A dense palette slices a gentle ramp inside an anti-aliased disk on a dark backdrop
        // into thin, nearly flat bands; their rims on the backdrop must not keep them apart.
        let (w, h, c, rad) = (140, 140, [70.0, 70.0], 60.0);
        let back = [40.0, 10.0, 70.0];
        let ramp = |y: f32| [120.0 + 0.6 * y, 200.0, 220.0 - 0.3 * y];
        let r = raster(w, h, |x, y| {
            let a = coverage(x as usize, y as usize, c, rad, 1.0);
            mix(back, ramp(y), a)
        });
        let labels: Vec<u16> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                if coverage(x, y, c, rad, 1.0) < 0.5 {
                    0
                } else {
                    1 + (y / 10) as u16
                }
            })
            .collect();
        let (mut seg, palette) = segmented(&r, &labels);
        assert!(seg.regions.len() >= 10);
        let fills = apply(&mut seg, &palette, &r, &r);
        let disk = seg.region[70 * w + 70];
        for y in [20, 45, 95, 120] {
            assert_eq!(seg.region[y * w + 70], disk, "band at y {y} joins the disk");
        }
        assert!(fills[disk as usize].is_some());
        assert_ne!(seg.region[2 * w + 2], disk);
    }

    #[test]
    fn flat_shape_with_contrasting_rim_stays_flat() {
        // A flat white disk on purple, its edge resampled over three pixels: that crust alone
        // must not fake a radial.
        let (w, c, rad) = (120, [60.0, 60.0], 40.0);
        let (white, purple) = ([255.0; 3], [199.0, 62.0, 219.0]);
        let r = raster(w, w, |x, y| {
            mix(purple, white, coverage(x as usize, y as usize, c, rad, 3.0))
        });
        let labels: Vec<u16> = (0..w * w)
            .map(|i| u16::from(coverage(i % w, i / w, c, rad, 3.0) >= 0.5))
            .collect();
        let (mut seg, palette) = segmented(&r, &labels);
        let fills = apply(&mut seg, &palette, &r, &r);
        assert!(fills.iter().all(Option::is_none), "{fills:?}");
    }

    #[test]
    fn crisp_low_contrast_mark_survives_inside_a_gradient() {
        // A slightly lighter mark on a green ramp, its edge spread over two pixels: each crack
        // steps little, yet the edge completes far faster than the ramp around it.
        let (w, h) = (120, 90);
        let ramp = |y: f32| [96.0 - 0.9 * y, 206.0 - 0.06 * y, 0.0];
        let mark = |x: f32, y: f32| {
            // Distance inside the mark's box, clamped to the two-pixel edge.
            let d = (x - 45.0).min(75.0 - x).min(y - 30.0).min(60.0 - y);
            ((d + 1.0) / 3.0).clamp(0.0, 1.0)
        };
        let r = raster(w, h, |x, y| {
            let base = ramp(y);
            let lit = [base[0] + 7.0, base[1] + 12.0, 0.0];
            mix(base, lit, mark(x, y))
        });
        let labels: Vec<u16> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
                if mark(x, y) >= 0.5 {
                    0
                } else {
                    1 + (y / 10.0) as u16
                }
            })
            .collect();
        let (mut seg, palette) = segmented(&r, &labels);
        let fills = apply(&mut seg, &palette, &r, &r);
        assert!(fills[seg.region[10 * w + 60] as usize].is_some());
        let inside = seg.region[45 * w + 60];
        for (x, y) in [(60, 10), (60, 80), (20, 45), (100, 45)] {
            assert_ne!(
                seg.region[y * w + x],
                inside,
                "ramp at ({x}, {y}) stays off the mark"
            );
        }
    }

    #[test]
    fn grain_relaxes_only_faint_band_links() {
        // 100 pixels with a grain floor of 80 per pixel. The pair fit leaves 90% of the flat
        // excess: too little gain for a clear step, enough when that excess is a sliver of grain.
        let n = 100.0;
        let pair = |signal: f64| Gathered {
            px: Vec::new(),
            pts: Vec::new(),
            flat: n * (80.0 + signal),
            floor: n * 80.0,
            n,
        };
        let faint = pair(10.0);
        assert!(!faint.beats(faint.floor + 0.9 * n * 10.0, PAIR_RATIO));
        assert!(faint.relaxed(faint.floor + 0.9 * n * 10.0, PAIR_RATIO));
        let clear = pair(200.0);
        assert!(!clear.relaxed(clear.floor + 0.9 * n * 200.0, PAIR_RATIO));
        assert!(clear.relaxed(clear.floor + 0.5 * n * 200.0, PAIR_RATIO));
    }

    #[test]
    fn robust_refit_ignores_a_small_bright_blob() {
        // A horizontal ramp with a white square on 3% of it, which pulls a least-squares fit.
        let (a, b) = ([30.0, 60.0, 150.0], [200.0, 120.0, 60.0]);
        let ramp = |x: f32| mix(a, b, x / 100.0);
        let blob = |x: f32, y: f32| (70.0..84.0).contains(&x) && (20.0..34.0).contains(&y);
        let r = raster(100, 60, |x, y| if blob(x, y) { [255; 3] } else { ramp(x) });
        let px: Vec<u32> = (0..6000).collect();
        let region = vec![0u32; px.len()];
        let weight = vec![1f32; px.len()];
        let crust = vec![false; px.len()];
        let sm = Samples {
            w: 100,
            rgb: &r.rgb,
            region: &region,
            weight: &weight,
            crust: &crust,
        };
        let pts = points(&px, &sm);
        let plain = fit(&px, &pts, &sm, &[0]).expect("fit");
        let ramp_error = |f: &Fit| -> f64 {
            pts.iter()
                .filter(|s| !blob(s.p[0], s.p[1]))
                .map(|s| sq_dist(ramp(s.p[0]).map(f32::from), f.gradient.color_at(s.p)))
                .sum()
        };
        let before = ramp_error(&plain);
        let after = ramp_error(&robust(plain, &pts));
        assert!(after < 0.5 * before, "{after} vs {before}");
    }

    #[test]
    fn weak_link_splits_separate_objects() {
        // Two abutting halves: a vertical gradient on the left, an opposite horizontal one on
        // the right, joined along x = 60 where their colors happen to match in places.
        let (a, b) = ([40.0, 60.0, 160.0], [220.0, 200.0, 120.0]);
        let r = raster(120, 80, |x, y| {
            if x < 60.0 {
                mix(a, b, y / 80.0)
            } else {
                mix(b, a, (x - 60.0) / 60.0 + 0.4 * y / 80.0)
            }
        });
        let (mut seg, palette) = banded(&r, 8, Some(60));
        let fills = apply(&mut seg, &palette, &r, &r);
        let left = seg.region[40 * 120 + 10];
        let right = seg.region[40 * 120 + 110];
        assert_ne!(left, right, "objects stay separate");
        assert!(fills[left as usize].is_some() && fills[right as usize].is_some());
        for y in 0..80 {
            assert_eq!(seg.region[y * 120 + 5], left, "left half is one region");
        }
    }

    #[test]
    fn flat_and_invisible_shading_stays_flat() {
        // A flat region with faint noise and a barely visible ramp gets no gradient.
        let mut seed = 3u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            ((seed >> 16) % 5) as f32 - 2.0
        };
        let rgb: Vec<[u8; 3]> = (0..100 * 100)
            .map(|i| {
                let ramp = (i % 100) as f32 * 0.03;
                [(120.0 + ramp + noise()) as u8; 3]
            })
            .collect();
        let r = Raster {
            width: 100,
            height: 100,
            rgb,
            opaque: vec![true; 100 * 100],
        };
        let mut seg = Segmentation {
            width: 100,
            height: 100,
            region: vec![0; 100 * 100],
            regions: vec![Region {
                label: 0,
                area: 100 * 100,
                touches_border: true,
                bbox: [0, 0, 99, 99],
            }],
        };
        let fills = apply(&mut seg, &[[121, 121, 121]], &r, &r);
        assert!(fills[0].is_none());
    }

    #[test]
    fn flat_option_emits_no_gradients() {
        let (w, h) = (96u32, 96u32);
        let mut rgba = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let t = (x + y) as f32 / (w + h) as f32;
                rgba.extend([(40.0 + 180.0 * t) as u8, (60.0 + 120.0 * t) as u8, 200, 255]);
            }
        }
        let image = crate::Image::new(w, h, rgba).expect("image");
        let trace = |flat: bool| {
            crate::trace(
                &image,
                &crate::Options {
                    preset: crate::Preset::Shaded,
                    flat,
                    ..crate::Options::default()
                },
            )
        };
        assert!(trace(false).stats.gradients > 0);
        let flat = trace(true);
        assert_eq!(flat.stats.gradients, 0);
        assert!(!flat.svg.contains("Gradient"));
    }
    /// Noisy samples of a bent three-color ramp over a 40×30 patch, deterministic.
    fn ramp_points() -> Vec<Pt> {
        let mut seed = 7u32;
        let mut noise = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 * 8.0 - 4.0
        };
        (0..40 * 30)
            .map(|i| {
                let p = [(i % 40) as f32 + 0.5, (i / 40) as f32 + 0.5];
                let t = p[0] / 40.0;
                let bend = (t * 3.0).min(1.0);
                let c = [20.0 + 200.0 * t, 180.0 * bend, 240.0 - 90.0 * t * t];
                Pt {
                    p,
                    c: c.map(|v| v + noise()),
                    w: 1.0,
                }
            })
            .collect()
    }

    #[test]
    fn param_matches_geometry_definition() {
        let linear = Geometry::Linear {
            from: [3.0, -2.0],
            to: [11.0, 4.0],
        };
        let radial = Geometry::Radial {
            center: [5.0, 6.0],
            axes: [[4.0, 1.0], [-0.5, 2.0]],
        };
        for p in [[0.0, 0.0], [7.5, 3.25], [-4.0, 12.0], [5.0, 6.0]] {
            let d = [8.0f32, 6.0];
            let want = ((p[0] - 3.0) * d[0] + (p[1] + 2.0) * d[1]) / 100.0;
            assert!((linear.t(p) - want).abs() < 1e-6);
            // Solve p - center = u * a + v * b by Cramer.
            let q = [p[0] - 5.0, p[1] - 6.0];
            let det = 4.0 * 2.0 - 1.0 * -0.5;
            let (u, v) = ((q[0] * 2.0 + 0.5 * q[1]) / det, (4.0 * q[1] - q[0]) / det);
            assert!((radial.t(p) - (u * u + v * v).sqrt()).abs() < 1e-5);
        }
        let flat = Geometry::Radial {
            center: [1.0, 1.0],
            axes: [[1.0, 1.0], [2.0, 2.0]],
        };
        assert_eq!(flat.t([9.0, 4.0]), 0.0);
    }

    #[test]
    fn stop_error_matches_solved_colors() {
        let pts = ramp_points();
        let g = Geometry::Linear {
            from: [0.0, 0.0],
            to: [40.0, 0.0],
        };
        let binned = Spread::new(g, &pts)
            .unwrap()
            .binned(&pts, None, sum_cc(&pts, None));
        for knots in [vec![0, BINS], vec![0, 21, BINS], vec![0, 9, 30, BINS]] {
            let normal = binned.normal(&knots);
            let x = normal.colors().unwrap();
            let explained: f64 = (0..knots.len())
                .map(|j| (0..3).map(|k| x[j][k] * normal.rhs[j][k]).sum::<f64>())
                .sum();
            let sse = binned.sse(&knots).unwrap();
            assert!((sse - (binned.total_cc - explained)).abs() < 1e-9 * binned.total_cc);
        }
    }

    #[test]
    fn line_error_matches_binned_two_stops() {
        let pts = ramp_points();
        let cc = sum_cc(&pts, None);
        let mut base = Moments::default();
        for s in &pts {
            base.add(s.c, 0.0, 1.0);
        }
        for g in [
            Geometry::Linear {
                from: [0.0, 0.0],
                to: [40.0, 30.0],
            },
            Geometry::Radial {
                center: [12.0, 9.0],
                axes: [[20.0, 0.0], [0.0, 14.0]],
            },
        ] {
            let spread = Spread::new(g, &pts).unwrap();
            let line = spread.line_sse(&pts, base, cc).unwrap();
            let binned = spread.binned(&pts, None, cc).sse(&[0, BINS]).unwrap();
            assert!((line - binned).abs() < 1e-9 * cc);
        }
    }

    #[test]
    fn radials_reach_the_farthest_pixel() {
        let pts = ramp_points();
        let out = radials([14.0, 11.0], [30.0, 6.0, 12.0], &pts);
        assert_eq!(out.len(), 2);
        for g in out {
            let far = pts.iter().map(|s| g.t(s.p)).fold(0f32, f32::max);
            assert!((far - 1.0).abs() < 1e-4);
        }
        let Geometry::Radial { axes: [a, b], .. } =
            *radials([14.0, 11.0], [0.0; 3], &pts).last().unwrap()
        else {
            panic!("radial");
        };
        assert!((a[0] - b[1]).abs() < 1e-4 && a[1] == 0.0 && b[0] == 0.0);
    }
}
