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
    /// `t` is 1 on the ellipse `center + u * axes[0] + v * axes[1]` with `u² + v² = 1`, and 0
    /// at `focus`, given in those `(u, v)` coordinates with `|focus| <= MAX_FOCUS`. Between, as
    /// in SVG's `fx`/`fy`, the level set of `t` is the circle of radius `t` about
    /// `(1 - t) * focus`; a zero focus makes `t` the elliptical radius.
    Radial { center: P, axes: [P; 2], focus: P },
}

impl Geometry {
    /// Unclamped gradient parameter at `p`.
    pub fn t(&self, p: P) -> f32 {
        Param::new(*self).at(p)
    }

    /// The geometry whose `t` is this one's divided by `s`: a linear axis stretches from its
    /// start, a radial scales about its focal point, which keeps `focus` in place.
    fn scaled(self, s: f32) -> Self {
        match self {
            Geometry::Linear { from, to } => Geometry::Linear {
                from,
                to: [0, 1].map(|k| from[k] + (to[k] - from[k]) * s),
            },
            Geometry::Radial {
                center,
                axes: [a, b],
                focus,
            } => {
                let f = [0, 1].map(|k| center[k] + focus[0] * a[k] + focus[1] * b[k]);
                Geometry::Radial {
                    center: [0, 1].map(|k| f[k] + (center[k] - f[k]) * s),
                    axes: [a, b].map(|v| v.map(|x| x * s)),
                    focus,
                }
            }
        }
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
    shape: Shape,
}

#[derive(Clone, Copy)]
enum Shape {
    Linear,
    Radial,
    /// The focus and `1 - |focus|²`.
    Focal(P, f32),
}

/// Points evaluated at once: loops over fixed-size arrays compile to SIMD.
const LANES: usize = 8;

/// The x and y coordinates of up to `LANES` points.
type Lane = [[f32; LANES]; 2];

impl Param {
    fn new(g: Geometry) -> Self {
        match g {
            Geometry::Linear { from, to } => {
                let d = [to[0] - from[0], to[1] - from[1]];
                let inv = 1.0 / (d[0] * d[0] + d[1] * d[1]).max(1e-12);
                Self {
                    origin: from,
                    rows: [[d[0] * inv, d[1] * inv], [0.0; 2]],
                    shape: Shape::Linear,
                }
            }
            Geometry::Radial {
                center,
                axes: [a, b],
                focus,
            } => {
                let det = a[0] * b[1] - a[1] * b[0];
                // A degenerate ellipse puts every pixel at its center.
                let inv = if det.abs() < 1e-12 { 0.0 } else { 1.0 / det };
                Self {
                    origin: center,
                    rows: [[b[1] * inv, -b[0] * inv], [-a[1] * inv, a[0] * inv]],
                    shape: if focus == [0.0; 2] {
                        Shape::Radial
                    } else {
                        Shape::Focal(focus, 1.0 - (focus[0] * focus[0] + focus[1] * focus[1]))
                    },
                }
            }
        }
    }

    fn at(&self, p: P) -> f32 {
        let q = [p[0] - self.origin[0], p[1] - self.origin[1]];
        let u = q[0] * self.rows[0][0] + q[1] * self.rows[0][1];
        let v = || q[0] * self.rows[1][0] + q[1] * self.rows[1][1];
        match self.shape {
            Shape::Linear => u,
            // Pixel-scale coordinates cannot overflow, so no `hypot` library call is needed.
            Shape::Radial => {
                let v = v();
                (u * u + v * v).sqrt()
            }
            // The larger root of |a + t f| = t, with `a` the offset from the focus.
            Shape::Focal(f, k) => {
                let a = [u - f[0], v() - f[1]];
                let af = a[0] * f[0] + a[1] * f[1];
                (af + (af * af + k * (a[0] * a[0] + a[1] * a[1])).max(0.0).sqrt()) / k
            }
        }
    }

    /// Writes the parameter of every lane's points to `ts`, which may end inside the last
    /// lane, and returns the lowest and highest.
    fn fill(&self, lanes: &[Lane], ts: &mut [f32]) -> (f32, f32) {
        let mut lo = [f32::INFINITY; LANES];
        let mut hi = [f32::NEG_INFINITY; LANES];
        for ([x, y], out) in lanes.iter().zip(ts.chunks_mut(LANES)) {
            let t: [f32; LANES] = std::array::from_fn(|i| self.at([x[i], y[i]]));
            for i in 0..LANES {
                // Like `f32::min` and `max`, these skip NaN, but they compile to one instruction.
                lo[i] = if t[i] < lo[i] { t[i] } else { lo[i] };
                hi[i] = if t[i] > hi[i] { t[i] } else { hi[i] };
            }
            match <&mut [f32; LANES]>::try_from(&mut *out) {
                Ok(out) => *out = t,
                Err(_) => out.copy_from_slice(&t[..out.len()]),
            }
        }
        (
            lo.into_iter().fold(f32::INFINITY, f32::min),
            hi.into_iter().fold(f32::NEG_INFINITY, f32::max),
        )
    }

    /// The parameter of each of `pts`, with the lowest and highest.
    fn all(&self, pts: &Points) -> (Vec<f32>, (f32, f32)) {
        let mut ts = vec![0f32; pts.len()];
        let range = self.fill(&pts.lanes, &mut ts);
        (ts, range)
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
    /// Color at a parameter, padded beyond the end stops as SVG does. Offsets read as SVG and
    /// Canvas render them: clamped to 0..=1 and to at least the offset before.
    pub fn color_at_t(&self, t: f32) -> [f32; 3] {
        let s = &self.stops;
        let mut lo = s[0].offset.clamp(0.0, 1.0);
        if t <= lo {
            return s[0].color;
        }
        for pair in s.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let hi = b.offset.max(lo).min(1.0);
            if t <= hi {
                let f = if hi > lo { (t - lo) / (hi - lo) } else { 1.0 };
                return [0, 1, 2].map(|k| a.color[k] + (b.color[k] - a.color[k]) * f);
            }
            lo = hi;
        }
        s[s.len() - 1].color
    }

    /// Whether every offset is finite, within 0..=1 and no lower than the one before, so SVG
    /// and Canvas render the stops as written.
    pub fn offsets_valid(&self) -> bool {
        let mut lo = 0.0;
        self.stops.iter().all(|s| {
            let ok = s.offset.is_finite() && (lo..=1.0).contains(&s.offset);
            lo = s.offset;
            ok
        })
    }

    pub fn color_at(&self, p: P) -> [f32; 3] {
        self.color_at_t(self.geometry.t(p))
    }

    fn shader(&self) -> Shader {
        let mut lo = self.stops[0].offset.clamp(0.0, 1.0);
        let start = lo;
        let mut ramps = Vec::with_capacity(self.stops.len() - 1);
        for pair in self.stops.windows(2) {
            let (a, b) = (pair[0].color, pair[1].color);
            let hi = pair[1].offset.max(lo).min(1.0);
            if hi > lo {
                ramps.push(Ramp {
                    lo,
                    hi,
                    from: a,
                    step: [0, 1, 2].map(|k| b[k] - a[k]),
                });
            }
            lo = hi;
        }
        Shader {
            param: Param::new(self.geometry),
            start,
            ends: [self.stops[0].color, self.stops[self.stops.len() - 1].color],
            ramps,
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

/// `Gradient::color_at` for many points, with the geometry's divisions and each pair of stops'
/// color step done once.
struct Shader {
    param: Param,
    /// The first stop's offset, and the colors before it and past the last stop.
    start: f32,
    ends: [[f32; 3]; 2],
    ramps: Vec<Ramp>,
}

/// The blend between two stops at different offsets.
struct Ramp {
    lo: f32,
    hi: f32,
    from: [f32; 3],
    step: [f32; 3],
}

impl Shader {
    fn at_t(&self, t: f32) -> [f32; 3] {
        if t <= self.start {
            return self.ends[0];
        }
        match self.ramps.iter().find(|r| t <= r.hi) {
            Some(r) => {
                let f = (t - r.lo) / (r.hi - r.lo);
                [0, 1, 2].map(|k| r.from[k] + r.step[k] * f)
            }
            None => self.ends[1],
        }
    }

    fn at(&self, p: P) -> [f32; 3] {
        self.at_t(self.param.at(p))
    }

    /// Squared error of each of `pts` under the gradient, before its weight.
    fn errors<'a>(&'a self, pts: &'a Points) -> impl Iterator<Item = f64> + 'a {
        let (ts, _) = self.param.all(pts);
        pts.iter().zip(ts).map(|(s, t)| sq_dist(s.c, self.at_t(t)))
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
/// The cut of the flat error above the grain that a merge only tuning explains must make, as
/// tuning searches for a geometry that beats the bands.
const TUNED_RATIO: f64 = 0.2;
/// Fits one linked group may spend on splitting before its remaining parts stay flat, scaling
/// up to `GROUP_FITS_MAX` for large linked components.
const GROUP_FITS: usize = 24;
const GROUP_FITS_MAX: usize = 96;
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
/// Small highlights in Photo Ultra can carry real shading. With fewer samples,
/// require a stronger gain over a flat fill and limit the number of fitted stops.
const FINE_AREA: u32 = 16;
const FINE_GAIN: f64 = 24.0;
/// With enough pixels, subtle shading in Photo Ultra can be visible below
/// the usual span threshold. Keep the same relative improvement over grain.
const SHADE_GAIN: f64 = 2.0;
const SHADE_SPAN: f32 = 0.02;
/// Minimum perceptual span of an accepted gradient's stops.
const MIN_SPAN: f32 = 0.05;
/// Geometry tuning. A fit whose error stays `TUNE_MIN` per unit weight (sRGB², summed) above
/// the noise floor tunes its best linear and radial geometries on at most `TUNE_SAMPLES` of its
/// points, scored by the error of a step profile over bins `TUNE_BIN` wide, within a budget of
/// evaluations per search; a focus also starts from circles fit to `CIRCLE_SLICES` color
/// slices. Pairs and single regions with fewer than `TUNE_AREA` pixels skip it, as does a
/// single region whose fit misses its upgrade ratio by more than `TUNE_NEAR` times.
const TUNE_MIN: f64 = 1.5;
const TUNE_NEAR: f64 = 1.3;
const TUNE_SAMPLES: usize = 512;
const TUNE_BIN: usize = 2;
const CIRCLE_SLICES: usize = 8;
const TUNE_AREA: usize = 256;
const ANGLE_EVALS: usize = 12;
const CENTER_EVALS: usize = 18;
const SHAPE_EVALS: usize = 14;
const FOCUS_EVALS: usize = 20;
/// A tuned radial's semi-axes stay within `MAX_RADIUS` times its pixels' bounding diagonal
/// (larger ones only mimic a linear ramp) and within `MAX_ASPECT` of each other. Its focus
/// stays within `MAX_FOCUS` of the center, in unit ellipse coordinates.
const MAX_RADIUS: f32 = 4.0;
const MAX_ASPECT: f64 = 20.0;
const MAX_FOCUS: f32 = 0.9;
/// A richer geometry replaces a simpler one only when it cuts the error to `RADIAL_RATIO`
/// (concentric over linear) or `FOCAL_RATIO` (focal over either) and by `PREFER_GAIN` per
/// unit weight.
const RADIAL_RATIO: f64 = 0.85;
const FOCAL_RATIO: f64 = 0.8;
const PREFER_GAIN: f64 = 1.5;

/// Pixel indices of each region, as offsets into one flat list.
struct Members {
    start: Vec<u32>,
    pixels: Vec<u32>,
}

impl Members {
    fn new(seg: &Segmentation) -> Self {
        let n = seg.regions.len();
        let mut start = vec![0u32; n + 1];
        for (r, reg) in seg.regions.iter().enumerate() {
            start[r + 1] = start[r] + reg.area;
        }
        let mut fill = start.clone();
        let mut pixels = vec![0u32; start[n] as usize];
        for (i, &r) in seg.region.iter().enumerate() {
            if r != NONE {
                pixels[fill[r as usize] as usize] = i as u32;
                fill[r as usize] += 1;
            }
        }
        debug_assert!(fill[..n] == start[1..], "areas count the region's pixels");
        Self { start, pixels }
    }

    fn of(&self, r: u32) -> &[u32] {
        &self.pixels[self.start[r as usize] as usize..self.start[r as usize + 1] as usize]
    }
}

/// Source pixels a fit runs over, the region of each pixel, its depth inside that region's crisp
/// rim, and the fit weights of each depth.
struct Samples<'a> {
    w: usize,
    rgb: &'a [[u8; 3]],
    region: &'a [u32],
    depth: &'a [u8],
    weights: &'a Weights,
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
        let i = i as usize;
        self.weights.rows[self.region[i] as usize][self.depth[i] as usize]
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
    fine_shading: bool,
) -> Vec<Option<Gradient>> {
    let crisp = crisp_cracks(seg, source);
    let rims = Rims::new(seg, &crisp);
    let weights = rims.weights(seg, &CRUST);
    let sm = Samples {
        w: seg.width,
        rgb: &source.rgb,
        region: &seg.region,
        depth: &rims.depth,
        weights: &weights,
    };
    let members = Members::new(seg);
    let ctx = Ctx::new(&members, &sm, seg, palette);

    // Stage 1: soft borders whose two sides share one gradient link up; linked groups merge.
    let candidates = soft_links(seg, palette, filtered, &crisp);
    let link = |(a, b): (u32, u32), t: &[Tally]| {
        let both = t[0] + t[1];
        (a, b, ((both.fit - both.flat) / both.n) as f32)
    };
    // A failed pair big enough to matter keeps its samples and fit for a retry.
    type Retry = Box<(Gathered, Untuned)>;
    let checked: Vec<Result<Link, Option<Retry>>> = par::map_range(candidates.len(), |k| {
        let (a, b, _) = candidates[k];
        let pair = [a.min(b), a.max(b)];
        let g = ctx.gather(&pair, PAIR_SAMPLES);
        let Some(untuned) = fit_with(&g.px, &g.pts, &sm, &pair, PAIR_TOP, PAIR_STOPS) else {
            return Err(None);
        };
        let t = g.tally(&untuned.fit.gradient);
        if explains(&g, &untuned.fit, &t, PAIR_RATIO) {
            Ok(link((a, b), &t))
        } else {
            Err((g.px.len() >= TUNE_AREA).then(|| Box::new((g, untuned))))
        }
    });
    let mut links: Vec<Link> = checked
        .iter()
        .filter_map(|c| c.as_ref().ok().copied())
        .collect();
    // A curved ramp can fail on the untuned geometries, so failed pairs retry with tuning, unless
    // passing links already join their sides. Tuning finds some geometry that beats nearly any
    // pair by a ratio, so a tuned link must pass the stricter `tuned_explains`.
    let mut uf: Vec<u32> = (0..seg.regions.len() as u32).collect();
    for l in &links {
        let (ra, rb) = (find(&mut uf, l.0), find(&mut uf, l.1));
        uf[ra.max(rb) as usize] = ra.min(rb);
    }
    let retries: Vec<(Link, &Gathered, &Untuned)> = candidates
        .iter()
        .zip(&checked)
        .filter_map(|(&c, r)| match r {
            Err(Some(retry)) if find(&mut uf, c.0) != find(&mut uf, c.1) => {
                Some((c, &retry.0, &retry.1))
            }
            _ => None,
        })
        .collect();
    links.extend(
        par::map_range(retries.len(), |k| {
            let ((a, b, _), g, untuned) = retries[k];
            // The untuned fit already failed a looser test.
            let f = untuned.retuned(g)?;
            let t = g.tally(&f.gradient);
            tuned_explains(g, &f, &t).then(|| link((a, b), &t))
        })
        .into_iter()
        .flatten(),
    );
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
    // One group can outweigh all the others together, so it must not start last.
    let size = |g: usize| {
        groups[g]
            .0
            .iter()
            .map(|&r| members.of(r).len())
            .sum::<usize>()
    };
    let settled: Vec<Vec<(Vec<u32>, Gradient)>> = par::map_largest_first(groups.len(), size, |g| {
        let (regions, links) = &groups[g];
        let mut out = Vec::new();
        let mut budget = regions.len().clamp(GROUP_FITS, GROUP_FITS_MAX);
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
    let mut settled: Vec<(Vec<u32>, Gradient)> = settled.into_iter().flatten().collect();
    settled.sort_by_key(|(group, _)| std::cmp::Reverse(ctx.mass(group)));
    for (group, gradient) in settled {
        // Groups settle in parallel, so two may take the same unlinked region; the heaviest
        // keeps it, so a body's gradient outranks a small highlight's.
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

    // Stage 2: upgrades of the regions no group took, which the merge below only renumbers.
    let min_area = if fine_shading { FINE_AREA } else { SINGLE_AREA };
    let weights = rims.weights(seg, &SINGLE_CRUST);
    let sm = Samples {
        weights: &weights,
        ..sm
    };
    let ctx = Ctx { sm: &sm, ..ctx };
    let upgrades: Vec<Option<Gradient>> = par::map_range(seg.regions.len(), |r| {
        if claimed[r] || seg.regions[r].area < min_area {
            return None;
        }
        let mut g = ctx.gather(&[r as u32], SAMPLES);
        // A rim's blend can pull the palette color off a flat interior, which recolor fixes
        // without a gradient: the region's own mean color bounds its flat error too.
        g.flat = g.flat.min(g.pts.scatter());
        let area = seg.regions[r].area;
        let (gain, stops, span) = if area < SINGLE_AREA {
            (FINE_GAIN, COMPACT_STOPS, MIN_SPAN)
        } else if fine_shading {
            (SHADE_GAIN, MAX_STOPS, SHADE_SPAN)
        } else {
            (SINGLE_GAIN, MAX_STOPS, MIN_SPAN)
        };
        // Too little error above the grain for any gradient to gain enough.
        if g.flat - g.floor.min(g.flat) < gain * g.n {
            return None;
        }
        let untuned = fit_with(&g.px, &g.pts, &sm, &[r as u32], FIT_TOP, stops)?;
        let first = if area as usize >= TUNE_AREA {
            untuned.tuned_near(&g, SINGLE_RATIO)
        } else {
            untuned.fit
        };
        (g.beats(first.sse, SINGLE_RATIO)
            && g.flat - first.sse >= gain * g.n
            && first.gradient.span() >= span)
            .then_some(first.gradient)
    });
    let fills = fills
        .into_iter()
        .zip(upgrades)
        .map(|(a, b)| a.or(b))
        .collect();
    merge(seg, &owner, fills)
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

/// Rings tracked inside a region's crisp rim.
const RINGS: usize = SINGLE_CRUST.len();

/// How deep each pixel lies inside its region's crisp rim: 0 on a crisp crack to another region,
/// one more per step inward, up to `RINGS` for everything deeper.
struct Rims {
    depth: Vec<u8>,
    /// Pixels at each depth under `RINGS`, per region.
    count: Vec<[u32; RINGS]>,
}

/// Fit weights for one choice of crust, per region.
struct Weights {
    /// Weight at each depth.
    rows: Vec<[f32; RINGS + 1]>,
    /// Depths that count as crust: none for a region whose weights were lifted.
    crust: Vec<u8>,
    /// Total weight.
    mass: Vec<f64>,
}

impl Rims {
    fn new(seg: &Segmentation, crisp: &[u8]) -> Self {
        let (w, h) = (seg.width, seg.height);
        let mut depth = vec![RINGS as u8; w * h];
        let rows: Vec<Vec<u32>> = par::map_range(h, |y| {
            let mut out = Vec::new();
            for i in y * w..(y + 1) * w {
                // Flags sit on the pixel left of or above their crack.
                let flags = crisp[i]
                    | if i > y * w { crisp[i - 1] & 1 } else { 0 }
                    | if y > 0 { crisp[i - w] & 2 } else { 0 };
                if flags != 0 && seg.region[i] != NONE {
                    out.push(i as u32);
                }
            }
            out
        });
        let mut count = vec![[0u32; RINGS]; seg.regions.len()];
        let mut frontier = rows.concat();
        for &i in &frontier {
            depth[i as usize] = 0;
            count[seg.region[i as usize] as usize][0] += 1;
        }
        let mut next = Vec::new();
        for d in 1..RINGS as u8 {
            next.clear();
            for &i in &frontier {
                let i = i as usize;
                let r = seg.region[i];
                let x = i % w;
                let mut push = |j: usize| {
                    if depth[j] == RINGS as u8 && seg.region[j] == r {
                        depth[j] = d;
                        count[r as usize][d as usize] += 1;
                        next.push(j as u32);
                    }
                };
                if x + 1 < w {
                    push(i + 1);
                }
                if x > 0 {
                    push(i - 1);
                }
                if i + w < w * h {
                    push(i + w);
                }
                if i >= w {
                    push(i - w);
                }
            }
            std::mem::swap(&mut frontier, &mut next);
        }
        Self { depth, count }
    }

    /// Weights of `crust[d]` at depth `d` and 1 deeper. A region whose mean weight is under
    /// `MIN_INTERIOR` lifts its weights toward 1, all the way for a region that is all rim.
    fn weights(&self, seg: &Segmentation, crust: &[f32]) -> Weights {
        let n = seg.regions.len();
        let mut out = Weights {
            rows: Vec::with_capacity(n),
            crust: Vec::with_capacity(n),
            mass: Vec::with_capacity(n),
        };
        for (reg, count) in seg.regions.iter().zip(&self.count) {
            // The total shortfall of a row of weights from 1 per pixel.
            let deficit = |row: &[f32]| -> f64 {
                row.iter()
                    .zip(count)
                    .map(|(&w, &n)| n as f64 * (1.0 - w as f64))
                    .sum()
            };
            let n = reg.area.max(1) as f64;
            let mean = ((n - deficit(crust)) / n) as f32;
            let lift = (1.0 - mean / MIN_INTERIOR).max(0.0);
            let mut row = [1f32; RINGS + 1];
            for (w, &base) in row.iter_mut().zip(crust) {
                *w = base + (1.0 - base) * lift;
            }
            out.mass.push(reg.area as f64 - deficit(&row[..RINGS]));
            out.crust
                .push(if lift == 0.0 { crust.len() as u8 } else { 0 });
            out.rows.push(row);
        }
        out
    }
}

/// What group fits share: region pixels, source colors and weights, and each region's flat
/// paint.
struct Ctx<'a> {
    members: &'a Members,
    sm: &'a Samples<'a>,
    paint: Vec<[f32; 3]>,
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
    ) -> Self {
        let paint: Vec<[f32; 3]> = seg
            .regions
            .iter()
            .map(|r| palette[r.label as usize].map(f32::from))
            .collect();
        Self {
            members,
            sm,
            paint,
            loose: Vec::new(),
            free: Vec::new(),
        }
    }

    /// Total pixel weight of a set of regions.
    fn mass(&self, regions: &[u32]) -> u64 {
        let mass = &self.sm.weights.mass;
        regions.iter().map(|&r| mass[r as usize] as u64).sum()
    }

    /// Evenly spread sample pixels of the sorted `regions`, with their points and everything
    /// fits compare against that no gradient changes.
    fn gather(&self, regions: &[u32], cap: usize) -> Gathered {
        let total: usize = regions.iter().map(|&r| self.members.of(r).len()).sum();
        let stride = total.div_ceil(cap).max(1);
        let mut px = Vec::with_capacity(total / stride + regions.len());
        let mut pts = Vec::with_capacity(px.capacity());
        let mut parts = Vec::with_capacity(regions.len());
        let (mut flat, mut n) = (0f64, 0f64);
        let mut noise = [0f64; 2];
        let sm = self.sm;
        for &r in regions {
            let paint = self.paint[r as usize];
            let (row, crust) = (&sm.weights.rows[r as usize], sm.weights.crust[r as usize]);
            let mut t = Tally::default();
            let mut grain = [0f64; 2];
            // Pixels ascend, so stepping down the rows saves dividing for each one.
            let w = sm.w as u32;
            let own = self.members.of(r);
            let mut y = own.first().map_or(0, |&i| i / w);
            for &i in own.iter().step_by(stride) {
                while i >= (y + 1) * w {
                    y += 1;
                }
                let x = i - y * w;
                let depth = sm.depth[i as usize];
                let s = Pt {
                    p: [x as f32 + 0.5, y as f32 + 0.5],
                    c: sm.color(i),
                    w: row[depth as usize],
                };
                let wt = s.w as f64;
                let miss = wt * sq_dist(s.c, paint);
                n += wt;
                flat += miss;
                t.n += wt;
                t.flat += miss;
                if depth < crust {
                    t.crust += miss;
                }
                // Half the squared step to the right neighbor in the same region: the per-pixel
                // noise variance for uncorrelated grain.
                if x + 1 < w && sm.region[i as usize + 1] == r {
                    let d = wt * (0.5 * sq_dist(s.c, sm.color(i + 1)));
                    noise[0] += d;
                    noise[1] += wt;
                    grain[0] += d;
                    grain[1] += wt;
                }
                px.push(i);
                pts.push(s);
            }
            // Means per unit weight, scaled to the region's whole weight.
            let mass = sm.weights.mass[r as usize];
            let scale = mass / t.n.max(1e-9);
            parts.push(Part {
                end: px.len(),
                scale,
                flat: Tally {
                    n: mass,
                    flat: t.flat * scale,
                    fit: 0.0,
                    floor: grain[0] / grain[1].max(1e-9) * mass,
                    crust: t.crust * scale,
                },
            });
        }
        let floor = noise[0] / noise[1].max(1e-9) * n;
        Gathered {
            px,
            pts: Points::new(pts),
            parts,
            flat,
            floor,
            n,
        }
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

/// Sample pixels of a region set, their points and regions, their weighted squared error as
/// flat fills, the noise floor (the squared error any smooth fill leaves, from differences
/// between neighboring pixels), and their total weight.
struct Gathered {
    px: Vec<u32>,
    pts: Points,
    parts: Vec<Part>,
    flat: f64,
    floor: f64,
    n: f64,
}

/// One region's samples in a `Gathered`, which run up to `end`: its tally as a flat fill, and
/// the scale from its samples to its whole weight.
struct Part {
    end: usize,
    scale: f64,
    flat: Tally,
}

impl Gathered {
    /// Per region: its weight, flat error and error under `gradient`.
    fn tally(&self, gradient: &Gradient) -> Vec<Tally> {
        let shade = gradient.shader();
        let mut errors = self.pts.iter().zip(shade.errors(&self.pts));
        let mut start = 0;
        self.parts
            .iter()
            .map(|part| {
                let n = part.end - std::mem::replace(&mut start, part.end);
                let mut fit = 0f64;
                for (s, e) in errors.by_ref().take(n) {
                    fit += s.w as f64 * e;
                }
                Tally {
                    fit: fit * part.scale,
                    ..part.flat
                }
            })
            .collect()
    }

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
    g.relaxed(f.sse, ratio) || within_budget(t)
}

/// `explains` for a fit that needed tuning, which finds some geometry beating nearly any set
/// of bands by a modest ratio: it must fit every member within budget, or cut the flat error
/// above the grain by the much stricter `TUNED_RATIO` and leave at most `EXPLAINED` per unit
/// weight.
fn tuned_explains(g: &Gathered, f: &Fit, t: &[Tally]) -> bool {
    within_budget(t) || (g.beats(f.sse, TUNED_RATIO) && f.sse - g.floor <= EXPLAINED * g.n)
}

/// The budget half of `explains`.
fn within_budget(t: &[Tally]) -> bool {
    let sum = t.iter().fold(Tally::default(), |s, &v| s + v);
    sum.fit <= sum.flat
        && t.iter()
            .all(|t| t.n > 0.0 && (t.fit - t.floor - t.crust) / t.n <= MERGE_BUDGET)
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
        let whole = core == regions;
        let gathered;
        let g = if whole {
            &all
        } else {
            gathered = ctx.gather(&core, SAMPLES);
            &gathered
        };
        let Some(u) = fit(&g.px, &g.pts, ctx.sm, &core) else {
            break;
        };
        let t = g.tally(&u.fit.gradient);
        let plain = explains(g, &u.fit, &t, GROUP_RATIO);
        // Refining a group already explained chases noise where the grain drowns its signal.
        let retuned = if plain && g.flat - g.floor < GRAIN_SIGNAL * g.floor {
            None
        } else {
            u.retuned(g)
        };
        let (f, t) = match retuned {
            Some(f) => {
                let t = g.tally(&f.gradient);
                (f, t)
            }
            None => (u.fit, t),
        };
        // Outliers caught in a few members would tilt the fit that judges every member.
        let steady = robust(&f, &g.pts);
        // As with pairs, a group explained only once tuned must pass `tuned_explains`.
        if explains(g, &f, &t, GROUP_RATIO) && (plain || tuned_explains(g, &f, &t)) {
            let (mut f, err) = match steady {
                Some(f) => {
                    let err = g.tally(&f.gradient);
                    (f, err)
                }
                None => (f, t),
            };
            if let Some((pruned, pf)) = prune(&core, &err, &regions, &links, ctx) {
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
            let children: Vec<(Vec<u32>, Vec<Link>)> =
                components(&regions, &links, |r| usize::from(left[index(r)]))
                    .into_iter()
                    .filter(|(rs, _)| rs.len() >= 2 && rs.iter().all(|&r| left[index(r)]))
                    .collect();
            settle_children(children, ctx, budget, taken, out);
            return;
        }
        // The last pass has no next core to pick.
        if pass + 1 == CORE_PASSES {
            break;
        }
        // Each member's error under this fit against its own flat band, over the whole group,
        // above its noise floor.
        let err = match steady {
            None if whole => t,
            steady => all.tally(&steady.unwrap_or(f).gradient),
        };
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
    if tree.is_empty() {
        return;
    }
    // `spanning_tree` builds in ascending cost order, so `pop()` removes the costliest edge.
    // Keep cutting when a cut only peels a single leaf off a large group; refitting N-1 regions
    // repeats nearly the same failed fit until the budget runs out.
    let mut halves = loop {
        tree.pop();
        let parts = components(&regions, &tree, |_| 0);
        let nontrivial = parts.iter().filter(|(rs, _)| rs.len() >= 2).count();
        let largest = parts.iter().map(|(rs, _)| rs.len()).max().unwrap_or(0);
        if tree.is_empty()
            || nontrivial >= 2
            || regions.len() < 4
            || largest * 4 <= regions.len() * 3
        {
            break parts;
        }
    };
    halves.sort_by_key(|(rs, _)| std::cmp::Reverse(ctx.mass(rs)));
    let mut side = vec![0usize; regions.len()];
    for (k, (rs, _)) in halves.iter().enumerate() {
        for &r in rs {
            side[index(r)] = k;
        }
    }
    let children: Vec<(Vec<u32>, Vec<Link>)> = components(&regions, &links, |r| side[index(r)])
        .into_iter()
        .filter(|(rs, _)| rs.len() >= 2)
        .collect();
    settle_children(children, ctx, budget, taken, out);
}

/// Settles independent child groups largest-first, giving each a proportional share of the
/// remaining fit budget so one branch cannot starve another; unused budget returns to the pool.
fn settle_children(
    mut children: Vec<(Vec<u32>, Vec<Link>)>,
    ctx: &Ctx,
    budget: &mut usize,
    taken: &mut Vec<u32>,
    out: &mut Vec<(Vec<u32>, Gradient)>,
) {
    children.sort_by_key(|(rs, _)| std::cmp::Reverse(ctx.mass(rs)));
    let mut rem_n: usize = children.iter().map(|(rs, _)| rs.len()).sum();
    for (rs, ls) in children {
        if *budget == 0 {
            break;
        }
        let n = rs.len();
        let share = ((*budget * n).div_ceil(rem_n.max(1))).clamp(1, *budget);
        rem_n = rem_n.saturating_sub(n);
        *budget -= share;
        let mut child_budget = share;
        settle(rs, ls, ctx, &mut child_budget, taken, out);
        *budget += child_budget;
    }
}

/// A passing core without the members its gradient clearly misses (a faint wisp a noisy group
/// swept up), refit, when what remains still passes. `err` holds the members' tallies.
fn prune(
    core: &[u32],
    err: &[Tally],
    regions: &[u32],
    links: &[Link],
    ctx: &Ctx,
) -> Option<(Vec<u32>, Fit)> {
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
    let refit = fit(&g.px, &g.pts, ctx.sm, &next)?.tuned(&g);

    explains(&g, &refit, &g.tally(&refit.gradient), GROUP_RATIO).then(|| {
        let steady = robust(&refit, &g.pts);
        (next, steady.unwrap_or(refit))
    })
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
        // A core widens by bands and pads; a heavier neighbor is another body, which a small
        // highlight must not swallow.
        if ctx.mass(&[next]) > ctx.mass(core) {
            rejected.push(next);
            continue;
        }
        let own = ctx.members.of(next);
        let (mut near, mut flat) = (0f64, 0f64);
        let shade = f.gradient.shader();
        for &i in own.iter().step_by(own.len().div_ceil(SCREEN_SAMPLES)) {
            let (w, c) = (ctx.sm.weight(i) as f64, ctx.sm.color(i));
            near += w * sq_dist(c, shade.at(ctx.sm.pos(i)));
            flat += w * sq_dist(c, ctx.paint[next as usize]).max(EXPLAINED);
        }
        if near > SCREEN * flat {
            rejected.push(next);
            continue;
        }
        let mut union = core.clone();
        union.insert(union.partition_point(|&r| r < next), next);
        let g = ctx.gather(&union, SAMPLES);
        // The geometry re-tuned on the union, when its stops fit the union better.
        let kept = restop(f.gradient.geometry, &g.pts);
        let tuned = restop(retuned(f.gradient.geometry, &g.pts), &g.pts);
        let joined = match (kept, tuned) {
            (Some(k), Some(t)) => Some(if t.sse < k.sse { t } else { k }),
            (k, t) => k.or(t),
        };
        let Some(joined) = joined else {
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
        let (core_now, _) = side(&g.tally(&f.gradient));
        let (core_after, own_after) = side(&g.tally(&joined.gradient));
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

/// The points of a fit, with their coordinates and weighted colors laid out for SIMD.
struct Points {
    pts: Vec<Pt>,
    /// Coordinates, the last point repeated to fill the last lane.
    lanes: Vec<Lane>,
    /// Weighted color and weight of each point.
    mass: Vec<[f64; 4]>,
    /// Σ of `mass`.
    total: [f64; 4],
    /// Weighted sum of squared color channels: the part of every stop solve's error that does
    /// not depend on the geometry.
    cc: f64,
}

impl Points {
    fn new(pts: Vec<Pt>) -> Self {
        let lane = |pts: &[Pt]| {
            let at = |i: usize| pts[i.min(pts.len() - 1)].p;
            [0, 1].map(|k| std::array::from_fn(|i| at(i)[k]))
        };
        let mass: Vec<[f64; 4]> = pts
            .iter()
            .map(|s| {
                let w = s.w as f64;
                [w * s.c[0] as f64, w * s.c[1] as f64, w * s.c[2] as f64, w]
            })
            .collect();
        let mut total = [0f64; 4];
        let mut cc = 0f64;
        for (m, s) in mass.iter().zip(&pts) {
            for (total, m) in total.iter_mut().zip(m) {
                *total += m;
            }
            for (m, &c) in m.iter().zip(&s.c) {
                cc += m * c as f64;
            }
        }
        Self {
            lanes: pts.chunks(LANES).map(lane).collect(),
            mass,
            total,
            cc,
            pts,
        }
    }

    /// Weighted squared error about the weighted mean color.
    fn scatter(&self) -> f64 {
        let [r, g, b, n] = self.total;
        self.cc - (r * r + g * g + b * b) / n.max(1e-9)
    }
}

impl std::ops::Deref for Points {
    type Target = [Pt];
    fn deref(&self) -> &[Pt] {
        &self.pts
    }
}

/// Best linear or radial gradient through the pixels `px` (with their points) of the sorted
/// `regions`, before any geometry tuning. Its error is weighted by the points' weights.
fn fit(px: &[u32], pts: &Points, sm: &Samples, regions: &[u32]) -> Option<Untuned> {
    fit_with(px, pts, sm, regions, FIT_TOP, MAX_STOPS)
}

fn fit_with(
    px: &[u32],
    pts: &Points,
    sm: &Samples,
    regions: &[u32],
    top: usize,
    max_stops: usize,
) -> Option<Untuned> {
    if px.len() < 8 {
        return None;
    }
    let mut cands: Vec<Geometry> = linear_axis(pts).into_iter().collect();
    let around = radial_axes(pts);
    let mut spots: Vec<P> = Vec::with_capacity(2);
    for g in &around {
        if let Geometry::Radial { center, .. } = *g
            && !spots.contains(&center)
        {
            spots.push(center);
        }
    }
    cands.extend(around);
    cands.extend(radial_from_slopes(px, sm, regions, pts));
    // Two-stop fits rank the geometries; the best `top` get the full stop search.
    let big = pts.len() >= 4096;
    let mut ranked: Vec<(f64, Spread)> = each(big, cands.len(), |k| {
        let spread = Spread::new(cands[k], pts)?;
        Some((spread.line_sse(pts)?, spread))
    })
    .into_iter()
    .flatten()
    .collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    let fit = each(big, ranked.len().min(top), |k| {
        ranked[k].1.binned(pts, None).stops(max_stops)
    })
    .into_iter()
    .flatten()
    .min_by(|a, b| a.sse.total_cmp(&b.sse))?;
    // The fit's own geometry seeds its kind; the best-ranked candidate seeds the other.
    let seed = |radial: bool| {
        std::iter::once(fit.gradient.geometry)
            .chain(ranked.iter().map(|(_, s)| s.geometry))
            .find(|g| matches!(g, Geometry::Radial { .. }) == radial)
    };
    Some(Untuned {
        seeds: [seed(false), seed(true)],
        spots,
        fit,
        max_stops,
    })
}

/// A fit over the untuned candidate geometries, with the best linear and radial among them
/// to seed tuning, the brightest and darkest spots to seed a focus, and its stop cap.
struct Untuned {
    fit: Fit,
    seeds: [Option<Geometry>; 2],
    spots: Vec<P>,
    max_stops: usize,
}

impl Untuned {
    /// The fit, tuned when it comes near cutting `g`'s flat error by `ratio`: tuning refines a
    /// gradient that explains its pixels, but cannot rescue one far from it.
    fn tuned_near(self, g: &Gathered, ratio: f64) -> Fit {
        if g.relaxed(self.fit.sse, (TUNE_NEAR * ratio).min(1.0)) {
            self.tuned(g)
        } else {
            self.fit
        }
    }

    /// The fit, tuned when that does better.
    fn tuned(self, g: &Gathered) -> Fit {
        self.retuned(g).unwrap_or(self.fit)
    }

    /// The fit over `g`'s samples with its geometry tuned, when it misses them by `TUNE_MIN`
    /// per unit weight above the noise floor and tuning does better. Both seeds tune on an even subsample, and the
    /// simplest geometry no richer one clearly beats there wins: linear, then concentric, then
    /// focal. It replaces the fit only when its full stop search does better.
    fn retuned(&self, g: &Gathered) -> Option<Fit> {
        let Self {
            fit: best,
            seeds: [linear, radial],
            spots,
            max_stops,
        } = self;
        if best.sse - g.floor < TUNE_MIN * g.n {
            return None;
        }
        let (pts, floor) = (&g.pts, g.floor / g.n);
        let tuner = Tuner::new(pts);
        let error = |g: Geometry| {
            let e = tuner.score(g);
            e.is_finite().then_some((g, e))
        };
        // Best geometry and its profile error per kind: linear, concentric, focal.
        let mut pool: [Option<(Geometry, f64)>; 3] = [None; 3];
        let offer = |pool: &mut [Option<(Geometry, f64)>; 3], c: Option<(Geometry, f64)>| {
            if let Some(c) = c {
                let slot = &mut pool[kind(c.0)];
                if slot.is_none_or(|s| c.1 < s.1) {
                    *slot = Some(c);
                }
            }
        };
        offer(&mut pool, error(best.gradient.geometry));
        if let Some(g) = *linear {
            offer(&mut pool, error(spanned(tuner.angle(g), pts)));
        }
        // Seeds are untuned candidates, all concentric.
        if let Some(g) = *radial {
            offer(&mut pool, error(spanned(tuner.ellipse(g), pts)));
        }
        // A focus only pays off on a concentric fit that still misses well above the grain
        // and at least rivals the linear one.
        if let Some((g, e)) = pool[1]
            && e - floor * tuner.n >= TUNE_MIN * tuner.n
            && pool[0].is_none_or(|l| e <= l.1)
        {
            let mut starts = vec![g];
            starts.extend(at_spots(g, spots));
            starts.extend(tuner.circles());
            let focal = tuner.focus(&starts).map(|g| spanned(g, pts));
            offer(&mut pool, focal.and_then(error));
        }
        let clearly = |rich: f64, simple: f64, ratio: f64| {
            rich <= ratio * simple && simple - rich >= PREFER_GAIN * tuner.n
        };
        let mut pick = pool[0];

        for (c, ratio) in [(pool[1], RADIAL_RATIO), (pool[2], FOCAL_RATIO)] {
            if let Some(c) = c
                && pick.is_none_or(|p| clearly(c.1, p.1, ratio))
            {
                pick = Some(c);
            }
        }
        let (g, _) = pick.filter(|(g, _)| *g != best.gradient.geometry)?;
        profile(g, pts, *max_stops, None).filter(|f| f.sse < best.sse)
    }
}

/// Linear, concentric or focal: the index of a geometry's kind, simplest first.
fn kind(g: Geometry) -> usize {
    match g {
        Geometry::Linear { .. } => 0,
        Geometry::Radial { focus, .. } => 1 + usize::from(focus != [0.0; 2]),
    }
}

/// `g` stretched so `pts` run up to `t = 1`, and for a linear axis start at `t = 0`.
fn spanned(g: Geometry, pts: &Points) -> Geometry {
    let (lo, hi) = t_range(g, pts);
    match g {
        Geometry::Linear { from, to } => {
            let at = |t: f32| [0, 1].map(|k| from[k] + (to[k] - from[k]) * t);
            Geometry::Linear {
                from: at(lo),
                to: at(hi.max(lo + 1e-3)),
            }
        }
        Geometry::Radial { .. } => g.scaled(hi.max(1e-3)),
    }
}

/// Lowest and highest parameter of `pts` along `g`.
fn t_range(g: Geometry, pts: &Points) -> (f32, f32) {
    Param::new(g).all(pts).1
}

/// Geometry search over an even subsample of a fit's points, scored by the color spread
/// within narrow `t` bins, which stays smooth in the geometry where a free stop search jumps.
struct Tuner {
    pts: Points,
    n: f64,
    /// Longest semi-axis a radial may take, and the first step of a center search.
    reach: f32,
    step: f64,
}

impl Tuner {
    fn new(all: &[Pt]) -> Self {
        let pts: Vec<Pt> = all
            .iter()
            .step_by(all.len().div_ceil(TUNE_SAMPLES).max(1))
            .copied()
            .collect();
        let (lo, hi) = pts.iter().fold(
            ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]),
            |(lo, hi), s| {
                (
                    [0, 1].map(|k| lo[k].min(s.p[k])),
                    [0, 1].map(|k| hi[k].max(s.p[k])),
                )
            },
        );
        let diag = (hi[0] - lo[0]).hypot(hi[1] - lo[1]).max(1.0);
        let pts = Points::new(pts);
        Self {
            reach: MAX_RADIUS * diag,
            step: f64::from(diag) / 10.0,
            n: pts.total[3],
            pts,
        }
    }

    /// Profile error along `g`, spanned or not, or `INFINITY` when `g` spans nothing.
    fn score(&self, g: Geometry) -> f64 {
        self.score_within(g, 0.0)
    }

    /// `score`, or `INFINITY` once spanning `g`, whose longest semi-axis is `longest`, would
    /// stretch that axis past `reach`.
    fn score_within(&self, g: Geometry, longest: f32) -> f64 {
        let mut ts = [0f32; TUNE_SAMPLES];
        let ts = &mut ts[..self.pts.len()];
        let (lo, hi) = Param::new(g).fill(&self.pts.lanes, ts);
        if !spreads(lo, hi) {
            return f64::INFINITY;
        }
        let (lo, range) = stop_span(g, lo, hi, false);
        if (lo + range) * longest > self.reach {
            return f64::INFINITY;
        }
        normalize(ts, lo, range);
        self.error(ts)
    }

    /// Profile error over the points' normalized parameters `us`.
    fn error(&self, us: &[f32]) -> f64 {
        // Geometry tuning scores constant colors per interval. Skip the higher
        // moments and full prefix table needed for piecewise-linear stop fits.
        const COUNT: usize = BINS / TUNE_BIN;
        let mut at = [0u32; TUNE_SAMPLES];
        bin_all(us, COUNT, &mut at);
        let mut bins = [[0.0; 4]; COUNT];
        for (m, &i) in self.pts.mass.iter().zip(&at) {
            let b = &mut bins[(i as usize).min(COUNT - 1)];
            for k in 0..4 {
                b[k] += m[k];
            }
        }
        let explained: f64 = bins
            .iter()
            .filter(|b| b[3] > 0.0)
            .map(|b| (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]) / b[3])
            .sum();
        (self.pts.cc - explained).max(0.0)
    }

    /// `score` of a radial, or `INFINITY` once spanning it would stretch a semi-axis past
    /// `reach`: there it only mimics a linear ramp.
    fn radial(&self, g: Geometry) -> f64 {
        let Geometry::Radial { axes: [a, b], .. } = g else {
            return f64::INFINITY;
        };
        self.score_within(g, a[0].hypot(a[1]).max(b[0].hypot(b[1])))
    }

    /// The linear axis from the seed's start, turned to the best angle; unspanned.
    fn angle(&self, seed: Geometry) -> Geometry {
        let Geometry::Linear { from, to } = seed else {
            return seed;
        };
        let at = |th: f64| Geometry::Linear {
            from,
            to: [from[0] + th.cos() as f32, from[1] + th.sin() as f32],
        };
        let th0 = f64::from(to[1] - from[1]).atan2(f64::from(to[0] - from[0]));
        let ([th], _) = nelder_mead(|[th]| self.score(at(th)), [th0], [0.15], ANGLE_EVALS);
        at(th)
    }

    /// The seed's ellipse made concentric, moved and then reshaped to the best center, aspect
    /// and tilt; unspanned.
    fn ellipse(&self, seed: Geometry) -> Geometry {
        let Geometry::Radial {
            center,
            axes: [a, b],
            ..
        } = seed
        else {
            return seed;
        };
        let (la, lb) = (f64::from(a[0].hypot(a[1])), f64::from(b[0].hypot(b[1])));
        if la < 1e-6 || lb < 1e-6 {
            return seed;
        }
        // x = [cx, cy, ln(|b| / |a|), angle of a]. `b` turns a quarter from `a` either way.
        let turn = (a[0] * b[1] - a[1] * b[0]).signum() as f64;
        let at = |[cx, cy, aspect, th]: [f64; 4]| {
            let (s, c) = th.sin_cos();
            let lb = la * aspect.exp();
            Geometry::Radial {
                center: [cx as f32, cy as f32],
                axes: [
                    [(c * la) as f32, (s * la) as f32],
                    [(-s * lb * turn) as f32, (c * lb * turn) as f32],
                ],
                focus: [0.0; 2],
            }
        };
        let err = |x: [f64; 4]| {
            if x[2].abs() > MAX_ASPECT.ln() {
                return f64::INFINITY;
            }
            self.radial(at(x))
        };
        let x0 = [
            center[0] as f64,
            center[1] as f64,
            (lb / la).ln(),
            f64::from(a[1]).atan2(f64::from(a[0])),
        ];
        let ([cx, cy], _) = nelder_mead(
            |[cx, cy]| err([cx, cy, x0[2], x0[3]]),
            [x0[0], x0[1]],
            [self.step; 2],
            CENTER_EVALS,
        );
        let ([aspect, th], e) = nelder_mead(
            |[aspect, th]| err([cx, cy, aspect, th]),
            [x0[2], x0[3]],
            [0.2, 0.3],
            SHAPE_EVALS,
        );
        if e.is_finite() {
            at([cx, cy, aspect, th])
        } else {
            seed
        }
    }

    /// The best focal radial from the best-profiling of `starts`, searched over its focal
    /// point `f` and drift `v`: in the start's axis coordinates the level set of radius `r` is
    /// the circle about `f + r v`, so `x = [f, v]` spans the focal radials of that shape,
    /// concentric at `v = 0`. Unspanned; a geometry's `focus` is `-v` with its center at
    /// `f + v`.
    fn focus(&self, starts: &[Geometry]) -> Option<Geometry> {
        let (start, _) = starts
            .iter()
            .map(|&g| (g, self.radial(g)))
            .filter(|(_, e)| e.is_finite())
            .min_by(|a, b| a.1.total_cmp(&b.1))?;
        let Geometry::Radial {
            center,
            axes: [a, b],
            focus,
        } = start
        else {
            return None;
        };
        let at = |[fx, fy, vx, vy]: [f64; 4]| {
            let v = [vx as f32, vy as f32];
            Geometry::Radial {
                center: [0, 1].map(|k| [fx, fy][k] as f32 + v[0] * a[k] + v[1] * b[k]),
                axes: [a, b],
                focus: [-v[0], -v[1]],
            }
        };
        let err = |x: [f64; 4]| {
            if x[2].hypot(x[3]) > f64::from(MAX_FOCUS) {
                return f64::INFINITY;
            }
            self.radial(at(x))
        };
        let f = [0, 1].map(|k| (center[k] + focus[0] * a[k] + focus[1] * b[k]) as f64);
        let x0 = [f[0], f[1], -focus[0] as f64, -focus[1] as f64];
        let (x, _) = nelder_mead(err, x0, [self.step, self.step, 0.3, 0.3], FOCUS_EVALS);
        Some(at(x))
    }

    /// Focal circles read off the color field: the points split into `CIRCLE_SLICES` runs of
    /// their color along its principal axis, each run gets an algebraic circle fit, and the
    /// fitted centers drift linearly with radius as a focal radial's level sets do. `None`
    /// when too few runs make circles.
    fn circles(&self) -> Option<Geometry> {
        let pts = &self.pts;
        let axis = color_axis(pts);
        let value = |s: &Pt| (0..3).map(|k| axis[k] * s.c[k] as f64).sum::<f64>();
        let mut order: Vec<(f64, usize)> = pts.iter().map(value).zip(0..).collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Positions relative to the first point keep the moments well conditioned.
        let origin = pts[0].p.map(f64::from);
        let mut rings: Vec<Ring> = Vec::with_capacity(CIRCLE_SLICES);
        for run in order.chunks(pts.len().div_ceil(CIRCLE_SLICES)) {
            // Kasa: x² + y² + D x + E y + F = 0 by least squares.
            let mut m = [[0f64; 4]; 3];
            let mut n = 0.0;
            for &(_, i) in run {
                let s = &pts[i];
                let (x, y, w) = (
                    s.p[0] as f64 - origin[0],
                    s.p[1] as f64 - origin[1],
                    s.w as f64,
                );
                let z = x * x + y * y;
                for (row, a) in m.iter_mut().zip([x, y, 1.0]) {
                    for (cell, b) in row.iter_mut().zip([x, y, 1.0, -z]) {
                        *cell += w * a * b;
                    }
                }
                n += w;
            }
            let Some([d, e, f]) = solve3(m) else {
                continue;
            };
            let c = [-0.5 * d, -0.5 * e];
            let r2 = c[0] * c[0] + c[1] * c[1] - f;
            if r2 > 1.0 && r2.sqrt() <= f64::from(self.reach) {
                rings.push(Ring {
                    w: n,
                    c: [origin[0] + c[0], origin[1] + c[1]],
                    r: r2.sqrt(),
                });
            }
        }
        if rings.len() < 3 {
            return None;
        }
        // Weighted line through (radius, center): center = f + radius * v.
        let total: f64 = rings.iter().map(|r| r.w).sum();
        let mean = |g: &dyn Fn(&Ring) -> f64| rings.iter().map(|r| r.w * g(r)).sum::<f64>() / total;
        let (mr, mx, my) = (mean(&|r| r.r), mean(&|r| r.c[0]), mean(&|r| r.c[1]));
        let var = mean(&|r| (r.r - mr).powi(2));
        if var < 1e-6 {
            return None;
        }
        let mut v = [
            mean(&|r| (r.r - mr) * (r.c[0] - mx)) / var,
            mean(&|r| (r.r - mr) * (r.c[1] - my)) / var,
        ];
        let len = v[0].hypot(v[1]);
        let cap = f64::from(MAX_FOCUS) * 0.95;
        if len > cap {
            v = v.map(|x| x * cap / len);
        }
        let f = [mx - v[0] * mr, my - v[1] * mr];
        let radius = rings.iter().map(|r| r.r).fold(0f64, f64::max);
        Some(Geometry::Radial {
            center: [0, 1].map(|k| (f[k] + v[k] * radius) as f32),
            axes: [[radius as f32, 0.0], [0.0, radius as f32]],
            focus: v.map(|x| -x as f32),
        })
    }
}

/// A circle fit to one color slice of a focal estimate: its total weight, center and radius.
struct Ring {
    w: f64,
    c: [f64; 2],
    r: f64,
}

/// The seed radial's shape with its focus on each of `spots`, pulled inside the cap.
fn at_spots(seed: Geometry, spots: &[P]) -> impl Iterator<Item = Geometry> + '_ {
    let param = Param::new(seed);
    spots.iter().filter_map(move |&s| {
        let Geometry::Radial { center, axes, .. } = seed else {
            return None;
        };
        let q = [s[0] - center[0], s[1] - center[1]];
        let f = param.rows.map(|r| r[0] * q[0] + r[1] * q[1]);
        let (len, cap) = (f[0].hypot(f[1]), 0.95 * MAX_FOCUS);
        Some(Geometry::Radial {
            center,
            axes,
            focus: if len > cap {
                f.map(|x| x * cap / len)
            } else {
                f
            },
        })
    })
}

/// Solution of the 3×3 system whose rows are `[a, b, c | rhs]`, by Cramer's rule; `None`
/// when singular.
fn solve3(m: [[f64; 4]; 3]) -> Option<[f64; 3]> {
    let det = |c: [usize; 3]| {
        let e = |r: usize, k: usize| m[r][c[k]];
        e(0, 0) * (e(1, 1) * e(2, 2) - e(1, 2) * e(2, 1))
            - e(0, 1) * (e(1, 0) * e(2, 2) - e(1, 2) * e(2, 0))
            + e(0, 2) * (e(1, 0) * e(2, 1) - e(1, 1) * e(2, 0))
    };
    let d = det([0, 1, 2]);
    let scale = m
        .iter()
        .flat_map(|r| &r[..3])
        .fold(0f64, |a, &v| a.max(v.abs()));
    if d.abs() <= 1e-12 * scale.powi(3) {
        return None;
    }
    Some([det([3, 1, 2]) / d, det([0, 3, 2]) / d, det([0, 1, 3]) / d])
}

/// `g` retuned to a widened set of points: a linear axis's angle, a concentric radial's
/// center and shape, or a focal one's focal point and drift. Kept only when it profiles better
/// than `g` there.
fn retuned(g: Geometry, pts: &Points) -> Geometry {
    let tuner = Tuner::new(pts);
    let tuned = match g {
        Geometry::Linear { .. } => tuner.angle(g),
        Geometry::Radial { focus, .. } if focus == [0.0; 2] => tuner.ellipse(g),
        Geometry::Radial { .. } => tuner.focus(&[g]).unwrap_or(g),
    };
    if tuner.score(tuned) < tuner.score(g) {
        tuned
    } else {
        g
    }
}

/// Nelder–Mead minimum of `f` from `x0`, its first simplex stepping `step` along each axis,
/// within about `evals` evaluations: the best point and its value.
fn nelder_mead<const D: usize>(
    f: impl Fn([f64; D]) -> f64,
    x0: [f64; D],
    step: [f64; D],
    evals: usize,
) -> ([f64; D], f64) {
    let mut s: Vec<([f64; D], f64)> = (0..=D)
        .map(|i| {
            let mut x = x0;
            if i > 0 {
                x[i - 1] += step[i - 1];
            }
            (x, f(x))
        })
        .collect();
    let mut used = D + 1;
    while used < evals {
        s.sort_by(|a, b| a.1.total_cmp(&b.1));
        let worst = s[D];
        let mut c = [0f64; D];
        for (x, _) in &s[..D] {
            for j in 0..D {
                c[j] += x[j] / D as f64;
            }
        }
        // The point `a` of the way from the centroid to the worst vertex.
        let along = |a: f64| std::array::from_fn(|j| c[j] + a * (worst.0[j] - c[j]));
        let r = along(-1.0);
        let fr = f(r);
        used += 1;
        if fr < s[0].1 {
            let e = along(-2.0);
            let fe = f(e);
            used += 1;
            s[D] = if fe < fr { (e, fe) } else { (r, fr) };
        } else if fr < s[D - 1].1 {
            s[D] = (r, fr);
        } else {
            let k = along(0.5);
            let fk = f(k);
            used += 1;
            if fk < worst.1 {
                s[D] = (k, fk);
            } else {
                // Shrink toward the best vertex.
                let b = s[0].0;
                for v in &mut s[1..] {
                    v.0 = std::array::from_fn(|j| b[j] + 0.5 * (v.0[j] - b[j]));
                    v.1 = f(v.0);
                }
                used += D;
            }
        }
    }
    s.into_iter()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("simplex")
}

/// Maps `0..n` across threads for big fits; small ones run inside parallel callers.
fn each<T: Send>(big: bool, n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    if big {
        par::map_range(n, f)
    } else {
        (0..n).map(f).collect()
    }
}

/// Robust stops along a known geometry, stretched so all of `pts` fall in `t` 0..=1 (the range
/// SVG stop offsets cover).
fn restop(geometry: Geometry, pts: &Points) -> Option<Fit> {
    let (lo, hi) = t_range(geometry, pts);
    let geometry = match geometry {
        Geometry::Linear { from, to } => {
            let at = |t: f32| [0, 1].map(|k| from[k] + (to[k] - from[k]) * t);
            Geometry::Linear {
                from: at(lo),
                to: at(hi),
            }
        }
        Geometry::Radial { .. } => geometry.scaled(hi.max(1.0)),
    };
    let f = profile(geometry, pts, MAX_STOPS, None)?;
    Some(robust(&f, pts).unwrap_or(f))
}

/// Huber reweighting of a fit's stops: pixels far off it (a neighbor's halo or highlight caught
/// in a member) lose weight, so they cannot claim a stop the bulk of the pixels needs. The
/// returned error stays the squared error over every pixel at its own weight. `None` when the
/// outliers are too few to matter.
fn robust(best: &Fit, pts: &Points) -> Option<Fit> {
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
        return None;
    }
    let wts: Vec<f32> = shade
        .errors(pts)
        .map(|e| (limit / e as f32).sqrt().min(1.0))
        .collect();
    let f = profile(best.gradient.geometry, pts, MAX_STOPS, Some(&wts))?;
    let shade = f.gradient.shader();
    let sse = pts
        .iter()
        .zip(shade.errors(pts))
        .map(|(s, e)| s.w as f64 * e)
        .sum();
    Some(Fit {
        sse,
        gradient: f.gradient,
    })
}

/// Linear axis along the principal direction of the weighted least-squares color slope.
fn linear_axis(pts: &Points) -> Option<Geometry> {
    let [r, g, b, n] = pts.total;
    let (mut mx, mut my) = (0f64, 0f64);
    for &Pt { p, w, .. } in pts.iter() {
        mx += w as f64 * p[0] as f64;
        my += w as f64 * p[1] as f64;
    }
    if n <= 0.0 {
        return None;
    }
    mx /= n;
    my /= n;
    let mc = [r, g, b].map(|v| v / n);
    let (mut sxx, mut sxy, mut syy) = (0f64, 0f64, 0f64);
    let (mut sxc, mut syc) = ([0f64; 3], [0f64; 3]);
    for &Pt { p, c, w } in pts.iter() {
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
    let (mut lo, mut hi) = ([f64::INFINITY; LANES], [f64::NEG_INFINITY; LANES]);
    for [x, y] in &pts.lanes {
        for i in 0..LANES {
            let t = (x[i] as f64 - mx) * d[0] + (y[i] as f64 - my) * d[1];
            lo[i] = if t < lo[i] { t } else { lo[i] };
            hi[i] = if t > hi[i] { t } else { hi[i] };
        }
    }
    let lo = lo.into_iter().fold(f64::INFINITY, f64::min);
    let hi = hi.into_iter().fold(f64::NEG_INFINITY, f64::max);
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
fn radial_axes(all: &Points) -> Vec<Geometry> {
    let inner = |s: &&Pt| s.w >= RING_WEIGHT;
    let count = all.iter().filter(inner).count();
    let interior: Vec<Pt>;
    let pts: &[Pt] = if count == all.len() || count < 16 {
        all
    } else {
        interior = all.iter().filter(inner).copied().collect();
        &interior
    };
    // Non-negative floats order like their bit patterns, and integers select faster.
    let lumas: Vec<u32> = pts
        .iter()
        .map(|s| (0.299 * s.c[0] + 0.587 * s.c[1] + 0.114 * s.c[2]).to_bits())
        .collect();
    let k = (pts.len() / 50).max(1);
    let mut sorted = lumas.clone();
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
        for (s, _) in pts.iter().zip(&d2).filter(|&(_, &d)| d <= limit) {
            let (x, y) = (s.p[0] as f64 - origin[0], s.p[1] as f64 - origin[1]);
            for (m, v) in m.iter_mut().zip([1.0, x, y, x * x, x * y, y * y]) {
                *m += v;
            }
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
fn radial_from_slopes(px: &[u32], sm: &Samples, regions: &[u32], pts: &Points) -> Vec<Geometry> {
    let axis = color_axis(pts);
    let w = sm.w;
    let value = |i: usize| {
        let c = sm.rgb[i];
        axis[0] * c[0] as f64 + axis[1] * c[1] as f64 + axis[2] * c[2] as f64
    };
    // Interior slopes only: a neighbor across a region border would read the edge instead.
    let mut slopes: Vec<Slopes> = Vec::new();
    let mut found = 0;
    // Neighbor reads scatter across the image; a few hundred slopes pin the center well.
    for &i in px.iter().step_by(px.len().div_ceil(SLOPE_SAMPLES)) {
        // 32-bit division, as in `Samples::pos`.
        let (x, y) = (i % w as u32, i / w as u32);
        let i = i as usize;
        if x == 0 || x as usize + 1 == w || y == 0 || i + w >= sm.rgb.len() {
            continue;
        }
        // Most neighbors share the pixel's own region.
        let own = sm.region[i];
        let inside = |r: u32| r == own || regions.binary_search(&r).is_ok();
        let near = [i + 1, i - 1, i + w, i - w];
        if !near.iter().all(|&j| inside(sm.region[j])) {
            continue;
        }
        let [right, left, down, up] = near.map(value);
        let g = [0.5 * (right - left), 0.5 * (down - up)];
        let len2 = g[0] * g[0] + g[1] * g[1];
        if len2 > 0.25 * 0.25 {
            let (w, at) = (sm.weight(i as u32) as f64, found % Slopes::LEN);
            if at == 0 {
                slopes.push(Slopes::default());
            }
            let s = &mut slopes[found / Slopes::LEN];
            (s.x[at], s.y[at]) = (x as f64 + 0.5, y as f64 + 0.5);
            (s.gx[at], s.gy[at]) = (g[0], g[1]);
            (s.len[at], s.wt[at]) = (len2.sqrt(), w * w);
            found += 1;
        }
    }
    if found < 16 {
        return Vec::new();
    }
    let mut shape = [1.0, 0.0, 1.0];
    let mut center = None;
    for _ in 0..3 {
        // Lines through p along A⁻¹g (the direction of p - c), weighted by slope strength.
        let inv = inverse_sym(shape);
        let [m0, m1, m2, r0, r1] = sum_slopes(&slopes, |x, y, gx, gy, len, wt| {
            let d = [inv[0] * gx + inv[1] * gy, inv[1] * gx + inv[2] * gy];
            // The line's normal is perp(d) / |d|; its square folds into one weight, unrooted.
            let k = len * wt / (d[0] * d[0] + d[1] * d[1]).max(1e-24);
            let n = [-d[1], d[0]];
            let np = n[0] * x + n[1] * y;
            let (kx, ky) = (k * n[0], k * n[1]);
            [kx * n[0], kx * n[1], ky * n[1], kx * np, ky * np]
        });
        let (m, rhs) = ([m0, m1, m2], [r0, r1]);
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
        let [n00, n01, n02, n11, n12, n22] = sum_slopes(&slopes, |x, y, gx, gy, len, wt| {
            let q = [x - c[0], y - c[1]];
            // Each row is normalized by |q| |g|; its square scales the outer product, unrooted.
            let s2 = (q[0] * q[0] + q[1] * q[1]) * (len * len);
            let k = if s2 < 1e-18 { 0.0 } else { wt / s2 };
            let r = [q[0] * gy, q[1] * gy - q[0] * gx, -q[1] * gx];
            let kr = r.map(|v| k * v);
            [
                kr[0] * r[0],
                kr[0] * r[1],
                kr[0] * r[2],
                kr[1] * r[1],
                kr[1] * r[2],
                kr[2] * r[2],
            ]
        });
        let mut n3 = [[n00, n01, n02], [0.0, n11, n12], [0.0, 0.0, n22]];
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

/// A few color slopes side by side, padded with zero weights: position, slope, slope length, and
/// the pixel's weight squared, as slopes beside a rim read its anti-aliasing.
#[derive(Clone, Copy, Default)]
struct Slopes {
    x: [f64; Self::LEN],
    y: [f64; Self::LEN],
    gx: [f64; Self::LEN],
    gy: [f64; Self::LEN],
    len: [f64; Self::LEN],
    wt: [f64; Self::LEN],
}

impl Slopes {
    const LEN: usize = 4;
}

/// Sums the `N` terms `f(x, y, gx, gy, len, wt)` of every slope.
fn sum_slopes<const N: usize>(
    slopes: &[Slopes],
    f: impl Fn(f64, f64, f64, f64, f64, f64) -> [f64; N],
) -> [f64; N] {
    let mut sum = [0f64; N];
    for s in slopes {
        let mut terms = [[0f64; Slopes::LEN]; N];
        for i in 0..Slopes::LEN {
            let t = f(s.x[i], s.y[i], s.gx[i], s.gy[i], s.len[i], s.wt[i]);
            for (row, v) in terms.iter_mut().zip(t) {
                row[i] = v;
            }
        }
        for (sum, row) in sum.iter_mut().zip(&terms) {
            for v in row {
                *sum += v;
            }
        }
    }
    sum
}

/// Fills the lower triangle of a symmetric matrix from its upper one.
fn mirror(m: &mut [[f64; 3]; 3]) {
    m[1][0] = m[0][1];
    m[2][0] = m[0][2];
    m[2][1] = m[1][2];
}

/// Principal axis of the pixels' weighted colors (unit length).
fn color_axis(pts: &Points) -> [f64; 3] {
    let [r, g, b, n] = pts.total;
    let mean = [r, g, b].map(|v| v / n.max(1e-9));
    let mut cov = [[0f64; 3]; 3];
    for &Pt { c, w, .. } in pts.iter() {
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
fn radials(c: [f64; 2], [a, b, cc]: [f64; 3], pts: &Points) -> Vec<Geometry> {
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
    let (mut e2, mut r2) = ([0f64; LANES], [0f64; LANES]);
    for [x, y] in &pts.lanes {
        for i in 0..LANES {
            let q = [x[i] as f64 - c[0], y[i] as f64 - c[1]];
            let u = q[0] * w1[0] + q[1] * w1[1];
            let v = q[0] * w2[0] + q[1] * w2[1];
            let (e, r) = (u * u + v * v, q[0] * q[0] + q[1] * q[1]);
            e2[i] = if e > e2[i] { e } else { e2[i] };
            r2[i] = if r > r2[i] { r } else { r2[i] };
        }
    }
    let [e2, r2] = [e2, r2].map(|v| v.into_iter().fold(0f64, f64::max));
    let center = [c[0] as f32, c[1] as f32];
    let radial = |(v1, s1, s2): ([f64; 2], f64, f64), dmax: f64| {
        let v2 = [-v1[1], v1[0]];
        let axis = |v: [f64; 2], s: f64| [(v[0] * s * dmax) as f32, (v[1] * s * dmax) as f32];
        Geometry::Radial {
            center,
            axes: [axis(v1, s1), axis(v2, s2)],
            focus: [0.0; 2],
        }
    };
    let (e, r) = (e2.sqrt(), r2.sqrt());
    let mut out = Vec::with_capacity(2);
    out.extend(ellipse.filter(|_| e >= 1e-6).map(|el| radial(el, e)));
    out.extend((r >= 1e-6).then(|| radial(circle, r)));
    out
}

/// Weighted moments of some pixels over the normalized parameter `u`. Color sums carry the plain
/// weight as a fourth channel, so all four add up at once.
#[derive(Clone, Copy, Default)]
struct Moments {
    /// Σc and Σ1.
    c: [f64; 4],
    /// Σuc and Σu.
    uc: [f64; 4],
    /// Σu².
    uu: f64,
}

impl Moments {
    /// Adds a pixel's weighted color and weight `c` at `u`.
    fn add(&mut self, c: [f64; 4], u: f64) {
        for (sum, c) in self.c.iter_mut().zip(&c) {
            *sum += c;
        }
        self.add_slope(c, u);
    }

    /// The part of `add` that depends on `u`.
    fn add_slope(&mut self, c: [f64; 4], u: f64) {
        for (sum, c) in self.uc.iter_mut().zip(&c) {
            *sum += c * u;
        }
        self.uu += c[3] * u * u;
    }

    fn n(&self) -> f64 {
        self.c[3]
    }
}

impl std::ops::Add for Moments {
    type Output = Moments;
    fn add(self, o: Moments) -> Moments {
        Moments {
            c: std::array::from_fn(|k| self.c[k] + o.c[k]),
            uc: std::array::from_fn(|k| self.uc[k] + o.uc[k]),
            uu: self.uu + o.uu,
        }
    }
}

impl std::ops::Sub for Moments {
    type Output = Moments;
    fn sub(self, o: Moments) -> Moments {
        Moments {
            c: std::array::from_fn(|k| self.c[k] - o.c[k]),
            uc: std::array::from_fn(|k| self.uc[k] - o.uc[k]),
            uu: self.uu - o.uu,
        }
    }
}

/// Fits piecewise-linear stops along `g` over the pixels' parameter range, choosing 2 up to
/// `max_stops` stops, with optional extra per-pixel weights on top of the points' own. The
/// error is the weighted one.
fn profile(g: Geometry, pts: &Points, max_stops: usize, wts: Option<&[f32]>) -> Option<Fit> {
    Spread::new(g, pts)?.binned(pts, wts).stops(max_stops)
}

/// Ridge that keeps empty spans of a stop solve continuous, for a total pixel weight `n`.
fn ridge(n: f64) -> f64 {
    1e-6 * n + 1e-9
}

/// Whether parameters over `lo..=hi` spread enough to fit stops along.
fn spreads(lo: f32, hi: f32) -> bool {
    hi - lo > 1e-4
}

/// The start and length of the span a fit's stops cover, for pixels whose parameters along `g`
/// run over `lo..=hi`. A `spanned` linear axis already runs over its pixels, so its stops cover
/// exactly 0..1.
fn stop_span(g: Geometry, lo: f32, hi: f32, spanned: bool) -> (f32, f32) {
    // Radial parameters start where the data does, but never below the center.
    let lo = match g {
        Geometry::Radial { .. } => lo.max(0.0),
        Geometry::Linear { .. } if spanned => 0.0,
        Geometry::Linear { .. } => lo,
    };
    (lo, hi.max(lo + 1e-4) - lo)
}

/// Maps parameters over `lo..lo + range` to 0..=1, clamped.
fn normalize(ts: &mut [f32], lo: f32, range: f32) {
    let scale = 1.0 / range;
    for t in ts {
        *t = ((*t - lo) * scale).clamp(0.0, 1.0);
    }
}

/// Each pixel's parameter along a geometry, normalized to `u` in 0..=1 over the span
/// `lo..lo + range` its stops cover.
struct Spread {
    geometry: Geometry,
    us: Vec<f32>,
    lo: f32,
    range: f32,
}

impl Spread {
    /// Over `g`'s parameters as fit stops use them.
    fn new(g: Geometry, pts: &Points) -> Option<Self> {
        let (mut us, (mut lo, mut hi)) = Param::new(g).all(pts);
        if !spreads(lo, hi) {
            return None;
        }
        let mut geometry = g;
        // Renderers clamp stop offsets to 1, so stops end there: a geometry whose pixels run
        // past it stretches until they stop at `t = 1`.
        if hi > 1.0 {
            geometry = g.scaled(hi);
            for t in &mut us {
                *t /= hi;
            }
            (lo, hi) = (lo / hi, 1.0);
        }
        let (lo, range) = stop_span(geometry, lo, hi, true);
        normalize(&mut us, lo, range);
        Some(Self {
            geometry,
            us,
            lo,
            range,
        })
    }

    /// Error of the best two-stop (straight) fit, from the pixels' totals alone: geometries
    /// are ranked by it before the best get bins and the full stop search.
    fn line_sse(&self, pts: &Points) -> Option<f64> {
        let mut sum = Moments {
            c: pts.total,
            ..Moments::default()
        };
        for (&c, &u) in pts.mass.iter().zip(&self.us) {
            sum.add_slope(c, u as f64);
        }
        let sse = Solve::new(pts.cc)
            .span(&Piece::new(sum, 0, BINS, ridge(sum.n())))
            .sse()?;
        Some(sse.max(0.0))
    }

    /// Bins `pts`, with optional extra weights on top of their own.
    fn binned(&self, pts: &Points, wts: Option<&[f32]>) -> Binned {
        let mut at = vec![0u32; self.us.len()];
        bin_all(&self.us, BINS, &mut at);
        let mut bins = [Moments::default(); BINS];
        let mut total_cc = pts.cc;
        let mut add = |c: [f64; 4], u: f32, i: u32| {
            bins[(i as usize).min(BINS - 1)].add(c, u as f64);
        };
        match wts {
            Some(wts) => {
                total_cc = 0.0;
                for (((s, &w), &u), &i) in pts.iter().zip(wts).zip(&self.us).zip(&at) {
                    let (c, own) = (s.c.map(f64::from), s.w as f64 * w as f64);
                    for c in c {
                        total_cc += own * c * c;
                    }
                    let w = (s.w * w) as f64;
                    add([w * c[0], w * c[1], w * c[2], w], u, i);
                }
            }
            None => {
                for ((&c, &u), &i) in pts.mass.iter().zip(&self.us).zip(&at) {
                    add(c, u, i);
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
            ridge: ridge(prefix[BINS].n()),
        }
    }
}

/// Writes which of `count` even bins each of the normalized `us` falls in. 1 lands one past the
/// last, for the caller to clamp.
fn bin_all(us: &[f32], count: usize, out: &mut [u32]) {
    // Adding 2²³ leaves the rounded integer in the low bits of a float. Unlike a cast, whose
    // range checks keep it scalar, this compiles to SIMD.
    const SHIFT: f32 = (1 << 23) as f32;
    for (out, &u) in out.iter_mut().zip(us) {
        let x = u * count as f32;
        let sum = x + SHIFT;
        let rounded = sum.to_bits() - SHIFT.to_bits();
        *out = rounded - u32::from(sum - SHIFT > x);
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
    fn piece(&self, a: usize, b: usize) -> Piece {
        Piece::new(self.prefix[b] - self.prefix[a], a, b, self.ridge)
    }

    fn pieces<'a>(&'a self, knots: &'a [usize]) -> impl Iterator<Item = Piece> + 'a {
        knots.windows(2).map(|k| self.piece(k[0], k[1]))
    }

    /// Error of the best colors for stops at `knots`.
    #[cfg(test)]
    fn sse(&self, knots: &[usize]) -> Option<f64> {
        self.solve(knots).sse()
    }

    fn solve(&self, knots: &[usize]) -> Solve {
        self.pieces(knots)
            .fold(Solve::new(self.total_cc), |s, p| s.span(&p))
    }

    /// The knot to add between `knots[gap]` and the next that leaves the least error, when that
    /// is under `limit`. Only the two spans beside it change from one trial to the next.
    fn best_between(&self, knots: &[usize], gap: usize, limit: f64) -> Option<(usize, f64)> {
        let before = self.solve(&knots[..=gap]);
        let after: Vec<Piece> = self.pieces(&knots[gap + 1..]).collect();
        let (a, b) = (knots[gap], knots[gap + 1]);
        let (mut best, mut limit) = (None, limit);
        for k in a + 1..b {
            let trial = before.span(&self.piece(a, k)).span(&self.piece(k, b));
            let trial = after.iter().fold(trial, |s, p| s.span(p));
            if let Some(s) = trial.sse()
                && s < limit
            {
                (best, limit) = (Some((k, s)), s);
            }
        }
        best
    }

    /// Squared error about each bin's mean color, bins merged `width` at a time: the error of
    /// the best step profile, which follows any curve of color along the parameter.
    #[cfg(test)]
    fn steps(&self, width: usize) -> f64 {
        let explained: f64 = (0..BINS)
            .step_by(width)
            .map(|a| {
                let s = self.prefix[(a + width).min(BINS)] - self.prefix[a];
                if s.n() > 0.0 {
                    s.c[..3].iter().map(|c| c * c).sum::<f64>() / s.n()
                } else {
                    0.0
                }
            })
            .sum();
        (self.total_cc - explained).max(0.0)
    }

    /// Greedy knots: each added stop goes where it helps most, then earlier knots re-settle.
    /// The search compares errors alone; the chosen knots get their colors at the end.
    fn stops(&self, max_stops: usize) -> Option<Fit> {
        let mut best = self.solve(&[0, BINS]).sse()?;
        let mut best_knots = vec![0, BINS];
        while best_knots.len() < max_stops {
            let mut cand: Option<(usize, f64)> = None;
            for gap in 0..best_knots.len() - 1 {
                let limit = cand.map_or(f64::INFINITY, |c| c.1);
                cand = self.best_between(&best_knots, gap, limit).or(cand);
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
                let old = knots.remove(j);
                let better = self.best_between(&knots, j - 1, s);
                if let Some((_, t)) = better {
                    (s, moved) = (t, true);
                }
                knots.insert(j, better.map_or(old, |(k, _)| k));
            }
            let gain = if best_knots.len() >= COMPACT_STOPS {
                EXTRA_STOP_GAIN
            } else {
                STOP_GAIN
            };
            if s >= gain * best || best - s < STOP_MIN * self.prefix[BINS].n() {
                break;
            }
            best = s;
            best_knots = knots;
        }
        let colors = Normal::new(self.pieces(&best_knots)).colors()?;
        // The clamp only absorbs rounding: a stop spread already ends by `t = 1`.
        let stops = best_knots
            .iter()
            .zip(colors)
            .map(|(&k, color)| Stop {
                offset: (self.lo + self.range * k as f32 / BINS as f32).clamp(0.0, 1.0),
                color: color.map(|v| v.clamp(0.0, 255.0) as f32),
            })
            .collect();
        let gradient = Gradient {
            geometry: self.geometry,
            stops,
        };
        debug_assert!(gradient.offsets_valid(), "{:?}", gradient.stops);
        Some(Fit {
            gradient,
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

/// One span's share of the normal equations of least-squares stop colors for knots at bin
/// boundaries (hat basis): a symmetric tridiagonal matrix and one right-hand side per channel,
/// with a tiny smoothness ridge so empty spans stay continuous.
#[derive(Clone, Copy, Default)]
struct Piece {
    /// Diagonal terms and right-hand sides of the knots at its start and end.
    diag: [f64; 2],
    rhs: [[f64; 3]; 2],
    /// The entry coupling them.
    off: f64,
}

impl Piece {
    /// The span over bins `a..b`, whose moments are `s`.
    fn new(s: Moments, a: usize, b: usize, ridge: f64) -> Self {
        let k0 = a as f64 / BINS as f64;
        // Local coordinate v = (u - k0) / len: φ_j = 1 - v, φ_{j+1} = v.
        let inv = INV_SPAN[b - a];
        let (n, u) = (s.c[3], s.uc[3]);
        let sv = (u - n * k0) * inv;
        let svv = (s.uu - 2.0 * k0 * u + n * k0 * k0) * (inv * inv);
        let end = [0, 1, 2].map(|k| (s.uc[k] - k0 * s.c[k]) * inv);
        Self {
            diag: [n - 2.0 * sv + svv + ridge, svv + ridge],
            rhs: [[0, 1, 2].map(|k| s.c[k] - end[k]), end],
            off: sv - svv - ridge,
        }
    }
}

/// The error of the least-squares colors, span by span: `total_cc` less `rhsᵀ A⁻¹ rhs`. An LDLᵀ
/// factorization in continuants (`f[1] / f[0]` is the last pivot) leaves no chain of divisions,
/// and no colors are solved for.
#[derive(Clone, Copy)]
struct Solve {
    f: [f64; 2],
    /// Forward-substituted right-hand sides, scaled by the second-last continuant.
    z: [f64; 3],
    /// The last span's coupling, and its share of the knot it ends on.
    off: f64,
    diag: f64,
    rhs: [f64; 3],
    sse: f64,
    singular: bool,
}

impl Solve {
    fn new(total_cc: f64) -> Self {
        Self {
            f: [0.0, 1.0],
            z: [0.0; 3],
            off: 0.0,
            diag: 0.0,
            rhs: [0.0; 3],
            sse: total_cc,
            singular: false,
        }
    }

    /// Eliminates the knot the last span ends on, with the next span's share of it.
    fn knot(&mut self, diag: f64, rhs: [f64; 3]) {
        let [f0, f1] = self.f;
        let f2 = (self.diag + diag) * f1 - self.off * self.off * f0;
        self.z = [0, 1, 2].map(|k| (self.rhs[k] + rhs[k]) * f1 - self.off * self.z[k]);
        self.singular |= f2.abs() < 1e-12 * f1.abs();
        let z = self.z;
        self.sse -= (z[0] * z[0] + z[1] * z[1] + z[2] * z[2]) / (f1 * f2);
        self.f = [f1, f2];
    }

    fn span(mut self, p: &Piece) -> Self {
        self.knot(p.diag[0], p.rhs[0]);
        (self.off, self.diag, self.rhs) = (p.off, p.diag[1], p.rhs[1]);
        self
    }

    /// The error once every span is in; `None` for a singular system.
    fn sse(mut self) -> Option<f64> {
        self.knot(0.0, [0.0; 3]);
        (!self.singular).then_some(self.sse)
    }
}

/// The assembled normal equations, to solve for the colors themselves.
struct Normal {
    m: usize,
    diag: [f64; MAX_STOPS],
    off: [f64; MAX_STOPS],
    rhs: [[f64; 3]; MAX_STOPS],
}

impl Normal {
    fn new(pieces: impl Iterator<Item = Piece>) -> Self {
        let mut out = Self {
            m: 1,
            diag: [0.0; MAX_STOPS],
            off: [0.0; MAX_STOPS],
            rhs: [[0.0; 3]; MAX_STOPS],
        };
        for p in pieces {
            let j = out.m - 1;
            for (i, knot) in [j, j + 1].into_iter().enumerate() {
                out.diag[knot] += p.diag[i];
                for k in 0..3 {
                    out.rhs[knot][k] += p.rhs[i][k];
                }
            }
            out.off[j] += p.off;
            out.m += 1;
        }
        out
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

    fn points(px: &[u32], sm: &Samples) -> Points {
        let point = |&i: &u32| Pt {
            p: sm.pos(i),
            c: sm.color(i),
            w: sm.weight(i),
        };
        Points::new(px.iter().map(point).collect())
    }

    /// One region over a whole raster, with every pixel at full weight.
    struct Patch {
        region: Vec<u32>,
        depth: Vec<u8>,
        weights: Weights,
    }

    impl Patch {
        fn new(r: &Raster) -> Self {
            let n = r.rgb.len();
            Self {
                region: vec![0; n],
                depth: vec![RINGS as u8; n],
                weights: Weights {
                    rows: vec![[1.0; RINGS + 1]],
                    crust: vec![0],
                    mass: vec![n as f64],
                },
            }
        }

        fn samples<'a>(&'a self, r: &'a Raster) -> Samples<'a> {
            Samples {
                w: r.width,
                rgb: &r.rgb,
                region: &self.region,
                depth: &self.depth,
                weights: &self.weights,
            }
        }
    }

    fn fit_all(r: &Raster) -> Fit {
        let px: Vec<u32> = (0..(r.width * r.height) as u32).collect();
        let patch = Patch::new(r);
        let sm = patch.samples(r);
        fit(&px, &points(&px, &sm), &sm, &[0]).expect("fit").fit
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
        let fills = apply(&mut seg, &palette, &r, &r, false);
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
        let fills = apply(&mut seg, &palette, &r, &r, false);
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
        let fills = apply(&mut seg, &palette, &r, &r, false);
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
        let fills = apply(&mut seg, &palette, &r, &r, false);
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
            parts: Vec::new(),
            px: Vec::new(),
            pts: Points::new(Vec::new()),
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
        let patch = Patch::new(&r);
        let sm = patch.samples(&r);
        let pts = points(&px, &sm);
        let plain = fit(&px, &pts, &sm, &[0]).expect("fit").fit;
        let ramp_error = |f: &Fit| -> f64 {
            pts.iter()
                .filter(|s| !blob(s.p[0], s.p[1]))
                .map(|s| sq_dist(ramp(s.p[0]).map(f32::from), f.gradient.color_at(s.p)))
                .sum()
        };
        let before = ramp_error(&plain);
        let after = ramp_error(&robust(&plain, &pts).expect("outliers"));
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
        let fills = apply(&mut seg, &palette, &r, &r, false);
        let left = seg.region[40 * 120 + 10];
        let right = seg.region[40 * 120 + 110];
        assert_ne!(left, right, "objects stay separate");
        assert!(fills[left as usize].is_some() && fills[right as usize].is_some());
        for y in 0..80 {
            assert_eq!(seg.region[y * 120 + 5], left, "left half is one region");
        }
    }

    #[test]
    fn leaf_peeling_does_not_starve_sibling_gradient_halves() {
        // Two opposite-direction gradient halves (left & right) joined by a weak link, with
        // extra outlier strips attached as leaves on the left so a naive one-edge cut would
        // burn fits peeling single leaves instead of splitting the two halves.
        let (a, b) = ([30.0, 50.0, 180.0], [230.0, 190.0, 80.0]);
        let r = raster(160, 80, |x, y| {
            if x < 80.0 {
                mix(a, b, y / 80.0)
            } else {
                mix(b, a, (x - 80.0) / 80.0)
            }
        });
        let (mut seg, palette) = banded(&r, 10, Some(80));
        let fills = apply(&mut seg, &palette, &r, &r, false);
        let left = seg.region[40 * 160 + 10];
        let right = seg.region[40 * 160 + 150];
        assert_ne!(left, right, "halves stay separate");
        assert!(fills[left as usize].is_some(), "left half settles");
        assert!(fills[right as usize].is_some(), "right half settles");
    }

    #[test]
    fn fine_shading_recovers_small_highlights_without_splitting_paths() {
        let r = raster(4, 4, |_, y| [(60.0 + y * 40.0) as u8; 3]);
        for fine in [false, true] {
            let (mut seg, palette) = segmented(&r, &[0; 16]);
            let fills = apply(&mut seg, &palette, &r, &r, fine);
            assert_eq!(seg.regions.len(), 1);
            assert_eq!(fills[0].is_some(), fine);
            if let Some(g) = &fills[0] {
                assert!(g.stops.len() <= COMPACT_STOPS);
                for y in 0..4 {
                    let got = g.color_at([1.5, y as f32 + 0.5]);
                    assert!((got[0] - r.rgb[y * 4][0] as f32).abs() < 2.0);
                }
            }
        }
    }

    #[test]
    fn fine_shading_resolves_subtle_ramps_on_larger_regions() {
        let r = raster(16, 16, |x, _| [120 + (x * 0.6) as u8; 3]);
        for fine in [false, true] {
            let (mut seg, palette) = segmented(&r, &[0; 256]);
            let fills = apply(&mut seg, &palette, &r, &r, fine);
            assert_eq!(fills[0].is_some(), fine);
        }
    }

    #[test]
    fn fine_shading_skips_tiny_regions_and_weak_or_noisy_fills() {
        for r in [
            raster(3, 5, |_, y| [(40.0 * y) as u8; 3]),
            raster(4, 4, |_, _| [80; 3]),
            raster(4, 4, |_, y| [(2.0 * y) as u8; 3]),
            raster(6, 6, |x, y| {
                [if (x as usize + y as usize) % 2 == 0 {
                    90
                } else {
                    120
                }; 3]
            }),
        ] {
            let (mut seg, palette) = segmented(&r, &vec![0; r.rgb.len()]);
            let fills = apply(&mut seg, &palette, &r, &r, true);
            assert!(fills[0].is_none());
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
        let fills = apply(&mut seg, &[[121, 121, 121]], &r, &r, false);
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
            focus: [0.0; 2],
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
            focus: [0.0; 2],
        };
        assert_eq!(flat.t([9.0, 4.0]), 0.0);
    }

    #[test]
    fn shader_matches_color_at_t() {
        let stop = |offset, v: f32| Stop {
            offset,
            color: [v, 255.0 - v, 0.5 * v],
        };
        let g = Gradient {
            geometry: Geometry::Linear {
                from: [0.0, 0.0],
                to: [1.0, 0.0],
            },
            // Coincident stops and an offset past 1 included.
            stops: vec![
                stop(0.1, 10.0),
                stop(0.4, 90.0),
                stop(0.4, 30.0),
                stop(1.2, 200.0),
            ],
        };
        let shade = g.shader();
        for i in -5..=130 {
            let t = i as f32 / 100.0;
            assert_eq!(shade.at_t(t), g.color_at_t(t), "t = {t}");
        }
    }

    #[test]
    fn tuning_error_matches_full_bin_statistics() {
        let mut pts = ramp_points();
        for (i, p) in pts.iter_mut().enumerate() {
            p.w = (i % 13) as f32 / 13.0;
        }
        let tuner = Tuner::new(&pts);
        for g in [
            Geometry::Linear {
                from: [0.0, 0.0],
                to: [40.0, 30.0],
            },
            Geometry::Radial {
                center: [12.0, 9.0],
                axes: [[20.0, 0.0], [0.0, 14.0]],
                focus: [0.3, -0.1],
            },
        ] {
            let (mut us, (lo, hi)) = Param::new(g).all(&tuner.pts);
            let (lo, range) = stop_span(g, lo, hi, false);
            normalize(&mut us, lo, range);
            let s = Spread {
                geometry: g,
                us,
                lo,
                range,
            };
            let full = s.binned(&tuner.pts, None);
            assert!((tuner.score(g) - full.steps(TUNE_BIN)).abs() < 1e-12 * tuner.pts.cc);
        }
    }

    #[test]
    fn stop_error_matches_solved_colors() {
        let pts = Points::new(ramp_points());
        let g = Geometry::Linear {
            from: [0.0, 0.0],
            to: [40.0, 0.0],
        };
        let binned = Spread::new(g, &pts).unwrap().binned(&pts, None);
        for knots in [vec![0, BINS], vec![0, 21, BINS], vec![0, 9, 30, BINS]] {
            let normal = Normal::new(binned.pieces(&knots));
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
        let pts = Points::new(ramp_points());
        for g in [
            Geometry::Linear {
                from: [0.0, 0.0],
                to: [40.0, 30.0],
            },
            Geometry::Radial {
                center: [12.0, 9.0],
                axes: [[20.0, 0.0], [0.0, 14.0]],
                focus: [0.0; 2],
            },
        ] {
            let spread = Spread::new(g, &pts).unwrap();
            let line = spread.line_sse(&pts).unwrap();
            let binned = spread.binned(&pts, None).sse(&[0, BINS]).unwrap();
            assert!((line - binned).abs() < 1e-9 * pts.cc);
        }
    }

    #[test]
    fn radials_reach_the_farthest_pixel() {
        let pts = Points::new(ramp_points());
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

    /// A badge face: an off-center focal radial clipped to a disk on white and punctured by a
    /// flat star, as `drawBadge` paints it. Returns the raster, the face's gradient, and per
    /// pixel 0 for the backdrop, 1 for the star and 2 for the face.
    fn badge_face() -> (Raster, Gradient, Vec<u8>) {
        let face = Gradient {
            geometry: Geometry::Radial {
                center: [100.0, 100.0],
                axes: [[95.0, 0.0], [0.0, 95.0]],
                focus: [-0.3, -0.35],
            },
            stops: [
                (0.0, [165.0, 180.0, 252.0]),
                (0.45, [99.0, 102.0, 241.0]),
                (0.8, [124.0, 58.0, 237.0]),
                (1.0, [76.0, 29.0, 149.0]),
            ]
            .map(|(offset, color)| Stop { offset, color })
            .to_vec(),
        };
        let star: Vec<P> = (0..10)
            .map(|k| {
                let r = if k % 2 == 0 { 45.0 } else { 19.0 };
                let a = -std::f32::consts::FRAC_PI_2 + k as f32 * std::f32::consts::PI / 5.0;
                [100.0 + r * a.cos(), 104.0 + r * a.sin()]
            })
            .collect();
        let in_star = |x: f32, y: f32| {
            let mut inside = false;
            for i in 0..star.len() {
                let (a, b) = (star[i], star[(i + star.len() - 1) % star.len()]);
                if (a[1] > y) != (b[1] > y) && x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                {
                    inside = !inside;
                }
            }
            inside
        };
        let kind = |x: f32, y: f32| {
            if (x - 100.0).hypot(y - 100.0) > 88.0 {
                0
            } else if in_star(x, y) {
                1
            } else {
                2
            }
        };
        let r = raster(200, 200, |x, y| match kind(x, y) {
            0 => [255; 3],
            1 => [252, 211, 77],
            _ => rgb8(face.color_at([x, y])),
        });
        let kinds = (0..200 * 200)
            .map(|i| kind((i % 200) as f32 + 0.5, (i / 200) as f32 + 0.5))
            .collect();
        (r, face, kinds)
    }

    #[test]
    fn restop_keeps_a_focal_radial_mapping() {
        let g = Geometry::Radial {
            center: [60.0, 60.0],
            axes: [[40.0, 0.0], [0.0, 30.0]],
            focus: [0.4, -0.3],
        };
        for p in [[10.0, 20.0], [60.0, 60.0], [95.0, 70.0]] {
            let (t, scaled) = (g.t(p), g.scaled(2.5).t(p));
            assert!(
                (scaled - t / 2.5).abs() < 1e-4,
                "{p:?}: {scaled} vs {t} / 2.5"
            );
        }
        // The ramp runs past `t = 1` toward the corners, so restop must widen the geometry.
        let (a, b) = ([30.0, 20.0, 90.0], [250.0, 200.0, 120.0]);
        let r = raster(120, 120, |x, y| mix(a, b, g.t([x, y]) / 2.0));
        let px: Vec<u32> = (0..120 * 120).collect();
        let patch = Patch::new(&r);
        let sm = patch.samples(&r);
        let f = restop(g, &points(&px, &sm)).expect("restop");
        let Geometry::Radial { focus, .. } = f.gradient.geometry else {
            panic!("{:?}", f.gradient.geometry)
        };
        assert_eq!(focus, [0.4, -0.3]);
        for p in [
            [5.0, 5.0],
            [60.0, 60.0],
            [76.0, 48.0],
            [115.0, 110.0],
            [20.0, 100.0],
        ] {
            let want = mix(a, b, g.t(p) / 2.0);
            let got = f.gradient.color_at(p);
            for k in 0..3 {
                assert!(
                    (got[k] - want[k] as f32).abs() < 4.0,
                    "{p:?}: {got:?} vs {want:?}"
                );
            }
        }
    }

    #[test]
    fn small_highlight_does_not_grow_over_the_heavier_body_beside_it() {
        // A white highlight in four rings fades into a large body whose shading continues the
        // same radial, so one gradient fits both; the body still must not join the highlight.
        let (w, h) = (160usize, 120usize);
        let (spot, rad) = ([110.0, 40.0], 16.0);
        let rim = [120.0, 140.0, 200.0];
        let dist = |x: f32, y: f32| (x - spot[0]).hypot(y - spot[1]);
        let r = raster(w, h, |x, y| {
            let d = dist(x, y);
            if d < rad {
                mix(rim, [255.0, 250.0, 235.0], 1.0 - d / rad)
            } else {
                mix(rim, [50.0, 60.0, 140.0], (d - rad) / 1500.0)
            }
        });
        let labels: Vec<u16> = (0..w * h)
            .map(|i| {
                let d = dist((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
                if d < rad {
                    1 + (4.0 * d / rad) as u16
                } else {
                    0
                }
            })
            .collect();
        let (seg, palette) = segmented(&r, &labels);
        let crisp = crisp_cracks(&seg, &r);
        let rims = Rims::new(&seg, &crisp);
        let weights = rims.weights(&seg, &CRUST);
        let sm = Samples {
            w,
            rgb: &r.rgb,
            region: &seg.region,
            depth: &rims.depth,
            weights: &weights,
        };
        let members = Members::new(&seg);
        let id = |x: f32, y: f32| seg.region[y as usize * w + x as usize];
        let body = id(5.0, 5.0);
        let rings: Vec<u32> = (0..4)
            .map(|k| id(spot[0] + rad * (k as f32 + 0.5) / 4.0, spot[1]))
            .collect();
        let mut free = vec![false; seg.regions.len()];
        free[body as usize] = true;
        let ctx = Ctx {
            loose: vec![(body.min(rings[3]), body.max(rings[3]), 0.0)],
            free,
            ..Ctx::new(&members, &sm, &seg, &palette)
        };
        let links: Vec<Link> = rings
            .windows(2)
            .map(|p| (p[0].min(p[1]), p[0].max(p[1]), 0.0))
            .collect();
        let mut core = rings.clone();
        core.sort_unstable();
        let g = ctx.gather(&core, SAMPLES);
        let mut f = fit(&g.px, &g.pts, &sm, &core).expect("fit").fit;
        let mut taken = core.clone();
        grow(&mut core, &mut f, &links, &mut taken, &ctx);
        assert!(!core.contains(&body), "{core:?}");
    }

    #[test]
    fn focal_rings_around_a_star_merge_into_one_focal_radial() {
        let (r, face, kinds) = badge_face();
        // The face splits into rings of its parameter, which the star cuts further.
        let labels: Vec<u16> = (0..200 * 200)
            .map(|i| match kinds[i] {
                2 => 2 + (face.geometry.t(r_pos(i)) * 10.0) as u16,
                k => k as u16,
            })
            .collect();
        let (mut seg, palette) = segmented(&r, &labels);
        assert!(seg.regions.len() >= 12, "{}", seg.regions.len());
        let fills = apply(&mut seg, &palette, &r, &r, false);
        let at = |p: [usize; 2]| seg.region[p[1] * 200 + p[0]];
        let probes: Vec<[usize; 2]> = (0..12)
            .map(|k| {
                let a = k as f32 * std::f32::consts::PI / 6.0;
                let d = if k % 2 == 0 { 78.0 } else { 58.0 };
                [
                    (100.0 + d * a.cos()) as usize,
                    (100.0 + d * a.sin()) as usize,
                ]
            })
            .chain([[72, 68], [100, 30]])
            .collect();
        let id = at(probes[0]);
        let Some(g) = &fills[id as usize] else {
            panic!("face has no gradient");
        };
        assert!(
            matches!(g.geometry, Geometry::Radial { focus, .. } if focus != [0.0; 2]),
            "{g:?}"
        );
        assert!(g.offsets_valid(), "{:?}", g.stops);
        for p in probes {
            assert_eq!(at(p), id, "face at {p:?} joins one region");
            let (want, got) = (
                r.rgb[p[1] * 200 + p[0]],
                g.color_at(r_pos(p[1] * 200 + p[0])),
            );
            for k in 0..3 {
                assert!(
                    (got[k] - want[k] as f32).abs() < 8.0,
                    "{p:?}: {got:?} vs {want:?}"
                );
            }
        }
    }

    #[test]
    fn color_at_t_clamps_offsets_as_svg_does() {
        let (black, gray, white) = ([0.0; 3], [100.0; 3], [200.0; 3]);
        let g = Gradient {
            geometry: Geometry::Linear {
                from: [0.0, 0.0],
                to: [1.0, 0.0],
            },
            stops: [(-0.5, black), (0.5, gray), (4.0, white)]
                .map(|(offset, color)| Stop { offset, color })
                .to_vec(),
        };
        assert!(!g.offsets_valid());
        // SVG reads the offsets as 0, 0.5 and 1.
        assert_eq!(g.color_at_t(0.0), black);
        assert_eq!(g.color_at_t(0.25), [50.0; 3]);
        assert_eq!(g.color_at_t(0.75), [150.0; 3]);
        assert_eq!(g.color_at_t(1.0), white);
        assert_eq!(g.color_at_t(2.0), white);
        // An offset below the one before reads as that one: a hard step.
        let g = Gradient {
            stops: [(0.0, black), (0.6, gray), (0.3, white)]
                .map(|(offset, color)| Stop { offset, color })
                .to_vec(),
            ..g
        };
        assert_eq!(g.color_at_t(0.3), [50.0; 3]);
        assert_eq!(g.color_at_t(0.7), white);
    }

    #[test]
    fn focal_tuning_past_t_one_keeps_stops_in_range() {
        let (r, face, kinds) = badge_face();
        let px: Vec<u32> = (0..200 * 200).filter(|&i| kinds[i as usize] == 2).collect();
        let patch = Patch::new(&r);
        let sm = patch.samples(&r);
        let pts = points(&px, &sm);
        // Rendered as SVG clamps it, a fit must miss its pixels by the error it was fit with.
        let renders = |f: &Fit| {
            let shade = f.gradient.shader();
            let sse: f64 = pts.iter().map(|s| sq_dist(s.c, shade.at(s.p))).sum();
            assert!(f.gradient.offsets_valid(), "{:?}", f.gradient.stops);
            assert!((sse - f.sse).abs() <= 0.01 * f.sse, "{sse} vs {}", f.sse);
            let rms = (sse / (3 * pts.len()) as f64).sqrt();
            assert!(rms < 8.0, "rms {rms}");
        };
        // The focus search runs unspanned: from a small seed the face reaches far past `t = 1`.
        let seed = Geometry::Radial {
            center: [100.0, 100.0],
            axes: [[40.0, 0.0], [0.0, 40.0]],
            focus: [0.0; 2],
        };
        let raw = Tuner::new(&pts).focus(&[seed]).expect("focus");
        assert!(t_range(raw, &pts).1 > 1.5, "{raw:?}");
        renders(&profile(raw, &pts, MAX_STOPS, None).expect("profile"));
        // The whole tuning pass, from a fit over the face.
        let g = Gathered {
            parts: Vec::new(),
            flat: pts.scatter(),
            floor: 0.0,
            n: pts.len() as f64,
            px: px.clone(),
            pts: points(&px, &sm),
        };
        let f = fit(&px, &pts, &sm, &[0]).expect("fit").tuned(&g);
        renders(&f);
        let want = face.color_at([100.0, 60.0]);
        let got = f.gradient.color_at([100.0, 60.0]);
        assert!(sq_dist(want, got) < 64.0, "{got:?} vs {want:?}");
    }

    /// Center of pixel `i` in a 200-pixel-wide raster.
    fn r_pos(i: usize) -> P {
        [(i % 200) as f32 + 0.5, (i / 200) as f32 + 0.5]
    }
}
