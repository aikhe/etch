//! Ultra-detail polish against the unfiltered source.
//!
//! - Chain nudges: the points of each shared chain move along their normals toward the edge
//!   the source shows there, found from the coverage integral across the edge. Moves are
//!   smoothed along the chain, pinned at junctions and corners, refit, and kept only when a
//!   local anti-aliased render of the two sides beats the old curve. A few damped passes run,
//!   each in parallel across chains.
//! - Paint solve: the finished scene is rasterized with exact area coverage and composited in
//!   paint order, then every solid color and gradient stop becomes the least-squares fit of the
//!   source pixels it paints.

use crate::curves::{Curve, P, Seg, Shape, fit};
use crate::gradients::Gradient;
use crate::mesh::Mesh;
use crate::par;
use crate::preprocess::Raster;
use crate::segment::{NONE, Segmentation};
use crate::svg::{Item, Paint, Scene};

/// Damping of each nudge pass.
const PASSES: [f32; 3] = [0.8, 0.5, 0.3];
/// Half-width (px) of the source window integrated across an edge.
const REACH: f32 = 2.0;
/// Fall (in the 0..1 field between the two sides) that ends one side of the edge window.
const TURN: f32 = 0.15;
/// Largest move (px) of a point in one pass.
const MAX_STEP: f32 = 0.5;
/// Gaussian sigma (points) smoothing the moves along a chain.
const STEP_SIGMA: f32 = 1.5;
/// Moves fade in over this many points from each chain end, so the chains meeting at a
/// junction stay joined smoothly.
const END_TAPER: f32 = 8.0;
/// Squared error (sRGB², summed over channels) a nudge must save per curve segment it adds.
const SEG_COST: f64 = 10_000.0;
/// Width (px) of the ribbon that stands in for a side's fill next to its chain.
const RIBBON: f32 = 3.0;
/// Pixels whose centers lie this close (px) to a chain score its placement.
const STRIP: f32 = 1.5;
/// Scored pixels keep this far (px) from the junctions that end a chain.
const END_CLEARANCE: f32 = 2.5;
/// Side colors closer than this (sRGB distance) leave no edge to place.
const MIN_CONTRAST: f32 = 30.0;
/// Curve flattening tolerance (px).
const FLAT_TOL: f32 = 0.05;
/// Entries kept per pixel while compositing; the weakest drops when a fifth arrives.
const MAX_LAYERS: usize = 4;
/// Weight (in pixels) of one soft-seam continuity sample in `recolor`.
const SEAM_WEIGHT: f64 = 1.5;
/// Maximum source color difference (sRGB²) across a 1–2 px seam to count as smooth (not crisp).
const SEAM_SRC_MAX_SQ: f64 = 10.0 * 10.0;
/// Maximum existing paint difference (sRGB²) at a seam midpoint to tie two paints together.
const SEAM_PAINT_MAX_SQ: f64 = 20.0 * 20.0;

/// Signed-area coverage accumulator over the pixel window `[x0, x0 + w) × [y0, y0 + h)`.
/// Every directed edge adds the area it bounds to the right, so a closed outline leaves its
/// exact winding-weighted pixel coverage once each row is prefix-summed.
struct Coverage {
    x0: f32,
    y0: f32,
    w: usize,
    h: usize,
    acc: Vec<f32>,
}

impl Coverage {
    fn new(x0: i64, y0: i64, w: usize, h: usize) -> Self {
        Self {
            x0: x0 as f32,
            y0: y0 as f32,
            w,
            h,
            acc: vec![0.0; (w + 1) * h],
        }
    }

    fn line(&mut self, a: P, b: P) {
        let (x0, y0, w) = (self.x0 as i64, self.y0 as i64, self.w);
        let acc = &mut self.acc;
        pieces(
            a,
            b,
            self.y0,
            self.y0 + self.h as f32,
            |row, col, dy, xf| {
                let at = (row - y0) as usize * (w + 1);
                let col = col - x0;
                if col < 0 {
                    acc[at] += dy;
                } else if (col as usize) < w {
                    acc[at + col as usize] += dy * (1.0 - xf);
                    acc[at + col as usize + 1] += dy * xf;
                }
            },
        );
    }

    /// Per-pixel coverage under the nonzero or even-odd rule.
    fn finish(self, evenodd: bool) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.w * self.h);
        for row in self.acc.chunks_exact(self.w + 1) {
            let mut sum = 0.0f32;
            for &a in &row[..self.w] {
                sum += a;
                let wind = sum.abs();
                out.push(if evenodd {
                    let m = wind % 2.0;
                    if m > 1.0 { 2.0 - m } else { m }
                } else {
                    wind.min(1.0)
                });
            }
        }
        out
    }
}

/// Splits the edge `a → b` at every pixel row and column it crosses, clipped to rows
/// `[y0, y1)`, and calls `f(row, col, dy, xf)` per piece: its cell, its signed height, and
/// the mean x offset of the piece inside that cell. A piece adds `dy * (1 - xf)` of coverage
/// to its own cell and `dy` to every cell right of it.
fn pieces(a: P, b: P, y0: f32, y1: f32, mut f: impl FnMut(i64, i64, f32, f32)) {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    if dy == 0.0 || a[1].max(b[1]) <= y0 || a[1].min(b[1]) >= y1 {
        return;
    }
    let (ta, tb) = ((y0 - a[1]) / dy, (y1 - a[1]) / dy);
    let (t0, t1) = (ta.min(tb).max(0.0), ta.max(tb).min(1.0));
    let at = |t: f32| [a[0] + dx * t, a[1] + dy * t];
    // Parameter of the next grid line along one axis.
    let next = |v: f32, d: f32, o: f32| {
        if d > 0.0 {
            (v.floor() + 1.0 - o) / d
        } else if d < 0.0 {
            (v.ceil() - 1.0 - o) / d
        } else {
            f32::INFINITY
        }
    };
    let mut t = t0;
    while t < t1 {
        let p = at(t);
        let mut tn = next(p[0], dx, a[0]).min(next(p[1], dy, a[1])).min(t1);
        if tn <= t {
            tn = (t + 1e-5).min(t1);
        }
        let q = at(tn);
        let mid = [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])];
        let row = (mid[1].floor() as i64).clamp(y0 as i64, y1.ceil() as i64 - 1);
        let col = mid[0].floor();
        f(row, col as i64, q[1] - p[1], mid[0] - col);
        t = tn;
    }
}

/// Nonzero coverage of the closed outline `pts` at `pixels` (`(y, x)`, sorted): the same
/// accumulation as `Coverage`, kept sparse so the cost follows the outline, not its area.
fn coverage_at(pts: &[P], pixels: &[(i64, i64)]) -> Vec<f32> {
    let (Some(first), Some(last)) = (pixels.first(), pixels.last()) else {
        return Vec::new();
    };
    let (y0, y1) = (first.0 as f32, (last.0 + 1) as f32);
    let mut cells: Vec<(i64, i64, f32)> = Vec::new();
    for k in 0..pts.len() {
        pieces(
            pts[k],
            pts[(k + 1) % pts.len()],
            y0,
            y1,
            |row, col, dy, xf| {
                cells.push((row, col, dy * (1.0 - xf)));
                cells.push((row, col + 1, dy * xf));
            },
        );
    }
    cells.sort_unstable_by_key(|c| (c.0, c.1));
    let mut out = Vec::with_capacity(pixels.len());
    let (mut k, mut row, mut sum) = (0, i64::MIN, 0f32);
    for &(y, x) in pixels {
        if y != row {
            row = y;
            sum = 0.0;
            while k < cells.len() && cells[k].0 < y {
                k += 1;
            }
        }
        while k < cells.len() && cells[k].0 == y && cells[k].1 <= x {
            sum += cells[k].2;
            k += 1;
        }
        out.push(sum.abs().min(1.0));
    }
    out
}

/// The curve as a polyline within `FLAT_TOL`, starting at its start point.
fn flatten(c: &Curve) -> Vec<P> {
    let mut out = vec![c.start];
    let mut from = c.start;
    for s in &c.segs {
        match *s {
            Seg::Line(p) => out.push(p),
            Seg::Cubic(a, b, p) => {
                let dd =
                    |u: P, v: P, w: P| (u[0] - 2.0 * v[0] + w[0]).hypot(u[1] - 2.0 * v[1] + w[1]);
                let bend = dd(from, a, b).max(dd(a, b, p));
                let n = ((0.75 * bend / FLAT_TOL).sqrt().ceil() as usize).clamp(1, 64);
                for k in 1..=n {
                    let t = k as f32 / n as f32;
                    let mt = 1.0 - t;
                    let (w0, w1, w2, w3) =
                        (mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t);
                    out.push([
                        w0 * from[0] + w1 * a[0] + w2 * b[0] + w3 * p[0],
                        w0 * from[1] + w1 * a[1] + w2 * b[1] + w3 * p[1],
                    ]);
                }
            }
        }
        from = s.end();
    }
    out
}

/// A region's paint at a point: its gradient there, or its flat palette color.
fn region_paint(
    seg: &Segmentation,
    palette: &[[u8; 3]],
    fills: &[Option<Gradient>],
    r: u32,
    p: P,
) -> [f32; 3] {
    match &fills[r as usize] {
        Some(g) => g.color_at(p),
        None => palette[seg.regions[r as usize].label as usize].map(f32::from),
    }
}

/// What a nudge reads: the segmentation, the source, and each region's paint.
struct Ctx<'a> {
    seg: &'a Segmentation,
    source: &'a Raster,
    paint: &'a (dyn Fn(u32, P) -> [f32; 3] + Sync),
    fit_tol: f32,
}

/// Damped passes of error-gated chain nudges. Chains bordering transparency or snapped to a
/// primitive stay as they are.
pub fn nudge(
    shapes: &mut [Shape],
    mesh: &Mesh,
    seg: &Segmentation,
    source: &Raster,
    palette: &[[u8; 3]],
    fills: &[Option<Gradient>],
    fit_tol: f32,
) {
    let paint = |r: u32, p: P| region_paint(seg, palette, fills, r, p);
    let ctx = Ctx {
        seg,
        source,
        paint: &paint,
        fit_tol,
    };
    for damp in PASSES {
        let moved: Vec<Option<(Vec<P>, Curve)>> = par::map_range(shapes.len(), |i| {
            let c = &mesh.chains[i];
            if c.left == NONE || c.right == NONE {
                return None;
            }
            propose(&shapes[i], [c.left, c.right], c.closed, &ctx, damp)
        });
        let mut any = false;
        for (shape, m) in shapes.iter_mut().zip(moved) {
            if let Some((points, curve)) = m {
                shape.points = points;
                shape.curve = curve;
                any = true;
            }
        }
        if !any {
            break;
        }
    }
}

/// One nudge of a chain with `[left, right]` regions, or `None` when nothing moves or the
/// moved curve renders no better.
fn propose(
    shape: &Shape,
    sides: [u32; 2],
    closed: bool,
    ctx: &Ctx,
    damp: f32,
) -> Option<(Vec<P>, Curve)> {
    let pts = &shape.points;
    let n = pts.len();
    if shape.prim.is_some() || n < 4 {
        return None;
    }
    let periodic = shape.fixed.is_empty();
    let at = |i: isize| {
        if periodic {
            pts[i.rem_euclid(n as isize) as usize]
        } else {
            pts[i.clamp(0, n as isize - 1) as usize]
        }
    };
    let old = flatten(&shape.curve);
    // The open span between the pins around each point: tangents and smoothing stay inside it,
    // so a sharp pinned corner keeps both flanks to themselves.
    let span = |i: usize| -> (isize, isize) {
        if periodic {
            return (isize::MIN, isize::MAX);
        }
        let k = shape.fixed.partition_point(|&f| f < i);
        let lo = if k > 0 { shape.fixed[k - 1] } else { 0 };
        let hi = shape.fixed.get(k).copied().unwrap_or(n - 1);
        // A pin itself sits between two spans; it never moves.
        (lo as isize, hi.min(n - 1) as isize)
    };
    let mut normal = vec![[0f32; 2]; n];
    let mut step = vec![0f32; n];
    for i in 0..n {
        let (lo, hi) = span(i);
        let (a, b) = (
            at((i as isize - 2).clamp(lo, hi)),
            at((i as isize + 2).clamp(lo, hi)),
        );
        let t = [b[0] - a[0], b[1] - a[1]];
        let len = t[0].hypot(t[1]);
        if len < 1e-6 {
            continue;
        }
        // Right-hand normal: into the right region.
        normal[i] = [-t[1] / len, t[0] / len];
        if shape.fixed.binary_search(&i).is_ok() {
            continue;
        }
        let p = pts[i];
        let Some(edge) = edge_offset(ctx, p, normal[i], sides) else {
            continue;
        };
        let q = nearest(&old, p, i * (old.len() - 1) / (n - 1));
        let here = (q[0] - p[0]) * normal[i][0] + (q[1] - p[1]) * normal[i][1];
        step[i] = (edge - here).clamp(-MAX_STEP, MAX_STEP);
    }
    // Neighbors within a span share a move along their normals. Pins keep their place but not
    // their neighbors: a corner's flanks still settle onto the source edge. Only the chain ends,
    // shared with other chains, fade the moves out.
    let radius = (2.5 * STEP_SIGMA).ceil() as isize;
    let kernel: Vec<f32> = (-radius..=radius)
        .map(|d| (-(d * d) as f32 / (2.0 * STEP_SIGMA * STEP_SIGMA)).exp())
        .collect();
    let smooth: Vec<f32> = (0..n)
        .map(|i| {
            let (lo, hi) = span(i);
            let (mut s, mut norm) = (0f32, 0f32);
            for (k, &w) in kernel.iter().enumerate() {
                let j = i as isize + k as isize - radius;
                let j = if periodic {
                    j.rem_euclid(n as isize)
                } else if (lo..=hi).contains(&j) {
                    j
                } else {
                    continue;
                };
                s += w * step[j as usize];
                norm += w;
            }
            let end = if periodic {
                usize::MAX
            } else if shape.fixed.binary_search(&i).is_ok() {
                0
            } else {
                i.min(n - 1 - i)
            };
            s / norm.max(1e-6) * damp * (end as f32 / END_TAPER).min(1.0)
        })
        .collect();
    if smooth.iter().all(|s| s.abs() < 0.02) {
        return None;
    }
    let points: Vec<P> = (0..n)
        .map(|i| {
            [
                pts[i][0] + normal[i][0] * smooth[i],
                pts[i][1] + normal[i][1] * smooth[i],
            ]
        })
        .collect();
    let curve = fit(&points, &shape.fixed, ctx.fit_tol);
    let new = flatten(&curve);
    let (before, after) = scores(ctx, &old, &new, sides, closed);
    let grown = curve.segs.len() as f64 - shape.curve.segs.len() as f64;
    (after + SEG_COST * grown < before * (1.0 - 1e-4)).then_some((points, curve))
}

/// Offset (px, along `nrm`) of the source edge between the two sides near `p`: across a
/// box-filtered step from 0 to 1 the coverage integral over `[lo, hi]` (up to `REACH` each way)
/// is `hi - edge`. Pixels of third regions read as the nearer side. `None` for faint edges and
/// windows the edge does not cross cleanly.
fn edge_offset(ctx: &Ctx, p: P, nrm: P, [left, right]: [u32; 2]) -> Option<f32> {
    let (ca, cb) = ((ctx.paint)(left, p), (ctx.paint)(right, p));
    let axis = [cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]];
    let len2 = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
    if len2 < MIN_CONTRAST * MIN_CONTRAST {
        return None;
    }
    let (w, h) = (ctx.source.width as i64, ctx.source.height as i64);
    let field = |x: i64, y: i64| -> f32 {
        let (x, y) = (x.clamp(0, w - 1), y.clamp(0, h - 1));
        let c = ctx.source.rgb[(y * w + x) as usize];
        let d = [
            c[0] as f32 - ca[0],
            c[1] as f32 - ca[1],
            c[2] as f32 - ca[2],
        ];
        let t = ((d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2]) / len2).clamp(0.0, 1.0);
        let id = ctx.seg.at(x, y);
        if id == left || id == right {
            t
        } else {
            t.round()
        }
    };
    let sample = |x: f32, y: f32| {
        let (fx, fy) = (x - 0.5, y - 0.5);
        let (x0, y0) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - x0, fy - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let top = field(x0, y0) * (1.0 - tx) + field(x0 + 1, y0) * tx;
        let bottom = field(x0, y0 + 1) * (1.0 - tx) + field(x0 + 1, y0 + 1) * tx;
        top * (1.0 - ty) + bottom * ty
    };
    const STEPS: usize = 8;
    let ds = 2.0 * REACH / STEPS as f32;
    let v: [f32; STEPS + 1] = std::array::from_fn(|k| {
        let s = -REACH + k as f32 * ds;
        sample(p[0] + nrm[0] * s, p[1] + nrm[1] * s)
    });
    // Each side of the window ends where the field turns back: past a narrow feature's far
    // edge, or across the other flank of a sharp notch, it would read as a nearer edge.
    let mid = STEPS / 2;
    let mut hi = mid;
    while hi < STEPS && v[hi + 1] >= v[hi] - TURN {
        hi += 1;
    }
    let mut lo = mid;
    while lo > 0 && v[lo - 1] <= v[lo] + TURN {
        lo -= 1;
    }
    // Shift back from a slip to the extreme sample of each side.
    let hi = (mid..=hi).max_by(|&a, &b| v[a].total_cmp(&v[b]).then(a.cmp(&b)))?;
    let lo = (lo..=mid).min_by(|&a, &b| v[a].total_cmp(&v[b]).then(a.cmp(&b)))?;
    if hi == mid || lo == mid {
        return None;
    }
    // Over `[s_lo, s_hi]` a step from 0 to 1 at `edge` integrates to `s_hi - edge`.
    let integral: f32 = (lo..hi).map(|k| 0.5 * (v[k] + v[k + 1]) * ds).sum();
    let s_hi = -REACH + hi as f32 * ds;
    let s_lo = -REACH + lo as f32 * ds;
    let edge = s_hi - integral;
    (edge.abs() < 1.2 && edge > s_lo && edge < s_hi).then_some(edge)
}

/// Point of `poly` nearest `p`, searched around segment `hint`.
fn nearest(poly: &[P], p: P, hint: usize) -> P {
    let on = |k: usize| {
        let (a, b) = (poly[k], poly[k + 1]);
        let d = [b[0] - a[0], b[1] - a[1]];
        let l2 = d[0] * d[0] + d[1] * d[1];
        let t = if l2 > 0.0 {
            (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let q = [a[0] + d[0] * t, a[1] + d[1] * t];
        ((q[0] - p[0]).hypot(q[1] - p[1]), q)
    };
    let closest = |r: std::ops::Range<usize>| {
        r.map(on)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap_or((f32::INFINITY, poly[0]))
    };
    const SPAN: usize = 24;
    let last = poly.len().saturating_sub(1);
    let mut best = closest(hint.saturating_sub(SPAN)..(hint + SPAN).min(last));
    // A hint off the curve (sharply uneven spacing) falls back to a full scan.
    if best.0 > 2.0 {
        best = closest(0..last);
    }
    best.1
}

/// Squared render error near a chain with the old and the new curve. Pixels within `STRIP` of
/// the old curve on either side (clear of junctions) are rendered as the right side's
/// coverage over the left side's paint; a ribbon along the curve stands in for the right fill.
fn scores(ctx: &Ctx, old: &[P], new: &[P], [left, right]: [u32; 2], closed: bool) -> (f64, f64) {
    let (iw, ih) = (ctx.source.width as i64, ctx.source.height as i64);
    // Scored pixels, stamped along the old curve, in raster order.
    let mut keys: Vec<(i64, i64)> = Vec::new();
    let r = STRIP;
    for k in 0..old.len() {
        let (a, b) = (old[k], old[(k + 1).min(old.len() - 1)]);
        let steps = ((b[0] - a[0]).hypot(b[1] - a[1]) * 2.0).ceil().max(1.0) as usize;
        for j in 0..steps {
            let t = j as f32 / steps as f32;
            let c = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
            for y in ((c[1] - r).floor() as i64).max(0)..((c[1] + r).ceil() as i64).min(ih) {
                for x in ((c[0] - r).floor() as i64).max(0)..((c[0] + r).ceil() as i64).min(iw) {
                    let (dx, dy) = (x as f32 + 0.5 - c[0], y as f32 + 0.5 - c[1]);
                    if dx * dx + dy * dy <= r * r {
                        keys.push((y, x));
                    }
                }
            }
        }
    }
    keys.sort_unstable();
    keys.dedup();
    let ends = [old[0], old[old.len() - 1]];
    let clear = |x: f32, y: f32| {
        closed
            || ends
                .iter()
                .all(|e| (e[0] - x).hypot(e[1] - y) > END_CLEARANCE)
    };
    let mut pixels = Vec::with_capacity(keys.len());
    // (left paint, right paint, source) per scored pixel.
    let mut colors: Vec<([f32; 3], [f32; 3], [f32; 3])> = Vec::with_capacity(keys.len());
    for (y, x) in keys {
        let i = (y * iw + x) as usize;
        let id = ctx.seg.region[i];
        let c = [x as f32 + 0.5, y as f32 + 0.5];
        if (id != left && id != right) || !ctx.source.opaque[i] || !clear(c[0], c[1]) {
            continue;
        }
        pixels.push((y, x));
        colors.push((
            (ctx.paint)(left, c),
            (ctx.paint)(right, c),
            ctx.source.rgb[i].map(f32::from),
        ));
    }
    let error = |poly: &[P]| -> f64 {
        // A closed chain is its own outline: the right side is its inside when it winds
        // clockwise on screen (positive area with y down). A ribbon would fold over itself
        // inside a loop narrower than `RIBBON`.
        let cov = if closed {
            let inside = coverage_at(poly, &pixels);
            if signed_area(poly) > 0.0 {
                inside
            } else {
                inside.into_iter().map(|c| 1.0 - c).collect()
            }
        } else {
            coverage_at(&ribbon(poly), &pixels)
        };
        cov.iter()
            .zip(&colors)
            .map(|(&f, &(a, b, s))| {
                (0..3)
                    .map(|c| ((f * b[c] + (1.0 - f) * a[c] - s[c]) as f64).powi(2))
                    .sum::<f64>()
            })
            .sum()
    };
    (error(old), error(new))
}

/// Shoelace area of a closed outline; positive when it turns right-handed with y down.
fn signed_area(poly: &[P]) -> f32 {
    let n = poly.len();
    0.5 * (0..n)
        .map(|k| {
            let (a, b) = (poly[k], poly[(k + 1) % n]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum::<f32>()
}

/// A band of width `RIBBON` along the right-hand side of `poly`, as one closed outline.
fn ribbon(poly: &[P]) -> Vec<P> {
    let n = poly.len();
    let mut out = poly.to_vec();
    for i in (0..n).rev() {
        let (a, b) = (poly[i.saturating_sub(1)], poly[(i + 1).min(n - 1)]);
        let t = [b[0] - a[0], b[1] - a[1]];
        let len = t[0].hypot(t[1]).max(1e-6);
        out.push([
            poly[i][0] - t[1] / len * RIBBON,
            poly[i][1] + t[0] / len * RIBBON,
        ]);
    }
    out
}

/// One item flattened for compositing: its outline edges, paint and pixel bounds.
struct Flat {
    paint: Paint,
    edges: Vec<(P, P)>,
    evenodd: bool,
    bbox: [i64; 4],
}

fn flat_item(item: &Item, paint: Paint) -> Flat {
    let mut edges = Vec::new();
    let mut add = |poly: &[P]| {
        for k in 0..poly.len() {
            edges.push((poly[k], poly[(k + 1) % poly.len()]));
        }
    };
    match item.stroke {
        None => {
            for c in &item.subpaths {
                add(&flatten(c));
            }
        }
        Some(width) => {
            // Each stroke piece as a quad and each joint as an octagon, all wound alike so
            // overlaps union under the nonzero rule.
            let r = 0.5 * width;
            for c in &item.subpaths {
                let poly = flatten(c);
                for pair in poly.windows(2) {
                    let (a, b) = (pair[0], pair[1]);
                    let t = [b[0] - a[0], b[1] - a[1]];
                    let len = t[0].hypot(t[1]);
                    if len < 1e-6 {
                        continue;
                    }
                    let nv = [-t[1] / len * r, t[0] / len * r];
                    add(&[
                        [a[0] + nv[0], a[1] + nv[1]],
                        [b[0] + nv[0], b[1] + nv[1]],
                        [b[0] - nv[0], b[1] - nv[1]],
                        [a[0] - nv[0], a[1] - nv[1]],
                    ]);
                }
                for &p in &poly {
                    let disc: Vec<P> = (0..8)
                        .map(|k| {
                            let ang = -(k as f32) * std::f32::consts::FRAC_PI_4;
                            [p[0] + r * ang.cos(), p[1] + r * ang.sin()]
                        })
                        .collect();
                    add(&disc);
                }
            }
        }
    }
    let mut bbox = [i64::MAX, i64::MAX, i64::MIN, i64::MIN];
    for &(a, _) in &edges {
        bbox[0] = bbox[0].min(a[0].floor() as i64);
        bbox[1] = bbox[1].min(a[1].floor() as i64);
        bbox[2] = bbox[2].max(a[0].ceil() as i64 + 1);
        bbox[3] = bbox[3].max(a[1].ceil() as i64 + 1);
    }
    Flat {
        paint,
        edges,
        evenodd: item.evenodd,
        bbox,
    }
}

/// Unknown colors: each distinct solid color, then each gradient's stops.
struct Slots {
    solids: Vec<[u8; 3]>,
    /// First slot of each gradient.
    base: Vec<usize>,
    count: usize,
}

impl Slots {
    fn solid(&self, c: [u8; 3]) -> usize {
        self.solids
            .iter()
            .position(|&s| s == c)
            .expect("collected solid")
    }

    fn paint_tag(&self, paint: Paint) -> u32 {
        match paint {
            Paint::Solid(c) => self.solid(c) as u32,
            Paint::Rgba([r, g, b, _]) => self.solid([r, g, b]) as u32,
            Paint::Gradient(k) => (self.solids.len() + k) as u32,
        }
    }

    fn paint_of(&self, tag: u32) -> Paint {
        let i = tag as usize;
        if i < self.solids.len() {
            Paint::Solid(self.solids[i])
        } else {
            Paint::Gradient(i - self.solids.len())
        }
    }

    /// Slots and weights of a paint at a pixel center.
    fn basis(&self, scene: &Scene, paint: Paint, p: P) -> [(usize, f32); 2] {
        match paint {
            Paint::Solid(c) => [(self.solid(c), 1.0), (usize::MAX, 0.0)],
            Paint::Rgba([r, g, b, _]) => [(self.solid([r, g, b]), 1.0), (usize::MAX, 0.0)],
            Paint::Gradient(k) => {
                let g = &scene.gradients[k];
                let (s, b) = (&g.stops, self.base[k]);
                let t = g.geometry.t(p);
                if t <= s[0].offset {
                    return [(b, 1.0), (usize::MAX, 0.0)];
                }
                for j in 0..s.len() - 1 {
                    if t <= s[j + 1].offset {
                        let span = s[j + 1].offset - s[j].offset;
                        let f = if span > 0.0 {
                            (t - s[j].offset) / span
                        } else {
                            1.0
                        };
                        return [(b + j, 1.0 - f), (b + j + 1, f)];
                    }
                }
                [(b + s.len() - 1, 1.0), (usize::MAX, 0.0)]
            }
        }
    }
}

/// Sparse symmetric matrix: each row's nonzero `(column, value)` entries, sorted by column.
/// A pixel mixes at most `MAX_LAYERS` slots, so memory follows the slots that actually meet.
struct Sparse(Vec<Vec<(u32, f64)>>);

impl Sparse {
    fn add(&mut self, i: usize, j: usize, v: f64) {
        let row = &mut self.0[i];
        match row.binary_search_by_key(&(j as u32), |e| e.0) {
            Ok(k) => row[k].1 += v,
            Err(k) => row.insert(k, (j as u32, v)),
        }
    }

    fn merge(&mut self, other: &Sparse) {
        for (i, row) in other.0.iter().enumerate() {
            for &(j, v) in row {
                self.add(i, j as usize, v);
            }
        }
    }

    /// Adds `weight * (Σ a_i x_i - Σ b_j x_j)²` to the normal matrix.
    fn add_diff(&mut self, a: [(usize, f32); 2], b: [(usize, f32); 2], weight: f64) {
        let terms = [
            (a[0].0, a[0].1 as f64),
            (a[1].0, a[1].1 as f64),
            (b[0].0, -(b[0].1 as f64)),
            (b[1].0, -(b[1].1 as f64)),
        ];
        for &(i, wi) in &terms {
            if i == usize::MAX || wi == 0.0 {
                continue;
            }
            for &(j, wj) in &terms {
                if j == usize::MAX || wj == 0.0 {
                    continue;
                }
                self.add(i, j, weight * wi * wj);
            }
        }
    }

    fn diagonal(&self, i: usize) -> f64 {
        let row = &self.0[i];
        row.binary_search_by_key(&(i as u32), |e| e.0)
            .map_or(0.0, |k| row[k].1)
    }

    /// `(A + shift·I) x`, all three channels in one pass.
    fn mul(&self, x: &[[f64; 3]], shift: f64) -> Vec<[f64; 3]> {
        self.0
            .iter()
            .zip(x)
            .map(|(row, own)| {
                row.iter().fold(own.map(|v| shift * v), |sum, &(j, a)| {
                    let v = x[j as usize];
                    [0, 1, 2].map(|c| sum[c] + a * v[c])
                })
            })
            .collect()
    }
}

/// Per-channel dot product.
fn dot(a: &[[f64; 3]], b: &[[f64; 3]]) -> [f64; 3] {
    a.iter().zip(b).fold([0.0; 3], |sum, (u, v)| {
        [0, 1, 2].map(|c| sum[c] + u[c] * v[c])
    })
}

/// Normal equations of the paint fit: `A` (slots²), `b` (slots × rgb) and the summed squared
/// target.
struct Normal {
    a: Sparse,
    b: Vec<[f64; 3]>,
    tt: f64,
}

impl Normal {
    fn new(slots: usize) -> Self {
        Self {
            a: Sparse(vec![Vec::new(); slots]),
            b: vec![[0.0; 3]; slots],
            tt: 0.0,
        }
    }

    /// Adds one pixel: the weighted slots it mixes (`usize::MAX` marks an unused entry) and the
    /// color that mix should equal.
    fn observe(&mut self, ids: [usize; MAX_LAYERS], wts: [f32; MAX_LAYERS], target: [f64; 3]) {
        self.tt += target.iter().map(|v| v * v).sum::<f64>();
        let used = || {
            ids.into_iter()
                .zip(wts.map(f64::from))
                .filter(|&(s, _)| s != usize::MAX)
        };
        for (i, wi) in used() {
            for (b, t) in self.b[i].iter_mut().zip(target) {
                *b += wi * t;
            }
            for (j, wj) in used() {
                self.a.add(i, j, wi * wj);
            }
        }
    }

    fn merge(&mut self, other: &Normal) {
        for (i, row) in other.a.0.iter().enumerate() {
            for &(j, v) in row {
                self.a.add(i, j as usize, v);
            }
        }
        for (x, y) in self.b.iter_mut().zip(&other.b) {
            for c in 0..3 {
                x[c] += y[c];
            }
        }
        self.tt += other.tt;
    }

    /// Summed squared error of the render with slot colors `x`.
    fn sse(&self, x: &[[f64; 3]]) -> f64 {
        let [quad, linear] = [dot(x, &self.a.mul(x, 0.0)), dot(x, &self.b)];
        self.tt + (0..3).map(|c| quad[c] - 2.0 * linear[c]).sum::<f64>()
    }

    /// Solves `(A + λI) x = b + λ x0` per channel by conjugate gradients with a diagonal
    /// preconditioner, starting at `x0`. `λ` (one pixel's weight) keeps unseen slots at their
    /// old colors. It also keeps every eigenvalue at least 1, so the residual norm bounds the
    /// color error.
    fn solve(&self, x0: &[[f64; 3]]) -> Vec<[f64; 3]> {
        const LAMBDA: f64 = 1.0;
        const TOLERANCE: f64 = 1e-3;
        const MAX_ITERATIONS: usize = 200;
        let inverse: Vec<f64> = (0..x0.len())
            .map(|i| 1.0 / (self.a.diagonal(i) + LAMBDA))
            .collect();
        let precondition = |r: &[[f64; 3]]| -> Vec<[f64; 3]> {
            r.iter()
                .zip(&inverse)
                .map(|(v, &d)| v.map(|v| v * d))
                .collect()
        };
        let mut x = x0.to_vec();
        // At `x0` the ridge terms cancel, leaving `b - A x0`.
        let mut r: Vec<[f64; 3]> = self
            .b
            .iter()
            .zip(self.a.mul(x0, 0.0))
            .map(|(b, ax)| [0, 1, 2].map(|c| b[c] - ax[c]))
            .collect();
        let mut p = precondition(&r);
        let mut rz = dot(&r, &p);
        for _ in 0..MAX_ITERATIONS {
            // A converged channel takes zero-length steps while the others finish.
            let live = dot(&r, &r).map(|v| v > TOLERANCE * TOLERANCE);
            if live == [false; 3] {
                break;
            }
            let q = self.a.mul(&p, LAMBDA);
            let pq = dot(&p, &q);
            let alpha = [0, 1, 2].map(|c| if live[c] { rz[c] / pq[c] } else { 0.0 });
            for i in 0..x.len() {
                for c in 0..3 {
                    x[i][c] += alpha[c] * p[i][c];
                    r[i][c] -= alpha[c] * q[i][c];
                }
            }
            let z = precondition(&r);
            let next = dot(&r, &z);
            let beta = [0, 1, 2].map(|c| if live[c] { next[c] / rz[c] } else { 0.0 });
            for (p, z) in p.iter_mut().zip(z) {
                *p = [0, 1, 2].map(|c| z[c] + beta[c] * p[c]);
            }
            rz = next;
        }
        x
    }
}

/// Refits every solid color and gradient stop of `scene` to `source` by least squares over the
/// anti-aliased, paint-ordered render. Keeps the old colors unless the fit lowers the error.
pub fn recolor(scene: &mut Scene, source: &Raster) {
    let mut solids: Vec<[u8; 3]> = Vec::new();
    let paints = scene
        .background
        .iter()
        .chain(scene.layers.iter().map(|l| &l.paint));
    for &p in paints {
        if let Paint::Solid(c) = p
            && !solids.contains(&c)
        {
            solids.push(c);
        }
    }
    let mut base = Vec::new();
    let mut count = solids.len();
    for g in &scene.gradients {
        base.push(count);
        count += g.stops.len();
    }
    let slots = Slots {
        solids,
        base,
        count,
    };
    let flats: Vec<Flat> = scene
        .layers
        .iter()
        .flat_map(|l| l.items.iter().map(move |it| (it, l.paint)))
        .collect::<Vec<_>>()
        .into_iter()
        .map(|(it, p)| flat_item(it, p))
        .collect();
    let h = source.height;
    let band = (h.div_ceil(32)).max(16);
    let parts: Vec<(Normal, Sparse)> = par::map_range(h.div_ceil(band), |k| {
        normal_band(
            scene,
            &slots,
            &flats,
            source,
            k * band,
            ((k + 1) * band).min(h),
        )
    });
    let mut normal = Normal::new(slots.count);
    let mut seam = Sparse(vec![Vec::new(); slots.count]);
    for (part, s) in &parts {
        normal.merge(part);
        seam.merge(s);
    }
    // Current colors, then the ridge-regularized solve pulled toward them.
    let mut old = vec![[0f64; 3]; slots.count];
    for (i, c) in slots.solids.iter().enumerate() {
        old[i] = c.map(f64::from);
    }
    for (k, g) in scene.gradients.iter().enumerate() {
        for (j, s) in g.stops.iter().enumerate() {
            old[slots.base[k] + j] = s.color.map(f64::from);
        }
    }
    let old_data_sse = normal.sse(&old);
    normal.a.merge(&seam);
    let new: Vec<[f64; 3]> = normal
        .solve(&old)
        .iter()
        .map(|c| c.map(|v| v.round().clamp(0.0, 255.0)))
        .collect();
    let seam_quad = |x: &[[f64; 3]]| -> f64 { dot(x, &seam.mul(x, 0.0)).iter().sum() };
    let new_data_sse = normal.sse(&new) - seam_quad(&new);
    if new_data_sse >= old_data_sse {
        return;
    }
    let solid = |c: [u8; 3]| new[slots.solid(c)].map(|v| v as u8);
    if let Some(Paint::Solid(c)) = &mut scene.background {
        *c = solid(*c);
    }
    for l in &mut scene.layers {
        if let Paint::Solid(c) = &mut l.paint {
            *c = solid(*c);
        }
    }
    // Palette entries follow the solid paints drawn from them.
    for c in &mut scene.palette {
        if slots.solids.contains(c) {
            *c = solid(*c);
        }
    }
    for (k, g) in scene.gradients.iter_mut().enumerate() {
        for (j, s) in g.stops.iter_mut().enumerate() {
            s.color = new[slots.base[k] + j].map(|v| v as f32);
        }
    }
}

/// Composites rows `y0..y1` in paint order and accumulates their normal equations and soft-seam
/// continuity terms.
fn normal_band(
    scene: &Scene,
    slots: &Slots,
    flats: &[Flat],
    source: &Raster,
    y0: usize,
    y1: usize,
) -> (Normal, Sparse) {
    let w = source.width;
    let rows = y1 - y0;
    let mut ids = vec![[usize::MAX; MAX_LAYERS]; w * rows];
    let mut wts = vec![[0f32; MAX_LAYERS]; w * rows];
    let track_seams = !scene.gradients.is_empty();
    let mut owner = if track_seams {
        vec![u32::MAX; w * rows]
    } else {
        Vec::new()
    };
    let center = |x: usize, y: usize| [x as f32 + 0.5, y as f32 + 0.5];
    let mut paint = |k: usize, cov: f32, tag: u32, basis: [(usize, f32); 2]| {
        let (id, wt) = (&mut ids[k], &mut wts[k]);
        if cov >= 1.0 {
            *id = [usize::MAX; MAX_LAYERS];
            *wt = [0.0; MAX_LAYERS];
        } else {
            for v in wt.iter_mut() {
                *v *= 1.0 - cov;
            }
        }
        if track_seams {
            owner[k] = if cov >= 0.99 { tag } else { u32::MAX };
        }
        for (s, f) in basis {
            if s == usize::MAX || f <= 0.0 {
                continue;
            }
            let add = cov * f;
            if let Some(j) = id.iter().position(|&e| e == s) {
                wt[j] += add;
            } else {
                let j = (0..MAX_LAYERS)
                    .min_by(|&a, &b| {
                        let key = |j: usize| if id[j] == usize::MAX { -1.0 } else { wt[j] };
                        key(a).total_cmp(&key(b))
                    })
                    .unwrap_or(0);
                if id[j] == usize::MAX || wt[j] < add {
                    id[j] = s;
                    wt[j] = add;
                }
            }
        }
    };
    if let Some(bg) = scene.background {
        let tag = slots.paint_tag(bg);
        for y in 0..rows {
            for x in 0..w {
                paint(
                    y * w + x,
                    1.0,
                    tag,
                    slots.basis(scene, bg, center(x, y0 + y)),
                );
            }
        }
    }
    for f in flats {
        let (bx0, by0) = (f.bbox[0].max(0) as usize, f.bbox[1].max(y0 as i64) as usize);
        let (bx1, by1) = (
            (f.bbox[2].max(0) as usize).min(w),
            (f.bbox[3].max(0) as usize).min(y1),
        );
        if bx0 >= bx1 || by0 >= by1 {
            continue;
        }
        let (cw, ch) = (bx1 - bx0, by1 - by0);
        let mut cov = Coverage::new(bx0 as i64, by0 as i64, cw, ch);
        for &(a, b) in &f.edges {
            cov.line(a, b);
        }
        let cov = cov.finish(f.evenodd);
        let tag = slots.paint_tag(f.paint);
        for y in 0..ch {
            for x in 0..cw {
                let c = cov[y * cw + x];
                if c > 1e-4 {
                    let (px, py) = (bx0 + x, by0 + y);
                    paint(
                        (py - y0) * w + px,
                        c.min(1.0),
                        tag,
                        slots.basis(scene, f.paint, center(px, py)),
                    );
                }
            }
        }
    }
    let mut out = Normal::new(slots.count);
    for y in 0..rows {
        for x in 0..w {
            let i = (y0 + y) * w + x;
            if !source.opaque[i] {
                continue;
            }
            let k = y * w + x;
            let total: f32 = wts[k].iter().sum();
            // Uncovered paint shows white, as the page renders it.
            let s = source.rgb[i].map(|v| v as f64 - (1.0 - total as f64).max(0.0) * 255.0);
            out.observe(ids[k], wts[k], s);
        }
    }
    let mut seam = Sparse(vec![Vec::new(); slots.count]);
    if track_seams {
        let n_solids = slots.solids.len() as u32;
        let eval = |p: Paint, pt: P| -> [f64; 3] {
            match p {
                Paint::Solid(c) => c.map(f64::from),
                Paint::Rgba([r, g, b, _]) => [r, g, b].map(f64::from),
                Paint::Gradient(g) => scene.gradients[g].color_at(pt).map(f64::from),
            }
        };
        let sq = |a: [f64; 3], b: [f64; 3]| -> f64 {
            (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
        };
        let mut try_seam = |t1: u32, t2: u32, i1: usize, i2: usize, mid: P| {
            if t1 == u32::MAX || t2 == u32::MAX || t1 == t2 || (t1 < n_solids && t2 < n_solids) {
                return;
            }
            if !source.opaque[i1] || !source.opaque[i2] {
                return;
            }
            let s1 = source.rgb[i1].map(f64::from);
            let s2 = source.rgb[i2].map(f64::from);
            if sq(s1, s2) > SEAM_SRC_MAX_SQ {
                return;
            }
            let (p1, p2) = (slots.paint_of(t1), slots.paint_of(t2));
            if sq(eval(p1, mid), eval(p2, mid)) > SEAM_PAINT_MAX_SQ {
                return;
            }
            seam.add_diff(
                slots.basis(scene, p1, mid),
                slots.basis(scene, p2, mid),
                SEAM_WEIGHT,
            );
        };
        for y in 0..rows {
            let gy = y0 + y;
            for x in 0..w {
                let k = y * w + x;
                let t = owner[k];
                if t != u32::MAX {
                    if x + 1 < w && owner[k + 1] != u32::MAX {
                        try_seam(
                            t,
                            owner[k + 1],
                            gy * w + x,
                            gy * w + x + 1,
                            [x as f32 + 1.0, gy as f32 + 0.5],
                        );
                    }
                    if y + 1 < rows && owner[k + w] != u32::MAX {
                        try_seam(
                            t,
                            owner[k + w],
                            gy * w + x,
                            (gy + 1) * w + x,
                            [x as f32 + 0.5, gy as f32 + 1.0],
                        );
                    }
                } else {
                    // Anti-aliased seam pixel between two pure paint interiors.
                    if x > 0 && x + 1 < w {
                        try_seam(
                            owner[k - 1],
                            owner[k + 1],
                            gy * w + x - 1,
                            gy * w + x + 1,
                            center(x, gy),
                        );
                    }
                    if y > 0 && y + 1 < rows {
                        try_seam(
                            owner[k - w],
                            owner[k + w],
                            (gy - 1) * w + x,
                            (gy + 1) * w + x,
                            center(x, gy),
                        );
                    }
                }
            }
        }
    }
    (out, seam)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gradients::{Geometry, Stop};
    use crate::segment::Region;
    use crate::svg::Layer;

    fn raster(w: usize, h: usize, f: impl Fn(usize, usize) -> [u8; 3]) -> Raster {
        Raster {
            width: w,
            height: h,
            rgb: (0..w * h).map(|i| f(i % w, i / w)).collect(),
            opaque: vec![true; w * h],
        }
    }

    fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Curve {
        Curve {
            start: [x0, y0],
            segs: vec![
                Seg::Line([x1, y0]),
                Seg::Line([x1, y1]),
                Seg::Line([x0, y1]),
            ],
        }
    }

    fn item(c: Curve) -> Item {
        Item {
            subpaths: vec![c],
            evenodd: false,
            stroke: None,
            prim: None,
        }
    }

    #[test]
    fn coverage_is_exact_area() {
        // A triangle covering half of pixel (1, 1) and all of nothing else.
        let mut cov = Coverage::new(0, 0, 3, 3);
        let tri = [[1.0, 1.0], [2.0, 1.0], [2.0, 2.0]];
        for k in 0..3 {
            cov.line(tri[k], tri[(k + 1) % 3]);
        }
        let c = cov.finish(false);
        for (i, v) in c.iter().enumerate() {
            let want = if i == 4 { 0.5 } else { 0.0 };
            assert!((v - want).abs() < 1e-5, "pixel {i}: {v}");
        }
        let sparse = coverage_at(&tri, &[(1, 0), (1, 1), (1, 2)]);
        assert!((sparse[1] - 0.5).abs() < 1e-5 && sparse[0].abs() < 1e-5 && sparse[2].abs() < 1e-5);
    }

    #[test]
    fn color_solve_reduces_error_and_recovers_paints() {
        // A flat square and a horizontal gradient band on a gray page, all painted wrong.
        let (w, h) = (48, 40);
        let ramp = Gradient {
            geometry: Geometry::Linear {
                from: [0.0, 0.0],
                to: [48.0, 0.0],
            },
            stops: vec![
                Stop {
                    offset: 0.0,
                    color: [20.0, 40.0, 200.0],
                },
                Stop {
                    offset: 1.0,
                    color: [220.0, 180.0, 20.0],
                },
            ],
        };
        let src = raster(w, h, |x, y| {
            let p = [x as f32 + 0.5, y as f32 + 0.5];
            if (8..24).contains(&x) && (4..20).contains(&y) {
                [40, 90, 160]
            } else if y >= 28 {
                crate::gradients::rgb8(ramp.color_at(p))
            } else {
                [200, 200, 200]
            }
        });
        let mut wrong = ramp.clone();
        wrong.stops[0].color = [60.0, 60.0, 160.0];
        wrong.stops[1].color = [180.0, 200.0, 60.0];
        let mut scene = Scene {
            width: w as u32,
            height: h as u32,
            scale: 1.0,
            grid: None,
            background: Some(Paint::Solid([230, 230, 230])),
            layers: vec![
                Layer {
                    paint: Paint::Solid([60, 60, 60]),
                    items: vec![item(rect(8.0, 4.0, 24.0, 20.0))],
                },
                Layer {
                    paint: Paint::Gradient(0),
                    items: vec![item(rect(0.0, 28.0, 48.0, 40.0))],
                },
            ],
            gradients: vec![wrong],
            palette: vec![[230, 230, 230], [60, 60, 60]],
        };
        recolor(&mut scene, &src);
        assert_eq!(scene.background, Some(Paint::Solid([200, 200, 200])));
        assert_eq!(scene.layers[0].paint, Paint::Solid([40, 90, 160]));
        assert_eq!(scene.palette, [[200, 200, 200], [40, 90, 160]]);
        for (got, want) in scene.gradients[0].stops.iter().zip(&ramp.stops) {
            for c in 0..3 {
                assert!(
                    (got.color[c] - want.color[c]).abs() <= 2.0,
                    "{got:?} vs {want:?}"
                );
            }
        }
    }

    #[test]
    fn recolor_closes_soft_seam_between_abutting_gradients() {
        // One continuous horizontal ramp split across two abutting linear gradients whose stops
        // initially disagree across the seam x = 30.
        let (w, h) = (60, 40);
        let src = raster(w, h, |x, _| {
            let v = (40.0 + 180.0 * (x as f32 + 0.5) / w as f32).round() as u8;
            [v, 180, 60]
        });
        let left = Gradient {
            geometry: Geometry::Linear {
                from: [0.0, 0.0],
                to: [30.0, 0.0],
            },
            stops: vec![
                Stop {
                    offset: 0.0,
                    color: [40.0, 180.0, 60.0],
                },
                Stop {
                    offset: 1.0,
                    color: [122.0, 180.0, 60.0],
                },
            ],
        };
        let right = Gradient {
            geometry: Geometry::Linear {
                from: [30.0, 0.0],
                to: [60.0, 0.0],
            },
            stops: vec![
                Stop {
                    offset: 0.0,
                    color: [138.0, 180.0, 60.0],
                },
                Stop {
                    offset: 1.0,
                    color: [220.0, 180.0, 60.0],
                },
            ],
        };
        let mut scene = Scene {
            width: w as u32,
            height: h as u32,
            scale: 1.0,
            grid: None,
            background: None,
            layers: vec![
                Layer {
                    paint: Paint::Gradient(0),
                    items: vec![item(rect(0.0, 0.0, 30.0, h as f32))],
                },
                Layer {
                    paint: Paint::Gradient(1),
                    items: vec![item(rect(30.0, 0.0, w as f32, h as f32))],
                },
            ],
            gradients: vec![left, right],
            palette: Vec::new(),
        };
        recolor(&mut scene, &src);
        let a = scene.gradients[0].color_at([30.0, 20.0]);
        let b = scene.gradients[1].color_at([30.0, 20.0]);
        assert!((a[0] - b[0]).abs() <= 2.0, "seam gap {} vs {}", a[0], b[0]);
    }

    /// Dense Gaussian elimination of a small symmetric positive-definite system.
    fn dense_solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
        let n = b.len();
        for k in 0..n {
            let (done, rest) = a.split_at_mut(k + 1);
            let pivot = &done[k];
            for (i, row) in (k + 1..n).zip(rest) {
                let f = row[k] / pivot[k];
                for (v, &p) in row.iter_mut().zip(pivot) {
                    *v -= f * p;
                }
                b[i] -= f * b[k];
            }
        }
        for k in (0..n).rev() {
            let known: f64 = (k + 1..n).map(|j| a[k][j] * b[j]).sum();
            b[k] = (b[k] - known) / a[k][k];
        }
        b
    }

    #[test]
    fn large_sparse_solve_matches_dense_blocks() {
        // 2000 slots in independent blocks of 20, plus one slot no pixel sees. Pixels mix up to
        // four cyclic neighbors of a block, so each block checks against its own dense solve.
        const BLOCK: usize = 20;
        let m = 2001;
        let mut seed = 1u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as f32 / 65_536.0
        };
        let mut normal = Normal::new(m);
        let mut pixels = Vec::new();
        for n in 0..40_000 {
            let (block, at) = (n / BLOCK % 100, n % BLOCK);
            let ids: [usize; MAX_LAYERS] = std::array::from_fn(|k| {
                if k <= n % 3 + 1 {
                    block * BLOCK + (at + k) % BLOCK
                } else {
                    usize::MAX
                }
            });
            let raw = ids.map(|s| {
                if s == usize::MAX {
                    0.0
                } else {
                    random() + 0.05
                }
            });
            let sum: f32 = raw.iter().sum();
            let wts = raw.map(|w| w / sum);
            let target = [0; 3].map(|_| f64::from(random()) * 255.0);
            normal.observe(ids, wts, target);
            pixels.push((ids, wts, target));
        }
        // A slot meets itself and three neighbors on each side, and nothing else is stored.
        assert!(normal.a.0.iter().all(|row| row.len() <= 7));
        let old: Vec<[f64; 3]> = (0..m).map(|i| [(i % 256) as f64; 3]).collect();
        let new = normal.solve(&old);
        assert_eq!(new[m - 1], old[m - 1]);

        for block in 0..100 {
            let range = block * BLOCK..(block + 1) * BLOCK;
            for c in 0..3 {
                let mut a = vec![vec![0.0; BLOCK]; BLOCK];
                for (i, row) in range.clone().zip(&mut a) {
                    for &(j, v) in &normal.a.0[i] {
                        row[j as usize - range.start] = v;
                    }
                    row[i - range.start] += 1.0;
                }
                let b = range.clone().map(|i| normal.b[i][c] + old[i][c]).collect();
                for (i, want) in range.clone().zip(dense_solve(a, b)) {
                    assert!(
                        (new[i][c] - want).abs() < 2e-3,
                        "slot {i}: {} vs {want}",
                        new[i][c]
                    );
                }
            }
        }

        let direct: f64 = pixels
            .iter()
            .flat_map(|&(ids, wts, target)| {
                let new = &new;
                (0..3).map(move |c| {
                    let mix: f64 = ids
                        .into_iter()
                        .zip(wts)
                        .filter(|&(s, _)| s != usize::MAX)
                        .map(|(s, w)| f64::from(w) * new[s][c])
                        .sum();
                    (target[c] - mix).powi(2)
                })
            })
            .sum();
        assert!((normal.sse(&new) - direct).abs() < 1e-9 * direct);
        assert!(normal.sse(&new) < normal.sse(&old));
    }

    #[test]
    fn fixed_palette_stays_locked() {
        // A soft gray disc whose best paint is not in the palette.
        let (w, h) = (64u32, 64u32);
        let mut rgba = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let d = ((x as f32 - 31.5).powi(2) + (y as f32 - 31.5).powi(2)).sqrt();
                let t = (20.0 - d).clamp(0.0, 1.0);
                let v = (255.0 - t * 135.0).round() as u8;
                rgba.extend([v, v, v, 255]);
            }
        }
        let image = crate::Image::new(w, h, rgba).expect("image");
        let palette = vec![[255, 255, 255], [100, 100, 100]];
        let out = crate::trace(
            &image,
            &crate::Options {
                detail: Some(crate::Detail::Ultra),
                colors: Some(crate::Colors::Fixed(palette)),
                ..crate::Options::default()
            },
        );
        let fills: Vec<&str> = out
            .svg
            .match_indices("fill=\"#")
            .map(|(i, _)| &out.svg[i + 7..i + 13])
            .collect();
        assert!(!fills.is_empty());
        assert!(
            fills.iter().all(|&f| f == "ffffff" || f == "646464"),
            "{fills:?}"
        );
    }

    /// A vertical edge between dark (left) and light (right) at `edge` px, box-filtered.
    fn edge_scene(edge: f32) -> (Raster, Segmentation) {
        let (w, h) = (24, 32);
        let dark = [20.0, 30.0, 40.0];
        let light = [230.0, 220.0, 200.0];
        let src = raster(w, h, |x, _| {
            let t = (x as f32 + 1.0 - edge).clamp(0.0, 1.0);
            [0, 1, 2].map(|c| (dark[c] + (light[c] - dark[c]) * t).round() as u8)
        });
        let region: Vec<u32> = (0..w * h)
            .map(|i| u32::from((i % w) as f32 + 0.5 >= edge))
            .collect();
        let regions = (0..2)
            .map(|r| Region {
                label: r as u16,
                area: region.iter().filter(|&&id| id == r).count() as u32,
                touches_border: true,
                bbox: [0, 0, w as u32 - 1, h as u32 - 1],
            })
            .collect();
        let seg = Segmentation {
            width: w,
            height: h,
            region,
            regions,
        };
        (src, seg)
    }

    #[test]
    fn nudge_is_error_gated() {
        let palette: [[u8; 3]; 2] = [[20, 30, 40], [230, 220, 200]];
        // Walking down at x = 10, the right-hand normal points to -x: the dark region 0.
        let points: Vec<P> = (0..=32).map(|y| [10.0, y as f32]).collect();
        let fixed = vec![0, 32];
        let shape = Shape {
            curve: fit(&points, &fixed, 0.2),
            points,
            fixed,
            prim: None,
        };
        let sides = [1, 0];
        let mut moved = 0;
        for edge in [10.0, 10.2, 10.45, 9.7] {
            let (src, seg) = edge_scene(edge);
            let paint = |r: u32, _: P| palette[r as usize].map(f32::from);
            let ctx = Ctx {
                seg: &seg,
                source: &src,
                paint: &paint,
                fit_tol: 0.2,
            };
            match propose(&shape, sides, false, &ctx, 1.0) {
                None => assert!((edge - 10.0).abs() < 0.25, "edge {edge} left unmoved"),
                Some((pts, curve)) => {
                    moved += 1;
                    let (before, after) =
                        scores(&ctx, &flatten(&shape.curve), &flatten(&curve), sides, false);
                    assert!(after < before, "edge {edge}: {after} >= {before}");
                    // Mid-chain points head toward the true edge.
                    let x = pts[16][0];
                    assert!(
                        (x - edge).abs() < (10.0 - edge).abs(),
                        "edge {edge}: moved to {x}"
                    );
                }
            }
        }
        assert!(moved >= 2);
    }

    #[test]
    fn corner_flanks_settle_while_pins_stay() {
        let palette: [[u8; 3]; 2] = [[20, 30, 40], [230, 220, 200]];
        let points: Vec<P> = (0..=32).map(|y| [10.0, y as f32]).collect();
        let fixed = vec![0, 16, 32];
        let shape = Shape {
            curve: fit(&points, &fixed, 0.2),
            points,
            fixed,
            prim: None,
        };
        let (src, seg) = edge_scene(10.4);
        let paint = |r: u32, _: P| palette[r as usize].map(f32::from);
        let ctx = Ctx {
            seg: &seg,
            source: &src,
            paint: &paint,
            fit_tol: 0.2,
        };
        let (pts, _) = propose(&shape, [1, 0], false, &ctx, 1.0).expect("a better edge");
        assert_eq!(pts[0], [10.0, 0.0]);
        assert_eq!(pts[16], [10.0, 16.0]);
        assert_eq!(pts[32], [10.0, 32.0]);
        // Two points from the corner, the flank has nearly reached the edge.
        for i in [14, 18] {
            assert!(pts[i][0] > 10.25, "point {i} at {:?}", pts[i]);
        }
    }

    #[test]
    fn small_closed_loop_scores_its_true_outline_best() {
        // A dark disc of radius 2 on light, box-filtered, with regions split at pixel centers.
        let (w, h, c, r) = (16, 16, 8.0f32, 2.0f32);
        let inside = |x: f32, y: f32| (x - c).hypot(y - c) < r;
        let palette: [[f32; 3]; 2] = [[230.0, 220.0, 200.0], [20.0, 30.0, 40.0]];
        let src = raster(w, h, |x, y| {
            let mut cov = 0.0;
            for k in 0..16 {
                let (sx, sy) = ((k % 4) as f32 + 0.5, (k / 4) as f32 + 0.5);
                cov += f32::from(inside(x as f32 + sx / 4.0, y as f32 + sy / 4.0)) / 16.0;
            }
            [0, 1, 2].map(|k| (palette[0][k] + (palette[1][k] - palette[0][k]) * cov).round() as u8)
        });
        let region: Vec<u32> = (0..w * h)
            .map(|i| u32::from(inside((i % w) as f32 + 0.5, (i / w) as f32 + 0.5)))
            .collect();
        let regions = (0..2)
            .map(|id| Region {
                label: id as u16,
                area: region.iter().filter(|&&v| v == id).count() as u32,
                touches_border: id == 0,
                bbox: [0, 0, w as u32 - 1, h as u32 - 1],
            })
            .collect();
        let seg = Segmentation {
            width: w,
            height: h,
            region,
            regions,
        };
        let paint = |id: u32, _: P| palette[id as usize];
        let ctx = Ctx {
            seg: &seg,
            source: &src,
            paint: &paint,
            fit_tol: 0.2,
        };
        // Clockwise on screen keeps the disc on the right; counter-clockwise on the left.
        for (dir, sides) in [(1.0f32, [0, 1]), (-1.0, [1, 0])] {
            let circle = |radius: f32| -> Vec<P> {
                (0..=32)
                    .map(|k| {
                        let a = dir * k as f32 * std::f32::consts::TAU / 32.0;
                        [c + radius * a.cos(), c + radius * a.sin()]
                    })
                    .collect()
            };
            let truth = circle(r);
            for wrong in [1.2, 2.8] {
                let (good, bad) = scores(&ctx, &truth, &circle(wrong), sides, true);
                assert!(good < bad, "dir {dir}, radius {wrong}: {good} >= {bad}");
            }
        }
    }
}
