//! Per-chain geometry: subpixel edge placement, corner pinning, shrink-free smoothing, and
//! least-squares cubic fitting. Each shared chain is shaped exactly once, so both regions that
//! reference it draw the identical curve.

use crate::gradients::Gradient;
use crate::mesh::{Chain, Mesh};
use crate::options::Params;
use crate::par;
use crate::preprocess::Raster;
use crate::primitives::{self, Primitive, signed_area2};
use crate::segment::{NONE, Segmentation};

pub type P = [f32; 2];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Seg {
    Line(P),
    Cubic(P, P, P),
}

impl Seg {
    pub fn end(&self) -> P {
        match *self {
            Seg::Line(p) | Seg::Cubic(_, _, p) => p,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Curve {
    pub start: P,
    pub segs: Vec<Seg>,
}

impl Curve {
    pub fn end(&self) -> P {
        self.segs.last().map_or(self.start, Seg::end)
    }

    /// The same geometry traversed backwards.
    pub fn reversed(&self) -> Curve {
        let mut segs = Vec::with_capacity(self.segs.len());
        let mut from = self.start;
        let mut starts = Vec::with_capacity(self.segs.len());
        for s in &self.segs {
            starts.push(from);
            from = s.end();
        }
        for (s, &begin) in self.segs.iter().zip(&starts).rev() {
            segs.push(match *s {
                Seg::Line(_) => Seg::Line(begin),
                Seg::Cubic(c1, c2, _) => Seg::Cubic(c2, c1, begin),
            });
        }
        Curve {
            start: self.end(),
            segs,
        }
    }
}

/// A shaped chain: smoothed points, pinned indices, and the fitted curve.
#[derive(Clone, Debug)]
pub struct Shape {
    pub points: Vec<P>,
    /// Sorted pinned indices. Open polylines always pin both ends. Empty means periodic.
    pub fixed: Vec<usize>,
    pub curve: Curve,
    /// Set when a closed chain snapped to a geometric primitive; `curve` is then its outline.
    pub prim: Option<Primitive>,
}

impl Shape {
    fn periodic(&self) -> bool {
        self.fixed.is_empty()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Shaping {
    /// Gaussian fairing sigma, in points (~px).
    pub sigma: f32,
    pub fit_tol: f32,
    pub corner_cos: f32,
}

impl Shaping {
    pub fn from_params(p: &Params) -> Self {
        Self {
            sigma: Self::sigma(p.smooth),
            fit_tol: p.fit_tol,
            corner_cos: p.corner_cos,
        }
    }

    fn sigma(smooth: f32) -> f32 {
        0.4 + 2.5 * smooth
    }

    /// Strong fairing can erase narrow bends before edge polish sees them.
    /// Tighten the fit only where the image resolved subpixel crossings.
    fn photo_edge(mut self, placed_fraction: f32, fine: bool) -> Self {
        if fine {
            self.fit_tol *= 1.0 - 0.35 * placed_fraction;
            self.sigma -= 0.8 * placed_fraction * (self.sigma - Self::sigma(0.0)).max(0.0);
        } else {
            let extra = (self.sigma - Self::sigma(0.5)).max(0.0);
            self.sigma -= 0.75 * placed_fraction * extra;
        }
        self
    }
}

/// Side paint contrast (sRGB distance) under which a long gradient seam gets stronger fairing
/// and a looser cubic tolerance: below this threshold, boundaries are near-invisible iso-contours
/// of a smooth ramp that neither subpixel placement nor nudging will move, so fitting their raw
/// staircase tightly only wastes cubics on jagged wobble. Short chains and real edges stay untouched.
const SOFT_SEAM_CONTRAST: f32 = 12.0;
const SOFT_SEAM_MIN_LEN: usize = 40;
const SOFT_SEAM_SAMPLES: usize = 16;

/// Paint contrast (maximum sRGB distance across samples along `lattice`) between two sides.
fn chain_contrast(lattice: &[P], sides: &impl Fn(P) -> ([f32; 3], [f32; 3])) -> f32 {
    let n = lattice.len();
    if n == 0 {
        return f32::INFINITY;
    }
    let step = n.div_ceil(SOFT_SEAM_SAMPLES).max(1);
    let mut best = 0f32;
    for p in lattice.iter().step_by(step) {
        let (ca, cb) = sides(*p);
        let d2 = (cb[0] - ca[0]).powi(2) + (cb[1] - ca[1]).powi(2) + (cb[2] - ca[2]).powi(2);
        best = best.max(d2);
    }
    best.sqrt()
}

/// Scales fairing and fit tolerance for a low-contrast gradient seam; real edges stay untouched.
fn seam_shaping(s: Shaping, contrast: f32) -> Shaping {
    if contrast >= SOFT_SEAM_CONTRAST {
        return s;
    }
    let soft = ((SOFT_SEAM_CONTRAST - contrast) / SOFT_SEAM_CONTRAST).clamp(0.0, 1.0);
    Shaping {
        sigma: s.sigma * (1.0 + 1.0 * soft),
        fit_tol: s.fit_tol * (1.0 + 1.0 * soft),
        // Avoid pinning noisy staircase kinks as hard corners on near-invisible iso-contours.
        corner_cos: if soft > 0.5 { -1.0 } else { s.corner_cos },
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum EdgeDetail {
    Standard,
    Photo,
    Fine,
}

pub fn shape_all(
    mesh: &Mesh,
    seg: &Segmentation,
    raster: &Raster,
    palette: &[[u8; 3]],
    fills: &[Option<Gradient>],
    s: Shaping,
    detail: EdgeDetail,
) -> Vec<Shape> {
    // A side's paint at a point: its gradient there, or its flat palette color.
    let paint = |region: u32, p: P| -> [f32; 3] {
        match &fills[region as usize] {
            Some(g) => g.color_at(p),
            None => palette[seg.regions[region as usize].label as usize].map(f32::from),
        }
    };
    par::map_range(mesh.chains.len(), |i| {
        let c = &mesh.chains[i];
        let lattice: Vec<P> = c
            .points
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32])
            .collect();
        let (target, chain_s) = if c.left != NONE && c.right != NONE {
            let sides = |p: P| (paint(c.left, p), paint(c.right, p));
            let fine = detail == EdgeDetail::Fine;
            let (target, placed) = subpixel(c, &lattice, seg, raster, &sides, fine);
            let s = if detail == EdgeDetail::Standard {
                s
            } else {
                s.photo_edge(placed, fine)
            };
            let chain_s = if lattice.len() >= SOFT_SEAM_MIN_LEN
                && (fills[c.left as usize].is_some() || fills[c.right as usize].is_some())
            {
                seam_shaping(s, chain_contrast(&lattice, &sides))
            } else {
                s
            };
            (target, chain_s)
        } else {
            (lattice, s)
        };
        if c.closed
            && let Some(prim) = primitives::detect(&target)
        {
            return snapped(prim, signed_area2(&target) > 0.0);
        }
        shape_polyline(target, c.closed, chain_s)
    })
}

/// A primitive as a periodic shape, densely sampled so it can still be offset and refit.
fn snapped(prim: Primitive, clockwise: bool) -> Shape {
    let curve = prim.curve(clockwise);
    let mut points = Vec::new();
    let mut from = curve.start;
    for seg in &curve.segs {
        let bz = match *seg {
            Seg::Line(p) => [from, from, p, p],
            Seg::Cubic(a, b, p) => [from, a, b, p],
        };
        for k in 0..16 {
            points.push(bezier(&bz, k as f32 / 16.0));
        }
        from = seg.end();
    }
    Shape {
        points,
        fixed: Vec::new(),
        curve,
        prim: Some(prim),
    }
}

/// Moves each interior lattice vertex along its normal onto the 50% crossing between the two
/// region colors. Pixels are projected onto the color axis `b - a` (0 at `a`, 1 at `b`), the
/// projection is bilinearly interpolated between pixel centers, and the crossing nearest the
/// lattice vertex is found by a short march along the normal. Also returns the
/// fraction of movable vertices with a resolved crossing.
fn subpixel(
    c: &Chain,
    lattice: &[P],
    seg: &Segmentation,
    raster: &Raster,
    sides: &dyn Fn(P) -> ([f32; 3], [f32; 3]),
    fine: bool,
) -> (Vec<P>, f32) {
    let mut out = lattice.to_vec();
    let (w, h) = (raster.width as i64, raster.height as i64);
    const STEP: f32 = 0.125;
    const REACH: i32 = 6;
    let n = lattice.len();
    let range = if c.closed {
        0..n
    } else {
        1..n.saturating_sub(1)
    };
    let movable = range.len();
    let mut placed = 0;
    for i in range {
        let (ca, cb) = sides(lattice[i]);
        let axis = [cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]];
        let len2 = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
        if len2 < 30.0 * 30.0 {
            continue;
        }
        let project = |px: i64, py: i64| -> f32 {
            let p = raster.rgb[(py * w + px) as usize];
            let d = [
                p[0] as f32 - ca[0],
                p[1] as f32 - ca[1],
                p[2] as f32 - ca[2],
            ];
            ((d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2]) / len2).clamp(0.0, 1.0)
        };
        // Projection of a pixel; pixels of third regions read as the nearer side's pure value.
        let field = |px: i64, py: i64| -> f32 {
            let (px, py) = (px.clamp(0, w - 1), py.clamp(0, h - 1));
            let id = seg.at(px, py);
            let t = project(px, py);
            if id == c.left || id == c.right {
                t
            } else {
                t.round()
            }
        };
        let sample = |x: f32, y: f32| -> f32 {
            let (fx, fy) = (x - 0.5, y - 0.5);
            let (x0, y0) = (fx.floor(), fy.floor());
            let (tx, ty) = (fx - x0, fy - y0);
            let (x0, y0) = (x0 as i64, y0 as i64);
            let top = field(x0, y0) * (1.0 - tx) + field(x0 + 1, y0) * tx;
            let bottom = field(x0, y0 + 1) * (1.0 - tx) + field(x0 + 1, y0 + 1) * tx;
            top * (1.0 - ty) + bottom * ty
        };
        // Projection of an own-region pixel; `None` for third regions and outside the image.
        let own = |px: i64, py: i64| -> Option<f32> {
            if px < 0 || py < 0 || px >= w || py >= h {
                return None;
            }
            let id = seg.at(px, py);
            (id == c.left || id == c.right).then(|| project(px, py))
        };
        // A three-step window gives a stable normal across lattice stairs.
        let k = if c.closed {
            3.min(n / 2)
        } else {
            3.min(i).min(n - 1 - i)
        };
        let t = sub(lattice[(i + k) % n], lattice[(i + n - k) % n]);
        let tl = dot2(t, t).sqrt();
        if tl < 1e-6 {
            continue;
        }
        // Right-hand normal points into the right region, where the projection rises to 1.
        let nrm = [-t[1] / tl, t[0] / tl];
        if let Some(p) = coverage_crossing(lattice[i], nrm, &own, fine) {
            out[i] = p;
            placed += 1;
            continue;
        }
        let at = |s: f32| sample(lattice[i][0] + nrm[0] * s, lattice[i][1] + nrm[1] * s);
        let mut best: Option<f32> = None;
        let mut prev = at(-(REACH as f32) * STEP);
        for j in -REACH + 1..=REACH {
            let s = j as f32 * STEP;
            let v = at(s);
            if prev < 0.5 && v >= 0.5 {
                let cross = s - STEP + STEP * (0.5 - prev) / (v - prev);
                if best.is_none_or(|b| cross.abs() < b.abs()) {
                    best = Some(cross);
                }
            }
            prev = v;
        }
        if let Some(off) = best {
            out[i] = add(lattice[i], scale(nrm, off));
            placed += 1;
        }
    }
    (out, placed as f32 / movable.max(1) as f32)
}

/// Pixels on each side of a lattice vertex summed by `coverage_crossing`.
const COVERAGE_REACH: i64 = 2;

/// Edge crossing at a lattice vertex from box-filter coverage. Across a straight anti-aliased
/// edge, the summed coverage of a pixel column (for mostly horizontal edges; rows otherwise)
/// equals the exact height of the edge at the column center, whatever the slope's stair
/// pattern. The two columns beside the vertex are averaged to place the edge at its lattice
/// x. Third-region pixels count as pure on their side. `None` when the estimate strays more
/// than a pixel, e.g. across a line thinner than the window.
fn coverage_crossing(
    v: P,
    nrm: P,
    own: &impl Fn(i64, i64) -> Option<f32>,
    fine: bool,
) -> Option<P> {
    let horizontal = nrm[1].abs() >= nrm[0].abs();
    // Unit step across the edge toward the right region (where coverage is 1).
    let toward_b = if horizontal {
        nrm[1] > 0.0
    } else {
        nrm[0] > 0.0
    };
    let (vx, vy) = (v[0] as i64, v[1] as i64);
    let mut total = 0.0;
    for side in [-1, 0] {
        let mut a_extent = 0.0;
        let mut previous = 1.0;
        for k in -COVERAGE_REACH..COVERAGE_REACH {
            let (px, py) = if horizontal {
                (vx + side, vy + k)
            } else {
                (vx + k, vy + side)
            };
            // Pixels before the vertex lie on the left region's side when b is further along.
            let before = k < 0;
            let expected = if before == toward_b { 0.0 } else { 1.0 };
            let t = own(px, py).unwrap_or(expected);
            let coverage = if toward_b { 1.0 - t } else { t };
            // Coverage should fall monotonically across one edge. A reversal
            // includes the far side of a thin stroke. Use the local crossing instead.
            if fine && coverage > previous + 0.15 {
                return None;
            }
            previous = coverage;
            a_extent += coverage;
        }
        total += a_extent;
    }
    let edge = (if horizontal { vy } else { vx }) as f32 - COVERAGE_REACH as f32 + total / 2.0;
    let base = if horizontal { v[1] } else { v[0] };
    if (edge - base).abs() > 1.0 {
        return None;
    }
    Some(if horizontal {
        [v[0], edge]
    } else {
        [edge, v[1]]
    })
}

/// Pins corners, smooths between pins, and fits cubics. Closed chains with corners are
/// rotated to start on a corner and closed explicitly.
pub fn shape_polyline(mut pts: Vec<P>, closed: bool, s: Shaping) -> Shape {
    let mut fixed = corners(&pts, closed, s.corner_cos);
    if closed {
        if let Some(&first) = fixed.first() {
            pts.rotate_left(first);
            let n = pts.len();
            fixed = fixed.iter().map(|&i| (i + n - first) % n).collect();
            fixed.sort_unstable();
            pts.push(pts[0]);
            fixed.push(n);
        }
    } else {
        fixed.insert(0, 0);
        fixed.push(pts.len() - 1);
        fixed.dedup();
    }
    smooth(&mut pts, &fixed, s.sigma);
    let curve = fit(&pts, &fixed, s.fit_tol);
    Shape {
        points: pts,
        fixed,
        curve,
        prim: None,
    }
}

fn dist(a: P, b: P) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

/// Cosine of the turn at `i` measured with arms of at least `r` arc length.
fn turn_cos(pts: &[P], i: usize, r: f32, closed: bool) -> f32 {
    let n = pts.len();
    let walk = |step: isize| -> Option<usize> {
        let (mut j, mut acc) = (i, 0f32);
        loop {
            let nj = j as isize + step;
            let nj = if closed {
                nj.rem_euclid(n as isize) as usize
            } else if nj < 0 || nj >= n as isize {
                return None;
            } else {
                nj as usize
            };
            acc += dist(pts[j], pts[nj]);
            j = nj;
            if j == i {
                return None;
            }
            if acc >= r {
                return Some(j);
            }
        }
    };
    let (Some(j), Some(k)) = (walk(-1), walk(1)) else {
        return 1.0;
    };
    let v1 = [pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]];
    let v2 = [pts[k][0] - pts[i][0], pts[k][1] - pts[i][1]];
    let l = (v1[0] * v1[0] + v1[1] * v1[1]).sqrt() * (v2[0] * v2[0] + v2[1] * v2[1]).sqrt();
    if l < 1e-9 {
        1.0
    } else {
        (v1[0] * v2[0] + v1[1] * v2[1]) / l
    }
}

/// Arm lengths (px) of the fine and coarse turn measurements used for corner detection.
const CORNER_ARMS: [f32; 2] = [3.0, 7.0];

/// Macroscopic corners: turns sharp at both arm scales whose angle does not keep growing with
/// the arm (an arc of radius `R` turns by `s / R`, so its angle doubles when the arm doubles,
/// while a true corner turns by the same angle at every scale). Lattice stairs and pixel-scale
/// bumps are too small to stay sharp at the coarse arm. Survivors pass non-maximum suppression
/// over the coarse arm length.
fn corners(pts: &[P], closed: bool, thr: f32) -> Vec<usize> {
    let n = pts.len();
    if n < 5 {
        return Vec::new();
    }
    let min_angle = thr.clamp(-1.0, 1.0).acos();
    let score: Vec<f32> = (0..n)
        .map(|i| {
            let fine = turn_cos(pts, i, CORNER_ARMS[0], closed)
                .clamp(-1.0, 1.0)
                .acos();
            let coarse = turn_cos(pts, i, CORNER_ARMS[1], closed)
                .clamp(-1.0, 1.0)
                .acos();
            if coarse > 1.25 * fine + 0.05 {
                0.0
            } else {
                fine.min(coarse)
            }
        })
        .collect();
    let window = CORNER_ARMS[1].ceil() as isize;
    let mut out = Vec::new();
    for i in 0..n {
        if score[i] <= min_angle {
            continue;
        }
        let is_max = (-window..=window).all(|o| {
            let j = i as isize + o;
            let j = if closed {
                j.rem_euclid(n as isize) as usize
            } else if j < 0 || j >= n as isize {
                return true;
            } else {
                j as usize
            };
            j == i || score[i] > score[j] || (score[i] == score[j] && o > 0)
        });
        if is_max {
            out.push(i);
        }
    }
    out
}

/// Fairs the polyline between pinned indices with a twiced Gaussian (`2 G(p) - G(G(p))`):
/// stairs and pixel wobble shorter than a few sigma vanish, while the twicing cancels the
/// shrinkage plain Gaussian smoothing causes on curves. Open spans extend past their pinned
/// ends by point reflection, which keeps the ends fixed and straight runs straight.
fn smooth(pts: &mut [P], fixed: &[usize], sigma: f32) {
    let n = pts.len();
    if n < 3 || sigma < 0.05 {
        return;
    }
    let radius = (3.0 * sigma).ceil() as isize;
    let kernel: Vec<f32> = (-radius..=radius)
        .map(|d| (-(d * d) as f32 / (2.0 * sigma * sigma)).exp())
        .collect();
    let norm: f32 = kernel.iter().sum();
    let blur = |src: &[P], periodic: bool| -> Vec<P> {
        let m = src.len() as isize;
        let at = |k: isize| -> P {
            if periodic {
                src[k.rem_euclid(m) as usize]
            } else if k < 0 {
                sub(scale(src[0], 2.0), src[(-k).min(m - 1) as usize])
            } else if k >= m {
                let last = src[(m - 1) as usize];
                sub(scale(last, 2.0), src[(2 * (m - 1) - k).max(0) as usize])
            } else {
                src[k as usize]
            }
        };
        (0..m)
            .map(|i| {
                if !periodic && (i == 0 || i == m - 1) {
                    return src[i as usize];
                }
                let mut acc = [0.0, 0.0];
                for (o, &wt) in (-radius..=radius).zip(&kernel) {
                    acc = add(acc, scale(at(i + o), wt));
                }
                scale(acc, 1.0 / norm)
            })
            .collect()
    };
    let twice = |span: &mut [P], periodic: bool| {
        let g = blur(span, periodic);
        let gg = blur(&g, periodic);
        for ((p, a), b) in span.iter_mut().zip(&g).zip(&gg) {
            *p = sub(scale(*a, 2.0), *b);
        }
    };
    if fixed.is_empty() {
        twice(pts, true);
    } else {
        for w in fixed.windows(2) {
            if w[1] > w[0] + 1 {
                twice(&mut pts[w[0]..=w[1]], false);
            }
        }
    }
}

/// Fits spans between pinned indices; a periodic polyline is fitted as one closed span.
pub fn fit(pts: &[P], fixed: &[usize], tol: f32) -> Curve {
    let mut segs = Vec::new();
    if fixed.is_empty() {
        let mut closed = pts.to_vec();
        closed.push(pts[0]);
        fit_span(&closed, true, tol, &mut segs);
    } else {
        for w in fixed.windows(2) {
            fit_span(&pts[w[0]..=w[1]], false, tol, &mut segs);
        }
    }
    merge_collinear(pts[0], &mut segs);
    Curve {
        start: pts[0],
        segs,
    }
}

fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1]]
}

fn add(a: P, b: P) -> P {
    [a[0] + b[0], a[1] + b[1]]
}

fn scale(a: P, s: f32) -> P {
    [a[0] * s, a[1] * s]
}

fn dot2(a: P, b: P) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

fn normalize(a: P) -> P {
    let l = dot2(a, a).sqrt();
    if l < 1e-12 {
        [1.0, 0.0]
    } else {
        scale(a, 1.0 / l)
    }
}

/// Distance from `p` to the segment `a..b`.
fn seg_dist(p: P, a: P, b: P) -> f32 {
    let ab = sub(b, a);
    let l2 = dot2(ab, ab);
    let t = if l2 < 1e-12 {
        0.0
    } else {
        (dot2(sub(p, a), ab) / l2).clamp(0.0, 1.0)
    };
    dist(p, add(a, scale(ab, t)))
}

fn line_tol(tol: f32) -> f32 {
    (tol * 0.6).min(0.35)
}

/// Fits one span greedily: each cubic reaches as far along the points as it can while it
/// stays within tolerance (gallop, then binary search). Interior joints take the tangent of the
/// faired points there on both sides, so the span is G1 throughout; at pinned ends (corners,
/// junctions) the handles are free. A periodic span is G1 where it closes, too.
fn fit_span(d: &[P], periodic: bool, tol: f32, out: &mut Vec<Seg>) {
    let n = d.len();
    let (a, b) = (d[0], d[n - 1]);
    if n <= 2
        || (!periodic && dist(a, b) > 1e-6 && d.iter().all(|&p| seg_dist(p, a, b) <= line_tol(tol)))
    {
        out.push(Seg::Line(b));
        return;
    }
    // Forward unit tangent of the faired points at index i, when the joint there is smooth.
    let joint = |i: usize| -> Option<P> {
        if i == 0 || i == n - 1 {
            let r = JOINT_REACH.min((n - 1) / 2);
            return periodic.then(|| normalize(sub(d[r], d[n - 1 - r])));
        }
        let r = JOINT_REACH.min(i).min(n - 1 - i);
        Some(normalize(sub(d[i + r], d[i - r])))
    };
    let mut s = 0;
    while s < n - 1 {
        let t_start = joint(s);
        let attempt = |e: usize| fit_one(&d[s..=e], t_start, joint(e).map(|t| [-t[0], -t[1]]), tol);
        let mut good = (s + 1, None);
        let mut step = 4;
        let mut bad = None;
        loop {
            let e = (s + step).min(n - 1);
            match attempt(e) {
                Some(f) => {
                    good = (e, Some(f));
                    if e == n - 1 {
                        break;
                    }
                    step *= 2;
                }
                None => {
                    bad = Some(e);
                    break;
                }
            }
        }
        if let Some(mut hi) = bad {
            let mut lo = good.0;
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                match attempt(mid) {
                    Some(f) => {
                        lo = mid;
                        good = (mid, Some(f));
                    }
                    None => hi = mid,
                }
            }
        }
        let (e, fitted) = good;
        let bz = fitted.unwrap_or_else(|| {
            let (p, q) = (d[s], d[e]);
            [p, lerp(p, q, 1.0 / 3.0), lerp(p, q, 2.0 / 3.0), q]
        });
        push_cubic(bz, tol, out);
        s = e;
    }
}

/// Points on each side of a joint used for its tangent.
const JOINT_REACH: usize = 3;

fn lerp(a: P, b: P, t: f32) -> P {
    add(a, scale(sub(b, a), t))
}

/// Points used on each side when estimating a tangent from smoothed samples.
const TANGENT_REACH: usize = 4;

/// Unit tangent at the start pointing into the span (or at the end pointing back into it).
fn end_tangent(d: &[P], at_end: bool) -> P {
    let n = d.len();
    let k = (n - 1).min(TANGENT_REACH);
    let mut acc = [0.0, 0.0];
    for j in 1..=k {
        let v = if at_end {
            sub(d[n - 1 - j], d[n - 1])
        } else {
            sub(d[j], d[0])
        };
        acc = add(acc, normalize(v));
    }
    normalize(acc)
}

fn bezier(b: &[P; 4], t: f32) -> P {
    let mt = 1.0 - t;
    let (w0, w1, w2, w3) = (mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t);
    [
        w0 * b[0][0] + w1 * b[1][0] + w2 * b[2][0] + w3 * b[3][0],
        w0 * b[0][1] + w1 * b[1][1] + w2 * b[2][1] + w3 * b[3][1],
    ]
}

fn bezier_d1(b: &[P; 4], t: f32) -> P {
    let mt = 1.0 - t;
    let q = [sub(b[1], b[0]), sub(b[2], b[1]), sub(b[3], b[2])];
    let (w0, w1, w2) = (3.0 * mt * mt, 6.0 * mt * t, 3.0 * t * t);
    [
        w0 * q[0][0] + w1 * q[1][0] + w2 * q[2][0],
        w0 * q[0][1] + w1 * q[1][1] + w2 * q[2][1],
    ]
}

fn bezier_d2(b: &[P; 4], t: f32) -> P {
    let q0 = add(sub(b[2], scale(b[1], 2.0)), b[0]);
    let q1 = add(sub(b[3], scale(b[2], 2.0)), b[1]);
    [
        6.0 * ((1.0 - t) * q0[0] + t * q1[0]),
        6.0 * ((1.0 - t) * q0[1] + t * q1[1]),
    ]
}

/// One cubic through `d` with free inner control points: linear least squares for the handles,
/// refined by Newton-Raphson reparameterization. `None` when it misses the max or RMS tolerance.
fn fit_one(d: &[P], t1: Option<P>, t2: Option<P>, tol: f32) -> Option<[P; 4]> {
    let n = d.len();
    if n <= 3 {
        let t1 = t1.unwrap_or_else(|| end_tangent(d, false));
        let t2 = t2.unwrap_or_else(|| end_tangent(d, true));
        return Some(least_squares(d, &chord_params(d), t1, t2));
    }
    let max2 = (MAX_RATIO * tol).powi(2);
    let ok = |bz: &[P; 4], u: &[f32]| within(d, bz, u, tol);
    let mut u = chord_params(d);
    let reach = arc_length(d);
    let mut bz = handles(d, &u, t1, t2, reach)?;
    for it in 0..10 {
        let (pass, worst) = ok(&bz, &u);
        if pass {
            return Some(bz);
        }
        // Far misses that a couple of reparameterizations did not rescue never converge.
        if it >= 2 && worst > max2 * 16.0 {
            return None;
        }
        reparameterize(d, &mut u, &bz);
        bz = handles(d, &u, t1, t2, reach)?;
    }
    ok(&bz, &u).0.then_some(bz)
}

/// A cubic may stray up to `MAX_RATIO * tol` from any faired point while its RMS error stays
/// within `RMS_RATIO * tol`: it averages residual stair ripple instead of chasing it.
const MAX_RATIO: f32 = 2.5;
const RMS_RATIO: f32 = 1.0 / 3.0;

/// Whether a parameterized cubic meets the max and RMS tolerances, and its worst squared error.
fn within(d: &[P], bz: &[P; 4], u: &[f32], tol: f32) -> (bool, f32) {
    let (worst, mean) = errors(d, bz, u);
    (
        worst <= (MAX_RATIO * tol).powi(2) && mean <= (RMS_RATIO * tol).powi(2),
        worst,
    )
}

/// Worst and mean squared distance between the points and their parameterized curve points.
fn errors(d: &[P], bz: &[P; 4], u: &[f32]) -> (f32, f32) {
    let mut worst = 0f32;
    let mut sum = 0f32;
    for (p, &t) in d.iter().zip(u) {
        let q = bezier(bz, t);
        let e = (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2);
        worst = worst.max(e);
        sum += e;
    }
    (worst, sum / d.len() as f32)
}

/// Emits a cubic, collapsing it to a line when both handles hug the chord.
fn push_cubic(bz: [P; 4], tol: f32, out: &mut Vec<Seg>) {
    let lt = line_tol(tol);
    if seg_dist(bz[1], bz[0], bz[3]) <= lt && seg_dist(bz[2], bz[0], bz[3]) <= lt {
        out.push(Seg::Line(bz[3]));
    } else {
        out.push(Seg::Cubic(bz[1], bz[2], bz[3]));
    }
}

fn arc_length(d: &[P]) -> f32 {
    d.windows(2).map(|w| dist(w[0], w[1])).sum()
}

/// Least-squares inner control points for fixed ends and parameters. Each handle is free, or
/// runs along its given unit tangent (`t1` out of the start, `t2` back from the end). Rejects
/// degenerate systems, reversed handles, and handles longer than the arc, which would loop.
fn handles(d: &[P], u: &[f32], t1: Option<P>, t2: Option<P>, reach: f32) -> Option<[P; 4]> {
    let n = d.len();
    let (a, b) = (d[0], d[n - 1]);
    let k = 4 - usize::from(t1.is_some()) - usize::from(t2.is_some());
    let mut m = [[0f32; 5]; 4];
    for (p, &t) in d.iter().zip(u) {
        let mt = 1.0 - t;
        let (b0, b1, b2, b3) = (mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t);
        let mut base = add(scale(a, b0), scale(b, b3));
        let mut cols = [[0f32; 2]; 4];
        let mut c = 0;
        match t1 {
            Some(dir) => {
                base = add(base, scale(a, b1));
                cols[c] = scale(dir, b1);
                c += 1;
            }
            None => {
                cols[c] = [b1, 0.0];
                cols[c + 1] = [0.0, b1];
                c += 2;
            }
        }
        match t2 {
            Some(dir) => {
                base = add(base, scale(b, b2));
                cols[c] = scale(dir, b2);
            }
            None => {
                cols[c] = [b2, 0.0];
                cols[c + 1] = [0.0, b2];
            }
        }
        let r = sub(*p, base);
        for i in 0..k {
            for j in 0..k {
                m[i][j] += dot2(cols[i], cols[j]);
            }
            m[i][4] += dot2(cols[i], r);
        }
    }
    let x = solve(m, k)?;
    let (p1, c) = match t1 {
        Some(dir) => ((x[0] > 0.0).then(|| add(a, scale(dir, x[0])))?, 1),
        None => ([x[0], x[1]], 2),
    };
    let p2 = match t2 {
        Some(dir) => (x[c] > 0.0).then(|| add(b, scale(dir, x[c])))?,
        None => [x[c], x[c + 1]],
    };
    (dist(a, p1) <= reach && dist(b, p2) <= reach).then_some([a, p1, p2, b])
}

/// Solves the leading `k` x `k` system of an augmented matrix by Gaussian elimination with
/// partial pivoting. `None` when it is (nearly) singular.
fn solve(mut m: [[f32; 5]; 4], k: usize) -> Option<[f32; 4]> {
    for c in 0..k {
        let piv = (c..k).max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))?;
        if m[piv][c].abs() < 1e-9 {
            return None;
        }
        m.swap(c, piv);
        for r in c + 1..k {
            let f = m[r][c] / m[c][c];
            let pivot_row = m[c];
            for (v, pv) in m[r][c..].iter_mut().zip(&pivot_row[c..]) {
                *v -= f * pv;
            }
        }
    }
    let mut x = [0f32; 4];
    for r in (0..k).rev() {
        let tail: f32 = (r + 1..k).map(|j| m[r][j] * x[j]).sum();
        x[r] = (m[r][4] - tail) / m[r][r];
    }
    Some(x)
}

fn chord_params(d: &[P]) -> Vec<f32> {
    let mut u = vec![0f32; d.len()];
    for i in 1..d.len() {
        u[i] = u[i - 1] + dist(d[i], d[i - 1]);
    }
    let total = u[d.len() - 1].max(1e-9);
    u.iter_mut().for_each(|v| *v /= total);
    u
}

fn least_squares(d: &[P], u: &[f32], t1: P, t2: P) -> [P; 4] {
    let n = d.len();
    let (a, b) = (d[0], d[n - 1]);
    let (mut c00, mut c01, mut c11, mut x0, mut x1) = (0f32, 0f32, 0f32, 0f32, 0f32);
    for i in 0..n {
        let t = u[i];
        let mt = 1.0 - t;
        let (b0, b1, b2, b3) = (mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t);
        let a0 = scale(t1, b1);
        let a1 = scale(t2, b2);
        c00 += dot2(a0, a0);
        c01 += dot2(a0, a1);
        c11 += dot2(a1, a1);
        let tmp = sub(d[i], add(scale(a, b0 + b1), scale(b, b2 + b3)));
        x0 += dot2(a0, tmp);
        x1 += dot2(a1, tmp);
    }
    let det = c00 * c11 - c01 * c01;
    let seg_len = dist(a, b);
    let (mut al, mut ar) = if det.abs() > 1e-12 {
        ((c11 * x0 - c01 * x1) / det, (c00 * x1 - c01 * x0) / det)
    } else {
        (0.0, 0.0)
    };
    let eps = 1e-6 * seg_len;
    if al < eps || ar < eps || al > 3.0 * seg_len || ar > 3.0 * seg_len {
        al = seg_len / 3.0;
        ar = seg_len / 3.0;
    }
    [a, add(a, scale(t1, al)), add(b, scale(t2, ar)), b]
}

fn reparameterize(d: &[P], u: &mut [f32], bz: &[P; 4]) {
    for (p, t) in d.iter().zip(u.iter_mut()) {
        let q = sub(bezier(bz, *t), *p);
        let q1 = bezier_d1(bz, *t);
        let q2 = bezier_d2(bz, *t);
        let den = dot2(q1, q1) + dot2(q, q2);
        if den.abs() > 1e-12 {
            *t = (*t - dot2(q, q1) / den).clamp(0.0, 1.0);
        }
    }
}

/// Joins consecutive lines whose shared point is (nearly) on the joined line.
fn merge_collinear(start: P, segs: &mut Vec<Seg>) {
    let mut out: Vec<Seg> = Vec::with_capacity(segs.len());
    let mut from = start;
    let mut prev_from = start;
    for &s in segs.iter() {
        if let (Some(Seg::Line(mid)), Seg::Line(end)) = (out.last().copied(), s)
            && seg_dist(mid, prev_from, end) < 0.02
        {
            *out.last_mut().unwrap() = Seg::Line(end);
            from = end;
            continue;
        }
        prev_from = from;
        out.push(s);
        from = s.end();
    }
    *segs = out;
}

/// Offsets a shaped chain's faired points sideways (toward its right region when `right` is
/// set) by `amount`, tapering to zero within a pixel of either end when requested.
pub fn offset_points(
    shape: &Shape,
    right: bool,
    amount: f32,
    taper_start: bool,
    taper_end: bool,
) -> Vec<P> {
    let pts = &shape.points;
    let n = pts.len();
    let periodic = shape.periodic();
    let sign = if right { 1.0 } else { -1.0 };
    let mut arc = vec![0f32; n];
    for i in 1..n {
        arc[i] = arc[i - 1] + dist(pts[i], pts[i - 1]);
    }
    let total = arc[n - 1];
    let ramp = |s: f32| {
        let t = s.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let normal = |a: P, b: P| {
        let t = normalize(sub(b, a));
        [-t[1], t[0]]
    };
    (0..n)
        .map(|i| {
            let prev = (i > 0)
                .then(|| pts[i - 1])
                .or_else(|| periodic.then(|| pts[n - 1]));
            let next = (i + 1 < n)
                .then(|| pts[i + 1])
                .or_else(|| periodic.then(|| pts[0]));
            let nrm = match (
                prev.map(|p| normal(p, pts[i])),
                next.map(|q| normal(pts[i], q)),
            ) {
                (Some(a), Some(b)) => {
                    let m = normalize(add(a, b));
                    scale(m, 1.0 / dot2(m, a).max(0.5))
                }
                (Some(a), None) | (None, Some(a)) => a,
                (None, None) => [0.0, 0.0],
            };
            let mut f = amount * sign;
            if !periodic {
                if taper_start {
                    f *= ramp(arc[i]);
                }
                if taper_end {
                    f *= ramp(total - arc[i]);
                }
            }
            add(pts[i], scale(nrm, f))
        })
        .collect()
}

/// Whether the polyline turns sharply at `i`, measured with arms of `CORNER_ARMS[0]`.
pub fn sharp_at(pts: &[P], i: usize, corner_cos: f32) -> bool {
    turn_cos(pts, i, CORNER_ARMS[0], false) < corner_cos
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{build, tests::seg_from};

    #[test]
    fn fine_crossing_rejects_the_far_edge_of_a_thin_line() {
        let v = [4.0, 4.0];
        let one_pixel = |x, _| Some(if x == 4 { 1.0 } else { 0.0 });
        assert!(coverage_crossing(v, [1.0, 0.0], &one_pixel, true).is_none());
        let step = |x, _| Some(if x >= 4 { 1.0 } else { 0.0 });
        assert_eq!(coverage_crossing(v, [1.0, 0.0], &step, true), Some(v));
    }

    #[test]
    fn subpixel_finds_partial_coverage_edge() {
        // Black | white with column 4 at 30% white: the true edge sits at x = 4.7, while the
        // de-blended labels put the lattice boundary at x = 5.
        let seg = seg_from(&["aaaaabbbbb"; 8]);
        let raster = Raster {
            width: 10,
            height: 8,
            rgb: (0..80)
                .map(|i| match i % 10 {
                    0..4 => [0; 3],
                    4 => [77; 3],
                    _ => [255; 3],
                })
                .collect(),
            opaque: vec![true; 80],
        };
        let mesh = build(&seg);
        let chain = mesh
            .chains
            .iter()
            .find(|c| c.right != NONE)
            .expect("shared chain");
        let lattice: Vec<P> = chain
            .points
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32])
            .collect();
        let (moved, placed) = subpixel(
            chain,
            &lattice,
            &seg,
            &raster,
            &|_| ([0.0; 3], [255.0; 3]),
            true,
        );
        assert_eq!(placed, 1.0);
        for p in &moved[1..moved.len() - 1] {
            assert!((p[0] - 4.7).abs() < 0.12, "x = {}", p[0]);
        }
        // Junction endpoints never move.
        assert_eq!(moved[0], lattice[0]);
        assert_eq!(moved[moved.len() - 1], lattice[lattice.len() - 1]);
    }

    fn shaping() -> Shaping {
        Shaping {
            sigma: 1.4,
            fit_tol: 0.5,
            corner_cos: 0.55,
        }
    }

    fn sample(c: &Curve, steps: usize) -> Vec<P> {
        let mut out = vec![c.start];
        let mut from = c.start;
        for s in &c.segs {
            let bz = match *s {
                Seg::Line(p) => [from, from, p, p],
                Seg::Cubic(a, b, p) => [from, a, b, p],
            };
            for k in 1..=steps {
                out.push(bezier(&bz, k as f32 / steps as f32));
            }
            from = s.end();
        }
        out
    }

    #[test]
    fn ultra_photo_preserves_fine_bends_at_max_smoothing() {
        // A gently rippled, antialiased edge. Measure against its analytic position,
        // not the stair-stepped pixel labels or a particular SVG serialization.
        let edge = |y: f32| 12.0 + 1.5 * (y * std::f32::consts::TAU / 12.0).sin();
        let mut rgb = Vec::new();
        let rows: Vec<String> = (0..48)
            .map(|y| {
                let x_edge = edge(y as f32 + 0.5);
                (0..24)
                    .map(|x| {
                        let coverage = (x as f32 + 1.0 - x_edge).clamp(0.0, 1.0);
                        rgb.push([(255.0 * coverage).round() as u8; 3]);
                        if coverage < 0.5 { 'a' } else { 'b' }
                    })
                    .collect()
            })
            .collect();
        let seg = seg_from(&rows.iter().map(String::as_str).collect::<Vec<_>>());
        let mesh = build(&seg);
        let raster = Raster {
            width: 24,
            height: 48,
            rgb,
            opaque: vec![true; 24 * 48],
        };
        let shared = mesh.chains.iter().position(|c| c.right != NONE).unwrap();
        let shape = |ultra_photo| {
            let s = Shaping {
                sigma: Shaping::sigma(1.0),
                fit_tol: 0.448,
                corner_cos: 0.45,
            };
            shape_all(
                &mesh,
                &seg,
                &raster,
                &[[0; 3], [255; 3]],
                &[None, None],
                s,
                if ultra_photo {
                    EdgeDetail::Fine
                } else {
                    EdgeDetail::Standard
                },
            )
            .swap_remove(shared)
        };
        let error = |s: &Shape| {
            let pts = sample(&s.curve, 32);
            pts.iter().map(|[x, y]| (x - edge(*y)).abs()).sum::<f32>() / pts.len() as f32
        };
        let (full, protected) = (error(&shape(false)), error(&shape(true)));
        assert!(protected < full * 0.8, "{protected} vs {full}");
    }

    #[test]
    fn photo_edge_keeps_default_smoothing_and_unresolved_seams() {
        for smooth in [0.0, 0.5, 1.0] {
            let s = Shaping {
                sigma: Shaping::sigma(smooth),
                ..shaping()
            };
            assert_eq!(s.photo_edge(0.0, false).sigma, s.sigma);
            assert_eq!(s.photo_edge(0.0, true).sigma, s.sigma);
            assert_eq!(s.photo_edge(0.0, true).fit_tol, s.fit_tol);
            if smooth <= 0.5 {
                assert_eq!(s.photo_edge(1.0, false).sigma, s.sigma);
            }
        }
    }

    #[test]
    fn straight_runs_collapse_to_one_line() {
        let pts: Vec<P> = (0..=20).map(|i| [i as f32, 3.0]).collect();
        let sh = shape_polyline(pts, false, shaping());
        assert_eq!(sh.curve.segs, vec![Seg::Line([20.0, 3.0])]);
    }

    #[test]
    fn square_keeps_four_sharp_corners() {
        // Lattice loop around a 10x10 square, counter-clockwise on screen, as the mesh emits it.
        let mut pts = Vec::new();
        for x in (1..=10).rev() {
            pts.push([x as f32, 0.0]);
        }
        for y in 0..10 {
            pts.push([0.0, y as f32]);
        }
        for x in 0..10 {
            pts.push([x as f32, 10.0]);
        }
        for y in (1..=10).rev() {
            pts.push([10.0, y as f32]);
        }
        let sh = shape_polyline(pts, true, shaping());
        assert_eq!(sh.fixed.len(), 5, "four corners plus the closing point");
        assert_eq!(sh.curve.segs.len(), 4);
        assert!(sh.curve.segs.iter().all(|s| matches!(s, Seg::Line(_))));
        for corner in [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]] {
            assert!(
                sh.curve.segs.iter().any(|s| s.end() == corner),
                "{corner:?}"
            );
        }
    }

    #[test]
    fn circle_staircase_fits_smooth_curve_without_corners() {
        // Rasterized boundary of a radius-20 disc traced as a lattice loop.
        let r = 20.0f32;
        let inside = |x: i32, y: i32| {
            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
            fx * fx + fy * fy <= r * r
        };
        let mut pts = Vec::new();
        // Walk the lattice boundary by sampling angles and snapping to the crack path.
        let (mut x, mut y, mut d) = (20i32, 0i32, 3u8);
        let start = (x, y);
        loop {
            pts.push([x as f32, y as f32]);
            let left_inside = |x: i32, y: i32, d: u8| match d {
                0 => inside(x, y - 1) && !inside(x, y),
                1 => inside(x, y) && !inside(x - 1, y),
                2 => inside(x - 1, y) && !inside(x - 1, y - 1),
                _ => inside(x - 1, y - 1) && !inside(x, y - 1),
            };
            d = [(d + 1) % 4, d, (d + 3) % 4]
                .into_iter()
                .find(|&nd| left_inside(x, y, nd))
                .unwrap();
            x += [1, 0, -1, 0][d as usize];
            y += [0, 1, 0, -1][d as usize];
            if (x, y) == start {
                break;
            }
        }
        let sh = shape_polyline(pts, true, shaping());
        assert!(
            sh.fixed.is_empty(),
            "no corners on a circle: {:?}",
            sh.fixed
        );
        let cubic = sh
            .curve
            .segs
            .iter()
            .filter(|s| matches!(s, Seg::Cubic(..)))
            .count();
        assert!(
            cubic >= 3 && sh.curve.segs.len() <= 32,
            "{:?}",
            sh.curve.segs.len()
        );
        for p in sample(&sh.curve, 8) {
            let rr = (p[0] * p[0] + p[1] * p[1]).sqrt();
            assert!((rr - r).abs() < 0.9, "radius {rr}");
        }
    }

    #[test]
    fn reversal_is_exact() {
        let pts: Vec<P> = (0..40)
            .map(|i| [i as f32, (i as f32 * 0.25).sin() * 6.0])
            .collect();
        let sh = shape_polyline(pts, false, shaping());
        let back = sh.curve.reversed();
        assert_eq!(back.start, sh.curve.end());
        assert_eq!(back.end(), sh.curve.start);
        assert_eq!(back.reversed(), sh.curve);
        let mut fwd = sample(&sh.curve, 6);
        fwd.reverse();
        for (a, b) in fwd.iter().zip(sample(&back, 6)) {
            assert!(dist(*a, b) < 1e-4);
        }
    }

    #[test]
    fn smooth_arc_fits_few_cubics_and_straight_run_one_line() {
        // A quarter circle of radius 40 traced as a pixel staircase.
        let mut arc = Vec::new();
        for k in 0..=80 {
            let a = k as f32 / 80.0 * std::f32::consts::FRAC_PI_2;
            let p = [(40.0 * a.cos()).round(), (40.0 * a.sin()).round()];
            if arc.last() != Some(&p) {
                arc.push(p);
            }
        }
        let sh = shape_polyline(arc, false, shaping());
        assert!(sh.curve.segs.len() <= 2, "{:?}", sh.curve.segs);
        for p in sample(&sh.curve, 16) {
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            assert!((r - 40.0).abs() < 0.8, "r = {r}");
        }
        let line: Vec<P> = (0..=30).map(|i| [i as f32, 0.5 * i as f32]).collect();
        let sh = shape_polyline(line, false, shaping());
        assert!(
            matches!(sh.curve.segs[..], [Seg::Line(_)]),
            "{:?}",
            sh.curve.segs
        );
    }

    #[test]
    fn offset_points_moves_sideways_and_tapers() {
        // Walking east then turning south: right side is +y, then -x (image space).
        let mut pts: Vec<P> = (0..=20).map(|i| [i as f32, 0.0]).collect();
        for k in 1..=20 {
            let a = (k as f32 / 20.0) * std::f32::consts::FRAC_PI_2;
            pts.push([20.0 + 20.0 * a.sin(), 20.0 - 20.0 * a.cos()]);
        }
        let shape = shape_polyline(pts.clone(), false, shaping());
        let off = offset_points(&shape, true, 0.5, false, false);
        assert_eq!(off.len(), shape.points.len());
        assert!((off[0][1] - 0.5).abs() < 1e-3);
        let mid = off[10];
        assert!((mid[1] - 0.5).abs() < 1e-3);
        let last = *off.last().unwrap();
        assert!((last[0] - (shape.points.last().unwrap()[0] - 0.5)).abs() < 0.08);

        let tapered = offset_points(&shape, true, 0.5, true, true);
        assert_eq!(tapered[0], shape.points[0]);
        assert_eq!(tapered.last(), shape.points.last());
        // Interior far from both ends still gets the full 0.5 px offset.
        assert!((tapered[10][1] - 0.5).abs() < 1e-3);
    }

    #[test]
    fn low_contrast_gradient_seam_smooths_jagged_staircase() {
        // A wobbly iso-contour meander: high-contrast edges keep tight shaping and corner pins,
        // while a near-invisible gradient seam smooths into fewer segments without pinning kinks.
        let pts: Vec<P> = (0..=120)
            .map(|i| {
                let x = i as f32;
                let wobble = if i % 16 < 8 { 3.5 } else { -3.5 };
                [x, 20.0 + 0.05 * x + wobble]
            })
            .collect();
        let base = Shaping {
            sigma: 1.5,
            fit_tol: 0.36,
            corner_cos: 0.25,
        };
        assert_eq!(seam_shaping(base, 40.0).fit_tol, base.fit_tol);
        assert_eq!(seam_shaping(base, 40.0).sigma, base.sigma);
        let crisp = shape_polyline(pts.clone(), false, seam_shaping(base, 40.0));
        let soft = shape_polyline(pts, false, seam_shaping(base, 3.0));
        assert!(
            soft.curve.segs.len() < crisp.curve.segs.len(),
            "soft {} vs crisp {}",
            soft.curve.segs.len(),
            crisp.curve.segs.len()
        );
        assert_eq!(
            soft.fixed,
            vec![0, 120],
            "only endpoints pinned on soft seam"
        );
    }
}
