//! Per-chain geometry: subpixel edge placement, corner pinning, shrink-free smoothing, and
//! least-squares cubic fitting. Each shared chain is shaped exactly once, so both regions that
//! reference it draw the identical curve.

use crate::mesh::{Chain, Mesh};
use crate::options::Params;
use crate::par;
use crate::preprocess::Raster;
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
}

impl Shape {
    fn periodic(&self) -> bool {
        self.fixed.is_empty()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Shaping {
    pub smooth: f32,
    pub fit_tol: f32,
    pub corner_cos: f32,
}

impl Shaping {
    pub fn from_params(p: &Params) -> Self {
        Self {
            smooth: p.smooth,
            fit_tol: p.fit_tol,
            corner_cos: p.corner_cos,
        }
    }
}

pub fn shape_all(
    mesh: &Mesh,
    seg: &Segmentation,
    raster: &Raster,
    palette: &[[u8; 3]],
    s: Shaping,
) -> Vec<Shape> {
    let color = |region: u32| -> Option<[f32; 3]> {
        (region != NONE)
            .then(|| palette[seg.regions[region as usize].label as usize].map(f32::from))
    };
    par::map_range(mesh.chains.len(), |i| {
        let c = &mesh.chains[i];
        let lattice: Vec<P> = c
            .points
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32])
            .collect();
        let target = match (color(c.left), color(c.right)) {
            (Some(a), Some(b)) => subpixel(c, &lattice, seg, raster, a, b),
            _ => lattice,
        };
        shape_polyline(target, c.closed, s)
    })
}

/// Moves each interior lattice vertex along its normal onto the 50% crossing between the two
/// region colors. Pixels are projected onto the color axis `b - a` (0 at `a`, 1 at `b`), the
/// projection is bilinearly interpolated between pixel centers, and the crossing nearest the
/// lattice vertex is found by a short march along the normal.
fn subpixel(
    c: &Chain,
    lattice: &[P],
    seg: &Segmentation,
    raster: &Raster,
    ca: [f32; 3],
    cb: [f32; 3],
) -> Vec<P> {
    let axis = [cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]];
    let len2 = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
    let mut out = lattice.to_vec();
    if len2 < 30.0 * 30.0 {
        return out;
    }
    let (w, h) = (raster.width as i64, raster.height as i64);
    // Projection of a pixel; pixels of third regions read as the nearer side's pure value.
    let field = |px: i64, py: i64| -> f32 {
        let (px, py) = (px.clamp(0, w - 1), py.clamp(0, h - 1));
        let id = seg.at(px, py);
        let p = raster.rgb[(py * w + px) as usize];
        let d = [
            p[0] as f32 - ca[0],
            p[1] as f32 - ca[1],
            p[2] as f32 - ca[2],
        ];
        let t = ((d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2]) / len2).clamp(0.0, 1.0);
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
    const STEP: f32 = 0.125;
    const REACH: i32 = 6;
    let n = lattice.len();
    let range = if c.closed {
        0..n
    } else {
        1..n.saturating_sub(1)
    };
    for i in range {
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
        }
    }
    out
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
    let target = pts.clone();
    smooth(&mut pts, &target, &fixed, s.smooth);
    let curve = fit(&pts, &fixed, s.fit_tol);
    Shape {
        points: pts,
        fixed,
        curve,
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

/// Indices whose turn is sharp at both a fine and a coarse scale, after non-maximum suppression.
fn corners(pts: &[P], closed: bool, thr: f32) -> Vec<usize> {
    let n = pts.len();
    if n < 5 {
        return Vec::new();
    }
    let score: Vec<f32> = (0..n)
        .map(|i| turn_cos(pts, i, 1.5, closed).max(turn_cos(pts, i, 3.5, closed)))
        .collect();
    let mut out = Vec::new();
    for i in 0..n {
        if score[i] >= thr {
            continue;
        }
        let window = 3isize;
        let is_max = (-window..=window).all(|o| {
            if o == 0 {
                return true;
            }
            let j = i as isize + o;
            let j = if closed {
                j.rem_euclid(n as isize) as usize
            } else if j < 0 || j >= n as isize {
                return true;
            } else {
                j as usize
            };
            score[i] < score[j] || (score[i] == score[j] && o > 0)
        });
        if is_max {
            out.push(i);
        }
    }
    out
}

const TAUBIN_LAMBDA: f32 = 0.6307;
const TAUBIN_MU: f32 = -0.6732;

/// Taubin lambda/mu smoothing with a light tether to the measured points. Pinned indices stay put.
fn smooth(pts: &mut [P], target: &[P], fixed: &[usize], amount: f32) {
    let n = pts.len();
    if n < 3 {
        return;
    }
    let periodic = fixed.is_empty();
    let mut pinned = vec![false; n];
    for &i in fixed {
        pinned[i] = true;
    }
    let iters = 1 + (amount * 20.0).round() as usize;
    let tether = 0.01 + 0.08 * (1.0 - amount);
    let mut prev = pts.to_vec();
    for _ in 0..iters {
        for factor in [TAUBIN_LAMBDA, TAUBIN_MU] {
            prev.copy_from_slice(pts);
            for i in 0..n {
                if pinned[i] {
                    continue;
                }
                let (a, b) = if periodic {
                    (prev[(i + n - 1) % n], prev[(i + 1) % n])
                } else {
                    (prev[i - 1], prev[i + 1])
                };
                for k in 0..2 {
                    pts[i][k] = prev[i][k] + factor * ((a[k] + b[k]) * 0.5 - prev[i][k]);
                }
            }
        }
        for i in 0..n {
            if !pinned[i] {
                for k in 0..2 {
                    pts[i][k] += tether * (target[i][k] - pts[i][k]);
                }
            }
        }
    }
}

/// Fits spans between pinned indices; a periodic polyline is fitted as one closed span.
pub fn fit(pts: &[P], fixed: &[usize], tol: f32) -> Curve {
    let mut segs = Vec::new();
    if fixed.is_empty() {
        let n = pts.len();
        let mut closed = pts.to_vec();
        closed.push(pts[0]);
        let t = normalize(sub(
            pts[TANGENT_REACH.min(n - 1)],
            pts[n - TANGENT_REACH.min(n - 1)],
        ));
        fit_span(&closed, Some(t), Some([-t[0], -t[1]]), tol, &mut segs);
    } else {
        for w in fixed.windows(2) {
            fit_span(&pts[w[0]..=w[1]], None, None, tol, &mut segs);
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

fn fit_span(d: &[P], t1: Option<P>, t2: Option<P>, tol: f32, out: &mut Vec<Seg>) {
    let n = d.len();
    let (a, b) = (d[0], d[n - 1]);
    if n <= 2 || (dist(a, b) > 1e-6 && d.iter().all(|&p| seg_dist(p, a, b) <= line_tol(tol))) {
        out.push(Seg::Line(b));
        return;
    }
    let t1 = t1.unwrap_or_else(|| end_tangent(d, false));
    let t2 = t2.unwrap_or_else(|| end_tangent(d, true));
    fit_cubic(d, t1, t2, tol * tol, 0, out);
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

/// Schneider-style recursive fit: least-squares handle lengths for fixed end tangents,
/// Newton-Raphson reparameterization when close, and a split at the worst point otherwise.
fn fit_cubic(d: &[P], t1: P, t2: P, err2: f32, depth: u32, out: &mut Vec<Seg>) {
    let n = d.len();
    let (a, b) = (d[0], d[n - 1]);
    if n == 2 {
        let l = dist(a, b) / 3.0;
        push_cubic(
            [a, add(a, scale(t1, l)), add(b, scale(t2, l)), b],
            err2.sqrt(),
            out,
        );
        return;
    }
    let mut u = chord_params(d);
    let mut bz = least_squares(d, &u, t1, t2);
    let (mut worst, mut split) = max_error(d, &bz, &u);
    if worst <= err2 {
        push_cubic(bz, err2.sqrt(), out);
        return;
    }
    // Near misses (within 2x tolerance) are usually rescued by a better parameterization.
    if worst <= err2 * 4.0 {
        for _ in 0..4 {
            reparameterize(d, &mut u, &bz);
            bz = least_squares(d, &u, t1, t2);
            (worst, split) = max_error(d, &bz, &u);
            if worst <= err2 {
                push_cubic(bz, err2.sqrt(), out);
                return;
            }
        }
    }
    if depth > 32 || n < 4 {
        push_cubic(bz, err2.sqrt(), out);
        return;
    }
    let reach = TANGENT_REACH.min(split).min(n - 1 - split);
    let tc = normalize(sub(d[split - reach], d[split + reach]));
    fit_cubic(&d[..=split], t1, tc, err2, depth + 1, out);
    fit_cubic(&d[split..], [-tc[0], -tc[1]], t2, err2, depth + 1, out);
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

fn max_error(d: &[P], bz: &[P; 4], u: &[f32]) -> (f32, usize) {
    let n = d.len();
    let mut worst = (0f32, n / 2);
    for i in 1..n - 1 {
        let e = {
            let p = bezier(bz, u[i]);
            (p[0] - d[i][0]).powi(2) + (p[1] - d[i][1]).powi(2)
        };
        if e >= worst.0 {
            worst = (e, i);
        }
    }
    (worst.0, worst.1.clamp(1, n - 2))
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

/// Offsets a shaped chain sideways (toward its right region when `right` is set) by `amount`,
/// tapering to zero at either end when requested, then refits it.
pub fn offset(
    shape: &Shape,
    right: bool,
    amount: f32,
    taper_start: bool,
    taper_end: bool,
    tol: f32,
) -> Curve {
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
    let moved: Vec<P> = (0..n)
        .map(|i| {
            let prev = if i > 0 {
                Some(pts[i - 1])
            } else if periodic {
                Some(pts[n - 1])
            } else {
                None
            };
            let next = if i + 1 < n {
                Some(pts[i + 1])
            } else if periodic {
                Some(pts[0])
            } else {
                None
            };
            let normal = |a: P, b: P| {
                let t = normalize(sub(b, a));
                [-t[1], t[0]]
            };
            let (n_in, n_out) = (
                prev.map(|p| normal(p, pts[i])),
                next.map(|q| normal(pts[i], q)),
            );
            let nrm = match (n_in, n_out) {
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
        .collect();
    fit(&moved, &shape.fixed, tol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{build, tests::seg_from};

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
        let moved = subpixel(chain, &lattice, &seg, &raster, [0.0; 3], [255.0; 3]);
        for p in &moved[1..moved.len() - 1] {
            assert!((p[0] - 4.7).abs() < 0.12, "x = {}", p[0]);
        }
        // Junction endpoints never move.
        assert_eq!(moved[0], lattice[0]);
        assert_eq!(moved[moved.len() - 1], lattice[lattice.len() - 1]);
    }

    fn shaping() -> Shaping {
        Shaping {
            smooth: 0.4,
            fit_tol: 0.4,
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
            cubic >= 4 && sh.curve.segs.len() <= 32,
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
    fn offset_moves_toward_requested_side_and_tapers() {
        let pts: Vec<P> = (0..=20).map(|i| [i as f32, 0.0]).collect();
        let sh = shape_polyline(pts, false, shaping());
        // Walking east, the right side is +y in image space.
        let c = offset(&sh, true, 0.4, true, true, 0.2);
        assert_eq!(c.start, [0.0, 0.0]);
        assert_eq!(c.end(), [20.0, 0.0]);
        let mid = sample(&c, 8)
            .into_iter()
            .map(|p| p[1])
            .fold(f32::MIN, f32::max);
        assert!((mid - 0.4).abs() <= 0.2, "{mid}");
        let c = offset(&sh, false, 0.4, false, false, 0.2);
        assert!((c.start[1] + 0.4).abs() < 1e-5);
    }
}
