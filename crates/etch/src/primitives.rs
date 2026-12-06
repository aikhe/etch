//! Geometric primitive snapping for closed, junction-free chains: axis-aligned circles,
//! ellipses and (rounded) rectangles fitted from polygon moments and extents, accepted only
//! when every measured edge point lies within tolerance of the ideal outline.

use crate::curves::{Curve, P, Seg};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Primitive {
    /// Axis-aligned ellipse; a circle when both radii match.
    Ellipse { center: P, radius: P },
    /// Axis-aligned rectangle with corner radius `r` (0 for sharp corners).
    Rect { min: P, max: P, r: f32 },
}

/// Largest distance (px) an edge point may sit from a snapped outline.
pub const SNAP_TOL: f32 = 0.45;

/// Radii closer than this (px) emit a circle instead of an ellipse.
const CIRCLE_TOL: f32 = 0.25;

/// Snaps a closed polyline of measured edge points to a primitive, or `None`.
pub fn detect(pts: &[P]) -> Option<Primitive> {
    if pts.len() < 12 {
        return None;
    }
    let m = Moments::of(pts)?;
    ellipse(pts, &m).or_else(|| rect(pts, &m))
}

/// Area, centroid and central second moments of a simple polygon.
struct Moments {
    area: f32,
    center: P,
    xx: f32,
    yy: f32,
    xy: f32,
}

impl Moments {
    fn of(pts: &[P]) -> Option<Self> {
        let n = pts.len();
        let (mut a, mut cx, mut cy, mut ixx, mut iyy, mut ixy) =
            (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
        for i in 0..n {
            let (p, q) = (pts[i].map(f64::from), pts[(i + 1) % n].map(f64::from));
            let cross = p[0] * q[1] - q[0] * p[1];
            a += cross;
            cx += (p[0] + q[0]) * cross;
            cy += (p[1] + q[1]) * cross;
            ixx += (p[0] * p[0] + p[0] * q[0] + q[0] * q[0]) * cross;
            iyy += (p[1] * p[1] + p[1] * q[1] + q[1] * q[1]) * cross;
            ixy += (p[0] * q[1] + 2.0 * p[0] * p[1] + 2.0 * q[0] * q[1] + q[0] * p[1]) * cross;
        }
        a *= 0.5;
        if a.abs() < 4.0 {
            return None;
        }
        let (cx, cy) = (cx / (6.0 * a), cy / (6.0 * a));
        // Raw moments about the origin, then shifted to the centroid (parallel axis theorem).
        let (ixx, iyy, ixy) = (ixx / 12.0, iyy / 12.0, ixy / 24.0);
        Some(Self {
            area: a.abs() as f32,
            center: [cx as f32, cy as f32],
            xx: ((ixx - a * cx * cx) / a) as f32,
            yy: ((iyy - a * cy * cy) / a) as f32,
            xy: ((ixy - a * cx * cy) / a) as f32,
        })
    }
}

fn ellipse(pts: &[P], m: &Moments) -> Option<Primitive> {
    // A solid ellipse has E[x^2] = rx^2 / 4 about its center, and no xy term when axis-aligned.
    if m.xx <= 0.0 || m.yy <= 0.0 || m.xy.abs() > 0.05 * (m.xx * m.yy).sqrt() {
        return None;
    }
    let mut radius = [2.0 * m.xx.sqrt(), 2.0 * m.yy.sqrt()];
    if radius[0].min(radius[1]) < 2.0 {
        return None;
    }
    if (radius[0] - radius[1]).abs() <= CIRCLE_TOL {
        let r = 0.5 * (radius[0] + radius[1]);
        radius = [r, r];
    }
    let c = m.center;
    let fits = pts.iter().all(|p| {
        let (dx, dy) = (p[0] - c[0], p[1] - c[1]);
        let rho = ((dx / radius[0]).powi(2) + (dy / radius[1]).powi(2)).sqrt();
        rho > 1e-6 && ((rho - 1.0) * (dx * dx + dy * dy).sqrt() / rho).abs() <= SNAP_TOL
    });
    fits.then_some(Primitive::Ellipse { center: c, radius })
}

fn rect(pts: &[P], m: &Moments) -> Option<Primitive> {
    let mut min = [f32::INFINITY; 2];
    let mut max = [f32::NEG_INFINITY; 2];
    for p in pts {
        for k in 0..2 {
            min[k] = min[k].min(p[k]);
            max[k] = max[k].max(p[k]);
        }
    }
    let (w, h) = (max[0] - min[0], max[1] - min[1]);
    if w.min(h) < 3.0 {
        return None;
    }
    // A rounded rect misses (4 - pi) r^2 of its bounding box.
    let mut r = ((w * h - m.area).max(0.0) / (4.0 - std::f32::consts::PI)).sqrt();
    r = r.min(0.5 * w.min(h));
    if r < 0.3 {
        r = 0.0;
    }
    let prim = Primitive::Rect { min, max, r };
    pts.iter()
        .all(|&p| prim.distance(p).abs() <= SNAP_TOL)
        .then_some(prim)
}

impl Primitive {
    /// Signed distance from `p` to the outline (negative inside).
    pub fn distance(&self, p: P) -> f32 {
        match *self {
            Primitive::Ellipse { center, radius } => {
                let (dx, dy) = (p[0] - center[0], p[1] - center[1]);
                let rho = ((dx / radius[0]).powi(2) + (dy / radius[1]).powi(2)).sqrt();
                if rho < 1e-6 {
                    -radius[0].min(radius[1])
                } else {
                    (rho - 1.0) * (dx * dx + dy * dy).sqrt() / rho
                }
            }
            Primitive::Rect { min, max, r } => {
                let half = [0.5 * (max[0] - min[0]), 0.5 * (max[1] - min[1])];
                let c = [min[0] + half[0], min[1] + half[1]];
                let q = [
                    (p[0] - c[0]).abs() - (half[0] - r),
                    (p[1] - c[1]).abs() - (half[1] - r),
                ];
                let outside = (q[0].max(0.0).powi(2) + q[1].max(0.0).powi(2)).sqrt();
                outside + q[0].max(q[1]).min(0.0) - r
            }
        }
    }

    /// The outline as a closed curve, clockwise on screen (y down) when `clockwise` is set.
    pub fn curve(&self, clockwise: bool) -> Curve {
        // Cubic handle length for a quarter circle of unit radius.
        const K: f32 = 0.552_284_8;
        let curve = match *self {
            Primitive::Ellipse {
                center: c,
                radius: [rx, ry],
            } => {
                let pt = |x: f32, y: f32| [c[0] + x, c[1] + y];
                Curve {
                    start: pt(rx, 0.0),
                    segs: vec![
                        Seg::Cubic(pt(rx, K * ry), pt(K * rx, ry), pt(0.0, ry)),
                        Seg::Cubic(pt(-K * rx, ry), pt(-rx, K * ry), pt(-rx, 0.0)),
                        Seg::Cubic(pt(-rx, -K * ry), pt(-K * rx, -ry), pt(0.0, -ry)),
                        Seg::Cubic(pt(K * rx, -ry), pt(rx, -K * ry), pt(rx, 0.0)),
                    ],
                }
            }
            Primitive::Rect { min, max, r } => {
                let (x0, y0, x1, y1) = (min[0], min[1], max[0], max[1]);
                let h = r * (1.0 - K);
                let mut segs = Vec::with_capacity(8);
                let corner = |segs: &mut Vec<Seg>, a: P, b: P, end: P| {
                    if r > 0.0 {
                        segs.push(Seg::Cubic(a, b, end));
                    }
                };
                // Clockwise on screen: right along the top, down the right side, and so on.
                segs.push(Seg::Line([x1 - r, y0]));
                corner(&mut segs, [x1 - h, y0], [x1, y0 + h], [x1, y0 + r]);
                segs.push(Seg::Line([x1, y1 - r]));
                corner(&mut segs, [x1, y1 - h], [x1 - h, y1], [x1 - r, y1]);
                segs.push(Seg::Line([x0 + r, y1]));
                corner(&mut segs, [x0 + h, y1], [x0, y1 - h], [x0, y1 - r]);
                segs.push(Seg::Line([x0, y0 + r]));
                corner(&mut segs, [x0, y0 + h], [x0 + h, y0], [x0 + r, y0]);
                Curve {
                    start: [x0 + r, y0],
                    segs,
                }
            }
        };
        // The ellipse above runs clockwise on screen too (+x, then +y).
        if clockwise { curve } else { curve.reversed() }
    }
}

/// Twice the signed area of a closed polyline; positive for clockwise on screen (y down).
pub fn signed_area2(pts: &[P]) -> f32 {
    let n = pts.len();
    (0..n)
        .map(|i| {
            let (a, b) = (pts[i], pts[(i + 1) % n]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(n: usize, f: impl Fn(f32) -> P) -> Vec<P> {
        (0..n)
            .map(|i| f(i as f32 / n as f32 * std::f32::consts::TAU))
            .collect()
    }

    #[test]
    fn snaps_circles_and_ellipses() {
        let circle = ring(120, |t| [50.0 + 20.0 * t.cos(), 40.0 + 20.0 * t.sin()]);
        match detect(&circle) {
            Some(Primitive::Ellipse { center, radius }) => {
                assert!((center[0] - 50.0).abs() < 0.05 && (center[1] - 40.0).abs() < 0.05);
                assert_eq!(radius[0], radius[1], "circle radii unify");
                assert!((radius[0] - 20.0).abs() < 0.1, "{radius:?}");
            }
            other => panic!("{other:?}"),
        }
        // A wobble of 0.2 px stays within tolerance.
        let ellipse = ring(160, |t| {
            let wob = 0.2 * (7.0 * t).sin();
            [30.0 + (24.0 + wob) * t.cos(), 30.0 + (12.0 + wob) * t.sin()]
        });
        match detect(&ellipse) {
            Some(Primitive::Ellipse { radius, .. }) => {
                assert!((radius[0] - 24.0).abs() < 0.3 && (radius[1] - 12.0).abs() < 0.3);
            }
            other => panic!("{other:?}"),
        }
        // A rotated ellipse is not axis-aligned and stays a path.
        let rotated = ring(160, |t| {
            let (x, y) = (24.0 * t.cos(), 10.0 * t.sin());
            [30.0 + 0.8 * x - 0.6 * y, 30.0 + 0.6 * x + 0.8 * y]
        });
        assert_eq!(detect(&rotated), None);
    }

    #[test]
    fn snaps_rounded_and_sharp_rects() {
        let rounded = Primitive::Rect {
            min: [10.0, 20.0],
            max: [70.0, 50.0],
            r: 8.0,
        };
        // Densely sample the ideal outline.
        let mut pts = Vec::new();
        let c = rounded.curve(true);
        let mut from = c.start;
        for s in &c.segs {
            let bz = match *s {
                Seg::Line(p) => [from, from, p, p],
                Seg::Cubic(a, b, p) => [from, a, b, p],
            };
            for k in 0..12 {
                let t = k as f32 / 12.0;
                let mt = 1.0 - t;
                let w = [mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t];
                pts.push([0, 1].map(|j| (0..4).map(|q| w[q] * bz[q][j]).sum()));
            }
            from = s.end();
        }
        match detect(&pts) {
            Some(Primitive::Rect { min, max, r }) => {
                assert!((min[0] - 10.0).abs() < 0.05 && (max[1] - 50.0).abs() < 0.05);
                assert!((r - 8.0).abs() < 0.3, "r = {r}");
            }
            other => panic!("{other:?}"),
        }
        let square: Vec<P> = (0..40)
            .map(|i| [i as f32, 0.0])
            .chain((0..20).map(|i| [40.0, i as f32]))
            .chain((0..40).map(|i| [40.0 - i as f32, 20.0]))
            .chain((0..20).map(|i| [0.0, 20.0 - i as f32]))
            .collect();
        assert_eq!(
            detect(&square),
            Some(Primitive::Rect {
                min: [0.0, 0.0],
                max: [40.0, 20.0],
                r: 0.0
            })
        );
        // A triangle is neither.
        let tri: Vec<P> = (0..30)
            .map(|i| [i as f32, 0.0])
            .chain((0..30).map(|i| [30.0 - i as f32 * 0.5, i as f32]))
            .chain((0..30).map(|i| [15.0 - i as f32 * 0.5, 30.0 - i as f32]))
            .collect();
        assert_eq!(detect(&tri), None);
    }

    #[test]
    fn curve_orientation_matches_request() {
        let e = Primitive::Ellipse {
            center: [0.0, 0.0],
            radius: [5.0, 3.0],
        };
        let flat = |c: &Curve| -> Vec<P> { c.segs.iter().map(Seg::end).collect() };
        assert!(signed_area2(&flat(&e.curve(true))) > 0.0);
        assert!(signed_area2(&flat(&e.curve(false))) < 0.0);
        let r = Primitive::Rect {
            min: [0.0, 0.0],
            max: [10.0, 4.0],
            r: 1.0,
        };
        assert!(signed_area2(&flat(&r.curve(true))) > 0.0);
    }
}
