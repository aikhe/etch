//! Palette extraction: anti-alias de-blending, Wu's 3D variance quantizer, weighted Lloyd
//! refinement in `LumaChroma`, a residual pass for small distinct features, and Oklab merging.

use crate::color::{LumaChroma, Oklab};
use crate::options::Params;
use crate::par;
use crate::preprocess::Raster;

/// The raster with anti-alias blend pixels snapped to the nearer of the two colors they mix.
pub struct Deblended {
    pub rgb: Vec<[u8; 3]>,
    pub blend: Vec<bool>,
}

/// Farthest a restored pixel moves from its snapped color, in RGB distance. Past this, half
/// the coverage of a hard edge reads as a third color between its two sides.
const RESTORE_REACH: f32 = 50.0;
/// RGB error a palette color may add to a restored pixel before it counts as unrelated.
const RESTORE_TOLERANCE: f32 = 8.0;

impl Deblended {
    /// Full snapping keeps anti-alias colors out of the palette, but can
    /// erase a fine highlight when both edges fit inside the sampling window.
    /// For labeling, retain up to half the measured coverage of each blend pixel,
    /// unless that would hand the pixel to an unrelated palette color.
    pub fn restore_edge_coverage(&mut self, raster: &Raster, palette: &[[u8; 3]]) {
        let pal: Vec<LumaChroma> = palette.iter().map(|&c| LumaChroma::from_rgb8(c)).collect();
        let label = |c| palette[nearest(&pal, LumaChroma::from_rgb8(c)).0];
        let (w, blend) = (raster.width, &self.blend);
        par::chunks_mut(&mut self.rgb, w, |y, row| {
            for (x, rgb) in row.iter_mut().enumerate() {
                let i = y * w + x;
                if !blend[i] {
                    continue;
                }
                let (snapped, src) = (rgb.map(f32::from), raster.rgb[i].map(f32::from));
                let coverage = sub(src, snapped);
                let t = (RESTORE_REACH / dot(coverage, coverage).sqrt()).min(0.5);
                let restored = [0, 1, 2].map(|k| (snapped[k] + t * coverage[k]).round());
                let candidate = restored.map(|v| v as u8);
                let color = label(candidate);
                if color == label(*rgb) || represents(color.map(f32::from), restored, src, snapped)
                {
                    *rgb = candidate;
                }
            }
        });
    }
}

/// Whether a palette color can stand in for a restored pixel: it lies close to the pixel, or
/// tints the source hardly more than the snapped color already did. Tint ignores brightness,
/// so a sparse ramp still passes while a brown line pixel cannot turn red.
fn represents(color: [f32; 3], restored: [f32; 3], src: [f32; 3], snapped: [f32; 3]) -> bool {
    let tint = |a, b| {
        let [r, g, b] = sub(a, b);
        r.max(g).max(b) - r.min(g).min(b)
    };
    let miss = sub(color, restored);
    dot(miss, miss) <= RESTORE_TOLERANCE * RESTORE_TOLERANCE
        || tint(color, src) <= tint(src, snapped) + RESTORE_TOLERANCE
}

const DIRS: [(isize, isize); 4] = [(1, 0), (0, 1), (1, 1), (1, -1)];

/// Detects pixels that are a linear sRGB mix of two contrasting pixels on opposite sides
/// (radius 1 or 2 along one of four axes) and replaces them with the nearer endpoint.
/// Gradients are rejected because their contrast grows with radius instead of saturating.
pub fn deblend(r: &Raster) -> Deblended {
    let (w, h) = (r.width, r.height);
    let mut out: Vec<([u8; 3], bool)> = vec![([0; 3], false); w * h];
    par::chunks_mut(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let i = y * w + x;
            *o = (r.rgb[i], false);
            if !r.opaque[i] {
                continue;
            }
            // A pixel matching its whole 3×3 neighborhood mixes nothing at radius 1, and no
            // radius-2 contrast can saturate past it.
            if x > 0
                && y > 0
                && x + 1 < w
                && y + 1 < h
                && [
                    i - w - 1,
                    i - w,
                    i - w + 1,
                    i - 1,
                    i + 1,
                    i + w - 1,
                    i + w,
                    i + w + 1,
                ]
                .iter()
                .all(|&j| r.rgb[j] == r.rgb[i])
            {
                continue;
            }
            let at = |dx: isize, dy: isize| -> Option<[f32; 3]> {
                let (xx, yy) = (x as isize + dx, y as isize + dy);
                if xx < 0 || yy < 0 || xx >= w as isize || yy >= h as isize {
                    return None;
                }
                let j = yy as usize * w + xx as usize;
                r.opaque[j].then(|| r.rgb[j].map(f32::from))
            };
            let p = r.rgb[i].map(f32::from);
            let mut best: Option<(f32, [f32; 3], [f32; 3], f32)> = None;
            for (dx, dy) in DIRS {
                let mut c1 = 0f32;
                for rad in 1..=2isize {
                    let (Some(a), Some(b)) = (at(-dx * rad, -dy * rad), at(dx * rad, dy * rad))
                    else {
                        break;
                    };
                    let ab = sub(b, a);
                    let c2 = dot(ab, ab);
                    let c = c2.sqrt();
                    if rad == 1 {
                        c1 = c;
                    } else if c1 < 0.45 * c {
                        continue;
                    }
                    if c < 28.0 {
                        continue;
                    }
                    let t = dot(sub(p, a), ab) / c2;
                    if !(0.1..=0.9).contains(&t) {
                        continue;
                    }
                    let off = sub(p, [a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]]);
                    let tol = (0.12 * c).max(7.0);
                    if dot(off, off) > tol * tol {
                        continue;
                    }
                    if best.is_none_or(|bst| c > bst.0) {
                        best = Some((c, a, b, t));
                    }
                }
            }
            if let Some((_, a, b, t)) = best {
                let e = if t < 0.5 { a } else { b };
                *o = (e.map(|v| v as u8), true);
            }
        }
    });
    let (rgb, blend) = out.into_iter().unzip();
    Deblended { rgb, blend }
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// A weighted color sample (one per occupied 6-bit histogram bin).
#[derive(Clone, Copy, Debug)]
struct Sample {
    rgb: [f32; 3],
    lc: LumaChroma,
    w: f32,
}

fn samples(db: &Deblended, opaque: &[bool]) -> Vec<Sample> {
    let mut bins = vec![[0f64; 4]; 1 << 18];
    for (i, &is_opaque) in opaque.iter().enumerate().take(db.rgb.len()) {
        if !is_opaque {
            continue;
        }
        let c = db.rgb[i];
        let wt = if db.blend[i] { 0.5 } else { 1.0 };
        let k = ((c[0] as usize >> 2) << 12) | ((c[1] as usize >> 2) << 6) | (c[2] as usize >> 2);
        let b = &mut bins[k];
        b[0] += c[0] as f64 * wt;
        b[1] += c[1] as f64 * wt;
        b[2] += c[2] as f64 * wt;
        b[3] += wt;
    }
    bins.iter()
        .filter(|b| b[3] > 0.0)
        .map(|b| {
            let rgb = [b[0] / b[3], b[1] / b[3], b[2] / b[3]].map(|v| v as f32);
            Sample {
                rgb,
                lc: LumaChroma::from_rgbf(rgb),
                w: b[3] as f32,
            }
        })
        .collect()
}

/// Builds the palette for a trace. A fixed palette is returned untouched.
pub fn palette(db: &Deblended, opaque: &[bool], p: &Params) -> Vec<[u8; 3]> {
    if let Some(fixed) = &p.fixed_palette {
        return fixed.clone();
    }
    let pts = samples(db, opaque);
    if pts.is_empty() {
        return vec![[255, 255, 255]];
    }
    let k = p.max_colors.max(2);
    // Only `Preset::Pixel` resolves `min_area == 1`; all other presets stay at 2 or higher.
    let min_support = if p.min_area <= 1 {
        1.0
    } else {
        p.min_area.max(4) as f32
    };

    let mut cents = wu(&pts, k);
    let mut support = lloyd(&pts, &mut cents, 6);
    retain_supported(&mut cents, &mut support, min_support);
    merge_close(&mut cents, &mut support, p.merge_de);

    // Residual pass: small but distinct features that Wu's variance cuts ignored.
    if cents.len() < k {
        let pal = lc_of(&cents);
        let residual: Vec<Sample> = pts
            .iter()
            .filter(|s| nearest(&pal, s.lc).1 > 0.08 * 0.08)
            .copied()
            .collect();
        let mass: f32 = residual.iter().map(|s| s.w).sum();
        if mass >= min_support {
            let extra = wu(&residual, (k - cents.len()).min(6));
            let extra_support = lloyd(&residual, &mut extra.clone(), 0);
            for (c, s) in extra.into_iter().zip(extra_support) {
                if s >= min_support {
                    cents.push(c);
                }
            }
            support = lloyd(&pts, &mut cents, 4);
            retain_supported(&mut cents, &mut support, min_support);
            merge_close(&mut cents, &mut support, p.merge_de);
        }
    }
    if cents.is_empty() {
        cents = vec![pts[0].rgb];
        support = vec![1.0];
    }
    let mut order: Vec<usize> = (0..cents.len()).collect();
    order.sort_by(|&a, &b| support[b].total_cmp(&support[a]));
    order
        .into_iter()
        .map(|i| cents[i].map(|v| v.round().clamp(0.0, 255.0) as u8))
        .collect()
}

fn lc_of(cents: &[[f32; 3]]) -> Vec<LumaChroma> {
    cents.iter().map(|&c| LumaChroma::from_rgbf(c)).collect()
}

/// Index and squared distance of the nearest entry.
pub fn nearest(pal: &[LumaChroma], c: LumaChroma) -> (usize, f32) {
    let mut best = (0, f32::INFINITY);
    for (i, &q) in pal.iter().enumerate() {
        let d = q.dist_sq(c);
        if d < best.1 {
            best = (i, d);
        }
    }
    best
}

/// Weighted Lloyd iterations: assign in `LumaChroma`, average in sRGB. Returns per-centroid mass.
fn lloyd(pts: &[Sample], cents: &mut [[f32; 3]], iters: usize) -> Vec<f32> {
    let k = cents.len();
    let mut support = vec![0f32; k];
    for it in 0..=iters {
        let pal = lc_of(cents);
        let partials = par::map_blocks(pts.len(), |range| {
            let mut acc = vec![[0f64; 4]; k];
            for s in &pts[range] {
                let (j, _) = nearest(&pal, s.lc);
                let a = &mut acc[j];
                let w = s.w as f64;
                a[0] += s.rgb[0] as f64 * w;
                a[1] += s.rgb[1] as f64 * w;
                a[2] += s.rgb[2] as f64 * w;
                a[3] += w;
            }
            acc
        });
        let mut acc = vec![[0f64; 4]; k];
        for part in partials {
            for (a, b) in acc.iter_mut().zip(part) {
                for c in 0..4 {
                    a[c] += b[c];
                }
            }
        }
        for j in 0..k {
            support[j] = acc[j][3] as f32;
            if it < iters && acc[j][3] > 0.0 {
                cents[j] = [0, 1, 2].map(|c| (acc[j][c] / acc[j][3]) as f32);
            }
        }
    }
    support
}

fn retain_supported(cents: &mut Vec<[f32; 3]>, support: &mut Vec<f32>, min: f32) {
    let keep: Vec<bool> = support.iter().map(|&s| s >= min).collect();
    if !keep.iter().any(|&k| k) {
        return;
    }
    let mut i = 0;
    cents.retain(|_| {
        i += 1;
        keep[i - 1]
    });
    let mut i = 0;
    support.retain(|_| {
        i += 1;
        keep[i - 1]
    });
}

/// Repeatedly merges the closest Oklab pair while it is nearer than `de`.
fn merge_close(cents: &mut Vec<[f32; 3]>, support: &mut Vec<f32>, de: f32) {
    loop {
        let labs: Vec<Oklab> = cents
            .iter()
            .map(|c| Oklab::from_rgb8(c.map(|v| v.round().clamp(0.0, 255.0) as u8)))
            .collect();
        let mut best: Option<(usize, usize, f32)> = None;
        for i in 0..labs.len() {
            for j in i + 1..labs.len() {
                let d = labs[i].dist(labs[j]);
                if d < de && best.is_none_or(|b| d < b.2) {
                    best = Some((i, j, d));
                }
            }
        }
        let Some((i, j, _)) = best else { return };
        let (wi, wj) = (support[i].max(1e-6), support[j].max(1e-6));
        cents[i] = [0, 1, 2].map(|c| (cents[i][c] * wi + cents[j][c] * wj) / (wi + wj));
        support[i] = wi + wj;
        cents.swap_remove(j);
        support.swap_remove(j);
    }
}

const SIDE: usize = 33;

/// Inclusive-exclusive bin box: bins `lo+1..=hi` on each axis.
#[derive(Clone, Copy, Debug)]
struct Cube {
    lo: [usize; 3],
    hi: [usize; 3],
}

/// Cumulative moment tables over a 32x32x32 RGB histogram (index 0 is the zero border).
struct Moments {
    w: Vec<f64>,
    r: Vec<f64>,
    g: Vec<f64>,
    b: Vec<f64>,
    m2: Vec<f64>,
}

fn at(r: usize, g: usize, b: usize) -> usize {
    (r * SIDE + g) * SIDE + b
}

impl Moments {
    fn build(pts: &[Sample]) -> Self {
        let n = SIDE * SIDE * SIDE;
        let mut m = Self {
            w: vec![0.0; n],
            r: vec![0.0; n],
            g: vec![0.0; n],
            b: vec![0.0; n],
            m2: vec![0.0; n],
        };
        for s in pts {
            let bin = s.rgb.map(|v| (v.clamp(0.0, 255.0) as usize >> 3) + 1);
            let i = at(bin[0], bin[1], bin[2]);
            let w = s.w as f64;
            let [r, g, b] = s.rgb.map(f64::from);
            m.w[i] += w;
            m.r[i] += w * r;
            m.g[i] += w * g;
            m.b[i] += w * b;
            m.m2[i] += w * (r * r + g * g + b * b);
        }
        for t in [&mut m.w, &mut m.r, &mut m.g, &mut m.b, &mut m.m2] {
            prefix_sum_3d(t);
        }
        m
    }

    /// Sums (w, r, g, b, m2) over a cube with inclusion-exclusion on the cumulative tables.
    fn sum(&self, c: &Cube) -> [f64; 5] {
        let [r0, g0, b0] = c.lo;
        let [r1, g1, b1] = c.hi;
        let f = |t: &[f64]| {
            t[at(r1, g1, b1)] - t[at(r1, g1, b0)] - t[at(r1, g0, b1)] + t[at(r1, g0, b0)]
                - t[at(r0, g1, b1)]
                + t[at(r0, g1, b0)]
                + t[at(r0, g0, b1)]
                - t[at(r0, g0, b0)]
        };
        [f(&self.w), f(&self.r), f(&self.g), f(&self.b), f(&self.m2)]
    }

    fn variance(&self, c: &Cube) -> f64 {
        let [w, r, g, b, m2] = self.sum(c);
        if w <= 0.0 {
            0.0
        } else {
            (m2 - (r * r + g * g + b * b) / w).max(0.0)
        }
    }

    /// Best cut of `c` along any axis, maximizing the between-part sum of squares.
    fn best_cut(&self, c: &Cube) -> Option<(usize, usize)> {
        let whole = self.sum(c);
        let score = |s: &[f64; 5]| (s[1] * s[1] + s[2] * s[2] + s[3] * s[3]) / s[0];
        let mut best: Option<(f64, usize, usize)> = None;
        for axis in 0..3 {
            for cut in c.lo[axis] + 1..c.hi[axis] {
                let mut lower = *c;
                lower.hi[axis] = cut;
                let lo = self.sum(&lower);
                let hi = [0, 1, 2, 3, 4].map(|k| whole[k] - lo[k]);
                if lo[0] <= 1e-9 || hi[0] <= 1e-9 {
                    continue;
                }
                let s = score(&lo) + score(&hi);
                if best.is_none_or(|b| s > b.0) {
                    best = Some((s, axis, cut));
                }
            }
        }
        best.map(|(_, a, c)| (a, c))
    }
}

fn prefix_sum_3d(t: &mut [f64]) {
    for r in 1..SIDE {
        for g in 1..SIDE {
            for b in 1..SIDE {
                let i = at(r, g, b);
                t[i] += t[at(r, g, b - 1)];
            }
        }
    }
    for r in 1..SIDE {
        for g in 1..SIDE {
            for b in 1..SIDE {
                let i = at(r, g, b);
                t[i] += t[at(r, g - 1, b)];
            }
        }
    }
    for r in 1..SIDE {
        for g in 1..SIDE {
            for b in 1..SIDE {
                let i = at(r, g, b);
                t[i] += t[at(r - 1, g, b)];
            }
        }
    }
}

/// Xiaolin Wu's variance-minimizing quantizer: repeatedly splits the highest-variance box at
/// its optimal cut until `k` boxes exist or no box has meaningful variance. Returns box means.
fn wu(pts: &[Sample], k: usize) -> Vec<[f32; 3]> {
    let m = Moments::build(pts);
    let mut cubes = vec![Cube {
        lo: [0; 3],
        hi: [SIDE - 1; 3],
    }];
    let mut vars = vec![m.variance(&cubes[0])];
    let total_w = m.sum(&cubes[0])[0].max(1e-9);
    while cubes.len() < k {
        let (i, &v) = vars
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("at least one cube");
        // Stop once remaining variance is a fraction of a level per pixel.
        if v <= total_w * 0.05 {
            break;
        }
        let Some((axis, cut)) = m.best_cut(&cubes[i]) else {
            vars[i] = 0.0;
            continue;
        };
        let mut upper = cubes[i];
        cubes[i].hi[axis] = cut;
        upper.lo[axis] = cut;
        vars[i] = m.variance(&cubes[i]);
        cubes.push(upper);
        vars.push(m.variance(&upper));
    }
    cubes
        .iter()
        .filter_map(|c| {
            let [w, r, g, b, _] = m.sum(c);
            (w > 0.0).then(|| [r / w, g / w, b / w].map(|v| v as f32))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::{Options, Preset};

    fn raster(w: usize, h: usize, f: impl Fn(usize, usize) -> [u8; 3]) -> Raster {
        let rgb = (0..w * h).map(|i| f(i % w, i / w)).collect();
        Raster {
            width: w,
            height: h,
            rgb,
            opaque: vec![true; w * h],
        }
    }

    fn params(colors: Option<crate::Colors>) -> Params {
        Params::resolve(
            Preset::Icon,
            &Options {
                colors,
                ..Options::default()
            },
        )
    }

    fn mix(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
        [0, 1, 2].map(|c| (a[c] as f32 * (1.0 - t) + b[c] as f32 * t).round() as u8)
    }

    const FLAT: [[u8; 3]; 5] = [
        [255, 255, 255],
        [59, 130, 246],
        [230, 57, 70],
        [42, 157, 143],
        [233, 196, 106],
    ];

    #[test]
    fn wu_recovers_flat_palette_exactly() {
        let r = raster(100, 100, |x, y| FLAT[(x / 20 + y / 50) % 5]);
        let db = deblend(&r);
        let mut pal = palette(&db, &r.opaque, &params(None));
        pal.sort();
        let mut want = FLAT.to_vec();
        want.sort();
        assert_eq!(pal, want);
    }

    #[test]
    fn partial_coverage_only_changes_blend_pixels() {
        let src = raster(2, 1, |_, _| [210, 120, 61]);
        let mut db = Deblended {
            rgb: vec![[250, 80, 20], [210, 120, 61]],
            blend: vec![true, false],
        };
        db.restore_edge_coverage(&src, &[[250, 80, 20], [230, 100, 41]]);
        assert_eq!(db.rgb, [[230, 100, 41], [210, 120, 61]]);
        assert_eq!(src.rgb[0], [210, 120, 61]);
    }

    #[test]
    fn partial_coverage_needs_a_related_palette_color() {
        // A dark line pixel whose half-restored color is [130, 52, 41].
        let (dark, src) = ([111, 32, 26], [148, 71, 56]);
        let restore = |other| {
            let mut db = Deblended {
                rgb: vec![dark],
                blend: vec![true],
            };
            db.restore_edge_coverage(&raster(1, 1, |_, _| src), &[dark, other]);
            db.rgb[0]
        };
        assert_eq!(restore([133, 55, 44]), [130, 52, 41]);
        assert_eq!(restore([150, 40, 20]), dark, "red is not on the edge");
    }

    #[test]
    fn anti_alias_blends_do_not_steal_palette_slots() {
        // Vertical stripes with a two-pixel AA ramp between each pair of colors.
        let r = raster(120, 40, |x, _| {
            let band = x / 24;
            let local = x % 24;
            let (a, b) = (FLAT[band % 5], FLAT[(band + 1) % 5]);
            match local {
                22 if band < 4 => mix(a, b, 0.33),
                23 if band < 4 => mix(a, b, 0.66),
                _ => a,
            }
        });
        let db = deblend(&r);
        assert!(db.blend.iter().filter(|&&b| b).count() >= 40 * 8);
        let pal = palette(&db, &r.opaque, &params(None));
        assert_eq!(pal.len(), 5, "{pal:?}");
        for c in pal {
            assert!(FLAT.contains(&c), "{c:?}");
        }
    }

    #[test]
    fn small_distinct_feature_gets_a_slot() {
        // A 6x6 blush patch on a big two-color field survives Wu + Lloyd via the residual pass.
        let r = raster(200, 200, |x, y| {
            if (90..96).contains(&x) && (90..96).contains(&y) {
                [244, 166, 166]
            } else if x < 100 {
                [255, 218, 185]
            } else {
                [30, 30, 46]
            }
        });
        let db = deblend(&r);
        let pal = palette(&db, &r.opaque, &params(Some(crate::Colors::Max(3))));
        assert!(pal.contains(&[244, 166, 166]), "{pal:?}");
    }

    #[test]
    fn fixed_palette_is_locked() {
        let r = raster(
            10,
            10,
            |x, _| if x < 5 { [10, 10, 10] } else { [240, 240, 240] },
        );
        let fixed = vec![[0, 0, 0], [255, 0, 0], [255, 255, 255]];
        let pal = palette(
            &deblend(&r),
            &r.opaque,
            &params(Some(crate::Colors::Fixed(fixed.clone()))),
        );
        assert_eq!(pal, fixed);
    }

    #[test]
    fn gradients_are_not_deblended() {
        let r = raster(64, 4, |x, _| [x as u8 * 4, 100, 100]);
        assert!(deblend(&r).blend.iter().all(|&b| !b));
    }
}
