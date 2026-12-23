//! Palette labeling with a contrast-sensitive Potts MRF, connected components, region
//! adjacency, and speck absorption.

use crate::color::{LumaChroma, to_luma_chroma};
use crate::gradients::Gradient;
use crate::options::Params;
use crate::par;
use crate::preprocess::Raster;
use crate::quantize::{Deblended, nearest};

/// Region id of transparent pixels and of everything outside the image.
pub const NONE: u32 = u32::MAX;
const NO_LABEL: u16 = u16::MAX;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region {
    pub label: u16,
    pub area: u32,
    pub touches_border: bool,
    /// `[x0, y0, x1, y1]`, inclusive.
    pub bbox: [u32; 4],
}

#[derive(Clone, Debug)]
pub struct Segmentation {
    pub width: usize,
    pub height: usize,
    /// Region id per pixel, `NONE` for transparent pixels.
    pub region: Vec<u32>,
    pub regions: Vec<Region>,
}

impl Segmentation {
    /// Region id at a pixel, `NONE` outside the image.
    pub fn at(&self, x: i64, y: i64) -> u32 {
        if x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64 {
            NONE
        } else {
            self.region[y as usize * self.width + x as usize]
        }
    }
}

pub fn segment(
    r: &Raster,
    source: &Raster,
    db: &Deblended,
    palette: &[[u8; 3]],
    p: &Params,
) -> Segmentation {
    let (w, h) = (r.width, r.height);
    let lc = to_luma_chroma(&db.rgb);
    let pal: Vec<LumaChroma> = palette.iter().map(|&c| LumaChroma::from_rgb8(c)).collect();

    let mut best = vec![NO_LABEL; w * h];
    par::chunks_mut(&mut best, w, |y, row| {
        let mut last: Option<([u8; 3], u16)> = None;
        for (x, o) in row.iter_mut().enumerate() {
            let i = y * w + x;
            if r.opaque[i] {
                let c = db.rgb[i];
                *o = match last {
                    Some((prev, l)) if prev == c => l,
                    _ => nearest(&pal, lc[i]).0 as u16,
                };
                last = Some((c, *o));
            }
        }
    });
    let mut labels = best.clone();
    if p.fixed_palette.is_none() || palette.len() > 1 {
        relax(&mut labels, &best, &lc, &pal, w, h, p);
    }
    drop(lc);
    drop(best);
    if p.fine_detail {
        connect_diagonals(&mut labels, source, &pal);
    }
    for _ in 0..4 {
        if !refine(&mut labels, &r.rgb, &source.rgb, &pal, w, h, p) {
            break;
        }
    }
    absorb(labels, &pal, w, h, p)
}

/// Deblending can turn a narrow diagonal into corner-touching pixels that
/// four-connected cleanup would erase as specks. Connect only a continuing
/// line with evidence of partial coverage in the original raster.
fn connect_diagonals(labels: &mut [u16], source: &Raster, pal: &[LumaChroma]) {
    let (w, h) = (source.width, source.height);
    if w < 4 || h < 4 {
        return;
    }
    // Read the same neighborhood regardless of which bridges have been added.
    let original = labels.to_vec();
    let sample = |j: usize| LumaChroma::from_rgb8(source.rgb[j]);
    for y in 1..h - 2 {
        for x in 1..w - 2 {
            let i = y * w + x;
            if original[i] == original[i + 1] || original[i] == original[i + w] {
                continue;
            }
            // a,d are the two tips. b,c are the possible connecting pixels.
            for (a, b, c, d, step) in [
                (i, i + 1, i + w, i + w + 1, w + 1),
                (i + 1, i, i + w + 1, i + w, w - 1),
            ] {
                let [left, bg, other, right] = [a, b, c, d].map(|j| original[j]);
                if [left, bg, other, right].contains(&NO_LABEL)
                    || [bg, other].contains(&left)
                    || [bg, other].contains(&right)
                {
                    continue;
                }
                let ink = sample(a);
                let paper = pal[bg as usize];
                let gap = ink.dist(paper);
                if gap < 0.10
                    || ink.dist(sample(d)) > 0.35 * gap
                    || paper.dist(pal[other as usize]) > 0.35 * gap
                {
                    continue;
                }
                if ![a - step, d + step]
                    .iter()
                    .any(|&j| original[j] != NO_LABEL && ink.dist(sample(j)) < 0.4 * gap)
                {
                    continue;
                }
                let coverage = |j| {
                    let (t, off) = project(sample(j), paper, ink);
                    if off < 0.25 * gap { t } else { 0.0 }
                };
                let (tb, tc) = (coverage(b), coverage(c));
                if tb.max(tc) >= 0.2 {
                    let link = if tb >= tc { b } else { c };
                    labels[link] = left;
                }
            }
        }
    }
}

/// What `refine` does with one region.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Fate {
    Keep,
    /// Merge into the neighbor region with this id.
    Into(u32),
    /// Anti-alias bridge between two regions: each pixel joins whichever side it is nearer.
    Split(u32, u32),
}

/// One cleanup pass over the region graph, before speck absorption:
/// - anti-alias bridges (thin or tiny regions whose color sits on the segment between two
///   bigger neighbors they separate) dissolve pixel by pixel into those neighbors, which
///   removes edge crusts and the false junctions they pin;
/// - near-duplicate neighbors (`dup_contrast`) and low-energy specks and holes
///   (`area * contrast^2 < absorb_energy`) merge into their best neighbor, so grain inside a
///   flat fill disappears while small high-contrast details survive;
/// - a near-duplicate separated from its neighbor by a clean, crisp step in the unfiltered
///   `src` pixels is intentional paint (a subtle cel shade, an eyebrow on hair) and stays.
///
/// Returns whether any label changed.
fn refine(
    labels: &mut [u16],
    raw: &[[u8; 3]],
    src: &[[u8; 3]],
    pal: &[LumaChroma],
    w: usize,
    h: usize,
    p: &Params,
) -> bool {
    let (region, regions) = components(labels, w, h);
    if regions.len() < 2 {
        return false;
    }
    let (adj, per) = adjacency_and_perimeter(&region, regions.len(), w, h);
    let color = |r: u32| pal[regions[r as usize].label as usize];
    // Strict total order so every merge points at a bigger region and chains cannot cycle.
    let bigger = |a: u32, b: u32| {
        let (ra, rb) = (&regions[a as usize], &regions[b as usize]);
        (ra.area, std::cmp::Reverse(a)) > (rb.area, std::cmp::Reverse(b))
    };
    // The bigger neighbor each region duplicates (nearest color within `dup_contrast`).
    let dup: Vec<u32> = (0..regions.len() as u32)
        .map(|r| {
            adj[r as usize]
                .iter()
                .filter(|&&(n, _)| bigger(n, r))
                .map(|&(n, _)| (n, color(r).dist(color(n))))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .filter(|&(_, d)| d < p.dup_contrast)
                .map_or(NONE, |(n, _)| n)
        })
        .collect();
    let distinct = distinct_fills(&region, &regions, &dup, src, pal, w, h);
    let fates: Vec<Fate> = (0..regions.len() as u32)
        .map(|r| {
            let reg = &regions[r as usize];
            let own = color(r);
            let larger: Vec<(u32, u32)> = adj[r as usize]
                .iter()
                .copied()
                .filter(|&(n, _)| bigger(n, r))
                .collect();
            if larger.is_empty() {
                return Fate::Keep;
            }
            let thickness = 2.0 * reg.area as f32 / per[r as usize].max(1) as f32;
            if reg.area <= p.bridge_area || thickness < 2.2 {
                let mut best: Option<(u32, u32, u32)> = None;
                for (i, &(a, sa)) in larger.iter().enumerate() {
                    for &(b, sb) in &larger[i + 1..] {
                        let (ca, cb) = (color(a), color(b));
                        if ca == cb || (sa + sb) * 4 < per[r as usize] * 3 {
                            continue;
                        }
                        let ab = ca.dist(cb);
                        if ab < 0.1 {
                            continue;
                        }
                        let (t, off) = project(own, ca, cb);
                        if (0.06..=0.94).contains(&t)
                            && off <= (0.15 * ab).max(0.03)
                            && best.is_none_or(|bst| sa + sb > bst.2)
                        {
                            best = Some((a, b, sa + sb));
                        }
                    }
                }
                if let Some((a, b, _)) = best {
                    return Fate::Split(a, b);
                }
            }
            // Near-duplicate paint joins the neighbor it duplicates, unless a crisp step between
            // clean fills shows it is a deliberate subtle shade, which grain rules leave alone.
            match dup[r as usize] {
                NONE => {}
                _ if distinct[r as usize] => return Fate::Keep,
                n => return Fate::Into(n),
            }
            // Low-energy specks join the neighbor they border most for their color difference;
            // color dominates, so a faded ink tip rejoins its ink rather than the paper around it.
            let score =
                |&(n, shared): &(u32, u32)| shared as f32 / (own.dist(color(n)) + 0.01).powi(2);
            let target = larger
                .iter()
                .max_by(|a, b| score(a).total_cmp(&score(b)))
                .map_or(larger[0].0, |&(n, _)| n);
            let contrast = own.dist(color(target));
            if reg.area as f32 * contrast * contrast < p.absorb_energy {
                Fate::Into(target)
            } else {
                Fate::Keep
            }
        })
        .collect();
    if fates.iter().all(|f| *f == Fate::Keep) {
        return false;
    }
    // Final label each region resolves to, following merge chains toward bigger regions.
    let mut resolved: Vec<Option<u16>> = vec![None; regions.len()];
    fn resolve(r: u32, fates: &[Fate], regions: &[Region], memo: &mut [Option<u16>]) -> u16 {
        if let Some(l) = memo[r as usize] {
            return l;
        }
        let l = match fates[r as usize] {
            Fate::Into(t) => resolve(t, fates, regions, memo),
            _ => regions[r as usize].label,
        };
        memo[r as usize] = Some(l);
        l
    }
    for r in 0..regions.len() as u32 {
        resolve(r, &fates, &regions, &mut resolved);
    }
    let label_of = |r: u32| resolved[r as usize].unwrap_or(regions[r as usize].label);
    par::chunks_mut(labels, w, |y, row| {
        for (x, l) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let id = region[i];
            if id == NONE {
                continue;
            }
            *l = match fates[id as usize] {
                Fate::Split(a, b) => {
                    // Only bridge pixels need their original, pre-deblend color.
                    let (t, _) = project(LumaChroma::from_rgb8(raw[i]), color(a), color(b));
                    label_of(if t < 0.5 { a } else { b })
                }
                _ => label_of(id),
            };
        }
    });
    true
}

/// Edge evidence between a near-duplicate region and the neighbor it would merge into,
/// measured on unfiltered pixels.
#[derive(Clone, Copy, Default)]
struct Step {
    /// Shared cracks.
    cracks: u32,
    /// Summed color step across those cracks, in units of the palette gap.
    step: f32,
    /// Cracks whose step is 0.5..=1.5 palette gaps.
    matched: u32,
    /// Pixels whose four neighbors share their region.
    interior: u32,
    /// Sum and squared-norm sum of interior colors, offset by the region's palette color.
    sum: [f32; 3],
    sum_sq: f32,
}

impl Step {
    fn merge(&mut self, o: &Step) {
        self.cracks += o.cracks;
        self.step += o.step;
        self.matched += o.matched;
        self.interior += o.interior;
        self.sum = [0, 1, 2].map(|k| self.sum[k] + o.sum[k]);
        self.sum_sq += o.sum_sq;
    }
}

/// Which near-duplicate regions (`dup[r] != NONE`) are deliberate subtle fills rather than a
/// split of one paint. Measured on unfiltered pixels, since the edge-preserving filters smear
/// low-contrast steps. A deliberate fill
/// - steps cleanly into its neighbor: across most shared cracks, and on average, the color
///   change between the pixels one step out on either side matches the palette gap, where a
///   split through a soft ramp or compression blotch changes far less and erratically;
/// - is flat: it has a real interior whose spread is under a third of the gap.
fn distinct_fills(
    region: &[u32],
    regions: &[Region],
    dup: &[u32],
    src: &[[u8; 3]],
    pal: &[LumaChroma],
    w: usize,
    h: usize,
) -> Vec<bool> {
    let mut out = vec![false; regions.len()];
    // Compact accumulator slot per candidate region.
    let cands: Vec<u32> = (0..regions.len() as u32)
        .filter(|&r| dup[r as usize] != NONE)
        .collect();
    if cands.is_empty() {
        return out;
    }
    let mut slot = vec![NONE; regions.len()];
    for (k, &r) in cands.iter().enumerate() {
        slot[r as usize] = k as u32;
    }
    let color = |r: u32| pal[regions[r as usize].label as usize];
    let diff = |a: LumaChroma, b: LumaChroma| [a.y - b.y, a.a - b.a, a.b - b.b];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    // Only the pixels read are converted, and only rows touching a candidate are scanned.
    let lc = |i: usize| LumaChroma::from_rgb8(src[i]);
    let y0 = cands
        .iter()
        .map(|&r| regions[r as usize].bbox[1] as usize)
        .min()
        .unwrap_or(0);
    let y1 = cands
        .iter()
        .map(|&r| regions[r as usize].bbox[3] as usize)
        .max()
        .unwrap_or(0);
    let y0 = y0.saturating_sub(1);
    const BAND: usize = 64;
    let bands = par::map_range((y1 + 1 - y0).div_ceil(BAND), |band| {
        let mut acc = vec![Step::default(); cands.len()];
        for y in y0 + band * BAND..(y0 + (band + 1) * BAND).min(y1 + 1) {
            for x in 0..w {
                let i = y * w + x;
                let a = region[i];
                if a == NONE {
                    continue;
                }
                let sa = slot[a as usize];
                if sa != NONE
                    && (1..w - 1).contains(&x)
                    && (1..h - 1).contains(&y)
                    && [i - 1, i + 1, i - w, i + w].iter().all(|&k| region[k] == a)
                {
                    let d = diff(lc(i), color(a));
                    let e = &mut acc[sa as usize];
                    e.interior += 1;
                    e.sum = [e.sum[0] + d[0], e.sum[1] + d[1], e.sum[2] + d[2]];
                    e.sum_sq += dot(d, d);
                }
                for (dx, dy) in [(1, 0), (0, 1)] {
                    let (x1, y1) = (x + dx, y + dy);
                    if x1 >= w || y1 >= h {
                        continue;
                    }
                    let j = y1 * w + x1;
                    let b = region[j];
                    // Orient the crack from the duplicate `r` into its neighbor, reading the
                    // pixels one step further out on each side so a one-pixel anti-alias ramp
                    // still counts.
                    let before = if x >= dx && y >= dy {
                        i - dy * w - dx
                    } else {
                        i
                    };
                    let after = if x1 + dx < w && y1 + dy < h {
                        j + dy * w + dx
                    } else {
                        j
                    };
                    let (r, inner, outer) = if b != NONE && dup[a as usize] == b {
                        (a, before, after)
                    } else if b != NONE && dup[b as usize] == a {
                        (b, after, before)
                    } else {
                        continue;
                    };
                    let gap = diff(color(r), color(dup[r as usize]));
                    let s = dot(diff(lc(inner), lc(outer)), gap) / dot(gap, gap).max(1e-12);
                    let e = &mut acc[slot[r as usize] as usize];
                    e.cracks += 1;
                    e.step += s;
                    e.matched += (0.5..=1.5).contains(&s) as u32;
                }
            }
        }
        acc
    });
    let mut acc = vec![Step::default(); cands.len()];
    for band in &bands {
        for (e, o) in acc.iter_mut().zip(band) {
            e.merge(o);
        }
    }
    for (&r, e) in cands.iter().zip(&acc) {
        if e.cracks == 0 || e.interior * 4 < regions[r as usize].area {
            continue;
        }
        let n = e.interior as f32;
        let mean = e.sum.map(|v| v / n);
        let spread = (e.sum_sq / n - dot(mean, mean)).max(0.0).sqrt();
        let gap = color(r).dist(color(dup[r as usize]));
        out[r as usize] = spread * 3.0 <= gap
            && e.matched * 4 >= e.cracks * 3
            && (0.6..=1.4).contains(&(e.step / e.cracks as f32));
    }
    out
}

/// Position `t` of `c` along the segment `a..b` (unclamped) and its distance off that segment.
fn project(c: LumaChroma, a: LumaChroma, b: LumaChroma) -> (f32, f32) {
    let ab = [b.y - a.y, b.a - a.a, b.b - a.b];
    let ac = [c.y - a.y, c.a - a.a, c.b - a.b];
    let l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if l2 < 1e-12 {
        return (0.0, c.dist(a));
    }
    let t = (ac[0] * ab[0] + ac[1] * ab[1] + ac[2] * ab[2]) / l2;
    let tc = t.clamp(0.0, 1.0);
    let q = LumaChroma {
        y: a.y + tc * ab[0],
        a: a.a + tc * ab[1],
        b: a.b + tc * ab[2],
    };
    (t, c.dist(q))
}

/// Drops palette entries no region uses and renumbers labels to match.
pub fn compact(seg: &mut Segmentation, palette: &[[u8; 3]]) -> Vec<[u8; 3]> {
    let mut remap = vec![NO_LABEL; palette.len()];
    let mut out = Vec::new();
    for reg in &mut seg.regions {
        let slot = &mut remap[reg.label as usize];
        if *slot == NO_LABEL {
            *slot = out.len() as u16;
            out.push(palette[reg.label as usize]);
        }
        reg.label = *slot;
    }
    out
}

/// RGB distance from its palette color at which a region earns its own.
const OWN_COLOR_GAP: f32 = 24.0;

/// Gives flat regions that their palette color misrepresents a color of their own, worst total
/// error first, while the palette has room. Without it a tiny highlight takes the nearest
/// color of some unrelated area, such as skin for a glint in an eye. `colors` are deblended,
/// so the anti-aliasing of a thin line does not dilute its color.
pub fn own_colors(
    seg: &mut Segmentation,
    palette: &mut Vec<[u8; 3]>,
    colors: &[[u8; 3]],
    fills: &[Option<Gradient>],
    max_colors: usize,
) {
    let mut sums = vec![[0u64; 3]; seg.regions.len()];
    for (&r, c) in seg.region.iter().zip(colors) {
        if r != NONE {
            for (sum, &v) in sums[r as usize].iter_mut().zip(c) {
                *sum += u64::from(v);
            }
        }
    }
    let mut misfits: Vec<(f32, usize, [u8; 3])> = Vec::new();
    for (r, reg) in seg.regions.iter().enumerate() {
        if fills[r].is_some() {
            continue;
        }
        let area = reg.area as f32;
        let mean = sums[r].map(|v| (v as f32 / area).round() as u8);
        let current = palette[reg.label as usize];
        let gap_sq: f32 = mean
            .iter()
            .zip(current)
            .map(|(&a, b)| f32::from(a.abs_diff(b)).powi(2))
            .sum();
        if gap_sq > OWN_COLOR_GAP * OWN_COLOR_GAP {
            misfits.push((gap_sq * area, r, mean));
        }
    }
    misfits.sort_by(|a, b| b.0.total_cmp(&a.0));
    misfits.truncate(max_colors.saturating_sub(palette.len()));
    for (_, r, mean) in misfits {
        seg.regions[r].label = palette.len() as u16;
        palette.push(mean);
    }
}

/// Contrast-sensitive Potts weights to the right (`h`) and down (`v`) neighbor.
fn edge_weights(
    lc: &[LumaChroma],
    w: usize,
    h: usize,
    lambda: f32,
    sigma: f32,
) -> (Vec<f32>, Vec<f32>) {
    let k = 1.0 / (2.0 * sigma * sigma);
    let wt = |a: LumaChroma, b: LumaChroma| lambda * (-a.dist_sq(b) * k).exp();
    let mut hw = vec![0f32; w * h];
    let mut vw = vec![0f32; w * h];
    par::chunks_mut(&mut hw, w, |y, row| {
        for x in 0..w.saturating_sub(1) {
            row[x] = wt(lc[y * w + x], lc[y * w + x + 1]);
        }
    });
    par::chunks_mut(&mut vw, w, |y, row| {
        if y + 1 < h {
            for (x, o) in row.iter_mut().enumerate() {
                *o = wt(lc[y * w + x], lc[(y + 1) * w + x]);
            }
        }
    });
    (hw, vw)
}

/// Red-black ICM: each half-sweep updates one checkerboard parity in parallel; those pixels
/// only read the other parity, so a double buffer makes the update exact.
fn relax(
    labels: &mut Vec<u16>,
    best: &[u16],
    lc: &[LumaChroma],
    pal: &[LumaChroma],
    w: usize,
    h: usize,
    p: &Params,
) {
    let (hw, vw) = edge_weights(lc, w, h, p.mrf_lambda, p.mrf_sigma);
    for _ in 0..p.mrf_sweeps {
        let mut changed = false;
        for parity in 0..2 {
            let cur = &*labels;
            let mut next = cur.clone();
            par::chunks_mut(&mut next, w, |y, row| {
                for x in ((y + parity) % 2..w).step_by(2) {
                    let i = y * w + x;
                    let own = cur[i];
                    if own == NO_LABEL {
                        continue;
                    }
                    // Inside a patch of its best label, no candidate differs.
                    if best[i] == own
                        && (x == 0 || cur[i - 1] == own)
                        && (x + 1 == w || cur[i + 1] == own)
                        && (y == 0 || cur[i - w] == own)
                        && (y + 1 == h || cur[i + w] == own)
                    {
                        continue;
                    }
                    let mut nb: [(u16, f32); 4] = [(NO_LABEL, 0.0); 4];
                    if x > 0 {
                        nb[0] = (cur[i - 1], hw[i - 1]);
                    }
                    if x + 1 < w {
                        nb[1] = (cur[i + 1], hw[i]);
                    }
                    if y > 0 {
                        nb[2] = (cur[i - w], vw[i - w]);
                    }
                    if y + 1 < h {
                        nb[3] = (cur[i + w], vw[i]);
                    }
                    let energy = |l: u16| {
                        let mut e = lc[i].dist_sq(pal[l as usize]);
                        for &(q, wq) in &nb {
                            if q != NO_LABEL && q != l {
                                e += wq;
                            }
                        }
                        e
                    };
                    let mut pick = (own, energy(own));
                    for cand in [best[i], nb[0].0, nb[1].0, nb[2].0, nb[3].0] {
                        if cand != NO_LABEL && cand != pick.0 {
                            let e = energy(cand);
                            if e < pick.1 - 1e-7 {
                                pick = (cand, e);
                            }
                        }
                    }
                    row[x] = pick.0;
                }
            });
            changed |= next != *labels;
            *labels = next;
        }
        if !changed {
            break;
        }
    }
}

/// A horizontal run of one label: `x0..x1` on its row.
#[derive(Clone, Copy)]
struct Run {
    x0: u32,
    x1: u32,
    label: u16,
}

/// 4-connected components: label runs per row (in parallel), union-find over runs that
/// overlap with the same label on the next row, then ids in raster order of first pixel.
/// Returns per-pixel ids and regions.
pub fn components(labels: &[u16], w: usize, h: usize) -> (Vec<u32>, Vec<Region>) {
    let rows: Vec<Vec<Run>> = par::map_range(h, |y| {
        let row = &labels[y * w..(y + 1) * w];
        let mut runs = Vec::new();
        let mut x0 = 0;
        for x in 1..=w {
            if x == w || row[x] != row[x0] {
                if row[x0] != NO_LABEL {
                    runs.push(Run {
                        x0: x0 as u32,
                        x1: x as u32,
                        label: row[x0],
                    });
                }
                x0 = x;
            }
        }
        runs
    });
    let mut start = vec![0usize; h + 1];
    for y in 0..h {
        start[y + 1] = start[y] + rows[y].len();
    }
    let runs: Vec<Run> = rows.into_iter().flatten().collect();
    let mut parent: Vec<u32> = (0..runs.len() as u32).collect();
    fn find(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            let gp = parent[parent[i as usize] as usize];
            parent[i as usize] = gp;
            i = gp;
        }
        i
    }
    for y in 1..h {
        let (mut a, mut b) = (start[y - 1], start[y]);
        while a < start[y] && b < start[y + 1] {
            let (ra, rb) = (runs[a], runs[b]);
            if ra.x0 < rb.x1 && rb.x0 < ra.x1 && ra.label == rb.label {
                let (pa, pb) = (find(&mut parent, a as u32), find(&mut parent, b as u32));
                // The smaller root wins, so roots stay the earliest run in raster order.
                if pa < pb {
                    parent[pb as usize] = pa;
                } else if pb < pa {
                    parent[pa as usize] = pb;
                }
            }
            if ra.x1 <= rb.x1 {
                a += 1;
            } else {
                b += 1;
            }
        }
    }
    let mut run_id = vec![NONE; runs.len()];
    let mut regions: Vec<Region> = Vec::new();
    for y in 0..h {
        for k in start[y]..start[y + 1] {
            let root = find(&mut parent, k as u32) as usize;
            let run = runs[k];
            let rid = if root == k {
                regions.push(Region {
                    label: run.label,
                    area: 0,
                    touches_border: false,
                    bbox: [run.x0, y as u32, run.x1 - 1, y as u32],
                });
                (regions.len() - 1) as u32
            } else {
                run_id[root]
            };
            run_id[k] = rid;
            let reg = &mut regions[rid as usize];
            reg.area += run.x1 - run.x0;
            reg.touches_border |= run.x0 == 0 || run.x1 as usize == w || y == 0 || y + 1 == h;
            reg.bbox = [
                reg.bbox[0].min(run.x0),
                reg.bbox[1].min(y as u32),
                reg.bbox[2].max(run.x1 - 1),
                reg.bbox[3].max(y as u32),
            ];
        }
    }
    let mut id = vec![NONE; w * h];
    par::chunks_mut(&mut id, w, |y, row| {
        for k in start[y]..start[y + 1] {
            let run = runs[k];
            row[run.x0 as usize..run.x1 as usize].fill(run_id[k]);
        }
    });
    (id, regions)
}

/// Region adjacency graph as `(neighbor, shared crack count)` lists.
pub fn adjacency(region: &[u32], count: usize, w: usize, h: usize) -> Vec<Vec<(u32, u32)>> {
    adjacency_and_perimeter(region, count, w, h).0
}

/// Region adjacency graph, and each region's boundary crack count including cracks against
/// transparency and the image edge.
fn adjacency_and_perimeter(
    region: &[u32],
    count: usize,
    w: usize,
    h: usize,
) -> (Vec<Vec<(u32, u32)>>, Vec<u32>) {
    // Per row: pair keys of cracks between two regions, and regions cracked against nothing.
    let rows: Vec<(Vec<u64>, Vec<u32>)> = par::map_range(h, |y| {
        let mut keys = Vec::new();
        let mut open = Vec::new();
        let mut push = |a: u32, b: u32| {
            if a == b {
                return;
            }
            match (a == NONE, b == NONE) {
                (false, false) => {
                    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                    keys.push(((lo as u64) << 32) | hi as u64);
                }
                (false, true) => open.push(a),
                (true, false) => open.push(b),
                (true, true) => {}
            }
        };
        for x in 0..w {
            let i = y * w + x;
            let r = region[i];
            push(r, if x + 1 < w { region[i + 1] } else { NONE });
            push(r, if y + 1 < h { region[i + w] } else { NONE });
            if x == 0 {
                push(r, NONE);
            }
            if y == 0 {
                push(r, NONE);
            }
        }
        (keys, open)
    });
    let mut per = vec![0u32; count];
    let mut keys = Vec::new();
    for (k, open) in rows {
        keys.extend(k);
        for r in open {
            per[r as usize] += 1;
        }
    }
    keys.sort_unstable();
    let mut adj = vec![Vec::new(); count];
    for run in keys.chunk_by(|a, b| a == b) {
        let (a, b) = ((run[0] >> 32) as u32, run[0] as u32);
        let shared = run.len() as u32;
        adj[a as usize].push((b, shared));
        adj[b as usize].push((a, shared));
        per[a as usize] += shared;
        per[b as usize] += shared;
    }
    (adj, per)
}

/// Merges regions below `min_area` into their best neighbor (long shared border, close color),
/// keeping tiny high-contrast features at high detail, then tightens until the region budget fits.
fn absorb(
    mut labels: Vec<u16>,
    pal: &[LumaChroma],
    w: usize,
    h: usize,
    p: &Params,
) -> Segmentation {
    let mut min_area = p.min_area;
    loop {
        let mut pass = 0;
        let (region, regions) = loop {
            let (region, regions) = components(&labels, w, h);
            pass += 1;
            if pass > 8 {
                break (region, regions);
            }
            let adj = adjacency(&region, regions.len(), w, h);
            let mut target: Vec<Option<u32>> = vec![None; regions.len()];
            for (r, reg) in regions.iter().enumerate() {
                if reg.area >= min_area || adj[r].is_empty() {
                    continue;
                }
                let own = pal[reg.label as usize];
                if p.keep_area > 0 && reg.area >= p.keep_area {
                    let closest = adj[r]
                        .iter()
                        .map(|&(n, _)| own.dist(pal[regions[n as usize].label as usize]))
                        .fold(f32::INFINITY, f32::min);
                    if closest > p.keep_contrast {
                        continue;
                    }
                }
                let mut pick: Option<(f32, u32)> = None;
                for &(n, shared) in &adj[r] {
                    let other = &regions[n as usize];
                    let bigger =
                        other.area > reg.area || (other.area == reg.area && (n as usize) < r);
                    if !bigger {
                        continue;
                    }
                    let score = shared as f32 / (own.dist(pal[other.label as usize]) + 0.03);
                    if pick.is_none_or(|b| score > b.0) {
                        pick = Some((score, n));
                    }
                }
                target[r] = pick.map(|(_, n)| n);
            }
            if target.iter().all(Option::is_none) {
                break (region, regions);
            }
            let resolved: Vec<u16> = (0..regions.len())
                .map(|mut r| {
                    while let Some(t) = target[r] {
                        r = t as usize;
                    }
                    regions[r].label
                })
                .collect();
            par::chunks_mut(&mut labels, w, |y, row| {
                for (x, l) in row.iter_mut().enumerate() {
                    let id = region[y * w + x];
                    if id != NONE {
                        *l = resolved[id as usize];
                    }
                }
            });
        };
        if regions.len() <= p.max_regions || min_area > (w * h) as u32 {
            return Segmentation {
                width: w,
                height: h,
                region,
                regions,
            };
        }
        min_area = (min_area as f32 * 1.6).ceil() as u32 + 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::to_luma_chroma;
    use crate::options::{Options, Preset};
    use crate::quantize::deblend;

    fn raster(w: usize, h: usize, f: impl Fn(usize, usize) -> [u8; 3]) -> Raster {
        Raster {
            width: w,
            height: h,
            rgb: (0..w * h).map(|i| f(i % w, i / w)).collect(),
            opaque: vec![true; w * h],
        }
    }

    fn run(r: &Raster, pal: &[[u8; 3]], preset: Preset) -> Segmentation {
        let p = Params::resolve(preset, &Options::default());
        segment(r, r, &deblend(r), pal, &p)
    }

    #[test]
    fn misrepresented_regions_get_their_own_color_within_the_limit() {
        // Paper, a near match, then a small and a large glint that share the paper's label.
        let labels = [0, 0, 1, 0, 1, 0, 0];
        let colors = [220, 220, 40, 100, 40, 100, 100].map(|v| [v; 3]);
        let trace = |max_colors| {
            let (region, regions) = components(&labels, 7, 1);
            let mut seg = Segmentation {
                width: 7,
                height: 1,
                region,
                regions,
            };
            let fills = vec![None; seg.regions.len()];
            let mut palette = vec![[215; 3], [40; 3]];
            own_colors(&mut seg, &mut palette, &colors, &fills, max_colors);
            let at = |x: usize| palette[seg.regions[seg.region[x] as usize].label as usize];
            [0, 3, 5].map(at)
        };
        assert_eq!(trace(4), [[215; 3], [100; 3], [100; 3]]);
        assert_eq!(trace(3), [[215; 3], [215; 3], [100; 3]]);
        assert_eq!(trace(2), [[215; 3]; 3]);
    }

    #[test]
    fn components_are_four_connected() {
        // Diagonal-only contact keeps two separate regions.
        let labels = vec![0, 1, 1, 0];
        let (id, regions) = components(&labels, 2, 2);
        assert_eq!(regions.len(), 4);
        assert_ne!(id[0], id[3]);
        let adj = adjacency(&id, regions.len(), 2, 2);
        assert_eq!(adj[id[0] as usize].len(), 2);
    }

    #[test]
    fn diagonal_repair_requires_coverage_and_continuation() {
        let pal = to_luma_chroma(&[[220; 3], [80; 3]]);
        for flip in [false, true] {
            let idx = |x: usize, y: usize| y * 8 + if flip { 7 - x } else { x };
            let mut src = raster(8, 8, |_, _| [220; 3]);
            let mut labels = [0; 64];
            for i in 2..=5 {
                labels[idx(i, i)] = 1;
                src.rgb[idx(i, i)] = [80; 3];
            }
            let original = labels;
            connect_diagonals(&mut labels, &src, &pal);
            assert_eq!(labels, original, "hard corner contacts stay separate");
            for i in 2..5 {
                src.rgb[idx(i + 1, i)] = [165; 3];
            }
            connect_diagonals(&mut labels, &src, &pal);
            let (regions, _) = components(&labels, 8, 8);
            assert_eq!(regions[idx(2, 2)], regions[idx(5, 5)]);
            assert_ne!(regions[idx(2, 2)], regions[idx(0, 0)]);
            for i in 2..5 {
                assert_eq!(labels[idx(i + 1, i)], 1);
                assert_eq!(labels[idx(i, i + 1)], 0);
            }
            let mut isolated = original;
            for i in [2, 5] {
                isolated[idx(i, i)] = NO_LABEL;
            }
            let before = isolated;
            connect_diagonals(&mut isolated, &src, &pal);
            assert_eq!(isolated, before, "a pair alone does not define a line");
        }
    }

    #[test]
    fn mrf_snaps_aa_fringe_and_keeps_thin_lines() {
        let white = [255, 255, 255];
        let ink = [20, 20, 30];
        // A one-pixel ink line at x=20 and an anti-aliased edge at x=40.
        let r = raster(60, 30, |x, _| match x {
            20 => ink,
            39 => [200, 200, 202],
            40 => [75, 75, 83],
            x if x > 40 => ink,
            _ => white,
        });
        let s = run(&r, &[white, ink], Preset::Lineart);
        let label = |x: usize, y: usize| s.regions[s.region[y * 60 + x] as usize].label;
        for y in 0..30 {
            assert_eq!(label(20, y), 1, "thin line kept");
            assert_eq!(label(39, y), 0);
            assert_eq!(label(40, y), 1);
        }
        assert_eq!(s.regions.len(), 4);
    }

    /// Runs one refine pass over hand-placed labels; `colors` holds the palette and each pixel's
    /// raw color comes from `raw`.
    fn refined(
        labels: &[u16],
        raw: impl Fn(usize) -> [u8; 3],
        colors: &[[u8; 3]],
        w: usize,
    ) -> Vec<u16> {
        let p = Params::resolve(Preset::Cel, &Options::default());
        refined_with(labels, raw, colors, w, &p)
    }

    fn refined_with(
        labels: &[u16],
        raw: impl Fn(usize) -> [u8; 3],
        colors: &[[u8; 3]],
        w: usize,
        p: &Params,
    ) -> Vec<u16> {
        let h = labels.len() / w;
        let rgb: Vec<[u8; 3]> = (0..labels.len()).map(raw).collect();
        let mut out = labels.to_vec();
        refine(&mut out, &rgb, &rgb, &to_luma_chroma(colors), w, h, p);
        out
    }

    const HAIR: [u8; 3] = [0x42; 3];
    const BROW: [u8; 3] = [0x37; 3];

    #[test]
    fn crisp_subtle_fill_survives_and_soft_or_noisy_duplicates_merge() {
        // Hair with three near-duplicate patches, all within `dup_contrast`: a crisp flat brow,
        // a soft radial blotch and a flat patch riddled with compression-like noise.
        let (w, h) = (60, 24);
        let blob = |x: usize, y: usize| (x as f32 - 30.0).hypot(y as f32 - 12.0);
        let labels: Vec<u16> = (0..w * h)
            .map(|i| match (i % w, i / w) {
                (5..15, 9..15) | (45..55, 9..15) => 1,
                (x, y) if blob(x, y) < 4.0 => 1,
                _ => 0,
            })
            .collect();
        let raw = |i: usize| match (i % w, i / w) {
            (5..15, 9..15) => BROW,
            (x @ 45..55, y @ 9..15) => [(55 + (x * 7 + y * 13) % 5 * 4 - 8) as u8; 3],
            (x, y) => [(66.0 - 11.0 * (1.0 - blob(x, y) / 8.0).clamp(0.0, 1.0)).round() as u8; 3],
        };
        let out = refined(&labels, raw, &[HAIR, BROW], w);
        let brow = |x0: usize, x1: usize| {
            (0..w * h)
                .filter(|&i| (x0..x1).contains(&(i % w)) && out[i] == 1)
                .count()
        };
        assert_eq!(brow(5, 15), 60, "crisp brow kept");
        assert_eq!(brow(20, 40), 0, "soft blotch merged");
        assert_eq!(brow(45, 55), 0, "noisy patch merged");
    }

    #[test]
    fn fixed_palette_keeps_near_duplicates_apart() {
        // A large soft blotch: too much energy for grain absorption, so only the duplicate
        // rule merges it, and a fixed palette turns that rule off.
        let t = |i: usize| 1.0 - ((i % 48) as f32 - 24.0).hypot((i / 48) as f32 - 24.0) / 30.0;
        let labels: Vec<u16> = (0..48 * 48).map(|i| (t(i) > 0.5) as u16).collect();
        let raw = |i: usize| [(66.0 - 11.0 * t(i).max(0.0)).round() as u8; 3];
        let kept = |p: &Params| refined_with(&labels, raw, &[HAIR, BROW], 48, p).contains(&1);
        assert!(!kept(&Params::resolve(Preset::Cel, &Options::default())));
        let fixed = Options {
            colors: Some(crate::options::Colors::Fixed(vec![HAIR, BROW])),
            ..Options::default()
        };
        assert!(kept(&Params::resolve(Preset::Cel, &fixed)));
    }

    #[test]
    fn fringe_crumbs_split_between_their_neighbors() {
        // Red | blue with a one-pixel purple crumb along the seam: its upper half reads reddish,
        // its lower half bluish, and each half joins the side it is closer to.
        let (red, blue, purple) = ([220, 40, 40], [40, 60, 220], [130, 50, 130]);
        let (w, h) = (20, 16);
        let labels: Vec<u16> = (0..w * h)
            .map(|i| match i % w {
                0..10 => 0,
                10 => 2,
                _ => 1,
            })
            .collect();
        let raw = |i: usize| match (i % w, i / w) {
            (10, y) if y < h / 2 => [170, 45, 90],
            (10, _) => [90, 55, 170],
            (x, _) if x < 10 => red,
            _ => blue,
        };
        let out = refined(&labels, raw, &[red, blue, purple], w);
        for y in 0..h {
            assert_eq!(out[y * w + 10], if y < h / 2 { 0 } else { 1 }, "row {y}");
        }
    }

    #[test]
    fn faint_stipple_is_absorbed_and_contrasty_marks_stay() {
        // A 3x3 faint stipple dot and a 3x3 black dot on paper.
        let (paper, stipple, black) = ([235, 230, 220], [205, 200, 190], [20, 20, 20]);
        let w = 24;
        let labels: Vec<u16> = (0..w * w)
            .map(|i| match (i % w, i / w) {
                (4..7, 4..7) => 1,
                (15..18, 15..18) => 2,
                _ => 0,
            })
            .collect();
        let colors = [paper, stipple, black];
        let out = refined(&labels, |i| colors[labels[i] as usize], &colors, w);
        assert!(!out.contains(&1), "stipple absorbed into paper");
        assert_eq!(out.iter().filter(|&&l| l == 2).count(), 9, "ink dot kept");
    }

    #[test]
    fn isolated_noise_specks_are_absorbed() {
        let r = raster(40, 40, |x, y| {
            if (x * 7 + y * 13) % 97 == 0 {
                [120, 120, 120]
            } else {
                [250, 250, 250]
            }
        });
        let s = run(&r, &[[250, 250, 250], [120, 120, 120]], Preset::Icon);
        assert_eq!(s.regions.len(), 1);
    }
}
