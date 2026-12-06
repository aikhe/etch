//! Palette labeling with a contrast-sensitive Potts MRF, connected components, region
//! adjacency, and speck absorption.

use crate::color::{LumaChroma, to_luma_chroma};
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

pub fn segment(r: &Raster, db: &Deblended, palette: &[[u8; 3]], p: &Params) -> Segmentation {
    let (w, h) = (r.width, r.height);
    let lc = to_luma_chroma(&db.rgb);
    let pal: Vec<LumaChroma> = palette.iter().map(|&c| LumaChroma::from_rgb8(c)).collect();

    let mut best = vec![NO_LABEL; w * h];
    par::chunks_mut(&mut best, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let i = y * w + x;
            if r.opaque[i] {
                *o = nearest(&pal, lc[i]).0 as u16;
            }
        }
    });
    let mut labels = best.clone();
    if p.fixed_palette.is_none() || palette.len() > 1 {
        relax(&mut labels, &best, &lc, &pal, w, h, p);
    }
    absorb(labels, &pal, w, h, p)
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

/// 4-connected components by two-pass union-find. Returns per-pixel ids and regions.
pub fn components(labels: &[u16], w: usize, h: usize) -> (Vec<u32>, Vec<Region>) {
    let n = w * h;
    let mut parent: Vec<u32> = (0..n as u32).collect();
    fn find(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            let gp = parent[parent[i as usize] as usize];
            parent[i as usize] = gp;
            i = gp;
        }
        i
    }
    let union = |parent: &mut [u32], a: u32, b: u32| {
        let (ra, rb) = (find(parent, a), find(parent, b));
        if ra < rb {
            parent[rb as usize] = ra;
        } else if rb < ra {
            parent[ra as usize] = rb;
        }
    };
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let l = labels[i];
            if l == NO_LABEL {
                continue;
            }
            if x > 0 && labels[i - 1] == l {
                union(&mut parent, i as u32, (i - 1) as u32);
            }
            if y > 0 && labels[i - w] == l {
                union(&mut parent, i as u32, (i - w) as u32);
            }
        }
    }
    let mut id = vec![NONE; n];
    let mut regions: Vec<Region> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if labels[i] == NO_LABEL {
                continue;
            }
            let root = find(&mut parent, i as u32) as usize;
            let rid = if root == i {
                regions.push(Region {
                    label: labels[i],
                    area: 0,
                    touches_border: false,
                    bbox: [x as u32, y as u32, x as u32, y as u32],
                });
                (regions.len() - 1) as u32
            } else {
                id[root]
            };
            id[i] = rid;
            let reg = &mut regions[rid as usize];
            reg.area += 1;
            reg.touches_border |= x == 0 || y == 0 || x + 1 == w || y + 1 == h;
            reg.bbox = [
                reg.bbox[0].min(x as u32),
                reg.bbox[1].min(y as u32),
                reg.bbox[2].max(x as u32),
                reg.bbox[3].max(y as u32),
            ];
        }
    }
    (id, regions)
}

/// Region adjacency graph as `(neighbor, shared crack count)` lists.
pub fn adjacency(region: &[u32], count: usize, w: usize, h: usize) -> Vec<Vec<(u32, u32)>> {
    let mut keys: Vec<u64> = Vec::new();
    let mut push = |a: u32, b: u32| {
        if a != b && a != NONE && b != NONE {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            keys.push(((lo as u64) << 32) | hi as u64);
        }
    };
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if x + 1 < w {
                push(region[i], region[i + 1]);
            }
            if y + 1 < h {
                push(region[i], region[i + w]);
            }
        }
    }
    keys.sort_unstable();
    let mut adj = vec![Vec::new(); count];
    let mut i = 0;
    while i < keys.len() {
        let mut j = i;
        while j < keys.len() && keys[j] == keys[i] {
            j += 1;
        }
        let (a, b) = ((keys[i] >> 32) as u32, keys[i] as u32);
        let shared = (j - i) as u32;
        adj[a as usize].push((b, shared));
        adj[b as usize].push((a, shared));
        i = j;
    }
    adj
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
        segment(r, &deblend(r), pal, &p)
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
