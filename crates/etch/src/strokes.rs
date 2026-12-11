//! Medial-axis centerlines for thin ink: exact distance transform, Zhang–Suen thinning, skeleton graph
//! tracing, and spur pruning, plus the line-art pass that turns thin ink regions into strokes.

use std::collections::HashSet;

use crate::curves::{Curve, Shaping, shape_polyline};
use crate::par;
use crate::segment::{self, Segmentation};

const INF: f32 = 1e20;
const NONE: usize = usize::MAX;
/// 8-neighborhood clockwise from north (Zhang–Suen P2..P9); even indices are the 4-neighbors.
#[rustfmt::skip]
const DIRS: [(isize, isize); 8] = [(0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)];

/// One centerline stroke in pixel coordinates (pixel (x, y) has its center at (x + 0.5, y + 0.5)).
#[derive(Clone, Debug, PartialEq)]
pub struct Centerline {
    /// Ordered polyline along the skeleton, at pixel centers. Closed loops repeat no point; see `closed`.
    pub points: Vec<[f32; 2]>,
    /// Per-point full stroke width estimate in pixels (same length as points).
    pub widths: Vec<f32>,
    pub closed: bool,
}

impl Centerline {
    pub fn median_width(&self) -> f32 {
        let mut widths = self.widths.clone();
        let mid = widths.len() / 2;
        *widths.select_nth_unstable_by(mid, f32::total_cmp).1
    }

    /// Polyline length, including the closing edge of a loop.
    fn length(&self) -> f32 {
        let n = self.points.len();
        let edges = if self.closed { n } else { n.saturating_sub(1) };
        (0..edges)
            .map(|i| {
                let (a, b) = (self.points[i], self.points[(i + 1) % n]);
                (b[0] - a[0]).hypot(b[1] - a[1])
            })
            .sum()
    }
}

/// Exact squared Euclidean distance transform (Felzenszwalb–Huttenlocher 1D lower-envelope pass, run
/// over columns then rows). Returns for every pixel the squared distance (in pixels²) from its center
/// to the nearest pixel center where `inside` is false. Pixels outside the image count as NOT inside
/// (so the image border acts as background).
pub fn distance_squared(inside: &[bool], w: usize, h: usize) -> Vec<f32> {
    let (pw, ph) = (w + 2, h + 2);
    let padded = |i: usize| (i / w + 1) * pw + i % w + 1;
    let mut grid = vec![0.0; pw * ph];
    for i in (0..w * h).filter(|&i| inside[i]) {
        grid[padded(i)] = INF;
    }
    // Columns run as rows of the transpose, then rows; every line is independent.
    let mut cols = transpose(&grid, pw, ph);
    edt_rows(&mut cols, ph);
    let mut grid = transpose(&cols, ph, pw);
    edt_rows(&mut grid, pw);
    (0..w * h).map(|i| grid[padded(i)]).collect()
}

/// Runs the 1D transform in place over every `len`-long row of `grid`.
fn edt_rows(grid: &mut [f32], len: usize) {
    par::chunks_mut(grid, len, |_, row| {
        let f = row.to_vec();
        let (mut v, mut z) = (vec![0; len], vec![0.0; len + 1]);
        edt_1d(&f, row, &mut v, &mut z);
    });
}

/// Transpose of a row-major `w`×`h` grid, in cache-sized tiles.
fn transpose(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    const TILE: usize = 32;
    let mut out = vec![0.0; w * h];
    par::chunks_mut(&mut out, h * TILE, |b, block| {
        let x0 = b * TILE;
        for y0 in (0..h).step_by(TILE) {
            for (dx, col) in block.chunks_mut(h).enumerate() {
                for y in y0..(y0 + TILE).min(h) {
                    col[y] = src[y * w + x0 + dx];
                }
            }
        }
    });
    out
}

/// Lower envelope of the parabolas rooted at `f`, sampled at every index into `d`.
fn edt_1d(f: &[f32], d: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let sect = |q: usize, p: usize| ((f[q] - f[p]) / (q - p) as f32 + (q + p) as f32) / 2.0;
    let mut k = 0;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..f.len() {
        let mut s = sect(q, v[k]);
        while s <= z[k] {
            k -= 1;
            s = sect(q, v[k]);
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f32::INFINITY;
    }
    k = 0;
    for (q, out) in d.iter_mut().enumerate() {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let dq = q.abs_diff(v[k]) as f32;
        *out = dq * dq + f[v[k]];
    }
}

/// Skeletonizes `inside` (one connected ink region) and returns its centerlines, or `None` when the
/// region is not stroke-like: its thickness exceeds `max_width` (90th percentile of skeleton widths
/// above `max_width`, or the 98th above 1.6 * `max_width`), or it has no skeleton.
///
/// Branches end at the centroid of their junction. Short endpoint-to-junction spurs are pruned and
/// branches meeting at a junction left with two of them are merged, so a pruned "Y" becomes one
/// line; junctions of degree 3+ keep one polyline per branch.
pub fn centerlines(inside: &[bool], w: usize, h: usize, max_width: f32) -> Option<Vec<Centerline>> {
    let d2 = distance_squared(inside, w, h);
    let mut sk = inside.to_vec();
    thin(&mut sk, w, h);
    drop_staircases(&mut sk, w, h);
    if !sk.contains(&true) {
        let peak = (0..sk.len())
            .filter(|&i| inside[i])
            .max_by(|&a, &b| d2[a].total_cmp(&d2[b]))?;
        sk[peak] = true;
    }
    let mut graph = Graph::trace(&sk, &d2, w, h);
    graph.prune();

    let branches: Vec<Branch> = graph.branches.into_iter().flatten().collect();
    let mut all: Vec<f32> = branches
        .iter()
        .flat_map(|b| b.pts.iter().map(|s| width(s.1)))
        .collect();
    let lines: Vec<Centerline> = par::map_range(branches.len(), |k| {
        let b = &branches[k];
        let mut widths: Vec<f32> = b.pts.iter().map(|s| width(s.1)).collect();
        let mut points: Vec<[f32; 2]> = b.pts.iter().map(|s| s.0).collect();
        recenter(inside, w, h, &mut points, &mut widths, b.closed);
        Centerline {
            points,
            widths: median5(&widths, b.closed),
            closed: b.closed,
        }
    });
    all.sort_by(f32::total_cmp);
    let p90 = *all.get((all.len().saturating_sub(1) as f32 * 0.9).round() as usize)?;
    // Crossings of several strokes widen locally; only a broad tail of wide points means a blob.
    let p98 = *all.get((all.len().saturating_sub(1) as f32 * 0.98).round() as usize)?;
    let thick = p90 > max_width || p98 > 1.6 * max_width;
    (!thick).then_some(lines)
}

/// Moves each skeleton point to the middle of its cross-section through `inside` and measures the
/// width there. Pixel skeletons of even-width lines sit half a pixel off-center and their distance
/// transform reads one pixel thin; the cross-section has neither bias. Points whose cross-section
/// runs far past the distance-transform width (junctions, line ends) keep their estimate.
fn recenter(
    inside: &[bool],
    w: usize,
    h: usize,
    pts: &mut [[f32; 2]],
    widths: &mut [f32],
    closed: bool,
) {
    const STEP: f32 = 0.1;
    let n = pts.len();
    if n < 3 {
        return;
    }
    let src = pts.to_vec();
    let at = |i: isize| -> [f32; 2] {
        if closed {
            src[i.rem_euclid(n as isize) as usize]
        } else {
            src[i.clamp(0, n as isize - 1) as usize]
        }
    };
    let filled = |p: [f32; 2]| {
        let (x, y) = (p[0].floor(), p[1].floor());
        x >= 0.0
            && y >= 0.0
            && (x as usize) < w
            && (y as usize) < h
            && inside[y as usize * w + x as usize]
    };
    for i in 0..n {
        let (a, b) = (at(i as isize - 2), at(i as isize + 2));
        let (tx, ty) = (b[0] - a[0], b[1] - a[1]);
        let len = tx.hypot(ty);
        if len < 1e-3 {
            continue;
        }
        let nrm = [-ty / len, tx / len];
        let limit = widths[i] + 2.0;
        let reach = |sign: f32| {
            let mut t = 0.0;
            while t < limit {
                t += STEP;
                if !filled([src[i][0] + sign * nrm[0] * t, src[i][1] + sign * nrm[1] * t]) {
                    return Some(t - 0.5 * STEP);
                }
            }
            None
        };
        if let (Some(l), Some(r)) = (reach(-1.0), reach(1.0))
            && l + r <= widths[i] + 1.6
        {
            let shift = 0.5 * (r - l);
            pts[i] = [src[i][0] + nrm[0] * shift, src[i][1] + nrm[1] * shift];
            widths[i] = l + r;
        }
    }
}

/// Full stroke width implied by a skeleton point's squared distance to the background.
fn width(d2: f32) -> f32 {
    (2.0 * d2.sqrt() - 1.0).max(1.0)
}

fn center(w: usize, i: usize) -> [f32; 2] {
    [(i % w) as f32 + 0.5, (i / w) as f32 + 0.5]
}

/// In-bounds 8-neighbor indices of pixel `i` (`None` where outside), in `DIRS` order.
fn around(w: usize, h: usize, i: usize) -> [Option<usize>; 8] {
    let (x, y) = ((i % w) as isize, (i / w) as isize);
    DIRS.map(|(dx, dy)| {
        let (x, y) = (x + dx, y + dy);
        (x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h)
            .then(|| y as usize * w + x as usize)
    })
}

/// Set 8-neighbors of pixel `i` in `m`.
fn neighbors(m: &[bool], w: usize, h: usize, i: usize) -> impl Iterator<Item = usize> {
    around(w, h, i).into_iter().flatten().filter(|&j| m[j])
}

/// Occupancy of the 8 neighbors of pixel `i` in `DIRS` order; out-of-bounds reads as empty.
fn ring(m: &[bool], w: usize, h: usize, i: usize) -> [bool; 8] {
    around(w, h, i).map(|j| j.is_some_and(|j| m[j]))
}

/// Zhang–Suen thinning in place, to a skeleton at most a pixel or two thick.
fn thin(m: &mut [bool], w: usize, h: usize) {
    // Both deletion rules require a missing cardinal neighbor. Only a deletion can
    // expose a new boundary pixel, and a pixel on the boundary stays there until removed.
    let mut boundary = Vec::new();
    let mut seen = vec![false; m.len()];
    for (i, &inside) in m.iter().enumerate() {
        if inside
            && (i % w == 0
                || i % w + 1 == w
                || i < w
                || i + w >= m.len()
                || !m[i - 1]
                || !m[i + 1]
                || !m[i - w]
                || !m[i + w])
        {
            boundary.push(i);
            seen[i] = true;
        }
    }
    let mut doomed = Vec::new();
    loop {
        let mut changed = false;
        for step in 0..2 {
            // Each step reads the mask as it stood, so its pixels test independently.
            let m_ref = &*m;
            let found = par::map_blocks(boundary.len(), |range| {
                boundary[range]
                    .iter()
                    .copied()
                    .filter(|&i| {
                        let m = m_ref;
                        let [p2, p3, p4, p5, p6, p7, p8, p9] = ring(m, w, h, i);
                        let n = [p2, p3, p4, p5, p6, p7, p8, p9, p2];
                        let count = n[..8].iter().filter(|&&b| b).count();
                        let transitions = n.windows(2).filter(|p| !p[0] && p[1]).count();
                        let side = if step == 0 {
                            !(p2 && p4 && p6) && !(p4 && p6 && p8)
                        } else {
                            !(p2 && p4 && p8) && !(p2 && p6 && p8)
                        };
                        (2..=6).contains(&count) && transitions == 1 && side
                    })
                    .collect::<Vec<usize>>()
            });
            doomed.clear();
            doomed.extend(found.into_iter().flatten());
            changed |= !doomed.is_empty();
            for &i in &doomed {
                m[i] = false;
            }
            boundary.retain(|&i| m[i]);
            for &i in &doomed {
                for j in around(w, h, i).into_iter().step_by(2).flatten() {
                    if m[j] && !seen[j] {
                        seen[j] = true;
                        boundary.push(j);
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// Removes non-endpoint simple pixels (Yokoi 8-connectivity number 1), which leaves a minimal
/// 8-connected skeleton without staircase corners that would look like junctions.
fn drop_staircases(m: &mut [bool], w: usize, h: usize) {
    let live: Vec<usize> = (0..m.len()).filter(|&i| m[i]).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for &i in &live {
            if !m[i] {
                continue;
            }
            let n = ring(m, w, h, i);
            let count = n.iter().filter(|&&b| b).count();
            let yokoi = (0..8)
                .step_by(2)
                .filter(|&k| !n[k] && (n[k + 1] || n[(k + 2) % 8]));
            if count >= 2 && yokoi.count() == 1 {
                m[i] = false;
                changed = true;
            }
        }
    }
}

/// Running median over 5 samples, wrapping around when `closed` and clamping at the ends otherwise.
fn median5(v: &[f32], closed: bool) -> Vec<f32> {
    let n = v.len() as isize;
    let at = |j: isize| {
        v[if closed {
            j.rem_euclid(n)
        } else {
            j.clamp(0, n - 1)
        } as usize]
    };
    (0..n)
        .map(|i| {
            let mut win: [f32; 5] = std::array::from_fn(|o| at(i + o as isize - 2));
            win.sort_by(f32::total_cmp);
            win[2]
        })
        .collect()
}

/// A skeleton point and its squared distance to the background.
type Sample = ([f32; 2], f32);

/// Polyline length.
fn length(pts: &[Sample]) -> f32 {
    pts.windows(2)
        .map(|p| (p[1].0[0] - p[0].0[0]).hypot(p[1].0[1] - p[0].0[1]))
        .sum()
}

/// A skeleton path between nodes `a` and `b` (both `NONE` for closed loops and lone dots).
struct Branch {
    a: usize,
    b: usize,
    pts: Vec<Sample>,
    closed: bool,
}

impl Branch {
    fn new(a: usize, b: usize, pts: Vec<Sample>, closed: bool) -> Option<Self> {
        Some(Self { a, b, pts, closed })
    }

    fn reverse(&mut self) {
        self.pts.reverse();
        std::mem::swap(&mut self.a, &mut self.b);
    }
}

/// Skeleton graph. Nodes are endpoint pixels or clusters of adjacent junction pixels, placed at
/// their centroid; `inc[n]` lists the branches ending at node `n` (a self-loop appears twice).
#[derive(Default)]
struct Graph {
    nodes: Vec<Sample>,
    branches: Vec<Option<Branch>>,
    inc: Vec<Vec<usize>>,
}

impl Graph {
    /// Builds the graph of a thinned skeleton: nodes first, then paths walked out of every node, then
    /// the remaining node-free cycles.
    fn trace(sk: &[bool], d2: &[f32], w: usize, h: usize) -> Self {
        let degree = |i: usize| neighbors(sk, w, h, i).count();
        let sample = |i: usize| (center(w, i), d2[i]);
        let mut g = Graph::default();
        let mut node_of = vec![NONE; sk.len()];
        for i in (0..sk.len()).filter(|&i| sk[i] && degree(i) != 2) {
            if node_of[i] != NONE {
                continue;
            }
            if degree(i) == 0 {
                g.branches
                    .push(Branch::new(NONE, NONE, vec![sample(i)], false));
                continue;
            }
            let id = g.nodes.len();
            node_of[i] = id;
            let mut members = vec![i];
            let mut k = 0;
            while degree(i) >= 3 && k < members.len() {
                for j in neighbors(sk, w, h, members[k]) {
                    if node_of[j] == NONE && degree(j) >= 3 {
                        node_of[j] = id;
                        members.push(j);
                    }
                }
                k += 1;
            }
            let n = members.len() as f32;
            let at = (members.iter().map(|&j| center(w, j)))
                .fold([0.0; 2], |s, c| [s[0] + c[0] / n, s[1] + c[1] / n]);
            g.nodes
                .push((at, members.iter().map(|&j| d2[j]).fold(0.0, f32::max)));
            g.inc.push(Vec::new());
        }

        let mut visited = vec![false; sk.len()];
        let mut direct = HashSet::new();
        for s in (0..sk.len()).filter(|&s| node_of[s] != NONE) {
            for n in neighbors(sk, w, h, s) {
                if node_of[n] == node_of[s] || visited[n] {
                    continue;
                }
                let mut path = Vec::new();
                let end = if node_of[n] != NONE {
                    if !direct.insert((s.min(n), s.max(n))) {
                        continue;
                    }
                    n
                } else {
                    let (mut prev, mut cur) = (s, n);
                    loop {
                        visited[cur] = true;
                        path.push(sample(cur));
                        match neighbors(sk, w, h, cur).find(|&j| j != prev) {
                            Some(next) if node_of[next] != NONE => break next,
                            Some(next) if !visited[next] => (prev, cur) = (cur, next),
                            _ => break NONE,
                        }
                    }
                };
                if end != NONE {
                    g.add(node_of[s], node_of[end], path);
                }
            }
        }

        for s in (0..sk.len()).filter(|&s| sk[s]) {
            if visited[s] || node_of[s] != NONE || degree(s) != 2 {
                continue;
            }
            let (mut path, mut cur) = (vec![sample(s)], s);
            let mut prev = neighbors(sk, w, h, s).next().unwrap_or(s);
            visited[s] = true;
            while let Some(next) = neighbors(sk, w, h, cur).find(|&j| j != prev && !visited[j]) {
                visited[next] = true;
                path.push(sample(next));
                (prev, cur) = (cur, next);
            }
            let closed = path.len() > 2;
            g.branches.push(Branch::new(NONE, NONE, path, closed));
        }
        g
    }

    fn add(&mut self, a: usize, b: usize, mid: Vec<Sample>) {
        let pts = [vec![self.nodes[a]], mid, vec![self.nodes[b]]].concat();
        self.inc[a].push(self.branches.len());
        self.inc[b].push(self.branches.len());
        self.branches.push(Branch::new(a, b, pts, false));
    }

    /// Repeatedly drops endpoint-to-junction spurs shorter than 1.5x the junction's width (keeping the
    /// longest when every branch at a junction qualifies), then merges through degree-2 nodes.
    fn prune(&mut self) {
        for _ in 0..3 {
            let mut spurs = vec![Vec::new(); self.nodes.len()];
            for (id, b) in self.branches.iter().enumerate() {
                let Some(b) = b.as_ref().filter(|b| b.a != NONE) else {
                    continue;
                };
                for (tip, root) in [(b.a, b.b), (b.b, b.a)] {
                    let short = length(&b.pts) < 1.5 * width(self.nodes[root].1);
                    if self.inc[tip].len() == 1 && self.inc[root].len() >= 3 && short {
                        spurs[root].push(id);
                    }
                }
            }
            let mut changed = false;
            for (root, mut ids) in spurs.into_iter().enumerate() {
                if ids.len() >= self.inc[root].len() {
                    let len =
                        |id: &usize| self.branches[*id].as_ref().map_or(0.0, |b| length(&b.pts));
                    ids.sort_by(|x, y| len(x).total_cmp(&len(y)));
                    ids.pop();
                }
                for id in ids {
                    if let Some(b) = self.branches[id].take() {
                        self.detach(b.a, id);
                        self.detach(b.b, id);
                        changed = true;
                    }
                }
            }
            self.merge();
            if !changed {
                break;
            }
        }
    }

    fn detach(&mut self, node: usize, id: usize) {
        if let Some(pos) = self.inc[node].iter().position(|&x| x == id) {
            self.inc[node].swap_remove(pos);
        }
    }

    /// Joins the two branches meeting at every degree-2 node, closing a branch that meets itself.
    fn merge(&mut self) {
        for j in 0..self.nodes.len() {
            let [x, y] = self.inc[j][..] else { continue };
            self.inc[j].clear();
            if x == y {
                if let Some(b) = self.branches[x].as_mut() {
                    b.pts.pop();
                    (b.a, b.b, b.closed) = (NONE, NONE, true);
                }
                continue;
            }
            let (Some(mut first), Some(mut second)) =
                (self.branches[x].take(), self.branches[y].take())
            else {
                continue;
            };
            if first.b != j {
                first.reverse();
            }
            if second.a != j {
                second.reverse();
            }
            first.pts.extend_from_slice(&second.pts[1..]);
            first.b = second.b;
            if let Some(slot) = self.inc[second.b].iter_mut().find(|id| **id == y) {
                *slot = x;
            }
            self.branches[x] = Some(first);
        }
    }
}

/// A region reads as strokes when its centerlines are long against their width (not a blob) and
/// little of that length sits in stubs between nearby junctions, where dense crossings leave the
/// medial axis tracing junction shapes instead of lines.
fn stroke_like(lines: &[Centerline]) -> bool {
    let (mut length, mut inked, mut stubs) = (0.0, 0.0, 0.0);
    for c in lines {
        let (l, w) = (c.length(), c.median_width());
        length += l;
        inked += l * w;
        if l < 2.5 * w {
            stubs += l;
        }
    }
    length > 0.0 && length >= 3.0 * inked / length && stubs <= 0.1 * length
}

/// Largest share of a region's area that its redrawn strokes may get wrong.
const MAX_MISMATCH: f32 = 0.15;

/// Pixels where the strokes, stamped as round-capped discs along each centerline at its
/// median width, disagree with `mask`, over the mask's area.
fn mismatch(mask: &[bool], w: usize, h: usize, lines: &[Centerline]) -> f32 {
    let mut drawn = vec![false; w * h];
    for c in lines {
        let r = 0.5 * c.median_width();
        let n = c.points.len();
        let pairs = if c.closed { n } else { n.saturating_sub(1) }.max(1);
        for i in 0..pairs {
            let (a, b) = (c.points[i], c.points[(i + 1) % n]);
            let steps = ((b[0] - a[0]).hypot(b[1] - a[1]) * 2.0).ceil().max(1.0) as usize;
            for k in 0..=steps {
                let t = k as f32 / steps as f32;
                let p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
                let (lo_x, hi_x) = (
                    (p[0] - r).floor().max(0.0) as usize,
                    (p[0] + r).ceil() as usize,
                );
                let (lo_y, hi_y) = (
                    (p[1] - r).floor().max(0.0) as usize,
                    (p[1] + r).ceil() as usize,
                );
                for y in lo_y..hi_y.min(h) {
                    for x in lo_x..hi_x.min(w) {
                        let (dx, dy) = (x as f32 + 0.5 - p[0], y as f32 + 0.5 - p[1]);
                        if dx * dx + dy * dy <= r * r {
                            drawn[y * w + x] = true;
                        }
                    }
                }
            }
        }
    }
    let area = mask.iter().filter(|&&m| m).count().max(1);
    let wrong = mask.iter().zip(&drawn).filter(|(m, d)| m != d).count();
    wrong as f32 / area as f32
}

/// Where `c` sits between paper `bg` and ink `fg`: 0 for paper, 1 for full ink, and 0 for
/// colors that are no blend of the two (another fill touching the line).
fn coverage(c: [u8; 3], bg: [u8; 3], fg: [u8; 3]) -> f32 {
    let d: [f32; 3] = std::array::from_fn(|k| fg[k] as f32 - bg[k] as f32);
    let v: [f32; 3] = std::array::from_fn(|k| c[k] as f32 - bg[k] as f32);
    let dd = d.iter().map(|x| x * x).sum::<f32>();
    if dd < 1.0 {
        return 0.0;
    }
    let t = v.iter().zip(&d).map(|(a, b)| a * b).sum::<f32>() / dd;
    let off = v
        .iter()
        .zip(&d)
        .map(|(a, b)| (a - t * b).powi(2))
        .sum::<f32>();
    if off > 0.04 * dd {
        0.0
    } else {
        t.clamp(0.0, 1.0)
    }
}

/// Ink coverage summed over region `r` and the one-pixel ring around it, where segmentation
/// splits anti-aliased edges between the ink and the paper or lighter labels.
fn ink_mass(seg: &Segmentation, r: u32, cover: impl Fn(usize) -> f32) -> f32 {
    let (w, h) = (seg.width, seg.height);
    let [x0, y0, x1, y1] = seg.regions[r as usize].bbox.map(|v| v as usize);
    let (x0, y0, x1, y1) = (
        x0.saturating_sub(1),
        y0.saturating_sub(1),
        (x1 + 1).min(w - 1),
        (y1 + 1).min(h - 1),
    );
    let mut sum = 0.0;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let o = seg.region[y * w + x];
            if o == segment::NONE {
                continue;
            }
            let touches = o == r
                || [(0, -1), (0, 1), (-1, 0), (1, 0)]
                    .iter()
                    .any(|&(dx, dy)| seg.at(x as i64 + dx, y as i64 + dy) == r);
            if touches {
                sum += cover(y * w + x);
            }
        }
    }
    sum
}

/// Centerline strokes that replace the fills of thin ink regions in line art.
#[derive(Clone, Debug, Default)]
pub struct Ink {
    /// Per region: its fill is replaced by strokes.
    pub stroked: Vec<bool>,
    pub strokes: Vec<InkStroke>,
}

/// One stroke in processing coordinates: an open or closed centerline curve, or a dot.
#[derive(Clone, Debug)]
pub struct InkStroke {
    pub label: u16,
    pub width: f32,
    /// `None` for a lone dot at `dot`.
    pub curve: Option<Curve>,
    pub dot: [f32; 2],
}

/// Skeletonizes every non-background region whose ink is no wider than `max_width`, and fairs
/// and fits each centerline with the same curve shaping as region edges.
pub fn ink(
    seg: &Segmentation,
    rgb: &[[u8; 3]],
    palette: &[[u8; 3]],
    background: Option<u16>,
    max_width: f32,
    s: Shaping,
) -> Ink {
    let w = seg.width;
    let per_region = par::map_range(seg.regions.len(), |r| {
        let reg = &seg.regions[r];
        if Some(reg.label) == background || reg.area < 2 {
            return None;
        }
        let [x0, y0, x1, y1] = reg.bbox.map(|v| v as usize);
        let (bw, bh) = (x1 - x0 + 1, y1 - y0 + 1);
        let mut mask = vec![false; bw * bh];
        for y in 0..bh {
            for x in 0..bw {
                mask[y * bw + x] = seg.region[(y0 + y) * w + x0 + x] == r as u32;
            }
        }
        let lines = centerlines(&mask, bw, bh, max_width)?;
        // Strokes must redraw the ink they replace; merged parallel lines, blobs and dense
        // crossings do not.
        if !stroke_like(&lines) || mismatch(&mask, bw, bh, &lines) > MAX_MISMATCH {
            return None;
        }
        let origin = [x0 as f32, y0 as f32];
        let length: f32 = lines.iter().map(|c| c.length()).sum();
        // The mask counts whole pixels; the source's anti-aliased edge pixels say how much ink is
        // really there, which the stroke width then absorbs.
        let rim = background.map_or(0.0, |bg| {
            let (paper, ink) = (palette[bg as usize], palette[reg.label as usize]);
            let mass = ink_mass(seg, r as u32, |i| coverage(rgb[i], paper, ink));
            ((mass - reg.area as f32) / length.max(1.0)).clamp(-1.0, 1.0)
        });
        Some(
            lines
                .into_iter()
                .map(|c| {
                    let width = c.median_width() + rim;
                    let pts: Vec<[f32; 2]> = c
                        .points
                        .iter()
                        .map(|p| [p[0] + origin[0], p[1] + origin[1]])
                        .collect();
                    let curve =
                        (pts.len() > 1).then(|| shape_polyline(pts.clone(), c.closed, s).curve);
                    InkStroke {
                        label: reg.label,
                        width,
                        curve,
                        dot: pts[0],
                    }
                })
                .collect::<Vec<_>>(),
        )
    });
    let mut out = Ink {
        stroked: vec![false; seg.regions.len()],
        strokes: Vec::new(),
    };
    for (r, lines) in per_region.into_iter().enumerate() {
        if let Some(lines) = lines {
            out.stroked[r] = true;
            out.strokes.extend(lines);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask(w: usize, h: usize, f: impl Fn(f32, f32) -> bool) -> Vec<bool> {
        (0..w * h)
            .map(|i| f((i % w) as f32, (i / w) as f32))
            .collect()
    }

    fn rect(x0: f32, x1: f32, y0: f32, y1: f32) -> impl Fn(f32, f32) -> bool {
        move |x, y| (x0..x1).contains(&x) && (y0..y1).contains(&y)
    }

    fn ends(c: &Centerline) -> [[f32; 2]; 2] {
        [c.points[0], c.points[c.points.len() - 1]]
    }

    #[test]
    fn edt_matches_brute_force() {
        let (w, h) = (23, 17);
        let mut seed = 0x2545_f491_u32;
        let inside: Vec<bool> = (0..w * h)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                seed >> 28 < 11
            })
            .collect();
        let got = distance_squared(&inside, w, h);
        let (wi, hi) = (w as i64, h as i64);
        for (i, &g) in got.iter().enumerate() {
            let (x, y) = (i as i64 % wi, i as i64 / wi);
            let border = [x + 1, wi - x, y + 1, hi - y]
                .map(|d| d * d)
                .into_iter()
                .min();
            let brute = (0..w * h)
                .filter(|&j| !inside[j])
                .map(|j| (j as i64 % wi - x).pow(2) + (j as i64 / wi - y).pow(2))
                .chain(border)
                .min();
            assert_eq!(
                g,
                if inside[i] {
                    brute.unwrap_or(0) as f32
                } else {
                    0.0
                },
                "{x},{y}"
            );
        }
    }

    #[test]
    fn thinning_reaches_the_interior_of_solid_masks() {
        for (w, h, xs, ys) in [
            (1, 17, 0..1, 0..17),
            (19, 1, 0..19, 0..1),
            (33, 33, 16..17, 16..17),
            (81, 41, 20..60, 20..21),
            (41, 81, 20..21, 20..60),
        ] {
            let mut m = vec![true; w * h];
            thin(&mut m, w, h);
            for (i, &pixel) in m.iter().enumerate() {
                let (x, y) = (i % w, i / w);
                assert_eq!(
                    pixel,
                    xs.contains(&x) && ys.contains(&y),
                    "{w}x{h} at {x},{y}"
                );
            }
        }
    }

    #[test]
    fn bar_yields_one_straight_line() {
        let lines = centerlines(&mask(50, 24, rect(5.0, 45.0, 10.0, 13.0)), 50, 24, 8.0);
        let lines = lines.expect("stroke");
        assert_eq!(lines.len(), 1);
        let line = &lines[0];
        assert!(!line.closed);
        assert!(
            line.points.iter().all(|p| (p[1] - 11.5).abs() <= 1.0),
            "{line:?}"
        );
        assert!(
            line.widths.iter().all(|w| (w - 3.0).abs() <= 0.6),
            "{line:?}"
        );
        let mut xs = ends(line).map(|p| p[0]);
        xs.sort_by(f32::total_cmp);
        assert!(
            (xs[0] - 5.5).abs() <= 2.0 && (xs[1] - 44.5).abs() <= 2.0,
            "{xs:?}"
        );
    }

    /// Degree-4 junctions are not merged through, so a plus yields four arms sharing one point.
    #[test]
    fn even_width_bar_is_centered_at_full_width() {
        // Rows 8..12 (4 px): the pixel skeleton sits on a row center, half a pixel off.
        let m = mask(40, 20, rect(4.0, 35.0, 8.0, 12.0));
        let lines = centerlines(&m, 40, 20, 12.0).expect("stroke");
        let line = &lines[0];
        let mid = &line.points[line.points.len() / 4..3 * line.points.len() / 4];
        assert!(mid.iter().all(|p| (p[1] - 10.0).abs() < 0.15), "{mid:?}");
        assert!(
            (line.median_width() - 4.0).abs() < 0.25,
            "{}",
            line.median_width()
        );
    }

    #[test]
    fn blobs_are_not_strokes() {
        let disc = mask(30, 30, |x, y| (x - 15.0).hypot(y - 15.0) < 5.0);
        let lines = centerlines(&disc, 30, 30, 12.0).expect("thin enough");
        assert!(!stroke_like(&lines));
        let bar = mask(60, 10, rect(4.0, 55.0, 3.0, 5.0));
        assert!(stroke_like(&centerlines(&bar, 60, 10, 12.0).expect("bar")));
    }

    #[test]
    fn plus_yields_four_arms_at_one_junction() {
        let (across, down) = (rect(2.0, 39.0, 19.0, 22.0), rect(19.0, 22.0, 2.0, 39.0));
        let inside = mask(41, 41, |x, y| across(x, y) || down(x, y));
        let lines = centerlines(&inside, 41, 41, 8.0).expect("stroke");
        assert_eq!(lines.len(), 4, "{lines:?}");
        for line in &lines {
            assert!(!line.closed && line.points.len() > 12);
            let hub = |p: &[f32; 2]| (p[0] - 20.5).hypot(p[1] - 20.5) <= 1.5;
            assert!(ends(line).iter().any(hub), "{:?}", ends(line));
        }
    }

    #[test]
    fn ring_yields_one_closed_loop() {
        let inside = mask(40, 40, |x, y| {
            (13.5..16.5).contains(&(x - 19.5).hypot(y - 19.5))
        });
        let lines = centerlines(&inside, 40, 40, 8.0).expect("stroke");
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].closed && lines[0].points.len() > 60);
    }

    #[test]
    fn filled_square_is_not_a_stroke() {
        let inside = mask(40, 40, rect(5.0, 35.0, 5.0, 35.0));
        assert_eq!(centerlines(&inside, 40, 40, 8.0), None);
    }
}
