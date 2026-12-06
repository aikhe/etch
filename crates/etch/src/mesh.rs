//! Planar boundary graph on the pixel-corner lattice.
//!
//! Every unit crack between two different regions is a boundary. Lattice vertices where three
//! or more boundary cracks meet (or image corners) are pinned junctions. Maximal runs of cracks
//! between junctions form shared chains, each stored exactly once with the region on its left
//! and right. Regions then reference chains as `(chain, reversed)` to build their outer and
//! hole loops, so neighbors always share one identical boundary.

use crate::segment::{NONE, Segmentation};

/// Lattice step directions in y-down image space: east, south, west, north.
const DX: [i32; 4] = [1, 0, -1, 0];
const DY: [i32; 4] = [0, 1, 0, -1];

fn opposite(d: u8) -> u8 {
    (d + 2) % 4
}

fn dir_between(a: [i32; 2], b: [i32; 2]) -> u8 {
    match (b[0] - a[0], b[1] - a[1]) {
        (1, 0) => 0,
        (0, 1) => 1,
        (-1, 0) => 2,
        _ => 3,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chain {
    /// Region on the left when walking `points` forward (y-down screen orientation).
    pub left: u32,
    pub right: u32,
    /// Closed loops have no junction; their first point is not repeated at the end.
    pub closed: bool,
    pub points: Vec<[i32; 2]>,
}

impl Chain {
    pub fn first(&self) -> [i32; 2] {
        self.points[0]
    }

    pub fn last(&self) -> [i32; 2] {
        if self.closed {
            self.points[0]
        } else {
            self.points[self.points.len() - 1]
        }
    }

    fn start_dir(&self) -> u8 {
        dir_between(self.points[0], self.points[1])
    }

    /// Direction of the final step into `last()`.
    fn end_dir(&self) -> u8 {
        let n = self.points.len();
        if self.closed {
            dir_between(self.points[n - 1], self.points[0])
        } else {
            dir_between(self.points[n - 2], self.points[n - 1])
        }
    }
}

/// A chain as used by one region, traversed with that region on its left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ref {
    pub chain: u32,
    pub reversed: bool,
}

pub type Loop = Vec<Ref>;

#[derive(Clone, Debug, Default)]
pub struct Boundary {
    pub outer: Loop,
    pub holes: Vec<Loop>,
}

#[derive(Clone, Debug)]
pub struct Mesh {
    pub chains: Vec<Chain>,
    /// Per region: its outer loop and hole loops.
    pub boundaries: Vec<Boundary>,
    /// Per chain: whether it lies on a hole loop of its `[left, right]` region.
    pub on_hole: Vec<[bool; 2]>,
}

struct Lattice<'a> {
    seg: &'a Segmentation,
    w: i32,
    h: i32,
    /// Horizontal cracks `(x, y)..(x + 1, y)` at `y * w + x`.
    hb: Vec<bool>,
    /// Vertical cracks `(x, y)..(x, y + 1)` at `y * (w + 1) + x`.
    vb: Vec<bool>,
}

impl Lattice<'_> {
    fn at(&self, x: i32, y: i32) -> u32 {
        self.seg.at(x as i64, y as i64)
    }

    /// Regions `(left, right)` of the crack leaving vertex `(x, y)` in direction `d`.
    fn sides(&self, x: i32, y: i32, d: u8) -> (u32, u32) {
        match d {
            0 => (self.at(x, y - 1), self.at(x, y)),
            1 => (self.at(x, y), self.at(x - 1, y)),
            2 => (self.at(x - 1, y), self.at(x - 1, y - 1)),
            _ => (self.at(x - 1, y - 1), self.at(x, y - 1)),
        }
    }

    /// Crack id of the step leaving `(x, y)` in direction `d`, or `None` off the lattice.
    fn crack(&self, x: i32, y: i32, d: u8) -> Option<usize> {
        let (w, h) = (self.w, self.h);
        let hcount = ((h + 1) * w) as usize;
        let (hx, hy, horizontal) = match d {
            0 => (x, y, true),
            2 => (x - 1, y, true),
            1 => (x, y, false),
            _ => (x, y - 1, false),
        };
        if horizontal {
            (hx >= 0 && hx < w && hy >= 0 && hy <= h).then(|| (hy * w + hx) as usize)
        } else {
            (hx >= 0 && hx <= w && hy >= 0 && hy < h).then(|| hcount + (hy * (w + 1) + hx) as usize)
        }
    }

    fn boundary(&self, x: i32, y: i32, d: u8) -> bool {
        match self.crack(x, y, d) {
            Some(c) => {
                let hcount = ((self.h + 1) * self.w) as usize;
                if c < hcount {
                    self.hb[c]
                } else {
                    self.vb[c - hcount]
                }
            }
            None => false,
        }
    }
}

pub fn build(seg: &Segmentation) -> Mesh {
    let (w, h) = (seg.width as i32, seg.height as i32);
    let mut hb = vec![false; ((h + 1) * w) as usize];
    let mut vb = vec![false; (h * (w + 1)) as usize];
    let mut lat = Lattice {
        seg,
        w,
        h,
        hb: Vec::new(),
        vb: Vec::new(),
    };
    for y in 0..=h {
        for x in 0..w {
            hb[(y * w + x) as usize] = lat.at(x, y - 1) != lat.at(x, y);
        }
    }
    for y in 0..h {
        for x in 0..=w {
            vb[(y * (w + 1) + x) as usize] = lat.at(x - 1, y) != lat.at(x, y);
        }
    }
    lat.hb = hb;
    lat.vb = vb;

    let vw = (w + 1) as usize;
    let vid = |x: i32, y: i32| y as usize * vw + x as usize;
    let mut pinned = vec![false; vw * (h + 1) as usize];
    for y in 0..=h {
        for x in 0..=w {
            let degree = (0..4).filter(|&d| lat.boundary(x, y, d)).count();
            let corner = (x == 0 || x == w) && (y == 0 || y == h);
            pinned[vid(x, y)] = degree >= 3 || (corner && degree > 0);
        }
    }

    let total_cracks = lat.hb.len() + lat.vb.len();
    let mut visited = vec![false; total_cracks];
    let mut chains = Vec::new();
    let next_dir = |x: i32, y: i32, d: u8| -> u8 {
        [d, (d + 1) % 4, (d + 3) % 4]
            .into_iter()
            .find(|&nd| lat.boundary(x, y, nd))
            .expect("degree-2 vertex continues")
    };

    // Open chains between junctions.
    for y in 0..=h {
        for x in 0..=w {
            if !pinned[vid(x, y)] {
                continue;
            }
            for d0 in 0..4u8 {
                if !lat.boundary(x, y, d0) || visited[lat.crack(x, y, d0).unwrap()] {
                    continue;
                }
                let (left, right) = lat.sides(x, y, d0);
                let mut points = vec![[x, y]];
                let (mut cx, mut cy, mut d) = (x, y, d0);
                loop {
                    visited[lat.crack(cx, cy, d).unwrap()] = true;
                    cx += DX[d as usize];
                    cy += DY[d as usize];
                    points.push([cx, cy]);
                    if pinned[vid(cx, cy)] {
                        break;
                    }
                    d = next_dir(cx, cy, d);
                }
                chains.push(canonical(Chain {
                    left,
                    right,
                    closed: false,
                    points,
                }));
            }
        }
    }
    // Closed loops through degree-2 vertices only. Every such loop has a horizontal crack.
    for y in 0..=h {
        for x in 0..w {
            let c = (y * w + x) as usize;
            if !lat.hb[c] || visited[c] {
                continue;
            }
            let (left, right) = lat.sides(x, y, 0);
            let mut points = vec![[x, y]];
            let (mut cx, mut cy, mut d) = (x, y, 0u8);
            loop {
                visited[lat.crack(cx, cy, d).unwrap()] = true;
                cx += DX[d as usize];
                cy += DY[d as usize];
                if (cx, cy) == (x, y) {
                    break;
                }
                points.push([cx, cy]);
                d = next_dir(cx, cy, d);
            }
            chains.push(canonical(Chain {
                left,
                right,
                closed: true,
                points,
            }));
        }
    }

    let (boundaries, on_hole) = assemble(&lat, &chains);
    Mesh {
        chains,
        boundaries,
        on_hole,
    }
}

/// Orients a chain so that `left < right` (`NONE` always ends up on the right).
fn canonical(mut c: Chain) -> Chain {
    if c.left > c.right {
        std::mem::swap(&mut c.left, &mut c.right);
        if c.closed {
            c.points[1..].reverse();
        } else {
            c.points.reverse();
        }
    }
    c
}

/// `(start, start_dir, end, arrival_dir)` of a chain as traversed by a reference.
fn ends(c: &Chain, reversed: bool) -> ([i32; 2], u8, [i32; 2], u8) {
    if reversed {
        (
            c.last(),
            opposite(c.end_dir()),
            c.first(),
            opposite(c.start_dir()),
        )
    } else {
        (c.first(), c.start_dir(), c.last(), c.end_dir())
    }
}

/// Links each region's chain references into closed loops and splits outer from holes.
fn assemble(lat: &Lattice, chains: &[Chain]) -> (Vec<Boundary>, Vec<[bool; 2]>) {
    let regions = lat.seg.regions.len();
    let mut refs: Vec<Vec<Ref>> = vec![Vec::new(); regions];
    for (i, c) in chains.iter().enumerate() {
        if c.left != NONE {
            refs[c.left as usize].push(Ref {
                chain: i as u32,
                reversed: false,
            });
        }
        if c.right != NONE {
            refs[c.right as usize].push(Ref {
                chain: i as u32,
                reversed: true,
            });
        }
    }
    let key =
        |p: [i32; 2], d: u8| ((p[1] as u64 * (lat.w as u64 + 1) + p[0] as u64) << 2) | d as u64;
    let mut on_hole = vec![[false; 2]; chains.len()];
    let mut boundaries = Vec::with_capacity(regions);

    for (r, list) in refs.iter().enumerate() {
        let r = r as u32;
        let mut loops: Vec<Loop> = Vec::new();
        let mut open: Vec<(u64, Ref)> = Vec::new();
        for &rf in list {
            let c = &chains[rf.chain as usize];
            if c.closed {
                loops.push(vec![rf]);
            } else {
                let (s, sd, _, _) = ends(c, rf.reversed);
                open.push((key(s, sd), rf));
            }
        }
        open.sort_unstable_by_key(|e| e.0);
        let mut used = vec![false; open.len()];
        for first in 0..open.len() {
            if used[first] {
                continue;
            }
            let mut lp = Vec::new();
            let mut j = first;
            loop {
                used[j] = true;
                let rf = open[j].1;
                lp.push(rf);
                let (_, _, e, ed) = ends(&chains[rf.chain as usize], rf.reversed);
                // Keep the region on the left, turning right first: diagonal contacts of the
                // same region stay connected, so outer and hole loops never merge.
                let out = [(ed + 1) % 4, ed, (ed + 3) % 4]
                    .into_iter()
                    .find(|&d| {
                        let (l, rr) = lat.sides(e[0], e[1], d);
                        l == r && rr != r
                    })
                    .expect("boundary continues at junction");
                let k = open
                    .binary_search_by_key(&key(e, out), |x| x.0)
                    .expect("chain leaves junction");
                if k == first {
                    break;
                }
                debug_assert!(!used[k], "loop revisits a chain");
                j = k;
            }
            loops.push(lp);
        }
        let mut outer_idx = None;
        let mut most_negative = 0i64;
        for (i, lp) in loops.iter().enumerate() {
            let a = loop_area2(chains, lp);
            if a < most_negative {
                most_negative = a;
                outer_idx = Some(i);
            }
        }
        let mut b = Boundary::default();
        for (i, lp) in loops.into_iter().enumerate() {
            if Some(i) == outer_idx {
                b.outer = lp;
            } else {
                for rf in &lp {
                    on_hole[rf.chain as usize][rf.reversed as usize] = true;
                }
                b.holes.push(lp);
            }
        }
        boundaries.push(b);
    }
    (boundaries, on_hole)
}

/// Lattice points of a loop in traversal order (closing point not repeated).
pub fn loop_points(chains: &[Chain], lp: &[Ref]) -> Vec<[i32; 2]> {
    let mut pts = Vec::new();
    for rf in lp {
        let c = &chains[rf.chain as usize];
        let n = c.points.len();
        let take = if c.closed { n } else { n - 1 };
        if rf.reversed {
            if c.closed {
                pts.push(c.points[0]);
                pts.extend(c.points[1..].iter().rev());
            } else {
                pts.extend(c.points[1..].iter().rev());
            }
        } else {
            pts.extend(&c.points[..take]);
        }
    }
    pts
}

/// Twice the signed shoelace area. Outer loops are negative, holes positive.
pub fn loop_area2(chains: &[Chain], lp: &[Ref]) -> i64 {
    let pts = loop_points(chains, lp);
    let n = pts.len();
    (0..n)
        .map(|i| {
            let (a, b) = (pts[i], pts[(i + 1) % n]);
            a[0] as i64 * b[1] as i64 - b[0] as i64 * a[1] as i64
        })
        .sum()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::segment::components;

    pub fn seg_from(rows: &[&str]) -> Segmentation {
        let h = rows.len();
        let w = rows[0].len();
        let labels: Vec<u16> = rows
            .iter()
            .flat_map(|r| {
                r.bytes().map(|b| {
                    if b == b'.' {
                        u16::MAX
                    } else {
                        (b - b'a') as u16
                    }
                })
            })
            .collect();
        let (region, regions) = components(&labels, w, h);
        Segmentation {
            width: w,
            height: h,
            region,
            regions,
        }
    }

    /// Checks every topological invariant the exporter relies on.
    pub fn check_invariants(seg: &Segmentation, mesh: &Mesh) {
        let mut uses = vec![[0u32; 2]; mesh.chains.len()];
        for (r, b) in mesh.boundaries.iter().enumerate() {
            assert!(!b.outer.is_empty(), "region {r} has an outer loop");
            let mut total = 0;
            for (k, lp) in std::iter::once(&b.outer).chain(&b.holes).enumerate() {
                let a = loop_area2(&mesh.chains, lp);
                assert!(
                    if k == 0 { a < 0 } else { a > 0 },
                    "region {r} loop {k} orientation"
                );
                total += a;
                for (i, rf) in lp.iter().enumerate() {
                    let c = &mesh.chains[rf.chain as usize];
                    let side = if rf.reversed { c.right } else { c.left };
                    assert_eq!(side, r as u32, "region on the left of its loop");
                    uses[rf.chain as usize][rf.reversed as usize] += 1;
                    let next = lp[(i + 1) % lp.len()];
                    let (_, _, e, _) = ends(c, rf.reversed);
                    let (s, _, _, _) = ends(&mesh.chains[next.chain as usize], next.reversed);
                    assert_eq!(e, s, "loop closes head to tail");
                }
            }
            assert_eq!(
                -total,
                2 * seg.regions[r].area as i64,
                "loops enclose exactly the region"
            );
        }
        for (i, c) in mesh.chains.iter().enumerate() {
            assert!(c.left < c.right, "canonical orientation");
            assert_eq!(uses[i][0], 1, "chain {i} used once forward");
            assert_eq!(
                uses[i][1],
                (c.right != NONE) as u32,
                "chain {i} used once reversed"
            );
        }
    }

    #[test]
    fn t_junction_shares_each_edge_once() {
        let seg = seg_from(&["aabb", "aabb", "aacc", "aacc"]);
        let mesh = build(&seg);
        check_invariants(&seg, &mesh);
        let interior: Vec<_> = mesh.chains.iter().filter(|c| c.right != NONE).collect();
        assert_eq!(interior.len(), 3, "a|b, a|c, b|c");
        // The T-junction vertex (2, 2) ends all three shared chains.
        for c in interior {
            assert!(c.first() == [2, 2] || c.last() == [2, 2]);
        }
    }

    #[test]
    fn nested_holes_are_tracked() {
        let seg = seg_from(&["aaaaaaa", "abbbbba", "abbcbba", "abbbbba", "aaaaaaa"]);
        let mesh = build(&seg);
        check_invariants(&seg, &mesh);
        let id = |x: usize, y: usize| seg.region[y * 7 + x] as usize;
        assert_eq!(mesh.boundaries[id(0, 0)].holes.len(), 1);
        assert_eq!(mesh.boundaries[id(1, 1)].holes.len(), 1);
        assert_eq!(mesh.boundaries[id(3, 2)].holes.len(), 0);
        let closed = mesh.chains.iter().filter(|c| c.closed).count();
        assert_eq!(closed, 2, "b|a and c|b rings have no junctions");
        assert!(mesh.on_hole.iter().filter(|h| h[0] || h[1]).count() >= 2);
    }

    #[test]
    fn diagonal_pinch_keeps_one_outer_loop() {
        // Region a is a ring whose ends touch only diagonally at (3, 1).
        let seg = seg_from(&["aaab.", "acbab", "aaaab"]);
        let mesh = build(&seg);
        check_invariants(&seg, &mesh);
    }

    #[test]
    fn random_partitions_satisfy_invariants() {
        let mut s = 0x9e37_79b9u32;
        for trial in 0..60 {
            let (w, h) = (3 + trial % 11, 2 + trial % 7);
            let k = 2 + trial % 4;
            let rows: Vec<String> = (0..h)
                .map(|_| {
                    (0..w)
                        .map(|_| {
                            s ^= s << 13;
                            s ^= s >> 17;
                            s ^= s << 5;
                            let v = s % (k as u32 + 1);
                            if v == k as u32 && trial % 3 == 0 {
                                '.'
                            } else {
                                (b'a' + (v % k as u32) as u8) as char
                            }
                        })
                        .collect()
                })
                .collect();
            let refs: Vec<&str> = rows.iter().map(String::as_str).collect();
            let seg = seg_from(&refs);
            check_invariants(&seg, &build(&seg));
        }
    }
}
