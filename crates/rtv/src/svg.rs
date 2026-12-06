//! Scene assembly and SVG serialization for the stacked and cutout layouts.

use std::fmt::Write as _;

use crate::color::hex;
use crate::curves::{Curve, P, Seg, Shape, offset};
use crate::mesh::{Mesh, Ref};
use crate::options::{Background, Layout, Seam};
use crate::segment::{NONE, Segmentation};

/// One `<path>`: closed fill subpaths, or open stroke subpaths when `stroke` is set.
#[derive(Clone, Debug)]
pub struct Item {
    pub subpaths: Vec<Curve>,
    pub evenodd: bool,
    pub stroke: Option<f32>,
}

/// Contiguous paint-order run of a single color.
#[derive(Clone, Debug)]
pub struct Layer {
    pub color: [u8; 3],
    pub items: Vec<Item>,
}

#[derive(Clone, Debug)]
pub struct Scene {
    pub width: u32,
    pub height: u32,
    /// Processing-to-source coordinate factor applied on output.
    pub scale: f32,
    pub background: Option<[u8; 3]>,
    pub layers: Vec<Layer>,
}

pub struct SceneInput<'a> {
    pub mesh: &'a Mesh,
    pub shapes: &'a [Shape],
    pub seg: &'a Segmentation,
    pub palette: &'a [[u8; 3]],
    pub layout: Layout,
    pub background: Background,
    pub seam: Seam,
    pub tuck: f32,
    pub fit_tol: f32,
    pub scale: f32,
    pub width: u32,
    pub height: u32,
}

/// Background label: the label owning most opaque border pixels, unless the border is mostly
/// transparent.
pub fn background_label(seg: &Segmentation) -> Option<u16> {
    let (w, h) = (seg.width as i64, seg.height as i64);
    let mut counts = std::collections::HashMap::<u16, u32>::new();
    let mut transparent = 0u32;
    let mut total = 0u32;
    let mut visit = |x: i64, y: i64| {
        total += 1;
        match seg.at(x, y) {
            NONE => transparent += 1,
            r => *counts.entry(seg.regions[r as usize].label).or_default() += 1,
        }
    };
    for x in 0..w {
        visit(x, 0);
        visit(x, h - 1);
    }
    for y in 0..h {
        visit(0, y);
        visit(w - 1, y);
    }
    if transparent * 2 >= total {
        return None;
    }
    counts
        .into_iter()
        .max_by_key(|&(l, c)| (c, std::cmp::Reverse(l)))
        .map(|(l, _)| l)
}

fn other_side(mesh: &Mesh, rf: Ref) -> (u32, usize) {
    let c = &mesh.chains[rf.chain as usize];
    if rf.reversed {
        (c.left, 0)
    } else {
        (c.right, 1)
    }
}

/// Parent of each region in the nesting tree. Regions whose outer loop runs along a hole loop
/// of a neighbor are its direct children; neighbors sharing outer edges are siblings.
pub fn parents(mesh: &Mesh) -> Vec<Option<u32>> {
    let n = mesh.boundaries.len();
    let mut uf: Vec<u32> = (0..n as u32).collect();
    fn find(uf: &mut [u32], mut i: u32) -> u32 {
        while uf[i as usize] != i {
            uf[i as usize] = uf[uf[i as usize] as usize];
            i = uf[i as usize];
        }
        i
    }
    let mut direct: Vec<Option<u32>> = vec![None; n];
    for (q, b) in mesh.boundaries.iter().enumerate() {
        for &rf in &b.outer {
            let (other, side) = other_side(mesh, rf);
            if other == NONE {
                continue;
            }
            if mesh.on_hole[rf.chain as usize][side] {
                direct[q] = Some(other);
            } else {
                let (a, b) = (find(&mut uf, q as u32), find(&mut uf, other));
                uf[a.max(b) as usize] = a.min(b);
            }
        }
    }
    let mut group_parent: Vec<Option<u32>> = vec![None; n];
    for (q, &p_opt) in direct.iter().enumerate().take(n) {
        if let Some(p) = p_opt {
            let g = find(&mut uf, q as u32) as usize;
            group_parent[g] = Some(p);
        }
    }
    (0..n)
        .map(|q| group_parent[find(&mut uf, q as u32) as usize])
        .collect()
}

fn depths(parent: &[Option<u32>]) -> Vec<u32> {
    let mut depth: Vec<Option<u32>> = vec![None; parent.len()];
    for start in 0..parent.len() {
        let mut path = Vec::new();
        let mut cur = start;
        let base = loop {
            if let Some(d) = depth[cur] {
                break d + 1;
            }
            path.push(cur);
            match parent[cur] {
                Some(p) if path.len() <= parent.len() => cur = p as usize,
                _ => break 0,
            }
        };
        for (k, &r) in path.iter().rev().enumerate() {
            depth[r] = Some(base + k as u32);
        }
    }
    depth.into_iter().map(|d| d.unwrap_or(0)).collect()
}

pub fn build_scene(inp: &SceneInput) -> Scene {
    let SceneInput {
        mesh, seg, palette, ..
    } = *inp;
    let n = seg.regions.len();
    let bg = background_label(seg);
    let is_bg = |r: usize| bg == Some(seg.regions[r].label) && seg.regions[r].touches_border;
    let emitted: Vec<bool> = (0..n)
        .map(|r| inp.background == Background::Keep || !is_bg(r))
        .collect();
    let backdrop = match (inp.background, bg) {
        (Background::Fill, Some(l)) => Some(palette[l as usize]),
        _ => None,
    };

    let mut label_area = vec![0u64; palette.len()];
    for r in &seg.regions {
        label_area[r.label as usize] += r.area as u64;
    }
    let mut by_area: Vec<usize> = (0..palette.len()).collect();
    by_area.sort_by_key(|&l| std::cmp::Reverse(label_area[l]));
    let mut color_rank = vec![0usize; palette.len()];
    for (rank, &l) in by_area.iter().enumerate() {
        color_rank[l] = rank;
    }

    let mut order: Vec<usize> = (0..n).filter(|&r| emitted[r]).collect();
    let mut items: Vec<(u16, Item)> = Vec::new();
    match inp.layout {
        Layout::Cutouts => {
            order.sort_by_key(|&r| {
                (
                    color_rank[seg.regions[r].label as usize],
                    std::cmp::Reverse(seg.regions[r].area),
                    r,
                )
            });
            for &r in &order {
                let b = &mesh.boundaries[r];
                let mut subpaths = vec![loop_curve(inp, &b.outer, None)];
                subpaths.extend(b.holes.iter().map(|h| loop_curve(inp, h, None)));
                items.push((
                    seg.regions[r].label,
                    Item {
                        evenodd: subpaths.len() > 1,
                        subpaths,
                        stroke: None,
                    },
                ));
            }
        }
        Layout::Stacked => {
            let parent = parents(mesh);
            let depth = depths(&parent);
            order.sort_by_key(|&r| {
                (
                    depth[r],
                    color_rank[seg.regions[r].label as usize],
                    std::cmp::Reverse(seg.regions[r].area),
                    r,
                )
            });
            let mut z = vec![usize::MAX; n];
            for (k, &r) in order.iter().enumerate() {
                z[r] = k;
            }
            // Holes can be left to children unless transparency sits somewhere inside a shape.
            let interior_none = mesh
                .chains
                .iter()
                .enumerate()
                .any(|(i, c)| c.right == NONE && mesh.on_hole[i][0]);
            let thickness = thickness(mesh, seg);
            for &r in &order {
                let b = &mesh.boundaries[r];
                // Tuck depth per outer chain: zero unless the neighbor paints above this region,
                // and never deeper than a fraction of that neighbor's thickness.
                let under: Vec<Under> = b
                    .outer
                    .iter()
                    .map(|&rf| {
                        let (q, _) = other_side(mesh, rf);
                        if q == NONE || !emitted[q as usize] {
                            Under {
                                depth: 0.0,
                                exposed: true,
                            }
                        } else if z[q as usize] > z[r] {
                            Under {
                                depth: inp.tuck.min(0.35 * thickness[q as usize]),
                                exposed: false,
                            }
                        } else {
                            Under {
                                depth: 0.0,
                                exposed: false,
                            }
                        }
                    })
                    .collect();
                let tucked: Vec<bool> = under.iter().map(|u| u.depth > 0.0).collect();
                let seam_tuck = (inp.seam == Seam::Tuck).then_some(under.as_slice());
                let mut subpaths = vec![loop_curve(inp, &b.outer, seam_tuck)];
                if interior_none {
                    subpaths.extend(b.holes.iter().map(|h| loop_curve(inp, h, None)));
                }
                let label = seg.regions[r].label;
                items.push((
                    label,
                    Item {
                        evenodd: subpaths.len() > 1,
                        subpaths,
                        stroke: None,
                    },
                ));
                if inp.seam == Seam::Stroke && tucked.iter().any(|&t| t) {
                    let subpaths = b
                        .outer
                        .iter()
                        .zip(&tucked)
                        .filter(|&(_, &t)| t)
                        .map(|(&rf, _)| ref_curve(inp, rf))
                        .collect();
                    let depth = under.iter().map(|u| u.depth).fold(0f32, f32::max);
                    items.push((
                        label,
                        Item {
                            subpaths,
                            evenodd: false,
                            stroke: Some(depth * 2.0),
                        },
                    ));
                }
            }
        }
    }

    let mut layers: Vec<Layer> = Vec::new();
    for (label, item) in items {
        let color = palette[label as usize];
        match layers.last_mut() {
            Some(l) if l.color == color => l.items.push(item),
            _ => layers.push(Layer {
                color,
                items: vec![item],
            }),
        }
    }
    Scene {
        width: inp.width,
        height: inp.height,
        scale: inp.scale,
        background: backdrop,
        layers,
    }
}

fn ref_curve(inp: &SceneInput, rf: Ref) -> Curve {
    let c = &inp.shapes[rf.chain as usize].curve;
    if rf.reversed { c.reversed() } else { c.clone() }
}

/// Typical width of each region: twice its area over its boundary length.
fn thickness(mesh: &Mesh, seg: &Segmentation) -> Vec<f32> {
    let mut perimeter = vec![0f32; seg.regions.len()];
    for c in &mesh.chains {
        let len = (c.points.len() - usize::from(!c.closed)) as f32;
        for side in [c.left, c.right] {
            if side != NONE {
                perimeter[side as usize] += len;
            }
        }
    }
    seg.regions
        .iter()
        .zip(perimeter)
        .map(|(r, p)| 2.0 * r.area as f32 / p.max(1.0))
        .collect()
}

/// How a region's outer chain relates to the neighbor across it.
#[derive(Clone, Copy, Debug)]
struct Under {
    /// Offset under a neighbor painted above; zero when not tucked.
    depth: f32,
    /// The neighbor is transparent or not drawn, so this chain is a visible silhouette.
    exposed: bool,
}

/// Concatenates a loop's chain curves into one closed subpath. With `tuck`, chains with a
/// positive depth are offset outward under the neighbor painted above. The offset tapers to
/// zero only where the adjacent chain is a silhouette, so it never pokes past an outline.
fn loop_curve(inp: &SceneInput, lp: &[Ref], tuck: Option<&[Under]>) -> Curve {
    let mut out = Curve {
        start: [0.0; 2],
        segs: Vec::new(),
    };
    let k = lp.len();
    for (i, &rf) in lp.iter().enumerate() {
        let curve = match tuck {
            Some(t) if t[i].depth > 0.0 => {
                let (prev, next) = (t[(i + k - 1) % k].exposed, t[(i + 1) % k].exposed);
                let (taper_start, taper_end) = if rf.reversed {
                    (next, prev)
                } else {
                    (prev, next)
                };
                let shape = &inp.shapes[rf.chain as usize];
                let c = offset(
                    shape,
                    !rf.reversed,
                    t[i].depth,
                    taper_start,
                    taper_end,
                    inp.fit_tol,
                );
                if rf.reversed { c.reversed() } else { c }
            }
            _ => ref_curve(inp, rf),
        };
        if i == 0 {
            out.start = curve.start;
        } else if gap(out.end(), curve.start) > 1e-4 {
            out.segs.push(Seg::Line(curve.start));
        }
        out.segs.extend(curve.segs);
    }
    out
}

fn gap(a: P, b: P) -> f32 {
    (a[0] - b[0]).abs().max((a[1] - b[1]).abs())
}

impl Scene {
    pub fn path_count(&self) -> usize {
        self.layers.iter().map(|l| l.items.len()).sum()
    }

    /// `(cubic, line)` segment counts, including implicit connector lines.
    pub fn segment_counts(&self) -> (usize, usize) {
        let mut counts = (0, 0);
        for s in self
            .layers
            .iter()
            .flat_map(|l| &l.items)
            .flat_map(|i| &i.subpaths)
            .flat_map(|c| &c.segs)
        {
            match s {
                Seg::Cubic(..) => counts.0 += 1,
                Seg::Line(_) => counts.1 += 1,
            }
        }
        counts
    }

    /// Integer view box `[x, y, w, h]` in source pixels: tight around all geometry when
    /// `trim` is set, otherwise the whole image.
    pub fn view_box(&self, trim: bool) -> [i64; 4] {
        let full = [0, 0, self.width as i64, self.height as i64];
        if !trim {
            return full;
        }
        let mut b = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        let mut grow = |p: P, pad: f32| {
            b[0] = b[0].min(p[0] - pad);
            b[1] = b[1].min(p[1] - pad);
            b[2] = b[2].max(p[0] + pad);
            b[3] = b[3].max(p[1] + pad);
        };
        for item in self.layers.iter().flat_map(|l| &l.items) {
            let pad = item.stroke.unwrap_or(0.0) * 0.5;
            for c in &item.subpaths {
                grow(c.start, pad);
                let mut from = c.start;
                for s in &c.segs {
                    if let Seg::Cubic(c1, c2, p) = *s {
                        for q in cubic_extrema([from, c1, c2, p]) {
                            grow(q, pad);
                        }
                    }
                    grow(s.end(), pad);
                    from = s.end();
                }
            }
        }
        if !b[0].is_finite() {
            return full;
        }
        let s = self.scale;
        let x0 = ((b[0] * s).floor() as i64).max(0);
        let y0 = ((b[1] * s).floor() as i64).max(0);
        let x1 = ((b[2] * s).ceil() as i64).min(self.width as i64);
        let y1 = ((b[3] * s).ceil() as i64).min(self.height as i64);
        if x1 <= x0 || y1 <= y0 {
            full
        } else {
            [x0, y0, x1 - x0, y1 - y0]
        }
    }

    pub fn to_svg(&self, trim: bool) -> String {
        let [vx, vy, vw, vh] = self.view_box(trim);
        let mut out = String::with_capacity(4096);
        let _ = write!(
            out,
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{vw}" height="{vh}" viewBox="{vx} {vy} {vw} {vh}">"#
        );
        out.push('\n');
        if let Some(bg) = self.background {
            let _ = writeln!(
                out,
                r##"<rect x="{vx}" y="{vy}" width="{vw}" height="{vh}" fill="#{}"/>"##,
                hex(bg)
            );
        }
        let mut seen = std::collections::HashMap::<[u8; 3], u32>::new();
        for layer in &self.layers {
            let h = hex(layer.color);
            let k = seen.entry(layer.color).or_default();
            *k += 1;
            let id = if *k == 1 {
                format!("color-{h}")
            } else {
                format!("color-{h}-{k}")
            };
            let _ = writeln!(out, r##"<g id="{id}" fill="#{h}">"##);
            for item in &layer.items {
                out.push_str("<path ");
                if let Some(w) = item.stroke {
                    let _ = write!(
                        out,
                        r##"fill="none" stroke="#{h}" stroke-width="{}" stroke-linejoin="round" "##,
                        fmt_num((w * self.scale * 100.0).round() as i64)
                    );
                } else if item.evenodd {
                    out.push_str(r#"fill-rule="evenodd" "#);
                }
                out.push_str("d=\"");
                for c in &item.subpaths {
                    self.write_subpath(&mut out, c, item.stroke.is_none());
                }
                out.push_str("\"/>\n");
            }
            out.push_str("</g>\n");
        }
        out.push_str("</svg>\n");
        out
    }

    /// Writes one subpath with relative commands computed on rounded absolute coordinates,
    /// so shared edges serialize identically and rounding never drifts.
    fn write_subpath(&self, out: &mut String, c: &Curve, close: bool) {
        let q = |p: P| -> [i64; 2] { p.map(|v| (v * self.scale * 100.0).round() as i64) };
        let mut cur = q(c.start);
        out.push('M');
        push_num(out, cur[0]);
        push_num(out, cur[1]);
        let mut last_cmd = 'M';
        for s in &c.segs {
            match *s {
                Seg::Line(p) => {
                    let e = q(p);
                    if e == cur {
                        continue;
                    }
                    if last_cmd != 'l' {
                        out.push('l');
                        last_cmd = 'l';
                    }
                    push_num(out, e[0] - cur[0]);
                    push_num(out, e[1] - cur[1]);
                    cur = e;
                }
                Seg::Cubic(a, b, p) => {
                    let (a, b, e) = (q(a), q(b), q(p));
                    if last_cmd != 'c' {
                        out.push('c');
                        last_cmd = 'c';
                    }
                    for v in [a, b, e] {
                        push_num(out, v[0] - cur[0]);
                        push_num(out, v[1] - cur[1]);
                    }
                    cur = e;
                }
            }
        }
        if close {
            out.push('z');
        }
    }
}

/// Points where a cubic reaches an axis-aligned extreme strictly inside (0, 1).
fn cubic_extrema(b: [P; 4]) -> Vec<P> {
    let mut out = Vec::new();
    for k in 0..2 {
        // Derivative coefficients of the cubic along axis k: qa t^2 + qb t + qc.
        let (p0, p1, p2, p3) = (b[0][k], b[1][k], b[2][k], b[3][k]);
        let qa = -p0 + 3.0 * p1 - 3.0 * p2 + p3;
        let qb = 2.0 * (p0 - 2.0 * p1 + p2);
        let qc = p1 - p0;
        let roots: Vec<f32> = if qa.abs() < 1e-9 {
            if qb.abs() < 1e-9 {
                vec![]
            } else {
                vec![-qc / qb]
            }
        } else {
            let disc = qb * qb - 4.0 * qa * qc;
            if disc < 0.0 {
                vec![]
            } else {
                let r = disc.sqrt();
                vec![(-qb + r) / (2.0 * qa), (-qb - r) / (2.0 * qa)]
            }
        };
        for t in roots.into_iter().filter(|t| *t > 0.0 && *t < 1.0) {
            let mt = 1.0 - t;
            let w = [mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t];
            out.push(
                [0, 1].map(|j| w[0] * b[0][j] + w[1] * b[1][j] + w[2] * b[2][j] + w[3] * b[3][j]),
            );
        }
    }
    out
}

/// Formats hundredths compactly: `1250 -> 12.5`, `-5 -> -.05`, `0 -> 0`.
pub fn fmt_num(h: i64) -> String {
    let neg = h < 0;
    let a = h.unsigned_abs();
    let (int, frac) = (a / 100, a % 100);
    let mut s = String::new();
    if neg {
        s.push('-');
    }
    if int > 0 || frac == 0 {
        let _ = write!(s, "{int}");
    }
    if frac > 0 {
        if frac % 10 == 0 {
            let _ = write!(s, ".{}", frac / 10);
        } else {
            let _ = write!(s, ".{frac:02}");
        }
    }
    s
}

fn push_num(out: &mut String, h: i64) {
    let s = fmt_num(h);
    if !s.starts_with('-') && out.ends_with(|c: char| c.is_ascii_digit() || c == '.') {
        out.push(' ');
    }
    out.push_str(&s);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_numbers_compactly() {
        assert_eq!(fmt_num(0), "0");
        assert_eq!(fmt_num(-0), "0");
        assert_eq!(fmt_num(1250), "12.5");
        assert_eq!(fmt_num(1200), "12");
        assert_eq!(fmt_num(5), ".05");
        assert_eq!(fmt_num(-5), "-.05");
        assert_eq!(fmt_num(-150), "-1.5");
        let mut s = String::from("M");
        for v in [100, 50, -20, 1] {
            push_num(&mut s, v);
        }
        assert_eq!(s, "M1 .5-.2 .01");
    }
}
