//! Scene assembly and SVG serialization for the stacked and cutout layouts.

use std::fmt::Write as _;

use crate::color::hex;
use crate::curves::{Curve, P, Seg, Shape, fit, offset_points, sharp_at};
use crate::gradients::{Geometry, Gradient};
use crate::mesh::{Mesh, Ref};
use crate::options::{Background, Detail, Layout, Options, Preset, Seam, Sizing};
use crate::par;
use crate::primitives::Primitive;
use crate::segment::{NONE, Segmentation};
use crate::strokes::Ink;

/// One `<path>`: closed fill subpaths, or open stroke subpaths when `stroke` is set. A filled
/// item with `prim` is written as that element instead; `subpaths` still holds its outline.
#[derive(Clone, Debug)]
pub struct Item {
    pub subpaths: Vec<Curve>,
    pub evenodd: bool,
    pub stroke: Option<f32>,
    pub prim: Option<Primitive>,
}

/// How a layer is filled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Paint {
    Solid([u8; 3]),
    /// Semi-transparent solid color (`[r, g, b, a]` with `1..=254` alpha). Opaque solid colors
    /// use `Solid`.
    Rgba([u8; 4]),
    /// Index into `Scene::gradients`.
    Gradient(usize),
}

/// Contiguous paint-order run of one solid color, or a single gradient-filled item.
#[derive(Clone, Debug)]
pub struct Layer {
    pub paint: Paint,
    pub items: Vec<Item>,
}

/// The traced drawing, in paint order. All geometry is in processing-space pixels: multiply
/// coordinates, radii and stroke widths by `scale` to get source image pixels.
#[derive(Clone, Debug)]
pub struct Scene {
    /// Source image width.
    pub width: u32,
    /// Source image height.
    pub height: u32,
    /// Processing-to-source coordinate factor applied on output.
    pub scale: f32,
    /// Native grid size `(w, h)` when processing coordinates map non-uniformly onto `width × height`
    /// (used for fractional `Preset::Pixel` grids). `None` when `scale` applies equally to both axes.
    pub grid: Option<(u32, u32)>,
    /// Paint of the full-canvas backdrop, if any.
    pub background: Option<Paint>,
    pub layers: Vec<Layer>,
    pub gradients: Vec<Gradient>,
    /// sRGB colors of the segmented regions. Every solid paint is one of these.
    pub palette: Vec<[u8; 3]>,
}

pub struct SceneInput<'a> {
    pub mesh: &'a Mesh,
    pub shapes: &'a [Shape],
    pub seg: &'a Segmentation,
    pub palette: &'a [[u8; 3]],
    /// Per region: its gradient fill, if any.
    pub fills: &'a [Option<Gradient>],
    pub layout: Layout,
    pub background: Background,
    pub seam: Seam,
    pub tuck: f32,
    pub fit_tol: f32,
    pub scale: f32,
    pub width: u32,
    pub height: u32,
    /// Line-art centerline strokes replacing thin ink fills (stacked layout only).
    pub ink: Option<&'a Ink>,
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

/// Where a fill's paint comes from: a palette label, or a gradient region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Source {
    Label(u16),
    Region(u32),
}

/// The backdrop paint: the palette label owning most opaque border pixels, unless a single
/// gradient region owns more, in which case that region is the backdrop. `None` when the
/// border is mostly transparent.
fn backdrop(seg: &Segmentation, fills: &[Option<Gradient>]) -> Option<Source> {
    let label = background_label(seg)?;
    let (w, h) = (seg.width as i64, seg.height as i64);
    let mut counts = std::collections::HashMap::<Source, u32>::new();
    let mut visit = |x: i64, y: i64| {
        let r = seg.at(x, y);
        if r != NONE {
            let src = match fills[r as usize] {
                Some(_) => Source::Region(r),
                None => Source::Label(seg.regions[r as usize].label),
            };
            *counts.entry(src).or_default() += 1;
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
    let flat = counts.get(&Source::Label(label)).copied().unwrap_or(0);
    counts
        .into_iter()
        .filter(|&(src, c)| matches!(src, Source::Region(_)) && c > flat)
        .max_by_key(|&(src, c)| {
            let r = match src {
                Source::Region(r) => r,
                Source::Label(_) => u32::MAX,
            };
            (c, std::cmp::Reverse(r))
        })
        .map_or(Some(Source::Label(label)), |(src, _)| Some(src))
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
    let fills = inp.fills;
    let back = backdrop(seg, fills);
    let bg = match back {
        Some(Source::Label(l)) => Some(l),
        _ => None,
    };
    let is_bg = |r: usize| match back {
        Some(Source::Label(l)) => {
            fills[r].is_none() && l == seg.regions[r].label && seg.regions[r].touches_border
        }
        Some(Source::Region(q)) => q as usize == r,
        None => false,
    };
    let stroked = |r: usize| inp.ink.is_some_and(|ink| ink.stroked[r]);
    // Paper-colored holes enclosed only by stroked ink vanish into the backdrop.
    let enclosed_paper = |r: usize| {
        inp.background == Background::Fill
            && bg == Some(seg.regions[r].label)
            && mesh.boundaries[r].outer.iter().all(|&rf| {
                let (q, _) = other_side(mesh, rf);
                q != NONE && stroked(q as usize)
            })
    };
    let emitted: Vec<bool> = (0..n)
        .map(|r| {
            (inp.background == Background::Keep || !is_bg(r)) && !stroked(r) && !enclosed_paper(r)
        })
        .collect();
    let source = |r: usize| match fills[r] {
        Some(_) => Source::Region(r as u32),
        None => Source::Label(seg.regions[r].label),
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
    let mut items: Vec<(Source, Item)> = Vec::new();
    match inp.layout {
        Layout::Cutouts => {
            order.sort_by_key(|&r| {
                (
                    color_rank[seg.regions[r].label as usize],
                    std::cmp::Reverse(seg.regions[r].area),
                    r,
                )
            });
            let built = par::map_range(order.len(), |k| {
                let r = order[k];
                let b = &mesh.boundaries[r];
                let mut subpaths = vec![loop_curve(inp, &b.outer, None)];
                subpaths.extend(b.holes.iter().map(|h| loop_curve(inp, h, None)));
                // Islands touch nothing drawn, so a primitive cannot open a gap to a neighbor.
                let island = b.outer.iter().all(|&rf| {
                    let (q, _) = other_side(mesh, rf);
                    q == NONE || !emitted[q as usize]
                });
                let prim = if b.holes.is_empty() && island {
                    primitive(inp, &b.outer)
                } else {
                    None
                };
                (
                    source(r),
                    Item {
                        evenodd: subpaths.len() > 1,
                        subpaths,
                        stroke: None,
                        prim,
                    },
                )
            });
            items.extend(built);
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
            // Regions shape independently; tucked runs refit, so this runs in parallel.
            let built = par::map_range(order.len(), |k| {
                let r = order[k];
                let mut out = Vec::with_capacity(1);
                let b = &mesh.boundaries[r];
                // Tuck depth per outer chain: zero unless the neighbor paints above this region,
                // and never deeper than a fraction of that neighbor's thickness. Ink strokes paint
                // above everything, so fills reach under them to the centerline.
                let under: Vec<Under> = b
                    .outer
                    .iter()
                    .map(|&rf| {
                        let (q, _) = other_side(mesh, rf);
                        if q != NONE && stroked(q as usize) {
                            Under {
                                depth: 0.5 * thickness[q as usize],
                                exposed: false,
                            }
                        } else if q == NONE || !emitted[q as usize] {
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
                let label = source(r);
                let prim = if subpaths.len() == 1 && !tucked.iter().any(|&t| t) {
                    primitive(inp, &b.outer)
                } else {
                    None
                };
                out.push((
                    label,
                    Item {
                        evenodd: subpaths.len() > 1,
                        subpaths,
                        stroke: None,
                        prim,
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
                    out.push((
                        label,
                        Item {
                            subpaths,
                            evenodd: false,
                            stroke: Some(depth * 2.0),
                            prim: None,
                        },
                    ));
                }
                out
            });
            items.extend(built.into_iter().flatten());
        }
    }

    if let Some(ink) = inp.ink {
        items.extend(
            ink_items(ink)
                .into_iter()
                .map(|(l, item)| (Source::Label(l), item)),
        );
    }
    let mut layers: Vec<Layer> = Vec::new();
    let mut gradients = Vec::new();
    let mut paint = |src: Source| match src {
        Source::Label(l) => Paint::Solid(palette[l as usize]),
        Source::Region(r) => {
            gradients.push(fills[r as usize].clone().expect("gradient region"));
            Paint::Gradient(gradients.len() - 1)
        }
    };
    let background = match (inp.background, back) {
        (Background::Fill, Some(src)) => Some(paint(src)),
        _ => None,
    };
    for (src, item) in items {
        let p = paint(src);
        match layers.last_mut() {
            Some(l) if l.paint == p && matches!(p, Paint::Solid(_)) => l.items.push(item),
            _ => layers.push(Layer {
                paint: p,
                items: vec![item],
            }),
        }
    }
    Scene {
        width: inp.width,
        height: inp.height,
        scale: inp.scale,
        grid: None,
        background,
        layers,
        gradients,
        palette: palette.to_vec(),
    }
}

/// Stroke items painted on top of all fills: one path per color and quarter-pixel width,
/// and a disc per lone dot.
fn ink_items(ink: &Ink) -> Vec<(u16, Item)> {
    let mut groups: Vec<((u16, i32), Item)> = Vec::new();
    let mut dots = Vec::new();
    for st in &ink.strokes {
        let Some(curve) = &st.curve else {
            let r = 0.5 * st.width;
            dots.push((
                st.label,
                Item {
                    subpaths: vec![
                        Primitive::Ellipse {
                            center: st.dot,
                            radius: [r, r],
                        }
                        .curve(true),
                    ],
                    evenodd: false,
                    stroke: None,
                    prim: Some(Primitive::Ellipse {
                        center: st.dot,
                        radius: [r, r],
                    }),
                },
            ));
            continue;
        };
        let key = (st.label, (st.width * 4.0).round() as i32);
        match groups.iter_mut().find(|(k, _)| *k == key) {
            Some((_, item)) => item.subpaths.push(curve.clone()),
            None => groups.push((
                key,
                Item {
                    subpaths: vec![curve.clone()],
                    evenodd: false,
                    stroke: Some(key.1 as f32 / 4.0),
                    prim: None,
                },
            )),
        }
    }
    groups.sort_by_key(|(k, _)| *k);
    groups
        .into_iter()
        .map(|((label, _), item)| (label, item))
        .chain(dots)
        .collect()
}

/// The primitive a loop snapped to, when the loop is one closed snapped chain.
fn primitive(inp: &SceneInput, lp: &[Ref]) -> Option<Primitive> {
    match lp {
        [rf] => inp.shapes[rf.chain as usize].prim,
        _ => None,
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
    let depth = |i: usize| tuck.map_or(0.0, |t| t[i % k].depth);
    let exposed = |i: usize| tuck.is_some_and(|t| t[i % k].exposed);
    let mut i = 0;
    while i < k {
        let mut j = i + 1;
        if depth(i) > 0.0 {
            while j < k && depth(j) > 0.0 && !inp.mesh.chains[lp[j].chain as usize].closed {
                j += 1;
            }
            if inp.mesh.chains[lp[i].chain as usize].closed {
                j = i + 1;
            }
        }
        let curve = if depth(i) > 0.0 {
            hidden_run(inp, &lp[i..j], depth, i, exposed(i + k - 1), exposed(j))
        } else {
            ref_curve(inp, lp[i])
        };
        if i == 0 {
            out.start = curve.start;
        } else if gap(out.end(), curve.start) > 1e-4 {
            out.segs.push(Seg::Line(curve.start));
        }
        out.segs.extend(curve.segs);
        i = j;
    }
    out
}

/// Offsets a run of consecutive tucked chains (loop positions `first..first + run.len()`) under
/// the shapes painted above them, and fits the run as one curve pinned at the chains' own corners
/// and at sharp junctions between them; the other junction anchors are hidden, so they go.
fn hidden_run(
    inp: &SceneInput,
    run: &[Ref],
    depth: impl Fn(usize) -> f32,
    first: usize,
    prev_exposed: bool,
    next_exposed: bool,
) -> Curve {
    let mut pts: Vec<P> = Vec::new();
    let mut fixed: Vec<usize> = Vec::new();
    let mut joints = Vec::new();
    for (m, &rf) in run.iter().enumerate() {
        let shape = &inp.shapes[rf.chain as usize];
        let (before, after) = (m == 0 && prev_exposed, m + 1 == run.len() && next_exposed);
        let (taper_start, taper_end) = if rf.reversed {
            (after, before)
        } else {
            (before, after)
        };
        let mut moved = offset_points(
            shape,
            !rf.reversed,
            depth(first + m),
            taper_start,
            taper_end,
        );
        let n = moved.len();
        let mut pins: Vec<usize> = shape.fixed.clone();
        if rf.reversed {
            moved.reverse();
            pins = pins.iter().rev().map(|&p| n - 1 - p).collect();
        }
        let base = if pts.is_empty() {
            0
        } else {
            // Both chains end on the shared junction; meet halfway between their offsets.
            let last = pts.pop().unwrap_or(moved[0]);
            moved[0] = [0.5 * (last[0] + moved[0][0]), 0.5 * (last[1] + moved[0][1])];
            joints.push(pts.len());
            pts.len()
        };
        fixed.extend(pins.into_iter().map(|p| base + p));
        pts.extend(moved);
    }
    for j in joints {
        if !sharp_at(&pts, j, JOINT_CORNER_COS) {
            fixed.retain(|&p| p != j);
        }
    }
    fixed.sort_unstable();
    fixed.dedup();
    fit(&pts, &fixed, inp.fit_tol)
}

/// Hidden junctions turning sharper than this (cosine) stay pinned as corners.
const JOINT_CORNER_COS: f32 = 0.5;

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
            .filter(|i| i.prim.is_none())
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
        let scale = match self.grid.filter(|&(w, h)| w > 0 && h > 0) {
            Some((w, h)) => [self.width as f32 / w as f32, self.height as f32 / h as f32],
            None => [self.scale; 2],
        };
        self.view_box_at(scale, self.width, self.height, trim)
    }

    /// `view_box` on a `width` by `height` canvas, multiplying processing coordinates by `scale`.
    fn view_box_at(&self, scale: [f32; 2], width: u32, height: u32, trim: bool) -> [i64; 4] {
        let full = [0, 0, width as i64, height as i64];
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
        let x0 = ((b[0] * scale[0]).floor() as i64).max(0);
        let y0 = ((b[1] * scale[1]).floor() as i64).max(0);
        let x1 = ((b[2] * scale[0]).ceil() as i64).min(width as i64);
        let y1 = ((b[3] * scale[1]).ceil() as i64).min(height as i64);
        if x1 <= x0 || y1 <= y0 {
            full
        } else {
            [x0, y0, x1 - x0, y1 - y0]
        }
    }

    /// Whether any item carries a seam stroke or a fractional coordinate (e.g. a half-cell tuck).
    fn has_pixel_overlap(&self) -> bool {
        self.layers.iter().flat_map(|l| &l.items).any(|item| {
            item.stroke.is_some()
                || item.subpaths.iter().any(|c| {
                    std::iter::once(c.start)
                        .chain(c.segs.iter().map(Seg::end))
                        .any(|[x, y]| x.fract() != 0.0 || y.fract() != 0.0)
                })
        })
    }

    /// Dense curves often take fewer bytes as integer grid steps under a shared
    /// scale. Whole-pixel paths can grow instead, so keep the shorter encoding.
    pub fn to_svg(&self, options: &Options) -> String {
        let plain = self.serialize(options, false);
        if options.preset == Preset::Photo
            && options.detail == Some(Detail::Ultra)
            && options.precision > 0
            && self.grid.is_none()
        {
            let packed = self.serialize(options, true);
            if packed.len() < plain.len() {
                return packed;
            }
        }
        plain
    }

    fn serialize(&self, options: &Options, packed: bool) -> String {
        let Options {
            trim,
            precision,
            sizing,
            minify,
            ..
        } = *options;
        let grid = self.grid.filter(|&(w, h)| w > 0 && h > 0);
        let [svx, svy, svw, svh] = match grid {
            Some((w, h)) => self.view_box_at([1.0; 2], w, h, trim),
            None => self.view_box(trim),
        };
        // Source pixels per view box unit.
        let [ux, uy] = grid.map_or([1.0; 2], |(w, h)| {
            [self.width as f64 / w as f64, self.height as f64 / h as f64]
        });
        let (source_w, source_h) = (svw as f64 * ux, svh as f64 * uy);
        let prec = precision.min(4);
        let out_scale = match sizing {
            Sizing::Source => 1.0f64,
            Sizing::Scale(k) if k.is_finite() && k > 0.0 => k as f64,
            Sizing::Width(w) if w.is_finite() && w > 0.0 => w as f64 / source_w,
            _ => 1.0,
        };
        let unit = match grid {
            Some(_) => 1.0,
            None => self.scale as f64 * out_scale,
        };
        let fmt = SvgFmt::new(unit, prec, minify);
        let q_box = |v: f64| (v * fmt.factor).round() as i64;
        let w_val = match sizing {
            Sizing::Width(w) if w.is_finite() && w > 0.0 => w as f64,
            _ => source_w * out_scale,
        };
        let out_size = [w_val, source_h * out_scale].map(|v| q_box(v).max(1));
        let [out_w, out_h] = out_size.map(|v| fmt_fixed(v, prec));
        let unscaled = matches!(sizing, Sizing::Source) || out_scale == 1.0;
        let (vx, vy, vw, vh) = if unscaled || grid.is_some() {
            (
                svx.to_string(),
                svy.to_string(),
                svw.to_string(),
                svh.to_string(),
            )
        } else {
            (
                fmt_fixed(q_box(svx as f64 * out_scale), prec),
                fmt_fixed(q_box(svy as f64 * out_scale), prec),
                out_w.clone(),
                out_h.clone(),
            )
        };
        // Cells that are not square stretch to fill the canvas instead of being letterboxed.
        let [w, h] = out_size.map(|v| v as f64 / fmt.factor);
        let stretched = grid.is_some() && (svw as f64 * h - svh as f64 * w).abs() > 1e-3 * w.max(h);
        let aspect = if stretched {
            r#" preserveAspectRatio="none""#
        } else {
            ""
        };
        let nl = fmt.newline();
        // Abutting pixel-art edges with no overlap (including cutout fallbacks, tiny output
        // scales where a half-cell tuck rounds away, and multiple semi-transparent layers that
        // cannot tuck under one another without double-blending) would show seams when
        // anti-aliased.
        let semi_abut = self
            .layers
            .iter()
            .filter(|l| matches!(l.paint, Paint::Rgba(_)))
            .count()
            >= 2;
        let abutting = options.preset == Preset::Pixel
            && (options.layout == Layout::Cutouts
                || options.seam == Seam::None
                || options.precision == 0
                || fmt.scale * fmt.factor < 2.0
                || semi_abut
                || !self.has_pixel_overlap());
        let rendering = if abutting {
            r#" shape-rendering="crispEdges""#
        } else {
            ""
        };
        let mut out = String::with_capacity(4096);
        let _ = write!(
            out,
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{out_w}" height="{out_h}" viewBox="{vx} {vy} {vw} {vh}"{aspect}{rendering}>{nl}"#
        );
        // Keep the same quantization factor. Only the decimal point moves.
        let (fmt, vx, vy, vw, vh) = if packed {
            let _ = write!(out, r#"<g transform="scale({})">{nl}"#, fmt_fixed(1, prec));
            (
                SvgFmt {
                    precision: 0,
                    ..fmt
                },
                q_box(svx as f64 * out_scale).to_string(),
                q_box(svy as f64 * out_scale).to_string(),
                out_size[0].to_string(),
                out_size[1].to_string(),
            )
        } else {
            (fmt, vx, vy, vw, vh)
        };
        if !self.gradients.is_empty() {
            out.push_str("<defs>");
            out.push_str(nl);
            let mut templates = packed.then(GradientTemplates::default);
            for (k, g) in self.gradients.iter().enumerate() {
                write_gradient(&mut out, k, g, &fmt, templates.as_mut());
            }
            out.push_str("</defs>");
            out.push_str(nl);
        }
        if let Some(bg) = self.background {
            out.push_str("<rect");
            fmt.push_position(&mut out, "x", &vx);
            fmt.push_position(&mut out, "y", &vy);
            let op = fmt.opacity_attr(bg, "fill-opacity");
            let _ = write!(
                out,
                r#" width="{vw}" height="{vh}" fill="{}"{op}/>{nl}"#,
                fmt.paint(bg)
            );
        }
        let mut seen = std::collections::HashMap::<[u8; 4], u32>::new();
        for layer in &self.layers {
            let fill = fmt.paint(layer.paint);
            let fill_op = fmt.opacity_attr(layer.paint, "fill-opacity");
            let stroke_op = fmt.opacity_attr(layer.paint, "stroke-opacity");
            // Minified output hangs a lone item's fill on the item itself.
            let grouped = match layer.paint {
                Paint::Solid(_) | Paint::Rgba(_) if minify && layer.items.len() == 1 => false,
                Paint::Solid(_) | Paint::Rgba(_) if minify => {
                    let _ = write!(out, r#"<g fill="{fill}"{fill_op}>"#);
                    true
                }
                Paint::Solid(color) => {
                    let h = hex(color);
                    let k = seen.entry([color[0], color[1], color[2], 255]).or_default();
                    *k += 1;
                    let id = if *k == 1 {
                        format!("color-{h}")
                    } else {
                        format!("color-{h}-{k}")
                    };
                    let _ = writeln!(out, r#"<g id="{id}" fill="{fill}">"#);
                    true
                }
                Paint::Rgba(rgba) => {
                    let h = hex([rgba[0], rgba[1], rgba[2]]);
                    let k = seen.entry(rgba).or_default();
                    *k += 1;
                    let id = if *k == 1 {
                        format!("color-{h}-{:02x}", rgba[3])
                    } else {
                        format!("color-{h}-{:02x}-{k}", rgba[3])
                    };
                    let _ = writeln!(out, r#"<g id="{id}" fill="{fill}"{fill_op}>"#);
                    true
                }
                Paint::Gradient(_) => false,
            };
            // Ungrouped items carry their own fill.
            let own = if grouped {
                String::new()
            } else {
                format!(r#" fill="{fill}"{fill_op}"#)
            };
            for item in &layer.items {
                if let Some(prim) = item.prim {
                    write_primitive(&mut out, prim, &own, &fmt);
                    continue;
                }
                out.push_str("<path ");
                if let Some(w) = item.stroke {
                    let _ = write!(
                        out,
                        r#"fill="none" stroke="{fill}"{stroke_op} stroke-width="{}" stroke-linecap="round" stroke-linejoin="round" "#,
                        fmt_fixed(fmt.quant(w).max(1), fmt.precision)
                    );
                } else {
                    if !own.is_empty() {
                        out.push_str(&own[1..]);
                        out.push(' ');
                    }
                    if item.evenodd {
                        out.push_str(r#"fill-rule="evenodd" "#);
                    }
                }
                out.push_str("d=\"");
                let mut pen = None;
                let dot_empty = options.preset == Preset::Pixel && item.stroke.is_some();
                for c in &item.subpaths {
                    pen = Some(write_subpath(
                        &mut out,
                        c,
                        item.stroke.is_none(),
                        dot_empty,
                        &fmt,
                        pen,
                    ));
                }
                out.push_str("\"/>");
                out.push_str(nl);
            }
            if grouped {
                out.push_str("</g>");
                out.push_str(nl);
            }
        }
        if packed {
            out.push_str("</g>");
            out.push_str(nl);
        }
        out.push_str("</svg>");
        out.push_str(nl);
        out
    }
}

struct SvgFmt {
    /// Work-space pixel to output SVG unit scale.
    scale: f64,
    /// Fixed-point multiplier, retained when a group scale supplies the decimal point.
    factor: f64,
    precision: u8,
    minify: bool,
}

impl SvgFmt {
    fn new(scale: f64, precision: u8, minify: bool) -> Self {
        let precision = precision.min(4);
        Self {
            scale,
            factor: 10u64.pow(precision as u32) as f64,
            precision,
            minify,
        }
    }

    fn quant(&self, v: f32) -> i64 {
        (v as f64 * self.scale * self.factor).round() as i64
    }

    fn point(&self, p: P) -> [i64; 2] {
        [self.quant(p[0]), self.quant(p[1])]
    }

    fn num(&self, v: f32) -> String {
        fmt_fixed(self.quant(v), self.precision)
    }

    fn push(&self, out: &mut String, units: i64) {
        push_fixed(out, units, self.precision);
    }

    /// Separator between elements: nothing when minified.
    fn newline(&self) -> &'static str {
        if self.minify { "" } else { "\n" }
    }

    /// `#rrggbb`, or `#rgb` when minified and every channel is a doubled nibble.
    fn color(&self, c: [u8; 3]) -> String {
        if self.minify && c.iter().all(|v| v % 17 == 0) {
            format!("#{:x}{:x}{:x}", c[0] / 17, c[1] / 17, c[2] / 17)
        } else {
            format!("#{}", hex(c))
        }
    }

    /// SVG fill value for a paint.
    fn paint(&self, p: Paint) -> String {
        match p {
            Paint::Solid(c) => self.color(c),
            Paint::Rgba([r, g, b, _]) => self.color([r, g, b]),
            Paint::Gradient(g) => format!("url(#g{g})"),
        }
    }

    /// Leading-space opacity attribute for semi-transparent paints, or empty for opaque paints.
    fn opacity_attr(&self, p: Paint, attr: &str) -> String {
        match p {
            Paint::Rgba([_, _, _, a]) if a < 255 => {
                format!(r#" {attr}="{}""#, fmt_frac(f32::from(a) / 255.0))
            }
            _ => String::new(),
        }
    }

    /// Writes an `x`/`y` attribute; minified output omits its default of zero.
    fn push_position(&self, out: &mut String, name: &str, value: &str) {
        if !(self.minify && value == "0") {
            let _ = write!(out, r#" {name}="{value}""#);
        }
    }
}

#[derive(Default)]
struct GradientTemplates {
    linear: Option<usize>,
    radial: Option<usize>,
}

impl GradientTemplates {
    /// Reuse user-space units and the radial unit circle. A focal template
    /// would also pass its focus to every centered radial that omits it.
    fn reference(&mut self, k: usize, geometry: Geometry) -> Option<String> {
        let (slot, reusable) = match geometry {
            Geometry::Linear { .. } => (&mut self.linear, true),
            Geometry::Radial { focus, .. } => (&mut self.radial, focus == [0.0; 2]),
        };
        if let Some(i) = slot {
            return Some(format!(r##"href="#g{i}""##));
        }
        if reusable {
            *slot = Some(k);
        }
        None
    }
}

/// Writes gradient `k` in user space. Bounding-box units would hinge on how a renderer
/// measures cubic bounds (tight in browsers, control points in resvg).
fn write_gradient(
    out: &mut String,
    k: usize,
    g: &Gradient,
    fmt: &SvgFmt,
    templates: Option<&mut GradientTemplates>,
) {
    debug_assert!(g.offsets_valid(), "gradient {k}: {:?}", g.stops);
    let n = |v: f32| fmt.num(v);
    let packed = templates.is_some();
    let href = templates.and_then(|t| t.reference(k, g.geometry));
    match g.geometry {
        Geometry::Linear { from, to } => {
            let attrs = href
                .as_deref()
                .unwrap_or(r#"gradientUnits="userSpaceOnUse""#);
            let _ = write!(
                out,
                r#"<linearGradient id="g{k}" {attrs} x1="{}" y1="{}" x2="{}" y2="{}">"#,
                n(from[0]),
                n(from[1]),
                n(to[0]),
                n(to[1])
            );
        }
        Geometry::Radial {
            center,
            axes: [a, b],
            focus,
        } => {
            // The unit circle maps onto the ellipse through gradientTransform, so the focus,
            // already in unit circle coordinates, is written unscaled.
            let m = [a[0], a[1], b[0], b[1], center[0], center[1]];
            let attrs = href
                .as_deref()
                .unwrap_or(r#"gradientUnits="userSpaceOnUse" cx="0" cy="0" r="1""#);
            let focal = if focus == [0.0; 2] {
                String::new()
            } else {
                format!(
                    r#" fx="{}" fy="{}""#,
                    fmt_frac(focus[0]),
                    fmt_frac(focus[1])
                )
            };
            let _ = write!(
                out,
                r#"<radialGradient id="g{k}" {attrs}{focal} gradientTransform="matrix({})">"#,
                m.map(n).join(" ")
            );
        }
    }
    for stop in &g.stops {
        out.push_str("<stop");
        if !packed || stop.offset != 0.0 {
            let _ = write!(out, r#" offset="{}""#, fmt_frac(stop.offset));
        }
        let _ = write!(out, r#" stop-color="{}"/>"#, fmt.color(stop.rgb()));
    }
    out.push_str(match g.geometry {
        Geometry::Linear { .. } => "</linearGradient>",
        Geometry::Radial { .. } => "</radialGradient>",
    });
    out.push_str(fmt.newline());
}

/// Writes a snapped shape as a native SVG element in output coordinates.
fn write_primitive(out: &mut String, prim: Primitive, fill: &str, fmt: &SvgFmt) {
    let n = |v: f32| fmt.num(v);
    match prim {
        Primitive::Ellipse { center, radius } if radius[0] == radius[1] => {
            let _ = write!(
                out,
                r#"<circle cx="{}" cy="{}" r="{}"{fill}/>"#,
                n(center[0]),
                n(center[1]),
                n(radius[0])
            );
        }
        Primitive::Ellipse { center, radius } => {
            let _ = write!(
                out,
                r#"<ellipse cx="{}" cy="{}" rx="{}" ry="{}"{fill}/>"#,
                n(center[0]),
                n(center[1]),
                n(radius[0]),
                n(radius[1])
            );
        }
        Primitive::Rect { min, max, r } => {
            out.push_str("<rect");
            fmt.push_position(out, "x", &n(min[0]));
            fmt.push_position(out, "y", &n(min[1]));
            let _ = write!(
                out,
                r#" width="{}" height="{}""#,
                n(max[0] - min[0]),
                n(max[1] - min[1])
            );
            if r > 0.0 {
                let ru = fmt.quant(r);
                if ru > 0 {
                    let _ = write!(out, r#" rx="{}""#, fmt_fixed(ru, fmt.precision));
                }
            }
            out.push_str(fill);
            out.push_str("/>");
        }
    }
    out.push_str(fmt.newline());
}

/// Writes one subpath with relative commands computed on rounded absolute coordinates,
/// so shared edges serialize identically and rounding never drifts. `pen` is the point the
/// previous subpath of the same path left off at; the point this one leaves off at is returned.
///
/// Axis-aligned lines use `h`/`v`, a cubic whose first handle mirrors the previous one uses
/// `s`, a closing line is left to `z`, and a later subpath moves with a relative `m` (whose
/// extra pairs are implicit `l`) when that is shorter.
fn write_subpath(
    out: &mut String,
    c: &Curve,
    close: bool,
    dot_empty: bool,
    fmt: &SvgFmt,
    pen: Option<[i64; 2]>,
) -> [i64; 2] {
    let start = fmt.point(c.start);
    let moveto = |cmd: char, p: [i64; 2]| {
        let mut s = String::from(cmd);
        fmt.push(&mut s, p[0]);
        fmt.push(&mut s, p[1]);
        s
    };
    let absolute = moveto('M', start);
    let mut last_cmd = match pen.map(|p| moveto('m', [start[0] - p[0], start[1] - p[1]])) {
        Some(relative) if relative.len() <= absolute.len() => {
            out.push_str(&relative);
            'l'
        }
        _ => {
            out.push_str(&absolute);
            'M'
        }
    };
    let mut segs = &c.segs[..];
    if close {
        while let [rest @ .., Seg::Line(p)] = segs {
            if fmt.point(*p) != start {
                break;
            }
            segs = rest;
        }
    }
    let mut command = |out: &mut String, cmd: char| {
        if last_cmd != cmd {
            out.push(cmd);
            last_cmd = cmd;
        }
    };
    let mut cur = start;
    let mut drew = false;
    // Second handle of the previous segment, when it was a cubic.
    let mut prev_handle: Option<[i64; 2]> = None;
    for s in segs {
        match *s {
            Seg::Line(p) => {
                let e = fmt.point(p);
                let d = [e[0] - cur[0], e[1] - cur[1]];
                match d {
                    [0, 0] => continue,
                    [dx, 0] => {
                        command(out, 'h');
                        fmt.push(out, dx);
                    }
                    [0, dy] => {
                        command(out, 'v');
                        fmt.push(out, dy);
                    }
                    [dx, dy] => {
                        command(out, 'l');
                        fmt.push(out, dx);
                        fmt.push(out, dy);
                    }
                }
                prev_handle = None;
                drew = true;
                cur = e;
            }
            Seg::Cubic(a, b, p) => {
                let (a, b, e) = (fmt.point(a), fmt.point(b), fmt.point(p));
                // `s` takes its first handle as this reflection, or the current point when the
                // previous segment is not a cubic.
                let mirrored = prev_handle.map_or(cur, |h| [2 * cur[0] - h[0], 2 * cur[1] - h[1]]);
                let points: &[[i64; 2]] = if a == mirrored {
                    command(out, 's');
                    &[b, e]
                } else {
                    command(out, 'c');
                    &[a, b, e]
                };
                for v in points {
                    fmt.push(out, v[0] - cur[0]);
                    fmt.push(out, v[1] - cur[1]);
                }
                prev_handle = Some(b);
                drew = true;
                cur = e;
            }
        }
    }
    if close {
        out.push('z');
        start
    } else {
        if dot_empty && !drew {
            out.push_str("h0");
        }
        cur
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

/// Formats a unit-scale value with four decimals: `0.3125 -> .3125`, `1.0 -> 1`.
fn fmt_frac(v: f32) -> String {
    fmt_fixed((v as f64 * 10_000.0).round() as i64, 4)
}

/// Formats a fixed-point integer scaled by `10^precision` (`0..=4`) compactly:
/// `fmt_fixed(1250, 2) -> "12.5"`, `fmt_fixed(-5, 2) -> "-.05"`, `fmt_fixed(0, 2) -> "0"`.
pub fn fmt_fixed(v: i64, precision: u8) -> String {
    let prec = precision.min(4) as usize;
    if prec == 0 {
        return v.to_string();
    }
    let scale = 10u64.pow(prec as u32);
    let neg = v < 0;
    let a = v.unsigned_abs();
    let (int, frac) = (a / scale, a % scale);
    let mut s = String::new();
    if neg {
        s.push('-');
    }
    if int > 0 || frac == 0 {
        let _ = write!(s, "{int}");
    }
    if frac > 0 {
        let digits = format!("{frac:0prec$}");
        let _ = write!(s, ".{}", digits.trim_end_matches('0'));
    }
    s
}

/// Appends a number to path data, with a space only where it would otherwise merge into the
/// number before it. A sign always starts a new number, and so does a `.` after a number that
/// already has one: `1.5.5` reads as `1.5 .5`.
fn push_fixed(out: &mut String, units: i64, precision: u8) {
    let s = fmt_fixed(units, precision);
    let head = out.trim_end_matches(|c: char| c.is_ascii_digit());
    let separate = head.len() < out.len()
        && match s.as_bytes()[0] {
            b'-' => false,
            b'.' => !head.ends_with('.'),
            _ => true,
        };
    if separate {
        out.push(' ');
    }
    out.push_str(&s);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_numbers_compactly() {
        assert_eq!(fmt_fixed(0, 2), "0");
        assert_eq!(fmt_fixed(-0, 2), "0");
        assert_eq!(fmt_fixed(1250, 2), "12.5");
        assert_eq!(fmt_fixed(1200, 2), "12");
        assert_eq!(fmt_fixed(5, 2), ".05");
        assert_eq!(fmt_fixed(-5, 2), "-.05");
        assert_eq!(fmt_fixed(-150, 2), "-1.5");
        let mut s = String::from("M");
        for v in [100, 50, -20, 1, 150, 50, 7, 30] {
            push_fixed(&mut s, v, 2);
        }
        // `.` only separates after a number that already has a decimal point.
        assert_eq!(s, "M1 .5-.2.01 1.5.5.07.3");
    }

    #[test]
    fn formats_all_precisions() {
        assert_eq!(fmt_fixed(0, 0), "0");
        assert_eq!(fmt_fixed(12, 0), "12");
        assert_eq!(fmt_fixed(-7, 0), "-7");
        assert_eq!(fmt_fixed(5, 1), ".5");
        assert_eq!(fmt_fixed(-15, 1), "-1.5");
        assert_eq!(fmt_fixed(120, 1), "12");
        assert_eq!(fmt_fixed(5, 3), ".005");
        assert_eq!(fmt_fixed(50, 3), ".05");
        assert_eq!(fmt_fixed(1234, 3), "1.234");
        assert_eq!(fmt_fixed(1, 4), ".0001");
        assert_eq!(fmt_fixed(1250, 4), ".125");
        assert_eq!(fmt_fixed(10_000, 4), "1");
    }

    #[test]
    fn focal_radials_write_fx_and_fy_unscaled() {
        let radial = |focus| Gradient {
            geometry: Geometry::Radial {
                center: [10.0, 20.0],
                axes: [[30.0, 0.0], [0.0, 40.0]],
                focus,
            },
            stops: Vec::new(),
        };
        let fmt = SvgFmt::new(2.0, 2, false);
        let mut templates = GradientTemplates::default();
        let mut written = |k, focus| {
            let mut out = String::new();
            write_gradient(&mut out, k, &radial(focus), &fmt, Some(&mut templates));
            out
        };
        assert!(written(0, [0.25, -0.5]).contains(r#" r="1" fx=".25" fy="-.5" "#));
        let centered = written(1, [0.0; 2]);
        assert!(!centered.contains("fx=") && !centered.contains("href="));
        assert!(written(2, [0.0; 2]).contains(r##"href="#g1""##));
        assert!(written(3, [0.25, -0.5]).contains(r##"href="#g1" fx=".25" fy="-.5""##));
    }

    fn curve(start: P, segs: &[Seg]) -> Curve {
        Curve {
            start,
            segs: segs.to_vec(),
        }
    }

    /// Path data for `curves` as one `d` attribute: fills when `close`, else strokes.
    fn path_data(curves: &[Curve], close: bool, precision: u8) -> String {
        let fmt = SvgFmt::new(1.0, precision, false);
        let mut out = String::new();
        let mut pen = None;
        for c in curves {
            pen = Some(write_subpath(&mut out, c, close, false, &fmt, pen));
        }
        out
    }

    #[test]
    fn axis_lines_use_h_and_v_and_z_closes() {
        let square = curve(
            [0.0, 0.0],
            &[
                Seg::Line([10.0, 0.0]),
                Seg::Line([20.0, 0.0]),
                Seg::Line([20.0, 5.0]),
                Seg::Line([0.0, 5.0]),
                Seg::Line([0.0, 0.0]),
            ],
        );
        assert_eq!(
            path_data(std::slice::from_ref(&square), true, 2),
            "M0 0h10 10v5h-20z"
        );
        // Open strokes have no `z`, so the last line stays.
        assert_eq!(path_data(&[square], false, 2), "M0 0h10 10v5h-20v-5");
        let slanted = curve(
            [0.0, 0.0],
            &[
                Seg::Line([3.0, 4.0]),
                Seg::Line([3.0, 8.0]),
                Seg::Line([0.0, 0.0]),
            ],
        );
        assert_eq!(path_data(&[slanted], true, 2), "M0 0l3 4v4z");
    }

    #[test]
    fn only_lines_landing_on_the_start_are_left_to_z() {
        let c = curve(
            [0.0, 0.0],
            &[
                Seg::Cubic([1.0, 0.0], [2.0, 1.0], [2.0, 2.0]),
                Seg::Line([0.5, 2.0]),
            ],
        );
        assert_eq!(path_data(&[c], true, 2), "M0 0c1 0 2 1 2 2h-1.5z");
        // A closing line that rounds onto the start is dropped too.
        let c = curve(
            [0.0, 0.0],
            &[
                Seg::Line([4.0, 0.0]),
                Seg::Line([0.0, 3.0]),
                Seg::Line([0.001, 0.002]),
            ],
        );
        assert_eq!(path_data(&[c], true, 2), "M0 0h4l-4 3z");
    }

    #[test]
    fn mirrored_handles_use_s() {
        let c = curve(
            [0.0, 0.0],
            &[
                Seg::Cubic([1.0, 0.0], [2.0, 1.0], [3.0, 1.0]),
                Seg::Cubic([4.0, 1.0], [5.0, 2.0], [6.0, 2.0]),
                Seg::Cubic([7.0, 2.0], [8.0, 4.0], [9.0, 4.0]),
                Seg::Cubic([9.5, 4.0], [10.0, 5.0], [11.0, 5.0]),
            ],
        );
        assert_eq!(
            path_data(&[c], false, 2),
            "M0 0c1 0 2 1 3 1s2 1 3 1 2 2 3 2c.5 0 1 1 2 1"
        );
        // Without a previous cubic, `s` mirrors nothing: its first handle is the current point.
        let c = curve(
            [0.0, 0.0],
            &[
                Seg::Line([1.0, 1.0]),
                Seg::Cubic([1.0, 1.0], [2.0, 3.0], [4.0, 3.0]),
            ],
        );
        assert_eq!(path_data(&[c], false, 2), "M0 0l1 1s1 2 3 2");
    }

    #[test]
    fn later_subpaths_move_relatively_when_shorter() {
        let outer = curve(
            [100.0, 200.0],
            &[
                Seg::Line([300.0, 200.0]),
                Seg::Line([300.0, 400.0]),
                Seg::Line([100.0, 200.0]),
            ],
        );
        let hole = curve(
            [110.5, 210.0],
            &[Seg::Line([120.0, 220.0]), Seg::Line([110.5, 220.0])],
        );
        // After `z` the pen is back at the outer start; `m`'s extra pairs are implicit `l`.
        assert_eq!(
            path_data(&[outer.clone(), hole.clone()], true, 2),
            "M100 200h200v200zm10.5 10 9.5 10h-9.5z"
        );
        // A far subpath keeps the shorter absolute move.
        let far = curve([0.0, 0.0], &[Seg::Line([1.0, 1.0])]);
        assert_eq!(
            path_data(&[hole, far], false, 2),
            "M110.5 210l9.5 10h-9.5M0 0l1 1"
        );
    }

    /// One absolute fixed-point command: `M` start, `L` end, `C` handles and end, or `z`.
    type Cmd = (char, Vec<[i64; 2]>);

    /// Reads path data back per the SVG grammar: numbers end where a second `.` or a sign
    /// starts the next, commands repeat implicitly, `m`'s extra pairs are `l`, `s` mirrors the
    /// previous cubic's second handle (or takes the current point), and `z` returns to the start.
    fn parse(d: &str, precision: u8) -> Vec<Cmd> {
        let b = d.as_bytes();
        let scale = 10f64.powi(precision as i32);
        let mut i = 0;
        let num = |i: &mut usize| {
            while b[*i] == b' ' {
                *i += 1;
            }
            let begin = *i;
            *i += usize::from(b[*i] == b'-');
            let mut dot = false;
            while *i < b.len() && (b[*i].is_ascii_digit() || (b[*i] == b'.' && !dot)) {
                dot |= b[*i] == b'.';
                *i += 1;
            }
            (d[begin..*i].parse::<f64>().unwrap() * scale).round() as i64
        };
        let pair = |i: &mut usize, from: [i64; 2]| [from[0] + num(i), from[1] + num(i)];
        let (mut cmd, mut cur, mut start) = (b' ', [0i64; 2], [0i64; 2]);
        let mut handle: Option<[i64; 2]> = None;
        let mut out = Vec::new();
        while i < b.len() {
            if b[i].is_ascii_alphabetic() {
                cmd = b[i];
                i += 1;
            }
            let next = match cmd {
                b'M' => ('M', vec![pair(&mut i, [0, 0])]),
                b'm' => ('M', vec![pair(&mut i, cur)]),
                b'l' => ('L', vec![pair(&mut i, cur)]),
                b'h' => ('L', vec![[cur[0] + num(&mut i), cur[1]]]),
                b'v' => ('L', vec![[cur[0], cur[1] + num(&mut i)]]),
                b'c' => (
                    'C',
                    vec![pair(&mut i, cur), pair(&mut i, cur), pair(&mut i, cur)],
                ),
                b's' => {
                    let a = handle.map_or(cur, |h| [2 * cur[0] - h[0], 2 * cur[1] - h[1]]);
                    ('C', vec![a, pair(&mut i, cur), pair(&mut i, cur)])
                }
                b'z' => ('z', vec![]),
                // `M` implies an absolute `L`, which relative output must never rely on.
                other => panic!("unexpected command {}", other as char),
            };
            match next.0 {
                'M' => {
                    start = next.1[0];
                    cmd = if cmd == b'm' { b'l' } else { b'L' };
                }
                'z' => cur = start,
                _ => {}
            }
            cur = next.1.last().copied().unwrap_or(cur);
            handle = (next.0 == 'C').then(|| next.1[1]);
            out.push(next);
        }
        out
    }

    /// The fixed-point geometry `write_subpath` must reproduce, minus zero-length lines and
    /// closing lines that `z` draws.
    fn expected(curves: &[Curve], close: bool, precision: u8) -> Vec<Cmd> {
        let fmt = SvgFmt::new(1.0, precision, false);
        let mut out = Vec::new();
        for c in curves {
            let start = fmt.point(c.start);
            out.push(('M', vec![start]));
            let mut cur = start;
            let mut body = Vec::new();
            for s in &c.segs {
                match *s {
                    Seg::Line(p) if fmt.point(p) == cur => {}
                    Seg::Line(p) => body.push(('L', vec![fmt.point(p)])),
                    Seg::Cubic(a, b, p) => {
                        body.push(('C', vec![fmt.point(a), fmt.point(b), fmt.point(p)]))
                    }
                }
                cur = body.last().map_or(cur, |s: &Cmd| *s.1.last().unwrap());
            }
            while close && body.last().is_some_and(|s| s.0 == 'L' && s.1[0] == start) {
                body.pop();
            }
            out.extend(body);
            if close {
                out.push(('z', vec![]));
            }
        }
        out
    }

    #[test]
    fn packed_paths_use_the_same_rounded_grid_and_view_box() {
        let path = curve(
            [10.125, 20.25],
            &[Seg::Cubic([12.375, 13.875], [18.625, 24.375], [27.125, 15.375]); 16],
        );
        let scene = Scene {
            width: 32,
            height: 32,
            scale: 1.0,
            grid: None,
            background: Some(Paint::Solid([255; 3])),
            layers: vec![Layer {
                paint: Paint::Solid([0; 3]),
                items: vec![Item {
                    subpaths: vec![path],
                    evenodd: false,
                    stroke: None,
                    prim: None,
                }],
            }],
            gradients: vec![],
            palette: vec![],
        };
        let opts = Options {
            preset: Preset::Photo,
            detail: Some(Detail::Ultra),
            precision: 2,
            sizing: Sizing::Width(40.0),
            ..Options::default()
        };
        let svg = scene.to_svg(&opts);
        assert!(svg.contains(r#"viewBox="0 0 40 40""#));
        assert!(svg.contains(r#"<g transform="scale(.01)">"#));
        assert!(svg.contains(r#"width="4000" height="4000""#));
        fn data(svg: &str) -> &str {
            svg.split(" d=\"")
                .nth(1)
                .unwrap()
                .split('"')
                .next()
                .unwrap()
        }
        let plain = scene.serialize(&opts, false);
        assert_eq!(parse(data(&svg), 0), parse(data(&plain), 2));
    }

    #[test]
    fn path_data_round_trips_through_the_svg_grammar() {
        // Fractions, negatives, and repeated values exercise every separator and shorthand.
        let wiggle = |k: usize| {
            let t = k as f32;
            [
                (t * 1.37).sin() * 3.0 + t * 0.5,
                (t * 0.71).cos() * 2.5 - t * 0.25,
            ]
        };
        let mut segs = Vec::new();
        for k in 1..40 {
            let p = wiggle(k);
            segs.push(match k % 5 {
                0 => Seg::Line([p[0], wiggle(k - 1)[1]]),
                1 => Seg::Line([wiggle(k - 1)[0], p[1]]),
                2 => Seg::Line(p),
                _ => {
                    let prev = wiggle(k - 1);
                    let h = match segs.last() {
                        Some(&Seg::Cubic(_, b, e)) => [2.0 * e[0] - b[0], 2.0 * e[1] - b[1]],
                        _ => [prev[0] + 0.5, prev[1] - 0.05],
                    };
                    Seg::Cubic(h, [p[0] - 0.3, p[1] + 0.07], p)
                }
            });
        }
        segs.push(Seg::Line(wiggle(0)));
        let main = curve(wiggle(0), &segs);
        let inner = curve(
            [1.25, -0.5],
            &[
                Seg::Line([1.25, 0.75]),
                Seg::Line([-0.05, 0.75]),
                Seg::Line([1.25, -0.5]),
            ],
        );
        let curves = [main.clone(), inner, main];
        for precision in 0..=4 {
            for close in [true, false] {
                let d = path_data(&curves, close, precision);
                assert_eq!(
                    parse(&d, precision),
                    expected(&curves, close, precision),
                    "{d}"
                );
                if precision == 2 {
                    for shorthand in ['h', 'v', 's', 'm'] {
                        assert!(d.contains(shorthand), "{shorthand} missing from {d}");
                    }
                }
            }
        }
    }

    #[test]
    fn minified_colors_and_positions() {
        let plain = SvgFmt::new(1.0, 2, false);
        let mini = SvgFmt::new(1.0, 2, true);
        assert_eq!(plain.color([0xff, 0xff, 0xff]), "#ffffff");
        assert_eq!(mini.color([0xff, 0xff, 0xff]), "#fff");
        assert_eq!(mini.color([0x33, 0x66, 0xcc]), "#36c");
        assert_eq!(mini.color([0x00, 0x11, 0x22]), "#012");
        assert_eq!(mini.color([0x30, 0x66, 0xcc]), "#3066cc");
        let rect = Primitive::Rect {
            min: [0.0, 0.0],
            max: [4.0, 2.5],
            r: 0.0,
        };
        let mut out = String::new();
        write_primitive(&mut out, rect, "", &plain);
        assert_eq!(out, "<rect x=\"0\" y=\"0\" width=\"4\" height=\"2.5\"/>\n");
        out.clear();
        write_primitive(&mut out, rect, "", &mini);
        assert_eq!(out, "<rect width=\"4\" height=\"2.5\"/>");
        out.clear();
        let moved = Primitive::Rect {
            min: [0.0, 1.0],
            max: [4.0, 2.5],
            r: 0.0,
        };
        write_primitive(&mut out, moved, "", &mini);
        assert_eq!(out, "<rect y=\"1\" width=\"4\" height=\"1.5\"/>");
    }
}
