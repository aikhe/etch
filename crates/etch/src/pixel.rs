//! Pixel-art tracing: native grid detection, a palette, and one compound path of axis-aligned
//! edges per color. Clean art is exact: nothing is smoothed, merged or dropped. Lossy art has its
//! grid recovered from the spacing of its edges, then a light denoise and a smaller palette.

use std::cmp::{Ordering, Reverse};
use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;
use std::ops::Range;

use crate::color::{LumaChroma, to_luma_chroma};
use crate::curves::{Curve, Seg};
use crate::options::{Background, Colors, Detail, Layout, Options, Params, Preset, Seam};
use crate::par;
use crate::preprocess::{self, Raster};
use crate::quantize::{self, Deblended};
use crate::svg::{Item, Layer, Paint, Scene};
use crate::{Image, Stats, Timer};

/// A transparent pixel in packed `0xAARRGGBB` format (`alpha == 0`). Every visible pixel has
/// `alpha >= 1`, so its packed value is non-zero.
const TRANSPARENT: u32 = 0;

/// A transparent cell in palette-label arrays.
const NO_LABEL: u32 = u32::MAX;

/// Images with more colors than this are lossy or not pixel art, and always quantize.
const MAX_EXACT_COLORS: usize = 65_535;

/// Art with up to this many colors is taken as it is, without looking for a lossy grid.
const CLEAN_COLORS: usize = 256;

/// Lossy grids need this many pixels per side, and cells no larger than `MAX_LOSSY_CELL`.
const MIN_LOSSY_SIDE: usize = 32;
const MAX_LOSSY_CELL: f64 = 32.0;

/// Beyond these, stacking would revisit the image too many times and cutouts are traced instead.
const MAX_STACKED_LAYERS: usize = 512;
const MAX_STACKED_AREA: u64 = 16_000_000;

/// Traces `image` on its native pixel grid.
pub fn build(image: &Image, options: &Options, mut timer: Timer) -> (Scene, Stats, Timer) {
    let (w, h) = (image.width as usize, image.height as usize);
    let pixels: Vec<u32> = image.rgba.chunks_exact(4).map(pack).collect();
    let Grid {
        w,
        h,
        mut cells,
        scale,
        exact,
        lossy,
        bounds,
    } = Grid::find(pixels, w, h, options.pixel_size);
    let work_size = (w as u32, h as u32);
    // Exact grids scale uniformly in `to_svg`; tracked grids write source pixels directly;
    // uniform fractional grids write cell units with `Scene.grid` set.
    let axis = match bounds {
        Some([bx, by]) => AxisMap::Tracked { x: bx, y: by },
        None => AxisMap::Uniform {
            scale: if exact { scale as usize } else { 1 },
        },
    };
    timer.lap("grid");

    let mut art = Indexed::new(w, h, &cells);
    // Exact integer upscales are already lossless; `pixel_size = 1` opts out of cleanup too.
    let clean_locked = (exact && scale > 1.0 && !lossy) || options.pixel_size == Some(1.0);
    let cleanup = (lossy
        || (!clean_locked && looks_lossy(&cells, w, art.palette.len(), art.rare_colors())))
    .then(|| Cleanup::new(options.detail.unwrap_or_default()));
    let fixed = matches!(&options.colors, Some(Colors::Fixed(p)) if !p.is_empty());
    if let Some(sigma) = cleanup.and_then(|c| c.denoise).filter(|_| !fixed) {
        denoise(&mut cells, w, h, sigma);
        art = Indexed::new(w, h, &cells);
    }
    drop(cells);
    art.reduce(options, cleanup);
    let border = art.border_label();
    let mut backdrop = None;
    match options.background {
        Background::Fill => {
            // A full-canvas backdrop would bleed through semi-transparent cells.
            if let Some(label) = border
                && art.palette[label as usize][3] == 255
                && !art.has_semi_transparent()
            {
                backdrop = Some(label);
            }
        }
        Background::Remove => {
            if let Some(label) = border {
                art.clear_from_border(label);
            }
        }
        Background::Keep => {}
    }
    timer.lap("palette");

    let (ranks, paints) = art.ranks(backdrop);
    // Release the raw label grid before tracing per-color windows.
    let palette_rgba = art.palette;
    let stacked = match options.layout {
        Layout::Stacked => stack(&ranks, paints.len(), &axis, options),
        Layout::Cutouts => None,
    };
    let outlines = stacked.unwrap_or_else(|| cut_out(&ranks, paints.len(), &axis));
    let stats = Stats {
        preset: Preset::Pixel,
        work_size,
        colors: palette_rgba.len(),
        regions: outlines.iter().map(|o| o.outers).sum(),
        chains: outlines.iter().map(|o| o.loops.len()).sum(),
        ..Stats::default()
    };
    let mut seen_rgb = HashSet::with_capacity(palette_rgba.len());
    let palette: Vec<[u8; 3]> = palette_rgba
        .iter()
        .map(|&[r, g, b, _]| [r, g, b])
        .filter(|rgb| seen_rgb.insert(*rgb))
        .collect();
    let tracked = matches!(axis, AxisMap::Tracked { .. });
    let scene = Scene {
        width: image.width,
        height: image.height,
        scale: if tracked { 1.0 } else { scale as f32 },
        grid: (!exact && !tracked).then_some(work_size),
        background: backdrop.map(|l| paint_of(palette_rgba[l as usize])),
        layers: paints
            .into_iter()
            .zip(outlines)
            .map(|(color, outline)| outline.into_layer(color))
            .collect(),
        gradients: Vec::new(),
        palette,
    };
    timer.lap("trace");
    (scene, stats, timer)
}

fn paint_of([r, g, b, a]: [u8; 4]) -> Paint {
    if a == 255 {
        Paint::Solid([r, g, b])
    } else {
        Paint::Rgba([r, g, b, a])
    }
}

/// Palette size, merge distance and denoise strength for lossy art.
#[derive(Clone, Copy)]
struct Cleanup {
    colors: usize,
    merge_de: f32,
    /// Range sigma of the bilateral filter.
    denoise: Option<f32>,
}

impl Cleanup {
    fn new(detail: Detail) -> Self {
        let (colors, merge_de, denoise) = match detail {
            Detail::Low => (16, 0.030, Some(20.0)),
            Detail::Normal => (48, 0.018, Some(14.0)),
            Detail::High => (96, 0.010, None),
            Detail::Ultra => (256, 0.0, None),
        };
        Self {
            colors,
            merge_de,
            denoise,
        }
    }
}

/// `0xAARRGGBB`, or `TRANSPARENT` (`0`) when `alpha == 0`, whose hidden color is meaningless.
fn pack(px: &[u8]) -> u32 {
    if px[3] == 0 {
        TRANSPARENT
    } else {
        u32::from_be_bytes([px[3], px[0], px[1], px[2]])
    }
}

/// Largest channel difference across alpha and RGB, or the visible pixel's alpha against a
/// transparent neighbor.
fn channel_gap(a: u32, b: u32) -> u8 {
    match (a, b) {
        _ if a == b => 0,
        (TRANSPARENT, x) | (x, TRANSPARENT) => (x >> 24) as u8,
        _ => {
            let (a, b) = (a.to_be_bytes(), b.to_be_bytes());
            (0..4).map(|k| a[k].abs_diff(b[k])).max().unwrap_or(0)
        }
    }
}

/// Distinct visible colors, counted up to `limit`.
fn count_colors(pixels: &[u32], limit: usize) -> usize {
    let mut seen = HashSet::new();
    let mut last = TRANSPARENT;
    for &p in pixels {
        if p != last && p != TRANSPARENT && seen.insert(p) && seen.len() == limit {
            break;
        }
        last = p;
    }
    seen.len()
}

/// Counts distinct visible colors (up to `MAX_EXACT_COLORS + 1`) and how many appear at most 3
/// times. Used when a full `Indexed` table has not been built yet.
fn color_profile(pixels: &[u32]) -> (usize, usize) {
    let mut counts: HashMap<u32, u8> = HashMap::new();
    for &p in pixels {
        if p == TRANSPARENT {
            continue;
        }
        let len = counts.len();
        let entry = counts.entry(p).or_insert(0);
        *entry = entry.saturating_add(1);
        if len >= MAX_EXACT_COLORS && *entry == 1 {
            return (MAX_EXACT_COLORS + 1, 0);
        }
    }
    let rare = counts.values().filter(|&&c| c <= 3).count();
    (counts.len(), rare)
}

/// Whether the `colors` distinct colors of `cells` come from compression or resampling: there
/// are far too many, and neighbors often differ by a few levels. `rare_colors` counts distinct
/// colors appearing at most 3 times (catching near-monochrome JPEGs whose unique-color ratio
/// stays below 5%).
fn looks_lossy(cells: &[u32], w: usize, colors: usize, rare_colors: usize) -> bool {
    if colors > MAX_EXACT_COLORS {
        return true;
    }
    if colors <= 512 {
        return false;
    }
    let visible = cells.iter().filter(|&&c| c != TRANSPARENT).count();
    let high_density = colors as f64 > 0.05 * visible as f64;
    let many_rare = rare_colors * 2 >= colors;
    if !high_density && !many_rare {
        return false;
    }
    let across = cells.chunks_exact(w).flat_map(|row| row.windows(2));
    let pairs = across
        .map(|p| (p[0], p[1]))
        .chain(cells.iter().copied().zip(cells[w..].iter().copied()))
        .filter(|&(a, b)| a != TRANSPARENT && b != TRANSPARENT);
    let (mut total, mut nonzero, mut tiny) = (0usize, 0usize, 0usize);
    for (a, b) in pairs {
        total += 1;
        let gap = channel_gap(a, b);
        if gap > 0 {
            nonzero += 1;
            tiny += usize::from(gap <= 5);
        }
    }
    if total == 0 {
        return false;
    }
    (high_density && tiny as f64 >= 0.2 * total as f64)
        || (many_rare
            && tiny as f64 >= 0.05 * total as f64
            && nonzero > 0
            && tiny as f64 >= 0.4 * nonzero as f64)
}

/// Smooths compression noise between similar cells. Alpha stays untouched.
fn denoise(cells: &mut [u32], w: usize, h: usize, sigma_r: f32) {
    let channels = |c: u32| {
        let [_, r, g, b] = c.to_be_bytes();
        [r, g, b]
    };
    let mut raster = Raster {
        width: w,
        height: h,
        rgb: cells.iter().map(|&c| channels(c)).collect(),
        opaque: cells.iter().map(|&c| c != TRANSPARENT).collect(),
    };
    preprocess::bilateral(&mut raster, 1.0, sigma_r);
    for (cell, [r, g, b]) in cells.iter_mut().zip(raster.rgb) {
        if *cell != TRANSPARENT {
            let a = (*cell >> 24) as u8;
            *cell = u32::from_be_bytes([a, r, g, b]);
        }
    }
}

/// The native grid of an image, one packed color per cell.
struct Grid {
    w: usize,
    h: usize,
    cells: Vec<u32>,
    /// Source pixels per cell, horizontally.
    scale: f64,
    /// Cells are whole squares of `scale` source pixels that cover the image.
    exact: bool,
    /// The source is known to be lossy, however clean the cells look.
    lossy: bool,
    /// Exact source-pixel boundaries `[bx, by]` when a lossy grid drifts non-uniformly across
    /// the image, so shapes land on their exact source pixels with no uniform-grid shift.
    bounds: Option<[Vec<usize>; 2]>,
}

impl Grid {
    /// Uses `pixel_size` when it is valid, or else the exact integer grid, the recovered lossy
    /// grid, or the pixels themselves.
    fn find(pixels: Vec<u32>, w: usize, h: usize, pixel_size: Option<f32>) -> Self {
        if let Some(size) = pixel_size.filter(|s| s.is_finite() && *s >= 1.0) {
            return Self::sized(pixels, w, h, size);
        }
        let scale = detect_grid_scale(&pixels, w, h);
        if scale > 1 {
            let rows = pixels.chunks_exact(w).step_by(scale);
            return Self {
                w: w / scale,
                h: h / scale,
                cells: rows
                    .flat_map(|row| row.iter().step_by(scale).copied())
                    .collect(),
                scale: scale as f64,
                exact: true,
                lossy: false,
                bounds: None,
            };
        }
        let noisy =
            w.min(h) >= MIN_LOSSY_SIDE && count_colors(&pixels, CLEAN_COLORS + 1) > CLEAN_COLORS;
        if let Some(([x, y], [across, down])) = noisy
            .then(|| detect_lossy_grid_with_profiles(&pixels, w, h))
            .flatten()
        {
            let (uniform, uniform_report) = Self::resampled(&pixels, w, h, x, y);
            // Try 1D Viterbi boundary tracking whenever uniform cores show any non-trivial
            // mismatch (even if FFT snapped to a whole divisor on a partially drifting grid).
            if uniform_report.over16 > 0 || !uniform_report.is_flat_enough() {
                let bx = track_boundaries(&across, x.period);
                let by = track_boundaries(&down, y.period);
                let drifting = nonlinear_drift(&bx) > 1.0 || nonlinear_drift(&by) > 1.0;
                let (tracked, tracked_report) = Self::resampled_bounds(&pixels, w, bx, by, true);
                let use_tracked = tracked_report.is_flat_enough()
                    && (!uniform_report.is_flat_enough()
                        || (drifting
                            && tracked_report.mean_gap() < 0.88 * uniform_report.mean_gap()));
                if use_tracked {
                    return Self {
                        lossy: true,
                        ..tracked
                    };
                }
            }
            // Reject false periodic grids (such as outlined tilesets) whose cells aren't flat.
            if uniform_report.is_flat_enough() {
                return Self {
                    lossy: true,
                    ..uniform
                };
            }
        }
        Self::native(pixels, w, h)
    }

    /// Every pixel is a cell.
    fn native(cells: Vec<u32>, w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            cells,
            scale: 1.0,
            exact: true,
            lossy: false,
            bounds: None,
        }
    }

    /// Cells of `size` source pixels from the top-left corner, stretched slightly where the image
    /// is not a whole number of them.
    fn sized(pixels: Vec<u32>, w: usize, h: usize, size: f32) -> Self {
        if size == 1.0 {
            return Self::native(pixels, w, h);
        }
        let size = (size as f64).min(w.max(h) as f64);
        let pitch = |side: usize| Pitch {
            period: side as f64 / (side as f64 / size).round().max(1.0),
            phase: 0.0,
        };
        let (grid, report) = Self::resampled(&pixels, w, h, pitch(w), pitch(h));
        let (colors, rare) = color_profile(&pixels);
        let non_uniform = if report.total > 0 {
            report.nonzero * 20 > report.total
        } else {
            detect_grid_scale(&pixels, w, h) == 1
        };
        let lossy = looks_lossy(&pixels, w, colors, rare) || (colors > CLEAN_COLORS && non_uniform);
        Self { lossy, ..grid }
    }

    /// Samples the inner core of every uniform-pitch cell.
    fn resampled(pixels: &[u32], w: usize, h: usize, x: Pitch, y: Pitch) -> (Self, CoreReport) {
        let (columns, rows) = (x.cores(w), y.cores(h));
        let (gw, gh) = (columns.len(), rows.len());
        let (cells, report) = sample_cores(pixels, w, &columns, &rows);
        let exact = is_exact_whole(w, h, x, y);
        (
            Self {
                w: gw,
                h: gh,
                cells,
                scale: w as f64 / gw as f64,
                exact,
                lossy: false,
                bounds: None,
            },
            report,
        )
    }

    /// Samples the inner core of every Viterbi-tracked cell interval `[bx[i]..bx[i+1]] ×
    /// [by[j]..by[j+1]]`. When `keep_bounds` is set, the exact intervals are kept so traced
    /// paths land on their exact source pixel boundaries.
    fn resampled_bounds(
        pixels: &[u32],
        w: usize,
        bx: Vec<usize>,
        by: Vec<usize>,
        keep_bounds: bool,
    ) -> (Self, CoreReport) {
        let cores = |b: &[usize]| -> Vec<Range<usize>> {
            b.windows(2)
                .map(|pair| {
                    let (a, z) = (pair[0], pair[1]);
                    let len = z - a;
                    let pad = (len / 5).max(usize::from(len >= 3));
                    (a + pad)..(z - pad)
                })
                .collect()
        };
        let (columns, rows) = (cores(&bx), cores(&by));
        let (gw, gh) = (columns.len(), rows.len());
        let (cells, report) = sample_cores(pixels, w, &columns, &rows);
        (
            Self {
                w: gw,
                h: gh,
                cells,
                scale: w as f64 / gw as f64,
                exact: false,
                lossy: false,
                bounds: keep_bounds.then_some([bx, by]),
            },
            report,
        )
    }
}

fn is_exact_whole(w: usize, h: usize, x: Pitch, y: Pitch) -> bool {
    x == y
        && x.phase == 0.0
        && x.period.fract() == 0.0
        && x.period >= 1.0
        && w.is_multiple_of(x.period as usize)
        && h.is_multiple_of(x.period as usize)
}

/// Samples the inner core of every cell, which compression and blur reach least. Each is the
/// visible pixel nearest the per-channel `[a, r, g, b]` median (so no fake colors are invented),
/// or transparent when most of its pixels are.
fn sample_cores(
    pixels: &[u32],
    w: usize,
    columns: &[Range<usize>],
    rows: &[Range<usize>],
) -> (Vec<u32>, CoreReport) {
    let (gw, gh) = (columns.len(), rows.len());
    let built: Vec<(Vec<u32>, CoreReport)> = par::map_range(gh, |j| {
        let mut row = vec![TRANSPARENT; gw];
        let mut channels = [const { Vec::new() }; 4];
        let mut samples = Vec::new();
        let mut report = CoreReport::default();
        for (cell, column) in row.iter_mut().zip(columns) {
            channels.iter_mut().for_each(Vec::clear);
            samples.clear();
            for y in rows[j].clone() {
                for &p in &pixels[y * w + column.start..y * w + column.end] {
                    if p != TRANSPARENT {
                        let argb = p.to_be_bytes();
                        for k in 0..4 {
                            channels[k].push(argb[k]);
                        }
                        samples.push((p, argb));
                    }
                }
            }
            let area = column.len() * rows[j].len();
            let visible = samples.len();
            if visible > 0 && 2 * visible >= area {
                let med = channels
                    .each_mut()
                    .map(|c| *c.select_nth_unstable(visible / 2).1);
                let &(chosen, _) = samples
                    .iter()
                    .min_by_key(|&&(_, argb)| {
                        (0..4)
                            .map(|k| (argb[k] as i32 - med[k] as i32).pow(2))
                            .sum::<i32>()
                    })
                    .expect("visible > 0");
                *cell = chosen;
            }
            if area > 1 && visible > 0 {
                let chosen = *cell;
                for &(p, _) in &samples {
                    report.total += 1;
                    if chosen == TRANSPARENT {
                        report.record((p >> 24) as u8);
                    } else if p != chosen {
                        report.record(channel_gap(p, chosen));
                    }
                }
                let transparent = (area - visible) as u64;
                report.total += transparent;
                if chosen != TRANSPARENT {
                    let gap = (chosen >> 24) as u8;
                    report.nonzero += transparent;
                    if gap > 16 {
                        report.over16 += transparent;
                    }
                    if gap > 32 {
                        report.over32 += transparent;
                    }
                    report.sum_gap += transparent * u64::from(gap);
                }
            }
        }
        (row, report)
    });
    let mut cells = Vec::with_capacity(gw * gh);
    let mut report = CoreReport::default();
    for (row, r) in built {
        cells.extend(row);
        report.total += r.total;
        report.nonzero += r.nonzero;
        report.over16 += r.over16;
        report.over32 += r.over32;
        report.sum_gap += r.sum_gap;
    }
    (cells, report)
}

/// How closely multi-pixel cell cores match their sampled color (excluding all-transparent cores).
#[derive(Clone, Copy, Default)]
struct CoreReport {
    total: u64,
    nonzero: u64,
    over16: u64,
    over32: u64,
    sum_gap: u64,
}

impl CoreReport {
    fn record(&mut self, gap: u8) {
        self.nonzero += 1;
        self.over16 += u64::from(gap > 16);
        self.over32 += u64::from(gap > 32);
        self.sum_gap += u64::from(gap);
    }

    fn mean_gap(self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.sum_gap as f64 / self.total as f64
        }
    }

    fn is_flat_enough(self) -> bool {
        self.total == 0
            || (self.over16 * 100 <= self.total * 28
                && self.over32 * 100 <= self.total * 8
                && self.sum_gap <= self.total * 15)
    }
}

/// Cell size along one axis and the position of the first boundary, in source pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pitch {
    period: f64,
    phase: f64,
}

impl Pitch {
    /// The middle 60% of every cell at least half inside an axis of `len` pixels.
    fn cores(self, len: usize) -> Vec<Range<usize>> {
        let Self { period, phase } = self;
        let first = (-0.5 - phase / period).ceil() as i64;
        let last = ((len as f64 - phase) / period - 0.5).floor() as i64;
        let reach = (0.3 * period).max(0.5);
        (first..=last.max(first))
            .map(|k| {
                let center = phase + (k as f64 + 0.5) * period;
                // Pixels whose centers lie in the core, and always at least one.
                let from = (center - reach - 0.5).ceil().max(0.0) as usize;
                let from = from.min(len - 1);
                let to = (center + reach - 0.5).floor().max(0.0) as usize + 1;
                from..to.clamp(from + 1, len)
            })
            .collect()
    }

    /// Distance from `boundary` to the nearest grid line, and the index of that line.
    fn nearest(self, boundary: f64) -> (f64, i64) {
        let line = ((boundary - self.phase) / self.period).round();
        let distance = (boundary - self.phase - line * self.period).abs();
        (distance, line as i64)
    }

    /// Whether a distance to the nearest grid line puts a boundary on it (`Some(true)`), well
    /// inside a cell (`Some(false)`), or too close to tell.
    fn side(self, distance: f64) -> Option<bool> {
        if distance <= 0.55 {
            Some(true)
        } else {
            (distance > (0.35 * self.period).min(0.95)).then_some(false)
        }
    }
}

/// The dominant edge spacing along one axis.
#[derive(Clone, Copy, Debug)]
struct AxisPeak {
    pitch: Pitch,
    /// Peak magnitude over the median one.
    snr: f64,
    /// Mean edge strength on grid lines over that inside cells.
    contrast: f64,
}

/// Finds the grid of upscaled art that compression, blur or a fractional resize left without
/// exact blocks, along with the edge profiles used to track wandering boundaries. `None` unless
/// both axes show clear, evenly spaced edges of similar pitch.
fn detect_lossy_grid_with_profiles(
    pixels: &[u32],
    w: usize,
    h: usize,
) -> Option<([Pitch; 2], [Vec<f64>; 2])> {
    let [across, down] = edge_profiles(pixels, w, h);
    let (x, y) = (find_peak(&across)?, find_peak(&down)?);
    let (px, py) = (x.pitch.period, y.pitch.period);
    let clear = x.snr.min(y.snr) >= 10.0
        && x.contrast.min(y.contrast) >= 1.35
        && x.contrast.max(y.contrast) >= 2.0;
    let square = px.max(py) <= 1.25 * px.min(py);
    (clear && square).then(|| {
        let pitches = [snap_pitch(&across, x.pitch), snap_pitch(&down, y.pitch)];
        (pitches, [across, down])
    })
}

#[cfg(test)]
fn detect_lossy_grid(pixels: &[u32], w: usize, h: usize) -> Option<[Pitch; 2]> {
    detect_lossy_grid_with_profiles(pixels, w, h).map(|(p, _)| p)
}

/// Mean edge strength at every boundary between columns, then between rows. Entry `i` is the
/// boundary at coordinate `i + 1`. A floor drops compression noise and block seams.
fn edge_profiles(pixels: &[u32], w: usize, h: usize) -> [Vec<f64>; 2] {
    let edge = |a: u32, b: u32| u64::from(channel_gap(a, b).saturating_sub(8));
    let mut across = vec![0u64; w - 1];
    for row in pixels.chunks_exact(w) {
        for (sum, pair) in across.iter_mut().zip(row.windows(2)) {
            *sum += edge(pair[0], pair[1]);
        }
    }
    let down = pixels
        .chunks_exact(w)
        .zip(pixels.chunks_exact(w).skip(1))
        .map(|(above, below)| above.iter().zip(below).map(|(&a, &b)| edge(a, b)).sum())
        .collect();
    let mean = |sums: Vec<u64>, n: usize| sums.into_iter().map(|s| s as f64 / n as f64).collect();
    [mean(across, h), mean(down, w)]
}

/// Boundary coordinates of an edge profile with their edge strengths.
fn boundaries(profile: &[f64]) -> impl Iterator<Item = (f64, f64)> {
    (1..)
        .map(|c: u32| f64::from(c))
        .zip(profile.iter().copied())
}

fn find_peak(profile: &[f64]) -> Option<AxisPeak> {
    let n = profile.len() as f64;
    if profile.iter().copied().fold(0.0, f64::max) < 1e-3 {
        return None;
    }
    let mean = profile.iter().sum::<f64>() / n;
    let centered: Vec<f64> = profile.iter().map(|v| v - mean).collect();
    let max_period = (n / 16.0).clamp(3.0, MAX_LOSSY_CELL);
    let m = (4 * profile.len()).next_power_of_two();
    // Every period from just above 2, whose bin the Nyquist check below covers.
    let lo = (m as f64 / max_period).ceil().max(2.0) as usize;
    let hi = ((m as f64 / 2.05) as usize).min(m / 2 - 1);

    // Check both unwindowed (2× narrower mainlobe, avoids suppressing top/bottom edges) and
    // Hann-windowed (less endpoint leakage on short signals) spectra, taking the stronger align.
    let spectral_peak = |windowed: bool| -> Option<(AxisPeak, f64)> {
        let mut wave = vec![(0.0, 0.0); m];
        for (i, (out, &v)) in wave.iter_mut().zip(&centered).enumerate() {
            let w = if windowed {
                0.5 * (1.0 - (TAU * i as f64 / (n - 1.0)).cos())
            } else {
                1.0
            };
            out.0 = v * w;
        }
        fft(&mut wave);
        let magnitude: Vec<f64> = wave[..=m / 2].iter().map(|c| c.0.hypot(c.1)).collect();
        let top = (lo..=hi).max_by(|&a, &b| magnitude[a].total_cmp(&magnitude[b]))?;
        let mut sorted = magnitude[lo..=hi].to_vec();
        let middle = sorted.len() / 2;
        let noise = *sorted.select_nth_unstable_by(middle, f64::total_cmp).1 + 1e-12;
        let [left, peak, right] = [top - 1, top, top + 1].map(|k| magnitude[k]);
        let bend = left - 2.0 * peak + right;
        let offset = if bend < 0.0 {
            (0.5 * (left - right) / bend).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let frequency = refine(&centered, (top as f64 + offset) / m as f64);
        let aligned = align(profile, 1.0 / frequency, peak / noise)?;
        Some((aligned, magnitude[m / 2] / noise))
    };

    let (spaced, nyquist_snr) = match (spectral_peak(false), spectral_peak(true)) {
        (Some((u, un)), Some((h, hn))) => {
            // Keep each spectrum paired with its own Nyquist SNR; break contrast ties by SNR.
            if u.contrast > h.contrast + 1e-6
                || ((u.contrast - h.contrast).abs() <= 1e-6 && u.snr >= h.snr)
            {
                (Some(u), un)
            } else {
                (Some(h), hn)
            }
        }
        (Some((u, un)), None) => (Some(u), un),
        (None, Some((h, hn))) => (Some(h), hn),
        (None, None) => (None, 0.0),
    };
    let doubled = find_doubled(profile, nyquist_snr);
    let found = match (spaced, doubled) {
        (Some(s), Some(d)) if s.snr >= d.snr.max(10.0) && s.contrast >= 1.5 => s,
        (_, Some(d)) => d,
        (s, None) => s?,
    };
    // Allow harmonic promotion past the search cap so large cells (e.g. 40 px) are not split.
    let promote_max = (n / 8.0).max(max_period);
    Some(fundamental(profile, found, promote_max))
}

/// 1D dynamic-programming grid tracker: finds monotonically increasing boundaries
/// `0 = b_0 < b_1 < ... < b_K = len` locked to the strongest peaks of `profile`, keeping every
/// step close to `period` and avoiding sliver border cells under half a cell wide.
fn track_boundaries(profile: &[f64], period: f64) -> Vec<usize> {
    let n = profile.len() + 1;
    let mut sorted = profile.to_vec();
    let p90_idx = (sorted.len() * 9 / 10).min(sorted.len().saturating_sub(1));
    let scale = if sorted.is_empty() {
        1.0
    } else {
        (*sorted.select_nth_unstable_by(p90_idx, f64::total_cmp).1).max(1e-6)
    };
    let pnorm: Vec<f64> = profile.iter().map(|&v| v / scale).collect();

    let floor_p = period.floor() as usize;
    let ceil_p = period.ceil() as usize;
    // Allow ±1 px jitter around [floor(p), ceil(p)] for cells >= 3 px, and only [2, 3] below that.
    let d_min = if period >= 3.0 {
        floor_p.saturating_sub(1).max(2)
    } else {
        floor_p.max(1)
    };
    let d_max = if period >= 3.0 {
        (ceil_p + 1).min(n)
    } else {
        ceil_p.min(n)
    };
    // Require partial first/last cells to be at least half a cell wide (matching `Pitch::cores`).
    let min_edge = (0.5 * period).round().max(1.0) as usize;
    let max_edge = (ceil_p + usize::from(period >= 3.0)).min(n.saturating_sub(1));
    // Soft enough that a ±1 px step onto a real edge peak (pnorm ~ 1.0) beats an empty interior
    // pixel (pnorm ~ 0.0), while still rejecting ±2 px jumps.
    const PENALTY: f64 = 0.45;

    let mut dp = vec![f64::NEG_INFINITY; n + 1];
    let mut prev = vec![usize::MAX; n + 1];
    dp[0] = 0.0;
    for b in min_edge..=max_edge {
        dp[b] = pnorm[b - 1];
        prev[b] = 0;
    }
    for b in 1..n {
        let mut best_s = dp[b];
        let mut best_p = prev[b];
        let e = pnorm[b - 1];
        for d in d_min..=d_max {
            let Some(a) = b.checked_sub(d) else {
                break;
            };
            if !dp[a].is_finite() {
                continue;
            }
            let diff = d as f64 - period;
            let s = dp[a] + e - PENALTY * diff * diff;
            if s > best_s {
                best_s = s;
                best_p = a;
            }
        }
        dp[b] = best_s;
        prev[b] = best_p;
    }
    let last_lo = n.saturating_sub(max_edge).max(1);
    let last_hi = n.saturating_sub(min_edge).max(last_lo);
    let best_last = (last_lo..=last_hi)
        .filter(|&b| b < n && dp[b].is_finite())
        .max_by(|&a, &b| dp[a].total_cmp(&dp[b]));
    let Some(mut cur) = best_last else {
        return vec![0, n];
    };
    let mut bounds = vec![n];
    while cur > 0 && cur < n {
        bounds.push(cur);
        cur = prev[cur];
    }
    bounds.push(0);
    bounds.reverse();
    bounds
}

/// Half the peak-to-peak deviation of `bounds` from the best constant-phase uniform grid.
/// A uniform fractional resize (even with a constant phase shift) stays around `<= 0.6 px`;
/// AI-generated or warped pixel art drifts by `> 1.25 px`.
fn nonlinear_drift(bounds: &[usize]) -> f64 {
    let cells = bounds.len().saturating_sub(1);
    if cells <= 2 {
        return 0.0;
    }
    let len = *bounds.last().unwrap_or(&0) as f64;
    let step = len / cells as f64;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for (k, &b) in bounds.iter().enumerate().take(cells).skip(1) {
        let r = b as f64 - k as f64 * step;
        lo = lo.min(r);
        hi = hi.max(r);
    }
    0.5 * (hi - lo)
}

/// In-place radix-2 Fourier transform of `(re, im)` pairs. The length must be a power of two.
fn fft(a: &mut [(f64, f64)]) {
    let n = a.len();
    let shift = usize::BITS - n.trailing_zeros();
    for i in 1..n {
        let j = i.reverse_bits() >> shift;
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let twiddles: Vec<(f64, f64)> = (0..half)
            .map(|k| {
                let (sin, cos) = (-TAU * k as f64 / len as f64).sin_cos();
                (cos, sin)
            })
            .collect();
        for block in a.chunks_exact_mut(len) {
            let (even, odd) = block.split_at_mut(half);
            for ((e, o), &(cos, sin)) in even.iter_mut().zip(odd).zip(&twiddles) {
                let turned = (o.0 * cos - o.1 * sin, o.0 * sin + o.1 * cos);
                *o = (e.0 - turned.0, e.1 - turned.1);
                *e = (e.0 + turned.0, e.1 + turned.1);
            }
        }
        len *= 2;
    }
}

/// The strongest frequency of `signal` near `frequency`, searched without a window on two
/// successively finer combs.
fn refine(signal: &[f64], frequency: f64) -> f64 {
    let power = |f: f64| {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, v) in signal.iter().enumerate() {
            let (sin, cos) = (TAU * f * i as f64).sin_cos();
            re += v * cos;
            im += v * sin;
        }
        re * re + im * im
    };
    let reach = 1.0 / signal.len() as f64;
    [reach, reach / 12.0]
        .into_iter()
        .fold(frequency, |around, reach| {
            (-12..=12)
                .map(|k| around + reach * f64::from(k) / 12.0)
                .map(|f| (f, power(f)))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map_or(around, |(f, _)| f)
        })
}

/// The phase that puts the strongest edges on grid lines `period` apart.
fn align(profile: &[f64], period: f64, snr: f64) -> Option<AxisPeak> {
    const PHASES: u32 = 45;
    (0..PHASES)
        .filter_map(|k| {
            let pitch = Pitch {
                period,
                phase: period * f64::from(k) / f64::from(PHASES),
            };
            Some(AxisPeak {
                pitch,
                snr,
                contrast: contrast(profile, pitch)?,
            })
        })
        .max_by(|a, b| a.contrast.total_cmp(&b.contrast))
}

/// Mean edge strength on grid lines over that inside cells, when there are boundaries in both.
fn contrast(profile: &[f64], pitch: Pitch) -> Option<f64> {
    // Sum and count inside cells, then on lines.
    let mut sides = [(0.0, 0u32); 2];
    for (c, v) in boundaries(profile) {
        if let Some(on) = pitch.side(pitch.nearest(c).0) {
            let side = &mut sides[usize::from(on)];
            *side = (side.0 + v, side.1 + 1);
        }
    }
    let [off, on] = sides;
    (off.1 > 0 && on.1 > 0).then(|| on.0 / f64::from(on.1) / (off.0 / f64::from(off.1) + 1e-9))
}

/// Art upscaled by two, whose period sits at the Nyquist limit: every other boundary is empty.
fn find_doubled(profile: &[f64], snr: f64) -> Option<AxisPeak> {
    let mean = |skip: usize| {
        let half = profile.iter().skip(skip).step_by(2);
        half.clone().sum::<f64>() / half.len().max(1) as f64
    };
    // Entry 0 is the boundary at coordinate 1.
    let (odd, even) = (mean(0), mean(1));
    let contrast = odd.max(even) / (odd.min(even) + 1e-9);
    let pitch = Pitch {
        period: 2.0,
        phase: if even >= odd { 0.0 } else { 1.0 },
    };
    (contrast >= 2.5).then_some(AxisPeak {
        pitch,
        snr,
        contrast,
    })
}

/// Sharp edges are about as strong at multiples of their true frequency, so the peak may split
/// each cell into equal parts. Moves to the longest period that leaves only empty grid lines out.
fn fundamental(profile: &[f64], peak: AxisPeak, max_period: f64) -> AxisPeak {
    let pitch = peak.pitch;
    let parts = (max_period / pitch.period) as i64;
    let longer = (2..=parts).rev().find_map(|parts| {
        let mut lines = vec![(0.0, 0u32); parts as usize];
        let mut off = Vec::new();
        for (c, v) in boundaries(profile) {
            let (distance, line) = pitch.nearest(c);
            match pitch.side(distance) {
                Some(true) => {
                    let sum = &mut lines[line.rem_euclid(parts) as usize];
                    *sum = (sum.0 + v, sum.1 + 1);
                }
                Some(false) => off.push(v),
                None => continue,
            }
        }
        let mean = |(sum, count): (f64, u32)| sum / f64::from(count.max(1));
        let best = (0..lines.len()).max_by(|&a, &b| mean(lines[a]).total_cmp(&mean(lines[b])))?;
        let strongest = mean(lines.swap_remove(best));
        let rest = mean(
            lines
                .into_iter()
                .fold((0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1)),
        );
        // Compare skipped lines against the quietest quarter of interior positions so blur does not
        // inflate the baseline and hide real single-cell detail.
        let quiet = if off.is_empty() {
            0.0
        } else {
            let q = off.len() / 2;
            *off.select_nth_unstable_by(q, f64::total_cmp).1
        };
        (rest <= 1.25 * quiet + 0.05 && strongest >= 3.0 * rest)
            .then_some(pitch.period * parts as f64)
    });
    longer
        .and_then(|period| align(profile, period, peak.snr))
        .unwrap_or(peak)
}

/// Snaps a pitch to whole pixels when that divides the axis and strays less than half a pixel
/// along it. The strongest of the whole phases wins.
fn snap_pitch(profile: &[f64], pitch: Pitch) -> Pitch {
    let len = profile.len() + 1;
    let whole = pitch.period.round();
    let size = whole as usize;
    let tolerance = (0.5 * whole / len as f64).max(0.01);
    if size < 2 || !len.is_multiple_of(size) || (pitch.period - whole).abs() > tolerance {
        return pitch;
    }
    let strength = |phase: usize| {
        let first = if phase == 0 { size } else { phase };
        let lines = profile[first - 1..].iter().step_by(size);
        lines.clone().sum::<f64>() / lines.len() as f64
    };
    let phase = (0..size)
        .max_by(|&a, &b| strength(a).total_cmp(&strength(b)))
        .unwrap_or(0);
    Pitch {
        period: whole,
        phase: phase as f64,
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The largest `scale` for which every aligned `scale × scale` block is one flat value. A block
/// grid is valid exactly when every color change lies on it.
fn detect_grid_scale(pixels: &[u32], w: usize, h: usize) -> usize {
    let mut scale = gcd(w, h);
    let mut above: Option<&[u32]> = None;
    for (y, row) in pixels.chunks_exact(w).enumerate() {
        if scale == 1 {
            break;
        }
        for (x, pair) in row.windows(2).enumerate() {
            if pair[0] != pair[1] {
                scale = gcd(scale, x + 1);
            }
        }
        if y % scale != 0 && above.is_some_and(|a| a != row) {
            scale = gcd(scale, y);
        }
        above = Some(row);
    }
    scale
}

/// Cells as palette labels. The palette has no unused or repeated colors and runs from the most
/// to the least common.
struct Indexed {
    w: usize,
    h: usize,
    labels: Vec<u32>,
    palette: Vec<[u8; 4]>,
    counts: Vec<usize>,
}

impl Indexed {
    /// Indexes every distinct packed color.
    fn new(w: usize, h: usize, cells: &[u32]) -> Self {
        let mut palette = Vec::new();
        let mut ids = HashMap::from([(TRANSPARENT, NO_LABEL)]);
        // Runs of one color look up once.
        let mut last = (TRANSPARENT, NO_LABEL);
        let labels = cells
            .iter()
            .map(|&cell| {
                if cell != last.0 {
                    let id = *ids.entry(cell).or_insert_with(|| {
                        let [a, r, g, b] = cell.to_be_bytes();
                        palette.push([r, g, b, a]);
                        palette.len() as u32 - 1
                    });
                    last = (cell, id);
                }
                last.1
            })
            .collect();
        let mut art = Self {
            w,
            h,
            labels,
            palette,
            counts: Vec::new(),
        };
        art.compact();
        art
    }

    fn rare_colors(&self) -> usize {
        self.counts.iter().filter(|&&c| c <= 3).count()
    }

    fn has_semi_transparent(&self) -> bool {
        self.palette.iter().any(|c| c[3] < 255)
    }

    /// Drops unused colors and restores the palette order.
    fn compact(&mut self) {
        let mut counts = vec![0usize; self.palette.len()];
        for &l in self.labels.iter().filter(|&&l| l != NO_LABEL) {
            counts[l as usize] += 1;
        }
        let mut order: Vec<usize> = (0..counts.len()).filter(|&l| counts[l] > 0).collect();
        order.sort_unstable_by_key(|&l| (Reverse(counts[l]), self.palette[l]));
        let mut map = vec![NO_LABEL; counts.len()];
        for (new, &old) in order.iter().enumerate() {
            map[old] = new as u32;
        }
        self.relabel(&map);
        self.counts = order.iter().map(|&l| counts[l]).collect();
        self.palette = order.into_iter().map(|l| self.palette[l]).collect();
    }

    fn relabel(&mut self, map: &[u32]) {
        for l in self.labels.iter_mut().filter(|l| **l != NO_LABEL) {
            *l = map[*l as usize];
        }
    }

    /// Applies `options.colors`, or else the limits of `cleanup`, which lossy art has. A palette
    /// within its limit is left exactly as it is, unless close colors are to merge.
    fn reduce(&mut self, options: &Options, cleanup: Option<Cleanup>) {
        let (size, merge_de) = match (&options.colors, cleanup) {
            (Some(Colors::Fixed(fixed)), _) if !fixed.is_empty() => {
                let targets: Vec<[u8; 4]> = fixed.iter().map(|&[r, g, b]| [r, g, b, 255]).collect();
                return self.snap_to(&targets);
            }
            (Some(Colors::Max(n)), _) => ((*n as usize).max(1), 0.0),
            (_, Some(cleanup)) => (cleanup.colors, cleanup.merge_de),
            (_, None) => return,
        };
        if self.palette.is_empty() || (self.palette.len() <= size && merge_de == 0.0) {
            return;
        }
        if !self.has_semi_transparent() {
            let palette = self.quantize_opaque(size, merge_de, options);
            return self.snap_to(&palette);
        }
        // Split budget between opaque and semi-transparent colors so opaque features keep their
        // exact opacity while translucent shadows/glows preserve distinct alpha shades.
        let semi_entries: Vec<([u8; 4], usize)> = self
            .palette
            .iter()
            .copied()
            .zip(&self.counts)
            .filter(|&(c, _)| c[3] < 255)
            .map(|(c, &n)| (c, n))
            .collect();
        let opaque_count = self.palette.len() - semi_entries.len();
        let (opaque_cap, semi_cap) = if opaque_count == 0 {
            (0, size)
        } else if size == 1 {
            let opaque_mass: usize = self
                .palette
                .iter()
                .zip(&self.counts)
                .filter(|&(c, _)| c[3] == 255)
                .map(|(_, &n)| n)
                .sum();
            let semi_mass: usize = semi_entries.iter().map(|&(_, n)| n).sum();
            if opaque_mass >= semi_mass {
                (1, 0)
            } else {
                (0, 1)
            }
        } else {
            let semi_share = ((size * semi_entries.len() + self.palette.len() / 2)
                / self.palette.len())
            .clamp(1, size - 1)
            .min(semi_entries.len());
            let opaque_share = (size - semi_share).min(opaque_count);
            (opaque_share, (size - opaque_share).min(semi_entries.len()))
        };
        let mut targets = Vec::with_capacity(size);
        if opaque_cap > 0 {
            targets.extend(self.quantize_opaque(opaque_cap, merge_de, options));
        }
        if semi_cap > 0 {
            targets.extend(reduce_rgba(&semi_entries, semi_cap, merge_de));
        }
        self.snap_to(&targets);
    }

    /// Quantizes only opaque cells via `quantize::palette`, snapping centroids back to real
    /// opaque source colors when within `MAX_EXACT_COLORS`.
    fn quantize_opaque(&self, size: usize, merge_de: f32, options: &Options) -> Vec<[u8; 4]> {
        let opaque_pal: Vec<[u8; 3]> = self
            .palette
            .iter()
            .filter(|c| c[3] == 255)
            .map(|&[r, g, b, _]| [r, g, b])
            .collect();
        if opaque_pal.is_empty() {
            return Vec::new();
        }
        if opaque_pal.len() <= size && merge_de == 0.0 {
            return opaque_pal
                .into_iter()
                .map(|[r, g, b]| [r, g, b, 255])
                .collect();
        }
        let mut rgb = Vec::with_capacity(self.labels.len());
        let mut opaque = Vec::with_capacity(self.labels.len());
        for &l in &self.labels {
            match self.palette.get(l as usize) {
                Some(&[r, g, b, 255]) => {
                    rgb.push([r, g, b]);
                    opaque.push(true);
                }
                _ => {
                    rgb.push([0; 3]);
                    opaque.push(false);
                }
            }
        }
        let source = Deblended {
            rgb,
            blend: vec![false; self.labels.len()],
        };
        let params = Params {
            max_colors: size,
            fixed_palette: None,
            merge_de,
            min_area: 1,
            ..Params::resolve(Preset::Pixel, options)
        };
        let mut palette = quantize::palette(&source, &opaque, &params);
        // The quantizer may return two colors when asked for one. The most common come first.
        palette.truncate(size);
        // For pixel-art palettes, keep real source colors instead of averaged centroids.
        if opaque_pal.len() <= MAX_EXACT_COLORS {
            let source_lc = to_luma_chroma(&opaque_pal);
            let mut taken = vec![false; opaque_pal.len()];
            let mut chosen = Vec::with_capacity(palette.len());
            for centroid in palette {
                let target = LumaChroma::from_rgb8(centroid);
                if let Some((i, _)) = source_lc
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| !taken[i])
                    .min_by(|a, b| a.1.dist_sq(target).total_cmp(&b.1.dist_sq(target)))
                {
                    taken[i] = true;
                    chosen.push(opaque_pal[i]);
                }
            }
            palette = chosen;
        }
        palette
            .into_iter()
            .map(|[r, g, b]| [r, g, b, 255])
            .collect()
    }

    /// Moves every color to its exact match in `targets`, or else to the nearest one in RGBA
    /// (`LumaChroma` + alpha).
    fn snap_to(&mut self, targets: &[[u8; 4]]) {
        let mut ids = HashMap::new();
        for (i, &c) in targets.iter().enumerate() {
            ids.entry(c).or_insert(i);
        }
        let candidates: Vec<(LumaChroma, f32)> = targets
            .iter()
            .map(|&[r, g, b, a]| (LumaChroma::from_rgb8([r, g, b]), f32::from(a) / 255.0))
            .collect();
        let all_opaque = !self.has_semi_transparent() && targets.iter().all(|c| c[3] == 255);
        let map = par::map_range(self.palette.len(), |i| {
            let c = self.palette[i];
            if let Some(&exact) = ids.get(&c) {
                return exact as u32;
            }
            let lc = LumaChroma::from_rgb8([c[0], c[1], c[2]]);
            let a = f32::from(c[3]) / 255.0;
            let mut best = (0usize, f32::INFINITY);
            for (j, &(qlc, qa)) in candidates.iter().enumerate() {
                let da = if all_opaque { 0.0 } else { a - qa };
                let d = qlc.dist_sq(lc) + 2.0 * da * da;
                if d < best.1 {
                    best = (j, d);
                }
            }
            best.0 as u32
        });
        self.relabel(&map);
        self.palette = targets.to_vec();
        self.compact();
    }

    /// Cell indices of the top, bottom, left and right edges. Corners repeat.
    fn border(&self) -> impl Iterator<Item = usize> + use<> {
        let (w, h) = (self.w, self.h);
        (0..w)
            .flat_map(move |x| [x, (h - 1) * w + x])
            .chain((0..h).flat_map(move |y| [y * w, y * w + w - 1]))
    }

    /// The label owning most border cells, unless the border is mostly transparent.
    fn border_label(&self) -> Option<u32> {
        let mut counts = vec![0usize; self.palette.len()];
        let (mut transparent, mut total) = (0, 0);
        for i in self.border() {
            total += 1;
            match self.labels[i] {
                NO_LABEL => transparent += 1,
                l => counts[l as usize] += 1,
            }
        }
        if transparent * 2 >= total {
            return None;
        }
        (0..counts.len())
            .max_by_key(|&l| (counts[l], Reverse(l)))
            .map(|l| l as u32)
    }

    /// Makes the border-connected cells of `label` transparent. Enclosed ones stay.
    fn clear_from_border(&mut self, label: u32) {
        let (w, h) = (self.w, self.h);
        let mut stack = Vec::new();
        for i in self.border() {
            if self.labels[i] == label {
                self.labels[i] = NO_LABEL;
                stack.push(i);
            }
        }
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            let neighbors = [
                (x > 0).then(|| i - 1),
                (x + 1 < w).then(|| i + 1),
                (y > 0).then(|| i - w),
                (y + 1 < h).then(|| i + w),
            ];
            for j in neighbors.into_iter().flatten() {
                if self.labels[j] == label {
                    self.labels[j] = NO_LABEL;
                    stack.push(j);
                }
            }
        }
        self.compact();
    }

    /// Paint order of every cell, and the color of each rank from 1 up. Semi-transparent colors
    /// paint first so they can tuck under opaque neighbors without anything ever painting under
    /// them. Within each group, larger colors paint first. Transparent and `backdrop` cells are
    /// never painted.
    fn ranks(&self, backdrop: Option<u32>) -> (Ranks, Vec<[u8; 4]>) {
        let mut paints = Vec::new();
        let mut rank_of = vec![0u32; self.palette.len()];
        for (l, &color) in self.palette.iter().enumerate() {
            if backdrop != Some(l as u32) && color[3] < 255 {
                paints.push(color);
                rank_of[l] = paints.len() as u32;
            }
        }
        let first_opaque = paints.len() as u32 + 1;
        for (l, &color) in self.palette.iter().enumerate() {
            if backdrop != Some(l as u32) && color[3] == 255 {
                paints.push(color);
                rank_of[l] = paints.len() as u32;
            }
        }
        let (w, h) = (self.w + 2, self.h + 2);
        let mut cells = vec![0; w * h];
        let rows = cells.chunks_exact_mut(w).skip(1);
        for (row, labels) in rows.zip(self.labels.chunks_exact(self.w)) {
            for (cell, &l) in row[1..].iter_mut().zip(labels) {
                *cell = rank_of.get(l as usize).copied().unwrap_or(0);
            }
        }
        (
            Ranks {
                w,
                h,
                cells,
                first_opaque,
            },
            paints,
        )
    }
}

/// Reduces a non-empty list of `(rgba, count)` semi-transparent colors to at most `cap` real
/// source colors by farthest-point seeding weighted by area, Lloyd refinement, and optional
/// merging of near-duplicate entries.
fn reduce_rgba(entries: &[([u8; 4], usize)], cap: usize, merge_de: f32) -> Vec<[u8; 4]> {
    if entries.len() <= cap && merge_de == 0.0 {
        return entries.iter().map(|&(c, _)| c).collect();
    }
    let feats: Vec<(LumaChroma, f32)> = entries
        .iter()
        .map(|&([r, g, b, a], _)| (LumaChroma::from_rgb8([r, g, b]), f32::from(a) / 255.0))
        .collect();
    let dist_sq = |a: (LumaChroma, f32), b: (LumaChroma, f32)| {
        let da = a.1 - b.1;
        a.0.dist_sq(b.0) + 2.0 * da * da
    };
    let k = cap.min(entries.len()).max(1);
    // Start from the most common color, then greedily add the entry maximizing count * dist_sq.
    let mut seeds = vec![0usize];
    let mut min_d: Vec<f32> = feats.iter().map(|&f| dist_sq(f, feats[0])).collect();
    for _ in 1..k {
        let Some((best, _)) =
            min_d
                .iter()
                .enumerate()
                .filter(|&(_, &d)| d > 0.0)
                .max_by(|&(i, &di), &(j, &dj)| {
                    (di * entries[i].1 as f32).total_cmp(&(dj * entries[j].1 as f32))
                })
        else {
            break;
        };
        seeds.push(best);
        let sf = feats[best];
        for (d, &f) in min_d.iter_mut().zip(&feats) {
            *d = d.min(dist_sq(f, sf));
        }
    }
    // Refine centers in 4D, then snap each center to its nearest unused real source entry.
    let mut centers: Vec<[f32; 4]> = seeds.iter().map(|&i| entries[i].0.map(f32::from)).collect();
    for _ in 0..4 {
        let cfeats: Vec<(LumaChroma, f32)> = centers
            .iter()
            .map(|&c| (LumaChroma::from_rgbf([c[0], c[1], c[2]]), c[3] / 255.0))
            .collect();
        let mut acc = vec![[0f64; 5]; centers.len()];
        for (&(rgba, count), &f) in entries.iter().zip(&feats) {
            let best = (0..cfeats.len())
                .min_by(|&a, &b| dist_sq(f, cfeats[a]).total_cmp(&dist_sq(f, cfeats[b])))
                .unwrap_or(0);
            let w = count as f64;
            for ch in 0..4 {
                acc[best][ch] += f64::from(rgba[ch]) * w;
            }
            acc[best][4] += w;
        }
        for (c, a) in centers.iter_mut().zip(acc) {
            if a[4] > 0.0 {
                for ch in 0..4 {
                    c[ch] = (a[ch] / a[4]) as f32;
                }
            }
        }
    }
    let merge_sq = merge_de * merge_de;
    let mut taken = vec![false; entries.len()];
    let mut chosen: Vec<([u8; 4], (LumaChroma, f32))> = Vec::with_capacity(centers.len());
    for c in centers {
        let target = (LumaChroma::from_rgbf([c[0], c[1], c[2]]), c[3] / 255.0);
        if let Some((i, _)) = feats
            .iter()
            .enumerate()
            .filter(|&(i, _)| !taken[i])
            .min_by(|&(_, &a), &(_, &b)| dist_sq(a, target).total_cmp(&dist_sq(b, target)))
        {
            taken[i] = true;
            let f = feats[i];
            if merge_sq > 0.0 && chosen.iter().any(|&(_, cf)| dist_sq(cf, f) < merge_sq) {
                continue;
            }
            chosen.push((entries[i].0, f));
        }
    }
    chosen.into_iter().map(|(c, _)| c).collect()
}

/// Paint rank per cell, 0 where nothing may be painted. The grid is padded with one ring of
/// zeros, so every image cell has four neighbors.
struct Ranks {
    w: usize,
    h: usize,
    cells: Vec<u32>,
    /// First rank whose color is fully opaque (`alpha == 255`). Ranks below this are
    /// semi-transparent and must never have another shape painted underneath them.
    first_opaque: u32,
}

/// The traced geometry of one color.
struct Outline {
    /// Closed loops: outer ones wind opposite to holes, so either fill rule works.
    loops: Vec<Curve>,
    outers: usize,
    /// Open strokes hiding the seams to the colors painted on top.
    strokes: Vec<Curve>,
}

impl Outline {
    fn into_layer(self, color: [u8; 4]) -> Layer {
        let item = |subpaths, stroke| Item {
            subpaths,
            evenodd: false,
            stroke,
            prim: None,
        };
        let mut items = vec![item(self.loops, None)];
        if !self.strokes.is_empty() {
            items.push(item(self.strokes, Some(1.0)));
        }
        Layer {
            paint: paint_of(color),
            items,
        }
    }
}

/// Maps grid/half-grid coordinates to output coordinates.
enum AxisMap {
    /// Uniform grid coordinates (`0..gw`, `0..gh`); `scale` is the output factor used only to
    /// pick the longest-serialized closing edge.
    Uniform { scale: usize },
    /// Non-uniform Viterbi-tracked source pixel boundaries (`bx[0..=gw]`, `by[0..=gh]`); paths
    /// are emitted directly in source pixels (`Scene.scale = 1.0`, `Scene.grid = None`).
    Tracked { x: Vec<usize>, y: Vec<usize> },
}

impl AxisMap {
    /// Maps a half-cell index `h` (`2 * cell` for a cell boundary, `2 * cell + 1` for its
    /// midpoint) along an axis to an output coordinate in half-pixels (`* 2`).
    fn half_px(bounds: &[usize], h: i64) -> i64 {
        let max_c = (bounds.len() - 1) as i64;
        let c = (h.div_euclid(2)).clamp(0, max_c) as usize;
        if h.rem_euclid(2) == 0 || c + 1 >= bounds.len() {
            bounds[c] as i64 * 2
        } else {
            (bounds[c] + bounds[c + 1]) as i64
        }
    }

    fn point(&self, hx: i64, hy: i64) -> [f32; 2] {
        match self {
            Self::Uniform { .. } => [hx as f32 * 0.5, hy as f32 * 0.5],
            Self::Tracked { x, y } => [
                Self::half_px(x, hx) as f32 * 0.5,
                Self::half_px(y, hy) as f32 * 0.5,
            ],
        }
    }

    fn written_halves(&self, ha: [i64; 2], hb: [i64; 2]) -> i64 {
        match self {
            Self::Uniform { scale } => (hb[0] - ha[0] + hb[1] - ha[1]) * (*scale as i64),
            Self::Tracked { x, y } => {
                (Self::half_px(x, hb[0]) - Self::half_px(x, ha[0]))
                    + (Self::half_px(y, hb[1]) - Self::half_px(y, ha[1]))
            }
        }
    }
}

/// Traces every color as exactly its own cells, in one pass over the grid.
fn cut_out(ranks: &Ranks, layers: usize, axis: &AxisMap) -> Vec<Outline> {
    let mut boundary: Vec<Vec<usize>> = vec![Vec::new(); layers];
    for (i, &rank) in ranks.cells.iter().enumerate() {
        let exposed = |j: usize| ranks.cells[j] != rank;
        if rank > 0 && around(i, ranks.w).into_iter().any(exposed) {
            boundary[rank as usize - 1].push(i);
        }
    }
    let mut lattice = Lattice::default();
    let frame = Frame {
        stride: ranks.w + 1,
        origin_halves: [-2, -2],
        step_halves: 2,
        axis,
    };
    (1..)
        .zip(boundary)
        .map(|(rank, cells)| {
            let cells = cells.iter().copied();
            frame.outline(&lattice.trace(ranks.w, cells, |j| ranks.cells[j] == rank))
        })
        .collect()
}

/// Traces every color as a back-to-front stack, where each shape may grow under the ones above
/// it. `None` when that would take too long.
fn stack(ranks: &Ranks, layers: usize, axis: &AxisMap, options: &Options) -> Option<Vec<Outline>> {
    if layers > MAX_STACKED_LAYERS {
        return None;
    }
    // Cell bounds per color as inclusive `[x0, y0, x1, y1]`, padded by one cell.
    let mut bounds = vec![[usize::MAX, usize::MAX, 0, 0]; layers];
    for (y, row) in ranks.cells.chunks_exact(ranks.w).enumerate() {
        for (x, &rank) in row.iter().enumerate().filter(|&(_, &rank)| rank > 0) {
            let b = &mut bounds[rank as usize - 1];
            *b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
        }
    }
    for b in &mut bounds {
        *b = [
            (b[0] - 1).max(1),
            (b[1] - 1).max(1),
            (b[2] + 1).min(ranks.w - 2),
            (b[3] + 1).min(ranks.h - 2),
        ];
    }
    let area: u64 = bounds
        .iter()
        .map(|[x0, y0, x1, y1]| (x1 - x0 + 1) as u64 * (y1 - y0 + 1) as u64)
        .sum();
    if area > MAX_STACKED_AREA {
        return None;
    }

    // Both seam treatments need half-cell coordinates.
    let seam = match options.precision {
        0 => Seam::None,
        _ => options.seam,
    };
    Some(par::map_range(layers, |i| {
        let mut lattice = Lattice::default();
        let mut window = Window::new(ranks, i as u32 + 1, bounds[i]);
        window.simplify(ranks);
        match seam {
            Seam::Tuck => window.tucked(&mut lattice, axis),
            // A seam stroke sits half inside its own fill, which would double-blend a
            // semi-transparent layer; tuck those under later opaque neighbors instead.
            Seam::Stroke if (i as u32 + 1) < ranks.first_opaque => {
                window.tucked(&mut lattice, axis)
            }
            Seam::Stroke => Outline {
                strokes: window.seam_strokes(axis),
                ..window.outline(&mut lattice, axis)
            },
            Seam::None => window.outline(&mut lattice, axis),
        }
    }))
}

/// One color's padded bounding box plus a ring of sentinel cells, so every other cell has four
/// neighbors.
struct Window {
    /// Position of the ring's top-left cell in `Ranks`.
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    /// Each cell's rank against this color's. `Less` must show through, `Greater` is painted
    /// over later by an opaque color and so is free to cover.
    cells: Vec<Ordering>,
    /// Cells this color covers. Never a `Less` one.
    mask: Vec<bool>,
}

impl Window {
    fn new(ranks: &Ranks, rank: u32, [x0, y0, x1, y1]: [usize; 4]) -> Self {
        let (x, y) = (x0 - 1, y0 - 1);
        let (w, h) = (x1 - x0 + 3, y1 - y0 + 3);
        let mut cells = vec![Ordering::Less; w * h];
        for row in 1..h - 1 {
            let from = (y + row) * ranks.w + x;
            for col in 1..w - 1 {
                let other = ranks.cells[from + col];
                cells[row * w + col] = if other == rank {
                    Ordering::Equal
                } else if other > rank && other >= ranks.first_opaque {
                    Ordering::Greater
                } else {
                    Ordering::Less
                };
            }
        }
        let mask = cells.iter().map(|c| c.is_eq()).collect();
        Self {
            x,
            y,
            w,
            h,
            cells,
            mask,
        }
    }

    /// Covers cells hidden by later colors wherever that simplifies the outline.
    fn simplify(&mut self, ranks: &Ranks) {
        self.fill_holes(ranks);
        let mut free: Vec<usize> = (0..self.mask.len())
            .filter(|&i| self.cells[i].is_gt() && !self.mask[i])
            .collect();
        // Notches: covered on three sides or more.
        self.cover(&mut free, 12, |mask, i, w| {
            around(i, w).into_iter().filter(|&j| mask[j]).count() >= 3
        });
        // Inner corners, where covering the cell leaves fewer corners than it removes.
        self.cover(&mut free, 2, |mask, i, w| {
            let [below, left, above, right] = around(i, w).map(|j| mask[j]);
            if below == above || left == right {
                return false;
            }
            let before = corners(mask, i, w);
            mask[i] = true;
            let simpler = corners(mask, i, w) < before;
            mask[i] = false;
            simpler
        });
        debug_assert!(
            (0..self.mask.len()).all(|i| !self.mask[i] || self.cells[i].is_ge()),
            "covered a cell that must show through"
        );
    }

    /// Covers the `free` cells that pass `test`, in up to `passes` sweeps or until none does.
    fn cover(
        &mut self,
        free: &mut Vec<usize>,
        passes: usize,
        test: impl Fn(&mut [bool], usize, usize) -> bool,
    ) {
        for _ in 0..passes {
            let before = free.len();
            free.retain(|&i| {
                let covered = test(&mut self.mask, i, self.w);
                self.mask[i] = covered;
                !covered
            });
            if free.len() == before {
                break;
            }
        }
    }

    /// Covers every pocket of free cells that reaches neither a cell that must show through nor
    /// the image beyond the window. The window's outermost cells are therefore only ever covered
    /// along the image edge, where there is nothing left to tuck under.
    fn fill_holes(&mut self, ranks: &Ranks) {
        let (w, h) = (self.w, self.h);
        let mut open = vec![false; w * h];
        let mut stack = Vec::new();
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                let leaves = (x == 1 && self.x > 0)
                    || (y == 1 && self.y > 0)
                    || (x == w - 2 && self.x + w < ranks.w)
                    || (y == h - 2 && self.y + h < ranks.h);
                if self.cells[i].is_lt() || (self.cells[i].is_gt() && leaves) {
                    open[i] = true;
                    stack.push(i);
                }
            }
        }
        while let Some(i) = stack.pop() {
            for j in around(i, w) {
                if self.cells[j].is_gt() && !open[j] {
                    open[j] = true;
                    stack.push(j);
                }
            }
        }
        for ((mask, cell), open) in self.mask.iter_mut().zip(&self.cells).zip(open) {
            *mask |= cell.is_gt() && !open;
        }
    }

    /// Half-cell grid coordinates of the window's top-left corner.
    fn origin_halves(&self) -> [i64; 2] {
        [(self.x as i64 - 1) * 2, (self.y as i64 - 1) * 2]
    }

    fn outline(&self, lattice: &mut Lattice, axis: &AxisMap) -> Outline {
        let covered = (0..self.mask.len()).filter(|&i| self.mask[i]);
        let loops = lattice.trace(self.w, covered, |j| self.mask[j]);
        Frame {
            stride: self.w + 1,
            origin_halves: self.origin_halves(),
            step_halves: 2,
            axis,
        }
        .outline(&loops)
    }

    /// The outline pushed half a cell under every opaque neighbor painted later.
    fn tucked(&self, lattice: &mut Lattice, axis: &AxisMap) -> Outline {
        let half = self.half_cells();
        let covered = (0..half.len()).filter(|&i| half[i]);
        let loops = lattice.trace(2 * self.w, covered, |j| half[j]);
        Frame {
            stride: 2 * self.w + 1,
            origin_halves: self.origin_halves(),
            step_halves: 1,
            axis,
        }
        .outline(&loops)
    }

    /// The mask at twice the resolution, extended by half a cell into bordering free cells.
    fn half_cells(&self) -> Vec<bool> {
        let w = self.w;
        let mut half = vec![false; 4 * self.mask.len()];
        for (i, cell) in self.cells.iter().enumerate() {
            let quarters = if self.mask[i] {
                [true; 4]
            } else if cell.is_gt() {
                let [below, left, above, right] = around(i, w);
                // A quarter is covered from either side, or from across its corner unless a cell
                // that must show through meets that corner.
                [
                    (above, left, above - 1),
                    (above, right, above + 1),
                    (below, left, below - 1),
                    (below, right, below + 1),
                ]
                .map(|(a, b, diagonal)| {
                    let clear = self.cells[a].is_ge() && self.cells[b].is_ge();
                    self.mask[a] || self.mask[b] || (self.mask[diagonal] && clear)
                })
            } else {
                continue;
            };
            let top = 4 * w * (i / w) + 2 * (i % w);
            let bottom = top + 2 * w;
            for (j, covered) in [top, top + 1, bottom, bottom + 1].into_iter().zip(quarters) {
                half[j] = covered;
            }
        }
        half
    }

    /// Centerlines for one-cell-wide strokes along the edges shared with later opaque colors. An
    /// end stops half a cell short where its round cap would reach a cell that must show through.
    fn seam_strokes(&self, axis: &AxisMap) -> Vec<Curve> {
        let (w, h) = (self.w, self.h);
        let [ox, oy] = self.origin_halves();
        let mut strokes = Vec::new();
        // Horizontal, then vertical: (lines, cells between lines, length, cells along a line).
        for (lines, line_step, len, step) in [(h, w, w, 1), (w, 1, h, w)] {
            for line in 1..lines {
                // Lattice point `k` on this line is the top-left corner of cell `at(k)`.
                let at = |k: usize| line * line_step + k * step;
                let is_seam = |k: usize| {
                    let (a, b) = (at(k) - line_step, at(k));
                    self.mask[a] != self.mask[b] && self.cells[a].is_ge() && self.cells[b].is_ge()
                };
                let inset = |k: usize| -> i64 {
                    let i = at(k);
                    let meeting = [i, i - 1, i - w, i - w - 1];
                    let tight = meeting.into_iter().any(|j| self.cells[j].is_lt());
                    i64::from(tight)
                };
                let point = |along: i64| {
                    let across = line as i64 * 2;
                    if step == 1 {
                        axis.point(ox + along, oy + across)
                    } else {
                        axis.point(ox + across, oy + along)
                    }
                };
                let mut k = 1;
                while k < len {
                    if !is_seam(k) {
                        k += 1;
                        continue;
                    }
                    let from = k;
                    // The sentinel ring ends every run.
                    while is_seam(k) {
                        k += 1;
                    }
                    let (a, b) = (from as i64 * 2 + inset(from), k as i64 * 2 - inset(k));
                    // `b == a` covers a 1-cell seam with both ends exposed via a single round cap.
                    if b >= a {
                        strokes.push(Curve {
                            start: point(a),
                            segs: vec![Seg::Line(point(b))],
                        });
                    }
                }
            }
        }
        strokes
    }
}

/// Cells below, left of, above and right of `i`: the one across each edge, by edge direction.
fn around(i: usize, w: usize) -> [usize; 4] {
    [i + w, i - 1, i - w, i + 1]
}

/// Outline corners at the four lattice points of cell `i`.
fn corners(mask: &[bool], i: usize, w: usize) -> usize {
    let at_point = |v: usize| {
        let cells = [v - w - 1, v - w, v - 1, v].map(|j| mask[j]);
        match cells.into_iter().filter(|&m| m).count() {
            1 | 3 => 1,
            2 if cells[0] == cells[3] => 2,
            _ => 0,
        }
    };
    [i, i + 1, i + w, i + w + 1].into_iter().map(at_point).sum()
}

/// Outgoing boundary edges per lattice point, one bit per direction: 0 east, 1 south, 2 west,
/// 3 north. Edges keep the filled side on their left. All zero between traces.
#[derive(Default)]
struct Lattice {
    out: Vec<u8>,
}

impl Lattice {
    /// Boundary loops of `cells`, as corner points, on a grid `w` cells wide whose outer ring is
    /// empty. `inside` must hold for exactly the traced shape. `cells` may leave out the ones
    /// with no exposed edge.
    fn trace(
        &mut self,
        w: usize,
        cells: impl Iterator<Item = usize> + Clone,
        inside: impl Fn(usize) -> bool,
    ) -> Vec<Vec<usize>> {
        let stride = w + 1;
        for i in cells.clone() {
            let top = i + i / w;
            let bottom = top + stride;
            if self.out.len() < bottom + 2 {
                self.out.resize(bottom + 2, 0);
            }
            let starts = [bottom, top, top + 1, bottom + 1];
            for (d, (v, j)) in starts.into_iter().zip(around(i, w)).enumerate() {
                if !inside(j) {
                    self.out[v] |= 1 << d;
                }
            }
        }
        let mut loops = Vec::new();
        for i in cells {
            let top = i + i / w;
            for v in [top, top + 1, top + stride, top + stride + 1] {
                while self.out[v] != 0 {
                    loops.push(self.walk(v, stride));
                }
            }
        }
        loops
    }

    /// Consumes the loop leaving `start` and returns its corners. Right turns win, so cells that
    /// only meet at a corner share one loop. Every edge into a point thus pairs with its own edge
    /// out, and the walk ends only when the first edge comes up again.
    fn walk(&mut self, start: usize, stride: usize) -> Vec<usize> {
        let first = self.out[start].trailing_zeros() as usize;
        let (mut v, mut d) = (start, first);
        let mut corners = Vec::new();
        loop {
            self.out[v] &= !(1 << d);
            v = match d {
                0 => v + 1,
                1 => v + stride,
                2 => v - 1,
                _ => v - stride,
            };
            let next = [(d + 1) % 4, d, (d + 3) % 4]
                .into_iter()
                .find(|&n| (v == start && n == first) || self.out[v] & (1 << n) != 0)
                .expect("boundary continues at every point");
            if next != d {
                corners.push(v);
            }
            if v == start && next == first {
                return corners;
            }
            d = next;
        }
    }
}

/// Places lattice points in output coordinates.
struct Frame<'a> {
    /// Lattice points per row.
    stride: usize,
    /// Top-left corner of the lattice in half-cells.
    origin_halves: [i64; 2],
    /// Half-cells per lattice step: 2 (full cell) or 1 (half cell).
    step_halves: i64,
    axis: &'a AxisMap,
}

impl Frame<'_> {
    fn outline(&self, loops: &[Vec<usize>]) -> Outline {
        Outline {
            loops: loops.iter().map(|l| self.curve(l)).collect(),
            outers: loops.iter().filter(|l| self.area2(l) < 0).count(),
            strokes: Vec::new(),
        }
    }

    fn xy(&self, v: usize) -> [i64; 2] {
        [(v % self.stride) as i64, (v / self.stride) as i64]
    }

    fn half_cell(&self, v: usize) -> [i64; 2] {
        let [x, y] = self.xy(v);
        [
            self.origin_halves[0] + x * self.step_halves,
            self.origin_halves[1] + y * self.step_halves,
        ]
    }

    /// Twice the signed area, negative for outer loops.
    fn area2(&self, corners: &[usize]) -> i64 {
        edges(corners)
            .map(|(a, b)| {
                let ([ax, ay], [bx, by]) = (self.xy(a), self.xy(b));
                ax * by - bx * ay
            })
            .sum()
    }

    /// The closed curve through `corners`. It ends on the edge that takes the most characters to
    /// write, because the SVG leaves that one to `z`.
    fn curve(&self, corners: &[usize]) -> Curve {
        let (last, _) = edges(corners)
            .map(|(a, b)| {
                written_len(
                    self.axis
                        .written_halves(self.half_cell(a), self.half_cell(b)),
                )
            })
            .enumerate()
            .max_by_key(|&(i, len)| (len, Reverse(i)))
            .expect("a loop has corners");
        let point = |v: usize| {
            let [hx, hy] = self.half_cell(v);
            self.axis.point(hx, hy)
        };
        let first = (last + 1) % corners.len();
        let start = point(corners[first]);
        let segs = corners[first + 1..]
            .iter()
            .chain(&corners[..=first])
            .map(|&v| Seg::Line(point(v)))
            .collect();
        Curve { start, segs }
    }
}

/// Edges of a closed loop in order, from its first corner.
fn edges(corners: &[usize]) -> impl Iterator<Item = (usize, usize)> {
    let next = corners.iter().cycle().skip(1);
    corners.iter().copied().zip(next.copied())
}

/// Characters a length given in half pixels takes in path data.
fn written_len(halves: i64) -> usize {
    let whole = halves.unsigned_abs() / 2;
    let half = halves % 2 != 0;
    let digits = match whole.checked_ilog10() {
        Some(log) => log as usize + 1,
        None => usize::from(!half),
    };
    usize::from(halves < 0) + digits + if half { 2 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic noise (xorshift).
    fn rng(mut s: u32) -> impl FnMut() -> u32 {
        move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        }
    }

    /// Traces a mask with an empty outer ring, and checks that every edge is spent, every loop
    /// alternates axes, and exactly the filled cells have winding -1.
    fn check(w: usize, h: usize, mask: &[bool]) -> Vec<Vec<usize>> {
        let mut lattice = Lattice::default();
        let cells = (0..mask.len()).filter(|&i| mask[i]);
        let loops = lattice.trace(w, cells.clone(), |j| mask[j]);
        assert!(lattice.out.iter().all(|&b| b == 0), "edges left behind");

        let boundary: usize = cells
            .map(|i| around(i, w).into_iter().filter(|&j| !mask[j]).count())
            .sum();
        let (mut length, mut winding) = (0, vec![0i32; w * h]);
        let xy = |v: usize| (v % (w + 1), v / (w + 1));
        for l in &loops {
            assert!(l.len() >= 4 && l.len() % 2 == 0);
            let flat: Vec<bool> = edges(l).map(|(a, b)| xy(a).1 == xy(b).1).collect();
            assert!((0..flat.len()).all(|i| flat[i] != flat[(i + 1) % flat.len()]));
            for (a, b) in edges(l) {
                let ((ax, ay), (bx, by)) = (xy(a), xy(b));
                assert!((ax == bx) != (ay == by));
                length += ax.abs_diff(bx) + ay.abs_diff(by);
                for y in ay.min(by)..ay.max(by) {
                    for x in ax..w {
                        winding[y * w + x] += if by > ay { -1 } else { 1 };
                    }
                }
            }
        }
        assert_eq!(length, boundary, "every edge is walked once");
        for (i, &m) in mask.iter().enumerate() {
            assert_eq!(winding[i], -i32::from(m), "cell {i}");
        }
        loops
    }

    #[test]
    fn diagonal_contacts_share_one_closed_loop() {
        // A 2×2 checkerboard and its inverse, meeting at lattice point 12 of a 4×4 grid.
        for filled in [[5, 10], [6, 9]] {
            let mask: Vec<bool> = (0..16).map(|i| filled.contains(&i)).collect();
            let loops = check(4, 4, &mask);
            assert_eq!(loops.len(), 1);
            assert_eq!(loops[0].len(), 8);

            // Starting at the shared point itself must not cut the loop in half.
            let mut lattice = Lattice { out: vec![0; 25] };
            for i in filled {
                let top = i + i / 4;
                for (d, v) in [top + 5, top, top + 1, top + 6].into_iter().enumerate() {
                    lattice.out[v] |= 1 << d;
                }
            }
            assert_eq!(lattice.out[12].count_ones(), 2);
            assert_eq!(lattice.walk(12, 5).len(), 8);
            assert!(lattice.out.iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn random_masks_spend_every_edge() {
        let mut next = rng(7);
        for density in 1..8 {
            for _ in 0..20 {
                let (w, h) = (3 + next() as usize % 14, 3 + next() as usize % 14);
                let mask: Vec<bool> = (0..w * h)
                    .map(|i| {
                        let (x, y) = (i % w, i / w);
                        let ring = x == 0 || y == 0 || x == w - 1 || y == h - 1;
                        !ring && next() % 8 < density
                    })
                    .collect();
                check(w, h, &mask);
            }
        }
    }

    #[test]
    fn tucks_stay_out_of_cells_that_must_show() {
        let mut next = rng(11);
        for _ in 0..200 {
            let (w, h) = (1 + next() as usize % 9, 1 + next() as usize % 9);
            let colors = 1 + next() % 5;
            let cells: Vec<u32> = (0..w * h)
                .map(|_| match next() % (colors + 1) {
                    0 => TRANSPARENT,
                    c => {
                        let a = if c % 3 == 0 { 128u32 } else { 255u32 };
                        (a << 24) | c
                    }
                })
                .collect();
            let (ranks, paints) = Indexed::new(w, h, &cells).ranks(None);
            for rank in 1..=paints.len() as u32 {
                let all = [1, 1, ranks.w - 2, ranks.h - 2];
                let mut window = Window::new(&ranks, rank, all);
                window.simplify(&ranks);
                for (j, &covered) in window.half_cells().iter().enumerate() {
                    let (x, y) = (j % (2 * window.w) / 2, j / (2 * window.w) / 2);
                    assert!(!covered || window.cells[y * window.w + x].is_ge());
                    // Never cover or tuck under a semi-transparent cell of another layer.
                    let gx = window.x + x;
                    let gy = window.y + y;
                    if covered && gx < ranks.w && gy < ranks.h {
                        let r = ranks.cells[gy * ranks.w + gx];
                        assert!(r == rank || r >= ranks.first_opaque);
                    }
                }
            }
        }
    }

    #[test]
    fn grid_scale_is_the_coarsest_exact_block_size() {
        let upscaled = |w: usize, h: usize, k: usize| -> Vec<u32> {
            (0..w * k * h * k)
                .map(|i| ((i / (w * k) / k) * w + i % (w * k) / k) as u32 % 7)
                .collect()
        };
        for k in [1, 2, 3, 8] {
            assert_eq!(detect_grid_scale(&upscaled(5, 4, k), 5 * k, 4 * k), k);
        }
        // One stray pixel breaks the grid.
        let mut stray = upscaled(5, 4, 4);
        stray[21] = 99;
        assert_eq!(detect_grid_scale(&stray, 20, 16), 1);
        // Flat images reduce to their aspect ratio, and rows alone can bound the grid.
        assert_eq!(detect_grid_scale(&[3; 24], 6, 4), 2);
        let stripes: Vec<u32> = (0..64).map(|i| u32::from(i / 8 >= 2)).collect();
        assert_eq!(detect_grid_scale(&stripes, 8, 8), 2);
    }

    /// Gray noise cells upscaled by `k` with the grid shifted by `phase`, plus per-pixel noise.
    fn noisy_cells(gw: usize, gh: usize, k: f64, phase: f64) -> (Vec<u32>, usize, usize) {
        let mut next = rng(21);
        let cells: Vec<u32> = (0..gw * gh).map(|_| next() % 6 * 40 + 20).collect();
        let side = |n: usize| (n as f64 * k).round() as usize;
        let (w, h) = (side(gw), side(gh));
        let at = |i: usize, n: usize| {
            let cell = ((i as f64 + 0.5 - phase) / k).floor();
            (cell.max(0.0) as usize).min(n - 1)
        };
        let pixels = (0..w * h)
            .map(|i| {
                let v = cells[at(i / w, gh) * gw + at(i % w, gw)];
                let noise = next().to_be_bytes().map(|b| b % 17);
                (0..3).fold(0xff, |p, c| (p << 8) | (v + u32::from(noise[c]) - 8))
            })
            .collect();
        (pixels, w, h)
    }

    #[test]
    fn lossy_grids_are_recovered_at_any_scale() {
        // Whole scales above 4 also peak at their harmonics, which must not split the cells.
        for k in [
            2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 9.0, 2.5, 3.37, 4.46, 6.8, 12.3,
        ] {
            let (pixels, w, h) = noisy_cells(48, 40, k, 0.0);
            let [x, y] = detect_lossy_grid(&pixels, w, h).unwrap_or_else(|| panic!("missed {k}"));
            let (grid, _) = Grid::resampled(&pixels, w, h, x, y);
            assert_eq!((grid.w, grid.h), (48, 40), "at {k}: {x:?} {y:?}");
            assert_eq!(grid.exact, k.fract() == 0.0, "at {k}: {x:?} {y:?}");
        }
        // Cropped art keeps its offset.
        let (pixels, w, h) = noisy_cells(48, 40, 5.0, 2.0);
        for pitch in detect_lossy_grid(&pixels, w, h).unwrap() {
            assert_eq!((pitch.period, pitch.phase), (5.0, 2.0));
        }
    }

    #[test]
    fn images_without_a_grid_are_left_alone() {
        let mut next = rng(3);
        let (w, h) = (256, 192);
        let mut image = |f: &mut dyn FnMut(usize, usize, u32) -> [u32; 3]| -> Vec<u32> {
            (0..w * h)
                .map(|i| {
                    let [r, g, b] = f(i % w, i / w, next());
                    0xff00_0000 | (r << 16) | (g << 8) | b
                })
                .collect()
        };
        // JPEG-like seams of 3 levels every 8 pixels, with weaker ones every 4.
        let seams = image(&mut |x, y, _| {
            let block = (x / 8 + y / 8) as u32 % 2 * 3 + (x / 4 + y / 4) as u32 % 2;
            [x as u32 / 2 + block, y as u32 / 2 + block, 90 + block]
        });
        let noise = image(&mut |_, _, n| [n & 255, n >> 8 & 255, n >> 16 & 255]);
        let mut texture = rng(8);
        let tile: Vec<u32> = (0..256).map(|_| texture() % 5 * 50).collect();
        let tiles = image(&mut |x, y, n| {
            let v = tile[y % 16 * 16 + x % 16];
            [v + n % 8, v + n / 8 % 8, v + n / 64 % 8]
        });
        for (name, pixels) in [("seams", seams), ("noise", noise), ("tiles", tiles)] {
            assert!(count_colors(&pixels, 257) == 257, "{name}");
            let found = detect_lossy_grid(&pixels, w, h);
            assert!(found.is_none(), "{name}: {found:?}");
        }
    }

    #[test]
    fn resampling_follows_the_majority_of_each_core() {
        // One 10×10 cell samples its middle 6×6 pixels.
        let pitch = Pitch {
            period: 10.0,
            phase: 0.0,
        };
        assert_eq!(pitch.cores(10).first(), Some(&(2..8)));
        let cell = |clear: usize| {
            let pixels: Vec<u32> = (0..100)
                .map(|i| match (i % 10, i / 10) {
                    (2..8, 2..8) if (i / 10 - 2) * 6 + i % 10 - 2 < clear => TRANSPARENT,
                    (2..8, 2..8) if i == 77 => 0xffff_ffff,
                    (2..8, 2..8) => 0xff10_2030,
                    _ => 0xffff_0000,
                })
                .collect();
            Grid::resampled(&pixels, 10, 10, pitch, pitch).0.cells
        };
        assert_eq!(cell(0), [0xff10_2030]);
        assert_eq!(cell(17), [0xff10_2030]);
        assert_eq!(cell(19), [TRANSPARENT]);
        assert_eq!(cell(36), [TRANSPARENT]);
    }

    #[test]
    fn only_many_colors_in_tiny_steps_look_lossy() {
        let lossy = |pixels: &[u32]| {
            let (colors, rare) = color_profile(pixels);
            looks_lossy(pixels, 60, colors, rare)
        };
        let grid = |step: u32| -> Vec<u32> {
            (0..3600)
                .map(|i| 0xff00_0000 | ((i % 60 * step) << 8) | (i / 60 * step))
                .collect()
        };
        assert!(lossy(&grid(4)));
        assert!(lossy(&grid(1)));
        // Steps of 6 levels and up are deliberate shades, and so is any small palette.
        let coarse: Vec<u32> = (0..1600)
            .map(|i| 0xff00_0000 | ((i % 40 * 6) << 8) | (i / 40 * 6))
            .collect();
        assert!(!looks_lossy(&coarse, 40, 1600, 1600));
        assert!(!looks_lossy(&grid(1), 60, 512, 512));
        assert!(looks_lossy(&grid(1), 60, MAX_EXACT_COLORS + 1, 0));

        // Near-monochrome JPEG-like ringing (< 5% unique ratio, mostly rare colors + tiny steps)
        // is detected as lossy, whereas a clean 600-color ramp has zero rare colors and stays exact.
        let mut mono = vec![0xffff_ffffu32; 400 * 400];
        let mut next = rng(55);
        for y in 0..400 {
            for x in 0..400 {
                if x % 40 < 2 || y % 40 < 2 {
                    let g = 240 + (next() % 16);
                    let r = g.saturating_add(next() % 5).saturating_sub(2).min(255);
                    let b = g.saturating_add(next() % 5).saturating_sub(2).min(255);
                    mono[y * 400 + x] = 0xff00_0000 | (r << 16) | (g << 8) | b;
                } else if x % 40 == 2 || y % 40 == 2 {
                    let g = 251 + (next() % 5);
                    mono[y * 400 + x] = 0xff00_0000 | (g << 16) | (g << 8) | g;
                } else if (x + y) % 53 == 0 && (x % 40) < 20 {
                    // Sparse 1-pixel chroma ringing specks (rare colors).
                    let g = 200 + (next() % 50);
                    let r = g.saturating_add(next() % 5).saturating_sub(2).min(255);
                    let b = g.saturating_add(next() % 5).saturating_sub(2).min(255);
                    mono[y * 400 + x] = 0xff00_0000 | (r << 16) | (g << 8) | b;
                }
            }
        }
        let (cols, rare) = color_profile(&mono);
        assert!(cols > 512 && cols * 20 < mono.len(), "cols={cols}");
        assert!(
            looks_lossy(&mono, 400, cols, rare),
            "cols={cols} rare={rare}"
        );

        let clean_ramp: Vec<u32> = (0..600 * 600)
            .map(|i| {
                let y = (i / 600) as u32;
                0xff00_0000 | ((y * 255 / 599) << 16) | (((y * 2) % 256) << 8) | 128
            })
            .collect();
        let (rc, rr) = color_profile(&clean_ramp);
        assert_eq!((rc, rr), (600, 0));
        assert!(!looks_lossy(&clean_ramp, 600, rc, rr));
    }

    #[test]
    fn written_lengths_match_the_serializer() {
        for halves in -250..250 {
            let written = crate::svg::fmt_fixed(halves * 5, 1);
            assert_eq!(written_len(halves), written.len(), "{written}");
        }
    }
}
