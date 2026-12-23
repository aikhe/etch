//! Etch: a pure-Rust raster-to-vector engine built on a planar shared-edge mesh.
//!
//! Pipeline: analyze → (resample, denoise) → de-blend anti-aliasing → Wu + Lloyd palette →
//! Potts MRF labeling → connected regions → crack-lattice mesh of shared chains → per-chain
//! subpixel placement, smoothing and cubic fitting → stacked or cutout SVG.
//!
//! `Preset::Pixel` skips all of that and traces pixel art on its native grid.
//!
//! ```no_run
//! let image = etch::Image::new(2, 1, vec![0, 0, 0, 255, 255, 255, 255, 255]).unwrap();
//! let out = etch::trace(&image, &etch::Options::default());
//! println!("{}", out.svg);
//! ```

mod color;
mod curves;
mod gradients;
mod mesh;
mod options;
mod par;
mod pixel;
mod polish;
mod preprocess;
mod primitives;
mod quantize;
mod segment;
mod strokes;
mod svg;

use std::fmt;
use std::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

pub use curves::{Curve, P, Seg};
pub use gradients::{Geometry, Gradient, Stop};
pub use options::{Background, Colors, Detail, Layout, Options, ParseError, Preset, Seam, Sizing};
pub use primitives::Primitive;
pub use svg::{Item, Layer, Paint, Scene};

/// An 8-bit straight-alpha RGBA image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Empty,
    BufferSize { expected: usize, actual: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Empty => f.write_str("image has zero width or height"),
            Error::BufferSize { expected, actual } => {
                write!(f, "RGBA buffer holds {actual} bytes, expected {expected}")
            }
        }
    }
}

impl std::error::Error for Error {}

impl Image {
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, Error> {
        if width == 0 || height == 0 {
            return Err(Error::Empty);
        }
        // Saturates so oversized dimensions cannot wrap around on 32-bit targets.
        let expected = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        if rgba.len() != expected {
            return Err(Error::BufferSize {
                expected,
                actual: rgba.len(),
            });
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }
}

/// Summary numbers for one trace.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stats {
    pub preset: Preset,
    /// Processing resolution after budget scaling.
    pub work_size: (u32, u32),
    pub colors: usize,
    pub regions: usize,
    pub chains: usize,
    pub paths: usize,
    pub cubics: usize,
    pub lines: usize,
    pub gradients: usize,
}

#[derive(Clone, Debug)]
pub struct Trace {
    pub svg: String,
    pub stats: Stats,
    /// Wall time per pipeline stage, in order. All zero on `wasm32`, which has no clock.
    pub timings: Vec<(&'static str, Duration)>,
}

/// Stage stopwatch. `Instant::now` panics on `wasm32`, so laps there record zero.
struct Timer {
    #[cfg(not(target_arch = "wasm32"))]
    last: Instant,
    laps: Vec<(&'static str, Duration)>,
}

impl Timer {
    fn start() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            last: Instant::now(),
            laps: Vec::new(),
        }
    }

    fn lap(&mut self, name: &'static str) {
        #[cfg(not(target_arch = "wasm32"))]
        let elapsed = {
            let now = Instant::now();
            now - std::mem::replace(&mut self.last, now)
        };
        #[cfg(target_arch = "wasm32")]
        let elapsed = Duration::ZERO;
        self.laps.push((name, elapsed));
    }
}

/// Traces `image` into an SVG document.
pub fn trace(image: &Image, options: &Options) -> Trace {
    trace_with_scene(image, options).0
}

/// Like [`trace`], also returning the scene the SVG was written from.
pub fn trace_with_scene(image: &Image, options: &Options) -> (Trace, Scene) {
    let (scene, mut stats, mut timer) = build(image, options);
    let svg = scene.to_svg(options);
    timer.lap("svg");
    stats.paths = scene.path_count();
    stats.gradients = scene.gradients.len();
    (stats.cubics, stats.lines) = scene.segment_counts();
    let trace = Trace {
        svg,
        stats,
        timings: timer.laps,
    };
    (trace, scene)
}

fn build(image: &Image, options: &Options) -> (Scene, Stats, Timer) {
    let mut timer = Timer::start();
    if options.preset == Preset::Pixel {
        return pixel::build(image, options, timer);
    }
    let raster = preprocess::Raster::from_image(image);
    let image_stats = preprocess::analyze(&raster);
    let preset = match options.preset {
        Preset::Auto => preprocess::choose_preset(&image_stats),
        p => p,
    };
    let params = options::Params::resolve(preset, options);
    let (mut raster, scale) = preprocess::fit_budget(raster, params.pixel_budget);
    // Duplicate-paint checks, gradient fits and polish measure against the unfiltered pixels.
    let source = raster.clone();
    if image_stats.noisy_flat() {
        // Compression ringing and block noise around flat fills.
        preprocess::bilateral(&mut raster, 1.5, 40.0);
        preprocess::bilateral(&mut raster, 1.5, 30.0);
    } else if params.denoise {
        preprocess::bilateral(&mut raster, 1.5, 14.0);
    }
    if params.texture {
        // Paper grain and stipple flatten into their mean; ink edges stay put.
        preprocess::bilateral(&mut raster, 1.2, 24.0);
        preprocess::bilateral(&mut raster, 1.2, 24.0);
    }
    timer.lap("preprocess");

    let mut deblended = quantize::deblend(&raster);
    let palette = quantize::palette(&deblended, &raster.opaque, &params);
    if params.fine_detail {
        deblended.restore_edge_coverage(&raster, &palette);
    }
    timer.lap("quantize");

    let mut seg = segment::segment(&raster, &source, &deblended, &palette, &params);
    timer.lap("segment");
    let fills = if params.gradients {
        let fills = gradients::apply(&mut seg, &palette, &raster, &source, params.fine_detail);
        timer.lap("gradients");
        fills
    } else {
        vec![None; seg.regions.len()]
    };
    let mut palette = segment::compact(&mut seg, &palette);
    if params.fine_detail {
        let limit = params.max_colors;
        segment::own_colors(&mut seg, &mut palette, &deblended.rgb, &fills, limit);
    }

    let mesh = mesh::build(&seg);
    timer.lap("mesh");

    let shaping = curves::Shaping::from_params(&params);
    let detail = if params.fine_detail {
        curves::EdgeDetail::Fine
    } else if preset == Preset::Photo && params.polish {
        curves::EdgeDetail::Photo
    } else {
        curves::EdgeDetail::Standard
    };
    let mut shapes = curves::shape_all(&mesh, &seg, &raster, &palette, &fills, shaping, detail);
    timer.lap("curves");
    let polish_source = params.polish.then_some(&source);
    if let Some(src) = polish_source {
        polish::nudge(
            &mut shapes,
            &mesh,
            &seg,
            src,
            &palette,
            &fills,
            params.fit_tol,
        );
        timer.lap("nudge");
    }

    // Centerline strokes replace thin ink regions.
    let ink = params.strokes.then(|| {
        strokes::ink(
            &seg,
            &raster.rgb,
            &palette,
            svg::background_label(&seg),
            params.max_stroke,
            shaping,
        )
    });
    if ink.is_some() {
        timer.lap("strokes");
    }

    let mut scene = svg::build_scene(&svg::SceneInput {
        mesh: &mesh,
        shapes: &shapes,
        seg: &seg,
        palette: &palette,
        fills: &fills,
        layout: options.layout,
        background: options.background,
        seam: params.seam,
        tuck: params.tuck,
        fit_tol: params.fit_tol,
        scale,
        width: image.width,
        height: image.height,
        ink: ink.as_ref(),
    });
    timer.lap("scene");
    if let Some(src) = polish_source {
        // A fixed palette is the caller's to keep.
        if params.fixed_palette.is_none() {
            polish::recolor(&mut scene, src);
        }
        timer.lap("recolor");
    }
    let stats = Stats {
        preset,
        work_size: (raster.width as u32, raster.height as u32),
        colors: palette.len(),
        regions: seg.regions.len(),
        chains: mesh.chains.len(),
        ..Stats::default()
    };
    (scene, stats, timer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use curves::Seg;

    fn image(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> Image {
        let mut rgba = Vec::new();
        for y in 0..h {
            for x in 0..w {
                rgba.extend(f(x, y));
            }
        }
        Image::new(w, h, rgba).unwrap()
    }

    /// Flattens a closed curve to a polygon.
    fn flatten(c: &curves::Curve) -> Vec<[f32; 2]> {
        let mut pts = vec![c.start];
        let mut from = c.start;
        for s in &c.segs {
            match *s {
                Seg::Line(p) => pts.push(p),
                Seg::Cubic(a, b, p) => {
                    for k in 1..=16 {
                        let t = k as f32 / 16.0;
                        let mt = 1.0 - t;
                        let w = [mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t];
                        pts.push([
                            w[0] * from[0] + w[1] * a[0] + w[2] * b[0] + w[3] * p[0],
                            w[0] * from[1] + w[1] * a[1] + w[2] * b[1] + w[3] * p[1],
                        ]);
                    }
                }
            }
            from = s.end();
        }
        pts
    }

    fn inside(polys: &[Vec<[f32; 2]>], x: f32, y: f32) -> bool {
        let mut odd = false;
        for poly in polys {
            for i in 0..poly.len() {
                let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
                if (a[1] > y) != (b[1] > y) && x < a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0])
                {
                    odd = !odd;
                }
            }
        }
        odd
    }

    /// Supersampled coverage compositing in paint order, like an anti-aliasing renderer
    /// that blends each path independently. Returns RGBA with alpha 0..1.
    fn render(scene: &svg::Scene, w: usize, h: usize) -> Vec<[f32; 4]> {
        let mut px = vec![[0f32; 4]; w * h];
        let ss = 8;
        for layer in &scene.layers {
            for item in &layer.items {
                let polys: Vec<_> = item.subpaths.iter().map(flatten).collect();
                for y in 0..h {
                    for x in 0..w {
                        let mut hits = 0;
                        for sy in 0..ss {
                            for sx in 0..ss {
                                let fx = x as f32 + (sx as f32 + 0.5) / ss as f32;
                                let fy = y as f32 + (sy as f32 + 0.5) / ss as f32;
                                hits += inside(&polys, fx, fy) as u32;
                            }
                        }
                        let a = hits as f32 / (ss * ss) as f32;
                        let p = &mut px[y * w + x];
                        let svg::Paint::Solid(color) = layer.paint else {
                            panic!("test scenes are flat");
                        };
                        for (ch, &col) in p[..3].iter_mut().zip(&color) {
                            *ch = col as f32 * a + *ch * (1.0 - a);
                        }
                        p[3] = a + p[3] * (1.0 - a);
                    }
                }
            }
        }
        px
    }

    fn split_rect() -> Image {
        // Two abutting colors with a slanted anti-aliased shared edge on a transparent canvas.
        image(24, 16, |x, y| {
            if !(2..22).contains(&x) || !(2..14).contains(&y) {
                return [0, 0, 0, 0];
            }
            let edge = 9.0 + y as f32 * 0.4;
            let t = (x as f32 + 0.5 - edge).clamp(0.0, 1.0);
            let mix = |a: u8, b: u8| (a as f32 * (1.0 - t) + b as f32 * t).round() as u8;
            [mix(230, 40), mix(57, 90), mix(70, 200), 255]
        })
    }

    #[test]
    fn stacked_tuck_leaves_no_seam_but_cutouts_do() {
        let img = split_rect();
        let opts = |layout| Options {
            preset: Preset::Icon,
            background: Background::Keep,
            layout,
            ..Options::default()
        };
        let worst_gap = |scene: &svg::Scene| {
            let px = render(scene, 24, 16);
            // Interior pixels of the two-color block must be fully covered.
            let mut worst = (0f32, 0, 0);
            for y in 4..12 {
                for x in 4..20 {
                    let g = 1.0 - px[y * 24 + x][3];
                    if g > worst.0 {
                        worst = (g, x, y);
                    }
                }
            }
            eprintln!("worst {worst:?}");
            worst.0
        };
        let (stacked, ..) = build(&img, &opts(Layout::Stacked));
        let (cutouts, ..) = build(&img, &opts(Layout::Cutouts));
        assert_eq!(stacked.path_count(), 2);
        assert_eq!(cutouts.path_count(), 2);
        let (s, c) = (worst_gap(&stacked), worst_gap(&cutouts));
        // Refitting the tucked edge may leave a few levels of coverage, never a visible seam.
        assert!(s < 0.02, "stacked seam leak {s}");
        assert!(c > 0.05, "cutouts conflate along the shared edge ({c})");
    }

    #[test]
    fn stacked_drops_covered_holes_and_cutouts_keep_them() {
        let img = image(30, 30, |x, y| {
            let (dx, dy) = (x as i32 - 15, y as i32 - 15);
            if dx.abs() < 5 && dy.abs() < 5 {
                [59, 130, 246, 255]
            } else if dx.abs() < 11 && dy.abs() < 11 {
                [230, 57, 70, 255]
            } else {
                [255, 255, 255, 255]
            }
        });
        let opts = |layout| Options {
            preset: Preset::Icon,
            layout,
            ..Options::default()
        };
        let stacked = trace(&img, &opts(Layout::Stacked)).svg;
        let cutouts = trace(&img, &opts(Layout::Cutouts)).svg;
        assert!(!stacked.contains("evenodd"));
        assert!(cutouts.contains(r#"fill-rule="evenodd""#));
        // Paint order: the red square group precedes the blue one in stacked output.
        let (red, blue) = (
            stacked.find("color-e63946").unwrap(),
            stacked.find("color-3b82f6").unwrap(),
        );
        assert!(red < blue);
        assert!(stacked.contains(r##"<rect x="0" y="0" width="30" height="30" fill="#ffffff"/>"##));
    }
}
