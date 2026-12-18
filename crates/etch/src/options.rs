//! Public tracing options and their resolution into internal pipeline parameters.

use std::fmt;
use std::str::FromStr;

/// Image family the pipeline is tuned for. `Auto` picks one from image statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Preset {
    #[default]
    Auto,
    Icon,
    Lineart,
    Cel,
    Shaded,
    Photo,
    /// Pixel art, traced as square outlines on its native grid. Clean art is exact: the integer
    /// upscale is detected and every color up to 65,535 is kept. Lossy images (`> 256` colors and
    /// `>= 32` px per side) have upscaled or fractionally resized grids recovered when cell cores
    /// are flat, and lossy inputs (`> 65,535` colors, recovered grids, or dense tiny-step noise)
    /// use `detail` for palette size and mild denoising (`low`/`normal`, skipped for a fixed
    /// palette). `Options::pixel_size` overrides the grid (`Some(1.0)` also disables lossy cleanup
    /// up to 65,535 colors) and `Options::colors` overrides the palette. Ignores `smooth`,
    /// `max_paths`, gradients, and centerline strokes. `Auto` never picks it.
    Pixel,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Detail {
    Low,
    #[default]
    Normal,
    High,
    Ultra,
}

/// Palette constraint: a maximum count, or an exact fixed palette.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Colors {
    Max(u16),
    Fixed(Vec<[u8; 3]>),
}

/// What happens to the exterior background (border-touching dominant color).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Background {
    /// One backdrop rect in the background color; background regions are not traced.
    #[default]
    Fill,
    /// Background regions are dropped, leaving transparency.
    Remove,
    /// Background regions are traced like any other shape.
    Keep,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Layout {
    /// Back-to-front painter's stack: holes covered by children are dropped and backing
    /// edges are tucked under their neighbors, so no anti-alias seams show.
    #[default]
    Stacked,
    /// Every shape is an exact compound path built from shared edges, with zero overlap.
    Cutouts,
}

/// How stacked layout hides conflation seams between abutting shapes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Seam {
    /// Offset backing edges outward under the neighbor painted on top.
    #[default]
    Tuck,
    /// Thin same-color stroke along backing edges only.
    Stroke,
    /// Exact shared edges, no seam treatment.
    None,
}

/// Output SVG coordinate sizing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Sizing {
    /// Source image pixel dimensions (1:1).
    #[default]
    Source,
    /// Multiply output coordinates and viewBox by a positive factor.
    Scale(f32),
    /// Scale output coordinates and viewBox proportionally to a target width in pixels.
    Width(f32),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub preset: Preset,
    pub detail: Option<Detail>,
    pub colors: Option<Colors>,
    /// Cell size in source pixels for `Preset::Pixel` (1.0 or more, may be fractional). `None`
    /// detects the grid. Other presets ignore it.
    pub pixel_size: Option<f32>,
    /// Curve smoothing, 0 (sharp) ..= 1 (smooth).
    pub smooth: Option<f32>,
    pub background: Background,
    pub layout: Layout,
    /// Solid fills only: no gradients, and line art keeps filled ink instead of centerline
    /// strokes. Overrides `gradients` and `strokes`.
    pub flat: bool,
    /// Fit gradient fills. `None` enables them for the shaded and photo presets.
    pub gradients: Option<bool>,
    /// Trace thin ink as centerline strokes (stacked layout only). `None` enables them for
    /// the line art preset.
    pub strokes: Option<bool>,
    pub trim: bool,
    pub max_paths: Option<usize>,
    pub seam: Seam,
    /// Decimal places for SVG coordinates, strokes, and gradients (0..=4, default 2).
    pub precision: u8,
    /// Output SVG coordinate sizing.
    pub sizing: Sizing,
    /// Compact markup: no newlines or group ids, `#rgb` colors where exact, no zero `x`/`y`,
    /// and lone items carry their own fill instead of a group.
    pub minify: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            preset: Preset::default(),
            detail: None,
            colors: None,
            pixel_size: None,
            smooth: None,
            background: Background::default(),
            layout: Layout::default(),
            flat: false,
            gradients: None,
            strokes: None,
            trim: false,
            max_paths: None,
            seam: Seam::default(),
            precision: 2,
            sizing: Sizing::default(),
            minify: false,
        }
    }
}

/// Parse error for option strings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError(pub String);

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ParseError {}

macro_rules! parse_enum {
    ($ty:ty, $($name:literal => $v:expr),+ $(,)?) => {
        impl FromStr for $ty {
            type Err = ParseError;
            fn from_str(s: &str) -> Result<Self, ParseError> {
                match s.to_ascii_lowercase().as_str() {
                    $($name => Ok($v),)+
                    _ => Err(ParseError(format!(
                        "unknown value `{s}` (expected one of: {})",
                        [$($name),+].join(", ")
                    ))),
                }
            }
        }
    };
}

parse_enum!(Preset, "auto" => Preset::Auto, "icon" => Preset::Icon, "lineart" => Preset::Lineart,
    "cel" => Preset::Cel, "shaded" => Preset::Shaded, "photo" => Preset::Photo,
    "pixel" => Preset::Pixel);
parse_enum!(Detail, "low" => Detail::Low, "normal" => Detail::Normal, "high" => Detail::High,
    "ultra" => Detail::Ultra);
parse_enum!(Background, "fill" => Background::Fill, "remove" => Background::Remove,
    "keep" => Background::Keep);
parse_enum!(Layout, "stacked" => Layout::Stacked, "cutouts" => Layout::Cutouts);
parse_enum!(Seam, "tuck" => Seam::Tuck, "stroke" => Seam::Stroke, "none" => Seam::None);

impl FromStr for Colors {
    type Err = ParseError;

    /// Accepts a count (`12`) or a comma-separated hex palette (`#111827,3b82f6,#fff`).
    fn from_str(s: &str) -> Result<Self, ParseError> {
        let s = s.trim();
        if let Ok(n) = s.parse::<u16>() {
            return if (2..=256).contains(&n) {
                Ok(Colors::Max(n))
            } else {
                Err(ParseError(format!("color count {n} is outside 2..=256")))
            };
        }
        let palette = s.split(',').map(parse_hex).collect::<Result<Vec<_>, _>>()?;
        if palette.is_empty() || palette.len() > 256 {
            return Err(ParseError("fixed palette needs 1..=256 colors".into()));
        }
        Ok(Colors::Fixed(palette))
    }
}

fn parse_hex(s: &str) -> Result<[u8; 3], ParseError> {
    let h = s.trim().trim_start_matches('#');
    let bad = || ParseError(format!("invalid hex color `{s}`"));
    // Also keeps the byte slicing below on char boundaries.
    if !h.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(bad());
    }
    let nibble =
        |i: usize| u8::from_str_radix(h.get(i..i + 1).ok_or_else(bad)?, 16).map_err(|_| bad());
    match h.len() {
        3 => Ok([nibble(0)? * 17, nibble(1)? * 17, nibble(2)? * 17]),
        6 => {
            let byte = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).map_err(|_| bad());
            Ok([byte(0)?, byte(2)?, byte(4)?])
        }
        _ => Err(bad()),
    }
}

/// Fully resolved knobs for one trace. Lengths are in processing-space pixels.
#[derive(Clone, Debug)]
pub(crate) struct Params {
    pub max_colors: usize,
    pub fixed_palette: Option<Vec<[u8; 3]>>,
    /// Oklab distance under which palette entries merge.
    pub merge_de: f32,
    /// Regions smaller than this are absorbed into a neighbor.
    pub min_area: u32,
    /// Tiny regions at least `keep_area` px and this far (LumaChroma) from every neighbor survive.
    pub keep_contrast: f32,
    pub keep_area: u32,
    /// Regions up to this area are tested as anti-alias bridges between two neighbors.
    pub bridge_area: u32,
    /// Neighbors closer than this (LumaChroma) are the same paint and merge.
    pub dup_contrast: f32,
    /// Regions with `area * contrast^2` below this merge into their best neighbor.
    pub absorb_energy: f32,
    pub mrf_lambda: f32,
    pub mrf_sigma: f32,
    pub mrf_sweeps: u32,
    pub smooth: f32,
    pub fit_tol: f32,
    pub corner_cos: f32,
    pub denoise: bool,
    /// Flatten low-contrast grain with an edge-preserving filter.
    pub texture: bool,
    pub pixel_budget: usize,
    pub max_regions: usize,
    /// Widest ink (px) that line art traces as centerline strokes instead of fills.
    pub max_stroke: f32,
    pub tuck: f32,
    pub seam: Seam,
    /// Fit linear and radial gradient fills.
    pub gradients: bool,
    /// Extra detail on photographic edges and shading when the palette is adaptive.
    pub fine_detail: bool,
    /// Replace thin ink fills with centerline strokes.
    pub strokes: bool,
    /// Shared-edge raster polish of fill colors and chain geometry (ultra detail).
    pub polish: bool,
}

impl Params {
    pub fn resolve(preset: Preset, options: &Options) -> Self {
        debug_assert!(preset != Preset::Auto);
        let detail = options.detail.unwrap_or_default();
        // (colors, merge_de, min_area, lambda, smooth, fit_tol, corner_cos, denoise)
        let (colors, merge_de, min_area, lambda, smooth, fit_tol, corner_cos, denoise) =
            match preset {
                Preset::Icon => (16, 0.025, 12.0, 0.010, 0.3, 0.9, 0.62, false),
                Preset::Lineart => (6, 0.05, 8.0, 0.006, 0.4, 0.5, 0.5, false),
                Preset::Cel | Preset::Auto => (24, 0.025, 10.0, 0.008, 0.4, 0.5, 0.55, false),
                Preset::Shaded => (48, 0.018, 16.0, 0.010, 0.5, 0.65, 0.5, false),
                Preset::Photo => (80, 0.015, 24.0, 0.014, 0.5, 0.8, 0.45, true),
                // `pixel` only reads these to reduce a palette.
                Preset::Pixel => (256, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, false),
            };
        // Flat-paint presets merge near-duplicate neighbors; gradient presets keep their bands,
        // and photos keep fine low-contrast detail that gradients then smooth.
        let (dup_contrast, energy_s) = match preset {
            Preset::Icon | Preset::Lineart => (0.05, 1.0),
            Preset::Cel | Preset::Auto => (0.045, 1.0),
            Preset::Shaded => (0.0, 0.3),
            Preset::Photo => (0.0, 0.04),
            Preset::Pixel => (0.0, 0.0),
        };
        let (bridge_area, absorb_energy) = match detail {
            Detail::Low => (48, 1.6),
            Detail::Normal => (32, 0.8),
            Detail::High => (24, 0.5),
            Detail::Ultra => (16, 0.35),
        };
        // (color scale, merge scale, area scale, fit scale, keep_area, budget, regions)
        let (cs, ms, area_s, fit_s, keep_area, budget, regions): (
            f32,
            f32,
            f32,
            f32,
            u32,
            usize,
            usize,
        ) = match detail {
            Detail::Low => (0.5, 1.4, 3.0, 1.8, 0, 600_000, 1_500),
            Detail::Normal => (1.0, 1.0, 1.0, 1.0, 0, 2_000_000, 6_000),
            Detail::High => (1.5, 0.85, 0.5, 0.8, 4, 4_000_000, 15_000),
            Detail::Ultra => (2.0, 0.7, 0.3, 0.56, 2, 8_000_000, 40_000),
        };
        let (max_colors, fixed_palette) = match &options.colors {
            Some(Colors::Max(n)) => (*n as usize, None),
            Some(Colors::Fixed(p)) => (p.len(), Some(p.clone())),
            None => (((colors as f32 * cs).round() as usize).clamp(2, 256), None),
        };
        // Finer detail keeps closer paints apart; a fixed palette's colors are all deliberate.
        let dup_contrast = if fixed_palette.is_some() {
            0.0
        } else {
            dup_contrast * ms
        };
        let gradients = !options.flat
            && options
                .gradients
                .unwrap_or(matches!(preset, Preset::Shaded | Preset::Photo));
        let fine_detail = preset == Preset::Photo
            && detail == Detail::Ultra
            && gradients
            && fixed_palette.is_none();
        Self {
            max_colors,
            fixed_palette,
            merge_de: merge_de * ms,
            min_area: (min_area * area_s).round().max(1.0) as u32,
            // Preserve small highlights and short ink tips at photographic contrast.
            keep_contrast: if fine_detail { 0.12 } else { 0.22 },
            keep_area,
            bridge_area,
            dup_contrast,
            absorb_energy: absorb_energy * energy_s,
            mrf_lambda: lambda,
            mrf_sigma: if fine_detail { 0.045 } else { 0.06 },
            mrf_sweeps: 4,
            smooth: options.smooth.unwrap_or(smooth).clamp(0.0, 1.0),
            fit_tol: fit_tol * fit_s,
            corner_cos,
            denoise,
            texture: !denoise && preset != Preset::Pixel,
            pixel_budget: budget,
            max_regions: options.max_paths.unwrap_or(regions).max(1),
            max_stroke: 12.0,
            tuck: 0.8,
            seam: options.seam,
            gradients,
            fine_detail,
            strokes: !options.flat
                && options.layout == Layout::Stacked
                && options.strokes.unwrap_or(preset == Preset::Lineart),
            polish: detail == Detail::Ultra && preset != Preset::Pixel,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_colors() {
        assert_eq!("12".parse::<Colors>(), Ok(Colors::Max(12)));
        assert_eq!(
            "#111827,3b82f6,#fff".parse::<Colors>(),
            Ok(Colors::Fixed(vec![
                [0x11, 0x18, 0x27],
                [0x3b, 0x82, 0xf6],
                [255, 255, 255]
            ]))
        );
        assert!("1".parse::<Colors>().is_err());
        assert!("#12345".parse::<Colors>().is_err());
        // Multibyte input must error, not panic on a char boundary.
        assert!("#1é234".parse::<Colors>().is_err());
        assert!("#+f+f+f".parse::<Colors>().is_err());
    }

    #[test]
    fn fine_detail_requires_photo_ultra_with_gradients_and_an_adaptive_palette() {
        let mut options = Options {
            detail: Some(Detail::Ultra),
            ..Options::default()
        };
        let fine = |p, opts: &Options| Params::resolve(p, opts).fine_detail;
        assert!(fine(Preset::Photo, &options));
        assert!(!fine(Preset::Shaded, &options));
        options.detail = Some(Detail::High);
        assert!(!fine(Preset::Photo, &options));
        options.detail = Some(Detail::Ultra);
        options.gradients = Some(false);
        assert!(!fine(Preset::Photo, &options));
        options.gradients = Some(true);
        options.flat = true;
        assert!(!fine(Preset::Photo, &options));
        options.flat = false;
        options.colors = Some(Colors::Fixed(vec![[0; 3], [255; 3]]));
        assert!(!fine(Preset::Photo, &options));
    }

    #[test]
    fn gradient_and_stroke_overrides() {
        let resolve = |preset, flat, gradients, strokes, layout| {
            let p = Params::resolve(
                preset,
                &Options {
                    flat,
                    gradients,
                    strokes,
                    layout,
                    ..Options::default()
                },
            );
            (p.gradients, p.strokes)
        };
        let stacked = Layout::Stacked;
        // Preset defaults.
        assert_eq!(
            resolve(Preset::Shaded, false, None, None, stacked),
            (true, false)
        );
        assert_eq!(
            resolve(Preset::Lineart, false, None, None, stacked),
            (false, true)
        );
        // Explicit values win over the preset.
        let (on, off) = (Some(true), Some(false));
        assert_eq!(resolve(Preset::Icon, false, on, on, stacked), (true, true));
        assert_eq!(
            resolve(Preset::Photo, false, off, None, stacked),
            (false, false)
        );
        assert_eq!(
            resolve(Preset::Lineart, false, None, off, stacked),
            (false, false)
        );
        // `flat` beats both, and cutouts never stroke.
        assert_eq!(
            resolve(Preset::Photo, true, on, on, stacked),
            (false, false)
        );
        assert_eq!(
            resolve(Preset::Lineart, false, None, on, Layout::Cutouts),
            (false, false)
        );
    }

    #[test]
    fn dup_contrast_scales_with_detail_and_fixed_palette_disables_it() {
        let dup = |detail, colors| {
            let options = Options {
                detail: Some(detail),
                colors,
                ..Options::default()
            };
            Params::resolve(Preset::Cel, &options).dup_contrast
        };
        let levels =
            [Detail::Low, Detail::Normal, Detail::High, Detail::Ultra].map(|d| dup(d, None));
        assert!(levels.windows(2).all(|p| p[0] > p[1]), "{levels:?}");
        assert_eq!(levels[1], 0.045);
        let fixed = Some(Colors::Fixed(vec![[0x37; 3], [0x42; 3]]));
        assert_eq!(dup(Detail::Normal, fixed), 0.0);
    }

    #[test]
    fn parses_enums_case_insensitively() {
        assert_eq!("Ultra".parse::<Detail>(), Ok(Detail::Ultra));
        assert_eq!("cutouts".parse::<Layout>(), Ok(Layout::Cutouts));
        assert!("wat".parse::<Preset>().is_err());
    }
}
