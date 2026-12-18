use std::io::{BufRead, Seek, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::Parser;
use etch::{Background, Colors, Detail, Image, Layout, Options, Preset, Seam, Sizing};
use image::{DynamicImage, ImageDecoder, ImageReader, metadata::Orientation};
use rayon::prelude::*;

/// Trace raster images into SVG. Several inputs are traced in parallel.
#[derive(Parser, Debug)]
#[command(name = "etch", version)]
struct Cli {
    #[arg(required = true)]
    inputs: Vec<PathBuf>,

    /// SVG file (`-` for stdout), or a directory when tracing several inputs. Defaults to `<input>.svg`
    #[arg(short, long)]
    out: Option<PathBuf>,

    /// auto, icon, lineart, cel, shaded, photo, or pixel. `auto` picks options per image
    #[arg(short, long, default_value = "auto")]
    preset: Preset,

    /// Cell size in source pixels for the pixel preset (>= 1; auto when omitted)
    #[arg(long, value_name = "PX", value_parser = parse_pixel_size)]
    pixel_size: Option<f32>,

    /// low, normal, high, or ultra
    #[arg(short, long)]
    detail: Option<Detail>,

    /// Max colors (2–256, e.g. `8`) or fixed hex palette (`#111827,#3b82f6,#fff`)
    #[arg(short, long, value_name = "N|HEX,...")]
    colors: Option<Colors>,

    /// Curve smoothing (0 = sharp, 1 = smooth)
    #[arg(short, long, value_parser = parse_unit)]
    smooth: Option<f32>,

    /// Background: fill (backdrop rect), remove (transparent), or keep (trace as shapes)
    #[arg(long, default_value = "fill")]
    bg: Background,

    /// stacked (painter's order, seam-free) or cutouts (exact zero-overlap compound paths)
    #[arg(long, default_value = "stacked")]
    layout: Layout,

    /// Solid fills only
    #[arg(long)]
    flat: bool,

    /// Override the preset's gradient fitting (on or off)
    #[arg(long, value_parser = parse_toggle)]
    gradients: Option<bool>,

    /// Override the preset's centerline strokes in stacked mode (on or off)
    #[arg(long, value_parser = parse_toggle)]
    strokes: Option<bool>,

    /// Crop the SVG viewBox tightly around the visible shapes
    #[arg(long)]
    trim: bool,

    /// Scale output SVG coordinates and viewBox by a positive factor
    #[arg(long, value_name = "FACTOR", value_parser = parse_positive, conflicts_with = "width")]
    scale: Option<f32>,

    /// Scale output SVG proportionally to this width in pixels
    #[arg(long, value_name = "PX", value_parser = parse_positive, conflicts_with = "scale")]
    width: Option<f32>,

    /// Decimal places for SVG coordinates (0–4)
    #[arg(long, default_value_t = 2, value_parser = parse_precision)]
    precision: u8,

    /// Compact SVG markup: no newlines or group ids, short hex colors, no zero x/y
    #[arg(long)]
    minify: bool,

    /// Upper bound on traced regions; small regions merge until it fits
    #[arg(long)]
    max_paths: Option<usize>,

    /// Seam treatment for stacked layout: tuck, stroke, or none
    #[arg(long, default_value = "tuck")]
    seam: Seam,

    /// Print per-stage timings to stderr
    #[arg(short, long)]
    timings: bool,
}

fn parse_toggle(s: &str) -> Result<bool, String> {
    match s {
        "on" => Ok(true),
        "off" => Ok(false),
        _ => Err(format!("expected on or off, got `{s}`")),
    }
}

fn parse_unit(s: &str) -> Result<f32, String> {
    match s.parse::<f32>() {
        Ok(v) if (0.0..=1.0).contains(&v) => Ok(v),
        _ => Err(format!("`{s}` is not a number in 0..=1")),
    }
}

fn parse_positive(s: &str) -> Result<f32, String> {
    match s.parse::<f32>() {
        Ok(v) if v.is_finite() && v > 0.0 => Ok(v),
        _ => Err(format!("`{s}` must be a positive number")),
    }
}

fn parse_pixel_size(s: &str) -> Result<f32, String> {
    match s.parse::<f32>() {
        Ok(v) if v.is_finite() && v >= 1.0 => Ok(v),
        _ => Err(format!("`{s}` must be a number >= 1")),
    }
}

fn parse_precision(s: &str) -> Result<u8, String> {
    match s.parse::<u8>() {
        Ok(v) if v <= 4 => Ok(v),
        _ => Err(format!("`{s}` must be an integer in 0..=4")),
    }
}

enum Target {
    Stdout,
    File(PathBuf),
}

fn targets(cli: &Cli) -> Result<Vec<Target>> {
    let beside = |input: &Path| Target::File(input.with_extension("svg"));
    let into_dir = |dir: &Path, input: &Path| {
        let stem = input.file_stem().unwrap_or_default();
        Target::File(dir.join(stem).with_extension("svg"))
    };
    let many = cli.inputs.len() > 1;
    Ok(match &cli.out {
        None => cli.inputs.iter().map(|i| beside(i)).collect(),
        Some(o) if o.as_os_str() == "-" => {
            if many {
                bail!("`-o -` takes a single input");
            }
            vec![Target::Stdout]
        }
        Some(o) if many || o.is_dir() => {
            std::fs::create_dir_all(o).with_context(|| format!("creating {}", o.display()))?;
            cli.inputs.iter().map(|i| into_dir(o, i)).collect()
        }
        Some(o) => vec![Target::File(o.clone())],
    })
}

fn decode_reader<R: BufRead + Seek>(reader: ImageReader<R>) -> Result<Image> {
    let mut decoder = reader.with_guessed_format()?.into_decoder()?;
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut img = DynamicImage::from_decoder(decoder)?;
    img.apply_orientation(orientation);
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    Ok(Image::new(w, h, rgba.into_raw())?)
}

fn load(path: &Path) -> Result<Image> {
    let reader = ImageReader::open(path).with_context(|| format!("reading {}", path.display()))?;
    decode_reader(reader).with_context(|| format!("decoding {}", path.display()))
}

fn ms(d: Duration) -> String {
    format!("{:.1}ms", d.as_secs_f64() * 1000.0)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let sizing = match (cli.scale, cli.width) {
        (Some(k), None) => Sizing::Scale(k),
        (None, Some(w)) => Sizing::Width(w),
        _ => Sizing::Source,
    };
    let options = Options {
        preset: cli.preset,
        pixel_size: cli.pixel_size,
        detail: cli.detail,
        colors: cli.colors.clone(),
        smooth: cli.smooth,
        background: cli.bg,
        layout: cli.layout,
        flat: cli.flat,
        gradients: cli.gradients,
        strokes: cli.strokes,
        trim: cli.trim,
        max_paths: cli.max_paths,
        seam: cli.seam,
        precision: cli.precision,
        sizing,
        minify: cli.minify,
    };
    let targets = targets(&cli)?;
    let failures: Vec<String> = cli
        .inputs
        .par_iter()
        .zip(targets)
        .filter_map(|(input, target)| {
            let run = || -> Result<()> {
                let started = Instant::now();
                let image = load(input)?;
                let decoded = started.elapsed();
                let out = etch::trace(&image, &options);
                match &target {
                    Target::Stdout => std::io::stdout().lock().write_all(out.svg.as_bytes())?,
                    Target::File(p) => std::fs::write(p, &out.svg).with_context(|| format!("writing {}", p.display()))?,
                }
                if cli.timings {
                    let stages: Vec<String> =
                        out.timings.iter().map(|(name, d)| format!("{name} {}", ms(*d))).collect();
                    let s = &out.stats;
                    eprintln!(
                        "{}: decode {}, {}, total {} | {:?} {}x{} colors {} regions {} paths {} cubic {} line {} gradients {}",
                        input.display(),
                        ms(decoded),
                        stages.join(", "),
                        ms(started.elapsed()),
                        s.preset,
                        s.work_size.0,
                        s.work_size.1,
                        s.colors,
                        s.regions,
                        s.paths,
                        s.cubics,
                        s.lines,
                        s.gradients,
                    );
                }
                Ok(())
            };
            run().err().map(|e| format!("{}: {e:#}", input.display()))
        })
        .collect();
    for f in &failures {
        eprintln!("error: {f}");
    }
    if failures.is_empty() {
        Ok(())
    } else {
        bail!("{} of {} inputs failed", failures.len(), cli.inputs.len())
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use image::{ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};

    use super::*;

    #[test]
    fn decodes_supported_formats() {
        let src = RgbaImage::from_fn(12, 8, |x, y| {
            if (x + y) % 2 == 0 {
                Rgba([230, 57, 70, 255])
            } else {
                Rgba([59, 130, 246, 255])
            }
        });
        let rgb = DynamicImage::ImageRgba8(src.clone()).to_rgb8();
        for format in [
            ImageFormat::Png,
            ImageFormat::Jpeg,
            ImageFormat::WebP,
            ImageFormat::Bmp,
            ImageFormat::Gif,
            ImageFormat::Tiff,
        ] {
            let mut bytes = Vec::new();
            if format == ImageFormat::Jpeg {
                rgb.write_to(&mut Cursor::new(&mut bytes), format).unwrap();
            } else {
                src.write_to(&mut Cursor::new(&mut bytes), format).unwrap();
            }
            let img = decode_reader(ImageReader::new(Cursor::new(bytes)))
                .unwrap_or_else(|e| panic!("failed to decode {format:?}: {e:#}"));
            assert_eq!((img.width(), img.height()), (12, 8), "{format:?}");
        }
    }

    #[test]
    fn applies_exif_orientation() {
        // 32x16 image: left half white, right half dark blue.
        let src = RgbImage::from_fn(32, 16, |x, _| {
            if x < 16 {
                Rgb([255, 255, 255])
            } else {
                Rgb([20, 40, 120])
            }
        });
        let mut jpeg = Vec::new();
        src.write_to(&mut Cursor::new(&mut jpeg), ImageFormat::Jpeg)
            .unwrap();
        assert_eq!(&jpeg[..2], &[0xFF, 0xD8]);

        // Minimal EXIF APP1 segment setting Orientation = 6 (90 deg clockwise).
        #[rustfmt::skip]
        let exif_app1: &[u8] = &[
            0xFF, 0xE1,             // APP1 marker
            0x00, 0x22,             // length = 34 bytes
            b'E', b'x', b'i', b'f', 0x00, 0x00,
            b'M', b'M',             // big-endian TIFF
            0x00, 0x2A,             // TIFF magic
            0x00, 0x00, 0x00, 0x08, // IFD0 offset = 8
            0x00, 0x01,             // 1 entry
            0x01, 0x12,             // tag: Orientation
            0x00, 0x03,             // type: SHORT
            0x00, 0x00, 0x00, 0x01, // count: 1
            0x00, 0x06, 0x00, 0x00, // value: 6 (Rotate90 CW)
            0x00, 0x00, 0x00, 0x00, // next IFD: 0
        ];
        let mut rotated = Vec::with_capacity(jpeg.len() + exif_app1.len());
        rotated.extend_from_slice(&jpeg[..2]);
        rotated.extend_from_slice(exif_app1);
        rotated.extend_from_slice(&jpeg[2..]);

        let img = decode_reader(ImageReader::new(Cursor::new(rotated))).unwrap();
        assert_eq!((img.width(), img.height()), (16, 32));

        // After 90 deg CW rotation, the dark right half becomes the bottom half (y >= 16).
        let out = etch::trace(
            &img,
            &Options {
                preset: Preset::Icon,
                background: Background::Remove,
                trim: true,
                ..Options::default()
            },
        );
        assert!(
            out.svg.contains(r#"viewBox="0 16 16 16""#)
                || out.svg.contains(r#"viewBox="0 15 16 17""#),
            "{}",
            &out.svg[..out.svg.len().min(200)]
        );
    }

    #[test]
    fn cli_preset() {
        let cli = Cli::try_parse_from(["etch", "a.png"]).unwrap();
        assert_eq!(cli.preset, Preset::Auto);
        let cli = Cli::try_parse_from(["etch", "-p", "pixel", "a.png"]).unwrap();
        assert_eq!(cli.preset, Preset::Pixel);
    }

    #[test]
    fn cli_pixel_size() {
        let parse = |size: &str| {
            Cli::try_parse_from(["etch", &format!("--pixel-size={size}"), "a.png"])
                .map(|cli| cli.pixel_size)
        };
        assert_eq!(parse("4").unwrap(), Some(4.0));
        assert_eq!(parse("4.5").unwrap(), Some(4.5));
        let cli = Cli::try_parse_from(["etch", "a.png"]).unwrap();
        assert_eq!(cli.pixel_size, None);
        for size in ["0", "0.5", "-2", "NaN", "inf"] {
            let error = parse(size).unwrap_err().to_string();
            assert!(error.contains("must be a number >= 1"), "{size}: {error}");
        }
    }

    #[test]
    fn cli_paint_overrides() {
        let cli = Cli::try_parse_from(["etch", "a.png"]).unwrap();
        assert_eq!((cli.gradients, cli.strokes), (None, None));
        let cli = Cli::try_parse_from(["etch", "--gradients", "on", "--strokes", "off", "a.png"])
            .unwrap();
        assert_eq!((cli.gradients, cli.strokes), (Some(true), Some(false)));
        assert!(Cli::try_parse_from(["etch", "--strokes", "yes", "a.png"]).is_err());
    }

    #[test]
    fn cli_sizing_precision_and_minify() {
        let cli =
            Cli::try_parse_from(["etch", "--scale", "2.5", "--precision", "1", "a.png"]).unwrap();
        assert_eq!(cli.scale, Some(2.5));
        assert_eq!(cli.width, None);
        assert_eq!(cli.precision, 1);

        let cli = Cli::try_parse_from(["etch", "--width", "512", "a.png"]).unwrap();
        assert_eq!(cli.scale, None);
        assert_eq!(cli.width, Some(512.0));
        assert_eq!(cli.precision, 2);
        assert!(!cli.minify);

        let cli = Cli::try_parse_from(["etch", "--minify", "a.png"]).unwrap();
        assert!(cli.minify);

        assert!(Cli::try_parse_from(["etch", "--scale", "2", "--width", "512", "a.png"]).is_err());
        assert!(Cli::try_parse_from(["etch", "--scale", "0", "a.png"]).is_err());
        assert!(Cli::try_parse_from(["etch", "--width", "-10", "a.png"]).is_err());
        assert!(Cli::try_parse_from(["etch", "--precision", "5", "a.png"]).is_err());
    }
}
