use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::Parser;
use rayon::prelude::*;
use rtv::{Background, Colors, Detail, Image, Layout, Options, Preset, Seam};

/// Trace raster images into SVG. Several inputs are traced in parallel.
#[derive(Parser, Debug)]
#[command(name = "rtv", version)]
struct Cli {
    #[arg(required = true)]
    inputs: Vec<PathBuf>,

    /// SVG file (`-` for stdout), or a directory when tracing several inputs. Defaults to `<input>.svg`
    #[arg(short, long)]
    out: Option<PathBuf>,

    /// auto, icon, lineart, cel, shaded, or photo. `auto` picks options per image
    #[arg(short, long, default_value = "auto")]
    preset: Preset,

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

    /// Crop the SVG viewBox tightly around the visible shapes
    #[arg(long)]
    trim: bool,

    /// Upper bound on traced regions; small regions merge until it fits
    #[arg(long)]
    max_paths: Option<usize>,

    /// Seam treatment for stacked layout: tuck, stroke, or none
    #[arg(long, default_value = "tuck", hide = true)]
    seam: Seam,

    /// Print per-stage timings to stderr
    #[arg(short, long)]
    timings: bool,
}

fn parse_unit(s: &str) -> Result<f32, String> {
    match s.parse::<f32>() {
        Ok(v) if (0.0..=1.0).contains(&v) => Ok(v),
        _ => Err(format!("`{s}` is not a number in 0..=1")),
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

fn load(path: &Path) -> Result<Image> {
    let img = image::open(path)
        .with_context(|| format!("reading {}", path.display()))?
        .to_rgba8();
    let (w, h) = img.dimensions();
    Ok(Image::new(w, h, img.into_raw())?)
}

fn ms(d: Duration) -> String {
    format!("{:.1}ms", d.as_secs_f64() * 1000.0)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let options = Options {
        preset: cli.preset,
        detail: cli.detail,
        colors: cli.colors.clone(),
        smooth: cli.smooth,
        background: cli.bg,
        layout: cli.layout,
        flat: cli.flat,
        trim: cli.trim,
        max_paths: cli.max_paths,
        seam: cli.seam,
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
                let out = rtv::trace(&image, &options);
                match &target {
                    Target::Stdout => std::io::stdout().lock().write_all(out.svg.as_bytes())?,
                    Target::File(p) => std::fs::write(p, &out.svg).with_context(|| format!("writing {}", p.display()))?,
                }
                if cli.timings {
                    let stages: Vec<String> =
                        out.timings.iter().map(|(name, d)| format!("{name} {}", ms(*d))).collect();
                    let s = &out.stats;
                    eprintln!(
                        "{}: decode {}, {}, total {} | {:?} {}x{} colors {} regions {} paths {} cubic {} line {}",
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
