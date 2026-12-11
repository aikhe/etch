//! Image statistics, automatic preset choice, resolution budgeting, and edge-preserving denoise.

use crate::Image;
use crate::options::Preset;
use crate::par;

/// Opaque RGB working raster. Pixels with alpha below 128 are transparent.
#[derive(Clone, Debug)]
pub struct Raster {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<[u8; 3]>,
    pub opaque: Vec<bool>,
}

impl Raster {
    pub fn from_image(img: &Image) -> Self {
        let n = img.width as usize * img.height as usize;
        let mut rgb = Vec::with_capacity(n);
        let mut opaque = Vec::with_capacity(n);
        for px in img.rgba.chunks_exact(4) {
            rgb.push([px[0], px[1], px[2]]);
            opaque.push(px[3] >= 128);
        }
        Self {
            width: img.width as usize,
            height: img.height as usize,
            rgb,
            opaque,
        }
    }
}

/// Global statistics that drive `Preset::Auto`.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Fraction of pixels with alpha below 128.
    pub transparency: f32,
    /// Fraction of opaque pixels covered by the k most common exact colors.
    pub top2: f32,
    pub top8: f32,
    pub top16: f32,
    pub top64: f32,
    /// Fraction of pixels with a strong luma gradient.
    pub edge_density: f32,
    /// Median absolute Laplacian of luma (8-bit units), a robust noise estimate.
    pub noise: f32,
    /// Top-16 coverage with colors binned to 4 bits per channel, robust to compression noise.
    pub coarse_top16: f32,
    /// Mean luma step across 8x8 block seams over the mean step inside blocks; ~1 for clean
    /// images, well above 1 for JPEG-compressed ones.
    pub blockiness: f32,
}

impl Stats {
    /// Few flat colors buried under compression noise (e.g. a JPEG of an icon).
    pub fn noisy_flat(&self) -> bool {
        self.blockiness > 1.25 && self.coarse_top16 >= 0.85 && self.top16 < 0.9
    }

    /// Flat fills spread over many near-identical shades (e.g. resampled or AI-drawn cel art):
    /// few colors once binned, with no grain inside the fills.
    pub fn flat_shades(&self) -> bool {
        self.coarse_top16 >= 0.95 && self.noise < 1.5
    }
}

pub fn analyze(r: &Raster) -> Stats {
    let (w, h) = (r.width, r.height);
    let n = w * h;
    let step = ((n as f64 / 262_144.0).sqrt().ceil() as usize).max(1);
    let luma = |x: usize, y: usize| {
        let c = r.rgb[y * w + x];
        0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32
    };

    let mut colors: Vec<u32> = Vec::with_capacity(n / (step * step) + w);
    let mut coarse = vec![0u32; 1 << 12];
    let (mut sampled, mut transparent, mut edges) = (0u32, 0u32, 0u32);
    let mut laplacians = Vec::new();
    for y in (0..h).step_by(step) {
        for x in (0..w).step_by(step) {
            sampled += 1;
            let i = y * w + x;
            if !r.opaque[i] {
                transparent += 1;
                continue;
            }
            let c = r.rgb[i];
            colors.push(u32::from_be_bytes([0, c[0], c[1], c[2]]));
            coarse[((c[0] as usize >> 4) << 8)
                | ((c[1] as usize >> 4) << 4)
                | (c[2] as usize >> 4)] += 1;
            if x > 0 && y > 0 && x + 1 < w && y + 1 < h {
                let gx = luma(x + 1, y) - luma(x - 1, y);
                let gy = luma(x, y + 1) - luma(x, y - 1);
                if gx.abs() + gy.abs() > 48.0 {
                    edges += 1;
                }
                let lap = 4.0 * luma(x, y)
                    - luma(x + 1, y)
                    - luma(x - 1, y)
                    - luma(x, y + 1)
                    - luma(x, y - 1);
                laplacians.push(lap.abs());
            }
        }
    }
    let opaque = (sampled - transparent).max(1) as f32;
    // Exact color counts from runs of the sorted samples, most common first.
    colors.sort_unstable();
    let mut sorted: Vec<u32> = colors
        .chunk_by(|a, b| a == b)
        .map(|r| r.len() as u32)
        .collect();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    coarse.sort_unstable_by(|a, b| b.cmp(a));
    let top = |k: usize| sorted.iter().take(k).sum::<u32>() as f32 / opaque;
    let noise = if laplacians.is_empty() {
        0.0
    } else {
        let mid = laplacians.len() / 2;
        *laplacians.select_nth_unstable_by(mid, f32::total_cmp).1
    };
    Stats {
        transparency: transparent as f32 / sampled.max(1) as f32,
        top2: top(2),
        top8: top(8),
        top16: top(16),
        top64: top(64),
        edge_density: edges as f32 / opaque,
        noise,
        coarse_top16: coarse.iter().take(16).sum::<u32>() as f32 / opaque,
        blockiness: blockiness(r),
    }
}

/// Ratio of mean horizontal luma steps that cross an 8-pixel block seam to those that do not.
fn blockiness(r: &Raster) -> f32 {
    let (w, h) = (r.width, r.height);
    if w < 32 || h < 32 {
        return 1.0;
    }
    let step = (h / 256).max(1);
    let (mut seam, mut inner) = ([0f64; 2], [0f64; 2]);
    for y in (0..h).step_by(step) {
        for x in 0..w - 1 {
            let (i, j) = (y * w + x, y * w + x + 1);
            if !r.opaque[i] || !r.opaque[j] {
                continue;
            }
            let d = (crate::color::luma(r.rgb[i]) - crate::color::luma(r.rgb[j])).abs() as f64;
            // Steps that are real edges would swamp the compression signal.
            if d > 0.12 {
                continue;
            }
            let acc = if x % 8 == 7 { &mut seam } else { &mut inner };
            acc[0] += d;
            acc[1] += 1.0;
        }
    }
    if seam[1] < 1.0 || inner[1] < 1.0 || inner[0] < 1e-9 {
        return 1.0;
    }
    ((seam[0] / seam[1]) / (inner[0] / inner[1])) as f32
}

/// Preset for `Preset::Auto`. A photo carries grain: many exact colors alone are smooth
/// shading, and flat art may spread each fill over near-identical shades.
pub fn choose_preset(s: &Stats) -> Preset {
    if s.noisy_flat() {
        return if s.edge_density < 0.12 {
            Preset::Icon
        } else {
            Preset::Cel
        };
    }
    if s.top2 >= 0.88 && s.top16 >= 0.95 {
        Preset::Lineart
    } else if s.top16 >= 0.9 || s.flat_shades() {
        // Few-color art cut out on transparency is almost always an icon or sticker.
        if (s.top8 >= 0.96 && s.edge_density < 0.08) || s.transparency > 0.05 {
            Preset::Icon
        } else {
            Preset::Cel
        }
    } else if s.noise >= 3.0 || (s.top64 < 0.3 && s.noise >= 1.0) {
        Preset::Photo
    } else {
        Preset::Shaded
    }
}

/// Area-averages the image down so it fits `budget` pixels. Returns the factor that maps
/// processing coordinates back to source coordinates (1.0 when untouched).
pub fn fit_budget(r: Raster, budget: usize) -> (Raster, f32) {
    let n = r.width * r.height;
    if n <= budget {
        return (r, 1.0);
    }
    let f = (n as f64 / budget as f64).sqrt();
    let dw = ((r.width as f64 / f).round() as usize).max(1);
    let dh = ((r.height as f64 / f).round() as usize).max(1);
    let scale = r.width as f32 / dw as f32;
    (area_resize(&r, dw, dh), scale)
}

/// Separable box-area resampling on premultiplied color, exact for fractional footprints.
pub fn area_resize(r: &Raster, dw: usize, dh: usize) -> Raster {
    let (sw, sh) = (r.width, r.height);
    let weights = |s: usize, d: usize| -> Vec<Vec<(usize, f32)>> {
        let ratio = s as f64 / d as f64;
        (0..d)
            .map(|i| {
                let (a, b) = (i as f64 * ratio, (i + 1) as f64 * ratio);
                let mut taps = Vec::new();
                let mut k = a.floor() as usize;
                while (k as f64) < b && k < s {
                    let lo = a.max(k as f64);
                    let hi = b.min(k as f64 + 1.0);
                    if hi > lo {
                        taps.push((k, ((hi - lo) / ratio) as f32));
                    }
                    k += 1;
                }
                taps
            })
            .collect()
    };
    let (wx, wy) = (weights(sw, dw), weights(sh, dh));
    let mut horiz = vec![[0f32; 4]; dw * sh];
    par::chunks_mut(&mut horiz, dw, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            for &(k, t) in &wx[x] {
                // Premultiply on demand instead of expanding the entire input to float RGBA.
                let i = y * sw + k;
                if r.opaque[i] {
                    let p = r.rgb[i];
                    for c in 0..3 {
                        o[c] += p[c] as f32 * t;
                    }
                    o[3] += t;
                }
            }
        }
    });
    let mut out = vec![[0f32; 4]; dw * dh];
    par::chunks_mut(&mut out, dw, |y, row| {
        for &(k, t) in &wy[y] {
            for (x, o) in row.iter_mut().enumerate() {
                let p = horiz[k * dw + x];
                for c in 0..4 {
                    o[c] += p[c] * t;
                }
            }
        }
    });
    let mut rgb = Vec::with_capacity(dw * dh);
    let mut opaque = Vec::with_capacity(dw * dh);
    for p in out {
        let a = p[3];
        opaque.push(a >= 0.5);
        let inv = if a > 1e-6 { 1.0 / a } else { 0.0 };
        rgb.push([0, 1, 2].map(|c| (p[c] * inv).round().clamp(0.0, 255.0) as u8));
    }
    Raster {
        width: dw,
        height: dh,
        rgb,
        opaque,
    }
}

/// Separable bilateral filter: smooths noise within flat areas without crossing color edges.
pub fn bilateral(r: &mut Raster, sigma_s: f32, sigma_r: f32) {
    let radius = (2.0 * sigma_s).ceil() as isize;
    let spatial: Vec<f32> = (-radius..=radius)
        .map(|d| (-(d * d) as f32 / (2.0 * sigma_s * sigma_s)).exp())
        .collect();
    // Range weights by integer squared RGB distance, cut off where they fall below 1e-4.
    let inv_r = 1.0 / (2.0 * sigma_r * sigma_r);
    let cutoff = ((1e4f32.ln() / inv_r) as usize).min(3 * 255 * 255);
    let range: Vec<f32> = (0..=cutoff)
        .map(|d2| (-(d2 as f32) * inv_r).exp())
        .collect();
    let (w, h) = (r.width, r.height);
    let all_opaque = r.opaque.iter().all(|&o| o);
    let pass = |src: &[[u8; 3]], opaque: &[bool], horizontal: bool| -> Vec<[u8; 3]> {
        let mut out = src.to_vec();
        let stride = if horizontal { 1 } else { w as isize };
        let len = if horizontal { w } else { h } as isize;
        par::chunks_mut(&mut out, w, |y, row| {
            for (x, o) in row.iter_mut().enumerate() {
                let i = y * w + x;
                if !opaque[i] {
                    continue;
                }
                let c0 = src[i];
                // Taps inside the image along the pass direction.
                let at = if horizontal { x } else { y } as isize;
                let (lo, hi) = (-radius.min(at), radius.min(len - 1 - at));
                let tap = |d: isize| (i as isize + d * stride) as usize;
                let usable = |j: usize| all_opaque || opaque[j];
                // A full window of one opaque color filters to itself.
                if lo == -radius
                    && hi == radius
                    && (lo..=hi).all(|d| src[tap(d)] == c0 && usable(tap(d)))
                {
                    continue;
                }
                let mut acc = [0f32; 3];
                let mut wsum = 0f32;
                for d in lo..=hi {
                    let j = tap(d);
                    if !usable(j) {
                        continue;
                    }
                    let c = src[j];
                    let dist2 = (c[0] as i32 - c0[0] as i32).pow(2)
                        + (c[1] as i32 - c0[1] as i32).pow(2)
                        + (c[2] as i32 - c0[2] as i32).pow(2);
                    let Some(&rw) = range.get(dist2 as usize) else {
                        continue;
                    };
                    let wt = spatial[(d + radius) as usize] * rw;
                    acc[0] += wt * c[0] as f32;
                    acc[1] += wt * c[1] as f32;
                    acc[2] += wt * c[2] as f32;
                    wsum += wt;
                }
                *o = acc.map(|v| (v / wsum).round().clamp(0.0, 255.0) as u8);
            }
        });
        out
    };
    let tmp = pass(&r.rgb, &r.opaque, true);
    r.rgb = pass(&tmp, &r.opaque, false);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raster(w: usize, h: usize, mut f: impl FnMut(usize, usize) -> [u8; 3]) -> Raster {
        let mut rgb = Vec::new();
        for y in 0..h {
            for x in 0..w {
                rgb.push(f(x, y));
            }
        }
        Raster {
            width: w,
            height: h,
            rgb,
            opaque: vec![true; w * h],
        }
    }

    #[test]
    fn compressed_flat_art_reads_as_icon() {
        // A disc on white with per-8x8-block offsets and faint in-block noise, as JPEG leaves it.
        let mut seed = 7u32;
        let jpeg = raster(128, 128, |x, y| {
            let (dx, dy) = (x as i32 - 64, y as i32 - 64);
            let base: [i32; 3] = if dx * dx + dy * dy < 40 * 40 {
                [40, 152, 136]
            } else {
                [252, 252, 252]
            };
            let block = ((x / 8 * 3 + y / 8 * 5) % 7) as i32 - 3;
            base.map(|c| {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let grain = (seed >> 16) as i32 % 3 - 1;
                (c + block + grain).clamp(0, 255) as u8
            })
        });
        let s = analyze(&jpeg);
        assert!(s.noisy_flat(), "{s:?}");
        assert_eq!(choose_preset(&s), Preset::Icon);
        let clean = raster(128, 128, |x, y| {
            let (dx, dy) = (x as i32 - 64, y as i32 - 64);
            if dx * dx + dy * dy < 40 * 40 {
                [40, 152, 136]
            } else {
                [252, 252, 252]
            }
        });
        assert!(!analyze(&clean).noisy_flat());
    }

    #[test]
    fn flat_shapes_pick_icon_and_noise_picks_photo() {
        let icon = raster(200, 200, |x, y| {
            if (x / 50 + y / 50) % 2 == 0 {
                [255, 255, 255]
            } else {
                [59, 130, 246]
            }
        });
        let s = analyze(&icon);
        assert!(s.noise < 0.01);
        assert_eq!(choose_preset(&s), Preset::Lineart);
        let three = raster(200, 200, |x, _| {
            [[255, 255, 255], [59, 130, 246], [230, 57, 70]][x / 67]
        });
        assert_eq!(choose_preset(&analyze(&three)), Preset::Icon);
        let mut seed = 7u32;
        let noisy = raster(200, 200, |x, y| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let n = (seed >> 16) % 40;
            [(x as u32 + n) as u8, (y as u32 + n) as u8, 128]
        });
        assert_eq!(choose_preset(&analyze(&noisy)), Preset::Photo);
    }

    #[test]
    fn shaded_cel_fills_pick_cel_and_clean_gradients_pick_shaded() {
        // Four flat fills, each drifting through ten near-identical shades within one 4-bit bin.
        let fills = [
            [18, 18, 18],
            [242, 242, 242],
            [226, 114, 98],
            [130, 130, 130],
        ];
        let cel = raster(200, 200, |x, y| {
            let shade = ((x + y) / 40) as u8;
            fills[x / 50].map(|c| c + shade)
        });
        let s = analyze(&cel);
        assert!(s.top16 < 0.9 && s.flat_shades(), "{s:?}");
        assert_eq!(choose_preset(&s), Preset::Cel);
        let gradient = raster(200, 200, |x, y| [x as u8, y as u8, 128]);
        assert_eq!(choose_preset(&analyze(&gradient)), Preset::Shaded);
    }

    #[test]
    fn area_resize_preserves_mean_and_flat_colors() {
        let r = raster(9, 9, |x, _| if x < 3 { [0, 0, 0] } else { [255, 255, 255] });
        let small = area_resize(&r, 3, 3);
        assert_eq!(small.rgb[0], [0, 0, 0]);
        assert_eq!(small.rgb[2], [255, 255, 255]);
        let (same, s) = fit_budget(r.clone(), 1000);
        assert_eq!((same.width, s), (9, 1.0));
        let (half, s) = fit_budget(raster(100, 50, |_, _| [10, 20, 30]), 1250);
        assert_eq!((half.width, half.height, s), (50, 25, 2.0));
        assert!(half.rgb.iter().all(|&c| c == [10, 20, 30]));
    }

    #[test]
    fn area_resize_ignores_hidden_rgb_at_fractional_edges() {
        let mut r = raster(3, 2, |x, _| if x == 0 { [30, 60, 90] } else { [255, 0, 0] });
        r.opaque = vec![true, false, false, true, false, false];
        let small = area_resize(&r, 2, 1);
        assert_eq!(small.opaque, [true, false]);
        assert_eq!(small.rgb, [[30, 60, 90], [0; 3]]);
    }

    #[test]
    fn bilateral_keeps_hard_edges() {
        let mut r = raster(20, 20, |x, _| {
            if x < 10 {
                [20, 20, 20]
            } else {
                [230, 230, 230]
            }
        });
        bilateral(&mut r, 1.5, 12.0);
        assert_eq!(r.rgb[9], [20, 20, 20]);
        assert_eq!(r.rgb[10], [230, 230, 230]);
    }
}
