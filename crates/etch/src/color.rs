//! Perceptual color spaces: Oklab and the hybrid luma/chroma space used for segmentation.

use std::sync::LazyLock;

use crate::par;

/// sRGB byte to linear-light lookup.
static SRGB_TO_LINEAR: LazyLock<[f32; 256]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        let c = i as f32 / 255.0;
        if c <= 0.040_45 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    })
});

pub fn srgb_to_linear(c: u8) -> f32 {
    SRGB_TO_LINEAR[c as usize]
}

#[cfg(test)]
fn linear_to_srgb(l: f32) -> f32 {
    let l = l.clamp(0.0, 1.0);
    if l <= 0.003_130_8 {
        12.92 * l
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    }
}

/// Cube root via a bit-level estimate refined by two Newton steps (~1e-6 relative error).
pub fn fast_cbrt(x: f32) -> f32 {
    if x == 0.0 {
        return 0.0;
    }
    let a = x.abs();
    let mut y = f32::from_bits(a.to_bits() / 3 + 709_921_077);
    y = (2.0 * y + a / (y * y)) / 3.0;
    y = (2.0 * y + a / (y * y)) / 3.0;
    y.copysign(x)
}

/// Björn Ottosson's Oklab: perceptual lightness `l` and opponent axes `a`, `b`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Oklab {
    pub l: f32,
    pub a: f32,
    pub b: f32,
}

impl Oklab {
    pub fn from_linear(r: f32, g: f32, b: f32) -> Self {
        let l = 0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b;
        let m = 0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b;
        let s = 0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b;
        let (l, m, s) = (fast_cbrt(l), fast_cbrt(m), fast_cbrt(s));
        Self {
            l: 0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
            a: 1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
            b: 0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
        }
    }

    pub fn from_rgb8(c: [u8; 3]) -> Self {
        Self::from_linear(
            srgb_to_linear(c[0]),
            srgb_to_linear(c[1]),
            srgb_to_linear(c[2]),
        )
    }

    #[cfg(test)]
    fn to_linear(self) -> [f32; 3] {
        let l = self.l + 0.396_337_78 * self.a + 0.215_803_76 * self.b;
        let m = self.l - 0.105_561_346 * self.a - 0.063_854_17 * self.b;
        let s = self.l - 0.089_484_18 * self.a - 1.291_485_5 * self.b;
        let (l, m, s) = (l * l * l, m * m * m, s * s * s);
        [
            4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s,
            -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s,
            -0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s,
        ]
    }

    #[cfg(test)]
    fn to_rgb8(self) -> [u8; 3] {
        self.to_linear()
            .map(|c| (linear_to_srgb(c) * 255.0).round() as u8)
    }

    pub fn dist_sq(self, o: Self) -> f32 {
        let (dl, da, db) = (self.l - o.l, self.a - o.a, self.b - o.b);
        dl * dl + da * da + db * db
    }

    pub fn dist(self, o: Self) -> f32 {
        self.dist_sq(o).sqrt()
    }
}

/// Hybrid space: Rec.601 luma for lightness (keeps sRGB anti-alias midpoints exact) plus
/// Oklab chroma for hue/saturation differences.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LumaChroma {
    pub y: f32,
    pub a: f32,
    pub b: f32,
}

impl LumaChroma {
    pub fn from_rgb8(c: [u8; 3]) -> Self {
        let lab = Oklab::from_rgb8(c);
        Self {
            y: luma(c),
            a: lab.a,
            b: lab.b,
        }
    }

    /// Converts a fractional sRGB triple (0..255 per channel), e.g. a palette centroid.
    pub fn from_rgbf(c: [f32; 3]) -> Self {
        let lin = c.map(|v| {
            let v = (v / 255.0).clamp(0.0, 1.0);
            if v <= 0.040_45 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        });
        let lab = Oklab::from_linear(lin[0], lin[1], lin[2]);
        Self {
            y: (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) / 255.0,
            a: lab.a,
            b: lab.b,
        }
    }

    pub fn dist_sq(self, o: Self) -> f32 {
        let (dy, da, db) = (self.y - o.y, self.a - o.a, self.b - o.b);
        dy * dy + da * da + db * db
    }

    pub fn dist(self, o: Self) -> f32 {
        self.dist_sq(o).sqrt()
    }
}

/// Rec.601 luma in 0..1.
pub fn luma(c: [u8; 3]) -> f32 {
    (0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32) / 255.0
}

/// Converts an RGB pixel buffer to `LumaChroma`, in parallel.
pub fn to_luma_chroma(rgb: &[[u8; 3]]) -> Vec<LumaChroma> {
    let mut out = vec![LumaChroma::default(); rgb.len()];
    par::chunks_mut(&mut out, 8192, |i, chunk| {
        let base = i * 8192;
        // Runs of one color convert once.
        let mut last: Option<([u8; 3], LumaChroma)> = None;
        for (k, o) in chunk.iter_mut().enumerate() {
            let c = rgb[base + k];
            *o = match last {
                Some((prev, v)) if prev == c => v,
                _ => LumaChroma::from_rgb8(c),
            };
            last = Some((c, *o));
        }
    });
    out
}

pub fn hex(c: [u8; 3]) -> String {
    format!("{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_cbrt_matches_std() {
        for &x in &[1e-6f32, 0.001, 0.2, 0.5, 1.0, 3.7, -0.4] {
            let rel = (fast_cbrt(x) - x.cbrt()).abs() / x.cbrt().abs();
            assert!(rel < 1e-5, "{x}: {rel}");
        }
    }

    #[test]
    fn oklab_round_trips_every_gray_and_primaries() {
        for v in 0..=255u8 {
            assert_eq!(Oklab::from_rgb8([v, v, v]).to_rgb8(), [v, v, v]);
        }
        for c in [
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [59, 130, 246],
            [244, 166, 166],
        ] {
            assert_eq!(Oklab::from_rgb8(c).to_rgb8(), c);
        }
        let white = Oklab::from_rgb8([255, 255, 255]);
        assert!((white.l - 1.0).abs() < 1e-3 && white.a.abs() < 1e-3 && white.b.abs() < 1e-3);
    }

    #[test]
    fn luma_chroma_keeps_srgb_midpoint() {
        let black = LumaChroma::from_rgb8([0, 0, 0]);
        let white = LumaChroma::from_rgb8([255, 255, 255]);
        let mid = LumaChroma::from_rgb8([128, 128, 128]);
        // An sRGB-space 50% anti-alias blend sits halfway between its endpoints.
        assert!((black.dist(mid) - white.dist(mid)).abs() < 0.01);
        // Oklab L would not: it places sRGB 128 well above the midpoint.
        let (lb, lw, lm) = (
            Oklab::from_rgb8([0; 3]),
            Oklab::from_rgb8([255; 3]),
            Oklab::from_rgb8([128; 3]),
        );
        assert!((lb.dist(lm) - lw.dist(lm)).abs() > 0.05);
    }

    #[test]
    fn luma_chroma_orders_perceptual_differences() {
        let skin = LumaChroma::from_rgb8([255, 218, 185]);
        let blush = LumaChroma::from_rgb8([244, 166, 166]);
        let near_skin = LumaChroma::from_rgb8([250, 214, 182]);
        let blue = LumaChroma::from_rgb8([59, 130, 246]);
        assert!(skin.dist(near_skin) < skin.dist(blush));
        assert!(skin.dist(blush) < skin.dist(blue));
        // Equal-luma hues still separate through chroma.
        let red = LumaChroma::from_rgb8([200, 60, 60]);
        let green = LumaChroma::from_rgb8([60, 120, 60]);
        assert!((red.y - green.y).abs() < 0.08 && red.dist(green) > 0.15);
    }
}
