//! The JavaScript options object and its validation into engine options.

use std::str::FromStr;

use etch::{Colors, Options, ParseError, Sizing};
use serde::Deserialize;
use serde::de::IgnoredAny;

/// Any JavaScript value, so type errors can name the field they came from.
#[derive(Deserialize)]
#[serde(untagged)]
enum Value {
    Bool(bool),
    Number(f64),
    Text(String),
    List(Vec<Value>),
    Other(IgnoredAny),
}

/// The options object as received. Absent, `undefined` and `null` fields are `None`.
#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct RawOptions {
    preset: Option<Value>,
    pixel_size: Option<Value>,
    detail: Option<Value>,
    colors: Option<Value>,
    smooth: Option<Value>,
    background: Option<Value>,
    layout: Option<Value>,
    seam: Option<Value>,
    flat: Option<Value>,
    gradients: Option<Value>,
    strokes: Option<Value>,
    trim: Option<Value>,
    max_paths: Option<Value>,
    precision: Option<Value>,
    scale: Option<Value>,
    width: Option<Value>,
    minify: Option<Value>,
}

impl TryFrom<RawOptions> for Options {
    type Error = String;

    fn try_from(raw: RawOptions) -> Result<Self, String> {
        let defaults = Options::default();
        let positive = |name, value| {
            let valid = |v: f64| (v as f32).is_finite() && v as f32 > 0.0;
            number(name, value, "a positive number", valid)
        };
        let sizing = match (positive("scale", raw.scale)?, positive("width", raw.width)?) {
            (Some(_), Some(_)) => return Err("set `scale` or `width`, not both".into()),
            (Some(k), None) => Sizing::Scale(k as f32),
            (None, Some(w)) => Sizing::Width(w as f32),
            (None, None) => Sizing::Source,
        };
        let pixel_size = number("pixelSize", raw.pixel_size, "a number >= 1", |v| {
            (v as f32).is_finite() && v as f32 >= 1.0
        })?;
        let smooth = number("smooth", raw.smooth, "a number in 0..=1", |v| {
            (0.0..=1.0).contains(&v)
        })?;
        let max_paths = number("maxPaths", raw.max_paths, "a positive integer", |v| {
            v >= 1.0 && v.fract() == 0.0
        })?;
        let precision = number("precision", raw.precision, "an integer in 0..=4", |v| {
            (0.0..=4.0).contains(&v) && v.fract() == 0.0
        })?;
        Ok(Options {
            preset: keyword("preset", raw.preset)?.unwrap_or(defaults.preset),
            pixel_size: pixel_size.map(|v| v as f32),
            detail: keyword("detail", raw.detail)?,
            colors: colors(raw.colors)?,
            smooth: smooth.map(|v| v as f32),
            background: keyword("background", raw.background)?.unwrap_or(defaults.background),
            layout: keyword("layout", raw.layout)?.unwrap_or(defaults.layout),
            seam: keyword("seam", raw.seam)?.unwrap_or(defaults.seam),
            flat: flag("flat", raw.flat)?.unwrap_or(defaults.flat),
            gradients: flag("gradients", raw.gradients)?,
            strokes: flag("strokes", raw.strokes)?,
            trim: flag("trim", raw.trim)?.unwrap_or(defaults.trim),
            max_paths: max_paths.map(|v| v as usize),
            precision: precision.map_or(defaults.precision, |v| v as u8),
            sizing,
            minify: flag("minify", raw.minify)?.unwrap_or(defaults.minify),
        })
    }
}

fn flag(name: &str, value: Option<Value>) -> Result<Option<bool>, String> {
    match value {
        None => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(b)),
        Some(_) => Err(format!("`{name}` must be a boolean")),
    }
}

/// A number passing `valid`, which `expected` describes in the error.
fn number(
    name: &str,
    value: Option<Value>,
    expected: &str,
    valid: impl Fn(f64) -> bool,
) -> Result<Option<f64>, String> {
    match value {
        None => Ok(None),
        Some(Value::Number(n)) if valid(n) => Ok(Some(n)),
        Some(_) => Err(format!("`{name}` must be {expected}")),
    }
}

/// A string naming one of the variants of `T`.
fn keyword<T: FromStr<Err = ParseError>>(
    name: &str,
    value: Option<Value>,
) -> Result<Option<T>, String> {
    match value {
        None => Ok(None),
        Some(Value::Text(s)) => s.parse().map(Some).map_err(|e| format!("`{name}`: {e}")),
        Some(_) => Err(format!("`{name}` must be a string")),
    }
}

fn colors(value: Option<Value>) -> Result<Option<Colors>, String> {
    match value {
        None => Ok(None),
        Some(Value::Number(n)) if (2.0..=256.0).contains(&n) && n.fract() == 0.0 => {
            Ok(Some(Colors::Max(n as u16)))
        }
        Some(Value::List(list)) if (1..=256).contains(&list.len()) => {
            let palette = list.into_iter().map(hex_color).collect::<Result<_, _>>()?;
            Ok(Some(Colors::Fixed(palette)))
        }
        Some(_) => {
            Err("`colors` must be an integer in 2..=256 or an array of 1..=256 hex strings".into())
        }
    }
}

/// One `#rgb` or `#rrggbb` palette entry; the `#` is optional.
fn hex_color(value: Value) -> Result<[u8; 3], String> {
    let Value::Text(s) = value else {
        return Err("`colors` entries must be hex strings".into());
    };
    // The leading `#` keeps digit-only colors from reading as a color count.
    match format!("#{}", s.trim().trim_start_matches('#')).parse() {
        Ok(Colors::Fixed(palette)) if palette.len() == 1 => Ok(palette[0]),
        _ => Err(format!("`colors`: invalid hex color `{s}`")),
    }
}

#[cfg(test)]
mod tests {
    use etch::{Background, Detail, Layout, Preset, Seam};
    use serde_json::{Value as Json, json};

    use super::*;

    fn parse(json: Json) -> Result<Options, String> {
        let raw: Option<RawOptions> = serde_json::from_value(json).unwrap();
        Options::try_from(raw.unwrap_or_default())
    }

    #[test]
    fn absent_and_null_fields_use_defaults() {
        let nulls = json!({
            "preset": null, "pixelSize": null, "detail": null, "colors": null, "smooth": null,
            "seam": null, "flat": null, "gradients": null, "precision": null, "scale": null
        });
        for input in [json!(null), json!({}), nulls] {
            assert_eq!(parse(input), Ok(Options::default()));
        }
    }

    #[test]
    fn reads_every_field() {
        let options = parse(json!({
            "preset": "lineart", "pixelSize": 4.5, "detail": "ultra", "colors": 12, "smooth": 0.5,
            "background": "remove", "layout": "cutouts", "seam": "none", "flat": true,
            "gradients": true, "strokes": false, "trim": true, "maxPaths": 40, "precision": 0,
            "width": 512, "minify": true
        }))
        .unwrap();
        assert_eq!(
            options,
            Options {
                preset: Preset::Lineart,
                pixel_size: Some(4.5),
                detail: Some(Detail::Ultra),
                colors: Some(Colors::Max(12)),
                smooth: Some(0.5),
                background: Background::Remove,
                layout: Layout::Cutouts,
                seam: Seam::None,
                flat: true,
                gradients: Some(true),
                strokes: Some(false),
                trim: true,
                max_paths: Some(40),
                precision: 0,
                sizing: Sizing::Width(512.0),
                minify: true,
            }
        );
        let cells = parse(json!({ "pixelSize": 4 })).unwrap();
        assert_eq!(cells.pixel_size, Some(4.0));
        let scaled = parse(json!({ "scale": 2.5 })).unwrap();
        assert_eq!(scaled.sizing, Sizing::Scale(2.5));
        for (name, seam) in [("tuck", Seam::Tuck), ("stroke", Seam::Stroke)] {
            let options = parse(json!({ "preset": "pixel", "seam": name })).unwrap();
            assert_eq!((options.preset, options.seam), (Preset::Pixel, seam));
        }
    }

    #[test]
    fn fixed_palettes_accept_hex_with_or_without_hash() {
        // `123` and `000000` are colors here, not counts.
        let options = parse(json!({ "colors": ["#111827", "123", "000000", "#FFF"] })).unwrap();
        assert_eq!(
            options.colors,
            Some(Colors::Fixed(vec![
                [0x11, 0x18, 0x27],
                [0x11, 0x22, 0x33],
                [0, 0, 0],
                [255, 255, 255]
            ]))
        );
    }

    #[test]
    fn invalid_values_name_their_field() {
        let cases = [
            ("preset", json!("poster")),
            ("pixelSize", json!(0)),
            ("pixelSize", json!(0.5)),
            ("pixelSize", json!(-1)),
            ("pixelSize", json!("4")),
            ("detail", json!(3)),
            ("colors", json!(1)),
            ("colors", json!(257)),
            ("colors", json!(8.5)),
            ("colors", json!("12")),
            ("colors", json!([])),
            ("colors", json!(["#12345"])),
            ("colors", json!(["#fff,#000"])),
            ("colors", json!(["#1é234"])),
            ("colors", json!([255])),
            ("smooth", json!(1.5)),
            ("background", json!("none")),
            ("layout", json!({})),
            ("seam", json!("overlap")),
            ("seam", json!(false)),
            ("flat", json!("yes")),
            ("gradients", json!(1)),
            ("maxPaths", json!(0)),
            ("precision", json!(5)),
            ("precision", json!(1.5)),
            ("scale", json!(0)),
            ("width", json!(-10)),
        ];
        for (field, value) in cases {
            let error = parse(json!({ field: value.clone() })).expect_err(field);
            assert!(error.contains(field), "{field}={value}: {error}");
        }
        assert!(parse(json!({ "scale": 2, "width": 512 })).is_err());
    }
}
