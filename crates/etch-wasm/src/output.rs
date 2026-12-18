//! Serializable results. `types.d.ts` is the TypeScript view of these shapes.

use etch::{
    Curve, Geometry, Gradient, Item, Layer, P, Paint, Preset, Primitive, Scene, Seg, Stats, Trace,
};
use serde::Serialize;

#[derive(Serialize)]
pub struct SvgResult {
    svg: String,
    stats: StatsDto,
}

impl From<Trace> for SvgResult {
    fn from(trace: Trace) -> Self {
        Self {
            svg: trace.svg,
            stats: StatsDto::from(&trace.stats),
        }
    }
}

#[derive(Serialize)]
pub struct SceneResult {
    #[serde(flatten)]
    trace: SvgResult,
    palette: Vec<String>,
    scene: SceneDto,
}

impl SceneResult {
    pub fn new(trace: Trace, scene: &Scene) -> Self {
        Self {
            trace: trace.into(),
            palette: scene.palette.iter().copied().map(hex).collect(),
            scene: SceneDto::from(scene),
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct StatsDto {
    preset: &'static str,
    work_width: u32,
    work_height: u32,
    colors: usize,
    regions: usize,
    chains: usize,
    paths: usize,
    cubics: usize,
    lines: usize,
    gradients: usize,
}

impl From<&Stats> for StatsDto {
    fn from(s: &Stats) -> Self {
        Self {
            preset: match s.preset {
                Preset::Auto => "auto",
                Preset::Icon => "icon",
                Preset::Lineart => "lineart",
                Preset::Cel => "cel",
                Preset::Shaded => "shaded",
                Preset::Photo => "photo",
                Preset::Pixel => "pixel",
            },
            work_width: s.work_size.0,
            work_height: s.work_size.1,
            colors: s.colors,
            regions: s.regions,
            chains: s.chains,
            paths: s.paths,
            cubics: s.cubics,
            lines: s.lines,
            gradients: s.gradients,
        }
    }
}

type Point = [f64; 2];

/// Maps processing-space lengths and points to source pixels.
#[derive(Clone, Copy)]
enum ToSource {
    Uniform(f64),
    /// Exact `(width, height)` over `(grid_w, grid_h)`, dividing last so grid edges land exactly.
    Grid {
        w: f64,
        h: f64,
        gw: f64,
        gh: f64,
    },
}

impl ToSource {
    fn length(self, v: f32) -> f64 {
        match self {
            Self::Uniform(s) => f64::from(v) * s,
            Self::Grid { w, h, gw, gh } => f64::from(v) * 0.5 * (w / gw + h / gh),
        }
    }

    fn point(self, p: P) -> Point {
        match self {
            Self::Uniform(s) => [f64::from(p[0]) * s, f64::from(p[1]) * s],
            Self::Grid { w, h, gw, gh } => [f64::from(p[0]) * w / gw, f64::from(p[1]) * h / gh],
        }
    }
}

#[derive(Serialize)]
struct SceneDto {
    width: u32,
    height: u32,
    background: Option<PaintDto>,
    gradients: Vec<GradientDto>,
    layers: Vec<LayerDto>,
}

impl From<&Scene> for SceneDto {
    fn from(scene: &Scene) -> Self {
        let to = match scene.grid.filter(|&(w, h)| w > 0 && h > 0) {
            Some((gw, gh)) => ToSource::Grid {
                w: f64::from(scene.width),
                h: f64::from(scene.height),
                gw: f64::from(gw),
                gh: f64::from(gh),
            },
            None => ToSource::Uniform(f64::from(scene.scale)),
        };
        Self {
            width: scene.width,
            height: scene.height,
            background: scene.background.map(PaintDto::from),
            gradients: scene
                .gradients
                .iter()
                .map(|g| GradientDto::new(g, to))
                .collect(),
            layers: scene.layers.iter().map(|l| LayerDto::new(l, to)).collect(),
        }
    }
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum PaintDto {
    Solid {
        color: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        opacity: Option<f64>,
    },
    Gradient {
        index: usize,
    },
}

impl From<Paint> for PaintDto {
    fn from(paint: Paint) -> Self {
        match paint {
            Paint::Solid(c) => Self::Solid {
                color: hex(c),
                opacity: None,
            },
            Paint::Rgba([r, g, b, a]) => Self::Solid {
                color: hex([r, g, b]),
                opacity: (a < 255).then(|| f64::from(a) / 255.0),
            },
            Paint::Gradient(index) => Self::Gradient { index },
        }
    }
}

#[derive(Serialize)]
struct StopDto {
    offset: f32,
    color: String,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum GradientDto {
    Linear {
        from: Point,
        to: Point,
        stops: Vec<StopDto>,
    },
    Radial {
        center: Point,
        axes: [Point; 2],
        /// In unit circle coordinates, so unscaled; omitted for concentric gradients.
        #[serde(skip_serializing_if = "is_zero_focus")]
        focus: Point,
        stops: Vec<StopDto>,
    },
}

fn is_zero_focus(p: &Point) -> bool {
    *p == [0.0; 2]
}

impl GradientDto {
    fn new(gradient: &Gradient, scale: ToSource) -> Self {
        debug_assert!(gradient.offsets_valid(), "{:?}", gradient.stops);
        let stops = gradient
            .stops
            .iter()
            .map(|s| StopDto {
                offset: s.offset,
                color: hex(s.rgb()),
            })
            .collect();
        match gradient.geometry {
            Geometry::Linear { from, to } => Self::Linear {
                from: scale.point(from),
                to: scale.point(to),
                stops,
            },
            Geometry::Radial {
                center,
                axes,
                focus,
            } => Self::Radial {
                center: scale.point(center),
                axes: axes.map(|a| scale.point(a)),
                focus: focus.map(f64::from),
                stops,
            },
        }
    }
}

#[derive(Serialize)]
struct LayerDto {
    paint: PaintDto,
    items: Vec<ItemDto>,
}

impl LayerDto {
    fn new(layer: &Layer, to: ToSource) -> Self {
        Self {
            paint: layer.paint.into(),
            items: layer.items.iter().map(|i| ItemDto::new(i, to)).collect(),
        }
    }
}

#[derive(Serialize)]
struct ItemDto {
    evenodd: bool,
    stroke: Option<f64>,
    prim: Option<PrimitiveDto>,
    subpaths: Vec<SubpathDto>,
}

impl ItemDto {
    fn new(item: &Item, to: ToSource) -> Self {
        Self {
            evenodd: item.evenodd,
            stroke: item.stroke.map(|w| to.length(w)),
            prim: item.prim.map(|p| PrimitiveDto::new(p, to)),
            subpaths: item
                .subpaths
                .iter()
                .map(|c| SubpathDto::new(c, to))
                .collect(),
        }
    }
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum PrimitiveDto {
    Ellipse { center: Point, radius: Point },
    Rect { min: Point, max: Point, r: f64 },
}

impl PrimitiveDto {
    fn new(prim: Primitive, to: ToSource) -> Self {
        match prim {
            Primitive::Ellipse { center, radius } => Self::Ellipse {
                center: to.point(center),
                radius: to.point(radius),
            },
            Primitive::Rect { min, max, r } => Self::Rect {
                min: to.point(min),
                max: to.point(max),
                r: to.length(r),
            },
        }
    }
}

#[derive(Serialize)]
struct SubpathDto {
    start: Point,
    segs: Vec<SegDto>,
}

impl SubpathDto {
    fn new(curve: &Curve, scale: ToSource) -> Self {
        Self {
            start: scale.point(curve.start),
            segs: curve
                .segs
                .iter()
                .map(|s| match *s {
                    Seg::Line(to) => SegDto::Line {
                        to: scale.point(to),
                    },
                    Seg::Cubic(c1, c2, to) => SegDto::Cubic {
                        c1: scale.point(c1),
                        c2: scale.point(c2),
                        to: scale.point(to),
                    },
                })
                .collect(),
        }
    }
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum SegDto {
    Line { to: Point },
    Cubic { c1: Point, c2: Point, to: Point },
}

fn hex([r, g, b]: [u8; 3]) -> String {
    format!("#{r:02x}{g:02x}{b:02x}")
}

#[cfg(test)]
mod tests {
    use etch::Stop;
    use serde_json::json;

    use super::*;

    fn stop(offset: f32, color: [f32; 3]) -> Stop {
        Stop { offset, color }
    }

    #[test]
    fn scene_geometry_is_scaled_to_source_pixels() {
        // A closed fill with a primitive, and an open stroke.
        let fill = Item {
            subpaths: vec![Curve {
                start: [2.0, 4.0],
                segs: vec![
                    Seg::Line([6.0, 4.0]),
                    Seg::Cubic([8.0, 4.0], [8.0, 8.0], [2.0, 4.0]),
                ],
            }],
            evenodd: true,
            stroke: None,
            prim: Some(Primitive::Rect {
                min: [2.0, 4.0],
                max: [6.0, 8.0],
                r: 1.0,
            }),
        };
        let stroke = Item {
            subpaths: vec![Curve {
                start: [0.0, 0.0],
                segs: vec![Seg::Line([4.0, 2.0])],
            }],
            evenodd: false,
            stroke: Some(1.5),
            prim: None,
        };
        let dot = Item {
            subpaths: Vec::new(),
            evenodd: false,
            stroke: None,
            prim: Some(Primitive::Ellipse {
                center: [10.0, 6.0],
                radius: [2.0, 4.0],
            }),
        };
        let scene = Scene {
            width: 100,
            height: 50,
            scale: 2.5,
            grid: None,
            background: Some(Paint::Gradient(0)),
            layers: vec![
                Layer {
                    paint: Paint::Solid([255, 128, 0]),
                    items: vec![fill, stroke],
                },
                Layer {
                    paint: Paint::Gradient(1),
                    items: vec![dot],
                },
            ],
            gradients: vec![
                Gradient {
                    geometry: Geometry::Linear {
                        from: [0.0, 2.0],
                        to: [40.0, 2.0],
                    },
                    stops: vec![stop(0.0, [0.0; 3]), stop(1.0, [254.6, 15.4, 16.0])],
                },
                Gradient {
                    geometry: Geometry::Radial {
                        center: [4.0, 8.0],
                        axes: [[2.0, 0.0], [0.0, 6.0]],
                        focus: [0.0; 2],
                    },
                    stops: vec![stop(0.5, [1.0, 2.0, 3.0])],
                },
                Gradient {
                    geometry: Geometry::Radial {
                        center: [4.0, 8.0],
                        axes: [[2.0, 0.0], [0.0, 6.0]],
                        focus: [0.25, -0.5],
                    },
                    stops: vec![stop(0.0, [1.0, 2.0, 3.0]), stop(1.0, [4.0, 5.0, 6.0])],
                },
            ],
            palette: vec![[255, 128, 0]],
        };

        assert_eq!(
            serde_json::to_value(SceneDto::from(&scene)).unwrap(),
            json!({
                "width": 100,
                "height": 50,
                "background": { "kind": "gradient", "index": 0 },
                "gradients": [
                    {
                        "kind": "linear",
                        "from": [0.0, 5.0],
                        "to": [100.0, 5.0],
                        "stops": [
                            { "offset": 0.0, "color": "#000000" },
                            { "offset": 1.0, "color": "#ff0f10" }
                        ]
                    },
                    {
                        "kind": "radial",
                        "center": [10.0, 20.0],
                        "axes": [[5.0, 0.0], [0.0, 15.0]],
                        "stops": [{ "offset": 0.5, "color": "#010203" }]
                    },
                    {
                        "kind": "radial",
                        "center": [10.0, 20.0],
                        "axes": [[5.0, 0.0], [0.0, 15.0]],
                        "focus": [0.25, -0.5],
                        "stops": [
                            { "offset": 0.0, "color": "#010203" },
                            { "offset": 1.0, "color": "#040506" }
                        ]
                    }
                ],
                "layers": [
                    {
                        "paint": { "kind": "solid", "color": "#ff8000" },
                        "items": [
                            {
                                "evenodd": true,
                                "stroke": null,
                                "prim": {
                                    "kind": "rect",
                                    "min": [5.0, 10.0],
                                    "max": [15.0, 20.0],
                                    "r": 2.5
                                },
                                "subpaths": [{
                                    "start": [5.0, 10.0],
                                    "segs": [
                                        { "kind": "line", "to": [15.0, 10.0] },
                                        {
                                            "kind": "cubic",
                                            "c1": [20.0, 10.0],
                                            "c2": [20.0, 20.0],
                                            "to": [5.0, 10.0]
                                        }
                                    ]
                                }]
                            },
                            {
                                "evenodd": false,
                                "stroke": 3.75,
                                "prim": null,
                                "subpaths": [{
                                    "start": [0.0, 0.0],
                                    "segs": [{ "kind": "line", "to": [10.0, 5.0] }]
                                }]
                            }
                        ]
                    },
                    {
                        "paint": { "kind": "gradient", "index": 1 },
                        "items": [{
                            "evenodd": false,
                            "stroke": null,
                            "prim": { "kind": "ellipse", "center": [25.0, 15.0], "radius": [5.0, 10.0] },
                            "subpaths": []
                        }]
                    }
                ]
            })
        );
    }

    #[test]
    fn non_square_grid_scales_axes_independently() {
        let scene = Scene {
            width: 80,
            height: 60,
            scale: 80.0 / 18.0,
            grid: Some((18, 13)),
            background: None,
            layers: vec![Layer {
                paint: Paint::Solid([0; 3]),
                items: vec![Item {
                    subpaths: vec![Curve {
                        start: [0.0, 0.0],
                        segs: vec![Seg::Line([18.0, 13.0])],
                    }],
                    evenodd: false,
                    stroke: None,
                    prim: None,
                }],
            }],
            gradients: Vec::new(),
            palette: vec![[0; 3]],
        };
        let dto = serde_json::to_value(SceneDto::from(&scene)).unwrap();
        let to = &dto["layers"][0]["items"][0]["subpaths"][0]["segs"][0]["to"];
        assert_eq!(to, &json!([80.0, 60.0]));
    }

    #[test]
    fn semi_transparent_paint_emits_opacity_while_opaque_omits_it() {
        let opaque =
            serde_json::to_value(PaintDto::from(Paint::Solid([0x11, 0x22, 0x33]))).unwrap();
        assert_eq!(opaque, json!({ "kind": "solid", "color": "#112233" }));

        let semi =
            serde_json::to_value(PaintDto::from(Paint::Rgba([0x11, 0x22, 0x33, 0x80]))).unwrap();
        assert_eq!(semi["kind"], "solid");
        assert_eq!(semi["color"], "#112233");
        let op = semi["opacity"].as_f64().unwrap();
        assert!((op - 128.0 / 255.0).abs() < 1e-9);
    }
}
