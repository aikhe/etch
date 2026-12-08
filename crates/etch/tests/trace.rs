//! End-to-end traces of synthetic PNGs through the public API.

use std::io::Cursor;

use etch::{Background, Colors, Detail, Image, Layout, Options, Preset, Sizing, trace};
use image::{ImageFormat, Rgba, RgbaImage};

/// Encodes and decodes through PNG so the test exercises real file bytes.
fn png_round_trip(img: &RgbaImage) -> Image {
    let mut bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)
        .unwrap();
    let decoded = image::load_from_memory(&bytes).unwrap().to_rgba8();
    let (w, h) = decoded.dimensions();
    Image::new(w, h, decoded.into_raw()).unwrap()
}

/// A cream badge: a dark ring around a blue disc, with a red bar, on a white canvas.
fn badge() -> Image {
    let img = RgbaImage::from_fn(160, 120, |x, y| {
        let (dx, dy) = (x as f32 - 70.0, y as f32 - 60.0);
        let r = (dx * dx + dy * dy).sqrt();
        let px = if (120..150).contains(&x) && (20..100).contains(&y) {
            [230, 57, 70]
        } else if r < 30.0 {
            [59, 130, 246]
        } else if r < 38.0 {
            [30, 30, 46]
        } else {
            [255, 255, 255]
        };
        Rgba([px[0], px[1], px[2], 255])
    });
    png_round_trip(&img)
}

fn assert_well_formed(svg: &str) {
    assert!(svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
    assert!(svg.trim_end().ends_with("</svg>"));
    assert_eq!(svg.matches("<g ").count(), svg.matches("</g>").count());
    for d in svg.split(" d=\"").skip(1) {
        let d = &d[..d.find('"').unwrap()];
        assert!(d.starts_with('M'), "{d}");
        assert!(!d.contains("NaN") && !d.contains("inf"), "{d}");
        assert!(
            !d.contains("-0 ") && !d.contains("-0z"),
            "negative zero in {d}"
        );
    }
}

/// Every `d` attribute in document order.
fn path_data(svg: &str) -> Vec<&str> {
    svg.split(" d=\"")
        .skip(1)
        .map(|d| &d[..d.find('"').unwrap()])
        .collect()
}

/// An L-shaped block: straight axis-aligned edges that no primitive can snap to.
fn ell() -> Image {
    let img = RgbaImage::from_fn(64, 64, |x, y| {
        let inside = (12..52).contains(&x) && (12..52).contains(&y) && (x < 28 || y >= 36);
        if inside {
            Rgba([51, 102, 204, 255])
        } else {
            Rgba([255, 255, 255, 255])
        }
    });
    png_round_trip(&img)
}

#[test]
fn axis_edges_use_h_and_v() {
    let out = trace(
        &ell(),
        &Options {
            preset: Preset::Cel,
            ..Options::default()
        },
    );
    assert_well_formed(&out.svg);
    let d = path_data(&out.svg);
    assert_eq!(d.len(), 1, "{}", out.svg);
    assert!(d[0].contains('h') && d[0].contains('v'), "{}", d[0]);
}

#[test]
fn minify_compacts_markup_but_not_geometry() {
    let cases = [
        (
            badge(),
            Preset::Icon,
            r##"<rect width="160" height="120" fill="#fff"/>"##,
        ),
        (
            ell(),
            Preset::Cel,
            r##"<rect width="64" height="64" fill="#fff"/>"##,
        ),
    ];
    for (img, preset, backdrop) in cases {
        let opts = |minify| Options {
            preset,
            minify,
            ..Options::default()
        };
        let plain = trace(&img, &opts(false)).svg;
        let mini = trace(&img, &opts(true)).svg;
        assert_well_formed(&mini);
        assert!(!mini.contains('\n') && !mini.contains("id="), "{mini}");
        assert!(mini.contains(backdrop), "{mini}");
        assert!(mini.len() < plain.len());
        assert_eq!(path_data(&plain), path_data(&mini));
        if preset == Preset::Cel {
            // A lone item carries its own short fill instead of a group.
            assert!(mini.contains(r##"<path fill="#36c" d="M"##), "{mini}");
            assert!(!mini.contains("<g"), "{mini}");
        }
    }

    // Several items of one color still share a group.
    let img = RgbaImage::from_fn(64, 32, |x, y| {
        if (8..24).contains(&y) && ((4..20).contains(&x) || (36..60).contains(&x)) {
            Rgba([0, 0, 0, 255])
        } else {
            Rgba([255, 255, 255, 255])
        }
    });
    let mini = trace(
        &png_round_trip(&img),
        &Options {
            preset: Preset::Icon,
            minify: true,
            ..Options::default()
        },
    )
    .svg;
    assert!(mini.contains(r##"<g fill="#000"><rect "##), "{mini}");
    assert_eq!(mini.matches("<rect ").count(), 3, "{mini}");
}

#[test]
fn both_layouts_produce_valid_grouped_svg() {
    let img = badge();
    for layout in [Layout::Stacked, Layout::Cutouts] {
        let out = trace(
            &img,
            &Options {
                preset: Preset::Icon,
                layout,
                ..Options::default()
            },
        );
        assert_well_formed(&out.svg);
        assert_eq!(out.stats.colors, 4, "{layout:?}");
        for hex in ["1e1e2e", "3b82f6", "e63946"] {
            assert!(
                out.svg
                    .contains(&format!("<g id=\"color-{hex}\" fill=\"#{hex}\">")),
                "{layout:?} {hex}"
            );
        }
        assert!(
            out.svg
                .contains(r##"<rect x="0" y="0" width="160" height="120" fill="#ffffff"/>"##)
        );
        assert_eq!(out.stats.paths, 3);
    }
}

#[test]
fn stacked_paints_back_to_front() {
    let svg = trace(&badge(), &Options::default()).svg;
    // The ring encloses the disc, so it must be painted first.
    assert!(svg.find("color-1e1e2e").unwrap() < svg.find("color-3b82f6").unwrap());
}

#[test]
fn trim_crops_to_visible_shapes() {
    let out = trace(
        &badge(),
        &Options {
            preset: Preset::Icon,
            trim: true,
            ..Options::default()
        },
    );
    // Ring spans x 32..108, bar 120..150; y spans 20..100.
    assert!(
        out.svg.contains(r#"viewBox="32 20 118 80""#),
        "{}",
        &out.svg[..200]
    );
}

/// The backdrop is the one `<rect>` painted before any color group.
fn has_backdrop(svg: &str) -> bool {
    svg.split("<g")
        .next()
        .is_some_and(|head| head.contains("<rect"))
}

#[test]
fn background_modes() {
    let opts = |background| Options {
        preset: Preset::Icon,
        background,
        ..Options::default()
    };
    let removed = trace(&badge(), &opts(Background::Remove)).svg;
    assert!(!has_backdrop(&removed) && !removed.contains("color-ffffff"));
    let kept = trace(&badge(), &opts(Background::Keep)).svg;
    assert!(!has_backdrop(&kept) && kept.contains("color-ffffff"));
}

#[test]
fn transparent_canvas_needs_no_backdrop() {
    let img = RgbaImage::from_fn(64, 64, |x, y| {
        if (16..48).contains(&x) && (16..48).contains(&y) {
            Rgba([42, 157, 143, 255])
        } else {
            Rgba([0, 0, 0, 0])
        }
    });
    let out = trace(&png_round_trip(&img), &Options::default());
    assert_well_formed(&out.svg);
    assert!(!has_backdrop(&out.svg));
    assert_eq!(out.stats.paths, 1);
    // A lone square snaps to an exact rectangle.
    assert!(
        out.svg
            .contains(r#"<rect x="16" y="16" width="32" height="32"/>"#),
        "{}",
        out.svg
    );
}

#[test]
fn fixed_palette_and_detail_levels() {
    let img = badge();
    let fixed = trace(
        &img,
        &Options {
            colors: Some(Colors::Fixed(vec![
                [0, 0, 0],
                [255, 255, 255],
                [0, 0, 255],
                [255, 0, 0],
            ])),
            ..Options::default()
        },
    );
    assert_eq!(fixed.stats.colors, 4);
    for hex in ["000000", "0000ff", "ff0000"] {
        assert!(fixed.svg.contains(&format!("color-{hex}")), "{hex}");
    }
    let low = trace(
        &img,
        &Options {
            detail: Some(Detail::Low),
            ..Options::default()
        },
    );
    let ultra = trace(
        &img,
        &Options {
            detail: Some(Detail::Ultra),
            ..Options::default()
        },
    );
    assert!(low.stats.cubics + low.stats.lines <= ultra.stats.cubics + ultra.stats.lines);
}

#[test]
fn downscaled_work_maps_back_to_source_coordinates() {
    let big = RgbaImage::from_fn(3000, 1000, |x, _| {
        if x < 1500 {
            Rgba([20, 20, 20, 255])
        } else {
            Rgba([240, 240, 240, 255])
        }
    });
    let out = trace(
        &Image::new(3000, 1000, big.into_raw()).unwrap(),
        &Options {
            detail: Some(Detail::Low),
            background: Background::Keep,
            ..Options::default()
        },
    );
    assert!(out.stats.work_size.0 < 3000);
    assert!(out.svg.contains(r#"viewBox="0 0 3000 1000""#));
    assert!(
        out.svg.contains("M1500 ") || out.svg.contains(" 1500"),
        "{}",
        out.svg
    );
}

#[test]
fn precision_controls_decimals_and_size() {
    let img = badge();
    let run = |precision| {
        let out = trace(
            &img,
            &Options {
                preset: Preset::Icon,
                precision,
                ..Options::default()
            },
        );
        assert_well_formed(&out.svg);
        out.svg
    };
    let p0 = run(0);
    let p1 = run(1);
    let p2 = run(2);
    let p3 = run(3);
    let p4 = run(4);
    for d in p0.split(" d=\"").skip(1) {
        let d = &d[..d.find('"').unwrap()];
        assert!(!d.contains('.'), "unexpected decimal at precision 0: {d}");
    }
    assert!(p0.len() < p1.len(), "p0={} p1={}", p0.len(), p1.len());
    assert!(p1.len() < p2.len(), "p1={} p2={}", p1.len(), p2.len());
    assert!(p2.len() <= p3.len() && p3.len() <= p4.len());
}

#[test]
fn sizing_scale_and_width_with_trim() {
    let img = badge();

    let half = trace(
        &img,
        &Options {
            preset: Preset::Icon,
            sizing: Sizing::Scale(0.5),
            ..Options::default()
        },
    );
    assert_well_formed(&half.svg);
    assert!(
        half.svg
            .contains(r#"width="80" height="60" viewBox="0 0 80 60""#),
        "{}",
        &half.svg[..200]
    );
    assert!(
        half.svg
            .contains(r##"<rect x="0" y="0" width="80" height="60" fill="#ffffff"/>"##)
    );

    let wide = trace(
        &img,
        &Options {
            preset: Preset::Icon,
            sizing: Sizing::Width(320.0),
            ..Options::default()
        },
    );
    assert_well_formed(&wide.svg);
    assert!(
        wide.svg
            .contains(r#"width="320" height="240" viewBox="0 0 320 240""#),
        "{}",
        &wide.svg[..200]
    );
    assert!(
        wide.svg
            .contains(r##"<rect x="0" y="0" width="320" height="240" fill="#ffffff"/>"##)
    );

    // Trimmed source box is `32 20 118 80`, so width 236 is an exact 2x scale.
    let trimmed = trace(
        &img,
        &Options {
            preset: Preset::Icon,
            trim: true,
            sizing: Sizing::Width(236.0),
            ..Options::default()
        },
    );
    assert_well_formed(&trimmed.svg);
    assert!(
        trimmed
            .svg
            .contains(r#"width="236" height="160" viewBox="64 40 236 160""#),
        "{}",
        &trimmed.svg[..200]
    );
}
