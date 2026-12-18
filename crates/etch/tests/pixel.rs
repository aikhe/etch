//! Pixel-art traces, rasterized back at half-pixel resolution and compared with the source.

use std::collections::HashSet;

use etch::{
    Background, Colors, Detail, Image, Layout, Options, Preset, Seam, Sizing, trace,
    trace_with_scene,
};

type Rgb = [u8; 3];

const WHITE: Rgb = [255; 3];
const INK: Rgb = [17, 24, 39];
const BACKGROUNDS: [Background; 3] = [Background::Fill, Background::Remove, Background::Keep];

/// Pixels in row order, `None` where transparent.
#[derive(Clone, Debug, PartialEq)]
struct Art {
    w: usize,
    h: usize,
    px: Vec<Option<Rgb>>,
}

impl Art {
    fn new(w: usize, h: usize, f: impl FnMut(usize) -> Option<Rgb>) -> Self {
        Self {
            w,
            h,
            px: (0..w * h).map(f).collect(),
        }
    }

    /// One character per pixel: `.` is transparent, and the rest index `key`.
    fn parse(rows: &[&str], key: &[(char, Rgb)]) -> Self {
        let chars: Vec<char> = rows.iter().flat_map(|r| r.chars()).collect();
        Self::new(rows[0].len(), rows.len(), |i| {
            key.iter()
                .find(|(c, _)| *c == chars[i])
                .map(|&(_, rgb)| rgb)
        })
    }

    fn upscaled(&self, k: usize) -> Self {
        let w = self.w * k;
        Self::new(w, self.h * k, |i| self.px[i / w / k * self.w + i % w / k])
    }

    /// Transparent pixels get noise for their hidden color and zero alpha.
    fn image(&self) -> Image {
        let mut next = rng(5);
        let rgba = self
            .px
            .iter()
            .flat_map(|p| match *p {
                Some([r, g, b]) => [r, g, b, 255],
                None => {
                    let [r, g, b, _] = next().to_le_bytes();
                    [r, g, b, 0]
                }
            })
            .collect();
        Image::new(self.w as u32, self.h as u32, rgba).unwrap()
    }

    fn colors(&self) -> HashSet<Rgb> {
        self.px.iter().flatten().copied().collect()
    }

    /// The exact drawing expected for a background mode, given the art's background color.
    fn expected(&self, background: Background, color: Option<Rgb>) -> Self {
        let mut art = self.clone();
        match background {
            Background::Keep => {}
            Background::Fill => art.px.iter_mut().for_each(|p| *p = p.or(color)),
            Background::Remove if color.is_none() => {}
            Background::Remove => {
                // Grows the cleared area from the border until it settles.
                let mut clear = vec![false; art.px.len()];
                loop {
                    let mut grew = false;
                    for i in 0..clear.len() {
                        let (x, y) = (i % art.w, i / art.w);
                        let reached = x == 0
                            || y == 0
                            || x == art.w - 1
                            || y == art.h - 1
                            || clear[i - 1]
                            || clear[i + 1]
                            || clear[i - art.w]
                            || clear[i + art.w];
                        if !clear[i] && art.px[i] == color && reached {
                            clear[i] = true;
                            grew = true;
                        }
                    }
                    if !grew {
                        break;
                    }
                }
                for (p, clear) in art.px.iter_mut().zip(clear) {
                    if clear {
                        *p = None;
                    }
                }
            }
        }
        art
    }
}

/// Deterministic noise (xorshift).
fn rng(mut s: u32) -> impl FnMut() -> u32 {
    move || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    }
}

fn pixel(layout: Layout, seam: Seam, background: Background) -> Options {
    Options {
        preset: Preset::Pixel,
        layout,
        seam,
        background,
        ..Options::default()
    }
}

/// Cutouts, then stacked with each seam treatment.
fn modes(background: Background) -> [Options; 4] {
    [
        pixel(Layout::Cutouts, Seam::Tuck, background),
        pixel(Layout::Stacked, Seam::Tuck, background),
        pixel(Layout::Stacked, Seam::None, background),
        pixel(Layout::Stacked, Seam::Stroke, background),
    ]
}

fn attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let value = tag.split_once(&format!(" {name}=\""))?.1;
    Some(&value[..value.find('"').unwrap()])
}

fn hex(s: &str) -> Rgb {
    let digits = s.strip_prefix('#').unwrap();
    let short = digits.len() == 3;
    [0, 1, 2].map(|k| {
        if short {
            u8::from_str_radix(&digits[k..k + 1], 16).unwrap() * 17
        } else {
            u8::from_str_radix(&digits[2 * k..2 * k + 2], 16).unwrap()
        }
    })
}

/// A coordinate in half pixels. Panics on anything finer.
fn halves(s: &str) -> i64 {
    let v = s.parse::<f64>().unwrap() * 2.0;
    assert_eq!(v.fract(), 0.0, "{s} is off the half-pixel grid");
    v as i64
}

/// Splits path data into commands and their numbers.
fn commands(d: &str) -> Vec<(char, Vec<i64>)> {
    let mut out: Vec<(char, Vec<i64>)> = Vec::new();
    let mut number = String::new();
    for c in d.chars().chain([' ']) {
        let ends = !c.is_ascii_digit() && (c != '.' || number.contains('.'));
        if ends && !number.is_empty() {
            out.last_mut().unwrap().1.push(halves(&number));
            number.clear();
        }
        match c {
            ' ' => {}
            '-' | '.' | '0'..='9' => number.push(c),
            _ => out.push((c, Vec::new())),
        }
    }
    out
}

/// Subpaths as corner points in half pixels.
fn subpaths(d: &str, closed: bool) -> Vec<Vec<[i64; 2]>> {
    let mut out: Vec<Vec<[i64; 2]>> = Vec::new();
    let mut pen = [0, 0];
    for (c, n) in commands(d) {
        match (c, &n[..]) {
            ('M', &[x, y]) => pen = [x, y],
            ('m', &[x, y]) => pen = [pen[0] + x, pen[1] + y],
            ('h', &[x]) => pen[0] += x,
            ('v', &[y]) => pen[1] += y,
            ('z', []) => {
                assert!(closed);
                pen = out.last().unwrap()[0];
                continue;
            }
            other => panic!("unexpected command {other:?}"),
        }
        if c.eq_ignore_ascii_case(&'m') {
            out.push(Vec::new());
        }
        out.last_mut().unwrap().push(pen);
    }
    out
}

/// Renders the SVG as two samples per pixel on each axis. Every edge must sit on a half pixel,
/// so the samples cover the drawing exactly. Strokes count every sample they touch at all.
fn render(svg: &str) -> Art {
    let root = &svg[..svg.find('>').unwrap()];
    let view: Vec<i64> = attr(root, "viewBox")
        .unwrap()
        .split(' ')
        .map(halves)
        .collect();
    let &[vx, vy, vw, vh] = &view[..] else {
        panic!("bad viewBox")
    };
    let (w, h) = (vw as usize, vh as usize);
    let mut art = Art::new(w, h, |_| None);
    let mut group = None;
    for tag in svg.split('<').skip(2) {
        let fill = attr(tag, "fill").or(group);
        if tag.starts_with("g ") {
            group = fill;
        } else if tag.starts_with("/g") {
            group = None;
        } else if tag.starts_with("rect") {
            let side = |name| attr(tag, name).map_or(0, halves);
            assert_eq!(["x", "y", "width", "height"].map(side), [vx, vy, vw, vh]);
            art.px.fill(Some(hex(fill.unwrap())));
        } else if tag.starts_with("path") {
            let d = attr(tag, "d").unwrap();
            if let Some(stroke) = attr(tag, "stroke") {
                let reach = halves(attr(tag, "stroke-width").unwrap()) / 2;
                for line in subpaths(d, false) {
                    let &[a, b] = &line[..] else {
                        panic!("strokes are single lines")
                    };
                    let lo = [0, 1].map(|k| a[k].min(b[k]) - reach - view[k]);
                    let hi = [0, 1].map(|k| a[k].max(b[k]) + reach - view[k]);
                    for y in lo[1]..hi[1] {
                        for x in lo[0]..hi[0] {
                            art.px[y as usize * w + x as usize] = Some(hex(stroke));
                        }
                    }
                }
                continue;
            }
            // Winding changes left of each sample, summed along the row.
            let mut turns = vec![0i32; (w + 1) * h];
            for points in subpaths(d, true) {
                for (k, a) in points.iter().enumerate() {
                    let b = points[(k + 1) % points.len()];
                    assert!((a[0] == b[0]) != (a[1] == b[1]), "{a:?} to {b:?}");
                    for y in a[1].min(b[1])..a[1].max(b[1]) {
                        turns[(y - vy) as usize * (w + 1) + (a[0] - vx) as usize] +=
                            (a[1] - b[1]).signum() as i32;
                    }
                }
            }
            for (row, turns) in art.px.chunks_mut(w).zip(turns.chunks(w + 1)) {
                let mut winding = 0;
                for (p, turn) in row.iter_mut().zip(turns) {
                    winding += turn;
                    // Nonzero and even-odd agree only when shapes never overlap themselves.
                    assert!(winding == 0 || winding == -1, "winding {winding}");
                    if winding != 0 {
                        *p = Some(hex(fill.unwrap()));
                    }
                }
            }
        } else {
            assert!(tag.starts_with("/svg"), "unexpected element <{tag}");
        }
    }
    art
}

#[track_caller]
fn assert_exact(svg: &str, expected: &Art, context: &Options) {
    let wrong = render(svg)
        .px
        .iter()
        .zip(&expected.upscaled(2).px)
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(wrong, 0, "wrong half pixels with {context:?}\n{svg}");
}

/// Traces in every mode and background, and compares all of them with the art.
#[track_caller]
fn assert_lossless(art: &Art, background_color: Option<Rgb>) {
    let image = art.image();
    for background in BACKGROUNDS {
        let expected = art.expected(background, background_color);
        for options in modes(background) {
            let svg = trace(&image, &options).svg;
            assert_exact(&svg, &expected, &options);
        }
    }
}

/// 29 colors on white: single-pixel colors, a pair one step apart, a nested ring, transparent
/// and white holes, and diagonal checkerboards.
fn sprite() -> Art {
    let mut rows = vec![
        "                        ",
        "   aaaaaaaaaaaaaaaa     ",
        "  abbbbbbbbbbbbbbbba    ",
        "  abccccccbbdebbfgba    ",
        "  abc    cbbedbbgfba    ",
        "  abc hh cbbbbbbbbba    ",
        "  abc hh cbbi.jbbbba    ",
        "  abc    cbb.kb.bbba    ",
        "  abccccccbbbbbbbbba    ",
        "  abbbbbbbbbbbbbbbba    ",
        "  abblmnopqrstuvwxba  a ",
        "  abbbbbbbbbbbbbbbba a  ",
        "  aabbbb bbbb bbbbaa  a ",
        "   aaaaaaaaaaaaaaaa     ",
        "     yz   AB   yz       ",
        "     zy   BA   zy       ",
        "                        ",
    ];
    // An asymmetric tail leaves a layer that stops short of every edge.
    rows.push("   aaaa          cccc   ");
    rows.push("                        ");
    let letters = ('a'..='z').chain(['A', 'B']);
    let mut key: Vec<(char, Rgb)> = letters
        .enumerate()
        .map(|(i, c)| {
            (
                c,
                [40 + 7 * i as u8, 200 - 5 * i as u8, (i * 53 % 256) as u8],
            )
        })
        .collect();
    key.push((' ', WHITE));
    for (letter, rgb) in [('d', [0x1f, 0x88, 0x77]), ('e', [0x1e, 0x88, 0x77])] {
        key.iter_mut().find(|(c, _)| *c == letter).unwrap().1 = rgb;
    }
    Art::parse(&rows, &key)
}

#[test]
fn sprite_is_exact_in_every_mode() {
    let art = sprite();
    assert_eq!(art.colors().len(), 29);
    let image = art.image();
    for background in BACKGROUNDS {
        let expected = art.expected(background, Some(WHITE));
        for mode in modes(background) {
            for minify in [false, true] {
                let options = Options {
                    minify,
                    ..mode.clone()
                };
                let (out, scene) = trace_with_scene(&image, &options);
                assert_exact(&out.svg, &expected, &options);
                assert_eq!(scene.palette.len(), 29);
                assert_eq!(
                    scene.palette.iter().copied().collect::<HashSet<_>>().len(),
                    29
                );
                assert_eq!(out.stats.preset, Preset::Pixel);
                assert_eq!((out.stats.colors, out.stats.cubics), (29, 0));
                assert_eq!(out.stats.work_size, (24, 19));
                assert!(out.stats.regions > 0 && out.stats.regions <= out.stats.chains);
                let layers = 29 - usize::from(background == Background::Fill);
                assert_eq!(scene.layers.len(), layers);

                let crisp = options.layout == Layout::Cutouts || options.seam == Seam::None;
                assert_eq!(out.svg.contains(r#" shape-rendering="crispEdges">"#), crisp);
                // Half-cell tucks are there, and only there.
                let tucked = options.layout == Layout::Stacked && options.seam == Seam::Tuck;
                let stroked = options.layout == Layout::Stacked && options.seam == Seam::Stroke;
                assert_eq!(out.svg.contains(".5"), tucked || stroked);
                assert_eq!(out.svg.contains("stroke-width"), stroked);
            }
        }
    }
    let icon = Options {
        preset: Preset::Icon,
        layout: Layout::Cutouts,
        ..Options::default()
    };
    assert!(!trace(&image, &icon).svg.contains("shape-rendering"));
}

#[test]
fn random_art_is_exact_in_every_mode() {
    let mut next = rng(99);
    for _ in 0..150 {
        let (w, h) = (1 + next() as usize % 12, 1 + next() as usize % 12);
        let colors = 1 + next() % 6;
        let holes = next() % 3;
        // Repeating the pixel above or to the left grows larger shapes.
        let mut px: Vec<Option<Rgb>> = Vec::new();
        for i in 0..w * h {
            let p = match next() % 4 {
                0 if i % w > 0 => px[i - 1],
                1 if i >= w => px[i - w],
                _ => {
                    let c = next() % (colors + holes);
                    (c < colors).then(|| [c as u8 * 40, 9, 200])
                }
            };
            px.push(p);
        }
        let art = Art { w, h, px };
        // The tracer's own pick of background color is checked by the dedicated tests.
        let fill = trace_with_scene(&art.image(), &modes(Background::Fill)[0]).1;
        let color = fill.background.map(|paint| match paint {
            etch::Paint::Solid(c) => c,
            etch::Paint::Rgba([r, g, b, _]) => [r, g, b],
            etch::Paint::Gradient(_) => panic!("pixel art has no gradients"),
        });
        assert_lossless(&art, color);
    }
}

#[test]
fn diagonal_contacts_and_transparent_corners_do_not_bleed() {
    let key = [
        ('a', [200, 30, 30]),
        ('b', [30, 160, 60]),
        ('c', [20, 80, 220]),
    ];
    for rows in [
        ["ab", "ba"],
        ["ba", "ab"],
        ["a.", ".a"],
        [".a", "a."],
        // `a` is the largest, so it is painted first and may tuck under `b` and `c`, but the
        // corner they all share with the transparent pixel must stay clear.
        ["ab", "c."],
    ] {
        assert_lossless_kept(&Art::parse(&rows, &key));
    }
    let corner = ["aaaab", "aaaab", "aaaab", "ccc..", "ccc.."];
    let art = Art::parse(&corner, &key);
    assert_lossless_kept(&art);
    let (_, scene) = trace_with_scene(
        &art.image(),
        &pixel(Layout::Stacked, Seam::Tuck, Background::Keep),
    );
    assert_eq!(scene.palette, [key[0].1, key[2].1, key[1].1]);
}

#[track_caller]
fn assert_lossless_kept(art: &Art) {
    for options in modes(Background::Keep) {
        assert_exact(&trace(&art.image(), &options).svg, art, &options);
    }
}

#[test]
fn removing_the_background_keeps_enclosed_pixels_of_its_color() {
    let key = [(' ', WHITE), ('#', INK)];
    let eye = Art::parse(&["      ", " #### ", " # ## ", " #### ", "      "], &key);
    let options = pixel(Layout::Stacked, Seam::Tuck, Background::Remove);
    let (out, scene) = trace_with_scene(&eye.image(), &options);
    let drawn = render(&out.svg);
    assert_exact(
        &out.svg,
        &eye.expected(Background::Remove, Some(WHITE)),
        &options,
    );
    assert_eq!(drawn.px[0], None);
    assert_eq!(drawn.px[(2 * 2) * drawn.w + 2 * 2], Some(WHITE));
    assert_eq!(scene.background, None);
    assert_eq!(scene.palette, [INK, WHITE]);

    // With nothing enclosed, the background leaves the palette as well.
    let solid = Art::parse(&["    ", " ## ", "    "], &key);
    let (out, scene) = trace_with_scene(&solid.image(), &options);
    assert_eq!(scene.palette, [INK]);
    assert_eq!(out.stats.colors, 1);

    // A mostly transparent border has no background to remove.
    let cut_out = Art::parse(&[".....", ". # .", "....."], &key);
    let svg = trace(&cut_out.image(), &options).svg;
    assert_exact(&svg, &cut_out, &options);
}

#[test]
fn upscaled_art_traces_on_its_native_grid() {
    let mut art = sprite();
    // A transparent margin, whose hidden colors differ from pixel to pixel.
    for i in 0..art.px.len() {
        if i % art.w < 2 {
            art.px[i] = None;
        }
    }
    let large = art.upscaled(4);
    for background in BACKGROUNDS {
        for options in modes(background) {
            let (out, scene) = trace_with_scene(&large.image(), &options);
            assert_eq!(out.stats.work_size, (24, 19));
            assert_eq!(scene.scale, 4.0);
            assert!(out.svg.contains(r#"viewBox="0 0 96 76""#));
            assert_exact(&out.svg, &large.expected(background, Some(WHITE)), &options);
        }
    }
}

#[test]
fn degenerate_images_are_exact() {
    let clear = Art::new(7, 3, |_| None);
    for background in BACKGROUNDS {
        for options in modes(background) {
            let (out, scene) = trace_with_scene(&clear.image(), &options);
            assert_exact(&out.svg, &clear, &options);
            assert!(scene.background.is_none());
            assert!(scene.layers.is_empty() && scene.palette.is_empty());
        }
    }
    assert_lossless(&Art::new(1, 1, |_| Some(INK)), Some(INK));
    assert_lossless(&Art::new(9, 4, |_| Some(INK)), Some(INK));
    let stripes = [Some(INK), Some(WHITE), None, Some(INK), Some(INK)];
    assert_lossless(&Art::new(5, 1, |i| stripes[i]), Some(INK));
    assert_lossless(&Art::new(1, 5, |i| stripes[i]), Some(INK));
}

#[test]
fn color_limits_only_bite_when_exceeded() {
    let art = sprite();
    let image = art.image();
    let traced = |colors| {
        let options = Options {
            colors: Some(colors),
            ..pixel(Layout::Stacked, Seam::Tuck, Background::Keep)
        };
        let (out, scene) = trace_with_scene(&image, &options);
        (render(&out.svg), scene.palette, options, out.svg)
    };
    for n in [29, 30, 256] {
        let (_, palette, options, svg) = traced(Colors::Max(n));
        assert_eq!(palette.len(), 29);
        assert_exact(&svg, &art, &options);
    }
    for n in [1, 2, 8, 28] {
        let (drawn, palette, ..) = traced(Colors::Max(n));
        assert!((1..=n as usize).contains(&palette.len()));
        let used: HashSet<Rgb> = drawn.px.iter().flatten().copied().collect();
        assert_eq!(used, palette.iter().copied().collect());
        // Reduction recolors pixels but never moves the transparency.
        let outline = |a: &Art| a.px.iter().map(Option::is_some).collect::<Vec<_>>();
        assert_eq!(outline(&drawn), outline(&art.upscaled(2)));
    }

    // Exact entries stay put even next to a near twin; the others snap to the closest entry.
    // Repeats and unused entries are dropped.
    let (near, twin) = ([0x1f, 0x88, 0x77], [0x1e, 0x88, 0x77]);
    let art = Art::new(4, 1, |i| Some([near, twin, [250, 250, 250], [3, 3, 3]][i]));
    let options = Options {
        colors: Some(Colors::Fixed(vec![
            twin,
            near,
            WHITE,
            WHITE,
            [0; 3],
            [255, 0, 0],
        ])),
        ..pixel(Layout::Cutouts, Seam::Tuck, Background::Keep)
    };
    let (out, scene) = trace_with_scene(&art.image(), &options);
    let snapped = Art::new(4, 1, |i| Some([near, twin, WHITE, [0; 3]][i]));
    assert_exact(&out.svg, &snapped, &options);
    assert_eq!(scene.palette, [[0; 3], twin, near, WHITE]);
}

#[test]
fn zero_precision_stays_on_whole_pixels() {
    let art = sprite();
    for background in BACKGROUNDS {
        for mode in modes(background) {
            let options = Options {
                precision: 0,
                ..mode
            };
            let svg = trace(&art.image(), &options).svg;
            assert_exact(&svg, &art.expected(background, Some(WHITE)), &options);
            assert!(svg.contains("crispEdges"));
            assert!(
                svg.split(" d=\"")
                    .skip(1)
                    .all(|d| !d[..d.find('"').unwrap()].contains('.'))
            );
        }
    }
}

#[test]
fn many_colors_stay_exact_until_they_stop_being_pixel_art() {
    // Too many layers to stack.
    let art = Art::new(30, 30, |i| {
        Some([(i % 30) as u8 * 8, (i / 30) as u8 * 8, 77])
    });
    for options in modes(Background::Keep) {
        let out = trace(&art.image(), &options);
        assert_eq!((out.stats.colors, out.stats.paths), (900, 900));
        assert!(
            out.svg.contains(r#" shape-rendering="crispEdges">"#),
            "{options:?}"
        );
        assert_exact(&out.svg, &art, &options);
    }
    // A photo's worth of colors is quantized.
    let photo = Art::new(300, 300, |i| {
        let [b, g, r, _] = (i as u32 * 150).to_le_bytes();
        Some([r, g, b])
    });
    let out = trace(
        &photo.image(),
        &pixel(Layout::Stacked, Seam::Tuck, Background::Keep),
    );
    assert!((2..=256).contains(&out.stats.colors));
}

#[test]
fn trim_is_tight_with_every_seam() {
    let key = [('a', INK), ('b', [230, 57, 70])];
    let rows = ["......", "..aab.", "..abb.", "......", "......"];
    let art = Art::parse(&rows, &key);
    let tight = Art::parse(&["aab", "abb"], &key);
    for mode in modes(Background::Fill) {
        let options = Options { trim: true, ..mode };
        let svg = trace(&art.image(), &options).svg;
        assert!(svg.contains(r#"viewBox="2 1 3 2""#), "{svg}");
        assert_exact(&svg, &tight, &options);
    }
}

#[test]
fn pixel_is_opt_in() {
    assert_eq!("Pixel".parse::<Preset>(), Ok(Preset::Pixel));
    let icon = Art::new(16, 16, |i| {
        let (x, y) = (i % 16, i / 16);
        Some(match (x, y) {
            (5..11, 5..11) => [59, 130, 246],
            (2..14, 2..14) => INK,
            _ => WHITE,
        })
    });
    let out = trace(&icon.image(), &Options::default());
    assert_ne!(out.stats.preset, Preset::Pixel);
    assert!(!out.svg.contains("shape-rendering"));
}

#[test]
fn color_reduction_keeps_small_source_colors() {
    // Nine distinct colors of 3 cells each with cap 8 must keep 8 real source colors.
    let nine: [Rgb; 9] = [
        [240, 20, 20],
        [20, 220, 20],
        [20, 40, 240],
        [240, 230, 20],
        [20, 230, 230],
        [230, 20, 230],
        [245, 245, 245],
        [15, 15, 15],
        [240, 130, 20],
    ];
    let art = Art::new(27, 1, |i| Some(nine[i / 3]));
    let opts = Options {
        colors: Some(Colors::Max(8)),
        ..pixel(Layout::Stacked, Seam::Tuck, Background::Keep)
    };
    let (_, scene) = trace_with_scene(&art.image(), &opts);
    let source_set: HashSet<Rgb> = nine.into_iter().collect();
    assert_eq!(scene.palette.len(), 8, "{:?}", scene.palette);
    assert!(scene.palette.iter().all(|c| source_set.contains(c)));

    // A 16×16 sprite with 10 colors and two-pixel green eyes must keep the eyes at cap 9.
    let eyes: Rgb = [0, 255, 80];
    let ten: [Rgb; 10] = [
        [240, 240, 240],
        [20, 20, 30],
        [180, 50, 50],
        [185, 55, 55],
        [40, 80, 200],
        [230, 190, 40],
        [130, 60, 170],
        [40, 150, 180],
        [210, 120, 60],
        eyes,
    ];
    let sprite16 = Art::new(16, 16, |i| {
        let (x, y) = (i % 16, i / 16);
        Some(if y == 5 && (x == 5 || x == 10) {
            eyes
        } else {
            ten[(y / 2) % 9]
        })
    });
    let opts9 = Options {
        colors: Some(Colors::Max(9)),
        ..pixel(Layout::Stacked, Seam::Tuck, Background::Keep)
    };
    let (_, scene9) = trace_with_scene(&sprite16.image(), &opts9);
    let ten_set: HashSet<Rgb> = ten.into_iter().collect();
    assert_eq!(scene9.palette.len(), 9, "{:?}", scene9.palette);
    assert!(scene9.palette.contains(&eyes), "{:?}", scene9.palette);
    assert!(scene9.palette.iter().all(|c| ten_set.contains(c)));
}

#[test]
fn seam_stroke_covers_single_cell_exposed_seams() {
    let key = [('a', [10, 20, 30]), ('b', [230, 57, 70])];
    let art = Art::parse(&["....", ".ab.", "...."], &key);
    let options = pixel(Layout::Stacked, Seam::Stroke, Background::Keep);
    let svg = trace(&art.image(), &options).svg;
    assert!(svg.contains(r#"stroke-width="1""#), "{svg}");
    assert!(svg.contains("h0"), "expected round-cap dot in {svg}");
    assert_exact(&svg, &art, &options);
}

#[test]
fn tiny_output_scale_and_mismatched_to_svg_set_crisp_edges() {
    let art = sprite();
    let image = art.image();
    let tiny = Options {
        sizing: Sizing::Scale(0.1),
        precision: 1,
        ..pixel(Layout::Stacked, Seam::Tuck, Background::Fill)
    };
    assert!(
        trace(&image, &tiny)
            .svg
            .contains(r#"shape-rendering="crispEdges""#)
    );

    let half = Options {
        sizing: Sizing::Scale(0.5),
        precision: 1,
        ..pixel(Layout::Stacked, Seam::Tuck, Background::Fill)
    };
    assert!(!trace(&image, &half).svg.contains("shape-rendering"));

    // A cutout scene serialized with default stacked+tuck pixel options still gets crispEdges.
    let (_, cutout_scene) = trace_with_scene(
        &image,
        &pixel(Layout::Cutouts, Seam::None, Background::Keep),
    );
    let default_pixel = pixel(Layout::Stacked, Seam::Tuck, Background::Keep);
    assert!(
        cutout_scene
            .to_svg(&default_pixel)
            .contains(r#"shape-rendering="crispEdges""#)
    );
}

const SHADES: [Rgb; 6] = [
    INK,
    [230, 57, 70],
    [40, 160, 80],
    [60, 90, 220],
    [240, 200, 60],
    [245, 245, 245],
];

/// Blocky 40×30 art in `SHADES`, inside a transparent margin of `margin` cells.
fn blocky(margin: usize) -> Art {
    let mut next = rng(17);
    let mut colors: Vec<Rgb> = Vec::new();
    for i in 0..40 * 30 {
        colors.push(match next() % 4 {
            0 if i % 40 > 0 => colors[i - 1],
            1 if i >= 40 => colors[i - 40],
            _ => SHADES[next() as usize % SHADES.len()],
        });
    }
    Art::new(40, 30, |i| {
        let (x, y) = (i % 40, i / 40);
        let inside = (margin..40 - margin).contains(&x) && (margin..30 - margin).contains(&y);
        inside.then_some(colors[i])
    })
}

/// The art resized by `k`, shifted by `phase` pixels, with up to `noise` levels of noise per
/// channel. `blur` mixes samples that far from each pixel center, so it bites above half a pixel.
fn degraded(art: &Art, k: f64, phase: f64, blur: f64, noise: u32) -> Image {
    let side = |n: usize| (n as f64 * k).round() as usize;
    let (w, h) = (side(art.w), side(art.h));
    let cell = |at: f64, n: usize| (((at - phase) / k).floor().max(0.0) as usize).min(n - 1);
    let mut next = rng(31);
    let mut rgba = Vec::new();
    for i in 0..w * h {
        let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
        let mut sum = [0u32; 3];
        let mut opaque = 0;
        for (dx, dy) in [(-blur, -blur), (blur, -blur), (-blur, blur), (blur, blur)] {
            if let Some(c) = art.px[cell(y + dy, art.h) * art.w + cell(x + dx, art.w)] {
                opaque += 1;
                (0..3).for_each(|k| sum[k] += u32::from(c[k]));
            }
        }
        rgba.extend(sum.map(|s| {
            let jitter = (next() >> 8) % (2 * noise + 1);
            (s / opaque.max(1) + jitter).saturating_sub(noise).min(255) as u8
        }));
        rgba.push(if opaque >= 2 { 255 } else { 0 });
    }
    Image::new(w as u32, h as u32, rgba).unwrap()
}

#[test]
fn fractional_lossy_art_is_recovered_on_its_native_grid() {
    let art = blocky(0);
    let image = degraded(&art, 4.46, 0.8, 0.6, 8);
    for mode in modes(Background::Fill) {
        let (out, scene) = trace_with_scene(&image, &mode);
        assert_eq!(out.stats.work_size, (40, 30));
        assert!(
            out.svg
                .contains(r#"width="178" height="134" viewBox="0 0 40 30""#),
            "{}",
            &out.svg[..200]
        );
        assert!(out.stats.colors <= 48);
        // The scene alone knows its grid too.
        assert_eq!(scene.to_svg(&mode), out.svg);

        // Snapping to the true palette gives back the original art, in whole and half cells.
        let options = Options {
            colors: Some(Colors::Fixed(SHADES.to_vec())),
            ..mode
        };
        assert_exact(&trace(&image, &options).svg, &art, &options);
    }
}

#[test]
fn fractional_grids_trim_and_resize_in_cells() {
    let image = degraded(&blocky(2), 4.46, 0.8, 0.6, 8);
    let head = |trim, sizing| {
        let options = Options {
            trim,
            sizing,
            ..pixel(Layout::Stacked, Seam::Tuck, Background::Keep)
        };
        let svg = trace(&image, &options).svg;
        let root = &svg[..svg.find('>').unwrap()];
        ["width", "height", "viewBox"].map(|name| attr(root, name).unwrap().to_string())
    };
    let full = "0 0 40 30";
    let tight = "2 2 36 26";
    assert_eq!(head(false, Sizing::Source), ["178", "134", full]);
    assert_eq!(head(false, Sizing::Width(356.0)), ["356", "268", full]);
    assert_eq!(head(false, Sizing::Scale(0.5)), ["89", "67", full]);
    assert_eq!(head(true, Sizing::Source), ["160.2", "116.13", tight]);
    assert_eq!(head(true, Sizing::Width(320.4)), ["320.4", "232.27", tight]);
}

#[test]
fn noisy_whole_upscales_snap_to_exact_grids() {
    let art = blocky(0);
    for k in [2, 3] {
        let image = degraded(&art, k as f64, 0.0, 0.0, 12);
        for mode in modes(Background::Keep) {
            let options = Options {
                colors: Some(Colors::Fixed(SHADES.to_vec())),
                ..mode
            };
            let (out, scene) = trace_with_scene(&image, &options);
            assert_eq!(out.stats.work_size, (40, 30));
            assert_eq!(scene.scale, k as f32);
            let size = format!(r#"viewBox="0 0 {} {}""#, 40 * k, 30 * k);
            assert!(out.svg.contains(&size) && !out.svg.contains("preserveAspectRatio"));
            assert_exact(&out.svg, &art.upscaled(k), &options);
        }
    }
}

#[test]
fn pixel_size_sets_the_grid() {
    let image = blocky(0).upscaled(2).image();
    let traced = |preset, pixel_size| {
        let options = Options {
            preset,
            pixel_size,
            ..Options::default()
        };
        trace(&image, &options)
    };
    let sized = |size| traced(Preset::Pixel, Some(size));
    let auto = traced(Preset::Pixel, None);
    assert_eq!(auto.stats.work_size, (40, 30));
    assert_eq!(sized(2.0).svg, auto.svg);
    assert_eq!(sized(1.0).stats.work_size, (80, 60));
    for invalid in [0.0, 0.5, -3.0, f32::NAN, f32::INFINITY] {
        assert_eq!(sized(invalid).svg, auto.svg, "{invalid}");
    }

    let whole = sized(4.0);
    assert_eq!(whole.stats.work_size, (20, 15));
    assert!(whole.svg.contains(r#"viewBox="0 0 80 60""#));
    let fractional = sized(4.5);
    assert_eq!(fractional.stats.work_size, (18, 13));
    assert!(
        fractional
            .svg
            .contains(r#"width="80" height="60" viewBox="0 0 18 13" preserveAspectRatio="none""#)
    );
    assert_eq!(sized(1e9).stats.work_size, (1, 1));

    let icon = |size| traced(Preset::Icon, size).svg;
    assert_eq!(icon(Some(4.0)), icon(None));
}

#[test]
fn detail_sets_the_palette_of_lossy_art() {
    let photo = Art::new(300, 300, |i| {
        let [b, g, r, _] = (i as u32 * 150).to_le_bytes();
        Some([r, g, b])
    });
    // Every cell has its own color.
    let many = Art::new(64, 48, |i| {
        let [r, g, b, _] = (i as u32 + 1).wrapping_mul(0x9e37_79b1).to_le_bytes();
        Some([r, g, b])
    });
    for image in [photo.image(), degraded(&many, 3.4, 0.0, 0.6, 6)] {
        let colors = [Detail::Low, Detail::Normal, Detail::High, Detail::Ultra].map(|detail| {
            let options = Options {
                detail: Some(detail),
                ..pixel(Layout::Cutouts, Seam::None, Background::Keep)
            };
            trace(&image, &options).stats.colors
        });
        let limits = [16, 48, 96, 256];
        assert!(
            colors.iter().zip(limits).all(|(&n, limit)| n <= limit),
            "{colors:?}"
        );
        assert!(colors.is_sorted() && colors[0] < colors[3], "{colors:?}");
        // An explicit count wins over detail.
        let options = Options {
            detail: Some(Detail::Low),
            colors: Some(Colors::Max(30)),
            ..pixel(Layout::Cutouts, Seam::None, Background::Keep)
        };
        assert_eq!(trace(&image, &options).stats.colors, 30);
    }
}

#[test]
fn detail_leaves_clean_art_alone() {
    let shades = Art::new(30, 30, |i| {
        Some([(i % 30) as u8 * 8, (i / 30) as u8 * 8, 77])
    });
    for art in [sprite(), sprite().upscaled(4), shades] {
        let traced = |detail| {
            let options = Options {
                detail,
                ..pixel(Layout::Stacked, Seam::Tuck, Background::Keep)
            };
            let svg = trace(&art.image(), &options).svg;
            assert_exact(&svg, &art, &options);
            svg
        };
        let default = traced(None);
        for detail in [Detail::Low, Detail::High, Detail::Ultra] {
            assert_eq!(traced(Some(detail)), default);
        }
    }
}

#[test]
fn outlined_tileset_is_not_collapsed_into_one_cell_per_tile() {
    let mut next = rng(99);
    let tileset = Art::new(160, 160, |i| {
        let (x, y) = (i % 160, i / 160);
        let (tx, ty) = (x / 16, y / 16);
        let (lx, ly) = (x % 16, y % 16);
        if (tx + ty * 3) % 5 < 2 {
            return None;
        }
        if lx == 0 || ly == 0 || lx == 15 || ly == 15 {
            return Some([12, 12, 12]);
        }
        let base = [
            40 + ((tx * 37) % 160) as u8,
            50 + ((ty * 53) % 150) as u8,
            80 + (((tx + ty) * 29) % 120) as u8,
        ];
        Some(base.map(|c| c.saturating_add((next() % 48) as u8).saturating_sub(24)))
    });
    assert!(tileset.colors().len() > 256);
    let opts = pixel(Layout::Cutouts, Seam::None, Background::Keep);
    let out = trace(&tileset.image(), &opts);
    assert_eq!(out.stats.work_size, (160, 160));
}

#[test]
fn exact_upscale_and_pixel_size_one_skip_lossy_cleanup() {
    // Soft-shaded 32×32 gradient with 1,024 colors and tiny 1-level steps.
    let grad = Art::new(32, 32, |i| {
        let (x, y) = (i % 32, i / 32);
        Some([60 + x as u8 * 2, 80 + y as u8 * 2, 120])
    });
    assert_eq!(grad.colors().len(), 1024);

    // Exact 2× upscale is unambiguously lossless and keeps all 1,024 colors.
    let up2 = grad.upscaled(2);
    let out_up = trace(
        &up2.image(),
        &pixel(Layout::Cutouts, Seam::None, Background::Keep),
    );
    assert_eq!(out_up.stats.work_size, (32, 32));
    assert_eq!(out_up.stats.colors, 1024);

    // Explicit pixel_size = 1.0 opts out of lossy cleanup at scale 1.
    let opts1 = Options {
        pixel_size: Some(1.0),
        ..pixel(Layout::Cutouts, Seam::None, Background::Keep)
    };
    let out1 = trace(&grad.image(), &opts1);
    assert_eq!(out1.stats.colors, 1024);
}

#[test]
fn non_square_scene_to_svg_matches_trace_and_covers_full_height() {
    // 80×61 with pixel_size = 4 gives 20×15 cells (scale_x = 4.0, scale_y = 61/15).
    let art = Art::new(80, 61, |i| {
        let (x, y) = (i % 80, i / 80);
        Some(if (x / 4 + y / 4) % 2 == 0 { INK } else { WHITE })
    });
    let opts = Options {
        pixel_size: Some(4.0),
        ..pixel(Layout::Stacked, Seam::Tuck, Background::Keep)
    };
    let (out, scene) = trace_with_scene(&art.image(), &opts);
    assert_eq!(scene.grid, Some((20, 15)));
    assert_eq!(scene.to_svg(&opts), out.svg);
    assert!(
        out.svg
            .contains(r#"width="80" height="61" viewBox="0 0 20 15""#)
    );
    assert!(out.svg.contains(r#"preserveAspectRatio="none""#));
}

#[test]
fn sized_resample_cleans_large_noisy_art_and_never_invents_colors() {
    // 160×160 with > 256 colors (< 5% unique ratio) and non-uniform 8×8 blocks.
    let mut next = rng(123);
    let noisy = Art::new(160, 160, |i| {
        let (x, y) = (i % 160, i / 160);
        let base = if (x / 8 + y / 8) % 2 == 0 {
            [120u8, 80, 60]
        } else {
            [40u8, 140, 180]
        };
        Some(base.map(|c| (c as i16 + (next() % 7) as i16 - 3).clamp(0, 255) as u8))
    });
    let uniq = noisy.colors().len();
    assert!(uniq > 256 && uniq * 20 < 160 * 160, "uniq={uniq}");
    let opts = Options {
        pixel_size: Some(8.0),
        detail: Some(Detail::Normal),
        ..pixel(Layout::Cutouts, Seam::None, Background::Keep)
    };
    let out = trace(&noisy.image(), &opts);
    assert_eq!(out.stats.work_size, (20, 20));
    assert!(out.stats.colors <= 48, "got {}", out.stats.colors);

    // Split red/blue core must pick red or blue, never synthetic magenta.
    let split = Art::new(8, 8, |i| {
        Some(if i % 8 < 4 { [255, 0, 0] } else { [0, 0, 255] })
    });
    let (_, scene) = trace_with_scene(
        &split.image(),
        &Options {
            pixel_size: Some(8.0),
            ..pixel(Layout::Cutouts, Seam::None, Background::Keep)
        },
    );
    assert_eq!(scene.palette.len(), 1);
    assert!(
        scene.palette[0] == [255, 0, 0] || scene.palette[0] == [0, 0, 255],
        "{:?}",
        scene.palette
    );
}

#[test]
fn large_noisy_cells_promote_past_search_cap() {
    // 12×12 art at 10× (120×120): exceeds 120/16 = 7.5 search cap, must promote to 10 (not 5).
    let mut next = rng(42);
    let small = Art::new(12, 12, |_| {
        Some([
            (next() % 256) as u8,
            (next() % 256) as u8,
            (next() % 256) as u8,
        ])
    });
    let img = degraded(&small, 10.0, 0.0, 0.0, 5);
    let out = trace(&img, &pixel(Layout::Cutouts, Seam::None, Background::Keep));
    assert_eq!(out.stats.work_size, (12, 12));
}

/// Renders an SVG with RGBA alpha-over compositing on a 2× half-pixel grid so we can verify
/// that semi-transparent layers never double-blend or get bled through by earlier shapes.
fn render_rgba(svg: &str) -> (usize, usize, Vec<[f64; 4]>) {
    let root = &svg[..svg.find('>').unwrap()];
    let view: Vec<i64> = attr(root, "viewBox")
        .unwrap()
        .split(' ')
        .map(halves)
        .collect();
    let &[vx, vy, vw, vh] = &view[..] else {
        panic!("bad viewBox")
    };
    let (w, h) = (vw as usize, vh as usize);
    // Premultiplied RGBA in [0..1]
    let mut buf = vec![[0.0f64; 4]; w * h];
    let over = |dst: &mut [f64; 4], rgb: Rgb, a: f64| {
        let inv = 1.0 - a;
        for k in 0..3 {
            dst[k] = (f64::from(rgb[k]) / 255.0) * a + dst[k] * inv;
        }
        dst[3] = a + dst[3] * inv;
    };
    let mut group_fill: Option<&str> = None;
    let mut group_op: f64 = 1.0;
    for tag in svg.split('<').skip(2) {
        if tag.starts_with("g ") {
            group_fill = attr(tag, "fill");
            group_op = attr(tag, "fill-opacity")
                .map(|s| s.parse::<f64>().unwrap())
                .unwrap_or(1.0);
        } else if tag.starts_with("/g") {
            group_fill = None;
            group_op = 1.0;
        } else if tag.starts_with("rect") {
            let fill = attr(tag, "fill").or(group_fill).unwrap();
            let op = attr(tag, "fill-opacity")
                .map(|s| s.parse::<f64>().unwrap())
                .unwrap_or(group_op);
            let rgb = hex(fill);
            for p in &mut buf {
                over(p, rgb, op);
            }
        } else if tag.starts_with("path") {
            let d = attr(tag, "d").unwrap();
            if let Some(stroke) = attr(tag, "stroke") {
                let op = attr(tag, "stroke-opacity")
                    .map(|s| s.parse::<f64>().unwrap())
                    .unwrap_or(1.0);
                let rgb = hex(stroke);
                let reach = halves(attr(tag, "stroke-width").unwrap()) / 2;
                let mut covered = vec![false; w * h];
                for line in subpaths(d, false) {
                    let &[a, b] = &line[..] else {
                        panic!("strokes are single lines")
                    };
                    let lo = [0, 1].map(|k| a[k].min(b[k]) - reach - view[k]);
                    let hi = [0, 1].map(|k| a[k].max(b[k]) + reach - view[k]);
                    for y in lo[1]..hi[1] {
                        for x in lo[0]..hi[0] {
                            covered[y as usize * w + x as usize] = true;
                        }
                    }
                }
                for (p, hit) in buf.iter_mut().zip(covered) {
                    if hit {
                        over(p, rgb, op);
                    }
                }
                continue;
            }
            let fill = attr(tag, "fill").or(group_fill).unwrap();
            let op = attr(tag, "fill-opacity")
                .map(|s| s.parse::<f64>().unwrap())
                .unwrap_or(group_op);
            let rgb = hex(fill);
            let mut turns = vec![0i32; (w + 1) * h];
            for points in subpaths(d, true) {
                for (k, a) in points.iter().enumerate() {
                    let b = points[(k + 1) % points.len()];
                    for y in a[1].min(b[1])..a[1].max(b[1]) {
                        turns[(y - vy) as usize * (w + 1) + (a[0] - vx) as usize] +=
                            (a[1] - b[1]).signum() as i32;
                    }
                }
            }
            for (row, turns) in buf.chunks_mut(w).zip(turns.chunks(w + 1)) {
                let mut winding = 0;
                for (p, turn) in row.iter_mut().zip(turns) {
                    winding += turn;
                    assert!(winding == 0 || winding == -1, "winding {winding}");
                    if winding != 0 {
                        over(p, rgb, op);
                    }
                }
            }
        }
    }
    (w, h, buf)
}

#[test]
fn semi_transparent_pixels_preserve_alpha_without_bleed_or_double_blend() {
    // 6×5 sprite: opaque white border, opaque red body, two semi-transparent shadow/glow shades
    // touching both each other and opaque cells, plus fully transparent holes.
    let key: [(char, [u8; 4]); 5] = [
        (' ', [255, 255, 255, 255]),
        ('r', [220, 40, 50, 255]),
        ('s', [0, 0, 0, 128]),
        ('g', [255, 220, 60, 64]),
        ('.', [99, 88, 77, 0]),
    ];
    let rows = ["      ", " rrgg ", " rrs. ", " .ss  ", "      "];
    let (w, h) = (6usize, 5usize);
    let expected_px: Vec<[u8; 4]> = rows
        .iter()
        .flat_map(|r| r.chars())
        .map(|c| key.iter().find(|(k, _)| *k == c).unwrap().1)
        .collect();
    let rgba: Vec<u8> = expected_px.iter().flatten().copied().collect();
    let image = Image::new(w as u32, h as u32, rgba).unwrap();

    for background in [Background::Fill, Background::Keep] {
        for mode in modes(background) {
            for minify in [false, true] {
                let options = Options {
                    minify,
                    ..mode.clone()
                };
                let (out, scene) = trace_with_scene(&image, &options);
                // Full-canvas backdrop must be omitted so white doesn't bleed under `s` and `g`.
                assert!(scene.background.is_none(), "{options:?}");
                assert!(out.svg.contains("fill-opacity="), "{svg}", svg = out.svg);
                // Two semi-transparent shades can abut without tucking, so crispEdges is set.
                assert!(
                    out.svg.contains(r#"shape-rendering="crispEdges""#),
                    "{options:?}\n{}",
                    out.svg
                );
                let (rw, rh, drawn) = render_rgba(&out.svg);
                assert_eq!((rw, rh), (w * 2, h * 2));
                for y in 0..rh {
                    for x in 0..rw {
                        let [er, eg, eb, ea] = expected_px[(y / 2) * w + (x / 2)];
                        let a = f64::from(ea) / 255.0;
                        let exp = [
                            f64::from(er) / 255.0 * a,
                            f64::from(eg) / 255.0 * a,
                            f64::from(eb) / 255.0 * a,
                            a,
                        ];
                        let got = drawn[y * rw + x];
                        for k in 0..4 {
                            assert!(
                                (got[k] - exp[k]).abs() < 1e-3,
                                "mismatch at ({x},{y}) ch {k}: got {got:?} exp {exp:?} with {options:?}\n{}",
                                out.svg
                            );
                        }
                    }
                }
            }
        }
    }

    // Color reduction with --colors still preserves semi-transparent paint layers.
    let reduced = Options {
        colors: Some(Colors::Max(3)),
        ..pixel(Layout::Stacked, Seam::Tuck, Background::Keep)
    };
    let (out, scene) = trace_with_scene(&image, &reduced);
    assert!(out.stats.colors <= 3);
    assert!(
        scene
            .layers
            .iter()
            .any(|l| matches!(l.paint, etch::Paint::Rgba(_))),
        "expected a semi-transparent layer to survive reduction: {:?}",
        scene.layers.iter().map(|l| l.paint).collect::<Vec<_>>()
    );
}

#[test]
fn drifting_lossy_grid_tracks_exact_source_boundaries() {
    // 40×40 art where Y row heights drift gently from 4 px in the top half to 5 px in the
    // bottom half (simulating AI/warped pixel art like wp14781184).
    let mut next = rng(73);
    let gw = 40usize;
    let gh = 40usize;
    let bx: Vec<usize> = (0..=gw).map(|i| i * 4).collect();
    let mut by = vec![0usize];
    for j in 0..gh {
        let step = if j < 20 { 4 } else { 5 };
        by.push(by.last().unwrap() + step);
    }
    let (w, h) = (*bx.last().unwrap(), *by.last().unwrap());
    let grid_colors: Vec<Rgb> = (0..gw * gh)
        .map(|_| SHADES[next() as usize % SHADES.len()])
        .collect();
    let mut rgba = vec![0u8; w * h * 4];
    for j in 0..gh {
        for i in 0..gw {
            let base = grid_colors[j * gw + i];
            for y in by[j]..by[j + 1] {
                for x in bx[i]..bx[i + 1] {
                    let off = (y * w + x) * 4;
                    for k in 0..3 {
                        let jitter = (next() % 9) as i16 - 4;
                        rgba[off + k] = (base[k] as i16 + jitter).clamp(0, 255) as u8;
                    }
                    rgba[off + 3] = 255;
                }
            }
        }
    }
    let image = Image::new(w as u32, h as u32, rgba).unwrap();
    let options = Options {
        colors: Some(Colors::Fixed(SHADES.to_vec())),
        ..pixel(Layout::Stacked, Seam::Tuck, Background::Keep)
    };
    let (out, scene) = trace_with_scene(&image, &options);
    assert_eq!(out.stats.work_size, (gw as u32, gh as u32));
    // Non-uniform drift switches to exact source-pixel coordinates (no uniform stretch).
    assert_eq!(scene.grid, None);
    assert!(
        out.svg.contains(&format!(r#"viewBox="0 0 {w} {h}""#)),
        "{}",
        &out.svg[..200]
    );
    assert!(!out.svg.contains("preserveAspectRatio"));

    // Verify rendered SVG matches the exact warped cell positions!
    let expected = Art::new(w, h, |idx| {
        let (x, y) = (idx % w, idx / w);
        let i = bx.partition_point(|&b| b <= x) - 1;
        let j = by.partition_point(|&b| b <= y) - 1;
        Some(grid_colors[j * gw + i])
    });
    assert_exact(&out.svg, &expected, &options);
}
