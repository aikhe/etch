# Etch

Pure-Rust raster-to-vector engine built on a planar shared-edge mesh: the `etch` library, CLI, and WebAssembly build (`etch-wasm`).

The library has zero required dependencies. `rayon` is optional behind the default `parallel` feature.

## How it works

Every boundary between two regions is found once on the pixel-corner lattice, shaped once, and referenced by both neighbors. Adjacent shapes therefore share mathematically identical curves.

| Stage | Module | What it does |
| --- | --- | --- |
| Color | `color.rs` | Oklab with an sRGB→linear LUT, plus `LumaChroma` (Rec.601 luma + Oklab a/b), which keeps sRGB anti-alias midpoints exact |
| Preprocess | `preprocess.rs` | Image stats (top-k color coverage, edge density, Laplacian noise, transparency, 8×8 JPEG blockiness, coarse 4-bit color coverage) for `auto`, area downsampling to a per-detail pixel budget, edge-preserving bilateral passes (photo denoise, JPEG ringing on flat art, paper grain on cel/icon/line art) |
| Palette | `quantize.rs` | De-blends anti-alias pixels to their nearer endpoint color, then Wu's 3D variance quantizer, weighted Lloyd in `LumaChroma`, a residual pass that gives small distinct features a slot, and Oklab merging |
| Regions | `segment.rs` | Red-black (checkerboard) ICM on a contrast-sensitive Potts MRF, 4-connected union-find components, then a refine pass: anti-alias crumbs and bridges between two colors split pixel by pixel to the nearer side, near-duplicate colors merge, faint stipple and micro-holes absorb by area × contrast²; speck absorption under a region budget; unused palette entries are dropped |
| Mesh | `mesh.rs` | Crack graph on the `(W+1)×(H+1)` lattice; junctions (degree ≥ 3, image corners) split it into chains stored once as `left < right`; each region gets an outer loop and hole loops of `(chain, reversed)` refs |
| Curves | `curves.rs` | Per chain: coverage-sum subpixel placement (iso-crossing fallback), two-scale corner detection with non-maximum suppression, twicing Gaussian fairing, greedy G1 cubic fitting with data-tangent joints (max and RMS error bounds), near-straight cubics collapsed to lines |
| Gradients | `gradients.rs` | Shaded and photo presets: neighbors whose shared border is soft in the source link up when one gradient fits their union. Each linked group settles on a robust core that merges into one gradient region; failing that, it splits at the weakest link of its maximum spanning tree. Then single regions with smooth shading upgrade. Each fit ranks a linear axis (principal direction of the color slope) and elliptical and circular radial centers (luma extremes, and the meeting point of the slope lines) by 2-stop fits, then solves 2–4 piecewise-linear stops exactly by least squares over binned moments. All comparisons are against the source's own noise floor |
| Primitives | `primitives.rs` | Closed chains within 0.45 px of a circle, axis-aligned ellipse, or (rounded) rectangle, found from polygon moments, snap to it and emit `<circle>`, `<ellipse>`, `<rect rx>` |
| Strokes | `strokes.rs` | Line art only: exact Felzenszwalb–Huttenlocher distance transform, Zhang–Suen thinning, junction-split centerlines recentered on their cross-sections, width from the cross-section plus anti-aliased rim coverage, emitted as round-capped `stroke` paths in place of the region's fill |
| Polish | `polish.rs` | `ultra` only, against the unfiltered source. Chain points move along their normals toward the edge given by the source's coverage integral. Moves are smoothed and tapered to pinned junctions and corners, then refit. A move is kept only when a local exact-coverage render of the two sides beats the old curve by more than the segments it adds. Three damped passes run in parallel across chains. Then the finished scene is rasterized with exact area coverage and composited in paint order, and every solid color and gradient stop is refit by least squares. A fixed `--colors` palette is never changed |
| SVG | `svg.rs` | Nesting tree, paint order, gradient backdrop and `<linearGradient>`/`<radialGradient>` defs (gradient-filled paths are ungrouped, in paint order), seam tuck (consecutive hidden chains refit as one offset run of the drawn curve), primitives, ink strokes, `<g id="color-rrggbb">` grouping, `--trim`, compact relative path data computed from rounded absolutes so shared edges serialize identically (see [Path data](#path-data)) |

### Layouts

- `stacked` (default) paints back to front by nesting depth. A hole is dropped when its children cover it. Where a region abuts a sibling painted above it, its edge is offset up to 0.8 px under that sibling (capped by the sibling's thickness), so anti-aliasing cannot conflate into a hairline.
  Fills next to an ink stroke reach under it to its centerline. Primitives are used for untucked single-loop shapes.
- `cutouts` emits each region as an exact compound path (outer loop + holes, `evenodd`) built from the shared chains, with zero overlap. Renderers show faint conflation seams along shared edges, as with any abutting-shape SVG. Only isolated islands become primitives, so exact shared edges stay exact. Line art is not stroked in this layout.

## Local playground

With Rust and [uv](https://docs.astral.sh/uv/) installed, run this from the repository root:

```powershell
uv run playground/app.py
```

Open the local URL printed by Gradio (usually <http://127.0.0.1:7860>). The [Python playground](playground/app.py) builds the release CLI and traces with native Rust and Rayon. The first launch also installs the Python dependencies in an isolated environment. No WASM build is needed.

Choose **Open image** or use the clipboard button below the thumbnail. On narrow screens the controls sit below the preview. Changes trace automatically. **Precision** sets the number of decimal places in SVG coordinates (0–4). **Reset settings** restores the defaults and keeps your image.

Drag the divider to compare the original with the SVG. The browser renders the vector side directly. The raster preview fits within 1800 × 1800 pixels, and both sides stay aligned when trimming. **Copy SVG** and **Download SVG** give you the original CLI output. Timings include native image decoding and tracing and exclude preview rendering.

For fine detail in photos, choose **Photo** and **Ultra**. Above 50% smoothing, Etch applies less of the extra smoothing along edges it can locate in the source pixels. This preserves small bends in high-contrast contours while keeping the full smoothing setting on soft transitions.

## WebAssembly

Needs the `wasm32-unknown-unknown` target and [`wasm-pack`](https://github.com/rustwasm/wasm-pack). Build an ES module into `pkg/`:

```powershell
wasm-pack build crates/etch-wasm --target web --release --out-dir ../../pkg
```

```ts
import init, { traceSvg, traceScene } from "./pkg/etch_wasm.js";

await init();
const { data, width, height } = context.getImageData(0, 0, canvas.width, canvas.height);
const { svg, stats } = traceSvg(data, width, height, { preset: "auto", minify: true });
const { palette, scene } = traceScene(data, width, height, { colors: ["#111827", "#fff"] });
```

- Options mirror the CLI flags in camelCase. Use booleans for `gradients` and `strokes` to override the preset. Invalid values throw a message string.
- `scene` holds paint-ordered layers, gradients and path segments in source image pixels. Fill subpaths are closed; items with a `stroke` width are open paths.
- All types are in the generated `pkg/etch_wasm.d.ts`.
- Both exports are synchronous. In browsers, call them from a Web Worker to keep the UI responsive. The portable package above runs on one thread.

### Threaded WASM and browser tests

The optional `threads` feature enables Rayon through [wasm-bindgen-rayon](https://docs.rs/wasm-bindgen-rayon/). The [build script](crates/etch-wasm/build.py) builds both `pkg/` and `pkg-threaded/`. Only the threaded package requires nightly to rebuild the Rust standard library with atomics. From the repository root:

```powershell
rustup target add wasm32-unknown-unknown
rustup toolchain install nightly-2026-06-01 --profile minimal --component rust-src --target wasm32-unknown-unknown
python crates/etch-wasm/build.py
uvx --from playwright==1.64.1 playwright install chromium
uv run crates/etch-wasm/test_browser.py
```

The [Playwright test](crates/etch-wasm/test_browser.py) loads the generated packages into Chromium workers with and without isolation. It checks invalid inputs and compares SVGs, stats, palettes and scene geometry across both builds. It runs independently of the playground and needs no running server.

For a threaded browser app, serve both packages (including `pkg-threaded/snippets/`) from the same origin over HTTPS or localhost. Enable [cross-origin isolation](https://developer.mozilla.org/en-US/docs/Web/API/Window/crossOriginIsolated) with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`. When `crossOriginIsolated` and `SharedArrayBuffer` are available, load `pkg-threaded/etch_wasm.js` in a worker and await `init()` and `initThreadPool(n)` once before tracing. Otherwise, or if pool startup fails, use the portable package in a fresh worker. The host application handles this selection.

## CLI

Accepts PNG, JPEG, WebP, BMP, GIF, and TIFF inputs and honors EXIF orientation automatically.

```powershell
cargo build --release -p etch-cli
.\target\release\etch.exe input.png                      # writes input.svg
.\target\release\etch.exe -p cel -d ultra -o out.svg input.png
.\target\release\etch.exe --layout cutouts --trim -o cutout.svg input.png
.\target\release\etch.exe --width 512 --precision 1 -o web.svg input.webp
.\target\release\etch.exe --minify -o small.svg input.png
.\target\release\etch.exe -c "#111827,#3b82f6,#fff" -o palette.svg input.png
.\target\release\etch.exe a.png b.png c.png -o out\     # traced in parallel
```

| Flag | Meaning |
| --- | --- |
| `-o, --out` | SVG file, `-` for stdout, or a directory for several inputs. Default `<input>.svg` |
| `-p, --preset` | `auto` (default), `icon`, `lineart`, `cel`, `shaded`, `photo` |
| `-d, --detail` | `low`, `normal` (default), `high`, `ultra` |
| `-c, --colors` | Max colors `2..=256`, or a fixed hex palette |
| `-s, --smooth` | Curve smoothing `0..=1` |
| `--bg` | `fill` (backdrop rect, default), `remove` (transparent), `keep` (trace as shapes) |
| `--layout` | `stacked` (default) or `cutouts` |
| `--flat` | Solid fills only: no gradients, and no centerline strokes for line art |
| `--gradients on\|off`, `--strokes on\|off` | Override the preset independently. `--flat` disables both and cutouts never use strokes |
| `--trim` | Crop the viewBox to the exact bounds of the drawn shapes |
| `--scale` | Multiply output SVG coordinates and viewBox by a positive factor |
| `--width` | Scale output SVG proportionally to a target width in pixels (conflicts with `--scale`) |
| `--precision` | Decimal places for SVG coordinates `0..=4` (default `2`) |
| `--minify` | Compact markup: no newlines or group ids, `#rgb` colors where exact, no zero `x`/`y`, and a lone item carries its own fill instead of a group |
| `--max-paths` | Region budget; small regions merge until it fits |
| `-t, --timings` | Per-stage timings and stats on stderr |

### Path data

Every coordinate is rounded to `--precision` first, and commands are relative offsets between those rounded points, so output never drifts and shared edges always match. On top of that:

- Axis-aligned lines use `h`/`v`, and repeated commands drop their letter.
- A cubic whose first handle exactly mirrors the previous cubic's second handle uses `s`.
- A closed subpath's final line back to its start is left to `z`.
- A later subpath in the same path moves with a relative `m` when that is shorter, and its extra pairs are implicit `l`.
- Numbers skip separators the grammar does not need: `-` always starts a number, and so does `.` after a number that already has one (`1.5.5` is `1.5 .5`).

These change how the rounded geometry is written, never the geometry itself. `--minify` changes markup only, never path data.

### Gradients

Gradient geometry is written in `userSpaceOnUse` coordinates. Linear gradients use `x1 y1 x2 y2`. Radial gradients use a unit circle mapped through `gradientTransform`, so they can be elliptical and rotated. Stops are sorted with offsets in `0..1` at 4 decimals. `objectBoundingBox` units are not used: resvg resolves them against a path's control-point bounds while browsers use its tight bounds, so the same gradient would render differently.

### Line art strokes

With `-p lineart`, stacked layout, and without `--flat`, each thin ink region is skeletonized. A region becomes strokes only when they redraw it: its ink is at most 12 px wide, its centerlines are at least 3× longer than wide (not a blob), at most 10% of their length lies in stubs between nearby junctions (dense crossings), and the redrawn strokes disagree with at most 15% of its pixels. Otherwise it stays a filled shape.

