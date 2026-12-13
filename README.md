# Etch

Convert raster images into SVG and editable vector geometry. It builds a planar mesh from regions of similar color, then fits lines and cubic Bézier curves along their shared edges.

> Available as a [Rust library](#rust-library), [WebAssembly module](#webassembly), and [CLI](#cli).

## Engine

Etch fits each boundary **once**. Adjacent regions traverse the same curve in opposite directions, so their contours still match after smoothing.

1. **Palette.** After [edge-preserving filtering](crates/etch/src/preprocess.rs), [Wu quantization and Lloyd refinement](crates/etch/src/quantize.rs) extract a palette from the image. A fixed palette bypasses palette extraction.
2. **Regions.** [Segmentation](crates/etch/src/segment.rs) assigns palette colors using local contrast, then groups four-connected pixels of the same color. Where a single [linear or radial gradient](crates/etch/src/gradients.rs) fits several color bands, Etch merges them before tracing.
3. **Geometry.** The [mesh](crates/etch/src/mesh.rs) stores each boundary as a chain of pixel edges. Outer contours and holes reference these chains by direction. The [curve fitter](crates/etch/src/curves.rs) estimates subpixel positions, pins corners, and fits lines and cubics. Matching outlines become [SVG primitives](crates/etch/src/primitives.rs). Thin ink can become [centerline strokes](crates/etch/src/strokes.rs).
4. **Output.** The [scene builder](crates/etch/src/svg.rs) orders layers for SVG rendering. `stacked` overlaps hidden edges to suppress seams. `cutouts` preserves exact shared contours without overlap.

## Tracing parameters

`--preset auto` (default) selects a preset from image statistics. These [defaults](crates/etch/src/options.rs) apply at `normal` detail.

| Preset    | Max colors | Base fit tolerance | Processing                         |
| --------- | ---------: | -----------------: | ---------------------------------- |
| `icon`    |         16 |            0.90 px | Low smoothing                      |
| `lineart` |          6 |            0.50 px | Centerline strokes in stacked mode |
| `cel`     |         24 |            0.50 px | Merging of near-identical fills    |
| `shaded`  |         48 |            0.65 px | Gradient fitting                   |
| `photo`   |         80 |            0.80 px | Denoising and gradient fitting     |

### Overrides and SVG output

| CLI option                 | Values                                     | Effect                                                                                                                |
| -------------------------- | ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------- |
| `--detail`                 | `low`, `normal` (default), `high`, `ultra` | Sets pixel and region budgets and curve tolerance. `ultra` adds [source-based refinement](crates/etch/src/polish.rs). |
| `--colors`                 | 2–256 or a comma-separated hex palette     | Caps palette size or fixes the colors.                                                                                |
| `--smooth`                 | 0–1                                        | Controls curve smoothing from sharp to smooth.                                                                        |
| `--max-paths`              | Region count                               | Limits regions during segmentation. Final SVG path count can differ.                                                  |
| `--gradients`, `--strokes` | `on` or `off`                              | Override gradient fitting and centerline extraction independently. Strokes require `stacked`.                         |
| `--flat`                   | Flag                                       | Disables both gradients and centerline strokes.                                                                       |
| `--bg`                     | `fill` (default), `remove`, `keep`         | Draws a backdrop, removes it, or traces it as shapes.                                                                 |
| `--layout`                 | `stacked` (default), `cutouts`             | Selects overlapping layers or non-overlapping fills.                                                                  |
| `--seam`                   | `tuck` (default), `stroke`, `none`         | Extends hidden edges, adds matching strokes, or disables seam treatment in stacked mode.                              |
| `--trim`                   | Flag                                       | Crops the SVG viewBox to visible geometry.                                                                            |
| `--scale` or `--width`     | Positive factor or width in pixels         | Scales the SVG proportionally. Mutually exclusive.                                                                    |
| `--precision`              | 0–4 (default 2)                            | Sets decimal places for SVG coordinates.                                                                              |
| `--minify`                 | Flag                                       | Compacts SVG markup without changing path geometry.                                                                   |

[Rust](crates/etch/src/options.rs) uses `background`, `max_paths`, and `sizing`. [WebAssembly](crates/etch-wasm/src/types.d.ts) uses `background`, `maxPaths`, and booleans for toggles. Seam treatment is fixed to `tuck` in WebAssembly.

## Interfaces

### CLI

The [v0.1.0 binaries](https://github.com/aikhe/etch/releases/tag/v0.1.0) are unsigned. The macOS build is not notarized.

```sh
cargo install --locked --path crates/etch-cli
etch input.png
etch photo.jpg -p photo -d ultra --timings
```

The [CLI](crates/etch-cli/src/main.rs) writes `<input>.svg` by default. `--timings` reports stage timings and geometry counts on stderr.

### Rust library

```rust
let image = etch::Image::new(width, height, rgba)?;
let (trace, scene) = etch::trace_with_scene(&image, &etch::Options::default());
```

The [library](crates/etch/src/lib.rs) accepts straight-alpha RGBA8. `trace.svg` contains the document. Multiply scene coordinates by `scene.scale` to get source pixels.

### WebAssembly

```js
import init, { traceScene } from "./pkg/etch_wasm.js";

await init();
const { data, width, height } = imageData;
const { svg, scene } = traceScene(data, width, height, { preset: "auto" });
```

The bindings return geometry in source pixels. [Build and threading](docs/web.md) · [TypeScript definitions](crates/etch-wasm/src/types.d.ts)

## Feedback & Bug Reports

Found a tracing artifact, a missing option, or a crash? [Open an issue](https://github.com/aikhe/etch/issues/new) with your OS, Etch version (`etch --version` for the CLI), and a minimal reproduction. For rendering issues, include the source image and generated SVG if you can share them.

## License

[MIT](LICENSE)
