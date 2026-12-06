# rtv

Pure-Rust raster-to-vector engine built on a planar shared-edge mesh: the `rtv` library and CLI.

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
| Primitives | `primitives.rs` | Closed chains within 0.45 px of a circle, axis-aligned ellipse, or (rounded) rectangle, found from polygon moments, snap to it and emit `<circle>`, `<ellipse>`, `<rect rx>` |
| Strokes | `strokes.rs` | Line art only: exact Felzenszwalb–Huttenlocher distance transform, Zhang–Suen thinning, junction-split centerlines recentered on their cross-sections, width from the cross-section plus anti-aliased rim coverage, emitted as round-capped `stroke` paths in place of the region's fill |
| SVG | `svg.rs` | Nesting tree, paint order, seam tuck (consecutive hidden chains refit as one offset run of the drawn curve), primitives, ink strokes, `<g id="color-rrggbb">` grouping, `--trim`, compact relative path data computed from rounded absolutes so shared edges serialize identically |

### Layouts

- `stacked` (default) paints back to front by nesting depth. A hole is dropped when its children cover it. Where a region abuts a sibling painted above it, its edge is offset up to 0.8 px under that sibling (capped by the sibling's thickness), so anti-aliasing cannot conflate into a hairline.
  Fills next to an ink stroke reach under it to its centerline. Primitives are used for untucked single-loop shapes.
- `cutouts` emits each region as an exact compound path (outer loop + holes, `evenodd`) built from the shared chains, with zero overlap. Renderers show faint conflation seams along shared edges, as with any abutting-shape SVG. Only isolated islands become primitives, so exact shared edges stay exact. Line art is not stroked in this layout.

## CLI

```powershell
cargo build --release -p rtv-cli
.\target\release\rtv.exe input.png                      # writes input.svg
.\target\release\rtv.exe -p cel -d ultra -o out.svg input.png
.\target\release\rtv.exe --layout cutouts --trim -o cutout.svg input.png
.\target\release\rtv.exe -c "#111827,#3b82f6,#fff" -o palette.svg input.png
.\target\release\rtv.exe a.png b.png c.png -o out\     # traced in parallel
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
| `--flat` | Solid fills only: no centerline strokes for line art |
| `--trim` | Crop the viewBox to the exact bounds of the drawn shapes |
| `--max-paths` | Region budget; small regions merge until it fits |
| `-t, --timings` | Per-stage timings and stats on stderr |

### Line art strokes

With `-p lineart`, stacked layout, and without `--flat`, each thin ink region is skeletonized. A region becomes strokes only when they redraw it: its ink is at most 12 px wide, its centerlines are at least 3× longer than wide (not a blob), at most 10% of their length lies in stubs between nearby junctions (dense crossings), and the redrawn strokes disagree with at most 15% of its pixels. Otherwise it stays a filled shape.

