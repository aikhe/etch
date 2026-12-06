# rtv

Pure-Rust raster-to-vector engine built on a planar shared-edge mesh: the `rtv` library and CLI.

The library has zero required dependencies. `rayon` is optional behind the default `parallel` feature.

## How it works

Every boundary between two regions is found once on the pixel-corner lattice, shaped once, and referenced by both neighbors. Adjacent shapes therefore share mathematically identical curves.

| Stage | Module | What it does |
| --- | --- | --- |
| Color | `color.rs` | Oklab with an sRGB→linear LUT, plus `LumaChroma` (Rec.601 luma + Oklab a/b), which keeps sRGB anti-alias midpoints exact |
| Preprocess | `preprocess.rs` | Image stats (top-k color coverage, edge density, Laplacian noise, transparency) for `auto`, area downsampling to a per-detail pixel budget, bilateral denoise for photos |
| Palette | `quantize.rs` | De-blends anti-alias pixels to their nearer endpoint color, then Wu's 3D variance quantizer, weighted Lloyd in `LumaChroma`, a residual pass that gives small distinct features a slot, and Oklab merging |
| Regions | `segment.rs` | Red-black (checkerboard) ICM on a contrast-sensitive Potts MRF, 4-connected union-find components, region adjacency, speck absorption under a region budget |
| Mesh | `mesh.rs` | Crack graph on the `(W+1)×(H+1)` lattice; junctions (degree ≥ 3, image corners) split it into chains stored once as `left < right`; each region gets an outer loop and hole loops of `(chain, reversed)` refs |
| Curves | `curves.rs` | Per chain: 0.5 iso-crossing subpixel placement along the normal, multi-scale corner pinning, Taubin λ/μ smoothing with a light tether, Schneider-style cubic fitting with line collapse |
| SVG | `svg.rs` | Nesting tree, paint order, seam tuck, `<g id="color-rrggbb">` grouping, `--trim`, compact relative path data computed from rounded absolutes so shared edges serialize identically |

### Layouts

- `stacked` (default) paints back to front by nesting depth. A hole is dropped when its children cover it. Where a region abuts a sibling painted above it, its edge is offset up to 0.8 px under that sibling (capped by the sibling's thickness), so anti-aliasing cannot conflate into a hairline.
- `cutouts` emits each region as an exact compound path (outer loop + holes, `evenodd`) built from the shared chains, with zero overlap. Renderers show faint conflation seams along shared edges, as with any abutting-shape SVG.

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
| `--flat` | Solid fills only. M1 only emits solid fills; the flag is wired for gradients in M3 |
| `--trim` | Crop the viewBox to the exact bounds of the drawn shapes |
| `--max-paths` | Region budget; small regions merge until it fits |
| `-t, --timings` | Per-stage timings and stats on stderr |

## Milestone 1 scope

M1 is the planar shared-edge core: the topology, palette, regions, per-chain curves, and both layouts. The benchmark harness, SVGs, and `summary.json` are in `results/m1-audit/`; run it with `node results/m1-audit/bench.mjs`.

Not in M1:

- **M2:** anchor reduction and geometric primitive snapping (circles, ellipses, rounded rects), plus medial-axis centerline strokes for line art.
- **M3:** linear and radial gradient fills, and shared-edge raster polish for `ultra`.
