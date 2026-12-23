# Trace pipeline checks

From the repository root, run the suite with Rust and [uv](https://docs.astral.sh/uv/) installed.

```sh
uv run benchmarks/pipeline.py
```

The runner builds the locked release CLI, rasterizes the example artwork with resvg, traces each PNG, then renders the SVG at source resolution with the same renderer. Each case gets one warm-up and three measured CLI invocations. Every invocation must produce identical SVG bytes for that binary. The comparison uses the checked-in [reference](reference.json), which is re-recorded with each intentional engine change. The command exits nonzero for a failed check.

Find the summary in `target/pipeline/report.md`, the measurements in `results.json` and the PNGs and SVGs alongside them. Use `--out PATH` to keep a separate run. The GitHub workflow uploads the built-in examples and report even on a regression.

## What the twelve cases cover

- **Filaments and facets** exercise Photo Ultra on thin contours, small highlights, sharp tips and a transparent outline. Specific crops check details that a full-image average can hide.
- **Ramps, ink, tiles and cutouts** exercise gradients, centerline strokes, flat color boundaries and holes with four other presets.
- **Six sensitivity cases** recreate [issue #10](https://github.com/aikhe/etch/issues/10) with a clean grayscale ramp and two seeded perturbations of up to two channel levels, each with and without gradients. All six compare against the clean image. The issue's standalone example uses RGB. These checks include alpha, so their RMSE values have a different scale.

## Read the measurements

- **Full, edges and named crops** report root mean square error over premultiplied RGBA on the 0–255 scale. Lower is closer to the input. Edges include both pixels of a horizontal or vertical pair if any channel differs by more than 30. Each region fails separately when its error rises by more than the larger of 0.15 and 3% of its baseline.
- **Bytes** fails on growth above the larger of 1 KiB and 15% of the baseline. Path, region, gradient, line and cubic counts help explain changes.
- **Stage and total milliseconds** come from the CLI's `--timings`. The median excludes Python rendering and the warm-up. Timings vary by machine, so the checked-in reference omits them. The JSON includes every measured total.
- **Inputs** are fingerprinted over decoded pixels, target pixels when different, options and crop coordinates. A mismatched suite cannot pass by silently dropping an example.

## Compare two builds

Save the old release binary outside Cargo's build directory before editing the engine. For example, in PowerShell on Windows:

```powershell
cargo build --release --locked -p etch-cli
Copy-Item target/release/etch.exe target/base.exe
# Make the engine changes, then run both versions.
uv run benchmarks/pipeline.py --against target/base.exe --runs 5 --out target/ab
```

The runner builds the candidate automatically unless you pass `--candidate PATH`. On Unix, use `target/release/etch` and an executable copy. Runs alternate which binary goes first. For a timing check on an idle machine, add `--max-slowdown 15` to fail if any case's median total grows by more than both 15% and 5 ms. Set `RAYON_NUM_THREADS` to hold the thread count fixed. Compare the same build profile and thread count on both sides.

## Run your own PNGs locally

Put unrotated, 8-bit sRGB PNGs in a dedicated folder such as `target/samples`. Each uses Photo Ultra, 256 colors, smoothing 1 and precision 2. Add an optional `regions.json` keyed by filename stem. The [sample regions](portraits.json) fit the original 1024 × 1024 portrait and 1254 × 1254 logo. Rectangles are `[left, top, right, bottom]` with exclusive right and bottom edges. Only include keys for files present in the directory.

```sh
uv run benchmarks/pipeline.py --samples target/samples --record --out target/local-base
uv run benchmarks/pipeline.py --samples target/samples --out target/local-check
```

The first command writes a local `target/samples/reference.json`. Use the second for subsequent checks. Alternatively pass `--against PATH` to run both builds immediately. The default CI job only uses the built-in cases.

For an intentional reference change, inspect the old comparison and rendered files first. Running `uv run benchmarks/pipeline.py --record` **without** `--samples` replaces the repository reference. Review that diff with the engine change. Run `uv run --no-project python -m unittest discover -s benchmarks` to test the comparison rules.
