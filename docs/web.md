# Etch for WebAssembly

The [`etch-wasm` bindings](../crates/etch-wasm/src/lib.rs) expose the same [tracing engine](../README.md#engine) as the Rust library. Both entry points take RGBA8 pixels and run synchronously after module initialization.

## Build

Run [wasm-pack](https://github.com/rustwasm/wasm-pack) from the workspace root.

```sh
rustup target add wasm32-unknown-unknown
wasm-pack build crates/etch-wasm --target web --release --out-dir ../../pkg
```

The portable build emits an ES module, a WebAssembly binary, and TypeScript declarations in `pkg/`. Serve the JavaScript and `.wasm` files together.

## Tracing API

| Export | Result | Use |
| ------ | ------ | --- |
| `traceSvg` | `{ svg, stats }` | SVG output and trace statistics |
| `traceScene` | `{ svg, stats, palette, scene }` | Direct access to layers, paints, and paths |
| `version` | `string` | Engine version |

```js
import init, { traceScene } from "./pkg/etch_wasm.js";

await init();

export function vectorize({ data, width, height }) {
  return traceScene(data, width, height, {
    preset: "lineart",
    background: "remove",
    maxPaths: 1500,
  });
}
```

`vectorize` accepts Canvas `ImageData`. Both tracing functions expect a `Uint8Array` or `Uint8ClampedArray` of exactly `4 × width × height` bytes in straight-alpha RGBA order. Alpha below 128 is transparent (except with `preset: "pixel"`, which preserves semi-transparent `1..=254` alpha via `fill-opacity` and `paint.opacity` and treats only alpha `0` as transparent). Invalid dimensions, buffer lengths, or option values throw a message string.

### Options

The [tracing parameters](../README.md#tracing-parameters) map to [`TraceOptions`](../crates/etch-wasm/src/types.d.ts). Omitted fields use engine defaults.

| CLI | JavaScript |
| --- | ---------- |
| `--colors` | `colors: 16` or `colors: ["#111827", "#fff"]` |
| `--bg`, `--max-paths` | `background`, `maxPaths` |
| `--pixel-size` | `pixelSize: 4` or `pixelSize: 4.5` |
| `--gradients`, `--strokes` | Boolean overrides. `flat: true` disables both. |
| `--seam` | `seam: "tuck"`, `"stroke"`, or `"none"` |

### Scene geometry

`scene.layers` follows paint order. Each layer has a solid color or an index into `scene.gradients`. Items contain subpaths of lines and cubic Béziers. A null `stroke` denotes a closed fill. A numeric `stroke` gives the width of an open path.

Coordinates and widths are in source pixels. `trim`, `scale`, `width`, `precision`, and `minify` affect only the SVG string (except with `preset: "pixel"`, where `precision: 0` also omits half-pixel tucks and seam strokes from `scene`). For example, `width: 512` changes the exported SVG width while `scene.width` retains the input width.

## Threaded build

The optional `threads` feature enables Rayon. Run the build in a separate PowerShell session because the toolchain and linker flags apply to the entire session.

```powershell
rustup toolchain install nightly --profile minimal --component rust-src --target wasm32-unknown-unknown
$env:RUSTUP_TOOLCHAIN = "nightly"
$env:RUSTFLAGS = "-C target-feature=+atomics,+bulk-memory,+mutable-globals -C link-arg=--shared-memory -C link-arg=--max-memory=4294967296 -C link-arg=--import-memory -C link-arg=--export=__wasm_init_tls -C link-arg=--export=__tls_size -C link-arg=--export=__tls_align -C link-arg=--export=__tls_base"
wasm-pack build crates/etch-wasm --target web --release --out-dir ../../pkg-threaded -- --features threads -Zbuild-std=std,panic_abort
```

Serve `pkg-threaded/`, including `snippets/`, from the same origin over HTTPS or localhost. [Cross-origin isolation](https://developer.mozilla.org/en-US/docs/Web/API/Window/crossOriginIsolated) requires compatible response headers.

```http
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Initialize the pool once per module worker. Tracing still blocks the calling thread.

```js
import init, { initThreadPool, traceSvg } from "./pkg-threaded/etch_wasm.js";

await init();
await initThreadPool(navigator.hardwareConcurrency || 1);

self.onmessage = ({ data: { pixels, width, height, options } }) => {
  self.postMessage(traceSvg(pixels, width, height, options));
};
```

If `crossOriginIsolated` is false, `SharedArrayBuffer` is unavailable, or pool initialization fails, load the portable build in a fresh worker.
