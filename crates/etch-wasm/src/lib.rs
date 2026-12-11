//! JavaScript bindings for the Etch engine: `traceSvg` returns SVG text and stats, `traceScene`
//! also returns the drawing as structured geometry in source image pixels.

mod options;
mod output;

use etch::{Image, Options};
use serde::Serialize;
use wasm_bindgen::prelude::*;

use output::{SceneResult, SvgResult};

#[cfg(all(feature = "threads", target_arch = "wasm32"))]
pub use wasm_bindgen_rayon::init_thread_pool;

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &'static str = include_str!("types.d.ts");

/// Engine version.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").into()
}

/// Traces straight-alpha RGBA pixels into an SVG document.
#[wasm_bindgen(js_name = traceSvg, unchecked_return_type = "TraceSvgResult")]
pub fn trace_svg(
    #[wasm_bindgen(unchecked_param_type = "Uint8Array | Uint8ClampedArray")] rgba: Vec<u8>,
    width: u32,
    height: u32,
    #[wasm_bindgen(unchecked_param_type = "TraceOptions | null | undefined")] options: JsValue,
) -> Result<JsValue, JsValue> {
    let (image, options) = input(rgba, width, height, options)?;
    to_js(&SvgResult::from(etch::trace(&image, &options)))
}

/// Like `traceSvg`, also returning the palette and the scene geometry.
#[wasm_bindgen(js_name = traceScene, unchecked_return_type = "TraceSceneResult")]
pub fn trace_scene(
    #[wasm_bindgen(unchecked_param_type = "Uint8Array | Uint8ClampedArray")] rgba: Vec<u8>,
    width: u32,
    height: u32,
    #[wasm_bindgen(unchecked_param_type = "TraceOptions | null | undefined")] options: JsValue,
) -> Result<JsValue, JsValue> {
    let (image, options) = input(rgba, width, height, options)?;
    let (trace, scene) = etch::trace_with_scene(&image, &options);
    to_js(&SceneResult::new(trace, &scene))
}

/// Validates the pixel buffer and the options object.
fn input(
    rgba: Vec<u8>,
    width: u32,
    height: u32,
    options: JsValue,
) -> Result<(Image, Options), JsValue> {
    let raw: Option<options::RawOptions> = serde_wasm_bindgen::from_value(options)
        .map_err(|e| JsValue::from_str(&format!("`options` must be an object: {e}")))?;
    let options = Options::try_from(raw.unwrap_or_default()).map_err(|e| JsValue::from_str(&e))?;
    // Reuse the allocation wasm-bindgen made when copying the JS array into linear memory.
    let image = Image::new(width, height, rgba).map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok((image, options))
}

/// Plain objects and arrays, with `null` for absent values.
fn to_js(value: &impl Serialize) -> Result<JsValue, JsValue> {
    value
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(|e| JsValue::from_str(&e.to_string()))
}
