// Traces off the main thread. Receives `{ rgba, width, height, options }` and replies with
// `{ svg, stats, elapsedMs }`, or `{ error, fatal }`.

import init, { traceSvg } from "../pkg/etch_wasm.js";

// Awaited per message: a message sent while the module is still loading must not be dropped.
const ready = init();

self.onmessage = async ({ data: { rgba, width, height, options } }) => {
  try {
    await ready;
    const started = performance.now();
    const { svg, stats } = traceSvg(new Uint8Array(rgba), width, height, options);
    self.postMessage({ svg, stats, elapsedMs: performance.now() - started });
  } catch (error) {
    // The engine throws strings for bad input; anything else leaves the instance unusable.
    self.postMessage({ error: String(error), fatal: typeof error !== "string" });
  }
};
