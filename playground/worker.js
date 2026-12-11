// One coordinator per playground. The threaded module starts its Rayon pool here
// so synchronous trace calls and waits for parallel work stay off the UI thread.
async function start() {
  const threads = Number(new URL(self.location.href).searchParams.get("threads"));
  const engine = threads > 1
    ? await import("../pkg-threaded/etch_wasm.js")
    : await import("../pkg/etch_wasm.js");
  await engine.default();
  if (threads > 1) await engine.initThreadPool(threads);

  self.onmessage = ({ data: { rgba, width, height, options } }) => {
    try {
      const started = performance.now();
      const { svg, stats } = engine.traceSvg(new Uint8Array(rgba), width, height, options);
      self.postMessage({ svg, stats, elapsedMs: performance.now() - started });
    } catch (error) {
      // Bad input throws a string. A trap leaves the instance unusable.
      self.postMessage({ error: String(error), fatal: typeof error !== "string" });
    }
  };
  self.postMessage({ ready: true });
}

start().catch((error) => self.postMessage({ error: String(error), fatal: true }));
