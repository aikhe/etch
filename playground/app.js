/** @import { TraceOptions, TraceStats } from "../pkg/etch_wasm.js" */

const $ = (id) => document.getElementById(id);
const viewer = document.querySelector(".viewer");
const form = $("controls");
const compare = $("compare");
const stage = $("stage");
const raster = $("raster");
const vector = $("vector");

/** @type {{ name: string, pixels: ImageData } | null} */
let source = null;
/** The latest SVG traced from `source`. */
let svg = "";

const canShare = self.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined";
const single = new URLSearchParams(location.search).get("threads") === "1";
// Limit the memory and startup cost of a pool on machines with many logical cores.
let threads = canShare && !single ? Math.min(navigator.hardwareConcurrency || 1, 8) : 1;
let worker;
let ready = false;
/** The source being traced, or null when the worker is idle. */
let tracing = null;
/** A trace was requested while the worker was starting or busy. */
let stale = false;

function startWorker() {
  ready = false;
  const url = new URL("worker.js", import.meta.url);
  url.searchParams.set("threads", threads);
  const next = new Worker(url, { type: "module" });
  worker = next;
  // A blocked nested worker can leave initThreadPool pending forever. Terminate
  // its parent too, so a partially started pool cannot outlive the fallback.
  const timeout = threads > 1 ? setTimeout(() => failed("Pool startup timed out"), 10000) : null;
  function failed(reason) {
    if (worker !== next) return;
    clearTimeout(timeout);
    next.terminate();
    tracing = null;
    if (threads > 1) {
      console.warn("Etch is falling back to one thread.", reason);
      threads = 1;
      startWorker();
      trace();
    } else {
      worker = null;
      setStatus("Could not load the engine. Run python playground/build.py and reload.");
    }
  }
  next.onerror = (event) => failed(event.message);
  next.onmessage = ({ data }) => {
    if (worker !== next) return;
    if (data.ready) {
      clearTimeout(timeout);
      ready = true;
      if (stale) trace();
    } else if (!ready || (data.fatal && threads > 1)) {
      failed(data.error);
    } else {
      finish(data);
    }
  };
}

/** Runs one trace at a time; changes made meanwhile collapse into a single follow-up. */
function trace() {
  if (!source || !worker) return;
  if (!ready) {
    stale = true;
    setStatus("Loading engine…");
    return;
  }
  if (tracing) {
    stale = true;
    return;
  }
  const { data, width, height } = source.pixels;
  const rgba = data.slice().buffer;
  tracing = source;
  stale = false;
  setStatus("Tracing…");
  worker.postMessage({ rgba, width, height, options: readOptions() }, [rgba]);
}

/** @param {{ svg: string, stats: TraceStats, elapsedMs: number } | { error: string, fatal: boolean }} reply */
function finish(reply) {
  const current = tracing === source;
  tracing = null;
  if ("error" in reply) {
    if (reply.fatal) {
      worker.terminate();
      startWorker();
    }
    setStatus(reply.error);
  } else if (current) {
    show(reply.svg);
    showStats(reply);
    setStatus("");
  }
  if (stale) trace();
}

/** @returns {TraceOptions} */
function readOptions() {
  const data = new FormData(form);
  const toggle = (name) => ({ auto: undefined, on: true, off: false })[data.get(name)];
  return {
    preset: data.get("preset"),
    detail: data.get("detail"),
    colors: data.has("autoColors") ? undefined : Number(data.get("colors")),
    smooth: data.has("autoSmooth") ? undefined : Number(data.get("smooth")),
    layout: data.get("layout"),
    background: data.get("background"),
    gradients: toggle("gradients"),
    strokes: toggle("strokes"),
    precision: Number(data.get("precision")),
    minify: data.has("minify"),
    trim: data.has("trim"),
  };
}

/** Disables sliders left on auto and prints the values of the others. */
function syncControls() {
  for (const auto of form.querySelectorAll("[data-auto]")) {
    const range = form.elements.namedItem(auto.dataset.auto);
    range.disabled = auto.checked;
    form.querySelector(`[data-for="${auto.dataset.auto}"]`).value = auto.checked ? "" : range.value;
  }
}

/** Places the SVG over the raster by its viewBox, so trimmed output stays aligned. */
function show(next) {
  svg = next;
  const { width, height } = source.pixels;
  const [x, y, w, h] = svg.match(/viewBox="([^"]+)"/)[1].split(" ").map(Number);
  Object.assign(vector.style, {
    left: `${(x / width) * 100}%`,
    top: `${(y / height) * 100}%`,
    width: `${(w / width) * 100}%`,
    height: `${(h / height) * 100}%`,
  });
  URL.revokeObjectURL(vector.src);
  vector.src = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml" }));
  vector.hidden = false;
  $("copy").disabled = $("download").disabled = false;
}

/** @param {{ stats: TraceStats, elapsedMs: number }} reply */
function showStats({ stats, elapsedMs }) {
  const bytes = new Blob([svg]).size;
  const entries = [
    ["Time", `${Math.round(elapsedMs)} ms`],
    ["Threads", threads],
    ["SVG", `${(bytes / 1024).toFixed(1)} KB`],
    ["Preset", stats.preset],
    ["Colors", stats.colors],
    ["Paths", stats.paths],
    ["Cubics / lines", `${stats.cubics} / ${stats.lines}`],
    ["Gradients", stats.gradients],
  ];
  $("stats").replaceChildren(
    ...entries.map(([label, value]) => {
      const item = document.createElement("div");
      item.className = "stats__item";
      const term = document.createElement("dt");
      term.className = "stats__label";
      term.textContent = label;
      const detail = document.createElement("dd");
      detail.className = "stats__value";
      detail.textContent = value;
      item.append(term, detail);
      return item;
    }),
  );
}

function setStatus(text) {
  $("status").textContent = text;
}

/** Sizes the comparison: scaled to the stage, or one image pixel per CSS pixel. */
function layout() {
  if (!source) return;
  const { width, height } = source.pixels;
  const style = getComputedStyle(stage);
  const room = (size, a, b) => size - parseFloat(a) - parseFloat(b);
  const scale =
    document.querySelector('input[name="zoom"]:checked').value === "full"
      ? 1
      : Math.min(
          room(stage.clientWidth, style.paddingLeft, style.paddingRight) / width,
          room(stage.clientHeight, style.paddingTop, style.paddingBottom) / height,
        );
  compare.style.width = `${width * scale}px`;
  compare.style.height = `${height * scale}px`;
  raster.style.imageRendering = scale > 1 ? "pixelated" : "auto";
}

function setSource(name, pixels) {
  source = { name, pixels };
  svg = "";
  raster.width = pixels.width;
  raster.height = pixels.height;
  raster.getContext("2d").putImageData(pixels, 0, 0);
  vector.hidden = true;
  $("copy").disabled = $("download").disabled = true;
  $("stats").replaceChildren();
  $("empty").hidden = true;
  compare.hidden = false;
  layout();
  trace();
}

async function openFile(file) {
  try {
    const bitmap = await createImageBitmap(file);
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const context = canvas.getContext("2d");
    context.drawImage(bitmap, 0, 0);
    bitmap.close();
    const pixels = context.getImageData(0, 0, canvas.width, canvas.height);
    setSource(file.name.replace(/\.[^.]+$/, ""), pixels);
  } catch {
    setStatus(`Could not decode ${file.name}.`);
  }
}

/** A small scene with flat shapes, soft gradients, thin lines and text. */
function sample() {
  const canvas = new OffscreenCanvas(640, 440);
  const g = canvas.getContext("2d");
  const polygon = (color, points) => {
    g.fillStyle = color;
    g.beginPath();
    for (const [x, y] of points) g.lineTo(x, y);
    g.fill();
  };
  const disc = (fill, x, y, r) => {
    g.fillStyle = fill;
    g.beginPath();
    g.arc(x, y, r, 0, Math.PI * 2);
    g.fill();
  };

  const sky = g.createLinearGradient(0, 0, 0, 440);
  sky.addColorStop(0, "#1d3557");
  sky.addColorStop(1, "#f1a66a");
  g.fillStyle = sky;
  g.fillRect(0, 0, 640, 440);

  const sun = g.createRadialGradient(455, 120, 0, 455, 120, 70);
  sun.addColorStop(0, "#fff7d6");
  sun.addColorStop(1, "#ffb703");
  disc(sun, 455, 120, 70);

  polygon("#457b9d", [[0, 330], [150, 170], [290, 330]]);
  polygon("#2a5674", [[130, 340], [330, 140], [540, 340]]);
  polygon("#f1faee", [[295, 175], [330, 140], [367, 175], [346, 168], [330, 184], [314, 168]]);
  polygon("#1b4332", [[0, 440], [0, 330], [180, 290], [420, 350], [640, 300], [640, 440]]);

  g.strokeStyle = "#111";
  g.lineWidth = 3;
  g.lineCap = "round";
  for (const [x, y] of [[90, 80], [140, 60], [185, 95]]) {
    g.beginPath();
    g.moveTo(x - 14, y);
    g.quadraticCurveTo(x - 6, y - 10, x, y);
    g.quadraticCurveTo(x + 6, y - 10, x + 14, y);
    g.stroke();
  }

  g.fillStyle = "#e63946";
  g.beginPath();
  g.roundRect(32, 368, 170, 48, 12);
  g.fill();
  g.fillStyle = "#fff";
  g.font = "bold 30px system-ui, sans-serif";
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.fillText("ETCH", 117, 393);

  setSource("sample", g.getImageData(0, 0, 640, 440));
}

form.addEventListener("input", () => {
  syncControls();
  trace();
});
form.addEventListener("submit", (event) => event.preventDefault());

$("open").addEventListener("click", () => $("file").click());
$("sample").addEventListener("click", sample);
$("file").addEventListener("change", (event) => {
  const [file] = event.target.files;
  if (file) openFile(file);
  event.target.value = "";
});

addEventListener("dragover", (event) => {
  event.preventDefault();
  viewer.classList.add("viewer--dragging");
});
addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) viewer.classList.remove("viewer--dragging");
});
addEventListener("drop", (event) => {
  event.preventDefault();
  viewer.classList.remove("viewer--dragging");
  const [file] = event.dataTransfer.files;
  if (file) openFile(file);
});

$("split").addEventListener("input", (event) => {
  compare.style.setProperty("--split", `${event.target.value}%`);
});
$("checker").addEventListener("change", (event) => {
  compare.classList.toggle("compare--checker", event.target.checked);
});
$("zoom").addEventListener("change", layout);
new ResizeObserver(layout).observe(stage);

$("copy").addEventListener("click", async () => {
  await navigator.clipboard.writeText(svg);
  setStatus("Copied.");
});
$("download").addEventListener("click", () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml" }));
  link.download = `${source.name}.svg`;
  link.click();
  URL.revokeObjectURL(link.href);
});

syncControls();
startWorker();
