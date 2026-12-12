# /// script
# requires-python = ">=3.11"
# dependencies = ["gradio==6.33.0", "pillow>=11"]
# ///
"""Local raster-to-SVG playground. Run with `uv run playground/app.py`."""

import os
import re
import subprocess
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import gradio as gr
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / os.environ.get("CARGO_TARGET_DIR", "target")
ETCH = TARGET / "release" / ("etch.exe" if os.name == "nt" else "etch")

# Gradio's theme controls colors and typography. Scope layout overrides to this playground.
LAYOUT = """
.main.fillable:has(#workspace) { padding: 0; }
#workspace { height: 100dvh; padding: 16px 20px; gap: 28px; flex-wrap: nowrap; }
#settings, #viewer { height: 100%; min-height: 0; overflow-y: auto; }
#viewer { display: grid; grid-template: auto minmax(160px, 1fr) auto auto / minmax(0, 1fr); }
#toolbar, #toolbar .row { align-items: center; }
#svg-source textarea { font-family: var(--font-mono); }
#stage .slider-wrap, #stage img.preview { height: 100%; max-height: none !important; }
#stage img.preview { width: 100%; object-fit: contain; }
#source, #stage, #workspace img { border-radius: 0; }
#workspace .form { background: transparent; border: 0; box-shadow: none; }
#workspace .top-panel { border: 0; box-shadow: none; }
#workspace .top-panel button::after { display: none; }
#settings { container-type: inline-size; flex-wrap: nowrap; gap: 15px; scrollbar-width: thin; }
#settings > * { flex-shrink: 0; }
#settings .form { gap: 16px; }
#settings .form > * { border: 0; }

/* Open image handles file selection. Keep paste, fullscreen and clear below the image. */
#source .image-container {
    display: flex; flex-flow: row wrap; justify-content: center; column-gap: 6px;
}
#source .upload-container.reduced-height {
    order: -1; flex: 0 0 100%; height: calc(100% - 36px); min-height: 0;
}
#source .source-selection, #source .top-panel { display: contents; }
#source:not(.fullscreen) img { object-fit: contain; }
#source .source-selection button, #source .top-panel button {
    display: grid; place-items: center; width: 32px; height: 32px; margin: 0; border: 0;
}
#source .source-selection button[aria-label="Upload file"] { display: none; }
#source .top-panel button { order: 1; }
#source :is(.source-selection, .top-panel) svg { width: 17px; height: 17px; }
#source button[aria-label="Remove Image"] > div { display: none; }
#source button[aria-label="Remove Image"]::before {
    content: ""; width: 16px; height: 16px; background: currentColor;
    mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' stroke-linejoin='round' stroke-linecap='round'%3E%3Cpath d='M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7'/%3E%3C/svg%3E") center / contain no-repeat;
}

#precision :is(.tab-like-container, .min_value, .max_value) { display: none; }
#precision .slider_input_container { padding: 0 3px 7px; }
#precision-scale { margin-top: -10px; }
#precision-scale p { display: flex; justify-content: space-between; margin: 0 3px; }
#precision-scale strong { width: 18px; text-align: center; font: 12px system-ui; }

@media (min-width: 761px) and (max-height: 820px) {
    #settings { gap: 10px; }
}
@media (max-width: 760px) {
    #workspace { height: auto; flex-direction: column; padding: 12px; gap: 20px; }
    #settings, #viewer { width: 100%; height: auto; overflow: visible; }
    #viewer { order: -1; grid-template-rows: auto min(70vw, 55dvh) auto auto; }
}
"""


def sample():
    """Flat shapes, shaded sky and fine lines for trying the different presets."""
    sky = Image.linear_gradient("L").resize((640, 440))
    image = ImageOps.colorize(sky, "#1d3557", "#f1a66a")
    pen = ImageDraw.Draw(image)
    glow = Image.radial_gradient("L").resize((140, 140))
    sun = ImageOps.colorize(glow, "#fff7d6", "#ffb703", whitepoint=180)
    image.paste(sun, (385, 50), glow.point(lambda v: 255 if v < 180 else 0))
    pen.polygon([(0, 330), (150, 170), (290, 330)], "#457b9d")
    pen.polygon([(130, 340), (330, 140), (540, 340)], "#2a5674")
    pen.polygon([(295, 175), (330, 140), (367, 175), (338, 168), (325, 181)], "#f1faee")
    pen.polygon([(0, 440), (0, 330), (180, 290), (420, 350), (640, 300), (640, 440)], "#1b4332")
    for x, y in [(90, 80), (140, 60), (185, 95)]:
        for left in (x - 14, x):
            pen.arc((left, y - 6, left + 14, y + 8), 180, 360, "#111111", width=3)
    return image


def comparison(source, output, checker):
    if not source or not output:
        return None
    with Image.open(source) as image:
        original = ImageOps.exif_transpose(image).convert("RGBA")
    w, h = original.size
    # Keep the SVG as vectors at every zoom. Use the original canvas for alignment
    # even when the downloaded file has a trimmed viewBox.
    original.thumbnail((1800, 1800))
    backdrop = ""
    if checker:
        board = Image.new("RGBA", original.size, "#222222")
        pen = ImageDraw.Draw(board)
        for y in range(0, board.height, 12):
            for x in range(y % 24, board.width, 24):
                pen.rectangle((x, y, x + 11, y + 11), fill="#333333")
        original = Image.alpha_composite(board, original)
        backdrop = (
            '<defs><pattern id="checker" patternUnits="userSpaceOnUse" width="24" height="24">'
            '<rect width="24" height="24" fill="#222"/>'
            '<path d="M0 0h12v12H0zM12 12h12v12H12z" fill="#333"/></pattern></defs>'
            f'<rect width="{original.width}" height="{original.height}" fill="url(#checker)"/>'
        )
    body = output.read_text(encoding="utf-8").partition(">")[2]
    preview = output.with_suffix(".checked.svg" if checker else ".plain.svg")
    preview.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{original.width}" height="{original.height}">'
        f'{backdrop}<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none">{body}</svg>',
        encoding="utf-8",
    )
    return original, str(preview)


def trace(
    folder,
    source,
    preset,
    detail,
    colors,
    smooth,
    layout,
    background,
    gradients,
    strokes,
    precision,
    minify,
    trim,
    checker,
):
    if not source:
        return empty_result("Choose an image or load the sample to start.")
    cmd = [
        str(ETCH),
        "--timings",
        "--out",
        "-",
        "--preset",
        preset,
        "--detail",
        detail,
        "--layout",
        layout,
        "--bg",
        background,
        "--precision",
        str(int(precision)),
    ]
    for name, value in [
        ("colors", colors),
        ("smooth", smooth),
        ("gradients", gradients),
        ("strokes", strokes),
    ]:
        if value and value != "auto":
            cmd.append(f"--{name}={value}")
    if minify:
        cmd.append("--minify")
    if trim:
        cmd.append("--trim")
    run = subprocess.run([*cmd, "--", source], check=False, capture_output=True)
    report = run.stderr.decode("utf-8", errors="replace").strip()
    if run.returncode:
        if "--colors" in report:
            return empty_result("Set Max colors to auto, a number from 2 to 256, or a hex palette.")
        return empty_result("Couldn’t trace this image. Try another raster file or reset settings.")

    svg = run.stdout.decode("utf-8")
    # Keep downloads distinct across tabs and successive traces of the same image.
    output = Path(mkdtemp(dir=folder)) / Path(source).with_suffix(".svg").name
    output.write_bytes(run.stdout)
    return (
        comparison(source, output, checker),
        trace_summary(report, len(run.stdout)),
        gr.update(value=output, interactive=True),
        svg,
        output,
        gr.update(value="Copy SVG", interactive=True),
    )


def empty_result(message):
    disabled = gr.update(value=None, interactive=False)
    return None, message, disabled, "", None, gr.update(value="Copy SVG", interactive=False)


def trace_summary(report, size):
    # Keep the compact readout useful even if the CLI timing format changes.
    summary = f"**{size / 1024:.1f} KiB** SVG"
    match = re.search(r"total ([0-9.]+)ms \| (\w+) (\d+)x(\d+) (.+)$", report)
    if not match:
        return summary
    ms, preset, width, height, counts = match.groups()
    metrics = dict(re.findall(r"(\w+) (\d+)", counts))
    parts = [preset, f"{width} × {height}", f"**{float(ms):.0f} ms**", summary]
    parts.extend(
        f"**{metrics[key]}** {key}"
        for key in ("colors", "paths", "gradients")
        if int(metrics.get(key, 0))
    )
    return "  ·  ".join(parts)


def theme():
    palette = gr.themes.Monochrome(
        font=["system-ui", "sans-serif"],
        font_mono=["ui-monospace", "monospace"],
        radius_size="lg",
        spacing_size="md",
    ).set(
        background_fill_primary_dark="#0e0e0e",
        background_fill_secondary_dark="#0e0e0e",
        block_background_fill_dark="#0e0e0e",
        block_border_color_dark="transparent",
        block_border_width="0px",
        block_shadow_dark="none",
        block_padding="0px",
        block_label_text_size="13px",
        block_title_text_size="13px",
        block_title_text_weight="400",
        block_title_text_color_dark="#bdbdbd",
        input_background_fill_dark="#202020",
        input_shadow_dark="none",
        input_padding="7px 9px",
        input_radius="10px",
        button_border_width="0px",
        button_large_radius="12px",
        button_large_padding="8px 12px",
        button_large_text_size="13px",
        button_large_text_weight="500",
        button_primary_background_fill_dark="#eeeeee",
        button_primary_text_color_dark="#111111",
        button_primary_background_fill_hover_dark="#ffffff",
        button_primary_text_color_hover_dark="#111111",
        button_secondary_background_fill_dark="#282828",
        button_secondary_background_fill_hover_dark="#383838",
        button_secondary_text_color_dark="#eeeeee",
        button_secondary_text_color_hover_dark="#ffffff",
        slider_color_dark="#eee",
        layout_gap="10px",
    )
    # Use the same dark palette regardless of the browser's preferred color scheme.
    return palette.set(
        **{
            name.removesuffix("_dark"): value
            for name, value in vars(palette).items()
            if name.endswith("_dark") and value is not None
        }
    )


def select(label, options, value="auto", **kwargs):
    return gr.Dropdown(
        options,
        label=label,
        value=value,
        min_width=106,
        filterable=kwargs.get("allow_custom_value", False),
        **kwargs,
    )


def playground(folder):
    with gr.Blocks(
        title="Etch", fill_width=True, analytics_enabled=False, delete_cache=(3600, 3600)
    ) as app:
        with gr.Row(elem_id="workspace"):
            with gr.Column(scale=0, min_width=250, elem_id="settings"):
                gr.Markdown("## Etch")
                source = gr.Image(
                    value=sample(),
                    show_label=False,
                    type="filepath",
                    image_mode=None,
                    format="png",
                    sources=["upload", "clipboard"],
                    placeholder="Drop an image here",
                    # Fit the sample's 640 × 440 aspect ratio plus the action row.
                    height="calc(min(68.75cqw, 250px) + 36px)",
                    interactive=True,
                    elem_id="source",
                )
                with gr.Row():
                    upload = gr.UploadButton(
                        "Open image", variant="primary", file_types=["image"], min_width=110
                    )
                    example = gr.Button("Sample", min_width=80)
                with gr.Row():
                    preset = select("Preset", ["auto", "icon", "lineart", "cel", "shaded", "photo"])
                    detail = select("Detail", ["low", "normal", "high", "ultra"], "normal")
                with gr.Row():
                    colors = select(
                        "Max colors",
                        ["auto", "2", "4", "8", "16", "32", "64", "128", "256"],
                        allow_custom_value=True,
                    )
                    smooth = select("Smoothing", ["auto", *(str(i / 20) for i in range(21))])
                with gr.Row():
                    layout = select("Layout", ["stacked", "cutouts"], "stacked")
                    background = select("Background", ["fill", "remove", "keep"], "fill")
                with gr.Row():
                    gradients = select("Gradients", ["auto", "on", "off"])
                    strokes = select("Strokes", ["auto", "on", "off"])
                precision = gr.Slider(
                    0, 4, step=1, value=2, label="Precision", buttons=[], elem_id="precision"
                )
                gr.Markdown("**0** **1** **2** **3** **4**", elem_id="precision-scale")
                with gr.Row():
                    minify = gr.Checkbox(label="Minify SVG", min_width=100)
                    trim = gr.Checkbox(label="Trim canvas", min_width=100)
                reset = gr.Button("Reset settings")

            with gr.Column(min_width=0, elem_id="viewer"):
                with gr.Row(elem_id="toolbar"):
                    with gr.Column(scale=3, min_width=138):
                        checker = gr.Checkbox(label="Checkerboard", value=True, container=False)
                    with gr.Column(scale=1, min_width=250), gr.Row():
                        copy = gr.Button("Copy SVG", interactive=False, min_width=100)
                        download = gr.DownloadButton(
                            "Download SVG", interactive=False, min_width=130
                        )
                images = gr.ImageSlider(
                    show_label=False,
                    interactive=False,
                    format="png",
                    height="100%",
                    elem_id="stage",
                    buttons=["fullscreen"],
                )
                stats = gr.Markdown(elem_id="stats")
                with gr.Accordion("SVG source", open=False, elem_id="svg-source"):
                    code = gr.Textbox(
                        show_label=False, interactive=False, lines=6, max_lines=12, buttons=["copy"]
                    )

        upload.upload(lambda path: path, inputs=upload, outputs=source)
        # Clipboard access belongs to the browser, inside the user's click gesture.
        copy.click(
            fn=None,
            inputs=code,
            outputs=copy,
            queue=False,
            js="""async (svg) => {
                if (!svg) return "Copy SVG";
                try {
                    await navigator.clipboard.writeText(svg);
                    return "Copied!";
                } catch {
                    return "Copy failed";
                }
            }""",
        )
        example.click(sample, outputs=source)
        settings = [
            preset,
            detail,
            colors,
            smooth,
            layout,
            background,
            gradients,
            strokes,
            precision,
            minify,
            trim,
        ]
        defaults = [control.value for control in settings]
        reset.click(lambda: defaults, outputs=settings)
        # Only render SVG produced by Etch, never text submitted by the browser.
        last_svg = gr.State(None)
        checker.change(comparison, inputs=[source, last_svg, checker], outputs=images)
        gr.on(
            triggers=[app.load, source.change, *(control.change for control in settings)],
            fn=partial(trace, folder),
            inputs=[source, *settings, checker],
            outputs=[images, stats, download, code, last_svg, copy],
            trigger_mode="always_last",
            concurrency_limit=1,
            show_progress="minimal",
        )
    return app


if __name__ == "__main__":
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "-p", "etch-cli"], cwd=ROOT, check=True
    )
    with TemporaryDirectory(prefix="etch-") as folder:
        playground(folder).launch(
            server_name="127.0.0.1",
            share=False,
            footer_links=[],
            head='<link rel="icon" href="data:,">',
            theme=theme(),
            css=LAYOUT,
        )
