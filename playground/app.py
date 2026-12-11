# /// script
# requires-python = ">=3.11"
# dependencies = ["gradio==6.33.0", "pillow>=11", "resvg-py==0.5.0"]
# ///
"""Local raster-to-SVG playground. Run with `uv run playground/app.py`."""

import os
import subprocess
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import gradio as gr
from PIL import Image, ImageDraw, ImageOps
from resvg_py import svg_to_bytes

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / os.environ.get("CARGO_TARGET_DIR", "target")
ETCH = TARGET / "release" / ("etch.exe" if os.name == "nt" else "etch")


def sample():
    """Flat shapes, shaded sky and fine lines for trying the different presets."""
    sky = Image.linear_gradient("L").resize((640, 440))
    image = ImageOps.colorize(sky, "#1d3557", "#f1a66a")
    pen = ImageDraw.Draw(image)
    pen.ellipse((385, 50, 525, 190), "#ffcb47")
    pen.polygon([(0, 330), (150, 170), (290, 330)], "#457b9d")
    pen.polygon([(130, 340), (330, 140), (540, 340)], "#2a5674")
    pen.polygon([(295, 175), (330, 140), (367, 175), (338, 168), (325, 181)], "#f1faee")
    pen.polygon([(0, 440), (0, 330), (180, 290), (420, 350), (640, 300), (640, 440)], "#1b4332")
    for x, y in [(90, 80), (140, 60), (185, 95)]:
        for left in (x - 14, x):
            pen.arc((left, y - 6, left + 14, y + 8), 180, 360, "#111111", width=3)
    return image


def comparison(source, svg, checker):
    if not source or not svg:
        return None
    with Image.open(source) as image:
        original = ImageOps.exif_transpose(image).convert("RGBA")
    w, h = original.size
    # Use the source canvas for the preview so a trimmed SVG stays registered.
    # Leave the actual exported SVG and its viewBox untouched.
    original.thumbnail((1800, 1800))
    preview = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{original.width}" '
        f'height="{original.height}" viewBox="0 0 {w} {h}">' + svg.partition(">")[2]
    )
    png = svg_to_bytes(svg_string=preview, skip_system_fonts=True)
    rendered = Image.open(BytesIO(png)).convert("RGBA")
    if checker and any(im.getextrema()[3][0] < 255 for im in (original, rendered)):
        board = Image.new("RGBA", original.size, "#f8fafc")
        pen = ImageDraw.Draw(board)
        for y in range(0, board.height, 12):
            for x in range(y % 24, board.width, 24):
                pen.rectangle((x, y, x + 11, y + 11), fill="#dce3eb")
        return Image.alpha_composite(board, original), Image.alpha_composite(board, rendered)
    return original, rendered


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
        return None, "", None, "", ""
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
        return None, "Trace failed. " + report, None, "", ""

    svg = run.stdout.decode("utf-8")
    images = comparison(source, svg, checker)
    # Keep downloads distinct across tabs and successive traces of the same image.
    output = Path(mkdtemp(dir=folder)) / Path(source).with_suffix(".svg").name
    output.write_bytes(run.stdout)
    summary = report.rsplit("total ", 1)[-1].replace(" | ", " · ")
    for field in ("colors", "regions", "paths", "gradients", "cubic", "line"):
        summary = summary.replace(f" {field} ", f" · {field} ")
    return images, f"{len(run.stdout) / 1024:.1f} KiB · {summary}", output, svg, svg


def playground(folder):
    with gr.Blocks(title="Etch", analytics_enabled=False, delete_cache=(3600, 3600)) as app:
        gr.Markdown("# Etch")
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                source = gr.Image(
                    value=sample(),
                    label="Source",
                    type="filepath",
                    image_mode=None,
                    format="png",
                    sources=["upload", "clipboard"],
                    height=165,
                    interactive=True,
                )
                with gr.Row():
                    example = gr.Button("Load sample", min_width=110)
                    submit = gr.Button("Trace", variant="primary", min_width=110)
                with gr.Row():
                    preset = gr.Dropdown(
                        ["auto", "icon", "lineart", "cel", "shaded", "photo"],
                        value="auto",
                        label="Preset",
                        min_width=120,
                    )
                    detail = gr.Dropdown(
                        ["low", "normal", "high", "ultra"],
                        value="normal",
                        label="Detail",
                        min_width=120,
                    )
                with gr.Row():
                    colors = gr.Dropdown(
                        ["auto", "2", "4", "8", "16", "32", "64", "128", "256"],
                        value="auto",
                        allow_custom_value=True,
                        label="Max colors",
                        min_width=120,
                    )
                    smooth = gr.Dropdown(
                        ["auto", *(str(i / 20) for i in range(21))],
                        value="auto",
                        label="Smoothing",
                        min_width=120,
                    )
                with gr.Row():
                    layout = gr.Dropdown(
                        ["stacked", "cutouts"], value="stacked", label="Layout", min_width=120
                    )
                    background = gr.Dropdown(
                        ["fill", "remove", "keep"], value="fill", label="Background", min_width=120
                    )
                with gr.Row():
                    gradients = gr.Dropdown(
                        ["auto", "on", "off"], value="auto", label="Gradients", min_width=120
                    )
                    strokes = gr.Dropdown(
                        ["auto", "on", "off"], value="auto", label="Strokes", min_width=120
                    )
                precision = gr.Slider(0, 4, step=1, value=2, label="Decimal places")
                with gr.Row():
                    minify = gr.Checkbox(label="Minify", min_width=100)
                    trim = gr.Checkbox(label="Trim", min_width=100)
            with gr.Column(scale=3):
                images = gr.ImageSlider(
                    label="Original / SVG",
                    interactive=False,
                    format="png",
                    height=490,
                    buttons=["fullscreen"],
                )
                with gr.Row():
                    checker = gr.Checkbox(label="Checkerboard", value=True, scale=1)
                    download = gr.DownloadButton("Download SVG", variant="primary", scale=2)
                stats = gr.Textbox(label="Native trace", interactive=False)
                with gr.Accordion("SVG source", open=False):
                    code = gr.Textbox(
                        show_label=False, interactive=False, lines=6, max_lines=12, buttons=["copy"]
                    )

        example.click(sample, outputs=source)
        # Only render SVG produced by Etch, never text submitted by the browser.
        last_svg = gr.State("")
        checker.change(comparison, inputs=[source, last_svg, checker], outputs=images)
        controls = [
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
        ]
        gr.on(
            triggers=[app.load, submit.click, *(control.change for control in controls)],
            fn=partial(trace, folder),
            inputs=[*controls, checker],
            outputs=[images, stats, download, code, last_svg],
            trigger_mode="always_last",
            concurrency_limit=1,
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
            theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
        )
