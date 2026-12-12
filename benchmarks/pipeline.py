# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "pillow==13.0.0", "resvg-py==0.5.0"]
# ///
"""Exercise the release CLI from PNG decode through SVG rendering."""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

import numpy as np
from checks import parse_trace, regressions
from PIL import Image
from resvg_py import svg_to_bytes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PHOTO = "-p photo -d ultra -c 256 -s 1 --precision 2"
# Bounding boxes use exclusive right and bottom coordinates in source pixels.
EXAMPLES = {
    "filaments": (PHOTO, {"rim": [38, 138, 74, 170], "glints": [77, 83, 104, 113]}),
    "facets": (PHOTO, {"tip": [104, 4, 152, 59], "leaves": [82, 135, 174, 195]}),
    "ramps": ("-p shaded -d ultra", {}),
    "ink": ("-p lineart -d high", {}),
    "tiles": ("-p cel -d high", {}),
    "cutouts": ("-p icon --layout cutouts", {}),
}


def render(svg):
    return svg_to_bytes(svg_string=svg.decode("utf-8"), skip_system_fonts=True)


def sensitivity_cases(output):
    """Reproduce issue #10. All seeds are scored against the same clean image."""
    y, x = np.mgrid[:256, :256]
    radius = np.hypot(x - 128, y - 128)
    values = np.where(radius < 105, 180 + 40 * np.sin(radius / 10) + x / 10, 45 + y / 4)
    clean = np.repeat(values.astype(np.uint8)[:, :, None], 3, axis=2)
    target = output / "probe-clean.png"
    for seed in (None, 0, 2):
        pixels = clean
        if seed is not None:
            noise = np.random.default_rng(seed).integers(-2, 3, clean.shape)
            pixels = (clean + noise).astype(np.uint8)
        name = "clean" if seed is None else f"seed-{seed}"
        for suffix, options in [("", PHOTO), ("-flat", PHOTO + " --flat")]:
            path = output / f"probe-{name}{suffix}.png"
            Image.fromarray(pixels).save(path)
            yield path, options.split(), {}, target


def cases(output, samples):
    if samples:
        regions = samples / "regions.json"
        boxes = json.loads(regions.read_text()) if regions.exists() else {}
        files = sorted(samples.glob("*.png"))
        if not files or boxes.keys() - {p.stem for p in files}:
            raise ValueError(
                "Expected PNGs matching regions.json in the samples directory"
            )
        for path in files:
            yield path, PHOTO.split(), boxes.get(path.stem, {}), path
    else:
        for name, (options, boxes) in EXAMPLES.items():
            path = output / f"{name}.png"
            path.write_bytes(render((HERE / "examples" / f"{name}.svg").read_bytes()))
            yield path, options.split(), boxes, path
        yield from sensitivity_cases(output)


def rgba(image):
    pixels = np.array(image.convert("RGBA"), dtype=np.float32)
    pixels[:, :, :3] *= pixels[:, :, 3:] / 255
    return pixels


def measure(source, result, boxes):
    if result.size != source.size:
        raise ValueError(f"SVG size changed from {source.size} to {result.size}")
    original = rgba(source)
    squared = (rgba(result) - original) ** 2

    def rmse(data):
        return round(float(np.sqrt(data.mean(dtype=np.float64))), 5)

    errors = {"full": rmse(squared)}
    edge = np.zeros(original.shape[:2], dtype=bool)
    for axis in (0, 1):
        jump = np.abs(np.diff(original, axis=axis)).max(axis=2) > 30
        edge.swapaxes(0, axis)[1:] |= jump.swapaxes(0, axis)
        edge.swapaxes(0, axis)[:-1] |= jump.swapaxes(0, axis)
    if edge.any():
        errors["edges"] = rmse(squared[edge])
    for name, (x, y, right, bottom) in boxes.items():
        if name in ("full", "edges") or not (
            0 <= x < right <= source.width and 0 <= y < bottom <= source.height
        ):
            raise ValueError(f"Invalid region {name} for {source.size}")
        errors[name] = rmse(squared[y:bottom, x:right])
    return errors


def run_case(path, flags, boxes, target, binaries, runs, output):
    # A warm-up per binary, then alternate which version traces first.
    history = {key: [] for key in binaries}
    outputs = {}
    for turn in range(runs + 1):
        for key in reversed(binaries) if turn % 2 else binaries:
            proc = subprocess.run(
                [binaries[key], path, *flags, "--timings", "-o", "-"],
                capture_output=True,
                check=False,
                timeout=180,
            )
            if proc.returncode:
                raise RuntimeError(proc.stderr.decode(errors="replace"))
            timing, stats = parse_trace(proc.stderr.decode(errors="replace"))
            if turn:
                if outputs[key][0] != proc.stdout:
                    raise ValueError(
                        f"{path.name}: {key} SVG changed across repeated runs"
                    )
                history[key].append(timing)
            else:
                outputs[key] = proc.stdout, stats

    source = Image.open(target)
    spec = json.dumps([source.size, flags, boxes], sort_keys=True).encode()
    digest = hashlib.sha256(spec)
    digest.update(source.convert("RGBA").tobytes())
    if path != target:
        digest.update(Image.open(path).convert("RGBA").tobytes())
    results = {}
    for key, (svg, stats) in outputs.items():
        prefix = output / f"{path.stem}-{key}"
        png = render(svg)
        Path(f"{prefix}.svg").write_bytes(svg)
        Path(f"{prefix}.png").write_bytes(png)
        timings = history[key]
        results[key] = {
            "input": digest.hexdigest(),
            "options": flags,
            "boxes": boxes,
            "errors": measure(source, Image.open(io.BytesIO(png)), boxes),
            "bytes": len(svg),
            "stats": stats,
            "ms": {k: median(t[k] for t in timings) for k in timings[0]},
            "runs_ms": [t["total"] for t in timings],
        }
    return results


def compare(name, old, new, max_slowdown):
    failed = regressions(old, new, max_slowdown)
    rows = []
    for metric, a, b in [
        *((k, old["errors"][k], v) for k, v in new["errors"].items()),
        ("bytes", old["bytes"], new["bytes"]),
        *(
            (k, old["stats"][k], v)
            for k, v in new["stats"].items()
            if k in old["stats"]
        ),
        *((k + " ms", old.get("ms", {}).get(k), v) for k, v in new["ms"].items()),
    ]:
        if a is None:
            a, change = "-", "-"
        elif a == 0:
            change = "new" if b else "0%"
        else:
            change = f"{(b / a - 1) * 100:+.1f}%"
        state = "FAIL" if metric in failed else ""
        rows.append(f"| {name} | {metric} | {a} | {b} | {change} | {state} |")
    return rows, failed


def candidate_binary():
    build = subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--release",
            "-p",
            "etch-cli",
            "--message-format=json-render-diagnostics",
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        check=True,
    )
    for line in build.stdout.splitlines():
        event = json.loads(line)
        if event.get("executable") and event["target"]["name"] == "etch":
            return Path(event["executable"])
    raise RuntimeError("Cargo did not emit the etch executable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples", type=Path, help="PNG directory with optional regions.json"
    )
    parser.add_argument(
        "--candidate", type=Path, help="skip the release build and use this CLI"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "target/pipeline")
    parser.add_argument("--runs", type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--against", type=Path, help="trace both CLIs on this machine")
    mode.add_argument(
        "--record",
        action="store_true",
        help="replace reference.json with these results",
    )
    parser.add_argument(
        "--max-slowdown", type=int, help="allowed increase in total time (percent)"
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.max_slowdown is not None and (not args.against or args.max_slowdown < 0):
        parser.error("--max-slowdown requires --against and a non-negative percentage")
    output = args.out.resolve()
    if args.samples and args.samples.resolve() == output:
        parser.error("--out must be separate from the sample directory")
    output.mkdir(parents=True, exist_ok=True)
    reference = (args.samples or HERE) / "reference.json"
    examples = list(cases(output, args.samples))
    baseline = {}
    if not args.record and not args.against:
        if not reference.exists():
            parser.error(f"No {reference}. Use --record or --against first.")
        baseline = json.loads(reference.read_text())
        if set(baseline) != {p.stem for p, *_ in examples}:
            parser.error("Example names differ from the baseline")

    binaries = {
        "candidate": args.candidate.resolve() if args.candidate else candidate_binary()
    }
    if args.against:
        binaries["base"] = args.against.resolve()
    print("Rayon threads:", os.environ.get("RAYON_NUM_THREADS", "default"))
    results = {}
    failures = []
    report = [
        "# Etch pipeline comparison",
        "",
        "Lower RMSE is closer to the source. Timings are medians from this run only.",
        "",
        "| Example | Metric | Base | Candidate | Change | Check |",
        "|---|---|---:|---:|---:|---|",
    ]
    for path, flags, boxes, target in examples:
        name = path.stem
        values = run_case(path, flags, boxes, target, binaries, args.runs, output)
        new = values["candidate"]
        results[name] = values
        print(
            f"{name}: RMSE {new['errors']['full']}, {new['bytes']} bytes, "
            f"{new['ms']['total']} ms",
            flush=True,
        )
        if not args.record:
            if not args.against:
                values["base"] = baseline[name]
            rows, failed = compare(name, values["base"], new, args.max_slowdown)
            report.extend(rows)
            if failed:
                failures.append(f"{name}: {', '.join(failed)}")

    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    if args.record:
        snapshot = {
            name: {
                k: v for k, v in data["candidate"].items() if k not in ("ms", "runs_ms")
            }
            for name, data in results.items()
        }
        reference.write_text(json.dumps(snapshot, indent=2) + "\n")
        print(f"Recorded {reference}")
        return 0
    summary = (
        "Checks failed for " + ", ".join(failures) if failures else "All checks passed."
    )
    report.insert(2, summary + "\n")
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(summary, output / "report.md")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
