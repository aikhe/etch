"""Compare each region independently. Lower error, size and duration are better."""

import re


def parse_trace(stderr):
    line = stderr.strip().split("\n")[-1]
    timings, stats = line.rsplit(" | ", 1)
    ms = {k: float(v) for k, v in re.findall(r"(\w+) ([\d.]+)ms", timings)}
    counts = {k: int(v) for k, v in re.findall(r"(\w+) (\d+)\b", stats)}
    if (
        not {"total", "decode", "segment", "svg"} <= ms.keys()
        or not {"paths", "gradients", "regions", "cubic", "line"} <= counts.keys()
    ):
        raise ValueError(f"Unexpected etch --timings output: {line}")
    return ms, counts


def regressions(before, after, max_slowdown=None):
    if before["input"] != after["input"]:
        raise ValueError("Source pixels, options or regions differ from the baseline")
    old, new = before["errors"], after["errors"]
    if old.keys() != new.keys():
        raise ValueError("Measured regions differ from the baseline")

    failures = []
    for key, value in old.items():
        if new[key] > value + max(0.15, value * 0.03):
            failures.append(key)
    if after["bytes"] - before["bytes"] > max(1024, before["bytes"] * 0.15):
        failures.append("bytes")
    if max_slowdown is not None:
        base = before["ms"]["total"]
        if after["ms"]["total"] - base > max(5, base * max_slowdown / 100):
            failures.append("total ms")
    return failures
