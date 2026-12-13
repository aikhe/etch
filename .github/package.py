"""Package and smoke-test the native CLI. Run from the workspace root."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zlib


def sample_png():
    """A transparent canvas with two adjacent solid rectangles."""
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))

    header = struct.pack(">IIBBBBB", 32, 32, 8, 6, 0, 0, 0)
    blank = bytes(129)
    row = bytes(17) + bytes([230, 57, 70, 255]) * 12 + bytes([29, 53, 87, 255]) * 12 + bytes(16)
    pixels = blank * 4 + row * 24 + blank * 4
    return (bytes.fromhex("89504e470d0a1a0a") + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


def smoke_test(exe, version):
    folder = exe.parent

    def run(*args, check=True):
        return subprocess.run([exe, *args], cwd=folder, capture_output=True,
                              check=check, timeout=30)

    def verify_svg(data):
        root = ET.fromstring(data)
        if root.tag != "{http://www.w3.org/2000/svg}svg" or not len(root):
            raise ValueError("Expected a nonempty SVG document")

    if run("--version").stdout.decode().strip() != f"etch {version}":
        raise ValueError("Binary and workspace versions differ")
    run("sample.png")
    verify_svg((folder / "sample.svg").read_bytes())
    verify_svg(run("sample.png", "--layout", "cutouts", "-o", "-").stdout)
    shutil.copy(folder / "sample.png", folder / "second.png")
    run("sample.png", "second.png", "-o", "batch")
    for name in ("sample.svg", "second.svg"):
        verify_svg((folder / "batch" / name).read_bytes())
    if run("LICENSE", check=False).returncode == 0:
        raise ValueError("Invalid image unexpectedly succeeded")


def main():
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"]))
    version = next(p["version"] for p in metadata["packages"] if p["name"] == "etch-cli")
    host = next(line.split()[1] for line in subprocess.check_output(
        ["rustc", "-vV"], text=True).splitlines() if line.startswith("host:"))
    windows = "windows" in host
    binary = "etch.exe" if windows else "etch"
    platform = {
        "x86_64-pc-windows-msvc": "windows-x64",
        "x86_64-unknown-linux-gnu": "linux-x64",
        "aarch64-apple-darwin": "macos-arm64",
    }.get(host, host)
    name = f"etch-{version}-{platform}"
    target = Path(metadata["target_directory"])
    output = target / "dist"
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / name
        stage.mkdir()
        shutil.copy2(target / "release" / binary, stage)
        shutil.copy2("LICENSE", stage)
        (stage / "sample.png").write_bytes(sample_png())
        command = r".\etch.exe" if windows else "./etch"
        (stage / "README.txt").write_text(
            f"Etch {version}\n\nRun from this directory in a terminal.\n\n"
            f"{command} sample.png\n{command} --help\n\n"
            f"Documentation: https://github.com/aikhe/etch/tree/v{version}\n",
            encoding="utf-8")
        archive = Path(shutil.make_archive(str(output / name), "zip" if windows else "gztar",
                                           root_dir=tmp, base_dir=name))
        extracted = Path(tmp) / "extracted"
        shutil.unpack_archive(archive, extracted)
        smoke_test(extracted / name / binary, version)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    checksum = f"{digest}  {archive.name}\n"
    archive.with_name(archive.name + ".sha256").write_bytes(checksum.encode())
    print(checksum, end="")
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output_file:
            print(f"name={name}", file=output_file)
            print(f"archive={archive.name}", file=output_file)


if __name__ == "__main__":
    main()
