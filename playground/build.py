"""Build both web packages without changing the workspace's default toolchain."""

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NIGHTLY = "nightly-2026-06-01"
# Rayon workers import the same shared memory. wasm-bindgen uses the TLS exports
# to give each worker its own thread-local storage.
FLAGS = (
    "-C target-feature=+atomics,+bulk-memory,+mutable-globals "
    "-C link-arg=--shared-memory -C link-arg=--max-memory=4294967296 "
    "-C link-arg=--import-memory -C link-arg=--export=__wasm_init_tls "
    "-C link-arg=--export=__tls_size -C link-arg=--export=__tls_align "
    "-C link-arg=--export=__tls_base"
)


def build():
    wasm_pack = shutil.which("wasm-pack")
    if not wasm_pack:
        raise SystemExit("Install wasm-pack before building Etch.")
    cmd = [wasm_pack, "build", "crates/etch-wasm", "--target", "web", "--release", "--out-dir"]
    subprocess.run([*cmd, "../../pkg"], cwd=ROOT, check=True)
    subprocess.run(
        [*cmd, "../../pkg-threaded", "--", "--features", "threads", "-Zbuild-std=std,panic_abort"],
        cwd=ROOT,
        env={**os.environ, "RUSTUP_TOOLCHAIN": NIGHTLY, "RUSTFLAGS": FLAGS},
        check=True,
    )


if __name__ == "__main__":
    build()
