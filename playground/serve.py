"""Serve the playground and its WASM packages on localhost with shared memory enabled."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".wasm": "application/wasm",
    }

    def send_head(self):
        path = Path(self.translate_path(self.path)).resolve()
        allowed = ("playground", "pkg", "pkg-threaded")
        if not any(path.is_relative_to(ROOT / name) for name in allowed):
            self.send_error(404)
            return None
        return super().send_head()

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    if not (ROOT / "pkg/etch_wasm_bg.wasm").is_file():
        raise SystemExit("Run python playground/build.py first.")
    handler = partial(Handler, directory=str(ROOT))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Etch playground at http://127.0.0.1:{server.server_port}/playground/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
