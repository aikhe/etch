# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright==1.64.1"]
# ///
"""Exercise the generated web packages in real Chromium workers, without a UI server."""

import asyncio
import base64
import unittest
from pathlib import Path
from urllib.parse import urlsplit

from playwright.async_api import Error, async_playwright

ROOT = Path(__file__).resolve().parents[2]
ORIGIN = "https://etch.test"
ISOLATION = {
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
}


class BrowserTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        playwright = await async_playwright().start()
        self.addAsyncCleanup(playwright.stop)
        self.browser = await playwright.chromium.launch()
        self.addAsyncCleanup(self.browser.close)

    async def engine(self, threaded):
        package = "pkg-threaded" if threaded else "pkg"
        headers = ISOLATION if threaded else {}
        page = await self.browser.new_page()

        async def serve(route):
            path = urlsplit(route.request.url).path
            if path in ("/", "/worker"):
                mime = "text/html" if path == "/" else "text/javascript"
                await route.fulfill(body="", content_type=mime, headers=headers)
                return
            file = (ROOT / path.lstrip("/")).resolve()
            if not file.is_relative_to(ROOT / package) or not file.is_file():
                await route.abort()
                return
            mime = "application/wasm" if file.suffix == ".wasm" else "text/javascript"
            await route.fulfill(path=file, content_type=mime, headers=headers)

        await page.route(f"{ORIGIN}/**", serve)
        await page.goto(ORIGIN)
        async with page.expect_worker() as started:
            await page.evaluate("() => { window.worker = new Worker('/worker', {type:'module'}) }")
        worker = await started.value
        self.assertEqual(await worker.evaluate("crossOriginIsolated"), threaded)
        await worker.evaluate(
            "async url => { self.etch = await import(url); await etch.default() }",
            f"{ORIGIN}/{package}/etch_wasm.js",
        )
        self.assertEqual(
            await worker.evaluate("typeof etch.initThreadPool === 'function'"), threaded
        )
        if threaded:
            await worker.evaluate("etch.initThreadPool(2)")
            # One coordinating worker and two Rayon workers.
            self.assertEqual(len(page.workers), 3)
        return worker

    async def test_packages(self):
        # Detect a stalled pool handshake or trace instead of hanging the test runner.
        async with asyncio.timeout(60):
            portable = await self.engine(False)
            parallel = await self.engine(True)
            pixels = bytes(
                channel
                for y in range(96)
                for x in range(128)
                for channel in (2 * x, 2 * y, 130 if x < 64 else 25, 255 if y > 5 else 0)
            )
            for worker in (portable, parallel):
                with self.assertRaisesRegex(Error, "RGBA buffer"):
                    await worker.evaluate("etch.traceSvg(new Uint8Array(3), 1, 1, {})")
                await worker.evaluate(
                    "data => { self.rgba = Uint8ClampedArray.from(atob(data), c => c.charCodeAt(0)) }",
                    base64.b64encode(pixels).decode("ascii"),
                )

            for options in (
                {"preset": "shaded"},
                {"preset": "icon", "trim": True, "minify": True},
                {"preset": "photo", "detail": "ultra", "colors": 256, "smooth": 1, "precision": 4},
            ):
                results = []
                for worker in (portable, parallel):
                    svg = await worker.evaluate("o => etch.traceSvg(rgba, 128, 96, o)", options)
                    scene = await worker.evaluate("o => etch.traceScene(rgba, 128, 96, o)", options)
                    self.assertTrue(svg["svg"].startswith("<svg"))
                    self.assertGreater(svg["stats"]["paths"], 0)
                    self.assertEqual(svg["svg"], scene["svg"])
                    self.assertEqual(svg["stats"], scene["stats"])
                    self.assertTrue(scene["scene"]["layers"])
                    results.append(scene)
                self.assertEqual(*results)


if __name__ == "__main__":
    unittest.main()
