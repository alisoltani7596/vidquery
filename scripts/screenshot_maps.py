#!/usr/bin/env python3
"""Screenshot HTML map pages with headless Chromium (Playwright). Runs inside the official
Playwright container (slurm/geo_screenshots.sbatch), not the vidquery venv.

    python3 scripts/screenshot_maps.py OUT_DIR page1.html [page2.html ...]

Pages are served from a local HTTP server, so tile requests carry a Referer (the OpenStreetMap
tile policy expects one), and each screenshot waits for the network to go idle.
"""

from __future__ import annotations

import functools
import http.server
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright


def main() -> int:
    out_dir = Path(sys.argv[1])
    pages = [Path(p).resolve() for p in sys.argv[2:]]
    out_dir.mkdir(parents=True, exist_ok=True)
    root = pages[0].parent
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1100, "height": 700})
        for html in pages:
            page.goto(f"http://127.0.0.1:{port}/{html.relative_to(root)}", wait_until="networkidle",
                      timeout=90_000)  # fmt: skip
            page.wait_for_timeout(1500)  # tile fade-in
            out = out_dir / f"{html.stem}.png"
            page.screenshot(path=str(out))
            print(out, flush=True)
        browser.close()
    server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
