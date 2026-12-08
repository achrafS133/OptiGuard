"""Capture demo UI screenshot after a successful /predict round-trip."""
from __future__ import annotations

import time
from pathlib import Path

from playwright.sync_api import sync_playwright


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = root / "docs" / "images" / "demo-inference.png"
    img = root / "data" / "processed" / "test" / "005b95c28852.png"
    url = "http://127.0.0.1:8000/demo"

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(
            viewport={"width": 1280, "height": 900},
            device_scale_factor=2,
        )
        page.goto(url, wait_until="networkidle")
        page.set_input_files("#file", str(img))
        page.click("#analyze")
        page.wait_for_selector(
            "#results >> text=/dr|DR|glaucoma|cataract/i",
            timeout=120_000,
        )
        time.sleep(0.75)
        page.locator(".wrap").screenshot(path=str(out))
        browser.close()
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()