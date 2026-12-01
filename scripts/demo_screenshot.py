"""Screenshot the running Gradio demo after its first prediction has rendered (uses installed Chrome)."""
import sys
from playwright.sync_api import sync_playwright

url, out = sys.argv[1], sys.argv[2]
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)
    pg = b.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1)
    pg.goto(url + "?__theme=light")
    pg.wait_for_selector("text=Flagged at validation-chosen thresholds", timeout=90000)
    pg.wait_for_timeout(1500)
    pg.screenshot(path=out, full_page=True)
    b.close()
