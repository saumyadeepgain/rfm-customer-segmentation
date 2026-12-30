"""Optional actual-browser regression. Requires Playwright and local Chromium.
Set CHROMIUM_PATH to a trusted executable if Playwright's browser is unavailable.
"""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

def main():
    with sync_playwright() as p:
        args = {"headless": True}
        if os.environ.get("CHROMIUM_PATH"):
            args["executable_path"] = os.environ["CHROMIUM_PATH"]
        b = p.chromium.launch(**args)
        for width, height in [(1440, 1000), (390, 844), (360, 800)]:
            c = b.new_context(viewport={"width": width, "height": height})
            q = c.new_page()
            errors, external = [], []
            q.on("pageerror", lambda e: errors.append(str(e)))
            def route(r):
                if r.request.url.startswith(("file:", "blob:")):
                    r.continue_()
                else:
                    external.append(r.request.url)
                    r.abort()
            q.route("**/*", route)
            q.goto(Path(__file__).with_name("OfferLab.html").resolve().as_uri())
            assert "$2,878" in q.locator("#hero").inner_text()
            assert "$920 difference" in q.locator("#contrast").inner_text()
            for v in ("Decision", "Experiment", "Targeting rule"):
                t = q.get_by_role("button", name=v, exact=True)
                t.click()
                assert t.get_attribute("aria-pressed") == "true"
                assert q.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert q.locator("#segments tbody tr").count() == 8
            q.get_by_role("button", name="Decision", exact=True).click()
            q.locator("#cost").fill("100")
            assert "Hold the campaign" in q.locator("#hero").inner_text()
            q.get_by_role("button", name="Reset", exact=True).click()
            assert "$2,878" in q.locator("#hero").inner_text()
            with q.expect_download() as d:
                q.get_by_role("button", name="Export decision brief ↓", exact=True).click()
            assert d.value.suggested_filename == "OfferLab_decision.txt"
            assert "10,000" in Path(d.value.path()).read_text()
            assert not errors and not external
            print(f"PASS OfferLab {width}px; views, assumptions, reset and export.")
            c.close()
        b.close()

if __name__ == "__main__":
    main()
