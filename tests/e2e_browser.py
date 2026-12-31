"""Browser end-to-end test (Playwright, Chromium). Start the site first (python run.py --no-browser), then:
    python -m pip install playwright ; python -m playwright install chromium
    python tests/e2e_browser.py http://127.0.0.1:8000 --image "C:\\path\\to\\any\\image.png" [--shots DIR]
Checks every page for console/JS errors and failed requests, header/footer, native system typography, navigation, mobile layout, reduced motion,
real image + video analysis, dashboard / performance / experiments / dataset data and charts, and the locked audio page. Exit 1 on any failure."""
import sys, tempfile
from pathlib import Path
import cv2, numpy as np
from playwright.sync_api import sync_playwright

arg = lambda f: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else None
BASE = next((a for a in sys.argv[1:] if a.startswith("http")), "http://127.0.0.1:8000").rstrip("/")
IMAGE, SHOTS = arg("--image"), (Path(arg("--shots")) if arg("--shots") else None)
PAGES = ["/", "/about", "/detector", "/technology", "/dashboard", "/model-performance", "/dataset", "/experiments", "/audio-detector", "/faq", "/documentation", "/contact", "/privacy-policy", "/terms", "/video-scanner", "/nope"]
fails, passed = [], 0
def check(cond, msg):
    global passed
    if cond: passed += 1
    else: fails.append(msg)
    print(("  ok   " if cond else "  FAIL ") + msg)


def main():
    if not IMAGE or not Path(IMAGE).exists(): sys.exit("Pass --image <path to a JPG/PNG> to test the detector.")
    tmp = Path(tempfile.mkdtemp()); vid = tmp / "v.mp4"; img = cv2.resize(cv2.imread(IMAGE), (128, 128)); w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10, (128, 128))
    for i in range(40): w.write(np.roll(img, i * 2, axis=1))
    w.release()
    if SHOTS: SHOTS.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(); ctx = b.new_context(viewport={"width": 1440, "height": 900}); page = ctx.new_page(); errs = []
        page.on("console", lambda m: errs.append(f"console.{m.type}: {m.text[:140]}") if m.type == "error" else None)
        page.on("pageerror", lambda e: errs.append("pageerror: " + str(e)[:140]))
        page.on("requestfailed", lambda r: errs.append("requestfailed: " + r.url[:90]))
        page.on("response", lambda r: errs.append(f"http {r.status}: {r.url[:90]}") if r.status >= 400 and not r.url.endswith("/nope") and "/api/audio/analyze" not in r.url else None)
        print("== every page")
        for path in PAGES:
            errs.clear(); resp = page.goto(BASE + path); page.wait_for_timeout(1500)
            if path == "/nope": check(resp.status == 404 and "Page not found" in page.content(), "404 page"); continue
            check(resp.status == 200, f"{path} -> 200")
            check(page.locator("#site-header .navbar-brand").count() == 1 and page.locator("#site-header .btn-dl").inner_text() == "Detect an Image", f"{path}: header + Detect an Image button")
            ft = page.locator("#site-footer").inner_text()
            check("© 2027 DeepLens. All Rights Reserved." in ft and "Programming for AI Project — 2026" in ft and all(x in ft for x in ("About", "Features", "Technology", "Documentation", "Contact", "Privacy Policy", "Terms and Conditions")), f"{path}: footer")
            fonts = page.evaluate("() => ['body','h1','h2','button','a','p'].map(s => { const e = document.querySelector(s); return e ? getComputedStyle(e).fontFamily : '-apple-system'; })")
            check(all(("Arial" in f or "Segoe UI" in f or "BlinkMacSystemFont" in f or "-apple-system" in f) for f in fonts), f"{path}: native system typography ({fonts[0][:50]})")
            check(not errs, f"{path}: no console/network errors {errs[:2]}")
            if SHOTS: page.screenshot(path=str(SHOTS / (("home" if path == "/" else path.strip("/")) + ".png")))
        print("== navigation")
        page.goto(BASE + "/"); page.wait_for_timeout(500)
        hrefs = set(page.eval_on_selector_all("#site-header a, #site-footer a", "els => els.map(e => e.getAttribute('href')).filter(h => h && h.startsWith('/'))")); bad = [h for h in hrefs if ctx.request.get(BASE + h.split('#')[0]).status != 200]
        check(not bad, f"{len(hrefs)} header/footer links valid {bad}")
        page.goto(BASE + "/detector"); check("Image Detector" in page.locator("#site-header .nav-link.active").inner_text(), "active nav indicator")
        page.goto(BASE + "/dashboard"); page.click("text=Analytics"); page.wait_for_timeout(300); check(page.locator(".dropdown-menu.show .dropdown-item").count() == 4, "Analytics dropdown opens with 4 pages")
        print("== home page")
        page.goto(BASE + "/"); page.wait_for_timeout(1500)
        check(page.locator(".scene .pane").count() == 4 and page.evaluate("() => getComputedStyle(document.querySelector('.stack')).transformStyle") == "preserve-3d", "CSS 3D hero scene (4 layered panels, preserve-3d)")
        check("Detect an Image" in page.content() and "Explore Technology" in page.content(), "hero CTAs")
        print("== image detector (real model)")
        page.goto(BASE + "/detector"); page.wait_for_timeout(1200)
        page.set_input_files("#file-input", IMAGE); page.wait_for_selector("#analyze:not([disabled])", timeout=8000); check("Dimensions" in page.locator("#info").inner_text(), "preview + file info")
        page.click("#analyze"); page.wait_for_selector("#result .result", timeout=60000); page.wait_for_timeout(1200); res = page.locator("#result .big").inner_text()
        check(res in ("REAL", "FAKE") and page.locator("#result .gc-grid img").count() == 4 and page.evaluate("() => [...document.querySelectorAll('#result .gc-grid img')].every(i => i.complete && i.naturalWidth > 0)"), f"result {res} + 4 Grad-CAM images load")
        txt = page.locator("#result").inner_text(); check("Architecture" in txt and "Analysed at" in txt and "Model source" in txt and "Disclaimer" in txt, "model info, timestamp, disclaimer shown")
        rp = ctx.request.get(BASE + page.locator('#result a[download]').first.get_attribute("href")); check(rp.status == 200 and b"prediction" in rp.body(), "report downloads")
        if SHOTS: page.locator("#result").scroll_into_view_if_needed(); page.wait_for_timeout(500); page.screenshot(path=str(SHOTS / "detector-result.png"))
        page.set_input_files("#file-input", {"name": "x.gif", "mimeType": "image/gif", "buffer": b"GIF89a"}); page.wait_for_timeout(400); check("Unsupported file type" in page.locator("#err").inner_text(), "invalid type message")
        print("== video frames (experimental)")
        page.goto(BASE + "/video-scanner"); page.wait_for_timeout(1000); page.set_input_files("#file-input", str(vid)); page.wait_for_selector("#analyze:not([disabled])", timeout=8000); page.click("#analyze")
        page.wait_for_selector("#result .result", timeout=120000); page.wait_for_timeout(1200); check(page.locator("#result .big").inner_text() in ("REAL", "FAKE") and page.evaluate("() => !!Chart.getChart('tl')"), "video-level result + timeline chart")
        print("== dashboard / performance / experiments / dataset / audio")
        page.goto(BASE + "/dashboard"); page.wait_for_timeout(3500)
        check(page.locator("#s-total").inner_text() not in ("0", "") and page.locator("#s-exps").inner_text() == "3", f"dashboard counters real (images={page.locator('#s-total').inner_text()}, experiments={page.locator('#s-exps').inner_text()})")
        check(page.evaluate("() => ['c-class','c-split','c-exp','c-loss','c-acc','c-prf'].every(id => !!Chart.getChart(id))") and page.locator("#cm div").count() == 9, "dashboard charts + confusion matrix drawn")
        page.click("#side-toggle"); page.wait_for_timeout(300); check(page.locator("#dash.collapsed").count() == 1, "sidebar collapses")
        if SHOTS: page.goto(BASE + "/dashboard"); page.wait_for_timeout(3000); page.screenshot(path=str(SHOTS / "dashboard-full.png"), full_page=True)
        page.goto(BASE + "/model-performance"); page.wait_for_timeout(3000); body = page.locator("#content").inner_text()
        check(page.locator("#val-metrics .card-dl").count() == 6 and page.locator("#val-cm div").count() == 9 and "Held-out TEST" in body and page.evaluate("() => !!Chart.getChart('c-roc') && !!Chart.getChart('c-cmp')"), "validation metrics + test block + charts")
        page.select_option("#run-sel", index=1); page.wait_for_timeout(1500); check(page.locator("#test-pending").inner_text().strip() != "" or page.locator("#test-box:not(.d-none)").count() == 1, "non-selected run shows test as pending/not evaluated")
        page.goto(BASE + "/experiments"); page.wait_for_timeout(3500); check(page.locator("#runs .card-dl").count() == 3 and page.evaluate("() => !!Chart.getChart('c-bars')") and "experiments executed" in page.locator("#tuning").inner_text(), "3 MLflow runs, comparison chart, tuning report")
        page.goto(BASE + "/dataset"); page.wait_for_timeout(2500); check(page.locator("#checks .check").count() >= 6 and "smoke" in page.locator("#state").inner_text().lower() and page.evaluate("() => !!Chart.getChart('c-class')"), "dataset checks + class chart + smoke-test flag")
        page.goto(BASE + "/audio-detector"); page.wait_for_timeout(800)
        check(page.locator("button[disabled]").count() >= 2 and page.locator('input[type=file]').count() == 0 and "Coming soon" in page.content() and page.locator(".wave i").count() > 10, "audio page: locked, disabled controls, waveform")
        print("== responsive + reduced motion")
        m = b.new_context(viewport={"width": 390, "height": 800}); mp = m.new_page()
        for path in PAGES[:-1]:
            mp.goto(BASE + path); mp.wait_for_timeout(1000); over = mp.evaluate("() => document.documentElement.scrollWidth - window.innerWidth"); check(over <= 2, f"{path}: no horizontal overflow at 390px ({over}px)")
        mp.goto(BASE + "/"); mp.wait_for_timeout(500); check(not mp.locator("#navMain").is_visible(), "mobile menu collapsed"); mp.click(".navbar-toggler"); mp.wait_for_timeout(500); check(mp.locator("#navMain .nav-link:visible").count() >= 8, "mobile menu opens")
        if SHOTS: mp.screenshot(path=str(SHOTS / "mobile-menu.png"))
        t = b.new_context(viewport={"width": 820, "height": 1000}); tp = t.new_page(); tp.goto(BASE + "/detector"); tp.wait_for_timeout(800); check(tp.evaluate("() => document.documentElement.scrollWidth - window.innerWidth") <= 2, "tablet (820px) layout")
        r = b.new_context(viewport={"width": 1280, "height": 800}, reduced_motion="reduce"); rp2 = r.new_page(); rp2.goto(BASE + "/"); rp2.wait_for_timeout(1000)
        check(rp2.evaluate("() => [...document.querySelectorAll('.reveal')].every(e => getComputedStyle(e).opacity === '1')") and rp2.evaluate("() => getComputedStyle(document.querySelector('.p1')).animationDuration") in ("0.001ms", "1e-06s", "0s"), "reduced motion: content visible, animations disabled")
        b.close()
    print(f"\n{passed} passed, {len(fails)} failed"); [print("FAIL", f) for f in fails]; sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
