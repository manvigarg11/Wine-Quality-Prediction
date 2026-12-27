"""Optional browser workflow against a locally running app and test database."""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE = os.environ.get("WINEIQ_TEST_BASE_URL", "http://127.0.0.1:8000")
EXECUTABLE = os.environ.get("WINEIQ_TEST_BROWSER")
SCREENSHOT_DIR = os.environ.get("WINEIQ_TEST_SCREENSHOTS")

with sync_playwright() as p:
    settings = {"headless": True}
    if EXECUTABLE:
        settings["executable_path"] = EXECUTABLE
    browser = p.chromium.launch(**settings)
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    problems = []
    page.on("pageerror", lambda exc: problems.append(str(exc)))
    page.goto(BASE, wait_until="networkidle")
    page.get_by_role("heading", name="Assess a wine sample.").wait_for()
    with page.expect_response(lambda r: r.url.endswith("/api/predict") and r.request.method == "POST") as result:
        page.get_by_role("button", name="Predict quality").click()
    single = result.value.json()
    assert result.value.status == 201
    page.get_by_text("Prediction saved", exact=True).wait_for()
    assert page.locator(".result-value").inner_text() == single["label"]
    assert page.locator(".sensitivity-row").count() == 4
    if SCREENSHOT_DIR:
        page.evaluate("window.scrollTo(0, 0)")
        page.screenshot(path=str(Path(SCREENSHOT_DIR)/"wineiq-desktop.png"), full_page=True, animations="disabled")

    page.get_by_role("button", name="Bulk predictions").click()
    page.get_by_role("heading", name="Evaluate samples in batches.").wait_for()
    with page.expect_download() as template_dl:
        page.get_by_role("link", name="Download CSV template").click()
    assert template_dl.value.suggested_filename == "wineiq-template.csv"
    template = page.request.get(BASE + "/api/template.csv").text()
    data = template + template.strip().splitlines()[-1] + "\n"
    page.get_by_label("CSV file").set_input_files({"name": "wineiq-test.csv", "mimeType": "text/csv", "buffer": data.encode()})
    with page.expect_response(lambda r: r.url.endswith("/api/bulk") and r.request.method=="POST") as response:
        page.get_by_role("button", name="Run bulk prediction").click()
    batch = response.value.json()
    assert response.value.status == 201 and batch["count"] == 2
    page.get_by_text("2 samples processed and saved").wait_for()
    with page.expect_download() as batch_dl:
        page.get_by_role("button", name="Export batch").click()
    assert batch_dl.value.suggested_filename == "wineiq-batch-results.csv"
    page.get_by_role("button", name="Dataset insights").click()
    page.get_by_role("heading", name="Explore the original measurements.").wait_for()
    page.get_by_role("button", name="Model performance").click()
    page.get_by_role("heading", name="Evaluate the classifiers.").wait_for()
    page.get_by_role("button", name="Prediction history").click()
    page.get_by_role("heading", name="Review saved predictions.").wait_for()
    page.get_by_role("button", name="Details").first.click()
    page.locator(".detail-grid").wait_for()
    with page.expect_download() as history_dl:
        page.get_by_role("link", name="Export history").click()
    assert history_dl.value.suggested_filename == "wineiq-history.csv"
    page.on("dialog", lambda d: d.accept())
    for row in [single]+batch["items"]:
        delete = page.get_by_role("button", name=f"Delete prediction {row['id']}", exact=True)
        delete.click()
        delete.wait_for(state="detached")
    page.set_viewport_size({"width": 390, "height": 844})
    page.get_by_role("button", name="Open navigation").click()
    page.get_by_role("button", name="Quality prediction").click()
    page.get_by_role("heading", name="Assess a wine sample.").wait_for()
    assert page.locator(".result-value").inner_text() == "Ready to assess"
    page.wait_for_function("document.querySelector('.sidebar').getBoundingClientRect().right <= 1")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "mobile horizontal overflow"
    if SCREENSHOT_DIR:
        page.evaluate("window.scrollTo(0, 0)")
        page.screenshot(path=str(Path(SCREENSHOT_DIR)/"wineiq-mobile.png"), full_page=True, animations="disabled")
    assert not problems, problems
    browser.close()
    print("WineIQ desktop and mobile workflows passed.")
