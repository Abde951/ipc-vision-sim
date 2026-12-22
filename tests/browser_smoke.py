import argparse
import csv
import subprocess
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def main():
    parser = argparse.ArgumentParser(description="Browser smoke test against seeded local runs.")
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    parser.add_argument("--screenshots", type=Path, required=True)
    parser.add_argument("--channel", default="msedge")
    parser.add_argument("--exercise-live", action="store_true",
                        help="Start a short local model run and verify live updates")
    args = parser.parse_args()
    args.screenshots.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel)
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, accept_downloads=True)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(args.url + "/analytics")
        expect(page.get_by_role("heading", name="Inspection analytics")).to_be_visible()
        expect(page.locator("#kpis .kpi")).to_have_count(4)
        runs_response = page.request.get(args.url + "/api/analytics/runs")
        assert runs_response.ok
        runs = [run for run in runs_response.json()["runs"] if run["status"] == "completed"]
        baseline = next(run for run in runs if run["config"]["pieces_per_sec"] == 1
                        and run["config"]["jitter_brightness"] == 0.05)
        overload = next(run for run in runs if run["config"]["pieces_per_sec"] == 12)

        page.select_option("#primary", baseline["run_id"])
        page.select_option("#comparison", overload["run_id"])
        expect(page.get_by_text("Queue overload", exact=True)).to_be_visible()
        expect(page.locator("#legend")).to_contain_text("Baseline · 1 piece/s")
        expect(page.locator("#legend")).to_contain_text("Overload · 12 pieces/s")
        expect(page.locator("#kpis")).to_contain_text("24/24 inspected · 0 dropped")
        expect(page.locator("#kpis")).to_contain_text("11/24 inspected · 13 dropped")
        expect(page.locator("#kpis")).to_contain_text("Model rejects among inspected pieces")
        expect(page.locator("#kpis")).to_contain_text("excluding queue wait")
        expect(page.locator("#plot canvas")).to_be_visible()
        for metric in ("score", "nok_rate", "latency", "queue_depth", "dropped", "throughput"):
            page.select_option("#metric", metric)
            expect(page.locator("#plot canvas")).to_be_visible()
        page.locator("#trend-data summary").click()
        expect(page.locator("#trend-table tbody tr").first).to_be_visible()
        page.locator("#trend-data summary").click()
        page.screenshot(path=args.screenshots / "quality-analytics-desktop.png", full_page=True)

        page.select_option("#outcome", "NOK")
        page.locator("#record-body button").first.click()
        expect(page.locator("#piece-dialog")).to_be_visible()
        expect(page.locator("#snapshot img")).to_be_visible()
        page.wait_for_function("document.querySelector('#snapshot img').naturalWidth > 0")
        page.screenshot(path=args.screenshots / "quality-analytics-reject.png")
        page.get_by_role("button", name="Close", exact=True).click()

        with page.expect_download() as downloaded:
            page.locator("#export").click()
        with open(downloaded.value.path(), encoding="utf-8", newline="") as file:
            csv_rows = list(csv.DictReader(file))
        assert {row["run_id"] for row in csv_rows} == {baseline["run_id"], overload["run_id"]}
        assert any(row["state"] == "dropped" and not row["decision"] for row in csv_rows)
        page.fill("#start", "2099-01-01")
        expect(page.locator("#status")).to_contain_text("No generated pieces")
        page.fill("#end", "2000-01-01")
        expect(page.locator("#status")).to_contain_text("start date must be on or before")
        page.locator("#reset").click()
        page.locator(".config summary").click()
        page.select_option("#pieces_per_sec", "12")
        expect(page.locator("#primary")).to_have_value(overload["run_id"])
        page.locator("#reset").click()

        page.route("**/api/analytics/report?*", lambda route: route.fulfill(status=503, body="offline"))
        page.get_by_role("button", name="Refresh").click()
        expect(page.locator("#status")).to_contain_text("HTTP 503")
        page.unroute("**/api/analytics/report?*")
        page.get_by_role("button", name="Refresh").click()
        expect(page.locator("#kpis .kpi")).to_have_count(4)

        # Verify the original page still shows persisted totals and links to analytics.
        summary = page.request.get(args.url + "/api/recent").json()["summary"]
        page.get_by_role("link", name="Live supervision", exact=True).click()
        expect(page.locator("#counts")).to_have_text(f"{summary['ok_total']} / {summary['nok_total']}")
        page.get_by_role("link", name="Open quality analytics").click()
        expect(page.locator("#plot canvas")).to_be_visible()

        if args.exercise_live:
            previous_count = page.locator("#primary option").count()
            source = subprocess.run(
                [sys.executable, "-B", "-m", "vision_engine.run_line", "--pieces", "4",
                 "--rate", "2", "--label-samples", "--no-plc"],
                check=True, capture_output=True, text=True, timeout=30,
            )
            run_id = source.stdout.splitlines()[0].split()[1]
            expect(page.locator("#primary option")).to_have_count(previous_count + 1, timeout=20_000)
            page.select_option("#primary", run_id)
            expect(page.locator("#record-count")).to_have_text("4 records")
            expect(page.locator("#run-context")).to_contain_text("completed")

        empty = browser.new_page()
        empty.route("**/api/analytics/runs", lambda route: route.fulfill(json={"runs": []}))
        empty.goto(args.url + "/analytics")
        expect(empty.locator("#status")).to_contain_text("No recorded runs yet")
        expect(empty.locator("#export")).to_have_attribute("aria-disabled", "true")

        mobile = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
        mobile.on("pageerror", lambda error: errors.append(str(error)))
        mobile.goto(args.url + "/analytics")
        expect(mobile.locator("#kpis .kpi")).to_have_count(4)
        assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        mobile.screenshot(path=args.screenshots / "quality-analytics-mobile.png", full_page=True)
        assert not errors, errors
    print(f"Browser smoke checks passed. CSV included {len(csv_rows)} records.")


if __name__ == "__main__":
    main()
