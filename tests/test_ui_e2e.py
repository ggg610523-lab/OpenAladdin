"""Real-browser end-to-end smoke test for the web dashboard.

Skipped by default so the unit suite stays fast and offline. Run with:

    uv pip install -e ".[dev,e2e]"
    uv run playwright install chromium
    OPENALADDIN_E2E=1 uv run pytest -q tests/test_ui_e2e.py
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

RUN_E2E = os.getenv("OPENALADDIN_E2E") == "1"
pytestmark = pytest.mark.skipif(not RUN_E2E, reason="set OPENALADDIN_E2E=1 to run browser E2E tests")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_healthy(url: str, proc: subprocess.Popen, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"uvicorn exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1.0) as response:
                if response.status == 200:
                    return
        except Exception:  # noqa: BLE001 - server may still be starting
            time.sleep(0.2)
    raise RuntimeError("uvicorn did not become healthy in time")


@pytest.fixture(scope="module")
def server_url():
    port = _free_port()
    env = {
        **os.environ,
        "OPENALADDIN_CACHE_DIR": "",
        "OPENALADDIN_RATE_LIMIT_PER_MINUTE": "0",
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "openaladdin.api.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        _wait_healthy(url, proc)
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def _canvas_painted(page, selector: str) -> bool:
    return bool(
        page.evaluate(
            """(selector) => {
                const canvas = document.querySelector(selector);
                if (!canvas || !canvas.width || !canvas.height) return false;
                const ctx = canvas.getContext('2d');
                const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
                for (let i = 3; i < data.length; i += 4 * 89) {
                    if (data[i] !== 0) return true;
                }
                return false;
            }""",
            selector,
        )
    )


def test_dashboard_browser_smoke(server_url, tmp_path):
    try:
        from playwright.sync_api import expect, sync_playwright
    except ImportError:
        pytest.skip("playwright is not installed; install the e2e extra to run browser tests")

    page_errors: list[str] = []

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context(
            viewport={"width": 1440, "height": 1000}, accept_downloads=True
        )
        page = context.new_page()
        page.on("pageerror", lambda exc: page_errors.append(f"pageerror: {exc}"))
        page.on(
            "console",
            lambda msg: page_errors.append(f"console: {msg.text}") if msg.type == "error" else None,
        )

        page.goto(f"{server_url}/ui/", wait_until="domcontentloaded")

        # ------------------------------------------------------------------ health + auto demo
        expect(page.locator("#api-status")).to_contain_text("API online")
        expect(page.locator("#forecast-badge")).to_contain_text("ENSEMBLE", timeout=15_000)
        expect(page.locator("#forecast-subtitle")).to_contain_text("Demo data (synthetic)")
        expect(page.locator("#forecast-empty")).to_be_hidden()
        expect(page.locator("#forecast-metrics .metric")).to_have_count(6)
        assert page.locator("#forecast-table tbody tr").count() == 30
        page.wait_for_timeout(150)
        assert _canvas_painted(page, "#forecast-chart"), "forecast canvas was not painted"

        # Hover tooltip over the chart
        box = page.locator("#forecast-chart").bounding_box()
        assert box is not None
        page.mouse.move(box["x"] + box["width"] * 0.75, box["y"] + box["height"] * 0.5)
        expect(page.locator("#forecast-tooltip")).to_be_visible()
        assert (page.locator("#forecast-tooltip").inner_text() or "").strip() != ""

        # ------------------------------------------------------------------ exports
        with page.expect_download() as csv_info:
            page.click("#forecast-download-csv")
        csv_download = csv_info.value
        assert csv_download.suggested_filename.startswith("AAPL_forecast_")
        assert csv_download.suggested_filename.endswith(".csv")
        csv_path = tmp_path / csv_download.suggested_filename
        csv_download.save_as(str(csv_path))
        csv_lines = csv_path.read_text(encoding="utf-8").splitlines()
        assert csv_lines[0] == "date,type,price,mean,median,lower,upper"
        assert sum(",history," in line for line in csv_lines) > 200
        assert sum(",forecast," in line for line in csv_lines) == 30

        with page.expect_download() as png_info:
            page.click("#forecast-download-png")
        png_download = png_info.value
        assert png_download.suggested_filename.endswith(".png")
        png_path = tmp_path / png_download.suggested_filename
        png_download.save_as(str(png_path))
        assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        # ------------------------------------------------------------------ source dropdown
        options = page.locator("#forecast-source option").all_inner_texts()
        assert any("Demo data" in text for text in options)
        assert any("Yahoo Finance" in text for text in options)
        page.select_option("#forecast-source", "frankfurter")
        expect(page.locator("#forecast-source-note")).to_contain_text("exchange-rate")
        page.select_option("#forecast-source", "sample")
        expect(page.locator("#forecast-source-note")).to_contain_text("synthetic")

        # ------------------------------------------------------------------ backtest
        page.click("#backtest-submit")
        expect(page.locator("#backtest-badge")).to_contain_text("Complete", timeout=60_000)
        expect(page.locator("#backtest-results")).to_be_visible()
        expect(page.locator("#backtest-metrics .metric")).to_have_count(6)
        assert page.locator("#backtest-table tbody tr").count() == 12
        assert page.locator("#backtest-table thead th").count() == 8

        # ------------------------------------------------------------------ risk
        page.click('.tab[data-tab="risk"]')
        expect(page.locator("#page-title")).to_have_text("Risk (VaR)")
        page.click('#risk-form button[type="submit"]')
        expect(page.locator("#risk-metrics .metric")).to_have_count(4)
        expect(page.locator("#risk-error")).to_be_hidden()
        expect(page.locator("#risk-metrics")).to_contain_text("Value at Risk")

        # ------------------------------------------------------------------ stress
        page.click('.tab[data-tab="stress"]')
        expect(page.locator("#page-title")).to_have_text("Stress & Drawdown")
        page.click('#stress-form button[type="submit"]')
        expect(page.locator("#stress-badge")).to_contain_text("Complete", timeout=15_000)
        expect(page.locator("#stress-error")).to_be_hidden()
        expect(page.locator("#stress-metrics .metric")).to_have_count(6)
        assert page.locator("#stress-table tbody tr").count() >= 4
        assert page.locator("#stress-contributions .weight-row").count() == 4
        expect(page.locator("#stress-cov-table-wrap")).to_be_visible()
        assert page.locator("#stress-cov-table tbody tr").count() == 4

        # ------------------------------------------------------------------ attribution
        page.click('.tab[data-tab="attribution"]')
        page.click('#attribution-form button[type="submit"]')
        expect(page.locator("#attribution-badge")).to_contain_text("Complete")
        expect(page.locator("#attribution-error")).to_be_hidden()
        assert page.locator("#attribution-table tbody tr").count() == 3
        expect(page.locator("#attribution-metrics .metric")).to_have_count(4)

        # ------------------------------------------------------------------ performance
        page.click('.tab[data-tab="performance"]')
        page.click('#performance-form button[type="submit"]')
        expect(page.locator("#performance-badge")).to_contain_text("Complete")
        expect(page.locator("#performance-error")).to_be_hidden()
        expect(page.locator("#performance-metrics .metric")).to_have_count(11)
        expect(page.locator("#performance-benchmark-wrap")).to_be_visible()
        assert page.locator("#performance-benchmark-table tbody tr").count() == 5

        # ------------------------------------------------------------------ bonds
        page.click('.tab[data-tab="bonds"]')
        page.click('#bond-form button[type="submit"]')
        expect(page.locator("#bond-metrics .metric")).to_have_count(6)
        expect(page.locator("#bond-error")).to_be_hidden()
        expect(page.locator("#bond-metrics")).to_contain_text("Bond price")

        # ------------------------------------------------------------------ optimizer + frontier
        page.click('.tab[data-tab="optimizer"]')
        page.click('#optimizer-form button[type="submit"]')
        expect(page.locator("#optimizer-metrics .metric")).to_have_count(4)
        expect(page.locator("#frontier-badge")).to_contain_text("Plotted", timeout=15_000)
        assert page.locator("#optimizer-weights .weight-row").count() == 4
        page.wait_for_timeout(150)
        assert _canvas_painted(page, "#frontier-chart"), "frontier canvas was not painted"

        # ------------------------------------------------------------------ portfolio
        page.click('.tab[data-tab="portfolio"]')
        expect(page.locator("#page-title")).to_have_text("Portfolio")
        page.click('#portfolio-form button[type="submit"]')
        expect(page.locator("#portfolio-badge")).to_contain_text("Complete")
        expect(page.locator("#portfolio-error")).to_be_hidden()
        expect(page.locator("#portfolio-metrics .metric")).to_have_count(6)
        assert page.locator("#portfolio-table tbody tr").count() == 3
        assert page.locator("#portfolio-exposures .exposure-group").count() == 3
        assert page.locator("#portfolio-exposures .weight-row").count() == 9
        expect(page.locator("#portfolio-metrics")).to_contain_text("Net asset value")

        # ------------------------------------------------------------------ error handling
        # Invalid risk input surfaces an inline error rather than silently failing.
        page.click('.tab[data-tab="risk"]')
        page.fill("#risk-cov", "not json")
        page.click('#risk-form button[type="submit"]')
        expect(page.locator("#risk-error")).to_be_visible()
        expect(page.locator("#risk-error")).to_contain_text("not valid JSON")
        page.fill(
            "#risk-cov",
            "[[0.0004, 0.0001, 0.00005], [0.0001, 0.0003, 0.00004], [0.00005, 0.00004, 0.0002]]",
        )

        context.close()
        browser.close()

    assert page_errors == [], f"browser reported errors: {page_errors}"
