"""Robust Playwright-based SofaScore API client using same-origin browser fetch."""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, BrowserContext, Page, Playwright, sync_playwright

from src.config import (
    DEFAULT_BACKOFF_BASE_SEC,
    DEFAULT_MAX_DELAY_SEC,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MIN_DELAY_SEC,
    SOFASCORE_API_BASE,
    SOFASCORE_HOME_URL,
)

logger = logging.getLogger(__name__)


@dataclass
class FetchResult:
    """Structured result of an API fetch call."""

    ok: bool
    status: int | str
    data: dict[str, Any] | None = None
    from_cache: bool = False


def read_json_if_valid(path: Path) -> dict[str, Any] | None:
    """Return parsed JSON dict if file exists and is valid JSON, else None."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            return payload
    except (OSError, json.JSONDecodeError):
        return None
    return None


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via temp file to avoid corrupt files on interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    tmp_path.replace(path)


class SofaScoreClient:
    """Context-managed Playwright client for SofaScore same-origin API requests.

    Uses Chromium with headless=False and --disable-blink-features=AutomationControlled,
    inheriting real session cookies from www.sofascore.com.
    """

    def __init__(
        self,
        min_delay: float = DEFAULT_MIN_DELAY_SEC,
        max_delay: float = DEFAULT_MAX_DELAY_SEC,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base: float = DEFAULT_BACKOFF_BASE_SEC,
        warmup_url: str = SOFASCORE_HOME_URL,
    ) -> None:
        self.min_delay = min_delay
        self.max_delay = max_delay
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.warmup_url = warmup_url

        self._pw: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self.request_count = 0

    def __enter__(self) -> SofaScoreClient:
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(
            headless=False,
            args=["--disable-blink-features=AutomationControlled"],
        )
        self._context = self._browser.new_context(locale="es-ES")
        self._page = self._context.new_page()

        logger.info("Warming up SofaScore browser session at %s ...", self.warmup_url)
        self._page.goto(self.warmup_url, wait_until="domcontentloaded", timeout=45000)
        self._page.wait_for_timeout(3500)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._browser is not None:
            try:
                self._browser.close()
            except Exception:
                pass
        if self._pw is not None:
            try:
                self._pw.stop()
            except Exception:
                pass
        self._page = None
        self._context = None
        self._browser = None
        self._pw = None

    def _sleep_jitter(self, multiplier: float = 1.0) -> None:
        delay = random.uniform(self.min_delay, self.max_delay) * multiplier
        if delay > 0:
            time.sleep(delay)

    def fetch_json(self, endpoint: str) -> FetchResult:
        """Fetch an endpoint relative to https://www.sofascore.com/api/v1/ with retries."""
        if self._page is None:
            raise RuntimeError("SofaScoreClient must be used inside a `with` block.")

        clean_ep = endpoint.lstrip("/")
        url = f"{SOFASCORE_API_BASE}/{clean_ep}"

        for attempt in range(1, self.max_retries + 1):
            self._sleep_jitter()
            self.request_count += 1

            try:
                raw = self._page.evaluate(
                    """async (targetUrl) => {
                        try {
                            const r = await fetch(targetUrl, { credentials: 'include' });
                            if (!r.ok) {
                                return { ok: false, status: r.status, data: null };
                            }
                            const json = await r.json();
                            return { ok: true, status: r.status, data: json };
                        } catch (err) {
                            return { ok: false, status: 'fetch_error:' + String(err), data: null };
                        }
                    }""",
                    url,
                )
            except Exception as exc:
                raw = {"ok": False, "status": f"playwright_error:{exc}", "data": None}

            ok = bool(raw.get("ok"))
            status = raw.get("status", "unknown")
            data = raw.get("data")

            if ok and isinstance(data, dict):
                return FetchResult(ok=True, status=status, data=data)

            # 404 means the endpoint genuinely has no data (e.g., player without heatmap)
            if status == 404:
                return FetchResult(ok=False, status=404, data=None)

            # Retry on 429, 403 (transient challenge), 5xx, or network errors
            if attempt < self.max_retries:
                wait_sec = self.backoff_base * (2 ** (attempt - 1)) + random.uniform(0.5, 1.5)
                logger.warning(
                    "Request failed (%s) for %s [attempt %d/%d]. Retrying in %.1fs...",
                    status,
                    clean_ep,
                    attempt,
                    self.max_retries,
                    wait_sec,
                )
                # On 403/429, refresh session cookies by reloading the warmup page
                if status in (403, 429):
                    try:
                        self._page.goto(self.warmup_url, wait_until="domcontentloaded", timeout=45000)
                        self._page.wait_for_timeout(3000)
                    except Exception:
                        pass
                time.sleep(wait_sec)
            else:
                logger.error("Permanent failure (%s) for %s after %d attempts.", status, clean_ep, attempt)
                return FetchResult(ok=False, status=status, data=None)

        return FetchResult(ok=False, status="exhausted", data=None)

    def fetch_and_cache(
        self,
        endpoint: str,
        cache_path: Path,
        force: bool = False,
        cache_404_marker: bool = False,
    ) -> FetchResult:
        """Fetch an endpoint and persist to cache_path; skips network if valid cache exists."""
        if not force:
            cached = read_json_if_valid(cache_path)
            if cached is not None:
                if cached.get("_not_found") is True:
                    return FetchResult(ok=False, status=404, data=None, from_cache=True)
                return FetchResult(ok=True, status=200, data=cached, from_cache=True)

        result = self.fetch_json(endpoint)
        if result.ok and result.data is not None:
            write_json_atomic(cache_path, result.data)
        elif result.status == 404 and cache_404_marker:
            write_json_atomic(cache_path, {"_not_found": True, "_endpoint": endpoint})
        return result
