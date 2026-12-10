"""Client for the USAJOBS Historic JOA API (public, no API key).

The API returns job opportunity announcements (postings) in pages of up to 500.
When more pages exist, the response carries a `paging.next` path with a
continuation token; when everything fits on one page, `paging` is absent.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from typing import Any

import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://data.usajobs.gov"
HISTORIC_JOA_PATH = "/api/historicjoa"
# The API's CDN rejects requests without a User-Agent. Keep it generic: no personal details.
USER_AGENT = "people-data-platform/0.1 (data pipeline)"


@dataclass(frozen=True)
class ClientSettings:
    """Timeouts, retry count and the pause between pages (to be polite to the API)."""

    request_timeout_seconds: float = 90.0
    max_attempts: int = 5
    pause_between_pages_seconds: float = 0.5


class UsajobsClient:
    """Pages through Historic JOA results with retries and a generic User-Agent."""

    def __init__(self, settings: ClientSettings | None = None) -> None:
        self.settings = settings or ClientSettings()
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})

    def iter_postings(
        self, department_code: str, open_date_start: date, open_date_end: date
    ) -> Iterator[dict[str, Any]]:
        """Yield every posting for one department opened within [start, end], inclusive."""
        params: dict[str, str] | None = {
            "HiringDepartmentCodes": department_code,
            "StartPositionOpenDate": open_date_start.isoformat(),
            "EndPositionOpenDate": open_date_end.isoformat(),
        }
        next_path: str | None = HISTORIC_JOA_PATH
        while next_path:
            page = self._get_page(next_path, params)
            yield from page.get("data", [])
            next_path = (page.get("paging") or {}).get("next")
            params = None  # the `next` path already carries every query parameter
            if next_path:
                time.sleep(self.settings.pause_between_pages_seconds)

    def _get_page(self, path: str, params: dict[str, str] | None) -> dict[str, Any]:
        """Fetch one page, retrying network errors, HTTP errors and bad JSON with backoff."""
        url = BASE_URL + path
        for attempt in range(1, self.settings.max_attempts + 1):
            try:
                response = self.session.get(
                    url, params=params, timeout=self.settings.request_timeout_seconds
                )
                response.raise_for_status()
                page: dict[str, Any] = response.json()
                return page
            except (requests.RequestException, ValueError) as error:
                if attempt == self.settings.max_attempts:
                    raise
                backoff_seconds = 2**attempt
                logger.warning(
                    "Request failed (attempt %d/%d): %s; retrying in %ds",
                    attempt, self.settings.max_attempts, error, backoff_seconds,
                )
                time.sleep(backoff_seconds)
        raise RuntimeError("unreachable")
