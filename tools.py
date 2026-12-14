"""Tools the agent can call: real job searches against the Adzuna API.

Includes a small on-disk cache so that re-running the same search during
development does not burn Adzuna API calls (useful on the limited test tier).
"""

import json
import os
import time
from pathlib import Path

import requests
from langchain_core.tools import tool

import config  # noqa: F401 - loads .env or Streamlit secrets into os.environ

RESULTS_PER_PAGE = 50

# Guess the Adzuna country code from a location string (default gb).
COUNTRY_MAP = {
    "united kingdom": "gb", "uk": "gb", "gb": "gb", "london": "gb",
    "united states": "us", "usa": "us", "us": "us", "america": "us",
    "india": "in", "in": "in", "bangalore": "in", "bengaluru": "in", "mumbai": "in",
    "canada": "ca", "australia": "au", "germany": "de", "france": "fr",
    "singapore": "sg", "ireland": "ie", "netherlands": "nl", "spain": "es",
}

CURRENCY_MAP = {
    "gb": "GBP", "us": "USD", "in": "INR", "ca": "CAD", "au": "AUD",
    "de": "EUR", "fr": "EUR", "sg": "SGD", "ie": "EUR", "nl": "EUR", "es": "EUR",
}

# --- On-disk cache (so repeated identical searches don't consume API calls) ---

CACHE_FILE = Path(__file__).resolve().parent / ".cache" / "adzuna_cache.json"
_cache = None


def _load_cache() -> dict:
    global _cache
    if _cache is None:
        if CACHE_FILE.exists():
            try:
                _cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            except Exception:
                _cache = {}
        else:
            _cache = {}
    return _cache


def _save_cache() -> None:
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(_load_cache()), encoding="utf-8")


def country_for(location: str) -> str:
    loc = (location or "").lower()
    for key, code in COUNTRY_MAP.items():
        if key in loc:
            return code
    return "gb"


def currency_for(location: str) -> str:
    return CURRENCY_MAP.get(country_for(location), "USD")


def _credentials():
    return os.getenv("ADZUNA_APP_ID", ""), os.getenv("ADZUNA_APP_KEY", "")


@tool
def search_jobs(title: str, location: str, days: int = 30, page: int = 1) -> list[dict]:
    """Search Adzuna for real job postings.

    Args:
        title: Job title or keyword to search, e.g. "Data Analyst".
        location: Where to search, e.g. "Bangalore".
        days: Only postings from the last `days` days (max_days_old).
        page: Results page number (1-based).

    Returns:
        A list of posting dicts (id, title, company, location, salary, created, ...).
    """
    app_id, app_key = _credentials()
    if not app_id or not app_key:
        print("[tools] Adzuna credentials missing - check .env (ADZUNA_APP_ID, ADZUNA_APP_KEY)")
        return []

    country = country_for(location)
    key = json.dumps(
        [country, page, (title or "").strip().lower(), (location or "").strip().lower(), days],
        sort_keys=True,
    )

    cache = _load_cache()
    if key in cache:
        print(f"[tools] cache hit for {title!r} in {location!r}")
        return list(cache[key])

    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "results_per_page": RESULTS_PER_PAGE,
        "what": title,
        "where": location,
        "max_days_old": days,
        "content-type": "application/json",
    }

    results = []
    for attempt in range(3):
        try:
            resp = requests.get(url, params=params, timeout=15)
        except requests.RequestException:
            if attempt < 2:
                time.sleep(2 ** attempt)
                continue
            print("[tools] Adzuna request failed after retries")
            break

        if resp.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        if resp.status_code >= 400:
            # Client errors (400) won't succeed on retry - don't waste the quota.
            print(f"[tools] Adzuna returned {resp.status_code} for {title!r} in {location!r}")
            break
        data = resp.json()
        results = [_normalize(r) for r in data.get("results", [])]
        break

    cache[key] = results
    _save_cache()
    return results


def _as_bool(v) -> bool:
    """Coerce Adzuna's 0/1 flag (which may arrive as an int or a string) to a real bool."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v != 0
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "t")
    return False


def _normalize(r: dict) -> dict:
    """Map one Adzuna result to a flat dict matching models.JobPosting."""
    company = (r.get("company") or {}).get("display_name", "Unknown")
    loc = (r.get("location") or {}).get("display_name", "")
    return {
        "id": str(r.get("id", "")),
        "title": r.get("title", ""),
        "company": company,
        "location": loc,
        "salary_min": r.get("salary_min"),
        "salary_max": r.get("salary_max"),
        "salary_is_predicted": _as_bool(r.get("salary_is_predicted")),
        "created": r.get("created"),
        "description": (r.get("description") or "")[:1000],
        "url": r.get("redirect_url", ""),
    }
