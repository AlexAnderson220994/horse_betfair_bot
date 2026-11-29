"""Thin client for The Racing API: auth from .env, rate limiting, disk cache."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache"


def _load_env(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


_load_env()
BASE_URL = os.environ.get("RACING_API_BASE_URL", "https://api.theracingapi.com/v1").rstrip("/")


class RacingAPIError(Exception):
    def __init__(self, status: int, path: str, body: str):
        super().__init__(f"HTTP {status} on {path}: {body[:200]}")
        self.status = status


class RacingAPI:
    def __init__(self, min_interval: float = 0.55):
        self.s = requests.Session()
        self.s.auth = (os.environ["RACING_API_USERNAME"], os.environ["RACING_API_PASSWORD"])
        self.min_interval = min_interval  # strictest limit is 2 req/s on racecards
        self._last = 0.0

    def get(self, path: str, params: dict | None = None, cache: bool = False) -> dict:
        path = "/" + path.lstrip("/")
        key = None
        if cache:
            raw = json.dumps([path, params or {}], sort_keys=True)
            key = CACHE_DIR / (hashlib.sha1(raw.encode()).hexdigest() + ".json")
            if key.exists():
                return json.loads(key.read_text())

        for attempt in range(4):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            r = self.s.get(BASE_URL + path, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            break
        if r.status_code != 200:
            raise RacingAPIError(r.status_code, path, r.text)
        data = r.json()
        if key:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            key.write_text(json.dumps(data))
        return data

    def paged(self, path: str, params: dict, list_key: str, limit: int = 50, cache: bool = False) -> list:
        out, skip = [], 0
        while True:
            d = self.get(path, {**params, "limit": limit, "skip": skip}, cache=cache)
            batch = d.get(list_key) or []
            out.extend(batch)
            total = d.get("total") or 0
            if not batch or len(out) >= total:
                return out
            skip += limit
