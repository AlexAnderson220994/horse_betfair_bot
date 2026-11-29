"""Data pipeline: download results -> build features -> walk-forward predictions."""
from __future__ import annotations

import json
import pickle
import re
from datetime import date, timedelta
from functools import lru_cache

import pandas as pd

from .api import ROOT, RacingAPI
from .features import RESULTS_DIR, build
from .model import PRED_CACHE, fit_latest, walk_forward

FEATURES_CACHE = ROOT / "data" / "features.pkl"
LIVE_STATE = ROOT / "data" / "live_state.pkl"


def update_results(days: int = 364, log=print) -> int:
    """Fetch any missing days of GB/IRE results (always refreshes the last 2 days)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    api = RacingAPI(min_interval=0.22)
    today = date.today()
    fetched = 0
    for i in range(days, 0, -1):
        d = (today - timedelta(days=i)).isoformat()
        f = RESULTS_DIR / f"{d}.json"
        if f.exists() and i > 2:
            continue
        races = api.paged("/results", {"start_date": d, "end_date": d, "region": ["gb", "ire"]},
                          "results", limit=100)
        new = json.dumps(races)
        if f.exists() and f.read_text() == new:
            continue  # unchanged - don't touch mtime, so predictions aren't rebuilt needlessly
        f.write_text(new)
        load_day_meta.cache_clear()
        fetched += 1
        log(f"  {d}: {len(races)} races")
    return fetched


def rebuild(log=print) -> pd.DataFrame:
    log("  Building pre-race features...")
    feats, builder = build(return_builder=True)
    feats.to_pickle(FEATURES_CACHE)
    log("  Walk-forward predictions (each month trained only on earlier months)...")
    pred = walk_forward(feats, verbose=True)
    log("  Fitting live model on all history...")
    with open(LIVE_STATE, "wb") as f:
        pickle.dump({"builder": builder, "models": fit_latest(feats)}, f)
    pred.to_pickle(PRED_CACHE)  # written last: its mtime marks the rebuild as complete
    load_predictions.cache_clear()
    load_live_state.cache_clear()
    return pred


def predictions_stale() -> bool:
    if not all(f.exists() for f in (PRED_CACHE, FEATURES_CACHE, LIVE_STATE)):
        return True
    newest = max((f.stat().st_mtime for f in RESULTS_DIR.glob("*.json")), default=0)
    return newest > PRED_CACHE.stat().st_mtime


@lru_cache(maxsize=1)
def load_predictions() -> pd.DataFrame:
    return pd.read_pickle(PRED_CACHE)


@lru_cache(maxsize=1)
def load_live_state() -> dict:
    with open(LIVE_STATE, "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=64)
def load_day_meta(day: str) -> dict:
    """race_id -> raw result dict for one day."""
    f = RESULTS_DIR / f"{day}.json"
    if not f.exists():
        return {}
    return {r["race_id"]: r for r in json.loads(f.read_text())}


def tote_places(race: dict) -> tuple[str, list[float]]:
    s = race.get("tote_pl") or ""
    cur = "€" if "€" in s else "£"
    return cur, [float(x) for x in re.findall(r"[\d.]+", s)]
