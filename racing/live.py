"""Live racecards: fetch, normalise to the results shape, predict, and merge in results."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
import pandas as pd

from .api import ROOT, RacingAPI
from .model import add_selections, predict_place, predict_wide, predict_win, race_h3, race_topn

CARDS_DIR = ROOT / "data" / "cards"
_api = None


def api() -> RacingAPI:
    global _api
    if _api is None:
        _api = RacingAPI()
    return _api


def fetch_cards(day: str = "today", archive: bool = True) -> list[dict]:
    cards = api().get("/racecards/standard", {"day": day, "region_codes": ["gb", "ire"]}).get("racecards") or []
    cards.sort(key=lambda c: c.get("off_dt") or "")
    if archive and cards:  # keep a copy: historical cards are Pro-only, so this is our only record
        CARDS_DIR.mkdir(parents=True, exist_ok=True)
        (CARDS_DIR / f"{cards[0]['date']}_{datetime.now():%H%M}.json").write_text(json.dumps(cards))
    return cards


def first_prices(day: str) -> dict[str, float]:
    """horse_id -> median bookmaker price on the earliest card saved for this day (the opening show)."""
    files = sorted(CARDS_DIR.glob(f"{day}_*.json"), key=lambda f: f.stat().st_mtime)
    return _prices_in(str(files[0])) if files else {}


@lru_cache(maxsize=4)
def _prices_in(path: str) -> dict[str, float]:
    out = {}
    for c in json.loads(open(path).read()):
        for r in c.get("runners") or []:
            d, _ = market_price(r.get("odds"))
            if d == d:
                out[r["horse_id"]] = d
    return out


def fetch_results_today() -> dict[str, dict]:
    res = api().paged("/results/today", {"region": ["gb", "ire"]}, "results", limit=100)
    return {r["race_id"]: r for r in res}


def market_price(odds: list[dict]) -> tuple[float, str]:
    """Median bookmaker price -> (decimal, fractional string of the quote nearest the median)."""
    quotes = [(float(o["decimal"]), o.get("fractional") or "") for o in odds or []
              if str(o.get("decimal") or "").replace(".", "", 1).isdigit() and float(o["decimal"]) > 1]
    if not quotes:
        return np.nan, ""
    med = float(np.median([q[0] for q in quotes]))
    frac = min(quotes, key=lambda q: abs(q[0] - med))[1]
    return med, frac


def _jockey(s: str) -> tuple[str, float]:
    m = re.match(r"^(.*?)\s*\((\d+)\)\s*$", s or "")
    return (m.group(1), float(m.group(2))) if m else (s or "", 0.0)


def bookie(odds: list[dict], name: str = "Bet365") -> dict:
    """One bookmaker's quote -> {win (decimal), place (each-way place part, decimal), places, frac}."""
    o = next((o for o in odds or [] if o.get("bookmaker") == name), None)
    try:
        win = float(o["decimal"])
    except (TypeError, ValueError, KeyError):
        return {}
    out = {"win": win, "frac": o.get("fractional") or "", "updated": o.get("updated") or ""}
    try:
        denom, places = int(o.get("ew_denom")), int(o.get("ew_places"))
        out.update(place=1 + (win - 1) / denom, places=places, denom=denom)
    except (TypeError, ValueError):
        pass
    return out


def card_to_race(card: dict, drop_nonrunners: bool = True) -> dict:
    """Map a racecard onto the field names used by /results (what the feature builder expects)."""
    runners = []
    for r in card.get("runners") or []:
        if drop_nonrunners and r.get("bf_removed"):
            continue  # Betfair has already taken it out - a non-runner the card hasn't caught up with
        dec, frac = market_price(r.get("odds"))
        jockey, claim = _jockey(r.get("jockey"))
        runners.append({**r, "b365": bookie(r.get("odds")), "bfx": bookie(r.get("odds"), "Betfair Exchange"),
                        "jockey": jockey, "jockey_claim_lbs": claim, "sp_dec": dec, "sp": frac,
                        "weight_lbs": r.get("lbs"), "or": r.get("ofr"), "position": "", "bsp": None})
    # Bet365 and the exchange pull a horse as soon as it's withdrawn; other bookies' quotes go stale.
    # If most runners have one of those quotes, a runner with neither is a non-runner.
    quoted = [r for r in runners if r["b365"] or r["bfx"]]
    if drop_nonrunners and len(quoted) >= max(2, 0.6 * len(runners)):
        runners = quoted
    if drop_nonrunners and sum(1 for r in runners if r["sp_dec"] == r["sp_dec"]) >= 2:
        runners = [r for r in runners if r["sp_dec"] == r["sp_dec"]]  # unpriced = likely non-runners
    return {**card, "class": card.get("race_class"), "dist_f": card.get("distance_f"),
            "dist": card.get("distance_round") or card.get("distance"), "off": card.get("off_time"),
            "runners": runners}


def predict_race(race: dict, state: dict) -> pd.DataFrame:
    """Pre-race features + model probabilities for one normalised race. Unpriced runners get NaN."""
    df = state["builder"].race_frame(race)
    df["date"] = pd.to_datetime(df["date"])
    wm, pm, wd = state["models"]
    priced = df.mkt_p.notna()
    for c in ("p_win", "p_h3", "p_top3", "p_wide"):
        df[c] = np.nan
    if priced.sum() >= 2:
        d = df[priced]
        pw = predict_win(d, wm)
        h3 = race_h3(d, pw)
        df.loc[priced, "p_win"] = pw
        df.loc[priced, "p_h3"] = h3
        df.loc[priced, "p_top3"] = predict_place(d, h3, pm)
        df.loc[priced, "p_wide"] = predict_wide(d, race_topn(d, pw), wd)
    df["mkt_rank"] = df.mkt_p.rank(ascending=False, method="first")
    return add_selections(df)


def _f(x) -> float | None:
    try:
        v = float(x)
        return v if v > 1 else None
    except (TypeError, ValueError):
        return None


def apply_result(df: pd.DataFrame, card_race: dict, result: dict) -> tuple[pd.DataFrame, dict]:
    """Attach finishing positions and build the display meta (card_race already has only runners)."""
    by_id = {r["horse_id"]: r for r in result.get("runners") or []}
    df = df[df.horse_id.isin(by_id)].copy()
    df["position"] = df.horse_id.map(lambda h: str(by_id[h].get("position") or ""))
    df["pos_num"] = pd.to_numeric(df.position, errors="coerce")
    df["top3"] = (df.pos_num <= 3).astype(int)
    df["won"] = (df.position == "1").astype(int)
    meta = {**card_race, **{k: result.get(k) for k in ("tote_pl", "non_runners")},
            "runners": [{**r, "sp": by_id[r["horse_id"]].get("sp"), "position": by_id[r["horse_id"]].get("position"),
                         "sp_final": _f(by_id[r["horse_id"]].get("sp_dec")), "bsp": _f(by_id[r["horse_id"]].get("bsp"))}
                        for r in card_race["runners"] if r["horse_id"] in by_id]}
    return df, meta


def minutes_to_off(card: dict) -> float | None:
    try:
        off = datetime.fromisoformat(card["off_dt"])
    except (KeyError, TypeError, ValueError):
        return None
    return (off - datetime.now(timezone.utc)).total_seconds() / 60
