"""Live Betfair Exchange WIN and PLACE prices for today's GB/IRE racing.

Credentials come from .env (BETFAIR_USERNAME / PASSWORD / APP_KEY / CERTS_DIR).
Every failure is swallowed: the app just shows "–" if Betfair is unavailable.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta, timezone

from .api import ROOT  # noqa: F401  (importing api loads .env)

_client = None
_login_failed = False
last_error: str | None = None


def norm(name: str) -> str:
    """'Charismatic Kid (IRE)' / '3. Charismatic Kid' -> 'charismatickid'."""
    name = re.sub(r"\(.*?\)", "", name or "")
    name = re.sub(r"^\d+\.\s*", "", name)
    return re.sub(r"[^a-z]", "", name.lower())


def client():
    global _client, _login_failed, last_error
    if _client is not None or _login_failed:
        return _client
    try:
        import betfairlightweight
        certs = os.environ.get("BETFAIR_CERTS_DIR", "certs")
        if not os.path.isabs(certs):
            certs = str(ROOT / certs)
        c = betfairlightweight.APIClient(os.environ["BETFAIR_USERNAME"], os.environ["BETFAIR_PASSWORD"],
                                         app_key=os.environ["BETFAIR_APP_KEY"], certs=certs)
        c.login()
        _client = c
    except Exception as e:  # missing creds, bad certs, network...
        _login_failed = True
        last_error = f"{type(e).__name__}: {str(e)[:120]}"
    return _client


def _best_back(runner) -> float | None:
    ex = getattr(runner, "ex", None)
    backs = getattr(ex, "available_to_back", None) or []
    return float(backs[0].price) if backs else None


LIVE_WINDOW_MIN = 60  # live exchange prices are only fetched for races this close to the off


def in_window(card: dict) -> bool:
    try:
        mins = (datetime.fromisoformat(card["off_dt"]) - datetime.now(timezone.utc)).total_seconds() / 60
    except (KeyError, TypeError, ValueError):
        return False
    return 0 < mins <= LIVE_WINDOW_MIN


def fetch_prices() -> dict[tuple[str, str], dict]:
    """(off time 'YYYY-MM-DDTHH:MM' UTC, normalised horse) -> {'win', 'place', 'places'}."""
    global last_error
    c = client()
    if c is None:
        return {}
    try:
        from betfairlightweight import filters
        now = datetime.now(timezone.utc)
        end = now.replace(hour=23, minute=59, second=0, microsecond=0)  # whole day: non-runner status
        mf = filters.market_filter(
            event_type_ids=["7"], market_countries=["GB", "IE"], market_type_codes=["WIN", "PLACE"],
            market_start_time={"from": (now - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                               "to": end.strftime("%Y-%m-%dT%H:%M:%SZ")})
        cats = c.betting.list_market_catalogue(
            filter=mf, max_results=1000,
            market_projection=["MARKET_START_TIME", "RUNNER_DESCRIPTION", "MARKET_DESCRIPTION"])
        info = {}
        for m in cats:
            kind = m.description.market_type if m.description else ""
            if kind not in ("WIN", "PLACE"):
                continue
            info[m.market_id] = (kind, m.market_start_time.strftime("%Y-%m-%dT%H:%M"),
                                 {r.selection_id: norm(r.runner_name) for r in m.runners})
        out: dict[tuple[str, str], dict] = {}
        ids = list(info)
        proj = filters.price_projection(price_data=["EX_BEST_OFFERS"],
                                        ex_best_offers_overrides=filters.ex_best_offers_overrides(best_prices_depth=1))
        for i in range(0, len(ids), 25):
            for book in c.betting.list_market_book(market_ids=ids[i:i + 25], price_projection=proj):
                kind, off, names = info[book.market_id]
                places = getattr(book, "number_of_winners", None)
                for r in book.runners:
                    if r.selection_id not in names:
                        continue
                    d = out.setdefault((off, names[r.selection_id]), {})
                    if r.status == "REMOVED":
                        d["removed"] = True
                        continue
                    d[kind.lower()] = _best_back(r)
                    if kind == "PLACE":
                        d["places"] = places
        last_error = None
        return out
    except Exception as e:
        last_error = f"{type(e).__name__}: {str(e)[:120]}"
        return {}


SNAP_DIR = ROOT / "data" / "betfair_live"


def _snap_file(day: str):
    return SNAP_DIR / f"{day}.json"


def load_snapshots(day: str) -> dict:
    """race_id -> {"at": iso time, "runners": {horse_id: {win, place, places}}} - latest live prices seen."""
    try:
        return json.loads(_snap_file(day).read_text())
    except (OSError, ValueError):
        return {}


def _save_snapshots(day: str, new: dict) -> None:
    if not new:
        return
    snaps = load_snapshots(day)
    snaps.update(new)
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    _snap_file(day).write_text(json.dumps(snaps))


def attach_snapshot(card: dict, snaps: dict) -> None:
    """Put the last live snapshot taken before the off onto a (finished) card's runners."""
    snap = snaps.get(card.get("race_id"))
    if not snap:
        return
    card["bf_live_at"] = datetime.fromisoformat(snap["at"])
    for r in card.get("runners") or []:
        p = snap["runners"].get(r.get("horse_id")) or {}
        r["bf_win"], r["bf_place"], r["bf_places"] = p.get("win"), p.get("place"), p.get("places")


def attach(cards: list[dict], prices: dict) -> None:
    """In place: bf_removed (Betfair non-runner) on every runner; live bf_win / bf_place / bf_places only
    for races within the live window - races further off keep Racing API odds only. Live prices are
    saved, so a finished race can be compared with what Betfair showed just before the off."""
    new = {}
    old = load_snapshots(cards[0]["date"]) if cards else {}
    for card in cards:
        live = in_window(card)
        if live:
            card["bf_live_at"] = datetime.now()
        try:
            off = datetime.fromisoformat(card["off_dt"]).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M")
        except (KeyError, TypeError, ValueError):
            continue
        snap = {}
        before = (old.get(card.get("race_id")) or {}).get("runners") or {}
        for r in card.get("runners") or []:
            p = prices.get((off, norm(r.get("horse"))), {})
            r["bf_removed"] = bool(p.get("removed"))
            if live:
                r["bf_win"], r["bf_place"], r["bf_places"] = p.get("win"), p.get("place"), p.get("places")
                if p.get("win") or p.get("place"):
                    was = before.get(r["horse_id"]) or {}
                    s_ = {k: p.get(k) for k in ("win", "place", "places")}
                    for k in ("win", "place"):  # previous *different* price, so the arrow survives quick re-fetches
                        prev = was.get(k) if was.get(k) not in (None, s_[k]) else was.get(f"{k}_prev")
                        s_[f"{k}_prev"] = prev
                        r[f"bf_{k}_prev"] = prev
                    snap[r["horse_id"]] = s_
        if snap:
            new[card["race_id"]] = {"at": card["bf_live_at"].isoformat(timespec="seconds"), "runners": snap}
    if cards:
        _save_snapshots(cards[0]["date"], new)
