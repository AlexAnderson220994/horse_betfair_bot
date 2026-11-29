#!/usr/bin/env python3
"""Horse picker - top-3 finish selections for GB & Irish racing.

    python3 horses.py
"""
from __future__ import annotations

import sys
from datetime import date, datetime

import pandas as pd
from rich import box
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from racing import betfair, live, pipeline
from racing.api import RacingAPIError
from racing.display import (SEL1, SEL2, cards_table, console, day_table, fixture_race_view,
                            fixtures_overview, race_view, report, verdict)

DAYS_BACK = 10


def ask(prompt: str) -> str:
    return Prompt.ask(f"\n  {prompt}", default="", show_default=False).strip().lower()


def pick(choice: str, n: int) -> int | None:
    return int(choice) - 1 if choice.isdigit() and 1 <= int(choice) <= n else None


# ─── data ───────────────────────────────────────────────────────────────────

def refresh() -> pd.DataFrame:
    """Fetch any missing results and rebuild predictions if needed - no questions asked."""
    with console.status("Checking for new results..."):
        pipeline.update_results(log=lambda m: None)
    if pipeline.predictions_stale():
        with console.status("New results found - updating predictions (about a minute)..."):
            pipeline.rebuild(log=lambda m: None)
    return pipeline.load_predictions()


def race_summary_frame(pred: pd.DataFrame):
    """One row per race for the top-3 pick, the favourite and the top-finisher pick."""
    metas = {}
    for day in pred.date.dt.strftime("%Y-%m-%d").unique():
        metas.update(pipeline.load_day_meta(day))
    tote = {rid: pipeline.tote_places(m)[1] for rid, m in metas.items()}

    def ret(r):
        d = tote.get(r.race_id, [])
        p = r.pos_num
        return d[int(p) - 1] - 1 if p == p and 1 <= p <= len(d) else -1.0

    sel = pred[pred["rank"] == 1].copy()
    fav = pred[pred.mkt_rank == 1].copy()
    sel2 = pred[pred.sel2].copy()
    verdicts = {rid: verdict(g) for rid, g in pred.groupby("race_id")}
    for s in (sel, fav):
        s["n_paid"] = s.race_id.map(lambda x: len(tote.get(x, [])))
        s["tote_ret"] = s.apply(ret, axis=1)
        s["band"] = s.race_id.map(lambda x: verdicts[x].label)
        s["playable"] = s.race_id.map(lambda x: verdicts[x].playable)
    return sel, fav, sel2


# ─── 1. backtest ────────────────────────────────────────────────────────────

def last_days_table(sel: pd.DataFrame, sel2: pd.DataFrame, days: list[pd.Timestamp]):
    t = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False,
              title=f"Last {len(days)} days", title_style="bold cyan")
    for c, j in [("#", "right"), ("Day", "left"), ("Races", "right"),
                 (f"{SEL1} Top 3", "right"), ("", "right"), ("Playable", "right"), ("", "right"),
                 ("Tote place £1", "right"), (f"{SEL2} Top finisher", "right"), ("", "right")]:
        t.add_column(c, justify=j)

    def rate(h, n, good):
        r = h / n if n else 0
        return Text(f"{r:.0%}" if n else "", style="green" if r >= good else "")

    def cells(s, s2):
        play = s[s.playable]
        roi = s[s.n_paid >= 2].tote_ret.sum()
        h2 = int((s2.pos_num <= s2.n_wide).sum())
        return [str(len(s)), f"{int(s.top3.sum())}/{len(s)}", rate(s.top3.sum(), len(s), 0.7),
                f"{int(play.top3.sum())}/{len(play)}", rate(play.top3.sum(), len(play), 0.75),
                Text(f"{roi:+.2f}", style="green" if roi > 0 else "red"),
                f"{h2}/{len(s2)}", rate(h2, len(s2), 0.78)]

    for i, d in enumerate(days, 1):
        s = sel[sel.date == d]
        if s.empty:
            t.add_row(str(i), f"{d:%a %d %b}", Text("no racing", style="dim"), *[""] * 7)
        else:
            t.add_row(str(i), f"{d:%a %d %b}", *cells(s, sel2[sel2.date == d]))
    t.add_section()
    t.add_row("", Text("Total", style="bold"), *cells(sel[sel.date.isin(days)], sel2[sel2.date.isin(days)]))
    console.print(t)
    console.print(f"  [dim]{SEL1} top-3 pick  ·  Playable = excluding ⚠ AVOID and SKIP  ·  Tote place £1 = "
                  f"profit/loss from £1 place on every {SEL1}  ·  {SEL2} = second horse to finish within its range "
                  "(top 7 with 10+ runners, runners − 3 with 6–9)[/dim]")


def open_day(day: pd.Timestamp, pred: pd.DataFrame):
    key = f"{day:%Y-%m-%d}"
    dp = pred[pred.date == day]
    metas = pipeline.load_day_meta(key)
    while True:
        order = day_table(key, dp, metas)
        i = pick(ask("Race # to open [dim](Enter = back)[/dim]"), len(order))
        if i is None:
            return
        rid = order[i]
        race_view(dp[dp.race_id == rid], metas[rid], show_result=True, tote=pipeline.tote_places(metas[rid]))
        ask("[dim]Enter = back to the day[/dim]")


def backtest():
    pred = refresh()
    today = pd.Timestamp(date.today())
    days = [today - pd.Timedelta(days=i) for i in range(1, DAYS_BACK + 1)]
    recent = pred[pred.date.isin(days)]
    sel, _, sel2 = race_summary_frame(recent)
    while True:
        console.print()
        last_days_table(sel, sel2, days)
        c = ask("Day # to open [dim](a = all-time report · Enter = back)[/dim]")
        if c == "a":
            with console.status("Crunching full backtest..."):
                s_all, f_all, s2_all = race_summary_frame(pred)
            report(s_all, f_all, f"All-time  {pred.date.min():%d %b %Y} → {pred.date.max():%d %b %Y}", s2_all)
            ask("[dim]Enter = back[/dim]")
        elif (i := pick(c, len(days))) is not None:
            open_day(days[i], recent)
        else:
            return


# ─── 2. today's cards (predictions; finished races open like the backtester) ─

def status_of(card: dict, done: bool) -> Text:
    if card.get("is_abandoned"):
        return Text("ABANDONED", style="bold red")
    if done:
        return Text("✔ COMPLETE", style="green")
    mins = live.minutes_to_off(card)
    if mins is None:
        return Text("")
    if mins <= 0:
        return Text("● OFF", style="yellow")
    if mins < 60:
        return Text(f"in {int(mins)}m", style="bold yellow" if mins <= 15 else "yellow")
    return Text(f"in {int(mins // 60)}h {int(mins % 60):02d}m", style="dim")


def fetch_today() -> tuple[list[dict], dict]:
    cards = live.fetch_cards("today")
    try:
        results = live.fetch_results_today()
    except RacingAPIError:
        results = {}
    if any((live.minutes_to_off(c) or 0) > 0 for c in cards):
        # Betfair: non-runners for every upcoming race; live prices only within an hour of the off
        betfair.attach(cards, betfair.fetch_prices())
    return cards, results


def build_entry(card: dict, res: dict | None, state: dict, snaps: dict | None = None) -> dict:
    done = bool(res and any(r.get("position") == "1" for r in res.get("runners") or []))
    if done:  # predict on the horses that actually ran, exactly as the backtester does
        betfair.attach_snapshot(card, snaps if snaps is not None else betfair.load_snapshots(card["date"]))
        ran = {x["horse_id"] for x in res["runners"]}
        race = live.card_to_race({**card, "runners": [r for r in card["runners"] if r["horse_id"] in ran]},
                                 drop_nonrunners=False)
        pred, meta = live.apply_result(live.predict_race(race, state), race, res)
    else:
        race = live.card_to_race(card)
        pred, meta = live.predict_race(race, state), race
    return dict(card=card, meta=meta, pred=pred, done=done, result=res,
                status=status_of(card, done), updated=datetime.now())


def load_today() -> list[dict]:
    state = pipeline.load_live_state()
    cards, results = fetch_today()
    snaps = betfair.load_snapshots(cards[0]["date"]) if cards else {}
    entries = [build_entry(c, results.get(c["race_id"]), state, snaps) for c in cards]
    first = live.first_prices(cards[0]["date"]) if cards else {}
    for e in entries:
        e["first"] = first
    nxt = next((e for e in entries if not e["done"] and not e["card"].get("is_abandoned")
                and (live.minutes_to_off(e["card"]) or 0) > 0), None)
    if nxt is not None:  # flag the next race to go off
        nxt["status"] = Text.assemble(("▶ NEXT  ", "bold magenta"), nxt["status"])
    return entries


def refresh_entry(e: dict) -> dict:
    """Re-fetch odds, non-runners and result for one race."""
    cards, results = fetch_today()
    rid = e["card"]["race_id"]
    card = next((c for c in cards if c["race_id"] == rid), e["card"])
    return build_entry(card, results.get(rid), pipeline.load_live_state())


def show_entry(e: dict):
    stamp = Text.assemble(e["status"], (f"   updated {e['updated']:%H:%M}", "dim"))
    if e["done"]:
        race_view(e["pred"], e["meta"], show_result=True, tote=pipeline.tote_places(e["result"]), status=stamp)
    else:
        race_view(e["pred"], e["meta"], show_result=False, status=stamp)


def todays_cards():
    refresh()  # make sure the model's history includes yesterday's results
    while True:
        with console.status("Fetching today's cards, odds and results..."):
            entries = load_today()
        console.print()
        cards_table(entries)
        console.print(f"  [dim]Prices updated {datetime.now():%H:%M} - best checked again close to the off[/dim]")
        i = pick(ask("Race # to open [dim](Enter = back)[/dim]"), len(entries))
        if i is None:
            return
        e = entries[i]
        while True:
            show_entry(e)
            hint = "Enter = back to today's cards" if e["done"] else \
                "r = refresh odds & non-runners · Enter = back to today's cards"
            if ask(f"[dim]{hint}[/dim]") != "r":
                break
            with console.status("Refreshing this race..."):
                e = refresh_entry(e)


# ─── 3. today's fixtures (no predictions) ───────────────────────────────────

def todays_fixtures():
    with console.status("Fetching today's fixtures..."):
        cards = live.fetch_cards("today")
    while True:
        console.print()
        order = fixtures_overview(cards)
        i = pick(ask("Race # for runners [dim](Enter = back)[/dim]"), len(order))
        if i is None:
            return
        fixture_race_view(order[i], live.market_price)
        ask("[dim]Enter = back to fixtures[/dim]")


# ─── main ───────────────────────────────────────────────────────────────────

def main():
    console.rule(f"[bold]🐎  Horse Picker  ·  top-3 finish selections  ·  {date.today():%a %d %b %Y}[/bold]")
    actions = {"1": backtest, "2": todays_cards, "3": todays_fixtures}
    while True:
        console.print(f"\n   1  Backtest          [dim](last {DAYS_BACK} days)[/dim]")
        console.print("   2  Today's cards     [dim](predictions - finished races show results)[/dim]")
        console.print("   3  Today's fixtures  [dim](meetings, races and runners)[/dim]")
        console.print("   q  Quit")
        c = Prompt.ask("  Choose", choices=["1", "2", "3", "q"], default="2")
        if c == "q":
            return
        actions[c]()


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        console.print()
        sys.exit(0)
