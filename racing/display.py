"""Terminal rendering: race views, day/card/fixture lists, performance report, notes, verdicts."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from . import betfair
from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console()

# Bands calibrated on the walk-forward backtest (selection's actual top-3 rate in brackets)
BANDS = [  # (min p_top3, stars, label, style)
    (0.80, "★★★", "STRONG", "bold green"),   # ~86%
    (0.70, "★★ ", "GOOD", "green"),          # ~76%
    (0.60, "★  ", "FAIR", "yellow"),         # ~66%
    (0.00, "⚠  ", "AVOID", "bold red"),      # ~53%
]
SEL1, SEL2 = "◆", "▲"


@dataclass
class Verdict:
    stars: str
    label: str
    style: str
    reasons: list[str]

    @property
    def playable(self) -> bool:
        return self.label not in ("AVOID", "SKIP")


def pct(x, style_pos="green", style_neg="red", signed=False) -> Text:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return Text("–", style="dim")
    if signed:
        return Text(f"{x:+.1%}", style=style_pos if x > 0 else style_neg)
    return Text(f"{min(x, 0.99):.0%}")  # never claim certainty


def verdict(race: pd.DataFrame) -> Verdict:
    priced = race[race.p_top3.notna()]
    if priced.empty:
        return Verdict("–  ", "NO PRICES", "dim", ["No market prices yet"])
    sel = priced.sort_values("p_top3", ascending=False).iloc[0]
    field = int(sel.field)
    p = sel.p_top3
    if field <= 4:
        return Verdict("–  ", "SKIP", "dim", [f"Only {field} runners: top 3 is near-certain and there's no place market"])
    stars, label, style = next((s, l, st) for m, s, l, st in BANDS if p >= m)
    reasons = []
    if label == "AVOID":
        reasons.append(f"Top-3 pick only {p:.0%} to make the top 3")
    if sel.handicap and field >= 14:
        reasons.append(f"Big-field handicap ({field} runners) - top 3 hit rate drops to ~50%")
        if label != "AVOID":
            stars, label, style = BANDS[-1][1:]
    second = priced.p_top3.nlargest(2).iloc[-1]
    if p - second < 0.05 and label != "AVOID":
        reasons.append(f"Next best is almost level ({second:.0%})")
    unknown = int((race.n_runs == 0).sum())
    if unknown >= max(3, field // 3):
        reasons.append(f"{unknown} runners have no form in the last year")
    return Verdict(stars, label, style, reasons)


def notes(r: pd.Series) -> tuple[list[str], list[str]]:
    """(positives, negatives) in plain English from pre-race features."""
    pos, neg = [], []
    if r.mkt_rank == 1:
        pos.append("favourite")
    elif r.mkt_rank == 2:
        pos.append("2nd favourite")
    if r.last_pos == 1:
        pos.append("won last time")
    elif r.last_pos in (2, 3):
        pos.append(f"{int(r.last_pos)}{'nd' if r.last_pos == 2 else 'rd'} last time")
    if r.places_last3 >= 2:
        pos.append(f"placed {int(r.places_last3)} of last 3")
    if r.course_win:
        pos.append("course winner")
    if r.dist_win:
        pos.append("distance winner")
    if r.going_win:
        pos.append("won on this going")
    if not r.handicap and r.or__rank == 1 and not np.isnan(r.or_):
        pos.append(f"top-rated (OR {int(r.or_)})")
    if r.handicap and r.last_or - r.or_ >= 3:
        pos.append(f"dropped {int(r.last_or - r.or_)}lb")
    if r.j90_runs >= 20 and r.j90_sr >= 0.18:
        pos.append(f"jockey {r.j90_sr:.0%} (90d)")
    if r.t14_runs >= 5 and r.t14_ae >= 1.3:
        pos.append(f"trainer hot ({int(r.t14_wins)}/{int(r.t14_runs)} 14d)")

    if r.n_runs == 0:
        neg.append("no form in last year")
    if r.last_btn >= 10 and r.last_pos > 3:
        neg.append(f"btn {r.last_btn:.0f}L last time")
    if r.days_since > 120:
        neg.append(f"off {int(r.days_since)} days")
    if r.code == "flat" and r.field >= 8 and r.draw / r.field > 0.67:
        neg.append(f"high draw ({int(r.draw)})")
    if r.t14_runs >= 6 and r.t14_wins == 0:
        neg.append(f"trainer 0/{int(r.t14_runs)} (14d)")
    if r.j14_runs >= 8 and r.j14_ae < 0.5:
        neg.append("jockey cold (14d)")
    if r.handicap and r.or_ - r.last_or >= 4:
        neg.append(f"up {int(r.or_ - r.last_or)}lb")
    return pos, neg


def ordinal(p) -> str:
    try:
        n = int(p)
    except (TypeError, ValueError):
        return str(p or "?")
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def pos_text(p, within: int) -> Text:
    p = str(p or "")
    ok = p.isdigit() and int(p) <= within
    return Text(f"{ordinal(p) if p.isdigit() else p or '?'} {'✓' if ok else '✗'}", style="green" if ok else "red")


def fmt_time(meta: dict) -> str:
    dt = meta.get("off_dt") or ""
    return dt[11:16] if len(dt) >= 16 else (meta.get("off") or meta.get("off_time") or "")


def picks(race: pd.DataFrame) -> tuple[pd.Series | None, pd.Series | None]:
    s1 = race[race["rank"] == 1]
    s2 = race[race.sel2.fillna(False).astype(bool)]
    return (s1.iloc[0] if len(s1) else None), (s2.iloc[0] if len(s2) else None)


# ─── race view ──────────────────────────────────────────────────────────────

def race_header(meta: dict, n_runners: int, places_paid: int | None, status: Text | None = None) -> Panel:
    title = Text()
    title.append(f"{fmt_time(meta)}  ", style="bold cyan")
    title.append(meta.get("course", ""), style="bold white")
    title.append(f"   {pd.Timestamp(meta['date']):%a %d %b %Y}", style="dim")
    if status is not None:
        title.append("   ")
        title.append(status)
    bits = [meta.get("class") or meta.get("race_class"), meta.get("pattern"), meta.get("type"),
            meta.get("dist") or meta.get("distance"), meta.get("going"), f"{n_runners} runners"]
    if places_paid:
        bits.append(f"tote paid {places_paid} place{'s' if places_paid > 1 else ''}")
    sub = Text(" · ".join(b for b in bits if b), style="dim")
    return Panel(Group(title, Text(meta.get("race_name", ""), style="italic"), sub),
                 box=box.ROUNDED, border_style="cyan", padding=(0, 1))


def _move(now, prev) -> Text:
    """↓ shortened / ↑ drifted since the previous live Betfair price."""
    if not now or not prev or now == prev:
        return Text("  ")
    return Text(" ↓", style="cyan") if now < prev else Text(" ↑", style="magenta")


_LADDER = ["1/10", "1/8", "1/7", "1/6", "1/5", "2/9", "1/4", "2/7", "3/10", "1/3", "4/11", "2/5", "4/9", "1/2",
           "8/15", "4/7", "8/13", "4/6", "8/11", "4/5", "5/6", "10/11", "Evs", "11/10", "6/5", "5/4", "11/8", "6/4",
           "13/8", "7/4", "15/8", "2/1", "85/40", "9/4", "5/2", "11/4", "3/1", "10/3", "7/2", "4/1", "9/2", "5/1",
           "11/2", "6/1", "13/2", "7/1", "15/2", "8/1", "17/2", "9/1", "10/1", "11/1", "12/1", "14/1", "16/1", "18/1",
           "20/1", "22/1", "25/1", "28/1", "33/1", "40/1", "50/1", "66/1", "80/1", "100/1", "125/1", "150/1",
           "200/1", "250/1", "300/1", "500/1", "1000/1"]


def _frac_dec(f: str) -> float:
    if f == "Evs":
        return 2.0
    a, b = f.split("/")
    return 1 + int(a) / int(b)


_LADDER_DEC = [(_frac_dec(f), f) for f in _LADDER]


def frac(x) -> str:
    """Decimal odds -> nearest standard UK fraction (exchange prices don't map exactly)."""
    if not x or x != x or x <= 1:
        return "–"
    return min(_LADDER_DEC, key=lambda d: abs(np.log((d[0] - 1) / (x - 1))))[1]


def _place_frac(b: dict) -> str:
    """Bet365 each-way place part as an exact fraction: win fraction x 1/denom (e.g. 4/1 at 1/4 = Evs)."""
    from fractions import Fraction
    f, denom = b.get("frac") or "", b.get("denom")
    m = re.match(r"^(\d+)/(\d+)$", f)
    if not m or not denom:
        return frac(b.get("place"))
    q = Fraction(int(m.group(1)), int(m.group(2))) / denom
    return "Evs" if q == 1 else f"{q.numerator}/{q.denominator}"


def _b365_frac(b: dict) -> str:
    f = b.get("frac") or ""
    return "Evs" if f in ("1/1", "evens", "Evens", "EVS") else (f if re.match(r"^\d+/\d+$", f) else frac(b.get("win")))


def _dec(x) -> str:
    return frac(x)


def bf_choice(runners: list[dict]) -> dict | None:
    """Finished race: which Betfair price - our last live snapshot or the Racing API's quote - was closer
    to the final price (BSP, or SP until BSP is published)? Error = median % difference per runner priced 20/1 or shorter."""
    ref_key = "bsp" if sum(1 for r in runners if r.get("bsp")) >= 2 else "sp_final"
    errs = {}
    for src, get in (("live", lambda r: r.get("bf_win")), ("api", lambda r: (r.get("bfx") or {}).get("win"))):
        e = [abs(get(r) / r[ref_key] - 1) for r in runners
             if get(r) and r.get(ref_key) and r[ref_key] <= 21]  # outsiders' exchange prices aren't comparable
        if len(e) >= 2:
            errs[src] = float(np.median(e))
    if not errs:
        return None
    return {"use": min(errs, key=errs.get), "errs": errs, "ref": "BSP" if ref_key == "bsp" else "SP"}


def _odds_cols(runners: list[dict], show_result: bool) -> list[str]:
    cols = []
    if any(r.get("b365") for r in runners):
        cols += ["365", "365 pl"]
    has_live = any(r.get("bf_win") or r.get("bf_place") for r in runners)
    if show_result:  # finished: one Betfair column - whichever source was most accurate
        if any(r.get("bfx") for r in runners) or has_live:
            cols.append("BF")
        if has_live:
            cols.append("BF pl")
        return cols
    if any(r.get("bfx") for r in runners):
        cols.append("BF api")
    if has_live:
        cols += ["BF live", "BF pl"]
    return cols


def _odds_cells(raw: dict, cols: list[str], choice: dict | None = None) -> list[Text]:
    """Bet365 win/place, Racing API's Betfair quote, live Betfair win (arrow vs the API quote) and place.
    Best win price in green; place prices only compared when both markets pay the same places."""
    b, api, live_w, live_p = raw.get("b365") or {}, (raw.get("bfx") or {}).get("win"), raw.get("bf_win"), raw.get("bf_place")
    use_live = "BF live" in cols or (choice or {}).get("use") == "live"
    bf_win = live_w if use_live else api
    best_w = max((x for x in (b.get("win"), bf_win) if x), default=None)
    green = lambda x, best, ok=True: "bold green" if ok and x and best and x == best else ""
    same = b.get("places") and b.get("places") == raw.get("bf_places")
    best_p = max((x for x in (b.get("place"), live_p) if x), default=None) if same else None
    out = {"365": Text(_b365_frac(b) if b else "–", style=green(b.get("win"), best_w)),
           "365 pl": Text(_place_frac(b) if b else "–", style=green(b.get("place"), best_p)),
           "BF api": Text(_dec(api), style="dim" if "BF live" in cols else green(api, best_w)),
           "BF": Text(_dec(bf_win), style=green(bf_win, best_w)),
           "BF pl": Text(_dec(live_p), style=green(live_p, best_p))}
    out["BF live"] = Text(_dec(live_w), style=green(live_w, best_w)) + _move(live_w, raw.get("bf_win_prev"))
    if "BF live" in cols:
        out["BF pl"] = out["BF pl"] + _move(live_p, raw.get("bf_place_prev"))
    return [out[c] for c in cols]


def _odds_note(meta: dict, cols: list[str], show_result: bool) -> Text:
    runners = meta.get("runners") or []
    b = next((r["b365"] for r in runners if (r.get("b365") or {}).get("places")), {})
    bf = next((r["bf_places"] for r in runners if r.get("bf_places")), None)
    upd = max(((r.get("bfx") or r.get("b365") or {}).get("updated", "") for r in runners), default="")
    parts = [] if show_result else ["Odds = median of all bookmakers"]
    if b:
        parts.append(f"365 pl = Bet365 each-way place part (1/{b['denom']} odds, {b['places']} places)")
    choice = bf_choice(runners) if show_result else None
    if show_result and "BF" in cols:
        at = meta.get("bf_live_at")
        live_t, api_t = f"live Betfair at {at:%H:%M:%S}" if at else "", f"Racing API's Betfair quote ({upd[11:16]})"
        if choice:
            used = live_t if choice["use"] == "live" else api_t
            other = api_t if choice["use"] == "live" else live_t
            e = choice["errs"]
            txt = f"BF = {used} - closest to the {choice['ref']}: typically {e[choice['use']]:.0%} out vs {e.get('api' if choice['use'] == 'live' else 'live', 0):.0%} for {other}" \
                if len(e) == 2 else f"BF = {used}, typically {e[choice['use']]:.0%} from the {choice['ref']} (no live Betfair snapshot - the script wasn't open in the hour before the off)"
        else:
            txt = f"BF = {live_t or api_t}"
        parts.append(txt + ("  ·  BF pl = live Betfair place market" + (f", {bf} places" if bf else "") if "BF pl" in cols else ""))
    if "BF api" in cols:
        parts.append("BF api = Racing API's Betfair quote" + (f" (last updated {upd[11:16]})" if upd else ""))
    if "BF live" in cols:
        at = meta.get("bf_live_at")
        parts.append(f"BF live = Betfair Exchange now{f' ({at:%H:%M:%S})' if at else ''}, ↓ shortened / ↑ drifted since its previous price"
                     + (f"  ·  BF pl = Betfair place market, {bf} places" if bf else ""))
    elif not show_result:
        parts.append(f"live Betfair prices appear within {betfair.LIVE_WINDOW_MIN} min of the off"
                     + (f" ({betfair.last_error})" if betfair.last_error else ""))
    note = Text("  " + "  ·  ".join(parts) + "  ·  best price in green", style="dim")
    paid = {x for x in (b.get("places"), bf) if x}
    if paid and min(paid) < 3:
        note.append(f"\n  ⚠ place markets pay only {min(paid)} places in this race - a 3rd-place finish "
                    "is a top-3 hit for the model but loses a place bet", style="bold yellow")
    return note


def race_view(race: pd.DataFrame, meta: dict, show_result: bool = True, tote=None, status: Text | None = None):
    """race: prediction rows for one race. meta: raw result/card dict (runners carry sp/position)."""
    race = race.sort_values("p_top3", ascending=False, na_position="last").reset_index(drop=True)
    runners = {r.get("horse_id"): r for r in meta.get("runners", [])}
    cur, divs = tote or ("£", [])
    v = verdict(race)
    s1, s2 = picks(race)
    n_wide = int(s2.n_wide) if s2 is not None else 0
    if n_wide == 3:  # 6 runners: "top N" is just top 3 - use the one (better calibrated) top-3 figure
        race = race.assign(p_wide=race.p_top3)
        s2 = race[race.horse_id == s2.horse_id].iloc[0]
    console.print()
    console.print(race_header(meta, len(race), len(divs) or None, status))

    t = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False, expand=False)
    t.add_column("", width=2)
    t.add_column("Horse", min_width=24, no_wrap=True)
    t.add_column("Odds" if not show_result else "SP", justify="right")
    odds_cols = _odds_cols(list(runners.values()), show_result)
    choice = bf_choice(list(runners.values())) if show_result else None
    for h in odds_cols:
        t.add_column(h, justify="right")
    t.add_column("Top 3", justify="right")
    if n_wide > 3:
        t.add_column(f"Top {n_wide}", justify="right")
    t.add_column("Win", justify="right", style="dim")
    t.add_column("Form", style="dim")
    t.add_column("Jockey", style="dim", max_width=18, no_wrap=True)
    t.add_column("Notes", max_width=46)

    for i, r in race.iterrows():
        raw = runners.get(r.horse_id, {})
        is1 = s1 is not None and r.horse_id == s1.horse_id
        is2 = s2 is not None and r.horse_id == s2.horse_id
        if is1:
            mark = Text(SEL1, style="bold yellow")
        elif is2:
            mark = Text(SEL2, style="bold cyan")
        elif i < 3:
            mark = Text("◇", style="dim yellow")
        else:
            mark = Text(" ")
        name = Text(str(r.horse), style="bold" if (is1 or is2) else "")
        if show_result:
            pos = str(raw.get("position") or r.position)
            in3 = pos.isdigit() and int(pos) <= 3
            in_w = pos.isdigit() and n_wide and int(pos) <= n_wide
            name.append(f"  ({ordinal(pos) if pos.isdigit() else pos})",
                        style="bold green" if in3 else ("green" if in_w else "red"))
        p3 = pct(r.p_top3)
        if r.p_top3 >= 0.6:
            p3.stylize("bold")
        pos_notes, neg_notes = notes(r)
        nt = Text(" · ".join(pos_notes[:3]), style="green")
        if neg_notes:
            if pos_notes:
                nt.append(" · ")
            nt.append(" · ".join(neg_notes[:2]), style="red")
        price = str(raw.get("sp") or "")
        if not re.match(r"^\d+/\d+", price) and price not in ("Evs", "EVS"):
            price = frac(raw.get("sp_final") or raw.get("sp_dec") or (r.sp if r.sp == r.sp else None))
        row = [mark, name, price]
        row += _odds_cells(raw, odds_cols, choice)
        row.append(p3)
        if n_wide > 3:
            pw = pct(r.p_wide)
            if is2:
                pw.stylize("bold cyan")
            row.append(pw)
        row += [pct(r.p_win), r.form or "–", str(raw.get("jockey") or r.jockey or "")[:18], nt]
        t.add_row(*row)
        if i == 2 and len(race) > 3:
            t.add_row(*([""] + [Text("─" * 10, style="dim")] + [""] * (len(row) - 2)))
    console.print(t)
    if odds_cols:
        console.print(_odds_note(meta, odds_cols, show_result))

    # Selections box
    body = Text()
    if s1 is not None:
        body.append(f"{SEL1} TOP-3 PICK    ", style="bold yellow")
        body.append(f"{s1.horse}", style="bold white")
        body.append(f"   {v.stars} {v.label}  ", style=v.style)
        body.append(f"{min(s1.p_top3, 0.99):.0%} to finish top 3", style="bold")
        body.append(f"  ({s1.p_win:.0%} win)\n", style="dim")
        _for_against(body, s1)
        if show_result:
            raw = runners.get(s1.horse_id, {})
            p = str(raw.get("position") or s1.position)
            body.append("    Result:  ", style="dim")
            body.append(pos_text(p, 3))
            if divs:
                ret = divs[int(p) - 1] if p.isdigit() and int(p) <= len(divs) else 0.0
                body.append(f"   ·  tote place {cur}{ret:.2f} per {cur}1", style="dim")
            body.append("\n")
    if s2 is not None:
        body.append(f"{SEL2} TOP-{n_wide} PICK    ", style="bold cyan")
        body.append(f"{s2.horse}", style="bold white")
        body.append(f"   edge: {min(s2.p_wide, 0.99):.0%} to finish in the top {n_wide}", style="bold")
        body.append(f"  ({s2.p_top3:.0%} top 3 · {s2.p_win:.0%} win)\n", style="dim")
        _for_against(body, s2)
        if show_result:
            raw = runners.get(s2.horse_id, {})
            body.append("    Result:  ", style="dim")
            body.append(pos_text(raw.get("position") or s2.position, n_wide))
            body.append("\n")
    elif s1 is not None and len(race) <= 5:
        body.append(f"{SEL2} no top-finisher pick with 5 or fewer runners\n", style="dim")
    if v.reasons:
        body.append("  Race:      ", style="dim")
        body.append(" · ".join(v.reasons) + "\n", style=v.style if not v.playable else "yellow")
    if show_result:
        winner = next((x for x in meta.get("runners", []) if str(x.get("position")) == "1"), None)
        if winner:
            body.append(f"  Winner:    {winner['horse']} ({winner.get('sp')})", style="dim")
    elif meta.get("tip"):
        body.append(f"  Racing API tip: {meta['tip']}", style="dim")
    body.rstrip()  # in-place
    console.print(Panel(body if body.plain else Text("No prices yet", style="dim"), box=box.ROUNDED,
                        border_style=v.style.replace("bold ", ""), padding=(0, 1)))
    console.print(f"  [dim]{SEL1} top-3 pick  {SEL2} top-finisher pick  ◇ also fancied for the top 3  ·  "
                  "percentages = model chance  ·  form oldest→newest (0 = 10th+, P pulled up, F fell, U unseated)[/dim]")


def _for_against(body: Text, r: pd.Series):
    pos_notes, neg_notes = notes(r)
    if pos_notes:
        body.append("    For:     ", style="dim")
        body.append(" · ".join(pos_notes) + "\n", style="green")
    if neg_notes:
        body.append("    Against: ", style="dim")
        body.append(" · ".join(neg_notes) + "\n", style="red")


# ─── lists ──────────────────────────────────────────────────────────────────

def _picks_cols(t: Table, show_result: bool):
    t.add_column(f"{SEL1} Top-3 pick", no_wrap=True, max_width=24)
    t.add_column("", justify="right")
    t.add_column("Rating", no_wrap=True)
    if show_result:
        t.add_column("Res")
    t.add_column(f"{SEL2} Top-finisher pick", no_wrap=True, max_width=24)
    t.add_column("", justify="right", no_wrap=True, min_width=8)
    if show_result:
        t.add_column("Res")


def _picks_cells(race: pd.DataFrame, show_result: bool) -> list:
    v = verdict(race)
    s1, s2 = picks(race)
    cells = [str(s1.horse) if s1 is not None else "–", pct(s1.p_top3) if s1 is not None else "",
             Text(f"{v.stars} {v.label}", style=v.style)]
    if show_result:
        cells.append(pos_text(s1.position, 3) if s1 is not None else "")
    if s2 is not None:
        edge = s2.p_top3 if int(s2.n_wide) == 3 else s2.p_wide
        cells += [str(s2.horse), Text(f"{min(edge, 0.99):.0%} t{int(s2.n_wide)}", style="cyan")]
    else:
        cells += [Text("–", style="dim"), ""]
    if show_result:
        cells.append(pos_text(s2.position, int(s2.n_wide)) if s2 is not None else "")
    return cells


def day_table(day: str, preds: pd.DataFrame, metas: dict, show_result: bool = True) -> list[str]:
    """Numbered list of a day's races with both picks. Returns race_ids in display order."""
    order = sorted(preds.race_id.unique(), key=lambda rid: metas.get(rid, {}).get("off_dt", ""))
    t = Table(box=box.SIMPLE_HEAD, header_style="bold", title=f"{pd.Timestamp(day):%A %d %B %Y}",
              title_style="bold cyan", pad_edge=False)
    t.add_column("#", justify="right", style="dim")
    t.add_column("Time")
    t.add_column("Course", no_wrap=True, max_width=16)
    t.add_column("Race", max_width=26, no_wrap=True)
    t.add_column("Rns", justify="right")
    _picks_cols(t, show_result)
    h1 = n1 = h2 = n2 = hp = npl = 0
    for i, rid in enumerate(order, 1):
        race = preds[preds.race_id == rid]
        meta = metas.get(rid, {})
        t.add_row(str(i), fmt_time(meta), meta.get("course", ""), meta.get("race_name", ""),
                  str(len(race)), *_picks_cells(race, show_result))
        s1, s2 = picks(race)
        if s1 is not None:
            n1 += 1
            h1 += bool(s1.top3)
            if verdict(race).playable:
                npl += 1
                hp += bool(s1.top3)
        if s2 is not None:
            n2 += 1
            h2 += bool(s2.pos_num <= s2.n_wide)
    console.print(t)
    if show_result and order:
        console.print(f"  {SEL1} top-3 pick: [bold]{h1}/{n1}[/bold] ({h1 / max(n1, 1):.0%})"
                      f"   ·   playable only: [bold]{hp}/{npl}[/bold] ({hp / max(npl, 1):.0%})"
                      f"   ·   {SEL2} top-finisher pick: [bold]{h2}/{n2}[/bold] ({h2 / max(n2, 1):.0%})")
    return order


def _pick_odds(e: dict, horse) -> list[Text]:
    """Bet365 and Betfair win prices for one pick on the cards list. Betfair = live within the hour
    (cyan), the more accurate source once finished, else the Racing API's quote."""
    if horse is None:
        return [Text(""), Text("")]
    runners = e["meta"].get("runners") or []
    raw = next((r for r in runners if r.get("horse_id") == horse.horse_id), {})
    b365 = raw.get("b365") or {}
    b = b365.get("win")
    api, live = (raw.get("bfx") or {}).get("win"), raw.get("bf_win")
    if e["done"]:
        ch = bf_choice(runners)
        use_live = bool(ch and ch["use"] == "live")
    else:
        use_live = bool(live) and betfair.in_window(e["card"])
    bf = live if use_live else api
    best = max((x for x in (b, bf) if x), default=None)
    g = lambda x: "bold green " if best and x == best and b and bf else ""
    return [Text(_b365_frac(b365) if b365 else "–", style=g(b)),
            Text(_dec(bf), style=g(bf) + ("cyan" if use_live and not e["done"] else ""))]


def _market_move(e: dict, horse) -> Text:
    """Backed (shortened 10%+) or drifting (lengthened 10%+) since the first card of the day."""
    if horse is None:
        return Text("")
    raw = next((r for r in e["meta"].get("runners") or [] if r.get("horse_id") == horse.horse_id), {})
    now = raw.get("sp_final") if e["done"] else raw.get("sp_dec")
    first = (e.get("first") or {}).get(horse.horse_id)
    if not now or now != now or not first:
        return Text("")
    r = now / first
    if r <= 0.9:
        return Text(f"↑ backed", style="bold green")
    if r >= 1.1:
        return Text(f"↓ drifting", style="bold red")
    return Text("steady", style="dim")


def cards_table(entries: list[dict]) -> None:
    """entries: dicts with meta, pred, status(Text), done(bool)."""
    if not entries:
        console.print("[yellow]  No GB/IRE racecards today.[/yellow]")
        return
    t = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False,
              title=f"Today's cards  ·  {pd.Timestamp(entries[0]['meta']['date']):%A %d %B %Y}", title_style="bold cyan")
    t.add_column("#", justify="right", style="dim", no_wrap=True, min_width=2)
    t.add_column("Time", no_wrap=True)
    t.add_column("Course", no_wrap=True, max_width=12)
    t.add_column("Rns", justify="right", no_wrap=True)
    t.add_column("Status", no_wrap=True)
    t.add_column(f"{SEL1} Top-3 pick", no_wrap=True, max_width=18)
    t.add_column("", justify="right", no_wrap=True)
    t.add_column("Rating", no_wrap=True)
    t.add_column("Res", no_wrap=True)
    t.add_column("365", justify="right", no_wrap=True, min_width=5)
    t.add_column("BF", justify="right", no_wrap=True, min_width=5)
    t.add_column("Market", no_wrap=True, min_width=10)
    t.add_column(f"{SEL2} Top-N pick", no_wrap=True, max_width=18)
    t.add_column("", justify="right", no_wrap=True, min_width=8)
    t.add_column("Res", no_wrap=True)
    for i, e in enumerate(entries, 1):
        m = e["meta"]
        cells = _picks_cells(e["pred"], show_result=True)
        if not e["done"]:
            cells[3] = Text("")
            cells[6] = Text("")
        s1, s2 = picks(e["pred"])
        row = cells[:4] + _pick_odds(e, s1) + [_market_move(e, s1)] + cells[4:7]
        t.add_row(str(i), fmt_time(m), m.get("course", ""), str(len(e["pred"])),
                  e["status"], *row)
    console.print(t)
    console.print(f"  [dim]Win odds for the {SEL1} pick  ·  365 = Bet365  ·  BF = Betfair Exchange "
                  f"([cyan]live[/cyan] within {betfair.LIVE_WINDOW_MIN} min of the off; once finished, whichever "
                  "price was closest to the SP)  ·  better price in green  ·  Market = the pick's odds since the first "
                  "card of the day: [green]↑ backed[/green] shortened 10%+, [red]↓ drifting[/red] lengthened 10%+[/dim]")
    done = [e for e in entries if e["done"]]
    if done:
        h1 = sum(bool(picks(e["pred"])[0] is not None and picks(e["pred"])[0].top3) for e in done)
        s2 = [picks(e["pred"])[1] for e in done]
        s2 = [s for s in s2 if s is not None]
        h2 = sum(bool(s.pos_num <= s.n_wide) for s in s2)
        console.print(f"  So far today: {SEL1} [bold]{h1}/{len(done)}[/bold] in the top 3   ·   "
                      f"{SEL2} [bold]{h2}/{len(s2)}[/bold] in their top-finisher range")


# ─── fixtures (no predictions) ──────────────────────────────────────────────

def fixtures_overview(cards: list[dict]) -> list[dict]:
    """Meetings summary, then a numbered race list. Returns cards in display order."""
    if not cards:
        console.print("[yellow]  No GB/IRE fixtures today.[/yellow]")
        return []
    day = pd.Timestamp(cards[0]["date"])
    meetings = {}
    for c in cards:
        meetings.setdefault(c["course"], []).append(c)
    m = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False,
              title=f"Fixtures  ·  {day:%A %d %B %Y}", title_style="bold cyan")
    for col, kw in [("Course", {}), ("Region", {}), ("Type", {}), ("Going", {"max_width": 28}),
                    ("Surface", {}), ("Races", {"justify": "right"}), ("First", {}), ("Last", {})]:
        m.add_column(col, **kw)
    for course, cs in sorted(meetings.items(), key=lambda kv: kv[1][0].get("off_dt", "")):
        types = sorted({c.get("type") or "" for c in cs})
        m.add_row(Text(course, style="bold"), cs[0].get("region", ""), "/".join(t for t in types if t),
                  cs[0].get("going_detailed") or cs[0].get("going", ""), cs[0].get("surface", ""),
                  str(len(cs)), fmt_time(cs[0]), fmt_time(cs[-1]))
    console.print(m)

    order = sorted(cards, key=lambda c: c.get("off_dt", ""))
    t = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False)
    for col, kw in [("#", {"justify": "right", "style": "dim"}), ("Time", {}), ("Course", {"no_wrap": True}),
                    ("Race", {"max_width": 46, "no_wrap": True}), ("Class", {}), ("Type", {}),
                    ("Dist", {}), ("Rns", {"justify": "right"}), ("Prize", {"justify": "right"})]:
        t.add_column(col, **kw)
    for i, c in enumerate(order, 1):
        name = Text(c.get("race_name", ""))
        if c.get("big_race"):
            name.stylize("bold")
        if c.get("is_abandoned"):
            name = Text("ABANDONED  ", style="bold red") + name
        t.add_row(str(i), fmt_time(c), c.get("course", ""), name, (c.get("race_class") or "").replace("Class ", "C"),
                  c.get("type", ""), c.get("distance_round") or c.get("distance", ""),
                  str(len(c.get("runners") or [])), c.get("prize", ""))
    console.print(t)
    return order


def _st_lb(lbs) -> str:
    try:
        lbs = int(lbs)
        return f"{lbs // 14}-{lbs % 14}"
    except (TypeError, ValueError):
        return ""


def fixture_race_view(card: dict, market_price) -> None:
    info = [card.get("race_class"), card.get("pattern"), card.get("type"), card.get("distance"),
            card.get("going_detailed") or card.get("going"), card.get("surface"),
            f"{len(card.get('runners') or [])} runners", card.get("prize")]
    extra = [x for x in [card.get("age_band"), card.get("rating_band") and f"rated {card['rating_band']}",
                         card.get("sex_restriction"), card.get("weather")] if x]
    title = Text()
    title.append(f"{fmt_time(card)}  ", style="bold cyan")
    title.append(card.get("course", ""), style="bold white")
    title.append(f"   {pd.Timestamp(card['date']):%a %d %b %Y}", style="dim")
    lines = [title, Text(card.get("race_name", ""), style="italic"),
             Text(" · ".join(x for x in info if x), style="dim")]
    if extra:
        lines.append(Text(" · ".join(extra), style="dim"))
    if card.get("rail_movements"):
        lines.append(Text(f"Rails: {card['rail_movements']}", style="dim"))
    if card.get("stalls"):
        lines.append(Text(f"Stalls: {card['stalls']}", style="dim"))
    console.print()
    console.print(Panel(Group(*lines), box=box.ROUNDED, border_style="cyan", padding=(0, 1)))

    flat = (card.get("type") or "").lower() == "flat"
    t = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False)
    t.add_column("No", justify="right")
    if flat:
        t.add_column("Dr", justify="right")
    for col, kw in [("Horse", {"no_wrap": True}), ("Age", {"justify": "right"}), ("Wgt", {"justify": "right"}),
                    ("OR", {"justify": "right"}), ("Form", {}), ("Last", {"justify": "right"}),
                    ("Jockey", {"no_wrap": True, "max_width": 20}), ("Trainer", {"no_wrap": True, "max_width": 20}),
                    ("Gear", {}), ("Odds", {"justify": "right"})]:
        t.add_column(col, **kw)

    def sort_key(r):
        try:
            return int(r.get("number") or 99)
        except ValueError:
            return 99
    for r in sorted(card.get("runners") or [], key=sort_key):
        dec, frac = market_price(r.get("odds"))
        last = r.get("last_run")
        row = [r.get("number", "")]
        if flat:
            row.append(r.get("draw", ""))
        row += [Text(r.get("horse", ""), style="bold"), r.get("age", ""), _st_lb(r.get("lbs")),
                r.get("ofr") or "–", r.get("form") or "–", f"{last}d" if last else "–",
                r.get("jockey", ""), r.get("trainer", ""), r.get("headgear") or "", frac or "–"]
        t.add_row(*row)
    console.print(t)
    console.print("  [dim]Wgt st-lb · OR official rating · Last = days since last run · Odds = median bookmaker price[/dim]")


# ─── performance report ─────────────────────────────────────────────────────

def report(sel: pd.DataFrame, fav: pd.DataFrame, title: str, sel2: pd.DataFrame | None = None):
    """sel/fav: one row per race with columns top3, won, tote_ret, n_paid, bsp, band, playable."""
    def stats(s):
        paid = s[s.n_paid >= 2]
        bsp = s[s.bsp > 1]
        return dict(n=len(s), top3=s.top3.mean(), win=s.won.mean(),
                    place_roi=paid.tote_ret.mean() if len(paid) else np.nan,
                    win_roi=((bsp.won * (bsp.bsp - 1) * 0.98) - (1 - bsp.won)).mean() if len(bsp) else np.nan)

    def row(label, s, style=""):
        st = stats(s)
        return [Text(label, style=style), f"{st['n']:,}", f"{st['top3']:.1%}", f"{st['win']:.1%}",
                pct(st["place_roi"], signed=True), pct(st["win_roi"], signed=True)]

    t = Table(box=box.SIMPLE_HEAD, header_style="bold", title=title, title_style="bold cyan")
    for c in [f"{SEL1} Top-3 pick", "Races", "Top 3", "Won", "Tote place ROI", "BSP win ROI*"]:
        t.add_column(c, justify="right" if c not in (f"{SEL1} Top-3 pick",) else "left")
    t.add_row(*row("All", sel, "bold"))
    t.add_row(*row("Playable only (not AVOID/SKIP)", sel[sel.playable], "bold"))
    t.add_row(*row("Favourite (for comparison)", fav, "dim"))
    t.add_section()
    for _, stars, label, style in BANDS:
        s = sel[sel.band == label]
        if len(s):
            t.add_row(*row(f"{stars} {label}", s, style))
    s = sel[sel.band == "SKIP"]
    if len(s):
        t.add_row(*row("–   SKIP (≤4 runners)", s, "dim"))
    t.add_section()
    for code in ["flat", "jumps", "bumper"]:
        s = sel[sel.code == code]
        if len(s):
            t.add_row(*row({"bumper": "NH Flat (bumpers)"}.get(code, code.title()), s))
    for h, lab in [(False, "Non-handicaps"), (True, "Handicaps")]:
        t.add_row(*row(lab, sel[sel.handicap == h]))
    console.print(t)

    if sel2 is not None and len(sel2):
        sel2 = sel2.assign(hit=sel2.pos_num <= sel2.n_wide)
        t2 = Table(box=box.SIMPLE_HEAD, header_style="bold")
        for c in [f"{SEL2} Top-finisher pick", "Races", "Hit", "Model said", "Top 3", "Won"]:
            t2.add_column(c, justify="left" if c.startswith(SEL2) else "right")

        def row2(label, s, style=""):
            return [Text(label, style=style), f"{len(s):,}", f"{s.hit.mean():.1%}", f"{s.p_wide.mean():.1%}",
                    f"{s.top3.mean():.1%}", f"{s.won.mean():.1%}"]
        t2.add_row(*row2("All", sel2, "bold"))
        t2.add_section()
        for n in sorted(sel2.n_wide.unique(), reverse=True):
            s = sel2[sel2.n_wide == n]
            lab = f"Top {n}  ({'10+ runners' if n == 7 else f'{n + 3} runners'})"
            t2.add_row(*row2(lab, s))
        t2.add_section()
        for lo, hi in [(0.9, 1.01), (0.8, 0.9), (0.7, 0.8), (0, 0.7)]:
            s = sel2[(sel2.p_wide >= lo) & (sel2.p_wide < hi)]
            if len(s):
                t2.add_row(*row2(f"Edge {lo:.0%}+" if lo else "Edge under 70%", s))
        console.print(t2)
    console.print("  [dim]Tote place ROI = return on £1 place bet at the tote dividend (races with 2+ places paid). "
                  "*BSP win ROI after 2% commission is optimistic: selections use the final SP, which is only "
                  "known at the off. Model said = average predicted chance, to check calibration.[/dim]")
