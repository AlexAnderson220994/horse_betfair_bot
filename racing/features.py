"""Build a per-runner table of PRE-RACE features from chronological results.

Every feature for a race is computed only from races that happened before it,
so the table can be backtested honestly. Note: in /results, `rpr` and `tsr` are
ratings earned IN that race - we only ever use them from a horse's PREVIOUS runs.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from .api import ROOT

RESULTS_DIR = ROOT / "data" / "results"


def num(v):
    if v is None:
        return np.nan
    s = str(v).strip().replace("f", "")
    if s in ("", "-", "–", "None"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def place_terms(field: int, handicap: bool) -> int:
    """UK each-way place count."""
    if field <= 4:
        return 1
    if field <= 7:
        return 2
    if handicap and field >= 16:
        return 4
    return 3


def race_code(r: dict) -> str:
    t = (r.get("type") or "").lower()
    if "nh" in t or "bumper" in t:
        return "bumper"
    if "flat" in t:
        return "flat"
    return "jumps"


def form_string(hist: list[dict], n: int = 6) -> str:
    """Recent finishing positions oldest->newest, e.g. '2131P4' (0 = 10th or worse)."""
    out = []
    for x in hist[-n:]:
        raw = x["pos_raw"].upper()
        if raw.isdigit():
            out.append(raw if int(raw) <= 9 else "0")
        else:
            out.append(raw[:1] or "-")
    return "".join(out)


def load_results() -> list[dict]:
    races = []
    for f in sorted(RESULTS_DIR.glob("*.json")):
        races.extend(json.loads(f.read_text()))
    races.sort(key=lambda r: (r.get("off_dt") or r.get("date") or ""))
    return races


class Rolling:
    """Per-key record of (date, won, placed, implied_prob) for trainer/jockey form."""

    def __init__(self):
        self.d = defaultdict(deque)

    def stats(self, key, date, days):
        q = self.d.get(key)
        if not q:
            return 0, 0, 0.0
        cutoff = date - np.timedelta64(days, "D")
        runs = wins = 0
        exp = 0.0
        for dt, w, p, ip in reversed(q):
            if dt < cutoff:
                break
            runs += 1
            wins += w
            exp += ip
        return runs, wins, exp

    def add(self, key, date, won, placed, ip):
        q = self.d[key]
        q.append((date, won, placed, ip))
        while q and q[0][0] < date - np.timedelta64(400, "D"):
            q.popleft()


class FeatureBuilder:
    """Rolls through races chronologically. race_frame() gives PRE-race features for a race
    (a result or a live card); update() then folds that race's result into the history."""

    def __init__(self):
        self.horse_hist = defaultdict(list)  # horse_id -> list of dicts of past runs
        self.trainer, self.jockey = Rolling(), Rolling()

    @staticmethod
    def _race_info(race):
        runners = race.get("runners") or []
        field = len(runners)
        handicap = "handicap" in (race.get("race_name") or "").lower()
        sp = np.array([num(r.get("sp_dec")) for r in runners])
        ip_raw = np.where(sp > 1, 1 / sp, np.nan)
        overround = np.nansum(ip_raw)
        return dict(
            date=np.datetime64(race["date"]), runners=runners, field=field, handicap=handicap,
            code=race_code(race), dist_f=num(race.get("dist_f")),
            klass=num(re.sub(r"\D", "", race.get("class") or "") or None),
            going=(race.get("going") or "").lower(), n_places=place_terms(field, handicap),
            sp=sp, ip=ip_raw / overround if overround > 0 else ip_raw,  # normalised market prob
        )

    def race_frame(self, race: dict) -> pd.DataFrame:
        R = self._race_info(race)
        date, code, dist_f, going, sp, ip = R["date"], R["code"], R["dist_f"], R["going"], R["sp"], R["ip"]
        trainer, jockey = self.trainer, self.jockey
        race_rows = []
        for i, r in enumerate(R["runners"]):
            hid = r.get("horse_id")
            hist = self.horse_hist.get(hid, [])
            last = hist[-1] if hist else None
            last3 = hist[-3:]
            pos = r.get("position") or ""
            won = int(pos == "1")
            posn = num(pos)
            placed = int(not np.isnan(posn) and posn <= R["n_places"])

            def best(key, h=last3):
                vals = [x[key] for x in h if not np.isnan(x[key])]
                return max(vals) if vals else np.nan

            t_runs, t_wins, t_exp = trainer.stats(r.get("trainer_id"), date, 14)
            t_runs90, t_wins90, t_exp90 = trainer.stats(r.get("trainer_id"), date, 90)
            j_runs, j_wins, j_exp = jockey.stats(r.get("jockey_id"), date, 14)
            j_runs90, j_wins90, j_exp90 = jockey.stats(r.get("jockey_id"), date, 90)

            race_rows.append(dict(
                race_id=race["race_id"], date=race["date"], off=race.get("off"),
                course=race.get("course"), race_name=race.get("race_name"),
                code=code, handicap=R["handicap"], field=R["field"], n_places=R["n_places"],
                dist_f=dist_f, cls=R["klass"], going=going, pattern=race.get("pattern") or "",
                horse=r.get("horse"), horse_id=hid,
                trainer=r.get("trainer"), jockey=r.get("jockey"),
                position=pos, won=won, placed=placed,
                sp=sp[i], bsp=num(r.get("bsp")), mkt_p=ip[i],
                age=num(r.get("age")), lbs=num(r.get("weight_lbs")),
                claim=num(r.get("jockey_claim_lbs")) or 0.0, draw=num(r.get("draw")),
                or_=num(r.get("or")), headgear=bool(r.get("headgear")),
                # horse history (prior runs only)
                n_runs=len(hist),
                form=form_string(hist),
                days_since=(date - last["date"]).astype(int) if last else np.nan,
                last_pos=last["pos"] if last else np.nan,
                last_btn=last["btn"] if last else np.nan,
                last_won=last["won"] if last else np.nan,
                wins_last6=sum(x["won"] for x in hist[-6:]) if hist else np.nan,
                places_last3=sum(x["placed"] for x in last3) if hist else np.nan,
                best_rpr3=best("rpr"), last_rpr=last["rpr"] if last else np.nan,
                best_tsr3=best("tsr"), last_tsr=last["tsr"] if last else np.nan,
                # OR from the last run under the same code (flat and jumps ratings differ)
                last_or=next((x["or"] for x in reversed(hist) if x["code"] == code), np.nan),
                last_cls=last["cls"] if last else np.nan,
                last_dist=last["dist_f"] if last else np.nan,
                last_mkt_p=last["mkt_p"] if last else np.nan,
                course_win=int(any(x["won"] and x["course"] == race.get("course") for x in hist)),
                dist_win=int(any(x["won"] and abs(x["dist_f"] - dist_f) <= 1 for x in hist)),
                going_win=int(any(x["won"] and x["going"] == going for x in hist)),
                code_runs=sum(1 for x in hist if x["code"] == code),
                # connections (prior runs only)
                t14_runs=t_runs, t14_wins=t_wins, t14_ae=(t_wins / t_exp) if t_exp > 0 else np.nan,
                t90_runs=t_runs90, t90_sr=(t_wins90 / t_runs90) if t_runs90 else np.nan,
                t90_ae=(t_wins90 / t_exp90) if t_exp90 > 0 else np.nan,
                j14_runs=j_runs, j14_wins=j_wins, j14_ae=(j_wins / j_exp) if j_exp > 0 else np.nan,
                j90_runs=j_runs90, j90_sr=(j_wins90 / j_runs90) if j_runs90 else np.nan,
                j90_ae=(j_wins90 / j_exp90) if j_exp90 > 0 else np.nan,
            ))

        # in-race relative features
        df = pd.DataFrame(race_rows)
        for col in ["best_rpr3", "best_tsr3", "or_", "last_rpr", "mkt_p", "lbs"]:
            df[f"{col}_rank"] = df[col].rank(ascending=col == "lbs", method="min")
            df[f"{col}_gap"] = df[col] - df[col].max()
        return df

    def update(self, race: dict):
        """Fold a finished race into horse / trainer / jockey history."""
        R = self._race_info(race)
        date, ip = R["date"], R["ip"]
        for i, r in enumerate(R["runners"]):
            posn = num(r.get("position"))
            won = int(r.get("position") == "1")
            placed = int(not np.isnan(posn) and posn <= R["n_places"])
            self.horse_hist[r.get("horse_id")].append(dict(
                date=date, pos=posn, pos_raw=str(r.get("position") or ""), won=won, placed=placed,
                btn=num(r.get("ovr_btn")), rpr=num(r.get("rpr")), tsr=num(r.get("tsr")),
                **{"or": num(r.get("or"))}, cls=R["klass"], dist_f=R["dist_f"], going=R["going"],
                course=race.get("course"), code=R["code"], mkt_p=ip[i],
            ))
            p = ip[i] if not np.isnan(ip[i]) else 0.0
            self.trainer.add(r.get("trainer_id"), date, won, placed, p)
            self.jockey.add(r.get("jockey_id"), date, won, placed, p)


def build(races: list[dict] | None = None, return_builder: bool = False):
    races = races if races is not None else load_results()
    fb = FeatureBuilder()
    rows = []
    for race in races:
        if len(race.get("runners") or []) < 2:
            continue
        rows.append(fb.race_frame(race))
        fb.update(race)
    out = pd.concat(rows, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    return (out, fb) if return_builder else out
