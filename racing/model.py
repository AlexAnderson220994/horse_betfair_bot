"""Win + top-3 models, trained walk-forward by month so every prediction is out-of-sample.

Win model:  conditional logit (softmax within each race) on market + form features.
Top-3 model: Harville finishing-order probabilities from the win model, re-calibrated
             with a logistic regression on "finished top 3" that also sees form features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .api import ROOT

PRED_CACHE = ROOT / "data" / "predictions.pkl"
WARMUP_DAYS = 90       # history needed before features are meaningful
MIN_TRAIN_DAYS = 60    # training data needed before the first predicted month


def _draw_pct(d):
    return (d.draw / d.field).where(d.code == "flat")


FEATS = {
    "log_mkt": lambda d: np.log(d.mkt_p.clip(1e-4)),
    "or_gap": lambda d: d.or__gap.fillna(-15).clip(-30, 0) * (~d.handicap),
    "or_drop": lambda d: (d.last_or - d.or_).fillna(0).clip(-10, 10) * d.handicap,
    "prev_mkt": lambda d: np.log(d.last_mkt_p.fillna(0.05).clip(1e-3)),
    "cls_drop": lambda d: (d.cls - d.last_cls).fillna(0).clip(-3, 3),
    "no_hist": lambda d: (d.n_runs == 0).astype(float),
    "last_pos_top3": lambda d: (d.last_pos <= 3).astype(float),
    "last_btn": lambda d: d.last_btn.fillna(10).clip(0, 30),
    "places3": lambda d: d.places_last3.fillna(0),
    "fresh": lambda d: d.days_since.between(8, 60).astype(float),
    "long_abs": lambda d: (d.days_since > 120).astype(float),
    "course_win": lambda d: d.course_win.astype(float),
    "dist_win": lambda d: d.dist_win.astype(float),
    "going_win": lambda d: d.going_win.astype(float),
    "high_draw": lambda d: (_draw_pct(d) > 0.67).astype(float),
    "t14_ae": lambda d: np.log(d.t14_ae.fillna(1).clip(0.2, 5)) * (d.t14_runs >= 5),
    "j14_ae": lambda d: np.log(d.j14_ae.fillna(1).clip(0.2, 5)) * (d.j14_runs >= 5),
    "t90_ae": lambda d: np.log(d.t90_ae.fillna(1).clip(0.2, 5)) * (d.t90_runs >= 20),
    "j90_sr": lambda d: d.j90_sr.fillna(0.08) * (d.j90_runs >= 20),
    "claim": lambda d: d.claim.fillna(0),
}


# Held-out tests (Aug-Nov 2026) showed adding form features to the ranking LOWERS the
# selection's top-3 strike rate (70.4% market-only vs 68.6% with all features), so the
# model ranks on the market alone; form features are shown as notes, not used to rank.
MODEL_FEATS = ["log_mkt"]


def design(d: pd.DataFrame) -> np.ndarray:
    return np.nan_to_num(np.column_stack([FEATS[f](d).astype(float).values for f in MODEL_FEATS]))


def _group_sum(g, v, n):
    return np.bincount(g, v, n)[g]


def fit_win(d: pd.DataFrame, l2=1e-3, iters=500, lr=0.5):
    X = design(d)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    g = pd.factorize(d.race_id)[0]
    n = g.max() + 1
    y = d.won.values
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        s = Xs @ w
        s -= _group_sum(g, s, n) / _group_sum(g, np.ones_like(s), n)
        e = np.exp(s)
        p = e / _group_sum(g, e, n)
        w -= lr * (Xs.T @ (p - y) / n + l2 * w)
    return dict(w=w, mu=mu, sd=sd)


def predict_win(d: pd.DataFrame, m) -> np.ndarray:
    s = ((design(d) - m["mu"]) / m["sd"]) @ m["w"]
    s = s - pd.Series(s).groupby(d.race_id.values).transform("max").values
    e = np.exp(s)
    return e / pd.Series(e).groupby(d.race_id.values).transform("sum").values


def harville(p: np.ndarray) -> np.ndarray:
    """P(finish 1st..3rd) for each runner from win probabilities -> array (n, 3)."""
    p = np.asarray(p, float)
    n = len(p)
    out = np.zeros((n, 3))
    out[:, 0] = p
    if n < 2:
        return out
    eye = np.eye(n, dtype=bool)
    rem1 = np.clip(1 - p, 1e-9, None)                       # after j wins
    p2 = p[None, :] / rem1[:, None]                          # P(i 2nd | j 1st) [j, i]
    p2[eye] = 0
    out[:, 1] = (p[:, None] * p2).sum(0)
    if n >= 3:
        rem2 = np.clip(1 - p[:, None] - p[None, :], 1e-9, None)  # [j, k]
        p3 = p[None, None, :] / rem2[:, :, None]               # [j, k, i]
        mask = eye[:, :, None] | eye[:, None, :] | eye[None, :, :]
        p3 = np.where(mask, 0, p3)
        jk = p[:, None] * p2                                   # P(j 1st, k 2nd)
        out[:, 2] = (jk[:, :, None] * p3).sum((0, 1))
    return out


def _place_X(d: pd.DataFrame, h3: np.ndarray, mu=None, sd=None):
    base = np.column_stack([
        np.log(np.clip(h3, 1e-4, 1 - 1e-4) / np.clip(1 - h3, 1e-4, None)),
        np.log(d.field.values), d.handicap.values.astype(float),
    ])
    X = np.column_stack([base, design(d)])
    if mu is None:
        mu, sd = X.mean(0), X.std(0) + 1e-9
    return (X - mu) / sd, mu, sd


def fit_place(d: pd.DataFrame, h3: np.ndarray, l2=1e-3, iters=600, lr=0.5):
    X, mu, sd = _place_X(d, h3)
    X = np.column_stack([np.ones(len(X)), X])
    y = d.top3.values
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        w -= lr * (X.T @ (p - y) / len(y) + l2 * np.r_[0, w[1:]])
    return dict(w=w, mu=mu, sd=sd)


def predict_place(d, h3, m):
    X, _, _ = _place_X(d, h3, m["mu"], m["sd"])
    X = np.column_stack([np.ones(len(X)), X])
    return 1 / (1 + np.exp(-(X @ m["w"])))


def race_h3(d: pd.DataFrame, p_win: np.ndarray) -> np.ndarray:
    out = np.zeros(len(d))
    idx = pd.Series(np.arange(len(d))).groupby(d.race_id.values).indices
    for ix in idx.values():
        out[ix] = harville(p_win[ix]).sum(1)
    return out


# ─── second selection: "top finisher" within a wider range ──────────────────

def wide_target(field: int) -> int:
    """How many places the second selection must finish within (0 = no second pick)."""
    field = int(field)
    if field >= 10:
        return 7
    if field >= 6:
        return field - 3
    return 0


def race_topn(d: pd.DataFrame, p_win: np.ndarray, sims: int = 2000) -> np.ndarray:
    """P(finish within wide_target(field)) per runner, by simulating finishing orders
    (Plackett-Luce via the Gumbel trick) from the win probabilities."""
    rng = np.random.default_rng(7)
    out = np.zeros(len(d))
    idx = pd.Series(np.arange(len(d))).groupby(d.race_id.values).indices
    fields = d.field.values
    for ix in idx.values():
        n_top = wide_target(fields[ix[0]])
        if n_top == 0 or len(ix) <= n_top:
            out[ix] = 1.0 if n_top else np.nan
            continue
        logp = np.log(np.clip(p_win[ix], 1e-9, None))
        keys = logp[None, :] + rng.gumbel(size=(sims, len(ix)))
        order_pos = keys.argsort(1)[:, ::-1].argsort(1)  # 0 = first past the post
        out[ix] = (order_pos < n_top).mean(0)
    return out


def _wide_X(d, raw, mu=None, sd=None):
    r = np.clip(raw, 1e-4, 1 - 1e-4)
    X = np.column_stack([np.log(r / (1 - r)), np.log(d.field.values),
                         d.field.map(wide_target).values / d.field.values])
    if mu is None:
        mu, sd = X.mean(0), X.std(0) + 1e-9
    return np.column_stack([np.ones(len(X)), (X - mu) / sd]), mu, sd


def fit_wide(d, raw, l2=1e-3, iters=600, lr=0.5):
    ok = ~np.isnan(raw)
    d, raw = d[ok], raw[ok]
    X, mu, sd = _wide_X(d, raw)
    y = (d.pos_num.values <= d.field.map(wide_target).values).astype(float)
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        w -= lr * (X.T @ (p - y) / len(y) + l2 * np.r_[0, w[1:]])
    return dict(w=w, mu=mu, sd=sd)


def predict_wide(d, raw, m):
    out = np.full(len(d), np.nan)
    ok = ~np.isnan(raw)
    if ok.any():
        X, _, _ = _wide_X(d[ok], raw[ok], m["mu"], m["sd"])
        out[ok] = 1 / (1 + np.exp(-(X @ m["w"])))
    return out


def add_selections(df: pd.DataFrame) -> pd.DataFrame:
    """rank (1 = top-3 selection), n_wide, and sel2 = best wide chance among the other runners."""
    df["rank"] = df.groupby("race_id").p_top3.rank(ascending=False, method="first")
    df["n_wide"] = df.field.map(wide_target)
    cand = df.p_wide.where((df["rank"] != 1) & (df.n_wide > 0))
    best = cand.groupby(df.race_id).transform("max")
    first = cand.eq(best) & cand.notna()
    df["sel2"] = first & ~first.groupby(df.race_id).cumsum().gt(1)
    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df.sp.notna() & df.mkt_p.notna()].copy()
    pos = pd.to_numeric(df.position, errors="coerce")
    df["pos_num"] = pos
    df["top3"] = (pos <= 3).astype(int)
    return df


def walk_forward(df: pd.DataFrame, verbose=True) -> pd.DataFrame:
    """Predict every month using a model trained only on races before that month."""
    df = prepare(df)
    start = df.date.min() + pd.Timedelta(days=WARMUP_DAYS)
    df = df[df.date >= start]
    clean = df.groupby("race_id").won.transform("sum") == 1
    first = (start + pd.Timedelta(days=MIN_TRAIN_DAYS)).to_period("M").to_timestamp()
    months = pd.period_range(first, df.date.max(), freq="M")
    out = []
    for m in months:
        m0, m1 = m.to_timestamp(), (m + 1).to_timestamp()
        train = df[(df.date < m0) & clean]
        test = df[(df.date >= m0) & (df.date < m1)].copy()
        if test.empty:
            continue
        wm = fit_win(train)
        train_h3 = race_h3(train, predict_win(train, wm))
        pm = fit_place(train, train_h3)
        test["p_win"] = predict_win(test, wm)
        test["p_h3"] = race_h3(test, test.p_win.values)
        test["p_top3"] = predict_place(test, test.p_h3.values, pm)
        wd = fit_wide(train, race_topn(train, predict_win(train, wm)))
        test["p_wide"] = predict_wide(test, race_topn(test, test.p_win.values), wd)
        test["model_month"] = str(m)
        out.append(test)
        if verbose:
            print(f"  {m}: trained on {train.race_id.nunique():,} races, predicted {test.race_id.nunique():,}")
    pred = pd.concat(out, ignore_index=True)
    pred = add_selections(pred)
    pred["rank"] = pred["rank"].astype(int)
    pred["mkt_rank"] = pred.groupby("race_id").mkt_p.rank(ascending=False, method="first").astype(int)
    return pred


def fit_latest(df: pd.DataFrame):
    """Models trained on all available history - for live racecards."""
    df = prepare(df)
    df = df[df.date >= df.date.min() + pd.Timedelta(days=WARMUP_DAYS)]
    df = df[df.groupby("race_id").won.transform("sum") == 1]
    wm = fit_win(df)
    pw = predict_win(df, wm)
    pm = fit_place(df, race_h3(df, pw))
    wd = fit_wide(df, race_topn(df, pw))
    return wm, pm, wd
