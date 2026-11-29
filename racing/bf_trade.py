"""Betfair Exchange helpers for the bot: market lookup, live books, funds, orders, settlement."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from . import betfair

# Betfair price ladder: (up to this price, tick size)
_LADDER = [(2, 0.01), (3, 0.02), (4, 0.05), (6, 0.1), (10, 0.2), (20, 0.5), (30, 1), (50, 2), (100, 5), (1000, 10)]


def ticks_between(lo: float, hi: float) -> int:
    """Number of ladder ticks from lo up to hi."""
    if not lo or not hi or hi <= lo:
        return 0
    n, p = 0, lo
    while p < hi - 1e-9 and n < 1000:
        step = next(t for top, t in _LADDER if p < top - 1e-9)
        p = round(p + step, 2)
        n += 1
    return n


def client():
    c = betfair.client()
    if c is None:
        raise RuntimeError(f"Betfair login failed: {betfair.last_error}")
    return c


def day_markets() -> list[dict]:
    """Today's GB/IE WIN and PLACE markets still to run:
    [{market_id, type (WIN/PLACE), off (UTC 'YYYY-MM-DDTHH:MM'), venue, runners{norm: sel}}]."""
    from betfairlightweight import filters
    now = datetime.now(timezone.utc)
    out = []
    for mtype in ("WIN", "PLACE"):  # one call per type keeps the request weight at zero
        mf = filters.market_filter(event_type_ids=["7"], market_countries=["GB", "IE"], market_type_codes=[mtype],
                                   market_start_time={"from": (now - timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                                      "to": now.replace(hour=23, minute=59).strftime("%Y-%m-%dT%H:%M:%SZ")})
        cats = client().betting.list_market_catalogue(filter=mf, max_results=500,
                                                      market_projection=["MARKET_START_TIME", "RUNNER_DESCRIPTION", "EVENT"])
        out += [dict(market_id=m.market_id, type=mtype, off=m.market_start_time.strftime("%Y-%m-%dT%H:%M"),
                     venue=m.event.venue if m.event else "",
                     runners={betfair.norm(r.runner_name): r.selection_id for r in m.runners}) for m in cats]
    return out


def match_market(card: dict, markets: list[dict], mtype: str = "WIN") -> dict | None:
    """Card -> Betfair WIN (or PLACE) market by off time and runner names."""
    try:
        off = datetime.fromisoformat(card["off_dt"]).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M")
    except (KeyError, TypeError, ValueError):
        return None
    names = {betfair.norm(r.get("horse")) for r in card.get("runners") or []}
    best = max((m for m in markets if m["off"] == off and m.get("type", "WIN") == mtype), key=lambda m: len(names & set(m["runners"])), default=None)
    return best if best and len(names & set(best["runners"])) >= max(2, len(best["runners"]) // 2) else None


def books(market_ids: list[str]) -> dict[str, dict]:
    """market_id -> {status, inplay, matched, removed, winners, runners{sel: {back, back_size, lay, ltp, status}}}.
    back_size = £ available to back at the best price (the most we can bet there)."""
    from betfairlightweight import filters
    out = {}
    proj = filters.price_projection(price_data=["EX_BEST_OFFERS"],
                                    ex_best_offers_overrides=filters.ex_best_offers_overrides(best_prices_depth=1))
    for i in range(0, len(market_ids), 20):
        for b in client().betting.list_market_book(market_ids=market_ids[i:i + 20], price_projection=proj):
            runners = {}
            for r in b.runners:
                ex = r.ex
                runners[r.selection_id] = dict(
                    back=ex.available_to_back[0].price if ex and ex.available_to_back else None,
                    back_size=ex.available_to_back[0].size if ex and ex.available_to_back else None,
                    lay=ex.available_to_lay[0].price if ex and ex.available_to_lay else None,
                    ltp=r.last_price_traded, status=r.status)
            out[b.market_id] = dict(status=b.status, inplay=b.inplay, matched=b.total_matched or 0,
                                    winners=getattr(b, "number_of_winners", None),
                                    removed=sum(1 for r in b.runners if r.status == "REMOVED"), runners=runners)
    return out


def _sp(x) -> float | None:
    """Betfair SP as a float; non-runners come back as 'NaN'/'Infinity' strings."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if 1 < v < 1e6 else None


def settlements(market_ids: list[str]) -> dict[str, dict[int, dict]]:
    """Closed markets only: market_id -> {selection_id: {status: WINNER/LOSER/REMOVED/PLACED, bsp}}."""
    from betfairlightweight import filters
    out = {}
    proj = filters.price_projection(price_data=["SP_AVAILABLE", "SP_TRADED"])  # SP needs both
    for i in range(0, len(market_ids), 20):
        for b in client().betting.list_market_book(market_ids=market_ids[i:i + 20], price_projection=proj):
            if b.status != "CLOSED":
                continue
            out[b.market_id] = {}
            for r in b.runners:
                out[b.market_id][r.selection_id] = dict(
                    status=r.status, bsp=_sp(getattr(getattr(r, "sp", None), "actual_sp", None)))
    return out


def market_pl(market_id: str) -> dict | None:
    """Betfair's own settled figure for our bets in one market: {profit, commission, pl} (pl = profit - commission).
    None until Betfair has settled the market and listed it in cleared orders."""
    co = client().betting.list_cleared_orders(bet_status="SETTLED", market_ids=[market_id], group_by="MARKET")
    for o in co.orders or []:
        profit, comm = float(o.profit or 0), float(getattr(o, "commission", 0) or 0)
        return dict(profit=round(profit, 2), commission=round(comm, 2), pl=round(profit - comm, 2))
    return None


def settlement(market_id: str, selection_id: int) -> dict | None:
    """Once the market is closed: {status: WINNER/LOSER/REMOVED, bsp}. None while still open."""
    return settlements([market_id]).get(market_id, {}).get(selection_id)


def funds() -> float:
    return float(client().account.get_account_funds().available_to_bet_balance)


def account() -> dict:
    """Real Betfair wallet: {available, exposure} (exposure = money tied up in open bets, as a positive number)."""
    f = client().account.get_account_funds()
    return dict(available=float(f.available_to_bet_balance or 0), exposure=abs(float(f.exposure or 0)))


def place_back(market_id: str, selection_id: int, stake: float, price: float, ref: str) -> dict:
    """LIMIT back order that lapses at the off. -> {ok, bet_id, matched, avg_price, error}."""
    from betfairlightweight import filters
    instr = filters.place_instruction(
        order_type="LIMIT", selection_id=selection_id, side="BACK",
        limit_order=filters.limit_order(size=round(stake, 2), price=price, persistence_type="LAPSE"))
    r = client().betting.place_orders(market_id=market_id, instructions=[instr], customer_ref=ref[:32])
    rep = r.place_instruction_reports[0] if r.place_instruction_reports else None
    return dict(ok=r.status == "SUCCESS", bet_id=getattr(rep, "bet_id", None),
                matched=float(getattr(rep, "size_matched", 0) or 0),
                avg_price=float(getattr(rep, "average_price_matched", 0) or 0) or None,
                error=getattr(rep, "error_code", None) or r.error_code)


def place_sp_limit(market_id: str, selection_id: int, stake: float, min_price: float, ref: str) -> dict:
    """Betfair SP back bet that only matches if the SP is at least min_price (LIMIT_ON_CLOSE)."""
    from betfairlightweight import filters
    instr = filters.place_instruction(
        order_type="LIMIT_ON_CLOSE", selection_id=selection_id, side="BACK",
        limit_on_close_order=filters.limit_on_close_order(liability=round(stake, 2), price=min_price))
    r = client().betting.place_orders(market_id=market_id, instructions=[instr], customer_ref=ref[:32])
    rep = r.place_instruction_reports[0] if r.place_instruction_reports else None
    return dict(ok=r.status == "SUCCESS", bet_id=getattr(rep, "bet_id", None),
                error=getattr(rep, "error_code", None) or r.error_code)


def unmatched(market_id: str) -> dict[str, dict]:
    """bet_id -> {matched, remaining, avg_price} for our orders in a market."""
    res = client().betting.list_current_orders(market_ids=[market_id])
    return {o.bet_id: dict(matched=float(o.size_matched or 0), remaining=float(o.size_remaining or 0),
                           avg_price=float(o.average_price_matched or 0) or None)
            for o in res.orders}


def cancel_all(market_id: str) -> None:
    client().betting.cancel_orders(market_id=market_id)
