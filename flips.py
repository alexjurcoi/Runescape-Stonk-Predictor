"""
flips.py - today's flips: items where buying at the instant-sell price and selling
at the instant-buy price makes money after tax. No model: straight from recent trades.
Run it any time; margins change by the hour.

  1. Downloads the last 24 hours of trade prices (all items, one request per hour,
     1 second apart). Hours already downloaded are kept in data/trade_recent/, so a
     rerun only fetches the new ones.
  2. Per item: average instant-buy and instant-sell price, trades on each side,
     and the time of the last trade.
  3. Keeps items that trade on BOTH sides (a flip needs buyers and sellers) and
     whose margin beats the tax, then sorts by potential profit.

The profit assumes your offers fill: buy offer at the instant-sell price, sell offer
at the instant-buy price. They don't always, so it's a best case.

Run:  python flips.py
Needs the RS3_USER_AGENT environment variable (same as collect.py).
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

from core import DATA, MAX_RATIO, MIN_RATIO, SELL_TAX, item_info
from fetch_trade_history import PAUSE, fetch_hour, price_volume_pairs

WINDOW_HOURS = 24
MIN_SIDE_TRADES = 10       # at least this many instant-buys AND instant-sells in the window
TAX_FREE_BELOW = 50        # items selling under 50 gp pay no tax
FLIP_SHARE = 0.10          # buy at most this share of the day's trades on the thinner side
SHOW = 30                  # rows to print (all of them go in the file)
CACHE_DIR = DATA / "trade_recent"
OUT_DIR = DATA / "flips"

COLUMN_NOTES = """\
# Flips from flips.py, from the {hours} hours of trades before {when} UTC. Columns:
# id, name           item id and name
# instabuy           average instant-buy price (what impatient buyers paid); sell your offer here
# instasell          average instant-sell price (what impatient sellers took); buy your offer here
# margin             instabuy - instasell, per item
# tax                2% of the sell price (instabuy), per item; none under 50 gp
# profit             margin - tax, per item
# roi_%              profit / instasell
# buys, sells        instant-buys and instant-sells in the window (both matter: a flip needs each side)
# buy_limit          GE buy limit (per 4 hours)
# qty                suggested amount: one buy limit, at most {share:.0%} of the thinner side's trades
# gp_to_invest       qty x instasell: the gold your buy offer ties up
# potential_profit   profit x qty, if both offers fill
# last_trade_h_ago   hours since the item last traded
"""


def recent_hours(session, now):
    """The last WINDOW_HOURS complete hours of trades, using the cache where possible."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    this_hour = now // 3600 * 3600
    wanted = [this_hour - k * 3600 for k in range(WINDOW_HOURS, 0, -1)]
    frames = []
    for ts in wanted:
        path = CACHE_DIR / f"{ts}.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
            continue
        time.sleep(PAUSE)
        try:
            df = fetch_hour(session, ts)
        except Exception as e:
            print(f"  {pd.to_datetime(ts, unit='s'):%m-%d %H:00} failed ({e}); skipped")
            continue
        if not df.empty:
            df["id"] = df["id"].astype(str)
            df.to_parquet(path, index=False)
            frames.append(df)
    for old in CACHE_DIR.glob("*.parquet"):          # drop hours older than 2 windows
        if int(old.stem) < this_hour - 2 * WINDOW_HOURS * 3600:
            old.unlink()
    if not frames:
        sys.exit("no trade data came back; try again later")
    return pd.concat(frames, ignore_index=True)


def summarize(raw, now):
    """Hourly rows -> one row per item: prices, trades per side, last trade."""
    parts = []
    for p, v in price_volume_pairs(raw.columns):
        side = "buy" if "high" in p.lower() else "sell"   # high = instant-buy, low = instant-sell
        parts.append(pd.DataFrame({"id": raw["id"], "time": raw["snapshot_time"], "side": side,
                                   "price": pd.to_numeric(raw[p], errors="coerce"),
                                   "vol": pd.to_numeric(raw[v], errors="coerce")}))
    obs = pd.concat(parts, ignore_index=True).dropna(subset=["price"])
    obs = obs[obs["vol"] > 0]
    # junk filter: drop hours far from the item's typical price in this window
    typical = obs.groupby("id")["price"].transform("median")
    obs = obs[(obs["price"] / typical).between(MIN_RATIO, MAX_RATIO)]
    obs["pv"] = obs["price"] * obs["vol"]

    s = obs.groupby(["id", "side"])
    price = (s["pv"].sum() / s["vol"].sum()).unstack("side")
    vol = s["vol"].sum().unstack("side").fillna(0)
    out = pd.DataFrame({"instabuy": price.get("buy"), "instasell": price.get("sell"),
                        "buys": vol.get("buy"), "sells": vol.get("sell")})
    out["last_trade_h_ago"] = ((now - obs.groupby("id")["time"].max()) / 3600).round(1)
    return out.dropna(subset=["instabuy", "instasell"])


def flips(items):
    f = items[(items["buys"] >= MIN_SIDE_TRADES) & (items["sells"] >= MIN_SIDE_TRADES)].copy()
    f["margin"] = f["instabuy"] - f["instasell"]
    f["tax"] = np.where(f["instabuy"] >= TAX_FREE_BELOW, np.floor(f["instabuy"] * SELL_TAX), 0)
    f["profit"] = f["margin"] - f["tax"]
    f = f[f["profit"] > 0]
    f["roi_%"] = (f["profit"] / f["instasell"] * 100).round(1)
    f = f.join(item_info(), how="left")
    limit = f["buy_limit"].astype("float64").fillna(np.inf)
    thinner = f[["buys", "sells"]].min(axis=1) * 24 / WINDOW_HOURS     # per day
    f["qty"] = np.floor(np.minimum(limit, FLIP_SHARE * thinner))
    f["gp_to_invest"] = f["qty"] * f["instasell"]
    f["potential_profit"] = f["profit"] * f["qty"]
    f = f[f["qty"] >= 1].sort_values("potential_profit", ascending=False)
    for c in ["instabuy", "instasell", "margin", "profit", "gp_to_invest", "potential_profit"]:
        f[c] = f[c].round(0)
    f = f.reset_index().rename(columns={"index": "id"})
    return f[["id", "name", "instabuy", "instasell", "margin", "tax", "profit", "roi_%",
              "buys", "sells", "buy_limit", "qty", "gp_to_invest", "potential_profit",
              "last_trade_h_ago"]]


def main():
    ua = os.environ.get("RS3_USER_AGENT")
    if not ua:
        sys.exit("set the RS3_USER_AGENT environment variable first (same one collect.py uses)")
    session = requests.Session()
    session.headers.update({"User-Agent": ua})
    now = int(time.time())
    raw = recent_hours(session, now)
    f = flips(summarize(raw, now))

    when = pd.to_datetime(now, unit="s")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"flips_{when:%Y-%m-%d_%H%M}.csv"
    with open(path, "w", newline="") as out:
        out.write(COLUMN_NOTES.format(hours=WINDOW_HOURS, when=f"{when:%Y-%m-%d %H:%M}",
                                      share=FLIP_SHARE))
        f.to_csv(out, index=False)

    print(f"\n{len(f)} flips with a profit after tax, from the last {WINDOW_HOURS} hours of trades")
    print("profit = instabuy - instasell - 2% tax, per item; potential_profit = profit x qty")
    print(f"qty = one buy limit, at most {FLIP_SHARE:.0%} of the thinner side's daily trades")
    print("best case: assumes your buy offer fills at instasell and your sell offer at instabuy\n")
    show = f.head(SHOW).copy()
    for c in ["instabuy", "instasell", "margin", "tax", "profit", "gp_to_invest", "potential_profit"]:
        show[c] = show[c].map("{:,.0f}".format)
    print(show.to_string(index=False))
    print(f"\n(all of them in {path.name})")


if __name__ == "__main__":
    main()