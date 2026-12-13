"""
core.py - the shared pieces used by backtest.py and picks.py. Not run directly.

  - settings: price ranges, costs, the volume filter, top-pick size
  - loading the dataset and the hourly trade prices
  - cleaning trade prices into daily buy/sell prices
  - trade inputs and the round-trip return the model learns
  - the one model (gradient-boosted trees) and how picks are chosen
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .config import DATA, HOME as ROOT
from .download import PRICES_DIR as RAW_DIR, price_volume_pairs

DATASET_ALL = DATA / "dataset_all.parquet"      # every item, 2026 (main.py --update)
DATASET_LONG = DATA / "dataset_long.parquet"    # every item, 2019 on (main.py --update --long)
ITEMS_CSV = DATA / "items.csv"                  # names and buy limits, from collect.py
DAY = 86400

# ------------------------------------------------------------------ settings
SELL_TAX = 0.02            # RS3 GE tax: 2% of the sale price, paid by the seller
# backtest.py writes the price ranges that passed; picks.py only picks in those
APPROVED_FILE = DATA / "approved_ranges.csv"
MIN_PRICE = 100        # skip items under 100 gp: a 1 gp tick is 1%+ there, so returns are noise
PASS_PROFIT, PASS_WIN = 0.0, 60.0      # a range passes: profit % > 0 and win % >= 60
PASS_PICKS = 100                       # ... and the result rests on at least 100 picks
# your override: picks.py also picks in ranges that didn't fully pass the backtest (too few
# picks or win % under PASS_WIN), as long as they still made money (profit % > 0) and the
# model ranked items better than random (skill > 0) there. OPEN_UP_TO caps the price of
# items in those opened ranges (None = no cap). Set OPEN_RANGES = False for passed ranges only.
OPEN_RANGES = True
OPEN_UP_TO = None
# a round trip only counts if enough of the item traded on its buy day and its sell day,
# on the side you trade against (amount of items, that day alone). Without this, one
# odd trade on a thin day can fake a huge gain (or loss).
MIN_FILL_TRADES = 5
BIG_GAIN = 1.0         # backtest.py reports picks that returned over +100%, to check them
MIN_AGE_DAYS = 30      # skip items in their first 30 days: new items' prices are still settling
# how much to buy: one buy limit (per 4 hours), but never more than this share of a
# day's traded amount, since buying more than that would push the price up on you
MAX_SHARE_OF_VOLUME = 0.10
# the "big winner" line in backtest.py --diagnose (picks.py itself has no gold minimum:
# filter by expected profit and investment in the dashboard)
MIN_GP_PROFIT = 2_000_000

# two ways to do the same round trip (the model is trained separately for each):
#   instant  buy at once at the instant-buy price, sell at once at the instant-sell price:
#            you PAY the spread, but the trade always happens
#   patient  buy offer at the instant-sell price, sell offer at the instant-buy price:
#            you EARN the spread, but only if the offers fill (counted as filled when
#            the item traded on that side that day)
STRATEGIES = ["instant", "patient"]
# hold lengths (days) that backtest.py tests and picks.py makes picks for
PICK_HORIZONS = [5, 10, 15, 30]


def target(strategy, h):
    """Name of the return column for a strategy and hold length."""
    return f"{'roundtrip' if strategy == 'instant' else 'patient'}_{h}d"


PRICE_BINS = [0, 10_000, 100_000, 500_000, 1_000_000, 2_000_000, 5_000_000,
              15_000_000, 50_000_000, 500_000_000, np.inf]
PRICE_LABELS = ["<10k", "10k-100k", "100k-500k", "500k-1M", "1M-2M", "2M-5M",
                "5M-15M", "15M-50M", "50M-500M", "500M+"]

TOP_FRAC, MIN_TOP = 0.10, 3          # picks: best 10% of each price range each day, at least 3

# volume filter: only items you could really buy and sell
# enough trading to buy and sell: the amount traded per day (average over the last
# VOLUME_DAYS days) must reach the tier's minimum, with at least half of it on each side.
# Expensive items trade less, so their tier is lower.
LIQUIDITY_TIERS = [(10_000_000, 25),      # items up to 10m: 25+ a day (12+ each side)
                   (float("inf"), 10)]    # items above 10m: 10+ a day (5+ each side)
VOLUME_DAYS = 14

# trade-price cleaning
MIN_RATIO, MAX_RATIO = 1 / 3, 3.0    # an hourly price must be within 1/3x..3x of the guide price
MIN_DAY_VOLUME = 2                   # trades needed for a day's price to count
MAX_FILL = 3                         # carry a price forward at most 3 days for inputs

# the model's inputs
GUIDE_FEATURES = ["log_price", "mom_1d", "mom_5d", "mom_10d", "mom_30d",
                  "ma_dist_10d", "ma_dist_30d", "volatility_20d", "flat_20d",
                  "age_days", "log_volume_20d", "volume_trend"]
# with trade data: + gap to the guide price, trade momentum, today's buy-sell spread
TRADE_FEATURES = GUIDE_FEATURES + ["gap", "trade_mom_5d", "spread"]


# ------------------------------------------------------------------- model
def fit(train, target, features, min_samples_leaf):
    """The one model: gradient-boosted trees, learning `target` from `features`."""
    if len(train) > 2_000_000:
        train = train.sample(2_000_000, random_state=0)   # keeps training fast
    model = HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
        min_samples_leaf=min_samples_leaf, l2_regularization=1.0,
        early_stopping=False,    # its built-in check splits randomly, which would leak the future
        random_state=0)
    model.fit(train[features], train[target])
    return model


def rank_corr_by_day(frame, a="pred", b="ret"):
    """Average over days of the Spearman (rank) correlation between columns a and b."""
    return daily_rank_corr(frame, a, b).mean()


def daily_rank_corr(frame, a="pred", b="ret"):
    """
    The Spearman (rank) correlation between columns a and b, for each day.
    Ranks within each day, then correlates the ranks, for all days at once.
    Days where either column is all the same are left out.
    """
    d = frame[["day", a, b]].dropna()
    ra = d.groupby("day")[a].rank()
    rb = d.groupby("day")[b].rank()
    da = ra - ra.groupby(d["day"]).transform("mean")
    db = rb - rb.groupby(d["day"]).transform("mean")
    num = (da * db).groupby(d["day"]).sum()
    den = np.sqrt((da ** 2).groupby(d["day"]).sum() * (db ** 2).groupby(d["day"]).sum())
    return (num / den.where(den > 0)).dropna()


def top_mask(frame, score="pred"):
    """True for each day's best TOP_FRAC of every price range (at least MIN_TOP items)."""
    by = frame.groupby(["day", "bucket"], observed=True)[score]
    k = np.maximum(MIN_TOP, np.ceil(TOP_FRAC * by.transform("size")))
    return by.rank(ascending=False, method="first") <= k


def position_size(frame, buy_limits):
    """Items to buy per pick: one buy limit, at most MAX_SHARE_OF_VOLUME of a day's trades."""
    limit = frame["id"].astype(str).map(buy_limits).astype("float64").fillna(np.inf)
    return np.floor(np.minimum(limit, MAX_SHARE_OF_VOLUME * frame["trades_per_day"]))


def tradable(frame):
    """Rows you could really trade: enough trades on both sides, 100+ gp, not brand new."""
    return is_liquid(frame) & (frame["price"] >= MIN_PRICE) & (frame["age_days"] >= MIN_AGE_DAYS)


def min_trades(price):
    """The amount an item must trade per day, by its price (LIQUIDITY_TIERS)."""
    price = np.asarray(price, dtype="float64")
    need = np.full(price.shape, LIQUIDITY_TIERS[-1][1], dtype="float64")
    for top, n in reversed(LIQUIDITY_TIERS):
        need = np.where(price <= top, n, need)
    return need


def is_liquid(frame):
    need = min_trades(frame["price"])
    return ((frame["trades_per_day"] >= need)
            & (frame["buys_per_day"] >= np.floor(need / 2))
            & (frame["sells_per_day"] >= np.floor(need / 2)))


# -------------------------------------------------------------------- data
def load_dataset(path, columns=None):
    """A dataset file as rows of (day, id, ...), with guide price and price range."""
    df = pd.read_parquet(path, columns=columns).reset_index()
    df["price"] = np.exp(df["log_price"].astype("float64"))
    df["bucket"] = pd.cut(df["price"], bins=PRICE_BINS, labels=PRICE_LABELS, right=False)
    return df


TRADES_CACHE = DATA / "trades_clean.parquet"   # clean_trades' result, reused until data changes


def clean_trades(df):
    """
    Hourly trade prices -> one row per item per day: instant-buy price, instant-sell
    price, average price, and trades on each side. Junk hours (far from the guide
    price) and days with almost no trades are dropped.

    Rebuilding this reads every saved hour of trades, so the result is saved to
    TRADES_CACHE and reused by later runs until the trade files, the dataset or the
    cleaning settings change.
    """
    t0 = time.time()
    files = sorted(RAW_DIR.glob("*.parquet"))
    key = json.dumps({"files": len(files),
                      "newest": max((f.stat().st_mtime for f in files), default=0),
                      "rows": len(df), "days": [int(df["day"].min()), int(df["day"].max())],
                      "settings": [MIN_RATIO, MAX_RATIO, MIN_DAY_VOLUME]})
    key_file = TRADES_CACHE.with_suffix(".key")
    if TRADES_CACHE.exists() and key_file.exists() and key_file.read_text() == key:
        daily = pd.read_parquet(TRADES_CACHE)
        daily["id"] = daily["id"].astype(df["id"].dtype)
        print(f"trade table: loaded from cache ({time.time() - t0:.0f}s)")
        return daily
    daily = _clean_trades(df, files)
    daily.to_parquet(TRADES_CACHE, index=False)
    key_file.write_text(key)
    print(f"trade table: rebuilt from {len(files)} days of hourly trades and saved for next "
          f"time ({time.time() - t0:.0f}s)")
    return daily


def _clean_trades(df, files):
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    raw["day"] = raw["snapshot_time"] // DAY
    raw["id"] = raw["id"].astype(df["id"].dtype)
    raw = raw.merge(df[["day", "id", "price"]], on=["day", "id"], how="inner")

    parts = []
    for p, v in price_volume_pairs(raw.columns.drop("price")):
        parts.append(pd.DataFrame({
            "day": raw["day"], "id": raw["id"],
            "side": "buy" if "high" in p.lower() else "sell",   # high = instant-buy, low = instant-sell
            "obs": pd.to_numeric(raw[p], errors="coerce"),
            "vol": pd.to_numeric(raw[v], errors="coerce") if v else np.nan,
            "guide": raw["price"]}))
    obs = pd.concat(parts, ignore_index=True).dropna(subset=["obs"])
    obs = obs[(obs["obs"] / obs["guide"]).between(MIN_RATIO, MAX_RATIO)]
    obs["w"] = obs["vol"].where(obs["vol"] > 0)
    obs["pw"] = obs["obs"] * obs["w"]

    g = obs.groupby(["day", "id"])
    daily = pd.DataFrame({"trade_price": (g["pw"].sum(min_count=1) / g["w"].sum(min_count=1))
                          .fillna(g["obs"].mean()),
                          "trade_volume": g["w"].sum(min_count=1).fillna(0)})
    s = obs.groupby(["day", "id", "side"])
    price = ((s["pw"].sum(min_count=1) / s["w"].sum(min_count=1)).fillna(s["obs"].mean())
             .unstack("side"))
    vol = s["w"].sum(min_count=1).unstack("side").fillna(0)
    daily["buy_price"], daily["sell_price"] = price.get("buy"), price.get("sell")
    daily["buy_volume"], daily["sell_volume"] = vol.get("buy"), vol.get("sell")
    # for patient offers, the cautious prices: the HIGHEST hourly instant-sell price
    # (a buy offer there would have been at the top of the queue) and the LOWEST
    # hourly instant-buy price (a sell offer there would have been at the front)
    daily["sell_price_max"] = s["obs"].max().unstack("side").get("sell")
    daily["buy_price_min"] = s["obs"].min().unstack("side").get("buy")
    daily[["buy_volume", "sell_volume"]] = daily[["buy_volume", "sell_volume"]].fillna(0)
    return daily[daily["trade_volume"] >= MIN_DAY_VOLUME].reset_index()


def add_trade_columns(df, clean, horizons):
    """
    Adds to df: the trade inputs (gap, trade_mom_5d, spread), trades per day
    (total and per side), and roundtrip_{h}d for each horizon.

    roundtrip_{h}d is the return the model learns and is scored on, kept
    conservative: buy on day d+1 at the HIGHER of that day's instant-buy and
    instant-sell prices, sell on day d+1+h at the LOWER of the two, minus the
    2% tax. It needs instant-buys on the entry day and instant-sells on the
    exit day.
    """
    days = range(int(clean["day"].min()), int(clean["day"].max()) + 1)

    def wide(col, fill=False):
        w = clean.pivot(index="day", columns="id", values=col).reindex(days)
        return w.ffill(limit=MAX_FILL) if fill else w

    logp = np.log(wide("trade_price", fill=True))
    cols = logp.columns
    lb = np.log(wide("buy_price")).reindex(columns=cols)
    ls = np.log(wide("sell_price")).reindex(columns=cols)
    lb_min = np.log(wide("buy_price_min")).reindex(columns=cols)
    ls_max = np.log(wide("sell_price_max")).reindex(columns=cols)

    def per_day(col):
        v = wide(col).reindex(columns=cols).fillna(0)
        return v.rolling(VOLUME_DAYS, min_periods=1).mean()      # hourly data: 24 hours a day

    tables = {
        "trade_logp": logp,
        "trade_mom_5d": logp - logp.shift(5),
        # same-day buy vs sell only, never below 0
        "spread": (lb - ls).clip(lower=0).ffill(limit=MAX_FILL),
        # that day's average instant-buy and instant-sell prices (for the picks' prices)
        "instabuy_today": np.exp(lb).ffill(limit=MAX_FILL),
        "instasell_today": np.exp(ls).ffill(limit=MAX_FILL),
        "trades_per_day": per_day("trade_volume"),
        "buys_per_day": per_day("buy_volume"),
        "sells_per_day": per_day("sell_volume"),
    }
    entry = np.fmax(lb, ls).where(lb.notna())
    exit_ = np.fmin(lb, ls).where(ls.notna())
    bought = wide("buy_volume").reindex(columns=cols).fillna(0)     # instant-buys that day
    sold = wide("sell_volume").reindex(columns=cols).fillna(0)      # instant-sells that day
    for h in horizons:
        # instant: buy at once on d+1 (against instant-buys), sell at once on d+1+h
        # (against instant-sells)
        rt = exit_.shift(-(1 + h)) + np.log(1 - SELL_TAX) - entry.shift(-1)
        day_in, day_out = bought.shift(-1), sold.shift(-(1 + h))
        tables[target("instant", h)] = rt.where((day_in >= MIN_FILL_TRADES)
                                                & (day_out >= MIN_FILL_TRADES))
        tables[target("instant", h) + "_in"], tables[target("instant", h) + "_out"] = day_in, day_out
        # patient: buy offer on d+1 at that day's highest hourly instant-sell price
        # (filled by that day's instant-sells), sell offer on d+1+h at that day's lowest
        # hourly instant-buy price (filled by that day's instant-buys)
        rt = lb_min.shift(-(1 + h)) + np.log(1 - SELL_TAX) - ls_max.shift(-1)
        day_in, day_out = sold.shift(-1), bought.shift(-(1 + h))
        tables[target("patient", h)] = rt.where((day_in >= MIN_FILL_TRADES)
                                                & (day_out >= MIN_FILL_TRADES))
        tables[target("patient", h) + "_in"], tables[target("patient", h) + "_out"] = day_in, day_out

    # look each row's value up by position (row = its day, column = its item)
    rows = (df["day"] - days.start).to_numpy()
    colpos = cols.get_indexer(df["id"])
    ok = (rows >= 0) & (rows < len(days)) & (colpos >= 0)
    for name, t in tables.items():
        arr, vals = t.to_numpy(), np.full(len(df), np.nan)
        vals[ok] = arr[rows[ok], colpos[ok]]
        df[name] = vals
    df["gap"] = df["trade_logp"] - df["log_price"]          # log(trade / guide)
    for c in ["trades_per_day", "buys_per_day", "sells_per_day"]:
        df[c] = df[c].fillna(0)
    return df.drop(columns=["trade_logp"])


def item_spreads(df, clean):
    """
    Each item's typical round-trip cost before tax: the median same-day
    log(instant-buy / instant-sell). Items with under 10 such days get their
    price range's median.
    """
    c = clean.dropna(subset=["buy_price", "sell_price"])
    c = c.assign(spread=np.log(c["buy_price"] / c["sell_price"]).clip(lower=0))
    stats = c.groupby("id")["spread"].agg(["median", "count"])
    own = stats.loc[stats["count"] >= 10, "median"]
    item_bucket = pd.cut(df.groupby("id")["price"].median(), bins=PRICE_BINS,
                         labels=PRICE_LABELS, right=False)
    by_bucket = own.groupby(item_bucket.reindex(own.index), observed=True).median()
    fallback = item_bucket.map(by_bucket).astype("float64")
    return own.reindex(item_bucket.index).fillna(fallback)


def item_info():
    """id -> name and GE buy limit, from items.csv (empty if it's missing)."""
    if not ITEMS_CSV.exists():
        return pd.DataFrame(columns=["name", "buy_limit"], index=pd.Index([], dtype=str))
    items = pd.read_csv(ITEMS_CSV, usecols=lambda c: c in ("id", "name", "limit"))
    items = items.rename(columns={"limit": "buy_limit"})
    return items.set_index(items["id"].astype(str)).drop(columns="id")


def as_date(day):
    return pd.to_datetime(int(day) * DAY, unit="s").strftime("%Y-%m-%d")


def to_day(date):
    """'YYYY-MM-DD' -> days since 1970."""
    return (pd.Timestamp(date) - pd.Timestamp("1970-01-01")) // pd.Timedelta(days=1)
