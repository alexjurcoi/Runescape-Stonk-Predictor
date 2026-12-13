"""
trade_check.py - does the edge hold up on REAL trade prices, and can a model
trained on trade prices do better?

Part 0 - cleaning + overpay table
  Trade prices on days that look like junk (under 1/3x or over 3x that day's
  guide price, or almost no volume) are dropped before anything is scored.
  Also writes data/overpay.csv: per item, how often buyers pay above the guide
  price, next to how often the item trades.

Part A - guide model vs real prices  (same as before, now on cleaned data)
  train.py's model, trained only on days whose answers end before the trade
  data starts, scored against what the guide price did and what the trade
  price did, on the same days and items. ma_dist_30d alone is scored the same way.

Part B - models trained ON trade prices  (short horizons only)
  The trade period is ~4.5 months, so this trains on its first part and tests
  on its last TEST_DAYS days, for 1, 5 and 10-day horizons. Three predictors,
  scored on the same test rows against the trade price:
    guide_model   Part A's model (trained on guide prices before July)
    trade_model   same 12 features, but trained to predict the trade price
    trade_model+  same, plus 2 trade features: today's gap between trade and
                  guide price, and the trade price's own 5-day momentum
    rt_model+     trade_model+'s inputs, but trained on the round-trip return
                  (what you'd actually earn) instead of the trade price change
    rt_model+s    rt_model+ plus today's buy-sell spread as an input

Scoring details:
  - Price ranges are finer than train.py's (PRICE_BINS below); ranges under
    SAFE_FROM are marked "!" because of the item-selection bias.
  - Top picks are the best 10% of each range each day, at least 3.
  - roundtrip = buy at the instant-buy price on day d+1, sell at the
    instant-sell price on day d+1+h, minus 2% tax. It only counts if the
    item really traded on both of those days.

Input : data/dataset.parquet, data/trade_hourly/  (from fetch_trade_history.py)
Output: data/overpay.csv, data/trade_check_results.csv
Run:    python trade_check.py
"""
import numpy as np
import pandas as pd

from fetch_trade_history import HOURS, RAW_DIR, price_volume_pairs
from train import FEATURES, ROOT, fit, load, rank_corr_by_day

OVERPAY_FILE = ROOT / "data" / "overpay.csv"
RESULTS_FILE = ROOT / "data" / "trade_check_results.csv"

GUIDE_HORIZONS = [5, 10, 30]   # Part A
TRADE_HORIZONS = [1, 5, 10]    # Part B: the trade period is too short for 30
TEST_DAYS = 45                 # Part B: the last 45 days of the trade period are the test set
SIGNAL = "ma_dist_30d"
MAX_FILL = 3                   # carry a trade price forward at most 3 days without trades

# junk-trade filter (Part 0)
MIN_RATIO, MAX_RATIO = 1 / 3, 3.0   # trade price must be within 1/3x..3x of the guide price
MIN_DAY_VOLUME = 2                  # trades seen in the sampled hours that day
OVERPAY_THRESHOLD = 0.05            # "overpaid" = bought more than 5% above guide
MIN_TRADES_LIST = 50                # items listed in the printout need this many trades/day

# RS3 Grand Exchange tax: 2% of the sale price, paid by the seller, since
# 9 January 2023 (runescape.wiki/w/Grand_Exchange, "Trade tariff"). No cap is
# listed; items under 50 coins and bonds are exempt, which doesn't affect 500k+ items.
SELL_TAX = 0.02

TRADE_FEATURES = FEATURES + ["gap", "trade_mom_5d"]
# + today's buy-sell gap (spread), so a model trained on round trips can see
# what each item costs to trade
SPREAD_FEATURES = TRADE_FEATURES + ["spread"]

# Finer price ranges than train.py's, to see WHERE an edge comes from. Items
# were picked for the dataset by their price on/after 2026-11-28, which is
# inside the test period, so items that fell below 500k and stayed there are
# missing. That makes dip-buying look better than it is, mostly near 500k.
# Ranges from SAFE_FROM up are far enough above 500k for this to barely matter.
PRICE_BINS = [0, 500_000, 1_000_000, 2_000_000, 5_000_000, 15_000_000,
              50_000_000, 500_000_000, np.inf]
PRICE_LABELS = ["<500k", "500k-1M", "1M-2M", "2M-5M", "5M-15M", "15M-50M",
                "50M-500M", "500M+"]
SAFE_FROM = "2M-5M"

# If build_dataset.py --all-items has been run, test on its dataset instead:
# it has every item, so there's no selection bias and no range is marked "!".
# The guide-price models still train on data/dataset.parquet's long history.
ALL_FILE = ROOT / "data" / "dataset_all.parquet"
ALL_ITEMS = False      # set in main()

# Top picks = the best TOP_FRAC of each price range each day (at least MIN_TOP
# items), instead of train.py's fixed 20, so small ranges still have a real
# "top" to compare against the rest.
TOP_FRAC = 0.10
MIN_TOP = 3

# Models trained on the trade period have ~50-100k rows instead of millions,
# so train.py's 2000-row minimum per tree leaf would stop them from learning
# much. Part B's trade-trained models use this instead.
TRADE_MIN_LEAF = 200

# Part B test periods: each is TEST_DAYS long, counted back from the end.
# 2 = the last 45 days AND the 45 before them, each trained on what came earlier.
TEST_PERIODS = 2

# Only judge picks of items that are traded enough to really buy and sell:
# average trades per day over the previous 14 days (known on the decision day).
# Training still uses every item.
MIN_TRADES_PER_DAY = 20
VOLUME_DAYS = 14
# ...and enough on EACH side: instant-buys (people selling to you now) and
# instant-sells (people buying from you now). An item bought 20 times a day
# but almost never sold into can't be exited quickly.
MIN_SIDE_TRADES = 10


def is_liquid(frame):
    """True for rows of items traded enough, in total and on both sides."""
    return ((frame["trades_per_day"] >= MIN_TRADES_PER_DAY)
            & (frame["buys_per_day"] >= MIN_SIDE_TRADES)
            & (frame["sells_per_day"] >= MIN_SIDE_TRADES))

# Part A (the guide-trained model vs real prices) is settled, so it's off by
# default; it takes a while and makes the output long.
RUN_PART_A = False
DAY = 86400


# --------------------------------------------------------------- part 0
def load_raw(guide, id_dtype):
    """The hourly snapshots from fetch_trade_history.py, with that day's guide price attached."""
    files = sorted(RAW_DIR.glob("*.parquet"))
    raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    raw["day"] = raw["snapshot_time"] // DAY
    raw["id"] = raw["id"].astype(id_dtype)
    return raw.merge(guide, on=["day", "id"], how="inner")


def clean_daily(raw):
    """
    One trade price per item per day, junk removed.

    The filter works on each hour's buy and sell price BEFORE averaging into
    days. Filtering daily averages misses junk: one 50x trade averaged with 40
    normal ones only doubles the day's price, which looks plausible.
    """
    parts = []
    for p, v in price_volume_pairs(raw.columns.drop("price")):
        parts.append(pd.DataFrame({
            "day": raw["day"], "id": raw["id"],
            # "high" = instant-buy (buyer filled a waiting sell offer, the higher price)
            # "low"  = instant-sell (seller filled a waiting buy offer, the lower price)
            "side": "buy" if "high" in p.lower() else "sell",
            "obs": pd.to_numeric(raw[p], errors="coerce"),
            "vol": pd.to_numeric(raw[v], errors="coerce") if v else np.nan,
            "guide": raw["price"],
        }))
    obs = pd.concat(parts, ignore_index=True).dropna(subset=["obs"])
    ok = (obs["obs"] / obs["guide"]).between(MIN_RATIO, MAX_RATIO)
    print(f"hourly prices: {len(obs):,}  dropped as junk (outside "
          f"{MIN_RATIO:.2f}x-{MAX_RATIO:.0f}x guide): {(~ok).sum():,} ({(~ok).mean():.2%})")
    obs = obs[ok]

    # volume-weighted daily average; plain average where no volumes exist
    obs["w"] = obs["vol"].where(obs["vol"] > 0)
    obs["pw"] = obs["obs"] * obs["w"]
    g = obs.groupby(["day", "id"])
    daily = pd.DataFrame({"pw": g["pw"].sum(min_count=1), "w": g["w"].sum(min_count=1),
                          "plain": g["obs"].mean()})
    daily["trade_price"] = (daily["pw"] / daily["w"]).fillna(daily["plain"])
    daily["trade_volume"] = daily["w"].fillna(0)

    # the same average, but for each side separately: what an impatient buyer
    # paid (buy_price) and what an impatient seller got (sell_price) that day
    s = obs.groupby(["day", "id", "side"])
    side = ((s["pw"].sum(min_count=1) / s["w"].sum(min_count=1))
              .fillna(s["obs"].mean())
              .unstack("side"))                       # columns: buy, sell
    daily["buy_price"] = side.get("buy")
    daily["sell_price"] = side.get("sell")
    # trades on each side that day: instant-buys and instant-sells
    side_vol = s["w"].sum(min_count=1).unstack("side")
    daily["buy_volume"] = side_vol.get("buy")
    daily["sell_volume"] = side_vol.get("sell")
    daily[["buy_volume", "sell_volume"]] = daily[["buy_volume", "sell_volume"]].fillna(0)

    thin = daily["trade_volume"] < MIN_DAY_VOLUME
    print(f"trade item-days: {len(daily):,}  dropped as too thin "
          f"(<{MIN_DAY_VOLUME} trades seen): {thin.sum():,} ({thin.mean():.1%})")
    keep = ["trade_price", "trade_volume", "buy_price", "sell_price", "buy_volume", "sell_volume"]
    return daily.loc[~thin, keep].reset_index()


def overpay_table(raw, names):
    """Per item: trades per day and how often (by volume) buyers paid >5% over guide."""
    pairs = dict(price_volume_pairs(raw.columns.drop("price")))
    buy_p = next(p for p in pairs if "high" in p.lower())    # instant-buy side
    buy_v = pairs[buy_p]
    all_v = [v for v in pairs.values() if v]

    raw = raw.copy()
    raw["buy_price"] = pd.to_numeric(raw[buy_p], errors="coerce")
    raw["buy_vol"] = pd.to_numeric(raw[buy_v], errors="coerce").fillna(0)
    raw["all_vol"] = raw[all_v].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
    raw["buy_gap"] = raw["buy_price"] / raw["price"] - 1
    # ignore junk-looking hours, same limits as the daily filter
    raw = raw[(raw["buy_price"] / raw["price"]).between(MIN_RATIO, MAX_RATIO) | raw["buy_price"].isna()]

    n_days = raw["day"].nunique()
    scale = 24 / len(HOURS)            # only len(HOURS) hours a day were sampled
    bought = raw[raw["buy_vol"] > 0]
    over = bought["buy_gap"] > OVERPAY_THRESHOLD
    g_all, g_buy = raw.groupby("id"), bought.groupby("id")
    table = pd.DataFrame({
        "trades_per_day": g_all["all_vol"].sum() / n_days * scale,
        "trades_overpay_freq_%": (bought["buy_vol"].where(over, 0).groupby(bought["id"]).sum()
                                  / g_buy["buy_vol"].sum() * 100),
        "overpay_median_%": g_buy["buy_gap"].median() * 100,
    })
    table.insert(0, "name", table.index.astype(str).map(names))
    table = table.sort_values("trades_overpay_freq_%", ascending=False)
    table.round(2).to_csv(OVERPAY_FILE)

    busy = table[table["trades_per_day"] >= MIN_TRADES_LIST]
    print(f"\nMost often overpaid items trading {MIN_TRADES_LIST}+ times/day "
          f"({len(busy):,} items qualify; full table in {OVERPAY_FILE.name})")
    print(busy.head(15).round(1).to_string())


# ------------------------------------------------------------ trade tables
def trade_columns(clean, guide_logp, id_dtype):
    """
    day, id, gap, trade_mom_5d, spread, trade volumes, and for every horizon h:
      trade_target_{h}d  log change of the mixed daily trade price, day d to d+h
      roundtrip_{h}d     log return you could actually get, scored
                         conservatively: buy on day d+1 at the HIGHER of that
                         day's instant-buy and instant-sell prices, sell on day
                         d+1+h at the LOWER of the two, minus SELL_TAX. It needs
                         instant-buys on the entry day (someone to buy from
                         now) and instant-sells on the exit day (someone to
                         sell to now). Taking the worse price each time means
                         one-sided or inverted data can't create profit.
    """
    days = None

    def wide_log(col, fill=True):
        nonlocal days
        w = clean.pivot(index="day", columns="id", values=col)
        if days is None:
            days = range(w.index.min(), w.index.max() + 1)
        w = w.reindex(days)
        # thinly traded items skip days; for features, fill short gaps only
        return np.log(w.ffill(limit=MAX_FILL) if fill else w)

    logp = wide_log("trade_price")
    # entry and exit prices are NOT filled: a round trip only counts if the
    # item really traded on the buy day and on the sell day, so a stale price
    # from the feature day can't stand in for the entry price
    log_buy = wide_log("buy_price", fill=False).reindex(columns=logp.columns)
    log_sell = wide_log("sell_price", fill=False).reindex(columns=logp.columns)

    # spread: log(instant-buy / instant-sell), only on days when BOTH sides
    # traded (pairing one day's buy price with another day's sell price gave
    # nonsense like -40% on fast-moving items), never below 0. The spread
    # itself is then carried forward over short gaps, like the other features.
    spread = (log_buy - log_sell).clip(lower=0).ffill(limit=MAX_FILL)

    # trades per day over the last VOLUME_DAYS days, in total and per side.
    # Days with no trades count as 0; sampled hours are scaled up to a full day.
    def per_day(col):
        v = (clean.pivot(index="day", columns="id", values=col)
                  .reindex(index=days, columns=logp.columns).fillna(0))
        return v.rolling(VOLUME_DAYS, min_periods=1).mean() * 24 / len(HOURS)

    # conservative entry and exit prices (see the docstring)
    entry = np.fmax(log_buy, log_sell).where(log_buy.notna())
    exit_ = np.fmin(log_buy, log_sell).where(log_sell.notna())

    cols = {"trade_logp": logp, "trade_mom_5d": logp - logp.shift(5), "spread": spread,
            "trades_per_day": per_day("trade_volume"),
            "buys_per_day": per_day("buy_volume"), "sells_per_day": per_day("sell_volume"),
            "log_buy": log_buy}              # that day's instant-buy price (for printouts)
    for h in sorted(set(GUIDE_HORIZONS) | set(TRADE_HORIZONS)):
        cols[f"trade_target_{h}d"] = logp.shift(-h) - logp
        # shift(-1): enter the day AFTER the prediction, so the entry price
        # isn't the same noisy number the features were calculated from
        cols[f"roundtrip_{h}d"] = (exit_.shift(-(1 + h)) + np.log(1 - SELL_TAX)
                                   - entry.shift(-1))
    out = None
    for name, t in cols.items():
        # melt turns a wide table back into rows: one per (day, id)
        long = (t.rename_axis(index="day", columns="id").reset_index()
                  .melt(id_vars="day", var_name="id", value_name=name).dropna())
        long["id"] = long["id"].astype(id_dtype)
        out = long if out is None else out.merge(long, on=["day", "id"], how="outer")
    out = out.merge(guide_logp, on=["day", "id"], how="left")
    for c in ["trades_per_day", "buys_per_day", "sells_per_day"]:
        out[c] = out[c].fillna(0)
    out["gap"] = out["trade_logp"] - out["log_price"]       # log(trade / guide)
    return out.drop(columns=["trade_logp", "log_price"])   # log_buy is kept


def top_vs_all(test):
    """
    Like train.py's top_vs_all, but the top picks are the best TOP_FRAC of each
    price range each day (at least MIN_TOP) instead of a fixed number.
    """
    rows = []
    for bucket, g in test.groupby("bucket", observed=True):
        by_day = g.groupby("day")["pred"]
        n = by_day.transform("size")                       # items that day, on every row
        k = np.maximum(MIN_TOP, np.ceil(TOP_FRAC * n))     # how many picks that day
        # rank 1 = highest prediction that day; method="first" breaks ties by order
        rank = by_day.rank(ascending=False, method="first")
        top = g[rank <= k]
        rows.append({
            "bucket": bucket,
            "rank_corr": rank_corr_by_day(g),
            "items_per_day": g.groupby("day").size().mean(),
            "top_return": top["actual"].mean(),
            "all_return": g["actual"].mean(),
        })
    return rows


def score(test, pred, actual):
    """Pooled rank correlation plus the per-range scoring above."""
    t = test.assign(pred=pred, actual=actual)
    rows = top_vs_all(t)
    rows.append({"bucket": "all", "rank_corr": rank_corr_by_day(t),
                 "top_return": np.nan, "all_return": np.nan})
    return rows


def show(res, part, predictors, outcomes):
    """
    One table per predictor: rank correlation and edge for each outcome, then
    for the round trip also the picks' own return (top%) and the market's (all%).
    """
    r = res[res["part"] == part].copy()
    r["top_%"] = r["top_return"] * 100
    r["all_%"] = r["all_return"] * 100
    wide = r.pivot_table(index=["horizon", "bucket"], columns=["predictor", "outcome"],
                         values=["rank_corr", "edge_%", "top_%", "all_%", "items_per_day"],
                         sort=False, dropna=False)
    for name in predictors:
        cols = {f"corr_{o}": wide[("rank_corr", name, o)] for o in outcomes}
        cols.update({f"edge%_{o}": wide[("edge_%", name, o)] for o in outcomes})
        cols["top%_rt"] = wide[("top_%", name, "roundtrip")]
        cols["all%_rt"] = wide[("all_%", name, "roundtrip")]
        cols["items/day"] = wide[("items_per_day", name, "roundtrip")].round(0)
        t = pd.DataFrame(cols).round(3)
        # mark the ranges exposed to the item-selection bias
        if ALL_ITEMS:
            safe = PRICE_LABELS + ["all"]                     # no selection: nothing to mark
        else:
            safe = PRICE_LABELS[PRICE_LABELS.index(SAFE_FROM):]   # "all" mixes in the biased ranges
        t.insert(0, "bias", ["" if b in safe else "!" for b in t.index.get_level_values("bucket")])
        print(f"\n{name}")
        print(t.to_string())


B_MODELS = ["guide_model", "trade_model", "trade_model+", "rt_model+", "rt_model+s"]


def show_compact(res, part):
    """Part B results, round trip only: one table per metric, one column per model."""
    r = res[(res["part"] == part) & (res["outcome"] == "roundtrip")].copy()
    if r.empty:
        return
    r["top%_rt"] = r["top_return"] * 100
    r["all%_rt"] = r["all_return"] * 100
    print(f"\n=== Part B, test period {part[1:]} (round trips) ===")
    for metric, label in [("top%_rt", "top%_rt: what the picks returned (positive = profit)"),
                          ("edge_%", "edge%_rt: picks minus random items"),
                          ("rank_corr", "corr_roundtrip")]:
        t = r.pivot_table(index=["horizon", "bucket"], columns="predictor", values=metric,
                          sort=False, dropna=False)[B_MODELS]
        if metric == "top%_rt":
            # the market and the sample size, for reference (same for every model)
            first = r[r["predictor"] == B_MODELS[0]].set_index(["horizon", "bucket"])
            t["all%_rt"] = first["all%_rt"]
            t["items/day"] = first["items_per_day"].round(0)
        if metric != "rank_corr":
            t = t.drop(index="all", level="bucket", errors="ignore")
        print(f"\n{label}")
        print(t.round(3 if metric == "rank_corr" else 2).to_string())


# --------------------------------------------------------------------- main
def main():
    global ALL_ITEMS
    ALL_ITEMS = ALL_FILE.exists()
    guide_df = load()        # long history (selected items): trains the guide-price models
    if ALL_ITEMS:
        df = load(ALL_FILE)  # every item: everything else (trade models and all tests)
        print(f"ALL-ITEMS mode: testing on {ALL_FILE.name} "
              f"({df['id'].nunique():,} items, no selection bias)")
    else:
        df = guide_df
        print("testing on dataset.parquet (selected items; ranges under "
              f"{SAFE_FROM} marked '!'). Run build_dataset.py --all-items to remove the bias.")
    # replace train.py's price ranges with the finer ones above (by that day's guide price)
    df["bucket"] = pd.cut(df["price"], bins=PRICE_BINS, labels=PRICE_LABELS, right=False)
    id_dtype = df["id"].dtype
    raw = load_raw(df[["day", "id", "price"]], id_dtype)
    start = int(raw["day"].min())
    print(f"loaded {len(df):,} dataset rows; trade data from "
          f"{pd.to_datetime(start * DAY, unit='s'):%Y-%m-%d}")

    # ---- part 0
    clean = clean_daily(raw)
    from train import item_names
    overpay_table(raw, item_names())

    tc = trade_columns(clean, df[["day", "id", "log_price"]], id_dtype)
    df = df.merge(tc, on=["day", "id"], how="left")

    results = []

    # ---- part A: guide-trained model, scored on guide vs trade
    guide_models = {}
    if RUN_PART_A:
        print("\nPart A: guide-price model, trained before the trade data starts")
    for h in GUIDE_HORIZONS if RUN_PART_A else []:
        target, ttarget, rtarget = f"target_{h}d", f"trade_target_{h}d", f"roundtrip_{h}d"
        train = guide_df[guide_df[target].notna() & (guide_df["day"] + h < start)]
        model = guide_models[h] = fit(train, target)
        # every outcome must be known, so all three are scored on identical rows
        test = df[(df["day"] >= start) & df[target].notna() & df[ttarget].notna()
                  & df[rtarget].notna()]
        print(f"  {h}d: {test['day'].nunique()} test days, {test['id'].nunique():,} items")
        preds = {"model": model.predict(test[FEATURES]), SIGNAL: test[SIGNAL]}
        for name, pred in preds.items():
            for outcome, col in [("guide", target), ("trade", ttarget), ("roundtrip", rtarget)]:
                for r in score(test, pred, np.expm1(test[col])):
                    results.append({"part": "A", "horizon": f"{h}d", "predictor": name,
                                    "outcome": outcome, **r})

    # ---- part B: models trained on trade prices, tested on TEST_PERIODS periods
    print(f"\nPart B: models trained on trade prices, {TEST_PERIODS} test periods of "
          f"{TEST_DAYS} days; picks judged only for items with {MIN_TRADES_PER_DAY}+ "
          f"trades/day ({MIN_SIDE_TRADES}+ on each side) over the previous {VOLUME_DAYS} days")
    guide_fits = {}
    for h in TRADE_HORIZONS:
        ttarget, rtarget = f"trade_target_{h}d", f"roundtrip_{h}d"
        rows = df[(df["day"] >= start) & df[ttarget].notna()]
        last = rows["day"].max()
        # the guide model is trained before the trade data starts, so it's the
        # same for every period; Part A's is reused if it ran
        gm = guide_fits[h] = guide_models.get(h) or fit(
            guide_df[guide_df[f"target_{h}d"].notna() & (guide_df["day"] + h < start)],
            f"target_{h}d")
        # oldest period first: period 1 ends where period 2 begins
        for k in range(TEST_PERIODS, 0, -1):
            period = TEST_PERIODS - k + 1
            cut = last - k * TEST_DAYS + 1
            train = rows[rows["day"] + h < cut]       # no training answer reaches the test days
            # round-trip models: their answer ends on day d+1+h, and the item
            # must have really traded on both the entry and exit days
            rt_train = rows[rows[rtarget].notna() & (rows["day"] + 1 + h < cut)]
            test = rows[(rows["day"] >= cut) & (rows["day"] < cut + TEST_DAYS)
                        & rows[rtarget].notna()]
            liquid = is_liquid(test)
            p_from = pd.to_datetime(cut * DAY, unit="s")
            print(f"  {h}d period {period} (from {p_from:%Y-%m-%d}): "
                  f"train {train['day'].nunique()} days / {len(train):,} rows "
                  f"({len(rt_train):,} round-trip), test {test['day'].nunique()} days / "
                  f"{liquid.sum():,} rows ({(~liquid).sum():,} dropped as too thinly traded)")
            test = test[liquid]

            tm = fit(train, ttarget, min_samples_leaf=TRADE_MIN_LEAF)
            tm_plus = fit(train, ttarget, features=TRADE_FEATURES,
                          min_samples_leaf=TRADE_MIN_LEAF)
            rt_plus = fit(rt_train, rtarget, features=TRADE_FEATURES,
                          min_samples_leaf=TRADE_MIN_LEAF)
            rt_plus_s = fit(rt_train, rtarget, features=SPREAD_FEATURES,
                            min_samples_leaf=TRADE_MIN_LEAF)
            preds = {"guide_model": gm.predict(test[FEATURES]),
                     "trade_model": tm.predict(test[FEATURES]),
                     "trade_model+": tm_plus.predict(test[TRADE_FEATURES]),
                     "rt_model+": rt_plus.predict(test[TRADE_FEATURES]),
                     "rt_model+s": rt_plus_s.predict(test[SPREAD_FEATURES])}
            for name, pred in preds.items():
                for outcome, col in [("trade", ttarget), ("roundtrip", rtarget)]:
                    for r in score(test, pred, np.expm1(test[col])):
                        results.append({"part": f"B{period}", "horizon": f"{h}d",
                                        "predictor": name, "outcome": outcome, **r})

    res = pd.DataFrame(results)
    res["edge_%"] = (res["top_return"] - res["all_return"]) * 100
    res.to_csv(RESULTS_FILE, index=False)

    if RUN_PART_A:
        print("\n=== Part A: guide-trained predictors ===")
        show(res, "A", ["model", SIGNAL], ["guide", "trade", "roundtrip"])
    for period in range(1, TEST_PERIODS + 1):
        show_compact(res, f"B{period}")
    print("\nguide = guide price d -> d+h | trade = mixed trade price d -> d+h | "
          "roundtrip (rt) = buy at instant-buy on d+1, sell at instant-sell on d+1+h"
          f"{f', minus {SELL_TAX:.0%} tax' if SELL_TAX else ''}")
    print(f"top picks = best {TOP_FRAC:.0%} of each price range each day (at least {MIN_TOP}); "
          "round trips only count days the item really traded on entry and exit")
    if ALL_ITEMS:
        print("all-items mode: every tradeable item is included, so no range has the selection bias")
    else:
        print(f"bias '!' = range exposed to the item-selection bias (items that fell below 500k "
              f"after the test started are missing); trust {SAFE_FROM} and up")


if __name__ == "__main__":
    main()