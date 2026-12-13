"""
backtest.py - how would the model's picks have done in the past?

One model, three holding periods, two numbers each:

  10-day holds   tested on REAL trade prices (the last 90 days of trade data).
                 Retrained every 7 days on everything before. Two versions, each
                 with its own model:
                   instant  buy and sell at once: you pay the buy-sell spread
                   patient  buy offer at the instant-sell price, sell offer at the
                            instant-buy price: you earn the spread, if they fill
  90/180-day     tested on GUIDE prices over the last 4 years (trade prices
  holds          don't go back that far). Entry is 7 days after the signal and
                 each hold pays the item's typical buy-sell gap + 2% tax.
                 Holds that cross the July 2026 GE change, or start within 60 days
                 after it, are left out: that change made many guide prices jump
                 at once, which would look like profit you couldn't really have made.

Glitch guards: items under 100 gp or in their first 30 days are skipped, and a
10-day round trip only counts if at least MIN_FILL_TRADES of the item traded on
its buy day and its sell day (on the side you trade against).

  Profit %   the average return of the model's picks (best 10% of each price
             range each day) per trade, after all costs. Positive = gold made.
  Win %      the share of weeks (10-day) or months (90/180-day) in which the
             picks made money on average.

Prints only the results and the approved ranges. Everything else (market
returns, items per day, every pick) is saved to data/backtest_details.csv and
data/backtest_picks.parquet.

Run:  python main.py --backtest          10-day tests only (all that picks.py uses)
      python main.py --backtest --long   also the 90/180-day tests (needs
                                  data/dataset_long.parquet, from update.py --long)
      python main.py --backtest --diagnose   also: with hindsight, the items that really made
                                  2m+ in 10 days, and which step of picks.py removed them
"""
import sys
import time

import numpy as np
import pandas as pd

from .core import (APPROVED_FILE, DATA, DATASET_ALL, DATASET_LONG, GUIDE_FEATURES, BIG_GAIN, MIN_FILL_TRADES,
                  MIN_AGE_DAYS, MIN_GP_PROFIT, MIN_PRICE, OPEN_RANGES, OPEN_UP_TO, PRICE_BINS, is_liquid, position_size, PASS_PICKS, PASS_PROFIT, PASS_WIN, PRICE_LABELS,
                  SELL_TAX, STRATEGIES, TRADE_FEATURES, add_trade_columns, as_date,
                  clean_trades, fit, item_info, item_spreads, load_dataset, rank_corr_by_day,
                  target, to_day, top_mask, tradable, PICK_HORIZONS, daily_rank_corr)

SHORT_H = 10               # the hold length --diagnose looks at
SHORT_TEST_DAYS = 90       # test on the last 90 days (less for long holds: see MIN_TRAIN_DAYS)
MIN_TRAIN_DAYS = 30        # each test needs at least this many days of finished trades to learn from
RETRAIN_EVERY = 7
LONG_HORIZONS = [90, 180]
LONG_TEST_YEARS = 4
ENTRY_DELAY = 7
GE_CHANGE_DAY = to_day("2026-07-27")
GE_SETTLE_DAYS = 60        # long holds starting this soon after the change are left out too
DETAILS_FILE = DATA / "backtest_details.csv"
PICKS_FILE = DATA / "backtest_picks.parquet"   # every backtest pick, for checking
PICKS_LOG = []
TIMES = {}                 # step -> seconds, printed at the end
TEST_SPAN = {}             # hold days -> (first, last) test day
ALL_TESTED = {}            # (hold days, strategy) -> every short-test row with its prediction (for --diagnose)
DIAG_FILE = DATA / "diagnose_winners.csv"
DIAG_TOP_N = 20            # the "rank by expected gold" check keeps this many per day


def skill_ci(frame):
    """Skill and a rough 95% range for it, from the weekly averages of the daily skill."""
    daily = daily_rank_corr(frame)
    if daily.empty:
        return np.nan, np.nan, np.nan
    weekly = daily.groupby(daily.index // 7).mean()
    half = 1.96 * weekly.std() / np.sqrt(len(weekly)) if len(weekly) > 1 else np.nan
    return daily.mean(), daily.mean() - half, daily.mean() + half


def summarize(t, label, unit, block_days, hold_days=None, strategy=None):
    """Profit %, win %, and details per price range, from predictions `t` (pred, ret)."""
    t = t.copy()
    # a pick = in the top 10% of its price range that day AND expected to make money
    t["top"] = top_mask(t) & (t["pred"] > 0)
    t["block"] = (t["day"] - t["day"].min()) // block_days
    picks = t[t["top"]]
    keep = [c for c in ["day", "id", "bucket", "price", "pred", "ret", "trades_in", "trades_out"]
            if c in picks]
    PICKS_LOG.append(picks[keep].assign(horizon=label))
    rows = []
    for b in PRICE_LABELS:
        p, a = picks[picks["bucket"] == b], t[t["bucket"] == b]
        if p.empty:
            continue
        by_block = p.groupby("block")["ret"].mean()
        skill, lo, hi = skill_ci(a)
        rows.append({
            "horizon": label, "unit": unit, "bucket": b,
            "hold_days": hold_days, "strategy": strategy,
            "skill_lo": lo, "skill_hi": hi,
            "profit_%": p["ret"].mean() * 100,
            "win_%": (by_block > 0).mean() * 100,
            "market_%": a["ret"].mean() * 100,
            "rank_corr": skill,
            "items_per_day": a.groupby("day").size().mean(),
            "periods": len(by_block),
            "picks": len(p),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------- 10-day, real prices
def short_test():
    t0 = time.time()
    df = load_dataset(DATASET_ALL)
    clean = clean_trades(df)
    df = add_trade_columns(df, clean, PICK_HORIZONS)
    TIMES["loading data"] = time.time() - t0
    results = []
    for h in PICK_HORIZONS:
        t0 = time.time()
        for strategy in STRATEGIES:
            tgt = target(strategy, h)
            rows = df[df[tgt].notna()]
            last = int(rows["day"].max())
            # the last 90 days, but leave at least MIN_TRAIN_DAYS of finished trades to learn from
            first = max(last - SHORT_TEST_DAYS + 1, int(rows["day"].min()) + MIN_TRAIN_DAYS + 1 + h)
            out = []
            for cut in range(first, last + 1, RETRAIN_EVERY):
                # a round trip from day d ends on d+1+h; train only on ones finished before cut
                train = rows[rows["day"] + 1 + h < cut]
                test = rows[(rows["day"] >= cut) & (rows["day"] < cut + RETRAIN_EVERY)]
                if train.empty or test.empty:
                    continue
                model = fit(train, tgt, TRADE_FEATURES, min_samples_leaf=200)
                # predict every row (tradable or not) so --diagnose can see what the filters removed
                out.append(test.assign(pred=model.predict(test[TRADE_FEATURES]),
                                       ret=np.expm1(test[tgt]), tradable=tradable(test),
                                       trades_in=test[tgt + "_in"], trades_out=test[tgt + "_out"]))
            if not out:
                print(f"{h}-day {strategy}: not enough trade history to test yet")
                continue
            t_all = pd.concat(out)
            ALL_TESTED[(h, strategy)] = t_all
            TEST_SPAN[h] = (first, last)
            t = t_all[t_all["tradable"]]
            results.append(summarize(t, f"{h}d {strategy}", "weeks", block_days=7,
                                     hold_days=h, strategy=strategy))
        TIMES[f"{h}-day tests"] = time.time() - t0
    return pd.concat(results), clean


# --------------------------------------------------------- 90/180-day, guide prices
def long_test(clean_all):
    if not DATASET_LONG.exists():
        print(f"{DATASET_LONG.name} not found: run update.py --long for the 90/180-day test")
        return pd.DataFrame()
    df = load_dataset(DATASET_LONG, columns=GUIDE_FEATURES)
    spread = item_spreads(df, clean_all)
    cost = df["id"].map(spread).astype("float64") - np.log(1 - SELL_TAX)

    # guide price ENTRY_DELAY days after the signal, and h days after that
    logp = df.pivot(index="day", columns="id", values="log_price").astype("float32")
    d0 = logp.index.min()
    arr = logp.reindex(range(d0, logp.index.max() + 1)).to_numpy()
    rows = (df["day"] - d0).to_numpy()
    cols = logp.columns.get_indexer(df["id"])
    del logp

    results = []
    for h in LONG_HORIZONS:
        a, b = rows + ENTRY_DELAY, rows + ENTRY_DELAY + h
        ok = b < len(arr)
        net = np.full(len(df), np.nan, dtype="float32")
        net[ok] = arr[b[ok], cols[ok]] - arr[a[ok], cols[ok]]
        df["net"] = net - cost.to_numpy()                        # log return after costs
        entry_day = df["day"] + ENTRY_DELAY
        crosses = ((entry_day < GE_CHANGE_DAY + GE_SETTLE_DAYS)
                   & (entry_day + h >= GE_CHANGE_DAY))
        known = df[df["net"].notna() & ~crosses]
        last = int(known["day"].max())
        traded = ((known["log_volume_20d"].isna() | (known["log_volume_20d"] >= np.log1p(20)))
                  & (known["price"] >= MIN_PRICE) & (known["age_days"] >= MIN_AGE_DAYS))
        out = []
        for k in range(LONG_TEST_YEARS, 0, -1):
            start = last - k * 365 + 1
            train = known[known["day"] + ENTRY_DELAY + h < start]
            test = known[(known["day"] >= start) & (known["day"] < start + 365) & traded]
            if train.empty or test.empty:
                continue
            model = fit(train, "net", GUIDE_FEATURES, min_samples_leaf=2000)
            out.append(test.assign(pred=model.predict(test[GUIDE_FEATURES]),
                                   ret=np.expm1(test["net"])))
        t = pd.concat(out)
        results.append(summarize(t, f"{h}d", "months", block_days=30, hold_days=h))
    return pd.concat(results)



# ------------------------------------------------------ --diagnose: the missed big winners
def diagnose(strategy, t_all, approved):
    """
    With hindsight: which items really made MIN_GP_PROFIT+ over a 10-day hold (sized
    the way picks.py sizes them), and which step of picks.py would have removed each.
    """
    info = item_info()
    t = t_all.copy()
    t["qty"] = position_size(t, info["buy_limit"])
    invest = t["qty"] * t["price"]
    t["actual_gp"] = invest * t["ret"]
    t["expected_gp"] = invest * np.expm1(t["pred"])

    # picks.py's steps, in order; a row's "stage" is the first step it fails
    trad = t[t["tradable"]]
    top = pd.Series(False, index=t.index)
    top[trad.index] = top_mask(trad)
    steps = [
        ("too few trades (either side)", ~is_liquid(t)),
        (f"under {MIN_PRICE} gp", t["price"] < MIN_PRICE),
        (f"new item (<{MIN_AGE_DAYS} days)", t["age_days"] < MIN_AGE_DAYS),
        ("price range not approved", ~t["bucket"].isin(approved)),
        ("not in the model's top 10%", ~top),
        ("model predicted a loss", t["pred"] <= 0),
    ]
    t["stage"] = "PICKED"
    for label, fails in reversed(steps):          # reversed, so the FIRST failing step wins
        t.loc[fails, "stage"] = label

    win = t[t["actual_gp"] >= MIN_GP_PROFIT]
    days = t["day"].nunique()
    print(f"\n{strategy}: real {MIN_GP_PROFIT / 1e6:g}m+ winners over {days} test days: "
          f"{len(win):,} item-days, {win['id'].nunique():,} different items "
          f"(about {len(win) / days:.0f} per day)")
    if win.empty:
        return
    order = [label for label, _ in steps] + ["PICKED"]
    lost = win["stage"].value_counts().reindex(order).fillna(0).astype(int)
    print("  where they were lost (first step that removed them):")
    for label, n in lost.items():
        print(f"    {label:<32} {n:>6,}  {n / len(win):>4.0%}")

    # did the model see them coming? where it ranked them among the same day's tradable
    # items in their price range (0% = top of the list, 50% = no better than random)
    trad = t[t["tradable"]].copy()
    trad["rank_pct"] = trad.groupby(["day", "bucket"])["pred"].rank(ascending=False, pct=True)
    w = trad[trad["actual_gp"] >= MIN_GP_PROFIT]
    if len(w):
        print(f"  the model's ranking of the tradable winners: middle of the pack = "
              f"{w['rank_pct'].median():.0%} from the top (random would be 50%); "
              f"{top[w.index].mean():.0%} made its top-10% list")

    # alternative: each day, the DIAG_TOP_N tradable, approved items with the most expected gold
    cand = trad[trad["bucket"].isin(approved) & (trad["pred"] > 0)]
    alt = cand.sort_values("expected_gp", ascending=False).groupby("day").head(DIAG_TOP_N)
    now = t[t["stage"] == "PICKED"]
    for label, p in [("current rules", now), (f"top {DIAG_TOP_N} by expected gold", alt)]:
        if p.empty:
            print(f"  {label:<26} no picks")
            continue
        print(f"  {label:<26} {len(p) / days:5.1f} picks/day   actual gold per pick "
              f"{p['actual_gp'].mean():>12,.0f}   per day {p['actual_gp'].sum() / days:>13,.0f}   "
              f"{(p['actual_gp'] >= MIN_GP_PROFIT).mean():.0%} were {MIN_GP_PROFIT / 1e6:g}m+ winners")

    by_range = win.groupby("bucket", observed=True).size().reindex(PRICE_LABELS).dropna()
    print("  winners by price range: " + ", ".join(f"{b} {int(n):,}" for b, n in by_range.items()))
    win.assign(strategy=strategy, name=win["id"].astype(str).map(info["name"]),
               date=win["day"].map(as_date)).sort_values("actual_gp", ascending=False)[
        ["strategy", "date", "id", "name", "bucket", "price", "qty", "actual_gp",
         "expected_gp", "stage"]].to_csv(DIAG_FILE, mode="a" if strategy != STRATEGIES[0] else "w",
                                          header=strategy == STRATEGIES[0], index=False)


def big_gains(picks):
    """The 10-day picks that returned over BIG_GAIN: real moves or odd trades?"""
    short = picks[picks["horizon"].str.startswith(f"{SHORT_H}d ")]
    big = short[short["ret"] > BIG_GAIN]
    print(f"\n=== BIG GAINS: 10-day picks that returned over +{BIG_GAIN:.0%}: "
          f"{len(big)} of {len(short):,} ===")
    print("Purpose: real moves or odd trades? Compare how much traded on their buy and sell")
    print("days with the other picks, and see how much they lift the average.")
    if big.empty:
        return
    names = item_info()["name"]
    for h, b in big.groupby("horizon", sort=False):
        rest = short[(short["horizon"] == h) & (short["ret"] <= BIG_GAIN)]
        print(f"\n{h}: {len(b)} picks, {b['id'].nunique()} different items. Amount traded on their "
              f"buy / sell day: median {b['trades_in'].median():,.0f} / {b['trades_out'].median():,.0f} "
              f"(other picks: {rest['trades_in'].median():,.0f} / {rest['trades_out'].median():,.0f})")
        print("  by price range: " + ", ".join(
            f"{k} {n}" for k, n in b["bucket"].value_counts().reindex(PRICE_LABELS).fillna(0)
            .astype(int).items() if n > 0))
        print(f"  profit % of all {h} picks with them {short.loc[short['horizon'] == h, 'ret'].mean():+.1%}, "
              f"without them {rest['ret'].mean():+.1%}")
        top = b.nlargest(10, "ret")
        show = pd.DataFrame({
            "bought": top["day"].map(as_date),
            "item": [names.get(str(i), i) for i in top["id"]],
            "range": top["bucket"],
            "price": top["price"].round(0).astype("int64").map("{:,}".format),
            "return %": (top["ret"] * 100).round(0).astype("int64").map("{:,}".format),
            "traded buy day": top["trades_in"].astype("int64"),
            "traded sell day": top["trades_out"].astype("int64"),
        })
        print(show.to_string(index=False))


def main():
    start = time.time()
    short, clean = short_test()
    long_ = long_test(clean) if "--long" in sys.argv else pd.DataFrame()
    res = pd.concat([short, long_], ignore_index=True)
    res.to_csv(DETAILS_FILE, index=False)
    picks = pd.concat(PICKS_LOG, ignore_index=True)
    picks.to_parquet(PICKS_FILE, index=False)

    print("\n=== RESULTS: how the model's picks would have done in the past ===")
    print("Purpose: is the model good enough to trust, for which hold length and price ranges?")
    print("  instant = buy and sell at once (you pay the spread); patient = buy and sell")
    print("            offers (you earn the spread, if they fill)")
    print("profit % = average return per pick after all costs   win % = share of weeks "
          "(months for 90d/180d) in profit")
    print("skill    = how well the model ranks items (0 = random, 1 = perfect; 0.05+ is useful)")
    short_res = res[res["hold_days"].isin(PICK_HORIZONS) & res["strategy"].notna()]
    for h in PICK_HORIZONS:
        r = short_res[short_res["hold_days"] == h]
        if r.empty:
            continue
        first, last = TEST_SPAN[h]
        table = pd.DataFrame(index=[b for b in PRICE_LABELS if b in set(r["bucket"])])
        for strategy in STRATEGIES:
            x = r[r["strategy"] == strategy].set_index("bucket")
            table[f"{strategy} profit %"] = x["profit_%"].round(1)
            table[f"{strategy} win %"] = x["win_%"].round(0).astype("Int64")
            table[f"{strategy} picks"] = x["picks"].astype("Int64")
            table[f"{strategy} skill"] = x["rank_corr"].round(2)
        print(f"\n{h}-day hold (tested {as_date(first)} to {as_date(last)}, "
              f"{(last - first) // 7 + 1} weeks)")
        print(table.to_string(na_rep="-"))
    long_res = res[~res.index.isin(short_res.index)]
    for h in dict.fromkeys(long_res["horizon"]):
        r = long_res[long_res["horizon"] == h].set_index("bucket")
        show = pd.DataFrame({"profit %": r["profit_%"].round(1), "win %": r["win_%"].round(0),
                             "months": r["periods"], "picks": r["picks"],
                             "skill": r["rank_corr"].round(2)})
        show.index.name = None
        print(f"\n{h} hold, guide prices")
        print(show.to_string())

    # which ranges (and which way of trading) picks.py may use, per hold length
    short_res = short_res.copy()
    short_res["passed"] = ((short_res["profit_%"] > PASS_PROFIT) & (short_res["win_%"] >= PASS_WIN)
                           & (short_res["picks"] >= PASS_PICKS))
    # your override: ranges that still made money with a better-than-random ranking are
    # opened even if they didn't pass (too few picks, or win % too low)
    opened = False
    if OPEN_RANGES:
        low = dict(zip(PRICE_LABELS, PRICE_BINS))
        opened = (short_res["profit_%"] > 0) & (short_res["rank_corr"] > 0)
        if OPEN_UP_TO:
            opened &= short_res["bucket"].map(low) < OPEN_UP_TO
    ok = short_res[short_res["passed"] | opened].copy()
    ok["passed"] = ok["passed"].map({True: "yes", False: "no (opened)"})
    ok["hold_days"] = ok["hold_days"].astype(int)
    ok[["hold_days", "strategy", "bucket", "passed", "profit_%", "win_%", "picks", "rank_corr",
        "skill_lo", "skill_hi"]].to_csv(APPROVED_FILE, index=False)
    print("\n=== APPROVED RANGES ===")
    print("Purpose: for each hold length, picks.py only picks in these ranges, with the way of")
    print(f"trading that did best; a range passes with profit % > {PASS_PROFIT:g}, win % >= "
          f"{PASS_WIN:g} and {PASS_PICKS}+ picks (saved to {APPROVED_FILE.name})")
    for h in PICK_HORIZONS:
        for strategy in STRATEGIES:
            b = ok.loc[(ok["hold_days"] == h) & (ok["strategy"] == strategy)
                       & (ok["passed"] == "yes"), "bucket"]
            print(f"  {h:>2}-day {strategy:<8} {', '.join(b) or 'none'}")
    if OPEN_RANGES:
        n_open = (ok["passed"] != "yes").sum()
        print(f"  also opened by you (OPEN_RANGES in core.py): {n_open} more range/way pairs that "
              f"made money (profit % > 0, skill > 0) but had too few picks or too low a win %"
              + (f", up to {OPEN_UP_TO / 1e6:g}m" if OPEN_UP_TO else ""))

    if "--diagnose" in sys.argv:
        print(f"\n=== DIAGNOSE: the real {MIN_GP_PROFIT / 1e6:g}m+ winners and what happened "
              f"to them ===")
        print(f"Purpose: with hindsight, find every item that really made {MIN_GP_PROFIT / 1e6:g}m+ "
              f"over a 10-day hold (sized like picks.py),")
        print("and check whether the model saw it coming or a picks.py rule threw it away.")
        print("  where they were lost  the first picks.py step that removed each winner "
              "(PICKED = in the picks list)")
        print("  model's ranking       where it ranked the winners that day "
              "(0% = top, 50% = random)")
        print("  current rules /       the gold the picks would have made: today's rules, or")
        print(f"  top {DIAG_TOP_N} by expected gold  simply the {DIAG_TOP_N} items a day with "
              f"the most expected gold")
        for strategy in STRATEGIES:
            if (SHORT_H, strategy) in ALL_TESTED:
                diagnose(strategy, ALL_TESTED[(SHORT_H, strategy)],
                         ok.loc[(ok["strategy"] == strategy) & (ok["hold_days"] == SHORT_H),
                                "bucket"].tolist())   # incl. opened
        print(f"\n(every winner, with the step that removed it: {DIAG_FILE.name})")
        big_gains(picks)

    print("\ntime: " + ", ".join(f"{k} {v:.0f}s" for k, v in TIMES.items())
          + f", total {time.time() - start:.0f}s")

    # big gains are kept in full; this line just says how many there were
    big = picks[picks["ret"] > BIG_GAIN]
    if len(big):
        print(f"\n{len(big)} picks returned over +{BIG_GAIN:.0%} (kept, all with {MIN_FILL_TRADES}+ "
              f"traded on their buy and sell days)" + ("" if "--diagnose" in sys.argv
                                                       else "; details: backtest.py --diagnose"))


if __name__ == "__main__":
    main()
