"""
app.py - RS3 Grand Exchange dashboard (Dash).

Run:   python app.py      then open http://127.0.0.1:8050 in a browser.
Tabs:
  Movers  reads the saved hourly and guide prices (through data.py)
  Picks   today's picks from picks.py (biggest expected gold first), the backtest's approved
          ranges, past picks' score; "Refresh picks" re-runs picks.py --redo
  Flips   the newest flips.py table; "Refresh flips" runs flips.py (the only API call)
  Both tables can be filtered by price, minimum profit and maximum gold to invest.
The price-history chart sits under the tabs: click an item in any table to see it.
"""

import subprocess
import sys
import threading
from datetime import date, datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update
from dash.dash_table.Format import Format, Group, Scheme, Sign, Symbol
from plotly.subplots import make_subplots

from . import data
from .config import APP_DIR, HOME, LOGS, self_command

HORIZONS = {"1d": 1, "7d": 7, "14d": 14, "30d": 30, "90d": 90, "6m": 182}
GREEN, RED = "#3fb950", "#f85149"
# theme colours (the rest of the look is in assets/theme.css)
BG, PANEL, HEAD, LINE, TEXT, MUTED, GOLD = ("#0b0f17", "#121925", "#1b2433", "#253044",
                                            "#e6edf3", "#8b98a9", "#f2c14e")
FONT = 'Inter, "Segoe UI", system-ui, -apple-system, sans-serif'

GP = Format(group=Group.yes, precision=0, scheme=Scheme.fixed)       # 1,234,567
PCT = Format(precision=1, scheme=Scheme.fixed, sign=Sign.positive)   # +12.3

app = Dash(__name__, title="RS3 Stonks", assets_folder=str(APP_DIR / "assets"))

ROOT = HOME
PICKS_DIR = ROOT / "data" / "picks"
FLIPS_DIR = ROOT / "data" / "flips"
APPROVED_FILE = ROOT / "data" / "approved_ranges.csv"
SCORE_FILE = ROOT / "data" / "picks_score.csv"
DAILY_LOG = LOGS / "daily.log"
# the jobs the app can start, by the name the rest of this file uses
JOBS = {"picks.py": "--picks", "flips.py": "--flips"}
HOLDS = [5, 10, 15, 30]          # must match PICK_HORIZONS in core.py
# what each 0.1 of model skill means (lower edge, label, colour)
# what each level means in practice (shown in the "What the skill levels mean" box)
SKILL_MEANING = [
    ("below 0", "Backwards", "The model's top picks did worse than its bottom ones. Don't use it."),
    ("0 - 0.1", "Weak", "Barely better than picking at random. Expect results close to the "
                        "market average."),
    ("0.1 - 0.2", "Fair", "A real but small edge. Its top picks beat the rest more often than "
                          "not, with plenty of misses."),
    ("0.2 - 0.3", "Good", "A clear edge. Top picks usually beat the rest, though single picks "
                          "still miss often: spread your gold over several."),
    ("0.3 - 0.4", "Strong", "A large edge for a market. Top picks beat the rest week after week."),
    ("0.4 +", "Very strong", "Unusually high for a market. It may be real, but wait for the real "
                             "picks' scores to confirm it before trusting it."),
]
SKILL_BANDS = [(-1.0, "below 0: backwards (avoid)", "#5c1f24"),
               (0.0, "0-0.1: weak, barely better than random", "#4a2a1a"),
               (0.1, "0.1-0.2: fair", "#4a3f17"),
               (0.2, "0.2-0.3: good", "#2f4a1d"),
               (0.3, "0.3-0.4: strong", "#1d4a2b"),
               (0.4, "0.4+: very strong (rare in markets: double-check)", "#174a45")]
TAB_STYLE = {"backgroundColor": "transparent", "color": MUTED, "border": "none",
             "padding": "8px 18px", "fontWeight": 600}
TAB_SELECTED = {**TAB_STYLE, "color": GOLD, "borderBottom": f"2px solid {GOLD}"}


# what each column means, shown when you hover its header (tables can override a few)
HEADER_TIPS = {
    # picks
    "bucket": "Price range of the item, by its guide price.",
    "name": "The item. Click its name to see its price history.",
    "guide_price": "The item's Grand Exchange guide price on the day the picks were made.",
    "buy_price": ("Today's price to buy at: the instant-sell price for patient trades (put your "
                  "buy offer there), the instant-buy price for instant trades."),
    "expected_sell_price": ("The price the model expects the item to sell at when the hold is "
                            "up: the buy price grown by the predicted return, with the 2% tax "
                            "added back. An estimate, not a promise."),
    "spread_pct": ("Gap between what impatient buyers pay (instant-buy) and what impatient "
                   "sellers accept (instant-sell), as a % of the sell price. Instant trades pay "
                   "it; patient trades earn it."),
    "traded_per_day": ("How many of the item change hands per day (14-day average). "
                       "More = easier to buy and sell."),
    "buy_limit": "The most you can buy in 4 hours (the Grand Exchange's limit).",
    "qty": ("Suggested amount to buy: one buy limit, but no more than 10% of what trades in a "
            "day, so you don't push the price up yourself."),
    "gp_to_invest": "Qty x guide price: roughly the gold you'd tie up.",
    "predicted_pct": ("The model's expected return over the hold, after the 2% tax (and the "
                      "spread, for instant trades). An estimate, not a promise."),
    "expected_gp_profit": ("GP to invest x Predicted %: the gold you'd make if the model is "
                           "right."),
    "confidence": ("How much to trust picks in this price range: how well the model ranked "
                   "items in the range (for this way of trading and hold) when tested on past "
                   "days. The same for every pick in a range. 0 = no better than random (bad), "
                   "1 = perfect. Hover a cell for what its level means."),
    "hold_days": "How long the picks are held: bought, then sold this many days later.",
    # track record / past picks
    "passed": ("Proven = made money in most weeks over 100+ picks. Opened = made money, but on "
               "too few picks or in too few weeks to count as proven yet."),
    "profit_pct": "Average profit per pick, after the 2% tax and the spread.",
    "win_pct": "Share of weeks in which that week's picks made money overall.",
    "picks": "How many picks these numbers are based on. More = more reliable.",
    "range": "Price range of the items.",
    "weeks": "How many weeks of picks these numbers cover.",
    # flips
    "instabuy": ("Average price impatient buyers paid in the last 24 hours. Put your sell "
                 "offer here."),
    "instasell": ("Average price impatient sellers accepted in the last 24 hours. Put your "
                  "buy offer here."),
    "margin": "Instabuy - instasell, per item.",
    "tax": "The 2% Grand Exchange tax on the sale, per item (none under 50 gp).",
    "profit": "Margin - tax, per item, if both your offers fill.",
    "roi_pct": "Profit / instasell: the return on the gold you put in.",
    "buys": "Instant-buys in the last 24 hours: people buying at once.",
    "sells": "Instant-sells in the last 24 hours: people selling at once.",
    "potential_profit": "Profit x qty, if both your offers fill.",
    "last_trade_h_ago": "How long ago the item last traded. A long time = the prices may be stale.",
    # movers
    "price_then": "Price at the start of the period.",
    "price_now": "Price now.",
    "pct_change": "How much the price changed over the period.",
    "volume_now": "How many traded recently.",
    "horizon": "The period the change is measured over.",
    "source": "Which prices the change is based on: hourly trades or the daily guide price.",
    "gainer": "The item whose price rose the most over the period.",
    "gainer_pct": "How much it rose.",
    "gainer_prices": "Its price at the start and end of the period.",
    "loser": "The item whose price fell the most over the period.",
    "loser_pct": "How much it fell.",
    "loser_prices": "Its price at the start and end of the period.",
}


# ---------------------------------------------------------------- layout pieces
def control(label, component):
    """A labelled input in the controls bar."""
    return html.Div([html.Label(label), component], className="control")


def dark_table(table_id, columns, pct_columns, left_columns, sortable=True, tips=None,
               extra_styles=(), **extra):
    """
    A DataTable with the dashboard's dark styling; callbacks fill in the rows.
    Every column header explains itself on hover: HEADER_TIPS, overridden by `tips`.
    """
    merged = {**HEADER_TIPS, **extra.pop("tooltip_header", {}), **(tips or {})}
    extra["tooltip_header"] = {c["id"]: merged[c["id"]] for c in columns if c["id"] in merged}
    extra.setdefault("tooltip_delay", 0)
    extra.setdefault("tooltip_duration", None)
    return dash_table.DataTable(
        **extra,
        id=table_id,
        columns=columns,
        sort_action="native" if sortable else "none",
        # keep the clicked cell readable (the table's built-in highlight is light blue)
        css=[{"selector": "td.cell--selected, td.focused",
              "rule": "background-color: #1f3b63 !important; color: #ffffff !important;"},
             {"selector": "td.cell--selected *, td.focused *",
              "rule": "background-color: transparent !important; color: #ffffff !important;"},
             # header stays on screen while scrolling a long table
             {"selector": "th", "rule": "position: sticky; top: 0; z-index: 2;"}],
        style_as_list_view=True,
        style_table={"overflowX": "auto", "overflowY": "auto", "maxHeight": "70vh", "width": "100%",
                     "scrollbarGutter": "stable",
                     "borderRadius": "8px", "border": f"1px solid {LINE}"},
        style_header={"backgroundColor": HEAD, "color": TEXT, "fontWeight": 600,
                      "border": "none", "borderBottom": f"2px solid {GOLD}",
                      "padding": "10px 9px", "whiteSpace": "nowrap", "fontFamily": FONT},
        style_cell={"backgroundColor": PANEL, "color": TEXT, "border": "none",
                    "borderBottom": f"1px solid {LINE}", "padding": "7px 9px",
                    "fontFamily": FONT, "fontSize": "13px", "textAlign": "right",
                    "fontVariantNumeric": "tabular-nums",       # digits line up in columns
                    "whiteSpace": "nowrap"},
        style_cell_conditional=(
            [{"if": {"column_id": c}, "textAlign": "left"} for c in left_columns]
            + [{"if": {"column_id": "name"}, "color": GOLD, "fontWeight": 500,
                "whiteSpace": "normal", "minWidth": "140px", "maxWidth": "230px"}]),
        style_data_conditional=(
            [{"if": {"row_index": "odd"}, "backgroundColor": "#151d2a"}]
            + [{"if": {"filter_query": f"{{{c}}} > 0", "column_id": c}, "color": GREEN,
                "backgroundColor": "rgba(63, 185, 80, 0.10)", "fontWeight": 600} for c in pct_columns]
            + [{"if": {"filter_query": f"{{{c}}} < 0", "column_id": c}, "color": RED,
                "backgroundColor": "rgba(248, 81, 73, 0.10)", "fontWeight": 600} for c in pct_columns]
            + list(extra_styles)
        ),
    )


def movers_table(table_id):
    """Top gainers or losers for the selected horizon."""
    return dark_table(table_id, columns=[
        {"name": "Item", "id": "name"},
        {"name": "Then", "id": "price_then", "type": "numeric", "format": GP},
        {"name": "Now", "id": "price_now", "type": "numeric", "format": GP},
        {"name": "Chg %", "id": "pct_change", "type": "numeric", "format": PCT},
        {"name": "Vol", "id": "volume_now", "type": "numeric", "format": GP},
    ], pct_columns=["pct_change"], left_columns=["name"])


def summary_table():
    """One row per horizon: the single biggest gainer and loser, by name."""
    return dark_table("summary", columns=[
        {"name": "Horizon", "id": "horizon"},
        {"name": "Based on", "id": "source"},
        {"name": "Biggest gainer", "id": "gainer"},
        {"name": "Change %", "id": "gainer_pct", "type": "numeric", "format": PCT},
        {"name": "Then → now (gp)", "id": "gainer_prices"},
        {"name": "Biggest loser", "id": "loser"},
        {"name": "Change %", "id": "loser_pct", "type": "numeric", "format": PCT},
        {"name": "Then → now (gp)", "id": "loser_prices"},
    ], pct_columns=["gainer_pct", "loser_pct"],
       left_columns=["horizon", "source", "gainer", "loser"], sortable=False)


def short_gp(x):
    """2_345_678 -> '2.35M' (keeps the summary table narrow)."""
    for size, suffix in [(1e9, "B"), (1e6, "M"), (1e3, "K")]:
        if abs(x) >= size:
            return f"{x / size:.2f}{suffix}"
    return f"{x:,.0f}"


def confidence_styles(column):
    """Colour a confidence column by its level: the level's background, and a text colour
    that goes red (weak) -> gold (fair) -> green (good and up)."""
    styles = []
    for k, (edge, _, colour) in enumerate(SKILL_BANDS):
        top = SKILL_BANDS[k + 1][0] if k + 1 < len(SKILL_BANDS) else 99
        text = GREEN if edge >= 0.2 else GOLD if edge >= 0.1 else RED
        styles.append({"if": {"filter_query": f"{{{column}}} >= {edge} && {{{column}}} < {top}",
                              "column_id": column},
                       "backgroundColor": colour, "color": text, "fontWeight": 700})
    return styles


def picks_table():
    """Today's picks (newest file from picks.py)."""
    return dark_table("picks-table", columns=[
        {"name": "Way", "id": "strategy"},
        {"name": "Range", "id": "bucket"},
        {"name": "Item", "id": "name"},
        {"name": "Confidence", "id": "confidence", "type": "numeric",
         "format": Format(precision=2, scheme=Scheme.fixed)},
        {"name": "Buy at", "id": "buy_price", "type": "numeric", "format": GP},
        {"name": "Expected price at sale", "id": "expected_sell_price", "type": "numeric",
         "format": GP},
        {"name": "Traded/day", "id": "traded_per_day", "type": "numeric", "format": GP},
        {"name": "Buy limit", "id": "buy_limit", "type": "numeric", "format": GP},
        {"name": "Qty", "id": "qty", "type": "numeric", "format": GP},
        {"name": "GP to invest", "id": "gp_to_invest", "type": "numeric", "format": GP},
        {"name": "Predicted %", "id": "predicted_pct", "type": "numeric", "format": PCT},
        {"name": "Expected profit", "id": "expected_gp_profit", "type": "numeric", "format": GP},
    ], pct_columns=["predicted_pct"], left_columns=["strategy", "bucket", "name"], page_action="none",
       tips={"strategy": WAY_HEADER_TIP}, extra_styles=confidence_styles("confidence"))


def approved_table():
    """The ranges (and way of trading) the backtest approved for picks.py."""
    return dark_table("approved-table", columns=[
        {"name": "Hold", "id": "hold_days", "type": "numeric",
         "format": Format(precision=0, scheme=Scheme.fixed, symbol=Symbol.yes, symbol_suffix=" days")},
        {"name": "Range", "id": "bucket"},
        {"name": "Way", "id": "strategy"},
        {"name": "Proven?", "id": "passed"},
        {"name": "Profit %", "id": "profit_pct", "type": "numeric", "format": PCT},
        {"name": "Win %", "id": "win_pct", "type": "numeric", "format": Format(precision=0, scheme=Scheme.fixed)},
        {"name": "Picks", "id": "picks", "type": "numeric", "format": GP},
        {"name": "Confidence", "id": "rank_corr", "type": "numeric", "format": Format(precision=2, scheme=Scheme.fixed)},
    ], pct_columns=["profit_pct"], left_columns=["hold_days", "bucket", "strategy", "passed"],
       tips={"strategy": WAY_HEADER_TIP, "rank_corr": SKILL_HEADER_TIP,
             "profit_pct": "Average profit per pick when tested on past days, after all costs.",
             "win_pct": "Share of weeks, when tested on past days, in which the picks made money.",
             "picks": ("How many picks the track record is based on. More = more reliable.")},
       extra_styles=confidence_styles("rank_corr"))


def score_table():
    """How real past picks did, once their 10 days were up (saved by picks.py)."""
    return dark_table("score-table", columns=[
        {"name": "Hold", "id": "hold_days", "type": "numeric",
         "format": Format(precision=0, scheme=Scheme.fixed, symbol=Symbol.yes, symbol_suffix=" days")},
        {"name": "Range", "id": "range"},
        {"name": "Picks", "id": "picks", "type": "numeric", "format": GP},
        {"name": "Profit %", "id": "profit_pct", "type": "numeric", "format": PCT},
        {"name": "Win %", "id": "win_pct", "type": "numeric", "format": Format(precision=0, scheme=Scheme.fixed)},
        {"name": "Weeks", "id": "weeks", "type": "numeric"},
    ], pct_columns=["profit_pct"], left_columns=["hold_days", "range"],
       tips={"picks": "Real picks made by the app whose hold is over.",
             "profit_pct": "Average profit per real pick, after all costs.",
             "win_pct": "Share of weeks in which the real picks made money overall."})


def flips_table():
    """The newest flips.py table."""
    return dark_table("flips-table", columns=[
        {"name": "Item", "id": "name"},
        {"name": "Instabuy", "id": "instabuy", "type": "numeric", "format": GP},
        {"name": "Instasell", "id": "instasell", "type": "numeric", "format": GP},
        {"name": "Margin", "id": "margin", "type": "numeric", "format": GP},
        {"name": "Tax", "id": "tax", "type": "numeric", "format": GP},
        {"name": "Profit", "id": "profit", "type": "numeric", "format": GP},
        {"name": "ROI %", "id": "roi_pct", "type": "numeric", "format": PCT},
        {"name": "Buys", "id": "buys", "type": "numeric", "format": GP},
        {"name": "Sells", "id": "sells", "type": "numeric", "format": GP},
        {"name": "Limit", "id": "buy_limit", "type": "numeric", "format": GP},
        {"name": "Qty", "id": "qty", "type": "numeric", "format": GP},
        {"name": "To invest", "id": "gp_to_invest", "type": "numeric", "format": GP},
        {"name": "Potential profit", "id": "potential_profit", "type": "numeric", "format": GP},
        {"name": "Last trade", "id": "last_trade_h_ago", "type": "numeric",
         "format": Format(precision=1, scheme=Scheme.fixed, symbol=Symbol.yes,
                          symbol_suffix=" h ago")},
    ], pct_columns=["profit", "roi_pct", "potential_profit"], left_columns=["name"], page_action="none",
       tips={"buy_limit": "The most you can buy in 4 hours (the Grand Exchange's limit).",
             "qty": ("Suggested amount: one buy limit, but no more than 10% of the day's trades "
                     "on the thinner side (buys or sells)."),
             "gp_to_invest": "Qty x instasell: the gold your buy offer ties up."})


def band_of(x):
    """(level, name, meaning) for a skill value."""
    pick = SKILL_MEANING[0]
    for (edge, _, _), meaning in zip(SKILL_BANDS, SKILL_MEANING):
        if x >= edge:
            pick = meaning
    return pick


def band_tip(x):
    level, name, text = band_of(x)
    return f"**Confidence {x:.2f}: {name}** ({level})\n\n{text}"


# what the Way column means, shown when you hover it
WAY_TIPS = {
    "instant": ("**Instant**: buy right away at the instant-buy price; at the end, sell right "
                "away at the instant-sell price. You pay the spread on top of the 2% tax, but "
                "both trades always happen."),
    "patient": ("**Patient**: put in a buy offer near the instant-sell price and wait; at the "
                "end, a sell offer near the instant-buy price and wait. You earn the spread "
                "instead of paying it, but offers can take time or not fill."),
}
WAY_HEADER_TIP = ("How to trade each pick: whichever way did better in the track record for that "
                  "price range. Hover a cell for what it means.")
SKILL_HEADER_TIP = ("How well the model put items in the right order when tested on past days: 0 = no "
                    "better than random (bad), 1 = perfect. Hover a cell for what its level means.")


def number(x):
    return isinstance(x, (int, float)) and not pd.isna(x)


def confidence_tip(r):
    """Hover text for a pick's confidence: its level, how sure, and the range's track record."""
    x = r["confidence"]
    level, name, meaning = band_of(x)
    lo, hi = r.get("skill_lo"), r.get("skill_hi")
    sure = (f"Likely somewhere between {lo:.2f} and {hi:.2f}." if number(lo) and number(hi)
            and hi - lo >= 0.005 else "Not enough weeks yet to say how much it varies.")
    return f"**Confidence {x:.2f}: {name}** ({level})\n\n{meaning} {sure}"


def name_tip(r):
    """Hover text for a pick's item name: its buy-sell spread today."""
    spread = r.get("spread_pct")
    if not number(spread):
        return None
    way = r.get("strategy")
    effect = ("Patient trades earn this gap: you buy at the low price and sell at the high one."
              if way == "patient" else
              "Instant trades pay this gap: you buy at the high price and sell at the low one.")
    return (f"**{r.get('name', 'Item')}**\n\nSpread today: **{spread:.1f}%** (the gap between "
            f"what impatient buyers pay and what impatient sellers accept). {effect}\n\n"
            "Click the name to see its price history.")


def way_tooltips(rows):
    """Per-row hover text for the Way, Confidence and Skill cells of a table."""
    tips = []
    for r in rows:
        tip = {}
        if r.get("strategy") in WAY_TIPS:
            tip["strategy"] = {"value": WAY_TIPS[r["strategy"]], "type": "markdown"}
        if number(r.get("rank_corr")):
            tip["rank_corr"] = {"value": band_tip(r["rank_corr"]), "type": "markdown"}
        if number(r.get("confidence")):
            tip["confidence"] = {"value": confidence_tip(r), "type": "markdown"}
        if "spread_pct" in r and name_tip(r):
            tip["name"] = {"value": name_tip(r), "type": "markdown"}
        tips.append(tip)
    return tips


def read_notes_csv(path):
    """A picks/flips file, skipping the '#' column notes at the top."""
    with open(path) as f:
        notes = sum(1 for line in f if line.startswith("#"))
    df = pd.read_csv(path, skiprows=notes)
    # '%' in column ids doesn't sit well with table filters: spread_% -> spread_pct
    return df.rename(columns=lambda c: c.replace("_%", "_pct").replace(" %", "_pct"))


def newest(folder, pattern):
    files = [f for f in folder.glob(pattern) if "SIMULATED" not in f.name]
    return max(files, key=lambda f: f.stat().st_mtime) if files else None


def in_price_range(df, column, low, high):
    """Rows whose `column` is within [low, high]; an empty box means no limit."""
    keep = pd.Series(True, index=df.index)
    if low not in (None, ""):
        keep &= df[column] >= low
    if high not in (None, ""):
        keep &= df[column] <= high
    return df[keep]


def run_script(args, timeout):
    """Run one of the program's jobs (e.g. picks) as its own process; '' if fine, else its last error line."""
    command = self_command(JOBS.get(args[0], args[0]), *args[1:])
    no_window = 0x08000000 if sys.platform == "win32" else 0      # CREATE_NO_WINDOW
    run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=timeout,
                         encoding="utf-8", errors="replace", creationflags=no_window)
    if run.returncode == 0:
        return ""
    lines = (run.stderr or run.stdout).strip().splitlines()
    job = args[0].replace(".py", "")
    return f"{job} failed: {lines[-1] if lines else 'no output'}"


# ---------------------------------------------------------------- picks on opening
# When the app opens and no picks were made today, picks.py runs in the background, so
# the Picks tab fills in by itself (it never replaces picks already saved for a day).
BACKGROUND = {"running": False, "note": ""}


def hold_has_track_record(hold):
    """True if backtest.py approved any price range for this hold length."""
    if not APPROVED_FILE.exists():
        return False
    ok = pd.read_csv(APPROVED_FILE)
    return "hold_days" in ok and (ok["hold_days"] == hold).any()


def picks_needed():
    """
    None if the saved picks are up to date; otherwise the picks.py arguments to run:
    no picks yet today -> make them; the track record (approved_ranges.csv) is newer
    than today's picks, e.g. after running backtest.py -> remake them with --redo.
    """
    files = [f for f in PICKS_DIR.glob("picks_*.csv") if "SIMULATED" not in f.name]
    today = [f for f in files if datetime.fromtimestamp(f.stat().st_mtime).date() == date.today()]
    if not today:
        return ["picks.py"]
    if APPROVED_FILE.exists() and APPROVED_FILE.stat().st_mtime > min(f.stat().st_mtime for f in today):
        return ["picks.py", "--redo"]
    return None


def make_picks_in_background():
    args = None if BACKGROUND["running"] else picks_needed()
    if not args:
        return
    # run each kind of job once per change (per day, or per new track record), so a
    # failing picks.py isn't restarted over and over
    stamp = (date.today(), tuple(args),
             APPROVED_FILE.stat().st_mtime if APPROVED_FILE.exists() else 0)
    if BACKGROUND.get("stamp") == stamp:
        return
    BACKGROUND["stamp"] = stamp

    def job():
        error = run_script(args, timeout=3600)
        BACKGROUND.update(running=False, note=error or (
            "picks were just remade with the new track record" if "--redo" in args
            else "today's picks were just made"))

    BACKGROUND.update(running=True, note="", redo="--redo" in args)
    threading.Thread(target=job, daemon=True).start()


def last_daily_run():
    """'Dec 13 07:41: all done' from logs/daily.log, or '' if it hasn't run."""
    if not DAILY_LOG.exists():
        return ""
    lines = [l.rstrip() for l in DAILY_LOG.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    starts = [i for i, l in enumerate(lines) if l.startswith("#####")]
    if not starts:
        return ""
    when = lines[starts[-1]].split()[1:3]
    result = lines[-1] if lines[-1].startswith(("all done", "step ")) else "still running"
    return f"Last daily run: {' '.join(when)} ({result})"


def records(df):
    """DataFrame -> table rows; NaN becomes empty."""
    return df.astype(object).where(df.notna(), None).to_dict("records")


names = data.item_names()
# chart dropdown values are the item ids from data.item_names() (a Series or dict): use
# their type when an id comes from a picks/flips CSV
ID_TYPE = int if pd.api.types.is_integer_dtype(pd.Index(list(names.keys()))) else str

app.layout = html.Div(className="page", style={"maxWidth": "none", "width": "100%",
                                               "margin": "0", "boxSizing": "border-box",
                                               "padding": "16px 12px 32px"}, children=[
    html.H1("RS3 Stonks"),
    html.Div(id="status", className="status"),

    dcc.Tabs(id="tabs", value="movers", children=[
        dcc.Tab(label="Movers", value="movers", style=TAB_STYLE, selected_style=TAB_SELECTED, children=[
            html.Div(className="controls", children=[
                control("Horizon (top 10 tables)", dcc.RadioItems(id="horizon", options=list(HORIZONS),
                                                                 value="7d", inline=True, className="horizon")),
                control("Min price (gp)", dcc.Input(id="min-price", type="number", value=500_000,
                                                    step=50_000, min=0, debounce=True)),
                control(f"Min volume (per {data.WINDOW_HOURS}h)",
                        dcc.Input(id="min-volume", type="number", value=20, min=0, debounce=True)),
                control("Show top", dcc.Input(id="top-n", type="number", value=10,
                                              min=1, max=50, debounce=True)),
            ]),

            html.Div(className="tables", children=[
                html.Div([html.H2(id="gainers-title"), movers_table("gainers")], className="card"),
                html.Div([html.H2(id="losers-title"), movers_table("losers")], className="card"),
            ]),

            html.Div(className="card summary", children=[
                html.H2("Biggest movers by horizon"),
                summary_table(),
            ]),
        ]),

        dcc.Tab(label="Picks", value="picks", style=TAB_STYLE, selected_style=TAB_SELECTED, children=[
            html.Div(className="controls", children=[
                control("Hold for", dcc.RadioItems(id="picks-hold", value=10, inline=True,
                                                   className="horizon",
                                                   options=[{"label": f"{h} days", "value": h}
                                                            for h in HOLDS])),
                html.Button("Refresh picks", id="picks-refresh", n_clicks=0,
                            title="Re-run picks.py --redo: retrains the models on the latest "
                                  "data from the last daily update and replaces today's picks (a few minutes)"),
                control("Min price (gp)", dcc.Input(id="picks-min", type="number", min=0,
                                                    placeholder="any", debounce=True)),
                control("Max price (gp)", dcc.Input(id="picks-max", type="number", min=0,
                                                    placeholder="any", debounce=True)),
                control("Min expected profit (gp)", dcc.Input(id="picks-min-profit", type="number",
                                                              min=0, placeholder="any", debounce=True)),
                control("Max to invest (gp)", dcc.Input(id="picks-max-invest", type="number", min=0,
                                                        placeholder="any", debounce=True)),
            ]),
            html.Div(id="picks-status", className="status"),
            dcc.Loading(html.Div(className="card", children=[html.H2(id="picks-title"),
                                                             picks_table()])),
        ]),

        dcc.Tab(label="Flips", value="flips", style=TAB_STYLE, selected_style=TAB_SELECTED, children=[
            html.Div(className="controls", children=[
                html.Button("Refresh flips", id="flips-refresh", n_clicks=0,
                            title="Re-run flips.py on the last 24 hours of trades"),
                control("Min price (gp)", dcc.Input(id="flips-min", type="number", min=0,
                                                    placeholder="any", debounce=True)),
                control("Max price (gp)", dcc.Input(id="flips-max", type="number", min=0,
                                                    placeholder="any", debounce=True)),
                control("Min potential profit (gp)", dcc.Input(id="flips-min-profit", type="number",
                                                               min=0, placeholder="any", debounce=True)),
                control("Max to invest (gp)", dcc.Input(id="flips-max-invest", type="number", min=0,
                                                        placeholder="any", debounce=True)),
            ]),
            html.Div(id="flips-status", className="status"),
            dcc.Loading(html.Div(className="card", children=[html.H2(id="flips-title"), flips_table()])),
        ]),

        dcc.Tab(label="Track record", value="track", style=TAB_STYLE, selected_style=TAB_SELECTED, children=[
            html.Div(className="status", children=(
                "How the picks have done: in past tests (which price ranges picks come from), and "
                "for real once a pick's hold is over. Hover any column name for what it means.")),
            html.Div(className="card", children=[
                html.H2("Track record by price range (tested on past days)"), approved_table()]),
            html.Div(className="card", children=[
                html.H2("How real picks did (after all costs)"), score_table()]),
        ]),

        dcc.Tab(label="Price history", value="history", style=TAB_STYLE, selected_style=TAB_SELECTED, children=[
            html.Div(className="controls", children=[
                control("Item", dcc.Dropdown(
                    id="item", options=[{"label": n, "value": i} for i, n in names.items()],
                    placeholder="Search any item, or click an item's name in another tab",
                    className="item-search", style={"minWidth": "420px"})),
                control("Period", dcc.RadioItems(id="chart-period", options=list(HORIZONS),
                                                 value="30d", inline=True, className="horizon")),
            ]),
            html.Div(className="card", children=[dcc.Graph(id="chart", config={"displaylogo": False})]),
        ]),
    ]),


    dcc.Interval(id="refresh", interval=10 * 60 * 1000),   # re-check for new data every 10 min
    # while picks are being made in the background, check every 5 s for them to appear
    dcc.Interval(id="picks-poll", interval=5 * 1000, disabled=True),
])


# ---------------------------------------------------------------- callbacks
@app.callback(
    Output("summary", "data"),
    Output("status", "children"),
    Input("min-price", "value"),
    Input("min-volume", "value"),
    Input("refresh", "n_intervals"),
)
def update_summary(min_price, min_volume, _):
    counts = data.hour_counts()
    if counts.empty:
        return [], ("No prices saved yet. The first download is running in the background: "
                    "prices appear within the hour, the full history and picks within a few hours.")

    newest = pd.Timestamp(counts.index.max(), unit="s", tz="UTC").tz_convert(data.TIMEZONE)
    skipped = len(counts) - len(data.trusted_hours())
    status = (f"Data through {newest:%b %d, %I:%M %p} · {len(counts):,} hours saved"
              + (f" · {skipped} thin hours skipped" if skipped else "")
              + f" · hourly prices are {data.WINDOW_HOURS}h averages"
              + " · min volume applies to hourly trades only")

    rows = []
    for label, days in HORIZONS.items():
        movers, message, source = data.compute_movers(days, min_price or 0, min_volume or 0)
        if movers is None or movers.empty:
            rows.append({"horizon": label, "source": source or "",
                         "gainer": message or "No items pass the filters"})
            continue
        best = movers.loc[movers["pct_change"].idxmax()]
        worst = movers.loc[movers["pct_change"].idxmin()]
        rows.append({
            "horizon": label, "source": source,
            "gainer": best["name"], "gainer_id": best["id"], "gainer_pct": best["pct_change"],
            "gainer_prices": f"{short_gp(best['price_then'])} → {short_gp(best['price_now'])}",
            "loser": worst["name"], "loser_id": worst["id"], "loser_pct": worst["pct_change"],
            "loser_prices": f"{short_gp(worst['price_then'])} → {short_gp(worst['price_now'])}",
        })
    return rows, status


@app.callback(
    Output("gainers", "data"),
    Output("losers", "data"),
    Output("gainers-title", "children"),
    Output("losers-title", "children"),
    Input("horizon", "value"),
    Input("min-price", "value"),
    Input("min-volume", "value"),
    Input("top-n", "value"),
    Input("refresh", "n_intervals"),
)
def update_movers(horizon, min_price, min_volume, top_n, _):
    top_n = int(top_n or 10)
    movers, message, source = data.compute_movers(HORIZONS[horizon], min_price or 0, min_volume or 0)
    basis = f" ({source})" if source else ""
    titles = f"Top {top_n} gainers, {horizon}{basis}", f"Top {top_n} losers, {horizon}{basis}"
    if movers is None or movers.empty:
        note = f"{titles[0]}: {message or 'no items pass the filters'}"
        return [], [], note, titles[1]

    columns = ["id", "name", "price_then", "price_now", "pct_change", "volume_now"]
    gainers = movers.nlargest(top_n, "pct_change")[columns]
    losers = movers.nsmallest(top_n, "pct_change")[columns]
    return gainers.to_dict("records"), losers.to_dict("records"), *titles


@app.callback(
    Output("picks-table", "data"),
    Output("picks-title", "children"),
    Output("picks-status", "children"),
    Output("picks-table", "tooltip_data"),
    Output("picks-poll", "disabled"),
    Input("picks-refresh", "n_clicks"),
    Input("picks-hold", "value"),
    Input("picks-min", "value"),
    Input("picks-max", "value"),
    Input("picks-min-profit", "value"),
    Input("picks-max-invest", "value"),
    Input("refresh", "n_intervals"),
    Input("picks-poll", "n_intervals"),
)
def update_picks(_clicks, hold, low, high, min_profit, max_invest, _, _poll):
    status = last_daily_run()
    hold = int(hold or 10)
    if ctx.triggered_id == "picks-refresh":
        # retrains the models and replaces today's picks for every hold: several minutes
        error = run_script(["picks.py", "--redo"], timeout=3600)
        status = error or "picks refreshed just now (using the data from the last daily update)"
    else:
        make_picks_in_background()          # only does anything if none were made today
    if BACKGROUND["running"]:
        status = (("remaking today's picks with the new track record" if BACKGROUND.get("redo")
                   else "making today's picks") + " in the background (a few minutes); the "
                  "newest saved picks are shown until then")
    elif BACKGROUND["note"] and ctx.triggered_id != "picks-refresh":
        status = BACKGROUND["note"]
    ok = pd.DataFrame()
    if APPROVED_FILE.exists():
        ok = pd.read_csv(APPROVED_FILE).rename(columns=lambda c: c.replace("_%", "_pct"))
        if "hold_days" not in ok:                   # from an older backtest.py: 10-day only
            ok["hold_days"] = 10
        ok = ok[ok["hold_days"] == hold]
    path = (newest(PICKS_DIR, f"picks_*_{hold}d.csv")
            or (newest(PICKS_DIR, "picks_????-??-??.csv") if hold == 10 else None))  # older name
    if path is None:
        picks, title = [], "No picks yet: press Refresh picks (or wait for the daily task)"
    else:
        all_picks = with_prices(with_confidence(read_notes_csv(path), ok))
        df = in_price_range(all_picks, "guide_price", low, high)
        df = in_price_range(df, "expected_gp_profit", min_profit, None)
        df = in_price_range(df, "gp_to_invest", None, max_invest)
        if all_picks.empty:
            picks, title = [], f"{hold}-day picks for {path.stem[6:16]}: " + (
                "none passed the filters today" if hold_has_track_record(hold) else
                f"no track record for {hold}-day holds yet. The daily update builds it; the picks "
                "are then remade here automatically")
        elif df.empty:
            picks, title = [], f"Picks for {path.stem[6:16]}: none match these filters"
        else:
            picks = records(df)
            r = df.iloc[0]
            shown = f"{len(df)} of {len(all_picks)}" if len(df) < len(all_picks) else f"{len(df)}"
            title = (f"Picks for {r['date']}: buy on {r['buy_on']}, sell on {r['sell_on']} "
                     f"· {shown} picks · invest {df['gp_to_invest'].sum():,.0f} gp, "
                     f"expected profit {df['expected_gp_profit'].sum():,.0f} gp")
    return picks, title, status, way_tooltips(picks), not BACKGROUND["running"]


RANGE_ORDER = {b: k for k, b in enumerate(["<10k", "10k-100k", "100k-500k", "500k-1M", "1M-2M",
                                           "2M-5M", "5M-15M", "15M-50M", "50M-500M", "500M+"])}


@app.callback(
    Output("approved-table", "data"),
    Output("approved-table", "tooltip_data"),
    Output("score-table", "data"),
    Input("tabs", "value"),
    Input("refresh", "n_intervals"),
)
def update_track_record(tab, _):
    """Both track-record tables, every hold length (shortest hold, then cheapest range, first)."""
    if tab != "track":
        return no_update, no_update, no_update
    ok = pd.DataFrame()
    if APPROVED_FILE.exists():
        ok = pd.read_csv(APPROVED_FILE).rename(columns=lambda c: c.replace("_%", "_pct"))
        if "hold_days" not in ok:                   # from an older backtest.py: 10-day only
            ok["hold_days"] = 10
        ok = (ok.assign(_o=ok["bucket"].map(RANGE_ORDER))
                .sort_values(["hold_days", "_o", "strategy"]).drop(columns="_o"))
    sc = pd.DataFrame()
    if SCORE_FILE.exists():
        sc = pd.read_csv(SCORE_FILE).rename(columns=lambda c: c.replace(" %", "_pct"))
    approved = records(ok)
    return approved, way_tooltips(approved), records(sc)


def with_prices(picks):
    """Picks files from before buy/expected prices were saved: estimate them from the guide price."""
    if picks.empty or "predicted_pct" not in picks:
        return picks
    if "buy_price" not in picks:
        picks = picks.assign(buy_price=picks["guide_price"])
    if "expected_sell_price" not in picks:
        picks = picks.assign(expected_sell_price=(picks["buy_price"]
                                                  * (1 + picks["predicted_pct"] / 100) / 0.98).round(0))
    return picks


def with_confidence(picks, ok):
    """Each pick gets the confidence (and track record) of its price range and way of trading."""
    if picks.empty or ok.empty or "strategy" not in picks:
        return picks.assign(confidence=np.nan)
    cols = {"rank_corr": "confidence", "profit_pct": "track_profit", "win_pct": "track_win",
            "picks": "track_picks"}
    keep = ["bucket", "strategy", *cols, *[c for c in ("skill_lo", "skill_hi", "passed") if c in ok]]
    return picks.merge(ok[keep].rename(columns=cols), on=["bucket", "strategy"], how="left")


@app.callback(
    Output("flips-table", "data"),
    Output("flips-title", "children"),
    Output("flips-status", "children"),
    Input("flips-refresh", "n_clicks"),
    Input("flips-min", "value"),
    Input("flips-max", "value"),
    Input("flips-min-profit", "value"),
    Input("flips-max-invest", "value"),
    Input("refresh", "n_intervals"),
)
def update_flips(_clicks, low, high, min_profit, max_invest, _):
    note = ""
    if ctx.triggered_id == "flips-refresh":
        # runs flips.py: about 25 s the first time, a few seconds after (it caches hours)
        note = run_script(["flips.py"], timeout=600) or "flips refreshed just now"
    path = newest(FLIPS_DIR, "flips_*.csv")
    if path is None:
        return [], "No flips yet: press Refresh flips", note
    all_flips = read_notes_csv(path)
    df = in_price_range(all_flips, "instasell", low, high)     # price = what you'd buy at
    df = in_price_range(df, "potential_profit", min_profit, None)
    if "gp_to_invest" not in df:                                # file from an older flips.py
        df = df.assign(gp_to_invest=df["qty"] * df["instasell"])
    df = in_price_range(df, "gp_to_invest", None, max_invest)
    # the file name holds the UTC time flips.py ran: flips_2026-12-13_1600.csv
    when = (pd.to_datetime(path.stem[6:], format="%Y-%m-%d_%H%M")
            .tz_localize("UTC").tz_convert(data.TIMEZONE))
    shown = f"{len(df)} of {len(all_flips)}" if len(df) < len(all_flips) else f"{len(df)}"
    totals = (f" · invest {df['gp_to_invest'].sum():,.0f} gp, potential profit "
              f"{df['potential_profit'].sum():,.0f} gp" if not df.empty else "")
    title = (f"{shown} flips with a profit after tax{totals} · from the 24 hours before "
             f"{when:%b %d, %I:%M %p} · best case: assumes both offers fill")
    return records(df), title, note


@app.callback(
    Output("item", "value"),
    Output("tabs", "value"),
    Input("gainers", "active_cell"),
    Input("losers", "active_cell"),
    Input("summary", "active_cell"),
    Input("picks-table", "active_cell"),
    Input("flips-table", "active_cell"),
    State("summary", "data"),
)
def pick_item(gainer_cell, loser_cell, summary_cell, picks_cell, flips_cell, summary_rows):
    """Clicking an item's name in any table opens its price history."""
    if ctx.triggered_id == "summary" and summary_cell:
        if summary_cell["column_id"] not in ("gainer", "loser"):
            return no_update, no_update
        row = summary_rows[summary_cell["row"]]
        item = row.get(f"{summary_cell['column_id']}_id")
        return (item, "history") if item is not None else (no_update, no_update)
    cell = {"gainers": gainer_cell, "losers": loser_cell,
            "picks-table": picks_cell, "flips-table": flips_cell}.get(ctx.triggered_id)
    if not cell or cell.get("row_id") is None or cell.get("column_id") != "name":
        return no_update, no_update                 # only the item's name opens the chart
    try:
        item = ID_TYPE(cell["row_id"])              # picks/flips ids come from CSVs as numbers
    except (TypeError, ValueError):
        item = cell["row_id"]
    return item, "history"


@app.callback(
    Output("chart", "figure"),
    Input("item", "value"),
    Input("chart-period", "value"),
)
def update_chart(item_id, horizon):
    if not item_id:
        return empty_figure("Pick an item to see its price history")
    history = data.load_prices(days=HORIZONS[horizon], ids=[item_id]).sort_values("time")
    guide = data.load_guide_history(item_id, days=HORIZONS[horizon])
    if history.empty and guide.empty:
        return empty_figure("No trades saved for this item in this period")
    return price_figure(history, guide, names.get(item_id, f"Unknown item (id {item_id})"))


# ---------------------------------------------------------------- figures
def style_figure(fig):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=60, r=20, t=50, b=40),
                      hovermode="x unified",
                      hoverlabel=dict(bgcolor="white", font_color="black", namelength=-1),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right"))
    return fig


def empty_figure(message):
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(size=16, color="#8b949e"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style_figure(fig)


def price_figure(df, guide, name):
    """Hourly high/low trade prices + volume; daily guide price if saved."""
    volume = df["highPriceVolume"].fillna(0) + df["lowPriceVolume"].fillna(0)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.75, 0.25], vertical_spacing=0.04)
    if not guide.empty:
        fig.add_trace(go.Scatter(x=guide["time"], y=guide["price"], name="Guide price (daily)",
                                 mode="lines", line=dict(color="#d29922", width=2, dash="dot")),
                      row=1, col=1)
    fig.add_trace(go.Scatter(x=df["time"], y=df["avgHighPrice"], name="High (insta-buy)",
                             mode="lines", line=dict(color=GREEN, width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["time"], y=df["avgLowPrice"], name="Low (insta-sell)",
                             mode="lines", line=dict(color=RED, width=1.5)), row=1, col=1)
    fig.add_trace(go.Bar(x=df["time"], y=volume, name="Volume",
                         marker_color="#58a6ff", opacity=0.6), row=2, col=1)
    fig.update_yaxes(title_text="gp", tickformat=",d", row=1, col=1)
    fig.update_yaxes(title_text="trades", row=2, col=1)
    fig.update_layout(title=name, height=520)
    return style_figure(fig)

