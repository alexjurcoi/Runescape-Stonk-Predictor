"""
app.py - RS3 Grand Exchange dashboard (Dash).

Run:   python app.py      then open http://127.0.0.1:8050 in a browser.
Tabs:
  Movers  reads the Parquet files written by collect.py (through data.py)
  Picks   today's picks from picks.py, the backtest's approved ranges, past picks' score;
          "Refresh picks" re-runs picks.py --redo; min/max price filter the table
  Flips   the newest flips.py table; "Refresh flips" runs flips.py (the only API call);
          min/max price filter the table
The price-history chart sits under the tabs: click an item in any table to see it.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update
from dash.dash_table.Format import Format, Group, Scheme, Sign
from plotly.subplots import make_subplots

import data

HORIZONS = {"1d": 1, "7d": 7, "14d": 14, "30d": 30, "90d": 90, "6m": 182}
GREEN, RED = "#3fb950", "#f85149"

GP = Format(group=Group.yes, precision=0, scheme=Scheme.fixed)       # 1,234,567
PCT = Format(precision=1, scheme=Scheme.fixed, sign=Sign.positive)   # +12.3

app = Dash(__name__, title="RS3 Stonks")

ROOT = Path(__file__).resolve().parent
PICKS_DIR = ROOT / "data" / "picks"
FLIPS_DIR = ROOT / "data" / "flips"
APPROVED_FILE = ROOT / "data" / "approved_ranges.csv"
SCORE_FILE = ROOT / "data" / "picks_score.csv"
DAILY_LOG = ROOT / "logs" / "daily.log"
TAB_STYLE = {"backgroundColor": "#161b22", "color": "#8b949e", "border": "none", "padding": "8px 16px"}
TAB_SELECTED = {**TAB_STYLE, "color": "#e6edf3", "borderBottom": "2px solid #1f6feb"}


# ---------------------------------------------------------------- layout pieces
def control(label, component):
    """A labelled input in the controls bar."""
    return html.Div([html.Label(label), component], className="control")


def dark_table(table_id, columns, pct_columns, left_columns, sortable=True, **extra):
    """A DataTable with the dashboard's dark styling; callbacks fill in the rows."""
    return dash_table.DataTable(
        **extra,
        id=table_id,
        columns=columns,
        sort_action="native" if sortable else "none",
        # keep the clicked cell readable (the table's built-in highlight is light blue)
        css=[{"selector": "td.cell--selected, td.focused",
              "rule": "background-color: #1f6feb !important; color: #ffffff !important;"},
             {"selector": "td.cell--selected *, td.focused *",
              "rule": "background-color: transparent !important; color: #ffffff !important;"}],
        style_as_list_view=True,
        style_table={"overflowX": "auto"},
        style_header={"backgroundColor": "#161b22", "fontWeight": "bold", "border": "none"},
        style_cell={"backgroundColor": "#0d1117", "color": "#e6edf3", "border": "none",
                    "padding": "6px 10px", "fontFamily": "inherit", "textAlign": "right"},
        style_cell_conditional=[{"if": {"column_id": c}, "textAlign": "left"} for c in left_columns],
        style_data_conditional=(
            [{"if": {"filter_query": f"{{{c}}} > 0", "column_id": c}, "color": GREEN} for c in pct_columns]
            + [{"if": {"filter_query": f"{{{c}}} < 0", "column_id": c}, "color": RED} for c in pct_columns]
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


def picks_table():
    """Today's picks (newest file from picks.py)."""
    return dark_table("picks-table", columns=[
        {"name": "Way", "id": "strategy"},
        {"name": "Range", "id": "bucket"},
        {"name": "Item", "id": "name"},
        {"name": "Guide price", "id": "guide_price", "type": "numeric", "format": GP},
        {"name": "Spread %", "id": "spread_pct", "type": "numeric", "format": PCT},
        {"name": "Traded/day", "id": "traded_per_day", "type": "numeric", "format": GP},
        {"name": "Buy limit", "id": "buy_limit", "type": "numeric", "format": GP},
        {"name": "Qty", "id": "qty", "type": "numeric", "format": GP},
        {"name": "GP to invest", "id": "gp_to_invest", "type": "numeric", "format": GP},
        {"name": "Predicted %", "id": "predicted_pct", "type": "numeric", "format": PCT},
        {"name": "Expected profit", "id": "expected_gp_profit", "type": "numeric", "format": GP},
    ], pct_columns=["predicted_pct"], left_columns=["strategy", "bucket", "name"], page_size=25)


def approved_table():
    """The ranges (and way of trading) the backtest approved for picks.py."""
    return dark_table("approved-table", columns=[
        {"name": "Range", "id": "bucket"},
        {"name": "Way", "id": "strategy"},
        {"name": "Passed test", "id": "passed"},
        {"name": "Profit %", "id": "profit_pct", "type": "numeric", "format": PCT},
        {"name": "Win %", "id": "win_pct", "type": "numeric", "format": Format(precision=0, scheme=Scheme.fixed)},
        {"name": "Picks", "id": "picks", "type": "numeric", "format": GP},
        {"name": "Skill", "id": "rank_corr", "type": "numeric", "format": Format(precision=2, scheme=Scheme.fixed)},
    ], pct_columns=["profit_pct"], left_columns=["bucket", "strategy", "passed"], sortable=False)


def score_table():
    """How real past picks did, once their 10 days were up (saved by picks.py)."""
    return dark_table("score-table", columns=[
        {"name": "Range", "id": "range"},
        {"name": "Picks", "id": "picks", "type": "numeric", "format": GP},
        {"name": "Profit %", "id": "profit_pct", "type": "numeric", "format": PCT},
        {"name": "Win %", "id": "win_pct", "type": "numeric", "format": Format(precision=0, scheme=Scheme.fixed)},
        {"name": "Weeks", "id": "weeks", "type": "numeric"},
    ], pct_columns=["profit_pct"], left_columns=["range"], sortable=False)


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
        {"name": "Potential profit", "id": "potential_profit", "type": "numeric", "format": GP},
        {"name": "Last trade (h ago)", "id": "last_trade_h_ago", "type": "numeric",
         "format": Format(precision=1, scheme=Scheme.fixed)},
    ], pct_columns=["profit", "roi_pct", "potential_profit"], left_columns=["name"], page_size=25)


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
    """Run one of the project's scripts with this Python; '' if fine, else its last error line."""
    run = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True,
                         timeout=timeout)
    if run.returncode == 0:
        return ""
    lines = (run.stderr or run.stdout).strip().splitlines()
    return f"{args[0]} failed: {lines[-1] if lines else 'no output'}"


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

app.layout = html.Div(className="page", children=[
    html.H1("RS3 Grand Exchange movers"),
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
                html.Button("Refresh picks", id="picks-refresh", n_clicks=0,
                            title="Re-run picks.py --redo: retrains the models on the latest "
                                  "data from update.py and replaces today's picks (a few minutes)"),
                control("Min price (gp)", dcc.Input(id="picks-min", type="number", min=0,
                                                    placeholder="any", debounce=True)),
                control("Max price (gp)", dcc.Input(id="picks-max", type="number", min=0,
                                                    placeholder="any", debounce=True)),
            ]),
            html.Div(id="picks-status", className="status"),
            dcc.Loading(html.Div(className="card", children=[html.H2(id="picks-title"),
                                                             picks_table()])),
            html.Div(className="tables", children=[
                html.Div([html.H2("Where picks come from: backtest results (10-day)"), approved_table()], className="card"),
                html.Div([html.H2("How past picks did (real, after all costs)"), score_table()],
                         className="card"),
            ]),
        ]),

        dcc.Tab(label="Flips", value="flips", style=TAB_STYLE, selected_style=TAB_SELECTED, children=[
            html.Div(className="controls", children=[
                html.Button("Refresh flips", id="flips-refresh", n_clicks=0,
                            title="Re-run flips.py on the last 24 hours of trades"),
                control("Min price (gp)", dcc.Input(id="flips-min", type="number", min=0,
                                                    placeholder="any", debounce=True)),
                control("Max price (gp)", dcc.Input(id="flips-max", type="number", min=0,
                                                    placeholder="any", debounce=True)),
            ]),
            html.Div(id="flips-status", className="status"),
            dcc.Loading(html.Div(className="card", children=[html.H2(id="flips-title"), flips_table()])),
        ]),
    ]),

    html.Div(className="card", children=[
        html.H2("Price history"),
        dcc.Dropdown(id="item", options=[{"label": n, "value": i} for i, n in names.items()],
                     placeholder="Search any item, or click an item above", className="item-search"),
        dcc.Graph(id="chart", config={"displaylogo": False}),
    ]),

    dcc.Interval(id="refresh", interval=10 * 60 * 1000),   # re-check for new data every 10 min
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
        return [], "No data saved yet. Is collect.py running?"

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
    Output("approved-table", "data"),
    Output("score-table", "data"),
    Output("picks-status", "children"),
    Input("picks-refresh", "n_clicks"),
    Input("picks-min", "value"),
    Input("picks-max", "value"),
    Input("refresh", "n_intervals"),
)
def update_picks(_clicks, low, high, _):
    status = last_daily_run()
    if ctx.triggered_id == "picks-refresh":
        # retrains both models and replaces today's picks: a few minutes
        error = run_script(["picks.py", "--redo"], timeout=3600)
        status = error or "picks refreshed just now (using the data from the last update.py)"
    path = newest(PICKS_DIR, "picks_*.csv")
    if path is None:
        picks, title = [], "No picks yet: press Refresh picks (or wait for the daily task)"
    else:
        all_picks = read_notes_csv(path)
        df = in_price_range(all_picks, "guide_price", low, high)
        if all_picks.empty:
            picks, title = [], f"Picks for {path.stem[6:]}: none passed the filters today"
        elif df.empty:
            picks, title = [], f"Picks for {path.stem[6:]}: none in this price range"
        else:
            picks = records(df)
            r = df.iloc[0]
            shown = f"{len(df)} of {len(all_picks)}" if len(df) < len(all_picks) else f"{len(df)}"
            title = (f"Picks for {r['date']}: buy on {r['buy_on']}, sell on {r['sell_on']} "
                     f"· {shown} picks · invest {df['gp_to_invest'].sum():,.0f} gp, "
                     f"expected profit {df['expected_gp_profit'].sum():,.0f} gp")
    approved = (records(pd.read_csv(APPROVED_FILE).rename(columns=lambda c: c.replace("_%", "_pct")))
                if APPROVED_FILE.exists() else [])
    score = (records(pd.read_csv(SCORE_FILE).rename(columns=lambda c: c.replace(" %", "_pct")))
             if SCORE_FILE.exists() else [])
    if not score:
        status += " · no past picks scored yet (each needs its 10 days)"
    return picks, title, approved, score, status


@app.callback(
    Output("flips-table", "data"),
    Output("flips-title", "children"),
    Output("flips-status", "children"),
    Input("flips-refresh", "n_clicks"),
    Input("flips-min", "value"),
    Input("flips-max", "value"),
    Input("refresh", "n_intervals"),
)
def update_flips(_clicks, low, high, _):
    note = ""
    if ctx.triggered_id == "flips-refresh":
        # runs flips.py: about 25 s the first time, a few seconds after (it caches hours)
        note = run_script(["flips.py"], timeout=600) or "flips refreshed just now"
    path = newest(FLIPS_DIR, "flips_*.csv")
    if path is None:
        return [], "No flips yet: press Refresh flips", note
    all_flips = read_notes_csv(path)
    df = in_price_range(all_flips, "instasell", low, high)     # price = what you'd buy at
    # the file name holds the UTC time flips.py ran: flips_2026-12-13_1600.csv
    when = (pd.to_datetime(path.stem[6:], format="%Y-%m-%d_%H%M")
            .tz_localize("UTC").tz_convert(data.TIMEZONE))
    shown = f"{len(df)} of {len(all_flips)}" if len(df) < len(all_flips) else f"{len(df)}"
    title = (f"{shown} flips with a profit after tax, from the 24 hours before "
             f"{when:%b %d, %I:%M %p} · best case: assumes both offers fill")
    return records(df), title, note


@app.callback(
    Output("item", "value"),
    Input("gainers", "active_cell"),
    Input("losers", "active_cell"),
    Input("summary", "active_cell"),
    Input("picks-table", "active_cell"),
    Input("flips-table", "active_cell"),
    State("summary", "data"),
)
def pick_item(gainer_cell, loser_cell, summary_cell, picks_cell, flips_cell, summary_rows):
    """Clicking an item in any table selects it for the chart."""
    if ctx.triggered_id == "summary" and summary_cell:
        row = summary_rows[summary_cell["row"]]
        side = "loser" if summary_cell["column_id"].startswith("loser") else "gainer"
        return row.get(f"{side}_id", no_update)
    cell = {"gainers": gainer_cell, "losers": loser_cell,
            "picks-table": picks_cell, "flips-table": flips_cell}.get(ctx.triggered_id)
    if not cell or cell.get("row_id") is None:
        return no_update
    try:
        return ID_TYPE(cell["row_id"])         # picks/flips ids come from CSVs as numbers
    except (TypeError, ValueError):
        return cell["row_id"]


@app.callback(
    Output("chart", "figure"),
    Input("item", "value"),
    Input("horizon", "value"),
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
    """Hourly high/low trade prices + volume; daily guide price (from backfill.py) if saved."""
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


if __name__ == "__main__":
    app.run(debug=True)