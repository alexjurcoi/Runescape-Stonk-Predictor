"""
app.py - RS3 Grand Exchange dashboard (Dash).

Run:   python app.py      then open http://127.0.0.1:8050 in a browser.
Reads the Parquet files written by collect.py (through data.py); never calls the API.
"""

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


# ---------------------------------------------------------------- layout pieces
def control(label, component):
    """A labelled input in the controls bar."""
    return html.Div([html.Label(label), component], className="control")


def dark_table(table_id, columns, pct_columns, left_columns, sortable=True):
    """A DataTable with the dashboard's dark styling; callbacks fill in the rows."""
    return dash_table.DataTable(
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


names = data.item_names()

app.layout = html.Div(className="page", children=[
    html.H1("RS3 Grand Exchange movers"),
    html.Div(id="status", className="status"),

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
    Output("item", "value"),
    Input("gainers", "active_cell"),
    Input("losers", "active_cell"),
    Input("summary", "active_cell"),
    State("summary", "data"),
)
def pick_item(gainer_cell, loser_cell, summary_cell, summary_rows):
    """Clicking an item in any table selects it for the chart."""
    if ctx.triggered_id == "summary" and summary_cell:
        row = summary_rows[summary_cell["row"]]
        side = "loser" if summary_cell["column_id"].startswith("loser") else "gainer"
        return row.get(f"{side}_id", no_update)
    cell = gainer_cell if ctx.triggered_id == "gainers" else loser_cell
    return cell["row_id"] if cell else no_update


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