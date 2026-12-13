# RS3 Stonks

A desktop app for RuneScape 3's Grand Exchange: price movers, model-based picks for
5- to 30-day holds (with each price range's track record), and flips.

**Install:** download `RS3-Stonks-Setup-<version>.exe` from
[Releases](https://github.com/alexjurcoi/Runescape-Stonk-Predictor/releases) and run it.
Setup asks for your RuneScape name and an email: the RuneScape Wiki's price service asks
every program to say who is using it, and they're only sent there. The first download of
price history runs in the background and takes a few hours; prices appear within the hour.

Prices come from the [RuneScape Wiki](https://runescape.wiki/w/RuneScape:Real-time_Prices)
real-time prices and [Weird Gloop](https://api.weirdgloop.org)'s guide-price history.
Picks are estimates from past data, not financial advice (even for gp).

## Development

```
python -m pip install -r requirements.txt
python main.py                 # the app (see main.py for the jobs: --collect, --daily, ...)
```
Running from source keeps the data in this folder (`data/`, `models/`, `logs/`). Put your
User-Agent in `settings.json` here, or the `RS3_USER_AGENT` environment variable.

**Release:** bump `VERSION` in `stonks/__init__.py`, run
`powershell -ExecutionPolicy Bypass -File .\installer\build.ps1`, and upload
`dist\RS3-Stonks-Setup-<version>.exe` to a new GitHub release.
