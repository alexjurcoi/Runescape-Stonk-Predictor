# RS3 Stonks

A Windows desktop app that tracks RuneScape 3 Grand Exchange prices and looks for items
worth buying. It shows:

- **Movers:** which items rose or fell the most over the last day, week, month and more.
- **Picks:** items a model expects to gain over a 5, 10, 15 or 30 day hold, with the
  price to buy at, the expected sale price, and how confident the model is.
- **Flips:** items you can buy and resell within a day for a profit after tax.
- **Track record:** how well picks have done in past tests and in real use.
- **Price history:** a price and volume chart for any item.

> Picks are estimates from past prices, not guarantees. Only invest gp you're fine losing.

## Install

1. Download `RS3-Stonks-Setup-<version>.exe` from the
   [latest release](https://github.com/alexjurcoi/Runescape-Stonk-Predictor/releases/latest).
2. Run it. Windows may say **"Windows protected your PC"**, because the installer isn't
   code-signed. Click **More info**, then **Run anyway**.
3. Enter your RuneScape name and an email address. The RuneScape Wiki asks every program
   that uses its price data to say who is using it, so it can get in touch if something
   goes wrong. They're saved only on your PC and sent only to the wiki's price service.
4. Open **RS3 Stonks** from the Start menu or desktop.

No admin rights or Python needed. The app window uses Microsoft WebView2, which comes with
Windows 11 and most Windows 10 PCs. If the app won't open, install the free
[WebView2 Runtime](https://developer.microsoft.com/microsoft-edge/webview2/).

### First run

Right after installing, the app starts downloading price history in the background. This
takes a few hours. Recent prices appear within the hour, and picks show up once the first
full run finishes.

After that, two scheduled tasks keep everything current without the app being open:

| Task | When | What it does |
|---|---|---|
| RS3 Stonks Collector | Every hour, and when you log in | Saves the latest prices |
| RS3 Stonks Daily | Every morning | Updates the data, re-checks the track record, makes today's picks |

### Updating

Download the newer Setup from [Releases](https://github.com/alexjurcoi/Runescape-Stonk-Predictor/releases/latest)
and run it. It installs over the old version and keeps your data and settings.

### Uninstalling

Use **Settings → Apps** in Windows. The uninstaller removes the scheduled tasks and asks
whether to delete your downloaded price data as well.

Your data lives in `%LOCALAPPDATA%\RS3 Stonks`, separate from the program itself.

## How it works

1. **Prices.** Every hour the app saves each item's instant-buy and instant-sell price and
   how many trades happened, from the RuneScape Wiki. Long-term daily prices come from
   Weird Gloop.
2. **Model.** A gradient-boosted tree model (scikit-learn) ranks items by how much they're
   likely to gain over each hold length, using recent price trends, volatility and trading
   volume. It's retrained every day.
3. **Track record.** A walk-forward backtest replays the past: train on the data up to a
   given day, pick items, then check what really happened. Each price range only gets picks
   if it made money after costs in that test.
4. **Costs.** All profits count the 2% Grand Exchange tax and the gap between buy and sell
   prices. Items under 100 gp, items less than 30 days old, and items that trade too rarely
   are skipped.

**Ways to trade:**
- **Instant:** buy at the instant-buy price, sell at the instant-sell price. Fills fast, but
  you pay the gap between the two.
- **Patient:** place your buy offer at the low price and your sell offer at the high price,
  and wait for them to fill. Slower, but you earn that gap instead.

The **confidence** number is the model's rank correlation in past tests: how well its
order of best-to-worst items matched what really happened. 0 is no better than chance; 1
is perfect.

## Running from source

Built and tested on Python 3.13.

```powershell
git clone https://github.com/alexjurcoi/Runescape-Stonk-Predictor
cd Runescape-Stonk-Predictor
python -m pip install -r requirements.txt
```

Set your User-Agent, either in a `settings.json` in the project folder:
```json
{ "user_agent": "RS3 Stonks (RSN: YourName; contact: you@example.com)" }
```
or with the `RS3_USER_AGENT` environment variable. Then:

```powershell
python main.py              # open the app
python main.py --daily      # update data, backtest, make picks
```

Other jobs:

| Command | What it does |
|---|---|
| `--collect` | Save the latest hourly prices |
| `--update` | Bring all price data up to date (`--long` adds history from 2019) |
| `--backtest` | Rebuild the track record (`--diagnose` explains what got filtered) |
| `--picks` | Make today's picks (`--redo` to replace today's file) |
| `--flips` | Find flips from the last 24 hours |
| `--serve` | Open the app in your web browser instead of its own window |
| `--version` | Print the version |

From source, data is kept in the project folder (`data/`, `models/`, `logs/`), which git
ignores. Set `RS3_STONKS_HOME` to keep it somewhere else.

### Project layout

```
main.py              starts the app and every job
stonks/
  download.py        fetches prices from the wiki and Weird Gloop
  build_dataset.py   turns prices into model features
  core.py            shared rules: costs, filters, what counts as a good trade
  backtest.py        the track record
  picks.py           today's picks
  flips.py           today's flips
  dashboard.py       the app's pages (Dash)
  config.py          where files live, the User-Agent
assets/              the app's styling
installer/           PyInstaller and Inno Setup build files
```

### Building a release

1. Bump `VERSION` in `stonks/__init__.py`.
2. Commit and push.
3. Build the installer (needs PyInstaller and [Inno Setup 6](https://jrsoftware.org/isinfo.php)):
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\installer\build.ps1
   ```
   This makes `dist\RS3-Stonks-Setup-<version>.exe`.
4. Make a new GitHub release tagged `v<version>` and attach that file.

## Data sources

- [RuneScape Wiki real-time prices](https://runescape.wiki/w/RuneScape:Real-time_Prices)
- [Weird Gloop](https://api.weirdgloop.org) Grand Exchange history

Thanks to both for keeping these free. The app sends at most one request per second and
identifies itself on every request, as both services ask.

RuneScape is a trademark of Jagex Ltd. This project isn't affiliated with or endorsed by
Jagex.
