"""
update.py - one command to bring all the data up to date. (collect.py keeps
running on its own every hour.)

Steps:
  1. fetch_trade_history.py           new hours of trade prices (to yesterday)
  2. fetch_all_history.py --no-filter guide-price history for any NEW items
  3. build_dataset.py --all-items     rebuild data/dataset_all.parquet (2026)
  (with --long) build_dataset.py --all-items --from 2019-01-01
                                      rebuild data/dataset_long.parquet, for
                                      backtest.py --long. Heavy: several GB of
                                      memory; only needed for the 90/180-day test.
  (with --daily) then backtest.py and picks.py: the whole daily routine. This is
                 what the scheduled task runs (register_daily.ps1). Everything is
                 written to logs/daily.log as well as the screen.

Run:  python update.py
      python update.py --daily
      python update.py --long
"""
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "logs" / "daily.log"

STEPS = [
    ("new trade prices", ["fetch_trade_history.py"]),
    ("history for new items", ["fetch_all_history.py", "--no-filter"]),
    ("dataset (2026)", ["build_dataset.py", "--all-items"]),
]
LONG_STEP = ("long dataset (2019 on)", ["build_dataset.py", "--all-items",
                                        "--from", "2019-01-01", "--out", "dataset_long.parquet"])
DAILY_STEPS = [
    ("backtest (which ranges to pick in)", ["backtest.py"]),
    ("today's picks", ["picks.py"]),
]


def say(text, log):
    if sys.stdout is not None:          # None when run by the scheduled task (pythonw)
        print(text, flush=True)
    if log:
        log.write(text + "\n")
        log.flush()


def main():
    steps = (STEPS + ([LONG_STEP] if "--long" in sys.argv else [])
             + (DAILY_STEPS if "--daily" in sys.argv else []))
    log = None
    if "--daily" in sys.argv:
        LOG.parent.mkdir(exist_ok=True)
        log = open(LOG, "a", encoding="utf-8")
    say(f"\n##### {datetime.now():%Y-%m-%d %H:%M} update.py {' '.join(sys.argv[1:])}", log)

    for k, (label, cmd) in enumerate(steps, 1):
        say(f"\n=== [{k}/{len(steps)}] {label} ===", log)
        t0 = time.time()
        # sys.executable is this same Python (the .venv), so the steps use the same packages
        proc = subprocess.Popen([sys.executable, "-u", str(ROOT / cmd[0]), *cmd[1:]], cwd=ROOT,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            say(line.rstrip("\n"), log)
        if proc.wait() != 0:
            say(f"step '{label}' failed; fix it and re-run update.py", log)
            sys.exit(1)
        say(f"({time.time() - t0:.0f}s)", log)
    say("\nall done", log)


if __name__ == "__main__":
    main()