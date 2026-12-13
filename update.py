"""
update.py - one command to bring all the data up to date. Run once a day,
before picks.py. (collect.py keeps running on its own every hour.)

Steps:
  1. fetch_trade_history.py           new hours of trade prices (to yesterday)
  2. fetch_all_history.py --no-filter guide-price history for any NEW items
  3. build_dataset.py --all-items     rebuild data/dataset_all.parquet (2026)
  4. (with --long) build_dataset.py --all-items --from 2019-01-01
                                      rebuild data/dataset_long.parquet, for
                                      backtest.py's 90/180-day test. Heavy:
                                      several GB of memory; only needed when
                                      you want to re-run the long backtest.

Run:  python update.py
      python update.py --long
"""
import subprocess
import sys
import time

STEPS = [
    ("new trade prices", ["fetch_trade_history.py"]),
    ("history for new items", ["fetch_all_history.py", "--no-filter"]),
    ("dataset (2026)", ["build_dataset.py", "--all-items"]),
]
LONG_STEP = ("long dataset (2019 on)", ["build_dataset.py", "--all-items",
                                        "--from", "2019-01-01", "--out", "dataset_long.parquet"])


def main():
    steps = STEPS + ([LONG_STEP] if "--long" in sys.argv else [])
    for k, (label, cmd) in enumerate(steps, 1):
        print(f"\n=== [{k}/{len(steps)}] {label} ===")
        t0 = time.time()
        # sys.executable is this same Python (the .venv), so the steps use the same packages
        result = subprocess.run([sys.executable, *cmd])
        if result.returncode != 0:
            sys.exit(f"step '{label}' failed; fix it and re-run update.py")
        print(f"({time.time() - t0:.0f}s)")
    print("\nall data up to date")


if __name__ == "__main__":
    main()
