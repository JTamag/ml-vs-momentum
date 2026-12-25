"""The demo: ridge picks winners among 49 groups of US companies, 1950 to 1999. It needs no keys.

It repeats ridge's part of experiment 9 with the same code (industries.py). Every month ridge ranks the groups
by what their prices did over the last year, and the best ten are held. Every December it is retrained on
earlier months only. The first time, two free files (about 4 MB) are downloaded from Kenneth French's website.

The years from 2000 on were for one final run, so the demo does not run them again: it shows that run's saved
result. It writes nothing to results/, because it is not a new experiment.

Run: python demo.py       about a minute; draws figures/demo.png
"""
from __future__ import annotations

import pandas as pd

from mvm import charts as CH
from mvm import config as C
from mvm.experiments import industries as IND
from mvm.sources import data as D

STRATEGIES = {"Ridge (20 bps)": "Ridge, the 10 it likes most",
              "Momentum (with costs)": "Momentum, the 10 that rose most",
              "Equal weight (with costs)": "Equal weight, every group"}


def main() -> None:
    print("Reading what 49 groups of US companies earned every day (the first time, this downloads about 4 MB)...")
    returns = IND.load_groups()
    print("Ridge ranks them every month from 1950 to 1999, always trained on earlier months only...")
    out = IND.study(returns, D.daily_cash(returns.index), *IND.TEST, models=("ridge",))

    fifths, ridge = out["fifths"]["Ridge"], out["models"]["Ridge"]
    print("\nWhat each fifth of its ranking earned a year before costs, from the least to the most liked:")
    print("  " + "  ".join(f"{earned:.0%}" for earned in fifths))
    saved, final = (pd.read_csv(folder / "stats.csv", index_col="strategy")["cagr"]
                    for folder in (CH.INDUSTRIES, CH.INDUSTRIES_FINAL))
    table = pd.DataFrame({"1950-1999, now": out["stats"]["CAGR"], "1950-1999, saved": saved, "2000-2026, saved": final})
    print("\nWhat each strategy earned a year after costs:")
    print(table.loc[list(STRATEGIES)].rename(index=STRATEGIES).to_string(float_format="{:.1%}".format))
    print(f"\nVerdict for 1950 to 1999: {ridge['verdict']}")
    print(f"Since 2000, tested once: {CH.snapshot(CH.INDUSTRIES_FINAL)['headline']}")

    C.FIG_DIR.mkdir(exist_ok=True)
    CH.winners_staircase(fifths).savefig(C.FIG_DIR / "demo.png", dpi=200)
    print(f"\nPicture: {C.FIG_DIR / 'demo.png'}")


if __name__ == "__main__":
    main()
