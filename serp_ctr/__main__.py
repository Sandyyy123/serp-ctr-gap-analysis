"""Command line: python -m serp_ctr [--input gsc.csv] --out report.html --csv scored.csv"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from .analysis import run_all
from .report import render
from .simulate import simulate, validate


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SERP CTR gap analysis")
    ap.add_argument("--input", help="coded Search Console CSV; omit to use simulated demo data")
    ap.add_argument("--out", default="ctr_gap_report.html", help="HTML report path")
    ap.add_argument("--csv", default="ctr_gap_scored.csv", help="per-query scored CSV path")
    ap.add_argument("--data-out", help="also save the input data used (CSV)")
    ap.add_argument("--n-sim", type=int, default=10000, help="Monte Carlo draws per query")
    ap.add_argument("--seed", type=int, default=20261218, help="seed for simulated data")
    ap.add_argument("--niche", default="home fitness (example)")
    a = ap.parse_args(argv)
    try:
        raw = pd.read_csv(a.input) if a.input else simulate(seed=a.seed)
        df = validate(raw)
    except (ValueError, FileNotFoundError) as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return 2
    if a.data_out:
        raw.to_csv(a.data_out, index=False)
    res = run_all(df, n_sim=a.n_sim)
    res["gaps"].sort_values("gap_pp").to_csv(a.csv, index=False)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(render(res, niche=a.niche, n_sim=a.n_sim))
    print(f"report: {a.out}\nscored queries: {a.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
