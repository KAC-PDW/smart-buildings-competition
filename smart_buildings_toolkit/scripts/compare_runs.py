#!/usr/bin/env python3
"""Compare two ablation_summary.csv files from run_experiment.py.

    python smart_buildings_toolkit/scripts/compare_runs.py \
        --baseline ablation_results/kaggle_official30_v3/ablation_results/ablation_summary.csv \
        --candidate ablation_results/kaggle_official30_v4/ablation_results/ablation_summary.csv

Prints official-30 mean MAE, unseen_diverse mean MAE, per-city means, the
biggest gains/regressions per scenario, and how many scenarios improved.
Read-only: it never writes files.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path


def load(path: Path) -> dict[str, list[dict[str, str]]]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    out: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        row["mae"] = float(row["mae_vs_zero"])
        out.setdefault(row["split"], []).append(row)
    return out


def mean_mae(rows: list[dict[str, str]]) -> float:
    return statistics.mean(row["mae"] for row in rows)


def city_means(rows: list[dict[str, str]]) -> dict[str, float]:
    cities: dict[str, list[float]] = {}
    for row in rows:
        cities.setdefault(row["weather"].rsplit("_", 1)[0], []).append(row["mae"])
    return {city: statistics.mean(values) for city, values in sorted(cities.items())}


def pct(new: float, old: float) -> str:
    if old == 0:
        return "n/a"
    return f"{100.0 * (new - old) / old:+.2f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two ablation runs")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    base = load(args.baseline)
    cand = load(args.candidate)

    for split in ("shipped", "unseen_diverse"):
        if split not in base or split not in cand:
            continue
        b, c = mean_mae(base[split]), mean_mae(cand[split])
        print(f"[{split}] n={len(cand[split])} baseline={b:.6f} candidate={c:.6f} "
              f"delta={c - b:+.6f} ({pct(c, b)})")

    if "shipped" in base and "shipped" in cand:
        b_city = city_means(base["shipped"])
        c_city = city_means(cand["shipped"])
        print("\nper city:")
        for city in sorted(set(b_city) & set(c_city)):
            print(f"  {city:10s} {b_city[city]:.6f} -> {c_city[city]:.6f}  {pct(c_city[city], b_city[city])}")

        b_map = {f"{r['building']}/{r['weather']}": r["mae"] for r in base["shipped"]}
        c_map = {f"{r['building']}/{r['weather']}": r["mae"] for r in cand["shipped"]}
        deltas = sorted(((c_map[k] - b_map[k], k) for k in c_map if k in b_map), reverse=True)
        improved = sum(1 for delta, _ in deltas if delta < 0)
        print(f"\nscenarios improved: {improved}/{len(deltas)}")
        print("regressions:")
        for delta, key in deltas[: args.top]:
            print(f"  {delta:+.6f}  {key}")
        print("gains:")
        for delta, key in deltas[-args.top:]:
            print(f"  {delta:+.6f}  {key}")

    for name, rows in (("baseline", base), ("candidate", cand)):
        if "shipped" in rows:
            wall = sum(float(row["policy_wall_s"]) for row in rows["shipped"])
            print(f"{name} policy wall (shipped): {wall:.1f}s")


if __name__ == "__main__":
    main()
