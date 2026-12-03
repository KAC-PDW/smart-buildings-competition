#!/usr/bin/env python3
"""Screen several PolicyConfig variants over a handful of scenarios.

    python smart_buildings_toolkit/scripts/screen_configs.py \
        --scenarios building_train_1/fairbanks_1 building_train_5/denver_3 \
        --configs ablation_results/r6_v9_config.json ablation_results/v10_headroom11.json \
        --steps 1440 --workers 4

Unlike `run_experiment.py --mode ...`, this takes an arbitrary scenario list and
an arbitrary set of config JSONs, which is what tuning needs before spending a
five hour Kaggle run. Steps default to 1440 (5 days): enough to see a cold snap,
far cheaper than the 8640-step episode that the leaderboard uses.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

TOOLKIT_DIR = Path(__file__).resolve().parents[1]
if str(TOOLKIT_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLKIT_DIR))

from toolkit.paths import bootstrap  # noqa: E402

REPO_ROOT = bootstrap(TOOLKIT_DIR)


def run_one(job: dict) -> dict:
    """Worker: one (scenario, config) rollout. Kept import-light for spawn safety."""
    from toolkit.evaluator import run_rollout
    from toolkit.forecasters import PeriodicHeuristicForecaster
    from toolkit.policy_core import PolicyConfig

    config = PolicyConfig.load(Path(job["config"]))
    result, _ = run_rollout(
        Path(job["scenario"]),
        "screen",
        PeriodicHeuristicForecaster(),
        steps=job["steps"],
        config=config,
    )
    return {
        "config": job["config_name"],
        "scenario": f"{result.building}/{result.weather}",
        "mae": result.mae_vs_zero,
        "policy_wall_s": result.policy_wall_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen PolicyConfig variants")
    parser.add_argument("--scenarios", nargs="+", required=True, help="building/weather pairs")
    parser.add_argument("--configs", nargs="+", required=True, help="PolicyConfig JSON files")
    parser.add_argument("--steps", type=int, default=1440)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    scenarios_dir = REPO_ROOT / "smart_buildings" / "training_scenarios"
    scenario_paths = []
    for pair in args.scenarios:
        path = scenarios_dir / pair
        if not (path / "config.gin").exists():
            raise SystemExit(f"missing scenario: {path}")
        scenario_paths.append(path)

    jobs = [
        {
            "scenario": str(path),
            "config": str(Path(cfg).resolve()),
            "config_name": Path(cfg).stem,
            "steps": args.steps,
        }
        for cfg in args.configs
        for path in scenario_paths
    ]

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_one, jobs))

    names = [Path(cfg).stem for cfg in args.configs]
    scenarios = [f"{p.parent.name}/{p.name}" for p in scenario_paths]
    table = {name: {} for name in names}
    for row in results:
        table[row["config"]][row["scenario"]] = row["mae"]

    header = f"{'scenario':28s}" + "".join(f"{n[:16]:>17s}" for n in names)
    print(header)
    for scenario in scenarios:
        line = f"{scenario:28s}"
        for name in names:
            line += f"{table[name][scenario]:17.5f}"
        print(line)
    line = f"{'mean':28s}"
    for name in names:
        mean = sum(table[name][s] for s in scenarios) / len(scenarios)
        line += f"{mean:17.5f}"
    print(line)

    out = REPO_ROOT / "ablation_results" / "screen_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nsteps={args.steps} -> {out}")


if __name__ == "__main__":
    main()
