"""Fidelity calibration for residual training (docs/rl_design.md section 8.1).

Evaluates 16 weight vectors (zero + 15 seeded perturbations) at both 1440 and
8640 steps on four scenarios and reports the Spearman rank correlation between
fidelities. Short-horizon screening is only trustworthy for CMA updates if
rho is high (rule of thumb >= 0.7). Every completed rollout is appended to
ablation_results/fidelity_calibration_partial.jsonl immediately, so an
interrupted run still leaves usable paired data.

    python smart_buildings_toolkit/scripts/calibrate_fidelity.py --workers 4
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

TOOLKIT_DIR = Path(__file__).resolve().parents[1]
if str(TOOLKIT_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLKIT_DIR))

from toolkit.paths import bootstrap  # noqa: E402

REPO_ROOT = bootstrap(TOOLKIT_DIR)

from toolkit.evaluator import run_rollout  # noqa: E402
from toolkit.forecasters import PeriodicHeuristicForecaster  # noqa: E402
from toolkit.policy_core import PolicyConfig  # noqa: E402
from toolkit.residual import N_PARAMS, LinearResidual  # noqa: E402

SCENARIOS = [
    "building_train_1/fairbanks_1",
    "building_train_5/denver_3",
    "building_train_8/atlanta_1",
    "building_train_1/phoenix_5",
]


def _one(task):
    wi, scen_rel, weights, steps = task
    cfg = PolicyConfig.load(REPO_ROOT / "ablation_results" / "v12_hr1.1_config.json")
    scen = REPO_ROOT / "smart_buildings" / "training_scenarios" / Path(scen_rel)
    if weights is None:
        res, _ = run_rollout(scen, "shipped", PeriodicHeuristicForecaster(), steps=steps, config=cfg)
    else:
        w = np.asarray(weights, dtype=np.float64)
        res, _ = run_rollout(
            scen, "shipped", PeriodicHeuristicForecaster(), steps=steps, config=cfg,
            residual_factory=lambda pol: LinearResidual(pol, weights=w),
        )
    return wi, scen_rel, steps, res.mae_vs_zero


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    def ranks(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x)
        r = np.empty_like(order, dtype=np.float64)
        r[order] = np.arange(len(x))
        return r

    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description="1440 vs 8640 fidelity Spearman calibration")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-perturb", type=int, default=15)
    parser.add_argument("--sigma", type=float, default=0.15)
    args = parser.parse_args()

    rng = np.random.default_rng(20261212)
    weight_sets: list[np.ndarray | None] = [None] + [
        rng.normal(0.0, args.sigma, size=N_PARAMS) for _ in range(args.n_perturb)
    ]

    # Interleave fidelities per weight so partial runs still yield paired data.
    tasks = []
    for wi, w in enumerate(weight_sets):
        for steps in (1440, 8640):
            for scen in SCENARIOS:
                tasks.append((wi, scen, None if w is None else w.tolist(), steps))
    print(f"{len(tasks)} rollouts ({len(weight_sets)} weights x {len(SCENARIOS)} scenarios x 2 fidelities)")

    scores: dict[tuple[int, int], list[float]] = {}
    partial_path = REPO_ROOT / "ablation_results" / "fidelity_calibration_partial.jsonl"
    partial_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[tuple[int, str, int], float] = {}
    if partial_path.exists():
        for line in partial_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["wi"], r["scen"], r["steps"])] = r["mae"]
    for (wi, scen_rel, steps), mae in done.items():
        scores.setdefault((wi, steps), []).append(mae)
    total = len(tasks)
    tasks = [t for t in tasks if (t[0], t[1], t[3]) not in done]
    print(f"resuming: {len(done)} done, {len(tasks)} remaining of {total}")
    with partial_path.open("a", encoding="utf-8") as pf, ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (wi, scen_rel, steps, mae) in enumerate(ex.map(_one, tasks)):
            scores.setdefault((wi, steps), []).append(mae)
            pf.write(json.dumps({"wi": wi, "scen": scen_rel, "steps": steps, "mae": mae}) + "\n")
            pf.flush()
            print(f"[{len(done) + i + 1}/{total}] {scen_rel} steps={steps} mae={mae:.5f}", flush=True)

    both = [i for i in range(len(weight_sets)) if (i, 1440) in scores and (i, 8640) in scores]
    lo = np.array([np.mean(scores[(i, 1440)]) for i in both])
    hi = np.array([np.mean(scores[(i, 8640)]) for i in both])
    rho = _spearman(lo, hi) if len(both) >= 3 else float("nan")
    out = {
        "n_weights": len(weight_sets),
        "sigma": args.sigma,
        "scenarios": SCENARIOS,
        "paired_weights": both,
        "mae_1440": lo.tolist(),
        "mae_8640": hi.tolist(),
        "spearman_rho": rho,
    }
    (REPO_ROOT / "ablation_results" / "fidelity_calibration.json").write_text(json.dumps(out, indent=2))
    print(f"Spearman rho (1440 vs 8640, n={len(both)}) = {rho:.3f}")
    print("screening trustworthy" if rho >= 0.7 else "screening NOT trustworthy; train at 8640 only")


if __name__ == "__main__":
    main()
