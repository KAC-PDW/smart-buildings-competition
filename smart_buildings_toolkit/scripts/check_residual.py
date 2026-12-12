"""Smoke check for the linear residual seam (docs/rl_design.md).

Zero weights must reproduce the base policy bit-for-bit (same total reward on
the deterministic simulator); a nonzero random vector must actually change
the trajectory (finite, different reward). Run:
    python smart_buildings_toolkit/scripts/check_residual.py
"""

from __future__ import annotations

import sys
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


def main() -> None:
    cfg = PolicyConfig.load(REPO_ROOT / "ablation_results" / "v12_hr1.1_config.json")
    scen = REPO_ROOT / "smart_buildings" / "training_scenarios" / "building_train_1" / "fairbanks_1"

    base, _ = run_rollout(scen, "shipped", PeriodicHeuristicForecaster(), steps=288, config=cfg)
    zero, _ = run_rollout(
        scen, "shipped", PeriodicHeuristicForecaster(), steps=288, config=cfg,
        residual_factory=lambda pol: LinearResidual(pol),
    )
    assert abs(base.total_reward - zero.total_reward) < 1e-9, (base.total_reward, zero.total_reward)

    rng = np.random.default_rng(0)
    w = rng.normal(0.0, 0.1, size=N_PARAMS)
    pert, _ = run_rollout(
        scen, "shipped", PeriodicHeuristicForecaster(), steps=288, config=cfg,
        residual_factory=lambda pol: LinearResidual(pol, weights=w),
    )
    assert np.isfinite(pert.total_reward)
    assert abs(pert.total_reward - base.total_reward) > 1e-6, "residual had no effect"
    print(f"base={base.total_reward:.4f} zero_residual={zero.total_reward:.4f} perturbed={pert.total_reward:.4f}")
    print("check_residual OK (zero == base, perturbed != base)")


if __name__ == "__main__":
    main()
