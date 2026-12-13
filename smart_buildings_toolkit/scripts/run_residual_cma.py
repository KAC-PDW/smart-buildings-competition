"""Residual-weight CMA-ES training runner (docs/rl_design.md sections 4, 5, 8).

Searches the 37 LinearResidual weights on top of the shipped V12 base config.
Objective: mean mae_vs_zero over the TRAIN scenarios at --steps. The zero
vector (exactly the base policy) is evaluated first and kept in the candidate
pool, so the final pick can never be worse than the base on the search
objective. Every evaluated candidate is appended to
ablation_results/residual_cma_trials.jsonl as it completes, so a killed kernel
still leaves the best-so-far usable. After the search, the best weights and
the zero baseline are re-evaluated at --confirm-steps on train AND val
(buildings held out from training) for the promotion gate in section 5.

    python smart_buildings_toolkit/scripts/run_residual_cma.py --workers 4
    python smart_buildings_toolkit/scripts/run_residual_cma.py --selfcheck

Why no Optuna/pycma: neither is installed locally or declared in pyproject,
and the Kaggle training notebook installs with --no-deps, so an external
optimizer dependency is a needless failure mode. This is a compact NumPy
(mu/mu_w, lambda)-CMA-ES (Hansen's standard equations with CSA step-size
control and rank-mu covariance update), warm-started at zero with
sigma0 = 0.15 - the calibration perturbation scale in
calibrate_fidelity.py; bounds [-0.45, 0.45] are +-3 sigma of that scale.
# ponytail: bound handling is clip-repair of sampled points (the repaired
# points are what updates use), not pycma's BoundTransform; switch if
# boundary effects ever matter. No CMA-state checkpoint/resume either: the
# trials JSONL preserves the best-so-far if a run dies, and a restart
# re-searches from zero.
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

# Building-clean split by default: building_train_8 is never trained on.
DEFAULT_TRAIN = [
    "building_train_1/atlanta_2",
    "building_train_1/fairbanks_1",
    "building_train_1/phoenix_5",
    "building_train_5/denver_3",
]
DEFAULT_VAL = [
    "building_train_8/atlanta_1",
    "building_train_8/fairbanks_8",
    "building_train_8/singapore_7",
]

BASE_CONFIG = REPO_ROOT / "ablation_results" / "v12_hr1.1_config.json"
SCEN_DIR = REPO_ROOT / "smart_buildings" / "training_scenarios"
WEIGHT_BOUND = 0.45


def _one(task):
    scen_rel, weights, steps = task
    cfg = PolicyConfig.load(BASE_CONFIG)
    scen = SCEN_DIR / Path(scen_rel)
    if weights is None:
        res, _ = run_rollout(scen, "shipped", PeriodicHeuristicForecaster(), steps=steps, config=cfg)
    else:
        w = np.asarray(weights, dtype=np.float64)
        res, _ = run_rollout(
            scen, "shipped", PeriodicHeuristicForecaster(), steps=steps, config=cfg,
            residual_factory=lambda pol: LinearResidual(pol, weights=w),
        )
    return res.mae_vs_zero


def _eval_batch(ex: ProcessPoolExecutor, vecs: list[np.ndarray], scenarios: list[str], steps: int) -> list[float]:
    """Mean MAE per candidate over scenarios; rollouts flattened across the pool."""
    tasks = [
        (scen, vec.tolist(), steps)
        for vec in vecs
        for scen in scenarios
    ]
    maes = np.array(list(ex.map(_one, tasks)), dtype=np.float64).reshape(len(vecs), len(scenarios))
    return maes.mean(axis=1).tolist()


def _cma_loop(eval_batch, *, n: int, lam: int, mu: int, generations: int, sigma0: float,
              bound: float, seed: int, record) -> tuple[np.ndarray, float]:
    """(mu/mu_w, lambda)-CMA-ES. eval_batch(vecs)->scores; record(vec, score) per candidate."""
    rng = np.random.default_rng(seed)
    w_raw = np.log((lam + 1) / 2.0) - np.log(np.arange(1, mu + 1))
    weights = w_raw / w_raw.sum()
    mueff = 1.0 / float(weights @ weights)
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2.0 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chi_n = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))

    mean = np.zeros(n)
    sigma = sigma0
    C = np.eye(n)
    pc = np.zeros(n)
    ps = np.zeros(n)
    best_vec, best_score = mean.copy(), float("inf")

    for gen in range(generations):
        C = (C + C.T) / 2.0
        eigvals, B = np.linalg.eigh(C)
        D = np.sqrt(np.clip(eigvals, 1e-20, None))
        inv_sqrt_C = B @ np.diag(1.0 / D) @ B.T

        cand, steps = [], []
        for _ in range(lam):
            y = B @ (D * rng.standard_normal(n))
            x = np.clip(mean + sigma * y, -bound, bound)
            cand.append(x)
            steps.append((x - mean) / sigma)  # repaired step drives all updates
        scores = np.array(eval_batch(cand))
        for x, s in zip(cand, scores):
            record(x, float(s))
            if s < best_score:
                best_vec, best_score = x.copy(), float(s)

        order = np.argsort(scores)
        sel = [steps[i] for i in order[:mu]]
        y_w = np.average(np.array(sel), axis=0, weights=weights)
        mean = np.clip(mean + sigma * y_w, -bound, bound)

        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (inv_sqrt_C @ y_w)
        denom = np.sqrt(max(1e-12, 1 - (1 - cs) ** (2 * (gen + 1))))
        hsig = float(np.linalg.norm(ps) / denom < (1.4 + 2.0 / (n + 1)) * chi_n)
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * y_w
        C = (
            (1 - c1 - cmu) * C
            + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
            + cmu * sum(w * np.outer(y, y) for w, y in zip(weights, sel))
        )
        sigma *= float(np.exp((cs / damps) * (np.linalg.norm(ps) / chi_n - 1)))
        sigma = float(np.clip(sigma, 1e-4, bound))
        print(f"gen {gen + 1}/{generations}: best batch={scores.min():.5f} overall={best_score:.5f} sigma={sigma:.4f}", flush=True)

    return best_vec, best_score


def _selfcheck() -> None:
    """Sphere-function sanity check of _cma_loop (no simulator involved)."""
    target = np.full(N_PARAMS, 0.1)

    def eval_batch(vecs):
        return [float(np.sum((v - target) ** 2)) for v in vecs]

    seen = []
    best_vec, best_score = _cma_loop(
        eval_batch, n=N_PARAMS, lam=12, mu=6, generations=25, sigma0=0.15,
        bound=WEIGHT_BOUND, seed=1, record=lambda x, s: seen.append(s),
    )
    zero_score = float(np.sum(target**2))
    print(f"selfcheck: zero={zero_score:.4f} best={best_score:.4f} evals={len(seen)}")
    assert best_score < 0.5 * zero_score, "CMA did not improve on the sphere function"
    assert np.all(np.abs(best_vec) <= WEIGHT_BOUND)
    print("selfcheck PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description="CMA-ES training of LinearResidual weights on V12 base")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1440, help="training fidelity (from calibration verdict)")
    parser.add_argument("--confirm-steps", type=int, default=8640)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--popsize", type=int, default=12)
    parser.add_argument("--sigma0", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", default=",".join(DEFAULT_TRAIN))
    parser.add_argument("--val", default=",".join(DEFAULT_VAL))
    parser.add_argument("--selfcheck", action="store_true", help="run the sphere-function check and exit")
    args = parser.parse_args()

    if args.selfcheck:
        _selfcheck()
        return

    train_scen = [s.strip() for s in args.train.split(",") if s.strip()]
    val_scen = [s.strip() for s in args.val.split(",") if s.strip()]

    trials_path = REPO_ROOT / "ablation_results" / "residual_cma_trials.jsonl"
    trials_path.parent.mkdir(parents=True, exist_ok=True)

    with trials_path.open("a", encoding="utf-8") as tf, ProcessPoolExecutor(max_workers=args.workers) as ex:
        best = {"vec": np.zeros(N_PARAMS), "score": float("inf")}

        def record(vec, score):
            tf.write(json.dumps({"mae_train": score, "weights": np.asarray(vec).tolist()}) + "\n")
            tf.flush()
            if score < best["score"]:
                best["vec"], best["score"] = np.asarray(vec).copy(), score

        # Trial 0: zero weights == base policy exactly.
        zero_score = _eval_batch(ex, [np.zeros(N_PARAMS)], train_scen, args.steps)[0]
        record(np.zeros(N_PARAMS), zero_score)
        print(f"zero baseline train MAE@{args.steps}={zero_score:.5f}", flush=True)

        def eval_batch(vecs):
            return _eval_batch(ex, vecs, train_scen, args.steps)

        _cma_loop(
            eval_batch, n=N_PARAMS, lam=args.popsize, mu=max(2, args.popsize // 2),
            generations=args.generations, sigma0=args.sigma0, bound=WEIGHT_BOUND,
            seed=args.seed, record=record,
        )

        confirm = {}
        for label, scen_list in (("train", train_scen), ("val", val_scen)):
            z = _eval_batch(ex, [np.zeros(N_PARAMS)], scen_list, args.confirm_steps)[0]
            b = _eval_batch(ex, [best["vec"]], scen_list, args.confirm_steps)[0]
            confirm[label] = {"zero": z, "best": b}
            print(f"confirm@{args.confirm_steps} {label}: zero={z:.5f} best={b:.5f}", flush=True)

    out = {
        "best_weights": best["vec"].tolist(),
        "best_train_mae_search": best["score"],
        "search_steps": args.steps,
        "confirm_steps": args.confirm_steps,
        "confirm": confirm,
        "train_scenarios": train_scen,
        "val_scenarios": val_scen,
        "base_config": str(BASE_CONFIG.relative_to(REPO_ROOT)),
    }
    out_path = REPO_ROOT / "ablation_results" / "residual_cma_best.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
