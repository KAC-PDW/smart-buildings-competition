#!/usr/bin/env python3
"""Leave-Buildings-Out (LBO) CMA-ES optimizer for OptiThermConfig."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
import numpy as np

TOOLKIT_DIR = Path(__file__).resolve().parents[1]
if str(TOOLKIT_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLKIT_DIR))

from toolkit.paths import bootstrap  # noqa: E402

REPO_ROOT = bootstrap(TOOLKIT_DIR)

from toolkit.optitherm import OptiThermConfig, OptiThermPolicy  # noqa: E402
from toolkit.scenarios import ensure_extra_test_scenarios  # noqa: E402

SCEN_DIR = REPO_ROOT / "smart_buildings" / "training_scenarios"

DEFAULT_TRAIN = [
    "building_train_1/fairbanks_1",
    "building_train_1/phoenix_5",
    "building_train_1/atlanta_2",
    "building_train_5/denver_3",
    "building_train_5/singapore_4",
]

DEFAULT_VAL_B8 = [
    "building_train_8/atlanta_1",
    "building_train_8/denver_6",
    "building_train_8/fairbanks_8",
    "building_train_8/phoenix_4",
    "building_train_8/singapore_7",
]

PARAM_BOUNDS: list[tuple[str, float, float]] = [
    ("cool_margin_k", 0.05, 0.45),
    ("heat_margin_k", 0.05, 0.45),
    ("deriv_lookahead_steps", 0.00, 0.70),
    ("cool_flow_gain", 0.40, 1.80),
    ("heat_flow_gain", 0.35, 1.60),
    ("cool_int_gain", 0.08, 0.80),
    ("heat_int_gain", 0.08, 0.80),
    ("int_decay_in_band", 0.02, 0.35),
    ("reheat_flow_headroom", 0.90, 1.25),
    ("reheat_valve_overdrive", 0.95, 1.35),
    ("cold_temper_band_k", 0.00, 1.50),
    ("precond_heat_ramp_kph", 3.50, 12.0),
    ("precond_cool_ramp_kph", 3.50, 12.0),
    ("precond_lead_h", 0.02, 0.40),
    ("evening_coast_h", 0.00, 1.50),
    ("hws_temp_margin_k", 2.00, 15.0),
    ("boiler_discharge_h", 0.00, 2.50),
    ("smith_blend", 0.20, 1.00),
    ("drift_ff_weight", 0.00, 1.20),
    ("tou_precool_depth_k", 0.00, 0.60),
]


def cfg_to_unit(cfg: OptiThermConfig) -> np.ndarray:
    d = asdict(cfg)
    return np.array(
        [np.clip((float(d[k]) - lo) / (hi - lo), 0.0, 1.0) for k, lo, hi in PARAM_BOUNDS],
        dtype=np.float64,
    )


def unit_to_cfg(u: np.ndarray) -> OptiThermConfig:
    d = asdict(OptiThermConfig())
    for (k, lo, hi), val in zip(PARAM_BOUNDS, u):
        d[k] = round(float(lo + np.clip(val, 0.0, 1.0) * (hi - lo)), 6)
    return OptiThermConfig(**d)


def _eval_one(task: tuple[str, dict, int]) -> float:
    cdir_str, cfg_dict, steps = task
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    from toolkit.evaluator import reset_env, step_env

    cdir = Path(cdir_str)
    env = load_hybrid_environment(cdir / "config.gin")
    meta = create_building_meta_data(env, cdir)
    pol = OptiThermPolicy(meta, env.action_spec(), config=OptiThermConfig(**cfg_dict))
    obs = reset_env(env)
    tot = 0.0
    actual = 0
    for _ in range(steps):
        act = pol.get_action(obs)
        obs, r, done = step_env(env, act)
        tot += float(r)
        actual += 1
        if done:
            break
    return abs(tot) / max(1, actual)


def _eval_candidates(
    ex: ProcessPoolExecutor,
    cfgs: list[OptiThermConfig],
    scen_dirs: list[Path],
    steps: int,
) -> np.ndarray:
    tasks = [(str(d), asdict(c), steps) for c in cfgs for d in scen_dirs]
    vals = np.array(list(ex.map(_eval_one, tasks)), dtype=np.float64)
    return vals.reshape(len(cfgs), len(scen_dirs))


def main() -> None:
    parser = argparse.ArgumentParser(description="LBO CMA-ES optimizer for OptiThermConfig")
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--lam", type=int, default=8)
    parser.add_argument("--mu", type=int, default=4)
    parser.add_argument("--sigma0", type=float, default=0.14)
    parser.add_argument("--steps", type=int, default=1440)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--trials-jsonl",
        type=Path,
        default=REPO_ROOT / "ablation_results" / "optitherm_v4_cma_trials.jsonl",
    )
    parser.add_argument(
        "--out-config",
        type=Path,
        default=REPO_ROOT / "ablation_results" / "optitherm_v4_best_config.json",
    )
    args = parser.parse_args()

    train_dirs = [SCEN_DIR / Path(rel) for rel in DEFAULT_TRAIN]
    val_b8_dirs = [SCEN_DIR / Path(rel) for rel in DEFAULT_VAL_B8]
    unseen_dirs = ensure_extra_test_scenarios(
        REPO_ROOT,
        REPO_ROOT / "smart_buildings" / "extra_test_scenarios_diverse",
        count=6,
        diverse=True,
    )

    args.trials_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n = len(PARAM_BOUNDS)
    lam, mu = args.lam, args.mu
    rng = np.random.default_rng(args.seed)

    w_raw = np.log((lam + 1) / 2.0) - np.log(np.arange(1, mu + 1))
    weights = w_raw / w_raw.sum()
    mueff = 1.0 / float(weights @ weights)
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2.0 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chi_n = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))

    base_cfg = OptiThermConfig()
    mean = cfg_to_unit(base_cfg)
    sigma = float(args.sigma0)
    C = np.eye(n)
    pc = np.zeros(n)
    ps = np.zeros(n)

    pool: list[tuple[float, np.ndarray, OptiThermConfig]] = []
    t_start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        base_maes = _eval_candidates(ex, [base_cfg], train_dirs, args.steps)[0]
        base_score = float(np.mean(base_maes))
        pool.append((base_score, mean.copy(), base_cfg))
        with args.trials_jsonl.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "gen": 0,
                        "idx": 0,
                        "train_mean": base_score,
                        "train_per_scen": base_maes.tolist(),
                        "config": asdict(base_cfg),
                    }
                )
                + "\n"
            )
        print(f"[gen 0] base train_mean={base_score:.5f} ({time.perf_counter()-t_start:.1f}s)", flush=True)

        for gen in range(1, args.generations + 1):
            C = (C + C.T) / 2.0
            eigvals, B = np.linalg.eigh(C)
            eigvals = np.maximum(eigvals, 1e-10)
            D = np.sqrt(eigvals)
            invsqrtC = B @ np.diag(1.0 / D) @ B.T

            us: list[np.ndarray] = []
            cfgs: list[OptiThermConfig] = []
            for _ in range(lam):
                z = rng.standard_normal(n)
                u = np.clip(mean + sigma * (B @ (D * z)), 0.0, 1.0)
                us.append(u)
                cfgs.append(unit_to_cfg(u))

            maes_mat = _eval_candidates(ex, cfgs, train_dirs, args.steps)
            scores = maes_mat.mean(axis=1)
            order = np.argsort(scores)

            with args.trials_jsonl.open("a", encoding="utf-8") as f:
                for idx_i, (u, cfg_i, sc, row) in enumerate(zip(us, cfgs, scores, maes_mat)):
                    pool.append((float(sc), u.copy(), cfg_i))
                    f.write(
                        json.dumps(
                            {
                                "gen": gen,
                                "idx": idx_i,
                                "train_mean": float(sc),
                                "train_per_scen": row.tolist(),
                                "config": asdict(cfg_i),
                            }
                        )
                        + "\n"
                    )

            old_mean = mean.copy()
            mean = sum(weights[i] * us[order[i]] for i in range(mu))
            step = (mean - old_mean) / max(1e-12, sigma)
            ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (invsqrtC @ step)
            hsig = float(
                np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * gen)) / chi_n < 1.4 + 2.0 / (n + 1)
            )
            pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * step
            artmp = np.column_stack([(us[order[i]] - old_mean) / max(1e-12, sigma) for i in range(mu)])
            C = (
                (1 - c1 - cmu) * C
                + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
                + cmu * (artmp @ np.diag(weights) @ artmp.T)
            )
            sigma = float(np.clip(sigma * np.exp((cs / damps) * (np.linalg.norm(ps) / chi_n - 1.0)), 0.02, 0.35))

            best_now = min(pool, key=lambda x: x[0])[0]
            print(
                f"[gen {gen}/{args.generations}] gen_best={scores[order[0]]:.5f} "
                f"overall_best={best_now:.5f} sigma={sigma:.3f} ({time.perf_counter()-t_start:.1f}s)",
                flush=True,
            )

        pool.sort(key=lambda x: x[0])
        selected: list[tuple[str, OptiThermConfig]] = [("base_v3.1", base_cfg)]
        selected_us: list[np.ndarray] = [cfg_to_unit(base_cfg)]
        for sc, u, cfg_i in pool:
            if len(selected) >= 4:
                break
            if all(float(np.linalg.norm(u - su)) > 0.15 for su in selected_us):
                selected.append((f"cma_top{len(selected)}", cfg_i))
                selected_us.append(u)

        val_cfgs = [c for _, c in selected]
        b8_mat = _eval_candidates(ex, val_cfgs, val_b8_dirs, args.steps)
        un_mat = _eval_candidates(ex, val_cfgs, unseen_dirs, args.steps)

    print("\n=== HELD-OUT VALIDATION (building_train_8 + unseen_diverse) ===", flush=True)
    base_b8 = float(np.mean(b8_mat[0]))
    base_un = float(np.mean(un_mat[0]))
    winner_name, winner_cfg = "base_v3.1", base_cfg
    winner_comb = 0.5 * (base_b8 + base_un)

    for i, (label, cfg_i) in enumerate(selected):
        m_b8 = float(np.mean(b8_mat[i]))
        m_un = float(np.mean(un_mat[i]))
        comb = 0.5 * (m_b8 + m_un)
        print(f"  {label:12s} | B8_val={m_b8:.5f} | unseen_diverse={m_un:.5f} | combined={comb:.5f}", flush=True)
        if i > 0 and m_b8 < base_b8 and m_un < base_un and comb < winner_comb:
            winner_name, winner_cfg, winner_comb = label, cfg_i, comb

    winner_cfg.save(args.out_config)
    print(f"\nSelected winner: {winner_name} (combined={winner_comb:.5f}) -> {args.out_config}", flush=True)


if __name__ == "__main__":
    main()
