"""Linear residual policy on top of GeneralizedHVACPolicy (RL/CMA-ES seam).

The residual outputs small corrections to the rule-based policy's continuous
action: per-AHU (supply temp, static pressure, recirculation) with weights
shared across AHUs, plus global HWS (water temp, water pressure). Features are
building-size invariant aggregates (outside air, zone error/spread, mean damper
opening, heating-zone fraction, water temperature, daily phase), so learned
weights transfer to unseen buildings with different zone/AHU counts.

Zero weights reproduce the base policy exactly. See docs/rl_design.md.
"""

from __future__ import annotations

import numpy as np

AHU_FEATURES = 6  # oat_norm, last_err, zone_spread, damper_mean, heat_frac, water_norm
GLOBAL_FEATURES = 7  # oat_norm, mean_abs_err, phase_sin, phase_cos, comfort_now, comfort_soon, occupants
N_AHU_OUT = 3  # temp, pressure, recirculation deltas
N_GLOBAL_OUT = 2  # water temp, water pressure deltas
N_PARAMS = (AHU_FEATURES + 1) * N_AHU_OUT + (GLOBAL_FEATURES + 1) * N_GLOBAL_OUT
DELTA_CLIP = 0.25


class LinearResidual:
    """Callable residual_fn(obs, action, metadata) -> delta array like cont."""

    def __init__(self, policy, weights: np.ndarray | None = None) -> None:
        self.policy = policy
        self.weights = (
            np.zeros(N_PARAMS, dtype=np.float64)
            if weights is None
            else np.asarray(weights, dtype=np.float64).reshape(-1)
        )
        assert self.weights.shape == (N_PARAMS,)
        w_ahu = self.weights[: (AHU_FEATURES + 1) * N_AHU_OUT].reshape(AHU_FEATURES + 1, N_AHU_OUT)
        self.w_ahu, self.b_ahu = w_ahu[:-1], w_ahu[-1]
        w_g = self.weights[(AHU_FEATURES + 1) * N_AHU_OUT :].reshape(GLOBAL_FEATURES + 1, N_GLOBAL_OUT)
        self.w_g, self.b_g = w_g[:-1], w_g[-1]
        self._step = 0
        names = list(getattr(policy, "field_names", []) or [])
        self._comfort_now_idx = next(
            (i for i, n in enumerate(names) if "comfort_mode_now" in n), None
        )
        self._occupants_idx = next(
            (i for i, n in enumerate(names) if "num_occupant" in n), None
        )

    def set_weights(self, vec: np.ndarray) -> None:
        self.weights = np.asarray(vec, dtype=np.float64).reshape(-1)
        assert self.weights.shape == (N_PARAMS,)
        w_ahu = self.weights[: (AHU_FEATURES + 1) * N_AHU_OUT].reshape(AHU_FEATURES + 1, N_AHU_OUT)
        self.w_ahu, self.b_ahu = w_ahu[:-1], w_ahu[-1]
        w_g = self.weights[(AHU_FEATURES + 1) * N_AHU_OUT :].reshape(GLOBAL_FEATURES + 1, N_GLOBAL_OUT)
        self.w_g, self.b_g = w_g[:-1], w_g[-1]

    def __call__(self, obs, action, metadata) -> np.ndarray:
        p = self.policy
        cont = action["continuous_action"]
        delta = np.zeros_like(cont, dtype=np.float64)
        self._step += 1
        phase = 2.0 * np.pi * (self._step % 288) / 288.0

        t_water = p._current_water_temp_k(obs, cont)
        water_norm = float(np.clip((t_water - 300.0) / 20.0, -1.5, 1.5)) if np.isfinite(t_water) else 0.0

        oat_primary = 0.0
        abs_errs: list[float] = []
        for ctrl in p.ahu_controllers:
            oat_idx = ctrl.get("oat_idx")
            t_oat = float(obs[oat_idx]) if oat_idx is not None else 273.15
            oat_norm = float(np.clip((t_oat - 273.15) / 20.0, -2.0, 3.0)) if np.isfinite(t_oat) else 0.0
            oat_primary = oat_norm
            err = float(ctrl.get("_last_err", 0.0) or 0.0)
            abs_errs.append(abs(err))

            zone_temps = np.array(
                [p._denormalize_zone_temp(obs[j]) for j in ctrl["zone_obs_indices"]], dtype=np.float64
            )
            spread = float(np.std(zone_temps)) if zone_temps.size else 0.0

            damper_vals, heat_flags = [], 0
            for _, _, aidx in ctrl["zones"]:
                d_idx = aidx.get("supply_air_damper_percentage_command")
                r_idx = aidx.get("reheat_valve_percentage_command")
                if d_idx is not None:
                    damper_vals.append((float(cont[d_idx]) + 1.0) * 0.5)
                if r_idx is not None and float(cont[r_idx]) > -0.99:
                    heat_flags += 1
            n_zones = max(1, len(ctrl["zones"]))
            feats = np.array(
                [
                    oat_norm,
                    float(np.clip(err, -10.0, 10.0)),
                    float(np.clip(spread, 0.0, 10.0)),
                    float(np.mean(damper_vals)) if damper_vals else 0.0,
                    heat_flags / n_zones,
                    water_norm,
                ]
            )
            out = np.clip(feats @ self.w_ahu + self.b_ahu, -DELTA_CLIP, DELTA_CLIP)
            for key, d in zip(("temp_idx", "pressure_idx", "recirc_idx"), out):
                idx = ctrl.get(key)
                if idx is not None:
                    delta[idx] += d

        def _flag(idx) -> float:
            if idx is None:
                return 0.0
            v = float(obs[idx])
            return float(np.clip(v, -1.5, 1.5)) if np.isfinite(v) else 0.0

        g_feats = np.array(
            [
                oat_primary,
                float(np.mean(abs_errs)) if abs_errs else 0.0,
                float(np.sin(phase)),
                float(np.cos(phase)),
                _flag(self._comfort_now_idx),
                _flag(getattr(p, "_comfort_soon_idx", None)),
                _flag(self._occupants_idx),
            ]
        )
        g_out = np.clip(g_feats @ self.w_g + self.b_g, -DELTA_CLIP, DELTA_CLIP)
        if p.water_temp_idx is not None:
            delta[p.water_temp_idx] += g_out[0]
        if p.water_pressure_idx is not None:
            delta[p.water_pressure_idx] += g_out[1]
        return delta.astype(np.float32)
