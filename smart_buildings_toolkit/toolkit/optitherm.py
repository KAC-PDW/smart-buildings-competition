"""Physics-optimal, occupancy-aware per-zone HVAC controller (OptiThermPolicy).

Pure NumPy + Python standard library. No dependency on legacy PIDPolicy /
PIDWaterResetPolicy, so it can be inlined directly into Internet-OFF Kaggle
submission notebooks.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from toolkit.forecasters import BaseOATForecaster, PeriodicHeuristicForecaster

_STATIC_PRESSURE_MIN_PA = 200.0
_ECON_K_PER_PA = 0.00322
_MAX_DISCHARGE_K = 308.15
_COIL_CAP_RATIO = 0.23266

_ELEC_PRICE_H = np.array(
    [16, 16, 16, 16, 16, 16, 18, 18, 18, 18, 18, 18, 20, 20, 20, 20, 20, 20, 20, 16, 16, 16, 16, 16],
    dtype=np.float64,
)
_ELEC_CARB_H = np.array(
    [
        88.20, 87.79, 87.88, 87.83, 88.00, 88.20,
        89.71, 93.98, 98.86, 100.79, 101.39, 101.78,
        102.59, 103.44, 104.14, 104.74, 102.07, 97.04, 93.58,
        92.46, 91.73, 90.69, 89.77, 89.00,
    ],
    dtype=np.float64,
)
_ELEC_COST_MAX_1 = 80.0 * (_ELEC_PRICE_H / 100.0)
_GAS_COST_MAX_1 = 5.45
_ELEC_CARB_MAX_1 = 80.0 * (_ELEC_CARB_H / 1000.0)
_GAS_CARB_MAX_1 = 37.10
_LAM_ELEC_H = (
    0.2 * (_ELEC_COST_MAX_1 / (_ELEC_COST_MAX_1 + _GAS_COST_MAX_1))
    + 0.2 * (_ELEC_CARB_MAX_1 / (_ELEC_CARB_MAX_1 + _GAS_CARB_MAX_1))
) / 80000.0
_LAM_GAS_H = (
    0.2 * (_GAS_COST_MAX_1 / (_ELEC_COST_MAX_1 + _GAS_COST_MAX_1))
    + 0.2 * (_GAS_CARB_MAX_1 / (_ELEC_CARB_MAX_1 + _GAS_CARB_MAX_1))
) / 205000.0


@dataclass
class OptiThermConfig:
    """Physically meaningful, serializable parameters for OptiThermPolicy."""

    cool_margin_k: float = 0.18
    heat_margin_k: float = 0.097763
    deriv_lookahead_steps: float = 0.300719

    cool_flow_gain: float = 0.75834
    heat_flow_gain: float = 0.483926
    cool_int_gain: float = 0.496652
    heat_int_gain: float = 0.302087
    int_decay_in_band: float = 0.023671
    min_flow_deadband: float = 0.007766

    reheat_flow_headroom: float = 1.019292
    reheat_valve_overdrive: float = 1.3
    min_hws_dp_frac: float = 0.02
    hws_min_temp_k: float = 335.0
    cold_temper_band_k: float = 0.0
    hot_oat_heat_gate_k: float = -5.0

    use_early_departure_shutoff: bool = True
    precond_heat_ramp_kph: float = 15.0
    precond_cool_ramp_kph: float = 32.0
    precond_lead_h: float = 0.12
    max_precond_hours: float = 3.0
    tou_precool_depth_k: float = 0.036228
    econ_margin_k: float = 0.1

    evening_coast_h: float = 0.757013

    use_dynamic_boiler: bool = True
    hws_temp_margin_k: float = 18.0
    boiler_discharge_h: float = 1.112133

    use_smith_predictor: bool = True
    smith_rls_forgetting: float = 0.97
    smith_blend: float = 0.5
    smith_init_alpha: float = 0.45
    drift_ff_weight: float = 0.860031

    precond_boiler_lead_h: float = 0.0
    precond_boiler_target_k: float = 342.0
    use_batch_pulse: bool = False
    wake_margin_heat_k: float = 0.15
    wake_margin_cool_k: float = 0.15
    batch_charge_depth_k: float = 0.45
    use_exact_free_econ: bool = True
    use_exact_water_loop: bool = False
    hws_pump_opt_temp_k: float = 340.0
    tou_precool_start_h: float = 0.0

    use_area_scaling: bool = True
    area_ref_m2: float = 160.0
    area_gain_exp: float = 0.75
    area_int_exp: float = 0.75
    area_alpha_exp: float = 0.75
    area_scale_min: float = 0.15
    area_scale_max: float = 3.5
    smith_clip_k: float = 8.0
    smith_alpha_max: float = 4.0

    use_holiday_shutoff: bool = True
    holiday_detect_h: float = 0.12
    use_eod_lag_fix: bool = True
    eod_shutoff_lead_h: float = 0.09
    morning_handoff_h: float = 0.25
    morning_cool_ff_k: float = 1.1
    morning_heat_ff_k: float = 1.8
    morning_ff_pre_h: float = 0.2
    morning_ff_post_h: float = 0.25
    morning_ff_taper: bool = False
    use_opt_free_econ: bool = False
    area_precond_exp: float = 0.0
    oat_precond_heat_slope: float = 0.0

    use_two_state_mpc: bool = True
    mpc_beta_wall: float = 0.035
    mpc_base_cool_m: float = 0.015
    mpc_base_heat_m: float = 0.015
    mpc_k_sigma: float = 0.35
    mpc_bias_alpha: float = 0.35
    mpc_start_after_h: float = 0.10
    mpc_eod_coast_h: float = 0.50
    use_kkt_target: bool = True
    kkt_horizon_steps: float = 5.0
    use_ahu_econ_gate: bool = True
    ahu_gate_horizon: float = 2.0
    use_energy_boiler_discharge: bool = True
    boiler_discharge_safety: float = 0.90
    deep_cold_thresh_k: float = 278.0
    deep_cold_ramp_kph: float = 8.0
    deep_cold_max_pre_h: float = 4.5
    use_ahu_search: bool = True
    ahu_search_horizon: float = 3.0
    use_adaptive_holiday: bool = True
    holiday_detect_n_factor: float = 75.0
    morning_heat_gate_hi_m: float = 1.5
    use_pm_zero_occ_shutoff: bool = True

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "OptiThermConfig":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


class OptiThermPolicy:
    """Direct physics-optimal per-zone & plant HVAC controller."""

    name = "optitherm"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        config: OptiThermConfig | None = None,
        forecaster: BaseOATForecaster | None = None,
    ) -> None:
        self.cfg = config or OptiThermConfig()
        self.metadata = building_meta_data
        self.action_spec = action_spec

        self.comfort_temp_window = tuple(float(x) for x in building_meta_data["comfort_temp_window"])
        self.eco_temp_window = tuple(float(x) for x in building_meta_data["eco_temp_window"])
        self.morning_start_hour = int(building_meta_data["morning_start_hour"])
        self.evening_start_hour = int(building_meta_data["evening_start_hour"])

        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.recirculation_indices = list(building_meta_data["recirculation_indices"])
        self.zone_action_indices = building_meta_data["zone_action_indices"]
        self.field_names = list(building_meta_data["observation_field_names"])
        self.ahu_zone_assignments = building_meta_data["ahu_zone_assignments"]

        z_norm = building_meta_data["observation_normalization_metadata"]["zone_air_temperature_sensor"]
        self._z_mean = float(z_norm["sample_mean"])
        self._z_std = float(z_norm["sample_std"])

        act_norm = building_meta_data.get("action_normalization_metadata", {}) or {}
        self._sat_min_k, self._sat_max_k = self._extract_bounds(
            act_norm, "supply_air_temperature_setpoint", 285.0, 305.0
        )
        _, self._sp_max_pa = self._extract_bounds(
            act_norm, "supply_air_static_pressure_setpoint", 0.0, 2000.0
        )
        self._water_min_k, self._water_max_k = self._extract_bounds(
            act_norm, "supply_water_temperature_setpoint", 310.0, 350.0
        )

        name_to_idx = {n: i for i, n in enumerate(self.field_names)}
        self._hod_sin_idx = name_to_idx["hod_sin_000"]
        self._hod_cos_idx = name_to_idx["hod_cos_000"]
        self._dow_sin_idx = name_to_idx["dow_sin_000"]
        self._dow_cos_idx = name_to_idx["dow_cos_000"]
        self._comfort_now_idx = name_to_idx.get("comfort_mode_now")
        self._comfort_soon_idx = next(
            (i for i, n in enumerate(self.field_names) if "comfort" in n and "soon" in n),
            None,
        )
        self._occupants_idx = name_to_idx.get("num_occupants")
        self._hws_temp_sensor_idx = name_to_idx.get("hws_supply_water_temperature_sensor")

        self._build_ahu_mapping(name_to_idx)
        self._build_zone_area_scales(building_meta_data)
        self._n_zones_total = sum(len(c["zones"]) for c in self.ahu_controllers)
        self._lam_comf_per_k = 0.12 / max(1, self._n_zones_total)
        self._lam_elec_per_w = 0.00216 / max(1, self.n_ahu) / 1000.0
        self._lam_gas_per_w = 0.00111 / max(1, self.n_ahu) / 1000.0
        if self.cfg.use_adaptive_holiday:
            k_hol = max(2, min(10, int(np.ceil(self.cfg.holiday_detect_n_factor / max(5, self._n_zones_total)))))
            self._eff_holiday_detect_h = k_hol / 12.0 - 0.01
        else:
            self._eff_holiday_detect_h = float(self.cfg.holiday_detect_h)
        self.forecaster = forecaster or PeriodicHeuristicForecaster()
        self.reset()

    @staticmethod
    def _extract_bounds(
        act_norm: Mapping[str, Any], key_substr: str, default_lo: float, default_hi: float
    ) -> tuple[float, float]:
        for k, v in act_norm.items():
            if key_substr in k and isinstance(v, Mapping):
                lo = float(v.get("min_native_value", default_lo))
                hi = float(v.get("max_native_value", default_hi))
                if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                    return lo, hi
        return default_lo, default_hi

    @staticmethod
    def _numeric_suffix(name: str) -> int:
        m = re.search(r"(\d+)", name)
        return int(m.group(1)) if m else 0

    def _build_ahu_mapping(self, name_to_idx: dict[str, int]) -> None:
        ahu_ids = sorted(self.ahu_zone_assignments.keys(), key=self._numeric_suffix)
        self.n_ahu = min(len(self.temp_indices), len(ahu_ids))
        ahu_ids = ahu_ids[: self.n_ahu]

        self.ahu_controllers: list[dict[str, Any]] = []
        for i, ahu_id in enumerate(ahu_ids):
            rooms = self.ahu_zone_assignments[ahu_id]
            zones: list[tuple[str, int, int | None, int | None, int | None, int | None]] = []
            for room in rooms:
                vav_id = room.replace("room_", "VAV_")
                t_idx = name_to_idx.get(f"{vav_id}_zone_air_temperature_sensor")
                if t_idx is None:
                    continue
                h_sp_idx = name_to_idx.get(f"{vav_id}_zone_air_heating_temperature_setpoint_sensor")
                c_sp_idx = name_to_idx.get(f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor")
                act_map = self.zone_action_indices.get(vav_id, {})
                d_act = act_map.get("supply_air_damper_percentage_command")
                r_act = act_map.get("reheat_valve_percentage_command")
                zones.append((vav_id, t_idx, h_sp_idx, c_sp_idx, d_act, r_act))

            oat_field = f"ahs_{ahu_id}_outside_air_temperature_sensor"
            self.ahu_controllers.append(
                {
                    "ahu_id": ahu_id,
                    "temp_idx": self.temp_indices[i],
                    "pressure_idx": self.pressure_indices[i] if i < len(self.pressure_indices) else None,
                    "recirc_idx": self.recirculation_indices[i] if i < len(self.recirculation_indices) else None,
                    "run_discrete_idx": i,
                    "oat_idx": name_to_idx.get(oat_field),
                    "zones": zones,
                }
            )

        self._primary_oat_idx = next(
            (c["oat_idx"] for c in self.ahu_controllers if c.get("oat_idx") is not None),
            None,
        )
        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_pressure_idx = (
            self.pressure_indices[-1] if len(self.pressure_indices) > self.n_ahu else None
        )
        self.water_discrete_idx = self.n_discrete - 1

    def _build_zone_area_scales(self, building_meta_data: Mapping[str, Any]) -> None:
        self._zone_area_m2: dict[int, float] = {}
        self._zone_gain_scale: dict[int, float] = {}
        self._zone_int_scale: dict[int, float] = {}
        self._zone_init_alpha: dict[int, float] = {}

        room_area_by_num: dict[int, float] = {}
        zm = building_meta_data.get("zone_map")
        if zm is None:
            zm = building_meta_data.get("floor_plan")
        if zm is not None:
            arr = np.asarray(zm)
            if arr.ndim == 2 and arr.size > 0:
                mask = arr == 0
                try:
                    from scipy import ndimage as _ndimage

                    labeled, ncomp = _ndimage.label(
                        mask, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
                    )
                    counts = np.bincount(labeled.ravel())
                    for k in range(1, int(ncomp) + 1):
                        room_area_by_num[k] = float(counts[k]) * 0.04
                except ImportError:
                    h, w = mask.shape
                    visited = np.zeros((h, w), dtype=np.bool_)
                    comp_id = 0
                    for r in range(h):
                        for c in range(w):
                            if mask[r, c] and not visited[r, c]:
                                comp_id += 1
                                visited[r, c] = True
                                q = deque([(r, c)])
                                cnt = 0
                                while q:
                                    cr, cc = q.popleft()
                                    cnt += 1
                                    for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                                        if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not visited[nr, nc]:
                                            visited[nr, nc] = True
                                            q.append((nr, nc))
                                room_area_by_num[comp_id] = float(cnt) * 0.04

        a_ref = max(10.0, float(self.cfg.area_ref_m2))
        for ctrl in self.ahu_controllers:
            for vav_id, t_idx, _, _, _, _ in ctrl["zones"]:
                r_num = self._numeric_suffix(vav_id)
                area = room_area_by_num.get(r_num, a_ref)
                self._zone_area_m2[t_idx] = area
                if self.cfg.use_area_scaling:
                    ratio = max(10.0, area) / a_ref
                    self._zone_gain_scale[t_idx] = float(
                        np.clip(ratio ** self.cfg.area_gain_exp, self.cfg.area_scale_min, self.cfg.area_scale_max)
                    )
                    self._zone_int_scale[t_idx] = float(
                        np.clip(ratio ** self.cfg.area_int_exp, self.cfg.area_scale_min, self.cfg.area_scale_max)
                    )
                    self._zone_init_alpha[t_idx] = float(
                        np.clip(
                            self.cfg.smith_init_alpha * ((1.0 / ratio) ** self.cfg.area_alpha_exp),
                            0.06,
                            self.cfg.smith_alpha_max,
                        )
                    )
                else:
                    self._zone_gain_scale[t_idx] = 1.0
                    self._zone_int_scale[t_idx] = 1.0
                    self._zone_init_alpha[t_idx] = float(self.cfg.smith_init_alpha)

    def reset(self) -> None:
        self.forecaster.reset()
        self._prev_y: dict[int, float] = {}
        self._prev_teff: dict[int, float] = {}
        self._u_prev1: dict[int, float] = {}
        self._u_prev2: dict[int, float] = {}
        self._rls_theta: dict[int, np.ndarray] = {}
        self._int_cool: dict[int, float] = {}
        self._int_heat: dict[int, float] = {}
        self._seen_occ_today: bool = False
        self._prev_cm_now: bool = False
        self._tw_obs: dict[int, float] = {}
        self._rls_w: dict[int, np.ndarray] = {}
        self._rls_P: dict[int, np.ndarray] = {}
        self._rls_a0: dict[int, float] = {}
        self._rls_p0: dict[int, np.ndarray] = {}
        self._res_bias: dict[int, float] = {}
        self._res_var: dict[int, float] = {}
        self._f_prev1: dict[int, float] = {}
        self._f_prev2: dict[int, float] = {}
        self._td_prev1: dict[int, float] = {}
        self._td_prev2: dict[int, float] = {}
        self._oat_prev1: float = float("nan")
        self._oat_prev2: float = float("nan")
        self._cm_prev1: float = 0.0
        self._cm_prev2: float = 0.0
        self._y_prev_obs: dict[int, float] = {}
        self._tw_prev_obs: dict[int, float] = {}
        self._mpc_steps: int = 0

    @staticmethod
    def _comfort_pen(t_k: float, lo_k: float, hi_k: float) -> float:
        dev = max(0.0, lo_k - t_k, t_k - hi_k)
        if dev <= 5.0:
            return dev
        return 5.0 * (1.0 + ((dev - 5.0) / 5.0) ** 2)

    def _init_zone_kalman(self, t_idx: int) -> tuple[np.ndarray, np.ndarray]:
        area = max(10.0, self._zone_area_m2.get(t_idx, 160.0))
        alpha_init = float(np.clip(2412.0 / (17.06 * area + 300.0), 0.12, 4.5))
        w = np.array([0.38, 0.012, 0.20, 0.04, alpha_init], dtype=np.float64)
        p0_diag = np.array([0.12, 0.005, 0.15, 0.08, (0.40 * alpha_init) ** 2], dtype=np.float64)
        P = np.diag(p0_diag)
        self._rls_w[t_idx] = w
        self._rls_P[t_idx] = P
        self._rls_a0[t_idx] = alpha_init
        self._rls_p0[t_idx] = p0_diag
        return w, P

    def _update_2state_kalman(
        self,
        t_idx: int,
        y_prev: float,
        y_curr: float,
        tw_prev: float,
        oat_2: float,
        cm_2: float,
        f_2: float,
        td_2: float,
    ) -> np.ndarray:
        w = self._rls_w.get(t_idx)
        P = self._rls_P.get(t_idx)
        if w is None or P is None:
            w, P = self._init_zone_kalman(t_idx)
        a0 = self._rls_a0[t_idx]
        p0_diag = self._rls_p0[t_idx]

        oat_diff = (oat_2 - y_prev) if np.isfinite(oat_2) else 0.0
        u_impl = f_2 * (td_2 - y_curr)
        x = np.array([tw_prev - y_prev, oat_diff, cm_2, 1.0, u_impl], dtype=np.float64)
        dy = float(np.clip(y_curr - y_prev, -12.0, 12.0))
        err_c = float(np.clip(dy - float(np.dot(w, x)), -2.0, 2.0))

        b_old = self._res_bias.get(t_idx, 0.0)
        v_old = self._res_var.get(t_idx, 0.008)
        if f_2 > 1e-4 or cm_2 > 0.5:
            ba = float(self.cfg.mpc_bias_alpha)
            self._res_bias[t_idx] = float(np.clip((1.0 - ba) * b_old + ba * err_c, -0.75, 0.75))
            d_err = err_c - b_old
            self._res_var[t_idx] = float(np.clip(0.88 * v_old + 0.12 * (d_err * d_err), 1e-4, 0.25))
        else:
            self._res_bias[t_idx] = 0.85 * b_old

        r_noise = 0.04
        Px = P @ x
        denom = r_noise + float(np.dot(x, Px))
        if denom > 1e-9:
            K = Px / denom
            w = w + K * err_c
            P = P - np.outer(K, Px)
            diag_new = np.minimum(p0_diag, np.maximum(1e-6, np.diag(P) + 0.003 * p0_diag))
            np.fill_diagonal(P, diag_new)
            P = 0.5 * (P + P.T)

        w[0] = float(np.clip(w[0], 0.04, 0.85))
        w[1] = float(np.clip(w[1], 0.0, 0.12))
        w[2] = float(np.clip(w[2], -0.1, 1.8))
        w[3] = float(np.clip(w[3], -0.6, 1.2))
        w[4] = float(np.clip(w[4], 0.45 * a0, 2.20 * a0))
        self._rls_w[t_idx] = w
        self._rls_P[t_idx] = P
        return w

    def _extract_actual_f_td(
        self, obs: np.ndarray, cont: np.ndarray, disc: np.ndarray, oat_k: float
    ) -> tuple[dict[int, float], dict[int, float]]:
        f_map: dict[int, float] = {}
        td_map: dict[int, float] = {}
        tw_act = self._current_water_temp_k(obs)
        sat_span = max(1.0, self._sat_max_k - self._sat_min_k)
        hws_on = (0 <= self.water_discrete_idx < self.n_discrete) and (disc[self.water_discrete_idx] == 1)
        dp_frac = (
            0.5 * (float(cont[self.water_pressure_idx]) + 1.0)
            if (hws_on and self.water_pressure_idx is not None)
            else 0.0
        )
        sqrt_dp = float(np.sqrt(max(0.0, dp_frac)))

        for ctrl in self.ahu_controllers:
            zones = ctrl["zones"]
            if not zones:
                continue
            if disc[ctrl["run_discrete_idx"]] != 1:
                for _, t_idx, _, _, _, _ in zones:
                    f_map[t_idx] = 0.0
                    td_map[t_idx] = self._denorm_temp(obs[t_idx])
                continue
            p_idx = ctrl.get("pressure_idx")
            r_idx = ctrl.get("recirc_idx")
            p_pa = (
                max(_STATIC_PRESSURE_MIN_PA, 0.5 * (float(cont[p_idx]) + 1.0) * self._sp_max_pa)
                if p_idx is not None
                else _STATIC_PRESSURE_MIN_PA
            )
            sqrt_p = float(np.sqrt(p_pa / self._sp_max_pa))
            r_val = float(np.clip(0.5 * (float(cont[r_idx]) + 1.0), 0.0, 0.7)) if r_idx is not None else 0.7
            t_oat = float(obs[ctrl["oat_idx"]]) if ctrl.get("oat_idx") is not None else oat_k
            z_ts = [self._denorm_temp(obs[z[1]]) for z in zones]
            d_vals = [max(0.1, 0.5 * (float(cont[z[4]]) + 1.0)) if z[4] is not None else 0.1 for z in zones]
            f_vals = [d * sqrt_p for d in d_vals]
            t_ret = float(np.dot(f_vals, z_ts) / max(1e-9, sum(f_vals)))
            t_mix = (r_val * t_ret + (1.0 - r_val) * t_oat) if np.isfinite(t_oat) else t_ret
            t_sup_cmd = self._sat_min_k + 0.5 * (float(cont[ctrl["temp_idx"]]) + 1.0) * sat_span
            t_sup = min(t_mix, t_sup_cmd)
            for (_, t_idx, _, _, _, r_act), fe in zip(zones, f_vals):
                rj = (0.5 * (float(cont[r_act]) + 1.0)) if (hws_on and r_act is not None) else 0.0
                if rj > 1e-4 and tw_act > t_sup:
                    eff_c = min(1.0, (rj * sqrt_dp * _COIL_CAP_RATIO) / max(0.01, fe))
                    td = min(_MAX_DISCHARGE_K, t_sup + eff_c * (tw_act - t_sup))
                else:
                    td = t_sup
                f_map[t_idx] = fe
                td_map[t_idx] = td
        return f_map, td_map

    def _commit_2state_history(
        self,
        all_y: dict[int, float],
        f_m: dict[int, float],
        td_m: dict[int, float],
        oat_k: float,
        cm_step_curr: float,
    ) -> None:
        self._y_prev_obs = all_y
        self._tw_prev_obs = dict(self._tw_obs)
        self._f_prev2 = self._f_prev1
        self._f_prev1 = f_m
        self._td_prev2 = self._td_prev1
        self._td_prev1 = td_m
        self._oat_prev2 = self._oat_prev1
        self._oat_prev1 = oat_k
        self._cm_prev2 = self._cm_prev1
        self._cm_prev1 = cm_step_curr

    def _denorm_temp(self, val: float) -> float:
        return float(val) * self._z_std + self._z_mean

    def _get_time_features(self, obs: np.ndarray) -> tuple[float, int]:
        ang_h = float(np.arctan2(obs[self._hod_sin_idx], obs[self._hod_cos_idx]))
        if ang_h < 0.0:
            ang_h += 2.0 * np.pi
        h_exact = 24.0 * ang_h / (2.0 * np.pi)

        ang_d = float(np.arctan2(obs[self._dow_sin_idx], obs[self._dow_cos_idx]))
        if ang_d < 0.0:
            ang_d += 2.0 * np.pi
        day = int(np.floor(7.0 * ang_d / (2.0 * np.pi))) % 7
        return h_exact, day

    def _hours_to_next_workday_start(self, h_exact: float, day: int) -> float:
        if day < 5 and h_exact < self.morning_start_hour:
            return float(self.morning_start_hour) - h_exact
        if ((day + 1) % 7) < 5 and h_exact >= self.evening_start_hour:
            return (24.0 - h_exact) + float(self.morning_start_hour)
        return 999.0

    def _current_water_temp_k(self, obs: np.ndarray) -> float:
        if self._hws_temp_sensor_idx is not None:
            tw = float(obs[self._hws_temp_sensor_idx])
            if np.isfinite(tw) and 270.0 < tw < 380.0:
                return tw
        return max(340.0, float(self.cfg.hws_min_temp_k))

    def _zone_band(
        self, obs: np.ndarray, h_sp_idx: int | None, c_sp_idx: int | None, fallback: tuple[float, float]
    ) -> tuple[float, float]:
        lo = float(obs[h_sp_idx]) if h_sp_idx is not None else fallback[0]
        hi = float(obs[c_sp_idx]) if c_sp_idx is not None else fallback[1]
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return fallback
        return lo, hi

    def _update_rls(self, t_idx: int, dy: float, u2: float) -> np.ndarray:
        theta = self._rls_theta.get(t_idx)
        if theta is None:
            init_a = self._zone_init_alpha.get(t_idx, self.cfg.smith_init_alpha)
            theta = np.array([0.0, init_a], dtype=np.float64)
        drift_j = float(theta[0])
        alpha_j = float(theta[1])
        d_lim = 2.5 if self.cfg.use_area_scaling else 1.2
        if abs(u2) < 0.05:
            drift_j = float(np.clip(0.80 * drift_j + 0.20 * dy, -d_lim, d_lim))
        else:
            err = dy - (drift_j + alpha_j * u2)
            denom = 1.0 + u2 * u2
            drift_j = float(np.clip(drift_j + 0.12 * err / denom, -d_lim, d_lim))
            if abs(u2) >= 0.5:
                alpha_j = float(np.clip(alpha_j + 0.12 * err * u2 / denom, 0.04, self.cfg.smith_alpha_max))
        theta = np.array([drift_j, alpha_j], dtype=np.float64)
        self._rls_theta[t_idx] = theta
        return theta

    def _get_base_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        cont = np.full(self.n_continuous, -1.0, dtype=np.float32)
        disc = np.zeros(self.n_discrete, dtype=np.int32)
        for idx in self.recirculation_indices:
            cont[idx] = 1.0

        oat_k = float(obs[self._primary_oat_idx]) if self._primary_oat_idx is not None else float("nan")
        forecast = self.forecaster.update_and_forecast(oat_k)
        h_exact, day = self._get_time_features(obs)

        c_lo, c_hi = self.comfort_temp_window
        cm_now = (
            bool(float(obs[self._comfort_now_idx]) > 0.5)
            if self._comfort_now_idx is not None
            else (day < 5 and self.morning_start_hour <= h_exact < self.evening_start_hour)
        )
        cm_soon = (
            bool(float(obs[self._comfort_soon_idx]) > 0.5)
            if self._comfort_soon_idx is not None
            else (day < 5 and 0.0 < (self.morning_start_hour - h_exact) <= 1.0)
        )
        num_occ = (
            float(obs[self._occupants_idx])
            if self._occupants_idx is not None
            else (1.0 if cm_now else 0.0)
        )

        if cm_now and num_occ > 0.5:
            self._seen_occ_today = True
        elif not cm_now and num_occ <= 0.5:
            self._seen_occ_today = False

        just_exited_cm = (not cm_now) and self._prev_cm_now
        self._prev_cm_now = cm_now

        dep_start_h = float(max(self.morning_start_hour + 6, self.evening_start_hour - 6))
        all_departed = (
            self.cfg.use_early_departure_shutoff
            and cm_now
            and self._seen_occ_today
            and num_occ <= 0.5
            and h_exact >= dep_start_h
        )
        holiday_empty = (
            self.cfg.use_holiday_shutoff
            and (self._occupants_idx is not None)
            and cm_now
            and (not self._seen_occ_today)
            and num_occ <= 0.5
            and h_exact >= float(self.morning_start_hour) + self._eff_holiday_detect_h
        )
        eod_shutoff = (
            self.cfg.eod_shutoff_lead_h > 0.0
            and cm_now
            and (float(self.evening_start_hour) - h_exact) <= self.cfg.eod_shutoff_lead_h
        )
        occ_active = (
            (num_occ > 0.5)
            and (not (self.cfg.use_eod_lag_fix and just_exited_cm))
            and (not eod_shutoff)
        )
        is_active = occ_active or (cm_now and not all_departed and not holiday_empty and not eod_shutoff)

        h_to = self._hours_to_next_workday_start(h_exact, day)
        is_holiday_morning = (0.0 < h_to <= 1.0) and (not cm_soon)

        all_y: dict[int, float] = {}
        all_teff: dict[int, float] = {}
        all_dtemps: dict[int, float] = {}
        for ctrl in self.ahu_controllers:
            for _, t_idx, _, _, _, _ in ctrl["zones"]:
                y_val = self._denorm_temp(obs[t_idx])
                all_y[t_idx] = y_val
                if self.cfg.use_smith_predictor:
                    clip_k = float(self.cfg.smith_clip_k)
                    if t_idx in self._prev_y and t_idx in self._u_prev2:
                        dy = float(np.clip(y_val - self._prev_y[t_idx], -clip_k, clip_k))
                        theta = self._update_rls(t_idx, dy, self._u_prev2[t_idx])
                    else:
                        init_a = self._zone_init_alpha.get(t_idx, self.cfg.smith_init_alpha)
                        theta = self._rls_theta.get(
                            t_idx, np.array([0.0, init_a], dtype=np.float64)
                        )
                    if t_idx in self._u_prev1:
                        u1_val = self._u_prev1[t_idx]
                        delta_pred = float(np.clip(theta[0] + theta[1] * u1_val, -clip_k, clip_k))
                        t_eff = y_val + self.cfg.smith_blend * delta_pred
                        if self.cfg.use_area_scaling:
                            if u1_val > 0.0:
                                t_eff = min(_MAX_DISCHARGE_K, t_eff)
                            elif u1_val < 0.0:
                                t_eff = max(self._sat_min_k, t_eff)
                    else:
                        t_eff = y_val
                else:
                    t_eff = y_val
                all_teff[t_idx] = t_eff
                prev_te = self._prev_teff.get(t_idx, t_eff)
                all_dtemps[t_idx] = float(np.clip(t_eff - prev_te, -1.5, 1.5))

        u_curr: dict[int, float] = {t_idx: 0.0 for t_idx in all_y}

        in_precond = (not is_active) and (
            cm_soon or (not is_holiday_morning and 1.0 < h_to <= self.cfg.max_precond_hours)
        )
        if (not is_active) and (not in_precond):
            self._u_prev2 = self._u_prev1
            self._u_prev1 = u_curr
            self._prev_y = all_y
            self._prev_teff = all_teff
            self._int_cool.clear()
            self._int_heat.clear()
            return {"continuous_action": cont, "discrete_action": disc}

        rem_day_h = max(0.0, float(self.evening_start_hour) - h_exact) if is_active else 9.0
        if self.cfg.evening_coast_h > 1e-4 and is_active:
            ev_scale = float(np.clip(rem_day_h / self.cfg.evening_coast_h, 0.0, 1.0))
            cool_margin_eff = max(0.02, self.cfg.cool_margin_k * ev_scale)
            heat_margin_eff = max(0.02, self.cfg.heat_margin_k * ev_scale)
        else:
            cool_margin_eff = self.cfg.cool_margin_k
            heat_margin_eff = self.cfg.heat_margin_k

        hot_day_forecast = (
            forecast is not None
            and float(np.max(forecast.p90_k)) > c_hi + 2.0
            and (not np.isfinite(oat_k) or oat_k > c_lo)
        )
        tou_precool_active = (
            hot_day_forecast
            and day < 5
            and (self.cfg.tou_precool_start_h <= h_exact < 11.5)
            and (is_active or (in_precond and h_to <= 2.0))
        )

        in_morning_handoff = (
            is_active
            and (self.cfg.morning_handoff_h > 0.0)
            and (0.0 <= (h_exact - float(self.morning_start_hour)) < self.cfg.morning_handoff_h)
        )
        m_start = float(self.morning_start_hour)
        ff_pre = float(self.cfg.morning_ff_pre_h)
        ff_post = max(0.01, float(self.cfg.morning_ff_post_h))
        if (m_start - ff_pre) <= h_exact < (m_start + ff_post):
            if self.cfg.morning_ff_taper and h_exact > m_start:
                ff_taper = float(np.clip(1.0 - (h_exact - m_start) / ff_post, 0.0, 1.0))
            else:
                ff_taper = 1.0
        else:
            ff_taper = 0.0
        morning_cool_window = (self.cfg.morning_cool_ff_k > 0.0) and (ff_taper > 0.0)
        morning_heat_window = (self.cfg.morning_heat_ff_k > 0.0) and (ff_taper > 0.0)

        tw_act = self._current_water_temp_k(obs)
        oat_allows_heat = (not np.isfinite(oat_k)) or (oat_k < c_lo - self.cfg.hot_oat_heat_gate_k)
        active_reheat_entries: list[tuple[int, float]] = []
        zone_heating_info: list[tuple[int, float, float, float, float]] = []
        max_req_tw = self._water_min_k
        sat_span = max(1.0, self._sat_max_k - self._sat_min_k)

        for ctrl in self.ahu_controllers:
            zones = ctrl["zones"]
            if not zones:
                continue

            z_temps: list[float] = [all_teff[t_idx] for _, t_idx, _, _, _, _ in zones]
            z_los: list[float] = []
            z_his: list[float] = []
            for _, _, h_sp_idx, c_sp_idx, _, _ in zones:
                if is_active:
                    lo_j, hi_j = self._zone_band(obs, h_sp_idx, c_sp_idx, self.comfort_temp_window)
                else:
                    lo_j, hi_j = c_lo, c_hi
                z_los.append(lo_j)
                z_his.append(hi_j)

            t_ret = float(np.mean(z_temps))
            t_oat = float(obs[ctrl["oat_idx"]]) if ctrl.get("oat_idx") is not None else oat_k
            has_oat = bool(np.isfinite(t_oat))
            t_mix_07 = (0.7 * t_ret + 0.3 * t_oat) if has_oat else self._sat_min_k
            f_coil_est = float(
                np.clip(
                    _COIL_CAP_RATIO
                    * self.cfg.reheat_flow_headroom
                    * max(1.0, tw_act - t_mix_07)
                    / max(1.0, _MAX_DISCHARGE_K - t_mix_07),
                    0.08,
                    1.0,
                )
            )

            fc_list: list[float] = []
            fh_list: list[float] = []

            if is_active:
                batch_cool_shift = 0.0
                batch_heat_shift = 0.0
                if self.cfg.use_batch_pulse:
                    need_cool_wake = False
                    need_heat_wake = False
                    for (_, t_idx, _, _, _, _), t_j, lo_j, hi_j in zip(zones, z_temps, z_los, z_his):
                        drift_j = (
                            float(self._rls_theta[t_idx][0])
                            if (self.cfg.use_smith_predictor and t_idx in self._rls_theta)
                            else 0.0
                        )
                        t_off = t_j + self.cfg.drift_ff_weight * drift_j
                        if t_off > hi_j - self.cfg.wake_margin_cool_k or t_j > hi_j - self.cfg.wake_margin_cool_k:
                            need_cool_wake = True
                        can_heat_w = oat_allows_heat or (t_j < lo_j - 4.0)
                        if can_heat_w and (
                            t_off < lo_j + self.cfg.wake_margin_heat_k or t_j < lo_j + self.cfg.wake_margin_heat_k
                        ):
                            need_heat_wake = True
                    if not need_cool_wake and not need_heat_wake:
                        for _, t_idx, _, _, _, _ in zones:
                            self._int_cool[t_idx] = 0.0
                            self._int_heat[t_idx] = 0.0
                        continue
                    mild_scale = (
                        float(np.clip(1.0 - max(0.0, abs(t_ret - t_oat) - 10.0) / 35.0, 0.35, 1.0))
                        if has_oat
                        else 0.7
                    )
                    ev_s = (
                        float(np.clip(rem_day_h / self.cfg.evening_coast_h, 0.0, 1.0))
                        if self.cfg.evening_coast_h > 1e-4
                        else 1.0
                    )
                    charge_k = self.cfg.batch_charge_depth_k * ev_s * mild_scale
                    if need_cool_wake and not need_heat_wake:
                        batch_cool_shift = charge_k
                    elif need_heat_wake and not need_cool_wake:
                        batch_heat_shift = charge_k

                mc_ff = (self.cfg.morning_cool_ff_k * ff_taper) if (morning_cool_window and (not has_oat or t_oat > c_lo - 2.0)) else 0.0
                mh_ff = (self.cfg.morning_heat_ff_k * ff_taper) if (morning_heat_window and oat_allows_heat) else 0.0
                for (_, t_idx, _, _, _, _), t_j, lo_j, hi_j in zip(zones, z_temps, z_los, z_his):
                    dt_j = all_dtemps[t_idx]
                    drift_j = (
                        float(self._rls_theta[t_idx][0])
                        if (self.cfg.use_smith_predictor and t_idx in self._rls_theta)
                        else 0.0
                    )
                    hi_ref = max(
                        lo_j + 0.15,
                        hi_j
                        - cool_margin_eff
                        - batch_cool_shift
                        - mc_ff
                        - (self.cfg.tou_precool_depth_k if tou_precool_active else 0.0),
                    )
                    lo_ref = min(hi_j - 0.15, lo_j + heat_margin_eff + batch_heat_shift + mh_ff)
                    deriv_term = 0.0 if in_morning_handoff else (self.cfg.deriv_lookahead_steps * dt_j)
                    t_pred = t_j + self.cfg.drift_ff_weight * drift_j + deriv_term
                    t_int_ref = t_j + 0.5 * self.cfg.drift_ff_weight * drift_j
                    dt_c = max(2.0, t_j - self._sat_min_k)
                    dt_h = max(2.0, _MAX_DISCHARGE_K - t_j)
                    gs_j = self._zone_gain_scale.get(t_idx, 1.0)
                    is_j = self._zone_int_scale.get(t_idx, 1.0)
                    kp_c = self.cfg.cool_flow_gain * gs_j
                    kp_h = self.cfg.heat_flow_gain * gs_j
                    ki_c = self.cfg.cool_int_gain * is_j
                    ki_h = self.cfg.heat_int_gain * is_j

                    if t_j < lo_j + 0.4:
                        ic = 0.0
                    else:
                        ec_s = t_int_ref - hi_ref
                        if ec_s >= 0.0:
                            ic = min(0.95, self._int_cool.get(t_idx, 0.0) + ki_c * ec_s / dt_c)
                        else:
                            ic = max(
                                0.0,
                                self._int_cool.get(t_idx, 0.0) * (1.0 - self.cfg.int_decay_in_band)
                                + ki_c * ec_s / dt_c,
                            )
                    self._int_cool[t_idx] = ic

                    can_heat = oat_allows_heat or (t_j < lo_j - 4.0)
                    if (not can_heat) or (t_j > hi_j - 0.4):
                        ih = 0.0
                    else:
                        eh_s = lo_ref - t_int_ref
                        if eh_s >= 0.0:
                            ih = min(f_coil_est, self._int_heat.get(t_idx, 0.0) + ki_h * eh_s / dt_h)
                        else:
                            ih = max(
                                0.0,
                                self._int_heat.get(t_idx, 0.0) * (1.0 - self.cfg.int_decay_in_band)
                                + ki_h * eh_s / dt_h,
                            )
                    self._int_heat[t_idx] = ih

                    fc_j = (
                        float(np.clip(kp_c * max(0.0, t_pred - hi_ref) / dt_c + ic, 0.0, 1.0))
                        if t_j > lo_j + 0.35
                        else 0.0
                    )
                    fh_j = (
                        float(np.clip(kp_h * max(0.0, lo_ref - t_pred) / dt_h + ih, 0.0, f_coil_est))
                        if can_heat and t_j < hi_j - 0.35
                        else 0.0
                    )

                    if fc_j < self.cfg.min_flow_deadband:
                        fc_j = 0.0
                    if fh_j < self.cfg.min_flow_deadband:
                        fh_j = 0.0
                    if fc_j > 0.0 and fh_j > 0.0:
                        if fc_j >= fh_j:
                            fh_j = 0.0
                        else:
                            fc_j = 0.0
                    fc_list.append(fc_j)
                    fh_list.append(fh_j)
            else:
                rem_h = max(0.0, h_to - self.cfg.precond_lead_h)
                mc_ff = (self.cfg.morning_cool_ff_k * ff_taper) if (morning_cool_window and (not has_oat or t_oat > c_lo - 2.0)) else 0.0
                mh_ff = (self.cfg.morning_heat_ff_k * ff_taper) if (morning_heat_window and oat_allows_heat) else 0.0
                heat_ramp_base = max(
                    1.0,
                    self.cfg.precond_heat_ramp_kph
                    + (self.cfg.oat_precond_heat_slope * max(0.0, c_lo - t_oat) if has_oat else 0.0),
                )
                tgt_hi_base = max(
                    c_lo + 0.6,
                    c_hi
                    - self.cfg.cool_margin_k
                    - mc_ff
                    - (0.5 * self.cfg.tou_precool_depth_k if tou_precool_active else 0.0),
                )
                a_ref_p = max(10.0, float(self.cfg.area_ref_m2))
                for (_, t_idx, _, _, _, _), t_j in zip(zones, z_temps):
                    if self.cfg.area_precond_exp != 0.0:
                        a_j = max(10.0, self._zone_area_m2.get(t_idx, a_ref_p))
                        a_scale_p = float(np.clip((a_ref_p / a_j) ** self.cfg.area_precond_exp, 0.4, 2.5))
                    else:
                        a_scale_p = 1.0
                    tgt_lo_now = (c_lo + self.cfg.heat_margin_k + mh_ff) - (heat_ramp_base * a_scale_p) * rem_h
                    tgt_hi_now = tgt_hi_base + (self.cfg.precond_cool_ramp_kph * a_scale_p) * rem_h
                    drift_j = (
                        float(self._rls_theta[t_idx][0])
                        if (self.cfg.use_smith_predictor and t_idx in self._rls_theta)
                        else 0.0
                    )
                    t_p = t_j + self.cfg.drift_ff_weight * drift_j
                    dt_c = max(2.0, t_j - self._sat_min_k)
                    dt_h = max(2.0, _MAX_DISCHARGE_K - t_j)
                    can_heat = oat_allows_heat or (t_j < c_lo - 4.0)
                    eh = tgt_lo_now - t_p
                    ec = t_p - tgt_hi_now

                    gs_j = self._zone_gain_scale.get(t_idx, 1.0)
                    is_j = self._zone_int_scale.get(t_idx, 1.0)
                    if can_heat and eh > 0.0:
                        ih = min(f_coil_est, self._int_heat.get(t_idx, 0.0) + self.cfg.heat_int_gain * is_j * eh / dt_h)
                        self._int_heat[t_idx] = ih
                        self._int_cool[t_idx] = 0.0
                        fh_j = float(np.clip(self.cfg.heat_flow_gain * gs_j * eh / dt_h + ih, 0.0, f_coil_est))
                        fc_j = 0.0
                    elif ec > 0.0:
                        ic = min(0.95, self._int_cool.get(t_idx, 0.0) + self.cfg.cool_int_gain * is_j * ec / dt_c)
                        self._int_cool[t_idx] = ic
                        self._int_heat[t_idx] = 0.0
                        fc_j = float(np.clip(self.cfg.cool_flow_gain * gs_j * ec / dt_c + ic, 0.0, 1.0))
                        fh_j = 0.0
                    else:
                        self._int_heat[t_idx] = self._int_heat.get(t_idx, 0.0) * (1.0 - self.cfg.int_decay_in_band)
                        self._int_cool[t_idx] = self._int_cool.get(t_idx, 0.0) * (1.0 - self.cfg.int_decay_in_band)
                        fc_j = 0.0
                        fh_j = 0.0
                    if fc_j < self.cfg.min_flow_deadband:
                        fc_j = 0.0
                    if fh_j < self.cfg.min_flow_deadband:
                        fh_j = 0.0
                    fc_list.append(fc_j)
                    fh_list.append(fh_j)

            any_cool = any(f > 1e-4 for f in fc_list)
            any_heat = any(f > 1e-4 for f in fh_list)
            if not any_cool and not any_heat:
                continue

            disc[ctrl["run_discrete_idx"]] = 1
            p_idx = ctrl.get("pressure_idx")
            r_idx_ahu = ctrl.get("recirc_idx")

            if any_cool and not any_heat:
                if self.cfg.use_exact_free_econ and has_oat:
                    f_mech_max = max(fc_list) if fc_list else 0.0
                    p_mech = float(
                        np.clip(self._sp_max_pa * f_mech_max * f_mech_max, _STATIC_PRESSURE_MIN_PA, self._sp_max_pa)
                    )
                    r_mech = 0.0 if (t_oat < t_ret - p_mech / 310.0) else 0.7
                    t_mix_m = r_mech * t_ret + (1.0 - r_mech) * t_oat
                    sp_m = float(np.sqrt(p_mech / self._sp_max_pa))
                    q_mech = sum(max(0.1 * sp_m, f) for f in fc_list)
                    p_elec_mech = (
                        q_mech * p_mech * (2.0 - r_mech) / 0.9
                        + q_mech * 1206.0 * max(0.0, t_mix_m - self._sat_min_k) / 3.5
                    )

                    used_free_econ = False
                    active_cool_temps = [tj for fc, tj in zip(fc_list, z_temps) if fc > 1e-4]
                    if active_cool_temps and t_oat < min(active_cool_temps) - 1.0:
                        if self.cfg.use_opt_free_econ and t_oat < self._sat_min_k + 2.0:
                            best_p_econ = p_elec_mech
                            best_cand = None
                            min_cool_t = min(active_cool_temps)
                            for r_c in (0.0, 0.15, 0.30, 0.45, 0.60, 0.70):
                                t_sup_c = r_c * t_ret + (1.0 - r_c) * t_oat
                                if t_sup_c < 278.0 or t_sup_c >= min_cool_t - 1.0:
                                    continue
                                f_c = [
                                    float(np.clip(fc * (tj - self._sat_min_k) / max(1.0, tj - t_sup_c), 0.0, 1.0))
                                    if fc > 1e-4
                                    else 0.0
                                    for fc, tj in zip(fc_list, z_temps)
                                ]
                                f_c_max = max(f_c) if f_c else 0.0
                                if f_c_max > 0.98:
                                    continue
                                p_c = float(
                                    np.clip(self._sp_max_pa * f_c_max * f_c_max, _STATIC_PRESSURE_MIN_PA, self._sp_max_pa)
                                )
                                sp_c = float(np.sqrt(p_c / self._sp_max_pa))
                                q_c = sum(max(0.1 * sp_c, f) for f in f_c)
                                pe_c = q_c * p_c * (2.0 - r_c) / 0.9
                                if pe_c < best_p_econ:
                                    best_p_econ = pe_c
                                    best_cand = (r_c, t_sup_c, f_c, p_c)
                            if best_cand is not None:
                                r_e, t_sup, f_vals, p_pa = best_cand
                                used_free_econ = True
                                cont[ctrl["temp_idx"]] = 1.0
                                if r_idx_ahu is not None:
                                    cont[r_idx_ahu] = np.float32(2.0 * r_e - 1.0)
                        else:
                            if t_oat < self._sat_min_k + 2.0:
                                t_sup_e = max(self._sat_min_k + 1.0, min(t_ret - 6.0, min(z_los) - 2.0))
                                oa_e = float(np.clip((t_ret - t_sup_e) / max(0.5, t_ret - t_oat), 0.3, 1.0))
                                r_e = 1.0 - oa_e
                                t_sup_e = r_e * t_ret + oa_e * t_oat
                            else:
                                r_e = 0.0
                                t_sup_e = t_oat
                            f_econ = [
                                float(np.clip(fc * (tj - self._sat_min_k) / max(1.0, tj - t_sup_e), 0.0, 1.0))
                                if fc > 1e-4
                                else 0.0
                                for fc, tj in zip(fc_list, z_temps)
                            ]
                            f_econ_max = max(f_econ) if f_econ else 0.0
                            p_econ = float(
                                np.clip(self._sp_max_pa * f_econ_max * f_econ_max, _STATIC_PRESSURE_MIN_PA, self._sp_max_pa)
                            )
                            sp_e = float(np.sqrt(p_econ / self._sp_max_pa))
                            q_econ = sum(max(0.1 * sp_e, f) for f in f_econ)
                            p_elec_econ = q_econ * p_econ * (2.0 - r_e) / 0.9
                            if f_econ_max <= 0.98 and p_elec_econ < p_elec_mech:
                                used_free_econ = True
                                t_sup = t_sup_e
                                f_vals = f_econ
                                p_pa = p_econ
                                cont[ctrl["temp_idx"]] = 1.0
                                if r_idx_ahu is not None:
                                    cont[r_idx_ahu] = np.float32(2.0 * r_e - 1.0)
                    if not used_free_econ:
                        t_sup = self._sat_min_k
                        f_vals = fc_list
                        p_pa = p_mech
                        cont[ctrl["temp_idx"]] = -1.0
                        if r_idx_ahu is not None:
                            cont[r_idx_ahu] = np.float32(2.0 * r_mech - 1.0)
                else:
                    use_econ = has_oat and (
                        t_oat < t_ret - (_STATIC_PRESSURE_MIN_PA * _ECON_K_PER_PA + self.cfg.econ_margin_k)
                    )
                    if use_econ:
                        t_sup_tgt = max(self._sat_min_k, min(t_ret - 4.0, min(z_his) - 3.0))
                        oa_frac = float(np.clip((t_ret - t_sup_tgt) / max(0.5, t_ret - t_oat), 0.3, 1.0))
                        recirc = 1.0 - oa_frac
                        t_mix = recirc * t_ret + oa_frac * t_oat
                        if t_oat > t_sup_tgt:
                            t_sup = self._sat_min_k
                            f_vals = fc_list
                            cont[ctrl["temp_idx"]] = -1.0
                        else:
                            t_sup = t_mix
                            cont[ctrl["temp_idx"]] = 1.0
                            if t_sup > self._sat_min_k + 0.2:
                                f_vals = [
                                    float(np.clip(fc * (tj - self._sat_min_k) / max(2.0, tj - t_sup), 0.0, 1.0))
                                    if fc > 1e-4
                                    else 0.0
                                    for fc, tj in zip(fc_list, z_temps)
                                ]
                            else:
                                f_vals = fc_list
                        if r_idx_ahu is not None:
                            cont[r_idx_ahu] = np.float32(2.0 * recirc - 1.0)
                    else:
                        if r_idx_ahu is not None:
                            cont[r_idx_ahu] = 1.0
                        t_sup = self._sat_min_k
                        f_vals = fc_list
                        cont[ctrl["temp_idx"]] = -1.0

                    f_max = max(f_vals) if f_vals else 0.0
                    p_pa = float(
                        np.clip(self._sp_max_pa * f_max * f_max, _STATIC_PRESSURE_MIN_PA, self._sp_max_pa)
                    )
                    if use_econ and has_oat and (t_ret - t_oat) <= p_pa * _ECON_K_PER_PA:
                        if r_idx_ahu is not None:
                            cont[r_idx_ahu] = 1.0
                        cont[ctrl["temp_idx"]] = -1.0
                        t_sup = self._sat_min_k
                sqrt_p = float(np.sqrt(p_pa / self._sp_max_pa))
                if p_idx is not None:
                    cont[p_idx] = np.float32(np.clip(2.0 * (p_pa / self._sp_max_pa) - 1.0, -1.0, 1.0))
                for (_, t_idx, _, _, d_act, r_act), fj, tj in zip(zones, f_vals, z_temps):
                    dj = float(np.clip(fj / max(0.1, sqrt_p), 0.0, 1.0)) if fj > 1e-4 else 0.0
                    if d_act is not None:
                        cont[d_act] = np.float32(2.0 * dj - 1.0)
                    if r_act is not None:
                        cont[r_act] = -1.0
                    u_curr[t_idx] = max(0.1, dj) * sqrt_p * (t_sup - tj)

            elif any_heat and not any_cool:
                cont[ctrl["temp_idx"]] = 1.0
                if r_idx_ahu is not None:
                    cont[r_idx_ahu] = 1.0
                f_vals = [min(fh, f_coil_est) for fh in fh_list]
                f_max = max(f_vals) if f_vals else 0.0
                req_tw_k = (
                    t_mix_07
                    + (f_max / _COIL_CAP_RATIO) * max(1.0, _MAX_DISCHARGE_K - t_mix_07)
                    + self.cfg.hws_temp_margin_k
                )
                if req_tw_k > max_req_tw:
                    max_req_tw = req_tw_k
                p_pa = float(
                    np.clip(self._sp_max_pa * f_max * f_max, _STATIC_PRESSURE_MIN_PA, self._sp_max_pa)
                )
                sqrt_p = float(np.sqrt(p_pa / self._sp_max_pa))
                if p_idx is not None:
                    cont[p_idx] = np.float32(np.clip(2.0 * (p_pa / self._sp_max_pa) - 1.0, -1.0, 1.0))
                for (_, t_idx, _, _, d_act, r_act), fj, tj, lo_j in zip(zones, f_vals, z_temps, z_los):
                    if fj > 1e-4:
                        dj = float(np.clip(fj / max(0.1, sqrt_p), 0.0, 1.0))
                        rj = float(np.clip(self.cfg.reheat_valve_overdrive * fj / max(0.05, f_coil_est), 0.0, 1.0))
                    else:
                        dj = 0.0
                        if (
                            self.cfg.cold_temper_band_k > 0.0
                            and t_mix_07 < lo_j - 2.0
                            and tj < lo_j + self.cfg.cold_temper_band_k
                            and tw_act > t_mix_07 + 2.0
                        ):
                            f_min = 0.1 * sqrt_p
                            rj = float(
                                np.clip(
                                    f_min * (lo_j + 0.05 - t_mix_07) / max(1.0, (tw_act - t_mix_07) * _COIL_CAP_RATIO),
                                    0.0,
                                    1.0,
                                )
                            )
                        else:
                            rj = 0.0
                    if d_act is not None:
                        cont[d_act] = np.float32(2.0 * dj - 1.0)
                    if r_act is not None:
                        cont[r_act] = np.float32(2.0 * rj - 1.0)
                        if rj > 1e-4:
                            active_reheat_entries.append((r_act, rj))
                    zone_heating_info.append((t_idx, max(0.1, dj) * sqrt_p, rj, t_mix_07, tj))

            else:
                if has_oat and t_oat < t_ret - 0.8:
                    t_sup = max(self._sat_min_k + 3.0, min(t_ret - 3.0, t_mix_07))
                    oa_frac = float(np.clip((t_ret - t_sup) / max(0.5, t_ret - t_oat), 0.3, 1.0))
                    recirc = 1.0 - oa_frac
                    if r_idx_ahu is not None:
                        cont[r_idx_ahu] = np.float32(2.0 * recirc - 1.0)
                    cont[ctrl["temp_idx"]] = (
                        1.0
                        if t_oat <= t_sup
                        else np.float32(2.0 * (t_sup - self._sat_min_k) / sat_span - 1.0)
                    )
                else:
                    t_sup = self._sat_min_k + 3.0
                    if r_idx_ahu is not None:
                        cont[r_idx_ahu] = 1.0
                    cont[ctrl["temp_idx"]] = np.float32(2.0 * (t_sup - self._sat_min_k) / sat_span - 1.0)
                f_coil = float(
                    np.clip(
                        _COIL_CAP_RATIO
                        * self.cfg.reheat_flow_headroom
                        * max(1.0, tw_act - t_sup)
                        / max(1.0, _MAX_DISCHARGE_K - t_sup),
                        0.08,
                        1.0,
                    )
                )
                f_vals = []
                r_vals = []
                f_heat_max_m = 0.0
                for fc, fh, tj in zip(fc_list, fh_list, z_temps):
                    if fc > 1e-4:
                        fj = (
                            float(np.clip(fc * (tj - self._sat_min_k) / max(2.0, tj - t_sup), 0.0, 1.0))
                            if t_sup > self._sat_min_k + 0.2
                            else fc
                        )
                        rj = 0.0
                    elif fh > 1e-4:
                        fj = min(fh, f_coil)
                        rj = float(np.clip(self.cfg.reheat_valve_overdrive * fj / max(0.05, f_coil), 0.0, 1.0))
                        if fj > f_heat_max_m:
                            f_heat_max_m = fj
                    else:
                        fj, rj = 0.0, 0.0
                    f_vals.append(fj)
                    r_vals.append(rj)
                if f_heat_max_m > 1e-4:
                    req_tw_k = (
                        t_sup
                        + (f_heat_max_m / _COIL_CAP_RATIO) * max(1.0, _MAX_DISCHARGE_K - t_sup)
                        + self.cfg.hws_temp_margin_k
                    )
                    if req_tw_k > max_req_tw:
                        max_req_tw = req_tw_k
                f_max = max(f_vals) if f_vals else 0.0
                p_pa = float(
                    np.clip(self._sp_max_pa * f_max * f_max, _STATIC_PRESSURE_MIN_PA, self._sp_max_pa)
                )
                sqrt_p = float(np.sqrt(p_pa / self._sp_max_pa))
                if p_idx is not None:
                    cont[p_idx] = np.float32(np.clip(2.0 * (p_pa / self._sp_max_pa) - 1.0, -1.0, 1.0))
                for (_, t_idx, _, _, d_act, r_act), fj, rj, tj in zip(zones, f_vals, r_vals, z_temps):
                    dj = float(np.clip(fj / max(0.1, sqrt_p), 0.0, 1.0)) if fj > 1e-4 else 0.0
                    if d_act is not None:
                        cont[d_act] = np.float32(2.0 * dj - 1.0)
                    if r_act is not None:
                        cont[r_act] = np.float32(2.0 * rj - 1.0)
                        if rj > 1e-4:
                            active_reheat_entries.append((r_act, rj))
                    zone_heating_info.append((t_idx, max(0.1, dj) * sqrt_p, rj, t_sup, tj))

        if active_reheat_entries:
            if 0 <= self.water_discrete_idx < self.n_discrete:
                disc[self.water_discrete_idx] = 1
            if self.cfg.use_exact_water_loop:
                inv_od = 1.0 / max(1.0, self.cfg.reheat_valve_overdrive)
                w_entries = [(r_act, min(1.0, rj * inv_od)) for r_act, rj in active_reheat_entries]
                w_max = max(w for _, w in w_entries)
                dp_frac = float(np.clip(w_max * w_max, 0.001, 1.0))
                sqrt_dp = float(np.sqrt(dp_frac))
                r_scale = 1.0 / max(1e-4, sqrt_dp)
                for r_act, wj in w_entries:
                    cont[r_act] = np.float32(2.0 * min(1.0, wj * r_scale) - 1.0)
                for t_idx, f_eff, rj, t_in, tj in zone_heating_info:
                    r_eff = min(1.0, min(1.0, rj * inv_od) * r_scale) * sqrt_dp
                    eff_coil = min(1.0, r_eff * _COIL_CAP_RATIO / max(0.01, f_eff))
                    t_disch = min(_MAX_DISCHARGE_K, t_in + eff_coil * max(0.0, tw_act - t_in))
                    u_curr[t_idx] = f_eff * (t_disch - tj)
                if self.water_pressure_idx is not None:
                    cont[self.water_pressure_idx] = np.float32(2.0 * dp_frac - 1.0)
                if self.water_temp_idx is not None:
                    if (
                        is_active
                        and rem_day_h <= self.cfg.boiler_discharge_h
                        and tw_act > max(self._water_min_k + 2.0, max_req_tw - self.cfg.hws_temp_margin_k + 1.0)
                    ):
                        tw_tgt = self._water_min_k
                    elif tw_act >= max(max_req_tw, self.cfg.hws_pump_opt_temp_k if w_max > 0.25 else max_req_tw) + 1.5:
                        tw_tgt = self._water_min_k
                    else:
                        base_tw = max(max_req_tw, self.cfg.hws_pump_opt_temp_k if w_max > 0.25 else max_req_tw)
                        tw_tgt = float(np.clip(base_tw, self._water_min_k, self._water_max_k))
                    w_span = max(1.0, self._water_max_k - self._water_min_k)
                    cont[self.water_temp_idx] = np.float32(2.0 * (tw_tgt - self._water_min_k) / w_span - 1.0)
            else:
                r_max_all = max(rj for _, rj in active_reheat_entries)
                dp_frac = float(np.clip(r_max_all * r_max_all, self.cfg.min_hws_dp_frac, 1.0))
                sqrt_dp = float(np.sqrt(dp_frac))
                r_scale = 1.0 / sqrt_dp
                for r_act, rj in active_reheat_entries:
                    cont[r_act] = np.float32(2.0 * min(1.0, rj * r_scale) - 1.0)
                for t_idx, f_eff, rj, t_in, tj in zone_heating_info:
                    r_eff = min(1.0, rj * r_scale) * sqrt_dp
                    eff_coil = min(1.0, r_eff * _COIL_CAP_RATIO / max(0.01, f_eff))
                    t_disch = min(_MAX_DISCHARGE_K, t_in + eff_coil * max(0.0, tw_act - t_in))
                    u_curr[t_idx] = f_eff * (t_disch - tj)
                if self.water_pressure_idx is not None:
                    cont[self.water_pressure_idx] = np.float32(2.0 * dp_frac - 1.0)
                if self.water_temp_idx is not None:
                    if self.cfg.use_dynamic_boiler:
                        tw_tgt = float(np.clip(max_req_tw, self._water_min_k, self._water_max_k))
                        if (
                            is_active
                            and rem_day_h <= self.cfg.boiler_discharge_h
                            and tw_act > max(self._water_min_k + 5.0, max_req_tw - self.cfg.hws_temp_margin_k + 2.0)
                        ):
                            tw_tgt = self._water_min_k
                    else:
                        if (np.isfinite(oat_k) and oat_k < 280.0) or r_max_all > 0.25:
                            tw_tgt = self._water_max_k
                        else:
                            tw_tgt = self.cfg.hws_min_temp_k + (self._water_max_k - self.cfg.hws_min_temp_k) * float(
                                np.clip(r_max_all / 0.25, 0.0, 1.0)
                            )
                    w_span = max(1.0, self._water_max_k - self._water_min_k)
                    cont[self.water_temp_idx] = np.float32(2.0 * (tw_tgt - self._water_min_k) / w_span - 1.0)
        else:
            for t_idx, f_eff, _, t_in, tj in zone_heating_info:
                u_curr[t_idx] = f_eff * (t_in - tj)
            if 0 <= self.water_discrete_idx < self.n_discrete:
                disc[self.water_discrete_idx] = 0
            if self.water_temp_idx is not None:
                if (
                    in_precond
                    and self.cfg.precond_boiler_lead_h > 0.0
                    and h_to <= self.cfg.precond_boiler_lead_h
                    and oat_allows_heat
                    and all_teff
                    and min(all_teff.values()) < c_lo - 1.0
                ):
                    tw_tgt = float(np.clip(self.cfg.precond_boiler_target_k, self._water_min_k, self._water_max_k))
                    w_span = max(1.0, self._water_max_k - self._water_min_k)
                    cont[self.water_temp_idx] = np.float32(2.0 * (tw_tgt - self._water_min_k) / w_span - 1.0)
                else:
                    cont[self.water_temp_idx] = -1.0
            if self.water_pressure_idx is not None:
                cont[self.water_pressure_idx] = -1.0

        self._u_prev2 = self._u_prev1
        self._u_prev1 = u_curr
        self._prev_y = all_y
        self._prev_teff = all_teff

        cont = np.nan_to_num(cont, nan=-1.0, posinf=1.0, neginf=-1.0)
        cont = np.clip(cont, -1.0, 1.0).astype(np.float32)
        disc = np.clip(disc, 0, 1).astype(np.int32)
        return {"continuous_action": cont, "discrete_action": disc}

    def _eval_ahu_candidate_vec(
        self,
        z_tfree: np.ndarray,
        z_alpha: np.ndarray,
        z_lo: np.ndarray,
        z_hi: np.ndarray,
        tgt_lo: np.ndarray,
        tgt_hi: np.ndarray,
        t_oat: float,
        has_oat: bool,
        tw_act: float,
        oat_allows_heat: bool,
        t_sup_cmd: float,
        r_cmd: float,
        p_pa: float,
        h_obj: float,
        lam_e: float,
        lam_g: float,
        is_cool_cand: bool,
        is_heat_cand: bool,
    ) -> tuple[float, np.ndarray, np.ndarray, float, float, float, float, float]:
        sqrt_p = float(np.sqrt(p_pa / self._sp_max_pa))
        f_min = 0.1 * sqrt_p
        n_z = z_tfree.shape[0]
        inv_sp = 1.0 / max(0.1, sqrt_p)

        t_ret0 = float(np.mean(z_tfree))
        t_mix0 = (r_cmd * t_ret0 + (1.0 - r_cmd) * t_oat) if has_oat else t_ret0
        t_sup0 = min(t_mix0, t_sup_cmd)

        f_coil = float(
            np.clip(
                _COIL_CAP_RATIO
                * self.cfg.reheat_flow_headroom
                * max(1.0, tw_act - t_sup0)
                / max(1.0, _MAX_DISCHARGE_K - t_sup0),
                0.08,
                1.0,
            )
        )

        d_arr = np.zeros(n_z, dtype=np.float64)
        is_c = np.zeros(n_z, dtype=np.bool_)
        if is_cool_cand:
            c_mask = (z_tfree > tgt_hi + 0.005) & (t_sup0 < tgt_hi - 0.5)
            if np.any(c_mask):
                fc = (z_tfree - tgt_hi) / np.maximum(1e-4, z_alpha * np.maximum(1.0, tgt_hi - t_sup0))
                active_c = c_mask & (fc >= 0.004)
                d_arr = np.where(active_c, np.clip(fc * inv_sp, 0.0, 1.0), d_arr)
                is_c = active_c
        if is_heat_cand:
            can_h = (oat_allows_heat | (z_tfree < z_lo - 4.0)) & (~is_c)
            h_mask = can_h & (z_tfree < tgt_lo - 0.005)
            if np.any(h_mask):
                fh = np.minimum(
                    f_coil,
                    (tgt_lo - z_tfree) / np.maximum(1e-4, z_alpha * np.maximum(1.0, _MAX_DISCHARGE_K - tgt_lo)),
                )
                active_h = h_mask & (fh >= 0.004)
                d_arr = np.where(active_h, np.clip(fh * inv_sp, 0.0, 1.0), d_arr)

        f_act = np.maximum(f_min, d_arr * sqrt_p)
        q_sum = float(np.sum(f_act))
        t_ret_w = float(np.dot(f_act, z_tfree) / max(1e-9, q_sum))
        t_mix_w = (r_cmd * t_ret_w + (1.0 - r_cmd) * t_oat) if has_oat else t_ret_w
        t_sup_act = min(t_mix_w, t_sup_cmd)

        r_arr = np.zeros(n_z, dtype=np.float64)
        td_arr = np.full(n_z, t_sup_act, dtype=np.float64)
        q_gas = 0.0
        req_tw_k = self._water_min_k
        if is_heat_cand and tw_act > t_sup_act + 1.0:
            af = z_alpha * f_act
            t_unrh = (z_tfree + af * t_sup_act) / (1.0 + af)
            rh_cand = (~is_c) & (oat_allows_heat | (z_tfree < z_lo - 4.0)) & (t_unrh < tgt_lo - 0.005)
            if np.any(rh_cand):
                t_d_req = np.minimum(_MAX_DISCHARGE_K, tgt_lo + (tgt_lo - z_tfree) / np.maximum(1e-4, af))
                eff_max = np.minimum(1.0, _COIL_CAP_RATIO / np.maximum(0.01, f_act))
                t_d_max = np.minimum(_MAX_DISCHARGE_K, t_sup_act + eff_max * max(0.0, tw_act - t_sup_act))
                t_d_act = np.minimum(t_d_req, t_d_max)
                rh_on = rh_cand & (t_d_act > t_sup_act + 0.1)
                if np.any(rh_on):
                    eff_req = (t_d_act - t_sup_act) / max(1.0, tw_act - t_sup_act)
                    od_v = np.where(t_d_act >= _MAX_DISCHARGE_K - 0.5, self.cfg.reheat_valve_overdrive, 1.0)
                    r_calc = np.clip(od_v * eff_req * f_act / _COIL_CAP_RATIO, 0.0, 1.0)
                    r_arr = np.where(rh_on, r_calc, 0.0)
                    td_arr = np.where(rh_on, t_d_act, t_sup_act)
                    q_gas = float(np.sum(np.where(rh_on, 2412.0 * f_act * (t_d_act - t_sup_act), 0.0)))
                    req_tw_arr = np.where(
                        rh_on,
                        t_sup_act + (f_act / _COIL_CAP_RATIO) * np.maximum(1.0, t_d_req - t_sup_act) + self.cfg.hws_temp_margin_k,
                        self._water_min_k,
                    )
                    req_tw_k = float(np.max(req_tw_arr))

        af_all = z_alpha * f_act
        t_next = (z_tfree + af_all * td_arr) / (1.0 + af_all)
        dev = np.maximum(0.0, np.maximum(z_lo - t_next, t_next - z_hi))
        pen = np.where(dev <= 5.0, dev, 5.0 + ((dev - 5.0) ** 2) / 5.0)
        j_comf = h_obj * self._lam_comf_per_k * float(np.sum(pen))

        p_fan = 2.0 * q_sum * p_pa * (2.0 - r_cmd) / 0.9
        p_ac = 2412.0 * q_sum * max(0.0, t_mix_w - t_sup_act) / 3.5
        r_max = float(np.max(r_arr))
        if r_max > 1e-4:
            dp_frac = float(np.clip(r_max * r_max, self.cfg.min_hws_dp_frac, 1.0))
            dp_bar = 20.0 * dp_frac
            qw = float(np.sum(r_arr)) * (0.108 / 3600.0) * float(np.sqrt(20.0))
            p_pmp = qw * (dp_bar * 1e5) / 0.98
        else:
            p_pmp = 0.0

        j_tot = j_comf + lam_e * (p_fan + p_ac + p_pmp) + lam_g * q_gas
        return j_tot, d_arr, r_arr, q_gas, req_tw_k, t_sup_cmd, r_cmd, p_pa

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        if not self.cfg.use_two_state_mpc:
            return self._get_base_action(obs)

        self._mpc_steps += 1
        oat_k = float(obs[self._primary_oat_idx]) if self._primary_oat_idx is not None else float("nan")
        h_exact, day = self._get_time_features(obs)
        cm_now = (
            bool(float(obs[self._comfort_now_idx]) > 0.5)
            if self._comfort_now_idx is not None
            else (day < 5 and self.morning_start_hour <= h_exact < self.evening_start_hour)
        )
        cm_step_curr = 1.0 if cm_now else 0.0
        beta_w = float(self.cfg.mpc_beta_wall)

        all_y: dict[int, float] = {}
        all_tfree: dict[int, float] = {}
        all_alpha: dict[int, float] = {}
        all_sig: dict[int, float] = {}

        for ctrl in self.ahu_controllers:
            t_oat_ahu = float(obs[ctrl["oat_idx"]]) if ctrl.get("oat_idx") is not None else oat_k
            for _, t_idx, _, _, _, _ in ctrl["zones"]:
                y_val = self._denorm_temp(obs[t_idx])
                all_y[t_idx] = y_val
                if t_idx not in self._tw_obs:
                    self._tw_obs[t_idx] = y_val
                    w, _ = self._init_zone_kalman(t_idx)
                else:
                    if t_idx in self._y_prev_obs and t_idx in self._f_prev2:
                        w = self._update_2state_kalman(
                            t_idx,
                            self._y_prev_obs[t_idx],
                            y_val,
                            self._tw_prev_obs[t_idx],
                            self._oat_prev2,
                            self._cm_prev2,
                            self._f_prev2[t_idx],
                            self._td_prev2[t_idx],
                        )
                    else:
                        w = self._rls_w[t_idx]
                    self._tw_obs[t_idx] = (1.0 - beta_w) * self._tw_obs[t_idx] + beta_w * y_val

                b_j = self._res_bias.get(t_idx, 0.0)
                tw_o = self._tw_obs[t_idx]
                oat1 = self._oat_prev1 if np.isfinite(self._oat_prev1) else t_oat_ahu
                od1 = (oat1 - y_val) if np.isfinite(oat1) else 0.0
                df1 = w[0] * (tw_o - y_val) + w[1] * od1 + w[2] * self._cm_prev1 + w[3] + b_j
                f1 = self._f_prev1.get(t_idx, 0.0)
                td1 = self._td_prev1.get(t_idx, y_val)
                a_j = float(w[4])
                t_hat = float(
                    np.clip(
                        (y_val + df1 + a_j * f1 * td1) / (1.0 + a_j * f1),
                        min(y_val, td1) - 4.0,
                        max(y_val, td1) + 4.0,
                    )
                )
                tw_hat = (1.0 - beta_w) * tw_o + beta_w * t_hat

                od2 = (t_oat_ahu - t_hat) if np.isfinite(t_oat_ahu) else 0.0
                df2 = w[0] * (tw_hat - t_hat) + w[1] * od2 + w[2] * cm_step_curr + w[3] + b_j
                t_free = float(t_hat + np.clip(df2, -6.0, 6.0))

                all_tfree[t_idx] = t_free
                all_alpha[t_idx] = a_j
                all_sig[t_idx] = float(np.sqrt(max(1e-5, self._res_var.get(t_idx, 0.008))))

        m_start = float(self.morning_start_hour)
        if cm_now and self._occupants_idx is not None:
            occ_val = float(obs[self._occupants_idx])
            if occ_val > 0.01:
                self._seen_occ_today = True
            if h_exact < m_start + 0.05:
                self._seen_occ_today = False
        elif not cm_now:
            self._seen_occ_today = False

        if (
            self.cfg.use_pm_zero_occ_shutoff
            and cm_now
            and h_exact >= 13.0
            and self._occupants_idx is not None
            and float(obs[self._occupants_idx]) <= 0.01
        ):
            cont = np.full(self.n_continuous, -1.0, dtype=np.float32)
            disc = np.zeros(self.n_discrete, dtype=np.int32)
            for idx in self.recirculation_indices:
                cont[idx] = 1.0
            self._prev_y = all_y
            self._prev_teff = all_y
            f_m, td_m = self._extract_actual_f_td(obs, cont, disc, oat_k)
            self._commit_2state_history(all_y, f_m, td_m, oat_k, cm_step_curr)
            return {"continuous_action": cont, "discrete_action": disc}

        is_holiday_shutoff = (
            self.cfg.use_holiday_shutoff
            and cm_now
            and (self._occupants_idx is not None)
            and (h_exact >= m_start + self._eff_holiday_detect_h)
            and (not self._seen_occ_today)
            and (float(obs[self._occupants_idx]) <= 0.01)
        )
        if is_holiday_shutoff:
            cont = np.full(self.n_continuous, -1.0, dtype=np.float32)
            disc = np.zeros(self.n_discrete, dtype=np.int32)
            for idx in self.recirculation_indices:
                cont[idx] = 1.0
            self._prev_y = all_y
            self._prev_teff = all_y
            f_m, td_m = self._extract_actual_f_td(obs, cont, disc, oat_k)
            self._commit_2state_history(all_y, f_m, td_m, oat_k, cm_step_curr)
            return {"continuous_action": cont, "discrete_action": disc}

        in_mpc_window = (
            cm_now
            and (h_exact >= m_start + self.cfg.mpc_start_after_h)
            and ((float(self.evening_start_hour) - h_exact) > self.cfg.eod_shutoff_lead_h)
            and (self._mpc_steps > 30)
        )

        if not in_mpc_window:
            orig_ramp = self.cfg.precond_heat_ramp_kph
            orig_max_pre = self.cfg.max_precond_hours
            min_t = min(all_y.values()) if all_y else 294.0
            if self.cfg.deep_cold_thresh_k > 0.0 and min_t < self.cfg.deep_cold_thresh_k:
                frac = float(np.clip((self.cfg.deep_cold_thresh_k - min_t) / 12.0, 0.0, 1.0))
                self.cfg.precond_heat_ramp_kph = orig_ramp + frac * (self.cfg.deep_cold_ramp_kph - orig_ramp)
                self.cfg.max_precond_hours = max(orig_max_pre, self.cfg.deep_cold_max_pre_h)
            try:
                res_base = self._get_base_action(obs)
            finally:
                self.cfg.precond_heat_ramp_kph = orig_ramp
                self.cfg.max_precond_hours = orig_max_pre

            if self.cfg.morning_heat_gate_hi_m > 0.0 and (m_start - 0.25) <= h_exact < (m_start + 0.25):
                _, c_hi_g = self.comfort_temp_window
                cont_b = res_base["continuous_action"]
                any_rh = False
                for ctrl in self.ahu_controllers:
                    for _, t_idx, _, _, d_act, r_act in ctrl["zones"]:
                        if r_act is not None and cont_b[r_act] > -0.99:
                            if all_y[t_idx] >= c_hi_g - self.cfg.morning_heat_gate_hi_m:
                                cont_b[r_act] = -1.0
                                if d_act is not None and all_y[t_idx] < c_hi_g - 0.4:
                                    cont_b[d_act] = -1.0
                            else:
                                any_rh = True
                if not any_rh and 0 <= self.water_discrete_idx < self.n_discrete:
                    res_base["discrete_action"][self.water_discrete_idx] = 0

            f_m, td_m = self._extract_actual_f_td(
                obs, res_base["continuous_action"], res_base["discrete_action"], oat_k
            )
            self._commit_2state_history(all_y, f_m, td_m, oat_k, cm_step_curr)
            return res_base

        self._prev_y = all_y
        self._prev_teff = all_y
        self._int_cool.clear()
        self._int_heat.clear()

        cont = np.full(self.n_continuous, -1.0, dtype=np.float32)
        disc = np.zeros(self.n_discrete, dtype=np.int32)
        for idx in self.recirculation_indices:
            cont[idx] = 1.0

        c_lo, c_hi = self.comfort_temp_window
        tw_act = self._current_water_temp_k(obs)
        oat_allows_heat = (not np.isfinite(oat_k)) or (oat_k < c_lo - self.cfg.hot_oat_heat_gate_k)
        rem_day_h = max(0.0, float(self.evening_start_hour) - h_exact - 0.0833)
        rem_steps = max(1.0, rem_day_h * 12.0)
        ev_scale = float(np.clip(rem_day_h / max(0.05, self.cfg.mpc_eod_coast_h), 0.0, 1.0))

        hr_idx = int(np.clip(int(h_exact), 0, 23))
        lam_e = float(_LAM_ELEC_H[hr_idx]) / max(1, self.n_ahu)
        lam_g = float(_LAM_GAS_H[hr_idx]) / max(1, self.n_ahu)
        h_kkt = min(float(self.cfg.kkt_horizon_steps), rem_steps)
        h_gate = min(float(self.cfg.ahu_gate_horizon), rem_steps)
        h_obj = min(float(self.cfg.ahu_search_horizon), rem_steps)

        active_reheat_entries: list[tuple[int, float]] = []
        q_coils_total = 0.0
        max_req_tw = self._water_min_k
        sat_span = max(1.0, self._sat_max_k - self._sat_min_k)

        for ctrl in self.ahu_controllers:
            zones = ctrl["zones"]
            if not zones:
                continue
            n_z = len(zones)
            z_tfree = np.array([all_tfree[z[1]] for z in zones], dtype=np.float64)
            z_alpha = np.array([all_alpha[z[1]] for z in zones], dtype=np.float64)
            z_sig = np.array([all_sig[z[1]] for z in zones], dtype=np.float64)
            z_lo = np.zeros(n_z, dtype=np.float64)
            z_hi = np.zeros(n_z, dtype=np.float64)
            for i, (_, _, h_sp_idx, c_sp_idx, _, _) in enumerate(zones):
                lo_j, hi_j = self._zone_band(obs, h_sp_idx, c_sp_idx, self.comfort_temp_window)
                z_lo[i], z_hi[i] = lo_j, hi_j

            tgt_hi = np.maximum(
                z_lo + 0.2, z_hi - (self.cfg.mpc_base_cool_m + self.cfg.mpc_k_sigma * z_sig) * ev_scale
            )
            tgt_lo = np.minimum(
                z_hi - 0.2, z_lo + (self.cfg.mpc_base_heat_m + self.cfg.mpc_k_sigma * z_sig) * ev_scale
            )

            t_oat = float(obs[ctrl["oat_idx"]]) if ctrl.get("oat_idx") is not None else oat_k
            has_oat = bool(np.isfinite(t_oat))
            t_ret_est = float(np.mean(z_tfree))
            t_mix_07 = (0.7 * t_ret_est + 0.3 * t_oat) if has_oat else self._sat_min_k
            f_coil_est = float(
                np.clip(
                    _COIL_CAP_RATIO
                    * self.cfg.reheat_flow_headroom
                    * max(1.0, tw_act - t_mix_07)
                    / max(1.0, _MAX_DISCHARGE_K - t_mix_07),
                    0.08,
                    1.0,
                )
            )

            if self.cfg.use_kkt_target:
                dt_ac = max(0.0, t_mix_07 - self._sat_min_k)
                if dt_ac > 0.5:
                    c_kkt = z_tfree > tgt_hi
                    if np.any(c_kkt):
                        num = lam_e * (2412.0 / 3.5) * dt_ac * np.maximum(1.0, z_tfree - self._sat_min_k)
                        den = np.maximum(1e-9, z_alpha * h_kkt * self._lam_comf_per_k)
                        t_kkt = self._sat_min_k + np.sqrt(num / den)
                        tgt_hi = np.where(c_kkt & (t_kkt > tgt_hi), np.minimum(np.minimum(z_tfree, z_hi + 4.0), t_kkt), tgt_hi)
                h_kkt_mask = (oat_allows_heat | (z_tfree < z_lo - 4.0)) & (z_tfree < tgt_lo)
                if np.any(h_kkt_mask):
                    dt_gas = max(1.0, _MAX_DISCHARGE_K - t_mix_07)
                    num = lam_g * 2412.0 * dt_gas * np.maximum(1.0, _MAX_DISCHARGE_K - z_tfree)
                    den = np.maximum(1e-9, z_alpha * h_kkt * self._lam_comf_per_k)
                    t_kkt = _MAX_DISCHARGE_K - np.sqrt(num / den)
                    tgt_lo = np.where(h_kkt_mask & (t_kkt < tgt_lo), np.maximum(np.maximum(z_tfree, z_lo - 4.0), t_kkt), tgt_lo)

            fc_raw = np.where(
                z_tfree > tgt_hi + 0.005,
                np.clip((z_tfree - tgt_hi) / np.maximum(1e-4, z_alpha * np.maximum(1.0, tgt_hi - self._sat_min_k)), 0.0, 1.0),
                0.0,
            )
            fh_raw = np.where(
                (oat_allows_heat | (z_tfree < z_lo - 4.0)) & (z_tfree < tgt_lo - 0.005),
                np.clip((tgt_lo - z_tfree) / np.maximum(1e-4, z_alpha * np.maximum(1.0, _MAX_DISCHARGE_K - tgt_lo)), 0.0, f_coil_est),
                0.0,
            )
            fc_list = np.where(fc_raw >= 0.004, fc_raw, 0.0)
            fh_list = np.where((fh_raw >= 0.004) & (fc_list <= 0.0), fh_raw, 0.0)

            any_cool = bool(np.any(fc_list > 1e-4))
            any_heat = bool(np.any(fh_list > 1e-4))
            if not any_cool and not any_heat:
                continue

            p_idx = ctrl.get("pressure_idx")
            r_idx_ahu = ctrl.get("recirc_idx")

            if any_heat and not any_cool:
                f_max = float(np.max(fh_list))
                p_pa = float(
                    np.clip(self._sp_max_pa * f_max * f_max, _STATIC_PRESSURE_MIN_PA, self._sp_max_pa)
                )
                sqrt_p = float(np.sqrt(p_pa / self._sp_max_pa))
                f_act_est = np.maximum(0.1 * sqrt_p, fh_list)
                q_sum = float(np.sum(f_act_est))
                t_ret_w = float(np.dot(f_act_est, z_tfree) / max(1e-9, q_sum))
                t_mix_w = (0.7 * t_ret_w + 0.3 * t_oat) if has_oat else self._sat_min_k

                if self.cfg.use_ahu_econ_gate:
                    dev_off = np.maximum(0.0, np.maximum(z_lo - z_tfree, z_tfree - z_hi))
                    pen_off = np.where(dev_off <= 5.0, dev_off, 5.0 + ((dev_off - 5.0) ** 2) / 5.0)
                    j_off = self._lam_comf_per_k * float(np.sum(pen_off))
                    f_coil_w = float(
                        np.clip(
                            _COIL_CAP_RATIO
                            * self.cfg.reheat_flow_headroom
                            * max(1.0, tw_act - t_mix_w)
                            / max(1.0, _MAX_DISCHARGE_K - t_mix_w),
                            0.08,
                            1.0,
                        )
                    )
                    fan_w = 2.0 * q_sum * p_pa * 1.3 / 0.9
                    td_est = np.where(
                        fh_list > 1e-4,
                        np.minimum(_MAX_DISCHARGE_K, t_mix_w + np.minimum(1.0, f_coil_w / np.maximum(0.01, f_act_est)) * max(0.0, tw_act - t_mix_w)),
                        t_mix_w,
                    )
                    gas_w = float(np.sum(np.where(fh_list > 1e-4, 2412.0 * f_act_est * np.maximum(0.0, td_est - t_mix_w), 0.0)))
                    af_e = z_alpha * f_act_est
                    t_n = (z_tfree + af_e * td_est) / (1.0 + af_e)
                    dev_on = np.maximum(0.0, np.maximum(z_lo - t_n, t_n - z_hi))
                    pen_on = np.where(dev_on <= 5.0, dev_on, 5.0 + ((dev_on - 5.0) ** 2) / 5.0)
                    j_on_c = self._lam_comf_per_k * float(np.sum(pen_on))
                    if (lam_e * fan_w + lam_g * gas_w) >= h_gate * max(0.0, j_off - j_on_c):
                        continue

                disc[ctrl["run_discrete_idx"]] = 1
                cont[ctrl["temp_idx"]] = 1.0
                if r_idx_ahu is not None:
                    cont[r_idx_ahu] = 1.0
                if p_idx is not None:
                    cont[p_idx] = np.float32(np.clip(2.0 * (p_pa / self._sp_max_pa) - 1.0, -1.0, 1.0))
                f_min_ahu = 0.1 * sqrt_p
                d_arr = np.where(fh_list > 1e-4, np.clip(fh_list / max(0.1, sqrt_p), 0.0, 1.0), 0.0)
                f_act_i = np.maximum(f_min_ahu, d_arr * sqrt_p)
                af_i = z_alpha * f_act_i
                t_unrh = (z_tfree + af_i * t_mix_w) / (1.0 + af_i)
                rh_mask = (oat_allows_heat | (z_tfree < z_lo - 4.0)) & (t_unrh < tgt_lo - 0.005) & (tw_act > t_mix_w + 1.0)
                r_arr = np.zeros(n_z, dtype=np.float64)
                if np.any(rh_mask):
                    t_d_req = np.minimum(_MAX_DISCHARGE_K, tgt_lo + (tgt_lo - z_tfree) / np.maximum(1e-4, af_i))
                    rh_on = rh_mask & (t_d_req > t_mix_w + 0.1)
                    if np.any(rh_on):
                        eff_req = (t_d_req - t_mix_w) / max(1.0, tw_act - t_mix_w)
                        od_i = np.where(t_d_req >= _MAX_DISCHARGE_K - 0.5, self.cfg.reheat_valve_overdrive, 1.0)
                        r_arr = np.where(rh_on, np.clip(od_i * eff_req * f_act_i / _COIL_CAP_RATIO, 0.0, 1.0), 0.0)
                        req_tw_arr = np.where(
                            rh_on,
                            t_mix_w + (f_act_i / _COIL_CAP_RATIO) * np.maximum(1.0, t_d_req - t_mix_w) + self.cfg.hws_temp_margin_k,
                            self._water_min_k,
                        )
                        req_tw_k = float(np.max(req_tw_arr))
                        if req_tw_k > max_req_tw:
                            max_req_tw = req_tw_k
                        q_coils_total += float(np.sum(np.where(rh_on, 2412.0 * f_act_i * np.maximum(0.0, t_d_req - t_mix_w), 0.0)))
                for i, (_, _, _, _, d_act, r_act) in enumerate(zones):
                    if d_act is not None:
                        cont[d_act] = np.float32(2.0 * d_arr[i] - 1.0)
                    if r_act is not None:
                        cont[r_act] = np.float32(2.0 * r_arr[i] - 1.0)
                        if r_arr[i] > 1e-4:
                            active_reheat_entries.append((r_act, float(r_arr[i])))
            elif self.cfg.use_ahu_search:
                dev_off = np.maximum(0.0, np.maximum(z_lo - z_tfree, z_tfree - z_hi))
                pen_off = np.where(dev_off <= 5.0, dev_off, 5.0 + ((dev_off - 5.0) ** 2) / 5.0)
                best_j = h_obj * self._lam_comf_per_k * float(np.sum(pen_off))
                best_sol = None

                cands: list[tuple[float, float, bool, bool]] = []
                if any_cool and not any_heat:
                    cands.append((self._sat_min_k, 0.7, True, False))
                    if has_oat and t_oat < t_ret_est - 0.5:
                        cands.append((self._sat_min_k, 0.0, True, False))
                        max_th = float(np.max(tgt_hi))
                        for rc in (0.0, 0.20, 0.40, 0.55, 0.70):
                            if rc * t_ret_est + (1.0 - rc) * t_oat < max_th - 0.5:
                                cands.append((self._sat_max_k, rc, True, False))
                    if oat_allows_heat and bool(np.any(z_tfree < z_lo + 0.8)):
                        for ts_c in (288.0, 291.0, 294.0):
                            cands.append((ts_c, 0.7, True, True))
                            if has_oat and t_oat < t_ret_est - 0.8:
                                cands.append((ts_c, 0.0, True, True))
                else:
                    if has_oat and t_oat < t_ret_est - 0.5:
                        for rc in (0.0, 0.25, 0.50, 0.70):
                            cands.append((self._sat_max_k, rc, True, True))
                    for ts_c in (285.0, 287.5, 290.0, 292.5, 295.0):
                        cands.append((ts_c, 0.7, True, True))
                        if has_oat and t_oat < t_ret_est - 0.8:
                            cands.append((ts_c, 0.0, True, True))

                for ts_cmd, r_cmd, ic_f, ih_f in cands:
                    t_mix0 = (r_cmd * t_ret_est + (1.0 - r_cmd) * t_oat) if has_oat else t_ret_est
                    t_s0 = min(t_mix0, ts_cmd)
                    f_max_est = 0.0
                    if ic_f:
                        cm = (z_tfree > tgt_hi + 0.005) & (t_s0 < tgt_hi - 0.5)
                        if np.any(cm):
                            f_max_est = max(
                                f_max_est,
                                float(np.max(np.where(cm, np.minimum(1.0, (z_tfree - tgt_hi) / np.maximum(1e-4, z_alpha * np.maximum(1.0, tgt_hi - t_s0))), 0.0))),
                            )
                    if ih_f:
                        hm = (oat_allows_heat | (z_tfree < z_lo - 4.0)) & (z_tfree < tgt_lo - 0.005)
                        if np.any(hm):
                            f_max_est = max(
                                f_max_est,
                                float(np.max(np.where(hm, np.minimum(f_coil_est, (tgt_lo - z_tfree) / np.maximum(1e-4, z_alpha * np.maximum(1.0, _MAX_DISCHARGE_K - tgt_lo))), 0.0))),
                            )
                    p_full = float(np.clip(self._sp_max_pa * f_max_est * f_max_est, _STATIC_PRESSURE_MIN_PA, self._sp_max_pa))
                    if p_full > _STATIC_PRESSURE_MIN_PA + 50.0:
                        p_grid = (_STATIC_PRESSURE_MIN_PA, 0.5 * (_STATIC_PRESSURE_MIN_PA + p_full), p_full)
                    else:
                        p_grid = (p_full,)
                    for p_pa in p_grid:
                        sol = self._eval_ahu_candidate_vec(
                            z_tfree, z_alpha, z_lo, z_hi, tgt_lo, tgt_hi,
                            t_oat, has_oat, tw_act, oat_allows_heat,
                            ts_cmd, r_cmd, p_pa, h_obj, lam_e, lam_g, ic_f, ih_f,
                        )
                        if sol[0] < best_j:
                            best_j = sol[0]
                            best_sol = sol

                if best_sol is None:
                    continue

                _, d_arr, r_arr, q_gas_ahu, req_tw_ahu, ts_cmd, r_cmd, p_pa = best_sol
                disc[ctrl["run_discrete_idx"]] = 1
                cont[ctrl["temp_idx"]] = np.float32(np.clip(2.0 * (ts_cmd - self._sat_min_k) / sat_span - 1.0, -1.0, 1.0))
                if r_idx_ahu is not None:
                    cont[r_idx_ahu] = np.float32(2.0 * r_cmd - 1.0)
                if p_idx is not None:
                    cont[p_idx] = np.float32(np.clip(2.0 * (p_pa / self._sp_max_pa) - 1.0, -1.0, 1.0))
                for i, (_, _, _, _, d_act, r_act) in enumerate(zones):
                    if d_act is not None:
                        cont[d_act] = np.float32(2.0 * d_arr[i] - 1.0)
                    if r_act is not None:
                        cont[r_act] = np.float32(2.0 * r_arr[i] - 1.0)
                        if r_arr[i] > 1e-4:
                            active_reheat_entries.append((r_act, float(r_arr[i])))
                q_coils_total += q_gas_ahu
                if req_tw_ahu > max_req_tw:
                    max_req_tw = req_tw_ahu
            else:
                j_off = sum(self._lam_comf_per_k * self._comfort_pen(z_tfree[i], z_lo[i], z_hi[i]) for i in range(n_z))
                if any_cool and not any_heat:
                    f_mech_max = float(np.max(fc_list))
                    p_mech = float(np.clip(self._sp_max_pa * f_mech_max * f_mech_max, _STATIC_PRESSURE_MIN_PA, self._sp_max_pa))
                    r_mech = 0.0 if (has_oat and t_oat < t_ret_est - p_mech / 310.0) else 0.7
                    t_mix_m = (r_mech * t_ret_est + (1.0 - r_mech) * t_oat) if has_oat else t_ret_est
                    sp_m = float(np.sqrt(p_mech / self._sp_max_pa))
                    q_mech = float(np.sum(np.maximum(0.1 * sp_m, fc_list)))
                    p_elec_mech = 2.0 * q_mech * p_mech * (2.0 - r_mech) / 0.9 + 2412.0 * q_mech * max(0.0, t_mix_m - self._sat_min_k) / 3.5
                    f_vals = fc_list
                    p_pa = p_mech
                    r_used = r_mech
                    sqrt_p = float(np.sqrt(p_pa / self._sp_max_pa))
                    if self.cfg.use_ahu_econ_gate:
                        f_act = np.maximum(0.1 * sqrt_p, f_vals)
                        j_on_c = sum(self._lam_comf_per_k * self._comfort_pen((z_tfree[i] + z_alpha[i] * f_act[i] * self._sat_min_k) / (1.0 + z_alpha[i] * f_act[i]), z_lo[i], z_hi[i]) for i in range(n_z))
                        if lam_e * p_elec_mech >= h_gate * max(0.0, j_off - j_on_c):
                            continue
                    disc[ctrl["run_discrete_idx"]] = 1
                    cont[ctrl["temp_idx"]] = -1.0
                    if r_idx_ahu is not None:
                        cont[r_idx_ahu] = np.float32(2.0 * r_used - 1.0)
                    if p_idx is not None:
                        cont[p_idx] = np.float32(np.clip(2.0 * (p_pa / self._sp_max_pa) - 1.0, -1.0, 1.0))
                    for i, (_, _, _, _, d_act, r_act) in enumerate(zones):
                        dj = float(np.clip(f_vals[i] / max(0.1, sqrt_p), 0.0, 1.0)) if f_vals[i] > 1e-4 else 0.0
                        if d_act is not None:
                            cont[d_act] = np.float32(2.0 * dj - 1.0)
                        if r_act is not None:
                            cont[r_act] = -1.0
                else:
                    t_sup = self._sat_min_k + 3.0
                    f_vals = np.maximum(fc_list, fh_list)
                    f_max = float(np.max(f_vals))
                    if f_max < 1e-4:
                        continue
                    disc[ctrl["run_discrete_idx"]] = 1
                    cont[ctrl["temp_idx"]] = np.float32(2.0 * (t_sup - self._sat_min_k) / sat_span - 1.0)
                    p_pa = float(np.clip(self._sp_max_pa * f_max * f_max, _STATIC_PRESSURE_MIN_PA, self._sp_max_pa))
                    sqrt_p = float(np.sqrt(p_pa / self._sp_max_pa))
                    if p_idx is not None:
                        cont[p_idx] = np.float32(np.clip(2.0 * (p_pa / self._sp_max_pa) - 1.0, -1.0, 1.0))
                    for i, (_, _, _, _, d_act, r_act) in enumerate(zones):
                        dj = float(np.clip(f_vals[i] / max(0.1, sqrt_p), 0.0, 1.0)) if f_vals[i] > 1e-4 else 0.0
                        if d_act is not None:
                            cont[d_act] = np.float32(2.0 * dj - 1.0)
                        if r_act is not None:
                            cont[r_act] = -1.0

        if active_reheat_entries:
            if 0 <= self.water_discrete_idx < self.n_discrete:
                disc[self.water_discrete_idx] = 1
            r_max_all = max(rj for _, rj in active_reheat_entries)
            dp_frac = float(np.clip(r_max_all * r_max_all, self.cfg.min_hws_dp_frac, 1.0))
            sqrt_dp = float(np.sqrt(dp_frac))
            r_scale = 1.0 / sqrt_dp
            for r_act, rj in active_reheat_entries:
                cont[r_act] = np.float32(2.0 * min(1.0, rj * r_scale) - 1.0)
            if self.water_pressure_idx is not None:
                cont[self.water_pressure_idx] = np.float32(2.0 * dp_frac - 1.0)
            if self.water_temp_idx is not None:
                tw_tgt = float(np.clip(max_req_tw, self._water_min_k, self._water_max_k))
                tw_floor = max(self._water_min_k + 4.0, max_req_tw - self.cfg.hws_temp_margin_k + 2.0)
                if self.cfg.use_energy_boiler_discharge:
                    usable_j = 6.276e6 * max(0.0, tw_act - tw_floor)
                    rem_need_j = rem_day_h * 3600.0 * max(12000.0, q_coils_total)
                    if (
                        rem_day_h <= 2.0
                        and usable_j >= self.cfg.boiler_discharge_safety * rem_need_j
                        and tw_act > tw_floor
                    ):
                        tw_tgt = self._water_min_k
                elif rem_day_h <= self.cfg.boiler_discharge_h and tw_act > tw_floor:
                    tw_tgt = self._water_min_k
                w_span = max(1.0, self._water_max_k - self._water_min_k)
                cont[self.water_temp_idx] = np.float32(2.0 * (tw_tgt - self._water_min_k) / w_span - 1.0)
        else:
            if 0 <= self.water_discrete_idx < self.n_discrete:
                disc[self.water_discrete_idx] = 0
            if self.water_temp_idx is not None:
                cont[self.water_temp_idx] = -1.0
            if self.water_pressure_idx is not None:
                cont[self.water_pressure_idx] = -1.0

        cont = np.clip(np.nan_to_num(cont, nan=-1.0, posinf=1.0, neginf=-1.0), -1.0, 1.0).astype(np.float32)
        disc = np.clip(disc, 0, 1).astype(np.int32)
        f_m, td_m = self._extract_actual_f_td(obs, cont, disc, oat_k)
        self._commit_2state_history(all_y, f_m, td_m, oat_k, cm_step_curr)
        return {"continuous_action": cont, "discrete_action": disc}
