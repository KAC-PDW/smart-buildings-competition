"""Physics-optimal, occupancy-aware per-zone HVAC controller (OptiThermPolicy).

Pure NumPy + Python standard library. No dependency on legacy PIDPolicy /
PIDWaterResetPolicy, so it can be inlined directly into Internet-OFF Kaggle
submission notebooks.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from toolkit.forecasters import BaseOATForecaster, PeriodicHeuristicForecaster

_SUPPLY_AIR_MIN_K = 285.0
_SUPPLY_AIR_MAX_K = 305.0
_STATIC_PRESSURE_MIN_PA = 200.0
_STATIC_PRESSURE_MAX_PA = 2000.0
_ECON_K_PER_PA = 0.00322
_MAX_DISCHARGE_K = 308.15
_WATER_MIN_K = 310.0
_WATER_MAX_K = 350.0
_COIL_CAP_RATIO = 0.23266


@dataclass
class OptiThermConfig:
    """Physically meaningful, serializable parameters for OptiThermPolicy."""

    cool_margin_k: float = 0.15
    heat_margin_k: float = 0.15
    deriv_lookahead_steps: float = 0.25

    cool_flow_gain: float = 1.00
    heat_flow_gain: float = 1.00
    cool_int_gain: float = 0.35
    heat_int_gain: float = 0.35
    int_decay_in_band: float = 0.12
    min_flow_deadband: float = 0.015

    reheat_flow_headroom: float = 1.05
    reheat_valve_overdrive: float = 1.10
    min_hws_dp_frac: float = 0.02
    hws_min_temp_k: float = 335.0
    cold_temper_band_k: float = 0.80
    hot_oat_heat_gate_k: float = 4.0

    use_early_departure_shutoff: bool = True
    precond_heat_ramp_kph: float = 4.0
    precond_cool_ramp_kph: float = 5.0
    precond_lead_h: float = 0.25
    max_precond_hours: float = 3.0
    tou_precool_depth_k: float = 0.25
    econ_margin_k: float = 0.10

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
        self.forecaster = forecaster or PeriodicHeuristicForecaster()
        self.reset()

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

    def reset(self) -> None:
        self.forecaster.reset()
        self._prev_temps: dict[int, float] = {}
        self._int_cool: dict[int, float] = {}
        self._int_heat: dict[int, float] = {}
        self._seen_occ_today: bool = False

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

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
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

        dep_start_h = float(max(self.morning_start_hour + 6, self.evening_start_hour - 6))
        all_departed = (
            self.cfg.use_early_departure_shutoff
            and cm_now
            and self._seen_occ_today
            and num_occ <= 0.5
            and h_exact >= dep_start_h
        )
        is_active = (num_occ > 0.5) or (cm_now and not all_departed)

        h_to = self._hours_to_next_workday_start(h_exact, day)
        is_holiday_morning = (0.0 < h_to <= 1.0) and (not cm_soon)

        all_temps: dict[int, float] = {}
        all_dtemps: dict[int, float] = {}
        for ctrl in self.ahu_controllers:
            for _, t_idx, _, _, _, _ in ctrl["zones"]:
                t_val = self._denorm_temp(obs[t_idx])
                all_temps[t_idx] = t_val
                prev = self._prev_temps.get(t_idx, t_val)
                all_dtemps[t_idx] = float(np.clip(t_val - prev, -1.5, 1.5))

        in_precond = (not is_active) and (
            cm_soon or (not is_holiday_morning and 1.0 < h_to <= self.cfg.max_precond_hours)
        )
        if (not is_active) and (not in_precond):
            self._prev_temps = all_temps
            self._int_cool.clear()
            self._int_heat.clear()
            return {"continuous_action": cont, "discrete_action": disc}

        hot_day_forecast = (
            forecast is not None
            and float(np.max(forecast.p90_k)) > c_hi + 2.0
            and (not np.isfinite(oat_k) or oat_k > c_lo)
        )
        tou_precool_active = (
            hot_day_forecast
            and day < 5
            and (h_exact < 11.5)
            and (is_active or (in_precond and h_to <= 2.0))
        )

        tw_act = self._current_water_temp_k(obs)
        oat_allows_heat = (not np.isfinite(oat_k)) or (oat_k < c_lo - self.cfg.hot_oat_heat_gate_k)
        active_reheat_entries: list[tuple[int, float]] = []

        for ctrl in self.ahu_controllers:
            zones = ctrl["zones"]
            if not zones:
                continue

            z_temps: list[float] = [all_temps[t_idx] for _, t_idx, _, _, _, _ in zones]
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
            t_mix_07 = (0.7 * t_ret + 0.3 * t_oat) if has_oat else 285.0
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
                for (_, t_idx, _, _, _, _), t_j, lo_j, hi_j in zip(zones, z_temps, z_los, z_his):
                    dt_j = all_dtemps[t_idx]
                    hi_ref = max(
                        lo_j + 0.5,
                        hi_j - self.cfg.cool_margin_k - (self.cfg.tou_precool_depth_k if tou_precool_active else 0.0),
                    )
                    lo_ref = min(hi_j - 0.5, lo_j + self.cfg.heat_margin_k)
                    t_pred = t_j + self.cfg.deriv_lookahead_steps * dt_j
                    dt_c = max(2.0, t_j - _SUPPLY_AIR_MIN_K)
                    dt_h = max(2.0, _MAX_DISCHARGE_K - t_j)

                    if t_j < lo_j + 0.4:
                        ic = 0.0
                    else:
                        ec_s = t_j - hi_ref
                        if ec_s >= 0.0:
                            ic = min(0.95, self._int_cool.get(t_idx, 0.0) + self.cfg.cool_int_gain * ec_s / dt_c)
                        else:
                            ic = max(
                                0.0,
                                self._int_cool.get(t_idx, 0.0) * (1.0 - self.cfg.int_decay_in_band)
                                + self.cfg.cool_int_gain * ec_s / dt_c,
                            )
                    self._int_cool[t_idx] = ic

                    can_heat = oat_allows_heat or (t_j < lo_j - 4.0)
                    if (not can_heat) or (t_j > hi_j - 0.4):
                        ih = 0.0
                    else:
                        eh_s = lo_ref - t_j
                        if eh_s >= 0.0:
                            ih = min(f_coil_est, self._int_heat.get(t_idx, 0.0) + self.cfg.heat_int_gain * eh_s / dt_h)
                        else:
                            ih = max(
                                0.0,
                                self._int_heat.get(t_idx, 0.0) * (1.0 - self.cfg.int_decay_in_band)
                                + self.cfg.heat_int_gain * eh_s / dt_h,
                            )
                    self._int_heat[t_idx] = ih

                    fc_j = (
                        float(np.clip(self.cfg.cool_flow_gain * max(0.0, t_pred - hi_ref) / dt_c + ic, 0.0, 1.0))
                        if t_j > lo_j + 0.35
                        else 0.0
                    )
                    fh_j = (
                        float(np.clip(self.cfg.heat_flow_gain * max(0.0, lo_ref - t_pred) / dt_h + ih, 0.0, f_coil_est))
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
                tgt_lo_now = (c_lo + self.cfg.heat_margin_k) - self.cfg.precond_heat_ramp_kph * rem_h
                tgt_hi_base = max(
                    c_lo + 0.6,
                    c_hi - self.cfg.cool_margin_k - (0.5 * self.cfg.tou_precool_depth_k if tou_precool_active else 0.0),
                )
                tgt_hi_now = tgt_hi_base + self.cfg.precond_cool_ramp_kph * rem_h
                for (_, t_idx, _, _, _, _), t_j in zip(zones, z_temps):
                    dt_c = max(2.0, t_j - _SUPPLY_AIR_MIN_K)
                    dt_h = max(2.0, _MAX_DISCHARGE_K - t_j)
                    can_heat = oat_allows_heat or (t_j < c_lo - 4.0)
                    eh = tgt_lo_now - t_j
                    ec = t_j - tgt_hi_now

                    if can_heat and eh > 0.0:
                        ih = min(f_coil_est, self._int_heat.get(t_idx, 0.0) + self.cfg.heat_int_gain * eh / dt_h)
                        self._int_heat[t_idx] = ih
                        self._int_cool[t_idx] = 0.0
                        fh_j = float(np.clip(self.cfg.heat_flow_gain * eh / dt_h + ih, 0.0, f_coil_est))
                        fc_j = 0.0
                    elif ec > 0.0:
                        ic = min(0.95, self._int_cool.get(t_idx, 0.0) + self.cfg.cool_int_gain * ec / dt_c)
                        self._int_cool[t_idx] = ic
                        self._int_heat[t_idx] = 0.0
                        fc_j = float(np.clip(self.cfg.cool_flow_gain * ec / dt_c + ic, 0.0, 1.0))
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
                use_econ = has_oat and (t_oat < t_ret - (_STATIC_PRESSURE_MIN_PA * _ECON_K_PER_PA + self.cfg.econ_margin_k))
                if use_econ:
                    t_sup_tgt = max(_SUPPLY_AIR_MIN_K, min(t_ret - 4.0, min(z_his) - 3.0))
                    oa_frac = float(np.clip((t_ret - t_sup_tgt) / max(0.5, t_ret - t_oat), 0.3, 1.0))
                    recirc = 1.0 - oa_frac
                    t_mix = recirc * t_ret + oa_frac * t_oat
                    if t_oat > t_sup_tgt:
                        t_sup = _SUPPLY_AIR_MIN_K
                        cont[ctrl["temp_idx"]] = -1.0
                    else:
                        t_sup = t_mix
                        cont[ctrl["temp_idx"]] = 1.0
                    if r_idx_ahu is not None:
                        cont[r_idx_ahu] = np.float32(2.0 * recirc - 1.0)
                else:
                    t_sup = _SUPPLY_AIR_MIN_K
                    cont[ctrl["temp_idx"]] = -1.0
                    if r_idx_ahu is not None:
                        cont[r_idx_ahu] = 1.0

                if t_sup > _SUPPLY_AIR_MIN_K + 0.2:
                    f_vals = [
                        float(np.clip(fc * (tj - _SUPPLY_AIR_MIN_K) / max(2.0, tj - t_sup), 0.0, 1.0))
                        if fc > 1e-4
                        else 0.0
                        for fc, tj in zip(fc_list, z_temps)
                    ]
                else:
                    f_vals = fc_list
                f_max = max(f_vals) if f_vals else 0.0
                p_pa = float(np.clip(_STATIC_PRESSURE_MAX_PA * f_max * f_max, _STATIC_PRESSURE_MIN_PA, _STATIC_PRESSURE_MAX_PA))
                if use_econ and has_oat and (t_ret - t_oat) <= p_pa * _ECON_K_PER_PA:
                    if r_idx_ahu is not None:
                        cont[r_idx_ahu] = 1.0
                    cont[ctrl["temp_idx"]] = -1.0
                sqrt_p = float(np.sqrt(p_pa / _STATIC_PRESSURE_MAX_PA))
                if p_idx is not None:
                    cont[p_idx] = np.float32(np.clip(2.0 * (p_pa / _STATIC_PRESSURE_MAX_PA) - 1.0, -1.0, 1.0))
                for (_, _, _, _, d_act, r_act), fj in zip(zones, f_vals):
                    if d_act is not None:
                        dj = float(np.clip(fj / max(0.1, sqrt_p), 0.0, 1.0)) if fj > 1e-4 else 0.0
                        cont[d_act] = np.float32(2.0 * dj - 1.0)
                    if r_act is not None:
                        cont[r_act] = -1.0

            elif any_heat and not any_cool:
                cont[ctrl["temp_idx"]] = 1.0
                if r_idx_ahu is not None:
                    cont[r_idx_ahu] = 1.0
                f_vals = [min(fh, f_coil_est) for fh in fh_list]
                f_max = max(f_vals) if f_vals else 0.0
                p_pa = float(np.clip(_STATIC_PRESSURE_MAX_PA * f_max * f_max, _STATIC_PRESSURE_MIN_PA, _STATIC_PRESSURE_MAX_PA))
                sqrt_p = float(np.sqrt(p_pa / _STATIC_PRESSURE_MAX_PA))
                if p_idx is not None:
                    cont[p_idx] = np.float32(np.clip(2.0 * (p_pa / _STATIC_PRESSURE_MAX_PA) - 1.0, -1.0, 1.0))
                for (_, _, _, _, d_act, r_act), fj, tj, lo_j in zip(zones, f_vals, z_temps, z_los):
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

            else:
                if has_oat and t_oat < t_ret - 0.8:
                    t_sup = max(288.0, min(t_ret - 3.0, t_mix_07))
                    oa_frac = float(np.clip((t_ret - t_sup) / max(0.5, t_ret - t_oat), 0.3, 1.0))
                    recirc = 1.0 - oa_frac
                    if r_idx_ahu is not None:
                        cont[r_idx_ahu] = np.float32(2.0 * recirc - 1.0)
                    cont[ctrl["temp_idx"]] = 1.0 if t_oat <= t_sup else np.float32(
                        2.0 * (t_sup - _SUPPLY_AIR_MIN_K) / (_SUPPLY_AIR_MAX_K - _SUPPLY_AIR_MIN_K) - 1.0
                    )
                else:
                    t_sup = 288.0
                    if r_idx_ahu is not None:
                        cont[r_idx_ahu] = 1.0
                    cont[ctrl["temp_idx"]] = np.float32(
                        2.0 * (t_sup - _SUPPLY_AIR_MIN_K) / (_SUPPLY_AIR_MAX_K - _SUPPLY_AIR_MIN_K) - 1.0
                    )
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
                for fc, fh, tj in zip(fc_list, fh_list, z_temps):
                    if fc > 1e-4:
                        fj = (
                            float(np.clip(fc * (tj - _SUPPLY_AIR_MIN_K) / max(2.0, tj - t_sup), 0.0, 1.0))
                            if t_sup > _SUPPLY_AIR_MIN_K + 0.2
                            else fc
                        )
                        rj = 0.0
                    elif fh > 1e-4:
                        fj = min(fh, f_coil)
                        rj = float(np.clip(self.cfg.reheat_valve_overdrive * fj / max(0.05, f_coil), 0.0, 1.0))
                    else:
                        fj, rj = 0.0, 0.0
                    f_vals.append(fj)
                    r_vals.append(rj)
                f_max = max(f_vals) if f_vals else 0.0
                p_pa = float(np.clip(_STATIC_PRESSURE_MAX_PA * f_max * f_max, _STATIC_PRESSURE_MIN_PA, _STATIC_PRESSURE_MAX_PA))
                sqrt_p = float(np.sqrt(p_pa / _STATIC_PRESSURE_MAX_PA))
                if p_idx is not None:
                    cont[p_idx] = np.float32(np.clip(2.0 * (p_pa / _STATIC_PRESSURE_MAX_PA) - 1.0, -1.0, 1.0))
                for (_, _, _, _, d_act, r_act), fj, rj in zip(zones, f_vals, r_vals):
                    if d_act is not None:
                        dj = float(np.clip(fj / max(0.1, sqrt_p), 0.0, 1.0)) if fj > 1e-4 else 0.0
                        cont[d_act] = np.float32(2.0 * dj - 1.0)
                    if r_act is not None:
                        cont[r_act] = np.float32(2.0 * rj - 1.0)
                        if rj > 1e-4:
                            active_reheat_entries.append((r_act, rj))

        if active_reheat_entries:
            r_max_all = max(rj for _, rj in active_reheat_entries)
            if 0 <= self.water_discrete_idx < self.n_discrete:
                disc[self.water_discrete_idx] = 1
            dp_frac = float(np.clip(r_max_all * r_max_all, self.cfg.min_hws_dp_frac, 1.0))
            r_scale = 1.0 / float(np.sqrt(dp_frac))
            for r_act, rj in active_reheat_entries:
                cont[r_act] = np.float32(2.0 * min(1.0, rj * r_scale) - 1.0)
            if self.water_pressure_idx is not None:
                cont[self.water_pressure_idx] = np.float32(2.0 * dp_frac - 1.0)
            if self.water_temp_idx is not None:
                if (np.isfinite(oat_k) and oat_k < 280.0) or r_max_all > 0.25:
                    tw_tgt = _WATER_MAX_K
                else:
                    tw_tgt = self.cfg.hws_min_temp_k + (_WATER_MAX_K - self.cfg.hws_min_temp_k) * float(
                        np.clip(r_max_all / 0.25, 0.0, 1.0)
                    )
                cont[self.water_temp_idx] = np.float32(
                    2.0 * (tw_tgt - _WATER_MIN_K) / (_WATER_MAX_K - _WATER_MIN_K) - 1.0
                )
        else:
            if 0 <= self.water_discrete_idx < self.n_discrete:
                disc[self.water_discrete_idx] = 0
            if self.water_temp_idx is not None:
                cont[self.water_temp_idx] = -1.0
            if self.water_pressure_idx is not None:
                cont[self.water_pressure_idx] = -1.0

        self._prev_temps = all_temps

        cont = np.nan_to_num(cont, nan=-1.0, posinf=1.0, neginf=-1.0)
        cont = np.clip(cont, -1.0, 1.0).astype(np.float32)
        disc = np.clip(disc, 0, 1).astype(np.int32)
        return {"continuous_action": cont, "discrete_action": disc}
