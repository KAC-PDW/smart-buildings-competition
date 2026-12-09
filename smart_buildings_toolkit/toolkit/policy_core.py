"""Generalized, parameterizable HVAC policy built on starter-kit pid_water."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from toolkit.forecasters import BaseOATForecaster, ForecastResult, NoForecast


@dataclass
class PolicyConfig:
    """Tunable parameters for GeneralizedHVACPolicy (serializable to JSON)."""

    kp: float = 0.50
    ki: float = 0.02
    kd: float = 0.10
    zone_damper_full_k: float = 2.0
    reheat_full_k: float = 2.0
    reset_full_k: float = 3.2
    reset_effort_quantile: float = 0.40
    worst_zone_guard_k: float = 3.0
    use_sensor_band: bool = True
    fix_hws_cooling_bug: bool = True
    precool_trigger_delta_k: float = 6.0
    precool_margin_k: float = 0.5
    preheat_trigger_delta_k: float = 15.0
    preheat_margin_k: float = 0.5
    pre_window_hours: int = 2
    fix_sensor_band_precond: bool = True
    fix_hws_pump_demand_check: bool = True
    worst_zone_guard_heat_k: float | None = None
    enable_cold_hws_boost: bool = False
    cold_oat_hws_floor_start_k: float = 273.15
    cold_oat_hws_floor_full_k: float = 253.15
    use_continuous_precond: bool = False
    precool_ramp_start_delta_k: float = -1.0
    preheat_ramp_start_delta_k: float = 5.0
    adaptive_eco_cap: bool = False
    eco_cap_hot_oat_margin_k: float = 2.0
    eco_cap_cold_oat_k: float = 263.15
    use_soft_heat_guard: bool = False
    soft_heat_guard_deadband_k: float = 0.0
    soft_heat_guard_max_oat_delta_k: float | None = None
    soft_heat_guard_min_w: float = 0.35
    soft_heat_guard_ramp_lo_k: float = 2.0
    soft_heat_guard_ramp_hi_k: float = 4.5
    use_heat_pressure_scaling: bool = False
    heat_pressure_min_scale: float = 0.35
    use_continuous_eco_cap: bool = False
    cold_temper_margin_k: float = 0.0
    use_static_pressure_reset: bool = False
    static_pressure_reset_heating_only: bool = False
    use_reheat_airflow_match: bool = False
    reheat_flow_headroom: float = 1.0
    cold_reheat_full_k: float | None = None
    use_hws_dp_reset: bool = False
    gate_cold_temper_on_ahu_on: bool = False
    # Severity gate shared by the V9 heating physics (airflow match, static and
    # HWS dp resets). Run 6 showed those resets help deep cold but lose up to
    # +24% MAE in mild heating, so they are now conditional: fire only below
    # `heating_physics_max_oat_k` outside air and above
    # `heating_physics_min_worst_heat_k` of zone shortfall.
    heating_physics_max_oat_k: float | None = None
    heating_physics_min_worst_heat_k: float = 0.0
    # How zone reheat openings size the AHU pressure cap in airflow matching:
    # "max" (V9/V10 behaviour, worst zone), "mean" (average opening) or
    # "sum" (total opening, ~zone count x mean). Run 7 follow-up: the cap
    # should track admitted flow, which scales with all zones, not the worst.
    reheat_flow_cap_mode: str = "max"

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> "PolicyConfig":
        return cls(**json.loads(path.read_text()))


class GeneralizedHVACPolicy(PIDWaterResetPolicy):
    """Generalized HVAC controller with safety guards, HWS fix, and residual hook."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        config: PolicyConfig | None = None,
        forecaster: BaseOATForecaster | None = None,
        residual_fn: Callable[[np.ndarray, dict[str, np.ndarray], Mapping[str, Any]], np.ndarray] | None = None,
    ) -> None:
        self.cfg = config or PolicyConfig()
        self.USE_SENSOR_BAND = bool(self.cfg.use_sensor_band)
        self.REHEAT_FULL_K = float(self.cfg.reheat_full_k)
        self.RESET_FULL_K = float(self.cfg.reset_full_k)
        self.RESET_EFFORT_QUANTILE = float(self.cfg.reset_effort_quantile)

        super().__init__(
            building_meta_data,
            action_spec,
            kp=self.cfg.kp,
            ki=self.cfg.ki,
            kd=self.cfg.kd,
            zone_damper_full_k=self.cfg.zone_damper_full_k,
        )
        self.forecaster = forecaster or NoForecast()
        self.residual_fn = residual_fn

        self._primary_oat_idx = next(
            (c["oat_idx"] for c in self.ahu_controllers if c.get("oat_idx") is not None),
            None,
        )
        names = list(self.field_names)
        self._comfort_soon_idx = next(
            (i for i, n in enumerate(names) if "comfort" in n and "soon" in n),
            None,
        )
        self._hws_temp_sensor_idx = next(
            (i for i, n in enumerate(names) if n == "hws_supply_water_temperature_sensor"),
            None,
        )
        self._reheat_action_indices = [
            action_indices["reheat_valve_percentage_command"]
            for ctrl in self.ahu_controllers
            for _, _, action_indices in ctrl["zones"]
            if "reheat_valve_percentage_command" in action_indices
        ]
        self._active_band_override: tuple[float, float] | None = None
        self._last_oat_k: float = float("nan")
        self._any_ahu_heating: bool = False

    def _zone_band(self, obs: np.ndarray, vav_id: str, low: float, high: float) -> tuple[float, float]:
        lo, hi = super()._zone_band(obs, vav_id, low, high)
        if self.cfg.fix_sensor_band_precond and self._active_band_override is not None:
            ov_lo, ov_hi = self._active_band_override
            lo = max(lo, ov_lo)
            hi = min(hi, ov_hi)
            if hi <= lo + 0.1:
                hi = lo + 0.1
        return lo, hi

    def _command_zones(
        self,
        continuous: np.ndarray,
        zones: list[tuple[str, int, dict[str, int]]],
        obs: np.ndarray,
        low: float,
        high: float,
    ) -> None:
        orig_reheat_full = self.REHEAT_FULL_K
        if (
            self.cfg.cold_reheat_full_k is not None
            and np.isfinite(self._last_oat_k)
            and self._last_oat_k < self.comfort_temp_window[0] - 10.0
        ):
            self.REHEAT_FULL_K = float(self.cfg.cold_reheat_full_k)
        try:
            super()._command_zones(continuous, zones, obs, low, high)
        finally:
            self.REHEAT_FULL_K = orig_reheat_full
        if self.cfg.cold_temper_margin_k <= 0.0 or not np.isfinite(self._last_oat_k) or self._last_oat_k >= 273.15:
            return
        for vav_id, obs_idx, action_indices in zones:
            if not action_indices:
                continue
            reheat_idx = action_indices.get("reheat_valve_percentage_command")
            if reheat_idx is None:
                continue
            lo, hi = self._zone_band(obs, vav_id, low, high)
            temp = self._denormalize_zone_temp(obs[obs_idx])
            if self._deadband_error(temp, lo, hi) == 0.0:
                margin = lo + self.cfg.cold_temper_margin_k - temp
                if margin > 0.0:
                    opening = min(0.35, margin / self.REHEAT_FULL_K)
                    continuous[reheat_idx] = max(float(continuous[reheat_idx]), 2.0 * opening - 1.0)

    def _ahu_error(self, obs: np.ndarray, ctrl: dict[str, Any], low: float, high: float) -> float:
        if self.cfg.use_soft_heat_guard:
            temps = []
            errs = []
            for vav_id, obs_idx, _ in ctrl["zones"]:
                temp = self._denormalize_zone_temp(obs[obs_idx])
                temps.append(temp)
                lo, hi = self._zone_band(obs, vav_id, low, high)
                errs.append(self._deadband_error(temp, lo, hi))
            mean_err = self._deadband_error(float(np.mean(temps)), low, high)
            worst_cool = min(0.0, min(errs))
            worst_heat = max(0.0, max(errs))
            cold_frac = sum(1 for e in errs if e > 0.0) / max(1, len(errs))
            comfort_lo = self.comfort_temp_window[0]
            oat_allows_heat_guard = (
                self.cfg.soft_heat_guard_max_oat_delta_k is None
                or not np.isfinite(self._last_oat_k)
                or self._last_oat_k < comfort_lo - self.cfg.soft_heat_guard_max_oat_delta_k
                or worst_heat >= self.cfg.soft_heat_guard_ramp_hi_k
            )
            if abs(worst_cool) >= self.cfg.worst_zone_guard_k or (
                abs(worst_cool) > worst_heat and worst_heat < self.cfg.soft_heat_guard_ramp_hi_k
            ):
                err = worst_cool if abs(worst_cool) >= self.cfg.worst_zone_guard_k else mean_err
            elif mean_err < 0.0 and worst_heat < self.cfg.soft_heat_guard_ramp_hi_k:
                err = mean_err
            elif oat_allows_heat_guard and worst_heat >= self.cfg.soft_heat_guard_deadband_k and worst_heat > 0.0:
                t = float(
                    np.clip(
                        (worst_heat - self.cfg.soft_heat_guard_ramp_lo_k)
                        / max(0.1, self.cfg.soft_heat_guard_ramp_hi_k - self.cfg.soft_heat_guard_ramp_lo_k),
                        0.0,
                        1.0,
                    )
                )
                w = self.cfg.soft_heat_guard_min_w + (1.0 - self.cfg.soft_heat_guard_min_w) * t
                err = max(max(0.0, mean_err), w * worst_heat)
            else:
                err = mean_err
            ctrl["_last_err"] = err
            ctrl["_last_worst_heat"] = worst_heat
            ctrl["_last_cold_frac"] = cold_frac
            if err > 0.0:
                self._any_ahu_heating = True
            return err

        worst = self._worst_zone_error(obs, ctrl, low, high)
        heat_guard = (
            self.cfg.worst_zone_guard_k
            if self.cfg.worst_zone_guard_heat_k is None
            else self.cfg.worst_zone_guard_heat_k
        )
        if (worst < 0.0 and abs(worst) >= self.cfg.worst_zone_guard_k) or (
            worst > 0.0 and worst >= heat_guard
        ):
            err = worst
        else:
            temps = [self._denormalize_zone_temp(obs[j]) for j in ctrl["zone_obs_indices"]]
            err = self._deadband_error(float(np.mean(temps)), low, high)
        ctrl["_last_err"] = err
        ctrl["_last_worst_heat"] = max(0.0, worst)
        ctrl["_last_cold_frac"] = 1.0
        if err > 0.0:
            self._any_ahu_heating = True
        return err

    def _cold_oat_hws_floor(self) -> float:
        if not self.cfg.enable_cold_hws_boost or not np.isfinite(self._last_oat_k):
            return 0.0
        start_k = self.cfg.cold_oat_hws_floor_start_k
        full_k = self.cfg.cold_oat_hws_floor_full_k
        if self._last_oat_k >= start_k:
            return 0.0
        return float(np.clip((start_k - self._last_oat_k) / max(1.0, start_k - full_k), 0.0, 1.0))

    def _water_fraction(self, shortfall: float) -> float:
        frac = super()._water_fraction(shortfall)
        return max(frac, self._cold_oat_hws_floor())

    def _hours_to_morning_start(self, hour: int, day: int) -> int:
        if day < 5 and hour < self.morning_start_hour:
            return self.morning_start_hour - hour
        if ((day + 1) % 7) < 5 and hour >= self.evening_start_hour:
            return (24 - hour) + self.morning_start_hour
        return 999

    def _forecast_band_shift(
        self,
        obs: np.ndarray,
        hour: int,
        day: int,
        low: float,
        high: float,
        forecast: ForecastResult | None,
        *,
        is_work: bool | None = None,
        oat_k: float = float("nan"),
    ) -> tuple[float, float]:
        comfort_lo, comfort_hi = self.comfort_temp_window
        comfort_soon = (
            self._comfort_soon_idx is not None and float(obs[self._comfort_soon_idx]) > 0.5
        )
        if not self.cfg.use_continuous_precond:
            if forecast is None or day >= 5:
                return low, high
            hours_to_start = self.morning_start_hour - hour
            if not (comfort_soon or (0 < hours_to_start <= self.cfg.pre_window_hours)):
                return low, high

            adj_low, adj_high = low, high
            if float(np.max(forecast.p90_k)) > comfort_hi + self.cfg.precool_trigger_delta_k:
                adj_high = min(adj_high, comfort_hi - self.cfg.precool_margin_k)
            if float(np.min(forecast.p10_k)) < comfort_lo - self.cfg.preheat_trigger_delta_k:
                adj_low = max(adj_low, comfort_lo + self.cfg.preheat_margin_k)
            return adj_low, adj_high

        if is_work is None:
            is_work = day < 5 and self.morning_start_hour <= hour < self.evening_start_hour

        adj_low, adj_high = low, high
        if self.cfg.use_continuous_eco_cap and not is_work:
            is_weekend_day = (day >= 5) and not (day == 6 and hour >= self.evening_start_hour)
            hot_vals = [
                v
                for v in (oat_k, float(np.max(forecast.p50_k)) if forecast is not None else float("nan"))
                if np.isfinite(v)
            ]
            if hot_vals:
                hot_ref = max(hot_vals)
                if hot_ref > comfort_hi:
                    hot_sev = float(np.clip((hot_ref - comfort_hi) / 10.0, 0.0, 1.0))
                    cap_hi = comfort_hi + (2.0 - 1.5 * hot_sev) + (1.0 if is_weekend_day else 0.0)
                    adj_high = min(adj_high, cap_hi)

            cold_vals = [
                v
                for v in (oat_k, float(np.min(forecast.p50_k)) if forecast is not None else float("nan"))
                if np.isfinite(v)
            ]
            if cold_vals:
                cold_ref = min(cold_vals)
                if cold_ref < comfort_lo - 15.0:
                    cold_sev = float(np.clip(((comfort_lo - 15.0) - cold_ref) / 35.0, 0.0, 1.0))
                    cap_lo = comfort_lo - (2.8 - 2.6 * cold_sev) - (
                        1.5 if (is_weekend_day and cold_ref >= 248.15) else 0.0
                    )
                    adj_low = max(adj_low, cap_lo)
        elif self.cfg.adaptive_eco_cap and not is_work:
            hot_ref = float(np.max(forecast.p50_k)) if forecast is not None else float("nan")
            if (np.isfinite(oat_k) and oat_k > comfort_hi - self.cfg.eco_cap_hot_oat_margin_k) or (
                np.isfinite(hot_ref) and hot_ref > comfort_hi - self.cfg.eco_cap_hot_oat_margin_k
            ):
                adj_high = min(adj_high, comfort_hi + 1.5)
            cold_ref = float(np.min(forecast.p50_k)) if forecast is not None else float("nan")
            if (np.isfinite(oat_k) and oat_k < self.cfg.eco_cap_cold_oat_k) or (
                np.isfinite(cold_ref) and cold_ref < self.cfg.eco_cap_cold_oat_k
            ):
                adj_low = max(adj_low, comfort_lo - 1.5)

        hours_to_start = self._hours_to_morning_start(hour, day)
        in_weekday_pre = (day < 5 and comfort_soon and not is_work) or (
            0 < hours_to_start <= self.cfg.pre_window_hours
        )
        if in_weekday_pre and forecast is not None:
            prog = (
                1.0
                if comfort_soon
                else float(np.clip(1.0 - (hours_to_start - 1) / max(1, self.cfg.pre_window_hours), 0.25, 1.0))
            )
            precool_thresh = comfort_hi + self.cfg.precool_ramp_start_delta_k
            p90_max = float(np.max(forecast.p90_k))
            if p90_max > precool_thresh:
                sev = float(np.clip((p90_max - precool_thresh) / 10.0, 0.0, 1.0))
                adj_high = min(adj_high, comfort_hi - prog * sev * self.cfg.precool_margin_k)

            preheat_thresh = comfort_lo - self.cfg.preheat_ramp_start_delta_k
            p10_min = float(np.min(forecast.p10_k))
            if p10_min < preheat_thresh:
                sev = float(np.clip((preheat_thresh - p10_min) / 15.0, 0.0, 1.0))
                adj_low = max(adj_low, comfort_lo + prog * sev * self.cfg.preheat_margin_k)

        if adj_high <= adj_low + 0.5:
            mid = 0.5 * (comfort_lo + comfort_hi)
            adj_low = min(adj_low, mid - 0.25)
            adj_high = max(adj_high, adj_low + 0.5)
        return adj_low, adj_high

    @staticmethod
    def _recirculation_at_pressure(
        outside: float,
        inside: float,
        u: float,
        low: float,
        pressure_pa: float,
    ) -> float:
        if u >= 0.0 or not np.isfinite(outside) or outside >= inside:
            return 1.0
        eff_p = max(float(pressure_pa), 200.0)
        if (inside - outside) <= eff_p * 0.00322:
            return 1.0
        target = 285.0 + (u + 1.0) * 0.5 * (305.0 - 285.0)
        target = max(target, low)
        if inside <= target:
            return 1.0
        f = (inside - target) / (inside - outside)
        recirc = float(np.clip(1.0 - f, 0.0, 1.0))
        return 2.0 * recirc - 1.0

    def _current_water_temp_k(self, obs: np.ndarray, cont: np.ndarray) -> float:
        if self._hws_temp_sensor_idx is not None:
            tw = float(obs[self._hws_temp_sensor_idx])
            if np.isfinite(tw) and 270.0 < tw < 380.0:
                return tw
        if self.water_temp_idx is not None:
            return 310.0 + 40.0 * float(np.clip((float(cont[self.water_temp_idx]) + 1.0) * 0.5, 0.0, 1.0))
        return 340.0

    def _heating_physics_active(self, ctrl: dict[str, Any]) -> bool:
        """Whether the V9 heating physics should act on this AHU right now.

        Run 5 (V8) -> Run 6 (V9) gained 26.7% on the deep-cold Fairbanks cell and
        lost up to 24% on mild-heating cells, because the airflow match and the
        pressure resets were unconditionally on. Both thresholds default to
        "off" so existing configs keep their behaviour.
        """
        if (
            self.cfg.heating_physics_min_worst_heat_k > 0.0
            and ctrl.get("_last_worst_heat", 0.0) < self.cfg.heating_physics_min_worst_heat_k
        ):
            return False
        if self.cfg.heating_physics_max_oat_k is not None:
            oat = self._last_oat_k
            if np.isfinite(oat) and oat >= self.cfg.heating_physics_max_oat_k:
                return False
        return True

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        oat_k = float(obs[self._primary_oat_idx]) if self._primary_oat_idx is not None else float("nan")
        self._last_oat_k = oat_k
        forecast = self.forecaster.update_and_forecast(oat_k)

        hour, day = self._get_hour_and_day(obs)
        is_work = day < 5 and self.morning_start_hour <= hour < self.evening_start_hour
        base_low, base_high = self.comfort_temp_window if is_work else self.eco_temp_window
        adj_low, adj_high = self._forecast_band_shift(
            obs, hour, day, base_low, base_high, forecast, is_work=is_work, oat_k=oat_k
        )

        orig_eco = self.eco_temp_window
        self._any_ahu_heating = False
        if not is_work:
            self.eco_temp_window = (adj_low, adj_high)
            if self.cfg.fix_sensor_band_precond and (adj_low > base_low or adj_high < base_high):
                self._active_band_override = (adj_low, adj_high)
        try:
            action = super().get_action(obs)
        finally:
            self.eco_temp_window = orig_eco
            self._active_band_override = None

        cont = np.asarray(action["continuous_action"], dtype=np.float32)
        disc = np.asarray(action["discrete_action"], dtype=np.int32)

        if self.cfg.gate_cold_temper_on_ahu_on:
            for ctrl in self.ahu_controllers:
                if disc[ctrl["run_discrete_idx"]] == 0:
                    for _, _, action_indices in ctrl["zones"]:
                        r_idx = action_indices.get("reheat_valve_percentage_command")
                        if r_idx is not None:
                            cont[r_idx] = -1.0

        if self.cfg.use_heat_pressure_scaling:
            for ctrl in self.ahu_controllers:
                p_idx = ctrl.get("pressure_idx")
                if p_idx is None:
                    continue
                if disc[ctrl["run_discrete_idx"]] == 1 and ctrl.get("_last_err", 0.0) > 0.0:
                    sev = float(np.clip((ctrl.get("_last_worst_heat", 0.0) - 2.5) / 2.0, 0.0, 1.0))
                    scale = float(
                        np.clip(
                            max(self.cfg.heat_pressure_min_scale, ctrl.get("_last_cold_frac", 1.0), sev),
                            self.cfg.heat_pressure_min_scale,
                            1.0,
                        )
                    )
                    u_eff = abs(float(cont[ctrl["temp_idx"]])) * scale
                    cont[p_idx] = np.float32(np.clip(2.0 * u_eff - 1.0, -1.0, 1.0))

        if self.cfg.fix_hws_cooling_bug:
            if self.cfg.fix_hws_pump_demand_check:
                any_vav_reheat = any(cont[idx] > -0.99 for idx in self._reheat_action_indices)
                any_heating = self._any_ahu_heating or any_vav_reheat
                if any_heating:
                    if 0 <= self.water_discrete_idx < self.n_discrete:
                        disc[self.water_discrete_idx] = 1
                    if self.water_pressure_idx is not None:
                        cont[self.water_pressure_idx] = 1.0
                    if (
                        self.cfg.enable_cold_hws_boost
                        and self.water_temp_idx is not None
                        and cont[self.water_temp_idx] <= -0.99
                    ):
                        cold_floor = self._cold_oat_hws_floor()
                        if cold_floor > 0.0:
                            cont[self.water_temp_idx] = np.float32(2.0 * cold_floor - 1.0)
                else:
                    if self.water_temp_idx is not None:
                        cont[self.water_temp_idx] = -1.0
                    if self.water_pressure_idx is not None:
                        cont[self.water_pressure_idx] = -1.0
                    if 0 <= self.water_discrete_idx < self.n_discrete:
                        disc[self.water_discrete_idx] = 0
            else:
                is_heating = self.water_temp_idx is not None and cont[self.water_temp_idx] > -0.99
                if not is_heating:
                    if self.water_pressure_idx is not None:
                        cont[self.water_pressure_idx] = -1.0
                    if 0 <= self.water_discrete_idx < self.n_discrete:
                        disc[self.water_discrete_idx] = 0

        if self.cfg.use_reheat_airflow_match:
            tw_k = self._current_water_temp_k(obs, cont)
            for ctrl in self.ahu_controllers:
                if disc[ctrl["run_discrete_idx"]] != 1 or ctrl.get("_last_err", 0.0) <= 0.0:
                    continue
                if not self._heating_physics_active(ctrl):
                    continue
                # Heating mode: keep cooling coil off (305 K setpoint).
                cont[ctrl["temp_idx"]] = 1.0
                p_idx = ctrl.get("pressure_idx")
                oat_idx = ctrl.get("oat_idx")
                if p_idx is None or oat_idx is None:
                    continue
                t_oat = float(obs[oat_idx])
                if not np.isfinite(t_oat):
                    continue
                t_ret = float(
                    np.mean([self._denormalize_zone_temp(obs[j]) for j in ctrl["zone_obs_indices"]])
                )
                t_mix = 0.7 * t_ret + 0.3 * t_oat
                if t_mix >= 307.5:
                    continue
                # Exact VAV coil capacity ratio at full dP (20 bar):
                # (4186*1000 * 0.108*sqrt(20)/3600) / (1006*1.2*2.0) = 0.23266
                f_star = (
                    0.23266
                    * float(self.cfg.reheat_flow_headroom)
                    * max(0.0, tw_k - t_mix)
                    / max(1.0, 308.15 - t_mix)
                )
                r_vals = []
                for _, _, action_indices in ctrl["zones"]:
                    r_idx = action_indices.get("reheat_valve_percentage_command")
                    if r_idx is not None:
                        r_vals.append(float(np.clip((float(cont[r_idx]) + 1.0) * 0.5, 0.0, 1.0)))
                r_max = max(r_vals) if r_vals else 0.0
                if r_max <= 1e-4:
                    continue
                if self.cfg.reheat_flow_cap_mode == "mean":
                    r_cap = sum(r_vals) / len(r_vals)
                elif self.cfg.reheat_flow_cap_mode == "sum":
                    r_cap = sum(r_vals)
                else:
                    r_cap = r_max
                f_ahu_max = min(1.0, r_cap * f_star)
                p_cap = float(np.clip(2000.0 * f_ahu_max * f_ahu_max, 200.0, 2000.0))
                p_cur = max(200.0, (float(cont[p_idx]) + 1.0) * 0.5 * 2000.0)
                if p_cur > p_cap:
                    p_cur = p_cap
                    cont[p_idx] = np.float32(np.clip(2.0 * (p_cur / 2000.0) - 1.0, -1.0, 1.0))
                sqrt_p = float(np.sqrt(p_cur / 2000.0))
                for _, _, action_indices in ctrl["zones"]:
                    d_idx = action_indices.get("supply_air_damper_percentage_command")
                    r_idx = action_indices.get("reheat_valve_percentage_command")
                    if d_idx is None or r_idx is None:
                        continue
                    r_j = float(np.clip((float(cont[r_idx]) + 1.0) * 0.5, 0.0, 1.0))
                    if r_j > 1e-4:
                        d_j = float(np.clip((float(cont[d_idx]) + 1.0) * 0.5, 0.0, 1.0))
                        d_cap = (r_j * f_star) / max(0.1, sqrt_p)
                        if d_j > d_cap:
                            cont[d_idx] = np.float32(np.clip(2.0 * d_cap - 1.0, -1.0, 1.0))

        if self.cfg.use_static_pressure_reset:
            active_low = base_low if is_work else adj_low
            for ctrl in self.ahu_controllers:
                p_idx = ctrl.get("pressure_idx")
                if p_idx is None or disc[ctrl["run_discrete_idx"]] != 1:
                    continue
                if self.cfg.static_pressure_reset_heating_only and ctrl.get("_last_err", 0.0) <= 0.0:
                    continue
                if not self._heating_physics_active(ctrl):
                    continue
                p_cur = max(200.0, (float(cont[p_idx]) + 1.0) * 0.5 * 2000.0)
                d_entries = []
                d_max = 0.0
                for _, _, action_indices in ctrl["zones"]:
                    d_idx = action_indices.get("supply_air_damper_percentage_command")
                    if d_idx is None:
                        continue
                    d_j = float(np.clip((float(cont[d_idx]) + 1.0) * 0.5, 0.0, 1.0))
                    d_entries.append((d_idx, d_j))
                    if d_j > d_max:
                        d_max = d_j
                if p_cur > 200.0 and d_max < 0.999:
                    if d_max <= 1e-4:
                        p_new = 200.0
                    else:
                        p_new = max(200.0, p_cur * d_max * d_max)
                        scale = float(np.sqrt(p_cur / p_new))
                        for d_idx, d_j in d_entries:
                            if d_j > 1e-4:
                                d_new = min(1.0, d_j * scale)
                                cont[d_idx] = np.float32(2.0 * d_new - 1.0)
                    cont[p_idx] = np.float32(np.clip(2.0 * (p_new / 2000.0) - 1.0, -1.0, 1.0))
                    # In cooling mode, recompute economizer at the lower static pressure.
                    u_cmd = float(cont[ctrl["temp_idx"]])
                    if (
                        u_cmd < 0.0
                        and ctrl.get("recirc_idx") is not None
                        and ctrl.get("oat_idx") is not None
                    ):
                        outside = float(obs[ctrl["oat_idx"]])
                        inside = float(
                            np.mean([self._denormalize_zone_temp(obs[j]) for j in ctrl["zone_obs_indices"]])
                        )
                        cont[ctrl["recirc_idx"]] = np.float32(
                            self._recirculation_at_pressure(outside, inside, u_cmd, active_low, p_new)
                        )

        if (
            self.cfg.use_hws_dp_reset
            and any(self._heating_physics_active(ctrl) for ctrl in self.ahu_controllers)
            and self.water_pressure_idx is not None
            and 0 <= self.water_discrete_idx < self.n_discrete
            and disc[self.water_discrete_idx] == 1
        ):
            r_max_all = 0.0
            for idx in self._reheat_action_indices:
                r_j = float(np.clip((float(cont[idx]) + 1.0) * 0.5, 0.0, 1.0))
                if r_j > r_max_all:
                    r_max_all = r_j
            if 1e-4 < r_max_all < 0.999:
                dp_frac = max(0.05, r_max_all * r_max_all)
                r_scale = 1.0 / float(np.sqrt(dp_frac))
                for idx in self._reheat_action_indices:
                    r_j = float(np.clip((float(cont[idx]) + 1.0) * 0.5, 0.0, 1.0))
                    if r_j > 1e-4:
                        cont[idx] = np.float32(2.0 * min(1.0, r_j * r_scale) - 1.0)
                cont[self.water_pressure_idx] = np.float32(2.0 * dp_frac - 1.0)

        if self.residual_fn is not None:
            delta = np.asarray(self.residual_fn(obs, action, self.metadata), dtype=np.float32)
            if delta.shape == cont.shape and np.all(np.isfinite(delta)):
                cont = cont + delta

        cont = np.nan_to_num(cont, nan=-1.0, posinf=1.0, neginf=-1.0)
        cont = np.clip(cont, -1.0, 1.0).astype(np.float32)
        disc = np.clip(disc, 0, 1).astype(np.int32)
        return {"continuous_action": cont, "discrete_action": disc}
