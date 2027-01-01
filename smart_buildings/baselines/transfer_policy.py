"""Auto-generated TransferPolicy from validated OptiThermConfig."""

from collections.abc import Mapping
from pathlib import Path
import sys
from typing import Any

import numpy as np

_TOOLKIT_DIR = Path(__file__).resolve().parents[2] / "smart_buildings_toolkit"
if str(_TOOLKIT_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLKIT_DIR))

from toolkit.forecasters import NoForecast, PeriodicHeuristicForecaster
from toolkit.optitherm import OptiThermConfig, OptiThermPolicy

BEST_CONFIG = OptiThermConfig(
    cool_margin_k=0.18,
    heat_margin_k=0.097763,
    deriv_lookahead_steps=0.300719,
    cool_flow_gain=0.75834,
    heat_flow_gain=0.483926,
    cool_int_gain=0.496652,
    heat_int_gain=0.302087,
    int_decay_in_band=0.023671,
    min_flow_deadband=0.007766,
    reheat_flow_headroom=1.019292,
    reheat_valve_overdrive=1.3,
    min_hws_dp_frac=0.02,
    hws_min_temp_k=335.0,
    cold_temper_band_k=0.0,
    hot_oat_heat_gate_k=-5.0,
    use_early_departure_shutoff=True,
    precond_heat_ramp_kph=15.0,
    precond_cool_ramp_kph=32.0,
    precond_lead_h=0.12,
    max_precond_hours=3.0,
    tou_precool_depth_k=0.036228,
    econ_margin_k=0.1,
    evening_coast_h=0.757013,
    use_dynamic_boiler=True,
    hws_temp_margin_k=18.0,
    boiler_discharge_h=1.112133,
    use_smith_predictor=True,
    smith_rls_forgetting=0.97,
    smith_blend=0.5,
    smith_init_alpha=0.45,
    drift_ff_weight=0.860031,
    precond_boiler_lead_h=0.0,
    precond_boiler_target_k=342.0,
    use_batch_pulse=False,
    wake_margin_heat_k=0.15,
    wake_margin_cool_k=0.15,
    batch_charge_depth_k=0.45,
    use_exact_free_econ=True,
    use_exact_water_loop=False,
    hws_pump_opt_temp_k=340.0,
    tou_precool_start_h=0.0,
    use_area_scaling=True,
    area_ref_m2=160.0,
    area_gain_exp=0.75,
    area_int_exp=0.75,
    area_alpha_exp=0.75,
    area_scale_min=0.15,
    area_scale_max=3.5,
    smith_clip_k=8.0,
    smith_alpha_max=4.0,
    use_holiday_shutoff=True,
    holiday_detect_h=0.12,
    use_eod_lag_fix=True,
    eod_shutoff_lead_h=0.09,
    morning_handoff_h=0.25,
    morning_cool_ff_k=1.1,
    morning_heat_ff_k=1.8,
    morning_ff_pre_h=0.2,
    morning_ff_post_h=0.25,
    morning_ff_taper=False,
    use_opt_free_econ=False,
    area_precond_exp=0.0,
    oat_precond_heat_slope=0.0,
    use_two_state_mpc=True,
    mpc_beta_wall=0.035,
    mpc_base_cool_m=0.015,
    mpc_base_heat_m=0.015,
    mpc_k_sigma=0.35,
    mpc_bias_alpha=0.35,
    mpc_start_after_h=0.1,
    mpc_eod_coast_h=0.5,
    use_kkt_target=True,
    kkt_horizon_steps=5.0,
    use_ahu_econ_gate=True,
    ahu_gate_horizon=2.0,
    use_energy_boiler_discharge=True,
    boiler_discharge_safety=0.9,
    deep_cold_thresh_k=278.0,
    deep_cold_ramp_kph=8.0,
    deep_cold_max_pre_h=4.5,
    use_ahu_search=True,
    ahu_search_horizon=3.0,
    use_adaptive_holiday=True,
    holiday_detect_n_factor=75.0,
    morning_heat_gate_hi_m=1.5,
    use_pm_zero_occ_shutoff=True,
)


class TransferPolicy:
    name = "transfer"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        fc = PeriodicHeuristicForecaster() if False else NoForecast()
        self._impl = OptiThermPolicy(
            building_meta_data, action_spec, config=BEST_CONFIG, forecaster=fc
        )

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        return self._impl.get_action(obs)
