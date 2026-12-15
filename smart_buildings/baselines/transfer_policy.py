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
    cool_margin_k=0.191928,
    heat_margin_k=0.195797,
    deriv_lookahead_steps=0.316231,
    cool_flow_gain=0.782366,
    heat_flow_gain=0.535237,
    cool_int_gain=0.324417,
    heat_int_gain=0.268281,
    int_decay_in_band=0.075285,
    min_flow_deadband=0.007766,
    reheat_flow_headroom=0.986636,
    reheat_valve_overdrive=1.153319,
    min_hws_dp_frac=0.02,
    hws_min_temp_k=335.0,
    cold_temper_band_k=0.81414,
    hot_oat_heat_gate_k=4.0,
    use_early_departure_shutoff=True,
    precond_heat_ramp_kph=4.340172,
    precond_cool_ramp_kph=4.524577,
    precond_lead_h=0.214896,
    max_precond_hours=3.0,
    tou_precool_depth_k=0.04334,
    econ_margin_k=0.1,
)


class TransferPolicy:
    name = "transfer"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        fc = PeriodicHeuristicForecaster() if True else NoForecast()
        self._impl = OptiThermPolicy(
            building_meta_data, action_spec, config=BEST_CONFIG, forecaster=fc
        )

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        return self._impl.get_action(obs)
