# Run 12 — OptiTherm v5 (Zero-Windup NLMS Smith Predictor + Exact Free Economizer + Dynamic Boiler)

## 1. Run 11 Official 36-Rollout & Public LB Baseline
`OptiTherm Run 11` (`bccf51d`, Kaggle `kabonzz/notebookaf13d60ffe` v18 & private Internet-OFF `kabonzz/smart-buildings-optitherm-submission` v1, ref `59920538`):
- **Official 30-scenario dev MAE (8,640 steps):** **`0.008902`** (−72.8% / 3.68× vs V12 `0.032786`; −83.6% / 6.08× vs `pid_water` `0.054141`)
  - `atlanta`: `0.00584`, `denver`: `0.00600`, `singapore`: `0.00685`, `phoenix`: `0.00908`, `fairbanks`: `0.01674`
- **6-climate `unseen_diverse` MAE (8,640 steps):** **`0.014478`** (−68.5% / 3.17× vs V12 `0.045940`)
- **Held-out `building_train_8` 5-city mean (8,640 steps):** **`0.01138`**
- **Kaggle Public Leaderboard (v1):** **`0.01129`** (−71.5% / 3.51× vs V12 `0.03964`)

## 2. First-Principles Simulator Discoveries & Architecture (`OptiTherm v5`)
1. **Exact 1-Step (`z^-1`) Sensor Observation Delay + Zero-Windup Scalar NLMS Smith Predictor:**
   - In `simulator_flexible_floor_plan.py`, `vav.update_settings()` records `vav._zone_air_temperature` at step START before `finite_differences_timestep()`, so `obs` at step `t` reports `T_end(t-2)` while `reward(t)` scores `T_end(t)`.
   - Replacing the 2×2 RLS covariance matrix (which wound up during 600-step weekend `DEEP_SLEEP` periods) with unconditionally bounded scalar **Normalized LMS (NLMS)** (`denom = 1.0 + u2²`, fixed bounded `lr = 0.12`, no covariance matrix) eliminates weekend windup and dampens the 5-step limit cycle across all 30 days.
2. **Exact Zero-Chiller Free Economizer Arbitrage (`use_exact_free_econ = True`):**
   - Previous economizer logic slammed `T_SAT = 285 K` whenever `T_oat > t_sup_tgt`, running the mechanical chiller even when `T_oat < T_zone - 1.0 K`.
   - `OptiTherm v5` computes exact electrical power of **100% Free Economizer** (`T_SAT = 305 K`, chiller `0 W`, modulated `recirc`) vs **Mechanical Cooling** (`T_SAT = 285 K`, optimal `recirc` via exact `T_ret - P / 310.0` breakeven) and picks whichever draws strictly lower total electrical Watts.
3. **Dynamic Boiler Tank Discharge & Evening Coasting (`use_dynamic_boiler = True`, `evening_coast_h = 0.75`):**
   - Tracks minimum required supply water temperature `max_req_tw` and discharges stored tank energy (`6.276 MJ/K`) before `evening_start_hour` while tapering comfort margins cleanly toward departure.
4. **Ablated & Rejected Hypotheses (Data-Driven Discipline):**
   - *Event-triggered batch-pulse AHU (`Pillar 2`)*: `+12.3%` to `+19.9%` worse on 1,440-step ablation (comfort spikes outweighed idle-ventilation savings).
   - *Exact water-loop without overdrive (`Pillar 4`)*: `+4.59%` worse on `fairbanks_1` (under-driven reheat starved peak heating).
   - *TOU precool off/late (`Pillar 5`)*: `+0.15%` to `+0.24%` worse.
   - *Ultra-steep 80 K/h preconditioning sprint (`Pillar 1`)*: improved 5-day 1,440-step `fairbanks_1` (−3.5%), but regressed at full 30-day 8,640 steps (`+4.54%` on `fairbanks_1`, `0.02507 -> 0.02608` on `fairbanks_8`) during extreme cold weeks 2–4. Immediately ablated out at Step 4.

## 3. Full 8,640-Step Confirmation (Held-Out `building_train_8` & Extreme `building_train_1`)

| Scenario (8,640 steps) | Run 11 (`bccf51d`) | `OptiTherm v4.4` (NLMS+B/C) | **`OptiTherm v5` (NLMS+B/C+FreeEcon)** | **v5 vs Run 11** |
|---|---:|---:|---:|---:|
| `building_train_8/atlanta_1` | `0.00668` | `0.00651` | **`0.00565`** | **−15.40%** |
| `building_train_8/denver_6` | `0.00414` | `0.00422` | **`0.00353`** | **−14.83%** |
| `building_train_8/fairbanks_8` | `0.02731` | `0.02507` | **`0.02507`** | **−8.21%** |
| `building_train_8/phoenix_4` | `0.01247` | `0.01147` | **`0.01147`** | **−8.03%** |
| `building_train_8/singapore_7` | `0.00628` | `0.00603` | **`0.00603`** | **−4.01%** |
| **Held-Out `building_train_8` Mean** | **`0.01138`** | **`0.01066`** (−6.30%) | **`0.01035`** | **−9.05%** |
| `building_train_1/fairbanks_1` | `0.04542` | `0.04531` | **`0.04531`** | **−0.24%** |
| `building_train_1/phoenix_5` | `0.01635` | `0.01572` | **`0.01572`** | **−3.86%** |

## 4. Competition Rule Compliance & Verification
- Pure NumPy + Python stdlib, 100% Internet-OFF self-contained Kaggle submission notebook (`kaggle/submission_notebook.ipynb`, private kernel `kabonzz/smart-buildings-optitherm-submission` v2).
- Zero data leakage (no hardcoded building IDs, cities, months, or dates); `smart_buildings/smart_control/` untouched (`git diff` empty).
- Passed `selfcheck.py`, `check_submission.py --steps 48`, bit-exact submission parity (`max_cont_diff < 1e-6`, `max_disc_diff == 0`, 0 forbidden tokens), and `ruff check smart_buildings`.
