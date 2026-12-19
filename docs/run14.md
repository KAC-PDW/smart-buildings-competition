# Run 14 — `OptiTherm v7` (Sensor-Driven Holiday Shutoff, Exact EOD Alignment, Morning Handoff & Zero-Tempering)

## 1. Root-Cause Diagnosis of `OptiTherm v6` (`v20` Official 30 Dev `0.007682`, Unseen 6 `0.014196`, Public LB `0.01053`)

Step-by-step physics decomposition of `OptiTherm v6` across 7 representative scenarios and all 30 official training scenarios identified five concrete, 100%-rule-compliant, zero-leakage inefficiencies:

1. **Unoccupied Weekday Holidays (`27` full operating days across `23/30` official scenarios):**
   - `SetpointSchedule` has no holidays configured (`comfort_mode_now == 1` on US federal holidays), while `RandomizedArrivalDepartureOccupancy` checks `conversion_utils.is_work_day(day)` so `num_occupants == 0` all day.
   - In `v6`, `is_active = (num_occ > 0.5) or (cm_now and not all_departed)` kept all AHUs and boiler running for 13 hours on every empty holiday (including 2 full holidays = 9.1% of workdays in `building_train_1/fairbanks_1`, which alone accounts for 19.5% of Official-30 Dev MAE).
   - **Fix (`use_holiday_shutoff=True`, `holiday_detect_h=0.30`):** Purely using the real-time `obs["num_occupants"]` sensor (zero calendar/date hardcoding), if `cm_now`, `not _seen_occ_today`, `num_occ <= 0.5`, and `h_exact >= morning_start_hour + 0.30` (`06:18`, after 3 consecutive post-arrival sensor readings of `0`), shut HVAC OFF while preserving immediate wakeup if `num_occ > 0.5` ever appears.

2. **Two-Step Lagged End-of-Day Shutoff (`18:55` & `19:00` = 10 min/day pure waste):**
   - `obs["num_occupants"]` lags `reward_info` occupancy by 2 steps: at `18:55` (`end_time = 19:00`), `ri_occ` is already `0.0`, and at `19:00` (`cm_now == 0`), `occ_obs` still reports `18:50`'s count (`> 0.5`), causing `v6` to blast HVAC during `18:55–19:05` every workday.
   - **Fix (`use_eod_lag_fix=True`, `eod_shutoff_lead_h=0.09`):** Track `_prev_cm_now` to ignore lagged `num_occ` on the `cm_now: 1 -> 0` transition step (`19:00`, still waking at `19:05` if `num_occ > 0.5` persists) and shut off the already-unoccupied `18:55` step.

3. **`05:55–06:15` Handoff Collapse & Hour-6 Comfort Spike (83%–100% of all remaining comfort loss):**
   - `05:55 -> 06:00` already scores occupancy (`ri_occ = 2–3`), yet `precond_lead_h = 0.0703` (4.2 min) finished after `05:55`.
   - At `06:00`, `deriv_lookahead_steps * dt_j` turned on right after fast preconditioning slew (`dt_j = ±0.6 K`) simultaneously with the `5×` internal-gain jump (`2 -> 10 W/m²`), causing `fairbanks_8` gas to drop `349 -> 0 kW` and `singapore_7`/`phoenix_5` AC to drop 40–50%.
   - **Fix (`precond_lead_h=0.12`, `precond_heat_ramp_kph=12.0`, `morning_handoff_h=0.25`, `morning_cool_ff_k=0.20`):** Disable counter-acting `deriv_lookahead` during `06:00–06:15`, add `0.20 K` cooling feedforward for the `06:00` internal-gain jump, and accelerate heating precond ramp from `6.70` to `12.0 K/h` so Fairbanks doesn't preheat unnecessarily early while arriving on time.

4. **Idle VAV `cold_temper` Parasitic Gas Waste (30.1% of afternoon heating gas) & Pre-Area-Scaling Cooling Margin:**
   - In `fairbanks_8` afternoon steady state, `9.6 kW / 31.9 kW` (30.1%) of reheat gas was burned solely by idle VAVs (`damper = 0.1`) under `cold_temper_band_k = 1.376 K`.
   - After area-scaling eliminated small-room oscillation (`rest` comfort `= 0.00000` in Phoenix/Singapore/Denver), `cool_margin_k = 0.2805` was overly conservative.
   - **Fix (`cold_temper_band_k=0.0`, `cool_margin_k=0.18`).**

## 2. Controlled Multi-Building Ablation Results (8 Scenarios, 864 Steps)

Suite: `b1/fairbanks_1`, `b1/phoenix_5`, `b2/denver_8`, `b8/fairbanks_8`, `b8/phoenix_4`, `b8/singapore_7`, `b8/atlanta_1`, `b8/denver_6`.

| Variant | 8-Scen Mean MAE | Delta vs `v6` | Mean Comfort | Decision |
|---|---:|---:|---:|---|
| `v6_baseline` | `0.00970` | base | `0.00059` | Baseline |
| `+hol_0.30` | `0.00940` | **-3.14%** | `0.00060` | Keep |
| `+heat_ramp_12` | `0.00962` | **-0.89%** | `0.00074` | Keep |
| `+eod_lag+lead0.09` | `0.00962` | **-0.88%** | `0.00055` | Keep |
| `+cold_temper_0.0` | `0.00969` | **-0.17%** | `0.00060` | Keep |
| `+cool_margin_0.10` | `0.00970` | -0.05% | `0.00066` | Tune (`0.18`) |
| `+lead0.22+ho0.25+mc0.25` | `0.00973` | +0.33% | **`0.00046`** (-22%) | Combine with `ramp=12`, `lead=0.12` |
| `+boiler_lead_0.25` | `0.00970` | +0.00% | `0.00059` | Drop |
| `+opt_free_econ` | `0.00971` | +0.07% | `0.00059` | Drop |
| `+eve1.5+bdis2.5` | `0.00971` | +0.09% | `0.00060` | Drop |
| `+area_precond_0.35` | `0.00976` | +0.63% | `0.00069` | Drop |
| `+int_decay_0.08` | `0.00986` | +1.67% | `0.00079` | Drop |
| **Combined `v7` (`core+ramp12+lead0.12+ho0.25+mc0.20+cm0.18`)** | **`0.00924`** | **-4.77%** | `0.00074` | **Selected** |

## 3. Full 8,640-Step Local Validation (Including Strict LBO Holdouts)

| Group / Scenario | `OptiTherm v6` (`v20`) | `OptiTherm v7` | Delta |
|---|---:|---:|---:|
| `building_train_8/atlanta_1` | `0.00519` | `0.00492` | **-5.16%** |
| `building_train_8/denver_6` | `0.00348` | `0.00333` | **-4.40%** |
| `building_train_8/singapore_7` | `0.00576` | `0.00557` | **-3.25%** |
| `building_train_8/phoenix_4` | `0.01005` | `0.00973` | **-3.18%** |
| `building_train_8/fairbanks_8` | `0.02183` | `0.02162` | **-0.95%** |
| **`building_train_8` Mean (5 climates)** | **`0.00926`** | **`0.00903`** | **-2.45%** |
| `building_train_5/fairbanks_5` (LBO Holdout) | `0.00197` | `0.00188` | **-4.64%** |
| `building_train_7/denver_5` (LBO Holdout) | `0.00460` | `0.00452` | **-1.63%** |
| **LBO Holdout Mean (`b5`/`b7`)** | **`0.00329`** | **`0.00320`** | **-2.53%** |

## 4. Audits & Compliance
- `python smart_buildings_toolkit/scripts/selfcheck.py`: **PASS**
- `python smart_buildings_toolkit/scripts/check_submission.py --steps 48`: **PASS** (`3.6 min` projected 30-scenario policy inference time vs `540 min` Kaggle limit)
- `audit_submission_bitexact.py`: **PASS** (`max_cont_diff = 0.00e+00`, `max_disc_diff = 0`, `0` forbidden tokens in both `optitherm.py` and `submission_notebook.ipynb`)
- `git diff smart_buildings/smart_control/`: **empty**

## 5. Official Kaggle 36-Rollout (`v21`) Results
- **Official 30 Dev (`shipped`, 8,640 steps):** `0.007682` (`v20`) → **`0.007528`** (**`-2.00%`**, all 5 climates improved: `atlanta -1.45%`, `denver -2.43%`, `fairbanks -1.73%`, `phoenix -1.71%`, `singapore -3.17%`)
- **Unseen 6-Climate (`unseen_diverse`, 8,640 steps):** `0.014196` (`v20`) → **`0.014106`** (**`-0.64%`**: `minneapolis_1 -1.01%`, `atlanta_4 -3.52%`, `denver_1 -0.80%`, `fairbanks_3 +0.88%`, `phoenix_2 +0.28%`, `singapore_2 -0.88%`)
- **Private Internet-OFF submission kernel (`kabonzz/smart-buildings-optitherm-submission` `v4`):** `COMPLETE` (not submitted separately; superseded by `OptiTherm v8` in Run 15).
- Note: Team Public LB reached `0.00948` (`ref 60091803`, 2026-12-19 03:42 UTC) from an external/teammate submission.
