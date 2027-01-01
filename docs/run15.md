# Run 15 — `OptiTherm v8` (Symmetric Morning Feedforward + `308.15 K` Discharge Saturation)

## 1. Root-Cause Findings Beyond `OptiTherm v7` (`v21` Official 30 Dev `0.007528`, Unseen 6 `0.014106`)

1. **Exact Heating Efficiency Collapse (`T_disch < 308.15 K`) in Extreme Cold (`task-2514`, `task-2525`, `task-2544`):**
   - In `smart_control`, heating gas per watt of net zone heat is:
     $$\frac{Q_{\text{gas}}}{Q_{\text{net}}} = 1 + \frac{0.3(T_{\text{zone}} - T_{\text{oat}})}{T_{\text{disch}} - T_{\text{zone}}}$$
   - On `building_train_1/fairbanks_1` (`OAT = 237.9 K`), `17/33` active reheat VAVs (every `d > 0.10` box!) were stuck at `Td = 305.2 K` (3.0 K below the `308.15 K` cap) with `Tw = 327.0 K` and `dP = 17.316 bar`. Raising `hws_temp_margin_k` from `5.78` to `18.0` and `reheat_valve_overdrive` from `1.108` to `1.30` (a sharp convex optimum confirmed across `od ∈ [1.00, 2.20]`) dropped `fairbanks_1` MAE by **`-2.07%`** while simultaneously improving comfort (`-15.7%`), gas (`-1.7 kW`), pump (`-12.7%`), and fan (`-3.3%`).

2. **Symmetric `05:48–06:15` Morning Feedforward (`morning_cool_ff_k`, `morning_heat_ff_k`):**
   - At `06:00 AM`, internal gains jump `5×` (`2 → 10 W/m²`), while occupancy scoring begins at `05:55`.
   - Flat holding `morning_cool_ff_k = 1.1 K` and `morning_heat_ff_k = 1.8 K` across `[05:48, 06:15)` (`morning_ff_pre_h=0.20`, `morning_ff_post_h=0.25`, `morning_ff_taper=False`) eliminated `64%`–`100%` of Hour-5/6 comfort loss across all 6 climates without wasting daytime energy.
   - Confirmed `morning_ff_taper=False` (flat hold) strictly beat linear taper on `phoenix_5` (`0.01389` vs `0.01410`) and `singapore_7` (`0.00650` vs `0.00665`) because the internal-gain step persists at `06:00–06:15`.

3. **Ruled-Out Hypothesis — Active-Hour AHU Duty Cycling (`task-2520`, `task-2534`):**
   - Phase-synchronized `1:1` and `2:1` ON/OFF duty cycling lowered raw energy `-7.3%` to `-12.0%` at low gain, but free-float drift reached `+1.52 K/step` (`phoenix_4`), `-1.33 K/step` (`fairbanks_8`), and `-3.31 K/step` (`fairbanks_1`). Increasing charging gain to protect the comfort band drove fan/chiller/boiler power **above** `v7` (`phoenix_4`: `0.01761–0.04063` vs `0.00739`; `fairbanks_8`: `0.01755–0.03570` vs `0.01017`). Confirmed dead end.

## 2. Controlled Multi-Climate Sweep Results (1,440 Steps)

| Scenario | `OptiTherm v7` (`v21`) | `OptiTherm v8` | Delta |
|---|---:|---:|---:|
| `building_train_1/fairbanks_1` | `0.04066` | **`0.03899`** | **`-4.11%`** |
| `building_train_8/fairbanks_8` | `0.01632` | **`0.01531`** | **`-6.19%`** |
| `building_train_8/atlanta_1` | `0.00351` | **`0.00312`** | **`-11.11%`** |
| `building_train_2/denver_8` | `0.00703` | **`0.00650`** | **`-7.54%`** |
| `building_train_1/phoenix_5` | `0.01432` | **`0.01389`** | **`-3.00%`** |
| `building_train_8/singapore_7` | `0.00695` | **`0.00650`** | **`-6.47%`** |
| **6-Climate Mean** | **`0.01480`** | **`0.01405`** | **`-5.05%`** (`cmf: 0.0011 → 0.0004`) |

### Strict LBO Holdout Sanity Check (`b5`, `b7`, 1,440 Steps)
| Scenario | `v7` | `v8` | Delta |
|---|---:|---:|---:|
| `building_train_5/fairbanks_5` | `0.00165` | `0.00167` | `+1.52%` (`+0.00002`) |
| `building_train_7/denver_5` | `0.00285` | **`0.00258`** | **`-9.48%`** |
| `building_train_7/atlanta_8` | `0.00716` | `0.00717` | `+0.16%` (`+0.00001`) |
| **LBO 3-Scenario Mean** | **`0.00389`** | **`0.00381`** | **`-2.06%`** |

## 3. Selected `OptiTherm v8` Delta vs `v7`
- `hws_temp_margin_k`: `5.777158` → **`18.0`**
- `reheat_valve_overdrive`: `1.108413` → **`1.30`**
- `precond_heat_ramp_kph`: `12.0` → **`15.0`**
- `morning_cool_ff_k`: `0.20` → **`1.10`**
- `morning_heat_ff_k`: `0.00` → **`1.80`**
- `morning_ff_pre_h`: **`0.20`**, `morning_ff_post_h`: **`0.25`**, `morning_ff_taper`: **`false`**

## 4. Audits & Compliance
- `python smart_buildings_toolkit/scripts/selfcheck.py`: **PASS**
- `python smart_buildings_toolkit/scripts/check_submission.py --steps 48`: **PASS** (`6.3 min` projected / `540 min` Kaggle limit; benign legacy `PolicyConfig` `[WARN]`)
- `audit_submission_bitexact.py`: **PASS** (`max_cont_diff = 0.00e+00`, `max_disc_diff = 0`, `0` forbidden tokens)
- `git diff smart_buildings/smart_control/`: **empty**

## 5. Official Kaggle 36-Rollout (`v22`) & Private Submission (`v5`)
- **Official 30 Dev (`shipped`, 8,640 steps):** `0.007682` (`v20`) → `0.007528` (`v21`) → **`0.007276`** (**`-3.34%` vs `v21`**, **`-5.28%` vs `v20`**, ALL 5 climates improved: `denver -5.57%`, `singapore -3.89%`, `atlanta -3.77%`, `phoenix -2.77%`, `fairbanks -2.54%`)
- **Unseen 6-Climate (`unseen_diverse`, 8,640 steps):** `0.014196` (`v20`) → `0.014106` (`v21`) → **`0.014043`** (**`-0.44%` vs `v21`**, **`-1.08%` vs `v20`**: `minneapolis_1 -1.82%`, `atlanta_4 -1.35%`, `singapore_2 -0.34%`, `fairbanks_3 -0.19%`, `phoenix_2 +0.46%`, `denver_1 +1.17%`)
- **Private Internet-OFF submission kernel (`kabonzz/smart-buildings-optitherm-submission` `v5`):** `COMPLETE`, submitted (`ref 60757803`) → **Public LB `0.01012`** (**`-3.89%`** vs `OptiTherm v6` `0.01053`).
