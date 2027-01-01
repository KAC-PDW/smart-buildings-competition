# Run 16 — `OptiTherm v9` (Prior-Stabilized 2-State Kalman RLS + Exact Implicit-Solver KKT Control + Exact `f_min` Coil Physics)

## 1. Root-Cause Physics Findings Beyond `OptiTherm v8` (`v22` Official 30 Dev `0.007276`, Unseen 6 `0.014043`)

1. **Exact 1-Step Sensor Lag + Elastic Wall-Rebound Dynamics (`task-2814`, `task-3052`):**
   - Step-impulse probing of `HybridActionEnvironment` confirmed that `obs_t` reports $T_{\text{true}}(t-1)$ (1-step delayed) while `act_t` is scored on $T_{\text{true}}(t+1)$, and zone air relaxes ~50% per 5-minute step toward the hidden slow thermal mass $T_{\text{wall},j}$ ($\sim 4\text{ h}$ slab/wall time constant).
   - Formulating the exact implicit backward-Euler balance per zone $j$ with features $\phi_j = [T_w - T_a,\; T_{\text{oat}} - T_a,\; \mathbf{1}_{\text{cm}},\; 1,\; f_j(T_{\text{disch},j} - T_{a,t+1})]$ achieved **`RMSE = 0.034–0.063 K`** across Singapore, Phoenix, and Fairbanks!
   - Standard exponential-forgetting RLS (`P /= 0.992`) suffered classic weekend covariance windup (`0.992^{-576} = 102\times` on unexcited `u_impl = 0` over Saturday–Sunday, crashing `b1_fb1` Day 9). Replacing it with a **prior-stabilized Kalman update** ($P \leftarrow P - K(Px)^\top + q P_0$ capped at $P_0$, with physical area-derived bounds $\alpha_j \in [0.45, 2.20]\alpha_{0,j}$, $\alpha_{0,j} = 2412 / (17.06 A_j + 300)$) completely eliminated windup while adapting online to arbitrary unseen room areas (`24 m²`–`1,026 m²`) and envelope materials.

2. **Exact Implicit-Solver Flow Inversion + Exact `f_min` Reheat Coil Tempering (`task-2944`, `task-3040`, `task-3052`):**
   - Auditing `OptiTherm v8` showed `P = 200 Pa` floor binds on `95.5%` (`b8_fb8`), `97.9%` (`b1_ph5`), and `99.5%` (`b8_sg7`) of occupied steps.
   - Solving $T_j(t+1) = (T_{\text{free},j} + \alpha_j f_j T_{\text{disch},j})/(1 + \alpha_j f_j)$ directly for $f_j$ (and in both pure-heating and mixed heating/cooling modes, solving for exact $T_{\text{disch},j}^*$ whenever the `0.1` damper floor forces $f_{\text{act},j} = 0.1\sqrt{P/2000} > f_j$ or chills idle zones below `tgt_lo`) allows safely riding `0.015 K + 0.35·σ_j` inside `[294, 297]` instead of `v8`'s `0.18 K / 0.10 K` cushion.
   - Applying `reheat_valve_overdrive = 1.30` only when $T_{\text{disch}}^*$ saturates near `308.15 K` (and exact `1.0×` coil physics below saturation) eliminated partial-load valve overshoot.

3. **Closed-Form KKT First-Order Optimal Zone Targeting + Economic AHU Gate:**
   - Using exact competition normalization scales (`energy_scale.py`: `80 kW/AHU` elec, `205 kW/AHU` gas, `0.12/N` comfort/K), we relax $T_j^*$ in closed form ($\partial L / \partial T_j^* = 0$) whenever marginal energy cost exceeds $H_{\text{eff}} \cdot \lambda_{\text{comf},j}$ (most impactful on giant `500–1,026 m²` rooms and end-of-day coasting), and gate an AHU OFF whenever its ON energy cost exceeds $H_{\text{gate}} \cdot (J_{\text{off}} - J_{\text{on,comf}})$.

4. **30-Day `b1_fb1` Audit (`task-2799`, `task-2891`, `task-2963`):**
   - Full 30-day decomposition of `b1_fb1` (`0.04385` = `20.1%` of Official 30 Dev) revealed two cold-weather bugs in `v8`:
     - Post-weekend deep-freeze Mondays (`Day 9/17/23/30`, room temp `< 276 K`) arrived at `06:00` at `283.5 K` (`10.5 K` quadratic comfort blowup `cmf = 0.464`). Interpolating `precond_heat_ramp_kph` down toward `8.0 K/h` (`max_precond_hours = 4.5 h`) **only** when `min(T) < 278 K` halved Monday comfort loss without affecting mild buildings.
     - Fixed `boiler_discharge_h = 1.11 h` drained the `6.276 MJ/K` boiler tank in 1 step (`-18.6 K/step`) under `390 kW` load at `18:10`, spiking comfort loss `30×`. Replacing it with an exact stored-tank-energy vs remaining-coil-draw condition (`usable_j >= 0.90 * rem_need_j`) eliminated the evening crash.
   - Tightening `holiday_detect_h` from `0.30 h` (`06:18`) to `0.12 h` (`06:07`) further reduced wasted morning HVAC on empty US holidays (`num_occupants == 0`).

5. **Ruled-Out Hypotheses (Do Not Retry):**
   - **Closed-form cooling `T_sup > 285 K` elevation (`task-2882`):** Zero net gain on `phoenix_4` (`0.00712` vs `0.00712`) and `singapore_7` (`0.00475` vs `0.00474`); raising `T_sup` saves 1-step AC on idle zones only by storing less cooling that must be repaid later.
   - **Synchronized full-deadband `200 Pa` batch-charging / AHU OFF-coasting (`task-2982`):** Even reducing AHU duty to `56.1%` on `singapore_7` increased energy `+14%` (`0.00469 → 0.00536`) because deeper deadband charging increased envelope heat gain `UA·ΔT` more than `30%` OA savings; on `fairbanks_8`, exterior corner zones kept AHU duty at `91–98%`.

## 2. Controlled Multi-Climate, LBO Holdout & Unseen Giant-Building Results

### A. Dev 6-Climate (`b1_fb1` 2,880 steps incl. Mon 01-09; others 1,440 steps — `task-3141`)
| Scenario | `OptiTherm v8` (`v22`) | **`OptiTherm v9` (`hyb_v9_ho08`)** | Delta |
|---|---:|---:|---:|
| `building_train_1/fairbanks_1` (10d) | `0.05053` | **`0.04941`** | **`-2.22%`** |
| `building_train_8/fairbanks_8` | `0.01531` | **`0.01495`** | **`-2.35%`** |
| `building_train_1/phoenix_5` | `0.01389` | **`0.01358`** | **`-2.23%`** |
| `building_train_8/singapore_7` | `0.00650` | **`0.00635`** | **`-2.31%`** |
| `building_train_1/denver_7` | `0.00213` | **`0.00177`** | **`-16.90%`** |
| `building_train_5/atlanta_6` (LBO) | `0.00498` | **`0.00480`** | **`-3.61%`** |
| **6-Climate Mean (6/6 wins)** | **`0.01556`** | **`0.01514`** | **`-2.67%`** (`CMF% 5.1% → 4.0%`) |

### B. Additional Strict LBO Holdouts (`b7`, 1,440 steps — `task-3119`)
| Scenario | `OptiTherm v8` | **`OptiTherm v9` (`hyb_kal_deep`)** | Delta |
|---|---:|---:|---:|
| `building_train_7/atlanta_8` | `0.00724` | **`0.00717`** | **`-0.97%`** |
| `building_train_7/denver_5` | `0.00286` | **`0.00275`** | **`-3.85%`** |

### C. Unseen Diverse Giant Buildings (`45–83` Zones, Room Areas up to `1,026 m²`, 864 steps — `task-3141`)
| Scenario | `OptiTherm v8` | **`OptiTherm v9` (`hyb_v9_ho15`)** | Delta |
|---|---:|---:|---:|
| `building_0502/denver_1` (`45Z, A≤746m²`) | `0.00644` | **`0.00590`** | **`-8.39%`** |
| `building_0505/phoenix_2` (`63Z, A≤503m²`) | `0.00476` | **`0.00455`** | **`-4.41%`** |
| `building_0504/fairbanks_3` (`51Z, A≤1026m²`) | `0.00590` | **`0.00547`** | **`-7.29%`** |
| `building_0506/singapore_2` (`83Z, A≤649m²`) | `0.01284` | **`0.01254`** | **`-2.34%`** |
| **Unseen 4-Building Mean (4/4 wins)** | **`0.00748`** | **`0.00712`** | **`-4.92%`** (`CMF% 2.7% → 2.1%`) |

## 3. Shipped `OptiTherm v9` Parameters (`optitherm_v9_final_config.json`)
- `use_two_state_mpc = True`, `mpc_beta_wall = 0.035`, `mpc_base_cool_m = 0.015`, `mpc_base_heat_m = 0.015`, `mpc_k_sigma = 0.35`, `mpc_bias_alpha = 0.35`, `mpc_start_after_h = 0.10`, `mpc_eod_coast_h = 0.50`
- `use_kkt_target = True`, `kkt_horizon_steps = 5.0`, `use_ahu_econ_gate = True`, `ahu_gate_horizon = 2.0`
- `use_energy_boiler_discharge = True`, `boiler_discharge_safety = 0.90`
- `deep_cold_thresh_k = 278.0`, `deep_cold_ramp_kph = 8.0`, `deep_cold_max_pre_h = 4.5`
- `holiday_detect_h = 0.12` (tightened from `0.30`)

## 4. Audits & Compliance
- `python smart_buildings_toolkit/scripts/selfcheck.py`: **PASS**
- `python smart_buildings_toolkit/scripts/check_submission.py --steps 48`: **PASS** (`16.6 min` projected 30-scenario policy inference time / `540 min` Kaggle limit; benign legacy `PolicyConfig` `[WARN]`)
- `audit_submission_bitexact.py`: **PASS** (`max_cont_diff = 0.00e+00`, `max_disc_diff = 0`, `0` forbidden tokens)
- `git diff smart_buildings/smart_control/`: **empty**

## 5. Official Kaggle 36-Rollout (`v23`) & Private Submission (`v6`)
- **Official 30 Dev (`shipped`, 8,640 steps):** `0.007276` (`v22`) → **`0.007043`** (**`-3.20%` vs `v22`**, **`30/30` scenarios improved**: `denver -5.48%`, `atlanta -4.49%`, `phoenix -2.96%`, `singapore -2.70%`, `fairbanks -2.38%`; `76.7 min` total policy wall time across 30 rollouts, well within the `540 min` Kaggle limit).
- **Unseen 6-Climate (`unseen_diverse`, 8,640 steps):** `0.014043` (`v22`) → **`0.013540`** (**`-3.58%` vs `v22`**, **`6/6` giant unseen buildings improved**: `phoenix_2 -5.31%`, `denver_1 -4.76%`, `fairbanks_3 -4.04%`, `minneapolis_1 -3.26%`, `atlanta_4 -2.46%`, `singapore_2 -2.18%`).
- **Private Internet-OFF submission kernel (`kabonzz/smart-buildings-optitherm-submission` `v6`):** `COMPLETE`, submitted (`ref 60801968`, Public LB scoring pending).
