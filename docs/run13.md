# Run 13 — OptiTherm v6 (Area-Aware Physics-Normalized Control + Unclipped NLMS Smith Predictor + Exact Free Economizer)

## 1. Run 12 (`OptiTherm v5`, `546fb8c`) Official 36-Rollout & Public LB Baseline
- **Official 30-scenario dev MAE (Kaggle `v19`, 8,640 steps):** **`0.008064`** (vs Run 11 `0.008902`, **−9.41%**)
  - `atlanta`: `0.00529`, `denver`: `0.00499`, `fairbanks`: `0.01569`, `phoenix`: `0.00794`, `singapore`: `0.00641`
- **6-climate `unseen_diverse` MAE (`v19`, 8,640 steps):** **`0.014568`** (vs Run 11 `0.014478`, `+0.62%` slight regression on large `K=5..12` unseen buildings)
- **Kaggle Public Leaderboard (`ref 59962498`):** **`0.01083`** (vs Run 11 `0.01129`, **−4.07%**)

## 2. Root-Cause Discovery & Architecture (`OptiTherm v6`)
Step-by-step autopsy of `OptiTherm v5` revealed why 66%–77% of comfort loss occurred during `06:00–06:55 AM` and why large unseen buildings (`building_0504` median `432 m²` / max `1,026.5 m²`, `building_0506` median `296 m²`) under-performed:
1. **43× Room Floor-Area Mismatch:** Zone floor areas range from `23.6 m²` (`building_train_8/room_28`) to `1,026.5 m²` (`building_0504/room_45`), while every VAV has the same `2.0 m³/s` max airflow. Fixed P+I gains made small rooms Nyquist-unstable (`289.0 → 299.4 → 289.4 → 298.7 K` period-4 limit cycles, slamming `P_ahu` to `2000 Pa` and triggering mixed-mode heat/cool fights) while leaving large unseen rooms sluggish.
2. **Clipped Smith Predictor (`±2.5 K`):** Clipping `dy` and `delta_pred` at `±2.5 K` missed `+7.5 K` single-step jumps in small rooms, causing double-firing on every morning ramp.
3. **Zero-Leakage Area-Aware Physics Normalization (`_build_zone_area_scales`):**
   - Extracts exact CV-for-CV room areas (`30/30`, `39/39`, `51/51` verified) from `building_meta_data["zone_map"]` via 4-connected labeling (`scipy.ndimage.label` with pure-Python `collections.deque` BFS fallback).
   - Scales per-zone proportional & integral gains by `(Area_j / 160.0)^0.75` (clamped to `[0.15, 3.5]`) in both active and preconditioning modes.
   - Initializes per-zone NLMS `alpha_j` inversely with area (`(160.0 / Area_j)^0.75`), widens Smith clip to `±8.0 K` (`smith_alpha_max = 4.0`, `smith_blend = 0.50`), and clamps `t_eff` to physical supply bounds (`[sat_min, 308.15 K]`).

## 3. Full 8,640-Step Confirmation (`OptiTherm v6` vs `OptiTherm v5` & Run 11)

| Split / Scenario (8,640 steps) | Run 11 (`v18`) | `OptiTherm v5` (`v19`) | **`OptiTherm v6`** | **v6 vs v5** |
|---|---:|---:|---:|---:|
| `building_train_8/atlanta_1` | `0.00668` | `0.00559` | **`0.00519`** | **−7.22%** |
| `building_train_8/denver_6` | `0.00414` | `0.00352` | **`0.00348`** | **−1.07%** |
| `building_train_8/fairbanks_8` | `0.02731` | `0.02507` | **`0.02183`** | **−12.93%** |
| `building_train_8/phoenix_4` | `0.01247` | `0.01144` | **`0.01005`** | **−12.12%** |
| `building_train_8/singapore_7` | `0.00628` | `0.00604` | **`0.00576`** | **−4.60%** |
| **Held-Out `building_train_8` Mean** | **`0.01138`** | **`0.01033`** | **`0.00926`** | **−10.35%** |
| `building_train_1/fairbanks_1` | `0.04542` | `0.04532` | **`0.04494`** | **−0.83%** |
| `building_train_1/phoenix_5` | `0.01635` | `0.01579` | **`0.01482`** | **−6.14%** |
| **Extreme `building_train_1` Mean** | **`0.03089`** | **`0.03055`** | **`0.02988`** | **−2.20%** |
| `building_0502/denver_1` | `0.01412` | `0.01427` | `0.01486` | `+4.16%` |
| `building_0504/fairbanks_3` | `0.02233` | `0.02306` | **`0.00780`** | **−66.18%** |
| `building_0505/phoenix_2` | `0.00597` | `0.00534` | **`0.00508`** | **−4.81%** |
| `building_0506/singapore_2` | `0.01504` | `0.01522` | **`0.01455`** | **−4.42%** |
| **Unseen Large 4-Building Mean** | **`0.01437`** | **`0.01447`** | **`0.01057`** | **−26.95%** |

## 4. Competition Rule Compliance & Verification
- 100% Internet-OFF self-contained Kaggle submission notebook (`kaggle/submission_notebook.ipynb`, private kernel `kabonzz/smart-buildings-optitherm-submission` v3).
- Zero data leakage (uses only official `building_meta_data["zone_map"]` geometry and real-time observations); `smart_buildings/smart_control/` untouched (`git diff` empty).
- Passed `selfcheck.py`, `check_submission.py --steps 48`, and bit-exact submission parity (`max_cont_diff == 0.0`, `max_disc_diff == 0`, 0 forbidden tokens).
