# Run 6 — V9 열·유체 물리 개선 (재열 코일 공기량 정합, 정압 리셋)

- 날짜: 2026-11-30 (KST)
- 실행 위치: Kaggle Notebook (`kabonzz/notebookaf13d60ffe`, version 11, CPU 4 workers, Internet ON)
- 저장소 커밋: `6afca63`
- 상태: **완료** (`KernelWorkerStatus.COMPLETE`, version 11, 2026-11-30 09:30 KST)
- 규모: 공식 30개 + `unseen_diverse` 6개 = 36롤아웃 × 8,640스텝 = 311,040스텝
- 소요: 공식 30개 정책 추론 합계 **729.7초(12.2분)**

## 1. 실험 설계

Run 5(V8) 이후 남은 단일 약점은 `building_train_1/fairbanks_1`(`0.1685` vs `fixed_setpoint` `0.1475`)이었다. V9는 이 시나리오를 에너지 측면에서 뜯어 세 가지 플랜트 레벨 비효율을 제거한다. 모든 변경은 `PolicyConfig` 플래그로 켜고 끌 수 있다.

| 플래그 | 기본값 | 의미 |
| --- | --- | --- |
| `use_reheat_airflow_match` | `False` | 난방 중 AHU 정압·구역 댐퍼를 재열 코일 용량에 맞춘다(`reheat_flow_headroom=1.35`), AHU `temp_idx=1.0`(305 K)로 냉각 코일 무력화 |
| `use_static_pressure_reset` | `False` | 난방 모드에서 활성 댐퍼를 열고 정압을 `d_max²`로 낮춘다(동일 풍량, 팬 동력 감소) |
| `use_hws_dp_reset` | `False` | HWS 차압을 `max(0.05, r_max²)`로 낮추고 개방 재열 밸브를 `1/sqrt(dp_frac)`로 보상 |
| `gate_cold_temper_on_ahu_on` | `False` | OFF AHU의 재열 밸브를 닫아 무풍 유닛이 유령 펌프를 돌리지 못하게 한다 |
| `preheat_margin_k` | `0.0` (V8: `1.0`) | 극한 한랭에서 야간 예열 오버슈트 제거 |

가설: 재열 코일 유량 상한(`vav_reheat_water_flowrate=0.108`)과 토출 한계(308.15 K) 때문에 극한 한랭에서 정압을 최대로 올리면 토출 온도가 실온으로 붕괴해 가스·팬을 태우고 실효 난방은 줄어든다. 코일 용량에 맞춘 풍량이 유닛당 유효 열량을 최대화한다.

## 2. 사전 검증 (로컬, 1,440스텝 = 5일)

`python -m smart_buildings.evaluate --policies transfer --buildings <b> --weathers <w> --steps 1440` 재현 결과:

| 시나리오 | V8 | **V9** | Δ |
| --- | ---: | ---: | ---: |
| `building_train_1/fairbanks_1` | 0.15809 | **0.12030** | −23.9% |
| `building_train_8/fairbanks_8` | 0.05223 | **0.04358** | −16.6% |
| `building_train_1/phoenix_5` | 0.05999 | **0.05715** | −4.7% |
| `building_train_1/atlanta_2` | — | 0.02101 | 고온·온화 기후 회귀 없음 |

- `selfcheck.py` OK, `check_submission.py --steps 48` PASS, 30롤아웃 정책 추론 추정 **5.6분**
- `build_kaggle_submission.py` 재생성 결과가 `kaggle/submission_notebook.ipynb`와 **완전 동일**(셀 2개, 1,664줄)

## 3. V8 기준 결과

| 지표 | V8 |
| --- | ---: |
| 공식 30개 평균 MAE | **0.037297** |
| 미공개 6개 기후 평균 MAE | 0.049158 |
| atlanta / denver / fairbanks / phoenix / singapore | 0.026496 / 0.029323 / 0.062353 / 0.043245 / 0.025070 |
| 정책 추론(공식 30) | 703.1초 |

## 4. 결과

### 4.1 V8 대비 (`compare_runs.py`)

| 지표 | V8 | **V9** | Δ |
| --- | ---: | ---: | ---: |
| 공식 30개 평균 MAE | 0.037297 | **0.036166** | **−0.001131 (−3.03%)** |
| 미공개 6개 기후 평균 MAE | 0.049158 | **0.046639** | **−0.002519 (−5.12%)** |
| `building_train_1/fairbanks_1` | 0.168535 | **0.123563** | **−0.044972 (−26.7%)** |
| 정책 추론(공식 30) | 703.1초 | 729.7초 | +26.6초 |

### 4.2 공식 기준선 대비

| 정책 | 30개 시나리오 평균 MAE | V9 대비 |
| --- | ---: | ---: |
| **`transfer` V9** | **0.036166** | — |
| `pid_water` | 0.054141 | +0.017975 (**−33.2%**) |
| `fixed_setpoint` | 0.065915 | +0.029749 (−45.1%) |
| `pid` | 0.067356 | +0.031190 (−46.3%) |
| `bang_bang` | 0.225203 | +0.189037 (−83.9%) |

### 4.3 도시별 평균 MAE (6개 건물 평균)

| 도시 | V8 | **V9** | Δ |
| --- | ---: | ---: | ---: |
| `atlanta` | 0.026496 | 0.027673 | **+4.44%** |
| `denver` | 0.029323 | 0.030880 | **+5.31%** |
| `fairbanks` | 0.062353 | **0.053644** | **−13.97%** |
| `phoenix` | 0.043245 | 0.043583 | +0.78% |
| `singapore` | 0.025070 | 0.025051 | −0.08% |

### 4.4 미공개 6개 기후 합성 건물 (8,640스텝)

| 건물 / 기상 | 기후군 | V8 | **V9** |
| --- | --- | ---: | ---: |
| `building_0500` / `minneapolis_1` | 한랭 대륙성 | 0.06429 | **0.05721** |
| `building_0501` / `atlanta_4` | 온화·습윤 | 0.03146 | 0.03145 |
| `building_0502` / `denver_1` | 고지대 대륙성 | 0.06149 | **0.05876** |
| `building_0504` / `fairbanks_3` | 극한 한랭 | 0.06412 | **0.05882** |
| `building_0505` / `phoenix_2` | 고온 사막 | 0.02754 | 0.02754 |
| `building_0506` / `singapore_2` | 고온 다습 열대 | 0.04604 | 0.04604 |
| **평균** | | 0.049158 | **0.046639** |

### 4.5 시나리오별 변화 (30개)

- 개선 **18/30**, 회귀 12/30
- 최대 개선: `building_train_1/fairbanks_1` **−0.044972**, `building_train_8/fairbanks_8` −0.006739, `building_train_2/fairbanks_2` −0.003596, `building_train_2/phoenix_6` −0.002133, `building_train_2/denver_8` −0.001646
- 최대 회귀: `building_train_5/denver_3` **+0.008268**, `building_train_8/atlanta_1` +0.006093, `building_train_5/phoenix_1` +0.005389, `building_train_7/atlanta_8` +0.001829, `building_train_8/denver_6` +0.001789

### 4.6 남은 최악 5개

1. `building_train_1/fairbanks_1` 0.123563 (V8 0.168535 → **−26.7%**, 이제 `fixed_setpoint` 0.14749보다도 우수)
2. `building_train_8/fairbanks_8` 0.071525
3. `building_train_1/phoenix_5` 0.057449
4. `building_train_8/phoenix_4` 0.052727
5. `building_train_7/phoenix_3` 0.044542

## 5. 산출물

- `ablation_results/kaggle_official30_v4/ablation_results/ablation_summary.csv` — 36롤아웃 원자료
- `ablation_results/kaggle_official30_v4/ablation_results/official30_results/` — 시나리오별 `summary.json`
- `ablation_results/kaggle_official30_v4/notebookaf13d60ffe.log` — Kaggle 실행 로그
- `ablation_results/v8_reference.json` — V8 비교 기준치

## 6. 관찰 및 다음 단계

1. **한랭 개선은 재현되었고, 대가가 명확해졌다.** `fairbanks`가 −14.0%로 내려가며 `fairbanks_1`이 `fixed_setpoint`(0.14749)를 처음 앞섰다. 그 대가로 `atlanta`(+4.4%)·`denver`(+5.3%)가 나빠졌다. 원인은 냉방이 아니라 **난방 경로**다: V9의 재열 공기량 정합은 AHU 정압 상한을 `r_max`로 잡는데, 실제 유입 풍량은 존별 밸브 개도의 합(≈`Σr_j`, 약 10존)에 비례하므로 `reheat_flow_headroom=1.35`가 이를 덮지 못하면 팬 상한이 걸려 **모든 존의 풍량이 함께 줄고** 부분부하 난방에서 부족해진다. 정압 리셋은 `static_pressure_reset_heating_only`로 이미 난방에만 걸려 있으므로 "냉방 공기 축소"라는 이전 서술은 틀렸다. 또한 회귀/개선은 기후만으로 갈리지 않고 **건물×난방강도 상호작용**이 지배적이다(존/AHU 비율은 전 건물 9~10, 층수 상관 r≈0.07).
2. **주의: 개선의 대부분이 한 셀이다.** `fairbanks_1`을 제외한 나머지 29개는 V8 대비 **+1.16% 악화**(0.032772 → 0.033152)다. 18/30 개선에는 |Δ|≤1.1e-4인 셀 4개(완전 동일 1개 포함)가 섞여 있어 "18개 개선"은 실제보다 후하게 읽힌다.

3. **미공개 일반화도 함께 개선됐다(−5.12%).** 한랭 계열 `minneapolis_1`(−11.0%)·`fairbanks_3`(−8.3%)·`denver_1`(−4.4%)이 골고루 좋아졌고 고온 2개는 변동 없음. 즉 V9는 과적합이 아니라 물리 개선으로 보인다.
4. **다음 실험 후보**: `use_static_pressure_reset`을 냉방 우선 조건에서만 비활성화(예: `static_pressure_reset_heating_only`와 OAT 게이트 조합)하거나, `reheat_flow_headroom`을 1.35 → 1.1로 낮춰 온화 기후 손실을 줄이는 방향. 회귀 상위 3개(`denver_3`, `atlanta_1`, `phoenix_1`)는 모두 `building_train_5/8`에 몰려 있어 건물 특성 의존성도 함께 확인해야 한다.

5. **재현성 메모**: `unseen_diverse` 6개 중 로컬에 시나리오 디렉터리가 남아 있는 것은 `building_0500`·`0501`뿐이다(`smart_buildings/extra_test_scenarios/`는 gitignore). 나머지 4개(`0502`, `0504`, `0505`, `0506`)는 재생성해야 재현되며, 이번 수치는 Kaggle 산출물의 `ablation_summary.csv`·`official30_results/*/summary.json`을 근거로 한다.

## 7. 리더보드(Public LB) 확인

`kaggle competitions submissions neurips-2026-smart-buildings` 결과:

| 제출 | 일시 (UTC) | 설명 | 상태 | Public LB |
| --- | --- | --- | --- | ---: |
| 59287694 | 2026-12-03 05:38 | `submission.parquet` 직접 업로드 | COMPLETE | **0.04497** |
| 59286107 | 2026-12-03 04:45 | `notebook0dd3747e16` version 2 | COMPLETE | **0.04497** |
| 59285789 | 2026-12-03 04:34 | `notebook0dd3747e16` version 3 | ERROR | — |
| 59285610 | 2026-12-03 04:29 | `notebook0dd3747e16` version 3 | ERROR | — |
| 59272738 | 2026-12-02 22:08 | 파일 업로드 | COMPLETE | 0.05034 |

**`0.04497`은 Public LB 점수이며 §4의 `0.036166`과 비교 대상이 아니다.** §4는 공개 개발 30시나리오(`training_set.yaml`) 평균이고, LB는 비공개 시나리오 30개를 채점한다. 같은 정책이 개발셋 0.036166 → LB 0.04497로 약 **+24.3%** 높게 나오며, 이는 두 시나리오 집합이 다르기 때문이다.

확인 사항:
- 제출물은 **`kaggle/submission_notebook.ipynb`(Internet OFF 자급자족 노트북)** 로 확인됐다. 즉 `0.04497`이 **V9의 Public LB 점수**다.
- `HEAD`의 `kaggle/submission_notebook.ipynb`는 V9 플래그를 담고 있다(`use_reheat_airflow_match=True`, `reheat_flow_headroom=1.35`, `use_static_pressure_reset=True`, `use_hws_dp_reset=True`, `gate_cold_temper_on_ahu_on=True`, `preheat_margin_k=0.0`).
- dev→LB 환산 계수: 0.04497 / 0.036166 ≈ **1.243**. 이후 실험에서 개발셋 점수를 볼 때 LB를 대략 이 배수로 가늠할 수 있으나, 시나리오 집합이 바뀌면 계수가 흔들리므로 방향성 판단에만 쓴다.
- 직전 LB 기록 0.05034는 V8(또는 그 이전) 결과로 보인다. V9가 개발셋에서 −3.03%였으니 LB에서도 소폭 개선된 방향과 일치한다.
- version 3 제출 2건은 ERROR 상태 — 리더보드 점수에 반영되지 않는다.
- 앞으로 dev/LB를 섞어 비교하지 않도록, 리포트에는 두 지표를 항상 분리해 기록한다.
