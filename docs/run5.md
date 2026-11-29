# Run 5 — V8 열역학 OAT 게이트 공식 30개 + 6개 기후 재평가

- 날짜: 2026-11-29 (KST)
- 실행 위치: Kaggle Notebook (`kabonzz/notebookaf13d60ffe`, version 9, CPU 4 workers, Internet ON)
- 저장소 커밋: `f0e1d2a`
- 상태: **완료** (`KernelWorkerStatus.COMPLETE`, version 9)
- 규모: 공식 30개 시나리오 + `unseen_diverse` 6개 시나리오 = 총 36롤아웃 × 8,640스텝 = 311,040스텝
- 소요: 약 4시간 58분 (notebook wall clock 17,894초), 공식 30시나리오 정책 추론 합계 703.1초(11.7분)

## 1. 실험 설계

V8의 유일한 정책 변경은 `soft_heat_guard_max_oat_delta_k=4.0`입니다. `GeneralizedHVACPolicy._ahu_error`에서 외기 온도가 `comfort_lo - 4.0 K` 이상(`OAT >= comfort_lo - 4.0 K`)이면 연성(soft) 난방 가드를 억제하고(`OAT < comfort_lo - 4.0 K`인 한랭 구간에서만 허용), `worst_heat >= 4.5 K`인 임박한 5K 페널티 절벽 구간만 예외적으로 허용합니다. 목적은 고온 기후에서 일시적으로 과냉각된 구역을 난방으로 오인해 HWS를 켜는 `phoenix_4` 회귀를 제거하면서 한랭 기후 이득은 유지하는 것입니다.

| 항목 | V7 | V8 |
| --- | --- | --- |
| 예측기 | `PeriodicHeuristicForecaster` | 동일 |
| 제어 하이퍼파라미터 | Run 4 v7 | 동일 |
| 추가 게이트 | 없음 | `soft_heat_guard_max_oat_delta_k=4.0` |

## 2. 사전 검증

- `python smart_buildings_toolkit/scripts/selfcheck.py` → `selfcheck OK`
- `python smart_buildings_toolkit/scripts/check_submission.py --steps 48` → 두 시나리오 모두 `[PASS]`, 30롤아웃 정책 추론 추정 10.3분
- `building_train_8/phoenix_4` 1,440스텝 로컬 스모크: 총보상 `-68.1575`, MAE **`0.0473316`**
  - 동일 구간 기존 무게이트 기록: `0.09485` (커밋 `f0e1d2a` 검증 기록)
  - 참고: V7의 공식 전체 8,640스텝 `phoenix_4` MAE는 `0.0946026`이므로 스텝 수가 다른 수치와 직접 비교하지 않습니다.
- `building_train_1/fairbanks_1` 1,440스텝 로컬 스모크: 총보상 `-227.6483`, MAE **`0.1580891`** — 한랭 기후에서도 정책이 정상 동작함을 확인
- Kaggle version 9 소스를 다시 다운로드해 `--mode official30 --extra-test-count 6 --workers 4` 명령과 결과 집계 셀을 확인

## 3. V7 기준 결과

| 지표 | V7 |
| --- | ---: |
| 공식 30개 시나리오 평균 MAE | **0.0396593** |
| 미공개 6개 기후 합성 건물 평균 MAE | **0.0492368** |
| atlanta 평균 | 0.0271682 |
| denver 평균 | 0.0302232 |
| fairbanks 평균 | 0.0623813 |
| phoenix 평균 | 0.0533003 |
| singapore 평균 | 0.0252237 |

V7 최악 5개: `building_train_1/fairbanks_1` 0.1685350, `building_train_8/phoenix_4` 0.0946026, `building_train_8/fairbanks_8` 0.0782643, `building_train_1/phoenix_5` 0.0666261, `building_train_2/phoenix_6` 0.0511690.

## 4. Kaggle 실행 명령

```bash
python smart_buildings_toolkit/scripts/run_experiment.py --mode official30 --extra-test-count 6 --workers 4 --skip-install
python score_leaderboard.py /kaggle/working/ablation_results/official30_results --policy transfer --expect 30
```

## 5. 결과

### 5.1 V7 대비 (`score_leaderboard.py`, 공식 30개)

| 지표 | V7 | **V8** | Δ |
| --- | ---: | ---: | ---: |
| 공식 30개 평균 MAE | 0.0396593 | **0.0372974** | **−0.0023619 (−5.96%)** |
| 미공개 6개 기후 평균 MAE | 0.0492368 | **0.0491584** | −0.0000784 (−0.16%) |
| `building_train_8/phoenix_4` | 0.0946026 | **0.0533681** | **−0.0412345 (−43.6%)** |

### 5.2 공식 기준선 대비

| 정책 | 30개 시나리오 평균 MAE | V8 대비 |
| --- | ---: | ---: |
| **`transfer` V8** | **0.037297** | — |
| `pid_water` | 0.054141 | **+0.016844 (−31.1%)** |
| `fixed_setpoint` | 0.065915 | +0.028618 (−43.4%) |
| `pid` | 0.067356 | +0.030059 (−44.6%) |
| `bang_bang` | 0.225203 | +0.187906 (−83.4%) |

### 5.3 도시별 평균 MAE (6개 건물 평균)

| 도시 | V7 | **V8** | Δ |
| --- | ---: | ---: | ---: |
| `atlanta` | 0.0271682 | **0.0264961** | −2.47% |
| `denver` | 0.0302232 | **0.0293234** | −2.98% |
| `fairbanks` | 0.0623813 | **0.0623529** | −0.05% |
| `phoenix` | 0.0533003 | **0.0432448** | **−18.87%** |
| `singapore` | 0.0252237 | **0.0250697** | −0.61% |

### 5.4 미공개 6개 기후 합성 건물 (8,640스텝)

| 건물 / 기상 | 기후군 | V8 MAE |
| --- | --- | ---: |
| `building_0500` / `minneapolis_1` | 한랭 대륙성 | 0.06429 |
| `building_0501` / `atlanta_4` | 온화·습윤 | 0.03146 |
| `building_0502` / `denver_1` | 고지대 대륙성 | 0.06149 |
| `building_0504` / `fairbanks_3` | 극한 한랭 | 0.06412 |
| `building_0505` / `phoenix_2` | 고온 사막 | 0.02754 |
| `building_0506` / `singapore_2` | 고온 다습 열대 | 0.04604 |
| **평균** | | **0.04916** |

### 5.5 시나리오별 변화 (30개)

- 개선 **20/30**, 최대 회귀 `building_train_2/singapore_1` **+0.000049**로 사실상 무시 가능
- 최대 개선: `building_train_8/phoenix_4` **−0.041234**, `building_train_1/phoenix_5` −0.008776, `building_train_7/phoenix_3` −0.005437, `building_train_2/phoenix_6` −0.004514, `building_train_7/denver_5` −0.004204

### 5.6 남은 최악 5개

1. `building_train_1/fairbanks_1` 0.168535 (변화 없음 — `fixed_setpoint` 0.14749이 여전히 우세)
2. `building_train_8/fairbanks_8` 0.078264 (변화 없음)
3. `building_train_1/phoenix_5` 0.057850
4. `building_train_8/phoenix_4` 0.053368
5. `building_train_2/phoenix_6` 0.046655

## 6. 산출물

- `ablation_results/kaggle_official30_v3/ablation_results/ablation_summary.csv` — 36롤아웃 원자료
- `ablation_results/kaggle_official30_v3/ablation_results/official30_results/` — 시나리오별 `summary.json`
- `ablation_results/kaggle_official30_v3/notebookaf13d60ffe.log` — Kaggle 실행 로그
- `ablation_results/v7_reference.json` — V7 비교 기준치

※ `ablation_results/`와 `smart_buildings/results/`는 `AGENTS.md §6`에 따라 커밋하지 않습니다.

## 7. 결론

V8의 열역학 OAT 게이트(`soft_heat_guard_max_oat_delta_k=4.0`)는 의도한 효과를 냈다. 공식 30개 평균이 **0.039659 → 0.037297(−5.96%)**로 개선되며 `pid_water` 대비 격차가 −26.7%에서 **−31.1%**로 벌어졌다. 이득은 전부 고온 기후에서 나왔고(`phoenix` −18.9%, `phoenix_4` −43.6%), 한랭 기후(`fairbanks` −0.05%)와 미공개 합성 건물(−0.16%)은 사실상 변화가 없어 회귀 없이 국소적으로 개선한 셈이다. 학습 비용은 늘지 않았고(정책 추론 11.7분), 예측기는 여전히 순수 NumPy 휴리스틱이다.

다음 개선 지점은 `building_train_1/fairbanks_1`(0.1685) 하나로 수렴한다. 이 시나리오만 `fixed_setpoint`(0.1475) 수준으로 내려도 30개 평균은 약 0.0366이 된다.
