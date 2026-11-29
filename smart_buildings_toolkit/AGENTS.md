# AGENTS.md — `smart_buildings_toolkit/`

> **정본(Canonical Source)**: 저장소 루트의 [`../AGENTS.md`](../AGENTS.md)가 공식 대회 규정·아키텍처·검증 프로토콜의 정본입니다. 이 파일은 `smart_buildings_toolkit/` 전용 요약이며, 루트 `AGENTS.md`와 충돌할 경우 루트 `AGENTS.md` 및 실제 코드 규약을 따릅니다.

* **공식 대회**: [NeurIPS 2026 Smart Buildings Competition](https://www.kaggle.com/competitions/neurips-2026-smart-buildings) ([공식 사이트](https://smart-buildings-2026.github.io/competition/))
* **주요 진입점**:
  * `smart_buildings_toolkit/scripts/run_experiment.py`: 로컬·Kaggle Notebook 실험 실행기 (`--mode smoke|rep5|all40|run2|run3|run4|official30|export3d`, `--workers N`). 루트의 `oat_forecast_ablation.py`·`run_kaggle_experiment.py`는 이 실행기로 위임하는 deprecated 래퍼입니다.
  * `smart_buildings_toolkit/scripts/sync_to_transfer_policy.py`: 검증된 `PolicyConfig` JSON → `smart_buildings/baselines/transfer_policy.py` 동기화.
  * `smart_buildings_toolkit/scripts/build_kaggle_submission.py`: 순수 NumPy 기반 **Internet OFF** 자급자족 Kaggle 제출 노트북(`kaggle/submission_notebook.ipynb`, `smart_buildings_inference_server.Policy` 상속) 생성.
  * `smart_buildings_toolkit/scripts/check_submission.py` / `selfcheck.py`: 제출 사전 감사 및 툴킷 자가 점검.
  * `score_leaderboard.py` (저장소 루트): 8,640스텝 결과 트리(`results_dir` 필수 인자)를 공식 리더보드 MAE로 집계 (`python score_leaderboard.py smart_buildings/results --policy transfer --expect 30`).
* **툴킷 모듈**: `toolkit/policy_core.py`(`PolicyConfig`, `GeneralizedHVACPolicy`), `toolkit/forecasters.py`(Arm A/B/C/D/E), `toolkit/evaluator.py`, `toolkit/scenarios.py`(대표 5기후·`unseen_extra`·6개 기후 `unseen_diverse`), `toolkit/exporter_3d.py`, `toolkit/optimizer_cma.py`, `toolkit/paths.py`.
* **정책 계약 및 규정**:
  * 로컬 평가(`smart_buildings/baselines/transfer_policy.py`)는 상속 없이 `__init__(building_meta_data, action_spec)`과 `get_action(obs)`를 구현하고, Kaggle 공식 제출 노트북은 `smart_buildings_inference_server.Policy`를 상속해 Internet OFF·9시간 이내로 동작해야 합니다.
  * `smart_buildings/smart_control/` 수정 금지, 데이터 누수 금지(`Rules §3.4.b`), 우승 코드 라이선스는 **CC-BY 4.0 및 상업적 이용을 제한하지 않는 OSI 승인 오픈소스 라이선스** 준수(`Rules §2.5`, NC 가중치·코드 배제).
  * 생성 파일(`ablation_results/`, `smart_buildings/results/`, `smart_buildings/extra_test_scenarios*/`)은 커밋하지 않습니다.