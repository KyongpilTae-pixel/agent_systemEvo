# dRAST 검체 판정·평가 가이드 (로컬 agent 용)

> 대상: 사내 로컬 agent(Windows 운영 PC 192.168.0.73)와 그 운영자. 작성 2026-12-17.
> 목적: NAS 의 dRAST 검체를 읽고 → git 의 최신 배포 코드·모델로 판정하고 → 결과를 실험 목적
> (**accuracy · 재현성 · 분석적**)에 맞는 정본 평가기로 채점하는 절차를 한 문서로 정리한다.
> 질문에 답할 때 이 문서의 규칙이 다른 문서와 다르면 이 문서를 따르고, 차이를 사용자에게 알린다.

---

## 0. 지금 할 수 있는 것과 아직 못 하는 것

| 단계 | 지금 (읽기 전용 도구만) | 필요한 것 (§7, 아직 없음) |
|---|---|---|
| ① 검체 찾기·읽기 | **가능** — `list_dir` / `find_files` / `read_file` | — |
| ② git 최신 코드·모델 확인 | **가능** — `git_fetch` → `git_repos` / `git_log` / `git_show` / `model_registry` (+ NAS `X:\models\…\manifest.json`) | 저장소별 토큰 등록(`set_git_creds.ps1`) |
| ③ 판정(추론) 실행 | **불가** | 작업 실행 도구 + Python 환경 2종 |
| ④ 결과 읽기 | 장비가 이미 낸 결과(`_report.csv`, `NeuralNetReports\`)와 NAS 의 기존 평가 산출물은 가능 | — |
| ⑤ 목적별 평가 | **가능(채점만)** — `score_plan` → 사용자 승인 → `score_run` → `score_result` (§4.4). 장비 결과 `_report.csv` 또는 패널 표를 정본 평가기로 채점 | 2.5 IVDR accuracy·BCBE(EA 열 없는 입력)는 아직 불가 |

★**규칙: 실행하지 않은 판정·채점 결과를 만들어 말하지 않는다.** ③(판정)이 필요한 요청이면
"판정 실행 도구는 아직 없다"고 먼저 말하고, 장비가 이미 낸 결과로 채점(⑤)하는 것은 가능하다고 안내한다.

---

## 1. 검체 찾기 (①)

### 1.1 실험별 NAS 위치

| 실험 | 장비 | 위치 (agent 열람 경로) |
|---|---|---|
| 재현성 3.0 | evo_v27 | `V:\MBDTeam\2026_Reproducibility_evo_v27` (`_QC`, `_thumbnail` 형제 폴더 별도) |
| 재현성 2.5 | GN E27 / GP S27 | `V:\MBDTeam\2026_Reproducibility_GN_E27`, `..._GP_S27` (+`_QC`) |
| 분석적 3.0 | evo_v27 | `V:\MBDTeam\2026_analytical_study_evo_v27\evo_v27_{Blood_Culture_Bottle_Equivalency, Interfering_Antibiotics, Interfering_Substances, Sample_Stability}` |
| 분석적 2.5 | GN S26 / GN E27 / GP S27 | `V:\MBDTeam\2026_Analytical_Study_<G>\<G>_{Blood_Culture_Bottle_Equivalency, Interfering_Antibiotics, Interfering_Substances, Sample_Stability}` (`<G>` = GN_S26 · GN_E27 · GP_S27) |
| accuracy·임상 | 다수 | `V:\Projects\<프로젝트>`, `Q:\algo\Projects\<프로젝트>` (예: `202308_FDA_Clinical_USA`), `X:\projects\<런>` |
| 배포 가중치 | | 3.0 `X:\models\model30\v<날짜>\` · 2.5 `X:\models\model25\v<날짜>\` |

- `unused`, `Daily_QC` 폴더는 평가에서 뺀다(QC 균주는 수집 단계에서 깨진다).
- 같은 런이 두 시험 폴더에 들어 있는 경우가 있다 → `sample_id_long`(폴더명) 기준으로 중복 제거.

### 1.2 검체 폴더 구성과 판별

검체 폴더명 = `<sample_id>_<YYYYMMDDhhmm>` (= `sample_id_long`). 안에 있는 것:

| 파일 | 뜻 |
|---|---|
| `<id>_report.csv` | 장비 최종 결과(약제별 MIC·S/I/R·decisionTime). **행마다 열 수가 달라 표가 아닌 텍스트로 읽힌다** — 정상 |
| `<id>_reportDetail.csv` | 웰 단위 상세 |
| `NeuralNetReports\` | 장비 AI 판정 결과(3~6h, fixed/dynamic, TE) |
| `Thumbnail\` | 판정 입력 PNG: `{약제}_{농도}_{시각}h_POS0n_*.png` (3.0 장비가 만듦) |
| `images.db` | 원본 이미지 묶음(암호화 SQLite). **키는 비밀 — 출력·기록 금지** |
| `AllImagePositions.csv` | 웰 위치 |

**2.5 / 3.0 판별**: `_report.csv` 의 `S/W ver.` 열 → 장비 버전. 폴더 이름의 `evo` = 3.0, `S26`·`E27`·`S27` = 2.5.
- 3.0(evo): `Thumbnail\` 이 있다 → 그대로 추론 입력.
- 2.5: 대개 `Thumbnail\` 없이 `images.db` 만 있다 → 수집 단계에서 이미지 추출 필요. 추출이 한 번에 실패하는 일이 잦다(다시 하면 됨) — **추출 이미지 0장 = 실패**로 보고 재시도.

---

## 2. 최신 코드·모델 받기 (②)

### 2.1 저장소 (전부 사내 swgit `https://swgit.quantamatrix.com:71/algoteam/<repo>.git`)

| 버전 | 저장소 | 브랜치 | 역할 |
|---|---|---|---|
| 3.0 | `imageproc_python_evo` | master | Python 추론 런타임 (`model_2026/image_proc.py` `predict_mic`, `dynamic_call.py`) |
| 3.0 | `drast_reference_db` | master | `model_registry.db`(셀→모델), breakpoint·threshold DB |
| 3.0 | `imageproc_evo` | main | C 이미지처리(장비 본체). 평가엔 보통 불필요 |
| 2.5 | `drast_python_25` | (기본) | 2.5 배포 Python 런타임 (TF 2.3, CPU) |
| 공통 | `drastUtils` | main | **수집(ingestion)·평가 정본** |

### 2.2 도구

| 도구 | 용도 |
|---|---|
| `git_fetch(repo 또는 'all')` | 원격 최신 받기. 이전·최신 커밋과 새 커밋 제목을 돌려줌 |
| `git_repos()` | 받아 둔 저장소별 최신 커밋·받은 시각·토큰 등록 여부 |
| `git_log(repo, n, path)` | 커밋 기록 (예: `dbs/model_registry.db` 를 바꾼 커밋만) |
| `git_show(repo, path, ref)` | 파일 내용/폴더 목록 (특정 커밋 기준 가능) |
| `model_registry(version, organism, drug)` | 셀에 배정된 판정 모델 (3.0 종→속 / 2.5 카테고리, `*`=기본) |

### 2.3 규칙

1. **조회·추론 전 반드시 `git fetch` 후 `origin/<branch>` 기준으로 본다.** 로컬이 뒤처진 채
   `model_registry.db` 를 읽어 틀린 모델을 답한 사고가 있었다(2026-11-27). 장비 DB 는 실장비 운영 매핑에서 주기적으로 갱신된다.
2. 코드 커밋과 가중치 버전을 **짝으로** 맞춘다.
   - 3.0: `X:\models\model30\v<날짜>\` (최신 `v2026.12.04` = 12모델, same_mic 제외) ↔ `drast_reference_db` 커밋.
   - 2.5: `X:\models\model25\v<날짜>\manifest.json` 의 `build.deploy_repo_commit` ↔ `drast_python_25` 커밋. (최신 `v2026.11.25`)
3. swgit 은 사내 자체서명 인증서(호스트명 없음) → git 도구가 서버 인증서 지문을 확인한 뒤에만 접속한다. 지문 불일치 오류가 나면 위장 서버일 수 있으니 운영자에게 알린다. 토큰은 `C:\agent\secrets\` 에만 두고 **URL·로그·답변에 절대 출력하지 않는다**(`glpat-***` 로 가린다).
4. 결과에는 항상 **코드 커밋 해시 + 가중치 버전 + 매핑(레지스트리) 커밋**을 함께 적는다.

---

## 3. 수집 → 판정 (③④)

### 3.1 수집 (정본 = `drastUtils/run_workflow_injection.py`)

- `Config.version` = `"2.5"` 또는 `"evo"`. 단계: find sample → clinical → report → drastResult → concentration → image → merge → metainfo → normalize.
- 산출: `*_concentrationAllinfo_normalized.csv` (검체×약제×농도×POS 행, `file_name` 은 **시각 오름차순**이 정본).
- 정본 스크립트는 **수정하지 않는다.** 필요하면 감싸는 드라이버를 따로 만든다.
- 이미 산출물이 있으면 건너뛰는 단계가 있다 → 새 검체가 추가됐으면 이전 산출물을 치우고 다시.

### 3.2 판정 — 3.0

- 엔진: `imageproc_python_evo/model_2026/image_proc.py` `predict_mic` (입력 = 썸네일 PNG 시계열).
- 셀(균종×약제)마다 모델을 `model_registry.db` 에서 고른다: `species_map`(short_name, antimicrobial) 우선 → 없으면 `genus_map`.
- `decision_time = 6` (배포판 기본). dynamic 계열 모델은 장비의 조기정지와 다를 수 있음을 결과에 명시.
- control = 검체 안 Cont 웰 중 성장이 큰 것. 장비는 top-2(`selectControl`) — 다르게 골랐으면 명시.
- ★**농도는 문자열 `'%g' % float`** (`'1'`, `'0.5'`, `'128'`). `'1.0'`·숫자형이면 MIC 계산에서 오류가 나거나 EA 가 조용히 빈 값이 된다.
- ★**모델을 강제 지정할 때**: 이름이 엔진 `MIC_MODEL_PATHS` 에 없으면 엔진이 **조용히 `lora_refined` 로 바꿔** 돌린다. 반드시 `lora_refined` 결과와 MIC 가 다른 비율이 0 보다 큰지 확인한다(0% = 바뀐 것).
- 참고 드라이버: `claudeCode/analytical_evo/infer_routed_analytical.py`(레지스트리 라우팅), `claudeCode/deploy_fda2023/infer_deployed_fda2023.py`(모델별 강제).
- 출력 2벌: **패널 단위**(키 `project_id, sample_id, antimicrobial` + `pred_mic, pred_sir, model`) · **웰 단위**(`concentration, drast_gng, gng_confidence`).
- 스크리닝 약제(HLG·HLS·CXS·PEN)는 MIC 가 아니라 NEG/POS 축이다 → 별도 섹션(§4.1).

### 3.3 판정 — 2.5

- 실행 환경이 3.0 과 다르다: **Python 3.8 · TensorFlow 2.3 · CPU**. 3.0 환경에서 돌리지 않는다.
- 장비 동등 실행엔 환경변수 2개가 **필수**: `DRAST25_MODEL_REGISTRY`(2.5 레지스트리 DB) · `DRAST25_MODEL_ROOT`(레거시 LRCN 가중치). 없으면 전 약제가 LRCN 으로 폴백하고 가중치가 없어 전 검체 실패한다.
- 대표 control = POS01 웰의 판정시점 growthRate 상위 2개. POS02 웰은 control 로 쓰지 않는다.
- breakpoint DB 에 없는 약제가 있다(예: CLSI 2026 BPR·CTR·DAP) → S/I/R 이 비면 "breakpoint 없음"으로 표시, 임의 보충 금지(보충했으면 출처 명시).

### 3.4 결과 읽기 공통 규칙

- 패널 키: 3.0 = (`project_id`, `sample_id`, `antimicrobial`) · 2.5 = (`project_id`, `sample_dir_id`, `sample_id`, `drug`).
- **새 판정 vs 장비 결과(`_report.csv`)를 나란히** 둔다. 장비 결과가 곧 "현재 운영" 기준선이다.
- 추론이 건너뛴 패널 수(`n_skipped`), 전체 패널·웰 수를 결과 첫 줄에 적는다.

---

## 4. 실험 목적별 평가 (⑤)

먼저 목적을 정한다. **세 축은 기준값이 다르고, 합산하지 않는다.**

| 목적 | 기준값(정답) | 정본 평가기 | 판정 단위 |
|---|---|---|---|
| accuracy | **BMD**(참조 MIC) | 3.0 FDA: drastModules `evaluator`·`evaluation` / 2.5 IVDR: `evaluate_bias` | 셀 (균종×약제), IVDR 은 (균종그룹×약제) |
| 재현성 | site 간 일치(균주×약제 **최빈 MIC**) | `drastUtils/reproducibility.py` | 약제 × site |
| 분석적 | **기준 조건의 모델 MIC 중앙값**(BMD 아님) | qnt_algorithm `runs/evaluate_analytical/evaluate_<연구>.py` (drastUtils 에 사본) | 연구별 그룹 |

**BMD 가 있는 데이터는 accuracy·임상셋뿐이다.** 재현성·분석적 셋에는 BMD 가 없으므로 EA·VME·ME 를 BMD 대비로 말하지 않는다.

### 4.1 accuracy

**3.0 (FDA 기준)**
- 함수: `mics.Mic(pred).evalEA(str(bmd))` · `evaluator.evaluateMics(...)`(isEA/isME/isVME/isMinorE…) · `evaluation.getFDA_passFail(row)`.
- PASS 5기준: EA ≥ 90% · CA ≥ 90% · VME ≤ 1.5% · ME ≤ 3% · **minor error ≤ 10%**. (4기준 간이 판정 금지)
- ★채점 전 `claudeCode.patched_mics.apply_patch()` 호출 필수 — BMD 의 이진분수 표기(`0.125` vs `0.12`)를 불일치로 세어 EA 가 75%→81% 로 깎이는 함정이 있다.
- S/I/R 분모에서 **breakpoint 없는 패널만** 뺀다(`bp_uncovered`).
- 스크리닝 약제(HLG·HLS·CXS)는 NEG/POS → Sensitivity·Specificity·CA 로 따로 보고(EA 없음).

**2.5 (IVDR 기준)**
- 층화: GP / GN 발효군(Enterobacterales) / GN 비발효군. 판정 단위 = (균종그룹 × 약제).
- NEG/POS 표기 또는 BMD 눈금 농도 ≤ 2개 → Sensitivity ≥ 95% AND Specificity ≥ 95%.
- 농도 ≥ 3개 → EA ≥ 90% AND |bias| ≤ 30%. **bias 는 on-scale ≥ 25 일 때만 판정에 쓴다.**
- bias·on-scale 계산 = `drastUtils/evaluate_bias/evaluate_bias.py` 정본. 눈금 파일은 **2.5 전용 `bmd_plates_compositions_for_25.xlsx`** (3.0 용 `_for_fda.xlsx` 쓰면 가짜 bias).
- ★PASS/FAIL 만 쓰지 말고 셀마다 **EA% · bias% · on-scale n · bias 판정 적용 여부**를 병기한다. 다수 셀이 표본 부족(on-scale < 25)으로 bias 판정을 면한다.

### 4.2 재현성

- 채점기: `from reproducibility import evaluate; res = evaluate(panels_df, mode='fda'|'ivdr'|'both', mic_col='drast_mic', sir_col='drast_sir')`
- 필수 컬럼: `project_id, sample_id, genus, microbial_id, antimicrobial, drast_mic, drast_sir, decision_time`.
- 기준값 = site × 균주 × 약제 **최빈 MIC**. EA = 그 값 대비 ±1 희석.
- 판정 (site 별 4행: Site1/2/3/All): 공통 n ≥ 90 AND best-case EA ≥ 95%. **FDA 는 worst-case EA ≥ 90% 추가.** IVDR 은 worst 무관.
- ★`blocked_by_n`: n < 90 행 때문에 FAIL 이면 **성적이 아니라 표본 부족**이다. 반드시 구분해서 보고.
- 분모: 균종 필터로 줄이지 않는다. 지시로 제외된 균주만 뺀다(2.5 재현성 = 검체 621 · 운영 공통 패널 7,047 이 정본 분모).
- 재현성 파일엔 breakpoint 가 없어 S/I/R 이 비어 있을 수 있다(MIC 는 있음).

### 4.3 분석적

| 연구 | 평가기 | 조건 인자 | 기준 |
|---|---|---|---|
| 검체 안정성 | `evaluate_sample_stability.py` | 보관 12H/24H × 냉장(CT)/실온(RT) | 무보관(즉시) 검체 |
| 혈액배양병 동등성(BCBE) | `evaluate_blood_culture_bottle_equivalence.py` | 배양병 LY·PE·FA·FN·PF × rep | 기준병 (BMD 없음) |
| 간섭 항생제 | `evaluate_interfering_antibiotics.py` | PTZ·FOX·CIP·VAN·CRO × 순서 × 0D/1D | 기준 AE 검체 |
| 간섭 물질 | `evaluate_interfering_substances.py` | LIP·SPS·GLO·WBC | 기준 AE 검체 |

- 입력 = `{연구}_summary.xlsx`(시트 all_cases, 컬럼 `project_id, sample_id, microbial_id, antimicrobial, drast_mic, EA…`). 기준 조건 중앙값 대비 ±1 희석.
- `sample_id` 를 평가기 문법으로 맞춰야 한다: 간섭항생제 `균주-병-간섭제-day-rep`, 간섭물질 `균주-AE-간섭제-day-rep`.
- 수치 MIC 만 넣는다(스크리닝 POS 제외).
- ★**기준(baseline) 검체가 없는 균주는 자동 FAIL 로 나온다 — 그건 성적이 아니다.** 결과에서 분리해 "기준 결측"으로 보고하고 수치 주장하지 않는다.
- ★정본 간섭항생제 평가기는 병 이름 `FA`/`SA` 만 인식한다. `AE` 명명 데이터는 기준 중앙값이 전부 비어 전부 FAIL → 평가기 문제로 보고(정본 수정은 사용자 결정).
- 약제 하나만 넣어 MIC 열이 전부 숫자면 엑셀이 정수로 읽어 평가기가 죽는다 → 문자열 유지.

### 4.4 채점 도구 (score_plan → 승인 → score_run → score_result)

| purpose | 입력 | 정본 평가기 (drastUtils, 받은 커밋 사본) |
|---|---|---|
| `accuracy_fda` | BMD 가 있는 패널 표, 또는 검체 폴더 + `bmd_path` | `evaluator.evaluateMics`→`summaryMics`(균종그룹×약제)→`getFDA_passFail`(예외규칙 미적용) + 스크리닝 NEG/POS 트랙(`evaluateNegPos`). evalEA 표기보정 적용 |
| `reproducibility_fda` / `_ivdr` | 검체 폴더(장비 결과) 또는 패널 표 | `reproducibility.evaluate` → `evaluate_analytical/evaluate_reproducibility.py` |
| `analytical_stability` / `_ia` / `_is` | 검체 폴더 또는 표 | `evaluate_analytical/evaluate_<연구>.py` |
| `analytical_bcbe` | **EA 열이 있는 표만** | 평가기가 수집 단계의 EA 열을 평균낸다 → 장비 결과만으론 불가 |
| `accuracy_ivdr` (2.5) | — | **아직 불가**: 2.5 정본(`ivdr_accuracy25`)이 drastUtils 에 없음. drastUtils `evaluate_bias.py` 기본값은 3.0 눈금(_for_fda)·3.0 truncation 이라 그대로 쓰면 가짜 bias |

- 검체 폴더 입력: 2단계까지 `<sample_id>_<YYYYMMDDhhmm>` 폴더의 `_report.csv` 를 drastUtils `imageViewer/parse_reports.py` 로 읽고, 약어·균명은 `drast_db`(3.0=evo DB, 2.5=25 DB). `unused`·`Daily_QC`·`*_QC`·`Thumbnail` 제외.
- 재현성·분석적 입력 규약(정본 `Reproducibility_summary.xlsx` 와 동일): 조합약제 MIC 는 앞 숫자만(`16/8`→`16`), 스크리닝 약제 MIC 는 비움. 원값은 `drast_mic_raw`.
- ★2.5 분석적 sample_id 는 장비가 끝에 `-E` 같은 표시를 붙여 평가기 문법(대조군 토큰 수)과 어긋난다 → 계획이 **제거를 제안**하고, 사용자가 승인한 경우만 적용한다(결과에 `sample_id_끝_제거` 로 남음). 안 지우면 기준 검체를 못 찾아 전부 FAIL.
- 결과 해석 필수 항목: 재현성 `blocked_by_n`·`표본부족_행`, 분석적 `기준결측_행`·`경고`·`경고_병이름`(간섭항생제 AE 명명).
- 산출물: `C:\agent\work\jobs\<job_id>\` (panels.csv · cells.csv · result.json · 평가기 원본 xlsx · log.txt). drastUtils 에 없는 부속 파일(`FDA_drug_label.xlsx`)은 qnt_algorithm 정본 사본으로 보충하고 결과에 `보충파일` 로 남긴다.
- 검증(2026-12-22, 학습 서버): FDA2023 임상 all_cases 를 `accuracy_fda` 로 채점 → 기존 정본 채점(`score_deployed_fda2023.score_cells`)과 **317셀 전부 일치**(fail_list 불일치 0, PASS 158=158).

---

## 5. 보고 규칙

1. **셀 단위로 비교**한다(셀 = 균종 × 약제). 총합 수치만 쓰지 않는다. 바뀐 셀은 **양방향**(PASS→FAIL, FAIL→PASS)을 모두 적는다.
2. VME 는 총 개수보다 **어느 셀에 몰렸는지**를 쓴다.
3. 표에는 n(패널 수), 분모 정의, EA·CA, 기준값 종류, **모델 정보(코드 커밋·가중치 버전·매핑 커밋·decision_time)**를 함께 적는다.
4. 숫자는 평가기 출력에 있는 것만 인용한다. 직접 계산한 비율·차이를 만들지 않는다.
5. 사실(파일에서 읽음)과 추측을 구분해 쓰고, 읽은 파일 경로를 근거로 단다.
6. 정본(drastUtils·평가기)에서 이상을 발견하면 고치지 말고 사용자에게 보고한다.

---

## 6. 요청 → 실행 순서 예시

> "evo_v27 재현성을 최신 배포 모델로 다시 판정해서 FDA 기준 평가해줘"

1. `list_dir V:\MBDTeam\2026_Reproducibility_evo_v27` → 검체 수·`Thumbnail\` 유무 확인(3.0).
2. (도구 필요) `drast_reference_db`, `imageproc_python_evo` fetch → origin 최신 커밋과 `X:\models\model30` 최신 버전 짝 확인.
3. (도구 필요) drastUtils 수집(version=evo) → 3.0 판정(레지스트리 라우팅, decision_time 6) → 패널 결과.
4. (도구 필요) `reproducibility.evaluate(..., mode='both')` → 약제별 PASS, `blocked_by_n` 구분.
5. 장비 결과(`_report.csv`)로 같은 평가를 돌려 **운영 대비 셀 단위 변화** 보고.

지금은 1, 그리고 5(장비 결과로 `score_plan(reproducibility_fda, V:\MBDTeam\2026_Reproducibility_evo_v27)` → 승인 → `score_run`)까지 가능하다. 2~4(새 모델 판정)는 "판정 실행 도구 필요"라고 답한다.

---

## 7. 이 절차를 실제로 돌리려면 필요한 것 (운영자용)

| 항목 | 내용 | 비고 |
|---|---|---|
| git 도구 | **완료(2026-12-17)** — 허용 5개 저장소 bare clone, push 없음, `C:\agent\work\repos` | 토큰: 저장소별 DPAPI 암호문 `secrets\git_creds.json` (`set_git_creds.ps1`) · 서버 인증서 지문 고정(불일치 시 실행 거부) |
| 채점 도구 | **완료(2026-12-22)** — `score_plan`/`score_run`/`score_result`/`score_jobs`. 출력은 `C:\agent\work\jobs\<id>\` 에만, 승인(다음 메시지) 강제, 동시 1건 | 채점 venv `C:\agent\venv_score`(pandas 2.2.3) |
| 판정 실행 도구 | 수집·판정 스크립트 비동기 실행 | 미구현 |
| Python 환경 | 3.0 판정: Python 3.10 + PyTorch(GPU, fp16) · 2.5 판정: Python 3.8 + TF 2.3(CPU) · 평가: drastUtils 의존성 | agent 용 venv 와 분리 |
| GPU | LLM(Qwen3.8-27B)이 24GB 중 ~17GB 사용 → 3.0 판정은 CPU 로 돌리거나 LLM 을 잠시 내린다 | |
| 2.5 images.db 키 | 이미지 추출용 | `secrets\` 에만, 출력 금지 |

추가 순서 권고: ① git 도구(읽기) → ② 평가만 실행(이미 판정된 결과로 채점) → ③ 3.0 판정 → ④ 2.5 판정.

---

## 8. 관련 문서 (지식 검색으로 찾을 수 있음)

- 용어: `claudeCode/GLOSSARY.md` (VME·ME·EA·CA·PASS·same_mic·dynamic)
- drastUtils README (수집·평가 정본 설명)
- 팀 지식서버(`team_search`): 인계(handoff)·장비 커밋 비교 기록
