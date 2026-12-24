#!/usr/bin/env python3
"""Human MIC labeling server.

safetensors 이미지(농도 x Time 그리드)를 브라우저로 보여주고,
sample_id / antimicrobial 별 휴먼 MIC를 라디오로 입력받아 CSV로 저장한다.

의존성: 표준 라이브러리 + pandas + numpy + PIL + safetensors (Flask 불필요)
실행:  python3 app.py  ->  http://localhost:5057
"""

import csv
import gzip
import json
import os
import queue
import re
import shutil
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd
from PIL import Image
from safetensors import safe_open

# ----------------------------------------------------------------------------
# 설정
# ----------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
# 캐시(약 64GB)는 /208_data 가 아니라 홈 볼륨에 둔다. 환경변수 CACHE_ROOT 로 변경 가능.
#
# /208_data(sdb) 는 여러 사람이 함께 쓰는 회전식 어레이라 남의 작업이 몰리면 %util 이 99% 까지
# 올라간다. 샘플 하나가 셀 PNG 49~70개, 즉 랜덤 읽기 49~70회라 이때 직격탄을 맞는다.
# 실측(무작위 12샘플 콜드 읽기):
#     /208_data (sdb) : 중앙값 132ms, 최악 1252ms
#     홈 볼륨  (sda) : 중앙값  12ms, 최악   15ms
# 평균보다 꼬리가 중요하다 — "가끔 답답한" 증상의 정체가 저 1252ms 였다.
CACHE_ROOT = os.environ.get("CACHE_ROOT", "/home/kptae/human_labeling_cache")
CELLS_DIR = os.path.join(CACHE_ROOT, "cells")
CACHE_DIR = os.path.join(CACHE_ROOT, "bugmap")
INDEX_HTML = os.path.join(HERE, "index.html")
PORT = int(os.environ.get("PORT", "5058"))

# 셀 이미지 URL 에는 ?v=<.done mtime> 캐시버스터가 붙으므로(ensure_cells 참고) 오래 캐시해도
# 안전하다. 매일 쓰는 도구라 하루(86400)마다 전부 다시 받는 건 낭비다.
IMG_CACHE_CONTROL = "public, max-age=31536000, immutable"

# 라벨 대상 데이터. label 이 사이드바 최상위 폴더 이름이 된다.
# organism_group / microbial_id 는 allinfo 에서 merge 해 온다 (parquet 에 있어도 allinfo 를 따른다).
SOURCES = [
    {
        "id": "fda_clinical",
        "enabled": False,   # ★3.0 — 지금은 감춤(SHOW_30=1 로 되살린다)
        "label": "FDA_Clinical",
        "parquet": "/home/kptae/data/allinfo/new_fda2023/"
        "fda_clinical_MEV_truncation_20260522_exceptGF,JinhaTE_df.parquet",
        "allinfo": "/home/kptae/data/allinfo/new_fda2023/"
        "202510_FDA_Clinical_USA_allInfo_MEV_truncation_260401.csv",
    },
    {
        "id": "reproducibility",
        "enabled": False,   # ★3.0 — 지금은 감춤(SHOW_30=1 로 되살린다)
        "label": "Reproducibility",
        "parquet": "/home/kptae/data/allinfo/analytical/"
        "FDA_Analytical_reproducibility_exceptGN26_df_260624.parquet",
        "allinfo": "/home/kptae/data/allinfo/analytical/"
        "FDA_Analytical_reproducibility_MEVtruncation_allInfo_260416.csv",
    },
    {
        # ★2.5(d170) — 3.0 세 소스와 입력 형식이 다르다.
        #   3.0 = 패널당 safetensors 한 덩어리 / 2.5 = 웰마다 PNG 7장.
        #   그래서 loader 를 나누고, allinfo merge 도 하지 않는다(d170 CSV 에 균종·bmd 가 이미 있다).
        "id": "d25",
        "label": "dRAST2.5_d170",
        "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/d170_label_source.parquet",
        "allinfo": None,
    },
    {
        # ★2.5 재현성(IVDR) — d25 와 같은 png25 로더. 같은 서버에서 사이드바 최상위로 전환된다.
        #   ⚠bmd 정답이 없다(반복 일치도를 보는 시험이라 BMD 를 안 낸다).
        #     `bmd_mic` 칸에는 **운영 판정(drast_mic)** 을 참고값으로 넣고
        #     `bmd_mic_order` 는 None 이라 눈금에 정답 표시가 뜨지 않는다.
        "id": "d25_repro",
        "label": "dRAST2.5_재현성",
        "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/repro25_label_source.parquet",
        "allinfo": None,
    },
    {
        # ★2.5 정확도(S26 Accuracy) — 임상·재현성과 나란한 3번째 축.
        #   ⚠재현성과 달리 **bmd_mic 가 있다** → 정답 눈금을 표시한다(결측 30% · CAZC/CTXC 전건).
        #   ⚠`drast_gng` 인코딩이 R/S(=성장/비성장) · breakpoint 는 CLSI 2025 로
        #     dataset_170 과 버전이 다를 수 있다 · 균종 39% 가 Acinetobacter 계열.
        "id": "d25_accuracy",
        "label": "dRAST2.5_정확도",
        "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/accuracy25_label_source.parquet",
        "allinfo": None,
    },
    {
        # ★CS 이슈(2026-11-27 사용자 "위 5개 label system에서 볼 수 있게") — dRAST_2.5_CS_ISSUE_2025 BMD 패널 202.
        #   생성 = 2.5 newmodel/build_label_source_cs25.py · bmd = renew bmd_mic(정답 눈금 표시).
        #   배지: 운영 = 장비 report.csv(웰 = allinfo drast_gng, R=성장) · v2026.11.25 = 신규 장비 모델.
        "id": "d25_cs_issue",
        "label": "dRAST2.5_CS이슈",
        "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/cs_issue25_label_source.parquet",
        "allinfo": None,
    },
    {
        # ★PA403 학습셋(2026-10-23 사용자 지시 "pa403 학습셋도 label system 에 올리자").
        #   왜 — PA403 Train 은 bmd 라벨과 이미지 성장이 **14.76%** 어긋난다(d170 EN 6.52%의 2.3배).
        #     그 잡음을 `cdn_full__pa403` 이 확신까지 포함해 배웠고(과신 +0.105 ·
        #     AUROC(conf→정답) 0.590), 임상에서는 거짓NG 로 순 +80 패널을 **벌고** 있다.
        #     충돌 웰을 사람이 찍어야 (a)모델 잘못 (b)라벨 문제 가 갈린다.
        #   ⚠`concentration` 이 **실제 농도값**이다(d170 의 rank 아님).
        "id": "d25_pa403",
        "label": "dRAST2.5_PA403학습셋",
        "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/pa403_label_source.parquet",
        "allinfo": None,
    },
    # ★FDA analytical 6셋 — 2.5 (2026-10-07 사용자 지시 "이 데이터셋들도 레이블 시스템에 넣어줘").
    #   d25 와 같은 `png25` 로더. 같은 서버에서 사이드바 최상위로 전환된다.
    #   ★2026-12-10 정정 — 실제 BMD 가 생겼다(qnt_algorithm/docs/2.5_*_linelist*_ALL_bmd.csv).
    #     예전엔 'BMD 없음' 전제로 `bmd_mic` 칸에 운영/장비 MIC 를 참고값으로 넣었는데 이는 BMD 칸에
    #     BMD 가 아닌 값이 보이는 **버그**였다. 지금은 an_*·an11_* 11개 소스 모두
    #     bmd_mic = 실제 BMD + bmd_mic_order(눈금 정답 표시), BMD 없는 패널은 빈칸.
    #     갱신 = drast_25_lrcn `python -m newmodel.map_analytical_bmd25 label`(행·idx 불변, 백업 .bak_<시각>).
    #     ⚠빌더로 소스를 재생성하면 옛 값이 돌아오므로 재생성 뒤 반드시 다시 돌린다.
    #   ★BCBE 2종도 포함(2026-10-07 지시) — **평가는 대기**(bmd 부재)지만 라벨링은 가능하다.
    #     bmd 가 없는 셋이야말로 사람 판독이 유일한 기준이 된다.
    #   ★문제 검체 참고(우리만 실패 기준): Q237(K.pneumoniae)·Q127(E.coli)·Q185/Q182(S.aureus).
    {
        "id": "d25_an_s26_intf", "label": "dRAST2.5_an_S26간섭물질", "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/an_s26_intf_label_source.parquet",
        "allinfo": None,
    },
    {
        "id": "d25_an_e27_intf", "label": "dRAST2.5_an_E27간섭물질", "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/an_e27_intf_label_source.parquet",
        "allinfo": None,
    },
    {
        "id": "d25_an_s27_intf", "label": "dRAST2.5_an_S27간섭물질GP", "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/an_s27_intf_label_source.parquet",
        "allinfo": None,
    },
    {
        "id": "d25_an_gn_s26_stab", "label": "dRAST2.5_an_GN_S26안정성", "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/an_gn_s26_stab_label_source.parquet",
        "allinfo": None,
    },
    {
        "id": "d25_an_gn_e27_stab", "label": "dRAST2.5_an_GN_E27안정성", "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/an_gn_e27_stab_label_source.parquet",
        "allinfo": None,
    },
    {
        "id": "d25_an_gp_s27_stab", "label": "dRAST2.5_an_GP_S27안정성", "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/an_gp_s27_stab_label_source.parquet",
        "allinfo": None,
    },
    {
        "id": "d25_an_s26_bcbe", "label": "dRAST2.5_an_S26혈액배양병", "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/an_s26_bcbe_label_source.parquet",
        "allinfo": None,
    },
    {
        "id": "d25_an_e27_bcbe", "label": "dRAST2.5_an_E27혈액배양병", "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/an_e27_bcbe_label_source.parquet",
        "allinfo": None,
    },
    # ★2026-11 analytical 차수(2026-11-30 사용자 "신규 데이타도 label 시스템에 추가해줘") — 연구별 1개 데이터셋.
    #   생성 = 2.5 newmodel/build_label_source_an1130_25.py · project_id = 202611_<하위연구>
    #   (간섭항생제·간섭물질·안정성·혈액배양병; Daily_QC 제외). bmd 없음 → bmd_mic = 장비 report MIC(참고, 정답 눈금 없음).
    #   배지: 운영 = 장비 report.csv · v2026.11.25 = 신규 장비 모델.
    {
        "id": "d25_an11_gp_s27", "label": "dRAST2.5_an11_GP_S27(11월)", "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/an11_gp_s27_label_source.parquet",
        "allinfo": None,
    },
    {
        "id": "d25_an11_gn_s26", "label": "dRAST2.5_an11_GN_S26(11월)", "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/an11_gn_s26_label_source.parquet",
        "allinfo": None,
    },
    {
        "id": "d25_an11_gn_e27", "label": "dRAST2.5_an11_GN_E27(11월)", "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/an11_gn_e27_label_source.parquet",
        "allinfo": None,
    },
    # ★2026 재현성 GP_S27(2026-12-02 사용자 "올려줘") — 324검체, project_id = 2026_Reproducibility_GP_S27.
    #   생성 = 2.5 newmodel/build_label_source_repro_gps27_25.py · 사진 = 장비 판정 위치(POS01/POS02).
    #   ★bmd_mic = **실제 BMD**(2026-12-22 수령 docs/bmd_S26_20261222.csv · GP_Reproducibility_S27_261222).
    #     갱신 = newmodel/patch_repro_gps27_bmd_label25.py. 8약제 3,276행(AMP·HLG 는 Staph 일부, BPR·CXS·CTR 은 표에 없어 빈칸).
    #     ⚠"재현성엔 BMD 가 없다" 는 12-21 까지의 전제다 — 더는 아니다.
    #   배지: 운영 = 장비 report · 신규 = v2026.11.25+LNZ t=-0.5.
    {
        "id": "d25_repro_gps27", "label": "dRAST2.5_재현성_GP_S27(2026)", "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/repro_gps27_label_source.parquet",
        "allinfo": None,
    },
    # ★맨 끝에 둔다 — idx 는 전체 소스 순번이라 중간에 넣으면 뒤 소스 idx 가 밀린다.
    # ★2026-08 원시험 간섭항생제 GN E27·S26(2026-12-14 사용자 "Q224-AE-1-E 로 검색이 안됨") — an11 은 11월 재시험 런만,
    #   an_* 은 간섭항생제가 없어 원시험 IA 81런×2(Q222~Q226)가 빠져 있었다.
    #   생성 = 2.5 newmodel/build_label_source_an08ia25.py · project_id = 202608_GN_<키트>_Interfering_Antibiotics
    #   bmd = 실제 BMD(analytical_bmd25) · 배지 = 배포본 v2026.11.25 장비 calls.
    {
        "id": "d25_an08ia_gn_e27", "label": "dRAST2.5_an08_GN_E27간섭항생제(8월)", "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/an08ia_gn_e27_label_source.parquet",
        "allinfo": None,
    },
    {
        "id": "d25_an08ia_gn_s26", "label": "dRAST2.5_an08_GN_S26간섭항생제(8월)", "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/an08ia_gn_s26_label_source.parquet",
        "allinfo": None,
    },
    # ★분석적 GP_S27 추가 수집 13런 (2026-12-24 사용자 "label system에도 올려줘") — IA 10런 · 안정성 3런(18H 조건 신규).
    #   생성 = 2.5 newmodel/append_label_source_an1224_25.py · project_id = 202612_<하위연구>
    #   ★**반드시 목록 맨 뒤**에 둔다: idx 는 소스 순서로 매겨지므로 중간에 끼우면 뒤 소스 idx 가 전부 밀려
    #     idx 로 걸어둔 딥링크가 어긋난다(11월 소스에 덧붙였을 때 재현성이 +110 밀리는 것을 실측해 되돌렸다).
    #   bmd_mic = 실제 BMD. 신규 런은 analytical_bmd25 에 sample_id_long 이 없어 **균주(strain_no)×약제** 로 매핑
    #     (Q087·Q227 은 약제별 고유 BMD 1개임을 확인). 6약제 60행, AMP·HLG·BPR·CTR·CXS 는 표에 없어 빈칸.
    #   평가 = newmodel/output/analytical1130_25/gp_s27_v1224all (8026 카탈로그 2026-12-24 묶음).
    #   ★CRO-0D 교체(2026-12-24 사용자 "unused는 평가에서 제외하는 것들이야"): 11월 소스의
    #     `Q227-CRO-AE-0D-1/2/3_202611271349`·`Q087-LY-1/2/3_202611101020` 은 그 뒤 NAS `unused/` 로 빠진
    #     **평가 제외 런**이다(라벨 소스에서는 idx 보존을 위해 지우지 않았다 — 보더라도 평가엔 안 쓴다).
    #     CRO-0D 현행 런은 여기 있는 `Q227-AE-CRO-0D-1/2_202611151458`·`-3_202611141653`(Decision Error 0).
    {
        "id": "d25_an1224_gp_s27", "label": "dRAST2.5_an1224_GP_S27추가(12월)", "loader": "png25",
        "parquet": "/home/kptae/data/allinfo/d25/an1224_gp_s27_label_source.parquet",
        "allinfo": None,
    },
    {
        "id": "sample_stability",
        "enabled": False,   # ★3.0 — 지금은 감춤(SHOW_30=1 로 되살린다)
        "label": "Sample_Stability",
        "parquet": "/home/kptae/data/allinfo/analytical/"
        "FDA_Analytical_sample_stability_df_260723_DelOutlier_with_BMD.parquet",
        "allinfo": "/home/kptae/data/allinfo/analytical/"
        "FDA_Analytical_sample_stability_allInfo_new_260723.csv",
    },
]

# ★어떤 소스를 띄울지. 기본은 2.5 만 — 지금 검토 대상이 2.5 d170 뿐이라
#   3.0 38,832건이 섞이면 트리가 묻힌다(2.5 는 599건). 데이터는 지우지 않고 감추기만 한다.
#   되살리기: SHOW_30=1 python app.py
SHOW_30 = os.environ.get("SHOW_30", "0").strip().lower() in ("1", "true", "yes", "y")
SOURCES = [s for s in SOURCES if s.get("enabled", True) or SHOW_30]


# BMD를 화면에 표시하지 않을 약제.
# bmd_mic_order가 임의값(0/14)으로만 채워져 있고 bmd_mic도 POS/NEG/ND 같은
# 스크리닝 판정이라 라디오 눈금과 대응되지 않는다. 참고할 수 없는 값이므로
# 아예 내보내지 않는다.
BMD_HIDDEN_DRUGS = {"CAZC", "CTXC", "HLG", "HLS", "CXS"}

# ★서브셋 — "이것만 보기" 로 거르는 이름표. subsets/<id>.csv 에
#   project_id,sample_id,antimicrobial 세 컬럼. 패널 단위이고 여러 개가 겹칠 수 있다.
#   파일을 넣기만 하면 자동으로 잡히므로, 새 검토 목록이 생기면 CSV 만 떨구면 된다.
SUBSET_DIR = os.path.join(HERE, "subsets")
SUBSET_LABELS = {
    # ────────── 재현성 GP_S27 GP10 판독 쟁점 (2026-12-22 사용자 "올려줘") ──────────
    #   생성 = 2.5 newmodel/build_repro_gp10_subsets25.py · 소스 dRAST2.5_재현성_GP_S27(2026)
    #   12 Staph 균주 중 GP10 만 무너진다(장비 전약제 ±1 일치율 88.9% vs 나머지 92.6~98.8%).
    #   LNZ 는 **사이트 3 만 전건 8·>8(=R)**, 사이트 1·2 는 1~4(=S). 공식 채점기도 장비 LNZ site3 93.8%.
    #   새 모델은 site3 을 4 로 끌어내려 R 10→3, LNZ FAIL→PASS. 어느 쪽이 맞는지는 사람 판독이 가른다.
    #   ⚠2026-12-22 BMD 수령 전 작성된 설명 — 지금 이 소스의 `bmd_mic` 는 **실제 BMD** 다(GP10 포함).
    #     독립 판독이 필요하면 `b` 로 꺼 두고 매길 것.
    "repro_gps27_gp10_lnz": "재현성 GP_S27 ★GP10 LNZ — 사이트3 만 R(8·>8), 1·2 는 S (48건 = GP10 24 + 대조 GP12 24)",
    "repro_gps27_gp10_lnzlev": "재현성 GP_S27 GP10 LNZ+LEV — 이 균주에서 함께 무너진 두 약제 (48건)",
    "repro_gps27_gp10_all": "재현성 GP_S27 GP10 전 약제 — 균주 자체가 까다로운지 확인용 (216건)",
    # ────────── 재현성 GP_S27 E. faecalis LNZ 상향 (2026-12-22 사용자 "이 건을 label system에서 볼 수 있게 해줘") ──────────
    #   생성 = 2.5 newmodel/build_repro_lnz_subsets25.py · 소스 dRAST2.5_재현성_GP_S27(2026)
    #   새 모델 gp_ent_ncdiff_ens4 가 장비 `2`(S) 를 `4`(I) 로 올린다. Enterococcus LNZ bp S≤2·R≥8 → `4`=I.
    #   ⚠재현성 기준값은 site×strain 최빈이라 전체가 올라가면 기준선도 올라간다
    #     (일치율 95.3→100.0 인데 MIC 4 이상 런은 34→94) → 채점으로는 안 잡힌다. 사람 판독이 가른다.
    #   ⚠2026-12-22 BMD 수령 전 작성된 설명 — 지금 `bmd_mic` 는 **실제 BMD** 다. 독립 판독하려면 `b` 로 끄고 매길 것.
    "repro_gps27_lnz_up": "재현성 GP_S27 ★E. faecalis LNZ 상향 — 장비 2(S) → 새 모델 4(I) (64건 · 4 웰이 진짜 자랐나)",
    "repro_gps27_lnz_sitesplit": "재현성 GP_S27 E. faecalis LNZ 사이트 간 기준값 불일치 균주 (144건 · GP13·16·18·19·20·22)",
    "repro_gps27_lnz_all": "재현성 GP_S27 E. faecalis LNZ 전체 (234건 · 맥락용)",
    # ────────── 재현성 GP_S27 접종량(t0) 대조 (2026-12-23 사용자 "label system으로 볼 수 있게 / 전체 control") ──────────
    #   생성 = 2.5 newmodel/build_repro_inoculum_subsets25.py · 소스 dRAST2.5_재현성_GP_S27(2026)
    #   사이트 3 의 약제웰 ngr6 가 높은 원인이 접종량인지 확인하는 용도(T103). 패널 화면에 control 4웰이 모두 보인다.
    #   t0 = 첫 프레임 control 면적·개체수 **대리지표**(CFU·McFarland 아님) → 눈으로 "균이 더 많은가"를 가린다.
    #   `bmd_mic` 는 실제 BMD(2026-12-22 수령).
    "repro_gps27_inoculum_pair": "재현성 GP_S27 ★접종량 대조쌍 — GP07 D2 반복2, 사이트2(개체 202) vs 사이트3(개체 634) (2건)",
    "repro_gps27_inoculum_extremes": "재현성 GP_S27 접종량 최저·최고 런 — 균주 22종 × 2 (44건 · t0 개체수 기준)",
    # ────────── GP 운영만 통과 셀 (2026-11-17 사용자 "운영만 통과하는 셀에 대해서 운영만 맞히는 것") ──────────
    #   생성 = 2.5 newmodel/build_gp_oponly_subsets25.py · 축 = 배포재현 수정 조립(daxfix) Test · 소스 dRAST2.5_d170
    #   셀 = 운영 LRCN(배포 가중치 재추론 6h) PASS 인데 LRCN 재학습(fix·cl·clwv) 시드 ≥3/4 FAIL
    #   패널 = 그 셀에서 운영은 맞고(EA·VME·ME 없음) 재학습은 시드 ≥3/4 가 틀린 것. ★대부분 n 3~5 셀이다
    "gp_oponly_panels": "운영비교 GP ★운영만 맞힌 패널 — LRCN 재학습은 틀림 (17건 · Staph)",
    "gp_oponly_cells": "운영비교 GP 운영만 통과 셀 전체 패널 (135건 · 맥락용)",
    "gp_tpnc_me_up_ent": "운영비교 Ent ★tpnc만 ME(운영은 정상) — cl·fix 시드 ≥1/4 (26건 · LEV·LNZ 경계 다수)",
    "gp_cdncl_worse_sta": "운영비교 Staph ★cdn cl 열세 — 운영 정답·cdn cl 시드 ≥3/4 오류 (32건 · LNZ 14·TEI 7)",
    # ────────── Staph DAP·LEV 학습셋 차이 (2026-11-23 사용자 "lev, dap 차이 나는 것을 검토할 수 있도록") ──────────
    #   생성 = 2.5 newmodel/build_gp_daplev_subsets25.py · baseline(allnbcl) vs 배포재현(deployaxfixcl) ncctl 4시드 앙상블+g2n
    #   패널 = 두 앙상블 MIC 가 다른 Staph DAP·LEV. 근거 열: ref(안정성·간섭=무보관/무첨가 기준 MIC · 임상=bmd)·mic_base·mic_dxc·정답쪽
    "gp_daplev_stab": "운영비교 Staph DAP·LEV ★학습셋 차이 — 안정성 (17건 · 배포재현만 맞음 10) [소스 an_GP_S27안정성]",
    "gp_daplev_intf": "운영비교 Staph DAP·LEV 학습셋 차이 — 간섭물질 (18건 · baseline만 맞음 3) [소스 an_S27간섭물질GP]",
    "gp_daplev_clin": "운영비교 Staph DAP·LEV 학습셋 차이 — 임상 d170 전체·학습 포함·NotUsed 제외 (75건 · 배포재현만 10 · baseline만 9 · 둘다틀림 13) [소스 d170]",
    # ────────── GP baseline 일관성 실패 DAP·LEV + 기준 검체 (2026-11-23 사용자 "일관성 비교하는 것과 함께 볼 수 있게") ──────────
    #   생성 = 2.5 newmodel/build_gp_consistency_subsets25.py · 정본 analytical 평가(기준 = 같은 균주 기준 검체의 모델 MIC 중앙값, bmd 아님)
    #   패널 = baseline 앙상블 EA 실패(보관/간섭 검체) + 같은 균주×약제 기준 검체(Q087-1 · Q087-AE-1) — sample_id 순으로 나란히 뜬다
    #   배지 = 이 두 소스의 모델 배지는 'GP baseline 앙상블' 판정이다
    "gp_cons_stab_daplev": "운영비교 GP baseline ★일관성 실패 DAP·LEV + 기준 검체 — 안정성 (실패 17 · 기준 12 · Staph Q185 집중) [소스 an_GP_S27안정성]",
    "gp_cons_intf_daplev": "운영비교 GP baseline 일관성 실패 DAP·LEV + 기준 검체 — 간섭물질 (실패 1 · 기준 3) [소스 an_S27간섭물질GP]",
    # ★2026-11-19 allnb(원본 Train+Test 학습 → d170 학습외) 상위 3구조 allnbcl 12판 중 ≥3판 반복 VME
    #   생성 = newmodel/data/gp_allnb_vme25.csv · 유형 = 운영도VME / 구조만VME
    "gp_allnb_vme": "allnb GP ★구조 반복 VME — 상위3구조 12판 중 ≥3 (49건 · Staph 42[운영도 29] · Ent 7[운영도 6])",
    # ★2026-11-19 사용자 "구조만 사람기준으로 틀리는 것 (vme, me) 필터로" — 4시드 앙상블(Staph cdn·ncctl·tpnc)이 사람 판독 기준 VME/ME,
    #   운영(LRCN 6h 또는 후처리) 중 하나는 맞힘. 생성 = drast_25_lrcn/newmodel/data/gp_struct_only_err_human25.csv
    "gp_struct_only_err": "GP ★구조만 틀림(사람 판독 기준) — 앙상블 VME 8 · ME 4 (Staph 12 · Ent 0)",
    # ────────── d170 PA bmd 의심 (2026-10-28 사용자 지시 "f170에서 bmd와 차이나는 것 라벨") ──────────
    #   생성 = 2.5 newmodel/build_pa403_trusted25.py --dataset d170pa (기준 D · 정밀도 0.990)
    #   기준 D = (모델 그룹중앙값 ↔ bmd 거리 >= 3칸) AND (|trpa − smx| <= 1칸)
    #   ★근거를 둘로 나눈다 — `trpa`(train_d170_enpa)는 **d170 PA Train 46검체를 학습에 썼다**.
    #     그 33건은 자기가 본 것을 심판하는 셈이라 약하다. `strong` 30건부터 보는 것이 맞다.
    "d170pa_susp_strong": "d170 PA ★★bmd 의심 — 계통 독립 (30건 · 최우선)",
    "d170pa_susp_weak": "d170 PA bmd 의심 — trpa 자기심판 (33건 · 근거 약함)",
    "d170pa_susp_all": "d170 PA bmd 의심 전체 (63건)",
    # ────────── gap2 우선순위 (2026-10-23 "label 이 꼭 필요한 것 필터") ──────────
    #   생성 = 2.5 newmodel/build_gap2_priority25.py · Train 한정(Test 는 평가셋 오염).
    #   합의는 **PA403 을 본 적 없는 16모델**(기존 enpa 8 + same_mic_extend 8).
    #   ★P1 이 최우선 — 모델이 한목소리인데 bmd 만 다르다 = imgcons 전제를 **직접 검증**한다.
    #     사람이 모델 편이면 라벨 정화(arm b/c)가 옳고, bmd 편이면 설계 전제가 틀린 것이다.
    "pa403_gap2_p1": "gap2 ★★P1 모델 만장일치 ≠ bmd (103건 · 최우선)",
    "pa403_gap2_p2": "gap2 ★P2 모델도 갈림 (258건 · 사람만 답 가능)",
    "pa403_gap2_p3": "gap2 ★P3 bmd=R 인데 합의는 S 방향 (15건 · VME 위험)",
    # ────────── PA403 학습셋 라벨 검토 (2026-10-23) ──────────
    #   생성 = 2.5 저장소 newmodel/build_pa403_subsets25.py · 소스 `dRAST2.5_PA403학습셋` 전용.
    #   성장 판정은 **셀별 정본 임계값**(dRAST_Thresholds_25.db) · 이미지 MIC 는 정본 mic_official.
    #   ★`gap2` 가 최우선 — bmd 와 이미지가 2단계 이상 벌어진 패널이고, 임상 `gap<2` 축에서
    #     빼는 집단과 같다. 여기서 사람 MIC 가 어느 쪽 손을 들어주는지가 핵심 증거다.
    "pa403_gap2": "PA403 ★★bmd↔이미지 2단계 이상 괴리 (615건 · 최우선)",
    "pa403_gap1": "PA403 bmd↔이미지 1단계 차이 (2,551건)",
    "pa403_conflict": "PA403 ★웰 충돌(자람↔라벨NG 등) 있는 패널 (1,091건)",
    "pa403_train": "PA403 Train 전체 (5,039건)",
    # ────────── PA accuracy 3축 (2026-10-23 사용자 지시 "라벨 시스템에 만들어") ──────────
    #   생성 = newmodel/build_acc_pa_subsets25.py · 소스 `dRAST2.5_정확도` 전용.
    #   분모 = **공통 분모**(운영이 수치 MIC 를 낸 행) · PA 한정 9약제 × 14검체 = 126.
    #   ★셀 n=14 라 **검체 1~2개로 PASS/FAIL 이 갈린다** — EA 85.71%=2건 틀림, 92.86%=1건 틀림.
    #     accuracy 운영 8/9 · baseline 8/9 · cdn_full__pa403 7/9 의 차이가 여기서 난다.
    #   ★`라벨 의심`/`모델 잘못` 은 쟁점 웰(예측 MIC~bmd MIC)이 실제로 자랐는지로 가른다.
    #     근거는 장비 rule(threshold_gng)과 control 대비 성장률뿐 — **모델 출력은 쓰지 않는다**.
    "acc_pa_all": "PA accuracy 공통분모 전체 (126건)",
    "acc_pa_new_fail": "PA accuracy ★cdn_full__pa403 만 EA 실패 (7건 · 기존은 맞힘)",
    "acc_pa_label_susp": "PA accuracy ★라벨 의심 — 쟁점 웰 전부 미성장 (33건)",
    "acc_pa_model_wrong": "PA accuracy 모델 잘못 — 쟁점 웰 전부 성장 (23건)",
    "acc_pa_all_fail": "PA accuracy 3축 전부 EA 실패 (2건 · 모델 아닌 쪽)",
    # ── 2026-11-02 사용자 지시 "7.9% 에 해당하는 것을 label" ──
    #   모델 합의(trpa full 8 + smx 8 = 16모델 MIC 중앙값) ↔ bmd 거리 ≥3칸. PA 127패널 중 10.
    #   `_strong` = 두 계통 차 ≤1칸(기준 D 충족) — 독립 두 계통이 같은 쪽이라 라벨 의심이 더 강하다.
    "acc_pa_dist3": "PA accuracy ★모델합의↔bmd 3칸 이상 (10건 · 127의 7.9%)",
    "acc_pa_dist3_strong": "PA accuracy ★3칸 이상 + 두 계통 일치(기준 D) (4건)",
    # ── 2026-11-02 사용자 지시 "운영장비와 우리모델이 차이가 나는 것 label" ──
    #   d170 PA · 운영 장비 drast_mic ↔ ba(B축 bmd 라벨, PA403 400검체 학습, 4시드 MIC 최빈) EA 불일치.
    #   장비 MIC 있는 1,018패널 중 105(10.3%). ★105 중 97 은 모델 차이(장비 LRCN 6h ↔ ba)이고
    #   후처리 차이는 2 뿐이다(PA 는 dynamic 없음 · 후처리가 MIC 를 바꾼 패널 6).
    #   누가 bmd 와 맞는지로 쪼갠다 — bmd 는 판정이 아니라 참고다.
    "d170pa_devba_all": "d170 PA ★운영장비↔ba 불일치 전체 (105건)",
    "d170pa_devba_todo": "d170 PA 운영장비↔ba 불일치 · 미판독만 (96건)",
    "d170pa_devba_devwin": "d170 PA 운영장비↔ba 불일치 · 장비만 bmd 일치 (84건)",
    "d170pa_devba_bawin": "d170 PA 운영장비↔ba 불일치 · ba만 bmd 일치 (7건)",
    "d170pa_devba_bothfail": "d170 PA 운영장비↔ba 불일치 · 둘 다 bmd 불일치 (3건)",
    # ── 2026-11-02 사용자 지시 "운영원본이 우연히 mic 를 맞힌 비율" → 사람 판독으로 가르기 ──
    #   장비(배포 PA_6h 가중치 · 후처리 전) 웰 판정 중 **이미지 성장 규칙**(정본 셀별 임계값,
    #   growth_rate >= threshold)과 어긋난 웰을 바로잡으면 EA 가 바뀌는 패널.
    #   판독 목적: 장비의 이탈이 '맞는 판독'(bmd 판독 방식)인지 '라벨 흉내'인지 가른다.
    #   ⚠규칙 자체가 정답은 아니다 — 쟁점 웰(대개 거짓 NG: 규칙상 자랐는데 NG)을 직접 보라.
    "d170pa_devluck": "d170 PA ★장비가 이미지규칙과 어긋난 웰 덕에 맞힌 패널 (98건)",
    "d170pa_devluck8": "d170 PA 장비 오류덕 맞힘 · 공통 8약제만 (82건)",
    "d170pa_devunluck": "d170 PA 장비가 이미지규칙과 어긋난 웰 때문에 틀린 패널 (31건)",
    # ── 2026-11-09 사용자 지시 "라벨링 도구에 올려줘" — PA 변형 bmd 오류의 사람 판독 ──
    #   생성 = 2.5 newmodel/build_v6_err_subsets25.py · V6·V5·V6 단일(bv6)·장비 × 8시드가 d170 PA
    #   (8약제 · 의심라벨 제외)에서 낸 bmd 기준 VME·ME 패널. todo = 사람 판독 없음. CSV 는 hits(그 오류를 낸
    #   변형×시드 수) 내림차순 — 위에서부터 본다. 판독 목적: bmd VME 가 실제 VME 인지(라벨 문제인지) 가른다.
    "d170pa_v6err_vme_todo": "d170 PA ★★PA 변형 bmd VME · 미판독 (14건 · 최우선)",
    "d170pa_v6err_me_todo": "d170 PA PA 변형 bmd ME · 미판독 (36건)",
    "d170pa_v6err_all": "d170 PA PA 변형 bmd VME·ME 전체 (91건 · 판독 포함)",
    # ── 2026-11-09 사용자 지시 "올려줘" — bmd **없는** d170 PA 에서 운영 장비 ↔ bv6 s101 SIR 이 갈린 패널 ──
    #   생성 = 2.5 newmodel/build_nobmd_sir_pa25.py (+ compare/nobmd_sir_pa25_growth.csv 성장곡선 판정).
    #   S↔R 19 은 전부 장비 S · bv6 R(KUMC_2025 6검체 + ISRAEL 917706322A) · CAZ·CPM·PTZ·AZT·IP.
    #   성장곡선(이미지 규칙)은 17/19 가 bv6 편 — control 만큼 자란 웰을 장비 LRCN 이 NG 로 읽었다.
    #   ★판독 목적: β-lactam filament(길어지기만 하고 분열 안 함)를 '성장' 으로 볼지 — 면적 규칙은 못 가른다.
    "d170pa_nobmd_sr": "d170 PA ★★bmd 없음 · 장비 S ↔ bv6 R (19건 · 최우선)",
    "d170pa_nobmd_minor": "d170 PA bmd 없음 · 장비 ↔ bv6 minor(S↔I·I↔R) (44건)",
    # ────────── PTZ 4h 사례 (2026-09-29 사용자 지시 "4시간에 운영이 더 잘 맞힌 PTZ 필터") ──────────
    #   생성 = newmodel/build_ptz_subsets25.py · PTZ 정답 R 42패널 대상
    #   ★PTZ 는 우리 dynamic 의 VME 열위가 가장 몰린 약제이고(운영 7 → 우리 10),
    #     정지를 늦춰도 줄지 않는다(고정 6h 도 10) = 조기판정이 아니라 판정기 문제다.
    #   ⚠`our_better` 는 **0건**이다 — 이 약제에서 우리가 운영을 이긴 사례가 하나도 없다.
    "ptz4h_op_better": "PTZ [고정4h 가정] 운영은 맞고 우리는 놓침 (8건 · 실제 출고 아님)",
    "ptz4h_our_better": "PTZ [고정4h 가정] 우리는 맞고 운영은 놓침 (0건)",
    #   ★출고 기준 실패 — dynamic 이 실제로 멈춘 시각의 판정이 VME 인 것.
    "ptz_dyn_vme": "PTZ ★실제 dynamic VME (10건 · 출고 기준)",
    #   ★가장 좁은 '우리만의 실패' — 운영은 맞혔는데 우리 dynamic 은 출고 시각에 VME.
    "ptz_dyn_vme_oponly": "PTZ ★★우리만 VME · 운영은 맞힘 (3건)",
    #   ★'우리가 실제로 놓친 6건'(사람 판독 = bmd 인 것) 중 **TE 표시된 5건**.
    #     TE 웰이 대부분 c0(최저 농도)이고, 우리 4h 가 그 웰을 NG 로 읽어 MIC 이 <=8 로 내려갔다.
    "ptz4h_te": "PTZ [고정4h 가정] TE 표시된 실패 (5건 · 대부분 c0)",
    # ────────── prev_ctl 끌림 사례 (2026-10-07 사용자 지시 "육안으로 확인해볼께") ──────────
    #   생성 = newmodel/build_prevctl_subsets25.py · `complex_full` 로 PTZ 277패널 추론 → 끌림 16건
    #   `prev_ctl` = head 의 `직전 농도` 슬롯을 control 로 치환한 **두 번째 추론**(재학습 없음).
    #   ★전체 정밀도 56%(9건 중 5건) · 재현율 100% · 역방향(G→NG) 0건.
    #     Δp(=p_정상−p_prevctl) >= 0.7 로 거르면 정밀도 80% 로 오르나 1건을 놓친다.
    #   ⚠`prev_ctl` **전면적용은 기각**됐다(VME↓ ME↑ · 예외 없이 한 방향). 여기 쓰는 것은
    #     판정기 교체가 아니라 **끌림 진단 신호**로서의 쓸모를 보는 것이다.
    "prevctl_ok": "prev_ctl ✅올바른 교정 — bmd 도 G 인데 NG 였고 풀렸다 (5건)",
    "prevctl_fp": "prev_ctl ★잘못 되살림 — bmd 는 NG 인데 G 로 바뀜 (4건 · 정밀도를 깎는 쪽)",
    "prevctl_missed": "prev_ctl ★임계로 놓침 — bmd 도 G 인데 Δp<0.7 (1건)",
    "prevctl_held": "prev_ctl 올바르게 가림 — bmd 는 NG 이고 안 풀렸다 (7건)",
    "prevctl_all": "prev_ctl PTZ 끌림 전체 (16건)",
    # ────────── DAP 이미지↔MIC 불일치 (2026-10-23 사용자 지시 "dap는 human label이 필요해") ──────────
    #   생성 = drast_25_lrcn/newmodel/build_dap_label25.py · d170 GP 라우팅 DAP 150패널 대상
    #   ★왜 사람이 봐야 하나 — DAP 는 **규모로도 구조로도 안 움직인다**:
    #     9셀 중 8셀이 nR=0(전부 감수성)이고 실패 사유가 **전부 ME**(S→R 오판)이며,
    #     GP 합본 학습(4,284+1,833 → 6,117패널, 1.4배)으로 **살림 0 · 깨뜨림 0**.
    #     3구조(ncpos·tpool·tpnc) 모두 9개 Staph 종에서 단독과 동일하게 FAIL.
    #   ★상수 벤치에서도 DAP 만 유독 나쁘다 — 상수 EA 100.0 vs 모델 90.2(Δ −9.7, 11셀 중 7셀 패).
    #   실측 불일치: |희석단계 차| >= 2 가 **28/150건(18.7%)** · ME 18건 중 **14건이 2단계 이상**
    #     `bmd 0.5 → pred 2` 7건 · `bmd 0.5 → pred >=8` 4건 — 바닥 칸인데 모델은 2~8 로 읽는다.
    #   → 사람 판독이 **모델이 맞고 bmd 가 틀린 것(라벨 천장)인지** 가른다.
    "dap_me": "DAP ★ME 판정 — S를 R로 오판 (18패널 · 운영 안전성 직결)",
    "dap_gap2": "DAP 이미지↔MIC 2희석 이상 차 — ME 아님 (14패널 · 라벨 천장 추정)",
    "dap_all": "DAP 사람 판독 대상 전체 (32패널)",
    # ── ★ME 중심 육안 필터 (2026-10-07 사용자 지시 "me가 늘어난 것은 육안 판정이 필요함") ──
    #   생성 = newmodel/build_prevctl_me_subsets25.py · `complex_full` **전 약제** 정상 vs prev_ctl 비교.
    #   bmd 기준 순효과 = ME +26 / VME −8. 그런데 ★**bmd 가 이 구간에서 사람 판독과 15.2% 만 일치**한다
    #     → 사람 판독 46건 재채점: prev_ctl 60.9% · 기존 28.3%[[prevctl-scoring-basis-25]].
    #   ME_new 8건 중 **5건은 prev_ctl 이 사람과 일치**(= 가짜 ME). 남은 18건이 비율을 확정한다.
    #   ⚠`prev_ctl` 은 **단방향**(MIC 를 올리기만 함) — 판정이 S→R 로만 움직인다.
    #     그래서 "ME 가 늘었다"는 말은 "bmd 가 S 라고 한 웰을 모델이 R 로 봤다"는 뜻일 뿐,
    #     **이미지가 어느 쪽인지는 눈으로 봐야** 안다. 이 서브셋의 목적이 정확히 그것이다.
    #   ★판정 기준: 농도축을 낮은 쪽부터 읽어 **성장한 최고 농도의 다음**이 MIC 다.
    "prevctl_me_new": "★prev_ctl ME 새로 생김 — 최우선 육안 (26건 · bmd S → prev_ctl R)",
    "prevctl_me_new_MP": "  └ ME 새로 생김 · MP (5건)",
    "prevctl_me_new_IP": "  └ ME 새로 생김 · IP (5건)",
    "prevctl_me_new_PTZ": "  └ ME 새로 생김 · PTZ (4건 · 사람 판독 4/4 prev_ctl 승)",
    "prevctl_me_new_AZT": "  └ ME 새로 생김 · AZT (4건)",
    "prevctl_me_new_CIP": "  └ ME 새로 생김 · CIP (3건)",
    "prevctl_me_new_CAZ": "  └ ME 새로 생김 · CAZ (3건)",
    "prevctl_vme_fix": "prev_ctl ✅VME 해소 — 얻는 쪽 (8건 · 사람 판독 7/7 prev_ctl 승)",
    "prevctl_me_fix": "prev_ctl ME 해소 (0건)",
    "prevctl_vme_new": "prev_ctl ★VME 새로 생김 — 잃는 쪽 (0건)",
    "prevctl_sir_diff": "prev_ctl SIR 이 바뀐 패널 전체 (51건)",
    "prevctl_mic_diff": "prev_ctl MIC 만 바뀜 · SIR 동일 (60건)",
    # ── complex(base) vs noconcent_diff 갈린 패널 (2026-10-12 사용자 지시 "다르게 판정한 것들
    #    분석 리포트 + labeling 링크 + 필터") ──
    #   생성 = newmodel/build_cmp_ncdiff_base25.py · EN 시점별 dynamic(c4=.980 c5=.940) · 4시드.
    #   ★시드 일관성으로 먼저 거른다 — 4시드 중 **3회 이상** 갈린 것만 구조 차이(68건)이고
    #     1~2회(204건)는 시드 잡음이다[[ab-seed-noise-dominates]]. 섞어 보면 규모를 4배 부풀린다.
    #   ⚠bmd 승패로 결론내지 말 것 — 끌림 구간 bmd 는 사람 판독과 15% 만 맞는다
    #     [[prevctl-scoring-basis-25]]. 그래서 `both_wrong` 과 `cre` 를 육안 1순위로 뽑았다.
    "cmpncd_struct_diff": "★complex vs ncdiff 구조 차이 — SIR 3/4 이상 갈림 (68건)",
    # ★LEV confidence threshold 0.7 (dynamic 기준) 로 **나빠진** 패널 — 적용 여부 판단용.
    #   `lev_dyn_changed.csv` 의 나빠짐=True 고유 패널 8건. 사람 판독으로 bmd 오류인지 가린다.
    "lev_thr07_worse": "★LEV thr 0.7 적용 손실 — dynamic 기준 (8건)",
    # ★accuracy(IVDR) 에서 LEV 가 떨어지는 원인 패널(2026-10-13).
    #   dynamic 5.0h 정렬 기준 ncdiff·ncctl 둘 다 LEV bias −33~−41 로 FAIL 한다.
    #   아래는 **평균 1칸 이상 과소예측**한 패널 — 2구조 × 4시드 **전원 일치**(n=8)라
    #   시드 잡음이 아니다. 최악은 K. oxytoca 6칸. bias 를 만드는 주범이다.
    "acc_lev_under": "★accuracy LEV 과소예측 — 1칸 이상·전시드 일치 (14건)",
    # ★accuracy bias 기여 패널 — **정본 ivdr_accuracy25.attach_orders** 로 MIC order 를 붙여
    #   bias 정의가 보는 조건으로 뽑았다: bmd_cat>0(최저칸 아님) AND diff<0(아래로 틀림).
    #   ⚠raw MIC 를 log2 로 비교하면 안 된다 — CTX `bmd <=0.016 → 모델 <=1` 처럼
    #     **측정 범위가 다른 것**을 "6칸 과대예측"으로 세게 된다(초판 오류, 2026-10-13).
    #   재현 검증: 이 정의로 계산한 bias 가 리포트 값과 일치한다
    #     (CTX −37.8/−38 · LEV −33.6/−33 · PTZ −30.2/−29 · TOB −37.1/−35).
    #   ★4시드 중 3개 이상 일관된 것만 — 시드 잡음 제외.
    "acc_ctx_bias": "★accuracy CTX bias 기여 — 과소예측 (12건)",
    "acc_lev_bias": "★accuracy LEV bias 기여 — 과소예측 (15건)",
    "acc_ptz_bias": "★accuracy PTZ bias 기여 — 과소예측 (14건)",
    "acc_tob_bias": "★accuracy TOB bias 기여 — 과소예측 (11건)",
    # ★trailing — "많이 자랐는데(last growth_rate>=0.20) bmd 는 NG" 인 웰을 가진 패널.
    #   전 신호가 무너지는 구간이다(우리 44.0% · 운영 lrcn 45.1% · 규칙 7.1%).
    #   규모 2.56% 가 라벨↔이미지 충돌 상한 3.27% 와 비슷해 **라벨 천장인지 모델 약점인지**
    #   사람 판독으로 가려야 한다. miss4 = 4시드 전원이 놓친 것(구조적).
    "trail_miss4": "★trailing 4시드 전원 놓침 — 자랐는데 bmd NG (166패널/229웰)",
    "trail_all": "trailing 전체 — 자랐는데 bmd NG (331패널/534웰)",
    "cmpncd_both_wrong": "★둘 다 틀림 — 육안 1순위(bmd 를 의심할 구간) (5건)",
    "cmpncd_cre": "★CRE 셀에서 갈림 — IP·MP·ETP (7건 · VME=격리 누락)",
    "cmpncd_ncdiff_win": "ncdiff 가 bmd 와 일치 (30건)",
    "cmpncd_base_win": "complex(base) 가 bmd 와 일치 (33건)",
    "cmpncd_seed_noise": "시드 잡음 — SIR 1~2/4 만 갈림 (204건 · 구조 차이 아님)",
    "cmpncd_PTZ": "  └ 구조 차이 · PTZ (6건)",
    "cmpncd_IP": "  └ 구조 차이 · IP (4건)",
    "cmpncd_MP": "  └ 구조 차이 · MP (2건)",
    "cmpncd_ETP": "  └ 구조 차이 · ETP (1건)",
    "cmpncd_CTX": "  └ 구조 차이 · CTX (1건)",
    "cmpncd_LEV": "  └ 구조 차이 · LEV (1건)",
    # ── 같은 비교를 **accuracy set(S26)** 에서 (2026-10-12 "다른거 accuracy set에 대해서도 해줘") ──
    #   생성 = newmodel/build_cmp_ncdiff_base_acc25.py · 시점별 dynamic · 4시드 · GN-fermentative 한정.
    #   ⚠**임상(d170) 판과 합산 금지** — 분모·검체·눈금이 다르다(accuracy 눈금은
    #     bmd_plates_compositions_for_25). 임상 판은 `cmpncd_*`.
    #   ★라벨 도구 사이드바에서 **소스를 'dRAST2.5 정확도' 로 바꿔야** 열린다[[labeling_3datasets_25]].
    "cmpncdacc_struct_diff": "★[acc] complex vs ncdiff 구조 차이 — SIR 3/4 이상 (19건)",
    "cmpncdacc_base_win": "[acc] complex(base) 가 bmd 와 일치 (11건)",
    "cmpncdacc_ncdiff_win": "[acc] ncdiff 가 bmd 와 일치 (8건)",
    "cmpncdacc_seed_noise": "[acc] 시드 잡음 — SIR 1~2/4 (62건 · 구조 차이 아님)",
    "cmpncdacc_PTZ": "  └ [acc] 구조 차이 · PTZ (5건)",
    "cmpncdacc_AMP": "  └ [acc] 구조 차이 · AMP (2건)",
    "cmpncdacc_AZT": "  └ [acc] 구조 차이 · AZT (2건)",
    "cmpncdacc_CPM": "  └ [acc] 구조 차이 · CPM (2건)",
    "cmpncdacc_CXT": "  └ [acc] 구조 차이 · CXT (2건)",
    "cmpncdacc_TOB": "  └ [acc] 구조 차이 · TOB (2건)",
    # ────────── STMask A/B 사례 (2026-09-28 사용자 지시 "사례로 확인할 수 있도록") ──────────
    #   생성 = newmodel/build_stmask_subsets25.py · 대조 cdn_full 4시드 vs +sm20P 4시드 · 공통 패널 5,816
    #   ★sm20P 는 VME 를 3.25 줄이고 ME 를 7 늘려 가중식에서 상쇄됐다(−39 vs +42).
    #     "오류를 줄인 게 아니라 옮겼다"를 눈으로 확인하는 용도다.
    #   ⚠견고(시드 75%↑)는 **각 1건뿐**이다 — 나머지는 시드 잡음이라는 뜻이고, 그 자체가 기각 근거다.
    #     `_any`(시드 1개↑)는 경향을 보려고 넓힌 것이라 잡음이 섞여 있다.
    "stm_sm20P_me_up": "STMask sm20P — ME 새로 생김(견고 1건)",
    "stm_sm20P_vme_down": "STMask sm20P — VME 사라짐(견고 1건)",
    "stm_sm20P_me_up_any": "STMask sm20P — ME 새로 생김(전체 21건·잡음 포함)",
    "stm_sm20P_vme_down_any": "STMask sm20P — VME 사라짐(전체 13건·잡음 포함)",
    # ────────── VME (임상 안전성 — 내성균을 놓치는 오류) ──────────
    #   2026-09-14 전면 재산출(newmodel/build_vme_subsets25.py). 셋을 고쳤다.
    #     ① 옛 목록은 dataset_170 **정정(9/11) 이전** 예측 산출이었다.
    #     ② 운영축을 `lrcn_gng`(커버리지 95.6%·옛 ref 탓 5,451패널로 묶임) →
    #        **`drast_mic`**(순차 판정의 끝·커버리지 100%)으로 교체.
    #     ③ 학습 sample 제외 **철회** — 운영축은 우리 학습셋을 모른다. 분모가 같아야 한다.
    #   분모 5,357 → 15,216패널 · 표적 3건 → 44건.
    #   (운영 drast_mic VME 109 · 우리 cdn_6h 135 · 공유 91 · 우리만 44 · 운영만 18)
    # ────────── PA(P. aeruginosa) accuracy — 우리 ncdiff__enpa 6h vs 운영 (2026-09-17) ──────────
    #   생성 = newmodel/build_pa_label25.py · 소스 `dRAST2.5_정확도` 전용 · 문제 = EA 실패 OR SIR 오류
    #   accuracy 점수 우리 9.3574 < 운영 11.0801(n 126) · 차이는 CXT·CAZ·CPM(약제당 14검체)
    "pa_acc_our_only": "PA ★★우리만 틀림 (운영✓) — 개선 표적",
    "pa_acc_our_vmeme": "PA 우리 VME·ME (중대 오류)",
    "pa_acc_both": "PA 둘 다 틀림 — 라벨·이미지 한계 의심",
    "pa_acc_op_only": "PA 운영만 틀림 (우리가 맞힘)",
    "pa_acc_mic_diff": "PA (참고) 우리 MIC ≠ 운영 MIC",
    "vme_unflagged": "VME ★★신호 미포착 — 최우선",
    # ★EN 축(2026-09-15 정정본) — ★우리 모델은 `drast_gng` 자리를 대체한다(사용자 확인).
    #   운영: lrcn_gng → svm_gng → additional rule → drast_gng → skip growth → drast_mic
    #   우리: 구조모델 gng ──────(이 자리)──→ dynamic 정지 → skip growth → MIC
    #   ⚠우리만 날것으로 놓고 운영 완성품과 비교하면 안 된다 — 오늘 이걸 바로잡자 결론이 뒤집혔다.
    #   올바른 축(EN 5,816패널 · R 1,172):
    #     운영 drast_mic   4.46h · VME 34(2.90%) · ME 38(0.99%)
    #     우리 dyn+skip    4.27h · VME 33(2.82%) · ME 41(1.07%)   ← 동급(우리가 1건 적고 0.19h 빠름)
    #   우리만 VME 9건 = PTZ 5 · GEN 2 · CPM 1 · AMP 1 (정지시각 6h 8건 · 4h 1건)
    "en_vme_ouronly": "EN ★★★우리만 VME (운영✓) — 최우선 표적",
    "en_vme_shared": "EN VME 공통 (운영도 냄)",
    "en_vme_oponly": "EN 운영만 VME (우리가 고침)",
    # ★ME — VME 를 맞추고 나면 남는 격차(우리 41 vs 운영 38, 분모 S 3,824).
    #   ⚠성격이 다르다: **운영은 ME 를 후처리로 잡는다**(op_dyn 79 → op_final 38, −41).
    #     우리 41 은 후처리 없이 낸 값이라 운영 **모델 단계(79)보다 이미 훨씬 낫다**.
    #     즉 3건 차이는 모델 격차가 아니라 후처리 유무일 수 있다.
    #   우리만 ME 20건 = AZT 5 · PTZ 4 · TS 3 · IP 2 · CAZ 2 · ETP 1
    #     균종 E. coli 8 · ★P. mirabilis 7(26검체뿐인데 과대) · 정지 6h 13 · 3h 5
    "en_me_ouronly": "EN ★★우리만 ME (운영✓)",
    "en_me_shared": "EN ME 공통 (운영도 냄)",
    "en_me_oponly": "EN 운영만 ME (우리가 고침)",
    # ★2026 신규 패널(Enterobacteriaceae 18약제)에 드는 것만 — 앞으로의 실제 표적.
    #   정본 = release_25/dRASTBreakpoints_2026 new panel.csv (사용자 제공 2026-09-14).
    #   CIP·CZ·IP·TS 가 빠져 21건 → 10건이 된다. CIP 7건이 통째로 빠지는 게 크다.
    "vme_new_panel2026": "VME ★★★개선 표적 · 2026 신규패널 한정",
    "vme_new": "VME ★우리만 낸다 (운영✓ cdn✗) — 전체",
    "vme_shared": "VME 운영도 낸다 — 라벨·이미지 한계 의심",
    "vme_op_only": "VME 운영만 낸다 — 우리가 이미 고친 것",
    "vme_all": "VME cdn_6h 전체",

    # ────────── 운영 vs 구조 모델 비교 ──────────
    "op_only_all": "운영비교 ★운영만 맞힘 — 구조 전멸(18/18)",
    "op_only_harm": "운영비교 운영✓ · 구조 ≥5 임상오류",
    "op_only_hard": "운영비교 운영✓ · 구조 과반 실패(≥9/18)",
    "op_only": "운영비교 운영✓ · 구조 일부 실패",
    "op_vs_struct": "운영비교 (참고) 구조 ≥1 실패",
    # ★시간축 A/B — cdn_full(t0~t6) vs cdn_6h(t0·t2·t4·t6), 2026-09-22 사용자 지시.
    #   d170 EN 15,216패널 · 시드 42 한 쌍(deploy_en) — VME 6h 135 · full 178 · full만 49 · 6h만 6 · 공통 129.
    #   ⚠시드 1개라 시드 잡음이 섞여 있다(배포 축 시드 4·3개에서는 'full 전용(견고)' 0건).
    #   시드 4개 결과(newmodel/eval_cdn_ts_ab25.py)로 교체 예정. 49건 중 32건만 소스에 있다.
    "full_vme_only": "시간축 ★cdn_full 에서만 VME (cdn_6h ✓) · 시드42",
    "full_vme_6honly": "시간축 (참고) cdn_6h 에서만 VME (cdn_full ✓) · 시드42",
    "cdn6h_worse": "운영비교 ★cdn_6h 열위 (운영✓ cdn✗)",
    "cdn6h_better": "운영비교 (참고) cdn_6h 우위 (운영✗ cdn✓)",
    "allwrong": "운영비교 전 구조 실패 웰 포함",

    # ────────── 궤적·기술오류 ──────────
    "skip_growth": "궤적 skip growth (농도 비단조 — 물리 위반)",
    "skip_ref": "궤적 ★skip 기준 사례 (사람이 고름)",
    "late_growth_miss": "궤적 ★늦게 시작 · 규칙 놓침",
    "late_growth": "궤적 늦게 시작(t5~t6 상승)",
    "te_suspect": "기술오류 TE 의심 (기포·필름)",
    "frame_disorder": "기술오류 프레임 순서 이상",
    # ────────── E. cloacae CTX 저판독 (2026-12-10 · 2.5 newmodel/ECL_CTX25_PLAN.md 1-2) ──────────
    # ────────── 정확도 셋 촬영위치(POS) 정정 (2026-12-10) — 장비 판정위치(allinfo 첫 행)와 다른 POS 를 보여주던 295웰 교체 ──────────
    "acc_pos_fixed_labeled": "★정확도 POS 정정 — 이미 라벨된 패널(7건) · 재확인 필요",
    "acc_pos_fixed": "정확도 POS 정정 전체 (184건 · 295웰 교체)",
    "ecl_ctx_mid": "★E. cloacae complex CTX 중간 MIC(bmd 2~32) — d170 6 + 정확도 5 (11건)",
    # ────────── EN ETP 비감수성 저판독 (2026-12-10 · 2.5 newmodel/ECL_ETP25_PLAN.md) ──────────
    "etp_nons_under": "★EN ETP 비감수성 저판독 — bmd 비감수성인데 장비 v2026.11.24/25 가 낮게 (13 · 정확도 VME 3 포함)",
    "etp_nons_all": "EN ETP 비감수성 전체 — bmd ≥1 (63 · 정확도 5 + d170 58)",
    "etp_ecl_r": "★E. cloacae ETP BMD R (64 · 분석적 E27 Q024 57 [E27 키트 bp R≥1] · d170 6 · 정확도 A1540 1)",
    "etp_ecl_nons": "E. cloacae ETP BMD 비감수성 I+R (127 · R 64 + I 63 [S26 Q024 BMD 1 61 · d170 2])",
}


# ★우리 구조모델(cdn_6h)은 **Enterobacteriaceae 전용 학습**이라(train_deploy_en)
#   그람양성·비장내세균 패널에는 판정이 없다. 빈칸이 버그로 보이지 않게 사유를 내려준다.
EN_GENERA = (
    "Escherichia", "Klebsiella", "Enterobacter", "Citrobacter", "Serratia",
    "Proteus", "Providencia", "Morganella", "Salmonella", "Shigella",
    "Raoultella", "Hafnia", "Kluyvera", "Pantoea", "Cronobacter", "Yersinia",
)


def cdn_scope_note(microbial_id: str, genus: str = "") -> str:
    """구조모델 판정이 없을 때 그 사유. 빈 문자열이면 '이유 모름'."""
    t = f"{genus} {microbial_id}".strip()
    if not t:
        return ""
    if any(g.lower() in t.lower() for g in EN_GENERA) or "coli" in t.lower():
        return "미추론"                      # EN 인데 없다 = 평가축에서 빠진 패널
    return "EN 전용 모델 — 대상 아님"


# ★사진 기본 표시 프레임 수 — t0~t6(6시간). 2.5 는 원래 7장이고,
#   3.0 은 10시간까지 있어 기본이 길어진다. 판정 기준이 6시간이므로 여기 맞춘다.
DEFAULT_TIME_LEN = 7

# ★드롭다운 그룹 순서 — 임상 위험도가 큰 것부터.
# ────────── 재현성(IVDR) — 반복 시험 간 판정이 흔들리는 패널 ──────────
#   2026-09-15 신설(newmodel/build_repro_subsets25.py). 소스 `dRAST2.5_재현성` 전용.
#   판정 = 같은 strain 반복 안의 **자기최빈 일치**(정확일치). strain=sample_id.split('-')[1].
#   분모 = 운영이 MIC 를 낸 패널 7,047(= breakpoint 있는 조합 · drast_mic 유무와 예외없이 일치).
SUBSET_LABELS.update({
    "repro_mno_s3": "재현성 ★MNO Site3 불일치 (16)",
    "repro_mno_mismatch": "재현성 MNO 불일치 전체 (40)",
    "repro_our_mismatch": "재현성 우리 불일치 (434)",
    "repro_op_only": "재현성 운영만 불일치 — 우리가 고침 (642)",
    "repro_both": "재현성 공통 불일치 — 어려운 패널 (153)",
})

# ────────── EN 저성장 control VME — 장비 v2026.11.25 (2026-11-30) ──────────
#   생성 = 2.5 newmodel/gf_rule_search25.py pooled_panels(EN · control 최대성장 < 126,100 · 장비 VME 있는 7검체(중복 1)) · 소스 dRAST2.5_d170
SUBSET_LABELS.update({
    "en_lowctl_vme": "VME EN 저성장 control ★장비 v2026.11.25 VME 패널 (17 · 7검체 · 전부 Train · GF 임계 검토)",
    "en_lowctl_all": "VME EN 저성장 control VME 검체의 전 패널 (45 · 맥락용)",
})

# ────────── CS 이슈 — 신규 장비 모델 v2026.11.25 VME (2026-11-27) ──────────
#   생성 = 2.5 newmodel/build_label_source_cs25.py · 소스 `dRAST2.5_CS이슈` 전용. 분석 = newmodel/analyze_cs_vme9_25.py
SUBSET_LABELS.update({
    "cs_vme_partial5": "VME CS이슈 ★신규 v2026.11.25 VME — control 정상·부분성장을 NG로 (5 · 기존 정답4/minE1)",
    "cs_vme9": "VME CS이슈 신규 v2026.11.25 VME 전체 (MIC 바뀐 BMD 패널 9 · 느린 CoNS 4 포함)",
})

# ────────── 2026-11 analytical GP 간섭항생제 — v2026.11.25 EA 실패 (2026-11-30) ──────────
#   생성 = 2.5 newmodel/build_label_source_an1130_25.py (fix2 평가: AE 배양병 인식 + 역순이름 정규화) · 소스 dRAST2.5_an11_GP_S27
SUBSET_LABELS.update({
    "an11_gp_ia_eafail": "운영비교 an11 GP 간섭항생제 ★신규 v2026.11.25 EA 실패 (25 · Q227 DAP/LNZ 21 · CRO×LEV 2)",
})

# ────────── 분석적 GP_S27 추가 수집 10런 (2026-12-24 사용자 "label system에도 올려줘") ──────────
#   추가 = 2.5 newmodel/append_label_source_an1224_25.py — **소스 재생성 없이 append**(idx 보존, mtime 보존).
#   project_id = 202612_<하위연구> · 소스 `dRAST2.5_an11_GP_S27(11월)` 안에 들어간다(같은 parquet).
#   BMD = analytical_bmd25 를 **균주(strain_no)×약제** 로 매핑(신규 런은 sample_id_long 이 BMD 표에 없다).
#   평가 = output/analytical1130_25/gp_s27_v1224all (8026 카탈로그 2026-12-24 묶음).
SUBSET_LABELS.update({
    "an_gp_s27_1224_new": "운영비교 an 1224 GP_S27 추가수집 13런 전 패널 (143 · IA 10런 110 · 안정성 3런 33, 18H·CRO-0D 교체 포함)",
    "an_gp_s27_1224_eafail": "운영비교 an 1224 GP_S27 추가분 ★배포본 EA 실패 (7 · 18H LNZ 1 · CRO-0D 4 · DAP 2)",
})

# ────────── E. coli Q127 × CTX 저판독 확증 (2026-12-24 사용자 "Q127 CTX 웰 이미지를 5058 에 올려 육안 8 을 사람 판독으로 확증") ──────────
#   생성 = 2.5 newmodel/build_q127_ctx_subsets25.py · ★소스 추가 없음(기존 분석적 소스 7종에 이미 전부 있다)
#   E. coli × CTX 는 GN 분석적 저판독 1위(운영 gap −1.80 · 배포본 −1.43 희석단계)이고 원인은 Q127 단일 균주
#   (CTX 173행 중 126 = 73%). Q127 제외 시 배포본 −0.04 로 정상이 된다.
#   ★Q127 은 저성장 균주가 아니다 — 전 약제 평균 gap −0.26(Q222 −0.24 · Q237 −0.17 과 같은 수준),
#     판정시각 5~6h 정상. 오직 CTX 에서만 −2.35 다.
#   BMD 는 `>8`/`>32`/`>=64` 인데 장비·배포본·팀 육안판정·control median 이 **모두 8 근처로 일치**한다
#     → random error 가 아니라 BMD ↔ dRAST 배양의 계통 괴리로 보인다. 반복을 늘려도 8 이 더 나온다.
#   ⚠이 소스들의 `bmd_mic` 는 실제 BMD 다. 독립 판독하려면 `b` 로 꺼 두고 매길 것 — 그게 이 검토의 요점이다.
#   판독이 "8 이 맞다" 로 모이면 모델 문제가 아니라 기준값 문제로 정리된다(n수 보충으로는 해소 불가).
#   평가 근거 = output/analytical1130_25/ecoli_ctx25/report.html (8026 카탈로그 2026-12-24 묶음)
SUBSET_LABELS.update({
    "ecoli_ctx_q127": "EN ★E. coli Q127 × CTX 전체 — BMD >=64 인데 판독 8 (126 · 7개 하위연구에 분산)",
    "ecoli_ctx_q127_hard": "EN ★Q127 × CTX 2희석 이상 저판독 — '8 이 맞나' 를 가장 세게 묻는 패널 (74)",
    "ecoli_ctx_ref": "EN 대조 — 같은 CTX 에서 BMD 와 ±1 이내로 맞은 타 균주 (15 · Q222 9 · Q237 6, 판독 눈높이 기준)",
})

# ────────── ★E. coli × CTX 집중 (2026-12-24 사용자 "이 기준으로 model error 의심건 labeling link" → "e.coli ctx로 집중하자") ──────────
#   생성 = 2.5 newmodel/build_ectx_subsets25.py · ★소스 추가 없음(기존 분석적 소스 8종에 이미 있다)
#   기준 = 패널 단위 · 사다리 안/밖 분리 (output/analytical1130_25/ecoli_ctx25_panel/report.html, 8026 최상단)
#   ★구조 — E. coli × CTX 172행 = Q127 126 · Q222 40 · Q237 6. 사다리 GN_S26 1~32 · GN_E27 1~8.
#     BMD 는 Q127·Q222 둘 다 사다리 밖인데 결과가 정반대다:
#       Q222  E27 판독 >=16 19/19 · S26 판독 >=64 20/21   ← 거의 완벽
#       Q127  E27 8x26 4x17 >=16x14 2x6 · S26 8x37 4x12 16x9 32x2 <=1x2 2x1
#     즉 "BMD 가 사다리 밖이라 못 읽는다" 는 설명이 성립하지 않는다. Q127 만 전 구간으로 흩어진다
#     → 성격은 계통적 저판독보다 **산포(재현성)**. 배포본도 못 잡았다(PPT SS 3반복: 운영 4/2/<=1 -> 배포본 <=1/2/16).
#   판독이 모이는 곳이 결론을 가른다 — 8 근처면 기준값·배양 문제, 16 이상이면 모델 저판독,
#     런마다 제각각이면 이미지 자체가 애매(PPT 담당자 코멘트 "성장 느림·콜로니 적음" 과 일치).
#   ⚠소스의 bmd_mic 는 실제 BMD 다. 독립 판독하려면 `b` 로 꺼 두고 매길 것.
#   ⚠Q222 대조는 소스에 9/40 만 있다(AE 계열 31건 미보유) — 눈높이용으로는 충분하나 통계는 내지 말 것.
SUBSET_LABELS.update({
    "ectx_ppt_cases": "EN ★E.coli CTX ① PPT 261223 에러케이스 — SS 24h · IS TSC/WBC · BE BM FN (12 · 3반복 묶음)",
    "ectx_q222_ref": "EN ★E.coli CTX ② 대조 Q222 — 같은 사다리밖 BMD 인데 >=16/>=64 로 맞음 (9 · 먼저 보고 눈높이 잡을 것)",
    "ectx_q127_mid": "EN ★E.coli CTX ③ Q127 최빈 8 — 운영·배포본·육안이 모이는 값, 「8 이 정답인가」 (63)",
    "ectx_q127_low": "EN ★E.coli CTX ④ Q127 저판독 쪽 — 배포본 4 이하, 「8 미만이 맞나」 (38)",
    "ectx_q127_high": "EN ★E.coli CTX ⑤ Q127 과판독 쪽 — 배포본 16 이상, 「Q222 처럼 읽는 게 맞나」 (25)",
    "ectx_q237_onscale": "EN ★E.coli CTX ⑥ Q237 — 유일하게 BMD 가 사다리 안(4). 환산 없는 기준점 (6)",
    "ectx_q127_all": "EN ★E.coli CTX ⑦ Q127 전체 (126 · 7개 하위연구 분산)",
})

SUBSET_GROUPS = ["재현성", "PA", "EN", "VME", "운영비교", "궤적", "기술오류", "(옛 기준)"]


def _subset_order(sid: str):
    lb = SUBSET_LABELS.get(sid, sid)
    for i, g in enumerate(SUBSET_GROUPS):
        if lb.startswith(g):
            return (i, lb)
    return (len(SUBSET_GROUPS), lb)


def load_subsets() -> dict:
    """subsets/*.csv -> {subset_id: {(project_id, sample_id, antimicrobial), ...}}"""
    out = {}
    if not os.path.isdir(SUBSET_DIR):
        return out
    for fn in sorted(os.listdir(SUBSET_DIR)):
        if not fn.endswith(".csv"):
            continue
        sid = fn[:-4]
        try:
            df = pd.read_csv(os.path.join(SUBSET_DIR, fn), dtype=str).fillna("")
        except Exception:  # noqa: BLE001 — 깨진 CSV 하나 때문에 서버가 죽지 않게 한다
            continue
        need = {"project_id", "sample_id", "antimicrobial"}
        if not need <= set(df.columns):
            continue
        out[sid] = {
            (r.project_id.strip(), r.sample_id.strip(), r.antimicrobial.strip())
            for r in df.itertuples()
        }
    return out


SUBSETS = load_subsets()


# 라벨 결과는 균종·약제 구분 없이 이 파일 하나로 관리한다.
CSV_PATH = os.path.join(HERE, "image_mic_labels.csv")
CSV_FIELDS = [
    "project_id",
    "sample_id",
    # ★같은 (project, sample, drug) 가 **두 번 시험**된 검체가 있다(접종량 차이 등, 23패널).
    #   3중 키만으로는 어느 시험에 붙은 라벨인지 구분할 수 없다(2026-09-11).
    #   기존 라벨(236건)은 이 칸이 비어 있고, `load_labels` 가 3중 키로도 읽어 유실이 없다.
    "sample_dir_id",
    "organism_group",
    "microbial_id",
    "antimicrobial",
    "image_mic",
    "image_mic_order",
    "ambiguous",
    "TE",
    # ★웰(농도) 단위 TE. 패널 TE 와 별개다 — 패널 전체가 아니라 "이 칸만" 이상할 때 쓴다.
    #   토큰: 농도 행 `c<i>`(0=최저농도) · control 행 `k<i>`(0=첫 control). 예: "k1 c0 c3"
    "TE_wells",
    # ★dynamic 기준 판독(2026-10-12 사용자 지시 "dynamic 기준으로도 할 수 있도록 하나 더").
    #   EN 운영은 dynamic 판정이 기준이라 그 조건에서의 사람 판독이 따로 필요하다.
    #   ⚠**사진은 전부 보여준다**(사용자 지시) — 프레임을 정지시점까지 자르지 않는다.
    #     정지시각은 `dyn_t` 로 화면에 **표시만** 한다(모델이 무엇을 보고 멈췄는지 참고).
    #   ⚠기존 `image_mic`(6h 기준)을 **덮지 않는다** — 같은 패널을 두 기준으로 비교하려면
    #     둘이 공존해야 한다.
    "image_mic_dyn",
    "image_mic_order_dyn",
    "ambiguous_dyn",
]


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "y")


def choice_to_order(choice: str) -> str:
    """내부 choice -> CSV image_mic_order. 'c3'->'3', 'all_growth'->'14'."""
    if choice == "all_growth":
        return "14"
    m = re.match(r"^c(\d+)$", choice)
    return m.group(1) if m else ""


def order_to_choice(order) -> str:
    """CSV image_mic_order(및 구버전 choice) -> 내부 choice."""
    v = str(order).strip()
    if v == "":
        return ""
    if v in ("all_growth", "14"):
        return "all_growth"
    if v.startswith("c"):
        return v
    if v.isdigit():
        return f"c{v}"
    return ""


os.makedirs(CELLS_DIR, exist_ok=True)
_lock = threading.Lock()


# ----------------------------------------------------------------------------
# 데이터 로드
# ----------------------------------------------------------------------------
def _fmt_num(v: float) -> str:
    """32.0 -> '32', 0.5 -> '0.5' 형태로 포맷."""
    return f"{v:g}"


def _safe_key(sample_id: str, antimicrobial: str) -> str:
    raw = f"{sample_id}__{antimicrobial}"
    return re.sub(r"[^A-Za-z0-9._-]", "_", raw)


BUGMAP_COLS = ["project_id", "sample_id", "organism_group", "microbial_id"]
BMD_COLS = ["project_id", "sample_id", "antimicrobial", "bmd_mic"]


def load_allinfo_maps(src: dict) -> tuple:
    """allinfo에서 (균종 매핑, BMD MIC 매핑)을 뽑는다.

    allinfo CSV가 수백 MB라 필요한 컬럼만 한 번 읽어 캐시 폴더에 parquet 두 개로 저장한다
    (allinfo가 더 새로우면 자동 재생성).
    - 균종 매핑: sample 단위. 한 sample에 값이 여러 개면 임의로 고르지 않고
      ' / '로 이어붙여 모호함을 드러낸다.
    - BMD 매핑: sample x 약제 단위. allinfo가 적어 준 원본 표기를 그대로 쓴다
      (`POS`/`NEG`, `4/2` 같은 조합약제 표기, `>8` 등 라디오 눈금과 다른 값이 섞여 있다).
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    bug_path = os.path.join(CACHE_DIR, f"{src['id']}_bugmap.parquet")
    bmd_path = os.path.join(CACHE_DIR, f"{src['id']}_bmdmic.parquet")
    stale = any(
        not os.path.exists(p) or os.path.getmtime(p) < os.path.getmtime(src["allinfo"])
        for p in (bug_path, bmd_path)
    )
    if stale:
        raw = pd.read_csv(src["allinfo"], usecols=BUGMAP_COLS + ["antimicrobial", "bmd_mic"])

        bug = raw[BUGMAP_COLS].drop_duplicates().sort_values(BUGMAP_COLS).astype(str)
        bug = bug.groupby(["project_id", "sample_id"], as_index=False).agg(
            {
                "organism_group": lambda s: " / ".join(dict.fromkeys(s)),
                "microbial_id": lambda s: " / ".join(dict.fromkeys(s)),
            }
        )
        bug.to_parquet(bug_path, index=False)

        bmd = raw[BMD_COLS].dropna(subset=["bmd_mic"]).astype(str)
        bmd = bmd.drop_duplicates(subset=["project_id", "sample_id", "antimicrobial"])
        bmd.to_parquet(bmd_path, index=False)

    return pd.read_parquet(bug_path), pd.read_parquet(bmd_path)


def resolve_path(src: dict, path: str) -> str:
    """parquet에 적힌 safetensors 경로를 이 머신의 실제 경로로 바꾼다."""
    for prefix, replacement in src.get("path_remap", ()):
        if path.startswith(prefix):
            return replacement + path[len(prefix) :]
    return path


def load_samples() -> list[dict]:
    """모든 소스의 샘플을 하나의 리스트로 로드 (idx는 전역 고유)."""
    samples = []
    used_keys = set()
    for src in SOURCES:
        df = pd.read_parquet(src["parquet"])
        if src.get("allinfo"):
            bugmap, bmdmap = load_allinfo_maps(src)
            # 균종 컬럼이 parquet 에도 있으면 merge 가 _x/_y 로 쪼개지므로, allinfo 쪽을 쓰도록 미리 버린다
            df = df.drop(columns=[c for c in ("organism_group", "microbial_id") if c in df.columns])
            df = df.merge(bugmap, on=["project_id", "sample_id"], how="left")
            df = df.merge(bmdmap, on=["project_id", "sample_id", "antimicrobial"], how="left")
        # ★allinfo 가 없는 소스(2.5 d170)는 parquet 이 이미 균종·bmd 를 들고 있다.
        for c in ("organism_group", "microbial_id"):
            if c not in df.columns:
                df[c] = "Unknown"
        for c in ("bmd_mic", "bmd_mic_order"):
            if c not in df.columns:
                df[c] = ""
        # ★재현성 기준값 — 정본 `mic_comparison_value`(site×strain×약제 최빈,
        #   multimodal 이면 directional median). 재현성 EA 는 이 값 대비로 매겨진다.
        for c in ("ref_our", "ref_op", "ref_thr", "ea_our", "ea_op"):
            if c not in df.columns:
                df[c] = ""
            df[c] = df[c].fillna("")
        df[["organism_group", "microbial_id"]] = df[["organism_group", "microbial_id"]].fillna(
            "Unknown"
        )
        df["bmd_mic"] = df["bmd_mic"].fillna("")
        # 트리 순서대로 정렬해 두면 사이드바와 CSV 출력이 모두 보기 좋다
        df = df.sort_values(
            ["antimicrobial", "organism_group", "microbial_id", "sample_id"], kind="stable"
        )
        for row in df.to_dict("records"):
            conc_raw = str(row["concentration_list"])
            concentrations = [c.strip() for c in conc_raw.split(",") if c.strip() != ""]
            loader = src.get("loader", "safetensors")
            if loader == "png25":
                # 2.5 는 웰마다 PNG 7장이다. 경로 격자(행×시점)를 그대로 들고 간다.
                path = ""
                png_frames = json.loads(row["png_frames"])
                control_len = int(row["control_len"])
                # ★TE(기술오류) 행별 점수 [bubble, film]. 없으면 None.
                te_rows = json.loads(row["te_rows"]) if "te_rows" in row and row["te_rows"] else None
            else:
                path = str(row["image_safetensors_path"])
                png_frames = None
                te_rows = None
                m = re.search(r"_(\d+)control", os.path.basename(path))
                control_len = int(m.group(1)) if m else 1
            sample_id = str(row["sample_id"])
            antimicrobial = str(row["antimicrobial"])
            hide_bmd = antimicrobial in BMD_HIDDEN_DRUGS
            # 이미지 캐시 키: 기존 캐시를 그대로 재사용하되, 소스 간 충돌 시에만 접두사 추가
            # ★같은 (sample_id, drug) 가 **두 번 시험**된 검체가 있다(2026-09-11).
            #   캐시 키가 같으면 두 패널이 **같은 PNG 를 재사용**해 이미지가 섞인다.
            #   sample_dir_id 로 구분하고, 그래도 충돌하면 소스 접두사를 붙인다.
            _sdir = str(row.get("sample_dir_id") or "")
            key = _safe_key(sample_id, antimicrobial)
            if key in used_keys and _sdir:
                key = _safe_key(f"{sample_id}__{_sdir}", antimicrobial)
            if key in used_keys:
                key = _safe_key(f"{src['id']}__{sample_id}__{len(samples)}", antimicrobial)
            used_keys.add(key)
            samples.append(
                {
                    "idx": len(samples),
                    "src_id": src["id"],
                    "src_label": src["label"],
                    "project_id": str(row["project_id"]),
                    "sample_id": sample_id,
                    "sample_dir_id": _sdir,        # ★model_rows 4중 키 조회용
                    "organism_group": str(row["organism_group"]),
                    "microbial_id": str(row["microbial_id"]),
                    "antimicrobial": antimicrobial,
                    "group": [
                        src["label"],
                        antimicrobial,
                        str(row["organism_group"]),
                        str(row["microbial_id"]),
                    ],
                    "concentrations": concentrations,
                    "bmd_mic": "" if hide_bmd else str(row["bmd_mic"]),
                    # ★재현성 기준값(정본) — 라벨러가 "이 strain·site 는 보통 X 로
                    #   판정된다" 를 보고 이 반복만 다른지 판단할 수 있게 한다.
                    "ref_our": str(row.get("ref_our") or ""),
                    "ref_op": str(row.get("ref_op") or ""),
                    "ref_thr": str(row.get("ref_thr") or ""),
                    # df의 bmd_mic_order는 image_mic_order와 같은 눈금(0=최저농도, 14=전 농도 성장)
                    "bmd_choice": "" if hide_bmd else order_to_choice(row["bmd_mic_order"]),
                    "path": path,
                    # ★캐시 무효화 기준(2026-09-14) — 격자는 이 parquet 이 정하므로
                    #   PNG 원본 mtime 이 아니라 **이 파일의 mtime** 을 봐야 갱신이 감지된다.
                    "src_path": src["parquet"],
                    "loader": loader,
                    "png_frames": png_frames,
                    "te_rows": te_rows,
                    "control_len": control_len,
                    "key": key,
                    "subsets": sorted(
                        sid for sid, keys in SUBSETS.items()
                        if (str(row["project_id"]), sample_id, antimicrobial) in keys
                    ),
                }
            )
    return samples


def source_version() -> str:
    """소스 parquet 들의 mtime 합. ★idx 는 순번이라 소스가 바뀌면 통째로 밀린다.
    열어 둔 브라우저가 옛 idx 로 저장하면 **다른 패널에 라벨이 붙는다**(2026-09-08 실제 발생).
    클라이언트가 이 값을 들고 있다가 다르면 저장을 거부하고 새로고침을 요구한다."""
    v = []
    for src in SOURCES:
        try:
            v.append(str(int(os.path.getmtime(src["parquet"]))))
        except OSError:
            v.append("0")
    return "-".join(v)


# ★모델 판정(행별) — 소스 parquet 을 건드리지 않으려고 **별도 파일**로 붙인다.
#   parquet 을 바꾸면 idx 가 밀려 열어 둔 탭이 깨진다(2026-09-08 사고).
#   생성 = 예측 parquet → model_rows.json. 없으면 배지 없이 그대로 뜬다.
MODEL_ROWS = {}
try:
    with open(os.path.join(HERE, "model_rows.json"), encoding="utf-8") as _f:
        MODEL_ROWS = json.load(_f)
except (OSError, ValueError):
    MODEL_ROWS = {}


SOURCE_VERSION = source_version()
SAMPLES = load_samples()
SAMPLES_BY_IDX = {s["idx"]: s for s in SAMPLES}

# (sample_id, antimicrobial) -> 샘플들. 주소로 바로 여는 /api/resolve 용 (대소문자 무시).
SAMPLES_BY_NAME: dict = {}
for _s in SAMPLES:
    SAMPLES_BY_NAME.setdefault(
        (_s["sample_id"].lower(), _s["antimicrobial"].lower()), []
    ).append(_s)


def resolve_sample(sample_id: str, antimicrobial: str, project_id: str = "") -> dict:
    """sample_id / antimicrobial (+ 선택적 project_id)로 샘플을 찾는다.

    project_id를 생략해도 후보가 하나뿐이면 그대로 연다.
    """
    hits = SAMPLES_BY_NAME.get((sample_id.strip().lower(), antimicrobial.strip().lower()), [])
    pid = project_id.strip().lower()
    if pid:
        hits = [s for s in hits if s["project_id"].lower() == pid]
    if len(hits) == 1:
        return {"ok": True, "idx": hits[0]["idx"]}
    if not hits:
        return {"ok": False, "error": "해당 샘플을 찾지 못했습니다."}
    return {
        "ok": False,
        "error": "project_id가 필요합니다 (후보 여러 개).",
        "candidates": [
            {"project_id": s["project_id"], "idx": s["idx"], "group": s["group"]} for s in hits
        ],
    }


# ----------------------------------------------------------------------------
# 라벨(CSV) 저장소
# ----------------------------------------------------------------------------
def label_key(sample: dict) -> tuple:
    """★4중 키(2026-09-11). `sample_dir_id` 가 없으면 3중과 같아져 구본과 호환된다."""
    return (sample["project_id"], sample["sample_id"], sample["antimicrobial"],
            str(sample.get("sample_dir_id") or ""))


def load_labels() -> dict:
    """단일 CSV에서 라벨을 읽는다."""
    labels = {}
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                sd = str(r.get("sample_dir_id", "") or "")
                key = (r.get("project_id", ""), r.get("sample_id", ""),
                       r.get("antimicrobial", ""), sd)
                labels[key] = {
                    "human_mic": r.get("image_mic", r.get("human_mic", "")),
                    "choice": order_to_choice(r.get("image_mic_order", r.get("choice", ""))),
                    "ambiguous": _truthy(r.get("ambiguous", "")),
                    "TE": _truthy(r.get("TE", "")),
                    "TE_wells": [t for t in str(r.get("TE_wells", "")).split() if t],
                    "human_mic_dyn": r.get("image_mic_dyn", ""),
                    "choice_dyn": order_to_choice(r.get("image_mic_order_dyn", "")),
                    "ambiguous_dyn": _truthy(r.get("ambiguous_dyn", "")),
                }
    return labels


# ★dynamic 정지시각 맵(2026-10-12) — 사진은 전부 보여주고 **표시만** 한다.
#   생성 = newmodel 쪽 gate 재계산(c4=.980 c5=.940 · 검체 원자 · 4시드 다수결).
#   ⚠4시드 전원 일치가 28.2% 뿐이다 — 기준선 자체가 ±1시점 흔들린다는 뜻이니
#     판독 시 "그 시점만 믿을 근거"로 쓰지 말고 참고로만 본다.
DYN_STOP = {}
_dynp = '/home/kptae/data/allinfo/d25/dyn_stop_map25.csv'
if os.path.exists(_dynp):
    try:
        with open(_dynp, newline='', encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                DYN_STOP[(r['project_id'], r['sample_id'])] = dict(
                    t=int(r['dyn_t']), agree=int(r.get('agree', 0)), seeds=int(r.get('seeds', 0)))
        print(f"[human-labeling] dynamic 정지시각 맵 {len(DYN_STOP)} 검체", flush=True)
    except Exception as e:                                             # noqa: BLE001
        print(f"[human-labeling] ⚠정지시각 맵 로드 실패: {e}", flush=True)

# ★3구조 dynamic 판정 맵(2026-10-12 사용자 지시 "판정 결과를 labeling system에 표시").
#   값이 '16 / >=32' 처럼 여러 개면 **시드마다 다르다**는 뜻이다(뭉개지 않는다).
#   정지시각도 시드마다 다를 수 있어 't5,t6' 형태로 둔다.
PRED3 = {}
_p3 = '/home/kptae/data/allinfo/d25/pred3_dyn_map25.csv'
if os.path.exists(_p3):
    try:
        with open(_p3, newline='', encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                PRED3[(r['project_id'], r['sample_id'], r['antimicrobial'])] = {
                    'complex': r.get('pred_complex', ''), 'ncdiff': r.get('pred_ncdiff', ''),
                    'ncctl': r.get('pred_ncctl', ''), 'stop': r.get('stop_ncdiff', '')}
        print(f"[human-labeling] 3구조 판정 맵 {len(PRED3):,} 패널", flush=True)
    except Exception as e:                                             # noqa: BLE001
        print(f"[human-labeling] ⚠3구조 판정 맵 로드 실패: {e}", flush=True)

# ★trailing 웰 맵(2026-10-12) — "많이 자랐는데 bmd 는 NG" 인 웰.
#   정의: last growth_rate >= 0.20 AND bmd 기준 정답 NG.
#   `nmiss` = 4시드 중 몇 개가 이 웰을 G 로 **놓쳤는가**(4 면 전원 놓침 = 구조적).
#   ★읽기 전용 표시다 — 사람 판독을 이 웰로 유도하기 위한 것이고 라벨이 아니다.
#   판독 목적: bmd 가 맞는지(= 라벨 천장) 이미지가 맞는지(= 모델 약점) 가린다.
TRAIL = {}
_tp = '/home/kptae/data/allinfo/d25/trail_wells_map25.csv'
if os.path.exists(_tp):
    try:
        with open(_tp, newline='', encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                TRAIL[(r['project_id'], r['sample_id'], r['antimicrobial'])] = {
                    'concs': (r.get('concs') or '').split(),
                    'nmiss': (r.get('nmiss') or '').split(),
                    'gr': (r.get('gr') or '').split(),
                    'thr': r.get('thr', '')}
        print(f"[human-labeling] trailing 웰 맵 {len(TRAIL):,} 패널", flush=True)
    except Exception as e:                                             # noqa: BLE001
        print(f"[human-labeling] ⚠trailing 웰 맵 로드 실패: {e}", flush=True)

LABELS = load_labels()


def label_get(sample: dict):
    """★4중 키 우선, 없으면 **구본 3중 키**(sample_dir_id="")로 폴백(2026-09-11).

    기존 라벨 236건은 `sample_dir_id` 칸이 비어 있다. 폴백이 없으면 전부 사라져 보인다.
    ⚠두 번 시험된 패널(23개)에서는 구본 라벨이 **양쪽 모두에 보인다** — 어느 시험에
      붙었는지 원본에 없기 때문이다. 새로 저장하면 4중 키로 확정된다.
    """
    k = label_key(sample)
    v = LABELS.get(k)
    if v is None and k[3]:
        v = LABELS.get((k[0], k[1], k[2], ""))
    return v


def save_labels():
    """전체 라벨을 단일 CSV로 원자적 저장 (샘플 정렬 순서 유지)."""
    tmp = CSV_PATH + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        seen = set()
        for s in SAMPLES:
            key = label_key(s)
            lab = LABELS.get(key)
            if lab is None and key[3]:              # ★구본 3중 키 폴백
                key = (key[0], key[1], key[2], "")
                lab = LABELS.get(key)
            if lab is not None and key not in seen:
                seen.add(key)
                w.writerow(
                    {
                        "project_id": s["project_id"],
                        "sample_id": s["sample_id"],
                        "sample_dir_id": str(s.get("sample_dir_id") or ""),
                        "organism_group": s["organism_group"],
                        "microbial_id": s["microbial_id"],
                        "antimicrobial": s["antimicrobial"],
                        "image_mic": lab["human_mic"],
                        "image_mic_order": choice_to_order(lab["choice"]),
                        "ambiguous": "1" if lab.get("ambiguous") else "0",
                        "TE": "1" if lab.get("TE") else "0",
                        "TE_wells": " ".join(lab.get("TE_wells") or []),
                        "image_mic_dyn": lab.get("human_mic_dyn", ""),
                        "image_mic_order_dyn": choice_to_order(lab.get("choice_dyn", "")),
                        "ambiguous_dyn": "1" if lab.get("ambiguous_dyn") else "0",
                    }
                )
    os.replace(tmp, CSV_PATH)


def get_entry(sample: dict) -> dict:
    """샘플의 라벨 항목을 반환 (없으면 기본값으로 새로 생성).

    ★구본 3중 키 항목이 있으면 **4중 키로 이관**한다(2026-09-11). 안 하면 편집 순간
      빈 항목이 덮어써져 기존 라벨이 사라진다.
    """
    key = label_key(sample)
    if key not in LABELS:
        old = LABELS.pop((key[0], key[1], key[2], ""), None) if key[3] else None
        LABELS[key] = old if old is not None else {
            "human_mic": "", "choice": "", "ambiguous": False, "TE": False, "TE_wells": [],
            # ★dynamic 기준 판독(별도 칸)
            "human_mic_dyn": "", "choice_dyn": "", "ambiguous_dyn": False}
    return LABELS[key]


def count_done() -> int:
    """MIC(choice)가 지정된 샘플 수. 플래그만 있는 항목은 미완료로 간주."""
    done = 0
    for s in SAMPLES:
        lab = label_get(s)
        if lab and lab.get("choice"):
            done += 1
    return done


# ----------------------------------------------------------------------------
# 셀 이미지 추출 (lazy, 캐시)
# ----------------------------------------------------------------------------
_cell_locks: dict = {}
_cell_locks_guard = threading.Lock()


def _cell_lock(key: str) -> threading.Lock:
    """샘플별 추출 락. 프리페치와 사용자 요청이 같은 샘플을 중복 추출하지 않도록."""
    with _cell_locks_guard:
        return _cell_locks.setdefault(key, threading.Lock())


def _cache_stale(sample: dict, done_flag: str) -> bool:
    """원본이 캐시보다 새로우면(데이터 갱신) 캐시를 버린다.

    ★**소스 parquet 의 mtime 도 본다**(2026-09-14 수정). 예전엔 2.5(png25)에서
      **첫 프레임 PNG** 의 mtime 만 봤는데, 그것은 NAS 원본이라 **우리가 격자를 고쳐도
      절대 변하지 않는다.** 그래서 프레임 순서를 정정해도 캐시가 그대로 재사용됐다
      — 실측 사고: 정본 전환(09-11 17:11) 1시간 36분 **전**에 만들어진 캐시
      (`E187S06R0__CIP` 09-11 15:35)가 계속 서빙돼 라벨러가 **뒤섞인 순서**를 보고 있었다.
      격자는 소스 parquet 이 정하므로 그 파일의 mtime 이 진짜 기준이다.
    """
    try:
        t_done = os.path.getmtime(done_flag)
        src = sample.get("src_path")
        if src and os.path.exists(src) and t_done < os.path.getmtime(src):
            return True                       # ★소스 갱신 → 무조건 다시 뽑는다
        if sample.get("loader") == "png25":
            grid = sample.get("png_frames") or []
            first = next((c for r in grid for c in r if c), None)
            if not first:
                return False
            return t_done < os.path.getmtime(first)
        return t_done < os.path.getmtime(sample["path"])
    except OSError:
        # 원본이 없으면 이미 뽑아 둔 캐시라도 그대로 쓴다
        return False


def is_cached(sample: dict) -> bool:
    done_flag = os.path.join(CELLS_DIR, sample["key"], ".done")
    return os.path.exists(done_flag) and not _cache_stale(sample, done_flag)


def ensure_cells(sample: dict) -> dict:
    """safetensors -> 셀 PNG. (row, col) 그리드 레이아웃 반환."""
    n_conc = len(sample["concentrations"])
    control_len = sample["control_len"]
    n_rows = n_conc + control_len

    out_dir = os.path.join(CELLS_DIR, sample["key"])
    done_flag = os.path.join(out_dir, ".done")

    with _cell_lock(sample["key"]):
        _extract_cells(sample, out_dir, done_flag, n_rows)

    with open(done_flag) as f:
        meta = json.load(f)
    time_len = meta["time_len"]
    # 캐시 버스터: 재추출하면 .done 의 mtime 이 바뀌므로 URL 도 같이 바뀐다.
    # (URL 이 고정이면 브라우저가 max-age 동안 예전 PNG 를 계속 쓴다)
    ver = int(os.path.getmtime(done_flag))

    # ★패널 키는 루프 밖에서도 쓴다(아래 MIC 요약) — 루프 안에서만 만들면 rows 가 빌 때 터진다.
    _k3 = f'{sample["project_id"]}|{sample["sample_id"]}|{sample["antimicrobial"]}'
    _mr4 = (MODEL_ROWS.get(f'{_k3}|{sample.get("sample_dir_id", "")}')
            or MODEL_ROWS.get(_k3))

    rows = []
    for row in range(n_rows):
        is_control = row < control_len
        conc_index = None if is_control else row - control_len
        label = "Cont" if is_control else sample["concentrations"][conc_index]
        cells = [
            f"/static/cells/{sample['key']}/r{row}_t{col}.png?v={ver}" for col in range(time_len)
        ]
        # 모델 판정 — 농도 행에만 붙는다(control 은 모델 대상이 아니다)
        mj = None
        # ★4중 키 우선(2026-09-11) — 같은 (project,sample,drug)가 두 번 시험된 검체가 있어
        #   3중 키면 한쪽 판정이 다른 쪽에 잘못 붙는다. 구본 파일 호환으로 3중 키 폴백.
        mr = _mr4
        if mr and not is_control and conc_index is not None:
            def _g(seq):
                if not seq or conc_index >= len(seq):
                    return None
                v = seq[conc_index]
                return None if v == "" else ("G" if v == "0" else "NG")
            mj = {"cdn": _g(mr.get("cdn")), "op": _g(mr.get("op")),
                  "our_name": mr.get("our_name") or "cdn_6h",
                  "nG": (mr.get("nG") or [None])[conc_index]
                        if mr.get("nG") and conc_index < len(mr["nG"]) else None,
                  "nstruct": mr.get("nstruct")}
        te = None
        tr = sample.get("te_rows")
        if tr and row < len(tr) and tr[row]:
            v = tr[row]
            te = {"bubble": v[0], "film": v[1],
                  "collapse": bool(v[2]) if len(v) > 2 else False,
                  "drop": v[3] if len(v) > 3 else 0}
        rows.append(
            {"label": label, "is_control": is_control, "conc_index": conc_index,
             "cells": cells, "te": te, "mj": mj}
        )

    # ★행별 mj 와 같은 4중 키 우선 규칙을 쓴다(2026-09-14) — 여기만 3중 키라
    #   model_rows 가 4중 키로 저장된 뒤 상단 MIC 요약이 통째로 비어 있었다.
    _mr = _mr4
    # ★기본 표시는 t0~t6(7프레임)까지만 — 판정이 6시간 기준이라 그 이후는 참고다.
    #   전체(3.0 은 10시간까지)는 UI 의 "10h" 옵션으로 켠다. 자르는 것은 프론트가 하고,
    #   여기서는 전체를 주되 기본 길이를 함께 알려 준다(2026-09-14 사용자 지시).
    cdn_mic = (_mr or {}).get("cdn_mic")
    return {"time_len": time_len, "time_len_default": min(time_len, DEFAULT_TIME_LEN),
            "rows": rows,
            "cdn_mic": cdn_mic, "op_mic": (_mr or {}).get("op_mic"),
            # ★dynamic — EN route 패널만 값이 있다(2026-10-15 지시). 없으면 프론트가 칸을 감춘다.
            #   `dynp_t` 는 **준비시간 포함** 판정시각(4.7=t4 · 5.7=t5 · 6.7=t6).
            #   ⚠접두 `dynp_`(panel)로 둔다 — 기존 `dyn_t` 는 d170 `DYN_STOP` 의
            #     **검체 단위** 정지시각이라 같은 이름을 쓰면 서로 덮어쓴다.
            "dynp_mic": (_mr or {}).get("dyn_mic"), "dynp_sir": (_mr or {}).get("dyn_sir"),
            "dynp_t": (_mr or {}).get("dyn_t"), "dynp_steps": (_mr or {}).get("dyn_steps"),
            # ★우리 모델 이름 — 오버레이마다 다르다(d170 = cdn_6h · PA 정확도 = ncdiff__enpa)
            "our_name": (_mr or {}).get("our_name") or "cdn_6h",
            # ★구조모델 값이 없을 때만 사유를 붙인다
            "cdn_note": "" if cdn_mic else cdn_scope_note(
                str(sample.get("microbial_id", "")), str(sample.get("genus", "")))}


def cached_cell_urls(sample: dict) -> list:
    """이미 캐시된 샘플의 셀 URL 목록. **추출은 하지 않는다.**

    브라우저가 다음 샘플을 미리 받아 두게 하려고 /api/sample 응답에 실어 보낸다.
    아직 캐시가 없으면 빈 리스트를 준다 — 프리페치가 수백 ms 짜리 추출을 기다리며
    브라우저 연결 슬롯을 잡고 있으면 정작 지금 보는 화면이 느려진다.
    """
    done_flag = os.path.join(CELLS_DIR, sample["key"], ".done")
    try:
        ver = int(os.path.getmtime(done_flag))
        with open(done_flag) as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return []
    if _cache_stale(sample, done_flag):
        return []
    return [
        f"/static/cells/{sample['key']}/r{row}_t{col}.png?v={ver}"
        for row in range(meta["n_rows"])
        for col in range(meta["time_len"])
    ]


def _extract_cells(sample: dict, out_dir: str, done_flag: str, n_rows: int):
    if os.path.exists(done_flag) and _cache_stale(sample, done_flag):
        # 그리드 크기가 바뀌었을 수 있으니 이전 PNG 를 지우고 통째로 다시 뽑는다
        for f in os.listdir(out_dir):
            os.remove(os.path.join(out_dir, f))
    if not os.path.exists(done_flag):
        os.makedirs(out_dir, exist_ok=True)
        if sample.get("loader") == "png25":
            # ★2.5 — 웰마다 PNG 가 이미 디스크에 있다. 잘라낼 게 없어 **그대로 복사**한다.
            #   원본이 224x119 비정방형이라 리사이즈하지 않는다(왜곡 금지).
            #   경로가 비면(구형 레이아웃 등) 검은 칸을 채워 격자를 유지한다.
            grid = sample["png_frames"]
            time_len = max((len(r) for r in grid), default=0)
            for row, fr in enumerate(grid):
                for col in range(time_len):
                    dst = os.path.join(out_dir, f"r{row}_t{col}.png")
                    src_p = fr[col] if col < len(fr) else None
                    if src_p and os.path.exists(src_p):
                        try:
                            Image.open(src_p).convert("L").save(dst)
                            continue
                        except Exception:  # noqa: BLE001 — 깨진 파일은 빈 칸으로
                            pass
                    Image.new("L", (224, 119), 0).save(dst)
        else:
            if not os.path.exists(sample["path"]):
                raise FileNotFoundError(f"safetensors 없음: {sample['path']}")
            with safe_open(sample["path"], "numpy") as f:
                arr = f.get_tensor("image")  # (N, 1, H, W) uint8
            total = arr.shape[0]
            time_len = total // n_rows
            for idx in range(total):
                row = idx // time_len
                col = idx % time_len
                cell = arr[idx, 0]
                Image.fromarray(cell, "L").save(os.path.join(out_dir, f"r{row}_t{col}.png"))
        # .done 은 마지막에 써서, 중간에 죽으면 다음 실행이 다시 추출하도록 한다
        with open(done_flag, "w") as f:
            f.write(json.dumps({"time_len": time_len, "n_rows": n_rows}))


# ----------------------------------------------------------------------------
# 프리페치 — 다음에 볼 샘플을 미리 추출해 둔다
# ----------------------------------------------------------------------------
PREFETCH_AHEAD = int(os.environ.get("PREFETCH_AHEAD", "8"))
PREFETCH_WORKERS = int(os.environ.get("PREFETCH_WORKERS", "2"))
# 브라우저에게 "미리 받아 두라"고 URL 을 넘겨 줄 샘플 수. 서버측 추출 선행(PREFETCH_AHEAD)
# 과 달리 실제 네트워크 전송이 일어나므로 훨씬 작게 잡는다 (샘플당 1.4~1.8MB).
PREFETCH_WARM = int(os.environ.get("PREFETCH_WARM", "2"))

_prefetch_q: "queue.Queue[int]" = queue.Queue()
_prefetch_queued: set = set()
_prefetch_guard = threading.Lock()


def _prefetch_worker():
    while True:
        idx = _prefetch_q.get()
        try:
            s = SAMPLES_BY_IDX.get(idx)
            if s and not is_cached(s):
                ensure_cells(s)
        except Exception:  # noqa: BLE001 — 프리페치 실패는 조용히 무시 (열 때 다시 시도)
            pass
        finally:
            with _prefetch_guard:
                _prefetch_queued.discard(idx)
            _prefetch_q.task_done()


def prefetch_idxs(idxs, ahead: int = PREFETCH_AHEAD):
    """주어진 idx들을 앞에서부터 최대 ahead 개까지 큐에 넣는다."""
    for j in list(idxs)[:ahead]:
        s = SAMPLES_BY_IDX.get(j)
        if not s or is_cached(s):
            continue
        with _prefetch_guard:
            if j in _prefetch_queued:
                continue
            _prefetch_queued.add(j)
        _prefetch_q.put(j)


def schedule_prefetch(idx: int, ahead: int = PREFETCH_AHEAD):
    """idx 다음 샘플들을 큐에 넣는다 (서버 기본 정렬 순서).

    사이드바 그룹핑 순서를 바꾸면 '다음 샘플'이 idx+1이 아니게 되므로,
    브라우저가 실제 다음 순서를 보내 주면 그쪽(prefetch_idxs)을 우선한다.
    """
    prefetch_idxs(range(idx + 1, min(idx + 1 + ahead, len(SAMPLES))), ahead)


def start_prefetch_workers():
    for _ in range(PREFETCH_WORKERS):
        threading.Thread(target=_prefetch_worker, daemon=True).start()


def choice_to_mic(sample: dict, choice: str) -> str:
    """라디오 choice -> 휴먼 MIC 문자열.

    'c{j}'      : j번째 농도 (j==0 이면 '<=최저농도')
    'all_growth': 최고농도까지 성장 -> '>=(최고농도*2)'
    """
    concentrations = sample["concentrations"]
    if choice == "all_growth":
        hi = 2.0 * float(concentrations[-1])
        return f">={_fmt_num(hi)}"
    m = re.match(r"^c(\d+)$", choice)
    if not m:
        raise ValueError(f"잘못된 choice: {choice}")
    j = int(m.group(1))
    if j < 0 or j >= len(concentrations):
        raise ValueError(f"농도 인덱스 범위 초과: {j}")
    if j == 0:
        return f"<={concentrations[0]}"
    return concentrations[j]


# ----------------------------------------------------------------------------
# HTTP 핸들러
# ----------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    # 기본값은 HTTP/1.0 이라 keep-alive 가 꺼진다. 샘플 하나가 셀 이미지 49~70장이므로
    # 그만큼 TCP 연결을 새로 맺고 끊게 된다. (_json/_bytes 모두 Content-Length 를
    # 정확히 보내고 있으므로 1.1 로 올려도 안전하다.)
    protocol_version = "HTTP/1.1"
    # keep-alive 를 켜면 유휴 연결이 readline() 에서 스레드를 무한정 붙잡는다.
    # 브라우저 하나가 6연결을 쓰므로 타임아웃이 없으면 스레드가 쌓이기만 한다.
    timeout = 10

    def log_message(self, *args):
        pass  # 조용히

    # ---- 응답 헬퍼 ----
    def _json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        # /api/samples 는 38,000건이 넘어 12MB 가 나온다. gzip 이면 40배 줄어든다.
        # 작은 응답(라벨 저장 등)은 압축이 오히려 손해라 임계값을 둔다.
        encoding = None
        if len(body) > 1024 and "gzip" in self.headers.get("Accept-Encoding", ""):
            body = gzip.compress(body, 6)
            encoding = "gzip"
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if encoding:
            self.send_header("Content-Encoding", encoding)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.end_headers()
        self.wfile.write(body)

    def _bytes(self, body, content_type, status=200, cache=False):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if cache:
            # URL 에 ?v=<mtime> 이 붙어 있으므로 오래 캐시해도 안전하다
            self.send_header("Cache-Control", IMG_CACHE_CONTROL)
        else:
            # index.html / JSON 은 절대 캐시하지 않는다 (예전 화면·데이터 방지)
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
        self.end_headers()
        self.wfile.write(body)

    def _sample_status(self, s):
        lab = label_get(s)
        return {
            "idx": s["idx"],
            # group 은 서버 기본 순서. 사이드바는 아래 필드로 순서를 바꿔 가며 직접 조립한다.
            "group": s["group"],
            "src_label": s["src_label"],
            "sample_id": s["sample_id"],
            # ★project_id (2026-09-21) — 같은 sample_id·약제가 **접종량이 다른 두 시험**으로
            #   두 번 들어오는 경우가 있다(SNUH_2019 ↔ SNUH_2019_PBC_NX · d170 검체 3,739 중 160).
            #   목록에서 어느 시험인지 못 가르면 판독이 엉뚱한 패널에 달린다.
            "project_id": s["project_id"],
            "organism_group": s["organism_group"],
            "microbial_id": s["microbial_id"],
            "antimicrobial": s["antimicrobial"],
            "labeled": bool(lab and lab.get("choice")),
            "human_mic": lab["human_mic"] if lab else "",
            "choice": lab["choice"] if lab else "",
            "ambiguous": bool(lab and lab.get("ambiguous")),
            "TE": bool(lab and lab.get("TE")),
            "TE_wells": (lab.get("TE_wells") if lab else []) or [],
            # 이 샘플이 속한 서브셋들. 사이드바 "이것만 보기" 필터가 쓴다.
            "subsets": s["subsets"],
            # ★bmd 유무(2026-09-14) — 사이드바 "bmd 있는 것만" 체크박스가 쓴다.
            #   소스 6,020 중 2,483(41%)이 bmd 결측이고 **프로젝트 단위로 갈린다**
            #   (202408_KNUH·HEGP_2022 0% · KUMC_2025 6% vs SNUH_2019 99.5%).
            #   bmd 가 없으면 화면의 `bmd · 운영 · 구조모델` 세 칸이 다 비어 교차검증이 안 된다.
            #   ⚠소스에서 빼지는 않는다 — 정답이 없는 검체라 사람 라벨의 가치는 오히려 크다.
            "has_bmd": bool(str(s.get("bmd_mic") or "").strip()),
        }

    # ---- GET ----
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            with open(INDEX_HTML, "rb") as f:
                self._bytes(f.read(), "text/html; charset=utf-8")
            return

        if path == "/api/subsets":
            self._json({
                "subsets": [
                    {"id": sid,
                     "label": SUBSET_LABELS.get(sid, sid),
                     "count": sum(1 for x in SAMPLES if sid in x["subsets"])}
                    # ★그룹 → 라벨 순 정렬. 접두어(VME/운영비교/궤적/기술오류)로 묶여 보이고
                    #   "(옛 기준)" 은 맨 아래로 간다.
                    #   건수는 UI 가 붙이므로 라벨에 적지 않는다(옛 수치가 남는 사고를 막는다).
                    for sid in sorted(SUBSETS, key=_subset_order)
                ]
            })
            return

        if path == "/api/samples":
            total = len(SAMPLES)
            done = count_done()
            self._json(
                {
                    "version": SOURCE_VERSION,
                    "total": total,
                    "done": done,
                    "samples": [self._sample_status(s) for s in SAMPLES],
                }
            )
            return

        if path == "/api/resolve":
            self._json(
                resolve_sample(
                    qs.get("sample_id", [""])[0],
                    qs.get("antimicrobial", [""])[0],
                    qs.get("project_id", [""])[0],
                )
            )
            return

        if path == "/api/sample":
            try:
                idx = int(qs.get("idx", ["-1"])[0])
                s = SAMPLES_BY_IDX[idx]
            except (ValueError, KeyError):
                self._json({"error": "invalid idx"}, 400)
                return
            lab = label_get(s)
            # 다음 샘플들을 백그라운드에서 미리 추출.
            # next=1,2,3 이 오면 사이드바에 실제로 보이는 다음 순서를 쓴다.
            nxt = [int(t) for t in qs.get("next", [""])[0].split(",") if t.strip().isdigit()]
            if nxt:
                prefetch_idxs(nxt)
            else:
                schedule_prefetch(idx)
                nxt = list(range(idx + 1, min(idx + 1 + PREFETCH_AHEAD, len(SAMPLES))))
            # 브라우저가 다음 샘플 이미지를 미리 받아 둘 수 있게 URL 을 실어 보낸다.
            # 이미 캐시된 것만 넣으므로 추가 왕복도, 추출 대기도 없다.
            warm = []
            for j in nxt[:PREFETCH_WARM]:
                s_next = SAMPLES_BY_IDX.get(j)
                if s_next:
                    warm.extend(cached_cell_urls(s_next))
            try:
                layout = ensure_cells(s)
            except Exception as e:  # noqa: BLE001
                self._json(
                    {
                        "idx": idx,
                        "project_id": s["project_id"],
                        "sample_id": s["sample_id"],
                        # ★pkey — 클라이언트가 저장 시 되돌려 보내 stale idx 를 막는다.
                        #   4중(sample_dir_id 포함) — 두 번 시험된 검체를 구분한다.
                        "pkey": (f'{s["project_id"]}|{s["sample_id"]}|{s["antimicrobial"]}'
                                 f'|{s.get("sample_dir_id") or ""}'),
                        "microbial_id": s["microbial_id"],
                        "antimicrobial": s["antimicrobial"],
                        "bmd_mic": s["bmd_mic"],
                        "bmd_choice": s["bmd_choice"],
                        "ref_our": s.get("ref_our", ""),
                        "ref_op": s.get("ref_op", ""),
                        "ref_thr": s.get("ref_thr", ""),
                        "ambiguous": bool(lab and lab.get("ambiguous")),
                        "TE": bool(lab and lab.get("TE")),
            "TE_wells": (lab.get("TE_wells") if lab else []) or [],
                        "error": str(e),
                    },
                    200,
                )
                return
            hi = _fmt_num(2.0 * float(s["concentrations"][-1]))
            self._json(
                {
                    "idx": idx,
                    "project_id": s["project_id"],
                    "sample_id": s["sample_id"],
                    # ★pkey — 저장 시 되돌려 보내 stale idx 를 막는다(4중: 두 번 시험 구분)
                    "pkey": (f'{s["project_id"]}|{s["sample_id"]}|{s["antimicrobial"]}'
                             f'|{s.get("sample_dir_id") or ""}'),
                    "microbial_id": s["microbial_id"],
                    "antimicrobial": s["antimicrobial"],
                    "concentrations": s["concentrations"],
                    "time_len": layout["time_len"],
                    # ★기본 표시 범위(t0~t6). 프론트가 이걸로 자른다.
                    "time_len_default": layout.get("time_len_default"),
                    "rows": layout["rows"],
                    # 모델 MIC — 사람 판독과 대조용(참고 표시)
                    "op_mic": layout.get("op_mic"),
                    "cdn_mic": layout.get("cdn_mic"),
                    "our_name": layout.get("our_name"),
                    # ★구조모델 값이 없는 사유(EN 전용 / 미추론)
                    "cdn_note": layout.get("cdn_note"),
                    # ★dynamic(패널 단위) — EN route 만. 6h 와 **나란히** 보여준다.
                    "dynp_mic": layout.get("dynp_mic"),
                    "dynp_sir": layout.get("dynp_sir"),
                    "dynp_t": layout.get("dynp_t"),
                    "dynp_steps": layout.get("dynp_steps"),
                    "all_growth_label": f">={hi}",
                    "bmd_mic": s["bmd_mic"],
                    "bmd_choice": s["bmd_choice"],
                    "human_mic": lab["human_mic"] if lab else "",
                    "choice": lab["choice"] if lab else "",
                    # ★dynamic 기준 판독(별도 칸) — 6h 판독을 덮지 않는다
                    "human_mic_dyn": (lab.get("human_mic_dyn") if lab else "") or "",
                    "choice_dyn": (lab.get("choice_dyn") if lab else "") or "",
                    "ambiguous_dyn": bool(lab and lab.get("ambiguous_dyn")),
                    # ★3구조 dynamic 판정 + 정지시각(표시용). 값이 여러 개면 시드마다 다름.
                    "pred3": PRED3.get((s["project_id"], s["sample_id"], s["antimicrobial"]), {}),
                    "trail": TRAIL.get((s["project_id"], s["sample_id"], s["antimicrobial"]), {}),
                    "dyn_t": (DYN_STOP.get((s["project_id"], s["sample_id"])) or {}).get("t", ""),
                    "ambiguous": bool(lab and lab.get("ambiguous")),
                    "TE": bool(lab and lab.get("TE")),
            "TE_wells": (lab.get("TE_wells") if lab else []) or [],
                    "prefetch": warm,
                }
            )
            return

        if path.startswith("/static/cells/"):
            rel = path[len("/static/cells/") :]
            rel = urllib.parse.unquote(rel)
            fp = os.path.normpath(os.path.join(CELLS_DIR, rel))
            if not fp.startswith(CELLS_DIR + os.sep) or not os.path.isfile(fp):
                self._bytes(b"", "image/png", 404)
                return
            st = os.stat(fp)
            etag = f'"{int(st.st_mtime)}-{st.st_size}"'
            # 브라우저가 재검증할 때(Ctrl+R 등) 본문 전송을 통째로 없앤다.
            if self.headers.get("If-None-Match") == etag:
                self.send_response(304)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", IMG_CACHE_CONTROL)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(st.st_size))
            self.send_header("Cache-Control", IMG_CACHE_CONTROL)
            self.send_header("ETag", etag)
            self.end_headers()
            # 통째로 read() 하지 않고 흘려보낸다 (GIL 점유·메모리 할당 감소)
            with open(fp, "rb") as f:
                shutil.copyfileobj(f, self.wfile)
            return

        self._bytes(b"Not Found", "text/plain", 404)

    # ---- POST ----
    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        # keep-alive 에서는 본문을 끝까지 읽지 않으면 남은 바이트가 다음 요청의 시작으로
        # 해석돼 연결이 어긋난다. 경로를 따지기 전에 먼저 비워 둔다.
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)

        if parsed.path not in ("/api/label", "/api/flags", "/api/unlabel"):
            self._json({"error": "not found"}, 404)
            return

        try:
            data = json.loads(raw or b"{}")
            idx = int(data["idx"])
            s = SAMPLES_BY_IDX[idx]
        except (ValueError, KeyError, json.JSONDecodeError):
            self._json({"error": "invalid payload"}, 400)
            return

        # ★idx 는 소스 순번이라 소스를 다시 만들면 통째로 밀린다.
        #   열어 둔 탭이 옛 idx 로 저장하면 **다른 패널에 라벨이 붙는다**(2026-09-08 실제 발생).
        #   그래서 클라이언트가 보낸 패널 신원(pkey)·소스 버전을 대조하고, 어긋나면 거부한다.
        # ★pkey 도 4중(2026-09-11) — 두 번 시험된 검체(23패널)는 3중으로 구분되지 않아
        #   가드가 뚫린다. 구본 클라이언트(3중 pkey)는 앞 3칸만 비교해 호환한다.
        pkey = data.get("pkey")
        want = (f'{s["project_id"]}|{s["sample_id"]}|{s["antimicrobial"]}'
                f'|{s.get("sample_dir_id") or ""}')
        if pkey and pkey.count("|") == 2:                 # 구본 3중 pkey
            want = "|".join(want.split("|")[:3])
        if pkey and pkey != want:
            self._json({"error": "stale",
                        "message": "소스가 바뀌어 순번이 밀렸습니다. 새로고침 후 다시 라벨하세요.",
                        "expected": want, "got": pkey}, 409)
            return
        ver = data.get("version")
        if ver and ver != SOURCE_VERSION:
            self._json({"error": "stale",
                        "message": "소스가 갱신됐습니다. 새로고침 후 다시 라벨하세요."}, 409)
            return

        if parsed.path == "/api/flags":
            self._handle_flags(idx, s, data)
            return

        if parsed.path == "/api/unlabel":
            self._handle_unlabel(idx, s, data)
            return

        # /api/label — MIC 라디오 선택
        try:
            choice = str(data["choice"])
            mic = choice_to_mic(s, choice)
        except (KeyError, ValueError) as e:
            self._json({"error": str(e)}, 400)
            return

        # ★basis — ''(기본=6h 기준) | 'dyn'(dynamic 기준). 서로 덮지 않는다.
        sfx = "_dyn" if str(data.get("basis", "")) == "dyn" else ""
        with _lock:
            entry = get_entry(s)
            entry["human_mic" + sfx] = mic
            entry["choice" + sfx] = choice
            save_labels()
            done = count_done()

        self._json({"ok": True, "idx": idx, "human_mic": mic, "choice": choice,
                    "basis": sfx.lstrip("_"), "done": done})

    def _handle_unlabel(self, idx, s, data=None):
        """저장된 MIC를 지운다. ambiguous/TE 플래그도 없으면 항목 자체를 제거."""
        key = label_key(s)
        sfx = "_dyn" if str((data or {}).get("basis", "")) == "dyn" else ""
        with _lock:
            entry = get_entry(s)
            entry["human_mic" + sfx] = ""
            entry["choice" + sfx] = ""
            # ★두 기준 모두 비고 플래그도 없을 때만 항목 제거
            if (not entry["ambiguous"] and not entry["TE"]
                    and not entry.get("human_mic") and not entry.get("human_mic_dyn")
                    and not entry.get("ambiguous_dyn")):
                del LABELS[key]
            save_labels()
            done = count_done()

        self._json({"ok": True, "idx": idx, "human_mic": "", "choice": "", "done": done})

    def _handle_flags(self, idx, s, data):
        """ambiguous / TE 체크박스 갱신. 플래그·MIC 모두 없으면 항목 제거."""
        key = label_key(s)
        with _lock:
            entry = get_entry(s)
            if "ambiguous" in data:
                entry["ambiguous"] = bool(data["ambiguous"])
            if "ambiguous_dyn" in data:
                entry["ambiguous_dyn"] = bool(data["ambiguous_dyn"])
            if "TE" in data:
                entry["TE"] = bool(data["TE"])
            # ★웰 단위 TE — {"te_well": "c0", "on": true} 로 한 칸씩 토글한다.
            if "te_well" in data:
                w = str(data["te_well"])
                cur = set(entry.get("TE_wells") or [])
                cur.add(w) if data.get("on") else cur.discard(w)
                entry["TE_wells"] = sorted(cur, key=lambda t: (t[0], int(t[1:] or 0)))
            amb, te = entry["ambiguous"], entry["TE"]
            wells = entry.get("TE_wells") or []
            if not entry["choice"] and not amb and not te and not wells:
                del LABELS[key]
            save_labels()
            done = count_done()

        self._json({"ok": True, "idx": idx, "ambiguous": amb, "TE": te,
                    "TE_wells": wells, "done": done})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    # 샘플 하나를 열면 셀 이미지 49~70개가 한꺼번에 몰린다. 기본값 5 는 너무 작다.
    request_queue_size = 128

    def handle_error(self, request, client_address):
        # 브라우저가 프리페치나 화면 전환 중에 전송 중인 요청을 끊는 건 정상이다.
        # 기본 구현은 이걸 전부 스택트레이스로 찍어서 콘솔을 덮어 버린다.
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def main():
    for src in SOURCES:
        n = sum(1 for s in SAMPLES if s["src_id"] == src["id"])
        done = sum(
            1
            for s in SAMPLES
            if s["src_id"] == src["id"] and (label_get(s) or {}).get("choice")
        )
        print(f"[human-labeling] {src['label']}: {done}/{n}")
    print(f"[human-labeling] samples: {len(SAMPLES)}  labeled: {count_done()}")
    print(f"[human-labeling] CSV: {CSV_PATH}")
    print(f"[human-labeling] prefetch: {PREFETCH_AHEAD} ahead / {PREFETCH_WORKERS} workers")
    print(f"[human-labeling] http://localhost:{PORT}")
    start_prefetch_workers()
    Server(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
