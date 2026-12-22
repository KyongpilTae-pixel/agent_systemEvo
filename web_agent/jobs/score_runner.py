"""채점 작업 실행기 — agent 의 score_run 도구가 별도 프로세스(채점 전용 venv)로 띄운다.

    python score_runner.py <job_dir>

job_dir/job.json 을 읽어
  ① 패널표 조립 (장비 결과 _report.csv 폴더 → drastUtils 정본 파서, 또는 이미 만든 표)
  ② 목적별 정본 평가기 실행 (전부 drastUtils 의 받은 커밋 사본 — 판정 로직을 여기서 새로 만들지 않는다)
  ③ job_dir 에 panels.csv · cells.csv · result.json · 평가기 원본 xlsx 를 쓴다.
상태는 status.json (running → done | error). 입력(NAS)은 읽기만 한다.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
import warnings

warnings.filterwarnings("ignore")

JOB = os.path.abspath(sys.argv[1])
SPEC = json.load(open(os.path.join(JOB, "job.json"), encoding="utf-8"))
CODE = SPEC["code_dir"]                      # drastUtils@<commit> 사본
sys.path[:0] = [CODE, os.path.dirname(CODE), os.path.join(CODE, "imageViewer")]   # evaluator 가 "from drastUtils import …" 를 쓴다 → CODE 폴더명은 drastUtils

import pandas as pd  # noqa: E402

SIR_ONLY = {"HLG", "HLS", "CXS", "ESBL"}
SKIP_DIRS = {"thumbnail", "unused", "daily_qc", "neuralnetreports", "results", "result"}
LOG = open(os.path.join(JOB, "log.txt"), "a", encoding="utf-8")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=LOG, flush=True)


def status(state, **kw):
    json.dump({"state": state, "t": time.time(), **kw}, open(os.path.join(JOB, "status.json"), "w", encoding="utf-8"),
              ensure_ascii=False)


# ───────────────────────────── ① 패널표 ─────────────────────────────
def find_reports(root: str, max_depth: int = 3) -> list[tuple[str, str]]:
    """<sample_id_long>\\<sample_id_long>_report.csv 를 찾는다 (thumbnail·unused·Daily_QC 제외)."""
    out, base = [], root.rstrip("\\/").count(os.sep)
    for dp, dns, fns in os.walk(root, onerror=lambda e: None):
        if dp.count(os.sep) - base >= max_depth:
            dns[:] = []
        dns[:] = [d for d in dns if d.lower() not in SKIP_DIRS and not d.startswith(("@", "#", "."))]
        name = os.path.basename(dp)
        f = f"{name}_report.csv"
        if f in fns:
            out.append((os.path.join(dp, f), name))
            dns[:] = []                       # 검체 폴더 안은 더 내려가지 않음
    return sorted(out, key=lambda x: x[1])


def panels_from_reports(roots: list[str], version: str) -> tuple[pd.DataFrame, dict]:
    import drast_db as DB                     # drastUtils 정본: 약어·균명 DB
    from parse_reports import parse_report_csv  # drastUtils 정본: _report.csv 파서
    dbver = "2.5" if version == "2.5" else "evo"
    rows, bad = [], []
    for root in roots:
        reps = find_reports(root)
        log(f"{root}: report {len(reps)}개")
        for path, sid_long in reps:
            try:
                for r in parse_report_csv(path, sid_long):
                    r["project_id"] = os.path.basename(root.rstrip("\\/"))
                    rows.append(r)
            except Exception as e:  # noqa: BLE001
                bad.append(f"{sid_long}: {e}")
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("읽은 _report.csv 가 없음 — 경로 확인")
    am = {a: DB.get_anti_abbr(a, dbver) for a in df.antimicrobial_long.unique()}
    sp = {o: DB.get_bacteria_short_name(o, dbver) for o in df.microbial_id_long.unique()}
    ge = {o: DB.get_bacteria_genus(o, dbver) for o in df.microbial_id_long.unique()}
    df["antimicrobial"] = df.antimicrobial_long.map(am)
    df["microbial_id"] = df.microbial_id_long.map(sp)
    df["genus"] = df.microbial_id_long.map(ge)
    df["decision_time"] = df.time_to_result
    df["drast_mic"] = df.drast_mic.replace({"": pd.NA})
    df["drast_sir"] = df.drast_sir.replace({"": pd.NA})
    info = {
        "검체수": int(df.sample_id_long.nunique()),
        "패널수": int(len(df)),
        "읽기실패": bad[:20], "읽기실패_수": len(bad),
        "약어_매핑실패": sorted(a for a, b in am.items() if a == b),
        "균명_매핑실패": sorted(o for o, g in ge.items() if not g),
        "같은_sample_id_여러검체": int((df.drop_duplicates("sample_id_long").sample_id.value_counts() > 1).sum()),
        "TE_검체수": int(df[df.TE.astype(str).str.strip().isin(["", "0"]) == False]  # noqa: E712
                        .sample_id_long.nunique()),
        "MIC_결측_패널": int(df.drast_mic.isna().sum()),
    }
    return df, info


def read_table(path: str) -> pd.DataFrame:
    p = path.lower()
    if p.endswith(".parquet"):
        return pd.read_parquet(path).astype("string").astype(object)
    if p.endswith((".xlsx", ".xls")):
        xl = pd.ExcelFile(path)
        sh = next((s for s in ("all_cases", "raw data", "Raw data") if s in xl.sheet_names), xl.sheet_names[0])
        log(f"시트 {sh}")
        return pd.read_excel(path, sheet_name=sh, dtype=str)
    for enc in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(path, dtype=str, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise RuntimeError("표 파일을 읽지 못함")


def attach_bmd(df: pd.DataFrame, bmd_path: str) -> tuple[pd.DataFrame, dict]:
    b = read_table(bmd_path)
    need = {"sample_id", "antimicrobial", "bmd_mic"}
    if not need <= set(b.columns):
        raise RuntimeError(f"BMD 표에 필요한 열 없음: {sorted(need - set(b.columns))}")
    keep = [c for c in ("sample_id", "antimicrobial", "bmd_mic", "bmd_sir", "organism_group") if c in b.columns]
    b = b[keep].drop_duplicates(["sample_id", "antimicrobial"])
    df = df.drop(columns=[c for c in keep[2:] if c in df.columns]).merge(b, on=["sample_id", "antimicrobial"], how="left")
    return df, {"BMD_붙은_패널": int(df.bmd_mic.notna().sum()), "BMD_없는_패널": int(df.bmd_mic.isna().sum())}


def mic_for_site_eval(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """재현성·분석적 평가기 입력 규약 (정본 Reproducibility_summary.xlsx 와 같게):
    조합약제 MIC 는 앞 숫자만('16/8'→'16'), 스크리닝(NEG/POS) 약제는 MIC 비움. 원값은 drast_mic_raw 에 보존."""
    x = df.copy()
    x["drast_mic_raw"] = x.drast_mic
    s = x.drast_mic.astype("string")
    combo = s.str.contains("/", na=False)
    x.loc[combo, "drast_mic"] = s[combo].str.split("/").str[0]
    nonnum = ~x.drast_mic.astype("string").str.fullmatch(r"[<>=]*\s*[0-9.]+", na=True)
    x.loc[nonnum | x.antimicrobial.isin(SIR_ONLY), "drast_mic"] = pd.NA
    return x, {"조합약제_앞숫자만": int(combo.sum()), "MIC_비움(스크리닝·비수치)": int((nonnum | x.antimicrobial.isin(SIR_ONLY)).sum())}


# ───────────────────────────── ② 평가 ─────────────────────────────
def patch_evalEA():
    """BMD 이진분수 표기(0.125 vs 0.12) 를 불일치로 세는 함정 보정 — qnt_algorithm claudeCode/patched_mics.py 와 동일.
    원본 evalEA 가 True 면 그대로, False 일 때만 수치 log2 거리 ≤ 1.10 을 추가 인정(원본의 상위집합)."""
    import mics
    if getattr(mics.Mic.evalEA, "_qnt_patched", False):
        return
    orig = mics.Mic.evalEA

    def bare(s):
        if any(op in s for op in ("<", ">", "=")):
            return False
        try:
            float(s)
            return True
        except (TypeError, ValueError):
            return False

    def patched(self, micBMD):
        try:
            if orig(mics.Mic(self.string), micBMD):
                return True
        except Exception:  # noqa: BLE001
            pass
        if self.string in (mics.NULL, None) or micBMD in (mics.NULL, None):
            return False
        s, b = str(self.string).split("/")[0], str(micBMD).split("/")[0]
        if not (bare(s) and bare(b)):
            return False
        s, b = float(s), float(b)
        return s > 0 and b > 0 and abs(math.log2(s) - math.log2(b)) <= 1.10

    patched._qnt_patched = True
    mics.Mic.evalEA = patched


def score_fda(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    patch_evalEA()
    import evaluator as EV
    grp = ["organism_group" if "organism_group" in df.columns else "genus", "antimicrobial"]
    m = df[~df.antimicrobial.isin(SIR_ONLY) & df.drast_mic.notna() & df.bmd_mic.notna()
           & df.drast_sir.notna() & df.get("bmd_sir", pd.Series(index=df.index, dtype=object)).notna()].copy()
    out = []
    if len(m):
        d = EV.evaluateMics(m, micName="drast_mic", bmdMicName="bmd_mic", sirName="drast_sir", bmdSirName="bmd_sir")
        s = EV.summaryMics(d, grp)
        s["FDA_fail_list"] = s.apply(EV.getFDA_passFail, axis=1)   # 예외규칙 미적용(우리 PASS 정의)
        s["track"] = "MIC"
        out.append(s)
    n = df[df.antimicrobial.isin(SIR_ONLY) & df.drast_sir.notna() & df.get("bmd_sir", pd.Series(index=df.index, dtype=object)).notna()].copy()
    if len(n):
        d = EV.evaluateNegPos(n, sirName="drast_sir", bmdSirName="bmd_sir")
        s = EV.summarySir(d, grp)

        def fail(r):
            e = [k for k, c in (("CA", r.NegPosMatchp < 0.9), ("Sensitivity", r.TruePOSp < 0.95),
                                ("Specificity", r.TrueNEGp < 0.95)) if c]
            return ",".join(e) if e else "PASS"
        s["FDA_fail_list"] = s.apply(fail, axis=1)
        s["track"] = "SIR(NEG/POS)"
        out.append(s)
    if not out:
        raise RuntimeError("채점할 패널 없음 — drast_mic·bmd_mic·drast_sir·bmd_sir 가 모두 있는 행이 0")
    cells = pd.concat(out, ignore_index=True)
    cells["PASS"] = cells.FDA_fail_list == "PASS"
    head = {"기준": "FDA (EA≥90·CA≥90·VME≤1.5%·ME≤3%·minor≤10%, 예외규칙 미적용, evalEA 표기보정 적용)",
            "셀_단위": grp, "셀수": int(len(cells)), "PASS_셀": int(cells.PASS.sum()),
            "MIC_트랙_패널": int(len(m)), "SIR_트랙_패널": int(len(n)),
            "분모_제외": "drast_mic·bmd_mic·drast_sir·bmd_sir 중 결측 행 제외"}
    return cells, head


def run_script(script: str, args: list[str]) -> subprocess.CompletedProcess:
    cp = subprocess.run([sys.executable, script, *args], capture_output=True, text=True, cwd=os.path.dirname(script),
                        encoding="utf-8", errors="replace", timeout=1800)
    log(f"$ {os.path.basename(script)} → rc {cp.returncode}\n{cp.stdout[-3000:]}\n{cp.stderr[-3000:]}")
    return cp


def score_ivdr(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    f = os.path.join(JOB, "ivdr_input.xlsx")
    df.to_excel(f, sheet_name="all_cases", index=False)
    cp = run_script(os.path.join(CODE, "evaluate_bias", "evaluate_bias.py"),
                    ["--summary_file", f, "--output_dir", JOB, "--output_file_name", "IVDR_Bias"])
    o = os.path.join(JOB, "IVDR_Bias.xlsx")
    if not os.path.exists(o):
        raise RuntimeError("evaluate_bias 실패: " + (cp.stderr or cp.stdout)[-800:])
    xl = pd.ExcelFile(o)
    cells = pd.read_excel(o, sheet_name=xl.sheet_names[0])
    head = {"기준": "IVDR — 농도≥3개: EA≥90 & |bias|≤30 (bias 는 on-scale≥25 일 때만 판정) / NEG·POS·농도≤2: Sens·Spec≥95",
            "평가기": "drastUtils/evaluate_bias/evaluate_bias.py (눈금 bmd_plates_compositions_for_25.xlsx)",
            "출력_시트": xl.sheet_names, "셀수": int(len(cells))}
    return cells, head


def score_repro(df: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, dict]:
    import reproducibility as R
    res = R.evaluate(df, mode=mode, output_dir=os.path.join(JOB, "repro"),
                     official_script=os.path.join(CODE, "evaluate_analytical", "evaluate_reproducibility.py"),
                     python_bin=sys.executable)
    ax = getattr(res, mode)
    cells = ax.rows.copy()
    head = {"기준": ("FDA: 공통 n≥90 · best≥95% · worst≥90%" if mode == "fda" else "IVDR: 공통 n≥90 · best≥95%")
            + " — 약제마다 Site1/2/3/All 4행 모두 만족해야 PASS",
            "PASS_약제": ax.pass_count, "약제수": ax.n_drugs, "margin": ax.margin, "margin_worst": ax.margin_worst,
            "margin_eff": ax.margin_eff, "표본부족_행(n<90)": ax.small_n, "전체_행": ax.n_rows,
            "blocked_by_n": ax.blocked_by_n, "worst": ax.worst,
            "약제별": ax.drugs.to_dict("records")}
    if ax.blocked_by_n:
        head["주의"] = "절반 넘는 행이 n<90 — 탈락 주원인이 성적이 아니라 표본 부족"
    return cells, head


ANALYTICAL = {
    "analytical_stability": ("evaluate_sample_stability.py", "Sample_Stability_summary", "FDA_Analytical_Sample_Stability"),
    "analytical_bcbe": ("evaluate_blood_culture_bottle_equivalence.py", "Blood_Culture_Bottle_Equivalence_summary",
                        "FDA_Analytical_Blood_Culture_Bottle_Equivalence"),
    "analytical_ia": ("evaluate_interfering_antibiotics.py", "Interfering_Antibiotics_summary",
                      "FDA_Analytical_Interfering_Antibiotics"),
    "analytical_is": ("evaluate_interfering_substances.py", "Interfering_Substances_summary",
                      "FDA_Analytical_Interfering_Substances"),
}


def score_analytical(df: pd.DataFrame, purpose: str) -> tuple[pd.DataFrame, dict]:
    script, summ, ev = ANALYTICAL[purpose]
    x = df.copy()
    if purpose == "analytical_bcbe" and "EA" not in x.columns:
        raise RuntimeError("BCBE 평가기는 수집 단계에서 만든 EA 열(참조 대비 일치)을 그대로 평균낸다 — 장비 결과만으로는 채점 불가. EA 열이 있는 표를 입력해야 함")
    for c in ("bmd_mic", "bmd_sir", "prediction_model", "MIC_diff_order", "EA"):   # IA·IS 평가기는 이 두 열을 통과만 시킨다
        if c not in x.columns:
            x[c] = pd.NA
    x = x[~x.antimicrobial.isin(SIR_ONLY)]           # 수치 MIC 만 (스크리닝 NEG/POS 제외)
    x.to_excel(os.path.join(JOB, summ + ".xlsx"), sheet_name="all_cases", index=False)
    cp = run_script(os.path.join(CODE, "evaluate_analytical", script), ["--output_dir", JOB])
    o = os.path.join(JOB, ev + ".xlsx")
    if not os.path.exists(o):
        raise RuntimeError(f"{script} 실패: " + (cp.stderr or cp.stdout)[-800:])
    xl = pd.ExcelFile(o)
    sh = "grouped_summary" if "grouped_summary" in xl.sheet_names else xl.sheet_names[0]
    cells = pd.read_excel(o, sheet_name=sh)
    head = {"기준": "기준(baseline) 조건 검체들의 MIC 중앙값 대비 ±1 희석 (BMD 아님). 입력이 장비 결과면 장비 MIC 기준", "평가기": f"drastUtils/evaluate_analytical/{script}",
            "출력_시트": xl.sheet_names, "요약_시트": sh, "행수": int(len(cells)),
            "주의": "기준 검체가 없는 균주는 평가기에서 자동 FAIL — 성적이 아니라 '기준 결측'. all_cases 시트에서 기준 중앙값이 빈 행을 확인할 것"}
    try:   # 기준 결측 행 수 (기준 중앙값 열이 비어 있는 행)
        ac = pd.read_excel(o, sheet_name="all_cases")
        mcol = next((c for c in ac.columns if c.lower().startswith("median")), None)
        if mcol:
            head["기준결측_행"] = int(ac[mcol].isna().sum())
            head["전체_행"] = int(len(ac))
            head["기준값_열"] = mcol
            if len(ac) and ac[mcol].isna().all():
                head["경고"] = ("모든 행의 기준 중앙값이 비었음 → 결과 전부 FAIL 은 성적이 아니라 기준 검체를 못 찾은 것. "
                              "sample_id 문법(대조군/조건 토큰 수) 확인")
    except Exception:  # noqa: BLE001
        pass
    if purpose == "analytical_ia":
        bt = df.sample_id.astype(str).str.split("-").str[1]
        head["병이름_분포"] = bt.value_counts().head(8).to_dict()
        if not bt.isin(["FA", "SA"]).any():
            head["경고_병이름"] = "정본 간섭항생제 평가기는 병 이름 FA/SA 만 인식 — 이 데이터엔 없어 기준 중앙값이 비고 전부 FAIL 로 나옴(평가기 문제)"
    return cells, head


# ───────────────────────────── main ─────────────────────────────
def main():
    status("running", step="패널표 조립")
    t0 = time.time()
    purpose, inp = SPEC["purpose"], SPEC["input"]
    if inp["kind"] == "reports":
        df, info = panels_from_reports(inp["paths"], SPEC["version"])
    else:
        df = read_table(inp["paths"][0])
        info = {"패널수": int(len(df)), "열": list(df.columns)[:40]}
    if SPEC.get("bmd_path"):
        df, bi = attach_bmd(df, SPEC["bmd_path"])
        info.update(bi)
    need = {"accuracy_fda": ["antimicrobial", "drast_mic", "drast_sir", "bmd_mic", "bmd_sir"],
            "accuracy_ivdr": ["antimicrobial", "drast_mic", "bmd_mic"],
            "reproducibility_fda": ["project_id", "sample_id", "genus", "microbial_id", "antimicrobial", "drast_mic",
                                    "drast_sir", "decision_time"]}
    need["reproducibility_ivdr"] = need["reproducibility_fda"]
    miss = [c for c in need.get(purpose, ["sample_id", "microbial_id", "antimicrobial", "drast_mic"]) if c not in df.columns]
    if miss:
        raise RuntimeError(f"패널표에 필수 열 없음: {miss}")
    suf = (SPEC.get("options") or {}).get("strip_sid_suffix")
    if suf:   # 평가기 sample_id 문법 맞춤 (예: 2.5 장비가 붙인 끝 '-E'). 계획에서 사용자 승인받은 경우만
        hit = df.sample_id.astype(str).str.endswith(suf)
        df["sample_id_orig"] = df.sample_id
        df.loc[hit, "sample_id"] = df.loc[hit, "sample_id"].astype(str).str[: -len(suf)]
        info["sample_id_끝_제거"] = {"접미사": suf, "적용_패널": int(hit.sum())}
    if purpose.startswith(("reproducibility_", "analytical_")):
        df, mi = mic_for_site_eval(df)
        info.update(mi)
    df.to_csv(os.path.join(JOB, "panels.csv"), index=False, encoding="utf-8-sig")
    log(f"패널 {len(df)}행")
    status("running", step="평가기 실행")
    if purpose == "accuracy_fda":
        cells, head = score_fda(df)
    elif purpose == "accuracy_ivdr":
        cells, head = score_ivdr(df)
    elif purpose.startswith("reproducibility_"):
        cells, head = score_repro(df, purpose.split("_")[1])
    elif purpose in ANALYTICAL:
        cells, head = score_analytical(df, purpose)
    else:
        raise RuntimeError(f"모르는 목적 {purpose}")
    cells.to_csv(os.path.join(JOB, "cells.csv"), index=False, encoding="utf-8-sig")
    result = {"job_id": SPEC["job_id"], "purpose": purpose, "version": SPEC["version"],
              "drastUtils_commit": SPEC["drastutils_commit"], "입력": inp, "bmd_path": SPEC.get("bmd_path", ""),
              "패널표": info, "채점": head, "소요_초": round(time.time() - t0, 1),
              "출력파일": sorted(os.listdir(JOB))}
    json.dump(result, open(os.path.join(JOB, "result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=str)
    status("done", sec=round(time.time() - t0, 1))
    log("완료")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        log(traceback.format_exc())
        status("error", error=f"{type(e).__name__}: {e}"[:1500])
        sys.exit(1)
