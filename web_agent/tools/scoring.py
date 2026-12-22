"""채점 실행 도구 (등급 C — CPU 계산, agent 전용 폴더 C:\\agent\\work 에만 쓴다. NAS 는 읽기만).

흐름 (승인 강제):
  score_plan  → 무엇을 어떻게 채점할지 계획만 만든다(입력 경로·검체 수·평가기 커밋·옵션). 실행 안 함.
  (사용자가 다음 메시지에서 승인)
  score_run   → 계획을 실행. ★계획을 만든 요청과 **다른 요청**이고, 그 요청의 사용자 메시지에
                 승인 표현이나 계획 ID 가 있어야만 돈다(같은 턴에 계획→실행 금지).
  score_result→ 끝난 작업의 결과(셀 표·주의사항)를 읽는다. score_jobs → 최근 작업 목록.

평가 로직은 전부 drastUtils(사내 git, 받은 커밋 그대로 사본)의 정본 평가기다. 실행기는 jobs/score_runner.py,
파이썬은 채점 전용 venv(SCORE_PYTHON; pandas 2.2 — 평가기가 검증된 버전).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tarfile
import time
import uuid
from pathlib import Path

from . import tool, CTX
from . import files as F
from . import gitrepo as G


HERE = Path(__file__).resolve().parent.parent
RUNNER = HERE / "jobs" / "score_runner.py"
ASSETS = HERE / "jobs" / "assets"
WORK = Path(os.environ.get("AGENT_WORK_DIR", r"C:\agent\work"))
JOBS = WORK / "jobs"
CODE = WORK / "code"
SCORE_PY = os.environ.get("SCORE_PYTHON", r"C:\agent\venv_score\Scripts\python.exe")
WAIT_SEC = int(os.environ.get("SCORE_WAIT_SEC", "100"))

PURPOSES = {
    "accuracy_fda": "accuracy — FDA 기준 셀(균종그룹×약제) 채점. BMD 필요",
    "reproducibility_fda": "재현성 — FDA 기준(n≥90·best≥95·worst≥90, 약제×site 4행)",
    "reproducibility_ivdr": "재현성 — IVDR 기준(n≥90·best≥95)",
    "analytical_stability": "분석적 — 검체 안정성(기준=무보관 검체 MIC 중앙값 ±1)",
    "analytical_ia": "분석적 — 간섭 항생제(기준 검체 중앙값 ±1)",
    "analytical_is": "분석적 — 간섭 물질(기준 검체 중앙값 ±1)",
    "analytical_bcbe": "분석적 — 혈액배양병 동등성 (수집 단계 EA 열이 있는 표만 가능)",
}
NOT_YET = {"accuracy_ivdr": "2.5 IVDR accuracy 정본 평가기(ivdr_accuracy25 — 2.5 학습 저장소)는 drastUtils 에 없어 아직 실행 불가. "
                            "drastUtils evaluate_bias.py 를 그대로 쓰면 3.0 눈금(_for_fda)·3.0 truncation 이 적용돼 가짜 bias 가 나온다"}
APPROVE = re.compile(r"(네|예|응|그래|좋아|진행|실행|돌려|해줘|해 줘|승인|ok|okay|yes|go)", re.I)
SAMPLE_DIR = re.compile(r"^(.+)_(\d{12})$")
SKIP = {"unused", "daily_qc", "thumbnail"}


def _jobs_dir(sub: str = "") -> Path:
    d = JOBS / sub if sub else JOBS
    d.mkdir(parents=True, exist_ok=True)
    return d


def _guess_version(disp: str) -> str:
    s = disp.lower()
    if "evo" in s:
        return "3.0"
    if re.search(r"(^|[^a-z0-9])(s26|e27|s27)([^a-z0-9]|$)", s) or "_25" in s or "2.5" in s:
        return "2.5"
    return ""


def _scan_samples(real: Path, limit_sec: float = 25) -> tuple[list[str], list[str], int]:
    """검체 폴더(<sample_id>_<12자리시각>) 를 2단계까지 훑는다. 반환: (검체폴더명들, 상위 하위폴더 목록, 제외 폴더 수)."""
    t0, found, subs, skipped = time.time(), [], [], 0
    stack = [(real, 0)]
    while stack and time.time() - t0 < limit_sec:
        d, depth = stack.pop()
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            if not e.is_dir():
                continue
            low = e.name.lower()
            if low in SKIP or low.startswith(("@", "#", ".")) or low.endswith("_qc"):
                skipped += 1
                continue
            if SAMPLE_DIR.match(e.name):
                found.append(e.name)
            elif depth < 2:
                if depth == 0:
                    subs.append(e.name)
                stack.append((Path(e.path), depth + 1))
    return found, subs, skipped


def _suffix_hint(names: list[str]) -> str:
    """검체 sample_id 가 모두 같은 '-X'(대문자 1~2자) 로 끝나면 그 접미사 — 2.5 장비 표시('-E' 등) 후보."""
    ids = [SAMPLE_DIR.match(n).group(1) for n in names]
    tails = {i.rsplit("-", 1)[-1] for i in ids if "-" in i}
    if len(ids) >= 3 and len(tails) == 1:
        t = tails.pop()
        if re.fullmatch(r"[A-Z]{1,2}", t):
            return "-" + t
    return ""


@tool("score_plan",
      "채점(평가) 계획을 만든다 — 실행은 하지 않는다. 장비가 이미 낸 결과(검체 폴더들의 _report.csv) 또는 패널 표 파일을 "
      "목적별 정본 평가기(drastUtils)로 채점하는 계획: 입력 검체 수·버전·평가기 커밋·옵션을 보여준다. "
      "★결과를 사용자에게 보여주고 승인을 받은 뒤(다음 메시지) score_run(plan_id) 을 부른다. purpose: "
      + " · ".join(f"{k}={v}" for k, v in PURPOSES.items()),
      {"type": "object",
       "properties": {
           "purpose": {"type": "string", "enum": list(PURPOSES) + list(NOT_YET)},
           "path": {"type": "string", "description": "NAS 경로. 검체 폴더들을 담은 폴더(예: V:\\MBDTeam\\2026_Reproducibility_evo_v27) "
                                                     "또는 패널 표 파일(.xlsx 시트 all_cases / .csv / .parquet)"},
           "version": {"type": "string", "enum": ["", "3.0", "2.5"], "description": "비우면 경로 이름으로 추정(evo=3.0, S26·E27·S27=2.5)"},
           "bmd_path": {"type": "string", "description": "accuracy 용 BMD 표(열 sample_id, antimicrobial, bmd_mic, bmd_sir[, organism_group]). 입력 표에 이미 있으면 비움"},
           "strip_sid_suffix": {"type": "string", "description": "sample_id 끝 접미사 제거(평가기 문법 맞춤). 'auto'=감지되면 제안, ''=안 함, 예 '-E'"},
       },
       "required": ["purpose", "path"]}, grade="C")
def score_plan(purpose: str, path: str, version: str = "", bmd_path: str = "", strip_sid_suffix: str = "auto"):
    if purpose in NOT_YET:
        return {"실행_가능": False, "이유": NOT_YET[purpose]}
    if purpose not in PURPOSES:
        raise ValueError(f"모르는 purpose: {purpose} — 가능: {', '.join(PURPOSES)}")
    disp, real = F._resolve(path)
    if not real.exists():
        raise ValueError(f"경로 없음: {disp}")
    version = version or _guess_version(disp)
    if not version:
        raise ValueError("버전(3.0/2.5)을 경로에서 알 수 없음 — version 을 지정")
    plan: dict = {"purpose": purpose, "설명": PURPOSES[purpose], "version": version, "입력_표시경로": disp}
    warn = []
    if real.is_dir():
        names, subs, skipped = _scan_samples(real)
        if not names:
            raise ValueError(f"{disp} 아래(2단계)에서 검체 폴더(<sample_id>_<YYYYMMDDhhmm>)를 못 찾음. 하위 폴더: {subs[:15]}")
        plan["input"] = {"kind": "reports", "paths": [str(real)]}
        plan["검체_폴더수"] = len(names)
        plan["예시_sample_id"] = sorted({SAMPLE_DIR.match(n).group(1) for n in names})[:8]
        plan["제외_폴더(unused·Daily_QC·_QC·Thumbnail)"] = skipped
        hint = _suffix_hint(names)
        if strip_sid_suffix == "auto":
            strip_sid_suffix = hint if (hint and purpose.startswith("analytical_")) else ""
            if hint and strip_sid_suffix:
                warn.append(f"모든 sample_id 가 '{hint}' 로 끝남 — 평가기 문법(대조군/조건 토큰 수)에 맞추려면 제거 필요. "
                            f"계획에 '제거'로 넣었음. 원치 않으면 strip_sid_suffix='' 로 다시 계획")
            elif hint:
                warn.append(f"모든 sample_id 가 '{hint}' 로 끝남 (재현성 평가기는 site-균주-…-rep 순서로 앞에서부터 읽으므로 보통 무관)")
        if purpose == "accuracy_fda" and not bmd_path:
            raise ValueError("장비 결과 폴더로 accuracy 를 채점하려면 BMD 표(bmd_path)가 필요 — 재현성·분석적 셋에는 BMD 가 없다")
        if purpose == "analytical_bcbe":
            raise ValueError(NOT_YET.get("analytical_bcbe") or "BCBE 정본 평가기는 수집 단계의 EA 열을 평균낸다 — 장비 결과 폴더만으로는 채점 불가")
    else:
        if real.suffix.lower() not in (".xlsx", ".xls", ".csv", ".parquet"):
            raise ValueError("표 파일은 .xlsx/.csv/.parquet 만")
        plan["input"] = {"kind": "table", "paths": [str(real)]}
        plan["파일_크기"] = F._fmt_size(real.stat().st_size)
    if bmd_path:
        bd, br = F._resolve(bmd_path)
        if not br.is_file():
            raise ValueError(f"BMD 표 없음: {bd}")
        plan["bmd_path"], plan["bmd_표시경로"] = str(br), bd
    if strip_sid_suffix and strip_sid_suffix != "auto":
        plan["options"] = {"strip_sid_suffix": strip_sid_suffix}
    head = G._head("drastUtils")
    if not head:
        raise ValueError("drastUtils 를 아직 받지 않음 — 먼저 git_fetch('drastUtils')")
    plan["평가기"] = f"drastUtils {head['branch']} {head['commit']} ({head['date']}) — 받은 커밋 그대로 사본으로 실행"
    plan["drastutils_commit"] = head["commit"]
    if purpose == "accuracy_fda" and version == "2.5":
        warn.append("2.5 데이터를 FDA 기준으로 채점 — 2.5 인증 기준은 IVDR(현재 미지원)")
    if purpose.startswith("reproducibility_"):
        warn.append("재현성 n<90 행 때문에 FAIL 이면 성적이 아니라 표본 부족(blocked_by_n) — 따로 보고")
    if purpose.startswith("analytical_"):
        warn.append("분석적 기준값은 BMD 가 아니라 기준 조건 검체의 장비 MIC 중앙값. 기준 결측 균주의 FAIL 은 성적 아님")
    plan["주의"] = warn
    pid = "P" + uuid.uuid4().hex[:6]
    ctx = CTX.get()
    rec = {**plan, "plan_id": pid, "rid": ctx.get("rid", ""), "created": time.time()}
    json.dump(rec, open(_jobs_dir("plans") / f"{pid}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    out = {k: v for k, v in rec.items() if k not in ("rid", "created", "input", "bmd_path")}
    out["다음_단계"] = (f"이 계획을 사용자에게 보여주고 승인을 받을 것. 사용자가 승인하면 score_run(plan_id='{pid}'). "
                     "같은 답변 안에서 바로 실행하지 말 것(도구가 거부함)")
    return out


def _export_code(commit: str) -> Path:
    """drastUtils@commit 을 C:\\agent\\work\\code\\<commit>\\drastUtils 로 풀어 둔다(한 번만). 폴더명이 drastUtils 여야
    evaluator 의 'from drastUtils import …' 가 된다."""
    dst = CODE / commit / "drastUtils"
    if not (dst / "evaluator.py").exists():
        tmp = CODE / f".tmp_{commit}_{uuid.uuid4().hex[:4]}"
        tmp.mkdir(parents=True, exist_ok=True)
        tar = tmp / "src.tar"
        cp = subprocess.run([os.environ.get("GIT_EXE", "git"), G._gd("drastUtils"), "archive", "--format=tar",
                             "-o", str(tar), commit], capture_output=True, timeout=300)
        if cp.returncode != 0:
            raise RuntimeError("git archive 실패: " + cp.stderr.decode("utf-8", "replace")[-400:])
        with tarfile.open(tar) as t:
            t.extractall(tmp / "drastUtils", filter="data")
        tar.unlink()
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            shutil.rmtree(dst)
        (tmp / "drastUtils").rename(dst)
        shutil.rmtree(tmp, ignore_errors=True)
    return dst


def _supplement(code: Path) -> list[str]:
    """drastUtils 에 빠진 평가기 부속 파일을 보충(정본 qnt_algorithm runs/evaluate_analytical 사본). 보충 내역은 결과에 남긴다."""
    done = []
    for name, sub in (("FDA_drug_label.xlsx", "evaluate_analytical"),):
        d = code / sub / name
        if not d.exists() and (ASSETS / name).exists():
            shutil.copy2(ASSETS / name, d)
            done.append(f"{sub}/{name} (drastUtils 에 없어 qnt_algorithm 정본 사본으로 보충)")
    return done


def _running() -> list[str]:
    out = []
    for st in JOBS.glob("J*/status.json"):
        try:
            s = json.load(open(st, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if s.get("state") == "running" and time.time() - s.get("t", 0) < 3600:
            out.append(st.parent.name)
    return out


@tool("score_run",
      "score_plan 으로 만든 채점 계획을 실행한다. ★사용자가 계획을 보고 승인한 다음 메시지에서만 부른다(도구가 강제). "
      "최대 약 100초 기다려 끝나면 결과 요약을 돌려주고, 더 걸리면 job_id 를 돌려준다(score_result 로 확인).",
      {"type": "object", "properties": {"plan_id": {"type": "string"}}, "required": ["plan_id"]}, grade="C")
def score_run(plan_id: str):
    pf = JOBS / "plans" / f"{plan_id}.json"
    if not re.fullmatch(r"P[0-9a-f]{6}", plan_id or "") or not pf.exists():
        raise ValueError(f"계획 없음: {plan_id} — score_plan 부터")
    plan = json.load(open(pf, encoding="utf-8"))
    ctx = CTX.get()
    if plan.get("used"):
        return {"거부": f"이미 실행한 계획 → job {plan['used']}. score_result 로 보거나 새 계획을 만들 것"}
    if ctx.get("rid") and ctx.get("rid") == plan.get("rid"):
        return {"거부": "계획을 만든 같은 답변 안에서는 실행할 수 없음 — 계획을 사용자에게 보여주고 승인을 받을 것"}
    utext = ctx.get("user_text", "")
    if ctx and not (plan_id in utext or APPROVE.search(utext)):
        return {"거부": "사용자의 최신 메시지에 승인 표현이 없음 — 계획을 보여주고 '실행할까요?' 라고 물을 것"}
    if time.time() - plan.get("created", 0) > 24 * 3600:
        return {"거부": "계획이 24시간 지남 — 다시 score_plan"}
    busy = _running()
    if busy:
        return {"거부": f"다른 채점이 실행 중({', '.join(busy)}) — 끝난 뒤 다시"}
    for p in plan["input"]["paths"] + ([plan["bmd_path"]] if plan.get("bmd_path") else []):
        F._ensure_conn(Path(p))   # NAS 연결 보장(하위 프로세스가 같은 로그온 세션 연결을 쓴다)
    code = _export_code(plan["drastutils_commit"])
    supp = _supplement(code)
    jid = "J" + time.strftime("%m%d%H%M") + uuid.uuid4().hex[:3]
    jd = _jobs_dir(jid)
    spec = {"job_id": jid, "plan_id": plan_id, "purpose": plan["purpose"], "version": plan["version"],
            "input": plan["input"], "입력_표시경로": plan["입력_표시경로"], "bmd_path": plan.get("bmd_path", ""),
            "options": plan.get("options", {}), "code_dir": str(code), "drastutils_commit": plan["drastutils_commit"],
            "보충파일": supp}
    json.dump(spec, open(jd / "job.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"state": "running", "t": time.time(), "step": "시작"}, open(jd / "status.json", "w", encoding="utf-8"))
    flags = 0x08000000 if os.name == "nt" else 0   # CREATE_NO_WINDOW
    env = {**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg"}
    subprocess.Popen([SCORE_PY, str(RUNNER), str(jd)], cwd=str(jd), env=env, creationflags=flags,
                     stdout=open(jd / "stdout.txt", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    plan["used"] = jid
    json.dump(plan, open(pf, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    t0 = time.time()
    while time.time() - t0 < WAIT_SEC:
        time.sleep(2)
        st = json.load(open(jd / "status.json", encoding="utf-8"))
        if st["state"] != "running":
            return score_result(jid)
    return {"job_id": jid, "상태": "실행 중", "안내": f"{WAIT_SEC}초 안에 안 끝남 — 잠시 뒤 score_result('{jid}')"}


def _cells_preview(jd: Path, flt: str, only_fail: bool, max_chars: int = 3200) -> dict:
    import csv
    f = jd / "cells.csv"
    if not f.exists():
        return {}
    rows = list(csv.DictReader(open(f, encoding="utf-8-sig")))
    cols = list(rows[0].keys()) if rows else []
    passcol = next((c for c in ("PASS", "Pass", "pass/fail", "FDA_fail_list") if c in cols), None)

    def is_fail(r):
        v = str(r.get(passcol, ""))
        return v in ("False", "Fail") or (passcol == "FDA_fail_list" and v != "PASS")
    if flt:
        rows = [r for r in rows if any(flt.lower() in str(v).lower() for v in r.values())]
    if only_fail and passcol:
        rows = [r for r in rows if is_fail(r)]
    elif passcol:
        rows = sorted(rows, key=lambda r: not is_fail(r))   # FAIL 셀 먼저

    def fmt(v):
        try:
            f = float(v)
            return f"{f:.4g}" if f != int(f) else str(int(f))
        except (TypeError, ValueError):
            return str(v)[:18]
    keep = [c for c in cols if c not in ("fail_list",)][:14]
    lines, used = [" | ".join(keep)], 0
    for r in rows:
        ln = " | ".join(fmt(r.get(c, "")) for c in keep)
        if used + len(ln) > max_chars:
            lines.append(f"... (나머지 {len(rows) - len(lines) + 1}행은 cells.csv)")
            break
        lines.append(ln)
        used += len(ln)
    nf = sum(is_fail(r) for r in rows) if passcol else None
    return {"행수(필터후)": len(rows), "FAIL_행": nf, "판정열": passcol, "표(FAIL 먼저)": "\n".join(lines)}


@tool("score_result",
      "채점 작업 결과를 읽는다: 상태, 패널표 조립 정보(검체·패널 수, 매핑 실패), 평가 기준·PASS 수·주의사항, 셀 표 일부. "
      "filter 로 약제·균종 등 글자 포함 행만, only_fail=true 면 FAIL 셀만.",
      {"type": "object", "properties": {"job_id": {"type": "string"}, "filter": {"type": "string"},
                                        "only_fail": {"type": "boolean"}}, "required": ["job_id"]})
def score_result(job_id: str, filter: str = "", only_fail: bool = False):   # noqa: A002
    if not re.fullmatch(r"J\d{8}[0-9a-f]{3}", job_id or ""):
        raise ValueError("job_id 형식 아님")
    jd = JOBS / job_id
    if not jd.exists():
        raise ValueError(f"작업 없음: {job_id}")
    st = json.load(open(jd / "status.json", encoding="utf-8"))
    spec = json.load(open(jd / "job.json", encoding="utf-8"))
    out = {"job_id": job_id, "상태": st.get("state"), "purpose": spec["purpose"], "version": spec["version"],
           "입력": spec.get("입력_표시경로"), "평가기_커밋": f"drastUtils {spec['drastutils_commit']}",
           "보충파일": spec.get("보충파일") or None, "출력폴더": str(jd)}
    if st["state"] == "running":
        out["단계"] = st.get("step")
        return out
    if st["state"] == "error":
        out["오류"] = st.get("error")
        out["로그_끝"] = (jd / "log.txt").read_text(encoding="utf-8", errors="replace")[-1200:] if (jd / "log.txt").exists() else ""
        return out
    r = json.load(open(jd / "result.json", encoding="utf-8"))
    ch = dict(r.get("채점", {}))
    drugs = ch.pop("약제별", None)
    out.update({"패널표": r.get("패널표"), "채점": ch, "소요_초": r.get("소요_초")})
    if drugs:
        out["약제별"] = [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items()
                        if k in ("Antimicrobial", "Pass", "min_rate", "min_n", "min_worst_rate")} for d in drugs]
    else:
        out["셀"] = _cells_preview(jd, filter, only_fail)
    return out


@tool("score_jobs", "최근 채점 작업 목록(작업ID·목적·입력·상태·시각)을 본다.", {"type": "object", "properties": {}})
def score_jobs():
    out = []
    for jd in sorted(JOBS.glob("J*"), key=lambda p: p.name, reverse=True)[:15]:
        try:
            s = json.load(open(jd / "status.json", encoding="utf-8"))
            j = json.load(open(jd / "job.json", encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        out.append({"job_id": jd.name, "purpose": j["purpose"], "입력": j.get("입력_표시경로"), "상태": s.get("state"),
                    "시각": time.strftime("%m-%d %H:%M", time.localtime(s.get("t", 0)))})
    return {"작업": out}
