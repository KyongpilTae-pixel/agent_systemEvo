"""사내 git(swgit) 최신 코드 읽기 도구: 허용 목록 저장소만 받아(fetch) 커밋·파일·model_registry 를 읽는다.

- 받기만 한다. push·commit·브랜치 변경 기능은 없다. 저장소는 bare clone(작업트리 없음)이라 항상 원격과 같다.
- 위치: GIT_REPOS_DIR (기본 C:\\agent\\work\\repos). agent 전용 폴더에만 쓴다.
- 인증: GIT_CREDS_FILE(기본 C:\\agent\\secrets\\git_creds.json) 에 저장소별 {repo, user, pw(DPAPI 암호문)}.
  swgit 은 프로젝트마다 토큰이 다르다. 토큰은 git 프로세스 환경변수(GIT_CONFIG_*)로만 넘겨
  명령줄·설정파일·로그·반환값에 남기지 않는다. (set_git_creds.ps1 이 파일을 만든다)
- TLS: swgit 은 자체서명 인증서이고 CN(호스트명)이 없어 Windows git(OpenSSL)의 호스트 검증이 항상 실패한다.
  → git 의 검증은 swgit 주소에 한해서만 끄고, 매 호출 전에 이 도구가 직접 접속해 서버 인증서 sha256 지문이
  고정값(SWGIT_FP)과 같은지 확인한다. 다르면 git 을 실행하지 않는다(인증서 고정).
"""
from __future__ import annotations

import base64
import json
import os
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

from . import tool

SWGIT = "https://swgit.quantamatrix.com:71/algoteam"
# 저장소 → (기본 브랜치, 설명). 여기 없는 저장소는 받지 않는다.
REPOS = {
    "drast_reference_db":    ("master", "3.0 장비 레퍼런스 DB (dbs/model_registry.db 셀→모델, breakpoint·threshold)"),
    "imageproc_python_evo":  ("master", "3.0 Python 추론 런타임 (model_2026/image_proc.py predict_mic, dynamic_call.py)"),
    "drast_python_25":       ("main",   "2.5 배포 Python 런타임 (TF 2.3, CPU)"),
    "drast_reference_db_25": ("main",   "2.5 레퍼런스 DB (dbs/model_registry.db 카테고리→모델)"),
    "drastUtils":            ("main",   "수집(ingestion)·평가(evaluation, reproducibility, evaluate_bias) 정본"),
}
REGISTRY = {"3.0": ("drast_reference_db", "dbs/model_registry.db"),
            "2.5": ("drast_reference_db_25", "dbs/model_registry.db")}
_GIT_ENTROPY = b"qnt-agent-git"
SWGIT_HOST, SWGIT_PORT = "swgit.quantamatrix.com", 71
SWGIT_FP = "D5A6F75A6ED0DAD42F3517AB137593F73B5BDC5544594B2DE3845545D88589FE"   # 2035-02-08 만료 자체서명
_fp_ok_until = 0.0


def _check_swgit_cert() -> None:
    """swgit 서버 인증서 지문이 고정값과 같은지 확인 (10분 캐시). 다르면 예외 — 토큰을 보내지 않는다."""
    global _fp_ok_until
    if time.time() < _fp_ok_until:
        return
    import hashlib
    import socket
    import ssl
    ctx = ssl.create_default_context()
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE   # 지문으로 직접 확인
    with socket.create_connection((SWGIT_HOST, SWGIT_PORT), timeout=10) as sock:
        with ctx.wrap_socket(sock, server_hostname=SWGIT_HOST) as ss:
            fp = hashlib.sha256(ss.getpeercert(binary_form=True)).hexdigest().upper()
    if fp != SWGIT_FP:
        raise RuntimeError(f"swgit 서버 인증서 지문 불일치({fp[:16]}…) — 위장 서버 가능성. git 실행 안 함. 운영자 확인 필요")
    _fp_ok_until = time.time() + 600


def _root() -> Path:
    return Path(os.environ.get("GIT_REPOS_DIR", r"C:\agent\work\repos"))


def _creds(repo: str) -> tuple[str, str] | None:
    cf = os.environ.get("GIT_CREDS_FILE", "")
    if not cf or not os.path.exists(cf):
        return None
    for c in json.load(open(cf, encoding="utf-8-sig")):
        if c.get("repo") == repo:
            if os.name == "nt":
                from .files import _dpapi_decrypt
                return c["user"], _dpapi_decrypt(base64.b64decode(c["pw"]), _GIT_ENTROPY)
            if os.environ.get("GIT_CREDS_ALLOW_PLAIN") == "1" and "pw_plain" in c:   # 리눅스 시험 전용
                return c["user"], c["pw_plain"]
    return None


def _git(repo: str, *args: str, timeout: int = 120, auth: bool = False) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}
    cfg = [("credential.helper", "")]   # Git Credential Manager 창·저장이 끼어들지 않게 (토큰은 헤더로만)
    if any(a.startswith(SWGIT) for a in args) or any(a in ("fetch", "clone", "ls-remote", "pull") for a in args):
        _check_swgit_cert()   # 지문 확인 통과 시에만 swgit 주소의 git 자체 검증을 끈다
        cfg.append((f"http.https://{SWGIT_HOST}:{SWGIT_PORT}/.sslVerify", "false"))
    if auth:
        cr = _creds(repo)
        if not cr:
            raise RuntimeError(f"{repo} 접속 정보 없음 — PC 에서 C:\\agent\\set_git_creds.ps1 로 토큰을 등록해야 함")
        cfg.append(("http.extraHeader", "Authorization: Basic " + base64.b64encode(f"{cr[0]}:{cr[1]}".encode()).decode()))
    env["GIT_CONFIG_COUNT"] = str(len(cfg))
    for i, (k, v) in enumerate(cfg):
        env[f"GIT_CONFIG_KEY_{i}"], env[f"GIT_CONFIG_VALUE_{i}"] = k, v
    r = subprocess.run([os.environ.get("GIT_EXE", "git"), *args], capture_output=True, env=env, timeout=timeout, stdin=subprocess.DEVNULL)
    out = r.stdout.decode("utf-8", errors="replace")
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", errors="replace").strip()
        err = err.replace(f"{SWGIT}", "swgit")   # URL 은 짧게
        if "401" in err or "Authentication failed" in err or "could not read Username" in err:
            err += "  → 토큰이 틀렸거나 만료됨 (set_git_creds.ps1 로 다시 등록)"
        raise RuntimeError(f"git {args[0]} 실패: {err[-500:]}")
    return out


def _dir(repo: str) -> Path:
    if repo not in REPOS:
        raise ValueError(f"허용되지 않은 저장소: {repo} — 가능: {', '.join(REPOS)}")
    return _root() / f"{repo}.git"


def _gd(repo: str) -> str:
    return f"--git-dir={_dir(repo)}"


def _head(repo: str, branch: str | None = None) -> dict | None:
    d = _dir(repo)
    if not d.exists():
        return None
    b = branch or REPOS[repo][0]
    try:
        h, date, subj = _git(repo, _gd(repo), "log", "-1", "--format=%h%x09%ad%x09%s", "--date=format:%Y-%m-%d %H:%M",
                             b).strip().split("\t", 2)
    except RuntimeError:
        return None
    return {"branch": b, "commit": h, "date": date, "subject": subj}


@tool("git_repos",
      "허용된 사내 git 저장소 목록과, 이 PC 에 받아 둔 최신 커밋(브랜치·해시·날짜·제목)·마지막으로 받은 시각을 본다. "
      "판정·평가 전에 어떤 코드 버전인지 확인할 때 쓴다. 최신인지 확실히 하려면 먼저 git_fetch.",
      {"type": "object", "properties": {}})
def git_repos():
    out = []
    for repo, (b, desc) in REPOS.items():
        d = _dir(repo)
        fetched = d / "FETCH_HEAD" if (d / "FETCH_HEAD").exists() else d / "HEAD"
        out.append({"repo": repo, "설명": desc, "받음": d.exists(),
                    "마지막_받은_시각": time.strftime("%Y-%m-%d %H:%M", time.localtime(fetched.stat().st_mtime)) if d.exists() else None,
                    "최신": _head(repo, b), "토큰_등록": _creds(repo) is not None})
    return {"저장소": out, "주의": "조회 전에 git_fetch 로 원격 최신을 받을 것 (뒤처진 사본으로 답한 사고 있음)"}


@tool("git_fetch",
      "사내 git 저장소의 원격 최신을 이 PC 로 받는다(처음이면 복제). 읽기 전용(push 없음). "
      "repo 에 저장소 이름, 또는 'all'. 받기 전후 커밋과 새로 들어온 커밋 제목을 돌려준다.",
      {"type": "object",
       "properties": {"repo": {"type": "string", "description": "drast_reference_db / imageproc_python_evo / drast_python_25 / drast_reference_db_25 / drastUtils / all"}},
       "required": ["repo"]}, grade="C")
def git_fetch(repo: str):
    if repo == "all":
        res = {}
        for r in REPOS:
            try:
                res[r] = git_fetch(r)
            except Exception as e:  # noqa: BLE001
                res[r] = {"error": str(e)}
        return res
    d = _dir(repo)
    before = _head(repo)
    if not d.exists():
        d.parent.mkdir(parents=True, exist_ok=True)
        _git(repo, "clone", "--bare", "--quiet", f"{SWGIT}/{repo}.git", str(d), timeout=900, auth=True)
        _git(repo, _gd(repo), "config", "remote.origin.fetch", "+refs/heads/*:refs/heads/*")
    else:
        _git(repo, _gd(repo), "fetch", "--quiet", "--prune", "origin", timeout=600, auth=True)
    after = _head(repo)
    new = []
    if before and after and before["commit"] != after["commit"]:
        new = _git(repo, _gd(repo), "log", "--format=%h %ad %s", "--date=short", "-n", "15",
                   f"{before['commit']}..{after['branch']}").strip().splitlines()
    return {"repo": repo, "이전": before, "최신": after,
            "새_커밋_수": len(new), "새_커밋": new, **({"처음_복제": True} if before is None else {})}


@tool("git_log",
      "받아 둔 사내 git 저장소의 커밋 기록을 본다(최근 순). path 를 주면 그 파일·폴더를 바꾼 커밋만.",
      {"type": "object",
       "properties": {"repo": {"type": "string"},
                      "n": {"type": "integer", "description": "개수(기본 10, 최대 30)"},
                      "path": {"type": "string", "description": "예: dbs/model_registry.db"},
                      "branch": {"type": "string", "description": "생략 시 기본 브랜치"}},
       "required": ["repo"]})
def git_log(repo: str, n: int = 10, path: str = "", branch: str = ""):
    if not _dir(repo).exists():
        return {"error": f"{repo} 를 아직 받지 않음 — git_fetch 먼저"}
    b = branch or REPOS[repo][0]
    args = [_gd(repo), "log", "--format=%h%x09%ad%x09%an%x09%s", "--date=format:%Y-%m-%d %H:%M",
            "-n", str(max(1, min(int(n or 10), 30))), b]
    if path:
        args += ["--", path]
    rows = [dict(zip(["commit", "date", "author", "subject"], l.split("\t", 3)))
            for l in _git(repo, *args).strip().splitlines() if l]
    return {"repo": repo, "branch": b, **({"path": path} if path else {}), "커밋": rows}


@tool("git_show",
      "받아 둔 사내 git 저장소의 파일 내용(또는 폴더 목록)을 특정 커밋/브랜치 기준으로 읽는다. 텍스트만, 앞 8000자.",
      {"type": "object",
       "properties": {"repo": {"type": "string"},
                      "path": {"type": "string", "description": "저장소 안 경로. 비우면 최상위 폴더 목록"},
                      "ref": {"type": "string", "description": "커밋 해시나 브랜치 (생략 시 기본 브랜치 최신)"}},
       "required": ["repo"]})
def git_show(repo: str, path: str = "", ref: str = ""):
    if not _dir(repo).exists():
        return {"error": f"{repo} 를 아직 받지 않음 — git_fetch 먼저"}
    ref = ref or REPOS[repo][0]
    path = path.replace("\\", "/").strip("/")
    kind = _git(repo, _gd(repo), "cat-file", "-t", f"{ref}:{path}" if path else f"{ref}^{{tree}}").strip()
    if kind == "tree":
        items = _git(repo, _gd(repo), "ls-tree", "--format=%(objecttype) %(objectsize:padded) %(path)",
                     ref, *( [path + "/"] if path else [])).splitlines()
        return {"repo": repo, "ref": ref, "path": path or "/", "항목": [i.replace("blob", "파일", 1).replace("tree", "폴더", 1) for i in items[:200]]}
    raw = subprocess.run([os.environ.get("GIT_EXE", "git"), _gd(repo), "show", f"{ref}:{path}"], capture_output=True, timeout=60).stdout
    if b"\x00" in raw[:4000]:
        return {"repo": repo, "ref": ref, "path": path, "크기": len(raw), "note": "이진 파일 — 내용은 읽지 않음 (.db 는 model_registry 도구)"}
    text = raw.decode("utf-8", errors="replace")
    return {"repo": repo, "ref": ref, "path": path, "text": text[:8000],
            **({"주의": f"앞 8000자만 (전체 {len(text)}자)"} if len(text) > 8000 else {})}


@tool("model_registry",
      "장비 model_registry.db 에서 셀(균종×약제)에 배정된 판정 모델을 찾는다. 3.0 은 species_map(종) 우선 → genus_map(속), "
      "2.5 는 model_map(균 카테고리). 받아 둔 기본 브랜치 최신(또는 ref) 기준이며, 정확하려면 먼저 git_fetch.",
      {"type": "object",
       "properties": {"version": {"type": "string", "description": "3.0 또는 2.5"},
                      "organism": {"type": "string", "description": "3.0=종/속 이름 일부(예: S. aureus, Escherichia) · 2.5=카테고리 일부(Enterobacteriaceae, Staphylococcus, Enterococcus, Acinetobacter, P. aeruginosa)"},
                      "drug": {"type": "string", "description": "약제 약어 (예: VAN, MEM). 비우면 그 균의 전 약제"},
                      "ref": {"type": "string", "description": "커밋/브랜치 (생략 시 기본 브랜치 최신)"}},
       "required": ["version"]})
def model_registry(version: str, organism: str = "", drug: str = "", ref: str = ""):
    if version not in REGISTRY:
        return {"error": "version 은 3.0 또는 2.5"}
    repo, path = REGISTRY[version]
    if not _dir(repo).exists():
        return {"error": f"{repo} 를 아직 받지 않음 — git_fetch 먼저"}
    head = _head(repo, ref or None) or {}
    ref = ref or REPOS[repo][0]
    raw = subprocess.run([os.environ.get("GIT_EXE", "git"), _gd(repo), "show", f"{ref}:{path}"], capture_output=True, timeout=60).stdout
    fd, tmp = tempfile.mkstemp(suffix=".db")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        con = sqlite3.connect(f"file:{tmp}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        o, dr = f"%{organism.strip()}%", drug.strip().upper()
        q = lambda sql, *a: [dict(r) for r in con.execute(sql, a).fetchall()]
        if version == "3.0":
            dfilt = " AND upper(antimicrobial)=?" if dr else ""
            # DB 는 종=약어("S. aureus"), 속=전체이름("Staphylococcus"). 전체 학명("Staphylococcus aureus")도 받도록 변환
            w = organism.replace(".", ". ").split()
            o_sp, o_ge = o, o
            if len(w) >= 2 and not w[0].endswith(".") and len(w[0]) > 2:
                o_sp, o_ge = f"%{w[0][0].upper()}. {w[1].lower()}%", f"%{w[0]}%"
            sp = q(f"SELECT short_name, antimicrobial, model, decision_time, model_4, model_5 FROM species_map "
                   f"WHERE short_name LIKE ?{dfilt} ORDER BY short_name, antimicrobial LIMIT 80", *((o_sp, dr) if dr else (o_sp,)))
            ge = q(f"SELECT genus, antimicrobial, model, decision_time FROM genus_map "
                   f"WHERE genus LIKE ?{dfilt} ORDER BY genus, antimicrobial LIMIT 80", *((o_ge, dr) if dr else (o_ge,)))
            res = {"species_map(우선)": sp, "genus_map(종에 없을 때)": ge,
                   "규칙": "종(short_name) 행이 있으면 그 모델, 없으면 속(genus) 기본값. decision_time 3/4→model_4, 5→model_5, 6→model"}
        else:
            dfilt = " AND (upper(antimicrobial)=? OR antimicrobial='*')" if dr else ""
            args = (o, dr) if dr else (o,)
            res = {"model_map": q(f"SELECT bacteria_category, antimicrobial, model FROM model_map "
                                  f"WHERE bacteria_category LIKE ?{dfilt} ORDER BY 1, 2 LIMIT 120", *args),
                   "규칙": "2.5 는 균 카테고리 × 약제. 약제가 '*' 인 행은 그 카테고리의 기본 모델이고, 약제 행이 있으면 그것이 우선. "
                          "'A|B' 카테고리는 A 중 B 종 전용(예: Enterobacteriaceae|E. cloacae)",
                   "카테고리": [r[0] for r in con.execute("SELECT DISTINCT bacteria_category FROM model_map")]}
        con.close()
    finally:
        os.remove(tmp)
    rows = sum(len(v) for v in res.values() if isinstance(v, list))
    return {"version": version, "repo": repo, "기준_커밋": head, **res,
            **({"note": "일치 행 없음 — organism 철자/약어 확인"} if rows == 0 else {})}
