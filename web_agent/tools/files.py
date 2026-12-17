"""NAS 파일 읽기 도구 (읽기 전용): 허용된 루트 폴더 아래에서만 목록·검색·읽기.

루트는 환경변수 FILES_ROOTS 로 '표시이름=실제경로' 를 ';' 로 나열한다. 표시이름은 사람이 쓰는 드라이브 경로다.
  Windows 배포 예: "V:\\Projects=\\\\192.168.1.99\\algo\\Projects;Q:\\algo=\\\\192.168.0.222\\work4\\algo"
  리눅스 시험 예:  "V:\\Projects=/mnt/nas_algo_v/Projects;Q:\\algo=/mnt/nas_q/algo"
LLM 은 표시이름 경로(V:\\Projects\\...)로 묻고 답한다. 루트 밖으로 나가는 경로(.., 다른 드라이브)는 거부한다.
쓰기·삭제·이동 도구는 없다. NAS 가 크므로(이미지 수백만 장) 탐색은 깊이·개수·시간 제한을 둔다.
"""
from __future__ import annotations

import fnmatch
import os
import time
from collections import deque
from datetime import datetime
from pathlib import Path, PurePosixPath, PureWindowsPath

from . import tool


def _root_names() -> str:
    names = [i.split("=", 1)[0].strip() for i in os.environ.get("FILES_ROOTS", "").split(";") if "=" in i]
    return ", ".join(names) or "(없음)"

MAX_LIST = 200          # list_dir 한 번에 보여줄 항목 수
FIND_MAX_VISIT = 30000  # find_files 가 훑는 최대 항목 수
FIND_MAX_SEC = 20       # find_files 시간 제한
FIND_MAX_HITS = 60      # 결과 개수 상한
FIND_MAX_CHARS = 4500   # 결과 경로 총 글자 상한 (도구 결과 6000자 안에 들도록)
READ_MAX_CHARS = 8000   # read_file 최대 글자
TEXT_EXT = {".txt", ".md", ".csv", ".tsv", ".json", ".log", ".yaml", ".yml", ".ini", ".cfg", ".py", ".xml",
            ".html", ".sql", ".r", ".m", ".bat", ".ps1", ".sh"}
HIDDEN = {"@eadir", "#recycle", "#snapshot", ".ds_store", "thumbs.db"}  # 시놀로지·OS 메타 폴더
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".gif", ".db", ".pt", ".npz", ".h5", ".zip"}


def _roots() -> dict[str, Path]:
    out = {}
    for item in os.environ.get("FILES_ROOTS", "").split(";"):
        if "=" in item:
            disp, real = item.split("=", 1)
            out[disp.strip().rstrip("\\/")] = Path(real.strip())
    return out


# ── NAS 연결 (Windows 배포용) ─────────────────────────────────────────────
# agent 는 부팅 작업(S4U)·WMI 로 떠서 로그인 세션의 NAS 자격증명을 물려받지 못한다. 대신 FILES_CREDS_FILE 에
# 이 PC 에서만 풀리는 DPAPI(LocalMachine) 암호문으로 저장된 NAS 계정으로 agent 프로세스가 직접 연결한다.
# 파일 형식: [{"unc": "\\\\host\\share", "user": "...", "pw": "<base64 DPAPI>"}]  (set_nas_creds.ps1 이 만든다)
# 암호는 메모리에서만 풀고 로그·반환값에 넣지 않는다. 드라이브 문자 없이 UNC 세션만 만든다.
_DPAPI_ENTROPY = b"qnt-agent-nas"
_conn_state: dict[str, float] = {}   # unc → 마지막 시도 시각 (성공 시 0 대신 -1)


def _dpapi_decrypt(blob: bytes, entropy: bytes = _DPAPI_ENTROPY) -> str:
    import ctypes
    from ctypes import wintypes

    class BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    def mk(b):
        buf = ctypes.create_string_buffer(b, len(b))
        return BLOB(len(b), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), buf

    bin_, k1 = mk(blob)
    ent, k2 = mk(entropy)
    out = BLOB()
    if not ctypes.windll.crypt32.CryptUnprotectData(ctypes.byref(bin_), None, ctypes.byref(ent), None, None,
                                                    0x1, ctypes.byref(out)):   # CRYPTPROTECT_UI_FORBIDDEN
        raise OSError(f"DPAPI 복호화 실패 ({ctypes.GetLastError()})")
    try:
        return ctypes.string_at(out.pbData, out.cbData).decode("utf-8")
    finally:
        ctypes.windll.kernel32.LocalFree(out.pbData)


def _wnet_connect(unc: str, user: str, pw: str) -> int:
    import ctypes
    from ctypes import wintypes

    class NETRESOURCE(ctypes.Structure):
        _fields_ = [("dwScope", wintypes.DWORD), ("dwType", wintypes.DWORD), ("dwDisplayType", wintypes.DWORD),
                    ("dwUsage", wintypes.DWORD), ("lpLocalName", wintypes.LPWSTR), ("lpRemoteName", wintypes.LPWSTR),
                    ("lpComment", wintypes.LPWSTR), ("lpProvider", wintypes.LPWSTR)]

    nr = NETRESOURCE(0, 1, 0, 0, None, unc, None, None)   # RESOURCETYPE_DISK, 드라이브 문자 없음
    return ctypes.windll.mpr.WNetAddConnection2W(ctypes.byref(nr), pw, user, 0)


def _ensure_conn(real: Path) -> None:
    """real 이 저장된 계정의 UNC 공유 아래면 (아직 안 됐을 때) 연결한다. 실패는 60초에 한 번만 재시도."""
    cf = os.environ.get("FILES_CREDS_FILE", "")
    if os.name != "nt" or not cf or not os.path.exists(cf):
        return
    import base64
    import json
    rp = str(real).lower()
    for c in json.load(open(cf, encoding="utf-8-sig")):
        unc = c["unc"].rstrip("\\")
        if not (rp == unc.lower() or rp.startswith(unc.lower() + "\\")):
            continue
        last = _conn_state.get(unc)
        if last == -1 or (last and time.time() - last < 60):
            return
        rc = _wnet_connect(unc, c["user"], _dpapi_decrypt(base64.b64decode(c["pw"])))
        # 0=성공, 1219=이미 이 세션에 같은 서버 연결 있음(사용 가능)
        _conn_state[unc] = -1 if rc in (0, 1219) else time.time()
        if rc not in (0, 1219):
            raise OSError(f"NAS 연결 실패 {unc} (Windows 오류 {rc}: 1326=계정/암호 오류, 53/67=경로 없음)")
        return


def check() -> list[str]:
    """열람 루트별 접근 여부 (stack.ps1 nascheck 가 agent 와 같은 방식으로 확인할 때 사용)."""
    out = []
    for disp, real in _roots().items():
        try:
            _ensure_conn(real)
            ok = real.is_dir()
            out.append(f"{disp:<12} {'OK' if ok else '접근불가'}")
        except Exception as e:  # noqa: BLE001
            out.append(f"{disp:<12} 접근불가  {e}")
    return out


def _norm(p: str) -> str:
    return p.replace("/", "\\").strip().rstrip("\\")


def _resolve(path: str) -> tuple[str, Path]:
    """표시경로(V:\\Projects\\a\\b) → (표시경로, 실제 Path). 허용 루트 밖이면 ValueError."""
    roots = _roots()
    if not roots:
        raise ValueError("허용된 폴더가 설정되지 않음 (FILES_ROOTS)")
    p = _norm(path or "")
    for disp, real in roots.items():
        if p.lower() == disp.lower() or p.lower().startswith(disp.lower() + "\\"):
            rest = p[len(disp):].lstrip("\\")
            parts = [x for x in PureWindowsPath(rest).parts if x not in ("", ".")]
            if any(x == ".." for x in parts):
                raise ValueError("'..' 경로는 허용되지 않음")
            target = real.joinpath(*parts) if parts else real
            _ensure_conn(real)
            return (disp + ("\\" + "\\".join(parts) if parts else "")), target
    raise ValueError(f"허용되지 않은 경로: {path} — 열람 가능 폴더: {', '.join(roots)}")


def _disp(base_disp: str, base_real: Path, p: Path) -> str:
    rel = p.relative_to(base_real)
    return base_disp + ("\\" + "\\".join(rel.parts) if rel.parts else "")


def _fmt_size(n: int) -> str:
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f}{u}" if u == "B" else f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}TB"


@tool("list_dir",
      "NAS 폴더의 내용(하위 폴더·파일 이름, 크기, 수정일)을 본다. 읽기 전용. 열람 가능 루트: " + _root_names() + ". "
      "path 를 비우면 열람 가능한 루트 목록을 보여준다.",
      {"type": "object",
       "properties": {"path": {"type": "string", "description": "예: V:\\Projects\\FDA clinical 2023"},
                      "pattern": {"type": "string", "description": "이름 필터(와일드카드), 예: *.xlsx"}}})
def list_dir(path: str = "", pattern: str = ""):
    if not path:
        return {"열람_가능_루트": list(_roots())}
    disp, real = _resolve(path)
    if not real.is_dir():
        return {"error": f"폴더가 아님 또는 없음: {disp}"}
    dirs, files, n = [], [], 0
    with os.scandir(real) as it:
        for e in it:
            if e.name.lower() in HIDDEN:
                continue
            if pattern and not fnmatch.fnmatch(e.name.lower(), pattern.lower()):
                continue
            n += 1
            if len(dirs) + len(files) >= MAX_LIST:
                continue
            try:
                st = e.stat()
                mt = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d")
                (dirs if e.is_dir() else files).append(
                    e.name + "\\" if e.is_dir() else f"{e.name}  ({_fmt_size(st.st_size)}, {mt})")
            except OSError:
                files.append(e.name + "  (접근 불가)")
    return {"경로": disp, "전체_항목_수": n, "표시_항목_수": len(dirs) + len(files),
            "폴더": sorted(dirs), "파일": sorted(files),
            **({"주의": f"항목이 많아 {MAX_LIST}개만 표시 — pattern 으로 좁힐 것"} if n > MAX_LIST else {})}


@tool("find_files",
      "NAS 폴더(" + _root_names() + ") 아래에서 파일·폴더 이름으로 검색한다(와일드카드). 읽기 전용. 하위 깊이·개수·시간 제한이 있으니 "
      "가능하면 path 를 구체적으로 준다. 이미지 폴더는 매우 크다.",
      {"type": "object",
       "properties": {"name": {"type": "string", "description": "예: *bmd*.xlsx, *summary*"},
                      "path": {"type": "string", "description": "검색 시작 폴더 (예: V:\\Projects\\FDA clinical 2023)"},
                      "max_depth": {"type": "integer", "description": "하위 깊이(기본 3, 최대 6)"}},
       "required": ["name", "path"]})
def find_files(name: str, path: str, max_depth: int = 3):
    disp, real = _resolve(path)
    if not real.is_dir():
        return {"error": f"폴더가 아님 또는 없음: {disp}"}
    max_depth = max(1, min(int(max_depth or 3), 6))
    pat, hits, visited, t0, cut = name.lower(), [], 0, time.time(), ""
    queue = deque([(real, 0)])   # 너비 우선: 얕은 곳부터 (이미지 폴더 한 곳에 갇히지 않게)
    while queue:
        d, depth = queue.popleft()
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            if e.name.lower() in HIDDEN:
                continue
            visited += 1
            if fnmatch.fnmatch(e.name.lower(), pat):
                h = _disp(disp, real, Path(e.path)) + ("\\" if e.is_dir() else "")
                if len(hits) >= FIND_MAX_HITS or sum(map(len, hits)) + len(h) > FIND_MAX_CHARS:
                    cut = f"결과 {len(hits)}개(표시 상한) 도달"
                    break
                hits.append(h)
            if e.is_dir() and depth + 1 < max_depth and Path(e.name).suffix.lower() not in IMAGE_EXT:
                queue.append((Path(e.path), depth + 1))
        if cut or visited >= FIND_MAX_VISIT or time.time() - t0 > FIND_MAX_SEC:
            cut = cut or ("훑은 항목 상한 도달" if visited >= FIND_MAX_VISIT else "시간 제한 도달")
            break
    out = {"주의": f"검색이 중간에 멈춤({cut}) — 결과가 전부가 아닐 수 있음. path 를 좁혀 다시 검색할 것"} if cut else {}
    return {**out, "시작": disp, "이름": name, "깊이": max_depth, "찾은_수": len(hits), "결과": hits[:FIND_MAX_HITS]}


def _read_table(real: Path, max_rows: int, sheet: str | None) -> str:
    import pandas as pd
    ext = real.suffix.lower()
    if ext in (".xlsx", ".xlsm", ".xls"):
        xl = pd.ExcelFile(real)
        name = sheet if sheet in xl.sheet_names else xl.sheet_names[0]
        df = xl.parse(name, nrows=max_rows)
        head = f"[시트 {name}] (전체 시트: {', '.join(xl.sheet_names)})\n"
    else:
        df, head = None, ""
        for enc in ("utf-8-sig", "cp949"):
            try:
                df = pd.read_csv(real, nrows=max_rows, sep="\t" if ext == ".tsv" else ",", encoding=enc, low_memory=False)
                break
            except UnicodeDecodeError:
                continue
            except pd.errors.ParserError:   # 행마다 열 수가 다른 CSV(장비 리포트 등) → 표가 아니라 텍스트로
                return None
        if df is None:
            return None
    return head + f"열 {len(df.columns)}개: {', '.join(map(str, df.columns))}\n앞 {len(df)}행:\n" + df.to_csv(index=False)


@tool("read_file",
      "NAS 파일 내용을 읽는다(읽기 전용). 텍스트/CSV/엑셀(앞부분 행)/PDF/Word/PowerPoint 텍스트를 지원한다. "
      "이미지·DB 등 이진 파일은 크기 정보만 준다. 큰 파일은 앞부분만 보여준다.",
      {"type": "object",
       "properties": {"path": {"type": "string", "description": "예: V:\\Projects\\FDA clinical 2023\\summary.xlsx"},
                      "sheet": {"type": "string", "description": "엑셀 시트 이름(생략 시 첫 시트)"},
                      "max_rows": {"type": "integer", "description": "표 파일 행 수(기본 30, 최대 200)"}},
       "required": ["path"]})
def read_file(path: str, sheet: str = None, max_rows: int = 30):
    disp, real = _resolve(path)
    if not real.is_file():
        return {"error": f"파일이 아님 또는 없음: {disp}"}
    ext, size = real.suffix.lower(), real.stat().st_size
    info = f"# {disp}  ({_fmt_size(size)}, 수정 {datetime.fromtimestamp(real.stat().st_mtime):%Y-%m-%d %H:%M})\n"
    max_rows = max(1, min(int(max_rows or 30), 200))
    if ext in (".csv", ".tsv", ".xlsx", ".xlsm", ".xls"):
        text = _read_table(real, max_rows, sheet)
        if text is None:   # 표로 못 읽는 CSV → 앞부분을 텍스트로
            with open(real, "rb") as f:
                raw = f.read(READ_MAX_CHARS * 4)
            text = "(행마다 열 수가 달라 표 대신 텍스트로 보여줌)\n" + next(
                (raw.decode(e) for e in ("utf-8-sig", "cp949") if _decodes(raw, e)), raw.decode("utf-8", errors="replace"))
    elif ext == ".pdf":
        from pypdf import PdfReader
        r = PdfReader(str(real))
        text = f"(PDF {len(r.pages)}쪽)\n" + "\n".join((p.extract_text() or "") for p in r.pages[:10])
    elif ext == ".docx":
        import docx
        text = "\n".join(p.text for p in docx.Document(str(real)).paragraphs)
    elif ext == ".pptx":
        import pptx
        text = "\n".join(f"[슬라이드 {i}] " + " / ".join(sh.text_frame.text for sh in s.shapes if sh.has_text_frame)
                         for i, s in enumerate(pptx.Presentation(str(real)).slides, 1))
    elif ext in TEXT_EXT or size < 200_000 and ext == "":
        with open(real, "rb") as f:
            raw = f.read(READ_MAX_CHARS * 4)
        text = next((raw.decode(enc) for enc in ("utf-8-sig", "cp949") if _decodes(raw, enc)),
                    raw.decode("utf-8", errors="replace"))
    else:
        return info + "(이진 파일 — 내용은 읽지 않음)"
    more = f"\n…(이하 {len(text) - READ_MAX_CHARS}자 생략)" if len(text) > READ_MAX_CHARS else ""
    return info + text[:READ_MAX_CHARS] + more


def _decodes(raw: bytes, enc: str) -> bool:
    try:
        raw.decode(enc)
        return True
    except UnicodeDecodeError:
        return False
