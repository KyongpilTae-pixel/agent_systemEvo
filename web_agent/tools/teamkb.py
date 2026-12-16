"""팀 지식서버(ai-shared team-knowledge MCP) 도구 — 다른 역할(data·model·device)과 공유하는 인계 노트·결정 로그·리포트 검색.

서버: ai-shared `_kit/knowledge-server/mcp_server.py` (FastMCP, streamable HTTP, stateless, JSON 응답, Bearer 토큰).
주소·토큰은 환경변수로만 받는다 (토큰은 코드·git·로그에 남기지 않는다):
  KNOWLEDGE_URL   기본 http://192.168.0.207:8765/mcp
  KNOWLEDGE_TOKEN 또는 KNOWLEDGE_TOKEN_FILE(토큰 한 줄 파일)
"""
from __future__ import annotations

import itertools
import os
from pathlib import Path

import requests

from . import tool

URL = os.environ.get("KNOWLEDGE_URL", "http://192.168.0.207:8765/mcp")
_ids = itertools.count(1)


def _token() -> str:
    t = os.environ.get("KNOWLEDGE_TOKEN", "").strip()
    f = os.environ.get("KNOWLEDGE_TOKEN_FILE", "")
    if not t and f and Path(f).is_file():
        t = Path(f).read_text(encoding="utf-8-sig").strip()
    if not t:
        raise RuntimeError("팀 지식서버 토큰 없음 (KNOWLEDGE_TOKEN 또는 KNOWLEDGE_TOKEN_FILE 설정 필요)")
    return t


def _rpc(method: str, params: dict | None = None, notify: bool = False) -> dict:
    body = {"jsonrpc": "2.0", "method": method, "params": params or {}}
    if not notify:
        body["id"] = next(_ids)
    r = requests.post(URL, json=body, timeout=60, headers={
        "Authorization": f"Bearer {_token()}",
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "MCP-Protocol-Version": "2025-06-18"})
    if r.status_code == 401:
        raise RuntimeError("팀 지식서버 인증 실패(401) — 토큰 확인")
    r.raise_for_status()
    if notify or not r.content:
        return {}
    d = r.json()
    if "error" in d:
        raise RuntimeError(f"MCP 오류: {d['error']}")
    return d.get("result", {})


def _call(name: str, args: dict) -> str:
    # stateless 서버라 요청마다 독립. 규격대로 initialize 를 먼저 보낸다 (세션 유지 불필요)
    _rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                        "clientInfo": {"name": "drast-agent", "version": "1"}})
    _rpc("notifications/initialized", notify=True)
    res = _rpc("tools/call", {"name": name, "arguments": {k: v for k, v in args.items() if v not in (None, "")}})
    text = "\n".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
    if res.get("isError"):
        return f"[팀 지식서버 오류] {text}"
    return text + "\n\n(출처 표기: 결과의 '출처' 값을 그대로 인용할 것)"


@tool("team_search",
      "팀 공유 지식서버(ai-shared)를 의미 기반으로 검색한다: 역할 간 인계 노트(handoff), 결정 로그(decision), "
      "실험·평가 리포트(report). 다른 팀(data·model·device)과 합의한 내용, 과거 이슈·결정의 근거를 찾을 때 쓴다. "
      "이 PC 문서(search_knowledge)에 없는 팀 간 기록은 여기에 있다.",
      {"type": "object",
       "properties": {
           "query": {"type": "string", "description": "찾을 내용(자연어)"},
           "variant": {"type": "string", "description": "장비 사양: drast25 또는 drast30 (2.5/3.0)"},
           "doc_type": {"type": "string", "description": "handoff, decision, report, doc 중 쉼표 목록"},
           "role": {"type": "string", "description": "data, model, device, model@drast30 등"},
           "status": {"type": "string", "description": "인계 상태: open, ack, done, rejected"},
           "since": {"type": "string", "description": "YYYY-MM-DD 또는 30d"},
           "limit": {"type": "integer", "description": "1~20, 기본 5"}},
       "required": ["query"]})
def team_search(query: str, variant: str = None, doc_type: str = None, role: str = None,
                status: str = None, since: str = None, limit: int = 5):
    return _call("search_knowledge", dict(query=query, variant=variant, doc_type=doc_type, role=role,
                                          status=status, since=since, limit=max(1, min(int(limit or 5), 20))))


@tool("team_get_document",
      "team_search 결과에 나온 문서의 전문을 가져온다. 출처 'source:path' 를 콜론 기준으로 나눠 넣는다.",
      {"type": "object",
       "properties": {"source": {"type": "string", "description": "출처의 콜론 앞 (예: shared)"},
                      "path": {"type": "string", "description": "출처의 콜론 뒤 (예: handoffs/2026-12-07_x.md)"}},
       "required": ["source", "path"]})
def team_get_document(source: str, path: str):
    return _call("get_document", {"source": source, "path": path})
