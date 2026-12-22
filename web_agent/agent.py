"""tool-calling 루프. LLM(vLLM OpenAI 호환) ↔ 도구 레지스트리.

한 요청 = 최대 MAX_TOOL_ROUNDS 번 (LLM → tool_calls 실행 → 결과 주입) 후 최종 답.
진행 이벤트를 yield 해서 서버가 스트리밍으로 보여줄 수 있게 한다. 모든 단계를 감사 로그(JSONL)에 남긴다.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime
from typing import Iterator

import requests

from . import config, tools

SYSTEM_PROMPT = (config.HERE / "prompts/system.md").read_text()


def _llm(messages: list[dict], with_tools: bool = True) -> dict:
    body = {"model": config.LLM_MODEL, "messages": messages, "temperature": 0.2,
            "max_tokens": config.LLM_MAX_TOKENS,
            "chat_template_kwargs": {"enable_thinking": config.LLM_THINKING}}   # vLLM 용
    if config.LLM_REASONING_EFFORT:   # Ollama 용: chat_template_kwargs 를 무시하므로 "none" 으로 thinking 을 끈다
        body["reasoning_effort"] = config.LLM_REASONING_EFFORT
    if with_tools:
        body["tools"] = tools.schemas()
        body["tool_choice"] = "auto"
    r = requests.post(f"{config.LLM_BASE}/chat/completions", json=body,
                      headers={"Authorization": f"Bearer {config.LLM_KEY}"}, timeout=600)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]


def _shrink(msgs: list[dict], budget: int = 24000, keep_last: int = 3, cap: int = 400) -> list[dict]:
    """도구 결과가 쌓여 모델 문맥(16k 토큰)을 넘지 않게, 오래된 도구 결과를 앞부분만 남긴다."""
    if sum(len(m.get("content") or "") for m in msgs) <= budget:
        return msgs
    tool_idx = [i for i, m in enumerate(msgs) if m["role"] == "tool"]
    old = set(tool_idx[:-keep_last])
    return [{**m, "content": m["content"][:cap] + " …(앞 결과 축약)"} if i in old and len(m["content"]) > cap else m
            for i, m in enumerate(msgs)]


def _audit(rec: dict):
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.LOG_DIR / f"audit_{datetime.now():%Y%m%d}.jsonl", "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def _system_prompt() -> str:
    """정적 규칙 + 지금 켜진 도구 목록. 같은 대화의 이전 답(예: 도구 추가 전 "도구가 없다")에 끌려가지 않게 현재 목록을 못박는다."""
    names = ", ".join(t["function"]["name"] for t in tools.schemas())
    s = SYSTEM_PROMPT + f"\n\n## 현재 사용 가능한 도구\n{names}\n" \
        "이 대화의 이전 답변에서 어떤 도구가 없다고 했더라도 그것은 과거 상태다. 위 목록이 현재 사실이므로 필요하면 바로 호출한다.\n"
    if os.environ.get("FILES_ROOTS"):
        roots = ", ".join(i.split("=", 1)[0] for i in os.environ["FILES_ROOTS"].split(";") if "=" in i)
        s += f"NAS 파일은 list_dir / find_files / read_file 로 읽는다(읽기 전용). 열람 가능 폴더: {roots}\n"
    return s


def _is_ui_task(user_messages: list[dict]) -> bool:
    """Open WebUI 가 몰래 보내는 부가 작업(후속질문 제안·제목·태그 생성). 도구를 돌리면 GPU 를 낭비한다."""
    last = next((m for m in reversed(user_messages) if m.get("role") == "user"), None)
    c = (last or {}).get("content") or ""
    return isinstance(c, str) and c.lstrip().startswith("### Task:")


def run(user_messages: list[dict], user: str = "anonymous") -> Iterator[dict]:
    """이벤트: {"type":"tool","name","args"} · {"type":"tool_result","name","chars"} · {"type":"final","content"} · {"type":"error"}"""
    rid = uuid.uuid4().hex[:12]
    # 클라이언트가 보낸 system 은 버리고 우리 것을 쓴다 (규칙 우회 방지)
    if _is_ui_task(user_messages):   # 도구 없이 한 번만 답한다 (감사 로그에도 남기지 않음)
        try:
            m = _llm([{"role": m["role"], "content": m.get("content") or ""} for m in user_messages
                      if m.get("role") in ("user", "assistant")], with_tools=False)
            yield {"type": "final", "content": (m.get("content") or "").strip()}
        except Exception as e:  # noqa: BLE001
            yield {"type": "error", "content": f"에이전트 오류: {type(e).__name__}: {e}"}
        return
    msgs = [{"role": "system", "content": _system_prompt()}] + [
        {"role": m["role"], "content": m.get("content") or ""} for m in user_messages
        if m.get("role") in ("user", "assistant")]
    last_user = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "") or ""
    _audit({"rid": rid, "t": time.time(), "user": user, "event": "request",
            "question": msgs[-1]["content"] if msgs else ""})
    try:
        for rnd in range(config.MAX_TOOL_ROUNDS):
            m = _llm(_shrink(msgs))
            calls = m.get("tool_calls") or []
            if not calls:
                content = (m.get("content") or "").strip()
                _audit({"rid": rid, "t": time.time(), "event": "final", "round": rnd, "content": content})
                yield {"type": "final", "content": content}
                return
            msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
            for c in calls:
                name, args = c["function"]["name"], c["function"].get("arguments") or "{}"
                yield {"type": "tool", "name": name, "args": args}
                t0 = time.time()
                tools.CTX.set({"rid": rid, "user_text": last_user})
                out = tools.run(name, args)
                _audit({"rid": rid, "t": time.time(), "event": "tool", "round": rnd, "name": name,
                        "args": args, "sec": round(time.time() - t0, 2), "result_head": out[:500]})
                yield {"type": "tool_result", "name": name, "chars": len(out)}
                msgs.append({"role": "tool", "tool_call_id": c["id"], "content": out})
        # 라운드 소진 → 도구 없이 지금까지로 답하게 한다
        m = _llm(_shrink(msgs, budget=16000, keep_last=2) + [{"role": "user", "content": "도구 호출 한도에 도달했다. 지금까지 결과만으로 답하라."}],
                 with_tools=False)
        content = (m.get("content") or "").strip()
        _audit({"rid": rid, "t": time.time(), "event": "final", "round": "limit", "content": content})
        yield {"type": "final", "content": content}
    except Exception as e:  # noqa: BLE001
        _audit({"rid": rid, "t": time.time(), "event": "error", "error": repr(e)})
        yield {"type": "error", "content": f"에이전트 오류: {type(e).__name__}: {e}"}
