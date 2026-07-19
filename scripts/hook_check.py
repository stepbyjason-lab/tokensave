#!/usr/bin/env python3
"""
tokensave — hook_check.py

settings.json hook으로 등록 가능한 런타임 가드.
PreToolUse (Agent 호출 직전 모델 적정성 경고) + UserPromptSubmit (LLM-overuse
키워드 자동 탐지) 두 종류 지원.

출력: userprompt 모드는 plain stdout(모델 컨텍스트 주입). pretooluse 모드는 경고가
있을 때 hookSpecificOutput.additionalContext를 담은 JSON을 stdout에 출력해 모델
컨텍스트에 주입하고, 동일 경고를 사람이 읽는 평문으로 stderr에도 남긴다(로컬 디버그용).
exit 0 (블로킹 안 함 — 가이드 전용).

Usage:
  python3 hook_check.py pretooluse       # Claude Code가 stdin으로 payload 전달
  python3 hook_check.py userprompt
  python3 hook_check.py --self-test      # 샘플 payload로 자체 테스트

settings.json 예제:
{
  "hooks": {
    "PreToolUse": [{"matcher": "Task|Agent",
      "hooks": [{"type": "command",
        "command": "python3 /path/to/tokensave/scripts/hook_check.py pretooluse"}]}],
    "UserPromptSubmit": [{
      "hooks": [{"type": "command",
        "command": "python3 /path/to/tokensave/scripts/hook_check.py userprompt"}]}]
  }
}

표준 라이브러리만.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# model_selector import (가능하면)
sys.path.insert(0, str(Path(__file__).parent.resolve()))
try:
    from model_selector import (
        DETERMINISTIC_KEYWORDS, OPUS_KEYWORDS, HAIKU_KEYWORDS,
        SONNET_KEYWORDS, recommend,
    )
    HAS_MODEL_SELECTOR = True
except ImportError:
    HAS_MODEL_SELECTOR = False


# ─── 룰 1: PreToolUse Task — Agent spawn 직전 ────────────────────────────────

def check_pretooluse(payload: dict) -> list[str]:
    """Claude Code PreToolUse hook payload 분석.

    subagent spawn tool payload 예시 (subset) — 구버전 "Task", 현행 "Agent":
      {"tool_name": "Agent", "tool_input": {"subagent_type": "...",
       "description": "...", "prompt": "..."}}
    """
    warnings = []
    tool_name = payload.get("tool_name", "")
    if tool_name not in ("Task", "Agent"):
        return warnings  # subagent spawn 아니면 통과

    tool_input = payload.get("tool_input", {})
    desc = str(tool_input.get("description", "")) + " " + str(tool_input.get("prompt", ""))
    subagent_type = tool_input.get("subagent_type", "")

    # 1. 결정적 keyword 검출
    if HAS_MODEL_SELECTOR:
        for pattern, reason, matrix_ref in DETERMINISTIC_KEYWORDS:
            if re.search(pattern, desc, re.IGNORECASE):
                warnings.append(
                    f"[tokensave PRE-FLIGHT] 결정적 keyword 감지: '{reason}' (matrix {matrix_ref}). "
                    f"Python 분기 검토. 확신하면 진행."
                )
                break

    # 2. opus 명시 + 작은 작업 검출
    text_lower = desc.lower()
    if "opus" in text_lower and any(kw in text_lower for kw in
                                     ["grep", "탐색", "카운트", "boilerplate", "read-only", "짧은"]):
        warnings.append(
            "[tokensave PRE-FLIGHT] opus + 탐색/짧은 작업 — Haiku 가능 [task_to_model_matrix #2·22]"
        )

    # 3. 5+ agent fan-out 검출 (description에 다중 spawn 의도)
    multi_spawn_signals = re.findall(r"(\d+)\s*(?:인|명|agent)", desc)
    if multi_spawn_signals:
        for n_str in multi_spawn_signals:
            try:
                n = int(n_str)
                if n >= 5:
                    warnings.append(
                        f"[tokensave PRE-FLIGHT] {n}+ agent fan-out — "
                        "단일 세션 가능성 점검? [A003 7× cost]"
                    )
                    break
            except ValueError:
                pass

    # 4. 결정 트리: 모델 추천 자동 호출 (가능 시)
    if HAS_MODEL_SELECTOR and desc.strip() and len(desc) > 30:
        try:
            r = recommend(desc[:500])  # 너무 길면 자름
            if r.recommended_model == "python":
                warnings.append(
                    f"[tokensave model_selector] 이 작업은 Python으로 처리 가능 "
                    f"(matrix {r.matrix_row}, {r.rationale}). 절감 -100% (LLM 0회)."
                )
            elif r.recommended_model in ("haiku", "sonnet") and "opus" in str(subagent_type).lower():
                warnings.append(
                    f"[tokensave model_selector] 추천 {r.recommended_model}, "
                    f"vs Opus 절감 {r.cost_vs_opus_pct:+.1f}% (matrix {r.matrix_row})"
                )
        except Exception:
            pass

    return warnings


# ─── 룰 2: UserPromptSubmit — 사용자 입력 LLM-overuse 키워드 탐지 ───────────

# 한글 조사 문제: Python unicode \w는 한글도 word char라 "opus로"의 s-로 사이에
# \b가 성립하지 않는다. 키워드 뒤 조사를 선택적으로 허용하고 그 뒤 비-word를 요구한다.
_JOSA = r"(?:으로|에서|부터|까지|은|는|이|가|을|를|로|와|과|도|만|의|에)?"
_KO_END = _JOSA + r"(?=\W|$)"

OVERUSE_KEYWORDS_PATTERNS = [
    (rf"\b(?:모두|전부|전체){_JOSA}\s*opus{_KO_END}",
     "모든 agent을 opus로 — anti-pattern [C1.1, 사용자 99.0% 안 됨]"),
    (rf"\b(?:5|10|15)\s*인\s*팀{_KO_END}",
     "5+ 인 팀 — 7×~15× cost multiplier [C3.1]. 진입 전 단일 세션 가능성 자문"),
    (rf"에이전트\s*팀{_JOSA}.*추가{_KO_END}|신규\s*하네스{_KO_END}",
     "신규 하네스 — 기존 하네스로 충분한가? spawn 20K~85K 회수 가능한가? [C6.1]"),
    (rf"(?:모두|전체|무제한){_JOSA}\s*병렬{_KO_END}",
     "병렬 무제한 — fanout cap (3~5) 권고 [C3.2]"),
    (rf"\b1시간{_JOSA}.*세션{_KO_END}|장시간\s*세션{_KO_END}",
     "Kitchen-sink session 위험 [C4.4]. /clear, /compact 60% 전"),
    (rf"\bopus{_KO_END}.*(?:\bgrep{_KO_END}|탐색{_KO_END}|파일\s*카운트{_KO_END}|\bboilerplate{_KO_END})",
     "Opus + 탐색/카운트 — Haiku 가능 [task #2·22]"),
    (rf"\bregex{_KO_END}.*\bopus{_KO_END}|\bopus{_KO_END}.*\bregex{_KO_END}",
     "Opus + regex — Python 분기 우선 [C2.1 HD-003, S-C09]"),
    (rf"\bBibTeX{_KO_END}.*\bopus{_KO_END}|인용\s*정규화{_KO_END}.*\bopus{_KO_END}",
     "Opus + BibTeX/인용 정규화 — pybtex 우선 [C2.2]"),
]


def check_userprompt(payload: dict) -> list[str]:
    """UserPromptSubmit hook payload 분석.

    Claude Code payload 예시:
      {"prompt": "사용자 입력 텍스트..."}
    """
    warnings = []
    prompt = str(payload.get("prompt", "")) or str(payload.get("user_prompt", ""))
    if not prompt:
        return warnings

    for pattern, msg in OVERUSE_KEYWORDS_PATTERNS:
        if re.search(pattern, prompt, re.IGNORECASE):
            warnings.append(f"[tokensave OVERUSE] {msg}")

    # 결정적 작업 keyword 탐지
    if HAS_MODEL_SELECTOR:
        for pattern, reason, matrix_ref in DETERMINISTIC_KEYWORDS:
            if re.search(pattern, prompt, re.IGNORECASE):
                warnings.append(
                    f"[tokensave OVERUSE] '{reason}' — Python 분기 권고 "
                    f"(matrix {matrix_ref})"
                )
                break

    # 컨텍스트 비대 신호
    if len(prompt) > 30000:
        warnings.append(
            f"[tokensave OVERUSE] 사용자 입력 {len(prompt):,}자 — "
            "컨텍스트 폭주 위험. 파일 분리 + Read tool 사용 권고 [C4.4]"
        )

    return warnings


# ─── self-test ───────────────────────────────────────────────────────────────

SAMPLE_PRETOOLUSE = {
    "tool_name": "Agent",
    "tool_input": {
        "subagent_type": "pm-citation-formatter (opus)",
        "description": "BibTeX 생성하고 cross-reference 정규화",
        "prompt": "verbatim 1:1 매핑으로 인용 형식 변환"
    },
}

SAMPLE_USERPROMPT = {
    "prompt": "5인 팀 만들어서 모두 opus로 BibTeX 생성하고 grep으로 결정적 변환 작업해줘",
}


def self_test() -> int:
    print("=== Self Test 1: PreToolUse with deterministic keyword ===", file=sys.stderr)
    for w in check_pretooluse(SAMPLE_PRETOOLUSE):
        print(w, file=sys.stderr)
    print("", file=sys.stderr)
    print("=== Self Test 2: UserPromptSubmit with overuse signals ===", file=sys.stderr)
    for w in check_userprompt(SAMPLE_USERPROMPT):
        print(w, file=sys.stderr)
    return 0


# ─── main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(
        description="tokensave hook_check — PreToolUse / UserPromptSubmit guard. "
                    "Reads payload from stdin. userprompt mode emits warnings to plain "
                    "stdout (injected into model context). pretooluse mode emits warnings "
                    "as JSON on stdout (hookSpecificOutput.additionalContext, also "
                    "injected into model context) and duplicates them as plain text on "
                    "stderr (local debug log). exit 0."
    )
    ap.add_argument("mode", choices=["pretooluse", "userprompt", "self-test"])
    args = ap.parse_args()

    # Windows 레거시 콘솔(CP949 등)에서 stdout이 strict 인코딩이면 한글·특수문자
    # 출력 시 UnicodeEncodeError → exit 1이 될 수 있다. 세 스트림 모두 UTF-8로 고정
    # (stderr는 기본 backslashreplace라 안 죽지만 모지바케 방지).
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")

    if args.mode == "self-test":
        return self_test()

    # stdin에서 JSON payload 읽기
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        # 비-JSON이면 plain 텍스트로 취급
        payload = {"prompt": raw}
    except Exception:
        payload = {}

    if args.mode == "pretooluse":
        warnings = check_pretooluse(payload)
        # stderr에도 남겨 로컬 디버그(--debug)에서 눈으로 확인 가능하게.
        for w in warnings:
            print(w, file=sys.stderr)
        # PreToolUse는 plain-text stdout이 주입되지 않는다 — 모델 컨텍스트 주입은
        # hookSpecificOutput.additionalContext(구조화 JSON) 채널로만 된다(공식 문서
        # code.claude.com/docs/en/hooks "Available Decision Fields" 확인, 2026-07-19).
        # permissionDecision 필드는 절대 넣지 않는다 — "allow"조차 단순 통과가 아니라
        # 일반 대화형 승인 프롬프트를 건너뛰는 자동 승인으로 동작해, 사용자가 걸어둔
        # ask 규칙을 조용히 우회할 위험이 있다(code.claude.com/docs/en/hooks
        # #pretooluse-decision-control). 이 필드를 비우면(= 아예 안 주면) "결정 없음,
        # 정상 권한 흐름 계속"으로 처리된다(code.claude.com/docs/en/hooks-guide
        # #read-input-and-return-output) — 경고만 주입하고 싶은 tokensave 의도에 맞다.
        if warnings:
            print(json.dumps({
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "additionalContext": "\n".join(warnings),
                }
            }, ensure_ascii=False))
    else:
        warnings = check_userprompt(payload)
        # UserPromptSubmit은 plain stdout+exit 0만으로 모델 컨텍스트에 주입된다.
        for w in warnings:
            print(w)

    return 0  # 항상 통과 — 가이드만


if __name__ == "__main__":
    raise SystemExit(main())
