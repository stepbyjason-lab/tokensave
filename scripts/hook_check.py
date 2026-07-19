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
  python3 hook_check.py self-test        # 샘플 payload로 자체 테스트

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

    # tool_input 키가 없거나 값이 명시적으로 None/list/str 등이어도 죽지 않게 방어.
    # payload.get("tool_input", {})의 default는 키가 "없을 때만" 적용되지, 키 값이
    # null이면 default가 안 먹어 None.get() 크래시로 이어진다.
    tool_input = payload.get("tool_input") or {}
    if not isinstance(tool_input, dict):
        tool_input = {}
    desc = str(tool_input.get("description", "")) + " " + str(tool_input.get("prompt", ""))
    subagent_type = tool_input.get("subagent_type", "")

    # 1. 결정적 keyword 검출
    if HAS_MODEL_SELECTOR:
        for pattern, reason, matrix_ref in DETERMINISTIC_KEYWORDS:
            if re.search(pattern, desc, re.IGNORECASE | re.DOTALL):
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
# \b가 성립하지 않는다. 조사를 최대 2개까지 스택 허용(예: "로만", "에서는")하고 그
# 뒤 비-word를 요구한다 — 조사 1개만 허용하던 이전 버전은 "opus로만" 같은 스택형을
# 놓쳤다.
_JOSA = r"(?:으로|에서|부터|까지|은|는|이|가|을|를|로|와|과|도|만|의|에){0,2}"
_KO_END = _JOSA + r"(?=\W|$)"

# 라틴 키워드(opus, grep, regex, BibTeX, boilerplate) 전용 뒷경계: 다음 문자가
# 라틴 알파벳/숫자가 아니면 통과 — 한글 조사·활용형("opus로만", "grep해줘" 등)이
# 뭐가 오든 다 허용하고 "opusX" 같은 진짜 다른 라틴 토큰만 배제한다. opus·grep 등이
# 문장의 유일한 트리거 키워드로 단독 매칭되는 자리(전체/모두/전부 + opus 패턴)에는
# 쓰지 않는다 — "opus로봇"(오퍼스 + 로봇, 무관한 명사) 같은 우연한 한글 복합어까지
# 통과시켜 오탐을 만들기 때문에, 그 자리는 조사 화이트리스트 기반 _KO_END를 그대로
# 쓴다(다른 필수 키워드와 짝지어 나오는 패턴에서만 _LATIN_END를 쓰면 이런 복합어
# 오탐 없이 안전하다).
_LATIN_END = r"(?=[^A-Za-z0-9]|$)"

# 순수 한글 키워드(팀·병렬·세션·하네스·추가·정규화·탐색·카운트)는 뒷경계 요구
# 자체를 없앤다 — "추가해줘"·"탐색했음" 같은 활용형을 조사 화이트리스트로 전부
# 나열할 수 없고, 이 hook은 advisory only라 과매칭 비용이 낮다(recall 우선).
#
# 알려진 트레이드오프(공시, 2026-07-19 Codex 재검증 iter 2에서 재현 확인):
# 순수 한글 키워드는 뒷경계를 요구하지 않아(활용형·조사 스택 recall 우선)
# "탐색기"처럼 무관한 복합어 안에서도 부분매칭될 수 있다. 재현된 오탐:
#   "opus로봇과 탐색기의 역사"     → Opus+탐색 경고 (오탐 — "탐색기"는 무관한 명사)
#   "regex엔진과 opus로봇 이야기"  → Opus+regex 경고 (오탐)
#   "BibTeX파일과 opus로봇 이야기" → Opus+BibTeX 경고 (오탐)
#   "opus_bot 탐색기 프로젝트"     → Opus+탐색 경고 (오탐)
# 완전한 해결은 한글 형태소 분석기(mecab·konlpy)가 필요한데, 이 스크립트는
# 표준 라이브러리만 쓰는 정책이라 범위 밖이다. advisory-only 도구라 오탐
# 비용은 낮다고 판단해 recall을 precision보다 우선함. 재설계하지 않고 이
# 트레이드오프만 문서화해 남긴다 — 로직은 의도적으로 그대로 둔다.
OVERUSE_KEYWORDS_PATTERNS = [
    (rf"\b(?:모두|전부|전체){_JOSA}\s*opus{_KO_END}",
     "모든 agent을 opus로 — anti-pattern [C1.1, 사용자 99.0% 안 됨]"),
    (rf"에이전트\s*팀{_JOSA}.*추가|신규\s*하네스",
     "신규 하네스 — 기존 하네스로 충분한가? spawn 20K~85K 회수 가능한가? [C6.1]"),
    (rf"(?:모두|전체|무제한){_JOSA}\s*병렬",
     "병렬 무제한 — fanout cap (3~5) 권고 [C3.2]"),
    (rf"\b1시간{_JOSA}.*세션|장시간\s*세션",
     "Kitchen-sink session 위험 [C4.4]. /clear, /compact 60% 전"),
    (rf"\bopus{_LATIN_END}.*(?:\bgrep{_LATIN_END}|탐색|파일\s*카운트|\bboilerplate{_LATIN_END})",
     "Opus + 탐색/카운트 — Haiku 가능 [task #2·22]"),
    (rf"\bregex{_LATIN_END}.*\bopus{_LATIN_END}|\bopus{_LATIN_END}.*\bregex{_LATIN_END}",
     "Opus + regex — Python 분기 우선 [C2.1 HD-003, S-C09]"),
    (rf"\bBibTeX{_LATIN_END}.*\bopus{_LATIN_END}|인용\s*정규화.*\bopus{_LATIN_END}",
     "Opus + BibTeX/인용 정규화 — pybtex 우선 [C2.2]"),
]

# "N인/명 팀" — 5·10·15 리터럴이 아니라 숫자를 캡처해 정수로 비교한다(check_pretooluse
# 의 multi_spawn_signals와 동일 구조). 이전 버전은 rf"\b(?:5|10|15)\s*인\s*팀..."
# 처럼 3개 숫자만 리터럴로 잡아 6·7·8·9·11 등 "5+"의 나머지를 다 놓쳤다.
_TEAM_SIZE_RE = re.compile(r"(\d+)\s*(?:인|명)\s*팀")


def check_userprompt(payload: dict) -> list[str]:
    """UserPromptSubmit hook payload 분석.

    Claude Code payload 예시:
      {"prompt": "사용자 입력 텍스트..."}
    """
    warnings = []
    # payload.get(key, default)의 default는 키가 "없을 때만" 적용된다 — 키 값이
    # 명시적으로 null이면 default가 안 먹어 None이 그대로 나온다. or ""로 방어.
    prompt = str(payload.get("prompt") or "") or str(payload.get("user_prompt") or "")
    if not prompt:
        return warnings

    for pattern, msg in OVERUSE_KEYWORDS_PATTERNS:
        if re.search(pattern, prompt, re.IGNORECASE | re.DOTALL):
            warnings.append(f"[tokensave OVERUSE] {msg}")

    # 5+ 인/명 팀 검출 (숫자 캡처 + 정수 비교 — OVERUSE_KEYWORDS_PATTERNS의 정적
    # 리터럴 목록으로는 5+를 다 못 잡아 여기 별도 로직으로 분리했다)
    for n_str in _TEAM_SIZE_RE.findall(prompt):
        try:
            n = int(n_str)
        except ValueError:
            continue
        if n >= 5:
            warnings.append(
                "[tokensave OVERUSE] 5+ 인 팀 — 7×~15× cost multiplier [C3.1]. "
                "진입 전 단일 세션 가능성 자문"
            )
            break

    # 결정적 작업 keyword 탐지
    if HAS_MODEL_SELECTOR:
        for pattern, reason, matrix_ref in DETERMINISTIC_KEYWORDS:
            if re.search(pattern, prompt, re.IGNORECASE | re.DOTALL):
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
    """main()의 실제 stdout/stderr I/O 계약을 subprocess로 검증한다.

    이전 버전은 check_*() 함수를 직접 호출해 결과를 stderr에 print만 하고
    assert가 없었다 — main()이 실제로 exit 0을 내는지, stdout/stderr가 규약대로
    분리되는지, pretooluse의 JSON이 유효한지는 전혀 검증하지 않았다. 여기서는
    실제 CLI 진입점(`python hook_check.py <mode>`)을 서브프로세스로 실행해
    확인한다.
    """
    import subprocess

    script = str(Path(__file__).resolve())
    failures: list[str] = []

    def run(mode: str, stdin_text: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-X", "utf8", script, mode],
            input=stdin_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    # (a) userprompt: exit 0 + stdout에 경고 텍스트 존재
    r1 = run("userprompt", json.dumps(SAMPLE_USERPROMPT, ensure_ascii=False))
    if r1.returncode != 0:
        failures.append(f"userprompt exit={r1.returncode} (expected 0). stderr={r1.stderr!r}")
    elif not r1.stdout.strip():
        failures.append("userprompt stdout이 비어있음 (경고 텍스트를 기대했음)")

    # (b) pretooluse: exit 0 + stdout이 유효 JSON + additionalContext 키 존재
    r2 = run("pretooluse", json.dumps(SAMPLE_PRETOOLUSE, ensure_ascii=False))
    if r2.returncode != 0:
        failures.append(f"pretooluse exit={r2.returncode} (expected 0). stderr={r2.stderr!r}")
    else:
        try:
            data = json.loads(r2.stdout)
            if "additionalContext" not in data.get("hookSpecificOutput", {}):
                failures.append(f"pretooluse stdout JSON에 additionalContext 없음: {r2.stdout!r}")
        except json.JSONDecodeError:
            failures.append(f"pretooluse stdout이 유효 JSON이 아님: {r2.stdout!r}")

    # (c) fail-open 계약: payload가 dict가 아니거나 키 값이 null이어도 항상 exit 0
    fail_open_cases = [
        ("userprompt", "null"),
        ("userprompt", "[1,2,3]"),
        ("userprompt", '"str"'),
        ("pretooluse", '{"tool_name":"Agent","tool_input":null}'),
        ("pretooluse", '{"tool_name":"Agent","tool_input":[1,2,3]}'),
    ]
    for mode, bad_payload in fail_open_cases:
        r = run(mode, bad_payload)
        if r.returncode != 0:
            failures.append(
                f"fail-open 깨짐: mode={mode} payload={bad_payload!r} exit={r.returncode} "
                f"stderr={r.stderr!r}"
            )

    # 참고용 — check_*() 직접호출 결과(로컬에서 눈으로 확인하고 싶을 때)
    print("=== (참고) check_pretooluse 직접호출 ===", file=sys.stderr)
    for w in check_pretooluse(SAMPLE_PRETOOLUSE):
        print(w, file=sys.stderr)
    print("=== (참고) check_userprompt 직접호출 ===", file=sys.stderr)
    for w in check_userprompt(SAMPLE_USERPROMPT):
        print(w, file=sys.stderr)

    if failures:
        print("\nSELF-TEST FAILED:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1

    print("\nSELF-TEST OK", file=sys.stderr)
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

    # top-level JSON이 dict가 아니면(null/list/string 등) 이후 payload.get() 호출이
    # 전부 AttributeError로 죽어 "항상 exit 0"이라는 이 스크립트의 계약을 깬다.
    # fail-open: dict가 아니면 빈 dict로 치환하고 경고 없이 통과시킨다.
    if not isinstance(payload, dict):
        payload = {}

    if args.mode == "pretooluse":
        warnings = check_pretooluse(payload)
        # stderr에도 남겨 눈으로 확인 가능하게. 이 스크립트 자체엔 --debug 플래그가
        # 없다(위 argparse는 pretooluse/userprompt/self-test 3개 positional만 받음)
        # — 여기서 말하는 --debug는 Claude Code CLI 자체의 `claude --debug` 실행
        # 옵션이다. 그 모드로 Claude Code를 띄우면 hook stderr 출력이 터미널에
        # 노출되어 로컬에서 바로 확인할 수 있다.
        for w in warnings:
            print(w, file=sys.stderr)
        # PreToolUse는 plain-text stdout이 주입되지 않는다 — 모델 컨텍스트 주입은
        # hookSpecificOutput.additionalContext(구조화 JSON) 채널로만 된다(공식 문서
        # code.claude.com/docs/en/hooks "Available Decision Fields" 확인, 2026-07-19).
        # permissionDecision 필드는 넣지 않는다 — "allow"를 넣어도 사용자가 이미
        # 걸어둔 deny/ask 규칙은 그대로 평가되고("allow"가 그 규칙을 우회하진
        # 않는다), "allow"가 실제로 건너뛰는 건 일반 대화형 승인 프롬프트뿐이다
        # (공식 문서 code.claude.com/docs/en/hooks-guide#read-input-and-return-output
        # 확인, 2026-07-19). 그래도 tokensave는 승인 흐름에 관여하는 것 자체를
        # 최소화하려고 이 필드를 아예 생략한다 — 필드를 안 주면 "결정 없음, 정상
        # 권한 흐름 계속"으로 처리된다(같은 문서) — 경고만 주입하고 싶은 tokensave
        # 의도에 맞다.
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
