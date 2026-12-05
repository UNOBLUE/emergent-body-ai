"""Slow, low-quota autonomous development cycle powered by Gemini API."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

JST = dt.timezone(dt.timedelta(hours=9))
ROOT_DIR = Path(__file__).resolve().parent.parent
ALLOWED_PREFIXES = ("src/", "tests/", "experiments/")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def parse_consecutive_errors(state_md: str) -> int:
    match = re.search(r"連続エラー回数\*\*:\s*`?(\d+)`?", state_md)
    return int(match.group(1)) if match else 0


def is_paused(state_md: str) -> bool:
    return bool(re.search(r"ステータス\*\*:\s*`?paused`?", state_md))


def call_gemini(prompt: str, api_key: str, model: str) -> dict[str, Any]:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 4096,
            "responseMimeType": "application/json",
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text)


def collect_repo_context() -> str:
    files = []
    for base in ("src", "tests", "experiments"):
        base_dir = ROOT_DIR / base
        if not base_dir.exists():
            continue
        for p in sorted(base_dir.rglob("*.py")):
            rel = p.relative_to(ROOT_DIR).as_posix()
            content = p.read_text(encoding="utf-8")[:4000]
            files.append(f"### {rel}\n```python\n{content}\n```")
    return "\n\n".join(files)


def write_proposed_files(files: list[dict[str, str]]) -> list[str]:
    written: list[str] = []
    for item in files:
        rel = item["path"].lstrip("/")
        if not rel.startswith(ALLOWED_PREFIXES) or ".." in Path(rel).parts:
            raise ValueError(f"Disallowed file path from model: {rel}")
        target = ROOT_DIR / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(item["content"], encoding="utf-8")
        written.append(rel)
    return written


def run_pytest() -> tuple[bool, str]:
    proc = subprocess.run(
        ["pytest", "-q"],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    output = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, output


def update_state_md(
    *,
    now_str: str,
    phase: str,
    status: str,
    errors: int,
    summary: str,
    changed_files: list[str],
    eval_result: str,
    next_plan: str,
    blocker: str,
) -> None:
    files_str = ", ".join(changed_files) if changed_files else "なし"
    content = (
        "# プロジェクト実行状態 (STATE.md)\n\n"
        "- **プロジェクトID**: `emergent-body-ai`\n"
        f"- **現在のフェーズ**: `{phase}`\n"
        f"- **ステータス**: `{status}`\n"
        f"- **最終実行日時 (JST)**: `{now_str}`\n"
        f"- **連続エラー回数**: `{errors}` （3回で自動停止）\n\n"
        "## 直近サイクルのサマリー\n"
        f"- **実施内容**: {summary}\n"
        f"- **変更した主要ファイル**: {files_str}\n"
        "- **実行環境**: GitHub Actions (`auto/evolve`)\n"
        f"- **実行・評価結果**: {eval_result}\n"
        f"- **次のサイクルの予定（再計画）**: {next_plan}\n"
        f"- **課題・ブロッカー**: {blocker}\n"
    )
    (ROOT_DIR / ".agent" / "STATE.md").write_text(content, encoding="utf-8")


def main() -> int:
    now = dt.datetime.now(JST)
    today = now.date().isoformat()
    now_str = now.strftime("%Y-%m-%d %H:%M")

    state_path = ROOT_DIR / ".agent" / "STATE.md"
    plan_path = ROOT_DIR / ".agent" / "PLAN.md"
    state_md = read_text(state_path)
    plan_md = read_text(plan_path)

    reports_dir = ROOT_DIR / "reports" / "daily"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"{today}.md"
    event_path = reports_dir / f"{today}_event.json"

    if is_paused(state_md):
        report_path.write_text(
            f"# emergent-body-ai 日次レポート ({today})\n\nステータスが `paused` のため本日のサイクルをスキップしました。\n",
            encoding="utf-8",
        )
        return 0

    prev_errors = parse_consecutive_errors(state_md)
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

    if not api_key:
        report_path.write_text(
            f"# emergent-body-ai 日次レポート ({today})\n\n`GEMINI_API_KEY` 未設定のためスキップしました。\n",
            encoding="utf-8",
        )
        return 0

    prompt = (
        "あなたは `emergent-body-ai` プロジェクトの自律開発エージェントです。\n"
        "このプロジェクトは優先度 P2（低速・軽量）であり、1日に1つだけ小さな実装または実験タスクを完了させます。\n"
        "生物学的妥当性（体節・対抗筋・感覚器・連続時間神経）、ホメオスタシス維持（負の報酬）、生殖必須化（局所解回避）、"
        "環境因子の段階的調節（Scaffolding）を重視してください。\n\n"
        f"## 現在の PLAN.md\n{plan_md}\n\n"
        f"## 現在の STATE.md\n{state_md}\n\n"
        f"## 現在のコードベース\n{collect_repo_context()}\n\n"
        "次のJSON形式のみで回答してください：\n"
        "{\n"
        '  "current_phase": "Phase 0 | Phase 1 | Phase 2 | Phase 3 | Phase 4",\n'
        '  "task_summary": "今回実装した1つの小さなタスクの要約（日本語）",\n'
        '  "files": [{"path": "src/emergent_body_ai/...", "content": "..."}],\n'
        '  "phase_transition": false,\n'
        '  "unexpected_result": null,\n'
        '  "next_plan": "次のサイクルで行う小さなタスク（日本語）"\n'
        "}\n"
        "注意: `files` のパスは必ず `src/`, `tests/`, `experiments/` のいずれかで始めてください。既存テストを壊さないでください。"
    )

    try:
        proposal = call_gemini(prompt, api_key, model)
        written = write_proposed_files(proposal.get("files", []))
        ok, test_out = run_pytest()
    except (urllib.error.URLError, json.JSONDecodeError, KeyError, ValueError) as exc:
        ok = False
        written = []
        test_out = f"API/Validation error: {exc}"
        proposal = {
            "current_phase": "Phase 0",
            "task_summary": "APIまたは生成検証エラーにより変更なし",
            "phase_transition": False,
            "unexpected_result": None,
            "next_plan": "前回エラーの原因確認後に再試行",
        }

    if ok:
        errors = 0
        status = "active"
        blocker = "なし"
        eval_result = f"pytest 成功 (`{test_out.splitlines()[-1] if test_out else 'ok'}`)"
    else:
        subprocess.run(["git", "checkout", "--", "src", "tests"], cwd=ROOT_DIR, check=False)
        errors = prev_errors + 1
        status = "paused" if errors >= 3 else "active"
        blocker = f"テスト失敗（連続 {errors} 回）: {test_out[:300]}"
        eval_result = f"pytest 失敗のためコード変更をロールバック\n```\n{test_out[:600]}\n```"

    phase = proposal.get("current_phase", "Phase 0")
    summary = proposal.get("task_summary", "")
    next_plan = proposal.get("next_plan", "")
    phase_transition = bool(proposal.get("phase_transition", False)) and ok
    unexpected = proposal.get("unexpected_result") if ok else None

    update_state_md(
        now_str=now_str,
        phase=phase,
        status=status,
        errors=errors,
        summary=summary,
        changed_files=written if ok else [],
        eval_result=eval_result,
        next_plan=next_plan,
        blocker=blocker,
    )

    report_md = (
        f"# emergent-body-ai 日次進捗レポート ({today})\n\n"
        f"- **フェーズ**: `{phase}`\n"
        f"- **ステータス**: `{status}`\n"
        f"- **実施内容**: {summary}\n"
        f"- **変更ファイル**: {', '.join(written) if (ok and written) else 'なし'}\n"
        f"- **評価結果**: {eval_result}\n"
        f"- **Phase移行**: `{phase_transition}`\n"
        f"- **予想外の結果**: {unexpected or 'なし'}\n"
        f"- **次回予定**: {next_plan}\n"
    )
    report_path.write_text(report_md, encoding="utf-8")
    event_path.write_text(
        json.dumps(
            {
                "date": today,
                "phase": phase,
                "phase_transition": phase_transition,
                "unexpected_result": unexpected,
                "success": ok,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
