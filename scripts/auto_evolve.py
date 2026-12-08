"""Closed-loop autonomous experiment & evolution cycle powered by Gemini API."""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

JST = dt.timezone(dt.timedelta(hours=9))
ROOT_DIR = Path(__file__).resolve().parent.parent
ALLOWED_PREFIXES = ("src/", "tests/", "experiments/")
DEFAULT_MODEL = "gemini-3.5-flash"

# Safe environment variables passed to AI-generated code / test subprocesses.
SAFE_ENV_KEYS = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "PYTHONDONTWRITEBYTECODE",
    "PYTHONUNBUFFERED",
)

FORBIDDEN_MODULES = frozenset(
    {
        "os",
        "subprocess",
        "socket",
        "http",
        "urllib",
        "requests",
        "httpx",
        "aiohttp",
        "ftplib",
        "smtplib",
        "telnetlib",
        "ctypes",
        "importlib",
        "shutil",
        "pty",
        "webbrowser",
        "pickle",
        "marshal",
    }
)
FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "__import__"})
FORBIDDEN_ATTRS = frozenset({"environ", "system", "popen", "spawn", "execv", "execl", "getenv"})


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def parse_consecutive_errors(state_md: str) -> int:
    match = re.search(r"連続エラー回数\*\*:\s*`?(\d+)`?", state_md)
    return int(match.group(1)) if match else 0


def is_paused(state_md: str) -> bool:
    return bool(re.search(r"ステータス\*\*:\s*`?paused`?", state_md))


def load_cycle_state() -> dict[str, Any]:
    path = ROOT_DIR / "reports" / "cycle_state.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_cycle_state(state: dict[str, Any]) -> None:
    path = ROOT_DIR / "reports" / "cycle_state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def compute_daily_budget(cycle_state: dict[str, Any], today: str) -> tuple[int, str]:
    """Closed-loop budget: adjust cycles/day from active projects & recent API health."""
    active_projects = int(os.environ.get("ACTIVE_PROJECTS_ESTIMATE", "2"))
    # Share capacity gently: 6 total slots / active projects, capped at [1, 3] for P2
    budget = max(1, min(3, 6 // max(1, active_projects)))
    reason = f"active_projects≈{active_projects} -> base {budget}/day"

    if cycle_state.get("last_quota_error_date") == today:
        budget = 1
        reason = "API quota/rate-limit detected today -> backoff to 1/day"
    elif cycle_state.get("consecutive_errors", 0) >= 2:
        budget = 1
        reason = "consecutive errors >= 2 -> backoff to 1/day"

    return budget, reason


def sanitize_error_text(text: str, api_key: str = "") -> str:
    """Redact potential API keys or tokens from error messages."""
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    text = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED_KEY]", text)
    text = re.sub(r"key=[^&\s]+", "key=[REDACTED]", text)
    return text


def call_gemini(prompt: str, api_key: str, model: str) -> tuple[dict[str, Any], dict[str, Any]]:
    candidates = [model]
    for fallback in ("gemini-3.5-flash", "gemini-flash-latest", "gemini-3.5-flash-lite"):
        if fallback not in candidates:
            candidates.append(fallback)

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 6144,
            "responseMimeType": "application/json",
        },
    }
    last_exc: Exception | None = None
    for idx, candidate_model in enumerate(candidates):
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{candidate_model}:generateContent"
        )
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        try:
            started = time.monotonic()
            with urllib.request.urlopen(req, timeout=150) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            elapsed = round(time.monotonic() - started, 3)
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            if text.startswith("```"):
                text = re.sub(r"^```(?:json)?\s*", "", text)
                text = re.sub(r"\s*```$", "", text)
            meta = data.get("usageMetadata") or {}
            usage = {
                "model": candidate_model,
                "input_tokens": int(meta.get("promptTokenCount") or 0),
                "output_tokens": int(meta.get("candidatesTokenCount") or 0),
                "total_tokens": int(meta.get("totalTokenCount") or 0),
                "duration_sec": elapsed,
            }
            return json.loads(text), usage
        except urllib.error.HTTPError as exc:
            body = sanitize_error_text(exc.read().decode("utf-8", errors="replace"), api_key)
            last_exc = RuntimeError(f"HTTP {exc.code} ({candidate_model}): {body[:400]}")
            if exc.code in (429, 500, 503) and idx < len(candidates) - 1:
                time.sleep(3)
                continue
            raise last_exc from exc
        except (TimeoutError, OSError, urllib.error.URLError, json.JSONDecodeError, KeyError, IndexError) as exc:
            msg = sanitize_error_text(str(exc), api_key)
            last_exc = RuntimeError(f"Transient/JSON error from {candidate_model}: {msg}")
            if idx < len(candidates) - 1:
                time.sleep(2)
                continue
            raise last_exc from exc
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No Gemini model candidates available")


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


def build_sandboxed_env() -> dict[str, str]:
    """Create a minimal environment without API keys, tokens, or credentials."""
    env: dict[str, str] = {}
    for key in SAFE_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    env["PYTHONPATH"] = str(ROOT_DIR / "src")
    return env


def validate_python_ast(rel_path: str, content: str) -> None:
    """Reject Python code with dangerous imports or dynamic execution calls."""
    if not rel_path.endswith(".py"):
        return
    try:
        tree = ast.parse(content, filename=rel_path)
    except SyntaxError as exc:
        raise ValueError(f"Syntax error in generated file {rel_path}: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_mod = alias.name.split(".")[0]
                if top_mod in FORBIDDEN_MODULES:
                    raise ValueError(f"Forbidden import '{alias.name}' in {rel_path}")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                top_mod = node.module.split(".")[0]
                if top_mod in FORBIDDEN_MODULES:
                    raise ValueError(f"Forbidden import from '{node.module}' in {rel_path}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                raise ValueError(f"Forbidden call '{node.func.id}()' in {rel_path}")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                raise ValueError(f"Forbidden attribute access '.{node.attr}' in {rel_path}")


def run_pytest() -> tuple[bool, str]:
    proc = subprocess.run(
        ["pytest", "-q"],
        cwd=ROOT_DIR,
        env=build_sandboxed_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    output = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, output


def run_experiments() -> tuple[bool, int, str]:
    """Run any experiments/run_*.py scripts and return (ok, executed_count, log)."""
    exp_dir = ROOT_DIR / "experiments"
    if not exp_dir.exists():
        return True, 0, "実験ディレクトリがまだありません（Phase 0/1 で experiments/run_*.py を作成可能）。"
    scripts = sorted(exp_dir.glob("run_*.py"))
    if not scripts:
        return True, 0, "experiments/run_*.py がまだありません（実験未実行）。"

    logs: list[str] = []
    all_ok = True
    executed = 0
    env = build_sandboxed_env()
    for script in scripts[-2:]:  # Run up to 2 most recent experiment scripts
        executed += 1
        try:
            proc = subprocess.run(
                ["python3", str(script)],
                cwd=ROOT_DIR,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()[-1500:]
            logs.append(f"[{script.name}] exit={proc.returncode}\n{out}")
            if proc.returncode != 0:
                all_ok = False
        except subprocess.TimeoutExpired:
            all_ok = False
            logs.append(f"[{script.name}] TIMEOUT (60s)")

    metrics_file = exp_dir / "latest_metrics.json"
    if metrics_file.exists():
        logs.append(f"[latest_metrics.json]\n{metrics_file.read_text(encoding='utf-8')[:1200]}")

    return all_ok, executed, "\n\n".join(logs)


def write_proposed_files(files: list[dict[str, str]]) -> list[str]:
    written: list[str] = []
    root_resolved = ROOT_DIR.resolve()
    for item in files:
        rel = item["path"].lstrip("/")
        if not rel.startswith(ALLOWED_PREFIXES) or ".." in Path(rel).parts:
            raise ValueError(f"Disallowed file path from model: {rel}")
        target = (ROOT_DIR / rel).resolve()
        if not str(target).startswith(str(root_resolved) + os.sep):
            raise ValueError(f"Path escapes repository root: {rel}")
        validate_python_ast(rel, item["content"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(item["content"], encoding="utf-8")
        written.append(rel)
    return written


def update_state_md(
    *,
    now_str: str,
    phase: str,
    status: str,
    errors: int,
    summary: str,
    analysis: str,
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
        f"- **実験結果の考察**: {analysis}\n"
        f"- **変更した主要ファイル**: {files_str}\n"
        "- **実行環境**: GitHub Actions (`auto/evolve`)\n"
        f"- **実行・評価結果**: {eval_result}\n"
        f"- **次のサイクルの予定（再計画）**: {next_plan}\n"
        f"- **課題・ブロッカー**: {blocker}\n"
    )
    (ROOT_DIR / ".agent" / "STATE.md").write_text(content, encoding="utf-8")


def _stage_generate(
    *,
    today: str,
    is_manual: bool,
    state_md: str,
    plan_md: str,
    cycle_state: dict[str, Any],
    budget_today: int,
    budget_reason: str,
    reports_dir: Path,
) -> dict[str, Any]:
    """Generate proposal using Gemini API without executing any AI-generated code."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL

    if is_paused(state_md) and not is_manual:
        return {"skipped": True, "skip_reason": "paused"}
    if not is_manual and cycle_state.get("runs_today", 0) >= budget_today:
        return {"skipped": True, "skip_reason": "throttle"}
    if not api_key:
        return {"skipped": True, "skip_reason": "no_api_key"}

    metrics_file = ROOT_DIR / "experiments" / "latest_metrics.json"
    pre_metrics = read_text(metrics_file)[:2000] if metrics_file.exists() else "実験メトリクスはまだありません。"

    prompt = (
        "あなたは `emergent-body-ai` プロジェクトの自律研究・開発エージェントです。\n"
        "目的は、生物学的妥当性（体節・対抗筋・感覚器・連続時間神経）を持つ原始モデルから、"
        "ホメオスタシス維持（負の報酬）と生殖必須化（局所解回避）、および環境因子の段階的調節（Scaffolding）によって"
        "創発的AIを育てることです。\n\n"
        "以下の「前回の実験メトリクス」を必ず考察したうえで、今回進める1つの小さな実装または実験改善を行ってください。\n"
        "実験スクリプト（`experiments/run_*.py`）がまだ無い場合や改善できる場合は、`experiments/run_phase0.py` 等を作成・更新して"
        "`experiments/latest_metrics.json` に数値指標を出力するようにしてください。\n\n"
        f"## 現在の PLAN.md\n{plan_md}\n\n"
        f"## 現在の STATE.md\n{state_md}\n\n"
        f"## 直近の実験メトリクス\n{pre_metrics}\n\n"
        f"## 現在のコードベース\n{collect_repo_context()}\n\n"
        "次のJSON形式のみで回答してください：\n"
        "{\n"
        '  "current_phase": "Phase 0 | Phase 1 | Phase 2 | Phase 3 | Phase 4",\n'
        '  "analysis": "直近の実験結果・現状に対する科学的考察（日本語、2〜3文）",\n'
        '  "task_summary": "今回実装・改善した1つの小さなタスクの要約（日本語）",\n'
        '  "files": [{"path": "src/emergent_body_ai/...", "content": "..."}],\n'
        '  "phase_transition": false,\n'
        '  "unexpected_result": null,\n'
        '  "next_plan": "次のサイクルで行う小さなタスク（日本語）"\n'
        "}\n"
        "注意: `files` のパスは必ず `src/`, `tests/`, `experiments/` のいずれかで始めてください。既存テストを壊さないでください。"
        "セキュリティ上、`os`, `subprocess`, `socket`, `urllib`, `requests`, `eval`, `exec` 等のシステム/ネットワーク呼び出しは禁止です。"
    )

    is_transient_api_error = False
    written: list[str] = []
    api_error: str | None = None
    try:
        proposal, usage = call_gemini(prompt, api_key, model)
        written = write_proposed_files(proposal.get("files", []))
        usage_path = reports_dir / f"{today}_usage.json"
        existing = json.loads(usage_path.read_text(encoding="utf-8")) if usage_path.exists() else {}
        usage_record = {
            "date": today,
            "model": usage.get("model", model),
            "cycles": int(existing.get("cycles", 0)) + 1,
            "api_calls": int(existing.get("api_calls", 0)) + 1,
            "input_tokens": int(existing.get("input_tokens", 0)) + int(usage.get("input_tokens", 0)),
            "output_tokens": int(existing.get("output_tokens", 0)) + int(usage.get("output_tokens", 0)),
            "total_tokens": int(existing.get("total_tokens", 0)) + int(usage.get("total_tokens", 0)),
            "duration_sec": round(float(existing.get("duration_sec", 0.0)) + float(usage.get("duration_sec", 0.0)), 3),
        }
        usage_path.write_text(json.dumps(usage_record, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        api_error = sanitize_error_text(str(exc), api_key)
        err_lower = api_error.lower()
        is_transient_api_error = any(
            tok in err_lower for tok in ("timed out", "timeout", "503", "429", "unavailable")
        )
        if "429" in api_error or "quota" in err_lower:
            cycle_state["last_quota_error_date"] = today
        proposal = {
            "current_phase": "Phase 0",
            "analysis": "一時的なAPIエラーまたは生成検証エラーが発生したため、次回再試行します。",
            "task_summary": "APIまたは生成検証エラーにより変更なし",
            "phase_transition": False,
            "unexpected_result": None,
            "next_plan": "前回エラーの原因確認後に再試行",
        }

    meta = {
        "skipped": False,
        "proposal": proposal,
        "written": written,
        "api_error": api_error,
        "is_transient_api_error": is_transient_api_error,
        "budget_today": budget_today,
        "budget_reason": budget_reason,
        "quota_error_date": cycle_state.get("last_quota_error_date"),
    }
    (reports_dir / "pending_proposal.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def _stage_verify(reports_dir: Path) -> dict[str, Any]:
    """Verify generated code in an isolated environment with no secrets."""
    meta_path = reports_dir / "pending_proposal.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if meta.get("skipped") or meta.get("api_error"):
        result = {
            "ok": False if meta.get("api_error") else True,
            "test_out": meta.get("api_error") or "skipped",
            "exp_ok": False,
            "exp_count": 0,
            "exp_log": "",
        }
        (reports_dir / "verify_result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result

    # Re-validate all python files in src/, tests/, experiments/ before running
    try:
        for base in ("src", "tests", "experiments"):
            base_dir = ROOT_DIR / base
            if base_dir.exists():
                for p in base_dir.rglob("*.py"):
                    rel = p.relative_to(ROOT_DIR).as_posix()
                    validate_python_ast(rel, p.read_text(encoding="utf-8"))
        test_ok, test_out = run_pytest()
        exp_ok, exp_count, exp_log = run_experiments()
        ok = test_ok and exp_ok
    except Exception as exc:  # noqa: BLE001
        ok = False
        test_out = f"Verification/AST error: {exc}"
        exp_ok = False
        exp_count = 0
        exp_log = ""

    result = {
        "ok": ok,
        "test_out": test_out,
        "exp_ok": exp_ok,
        "exp_count": exp_count,
        "exp_log": exp_log,
    }
    (reports_dir / "verify_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def _stage_finalize(
    *,
    now_str: str,
    today: str,
    is_manual: bool,
    state_md: str,
    cycle_state: dict[str, Any],
    reports_dir: Path,
) -> int:
    report_path = reports_dir / f"{today}.md"
    event_path = reports_dir / f"{today}_event.json"
    meta_path = reports_dir / "pending_proposal.json"
    verify_path = reports_dir / "verify_result.json"

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    verify = json.loads(verify_path.read_text(encoding="utf-8")) if verify_path.exists() else {}

    if meta.get("skipped"):
        reason = meta.get("skip_reason")
        if reason == "paused":
            report_path.write_text(
                f"# emergent-body-ai 日次レポート ({today})\n\nステータスが `paused` のためスキップしました。\n",
                encoding="utf-8",
            )
        elif reason == "throttle":
            event_path.write_text(
                json.dumps({"date": today, "skipped_by_throttle": True}, indent=2),
                encoding="utf-8",
            )
        elif reason == "no_api_key":
            report_path.write_text(
                f"# emergent-body-ai 日次レポート ({today})\n\n`GEMINI_API_KEY` 未設定のためスキップしました。\n",
                encoding="utf-8",
            )
        return 0

    prev_errors = parse_consecutive_errors(state_md)
    proposal = meta.get("proposal", {})
    written = meta.get("written", [])
    is_transient_api_error = bool(meta.get("is_transient_api_error", False))
    if meta.get("quota_error_date"):
        cycle_state["last_quota_error_date"] = meta["quota_error_date"]

    ok = bool(verify.get("ok", False))
    test_out = verify.get("test_out", "")
    exp_count = int(verify.get("exp_count", 0))
    exp_log = verify.get("exp_log", "")

    if ok:
        errors = 0
        status = "active"
        blocker = "なし"
        exp_status = f"実験 {exp_count} 件成功" if exp_count > 0 else "実験スクリプト未実行（0件）"
        eval_result = f"pytest 成功 (`{test_out.splitlines()[-1] if test_out else 'ok'}`) / {exp_status}"
    else:
        subprocess.run(
            ["git", "checkout", "--", "src", "tests", "experiments"],
            cwd=ROOT_DIR,
            check=False,
        )
        subprocess.run(
            ["git", "clean", "-fd", "src", "tests", "experiments"],
            cwd=ROOT_DIR,
            check=False,
        )
        errors = prev_errors if is_transient_api_error else prev_errors + 1
        status = "paused" if errors >= 3 else "active"
        blocker = f"失敗（連続 {errors} 回）: {test_out[:300]}"
        eval_result = f"テストまたは実験失敗のためロールバック\n```\n{test_out[:600]}\n```"

    if not is_manual:
        cycle_state["runs_today"] = cycle_state.get("runs_today", 0) + 1
    cycle_state["consecutive_errors"] = errors
    save_cycle_state(cycle_state)

    phase = proposal.get("current_phase", "Phase 0")
    analysis = proposal.get("analysis", "")
    summary = proposal.get("task_summary", "")
    next_plan = proposal.get("next_plan", "")
    # Disallow phase transition when no experiments were executed
    phase_transition = bool(proposal.get("phase_transition", False)) and ok and exp_count > 0
    unexpected = proposal.get("unexpected_result") if ok else None

    update_state_md(
        now_str=now_str,
        phase=phase,
        status=status,
        errors=errors,
        summary=summary,
        analysis=analysis,
        changed_files=written if ok else [],
        eval_result=eval_result,
        next_plan=next_plan,
        blocker=blocker,
    )

    budget_today = meta.get("budget_today", 1)
    budget_reason = meta.get("budget_reason", "")
    budget_label = (
        f"手動実行（上限対象外 / 自動枠 {cycle_state['runs_today']}/{budget_today}）"
        if is_manual
        else f"本日 {cycle_state['runs_today']}/{budget_today} 回目（{budget_reason}）"
    )
    report_md = (
        f"# emergent-body-ai 進捗・実験レポート ({now_str} JST)\n\n"
        f"- **フェーズ**: `{phase}` / **ステータス**: `{status}`\n"
        f"- **閉ループ頻度制御**: {budget_label}\n"
        f"- **実施内容**: {summary}\n"
        f"- **結果の考察**: {analysis}\n"
        f"- **変更ファイル**: {', '.join(written) if (ok and written) else 'なし'}\n"
        f"- **評価結果**: {eval_result}\n"
        f"- **Phase移行**: `{phase_transition}` / **予想外の結果**: {unexpected or 'なし'}\n"
        f"- **次回予定**: {next_plan}\n\n"
        "## 実験実行ログ\n"
        f"```\n{exp_log[:1500]}\n```\n"
    )
    report_path.write_text(report_md, encoding="utf-8")
    event_path.write_text(
        json.dumps(
            {
                "date": today,
                "phase": phase,
                "phase_transition": phase_transition,
                "unexpected_result": unexpected,
                "skipped_by_throttle": False,
                "experiments_executed": exp_count,
                "success": ok,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Autonomous evolution cycle")
    parser.add_argument(
        "--stage",
        choices=("all", "generate", "verify", "finalize"),
        default="all",
        help="Execution stage for job-isolated CI or local all-in-one run.",
    )
    args = parser.parse_args()

    now = dt.datetime.now(JST)
    today = now.date().isoformat()
    now_str = now.strftime("%Y-%m-%d %H:%M")
    is_manual = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"

    state_md = read_text(ROOT_DIR / ".agent" / "STATE.md")
    plan_md = read_text(ROOT_DIR / ".agent" / "PLAN.md")
    reports_dir = ROOT_DIR / "reports" / "daily"
    reports_dir.mkdir(parents=True, exist_ok=True)

    cycle_state = load_cycle_state()
    if cycle_state.get("date") != today:
        cycle_state["date"] = today
        cycle_state["runs_today"] = 0
    budget_today, budget_reason = compute_daily_budget(cycle_state, today)

    if args.stage in ("all", "generate"):
        meta = _stage_generate(
            today=today,
            is_manual=is_manual,
            state_md=state_md,
            plan_md=plan_md,
            cycle_state=cycle_state,
            budget_today=budget_today,
            budget_reason=budget_reason,
            reports_dir=reports_dir,
        )
        if args.stage == "generate":
            return 0 if not meta.get("skipped") or meta.get("skip_reason") else 0

    if args.stage in ("all", "verify"):
        _stage_verify(reports_dir)
        if args.stage == "verify":
            return 0

    return _stage_finalize(
        now_str=now_str,
        today=today,
        is_manual=is_manual,
        state_md=state_md,
        cycle_state=cycle_state,
        reports_dir=reports_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
