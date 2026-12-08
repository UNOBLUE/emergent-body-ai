"""Security and validation tests for scripts/auto_evolve.py."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import auto_evolve


def test_ast_validator_blocks_dangerous_imports_and_calls() -> None:
    with pytest.raises(ValueError, match="Forbidden import"):
        auto_evolve.validate_python_ast("src/emergent_body_ai/bad.py", "import os\nprint(os.environ)\n")

    with pytest.raises(ValueError, match="Forbidden import from"):
        auto_evolve.validate_python_ast("experiments/bad.py", "from subprocess import run\n")

    with pytest.raises(ValueError, match="Forbidden call"):
        auto_evolve.validate_python_ast("src/emergent_body_ai/bad.py", "x = eval('1+1')\n")

    with pytest.raises(ValueError, match="Forbidden attribute"):
        auto_evolve.validate_python_ast("src/emergent_body_ai/bad.py", "x = obj.environ\n")


def test_ast_validator_allows_safe_code() -> None:
    safe_code = "import math\nfrom dataclasses import dataclass\n\n@dataclass\nclass Foo:\n    x: float = 1.0\n"
    auto_evolve.validate_python_ast("src/emergent_body_ai/good.py", safe_code)


def test_build_sandboxed_env_excludes_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "secret-gemini-key")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "secret-gmail-pass")
    monkeypatch.setenv("GITHUB_TOKEN", "secret-gh-token")
    env = auto_evolve.build_sandboxed_env()
    assert "GEMINI_API_KEY" not in env
    assert "GMAIL_APP_PASSWORD" not in env
    assert "GITHUB_TOKEN" not in env
    assert "PYTHONPATH" in env


def test_write_proposed_files_blocks_disallowed_paths() -> None:
    with pytest.raises(ValueError, match="Disallowed file path"):
        auto_evolve.write_proposed_files([{"path": ".github/workflows/pwn.yml", "content": "x"}])

    with pytest.raises(ValueError, match="Disallowed file path"):
        auto_evolve.write_proposed_files([{"path": "src/../scripts/pwn.py", "content": "x"}])


def test_sanitize_error_text_redacts_keys() -> None:
    raw = "Error calling https://example.com?key=AIzaSyDummyKey12345678901234567890"
    cleaned = auto_evolve.sanitize_error_text(raw, api_key="AIzaSyDummyKey12345678901234567890")
    assert "AIzaSy" not in cleaned
    assert "[REDACTED]" in cleaned
