"""User-facing configuration and exception diagnostics for the POC."""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER_VALUES = {
    "replace-me",
    "your-real-key",
    "your-real-google-api-key",
    "your-google-api-key",
}


@dataclass(frozen=True)
class SetupIssue:
    title: str
    detail: str
    fix: str


def _is_placeholder(value: str) -> bool:
    normalized = value.strip().lower()
    return normalized in PLACEHOLDER_VALUES or normalized.startswith("your-")


def find_setup_issues() -> list[SetupIssue]:
    issues: list[SetupIssue] = []
    env_path = PROJECT_ROOT / ".env"
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()

    if not api_key:
        if not env_path.exists():
            issues.append(
                SetupIssue(
                    title="Missing .env file",
                    detail=f"No environment file was found at {env_path}.",
                    fix="Copy .env.example to .env and add GOOGLE_API_KEY.",
                )
            )
        else:
            issues.append(
                SetupIssue(
                    title="Missing GOOGLE_API_KEY",
                    detail=f"{env_path} exists, but GOOGLE_API_KEY is absent or empty.",
                    fix="Add GOOGLE_API_KEY=your_actual_key to .env, save it, and restart Streamlit.",
                )
            )
    elif _is_placeholder(api_key):
        issues.append(
            SetupIssue(
                title="Placeholder GOOGLE_API_KEY",
                detail="GOOGLE_API_KEY still contains the example value rather than a real key.",
                fix="Replace it with a valid Google AI API key and restart Streamlit.",
            )
        )

    return issues


def runtime_summary() -> dict[str, str]:
    return {
        "python": sys.executable,
        "project": str(PROJECT_ROOT),
        "env_file": "found" if (PROJECT_ROOT / ".env").exists() else "missing",
        "google_api_key": "configured" if os.getenv("GOOGLE_API_KEY", "").strip() else "missing",
        "google_model": os.getenv("GOOGLE_MODEL", "gemini-2.5-flash"),
    }


def _exception_chain(exc: BaseException):
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _safe_message(exc: BaseException) -> str:
    message = str(exc).strip() or repr(exc)
    return re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED_API_KEY]", message)


def format_user_error(exc: BaseException) -> str:
    chain = list(_exception_chain(exc))
    combined = " | ".join(_safe_message(item) for item in chain)
    lowered = combined.lower()

    if "google_api_key" in lowered and any(token in lowered for token in ("missing", "required", "configured")):
        return "Missing GOOGLE_API_KEY: add it to Whiteboard_Tutor/.env and restart Streamlit."
    if any(token in lowered for token in ("reported as leaked", "permissiondenied", "permission denied", "403")):
        return "Google rejected this API key (403 / reported as leaked). Revoke it, create a new key, replace GOOGLE_API_KEY in .env, and restart Streamlit."
    if any(token in lowered for token in ("api key not valid", "api_key_invalid", "invalid api key", "unauthenticated", "401")):
        return "Invalid Google API key: replace GOOGLE_API_KEY in .env with a valid key, then restart Streamlit."
    if any(token in lowered for token in ("resource_exhausted", "quota", "rate limit", "429")):
        return "Google API quota/rate limit reached: check the key's quota or retry later."
    if ("model" in lowered and "not found" in lowered) or "404" in lowered:
        model = os.getenv("GOOGLE_MODEL", "gemini-2.5-flash")
        return f"Gemini model unavailable: GOOGLE_MODEL is '{model}'. Check the model name and access for this API key."
    if any(token in lowered for token in ("connection", "dns", "timeout", "timed out", "name resolution")):
        return "Network connection to Google failed: check internet access, proxy/firewall settings, and retry."

    root = chain[-1] if chain else exc
    return f"{type(root).__name__}: {_safe_message(root)}"
