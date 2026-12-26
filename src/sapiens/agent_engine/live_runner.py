"""Optional OpenAI-compatible live LLM client using Python's standard library (`urllib`).

No extra SDK dependency is required. Users who wish to run live extraction or
follow-up selection prompts set:
  - `OPENAI_API_KEY` (required)
  - `OPENAI_BASE_URL` (optional, default: https://api.deepseek.com/v1)
  - `SAPIENS_LLM_MODEL` (optional, default: deepseek-reasoner)
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-reasoner"


def run_openai_compatible_prompt(
    prompt: str,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float | None = None,
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Send a single chat-completion prompt to any OpenAI-compatible endpoint.

    Omits `temperature` when `None` (recommended for reasoning models such as
    `deepseek-reasoner` or OpenAI `o`-series that ignore or reject it). Raises
    RuntimeError clearly if `OPENAI_API_KEY` is missing so offline users
    immediately see how to use cached replay instead.
    """
    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Set it (and optionally OPENAI_BASE_URL / "
            "SAPIENS_LLM_MODEL) for live calls, or use `sapiens agent-replay` offline."
        )

    endpoint = (base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    chosen_model = model or os.environ.get("SAPIENS_LLM_MODEL") or DEFAULT_MODEL
    url = f"{endpoint}/chat/completions"

    payload: dict[str, Any] = {
        "model": chosen_model,
        "messages": [{"role": "user", "content": prompt}],
    }
    if temperature is not None:
        payload["temperature"] = temperature
    body = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")[:400]
        raise RuntimeError(f"LLM API request failed (HTTP {exc.code}): {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"LLM API connection failed ({endpoint}): {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"LLM API returned invalid JSON: {exc}") from exc
