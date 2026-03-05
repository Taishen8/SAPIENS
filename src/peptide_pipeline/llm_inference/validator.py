from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def validate_llm_results(
    results_path: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    results_path = Path(results_path)

    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")

    valid_count = 0
    error_count = 0
    empty_count = 0
    errors: list[dict[str, str]] = []

    with open(results_path, "r", encoding="utf-8", errors="replace") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                result = json.loads(line)
            except json.JSONDecodeError as e:
                error_count += 1
                errors.append({
                    "line": line_num,
                    "error": f"JSON decode error: {e}",
                })
                continue

            custom_id = result.get("custom_id", f"line_{line_num}")

            if "error" in result:
                error_count += 1
                errors.append({
                    "custom_id": custom_id,
                    "error": str(result["error"]),
                })
                continue

            try:
                content = result["response"]["body"]["choices"][0]["message"]["content"]
                if not content or not content.strip():
                    empty_count += 1
                    errors.append({
                        "custom_id": custom_id,
                        "error": "Empty content",
                    })
                    continue

                if "|" not in content:
                    empty_count += 1
                    errors.append({
                        "custom_id": custom_id,
                        "error": "No table found in content",
                    })
                    continue

                valid_count += 1

            except (KeyError, IndexError) as e:
                error_count += 1
                errors.append({
                    "custom_id": custom_id,
                    "error": f"Missing field: {e}",
                })

    report = {
        "results_path": str(results_path),
        "valid_count": valid_count,
        "error_count": error_count,
        "empty_count": empty_count,
        "total": valid_count + error_count + empty_count,
        "errors": errors[:20] if len(errors) > 20 else errors,
        "errors_truncated": len(errors) > 20,
    }

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2))

    return report
