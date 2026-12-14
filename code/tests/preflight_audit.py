"""Phase 6 Final Preflight Audit before packaging code.zip and submission."""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = CODE_DIR.parent
DATASET_DIR = REPO_DIR / "dataset"
OUTPUT_CSV = REPO_DIR / "output.csv"
EVAL_MD = CODE_DIR / "evaluation" / "evaluation.md"
USAGE_MD = CODE_DIR / "evaluation" / "usage_report.md"
LOG_TXT = REPO_DIR / "log.txt"

EXPECTED_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"sk-or-v1-[A-Za-z0-9]{20,}"),
    re.compile(r"gsk_[A-Za-z0-9]{20,}"),
]


def main() -> int:
    errors = []

    # 1. Check output.csv
    if not OUTPUT_CSV.exists():
        errors.append("Missing repo-root output.csv")
    else:
        raw_bytes = OUTPUT_CSV.read_bytes()
        if b"\r\n" in raw_bytes:
            errors.append("output.csv contains CRLF line endings (must be LF)")
        with open(DATASET_DIR / "marketing_requests.csv", encoding="utf-8", newline="") as f:
            expected_ids = [r["case_id"] for r in csv.DictReader(f)]
        with open(OUTPUT_CSV, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != EXPECTED_HEADER:
                errors.append(f"output.csv header mismatch: {reader.fieldnames}")
            rows = list(reader)
        if len(rows) != 500:
            errors.append(f"output.csv row count {len(rows)} != 500")
        got_ids = [r["case_id"] for r in rows]
        if len(set(got_ids)) != 500 or set(got_ids) != set(expected_ids):
            errors.append("output.csv case_id set does not match 500 unique scored requests")
        for idx, r in enumerate(rows):
            for col in EXPECTED_HEADER:
                if col.endswith("_json"):
                    cell = r[col]
                    if "\n" in cell or "\r" in cell:
                        errors.append(f"row {idx} ({r['case_id']}) {col} contains newline")
                    try:
                        parsed = json.loads(cell)
                        if not isinstance(parsed, list):
                            errors.append(f"row {idx} ({r['case_id']}) {col} is not a JSON list")
                    except Exception as exc:
                        errors.append(f"row {idx} ({r['case_id']}) {col} invalid JSON: {exc}")

    # 2. Check evaluation.md covers all 500 case_ids
    if not EVAL_MD.exists():
        errors.append("Missing code/evaluation/evaluation.md")
    else:
        eval_txt = EVAL_MD.read_text(encoding="utf-8")
        with open(DATASET_DIR / "marketing_requests.csv", encoding="utf-8", newline="") as f:
            expected_ids = [r["case_id"] for r in csv.DictReader(f)]
        missing_eval = [cid for cid in expected_ids if f"`{cid}`" not in eval_txt]
        if missing_eval:
            errors.append(f"evaluation.md missing {len(missing_eval)} case_ids: {missing_eval[:5]}")

    # 3. Check usage_report.md
    if not USAGE_MD.exists():
        errors.append("Missing code/evaluation/usage_report.md")
    else:
        u_txt = USAGE_MD.read_text(encoding="utf-8")
        for kw in ("Provider", "Model", "Input Tokens", "Output Tokens", "Total Tokens", "Estimated Cost", "Per-Request"):
            if kw not in u_txt:
                errors.append(f"usage_report.md missing expected section/column: {kw}")

    # 4. Check 500 scored agent traces exist
    traces_dir = CODE_DIR / "traces" / "cases"
    trace_files = list(traces_dir.glob("*.json")) if traces_dir.exists() else []
    if len(trace_files) < 500:
        errors.append(f"Expected 500 scored traces in code/traces/cases/, found {len(trace_files)}")

    # 5. Secret scan across code/, output.csv, log.txt
    if (REPO_DIR / ".env").exists():
        print("NOTE: .env exists locally (make sure it is excluded from code.zip and git).")
    scan_paths = [OUTPUT_CSV, LOG_TXT] + [
        p for p in CODE_DIR.rglob("*")
        if p.is_file()
        and ".venv" not in p.parts
        and "__pycache__" not in p.parts
        and p.suffix in (".py", ".md", ".txt", ".json", ".jsonl", ".csv", ".example")
    ]
    for sp in scan_paths:
        if not sp.exists():
            continue
        txt = sp.read_text(encoding="utf-8", errors="ignore")
        for pat in SECRET_PATTERNS:
            if pat.search(txt):
                errors.append(f"Potential secret match in {sp}")

    print("=== PHASE 6 PREFLIGHT AUDIT ===")
    if errors:
        print(f"FAILED with {len(errors)} error(s):")
        for e in errors[:25]:
            print("  -", e)
        return 1
    print("ALL PREFLIGHT CHECKS PASSED 100%!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
