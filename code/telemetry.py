"""Centralized LLM & multimodal usage telemetry ledger (JSONL).

Records every local Ollama ($0.00) and optional cloud model call with exact
token counts and estimated USD cost for `code/evaluation/usage_report.md`.
"""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

CODE_DIR = Path(__file__).resolve().parent
DEFAULT_LEDGER_PATH = CODE_DIR / "traces" / "usage_ledger.jsonl"

# Per-1M token pricing (USD). Local Ollama & faster-whisper are strictly $0.00.
MODEL_PRICING_PER_1M: Dict[str, Dict[str, float]] = {
    "ollama": {"input": 0.0, "output": 0.0},
    "local": {"input": 0.0, "output": 0.0},
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
}

_LOCK = threading.Lock()


def estimate_cost_usd(provider: str, model: str, input_tokens: int, output_tokens: int) -> float:
    prov = (provider or "").lower()
    if prov in ("ollama", "local", "faster-whisper"):
        return 0.0
    rates = MODEL_PRICING_PER_1M.get(model) or MODEL_PRICING_PER_1M.get(prov) or {"input": 0.0, "output": 0.0}
    cost = (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000.0
    return round(cost, 8)


def log_usage(
    *,
    provider: str,
    model: str,
    stage: str,
    case_id: Optional[str] = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    calls: int = 1,
    duration_sec: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
) -> Dict[str, Any]:
    """Append one model usage event to usage_ledger.jsonl."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    cost = estimate_cost_usd(provider, model, input_tokens, output_tokens)
    record: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "provider": provider,
        "model": model,
        "stage": stage,
        "case_id": case_id,
        "calls": int(calls),
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "total_tokens": int(input_tokens) + int(output_tokens),
        "estimated_cost_usd": cost,
    }
    if duration_sec is not None:
        record["duration_sec"] = round(float(duration_sec), 3)
    if extra:
        record["extra"] = extra

    line = json.dumps(record, ensure_ascii=False)
    with _LOCK:
        with open(ledger_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
    return record


def reset_ledger(ledger_path: Path = DEFAULT_LEDGER_PATH) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        ledger_path.write_text("", encoding="utf-8")


def read_ledger(ledger_path: Path = DEFAULT_LEDGER_PATH) -> List[Dict[str, Any]]:
    if not ledger_path.exists():
        return []
    rows = []
    with open(ledger_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize_ledger(
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    num_requests: int = 500,
    stages: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Aggregate usage by (provider, model) and overall totals + per-request averages."""
    rows = read_ledger(ledger_path)
    if stages is not None:
        stage_set = set(stages)
        rows = [r for r in rows if r.get("stage") in stage_set]

    by_model: Dict[tuple, Dict[str, Any]] = {}
    totals = {
        "calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "estimated_cost_usd": 0.0,
    }

    for r in rows:
        key = (r.get("provider", "unknown"), r.get("model", "unknown"))
        if key not in by_model:
            by_model[key] = {
                "provider": key[0],
                "model": key[1],
                "stages": set(),
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
            }
        m = by_model[key]
        m["stages"].add(r.get("stage", ""))
        m["calls"] += int(r.get("calls", 1))
        m["input_tokens"] += int(r.get("input_tokens", 0))
        m["output_tokens"] += int(r.get("output_tokens", 0))
        m["total_tokens"] += int(r.get("total_tokens", 0))
        m["estimated_cost_usd"] += float(r.get("estimated_cost_usd", 0.0))

        totals["calls"] += int(r.get("calls", 1))
        totals["input_tokens"] += int(r.get("input_tokens", 0))
        totals["output_tokens"] += int(r.get("output_tokens", 0))
        totals["total_tokens"] += int(r.get("total_tokens", 0))
        totals["estimated_cost_usd"] += float(r.get("estimated_cost_usd", 0.0))

    models_list = []
    for m in sorted(by_model.values(), key=lambda x: (x["provider"], x["model"])):
        m["stages"] = sorted(m["stages"])
        m["estimated_cost_usd"] = round(m["estimated_cost_usd"], 6)
        models_list.append(m)

    totals["estimated_cost_usd"] = round(totals["estimated_cost_usd"], 6)
    denom = max(1, num_requests)
    averages = {
        "num_requests": num_requests,
        "avg_calls_per_request": round(totals["calls"] / denom, 2),
        "avg_input_tokens_per_request": round(totals["input_tokens"] / denom, 2),
        "avg_output_tokens_per_request": round(totals["output_tokens"] / denom, 2),
        "avg_total_tokens_per_request": round(totals["total_tokens"] / denom, 2),
        "avg_cost_usd_per_request": round(totals["estimated_cost_usd"] / denom, 6),
    }

    return {
        "by_model": models_list,
        "totals": totals,
        "averages": averages,
    }
