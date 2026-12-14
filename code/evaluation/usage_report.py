"""Generate code/evaluation/usage_report.md from code/traces/usage_ledger.jsonl
(plus optional one-time offline media indexing cache summary from media_indexing_ledger.jsonl)."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from telemetry import DEFAULT_LEDGER_PATH, summarize_ledger

DEFAULT_REPORT_PATH = CODE_DIR / "evaluation" / "usage_report.md"
MEDIA_LEDGER_PATH = CODE_DIR / "traces" / "media_indexing_ledger.jsonl"


def generate_usage_report(
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    num_requests: int = 500,
) -> None:
    summary = summarize_ledger(ledger_path=ledger_path, num_requests=num_requests)
    by_model = summary["by_model"]
    tot = summary["totals"]
    avg = summary["averages"]

    lines = [
        "# Token Usage and Cost Analysis Report\n",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Final Run Ledger:** `traces/{ledger_path.name}`",
        f"- **Scored Requests in Final Run:** {num_requests}",
        "- **Deployment:** 100% Local Inference (Ollama `qwen3.5:4b` on Intel Core Ultra 5 225H + Intel Arc 130T Vulkan iGPU + local `faster-whisper` CPU `int8`; **$0.00 cloud API cost**)\n",
        "## Final 500-Request Scored Run — Per-Model Breakdown\n",
        "| Provider | Model | Stages | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in by_model:
        stages_str = ", ".join(m["stages"])
        lines.append(
            f"| `{m['provider']}` | `{m['model']}` | {stages_str} | "
            f"{m['calls']:,} | {m['input_tokens']:,} | {m['output_tokens']:,} | "
            f"{m['total_tokens']:,} | ${m['estimated_cost_usd']:.6f} |"
        )
    lines.append(
        f"| **TOTAL** | **All Models** | **All Scored Stages** | "
        f"**{tot['calls']:,}** | **{tot['input_tokens']:,}** | **{tot['output_tokens']:,}** | "
        f"**{tot['total_tokens']:,}** | **${tot['estimated_cost_usd']:.6f}** |"
    )

    lines.extend([
        "",
        f"## Per-Request Averages (Final Run ÷ {num_requests} Scored Requests)\n",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Average Model Calls / Request | {avg['avg_calls_per_request']:.2f} |",
        f"| Average Input Tokens / Request | {avg['avg_input_tokens_per_request']:,.2f} |",
        f"| Average Output Tokens / Request | {avg['avg_output_tokens_per_request']:,.2f} |",
        f"| Average Total Tokens / Request | {avg['avg_total_tokens_per_request']:,.2f} |",
        f"| Estimated Total Cost (USD) | ${tot['estimated_cost_usd']:.6f} |",
        f"| Estimated Cost / Request (USD) | ${avg['avg_cost_usd_per_request']:.6f} |",
    ])

    # Include one-time local multimodal media indexing breakdown if archived
    if MEDIA_LEDGER_PATH.exists():
        msum = summarize_ledger(ledger_path=MEDIA_LEDGER_PATH, num_requests=num_requests)
        mtot = msum["totals"]
        combined_tokens = tot["total_tokens"] + mtot["total_tokens"]
        combined_calls = tot["calls"] + mtot["calls"]
        combined_cost = tot["estimated_cost_usd"] + mtot["estimated_cost_usd"]
        lines.extend([
            "",
            "## One-Time Local Multimodal Media Indexing Pass (Cached Once, Reused Across 500 Requests)\n",
            "| Provider | Model | Stages | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for m in msum["by_model"]:
            stages_str = ", ".join(m["stages"])
            lines.append(
                f"| `{m['provider']}` | `{m['model']}` | {stages_str} | "
                f"{m['calls']:,} | {m['input_tokens']:,} | {m['output_tokens']:,} | "
                f"{m['total_tokens']:,} | ${m['estimated_cost_usd']:.6f} |"
            )
        lines.extend([
            f"| **TOTAL (Media Index)** | **All Local Media Models** | **88 Unique Media Assets** | "
            f"**{mtot['calls']:,}** | **{mtot['input_tokens']:,}** | **{mtot['output_tokens']:,}** | "
            f"**{mtot['total_tokens']:,}** | **${mtot['estimated_cost_usd']:.6f}** |",
            "",
            "## Combined Overall Totals (Final 500-Request Run + One-Time Media Indexing)\n",
            "| Metric | Total | Per-Request Average (÷ 500) |",
            "| --- | ---: | ---: |",
            f"| Total Model Calls | {combined_calls:,} | {combined_calls / max(1, num_requests):.2f} |",
            f"| Total Tokens | {combined_tokens:,} | {combined_tokens / max(1, num_requests):,.2f} |",
            f"| Estimated Cost (USD) | ${combined_cost:.6f} | ${combined_cost / max(1, num_requests):.6f} |",
        ])

    lines.extend([
        "",
        "## Architecture & Token Efficiency Notes\n",
        "- **Cache Once, Reuse 500x:** All 88 unique physical assets in `dataset/media/` (`60` `.jpg` images + `28` `.mp4` videos totaling 9.40 minutes of video) were decoded and indexed once locally into `cache/media_index.json` and `cache/audio_transcripts.json` at `$0.00` cost.",
        "- **Deterministic Math First:** All SQL joins, point-in-time `as_of` filtering, metric arithmetic, active time-versioned `ad_limits` resolution, cap enforcement, constrained allocation, A/B dimension diffing, and test cost/timeline feasibility are executed in deterministic Python (`engine/`), keeping prompts compact and preventing numerical hallucinations.",
    ])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Usage report written to {report_path}: scored_calls={tot['calls']}, scored_tokens={tot['total_tokens']}, cost=${tot['estimated_cost_usd']:.6f}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate evaluation/usage_report.md from usage_ledger.jsonl")
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH))
    parser.add_argument("--output", default=str(DEFAULT_REPORT_PATH))
    parser.add_argument("--num-requests", type=int, default=500)
    args = parser.parse_args()
    generate_usage_report(Path(args.ledger), Path(args.output), args.num_requests)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
