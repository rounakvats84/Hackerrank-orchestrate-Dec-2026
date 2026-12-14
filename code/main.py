"""Main CLI entry point for HackerRank Orchestrate (Dec 2026) — "Are the Campaigns Working?".

Running `python3 code/main.py` (or `python code/main.py`) generates `output.csv`
at the repository root for all 500 scored requests in `dataset/marketing_requests.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent
REPO_DIR = CODE_DIR.parent
DATASET_DIR = REPO_DIR / "dataset"
MEDIA_CACHE_PATH = CODE_DIR / "cache" / "media_index.json"
TRACES_DIR = CODE_DIR / "traces" / "cases"

sys.path.insert(0, str(CODE_DIR))

from agent.analyst_agent import LocalOllamaClient, solve_case
from agent.evidence_builder import load_media_index
from agent.validator import REQUIRED_CSV_COLUMNS, plan_to_csv_row
from engine import DatasetStore
from telemetry import reset_ledger


def write_output_csv(rows: List[Dict[str, str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=REQUIRED_CSV_COLUMNS,
            lineterminator="\n",
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main() -> int:
    load_dotenv(REPO_DIR / ".env")

    parser = argparse.ArgumentParser(description="Generate verified campaign plans -> output.csv")
    parser.add_argument("--split", choices=["scored", "sample"], default="scored")
    parser.add_argument("--output", default="", help="Output CSV path (default: repo root output.csv for scored)")
    parser.add_argument("--model", default="", help="Override Ollama model (default: OLLAMA_TEXT_MODEL or qwen3.5:4b)")
    parser.add_argument("--resume", action="store_true", help="Reuse completed valid traces in code/traces/cases/")
    parser.add_argument("--reset-ledger", action="store_true", help="Clear usage_ledger.jsonl before starting")
    parser.add_argument("--concurrency", type=int, default=1, help="Parallel workers (keep 1 for local Ollama iGPU)")
    parser.add_argument("--limit", type=int, default=0, help="Process only first N cases (0 = all)")
    args = parser.parse_args()

    out_path = Path(args.output) if args.output else (
        REPO_DIR / "output.csv" if args.split == "scored" else CODE_DIR / "traces" / "sample_predictions.csv"
    )

    if args.reset_ledger:
        reset_ledger()

    store = DatasetStore(DATASET_DIR)
    media_index = load_media_index(MEDIA_CACHE_PATH)
    requests_list = store.get_requests(args.split)
    if args.limit > 0:
        requests_list = requests_list[: args.limit]

    client = LocalOllamaClient(model=args.model or None)
    print(
        f"Running split={args.split} ({len(requests_list)} cases) | model={client.provider}:{client.model} "
        f"| media_index={len(media_index)} items | resume={args.resume} | out={out_path}",
        flush=True,
    )

    t0 = time.time()
    traces_by_id: Dict[str, Dict] = {}
    todo_ids: List[str] = []

    for req in requests_list:
        cid = req["case_id"]
        tpath = TRACES_DIR / f"{cid}.json"
        if args.resume and tpath.exists():
            try:
                cached = json.loads(tpath.read_text(encoding="utf-8"))
                if cached.get("validation_passed") and cached.get("plan"):
                    traces_by_id[cid] = cached
                    continue
            except Exception:
                pass
        todo_ids.append(cid)

    print(f"Resumed {len(traces_by_id)} cached valid traces; running {len(todo_ids)} remaining cases...", flush=True)

    def _run_one(cid: str) -> Dict:
        return solve_case(store, cid, media_index, client, save_trace=True)

    completed = len(traces_by_id)
    total = len(requests_list)
    failed_validation = 0

    if args.concurrency <= 1:
        for cid in todo_ids:
            tr = _run_one(cid)
            traces_by_id[cid] = tr
            completed += 1
            if not tr["validation_passed"]:
                failed_validation += 1
            if completed % 10 == 0 or completed == total or completed <= 5:
                elapsed = time.time() - t0
                rate = (completed - (total - len(todo_ids))) / max(elapsed, 0.1)
                eta = (total - completed) / max(rate, 0.001) if rate > 0 else 0
                print(
                    f"[{completed:3d}/{total}] {cid} mode={tr['mode']} valid={tr['validation_passed']} "
                    f"({tr['elapsed_sec']}s) | elapsed={elapsed/60:.1f}m | eta={eta/60:.1f}m",
                    flush=True,
                )
    else:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = {ex.submit(_run_one, cid): cid for cid in todo_ids}
            for fut in as_completed(futs):
                cid = futs[fut]
                tr = fut.result()
                traces_by_id[cid] = tr
                completed += 1
                if not tr["validation_passed"]:
                    failed_validation += 1
                if completed % 10 == 0 or completed == total:
                    print(f"[{completed:3d}/{total}] {cid} valid={tr['validation_passed']}", flush=True)

    # Write CSV in exact input request order
    csv_rows: List[Dict[str, str]] = []
    for req in requests_list:
        cid = req["case_id"]
        csv_rows.append(plan_to_csv_row(traces_by_id[cid]["plan"]))

    write_output_csv(csv_rows, out_path)
    total_min = (time.time() - t0) / 60.0
    print(
        f"\nDONE! Wrote {len(csv_rows)} rows to {out_path} in {total_min:.2f} min. "
        f"Validation passed: {total - failed_validation}/{total}.",
        flush=True,
    )
    return 0 if failed_validation == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
