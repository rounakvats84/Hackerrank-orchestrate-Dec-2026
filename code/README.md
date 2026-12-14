# Solution Guide — HackerRank Orchestrate (Dec 2026): "Are the Campaigns Working?"

## 1. Architecture Overview

This solution implements a **Hybrid Deterministic Python + Zero-Cost Local Multimodal + Local Agentic Pipeline** running 100% locally via **Ollama (`qwen3.5:4b`)** and **`faster-whisper` (`base`, CPU `int8`)** at **$0.00 cloud API cost**.

```text
dataset/ (8 SQLite DBs + 30 Briefs + 88 Media Assets)
  ├── Phase 3 (Cache Once): code/media_pipeline/indexer.py
  │     ├── FFmpeg + faster-whisper (CPU int8) ──> code/cache/audio_transcripts.json (28/28 videos)
  │     └── FFmpeg keyframes + Ollama qwen3.5:4b ──> code/cache/media_index.json (88/88 assets)
  ├── Phase 2 (Deterministic Engine): code/engine/
  │     ├── db_loader.py     Strict `as_of` point-in-time retrieval + time-versioned `ad_limits`
  │     ├── metrics.py       Exact primary/secondary metrics, `null` vs `0`, uncertainty bounds, block projections
  │     ├── ab_analyzer.py   Single/multi-delivery A/B pooling, scope-leakage audit, dimension diffing, test feasibility
  │     └── allocator.py     Constrained greedy + spillover, exclusive indivisible blocks, discrete bundle menus
  ├── Phase 4 (Agent + Strict Validator): code/agent/ + code/main.py
  │     ├── evidence_builder.py  Compact per-case evidence dossier + verified `evidence_refs_json`
  │     ├── analyst_agent.py     Local Ollama `qwen3.5:4b` synthesis + creative trafficking gate + max-2 self-repair
  │     └── validator.py         Strict schema, cap, eligibility, budget reconciliation, and `as_of` citation gate
  └── Phase 5 (Independent Evaluator): code/evaluator/evaluate.py + code/evaluation/
        ├── evaluation/evaluation.md    Independent SQLite audit across Evidence, Reasoning, and Decision (500/500)
        └── evaluation/usage_report.md  Token & cost ledger from `traces/usage_ledger.jsonl`
```

---

## 2. Setup & Installation

### Prerequisites
- Python 3.11+ (tested on Python 3.13)
- **FFmpeg / FFprobe** on `PATH` (for video audio/keyframe extraction if re-indexing media)
- **Ollama** (`0.40+`) running locally on `http://localhost:11434` with `qwen3.5:4b` pulled

### Windows (PowerShell) Setup
```powershell
# 1. Install FFmpeg & Ollama (skip if already installed)
winget install -e --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements
winget install -e --id Ollama.Ollama --accept-package-agreements --accept-source-agreements

# 2. (Optional) Enable Intel Arc iGPU Vulkan acceleration
[Environment]::SetEnvironmentVariable("OLLAMA_VULKAN", "1", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_IGPU_ENABLE", "1", "User")

# 3. Pull the unified local multimodal + structured-JSON model
ollama pull qwen3.5:4b

# 4. Create virtual environment and install Python dependencies
python -m venv code\.venv
.\code\.venv\Scripts\Activate.ps1
pip install -r code\requirements.txt
```

### macOS / Linux Setup
```bash
ollama pull qwen3.5:4b
python3 -m venv code/.venv
source code/.venv/bin/activate
pip install -r code/requirements.txt
```

Configuration defaults are documented in `.env.example` (`OLLAMA_BASE_URL=http://localhost:11434`, `OLLAMA_VISION_MODEL=qwen3.5:4b`, `OLLAMA_TEXT_MODEL=qwen3.5:4b`). No paid API keys are required.

---

## 3. Reproduction Commands

Run all commands from the **repository root** (`hackerrank-orchestrate-december26/`).

### 3.1 (Optional) Rebuild Local Multimodal Media Index
`code/cache/media_index.json` (88/88 assets) and `code/cache/audio_transcripts.json` (28/28 videos) are pre-cached so `code/main.py` runs immediately without re-decoding media. To rebuild from scratch:
```bash
python3 code/media_pipeline/indexer.py --only-audio
python3 code/media_pipeline/indexer.py --model qwen3.5:4b
```

### 3.2 Reproduce `output.csv` (Full 500 Scored Requests)
```bash
python3 code/main.py
```
Useful flags:
- `--split sample` — run against the 37 sample requests (`dataset/sample_marketing_requests.csv`)
- `--resume` — resume from valid cached per-case traces in `code/traces/cases/`
- `--reset-ledger` — reset `code/traces/usage_ledger.jsonl` before a clean full run
- `--model <name>` — override the Ollama model name

### 3.3 Reproduce `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`
```bash
python3 code/evaluation/main.py
python3 code/evaluation/usage_report.py --num-requests 500
```

### 3.4 Run Automated Verification & Unit Tests
```bash
python3 code/tests/test_engine_on_samples.py
python3 code/tests/test_engine_unit.py -v
python3 code/tests/test_evaluator.py -v
python3 code/tests/preflight_audit.py
```

---

## 4. How the Agent Uses A/B Comparisons & Multimodal Evidence

1. **Completed A/B Comparisons (`ab_tests.sqlite`):**
   - `code/engine/ab_analyzer.py` joins every arm's deliveries (including 2-delivery arms) with `case_scopes`, `ads`, `delivery_report`, `outcome_reports`, and `secondary_reports` strictly filtered by `reported_on <= as_of`.
   - **Ineligible Scope Leakage Audit:** Checks whether any delivery in a multi-delivery arm leaked into an ineligible scope (e.g., `ab-test_219`, `ab-test_52`), computing both pooled and eligible-only outcomes and flagging `confounded_assignment`.
   - **Causal Discipline:** Deterministically diffs audience, placement, spend, CTA, `case_scopes.language`, detected ad copy language (English, Telugu, Spanish, Hindi, Korean, French), ad copy text, and media paths. Credits a single element only when all other dimensions (and visual sub-elements) are held fixed; otherwise treats the test as a full-ad comparison.
   - Verified arm counts and `PASS`/`FAIL` guardrail checks are prepended directly into `comparisons_json[*].finding` so numbers cannot be reversed by the language model.
2. **Proposed A/B Tests & Deterministic Feasibility:**
   - Parses per-arm media floors, one-time setup/readout fees, slot start dates, required vs. available recipients per arm, daily per-arm assignment rates, and post-delivery review windows from active (`effective_on <= as_of`, `reported_on <= as_of`) `ad_limits.reason` notes and request text.
   - Computes exact `estimated_cost_usd`, `available_for_test_usd` (strictly equal to rollout `unallocated_budget_usd` — proposed test costs are never subtracted from `unallocated_budget_usd`), `fits_budget`, `result_date = start_date + ceil(required/daily) + review_days`, and `fits_deadline`.
3. **Multimodal Creative Inspection & Trafficking Gate:**
   - For cases involving creative recommendations, video timestamps, peer creative ideas, or signed placement trafficking specs (e.g., top-76% storefront crop, English-only body copy, visible pickup-time selector window, shared meal table playback window), the agent inspects `code/cache/media_index.json` (verbatim OCR, item/cup counts, product type, timestamped video scene logs aligned with `video_segment_metrics.sqlite` windows, and Whisper audio transcripts).
   - If a candidate creative violates an active signed trafficking handoff, `allocator.py` deterministically re-allocates across the remaining compliant placements so cap and budget reconciliation remain 100% exact.

---

## 5. Independent Evaluator Methodology

`code/evaluator/evaluate.py` (invoked via `code/evaluation/main.py`) reads `dataset/*.sqlite` directly without importing `code/engine/` and audits every row of `output.csv` and `code/traces/cases/<case_id>.json` across all three rubric pillars:

- **Evidence Pillar:** Verifies brief existence for `campaign_id`, non-empty `evidence_refs_json`, and checks every cited `source_id` across all 8 SQLite tables to guarantee **zero post-`as_of` data leaks** and zero hallucinated IDs.
- **Reasoning Pillar:** Independently recomputes primary (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value`) and secondary rates/guardrail pass-fail booleans directly from SQLite; verifies `pending`/`unavailable` entries use JSON `null`; checks A/B comparison IDs, arm lists, and `fits_budget` consistency; and verifies cited video timestamps do not exceed video duration in `media_index.json`.
- **Decision Pillar:** Independently verifies exact budget reconciliation (`sum(allocations) + unallocated_budget_usd == budget_usd`), zero spend on ineligible scopes or peer ads, strict compliance with `case_scopes.max_spend_usd` and active `ad_limits.max_spend_usd`/`remaining_capacity`, and passing secondary guardrails.

Seven negative unit tests in `code/tests/test_evaluator.py` inject synthetic violations (budget mismatch, active ad-cap overrun, post-`as_of` future report leak, wrong CPO math, funding a failing secondary ad, funding an ineligible scope) to verify the evaluator reliably flags failures.

---

## 6. Model Costs & Nondeterminism

- **Cost:** `$0.00` USD total — all multimodal indexing (`qwen3.5:4b` + `faster-whisper-base-int8`) and all 500 scored agent runs (`qwen3.5:4b`) execute locally via Ollama with zero external API charges. Full token counts and per-request averages are recorded in `evaluation/usage_report.md`.
- **Determinism & Reproducibility:**
  - **100% Deterministic:** SQL retrieval, `as_of` filtering, metric values, secondary guardrail checks, A/B arm counts, test cost/deadline math, baseline `evidence_refs_json`, and constrained budget allocations are deterministic Python.
  - **Bounded Nondeterminism:** Local `qwen3.5:4b` synthesis runs at low temperature (`temperature=0.1`) for natural-language phrasing in `rationale`, `creative_recommendations_json`, `comparisons_json`, and creative trafficking compliance judgment on edge cases; minor wording variations may occur across re-runs or hardware backends (Vulkan iGPU vs. CPU), while numerical decisions, caps, and citations remain deterministically verified by `validator.py`.
