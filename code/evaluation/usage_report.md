# Token Usage and Cost Analysis Report

- **Generated (UTC):** 2026-12-13T07:39:08.691359+00:00
- **Final Run Ledger:** `traces/usage_ledger.jsonl`
- **Scored Requests in Final Run:** 500
- **Deployment:** 100% Local Inference (Ollama `qwen3.5:4b` on Intel Core Ultra 5 225H + Intel Arc 130T Vulkan iGPU + local `faster-whisper` CPU `int8`; **$0.00 cloud API cost**)

## Final 500-Request Scored Run — Per-Model Breakdown

| Provider | Model | Stages | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ollama` | `qwen3.5:4b` | agent_synthesis_compact, agent_synthesis_full | 500 | 489,349 | 91,859 | 581,208 | $0.000000 |
| **TOTAL** | **All Models** | **All Scored Stages** | **500** | **489,349** | **91,859** | **581,208** | **$0.000000** |

## Per-Request Averages (Final Run ÷ 500 Scored Requests)

| Metric | Value |
| --- | ---: |
| Average Model Calls / Request | 1.00 |
| Average Input Tokens / Request | 978.70 |
| Average Output Tokens / Request | 183.72 |
| Average Total Tokens / Request | 1,162.42 |
| Estimated Total Cost (USD) | $0.000000 |
| Estimated Cost / Request (USD) | $0.000000 |

## One-Time Local Multimodal Media Indexing Pass (Cached Once, Reused Across 500 Requests)

| Provider | Model | Stages | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `local` | `faster-whisper-base-int8` | media_indexing_audio | 28 | 0 | 0 | 0 | $0.000000 |
| `ollama` | `qwen3-vl:4b` | media_indexing_image | 1 | 1,277 | 900 | 2,177 | $0.000000 |
| `ollama` | `qwen3.5:4b` | media_indexing_image, media_indexing_video | 186 | 101,289 | 33,449 | 134,738 | $0.000000 |
| **TOTAL (Media Index)** | **All Local Media Models** | **88 Unique Media Assets** | **215** | **102,566** | **34,349** | **136,915** | **$0.000000** |

## Combined Overall Totals (Final 500-Request Run + One-Time Media Indexing)

| Metric | Total | Per-Request Average (÷ 500) |
| --- | ---: | ---: |
| Total Model Calls | 715 | 1.43 |
| Total Tokens | 718,123 | 1,436.25 |
| Estimated Cost (USD) | $0.000000 | $0.000000 |

## Architecture & Token Efficiency Notes

- **Cache Once, Reuse 500x:** All 88 unique physical assets in `dataset/media/` (`60` `.jpg` images + `28` `.mp4` videos totaling 9.40 minutes of video) were decoded and indexed once locally into `cache/media_index.json` and `cache/audio_transcripts.json` at `$0.00` cost.
- **Deterministic Math First:** All SQL joins, point-in-time `as_of` filtering, metric arithmetic, active time-versioned `ad_limits` resolution, cap enforcement, constrained allocation, A/B dimension diffing, and test cost/timeline feasibility are executed in deterministic Python (`engine/`), keeping prompts compact and preventing numerical hallucinations.
