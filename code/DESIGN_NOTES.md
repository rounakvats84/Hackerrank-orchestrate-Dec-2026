# Phase 1 Design Notes — HackerRank Orchestrate (Dec 2026)

Generated from full repository inspection of `hackerrank-orchestrate-december26/dataset/` and reverse-engineering of all 37 gold plans in `sample_output.csv` plus all 500 scored requests in `marketing_requests.csv`.

---

## 1. Repository & Relational Schema Graph

### Input CSVs
- `dataset/marketing_requests.csv`: **500 scored requests**
- `dataset/sample_marketing_requests.csv`: **37 sample requests**
- `dataset/sample_output.csv`: **37 worked gold plans**
- `dataset/output.csv`: blank header template (8 columns)

Request CSV columns (13):
`case_id, campaign_id, question, as_of, decision_deadline, budget_usd, objective, success_event, outcome_value_usd, incentive_cost_usd, secondary_metric, secondary_operator, secondary_limit_pct`

Output CSV columns (8, exact order):
`case_id, allocations_json, unallocated_budget_usd, decision_metrics_json, creative_recommendations_json, comparisons_json, evidence_refs_json, rationale`

### Campaign Briefs (`dataset/campaign_briefs/`)
- **30 Markdown files**, 1-to-1 with `campaign_01`..`campaign_30` (each contains `- **Campaign ID** \`campaign_XX\``, `## What the campaign is about`, `## Success criteria` with Primary metric & Qualifying outcome, and `## Budget` with Total budget, Testing allowance, Decision deadline).

### SQLite Databases (8 DBs, 1 table each)

| Database | Table | Rows | Primary Key | Key Foreign / Join Columns | Point-in-Time Columns |
| --- | --- | ---: | --- | --- | --- |
| `case_scopes.sqlite` | `case_scopes` | 1,239 | `scope_id` | `case_id` (`NULL` for 45 peer scopes; non-null for 726 eligible + 468 ineligible client scopes) | — |
| `ads.sqlite` | `ads` | 221 | `ad_id` | `campaign_id`, `ad_source` (`campaign`: 207, `peer`: 14), `media_path` (may be empty for 8 text-only ads, or `\n`-separated for 6 carousel ads) | — |
| `delivery_report.sqlite` | `delivery_report` | 2,155 | `delivery_id` | `scope_id`, `ad_id` | `delivery_date <= as_of` |
| `outcome_reports.sqlite` | `outcome_reports` | 4,571 | `report_id` | `delivery_id`, `event`, `stage` (`funnel`/`outcome`), `count`, `measurement_definition` | `reported_on <= as_of`; `settles_on` (non-null implies `count IS NULL`, pending) |
| `secondary_reports.sqlite` | `secondary_reports` | 2,193 | `report_id` | `delivery_id`, `metric`, `numerator`, `denominator`, `window_days` | `reported_on <= as_of`; `settles_on` (non-null implies `numerator IS NULL`, pending) |
| `ad_limits.sqlite` | `ad_limits` | 792 | `limit_id` | `scope_id`, `ad_id`, `max_spend_usd`, `remaining_capacity`, `reason` | `reported_on <= as_of` AND `effective_on` (68 rows have `effective_on != reported_on`; 194 `(scope_id, ad_id)` pairs have multiple time-versioned rows!) |
| `ab_tests.sqlite` | `ab_tests` | 210 | `(comparison_id, arm_id, delivery_id)` | `delivery_id` (98 2-arm comparisons; 182 single-delivery arms, 14 two-delivery arms) | `reported_on <= as_of` |
| `video_segment_metrics.sqlite` | `video_segment_metrics` | 594 | `segment_report_id` | `delivery_id` (270 distinct deliveries), `segment_start_ms`, `segment_end_ms`, `playbacks_at_start`, `playbacks_at_end`, `cta_clicks` | `reported_on <= as_of` |

### Relational Join Graph
```text
request (case_id, campaign_id, as_of)
  ├── campaign_briefs/*.md  [via campaign_id]
  ├── case_scopes           [via case_id; plus peer scopes via delivery_id referenced in question or campaign peer ads]
  │     ├── ad_limits       [via (scope_id, ad_id), time-filtered by reported_on <= as_of & effective_on]
  │     └── delivery_report [via scope_id, delivery_date <= as_of]
  │           ├── ads                   [via ad_id] ──> dataset/<media_path> (split on '\n')
  │           ├── outcome_reports       [via delivery_id, event == success_event, latest reported_on <= as_of]
  │           ├── secondary_reports     [via delivery_id, metric == secondary_metric, latest reported_on <= as_of]
  │           ├── ab_tests              [via delivery_id, reported_on <= as_of]
  │           └── video_segment_metrics [via delivery_id, reported_on <= as_of]
```

---

## 2. Media Inventory (`dataset/media/`)

- **Total unique physical files:** **88 files** (**22.33 MB** total on disk).
  - **60 `.jpg` images**
  - **28 `.mp4` videos**
- **Video durations & audio (verified via `ffprobe`):**
  - Total video duration across all 28 videos: **564.20 seconds (9.40 minutes)** (individual clips range from `6.02s` to `53.94s`, resolutions `360x360`, `360x450`, `360x640`, `640x360`).
  - **28 / 28 videos contain audio streams** -> transcribe all 28 with `faster-whisper` (`base`, CPU `int8`).
- **Critical `media_path` discovery:**
  - `ads.sqlite` has 221 ads: 8 text-only (`media_path == ""`), 207 single-asset paths, and **6 multi-image carousel ads** (`ad_33`, `ad_36`, `ad_153` with 8 images each; `ad_103`, `ad_104`, `ad_106` with 3 images each) whose `media_path` values are **newline-separated (`\n`)**.
  - Splitting `media_path` by `\n` maps cleanly to all 88 physical files (0 missing, 0 unreferenced).

---

## 3. Reverse-Engineered Formulas & Gold Sample Conventions (Verified 270/270 Exact Match)

### Primary Metrics (`objective`)
Across both 37 samples and 500 scored requests, `objective` takes exactly 3 values:
1. **`cost_per_outcome`** (34 sample, 418 scored):
   - Formula: `round(spend_usd / qualifying_outcomes, 2)` if `qualifying_outcomes > 0` else `null`
   - Unit: `"USD"`, lower is better.
2. **`max_confirmed_outcomes`** (1 sample, 30 scored):
   - Formula (historical): `qualifying_outcomes` (integer), unit: `"count"`, higher is better.
   - Note for scored exclusive-block projection requests (`10` cases): `floor((quoted_budget / historical_spend) * historical_qualifying_outcomes)` (explicitly stated in question text; status `"projected"` if forecasted).
3. **`net_value`** (2 sample, 52 scored):
   - Formula (historical, CSV `outcome_value_usd`): `round(qualifying_outcomes * outcome_value_usd - spend_usd, 2)`, unit: `"USD"`, higher is better.
   - Efficiency ranking across scopes when budget is scarce (verified in `case_12` rationale): `net_value_per_spend = (qualifying_outcomes * unit_val - spend_usd) / spend_usd`.
   - Note for scored per-ad contribution / incentive cases (`16` cases without CSV `outcome_value_usd`, `10` with `incentive_cost_usd`): per-ad signed contribution terms appear in `question` or active `ad_limits.reason`; when full-budget projection is requested, `projected_outcomes = floor(reservation_price * (historical_outcomes / historical_spend))`, `net_value = projected_outcomes * (contribution_per_outcome - incentive_cost_usd) - reservation_price`.

### Secondary Metrics & Guardrails
- Formula: `round(100.0 * numerator / denominator, 2)` (unit: `"percent"`).
- Limit check uses exact unrounded rate: `(100.0 * numerator / denominator) <= limit` when `secondary_operator == "<="`, or `>= limit` when `secondary_operator == ">="` (4 sample, 10 scored).
- Status enums (per `dataset/output_json.md` and `sample_output.csv`):
  - `"confirmed"` (`meets_limit: true/false`) when latest report with `reported_on <= as_of` has non-null `numerator` & `denominator > 0`.
  - `"pending"` (`value: null`, `meets_limit: null`) when latest visible report has `numerator IS NULL` and `settles_on IS NOT NULL` (or `settles_on > as_of`).
  - `"unavailable"` (`value: null`, `meets_limit: null`) when report is missing or `denominator == 0`.
  - `"partial_window"` / `"projected"` when applicable per question rules (e.g., unadjudicated cohort bounds or forecasted blocks).
- **Zero-mismatch check:** Deterministic formulas reproduced **270 / 270** `decision_metrics_json` entries across all 37 rows of `sample_output.csv` with **0 mismatches**.

### Scope, Cap & Allocation Rules (Verified on 37 Samples)
1. **Eligibility:** Only client scopes with `case_scopes.eligible == 1` and `ads.ad_source == 'campaign'` may receive budget. `decision_metrics_json` in all 37 gold samples contains eligible client scopes only (`eligible=270, ineligible=0, peer=0`).
2. **Evidence gating:** An `(ad_id, scope_id)` placement can be funded ONLY if:
   - Its primary outcome is confirmed (`qualifying_outcomes > 0`, and meets any question-specific minimum confirmed outcome threshold like `>= 9` or `>= 10`).
   - Its secondary metric is confirmed AND `meets_limit == true` (pending/unavailable/failing ads are NOT funded).
   - For `net_value`, net value must be positive.
3. **Time-versioned `ad_limits`:** Multiple rows may exist per `(scope_id, ad_id)`. Must filter `reported_on <= as_of` and select the currently active/effective limit (`effective_on <= as_of`, ignoring future `"Next allocation window"` / `"Next-cycle"` rows and superseded `"Earlier provisional"` rows). Also check `max_spend_usd == 0` (which explicitly blocks an ad in a scope, e.g., wrong parlour/market creative) and `remaining_capacity`.
4. **Greedy Allocation & Spillover within Scope:**
   - Verified in `case_16` and `case_26`: when the top ad in a scope hits its `ad_limits.max_spend_usd` before `case_scopes.max_spend_usd` is exhausted, the **next-best** eligible passing ad in that scope receives the remaining scope cap (up to remaining request budget).
   - Cross-scope priority ranks eligible passing `(scope_id, ad_id)` pairs by efficiency: lowest `cost_per_outcome`, highest `net_value / spend_usd`, or highest `qualifying_outcomes / spend_usd`.
   - **Budget Reconciliation:** `sum(allocations_json[*].allocation_usd) + unallocated_budget_usd == budget_usd` (exact across all 37/37 gold samples). Proposed A/B test costs are NEVER deducted from `unallocated_budget_usd`.

### JSON Schema Fields Observed in `sample_output.csv`
- `allocations_json`: `ad_variant_id`, `scope: {"scope_id": ...}`, `allocation_usd`
- `decision_metrics_json`: `ad_variant_id`, `scope: {"scope_id": ...}`, `spend_usd`, `qualifying_outcomes`, `primary: {name, value, unit, status}`, `secondary: {name, value, unit, status, operator, limit, meets_limit, [numerator, denominator]}`
- `creative_recommendations_json`: `ad_variant_id` (or `null` for brand-new brief), `element`, `proposed_change`, optional `reference`, `reason`, `source_id`
- `comparisons_json`:
  - Completed (`status: "analyzed"`): `comparison_id`, `arms`, `varied`, `held_fixed`, `finding`
  - Proposed (`status: "proposed"`): `comparison_id: null`, `arms`, `varied`, `held_fixed`, `decision_rule`, plus optional `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, `fits_deadline`
- `evidence_refs_json`: `source_id`, `detail` — valid prefixes observed: `case_`, `scope_`, `delivery_`, `outcome-report_`, `secondary-report_`, `ad-limit_`, `ab-test_`, `video-segment_`, `ad_` (and `campaign_`).

---

## 4. Complete Taxonomy of 500 Scored Request Archetypes

Clustering all 500 rows of `marketing_requests.csv` + all 192 distinct `ad_limits.reason` templates revealed these key operational patterns that Phase 2 & Phase 4 MUST handle explicitly:

1. **Standard multi-scope allocation (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`)** (~300+ cases): eligible vs. ineligible scope traps, pending secondary/outcome cutoffs, time-versioned `ad_limits` (provisional vs. updated vs. future release), spillover to second-best ad when top ad is ad-capped.
2. **Minimum confirmed outcomes threshold** (~40 cases): e.g., `"Require at least 9/10/11 confirmed outcomes before funding an unproven option."`
3. **Peer benchmark & creative inspiration** (~57 cases): explicitly cites a peer `delivery_XXXX` (`ad_source == 'peer'`, `case_scopes.case_id IS NULL`). Must evaluate comparability (goal, audience, window, bundled incentives) and never fund peer ads.
4. **Completed A/B analysis & creative-placement reconciliation** (~30+ cases):
   - Single-element isolation vs. multi-variable confounding (e.g., flavor + cup count, copy + language, video + copy).
   - Multi-delivery arms (14 arms in `ab_tests.sqlite` have 2 deliveries each -> pool counts/spend when valid).
   - Slot/render constraints embedded in `ad_limits.reason` (e.g., `"maximum 4-second video slot"`, `"top 76% of its height"`, `"approved SKU presentation"`, `"required screen"`).
   - Language checks: compare BOTH ad copy language AND `case_scopes.language`.
5. **Proposed A/B test cost & timeline feasibility** (~16+ cases):
   - Test prices, setup fees, start date, required recipients/arm, available recipients/arm, daily assignment rate, and review days are embedded in **active `ad_limits.reason`** or **`question`**.
   - Exact formula stated in data: `delivery_days = ceil(required_per_arm / daily_per_arm)` (check `required_per_arm <= available_per_arm`), `result_date = start_date + delivery_days + review_days` (`start_date` is day zero), `estimated_cost_usd = 2 * per_arm_cost + setup_fee`, compare against `available_for_test_usd = unallocated_budget_usd` and target date -> `fits_budget`, `fits_deadline`.
6. **Exclusive indivisible full-budget block projections** (20 cases: 10 `max_confirmed_outcomes` + 10 `net_value` with `incentive_cost_usd`):
   - `"Book at most one complete block at its signed amount. No partial blocks."`
   - Quoted block price & signed per-order contribution live in active `ad_limits.reason` (must ignore superseded provisional quotes and unapproved next-cycle revisions!).
   - Project whole outcomes `floor(block_price * hist_outcomes / hist_spend)`; for `net_value`, compute `projected_outcomes * (contribution - incentive_cost_usd) - block_price` and leave unallocated if `<= 0`.
7. **Fixed bundle / discrete booking menu optimization** (2 cases, e.g., `case_293`):
   - Discrete non-proratable options (standalone vs. overlapping bundle) with combined projected secondary rate limit applied across the chosen rollout.
8. **Per-ad text contribution terms** (6 cases, e.g., `case_36`, `case_44`):
   - Per-ad `$X per qualifying unit` with effective date stated in `question` (`outcome_value_usd` column blank).
9. **Audited `>=` secondary floors & unadjudicated uncertainty bounds** (12+ cases, e.g., `case_76`, `case_189`, `case_642`):
   - `>=` minimum share audits (poster QR share, practice-org share, intended-audience share).
   - Unadjudicated cohort items (e.g., 98/100 adjudicated, 2 pending -> best-case vs. worst-case secondary rate bounds to decide whether passing the limit is guaranteed or uncertain).
10. **Video segment analysis & new creative production briefs**:
    - Cite exact `00:MM–00:SS` timestamps from `00:00` of original video + `video-segment_XX` bounds (`segment_start_ms`..`segment_end_ms`) + CTA click rate per 100 playbacks.
