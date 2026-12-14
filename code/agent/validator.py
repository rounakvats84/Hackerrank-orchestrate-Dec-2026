"""Strict deterministic validator & sanitizer for generated campaign plans.

Enforces every contract rule in dataset/output_json.md, problem_statement.md,
and SUBMISSION.md before writing any row to output.csv.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

from engine import CaseEvidence

REQUIRED_CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

VALID_METRIC_STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate_plan(
    plan: Dict[str, Any],
    ev: CaseEvidence,
    mres: Dict[str, Any],
    ab_analyses: List[Dict[str, Any]],
    test_feasibility: Dict[str, Any] | None,
) -> Tuple[bool, List[str]]:
    """Validate a single case plan against all schema, budget, cap, and as_of citation rules."""
    errors: List[str] = []
    budget = float(ev.request["budget_usd"])

    if plan.get("case_id") != ev.case_id:
        errors.append(f"case_id mismatch: {plan.get('case_id')} != {ev.case_id}")

    # 1. Allocations & exact budget reconciliation
    allocs = plan.get("allocations")
    unalloc = plan.get("unallocated_budget_usd")
    if not isinstance(allocs, list):
        errors.append("allocations must be a list")
        allocs = []
    if not _is_number(unalloc) or float(unalloc) < -1e-6:
        errors.append(f"unallocated_budget_usd must be non-negative number, got {unalloc}")

    elig_scope_map = {s["scope_id"]: s for s in ev.eligible_scopes}
    placement_map = {(p["scope_id"], p["ad_id"]): p for p in mres["placements"]}
    scope_totals: Dict[str, float] = {}
    sa_totals: Dict[Tuple[str, str], float] = {}
    alloc_sum = 0.0

    for idx, a in enumerate(allocs):
        if not isinstance(a, dict):
            errors.append(f"allocations[{idx}] must be an object")
            continue
        aid = a.get("ad_variant_id")
        sc_obj = a.get("scope")
        amt = a.get("allocation_usd")
        sid = sc_obj.get("scope_id") if isinstance(sc_obj, dict) else None

        if not aid or not sid:
            errors.append(f"allocations[{idx}] missing ad_variant_id or scope.scope_id")
            continue
        if not _is_number(amt) or float(amt) <= 0:
            errors.append(f"allocations[{idx}] allocation_usd must be > 0, got {amt}")
            continue
        if sid not in elig_scope_map:
            errors.append(f"allocations[{idx}] funds ineligible or unknown scope {sid}")
            continue
        ad = ev.ads_by_id.get(aid)
        if not ad or ad.get("ad_source") == "peer":
            errors.append(f"allocations[{idx}] funds peer or unknown ad {aid}")
            continue

        famt = float(amt)
        alloc_sum += famt
        scope_totals[sid] = scope_totals.get(sid, 0.0) + famt
        sa_totals[(sid, aid)] = sa_totals.get((sid, aid), 0.0) + famt

        # Check placement secondary compliance (unless fixed bundle mode uses combined rollout limit)
        if not mres["rules"].fixed_bundle_mode:
            p = placement_map.get((sid, aid))
            if not p or not p["fundable"]:
                reasons = p["ineligible_reasons"] if p else ["no_delivery_evidence"]
                errors.append(f"allocations[{idx}] funds unfunded/failing placement ({sid}, {aid}): {reasons}")

    for sid, tot in scope_totals.items():
        sc_cap = elig_scope_map[sid].get("max_spend_usd")
        if sc_cap is not None and tot > float(sc_cap) + 1e-6:
            errors.append(f"scope {sid} total spend {tot} exceeds max_spend_usd {sc_cap}")

    for (sid, aid), tot in sa_totals.items():
        lim = ev.active_ad_limit.get((sid, aid))
        if lim and lim.get("max_spend_usd") is not None and tot > float(lim["max_spend_usd"]) + 1e-6:
            errors.append(f"({sid}, {aid}) spend {tot} exceeds active ad_limit {lim['max_spend_usd']}")
        if lim and lim.get("remaining_capacity") == 0:
            errors.append(f"({sid}, {aid}) has remaining_capacity == 0")

    if _is_number(unalloc):
        if abs((alloc_sum + float(unalloc)) - budget) > 1e-5:
            errors.append(f"budget reconciliation failed: {alloc_sum} + {unalloc} != {budget}")

    # 2. Decision metrics
    dms = plan.get("decision_metrics")
    if not isinstance(dms, list):
        errors.append("decision_metrics must be a list")
    else:
        for idx, dm in enumerate(dms):
            if not isinstance(dm, dict):
                errors.append(f"decision_metrics[{idx}] must be an object")
                continue
            p = dm.get("primary") or {}
            s = dm.get("secondary") or {}
            if p.get("status") not in VALID_METRIC_STATUSES:
                errors.append(f"decision_metrics[{idx}].primary.status invalid: {p.get('status')}")
            if s.get("status") not in VALID_METRIC_STATUSES:
                errors.append(f"decision_metrics[{idx}].secondary.status invalid: {s.get('status')}")
            if s.get("status") in ("pending", "unavailable") and s.get("value") is not None:
                errors.append(f"decision_metrics[{idx}].secondary pending/unavailable must have value=null")

    # 3. Creative recommendations
    crecs = plan.get("creative_recommendations")
    if not isinstance(crecs, list):
        errors.append("creative_recommendations must be a list")
    else:
        for idx, cr in enumerate(crecs):
            if not isinstance(cr, dict):
                errors.append(f"creative_recommendations[{idx}] must be an object")
                continue
            if "element" not in cr or "proposed_change" not in cr:
                errors.append(f"creative_recommendations[{idx}] missing element or proposed_change")
            if cr.get("source_id") and cr["source_id"] not in ev.valid_source_ids:
                errors.append(f"creative_recommendations[{idx}].source_id invalid/future: {cr['source_id']}")

    # 4. Comparisons
    comps = plan.get("comparisons")
    if not isinstance(comps, list):
        errors.append("comparisons must be a list")
    else:
        analyzed_ids = set()
        for idx, c in enumerate(comps):
            if not isinstance(c, dict):
                errors.append(f"comparisons[{idx}] must be an object")
                continue
            st = c.get("status")
            if st not in ("analyzed", "proposed"):
                errors.append(f"comparisons[{idx}].status must be 'analyzed' or 'proposed', got {st}")
            for lf in ("arms", "varied", "held_fixed"):
                val = c.get(lf)
                if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                    errors.append(f"comparisons[{idx}].{lf} must be list of strings")
            if st == "analyzed":
                cid_ab = c.get("comparison_id")
                if not cid_ab or cid_ab not in ev.ab_tests_by_id:
                    errors.append(f"comparisons[{idx}].comparison_id invalid/future: {cid_ab}")
                else:
                    analyzed_ids.add(cid_ab)
                if not c.get("finding"):
                    errors.append(f"comparisons[{idx}] analyzed comparison missing finding")
            elif st == "proposed":
                if c.get("comparison_id") is not None:
                    errors.append(f"comparisons[{idx}] proposed comparison must have comparison_id=null")
                if not c.get("decision_rule"):
                    errors.append(f"comparisons[{idx}] proposed comparison missing decision_rule")
                if test_feasibility and "estimated_cost_usd" in test_feasibility:
                    if c.get("estimated_cost_usd") != test_feasibility["estimated_cost_usd"]:
                        errors.append(
                            f"comparisons[{idx}].estimated_cost_usd={c.get('estimated_cost_usd')} "
                            f"!= deterministic {test_feasibility['estimated_cost_usd']}"
                        )
                    if c.get("fits_budget") != test_feasibility["fits_budget"]:
                        errors.append(
                            f"comparisons[{idx}].fits_budget={c.get('fits_budget')} "
                            f"!= deterministic {test_feasibility['fits_budget']}"
                        )
                if test_feasibility and "fits_deadline" in test_feasibility:
                    if c.get("fits_deadline") != test_feasibility["fits_deadline"]:
                        errors.append(
                            f"comparisons[{idx}].fits_deadline={c.get('fits_deadline')} "
                            f"!= deterministic {test_feasibility['fits_deadline']}"
                        )

        # Every visible completed A/B test should be reported if ab_analyses is non-empty
        for ab in ab_analyses:
            if ab["comparison_id"] not in analyzed_ids:
                errors.append(f"missing analyzed comparison for visible {ab['comparison_id']}")

    # 5. Evidence refs (strict as_of & existence check)
    evrefs = plan.get("evidence_refs")
    if not isinstance(evrefs, list) or len(evrefs) == 0:
        errors.append("evidence_refs must be a non-empty list")
    else:
        for idx, ref in enumerate(evrefs):
            if not isinstance(ref, dict) or not ref.get("source_id") or not ref.get("detail"):
                errors.append(f"evidence_refs[{idx}] must have source_id and detail")
                continue
            if ref["source_id"] not in ev.valid_source_ids:
                errors.append(f"evidence_refs[{idx}].source_id invalid or post-as_of: {ref['source_id']}")

    # 6. Rationale
    rat = plan.get("rationale")
    if not isinstance(rat, str) or not rat.strip():
        errors.append("rationale must be a non-empty string")

    return len(errors) == 0, errors


def plan_to_csv_row(plan: Dict[str, Any]) -> Dict[str, str]:
    """Serialize a validated plan to exact compact single-line JSON CSV row."""
    unalloc = plan["unallocated_budget_usd"]
    if isinstance(unalloc, float) and abs(unalloc - round(unalloc)) < 1e-9:
        unalloc_str = str(int(round(unalloc)))
    else:
        unalloc_str = str(round(float(unalloc), 2)) if isinstance(unalloc, float) else str(unalloc)

    return {
        "case_id": str(plan["case_id"]),
        "allocations_json": json.dumps(plan["allocations"], ensure_ascii=False, separators=(",", ":")),
        "unallocated_budget_usd": unalloc_str,
        "decision_metrics_json": json.dumps(plan["decision_metrics"], ensure_ascii=False, separators=(",", ":")),
        "creative_recommendations_json": json.dumps(plan["creative_recommendations"], ensure_ascii=False, separators=(",", ":")),
        "comparisons_json": json.dumps(plan["comparisons"], ensure_ascii=False, separators=(",", ":")),
        "evidence_refs_json": json.dumps(plan["evidence_refs"], ensure_ascii=False, separators=(",", ":")),
        "rationale": " ".join(str(plan["rationale"]).splitlines()).strip(),
    }
