"""Deterministic constrained budget allocator and verifier.

Handles:
1. Standard multi-scope greedy allocation with within-scope spillover when top ad hits ad_cap.
2. Exclusive indivisible full-budget block allocation (`exclusive_block_mode`).
3. Fixed discrete bundle menu optimization (`fixed_bundle_mode`, e.g., case_293).

Strictly enforces:
  sum(allocations[*].allocation_usd) + unallocated_budget_usd == budget_usd
Proposed A/B test costs are NEVER deducted from unallocated_budget_usd.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .db_loader import CaseEvidence
from .metrics import ParsedRequestRules, _eval_secondary_limit


def _clean_number(val: float) -> int | float:
    r = round(val, 2)
    if abs(r - round(r)) < 1e-9:
        return int(round(r))
    return r


def _allocate_exclusive_block(
    ev: CaseEvidence,
    metrics_result: Dict[str, Any],
    rules: ParsedRequestRules,
) -> Dict[str, Any]:
    """Select at most ONE complete indivisible block at its signed amount."""
    budget = rules.budget_usd
    candidates = []
    for p in metrics_result["placements"]:
        if not p["fundable"]:
            continue
        proj = p["decision_metric"].get("projection")
        if not proj:
            continue
        block_price = float(proj["block_price_usd"])
        if block_price <= 0 or block_price > budget + 1e-9:
            continue
        if block_price > p["scope_cap_usd"] + 1e-9:
            continue
        primary_val = p["decision_metric"]["primary"]["value"]
        if primary_val is None:
            continue
        if rules.objective == "net_value" and primary_val <= 0:
            continue
        candidates.append((float(primary_val), -block_price, p["scope_id"], p["ad_id"], block_price, p))

    allocations: List[Dict[str, Any]] = []
    spent = 0.0
    if candidates:
        candidates.sort(key=lambda x: (-x[0], -x[1], x[2], x[3]))
        best = candidates[0]
        _, _, sid, aid, block_price, _ = best
        allocations.append({
            "ad_variant_id": aid,
            "scope": {"scope_id": sid},
            "allocation_usd": _clean_number(block_price),
        })
        spent = block_price

    unallocated = _clean_number(max(0.0, budget - spent))
    return {
        "allocations": allocations,
        "unallocated_budget_usd": unallocated,
        "mode": "exclusive_block",
    }


def _allocate_fixed_bundle(
    ev: CaseEvidence,
    metrics_result: Dict[str, Any],
    rules: ParsedRequestRules,
) -> Dict[str, Any]:
    """Solve discrete non-proratable standalone vs. overlapping bundle menu."""
    budget = rules.budget_usd
    # Map market name (case-insensitive substring) -> eligible scope_id + caps
    scope_by_market: Dict[str, Dict[str, Any]] = {}
    for s in ev.eligible_scopes:
        reg = (s.get("region") or "").lower()
        if reg:
            scope_by_market[reg] = s

    def resolve_scope(market_name: str) -> Optional[Dict[str, Any]]:
        ml = market_name.strip().lower()
        for reg, sc in scope_by_market.items():
            if ml in reg or reg in ml:
                return sc
        return None

    def leg_caps_ok(legs: List[Dict[str, Any]]) -> Tuple[bool, List[Tuple[str, str, float]]]:
        resolved = []
        spend_by_scope: Dict[str, float] = {}
        spend_by_sa: Dict[Tuple[str, str], float] = {}
        for leg in legs:
            sc = resolve_scope(leg["market"])
            if sc is None or sc["eligible"] != 1:
                return False, []
            sid = sc["scope_id"]
            aid = leg["ad_id"]
            amt = float(leg["spend_usd"])
            spend_by_scope[sid] = spend_by_scope.get(sid, 0.0) + amt
            spend_by_sa[(sid, aid)] = spend_by_sa.get((sid, aid), 0.0) + amt
            resolved.append((sid, aid, amt))
        for sid, tot in spend_by_scope.items():
            sc = next(s for s in ev.eligible_scopes if s["scope_id"] == sid)
            if sc.get("max_spend_usd") is not None and tot > float(sc["max_spend_usd"]) + 1e-9:
                return False, []
        for (sid, aid), tot in spend_by_sa.items():
            lim = ev.active_ad_limit.get((sid, aid))
            if lim and lim.get("max_spend_usd") is not None and tot > float(lim["max_spend_usd"]) + 1e-9:
                return False, []
        return True, resolved

    standalones = [o for o in rules.bundle_options if o["type"] == "standalone"]
    bundles = [o for o in rules.bundle_options if o["type"] == "bundle"]

    # Candidate combinations: any subset of standalones (since bundle overlaps both standalones), OR each bundle alone
    combos: List[List[Dict[str, Any]]] = []
    n_s = len(standalones)
    for mask in range(1, 1 << n_s):
        combos.append([standalones[i] for i in range(n_s) if (mask >> i) & 1])
    for b in bundles:
        combos.append([b])

    best_combo = None
    best_evals: List[Dict[str, Any]] = []

    for combo in combos:
        tot_spend = sum(o["total_spend_usd"] for o in combo)
        tot_out = sum(o["total_outcomes"] for o in combo)
        tot_num = sum(o["secondary_numerator"] for o in combo)
        tot_den = sum(o["secondary_denominator"] for o in combo)
        all_legs = [leg for o in combo for leg in o["legs"]]
        caps_ok, resolved = leg_caps_ok(all_legs)
        sec_pct = (100.0 * tot_num / tot_den) if tot_den > 0 else None
        sec_ok = (sec_pct is not None) and _eval_secondary_limit(sec_pct, rules.secondary_operator, rules.secondary_limit_pct)
        fits_budget = tot_spend <= budget + 1e-9
        feasible = caps_ok and sec_ok and fits_budget

        eval_rec = {
            "options": [o["label"] for o in combo],
            "total_spend_usd": _clean_number(tot_spend),
            "total_outcomes": tot_out,
            "secondary_numerator": tot_num,
            "secondary_denominator": tot_den,
            "secondary_rate_pct": round(sec_pct, 2) if sec_pct is not None else None,
            "caps_ok": caps_ok,
            "secondary_ok": sec_ok,
            "fits_budget": fits_budget,
            "feasible": feasible,
            "resolved_legs": resolved,
        }
        best_evals.append(eval_rec)
        if feasible:
            if best_combo is None or (tot_out, -tot_spend) > (best_combo["total_outcomes"], -best_combo["total_spend_usd"]):
                best_combo = eval_rec

    allocations: List[Dict[str, Any]] = []
    spent = 0.0
    if best_combo is not None:
        for sid, aid, amt in best_combo["resolved_legs"]:
            allocations.append({
                "ad_variant_id": aid,
                "scope": {"scope_id": sid},
                "allocation_usd": _clean_number(amt),
            })
            spent += amt

    unallocated = _clean_number(max(0.0, budget - spent))
    return {
        "allocations": allocations,
        "unallocated_budget_usd": unallocated,
        "mode": "fixed_bundle",
        "bundle_evaluations": best_evals,
        "selected_bundle": best_combo,
    }


def allocate_budget(
    ev: CaseEvidence,
    metrics_result: Dict[str, Any],
    excluded_placements: Optional[set] = None,
) -> Dict[str, Any]:
    """Compute constrained optimal budget allocation matching all rules and caps.

    `excluded_placements`: optional set of `(scope_id, ad_id)` pairs disqualified
    by creative trafficking/handoff compliance checks.
    """
    rules: ParsedRequestRules = metrics_result["rules"]
    budget = rules.budget_usd
    excluded = excluded_placements or set()

    if budget <= 0:
        return {
            "allocations": [],
            "unallocated_budget_usd": 0,
            "mode": "zero_budget",
        }

    if rules.fixed_bundle_mode and rules.bundle_options:
        return _allocate_fixed_bundle(ev, metrics_result, rules)

    if rules.exclusive_block_mode:
        if excluded:
            filtered = dict(metrics_result)
            filtered["placements"] = [
                p for p in metrics_result["placements"]
                if (p["scope_id"], p["ad_id"]) not in excluded
            ]
            return _allocate_exclusive_block(ev, filtered, rules)
        return _allocate_exclusive_block(ev, metrics_result, rules)

    # Standard greedy multi-scope allocation with within-scope spillover
    remaining_budget = budget
    remaining_scope_cap: Dict[str, float] = {}
    for s in ev.eligible_scopes:
        cap = float(s["max_spend_usd"]) if s.get("max_spend_usd") is not None else budget
        remaining_scope_cap[s["scope_id"]] = cap

    # Collect all fundable (scope_id, ad_id) placements and rank by efficiency_score DESC
    fundable = [
        p for p in metrics_result["placements"]
        if p["fundable"]
        and p["efficiency_score"] is not None
        and (p["scope_id"], p["ad_id"]) not in excluded
    ]
    # Tie-break deterministically by higher outcomes, lower spend, scope_id, ad_id
    fundable.sort(
        key=lambda p: (
            -float(p["efficiency_score"]),
            -(p["qualifying_outcomes"] or 0),
            float(p["spend_usd"]),
            p["scope_id"],
            p["ad_id"],
        )
    )

    allocations: List[Dict[str, Any]] = []
    total_allocated = 0.0

    for p in fundable:
        if remaining_budget <= 1e-9:
            break
        sid = p["scope_id"]
        aid = p["ad_id"]
        s_rem = remaining_scope_cap.get(sid, 0.0)
        if s_rem <= 1e-9:
            continue

        ad_cap = p["ad_cap_usd"]
        max_here = min(remaining_budget, s_rem)
        if ad_cap is not None:
            max_here = min(max_here, ad_cap)

        if max_here <= 1e-9:
            continue

        alloc_amt = _clean_number(max_here)
        allocations.append({
            "ad_variant_id": aid,
            "scope": {"scope_id": sid},
            "allocation_usd": alloc_amt,
        })
        remaining_budget -= float(alloc_amt)
        remaining_scope_cap[sid] = s_rem - float(alloc_amt)
        total_allocated += float(alloc_amt)

    unallocated = _clean_number(max(0.0, budget - total_allocated))
    return {
        "allocations": allocations,
        "unallocated_budget_usd": unallocated,
        "mode": "standard_greedy",
    }
