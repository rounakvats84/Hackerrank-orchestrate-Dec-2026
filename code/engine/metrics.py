"""Deterministic metric, guardrail, uncertainty, and special-rule calculator."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .db_loader import CaseEvidence


@dataclass
class ParsedRequestRules:
    """Structured rules deterministically extracted from request fields & ad_limits."""

    objective: str
    success_event: str
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float
    budget_usd: float
    csv_outcome_value_usd: Optional[float]
    incentive_cost_usd: float
    # Per-ad contribution terms parsed from question or active ad_limits.reason
    per_ad_contribution_usd: Dict[str, float] = field(default_factory=dict)
    # Minimum confirmed outcomes threshold if specified in question
    min_confirmed_outcomes: Optional[int] = None
    # Exclusive indivisible full-budget block mode
    exclusive_block_mode: bool = False
    # Fixed discrete bundle menu mode (e.g., case_293)
    fixed_bundle_mode: bool = False
    bundle_options: List[Dict[str, Any]] = field(default_factory=list)
    # Unadjudicated fixed-cohort uncertainty audit (e.g., case_642)
    uncertainty_audit: Optional[Dict[str, Any]] = None
    # Creative handoff / slot / crop / language constraints from active ad_limits.reason
    creative_constraints: List[Dict[str, Any]] = field(default_factory=list)


def _safe_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    return float(val)


def _parse_bundle_options(question: str) -> List[Dict[str, Any]]:
    """Parse fixed discrete booking options such as Starbucks two-market bundle cases."""
    if "fixed booking options" not in question.lower():
        return []
    options: List[Dict[str, Any]] = []

    # Standalone options: "<Label>: spend $60 on ad_13 in Seattle for 12 qualifying orders from 20 installs with 3 expected uninstalls."
    standalone_pat = re.compile(
        r"([A-Z][^.:]+?):\s*spend\s*\$(\d+(?:\.\d+)?)\s*on\s*(ad_\d+)\s*in\s*([A-Za-z\s\-]+?)\s*"
        r"for\s*(\d+)\s*qualifying\s+\w+\s*from\s*(\d+)\s*\w+\s*with\s*(\d+)\s*expected\s*\w+",
        re.IGNORECASE,
    )
    for m in standalone_pat.finditer(question):
        label, spend, ad_id, market, outcomes, denom, numer = m.groups()
        options.append({
            "label": label.strip(),
            "type": "standalone",
            "legs": [{"ad_id": ad_id, "market": market.strip(), "spend_usd": float(spend), "outcomes": int(outcomes)}],
            "total_spend_usd": float(spend),
            "total_outcomes": int(outcomes),
            "secondary_numerator": int(numer),
            "secondary_denominator": int(denom),
        })

    # Bundle option: "Two-market bundle: spend $42 on Seattle ad_13 for 10 qualifying orders and $58 on Boston ad_12 for 7.
    # The bundle projects 1 uninstall from 12 Seattle installs and 1 from 18 Boston installs."
    bundle_pat = re.compile(
        r"([A-Z][^.:]*bundle[^.:]*):\s*spend\s*\$(\d+(?:\.\d+)?)\s*on\s*([A-Za-z\s\-]+?)\s*(ad_\d+)\s*for\s*(\d+)\s*qualifying\s+\w+\s*"
        r"and\s*\$(\d+(?:\.\d+)?)\s*on\s*([A-Za-z\s\-]+?)\s*(ad_\d+)\s*for\s*(\d+)",
        re.IGNORECASE,
    )
    bm = bundle_pat.search(question)
    if bm:
        label, s1, m1, a1, o1, s2, m2, a2, o2 = bm.groups()
        proj_pat = re.compile(
            r"bundle\s+projects\s+(\d+)\s+\w+\s+from\s+(\d+)\s+[A-Za-z\s\-]+\s+and\s+(\d+)\s+from\s+(\d+)",
            re.IGNORECASE,
        )
        pm = proj_pat.search(question)
        num_tot = int(pm.group(1)) + int(pm.group(3)) if pm else 0
        den_tot = int(pm.group(2)) + int(pm.group(4)) if pm else 0
        options.append({
            "label": label.strip(),
            "type": "bundle",
            "legs": [
                {"ad_id": a1, "market": m1.strip(), "spend_usd": float(s1), "outcomes": int(o1)},
                {"ad_id": a2, "market": m2.strip(), "spend_usd": float(s2), "outcomes": int(o2)},
            ],
            "total_spend_usd": float(s1) + float(s2),
            "total_outcomes": int(o1) + int(o2),
            "secondary_numerator": num_tot,
            "secondary_denominator": den_tot,
        })
    return options


def _parse_uncertainty_audit(question: str, secondary_limit_pct: float, secondary_operator: str) -> Optional[Dict[str, Any]]:
    """Parse unadjudicated cohort uncertainty bounds (e.g., case_642)."""
    ql = question.lower()
    if "adjudicated" not in ql or "unresolved" not in ql:
        return None
    m_cohort = re.search(r"fixed\s+(\d+)[-\s]\w+\s+cohort", question, re.IGNORECASE)
    m_adj = re.search(r"(\d+)\s+have\s+been\s+adjudicated\s+and\s+(\w+|\d+)\s+(?:are|is)\s+unresolved", question, re.IGNORECASE)
    m_rec = re.search(r"records\s+(\d+)\s+\w+\s+among\s+the\s+(\d+)\s+adjudicated", question, re.IGNORECASE)
    if not (m_cohort and m_adj and m_rec):
        return None
    word_to_int = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
    cohort_n = int(m_cohort.group(1))
    adjudicated_n = int(m_adj.group(1))
    unres_raw = m_adj.group(2).lower()
    unresolved_n = int(unres_raw) if unres_raw.isdigit() else word_to_int.get(unres_raw, 0)
    obs_bad = int(m_rec.group(1))

    best_num = obs_bad
    worst_num = obs_bad + unresolved_n
    best_pct = round(100.0 * best_num / cohort_n, 2)
    worst_pct = round(100.0 * worst_num / cohort_n, 2)
    if secondary_operator == "<=":
        max_total_allowed = math.floor(secondary_limit_pct * cohort_n / 100.0 + 1e-9)
        max_additional_tolerated = max(0, max_total_allowed - obs_bad)
        worst_meets = (100.0 * worst_num / cohort_n) <= secondary_limit_pct + 1e-9
    else:
        max_additional_tolerated = None
        worst_meets = (100.0 * best_num / cohort_n) >= secondary_limit_pct - 1e-9

    # Detect which language / variant the audit applies to
    target_lang = None
    for lang in ("Spanish", "English", "Telugu", "Hindi", "French", "Korean"):
        if f"for the {lang.lower()} delivery" in ql or f"{lang.lower()} variant" in ql:
            target_lang = lang
            break

    return {
        "cohort_size": cohort_n,
        "adjudicated": adjudicated_n,
        "unresolved": unresolved_n,
        "observed_events": obs_bad,
        "best_case_pct": best_pct,
        "worst_case_pct": worst_pct,
        "max_additional_tolerated": max_additional_tolerated,
        "worst_case_meets_limit": worst_meets,
        "target_language": target_lang,
        "require_worst_case_pass": "worst-case" in ql,
    }


def parse_request_rules(ev: CaseEvidence) -> ParsedRequestRules:
    """Deterministically parse all structured rules from CSV fields, question text, and active ad_limits."""
    req = ev.request
    q = req.get("question", "")
    ql = q.lower()
    as_of = ev.as_of

    rules = ParsedRequestRules(
        objective=req["objective"],
        success_event=req["success_event"],
        secondary_metric=req["secondary_metric"],
        secondary_operator=req["secondary_operator"],
        secondary_limit_pct=float(req["secondary_limit_pct"]),
        budget_usd=float(req["budget_usd"]),
        csv_outcome_value_usd=_safe_float(req.get("outcome_value_usd")),
        incentive_cost_usd=_safe_float(req.get("incentive_cost_usd")) or 0.0,
    )

    # 1. Minimum confirmed outcomes threshold
    m_min = re.search(r"require\s+at\s+least\s+(\d+)\s+confirmed\s+outcomes", ql)
    if m_min:
        rules.min_confirmed_outcomes = int(m_min.group(1))

    # 2. Per-ad contribution terms in question (check effective date if present!)
    # Example: "The signed contribution terms published and effective on 2026-12-15 are $22 per qualifying unit for ad_09 and $25 for ad_11."
    eff_ok = True
    m_eff = re.search(r"effective\s+on\s+(\d{4}-\d{2}-\d{2})", q, re.IGNORECASE)
    if m_eff and m_eff.group(1) > as_of:
        eff_ok = False
    if eff_ok:
        for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s*(?:per\s+qualifying\s+\w+\s*)?for\s+(ad_\d+)", q, re.IGNORECASE):
            rules.per_ad_contribution_usd[m.group(2)] = float(m.group(1))

    # 3. Per-ad contribution terms & creative constraints in active ad_limits.reason
    for (sid, aid), lim in ev.active_ad_limit.items():
        reason = lim.get("reason") or ""
        m_contrib = re.search(r"Contribution\s+is\s+\$(\d+(?:\.\d+)?)\s+per\s+qualifying", reason, re.IGNORECASE)
        if m_contrib:
            rules.per_ad_contribution_usd[aid] = float(m_contrib.group(1))

        # Check for slot/crop/language/creative clearance notes
        rl = reason.lower()
        if any(kw in rl for kw in ("crop", "top ", "% of its height", "second video slot", "signed off only", "requires the", "trafficking handoff", "slot requirements", "parlour", "artwork")):
            rules.creative_constraints.append({
                "limit_id": lim["limit_id"],
                "scope_id": sid,
                "ad_id": aid,
                "max_spend_usd": lim["max_spend_usd"],
                "reason": reason,
            })

    # 4. Exclusive indivisible block mode
    if (
        "book at most one complete block" in ql
        or "no partial blocks" in ql
        or "full-budget alternatives" in ql
    ):
        rules.exclusive_block_mode = True

    # 5. Fixed discrete bundle options
    bundles = _parse_bundle_options(q)
    if bundles:
        rules.fixed_bundle_mode = True
        rules.bundle_options = bundles

    # 6. Unadjudicated fixed-cohort uncertainty audit
    rules.uncertainty_audit = _parse_uncertainty_audit(
        q, rules.secondary_limit_pct, rules.secondary_operator
    )

    return rules


def _eval_secondary_limit(raw_pct: float, operator: str, limit_pct: float) -> bool:
    if operator == "<=":
        return raw_pct <= limit_pct + 1e-9
    if operator == ">=":
        return raw_pct >= limit_pct - 1e-9
    raise ValueError(f"Unsupported secondary_operator: {operator}")


def _compute_single_placement(
    ev: CaseEvidence,
    scope: Dict[str, Any],
    ad_id: str,
    deliveries: List[Dict[str, Any]],
    rules: ParsedRequestRules,
) -> Dict[str, Any]:
    """Compute exact primary & secondary metrics for one (scope_id, ad_id) placement."""
    sid = scope["scope_id"]
    ad = ev.ads_by_id.get(ad_id, {})
    active_lim = ev.active_ad_limit.get((sid, ad_id))

    # Pool deliveries within the SAME (scope_id, ad_id) (almost always 1; 10 multi-delivery cases in ab_tests)
    total_spend = round(sum(float(d["spend_usd"]) for d in deliveries), 2)
    total_impressions = sum(int(d["impressions"]) for d in deliveries)
    total_clicks = sum(int(d["clicks"]) for d in deliveries)
    delivery_ids = [d["delivery_id"] for d in deliveries]

    # Outcomes for rules.success_event
    outcome_reports = []
    outcome_counts = []
    outcome_pending = False
    outcome_settles_on: List[str] = []
    funnel_events: List[Dict[str, Any]] = []

    for d in deliveries:
        did = d["delivery_id"]
        o_rep = ev.latest_outcome_by_delivery_event.get((did, rules.success_event))
        if o_rep is not None:
            outcome_reports.append(o_rep)
            if o_rep["count"] is None:
                outcome_pending = True
                if o_rep.get("settles_on"):
                    outcome_settles_on.append(o_rep["settles_on"])
            else:
                outcome_counts.append(int(o_rep["count"]))
        else:
            outcome_pending = True

        # Also capture funnel reports for transparency/citations
        for rep in ev.outcomes_by_delivery.get(did, []):
            if rep["stage"] == "funnel":
                funnel_events.append(rep)

    if len(outcome_counts) == len(deliveries) and not outcome_pending:
        qualifying_outcomes: Optional[int] = sum(outcome_counts)
        outcome_status = "confirmed"
    elif outcome_reports and outcome_settles_on:
        qualifying_outcomes = None
        outcome_status = "pending"
    else:
        qualifying_outcomes = None
        outcome_status = "unavailable"

    # Secondary metric
    sec_reports = []
    sec_nums = []
    sec_dens = []
    sec_pending = False
    sec_settles_on: List[str] = []

    for d in deliveries:
        did = d["delivery_id"]
        s_rep = ev.latest_secondary_by_delivery_metric.get((did, rules.secondary_metric))
        if s_rep is not None:
            sec_reports.append(s_rep)
            if s_rep["numerator"] is None:
                sec_pending = True
                if s_rep.get("settles_on"):
                    sec_settles_on.append(s_rep["settles_on"])
            else:
                sec_nums.append(int(s_rep["numerator"]))
                sec_dens.append(int(s_rep["denominator"]))
        else:
            sec_pending = True

    sec_num_total: Optional[int] = None
    sec_den_total: Optional[int] = None
    sec_val: Optional[float] = None
    sec_meets: Optional[bool] = None
    sec_extra: Dict[str, Any] = {}

    if len(sec_nums) == len(deliveries) and not sec_pending:
        sec_num_total = sum(sec_nums)
        sec_den_total = sum(sec_dens)
        if sec_den_total > 0:
            raw_pct = 100.0 * sec_num_total / sec_den_total
            sec_val = round(raw_pct, 2)
            sec_status = "confirmed"
            sec_meets = _eval_secondary_limit(raw_pct, rules.secondary_operator, rules.secondary_limit_pct)
        else:
            sec_status = "unavailable"
    elif sec_reports and sec_settles_on:
        sec_status = "pending"
    else:
        sec_status = "unavailable"

    # Check unadjudicated cohort uncertainty override (e.g., case_642 Spanish routing audit)
    if rules.uncertainty_audit and sec_status in ("pending", "unavailable"):
        ua = rules.uncertainty_audit
        t_lang = (ua.get("target_language") or "").lower()
        scope_lang = (scope.get("language") or "").lower()
        copy_txt = (ad.get("ad_copy") or "").lower()
        lang_match = False
        if t_lang == "spanish" and ("es" in scope_lang or "español" in copy_txt or "enlace" in copy_txt or "cobrar" in copy_txt or "pago" in copy_txt):
            lang_match = True
        elif t_lang and t_lang[:2] in scope_lang:
            lang_match = True
        if lang_match:
            sec_status = "partial_window"
            sec_num_total = ua["observed_events"]
            sec_den_total = ua["cohort_size"]
            sec_val = ua["best_case_pct"]
            sec_meets = ua["worst_case_meets_limit"]
            sec_extra = {
                "best_case_value": ua["best_case_pct"],
                "worst_case_value": ua["worst_case_pct"],
                "adjudicated_count": ua["adjudicated"],
                "unresolved_count": ua["unresolved"],
                "max_additional_tolerated": ua["max_additional_tolerated"],
            }

    # Unit contribution for net_value
    unit_value = rules.per_ad_contribution_usd.get(ad_id, rules.csv_outcome_value_usd)

    # Primary metric calculation
    primary_unit = "count" if rules.objective == "max_confirmed_outcomes" else "USD"
    primary_val: Optional[float | int] = None
    primary_status = outcome_status
    efficiency_score: Optional[float] = None  # higher is better for ranking across placements
    projected_info: Optional[Dict[str, Any]] = None

    if rules.exclusive_block_mode and active_lim and active_lim.get("max_spend_usd") is not None:
        block_price = float(active_lim["max_spend_usd"])
        if qualifying_outcomes is not None and total_spend > 0 and block_price > 0:
            proj_outcomes = math.floor((block_price / total_spend) * qualifying_outcomes + 1e-9)
            if rules.objective == "max_confirmed_outcomes":
                primary_val = proj_outcomes
                primary_status = "projected"
                efficiency_score = float(proj_outcomes)
                projected_info = {
                    "block_price_usd": block_price,
                    "historical_spend_usd": total_spend,
                    "historical_outcomes": qualifying_outcomes,
                    "projected_outcomes": proj_outcomes,
                }
            elif rules.objective == "net_value" and unit_value is not None:
                net_per_outcome = unit_value - rules.incentive_cost_usd
                proj_net = round(proj_outcomes * net_per_outcome - block_price, 2)
                primary_val = proj_net
                primary_status = "projected"
                efficiency_score = proj_net
                projected_info = {
                    "block_price_usd": block_price,
                    "historical_spend_usd": total_spend,
                    "historical_outcomes": qualifying_outcomes,
                    "projected_outcomes": proj_outcomes,
                    "contribution_per_outcome_usd": unit_value,
                    "incentive_cost_usd": rules.incentive_cost_usd,
                    "net_contribution_per_outcome_usd": round(net_per_outcome, 2),
                    "projected_net_value_usd": proj_net,
                }
    else:
        if qualifying_outcomes is not None:
            if rules.objective == "cost_per_outcome":
                if qualifying_outcomes > 0:
                    cpo_raw = total_spend / qualifying_outcomes
                    primary_val = round(cpo_raw, 2)
                    efficiency_score = -cpo_raw  # lower CPO is better
                else:
                    primary_val = None
                    primary_status = "unavailable"
            elif rules.objective == "max_confirmed_outcomes":
                primary_val = qualifying_outcomes
                efficiency_score = (qualifying_outcomes / total_spend) if total_spend > 0 else 0.0
            elif rules.objective == "net_value":
                if unit_value is not None:
                    net_per_outcome = unit_value - rules.incentive_cost_usd
                    nv_raw = qualifying_outcomes * net_per_outcome - total_spend
                    primary_val = round(nv_raw, 2)
                    efficiency_score = (nv_raw / total_spend) if total_spend > 0 else 0.0
                else:
                    primary_val = None
                    primary_status = "unavailable"

    # Effective spend cap for this (scope, ad)
    scope_cap = float(scope["max_spend_usd"]) if scope.get("max_spend_usd") is not None else rules.budget_usd
    ad_cap: Optional[float] = None
    blocked_reason: Optional[str] = None
    if active_lim is not None:
        if active_lim.get("max_spend_usd") is not None:
            ad_cap = float(active_lim["max_spend_usd"])
        if active_lim.get("remaining_capacity") == 0 or (ad_cap is not None and ad_cap <= 0):
            ad_cap = 0.0
            blocked_reason = active_lim.get("reason") or "Zero ad limit / capacity"

    # Video segment summaries (CTA clicks per 100 playbacks)
    vid_segs = []
    for d in deliveries:
        for seg in ev.video_segments_by_delivery.get(d["delivery_id"], []):
            starts = seg["playbacks_at_start"]
            ends = seg["playbacks_at_end"]
            ctas = seg.get("cta_clicks")
            cta_rate = round(100.0 * ctas / starts, 2) if (ctas is not None and starts > 0) else None
            retention = round(100.0 * ends / starts, 2) if starts > 0 else None
            vid_segs.append({
                **seg,
                "start_sec": round(seg["segment_start_ms"] / 1000.0, 2),
                "end_sec": round(seg["segment_end_ms"] / 1000.0, 2),
                "cta_clicks_per_100_starts": cta_rate,
                "segment_retention_pct": retention,
            })

    # Determine fundability
    fundable = True
    ineligible_reasons: List[str] = []
    if scope["eligible"] != 1:
        fundable = False
        ineligible_reasons.append("scope_ineligible")
    if ad.get("ad_source") == "peer":
        fundable = False
        ineligible_reasons.append("peer_ad")
    if primary_status not in ("confirmed", "projected") or primary_val is None:
        fundable = False
        ineligible_reasons.append(f"primary_{primary_status}")
    if rules.objective == "cost_per_outcome" and (qualifying_outcomes is None or qualifying_outcomes <= 0):
        fundable = False
        ineligible_reasons.append("zero_outcomes")
    if rules.objective == "net_value" and (primary_val is None or primary_val <= 0):
        fundable = False
        ineligible_reasons.append("non_positive_net_value")
    if rules.min_confirmed_outcomes is not None:
        if qualifying_outcomes is None or qualifying_outcomes < rules.min_confirmed_outcomes:
            fundable = False
            ineligible_reasons.append(f"below_min_outcomes_{rules.min_confirmed_outcomes}")
    if sec_meets is not True:
        fundable = False
        ineligible_reasons.append(f"secondary_{sec_status}_meets_{sec_meets}")
    if ad_cap is not None and ad_cap <= 0:
        fundable = False
        ineligible_reasons.append("ad_cap_zero")
    if scope_cap <= 0:
        fundable = False
        ineligible_reasons.append("scope_cap_zero")

    # Build canonical decision_metrics_json item (matching output_json.md & sample_output.csv)
    secondary_obj: Dict[str, Any] = {
        "name": rules.secondary_metric,
        "value": sec_val,
        "unit": "percent",
        "status": sec_status,
        "operator": rules.secondary_operator,
        "limit": rules.secondary_limit_pct,
        "meets_limit": sec_meets,
    }
    if sec_num_total is not None and sec_den_total is not None:
        secondary_obj["numerator"] = sec_num_total
        secondary_obj["denominator"] = sec_den_total
    if sec_extra:
        secondary_obj.update(sec_extra)

    dm_entry: Dict[str, Any] = {
        "ad_variant_id": ad_id,
        "scope": {"scope_id": sid},
        "spend_usd": total_spend,
        "qualifying_outcomes": qualifying_outcomes,
        "primary": {
            "name": rules.objective,
            "value": primary_val,
            "unit": primary_unit,
            "status": primary_status,
        },
        "secondary": secondary_obj,
    }
    if projected_info:
        dm_entry["projection"] = projected_info

    return {
        "scope_id": sid,
        "scope_eligible": scope["eligible"] == 1,
        "scope_cap_usd": scope_cap,
        "ad_id": ad_id,
        "ad_source": ad.get("ad_source", "campaign"),
        "delivery_ids": delivery_ids,
        "spend_usd": total_spend,
        "impressions": total_impressions,
        "clicks": total_clicks,
        "qualifying_outcomes": qualifying_outcomes,
        "unit_value_usd": unit_value,
        "efficiency_score": efficiency_score,
        "ad_cap_usd": ad_cap,
        "active_limit": active_lim,
        "blocked_reason": blocked_reason,
        "fundable": fundable,
        "ineligible_reasons": ineligible_reasons,
        "outcome_reports": outcome_reports,
        "outcome_settles_on": outcome_settles_on,
        "funnel_events": funnel_events,
        "secondary_reports": sec_reports,
        "secondary_settles_on": sec_settles_on,
        "video_segments": vid_segs,
        "decision_metric": dm_entry,
    }


def compute_case_metrics(ev: CaseEvidence) -> Dict[str, Any]:
    """Compute deterministic metrics for all placements (eligible & ineligible) in a case."""
    rules = parse_request_rules(ev)
    placements: List[Dict[str, Any]] = []
    eligible_decision_metrics: List[Dict[str, Any]] = []
    ineligible_placements: List[Dict[str, Any]] = []

    for scope in ev.scopes:
        sid = scope["scope_id"]
        dels = ev.deliveries_by_scope.get(sid, [])
        by_ad: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for d in dels:
            by_ad[d["ad_id"]].append(d)

        for ad_id, ad_dels in by_ad.items():
            p = _compute_single_placement(ev, scope, ad_id, ad_dels, rules)
            placements.append(p)
            if scope["eligible"] == 1:
                eligible_decision_metrics.append(p["decision_metric"])
            else:
                ineligible_placements.append(p)

    return {
        "rules": rules,
        "placements": placements,
        "eligible_decision_metrics": eligible_decision_metrics,
        "ineligible_placements": ineligible_placements,
    }
