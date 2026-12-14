"""Deterministic A/B comparison analyzer, peer benchmark checker, and test feasibility calculator."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from .db_loader import CaseEvidence, DatasetStore
from .metrics import ParsedRequestRules, _eval_secondary_limit

_MONTHS = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

_WORD_TO_INT = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "fourteen": 14,
}


def detect_copy_language(text: Optional[str]) -> str:
    """Lightweight deterministic script/language detector for ad copy comparisons."""
    if not text:
        return "none"
    # Telugu Unicode block U+0C00–U+0C7F
    if any("\u0c00" <= ch <= "\u0c7f" for ch in text):
        return "te"
    # Devanagari U+0900–U+097F
    if any("\u0900" <= ch <= "\u097f" for ch in text):
        return "hi"
    # Hangul U+AC00–U+D7AF
    if any("\uac00" <= ch <= "\ud7af" for ch in text):
        return "ko"
    # CJK
    if any("\u4e00" <= ch <= "\u9fff" for ch in text):
        return "zh"
    tl = text.lower()
    spanish_markers = ("¿", "¡", "ñ", "á", "é", "í", "ó", "ú", "enlace", "cobrar", "pago", "clientes", "sin código", "envía", "tu negocio")
    if sum(1 for m in spanish_markers if m in tl) >= 2:
        return "es"
    french_markers = ("votre", "avec", "pour", "découvrez", "essai", "réservez", "électrique")
    if sum(1 for m in french_markers if m in tl) >= 2:
        return "fr"
    return "en"


def _parse_date_phrase(phrase: str, reference_year: int) -> Optional[date]:
    p = phrase.strip().rstrip(".,;")
    m_iso = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", p)
    if m_iso:
        return date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
    m_md = re.match(r"^([A-Za-z]+)\s+(\d{1,2})(?:,?\s*(\d{4}))?$", p)
    if m_md:
        mon = _MONTHS.get(m_md.group(1).lower())
        if mon:
            yr = int(m_md.group(3)) if m_md.group(3) else reference_year
            return date(yr, mon, int(m_md.group(2)))
    return None


def _summarize_arm(
    store: DatasetStore,
    ev: CaseEvidence,
    rules: ParsedRequestRules,
    arm_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    arm_id = arm_rows[0]["arm_id"]
    per_delivery: List[Dict[str, Any]] = []
    scope_ids = set()
    ad_ids = set()
    ineligible_deliveries: List[str] = []
    eligible_deliveries: List[str] = []

    total_spend = 0.0
    total_impr = 0
    total_clicks = 0
    out_counts: List[int] = []
    out_pending = False
    sec_nums: List[int] = []
    sec_dens: List[int] = []
    sec_pending = False

    for row in arm_rows:
        did = row["delivery_id"]
        d = store.deliveries_by_id.get(did)
        if not d:
            continue
        sid = d["scope_id"]
        aid = d["ad_id"]
        sc = store.scopes_by_id.get(sid, {})
        ad = store.ads_by_id.get(aid, {})
        scope_ids.add(sid)
        ad_ids.add(aid)

        is_elig = (sc.get("eligible") == 1) and (sc.get("case_id") == ev.case_id)
        if is_elig:
            eligible_deliveries.append(did)
        else:
            ineligible_deliveries.append(did)

        spend = float(d["spend_usd"])
        total_spend += spend
        total_impr += int(d["impressions"])
        total_clicks += int(d["clicks"])

        o_rep = ev.latest_outcome_by_delivery_event.get((did, rules.success_event))
        o_cnt = int(o_rep["count"]) if (o_rep and o_rep["count"] is not None) else None
        if o_cnt is not None:
            out_counts.append(o_cnt)
        else:
            out_pending = True

        s_rep = ev.latest_secondary_by_delivery_metric.get((did, rules.secondary_metric))
        s_num = int(s_rep["numerator"]) if (s_rep and s_rep["numerator"] is not None) else None
        s_den = int(s_rep["denominator"]) if (s_rep and s_rep["denominator"] is not None) else None
        if s_num is not None and s_den is not None:
            sec_nums.append(s_num)
            sec_dens.append(s_den)
        else:
            sec_pending = True

        per_delivery.append({
            "delivery_id": did,
            "scope_id": sid,
            "scope_eligible": is_elig,
            "scope_region": sc.get("region"),
            "scope_audience": sc.get("audience"),
            "scope_language": sc.get("language"),
            "scope_channel": sc.get("channel"),
            "scope_os": sc.get("os"),
            "delivery_date": d["delivery_date"],
            "ad_id": aid,
            "copy_language": detect_copy_language(ad.get("ad_copy")),
            "has_media": bool(ad.get("media_paths")),
            "media_paths": ad.get("media_paths", []),
            "cta": ad.get("cta"),
            "ad_copy": ad.get("ad_copy"),
            "spend_usd": spend,
            "impressions": d["impressions"],
            "clicks": d["clicks"],
            "qualifying_outcomes": o_cnt,
            "outcome_report_id": o_rep["report_id"] if o_rep else None,
            "secondary_numerator": s_num,
            "secondary_denominator": s_den,
            "secondary_rate_pct": round(100.0 * s_num / s_den, 2) if (s_num is not None and s_den and s_den > 0) else None,
            "secondary_report_id": s_rep["report_id"] if s_rep else None,
            "secondary_settles_on": s_rep.get("settles_on") if s_rep else None,
        })

    total_spend = round(total_spend, 2)
    pooled_out = sum(out_counts) if (not out_pending and len(out_counts) == len(per_delivery) and per_delivery) else None
    if pooled_out is not None:
        if rules.objective == "cost_per_outcome":
            pooled_primary = round(total_spend / pooled_out, 2) if pooled_out > 0 else None
        elif rules.objective == "max_confirmed_outcomes":
            pooled_primary = pooled_out
        elif rules.objective == "net_value":
            aid_first = next(iter(ad_ids), None)
            uval = rules.per_ad_contribution_usd.get(aid_first, rules.csv_outcome_value_usd) if aid_first else rules.csv_outcome_value_usd
            pooled_primary = round(pooled_out * (uval - rules.incentive_cost_usd) - total_spend, 2) if uval is not None else None
        else:
            pooled_primary = None
    else:
        pooled_primary = None

    pooled_sec_num = sum(sec_nums) if (not sec_pending and len(sec_nums) == len(per_delivery) and per_delivery) else None
    pooled_sec_den = sum(sec_dens) if (not sec_pending and len(sec_dens) == len(per_delivery) and per_delivery) else None
    if pooled_sec_num is not None and pooled_sec_den and pooled_sec_den > 0:
        raw_sec = 100.0 * pooled_sec_num / pooled_sec_den
        pooled_sec_pct = round(raw_sec, 2)
        pooled_sec_meets = _eval_secondary_limit(raw_sec, rules.secondary_operator, rules.secondary_limit_pct)
    else:
        pooled_sec_pct = None
        pooled_sec_meets = None

    # Eligible-only breakdown (critical when one delivery leaked into an ineligible scope!)
    elig_subset = [p for p in per_delivery if p["scope_eligible"]]
    elig_only_summary = None
    if ineligible_deliveries and elig_subset:
        e_spend = round(sum(p["spend_usd"] for p in elig_subset), 2)
        e_outs = [p["qualifying_outcomes"] for p in elig_subset]
        e_out_tot = sum(e_outs) if all(x is not None for x in e_outs) else None
        e_cpo = round(e_spend / e_out_tot, 2) if (e_out_tot and e_out_tot > 0) else None
        e_snums = [p["secondary_numerator"] for p in elig_subset]
        e_sdens = [p["secondary_denominator"] for p in elig_subset]
        if all(x is not None for x in e_snums) and all(x is not None for x in e_sdens) and sum(e_sdens) > 0:
            e_spct = round(100.0 * sum(e_snums) / sum(e_sdens), 2)
            e_smeets = _eval_secondary_limit(100.0 * sum(e_snums) / sum(e_sdens), rules.secondary_operator, rules.secondary_limit_pct)
        else:
            e_spct = None
            e_smeets = None
        elig_only_summary = {
            "delivery_ids": eligible_deliveries,
            "spend_usd": e_spend,
            "qualifying_outcomes": e_out_tot,
            "cost_per_outcome_usd": e_cpo,
            "secondary_rate_pct": e_spct,
            "secondary_meets_limit": e_smeets,
        }

    return {
        "arm_id": arm_id,
        "delivery_ids": [p["delivery_id"] for p in per_delivery],
        "ad_ids": sorted(ad_ids),
        "scope_ids": sorted(scope_ids),
        "has_ineligible_leakage": bool(ineligible_deliveries),
        "ineligible_delivery_ids": ineligible_deliveries,
        "assignment_method": arm_rows[0]["assignment_method"],
        "changed_element": arm_rows[0]["changed_element"],
        "held_fixed_note": arm_rows[0]["held_fixed"],
        "reported_on": arm_rows[0]["reported_on"],
        "pooled_spend_usd": total_spend,
        "pooled_impressions": total_impr,
        "pooled_clicks": total_clicks,
        "pooled_qualifying_outcomes": pooled_out,
        "pooled_primary_value": pooled_primary,
        "pooled_secondary_numerator": pooled_sec_num,
        "pooled_secondary_denominator": pooled_sec_den,
        "pooled_secondary_rate_pct": pooled_sec_pct,
        "pooled_secondary_meets_limit": pooled_sec_meets,
        "eligible_only_summary": elig_only_summary,
        "deliveries": per_delivery,
    }


def analyze_ab_tests(store: DatasetStore, ev: CaseEvidence, rules: ParsedRequestRules) -> List[Dict[str, Any]]:
    """Deterministically analyze every visible completed A/B comparison for the case."""
    results: List[Dict[str, Any]] = []
    for comp_id, rows in ev.ab_tests_by_id.items():
        by_arm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_arm[r["arm_id"]].append(r)

        arm_summaries = [
            _summarize_arm(store, ev, rules, arm_rows)
            for arm_id, arm_rows in sorted(by_arm.items())
        ]

        # Deterministic dimension & creative diff between arms (typically 2 arms)
        varied_dims: List[str] = []
        fixed_dims: List[str] = []
        confounders: List[str] = []

        if len(arm_summaries) == 2:
            a1, a2 = arm_summaries[0], arm_summaries[1]
            # Check scope/delivery dimensions across first delivery (and flag multi-scope leakage)
            if a1["has_ineligible_leakage"] or a2["has_ineligible_leakage"]:
                confounders.append("ineligible_scope_assignment_leakage")
            if a1["scope_ids"] != a2["scope_ids"]:
                varied_dims.append("scope_or_audience")
                confounders.append("different_scopes_between_arms")
            else:
                fixed_dims.extend(["audience", "placement"])

            if abs(a1["pooled_spend_usd"] - a2["pooled_spend_usd"]) > 0.01:
                varied_dims.append("spend")
            else:
                fixed_dims.append("spend")

            d1 = a1["deliveries"][0] if a1["deliveries"] else {}
            d2 = a2["deliveries"][0] if a2["deliveries"] else {}

            if d1.get("scope_language") != d2.get("scope_language"):
                varied_dims.append(f"audience_language ({d1.get('scope_language')} vs {d2.get('scope_language')})")
            else:
                fixed_dims.append("audience_language")

            if d1.get("copy_language") != d2.get("copy_language"):
                varied_dims.append(f"copy_language ({d1.get('copy_language')} vs {d2.get('copy_language')})")
            else:
                fixed_dims.append("copy_language")

            if (d1.get("ad_copy") or "").strip() != (d2.get("ad_copy") or "").strip():
                varied_dims.append("ad_copy")
            else:
                fixed_dims.append("ad_copy")

            if (d1.get("cta") or "").strip() != (d2.get("cta") or "").strip():
                varied_dims.append(f"cta ({d1.get('cta')} vs {d2.get('cta')})")
            else:
                fixed_dims.append("cta")

            if d1.get("media_paths") != d2.get("media_paths"):
                if d1.get("has_media") != d2.get("has_media"):
                    varied_dims.append("media_attached_vs_text_only")
                else:
                    varied_dims.append("media_asset")
            else:
                fixed_dims.append("media_asset")

            # Count independent creative/delivery differences
            creative_changes = [v for v in varied_dims if not v.startswith("spend")]
            if confounders:
                isolation = "confounded_assignment"
            elif len(creative_changes) == 1:
                isolation = "single_dimension_diff_check_media_for_sub_elements"
            else:
                isolation = "multi_factor_full_ad_comparison"
        else:
            isolation = "multi_arm_or_incomplete"

        results.append({
            "comparison_id": comp_id,
            "arms": arm_summaries,
            "deterministic_diff": {
                "varied_dimensions": varied_dims,
                "fixed_dimensions": fixed_dims,
                "confounders": confounders,
                "causal_isolation": isolation,
            },
        })
    return results


def analyze_peer_references(store: DatasetStore, ev: CaseEvidence, rules: ParsedRequestRules) -> List[Dict[str, Any]]:
    """Analyze peer deliveries and deterministically evaluate benchmark comparability."""
    client_regions = {s.get("region") for s in ev.eligible_scopes if s.get("region")}
    client_countries = {s.get("country") for s in ev.eligible_scopes if s.get("country")}
    client_audiences = {s.get("audience") for s in ev.eligible_scopes if s.get("audience")}
    client_channels = {s.get("channel") for s in ev.eligible_scopes if s.get("channel")}

    peer_results: List[Dict[str, Any]] = []
    for pd in ev.peer_deliveries:
        d = pd["delivery"]
        sc = pd["scope"] or {}
        ad = pd["ad"] or {}
        did = d["delivery_id"]

        o_reps = ev.outcomes_by_delivery.get(did, [])
        s_reps = ev.secondaries_by_delivery.get(did, [])

        mismatches: List[str] = []
        if sc.get("country") and client_countries and sc.get("country") not in client_countries:
            mismatches.append(f"country mismatch (peer={sc.get('country')} vs client={sorted(client_countries)})")
        if sc.get("region") and client_regions and sc.get("region") not in client_regions:
            mismatches.append(f"region mismatch (peer={sc.get('region')} vs client={sorted(client_regions)})")
        if sc.get("audience") and client_audiences and sc.get("audience") not in client_audiences:
            mismatches.append(f"audience mismatch (peer='{sc.get('audience')}')")
        if sc.get("channel") and client_channels and sc.get("channel") not in client_channels:
            mismatches.append(f"channel mismatch (peer={sc.get('channel')} vs client={sorted(client_channels)})")

        peer_events = [o["event"] for o in o_reps if o["stage"] == "outcome"]
        if rules.success_event not in peer_events:
            mismatches.append(f"outcome event mismatch (peer={peer_events} vs client={rules.success_event})")

        peer_sec_metrics = [s["metric"] for s in s_reps]
        if rules.secondary_metric not in peer_sec_metrics:
            mismatches.append(f"secondary metric mismatch (peer={peer_sec_metrics} vs client={rules.secondary_metric})")

        peer_results.append({
            "delivery_id": did,
            "explicitly_referenced": pd["explicitly_referenced"],
            "ad_id": ad.get("ad_id"),
            "brand": ad.get("brand"),
            "ad_source": ad.get("ad_source"),
            "ad_copy": ad.get("ad_copy"),
            "cta": ad.get("cta"),
            "media_paths": ad.get("media_paths", []),
            "scope": sc,
            "delivery_date": d["delivery_date"],
            "spend_usd": d["spend_usd"],
            "impressions": d["impressions"],
            "clicks": d["clicks"],
            "outcome_reports": o_reps,
            "secondary_reports": s_reps,
            "benchmark_comparable": len(mismatches) == 0,
            "comparability_mismatches": mismatches,
        })
    return peer_results


def compute_test_feasibility(
    ev: CaseEvidence,
    unallocated_budget_usd: float,
) -> Optional[Dict[str, Any]]:
    """Deterministically parse test pricing & timeline parameters from question + active ad_limits."""
    q = ev.request.get("question", "")
    as_of_date = date.fromisoformat(ev.as_of)
    ref_year = as_of_date.year

    # Combine question + active ad_limits.reason texts (active limits only! NEVER future/superseded limits!)
    active_reasons = [
        (lim["limit_id"], lim.get("reason") or "")
        for lim in ev.active_ad_limit.values()
        if lim.get("reason")
    ]
    combined = q + "\n" + "\n".join(r for _, r in active_reasons)

    # 1. Per-arm media cost
    per_arm_cost: Optional[float] = None
    for pat in (
        r"(?:agreed\s+media\s+floor\s+is|media\s+is|requires\s+at\s+least|at|minimum\s+of|costs?)\s*\$(\d+(?:\.\d+)?)\s*(?:of\s+media\s+)?(?:for\s+each|per)\s+arm",
        r"\$(\d+(?:\.\d+)?)(?:-|\s+)per(?:-|\s+)arm",
        r"\$(\d+(?:\.\d+)?)\s+(?:of\s+media\s+)?(?:for\s+each|per)\s+arm",
    ):
        m = re.search(pat, combined, re.IGNORECASE)
        if m:
            per_arm_cost = float(m.group(1))
            break

    # 2. One-time setup / readout / production fee
    setup_fee = 0.0
    if re.search(r"no\s+setup\s+(?:charge|fee)", combined, re.IGNORECASE):
        setup_fee = 0.0
    else:
        for pat in (
            r"(?:setup|readout|one-time|production)\s+(?:setup\s+)?(?:fee|charge|cost)?\s*(?:is|of)?\s*\$(\d+(?:\.\d+)?)",
            r"\$(\d+(?:\.\d+)?)\s+(?:one-time|setup|readout)\s+(?:fee|charge|cost)?",
        ):
            m = re.search(pat, combined, re.IGNORECASE)
            if m:
                setup_fee = float(m.group(1))
                break

    # 3. Start date (from active ad_limits.reason)
    start_date: Optional[date] = None
    source_limit_ids: List[str] = []
    for lid, reason in active_reasons:
        m_sd = re.search(
            r"(?:test\s+slot\s+is|clearance\s+for\s+the\s+new\s+\w+\s+begins|starts?\s+on|begins\s+on|begins)\s+([A-Za-z]+\s+\d{1,2}(?:,?\s*\d{4})?|\d{4}-\d{2}-\d{2})",
            reason,
            re.IGNORECASE,
        )
        if m_sd:
            parsed = _parse_date_phrase(m_sd.group(1), ref_year)
            if parsed:
                start_date = parsed
                source_limit_ids.append(lid)
                break

    # 4. Required recipients/arm, available recipients/arm, daily rate/arm, review days
    req_per_arm: Optional[int] = None
    avail_per_arm: Optional[int] = None
    daily_per_arm: Optional[int] = None
    review_days: Optional[int] = None

    m_req = re.search(r"(?:must\s+book|takes|requires|needs)\s+(\d+)\s+(?:distinct|unique)\s+eligible", combined, re.IGNORECASE)
    if m_req:
        req_per_arm = int(m_req.group(1))
    m_avail = re.search(r"(\d+)\s+available\s+per\s+arm", combined, re.IGNORECASE)
    if m_avail:
        avail_per_arm = int(m_avail.group(1))
    m_daily = re.search(r"(?:(\d+)\s+assigned\s+per\s+arm\s+(?:per|each)\s+day|assign\s+(\d+)\s+per\s+arm\s+(?:per|each)\s+day)", combined, re.IGNORECASE)
    if m_daily:
        daily_per_arm = int(m_daily.group(1) or m_daily.group(2))
    m_rev = re.search(r"Allow\s+(\w+|\d+)\s+days?\s+after\s+delivery", combined, re.IGNORECASE)
    if m_rev:
        raw_r = m_rev.group(1).lower()
        review_days = int(raw_r) if raw_r.isdigit() else _WORD_TO_INT.get(raw_r)

    # 5. Target result deadline from question
    deadline_date: Optional[date] = None
    for pat in (
        r"(?:report|settle|results?)\s+by\s+([A-Za-z]+\s+\d{1,2}(?:,?\s*\d{4})?|\d{4}-\d{2}-\d{2})",
        r"([A-Za-z]+\s+\d{1,2}(?:,?\s*\d{4})?|\d{4}-\d{2}-\d{2})\s+(?:result|review)\s+deadline",
    ):
        m_dl = re.search(pat, q, re.IGNORECASE)
        if m_dl:
            parsed = _parse_date_phrase(m_dl.group(1), ref_year)
            if parsed:
                deadline_date = parsed
                break

    if per_arm_cost is None and start_date is None and deadline_date is None:
        return None

    out: Dict[str, Any] = {
        "source_limit_ids": source_limit_ids,
        "available_for_test_usd": round(unallocated_budget_usd, 2),
    }
    if per_arm_cost is not None:
        est_cost = round(2.0 * per_arm_cost + setup_fee, 2)
        out["per_arm_media_usd"] = per_arm_cost
        out["setup_fee_usd"] = setup_fee
        out["estimated_cost_usd"] = est_cost
        out["fits_budget"] = (unallocated_budget_usd + 1e-9) >= est_cost
        out["budget_surplus_or_shortfall_usd"] = round(unallocated_budget_usd - est_cost, 2)

    if start_date is not None and req_per_arm is not None and daily_per_arm is not None and review_days is not None:
        delivery_days = math.ceil(req_per_arm / daily_per_arm)
        result_date = start_date + timedelta(days=delivery_days + review_days)
        enough_audience = (avail_per_arm is None) or (req_per_arm <= avail_per_arm)
        out["start_date"] = start_date.isoformat()
        out["required_per_arm"] = req_per_arm
        out["available_per_arm"] = avail_per_arm
        out["daily_per_arm"] = daily_per_arm
        out["delivery_days"] = delivery_days
        out["review_days"] = review_days
        out["result_date"] = result_date.isoformat()
        out["enough_audience"] = enough_audience
        if deadline_date is not None:
            out["deadline_date"] = deadline_date.isoformat()
            out["fits_deadline"] = enough_audience and (result_date <= deadline_date)
    elif deadline_date is not None:
        out["deadline_date"] = deadline_date.isoformat()

    return out
