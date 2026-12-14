"""Deterministic evidence dossier & baseline citation builder for Phase 4."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from engine import (
    CaseEvidence,
    DatasetStore,
    allocate_budget,
    analyze_ab_tests,
    analyze_peer_references,
    compute_case_metrics,
    compute_test_feasibility,
)


def load_media_index(cache_path: Path) -> Dict[str, Any]:
    if not cache_path.exists():
        return {}
    data = json.loads(cache_path.read_text(encoding="utf-8"))
    return data.get("items", {})


def detect_case_requirements(
    ev: CaseEvidence,
    mres: Dict[str, Any],
    ab_analyses: List[Dict[str, Any]],
    peer_analyses: List[Dict[str, Any]],
    test_feasibility: Optional[Dict[str, Any]],
) -> Dict[str, bool]:
    """Deterministically detect which optional output sections this request calls for."""
    q = ev.request.get("question", "")
    ql = q.lower()

    has_completed_ab = len(ab_analyses) > 0
    has_explicit_peer = any(p["explicitly_referenced"] for p in peer_analyses) or ("peer" in ql)

    needs_proposed_test = any(
        kw in ql
        for kw in (
            "propose",
            "follow-up",
            "next test",
            "future test",
            "design a test",
            "draft a controlled test",
            "sketch the two-arm",
            "what a/b test",
            "a/b test",
            "experiment",
            "rerun",
            "what to test",
            "testable sentence",
            "price the test",
            "video experiment",
            "can buy the",
            "delivery-message test",
            "specify a follow-up",
            "specify any rerun",
            "opening-shot test",
            "creative test",
            "would putting",
            "should retailer availability",
            "would explaining",
            "should the draft-to-publish",
            "would a delivery promise",
        )
    ) or (test_feasibility is not None)

    needs_creative_rec = needs_proposed_test or any(
        kw in ql
        for kw in (
            "timestamp",
            "opening-shot",
            "opening shot",
            "opening edit",
            "single edit",
            "creative edit",
            "next edit",
            "new creative",
            "creative brief",
            "production brief",
            "live brief",
            "what to test",
            "propose",
            "testable sentence",
            "delivery-message test",
            "suggest one idea",
            "borrow that angle",
            "what must be displayed",
            "what visual cue",
            "what exactly should we keep visible",
            "decide what can go live",
            "creative recommendation",
            "follow-up",
            "larger product crop",
            "leading with compatibility",
            "earlier prompt",
            "model-check opening",
            "which still to use",
            "reconcile the served cut",
            "reconcile the signed placement note",
        )
    ) or bool(mres["rules"].creative_constraints)

    has_creative_trafficking_gate = (
        "placement approval requires" in ql
        or "decide what can go live today" in ql
        or "current placement handoff" in ql
        or "signed placement note" in ql
        or "latest inventory note" in ql
        or "reconcile the served cut" in ql
        or "reconcile the signed placement" in ql
        or "check what played in the placement" in ql
        or "match the delivered opening" in ql
        or "match the current handoff" in ql
        or "check the video playback window" in ql
        or "inspect the served playback windows" in ql
        or any(
            any(
                k in (cc.get("reason") or "").lower()
                for k in (
                    "signed trafficking handoff",
                    "placement approval requires",
                    "cleared only for",
                    "requires a visible",
                    "requires a legible",
                    "must show",
                    "signed off only",
                    "slot needs",
                    "maximum 4-second",
                )
            )
            for cc in mres["rules"].creative_constraints
        )
    )

    return {
        "has_completed_ab": has_completed_ab,
        "has_explicit_peer": has_explicit_peer,
        "needs_creative_rec": needs_creative_rec,
        "needs_proposed_test": needs_proposed_test,
        "has_creative_trafficking_gate": has_creative_trafficking_gate,
    }


def _compact_media_summary(
    ad: Dict[str, Any],
    media_index: Dict[str, Any],
    video_segments: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Return a concise, token-efficient summary of an ad's copy + indexed visual/audio details."""
    out: Dict[str, Any] = {
        "ad_id": ad.get("ad_id"),
        "brand": ad.get("brand"),
        "ad_source": ad.get("ad_source"),
        "ad_copy": ad.get("ad_copy"),
        "cta": ad.get("cta"),
        "media_assets": [],
    }
    seg_bounds = [
        (s["segment_start_ms"], s["segment_end_ms"])
        for s in (video_segments or [])
    ]

    for mp in ad.get("media_paths", []):
        entry = media_index.get(mp)
        if not entry:
            out["media_assets"].append({"media_path": mp, "status": "not_indexed"})
            continue
        if entry.get("media_type") == "image":
            out["media_assets"].append({
                "media_path": mp,
                "type": "image",
                "analysis": entry.get("analysis"),
            })
        else:
            # Video: include duration, transcript, and key timeline frames (prioritizing measured segment windows!)
            measured = entry.get("measured_segment_windows", [])
            timeline = entry.get("timeline", [])
            if seg_bounds:
                matched_wins = [
                    w for w in measured
                    if (w["segment_start_ms"], w["segment_end_ms"]) in seg_bounds
                ]
            else:
                matched_wins = measured[:6]

            compact_tl = [
                {
                    "ts": f["timestamp"],
                    "scene": f.get("scene", ""),
                    "text": f.get("on_screen_text", ""),
                    "demo": f.get("is_product_or_ui_demo", False),
                }
                for f in timeline[:16]
            ]
            out["media_assets"].append({
                "media_path": mp,
                "type": "video",
                "duration_sec": entry.get("duration_sec"),
                "audio_language": entry.get("audio_language"),
                "transcript": (entry.get("full_transcript") or "")[:600],
                "measured_windows": [
                    {
                        "window": w["window_label"],
                        "spoken": w.get("spoken_audio", ""),
                        "frames": [
                            {"ts": f["timestamp"], "scene": f.get("scene", ""), "text": f.get("on_screen_text", "")}
                            for f in w.get("visual_frames", [])[:4]
                        ],
                    }
                    for w in matched_wins
                ],
                "timeline": compact_tl,
            })
    return out


def build_deterministic_evidence_refs(
    ev: CaseEvidence,
    mres: Dict[str, Any],
    ares: Dict[str, Any],
    ab_analyses: List[Dict[str, Any]],
    peer_analyses: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Build exact, verified baseline evidence_refs_json matching sample_output.csv style."""
    refs: List[Dict[str, str]] = []
    seen: set = set()

    def add(source_id: str, detail: str) -> None:
        if not source_id or source_id not in ev.valid_source_ids:
            return
        if source_id in seen:
            return
        seen.add(source_id)
        refs.append({"source_id": source_id, "detail": detail})

    req = ev.request
    add(
        ev.case_id,
        f"Request for {ev.campaign_id} as of {ev.as_of}: budget ${req['budget_usd']}, objective {req['objective']}, "
        f"secondary limit {req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%.",
    )

    # Scopes (eligible + ineligible)
    for sc in ev.scopes:
        sid = sc["scope_id"]
        if sc["eligible"] == 1:
            add(
                sid,
                f"Eligible scope ({sc.get('region') or sc.get('country')}, {sc.get('audience')}, {sc.get('channel')}, "
                f"lang={sc.get('language')}), max_spend_usd={sc.get('max_spend_usd')}.",
            )
        else:
            add(
                sid,
                f"Ineligible scope ({sc.get('region') or sc.get('country')}, {sc.get('audience')}, {sc.get('channel')}); excluded from rollout.",
            )

    # Placements: deliveries, outcomes, secondaries, active ad limits, video segments
    for p in mres["placements"]:
        sid = p["scope_id"]
        aid = p["ad_id"]
        dm = p["decision_metric"]
        if not p["scope_eligible"]:
            # Cite ineligible deliveries briefly if present
            for did in p["delivery_ids"]:
                add(did, f"Delivery of {aid} in ineligible scope {sid} (spend ${p['spend_usd']}); not eligible for rollout.")
            continue

        for did in p["delivery_ids"]:
            add(did, f"Delivery of {aid} in eligible scope {sid}: spend ${p['spend_usd']}, {p['impressions']} impressions, {p['clicks']} clicks.")

        for o in p["outcome_reports"]:
            if o["count"] is not None:
                add(o["report_id"], f"{aid} in {sid} logged {o['count']} {o['event']} (reported {o['reported_on']}).")
            else:
                add(o["report_id"], f"{aid} in {sid} {o['event']} pending (settles {o.get('settles_on')}).")

        for s in p["secondary_reports"]:
            if s["numerator"] is not None:
                pct = round(100.0 * s["numerator"] / s["denominator"], 2) if s["denominator"] else None
                add(
                    s["report_id"],
                    f"{aid} in {sid} {s['metric']}: {s['numerator']}/{s['denominator']} ({pct}%, reported {s['reported_on']}).",
                )
            else:
                add(
                    s["report_id"],
                    f"{aid} in {sid} {s['metric']} pending at {ev.as_of} (settles {s.get('settles_on')}).",
                )

        lim = p.get("active_limit")
        if lim:
            add(
                lim["limit_id"],
                f"Active ad limit for {aid} in {sid} (effective {lim['effective_on']}): max_spend_usd={lim['max_spend_usd']}, "
                f"remaining_capacity={lim['remaining_capacity']}. {lim['reason']}",
            )

        for seg in p["video_segments"]:
            s_sec = seg["start_sec"]
            e_sec = seg["end_sec"]
            add(
                seg["segment_report_id"],
                f"{aid} video segment {s_sec}s–{e_sec}s: {seg['playbacks_at_start']} starts, "
                f"{seg['playbacks_at_end']} ends, {seg['cta_clicks']} CTA clicks ({seg['cta_clicks_per_100_starts']}/100 starts).",
            )

    # Completed A/B tests
    for ab in ab_analyses:
        comp_id = ab["comparison_id"]
        arm_bits = []
        for a in ab["arms"]:
            arm_bits.append(
                f"{a['arm_id']} ({','.join(a['ad_ids'])}): spend ${a['pooled_spend_usd']}, "
                f"outcomes={a['pooled_qualifying_outcomes']}, primary={a['pooled_primary_value']}, "
                f"secondary={a['pooled_secondary_rate_pct']}%"
            )
            for d in a["deliveries"]:
                if d["delivery_id"] not in seen:
                    add(d["delivery_id"], f"{comp_id} {a['arm_id']} delivery of {d['ad_id']} in {d['scope_id']} (eligible={d['scope_eligible']}).")
                if d.get("outcome_report_id") and d["outcome_report_id"] not in seen:
                    add(d["outcome_report_id"], f"{comp_id} {a['arm_id']} outcome count={d['qualifying_outcomes']}.")
                if d.get("secondary_report_id") and d["secondary_report_id"] not in seen:
                    add(d["secondary_report_id"], f"{comp_id} {a['arm_id']} secondary={d['secondary_numerator']}/{d['secondary_denominator']}.")
        add(comp_id, f"Completed A/B test ({ab['deterministic_diff']['causal_isolation']}): " + "; ".join(arm_bits))

    # Referenced peer deliveries
    for pd in peer_analyses:
        if pd["explicitly_referenced"] or "peer" in ev.request.get("question", "").lower():
            add(
                pd["delivery_id"],
                f"Peer delivery ({pd['brand']} {pd['ad_id']}, {pd['delivery_date']}): spend ${pd['spend_usd']}; "
                f"comparable={pd['benchmark_comparable']} ({'; '.join(pd['comparability_mismatches'][:3])}).",
            )
            if pd.get("ad_id"):
                add(pd["ad_id"], f"Peer creative ({pd['brand']}): CTA='{pd.get('cta')}', copy='{(pd.get('ad_copy') or '')[:100]}'.")
            for o in pd.get("outcome_reports", []):
                add(o["report_id"], f"Peer outcome ({o['event']}): count={o['count']}, def={o.get('measurement_definition')}.")

    # Funded ads
    for alloc in ares["allocations"]:
        aid = alloc["ad_variant_id"]
        ad = ev.ads_by_id.get(aid)
        if ad:
            add(aid, f"Funded client ad ({ad['brand']}): CTA='{ad.get('cta')}', copy='{(ad.get('ad_copy') or '')[:100]}'.")

    return refs


def build_case_dossier(
    store: DatasetStore,
    case_id: str,
    media_index: Dict[str, Any],
) -> Dict[str, Any]:
    """Run all Phase 2 deterministic engines and assemble the compact LLM dossier."""
    ev = store.load_case_evidence(case_id)
    mres = compute_case_metrics(ev)
    ares = allocate_budget(ev, mres)
    ab_analyses = analyze_ab_tests(store, ev, mres["rules"])
    peer_analyses = analyze_peer_references(store, ev, mres["rules"])
    test_feas = compute_test_feasibility(ev, float(ares["unallocated_budget_usd"]))
    flags = detect_case_requirements(ev, mres, ab_analyses, peer_analyses, test_feas)
    base_refs = build_deterministic_evidence_refs(ev, mres, ares, ab_analyses, peer_analyses)

    # Assemble creative/media summaries ONLY for ads relevant to this case
    include_media = (
        flags["needs_creative_rec"]
        or flags["has_completed_ab"]
        or flags["has_explicit_peer"]
        or flags["has_creative_trafficking_gate"]
    )
    ad_media_summaries: List[Dict[str, Any]] = []
    if include_media:
        seen_ads: set = set()
        for p in mres["placements"]:
            if not p["scope_eligible"]:
                continue
            aid = p["ad_id"]
            if aid in seen_ads:
                continue
            seen_ads.add(aid)
            ad = ev.ads_by_id.get(aid)
            if ad:
                ad_media_summaries.append(_compact_media_summary(ad, media_index, p["video_segments"]))
        for pd in peer_analyses:
            if pd["explicitly_referenced"] or flags["has_explicit_peer"]:
                aid = pd.get("ad_id")
                if aid and aid not in seen_ads and aid in ev.ads_by_id:
                    seen_ads.add(aid)
                    ad_media_summaries.append(_compact_media_summary(ev.ads_by_id[aid], media_index))

    # Build concise LLM prompt context dict
    eligible_placements_compact = []
    for p in mres["placements"]:
        if not p["scope_eligible"]:
            continue
        lim = p.get("active_limit")
        eligible_placements_compact.append({
            "scope_id": p["scope_id"],
            "ad_id": p["ad_id"],
            "delivery_ids": p["delivery_ids"],
            "spend_usd": p["spend_usd"],
            "qualifying_outcomes": p["qualifying_outcomes"],
            "primary": p["decision_metric"]["primary"],
            "secondary": p["decision_metric"]["secondary"],
            "projection": p["decision_metric"].get("projection"),
            "scope_cap_usd": p["scope_cap_usd"],
            "ad_cap_usd": p["ad_cap_usd"],
            "active_limit_id": lim["limit_id"] if lim else None,
            "active_limit_reason": lim["reason"] if lim else None,
            "fundable": p["fundable"],
            "ineligible_reasons": p["ineligible_reasons"],
            "secondary_settles_on": p["secondary_settles_on"],
            "outcome_settles_on": p["outcome_settles_on"],
            "video_segments": [
                {
                    "segment_report_id": s["segment_report_id"],
                    "window": f"{s['start_sec']}s–{s['end_sec']}s",
                    "starts": s["playbacks_at_start"],
                    "ends": s["playbacks_at_end"],
                    "cta_clicks": s["cta_clicks"],
                    "cta_per_100": s["cta_clicks_per_100_starts"],
                }
                for s in p["video_segments"]
            ],
        })

    ineligible_summary = [
        {
            "scope_id": p["scope_id"],
            "region": next((s.get("region") for s in ev.ineligible_scopes if s["scope_id"] == p["scope_id"]), None),
            "audience": next((s.get("audience") for s in ev.ineligible_scopes if s["scope_id"] == p["scope_id"]), None),
            "ad_id": p["ad_id"],
            "delivery_ids": p["delivery_ids"],
            "qualifying_outcomes": p["qualifying_outcomes"],
        }
        for p in mres["ineligible_placements"]
    ]

    llm_context = {
        "case_id": case_id,
        "campaign_id": ev.campaign_id,
        "as_of": ev.as_of,
        "decision_deadline": ev.request.get("decision_deadline"),
        "budget_usd": mres["rules"].budget_usd,
        "objective": mres["rules"].objective,
        "success_event": mres["rules"].success_event,
        "secondary_rule": f"{mres['rules'].secondary_metric} {mres['rules'].secondary_operator} {mres['rules'].secondary_limit_pct}%",
        "question": ev.request.get("question"),
        "brief_excerpt": ev.brief_text[:650],
        "eligible_scopes": [
            {
                "scope_id": s["scope_id"],
                "region": s.get("region"),
                "country": s.get("country"),
                "audience": s.get("audience"),
                "channel": s.get("channel"),
                "language": s.get("language"),
                "max_spend_usd": s.get("max_spend_usd"),
            }
            for s in ev.eligible_scopes
        ],
        "eligible_placements": eligible_placements_compact,
        "ineligible_placements": ineligible_summary[:6],
        "deterministic_allocations": ares["allocations"],
        "deterministic_unallocated_budget_usd": ares["unallocated_budget_usd"],
        "allocation_mode": ares["mode"],
        "bundle_evaluations": ares.get("bundle_evaluations"),
        "completed_ab_tests": ab_analyses,
        "peer_references": [p for p in peer_analyses if p["explicitly_referenced"] or flags["has_explicit_peer"]],
        "test_feasibility": test_feas,
        "uncertainty_audit": mres["rules"].uncertainty_audit,
        "creative_constraints": mres["rules"].creative_constraints,
        "ad_creatives_and_media": ad_media_summaries,
    }

    return {
        "evidence": ev,
        "metrics_result": mres,
        "allocation_result": ares,
        "ab_analyses": ab_analyses,
        "peer_analyses": peer_analyses,
        "test_feasibility": test_feas,
        "flags": flags,
        "base_evidence_refs": base_refs,
        "llm_context": llm_context,
    }
