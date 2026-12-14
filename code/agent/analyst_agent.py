"""Hybrid Deterministic + Local Ollama Analyst Agent with Self-Repair & Trace Persistence."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from engine import (
    DatasetStore,
    allocate_budget,
    compute_test_feasibility,
)
from telemetry import log_usage
from .evidence_builder import build_case_dossier
from .validator import validate_plan

CODE_DIR = Path(__file__).resolve().parents[1]
TRACES_DIR = CODE_DIR / "traces" / "cases"


def _extract_json(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {"raw": obj}
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else {"raw": obj}
            except json.JSONDecodeError:
                pass
    return {"raw_text": text}


class LocalOllamaClient:
    """Zero-cost local Ollama chat client."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        provider: Optional[str] = None,
    ):
        self.provider = (provider or os.getenv("LLM_PROVIDER") or "ollama").lower()
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
        self.model = model or os.getenv("OLLAMA_TEXT_MODEL") or "qwen3.5:4b"

    def chat_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        stage: str,
        case_id: str,
        num_predict: int = 550,
        num_ctx: int = 4096,
        timeout: int = 180,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        url = f"{self.base_url}/api/chat"
        payload: Dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "keep_alive": "20m",
            "think": False,
            "format": "json",
            "options": {
                "num_ctx": num_ctx,
                "temperature": 0.1,
                "num_predict": num_predict,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        t0 = time.time()
        resp = requests.post(url, json=payload, timeout=timeout)
        if resp.status_code == 400 and "think" in resp.text.lower():
            payload.pop("think", None)
            resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        elapsed = time.time() - t0
        data = resp.json()

        in_tok = int(data.get("prompt_eval_count") or 0)
        out_tok = int(data.get("eval_count") or 0)
        content = (data.get("message") or {}).get("content", "")

        log_usage(
            provider=self.provider,
            model=self.model,
            stage=stage,
            case_id=case_id,
            input_tokens=in_tok,
            output_tokens=out_tok,
            calls=1,
            duration_sec=elapsed,
        )
        parsed = _extract_json(content)
        meta = {
            "provider": self.provider,
            "model": self.model,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "duration_sec": round(elapsed, 2),
        }
        return parsed, meta


def _format_compact_briefing(dossier: Dict[str, Any]) -> str:
    """Ultra-dense ~350-token briefing for standard numerical allocation cases."""
    ctx = dossier["llm_context"]
    lines = [
        f"CASE {ctx['case_id']} ({ctx['campaign_id']}) | as_of={ctx['as_of']} | deadline={ctx['decision_deadline']} | budget=${ctx['budget_usd']}",
        f"OBJECTIVE: {ctx['objective']} | SECONDARY: {ctx['secondary_rule']}",
        f"QUESTION: {ctx['question']}",
        "\nELIGIBLE SCOPES:",
    ]
    for sc in ctx["eligible_scopes"]:
        lines.append(f"- {sc['scope_id']} ({sc['region'] or sc['country']}, {sc['audience']}, cap=${sc['max_spend_usd']})")

    lines.append("\nELIGIBLE PLACEMENTS (VERIFIED):")
    for p in ctx["eligible_placements"]:
        pr = p["primary"]
        se = p["secondary"]
        cap_s = f"ad_cap=${p['ad_cap_usd']}" if p["ad_cap_usd"] is not None else "no_ad_cap"
        lim_note = f" | limit_note={p['active_limit_reason'][:90]}" if p["active_limit_reason"] else ""
        settle_note = f" | settles={p['secondary_settles_on']}" if p["secondary_settles_on"] else ""
        proj_note = f" | proj={p['projection']}" if p.get("projection") else ""
        sec_frac = f"{se.get('numerator')}/{se.get('denominator')}" if se.get("numerator") is not None else se["status"]
        lines.append(
            f"- {p['scope_id']}/{p['ad_id']}: spend=${p['spend_usd']}, out={p['qualifying_outcomes']}, "
            f"{pr['name']}={pr['value']}({pr['status']}), sec={se['value']}%({sec_frac}, pass={se['meets_limit']}), "
            f"{cap_s}, fundable={p['fundable']}{settle_note}{proj_note}{lim_note}"
        )

    if ctx["ineligible_placements"]:
        lines.append("\nINELIGIBLE SCOPES (EXCLUDED):")
        for ip in ctx["ineligible_placements"][:4]:
            lines.append(f"- {ip['scope_id']} ({ip['region']}, {ip['audience']}): {ip['ad_id']} out={ip['qualifying_outcomes']}")

    if ctx.get("bundle_evaluations"):
        lines.append("\nBUNDLE OPTIONS:")
        for b in ctx["bundle_evaluations"]:
            lines.append(
                f"- {b['options']}: spend=${b['total_spend_usd']}, out={b['total_outcomes']}, "
                f"sec={b['secondary_numerator']}/{b['secondary_denominator']} ({b['secondary_rate_pct']}%), feasible={b['feasible']}"
            )

    if ctx.get("uncertainty_audit"):
        lines.append(f"\nUNCERTAINTY AUDIT: {json.dumps(ctx['uncertainty_audit'], ensure_ascii=False)}")

    alloc_str = ", ".join(
        f"{a['scope']['scope_id']}/{a['ad_variant_id']}=${a['allocation_usd']}"
        for a in ctx["deterministic_allocations"]
    ) or "NONE"
    lines.append(
        f"\nVERIFIED ALLOCATION ({ctx['allocation_mode']}): {alloc_str} | unallocated=${ctx['deterministic_unallocated_budget_usd']}"
    )
    return "\n".join(lines)


def _format_full_briefing(dossier: Dict[str, Any]) -> str:
    """Dense ~800-1400-token multimodal/A/B briefing with exact creative & video segment details."""
    lines = [_format_compact_briefing(dossier)]
    ctx = dossier["llm_context"]

    # Video segment metrics (for placements that have them)
    seg_lines = []
    for p in ctx["eligible_placements"]:
        for seg in p.get("video_segments", []):
            seg_lines.append(
                f"- {seg['segment_report_id']} ({p['scope_id']}/{p['ad_id']}): {seg['window']} | "
                f"starts={seg['starts']}, ends={seg['ends']}, cta={seg['cta_clicks']} ({seg['cta_per_100']}/100)"
            )
    if seg_lines:
        lines.append("\nVIDEO SEGMENT METRICS:")
        lines.extend(seg_lines[:16])

    # Completed A/B tests (with explicit PASS/FAIL guardrail labels and paired ad media subjects)
    media_by_ad = {ad["ad_id"]: ad for ad in (ctx.get("ad_creatives_and_media") or [])}
    if ctx["completed_ab_tests"]:
        lines.append("\nCOMPLETED A/B TESTS (EXACT VERIFIED COUNTS — DO NOT SWAP ARMS OR FLIP PASS/FAIL):")
        for ab in ctx["completed_ab_tests"]:
            d = ab["deterministic_diff"]
            lines.append(
                f"- {ab['comparison_id']} | isolation={d['causal_isolation']} | varied={d['varied_dimensions']} | "
                f"fixed={d['fixed_dimensions']} | confounders={d['confounders']}"
            )
            for a in ab["arms"]:
                pass_lbl = (
                    "PASS" if a["pooled_secondary_meets_limit"] is True
                    else ("FAIL (DO NOT FUND)" if a["pooled_secondary_meets_limit"] is False else "PENDING")
                )
                leak = f" | LEAK={a['ineligible_delivery_ids']} elig_only={a['eligible_only_summary']}" if a["has_ineligible_leakage"] else ""
                subj_bits = []
                for aid_x in a["ad_ids"]:
                    ad_m = media_by_ad.get(aid_x)
                    if ad_m and ad_m.get("media_assets"):
                        m0 = ad_m["media_assets"][0]
                        if m0.get("type") == "image":
                            subj_bits.append(f"{aid_x} image={str((m0.get('analysis') or {}).get('subjects', ''))[:90]}")
                        elif m0.get("type") == "video":
                            subj_bits.append(f"{aid_x} video={m0.get('media_path')}")
                subj_str = (" | " + "; ".join(subj_bits)) if subj_bits else ""
                lines.append(
                    f"  * {a['arm_id']} -> {a['ad_ids']} (dels={a['delivery_ids']}): spend=${a['pooled_spend_usd']}, "
                    f"outcomes={a['pooled_qualifying_outcomes']}, {ctx['objective']}={a['pooled_primary_value']}, "
                    f"secondary={a['pooled_secondary_rate_pct']}% ({a['pooled_secondary_numerator']}/{a['pooled_secondary_denominator']}) -> {pass_lbl}{leak}{subj_str}"
                )

    # Test feasibility in crystal-clear plain English
    if ctx.get("test_feasibility"):
        tf = ctx["test_feasibility"]
        tf_parts = [f"Available budget after rollout: ${tf.get('available_for_test_usd')}"]
        if "estimated_cost_usd" in tf:
            diff = tf.get("budget_surplus_or_shortfall_usd", 0)
            sign_lbl = f"surplus +${diff}" if diff >= 0 else f"shortfall -${abs(diff)}"
            tf_parts.append(
                f"Test cost: ${tf['estimated_cost_usd']} (2 x ${tf['per_arm_media_usd']} + ${tf['setup_fee_usd']} fee) -> "
                f"fits_budget={tf['fits_budget']} ({sign_lbl})"
            )
        if "result_date" in tf:
            tf_parts.append(
                f"Timeline: starts {tf['start_date']}, {tf['delivery_days']} delivery day(s) + {tf['review_days']} review day(s) "
                f"-> result_date={tf['result_date']} vs deadline={tf.get('deadline_date')} -> fits_deadline={tf.get('fits_deadline')}"
            )
        lines.append("\nTEST FEASIBILITY (VERIFIED): " + " | ".join(tf_parts))

    # Creative trafficking / placement constraints
    if ctx.get("creative_constraints"):
        lines.append("\nACTIVE PLACEMENT / TRAFFICKING CONSTRAINTS:")
        for cc in ctx["creative_constraints"][:4]:
            lines.append(f"- {cc['limit_id']} ({cc['scope_id']}/{cc['ad_id']}, cap=${cc['max_spend_usd']}): {cc['reason']}")

    # Peer references
    if ctx.get("peer_references"):
        lines.append("\nPEER REFERENCES:")
        for pd in ctx["peer_references"][:3]:
            outs = [(o["event"], o["count"], o.get("measurement_definition")) for o in pd["outcome_reports"]]
            lines.append(
                f"- {pd['delivery_id']} ({pd['brand']} {pd['ad_id']}): comparable={pd['benchmark_comparable']} "
                f"mismatches={pd['comparability_mismatches']} | copy='{pd['ad_copy']}' | CTA='{pd['cta']}' | outs={outs}"
            )

    # Indexed creatives & media (ONLY for relevant ads, compact!)
    if ctx.get("ad_creatives_and_media"):
        lines.append("\nAD COPY & INDEXED MEDIA:")
        for ad in ctx["ad_creatives_and_media"][:6]:
            lines.append(f"- {ad['ad_id']} ({ad['brand']}, {ad['ad_source']}): CTA='{ad['cta']}' | copy='{ad['ad_copy']}'")
            for m in ad.get("media_assets", [])[:3]:
                if m.get("type") == "image":
                    an = m.get("analysis") or {}
                    lines.append(
                        f"  [IMG {m['media_path']}] subj={an.get('subjects')} | ocr={an.get('on_image_text_verbatim')} | "
                        f"layout={an.get('layout_and_crop_notes') or an.get('visual_style_and_layout')} | details={an.get('notable_details')}"
                    )
                elif m.get("type") == "video":
                    lines.append(f"  [VID {m['media_path']} {m.get('duration_sec')}s] transcript='{(m.get('transcript') or '')[:220]}'")
                    if m.get("measured_windows"):
                        for w in m["measured_windows"][:6]:
                            f_txt = "; ".join(f"{f['ts']}:{f['scene']} (txt:'{f['text']}')" for f in w["frames"][:2])
                            lines.append(f"    win {w['window']}: {f_txt}")
                    else:
                        f_txt = "; ".join(f"{f['ts']}:{f['scene']} (txt:'{f['text']}')" for f in m.get("timeline", [])[:8])
                        lines.append(f"    scenes: {f_txt}")

    return "\n".join(lines)


def _build_deterministic_fallback_comparisons(
    ab_analyses: List[Dict[str, Any]],
    test_feas: Optional[Dict[str, Any]],
    needs_proposed: bool,
    rules_secondary: str,
    objective: str,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for ab in ab_analyses:
        arm_ids = [a["arm_id"] for a in ab["arms"]]
        diff = ab["deterministic_diff"]
        varied = diff["varied_dimensions"] or ["creative variant"]
        fixed = diff["fixed_dimensions"] or ["audience", "placement"]
        parts = []
        for a in ab["arms"]:
            parts.append(
                f"{a['arm_id']} ({','.join(a['ad_ids'])}): spend ${a['pooled_spend_usd']}, "
                f"outcomes={a['pooled_qualifying_outcomes']}, {objective}={a['pooled_primary_value']}, "
                f"secondary={a['pooled_secondary_rate_pct']}% (meets={a['pooled_secondary_meets_limit']})"
            )
            if a.get("has_ineligible_leakage") and a.get("eligible_only_summary"):
                es = a["eligible_only_summary"]
                parts.append(
                    f"[ineligible leakage in {a['ineligible_delivery_ids']}; eligible-only: spend ${es['spend_usd']}, "
                    f"outcomes={es['qualifying_outcomes']}, CPO={es['cost_per_outcome_usd']}]"
                )
        isolation_note = (
            "Assignment was confounded by ineligible scope leakage."
            if diff["causal_isolation"] == "confounded_assignment"
            else (
                "Multiple elements varied, so results compare full ads rather than isolating one element."
                if diff["causal_isolation"] == "multi_factor_full_ad_comparison"
                else "Single dimension varied with other delivery factors held fixed."
            )
        )
        out.append({
            "status": "analyzed",
            "comparison_id": ab["comparison_id"],
            "arms": arm_ids,
            "varied": varied,
            "held_fixed": fixed,
            "finding": "; ".join(parts) + ". " + isolation_note,
        })

    if needs_proposed:
        prop: Dict[str, Any] = {
            "status": "proposed",
            "comparison_id": None,
            "arms": ["Current rollout creative", "Single-edit test creative"],
            "varied": ["single targeted creative change"],
            "held_fixed": ["eligible audience", "placement", "offer", "CTA", "spend per arm"],
            "decision_rule": f"Switch only if the variant improves {objective} and keeps {rules_secondary} after both arms settle.",
        }
        if test_feas:
            if "estimated_cost_usd" in test_feas:
                prop["estimated_cost_usd"] = test_feas["estimated_cost_usd"]
                prop["available_for_test_usd"] = test_feas["available_for_test_usd"]
                prop["fits_budget"] = test_feas["fits_budget"]
            if "fits_deadline" in test_feas:
                prop["fits_deadline"] = test_feas["fits_deadline"]
        out.append(prop)
    return out


def _sanitize_creative_recs(
    raw_recs: Any,
    ev: Any,
    needs_creative: bool,
) -> List[Dict[str, Any]]:
    if not needs_creative or not isinstance(raw_recs, list):
        return []
    cleaned: List[Dict[str, Any]] = []
    for item in raw_recs:
        if not isinstance(item, dict):
            continue
        element = str(item.get("element") or "").strip()
        proposed = str(item.get("proposed_change") or "").strip()
        if not element or not proposed:
            continue
        aid = item.get("ad_variant_id")
        if aid is not None and aid not in ev.ads_by_id:
            aid = None
        rec: Dict[str, Any] = {
            "ad_variant_id": aid,
            "element": element,
            "proposed_change": proposed,
        }
        if item.get("reference"):
            rec["reference"] = str(item["reference"]).strip()
        if item.get("reason"):
            rec["reason"] = str(item["reason"]).strip()
        sid = item.get("source_id")
        if sid and sid in ev.valid_source_ids:
            rec["source_id"] = sid
        cleaned.append(rec)
    return cleaned


def _sanitize_comparisons(
    raw_comps: Any,
    ev: Any,
    ab_analyses: List[Dict[str, Any]],
    test_feas: Optional[Dict[str, Any]],
    needs_proposed: bool,
    rules_secondary: str,
    objective: str,
) -> List[Dict[str, Any]]:
    fallback = _build_deterministic_fallback_comparisons(
        ab_analyses, test_feas, needs_proposed, rules_secondary, objective
    )
    if not isinstance(raw_comps, list) or not raw_comps:
        return fallback

    cleaned: List[Dict[str, Any]] = []
    seen_analyzed: set = set()
    has_proposed = False

    def _str_list(v: Any, default: List[str]) -> List[str]:
        if isinstance(v, list):
            res = [str(x).strip() for x in v if isinstance(x, (str, int, float)) and str(x).strip()]
            return res if res else default
        if isinstance(v, str) and v.strip():
            return [v.strip()]
        return default

    for item in raw_comps:
        if not isinstance(item, dict):
            continue
        st = str(item.get("status") or "").strip().lower()
        if st == "analyzed":
            cid = item.get("comparison_id")
            if not cid or cid not in ev.ab_tests_by_id:
                continue
            ab_match = next((a for a in ab_analyses if a["comparison_id"] == cid), None)
            default_arms = [a["arm_id"] for a in ab_match["arms"]] if ab_match else ["arm_01", "arm_02"]
            finding = str(item.get("finding") or "").strip()
            fb = next((x for x in fallback if x.get("comparison_id") == cid), None)
            # Prepend verified deterministic arm counts so numbers and PASS/FAIL can never be flipped
            if fb:
                det_prefix = fb["finding"]
                if not finding:
                    finding = det_prefix
                elif finding[:40] != det_prefix[:40]:
                    finding = f"{det_prefix} Summary: {finding}"
            elif not finding:
                finding = "Completed A/B comparison analyzed."
            cleaned.append({
                "status": "analyzed",
                "comparison_id": cid,
                "arms": default_arms,
                "varied": _str_list(item.get("varied"), ab_match["deterministic_diff"]["varied_dimensions"] if ab_match else ["creative"]),
                "held_fixed": _str_list(item.get("held_fixed"), ab_match["deterministic_diff"]["fixed_dimensions"] if ab_match else ["audience", "placement"]),
                "finding": finding,
            })
            seen_analyzed.add(cid)
        elif st == "proposed" and needs_proposed:
            has_proposed = True
            rule = str(item.get("decision_rule") or "").strip()
            if not rule:
                rule = f"Switch only if the variant improves {objective} and keeps {rules_secondary} after both arms settle."
            entry: Dict[str, Any] = {
                "status": "proposed",
                "comparison_id": None,
                "arms": _str_list(item.get("arms"), ["Current creative", "Edited creative"]),
                "varied": _str_list(item.get("varied"), ["single creative element"]),
                "held_fixed": _str_list(item.get("held_fixed"), ["audience", "placement", "offer", "CTA"]),
                "decision_rule": rule,
            }
            if test_feas:
                if "estimated_cost_usd" in test_feas:
                    entry["estimated_cost_usd"] = test_feas["estimated_cost_usd"]
                    entry["available_for_test_usd"] = test_feas["available_for_test_usd"]
                    entry["fits_budget"] = test_feas["fits_budget"]
                if "fits_deadline" in test_feas:
                    entry["fits_deadline"] = test_feas["fits_deadline"]
            cleaned.append(entry)

    for fb in fallback:
        if fb["status"] == "analyzed" and fb["comparison_id"] not in seen_analyzed:
            cleaned.insert(0, fb)
        if fb["status"] == "proposed" and needs_proposed and not has_proposed:
            cleaned.append(fb)

    return cleaned


def _build_deterministic_rationale(dossier: Dict[str, Any], ares: Dict[str, Any]) -> str:
    ev = dossier["evidence"]
    rules = dossier["metrics_result"]["rules"]
    allocs = ares["allocations"]
    unalloc = ares["unallocated_budget_usd"]
    if allocs:
        parts = [f"${a['allocation_usd']} to {a['ad_variant_id']} in {a['scope']['scope_id']}" for a in allocs]
        return (
            f"Allocated {', '.join(parts)} (${unalloc} unallocated of ${rules.budget_usd}) as of {ev.as_of}, "
            f"optimizing {rules.objective} while respecting {rules.secondary_metric} {rules.secondary_operator} "
            f"{rules.secondary_limit_pct}%, scope eligibility, and active spend caps."
        )
    return (
        f"Left all ${unalloc} unallocated as of {ev.as_of} because no eligible placement had confirmed passing "
        f"{rules.secondary_metric} ({rules.secondary_operator} {rules.secondary_limit_pct}%) and available cap."
    )


def _ground_rationale(llm_rationale: str, dossier: Dict[str, Any], ares: Dict[str, Any]) -> str:
    """Combine LLM reasoning with a concise verified accounting summary so numbers never drift."""
    base = " ".join((llm_rationale or "").splitlines()).strip()
    rules = dossier["metrics_result"]["rules"]
    allocs = ares["allocations"]
    unalloc = ares["unallocated_budget_usd"]
    if allocs:
        alloc_bits = ", ".join(f"${a['allocation_usd']} to {a['ad_variant_id']} ({a['scope']['scope_id']})" for a in allocs)
        acct = f"Verified booking: {alloc_bits}; ${unalloc} unallocated of ${rules.budget_usd:g}."
    else:
        acct = f"Verified booking: $0 allocated; ${unalloc} unallocated of ${rules.budget_usd:g}."
    if not base:
        return _build_deterministic_rationale(dossier, ares)
    return f"{base} {acct}"


def solve_case(
    store: DatasetStore,
    case_id: str,
    media_index: Dict[str, Any],
    client: LocalOllamaClient,
    save_trace: bool = True,
) -> Dict[str, Any]:
    """Run deterministic engine + local LLM synthesis + strict validation/self-repair for one case."""
    t_start = time.time()
    dossier = build_case_dossier(store, case_id, media_index)
    ev = dossier["evidence"]
    mres = dossier["metrics_result"]
    ares = dossier["allocation_result"]
    ab_analyses = dossier["ab_analyses"]
    test_feas = dossier["test_feasibility"]
    flags = dossier["flags"]
    rules = mres["rules"]
    rules_sec_str = f"{rules.secondary_metric} {rules.secondary_operator} {rules.secondary_limit_pct}%"

    is_simple_mode = not (
        flags["needs_creative_rec"]
        or flags["has_completed_ab"]
        or flags["needs_proposed_test"]
        or flags["has_creative_trafficking_gate"]
    )

    llm_calls: List[Dict[str, Any]] = []

    if is_simple_mode:
        sys_prompt = (
            "You are a senior marketing analyst. All numbers and allocations in the briefing are verified as of `as_of`. "
            "Return ONLY JSON: {\"rationale\": \"...\"}. "
            "Write 1 to 2 crisp sentences (under 50 words) directly answering QUESTION using verified figures."
        )
        briefing = _format_compact_briefing(dossier)
        parsed, meta = client.chat_json(
            system_prompt=sys_prompt,
            user_prompt=briefing,
            stage="agent_synthesis_compact",
            case_id=case_id,
            num_predict=105,
            num_ctx=4096,
        )
        llm_calls.append({"stage": "agent_synthesis_compact", "meta": meta, "output": parsed})

        rationale = _ground_rationale(str(parsed.get("rationale") or ""), dossier, ares)
        plan = {
            "case_id": case_id,
            "allocations": ares["allocations"],
            "unallocated_budget_usd": ares["unallocated_budget_usd"],
            "decision_metrics": mres["eligible_decision_metrics"],
            "creative_recommendations": [],
            "comparisons": [],
            "evidence_refs": dossier["base_evidence_refs"],
            "rationale": rationale,
        }
    else:
        trafficking_key = ""
        if flags["has_creative_trafficking_gate"]:
            trafficking_key = (
                '\n  "disqualified_ads": [{"scope_id":"...","ad_id":"...","reason":"..."}] '
                "(ONLY for eligible ads whose copy, copy language, image, or served video playback window VIOLATES "
                "the active signed placement handoff/approval spec; [] if top ad complies),"
            )

        sys_prompt = (
            "You are a senior marketing analyst. All numbers, caps, A/B counts, PASS/FAIL checks, and test feasibility in the briefing are verified as of `as_of`.\n"
            "Return ONLY concise valid JSON with this exact schema:\n"
            "{"
            + trafficking_key
            + '\n  "creative_recommendations": [{"ad_variant_id":"ad_XX or null","element":"...","proposed_change":"...","reference":"exact timestamp/image detail/copy line","reason":"...","source_id":"valid ID"}],'
            '\n  "comparisons": ['
            '\n    {"status":"analyzed","comparison_id":"ab-test_XX","arms":["arm_01","arm_02"],"varied":["..."],"held_fixed":["..."],"finding":"1-2 sentences citing both arms exact metrics, PASS/FAIL, and causal isolation"},'
            '\n    {"status":"proposed","comparison_id":null,"arms":["Arm A","Arm B"],"varied":["single change"],"held_fixed":["..."],"decision_rule":"1 sentence with primary + secondary switch rule"}'
            "\n  ],"
            '\n  "rationale": "2-3 concise sentences (<75 words) answering every part of QUESTION with exact verified figures."'
            "\n}\n"
            "Rules: Keep every string crisp (1-2 sentences max). Use base ad_id (not null) when editing an existing ad. "
            "Never swap arm IDs or flip PASS/FAIL. When comparing two images in an A/B test, check if multiple visual elements changed (e.g. flavor AND item count) — credit one element ONLY if isolated; otherwise state both varied and compare full ads. Never invent IDs or timestamps."
        )
        briefing = _format_full_briefing(dossier)
        ctx_win = 4096 if len(briefing) < 10000 else 8192
        parsed, meta = client.chat_json(
            system_prompt=sys_prompt,
            user_prompt=briefing,
            stage="agent_synthesis_full",
            case_id=case_id,
            num_predict=460,
            num_ctx=ctx_win,
        )
        llm_calls.append({"stage": "agent_synthesis_full", "meta": meta, "output": parsed})

        disqualified_set: set = set()
        if flags["has_creative_trafficking_gate"] and isinstance(parsed.get("disqualified_ads"), list):
            for item in parsed["disqualified_ads"]:
                if isinstance(item, dict) and item.get("scope_id") and item.get("ad_id"):
                    disqualified_set.add((str(item["scope_id"]), str(item["ad_id"])))

        if disqualified_set:
            ares = allocate_budget(ev, mres, excluded_placements=disqualified_set)
            test_feas = compute_test_feasibility(ev, float(ares["unallocated_budget_usd"]))

        crecs = _sanitize_creative_recs(parsed.get("creative_recommendations"), ev, flags["needs_creative_rec"])
        comps = _sanitize_comparisons(
            parsed.get("comparisons"),
            ev,
            ab_analyses,
            test_feas,
            flags["needs_proposed_test"],
            rules_sec_str,
            rules.objective,
        )
        rationale = _ground_rationale(str(parsed.get("rationale") or ""), dossier, ares)

        plan = {
            "case_id": case_id,
            "allocations": ares["allocations"],
            "unallocated_budget_usd": ares["unallocated_budget_usd"],
            "decision_metrics": mres["eligible_decision_metrics"],
            "creative_recommendations": crecs,
            "comparisons": comps,
            "evidence_refs": dossier["base_evidence_refs"],
            "rationale": rationale,
        }

    # Strict validation + max 2 targeted repair passes
    is_valid, errors = validate_plan(plan, ev, mres, ab_analyses, test_feas)
    repair_attempts = 0
    while not is_valid and repair_attempts < 2:
        repair_attempts += 1
        repair_prompt = (
            f"Fix these validation errors for {case_id}:\n"
            + "\n".join(f"- {e}" for e in errors)
            + '\nReturn ONLY JSON with keys "creative_recommendations", "comparisons", "rationale".'
        )
        rep_parsed, rep_meta = client.chat_json(
            system_prompt="Fix the validation errors strictly using verified facts. Return valid JSON only.",
            user_prompt=repair_prompt + "\n\nPlan:\n" + json.dumps(plan, ensure_ascii=False)[:3000],
            stage="agent_repair",
            case_id=case_id,
            num_predict=550,
            num_ctx=4096,
        )
        llm_calls.append({"stage": f"agent_repair_{repair_attempts}", "meta": rep_meta, "output": rep_parsed})
        plan["creative_recommendations"] = _sanitize_creative_recs(
            rep_parsed.get("creative_recommendations", plan["creative_recommendations"]),
            ev,
            flags["needs_creative_rec"],
        )
        plan["comparisons"] = _sanitize_comparisons(
            rep_parsed.get("comparisons", plan["comparisons"]),
            ev,
            ab_analyses,
            test_feas,
            flags["needs_proposed_test"],
            rules_sec_str,
            rules.objective,
        )
        if rep_parsed.get("rationale"):
            plan["rationale"] = str(rep_parsed["rationale"]).strip()
        is_valid, errors = validate_plan(plan, ev, mres, ab_analyses, test_feas)

    if not is_valid:
        plan["allocations"] = dossier["allocation_result"]["allocations"]
        plan["unallocated_budget_usd"] = dossier["allocation_result"]["unallocated_budget_usd"]
        plan["decision_metrics"] = mres["eligible_decision_metrics"]
        plan["comparisons"] = _build_deterministic_fallback_comparisons(
            ab_analyses, dossier["test_feasibility"], flags["needs_proposed_test"], rules_sec_str, rules.objective
        )
        plan["creative_recommendations"] = []
        plan["evidence_refs"] = dossier["base_evidence_refs"]
        plan["rationale"] = _build_deterministic_rationale(dossier, dossier["allocation_result"])
        is_valid, errors = validate_plan(plan, ev, mres, ab_analyses, dossier["test_feasibility"])

    trace = {
        "case_id": case_id,
        "campaign_id": ev.campaign_id,
        "as_of": ev.as_of,
        "mode": "compact" if is_simple_mode else "full_multimodal",
        "flags": flags,
        "filtered_future_counts": ev.filtered_future_counts,
        "deterministic_allocation_mode": ares["mode"],
        "test_feasibility": test_feas,
        "llm_calls": llm_calls,
        "validation_passed": is_valid,
        "validation_errors": errors,
        "repair_attempts": repair_attempts,
        "elapsed_sec": round(time.time() - t_start, 2),
        "plan": plan,
    }

    if save_trace:
        TRACES_DIR.mkdir(parents=True, exist_ok=True)
        trace_path = TRACES_DIR / f"{case_id}.json"
        trace_path.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")

    return trace
