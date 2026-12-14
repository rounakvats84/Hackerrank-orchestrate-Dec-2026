"""Independent Automated Evaluator auditing output.csv, dataset/ SQLite DBs, and agent traces.

Recomputes metrics, as_of cutoffs, caps, eligibility, A/B integrity, creative references,
and budget reconciliation independently from SQLite (without importing code/engine/)
and generates `code/evaluation/evaluation.md` with one verdict per scored case_id.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = CODE_DIR.parent
DATASET_DIR = REPO_DIR / "dataset"
MEDIA_CACHE_PATH = CODE_DIR / "cache" / "media_index.json"
DEFAULT_TRACES_DIR = CODE_DIR / "traces" / "cases"
DEFAULT_OUTPUT_CSV = REPO_DIR / "output.csv"
DEFAULT_REPORT_MD = CODE_DIR / "evaluation" / "evaluation.md"

EXPECTED_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


class IndependentSQLiteAuditor:
    """Standalone read-only SQLite auditor independent of code/engine/."""

    def __init__(self, dataset_dir: Path, media_cache_path: Path = MEDIA_CACHE_PATH):
        self.dataset_dir = Path(dataset_dir)
        self.media_index: Dict[str, Any] = {}
        if media_cache_path.exists():
            self.media_index = json.loads(media_cache_path.read_text(encoding="utf-8")).get("items", {})
        self._load_raw_tables()

    def _read_table(self, db: str, table: str) -> List[Dict[str, Any]]:
        conn = sqlite3.connect(str(self.dataset_dir / db))
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(f'SELECT * FROM "{table}"').fetchall()]
        finally:
            conn.close()

    def _load_raw_tables(self) -> None:
        self.requests: Dict[str, Dict[str, Any]] = {}
        for fn in ("sample_marketing_requests.csv", "marketing_requests.csv"):
            with open(self.dataset_dir / fn, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    self.requests[row["case_id"]] = row

        self.brief_campaigns: Set[str] = set()
        for p in (self.dataset_dir / "campaign_briefs").glob("*.md"):
            m = re.search(r"`(campaign_\d+)`", p.read_text(encoding="utf-8"))
            if m:
                self.brief_campaigns.add(m.group(1))

        self.ads = {r["ad_id"]: r for r in self._read_table("ads.sqlite", "ads")}
        self.scopes = {r["scope_id"]: r for r in self._read_table("case_scopes.sqlite", "case_scopes")}
        self.scopes_by_case: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for s in self.scopes.values():
            if s["case_id"]:
                self.scopes_by_case[s["case_id"]].append(s)

        self.deliveries = {r["delivery_id"]: r for r in self._read_table("delivery_report.sqlite", "delivery_report")}
        self.dels_by_scope: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for d in self.deliveries.values():
            self.dels_by_scope[d["scope_id"]].append(d)

        self.outcomes_by_id = {}
        self.outcomes_by_del: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for o in self._read_table("outcome_reports.sqlite", "outcome_reports"):
            self.outcomes_by_id[o["report_id"]] = o
            self.outcomes_by_del[o["delivery_id"]].append(o)

        self.secondaries_by_id = {}
        self.secondaries_by_del: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for s in self._read_table("secondary_reports.sqlite", "secondary_reports"):
            self.secondaries_by_id[s["report_id"]] = s
            self.secondaries_by_del[s["delivery_id"]].append(s)

        self.limits_by_id = {}
        self.limits_by_sa: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for l in self._read_table("ad_limits.sqlite", "ad_limits"):
            self.limits_by_id[l["limit_id"]] = l
            self.limits_by_sa[(l["scope_id"], l["ad_id"])].append(l)

        self.ab_by_comp: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in self._read_table("ab_tests.sqlite", "ab_tests"):
            self.ab_by_comp[r["comparison_id"]].append(r)

        self.vid_segs_by_id = {}
        self.vid_segs_by_del: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for v in self._read_table("video_segment_metrics.sqlite", "video_segment_metrics"):
            self.vid_segs_by_id[v["segment_report_id"]] = v
            self.vid_segs_by_del[v["delivery_id"]].append(v)

    def _check_source_visible_at_as_of(self, source_id: str, as_of: str, case_id: str, campaign_id: str) -> Tuple[bool, str]:
        """Independently verify any cited source_id exists and does not leak post-as_of data."""
        if source_id in (case_id, campaign_id):
            return True, ""
        if source_id in self.scopes:
            return True, ""
        if source_id in self.ads:
            return True, ""
        if source_id in self.deliveries:
            d = self.deliveries[source_id]
            if d["delivery_date"] > as_of:
                return False, f"post-as_of delivery leak: {source_id} ({d['delivery_date']} > {as_of})"
            return True, ""
        if source_id in self.outcomes_by_id:
            o = self.outcomes_by_id[source_id]
            if o["reported_on"] > as_of:
                return False, f"post-as_of outcome leak: {source_id} ({o['reported_on']} > {as_of})"
            return True, ""
        if source_id in self.secondaries_by_id:
            s = self.secondaries_by_id[source_id]
            if s["reported_on"] > as_of:
                return False, f"post-as_of secondary leak: {source_id} ({s['reported_on']} > {as_of})"
            return True, ""
        if source_id in self.limits_by_id:
            l = self.limits_by_id[source_id]
            if l["reported_on"] > as_of:
                return False, f"post-as_of ad_limit leak: {source_id} ({l['reported_on']} > {as_of})"
            return True, ""
        if source_id in self.ab_by_comp:
            vis = [r for r in self.ab_by_comp[source_id] if r["reported_on"] <= as_of]
            if not vis:
                return False, f"post-as_of ab_test leak: {source_id} (> {as_of})"
            return True, ""
        if source_id in self.vid_segs_by_id:
            v = self.vid_segs_by_id[source_id]
            if v["reported_on"] > as_of:
                return False, f"post-as_of video_segment leak: {source_id} ({v['reported_on']} > {as_of})"
            return True, ""
        return False, f"unknown source_id: {source_id}"

    def _active_limit(self, scope_id: str, ad_id: str, as_of: str) -> Optional[Dict[str, Any]]:
        lims = [
            l for l in self.limits_by_sa.get((scope_id, ad_id), [])
            if l["reported_on"] <= as_of and l["effective_on"] <= as_of
        ]
        if not lims:
            return None
        lims.sort(key=lambda x: (x["effective_on"], x["reported_on"], x["limit_id"]))
        return lims[-1]

    def _recompute_placement_from_sqlite(
        self, req: Dict[str, Any], scope_id: str, ad_id: str
    ) -> Dict[str, Any]:
        as_of = req["as_of"]
        ev_name = req["success_event"]
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_lim = float(req["secondary_limit_pct"])
        obj = req["objective"]
        out_val = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None

        dels = [
            d for d in self.dels_by_scope.get(scope_id, [])
            if d["ad_id"] == ad_id and d["delivery_date"] <= as_of
        ]
        if not dels:
            return {"found": False}

        spend = round(sum(float(d["spend_usd"]) for d in dels), 2)
        out_cnts = []
        out_pending = False
        for d in dels:
            os_v = [o for o in self.outcomes_by_del.get(d["delivery_id"], []) if o["event"] == ev_name and o["reported_on"] <= as_of]
            os_v.sort(key=lambda x: (x["reported_on"], x["report_id"]))
            if os_v and os_v[-1]["count"] is not None:
                out_cnts.append(int(os_v[-1]["count"]))
            else:
                out_pending = True
        q_out = sum(out_cnts) if (not out_pending and len(out_cnts) == len(dels)) else None

        s_nums, s_dens = [], []
        s_pending = False
        for d in dels:
            ss_v = [s for s in self.secondaries_by_del.get(d["delivery_id"], []) if s["metric"] == sec_metric and s["reported_on"] <= as_of]
            ss_v.sort(key=lambda x: (x["reported_on"], x["report_id"]))
            if ss_v and ss_v[-1]["numerator"] is not None:
                s_nums.append(int(ss_v[-1]["numerator"]))
                s_dens.append(int(ss_v[-1]["denominator"]))
            else:
                s_pending = True

        if not s_pending and len(s_nums) == len(dels) and sum(s_dens) > 0:
            raw_sec = 100.0 * sum(s_nums) / sum(s_dens)
            sec_val = round(raw_sec, 2)
            sec_meets = (raw_sec <= sec_lim + 1e-9) if sec_op == "<=" else (raw_sec >= sec_lim - 1e-9)
            sec_status = "confirmed"
        else:
            sec_val = None
            sec_meets = None
            sec_status = "pending_or_unavailable"

        cpo = round(spend / q_out, 2) if (q_out and q_out > 0) else None
        nv = round(q_out * out_val - spend, 2) if (q_out is not None and out_val is not None) else None

        return {
            "found": True,
            "spend_usd": spend,
            "qualifying_outcomes": q_out,
            "cpo": cpo,
            "net_value_csv": nv,
            "secondary_value": sec_val,
            "secondary_meets": sec_meets,
            "secondary_status": sec_status,
        }

    def audit_row(self, row: Dict[str, str], trace: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Audit one output.csv row independently across Evidence, Reasoning, and Decision pillars."""
        cid = row.get("case_id", "")
        req = self.requests.get(cid)
        ev_issues: List[str] = []
        reason_issues: List[str] = []
        dec_issues: List[str] = []

        if not req:
            return {
                "case_id": cid,
                "verdict": "FAIL",
                "evidence_ok": False,
                "reasoning_ok": False,
                "decision_ok": False,
                "issues": [f"Unknown case_id {cid}"],
            }

        as_of = req["as_of"]
        campaign_id = req["campaign_id"]
        budget = float(req["budget_usd"])
        obj = req["objective"]
        q_lower = req["question"].lower()
        is_fixed_bundle = "fixed booking options" in q_lower

        # Parse JSON columns strictly
        parsed: Dict[str, Any] = {}
        for col in EXPECTED_HEADER:
            if col.endswith("_json"):
                try:
                    val = json.loads(row.get(col, ""))
                    if not isinstance(val, list):
                        dec_issues.append(f"{col} is not a JSON array")
                        val = []
                    parsed[col] = val
                except Exception as exc:
                    dec_issues.append(f"{col} invalid JSON: {exc}")
                    parsed[col] = []

        # --- PILLAR 1: EVIDENCE ---
        if campaign_id not in self.brief_campaigns:
            ev_issues.append(f"Missing campaign brief for {campaign_id}")
        evrefs = parsed["evidence_refs_json"]
        if not evrefs:
            ev_issues.append("evidence_refs_json is empty")
        else:
            for ref in evrefs:
                sid = ref.get("source_id", "") if isinstance(ref, dict) else ""
                ok, msg = self._check_source_visible_at_as_of(sid, as_of, cid, campaign_id)
                if not ok:
                    ev_issues.append(msg)

        # --- PILLAR 2: REASONING ---
        dms = parsed["decision_metrics_json"]
        for idx, dm in enumerate(dms):
            if not isinstance(dm, dict):
                reason_issues.append(f"decision_metrics[{idx}] not an object")
                continue
            aid = dm.get("ad_variant_id")
            sc_obj = dm.get("scope") or {}
            sid = sc_obj.get("scope_id") if isinstance(sc_obj, dict) else None
            if not aid or not sid:
                reason_issues.append(f"decision_metrics[{idx}] missing ad_variant_id/scope_id")
                continue
            recomp = self._recompute_placement_from_sqlite(req, sid, aid)
            if not recomp["found"]:
                reason_issues.append(f"decision_metrics[{idx}] ({sid}/{aid}) has no delivery <= {as_of}")
                continue
            p_obj = dm.get("primary") or {}
            s_obj = dm.get("secondary") or {}
            p_status = p_obj.get("status")
            p_val = p_obj.get("value")

            # Verify primary metric calculation when confirmed (non-projected)
            if p_status == "confirmed":
                if obj == "cost_per_outcome" and recomp["cpo"] is not None:
                    if p_val is None or abs(float(p_val) - recomp["cpo"]) > 0.02:
                        reason_issues.append(
                            f"DM {sid}/{aid} CPO mismatch: reported={p_val} vs SQLite={recomp['cpo']}"
                        )
                elif obj == "max_confirmed_outcomes" and recomp["qualifying_outcomes"] is not None:
                    if p_val != recomp["qualifying_outcomes"]:
                        reason_issues.append(
                            f"DM {sid}/{aid} outcomes mismatch: reported={p_val} vs SQLite={recomp['qualifying_outcomes']}"
                        )
                elif obj == "net_value" and recomp["net_value_csv"] is not None:
                    if p_val is None or abs(float(p_val) - recomp["net_value_csv"]) > 0.05:
                        reason_issues.append(
                            f"DM {sid}/{aid} net_value mismatch: reported={p_val} vs SQLite={recomp['net_value_csv']}"
                        )

            # Verify secondary metric calculation when confirmed in SQLite
            s_status = s_obj.get("status")
            if s_status == "confirmed":
                if recomp["secondary_status"] != "confirmed":
                    reason_issues.append(f"DM {sid}/{aid} claims confirmed secondary but SQLite is pending/unavailable at {as_of}")
                else:
                    if s_obj.get("value") is None or abs(float(s_obj["value"]) - recomp["secondary_value"]) > 0.02:
                        reason_issues.append(
                            f"DM {sid}/{aid} secondary value mismatch: reported={s_obj.get('value')} vs SQLite={recomp['secondary_value']}"
                        )
                    if s_obj.get("meets_limit") != recomp["secondary_meets"]:
                        reason_issues.append(
                            f"DM {sid}/{aid} secondary meets_limit mismatch: reported={s_obj.get('meets_limit')} vs SQLite={recomp['secondary_meets']}"
                        )
            elif s_status in ("pending", "unavailable") and s_obj.get("value") is not None:
                reason_issues.append(f"DM {sid}/{aid} pending/unavailable secondary must use value=null")

        # Verify comparisons_json integrity
        for idx, comp in enumerate(parsed["comparisons_json"]):
            if not isinstance(comp, dict):
                reason_issues.append(f"comparisons[{idx}] not an object")
                continue
            st = comp.get("status")
            if st == "analyzed":
                ab_id = comp.get("comparison_id")
                if not ab_id or ab_id not in self.ab_by_comp:
                    reason_issues.append(f"comparisons[{idx}] unknown comparison_id {ab_id}")
                else:
                    vis_ab = [r for r in self.ab_by_comp[ab_id] if r["reported_on"] <= as_of]
                    if not vis_ab:
                        ev_issues.append(f"comparisons[{idx}] leaks future ab_test {ab_id}")
                    valid_arms = sorted({r["arm_id"] for r in vis_ab})
                    if sorted(comp.get("arms") or []) != valid_arms:
                        reason_issues.append(f"comparisons[{idx}] arms {comp.get('arms')} != {valid_arms}")
            elif st == "proposed":
                if comp.get("comparison_id") is not None:
                    reason_issues.append(f"comparisons[{idx}] proposed test must have comparison_id=null")
                if "estimated_cost_usd" in comp and "available_for_test_usd" in comp and "fits_budget" in comp:
                    exp_fits = (float(comp["available_for_test_usd"]) + 1e-9) >= float(comp["estimated_cost_usd"])
                    if bool(comp["fits_budget"]) != exp_fits:
                        reason_issues.append(
                            f"comparisons[{idx}] fits_budget={comp['fits_budget']} contradicts "
                            f"avail={comp['available_for_test_usd']} vs est={comp['estimated_cost_usd']}"
                        )

        # Verify creative recommendations source_id & video timestamp bounds
        for idx, cr in enumerate(parsed["creative_recommendations_json"]):
            if not isinstance(cr, dict):
                continue
            src_id = cr.get("source_id")
            if src_id:
                ok, msg = self._check_source_visible_at_as_of(src_id, as_of, cid, campaign_id)
                if not ok:
                    ev_issues.append(f"creative_recs[{idx}] {msg}")
            aid = cr.get("ad_variant_id")
            ref_txt = str(cr.get("reference") or "")
            if aid and aid in self.ads and ref_txt:
                m_ts = re.findall(r"\b(\d{2}):(\d{2}(?:\.\d+)?)\b", ref_txt)
                mps = [p.strip() for p in (self.ads[aid].get("media_path") or "").splitlines() if p.strip().endswith(".mp4")]
                if m_ts and mps:
                    entry = self.media_index.get(mps[0])
                    if entry and entry.get("duration_sec"):
                        dur = float(entry["duration_sec"]) + 0.5
                        for mm, ss in m_ts:
                            sec_val = int(mm) * 60 + float(ss)
                            if sec_val > dur:
                                reason_issues.append(
                                    f"creative_recs[{idx}] cites timestamp {mm}:{ss} beyond video duration {entry['duration_sec']}s"
                                )

        # --- PILLAR 3: DECISION ---
        allocs = parsed["allocations_json"]
        try:
            unalloc = float(row.get("unallocated_budget_usd", ""))
        except ValueError:
            dec_issues.append(f"unallocated_budget_usd not numeric: {row.get('unallocated_budget_usd')}")
            unalloc = -1.0

        case_scopes = {s["scope_id"]: s for s in self.scopes_by_case.get(cid, [])}
        scope_spend: Dict[str, float] = defaultdict(float)
        sa_spend: Dict[Tuple[str, str], float] = defaultdict(float)
        alloc_sum = 0.0

        for idx, a in enumerate(allocs):
            if not isinstance(a, dict):
                dec_issues.append(f"allocations[{idx}] not an object")
                continue
            aid = a.get("ad_variant_id")
            sid = (a.get("scope") or {}).get("scope_id") if isinstance(a.get("scope"), dict) else None
            amt = a.get("allocation_usd")
            if not aid or not sid or not isinstance(amt, (int, float)) or float(amt) <= 0:
                dec_issues.append(f"allocations[{idx}] invalid structure or non-positive amount")
                continue
            sc = case_scopes.get(sid)
            if not sc or sc["eligible"] != 1:
                dec_issues.append(f"allocations[{idx}] funds ineligible/foreign scope {sid}")
                continue
            ad = self.ads.get(aid)
            if not ad or ad["ad_source"] == "peer":
                dec_issues.append(f"allocations[{idx}] funds peer or unknown ad {aid}")
                continue

            famt = float(amt)
            alloc_sum += famt
            scope_spend[sid] += famt
            sa_spend[(sid, aid)] += famt

            # Check secondary compliance unless fixed bundle mode or worst-case audit partial_window pass
            if not is_fixed_bundle:
                recomp = self._recompute_placement_from_sqlite(req, sid, aid)
                dm_match = next(
                    (d for d in dms if d.get("ad_variant_id") == aid and (d.get("scope") or {}).get("scope_id") == sid),
                    None,
                )
                is_partial_pass = (
                    dm_match is not None
                    and (dm_match.get("secondary") or {}).get("status") == "partial_window"
                    and (dm_match.get("secondary") or {}).get("meets_limit") is True
                    and "worst-case" in q_lower
                )
                if not is_partial_pass:
                    if not recomp["found"] or recomp["secondary_meets"] is not True:
                        dec_issues.append(
                            f"allocations[{idx}] funds ({sid}/{aid}) without passing confirmed secondary limit "
                            f"(SQLite meets={recomp.get('secondary_meets')})"
                        )

        for sid, tot in scope_spend.items():
            cap = case_scopes[sid].get("max_spend_usd")
            if cap is not None and tot > float(cap) + 1e-6:
                dec_issues.append(f"scope {sid} spend {tot} exceeds max_spend_usd {cap}")

        for (sid, aid), tot in sa_spend.items():
            lim = self._active_limit(sid, aid, as_of)
            if lim:
                if lim.get("max_spend_usd") is not None and tot > float(lim["max_spend_usd"]) + 1e-6:
                    dec_issues.append(f"({sid}/{aid}) spend {tot} exceeds active ad_limit {lim['max_spend_usd']}")
                if lim.get("remaining_capacity") == 0:
                    dec_issues.append(f"({sid}/{aid}) has remaining_capacity == 0")

        if unalloc < -1e-6 or abs((alloc_sum + unalloc) - budget) > 1e-5:
            dec_issues.append(f"budget mismatch: alloc_sum({alloc_sum}) + unalloc({unalloc}) != budget({budget})")

        if not (row.get("rationale") or "").strip():
            dec_issues.append("rationale is empty")

        evidence_ok = len(ev_issues) == 0
        reasoning_ok = len(reason_issues) == 0
        decision_ok = len(dec_issues) == 0
        all_issues = ev_issues + reason_issues + dec_issues
        verdict = "PASS" if (evidence_ok and reasoning_ok and decision_ok) else "FAIL"

        return {
            "case_id": cid,
            "campaign_id": campaign_id,
            "verdict": verdict,
            "evidence_ok": evidence_ok,
            "reasoning_ok": reasoning_ok,
            "decision_ok": decision_ok,
            "issues": all_issues,
            "trace_present": trace is not None,
            "trace_mode": trace.get("mode") if trace else "none",
            "alloc_sum": round(alloc_sum, 2),
            "unallocated": round(unalloc, 2),
            "budget": budget,
        }


def run_evaluation(
    output_csv: Path = DEFAULT_OUTPUT_CSV,
    report_md: Path = DEFAULT_REPORT_MD,
    traces_dir: Path = DEFAULT_TRACES_DIR,
    split: str = "scored",
) -> Tuple[int, int]:
    auditor = IndependentSQLiteAuditor(DATASET_DIR)

    expected_csv = DATASET_DIR / ("marketing_requests.csv" if split == "scored" else "sample_marketing_requests.csv")
    with open(expected_csv, encoding="utf-8", newline="") as f:
        expected_ids = [r["case_id"] for r in csv.DictReader(f)]

    with open(output_csv, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header_ok = (reader.fieldnames == EXPECTED_HEADER)
        rows = list(reader)

    rows_by_id = {r["case_id"]: r for r in rows}
    results: List[Dict[str, Any]] = []

    for cid in expected_ids:
        row = rows_by_id.get(cid)
        tpath = traces_dir / f"{cid}.json"
        trace = json.loads(tpath.read_text(encoding="utf-8")) if tpath.exists() else None
        if row is None:
            results.append({
                "case_id": cid,
                "campaign_id": auditor.requests[cid]["campaign_id"],
                "verdict": "FAIL",
                "evidence_ok": False,
                "reasoning_ok": False,
                "decision_ok": False,
                "issues": ["Missing row in output.csv"],
                "trace_present": trace is not None,
                "trace_mode": trace.get("mode") if trace else "none",
                "alloc_sum": 0.0,
                "unallocated": 0.0,
                "budget": float(auditor.requests[cid]["budget_usd"]),
            })
        else:
            results.append(auditor.audit_row(row, trace))

    total = len(results)
    passed = sum(1 for r in results if r["verdict"] == "PASS")
    ev_pass = sum(1 for r in results if r["evidence_ok"])
    re_pass = sum(1 for r in results if r["reasoning_ok"])
    de_pass = sum(1 for r in results if r["decision_ok"])
    tr_present = sum(1 for r in results if r["trace_present"])

    lines: List[str] = []
    lines.append("# Independent Automated Evaluation Report\n")
    lines.append(f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"- **Evaluated File:** `{output_csv.name}` (split=`{split}`, header exact match=`{header_ok}`)")
    lines.append(f"- **Cases Audited:** {total} / {len(expected_ids)} (unique rows in CSV: {len(rows_by_id)})")
    lines.append(f"- **Agent Traces Inspected:** {tr_present} / {total}\n")

    lines.append("## Summary Metrics\n")
    lines.append("| Pillar | Passed | Total | Pass Rate |")
    lines.append("| --- | ---: | ---: | ---: |")
    lines.append(f"| **Overall Verdict (All 3 Pillars)** | **{passed}** | **{total}** | **{100.0*passed/max(1,total):.2f}%** |")
    lines.append(f"| Evidence (brief, scopes, `as_of` cutoff, valid source IDs) | {ev_pass} | {total} | {100.0*ev_pass/max(1,total):.2f}% |")
    lines.append(f"| Reasoning (independent SQLite metric math, A/B integrity, timestamps) | {re_pass} | {total} | {100.0*re_pass/max(1,total):.2f}% |")
    lines.append(f"| Decision (eligibility, caps, secondary guardrails, budget reconciliation) | {de_pass} | {total} | {100.0*de_pass/max(1,total):.2f}% |")
    lines.append("")

    if passed < total:
        lines.append("## Failed Cases Detail\n")
        for r in results:
            if r["verdict"] != "PASS":
                lines.append(f"- **{r['case_id']}** ({r['campaign_id']}): " + "; ".join(r["issues"]))
        lines.append("")

    lines.append("## Per-Case Verdicts\n")
    lines.append("| `case_id` | Campaign | Verdict | Evidence | Reasoning | Decision | Spend / Budget | Trace | Notes |")
    lines.append("| --- | --- | :---: | :---: | :---: | :---: | --- | --- | --- |")
    for r in results:
        note = "All 3 pillars verified" if not r["issues"] else "; ".join(r["issues"])[:140]
        lines.append(
            f"| `{r['case_id']}` | `{r['campaign_id']}` | **{r['verdict']}** | "
            f"{'PASS' if r['evidence_ok'] else 'FAIL'} | "
            f"{'PASS' if r['reasoning_ok'] else 'FAIL'} | "
            f"{'PASS' if r['decision_ok'] else 'FAIL'} | "
            f"${r['alloc_sum']:g} + ${r['unallocated']:g} = ${r['budget']:g} | "
            f"{r['trace_mode']} | {note} |"
        )

    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Evaluation written to {report_md}: PASS={passed}/{total} (Evidence={ev_pass}, Reasoning={re_pass}, Decision={de_pass})")
    return passed, total


def main() -> int:
    parser = argparse.ArgumentParser(description="Run independent automated evaluator.")
    parser.add_argument("--input", default=str(DEFAULT_OUTPUT_CSV))
    parser.add_argument("--report", default=str(DEFAULT_REPORT_MD))
    parser.add_argument("--traces", default=str(DEFAULT_TRACES_DIR))
    parser.add_argument("--split", choices=["scored", "sample"], default="scored")
    args = parser.parse_args()
    passed, total = run_evaluation(Path(args.input), Path(args.report), Path(args.traces), args.split)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
