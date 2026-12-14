"""Point-in-time SQLite, CSV, and campaign brief evidence loader.

Enforces strict `as_of` cutoffs across delivery_report, outcome_reports,
secondary_reports, ad_limits, ab_tests, and video_segment_metrics.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def split_media_paths(media_path: str) -> List[str]:
    """Split ads.media_path (empty, single file, or newline-separated carousel)."""
    if not media_path:
        return []
    return [line.strip() for line in media_path.splitlines() if line.strip()]


@dataclass
class CaseEvidence:
    """All point-in-time evidence visible for a single case_id at `as_of`."""

    case_id: str
    request: Dict[str, Any]
    as_of: str
    campaign_id: str
    brief_filename: str
    brief_text: str
    scopes: List[Dict[str, Any]]
    eligible_scopes: List[Dict[str, Any]]
    ineligible_scopes: List[Dict[str, Any]]
    deliveries_by_scope: Dict[str, List[Dict[str, Any]]]
    ads_by_id: Dict[str, Dict[str, Any]]
    campaign_ads: List[Dict[str, Any]]
    peer_ads: List[Dict[str, Any]]
    # Latest visible outcome report per (delivery_id, event)
    outcomes_by_delivery: Dict[str, List[Dict[str, Any]]]
    latest_outcome_by_delivery_event: Dict[Tuple[str, str], Dict[str, Any]]
    # Latest visible secondary report per (delivery_id, metric)
    secondaries_by_delivery: Dict[str, List[Dict[str, Any]]]
    latest_secondary_by_delivery_metric: Dict[Tuple[str, str], Dict[str, Any]]
    # Visible ad_limits (reported_on <= as_of) and active ad_limit (effective_on <= as_of)
    visible_ad_limits: Dict[Tuple[str, str], List[Dict[str, Any]]]
    active_ad_limit: Dict[Tuple[str, str], Dict[str, Any]]
    # Visible completed A/B tests involving deliveries of this case
    ab_tests_by_id: Dict[str, List[Dict[str, Any]]]
    # Visible video segment metrics per delivery_id
    video_segments_by_delivery: Dict[str, List[Dict[str, Any]]]
    # Referenced peer deliveries (from question text or campaign peer ads)
    peer_deliveries: List[Dict[str, Any]]
    # Valid source IDs visible at as_of (for citation validation)
    valid_source_ids: set = field(default_factory=set)
    # Audit of filtered-out future records (useful for verification/debugging)
    filtered_future_counts: Dict[str, int] = field(default_factory=dict)


class DatasetStore:
    """In-memory indexed read-only store over the dataset/ directory."""

    def __init__(self, dataset_dir: Path | str):
        self.dataset_dir = Path(dataset_dir)
        self._load_all()

    def _load_table(self, db_name: str, table_name: str) -> List[Dict[str, Any]]:
        conn = sqlite3.connect(str(self.dataset_dir / db_name))
        conn.row_factory = sqlite3.Row
        try:
            rows = [dict(r) for r in conn.execute(f'SELECT * FROM "{table_name}"').fetchall()]
        finally:
            conn.close()
        return rows

    def _load_csv(self, csv_name: str) -> List[Dict[str, Any]]:
        with open(self.dataset_dir / csv_name, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def _load_all(self) -> None:
        self.sample_requests = self._load_csv("sample_marketing_requests.csv")
        self.scored_requests = self._load_csv("marketing_requests.csv")
        self.requests_by_id: Dict[str, Dict[str, Any]] = {}
        for r in self.sample_requests + self.scored_requests:
            self.requests_by_id[r["case_id"]] = r

        # Campaign briefs
        self.briefs_by_campaign: Dict[str, Tuple[str, str]] = {}
        for p in sorted((self.dataset_dir / "campaign_briefs").glob("*.md")):
            text = p.read_text(encoding="utf-8")
            m = re.search(r"`(campaign_\d+)`", text)
            if m:
                self.briefs_by_campaign[m.group(1)] = (p.name, text)

        # Ads
        self.ads_list = self._load_table("ads.sqlite", "ads")
        self.ads_by_id: Dict[str, Dict[str, Any]] = {}
        self.ads_by_campaign: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for a in self.ads_list:
            a["media_paths"] = split_media_paths(a.get("media_path") or "")
            self.ads_by_id[a["ad_id"]] = a
            self.ads_by_campaign[a["campaign_id"]].append(a)

        # Case scopes
        self.scopes_list = self._load_table("case_scopes.sqlite", "case_scopes")
        self.scopes_by_id: Dict[str, Dict[str, Any]] = {}
        self.scopes_by_case: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.peer_scopes: List[Dict[str, Any]] = []
        for s in self.scopes_list:
            self.scopes_by_id[s["scope_id"]] = s
            if s["case_id"] is None:
                self.peer_scopes.append(s)
            else:
                self.scopes_by_case[s["case_id"]].append(s)

        # Deliveries
        self.deliveries_list = self._load_table("delivery_report.sqlite", "delivery_report")
        self.deliveries_by_id: Dict[str, Dict[str, Any]] = {}
        self.deliveries_by_scope: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.deliveries_by_ad: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for d in self.deliveries_list:
            self.deliveries_by_id[d["delivery_id"]] = d
            self.deliveries_by_scope[d["scope_id"]].append(d)
            self.deliveries_by_ad[d["ad_id"]].append(d)

        # Outcomes
        self.outcomes_list = self._load_table("outcome_reports.sqlite", "outcome_reports")
        self.outcomes_by_delivery: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for o in self.outcomes_list:
            self.outcomes_by_delivery[o["delivery_id"]].append(o)

        # Secondary reports
        self.secondaries_list = self._load_table("secondary_reports.sqlite", "secondary_reports")
        self.secondaries_by_delivery: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for s in self.secondaries_list:
            self.secondaries_by_delivery[s["delivery_id"]].append(s)

        # Ad limits
        self.ad_limits_list = self._load_table("ad_limits.sqlite", "ad_limits")
        self.ad_limits_by_scope_ad: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        self.ad_limits_by_scope: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for lim in self.ad_limits_list:
            self.ad_limits_by_scope_ad[(lim["scope_id"], lim["ad_id"])].append(lim)
            self.ad_limits_by_scope[lim["scope_id"]].append(lim)

        # A/B tests
        self.ab_tests_list = self._load_table("ab_tests.sqlite", "ab_tests")
        self.ab_tests_by_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.ab_comp_ids_by_delivery: Dict[str, set] = defaultdict(set)
        for row in self.ab_tests_list:
            self.ab_tests_by_id[row["comparison_id"]].append(row)
            self.ab_comp_ids_by_delivery[row["delivery_id"]].add(row["comparison_id"])

        # Video segment metrics
        self.video_segments_list = self._load_table("video_segment_metrics.sqlite", "video_segment_metrics")
        self.video_segments_by_delivery: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for v in self.video_segments_list:
            self.video_segments_by_delivery[v["delivery_id"]].append(v)

    def get_requests(self, split: str = "scored") -> List[Dict[str, Any]]:
        if split == "sample":
            return list(self.sample_requests)
        if split == "scored":
            return list(self.scored_requests)
        raise ValueError(f"Unknown split: {split}")

    def load_case_evidence(self, case_id: str, request_override: Optional[Dict[str, Any]] = None) -> CaseEvidence:
        req = dict(request_override or self.requests_by_id[case_id])
        as_of = req["as_of"]
        campaign_id = req["campaign_id"]
        brief_filename, brief_text = self.briefs_by_campaign.get(campaign_id, ("", ""))

        scopes = list(self.scopes_by_case.get(case_id, []))
        eligible_scopes = [s for s in scopes if s["eligible"] == 1]
        ineligible_scopes = [s for s in scopes if s["eligible"] == 0]

        future_counts: Dict[str, int] = defaultdict(int)
        valid_ids = {case_id, campaign_id}

        deliveries_by_scope: Dict[str, List[Dict[str, Any]]] = {}
        case_delivery_ids: set = set()
        used_ad_ids: set = set()

        for s in scopes:
            sid = s["scope_id"]
            valid_ids.add(sid)
            vis_dels = []
            for d in self.deliveries_by_scope.get(sid, []):
                if d["delivery_date"] <= as_of:
                    vis_dels.append(d)
                    case_delivery_ids.add(d["delivery_id"])
                    used_ad_ids.add(d["ad_id"])
                    valid_ids.add(d["delivery_id"])
                    valid_ids.add(d["ad_id"])
                else:
                    future_counts["delivery_report"] += 1
            deliveries_by_scope[sid] = sorted(vis_dels, key=lambda x: (x["delivery_date"], x["delivery_id"]))

        # Also pull peer deliveries explicitly named in question or belonging to campaign peer ads
        question_text = req.get("question", "")
        named_deliveries = set(re.findall(r"\bdelivery_\d+\b", question_text))
        campaign_all_ads = self.ads_by_campaign.get(campaign_id, [])
        campaign_ads = [a for a in campaign_all_ads if a["ad_source"] == "campaign"]
        peer_ads = [a for a in campaign_all_ads if a["ad_source"] == "peer"]
        for a in campaign_all_ads:
            valid_ids.add(a["ad_id"])

        peer_delivery_ids: set = set()
        for did in named_deliveries:
            d = self.deliveries_by_id.get(did)
            if d and d["delivery_date"] <= as_of:
                peer_delivery_ids.add(did)
        for pa in peer_ads:
            for d in self.deliveries_by_ad.get(pa["ad_id"], []):
                if d["delivery_date"] <= as_of:
                    peer_delivery_ids.add(d["delivery_id"])
        peer_delivery_ids -= case_delivery_ids

        peer_deliveries: List[Dict[str, Any]] = []
        for did in sorted(peer_delivery_ids):
            d = self.deliveries_by_id[did]
            sc = self.scopes_by_id.get(d["scope_id"])
            ad = self.ads_by_id.get(d["ad_id"])
            peer_deliveries.append({
                "delivery": d,
                "scope": sc,
                "ad": ad,
                "explicitly_referenced": did in named_deliveries,
            })
            valid_ids.add(did)
            if sc:
                valid_ids.add(sc["scope_id"])
            if ad:
                valid_ids.add(ad["ad_id"])

        # Visible A/B tests touching any delivery of this case
        relevant_comp_ids: set = set()
        for did in case_delivery_ids:
            relevant_comp_ids.update(self.ab_comp_ids_by_delivery.get(did, set()))

        ab_tests_by_id: Dict[str, List[Dict[str, Any]]] = {}
        extra_ab_delivery_ids: set = set()
        for comp_id in sorted(relevant_comp_ids):
            rows = self.ab_tests_by_id[comp_id]
            vis_rows = [r for r in rows if r["reported_on"] <= as_of]
            future_counts["ab_tests"] += len(rows) - len(vis_rows)
            if vis_rows:
                ab_tests_by_id[comp_id] = sorted(vis_rows, key=lambda x: (x["arm_id"], x["delivery_id"]))
                valid_ids.add(comp_id)
                for r in vis_rows:
                    valid_ids.add(r["arm_id"])
                    if r["delivery_id"] not in case_delivery_ids:
                        d_ext = self.deliveries_by_id.get(r["delivery_id"])
                        if d_ext and d_ext["delivery_date"] <= as_of:
                            extra_ab_delivery_ids.add(r["delivery_id"])
                            valid_ids.add(r["delivery_id"])
                            valid_ids.add(d_ext["scope_id"])
                            valid_ids.add(d_ext["ad_id"])

        all_relevant_delivery_ids = case_delivery_ids | peer_delivery_ids | extra_ab_delivery_ids

        # Outcomes & secondary reports filtered strictly by reported_on <= as_of
        outcomes_by_delivery: Dict[str, List[Dict[str, Any]]] = {}
        latest_outcome: Dict[Tuple[str, str], Dict[str, Any]] = {}
        secondaries_by_delivery: Dict[str, List[Dict[str, Any]]] = {}
        latest_secondary: Dict[Tuple[str, str], Dict[str, Any]] = {}
        video_segments_by_delivery: Dict[str, List[Dict[str, Any]]] = {}

        for did in sorted(all_relevant_delivery_ids):
            # Outcomes
            all_o = self.outcomes_by_delivery.get(did, [])
            vis_o = [o for o in all_o if o["reported_on"] <= as_of]
            future_counts["outcome_reports"] += len(all_o) - len(vis_o)
            vis_o.sort(key=lambda x: (x["reported_on"], x["report_id"]))
            outcomes_by_delivery[did] = vis_o
            for o in vis_o:
                valid_ids.add(o["report_id"])
                latest_outcome[(did, o["event"])] = o

            # Secondaries
            all_s = self.secondaries_by_delivery.get(did, [])
            vis_s = [s for s in all_s if s["reported_on"] <= as_of]
            future_counts["secondary_reports"] += len(all_s) - len(vis_s)
            vis_s.sort(key=lambda x: (x["reported_on"], x["report_id"]))
            secondaries_by_delivery[did] = vis_s
            for s in vis_s:
                valid_ids.add(s["report_id"])
                latest_secondary[(did, s["metric"])] = s

            # Video segments
            all_v = self.video_segments_by_delivery.get(did, [])
            vis_v = [v for v in all_v if v["reported_on"] <= as_of]
            future_counts["video_segment_metrics"] += len(all_v) - len(vis_v)
            vis_v.sort(key=lambda x: (x["segment_start_ms"], x["segment_end_ms"], x["segment_report_id"]))
            if vis_v:
                video_segments_by_delivery[did] = vis_v
                for v in vis_v:
                    valid_ids.add(v["segment_report_id"])

        # Ad limits: strictly reported_on <= as_of; active limit requires effective_on <= as_of
        visible_ad_limits: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        active_ad_limit: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for s in scopes:
            sid = s["scope_id"]
            by_ad: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for lim in self.ad_limits_by_scope.get(sid, []):
                by_ad[lim["ad_id"]].append(lim)
            for aid, lims in by_ad.items():
                vis = [l for l in lims if l["reported_on"] <= as_of]
                future_counts["ad_limits"] += len(lims) - len(vis)
                if not vis:
                    continue
                vis.sort(key=lambda x: (x["effective_on"], x["reported_on"], x["limit_id"]))
                visible_ad_limits[(sid, aid)] = vis
                for l in vis:
                    valid_ids.add(l["limit_id"])
                eff = [l for l in vis if l["effective_on"] <= as_of]
                if eff:
                    active_ad_limit[(sid, aid)] = eff[-1]

        # Collect relevant ads map
        ads_subset: Dict[str, Dict[str, Any]] = {}
        for a in campaign_all_ads:
            ads_subset[a["ad_id"]] = a
        for aid in used_ad_ids:
            if aid in self.ads_by_id:
                ads_subset[aid] = self.ads_by_id[aid]
        for pd in peer_deliveries:
            if pd["ad"]:
                ads_subset[pd["ad"]["ad_id"]] = pd["ad"]

        return CaseEvidence(
            case_id=case_id,
            request=req,
            as_of=as_of,
            campaign_id=campaign_id,
            brief_filename=brief_filename,
            brief_text=brief_text,
            scopes=scopes,
            eligible_scopes=eligible_scopes,
            ineligible_scopes=ineligible_scopes,
            deliveries_by_scope=deliveries_by_scope,
            ads_by_id=ads_subset,
            campaign_ads=campaign_ads,
            peer_ads=peer_ads,
            outcomes_by_delivery=outcomes_by_delivery,
            latest_outcome_by_delivery_event=latest_outcome,
            secondaries_by_delivery=secondaries_by_delivery,
            latest_secondary_by_delivery_metric=latest_secondary,
            visible_ad_limits=visible_ad_limits,
            active_ad_limit=active_ad_limit,
            ab_tests_by_id=ab_tests_by_id,
            video_segments_by_delivery=video_segments_by_delivery,
            peer_deliveries=peer_deliveries,
            valid_source_ids=valid_ids,
            filtered_future_counts=dict(future_counts),
        )
