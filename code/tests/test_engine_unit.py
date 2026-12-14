"""Unit tests for Phase 2 deterministic engine: as_of cutoffs, time-versioned limits,
exclusive blocks, fixed bundles, uncertainty bounds, A/B leakage, and test feasibility."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = CODE_DIR.parent / "dataset"
sys.path.insert(0, str(CODE_DIR))

from engine import (
    DatasetStore,
    allocate_budget,
    analyze_ab_tests,
    analyze_peer_references,
    compute_case_metrics,
    compute_test_feasibility,
)


class TestDeterministicEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = DatasetStore(DATASET_DIR)

    def test_as_of_filters_future_ad_limits_and_selects_signed_handoff(self) -> None:
        # case_388 (as_of=2026-11-19) has 2026-11-16 preliminary, 2026-11-18 signed, 2026-11-20 future
        ev = self.store.load_case_evidence("case_388")
        lim = ev.active_ad_limit[("scope_1273", "ad_216")]
        self.assertEqual(lim["limit_id"], "ad-limit_915")
        self.assertEqual(lim["effective_on"], "2026-11-18")
        self.assertIn("only the English body copy", lim["reason"])
        self.assertGreaterEqual(ev.filtered_future_counts.get("ad_limits", 0), 2)

    def test_ab_ineligible_scope_leakage_detected(self) -> None:
        # case_219 has arm_02 leaking into ineligible scope_139; case_412 does NOT
        ev219 = self.store.load_case_evidence("case_219")
        m219 = compute_case_metrics(ev219)
        ab219 = analyze_ab_tests(self.store, ev219, m219["rules"])
        self.assertEqual(ab219[0]["deterministic_diff"]["causal_isolation"], "confounded_assignment")
        a219 = allocate_budget(ev219, m219)
        self.assertEqual(a219["allocations"][0]["ad_variant_id"], "ad_13")

        ev412 = self.store.load_case_evidence("case_412")
        m412 = compute_case_metrics(ev412)
        ab412 = analyze_ab_tests(self.store, ev412, m412["rules"])
        self.assertEqual(ab412[0]["deterministic_diff"]["confounders"], [])
        a412 = allocate_budget(ev412, m412)
        self.assertEqual(a412["allocations"][0]["ad_variant_id"], "ad_146")

    def test_exclusive_indivisible_block_projection_and_incentive(self) -> None:
        # case_54: max_confirmed_outcomes exclusive block (ad_41 projects 11 vs ad_42 projects 7)
        ev54 = self.store.load_case_evidence("case_54")
        m54 = compute_case_metrics(ev54)
        a54 = allocate_budget(ev54, m54)
        self.assertEqual(a54["mode"], "exclusive_block")
        self.assertEqual(len(a54["allocations"]), 1)
        self.assertEqual(a54["allocations"][0]["ad_variant_id"], "ad_41")
        self.assertEqual(a54["allocations"][0]["allocation_usd"], 150)
        self.assertEqual(a54["unallocated_budget_usd"], 10)

    def test_fixed_bundle_optimization(self) -> None:
        # case_293: budget $120, combined uninstall limit <= 10%
        ev293 = self.store.load_case_evidence("case_293")
        m293 = compute_case_metrics(ev293)
        a293 = allocate_budget(ev293, m293)
        self.assertEqual(a293["mode"], "fixed_bundle")
        # Both standalones combined = $120, 20 orders, (3+1)/(20+20)=10% <= 10%, beats bundle (17 orders)
        self.assertEqual(a293["selected_bundle"]["total_outcomes"], 20)
        self.assertEqual(a293["unallocated_budget_usd"], 0)

    def test_uncertainty_audit_worst_case_bounds(self) -> None:
        # case_642: Spanish 0/98 adjudicated out of 100, 2 unresolved -> best 0%, worst 2% <= 2%
        ev642 = self.store.load_case_evidence("case_642")
        m642 = compute_case_metrics(ev642)
        dm_es = next(d for d in m642["eligible_decision_metrics"] if d["ad_variant_id"] == "ad_191")
        self.assertEqual(dm_es["secondary"]["status"], "partial_window")
        self.assertEqual(dm_es["secondary"]["best_case_value"], 0.0)
        self.assertEqual(dm_es["secondary"]["worst_case_value"], 2.0)
        self.assertTrue(dm_es["secondary"]["meets_limit"])

    def test_test_cost_and_timeline_feasibility(self) -> None:
        # case_50: budget 166, rollout 47+68=115, unalloc=51; test cost = 2*22+6=50 <= 51;
        # start Jan 28 + 1 delivery day + 2 review days = Jan 31 <= Jan 31
        ev50 = self.store.load_case_evidence("case_50")
        m50 = compute_case_metrics(ev50)
        a50 = allocate_budget(ev50, m50)
        feas = compute_test_feasibility(ev50, float(a50["unallocated_budget_usd"]))
        self.assertIsNotNone(feas)
        self.assertEqual(feas["estimated_cost_usd"], 50.0)
        self.assertEqual(feas["available_for_test_usd"], 51.0)
        self.assertTrue(feas["fits_budget"])
        self.assertEqual(feas["result_date"], "2026-01-31")
        self.assertTrue(feas["fits_deadline"])

    def test_peer_benchmark_flagged_incomparable(self) -> None:
        ev68 = self.store.load_case_evidence("case_68")
        m68 = compute_case_metrics(ev68)
        peers = analyze_peer_references(self.store, ev68, m68["rules"])
        ref = next(p for p in peers if p["delivery_id"] == "delivery_1977")
        self.assertTrue(ref["explicitly_referenced"])
        self.assertFalse(ref["benchmark_comparable"])


if __name__ == "__main__":
    unittest.main()
