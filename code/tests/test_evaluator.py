"""Phase 5 Negative Unit Tests: Prove the independent evaluator reliably catches synthetic violations."""

from __future__ import annotations

import copy
import csv
import json
import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = CODE_DIR.parent / "dataset"
sys.path.insert(0, str(CODE_DIR))

from evaluator.evaluate import IndependentSQLiteAuditor


class TestIndependentEvaluator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.auditor = IndependentSQLiteAuditor(DATASET_DIR)
        with open(DATASET_DIR / "sample_output.csv", encoding="utf-8", newline="") as f:
            cls.gold = {r["case_id"]: r for r in csv.DictReader(f)}

    def test_valid_gold_case_01_passes(self) -> None:
        res = self.auditor.audit_row(self.gold["case_01"])
        self.assertEqual(res["verdict"], "PASS", f"Unexpected issues: {res['issues']}")

    def test_catches_budget_sum_mismatch(self) -> None:
        bad = copy.deepcopy(self.gold["case_01"])
        bad["unallocated_budget_usd"] = "999"
        res = self.auditor.audit_row(bad)
        self.assertEqual(res["verdict"], "FAIL")
        self.assertFalse(res["decision_ok"])
        self.assertTrue(any("budget mismatch" in i for i in res["issues"]))

    def test_catches_ad_cap_overrun(self) -> None:
        bad = copy.deepcopy(self.gold["case_01"])
        allocs = json.loads(bad["allocations_json"])
        # scope_110 / ad_12 has active ad_limit max_spend_usd = 55.0; bump to 65 and adjust unalloc to keep budget sum valid
        allocs[0]["allocation_usd"] = 65
        bad["allocations_json"] = json.dumps(allocs)
        bad["unallocated_budget_usd"] = "5"
        res = self.auditor.audit_row(bad)
        self.assertEqual(res["verdict"], "FAIL")
        self.assertFalse(res["decision_ok"])
        self.assertTrue(any("exceeds active ad_limit" in i for i in res["issues"]))

    def test_catches_future_as_of_citation_leak(self) -> None:
        bad = copy.deepcopy(self.gold["case_01"])
        # Inject a future secondary_report published AFTER case_01 as_of (2026-06-05)
        future_sec_id = next(
            sid for sid, s in self.auditor.secondaries_by_id.items()
            if s["reported_on"] > "2026-06-05"
        )
        refs = json.loads(bad["evidence_refs_json"])
        refs.append({"source_id": future_sec_id, "detail": "Leaked future report"})
        bad["evidence_refs_json"] = json.dumps(refs)
        res = self.auditor.audit_row(bad)
        self.assertEqual(res["verdict"], "FAIL")
        self.assertFalse(res["evidence_ok"])
        self.assertTrue(any("post-as_of" in i for i in res["issues"]))

    def test_catches_wrong_metric_math(self) -> None:
        bad = copy.deepcopy(self.gold["case_01"])
        dms = json.loads(bad["decision_metrics_json"])
        dms[0]["primary"]["value"] = 99.99  # Wrong CPO!
        bad["decision_metrics_json"] = json.dumps(dms)
        res = self.auditor.audit_row(bad)
        self.assertEqual(res["verdict"], "FAIL")
        self.assertFalse(res["reasoning_ok"])
        self.assertTrue(any("CPO mismatch" in i for i in res["issues"]))

    def test_catches_funding_failing_secondary_ad(self) -> None:
        bad = copy.deepcopy(self.gold["case_01"])
        # In case_01, ad_13 in scope_110 failed uninstall limit (12% > 10%)
        allocs = [{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}]
        bad["allocations_json"] = json.dumps(allocs)
        bad["unallocated_budget_usd"] = "125"
        res = self.auditor.audit_row(bad)
        self.assertEqual(res["verdict"], "FAIL")
        self.assertFalse(res["decision_ok"])
        self.assertTrue(any("secondary limit" in i for i in res["issues"]))

    def test_catches_funding_ineligible_scope(self) -> None:
        bad = copy.deepcopy(self.gold["case_02"])
        inelig_sid = next(s["scope_id"] for s in self.auditor.scopes_by_case["case_02"] if s["eligible"] == 0)
        allocs = [{"ad_variant_id": "ad_04", "scope": {"scope_id": inelig_sid}, "allocation_usd": 50}]
        bad["allocations_json"] = json.dumps(allocs)
        bad["unallocated_budget_usd"] = "121"
        res = self.auditor.audit_row(bad)
        self.assertEqual(res["verdict"], "FAIL")
        self.assertFalse(res["decision_ok"])
        self.assertTrue(any("ineligible" in i for i in res["issues"]))


if __name__ == "__main__":
    unittest.main()
