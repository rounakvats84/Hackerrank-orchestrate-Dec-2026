"""Phase 2 Verification Gate: Test deterministic engine against all 37 gold plans in sample_output.csv."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = CODE_DIR.parent
DATASET_DIR = REPO_DIR / "dataset"
sys.path.insert(0, str(CODE_DIR))

from engine import (
    DatasetStore,
    allocate_budget,
    analyze_ab_tests,
    analyze_peer_references,
    compute_case_metrics,
    compute_test_feasibility,
)


def main() -> int:
    store = DatasetStore(DATASET_DIR)
    with open(DATASET_DIR / "sample_output.csv", encoding="utf-8", newline="") as f:
        gold_by_id = {row["case_id"]: row for row in csv.DictReader(f)}

    dm_total = 0
    dm_exact = 0
    alloc_exact = 0
    unalloc_exact = 0
    feas_checked = 0
    feas_exact = 0
    failures = []

    for req in store.sample_requests:
        cid = req["case_id"]
        gold = gold_by_id[cid]
        ev = store.load_case_evidence(cid)
        mres = compute_case_metrics(ev)
        ares = allocate_budget(ev, mres)

        # 1. Verify exact budget reconciliation
        alloc_sum = sum(float(a["allocation_usd"]) for a in ares["allocations"])
        budget = float(req["budget_usd"])
        assert abs((alloc_sum + float(ares["unallocated_budget_usd"])) - budget) < 1e-6, (
            f"{cid}: budget reconciliation failed: {alloc_sum} + {ares['unallocated_budget_usd']} != {budget}"
        )

        # 2. Verify unallocated_budget_usd matches gold
        gold_unalloc = float(gold["unallocated_budget_usd"])
        if abs(float(ares["unallocated_budget_usd"]) - gold_unalloc) < 1e-6:
            unalloc_exact += 1
        else:
            failures.append(f"{cid} UNALLOC: got={ares['unallocated_budget_usd']} gold={gold_unalloc}")

        # 3. Verify allocations_json matches gold (order-insensitive map of (scope_id, ad_id) -> amount)
        got_alloc_map = {
            (a["scope"]["scope_id"], a["ad_variant_id"]): float(a["allocation_usd"])
            for a in ares["allocations"]
        }
        gold_alloc_map = {
            (a["scope"]["scope_id"], a["ad_variant_id"]): float(a["allocation_usd"])
            for a in json.loads(gold["allocations_json"])
        }
        if got_alloc_map == gold_alloc_map:
            alloc_exact += 1
        else:
            failures.append(f"{cid} ALLOC: got={got_alloc_map} gold={gold_alloc_map}")

        # 4. Verify decision_metrics_json matches gold on every (scope_id, ad_id)
        got_dm_map = {
            (d["scope"]["scope_id"], d["ad_variant_id"]): d
            for d in mres["eligible_decision_metrics"]
        }
        gold_dms = json.loads(gold["decision_metrics_json"])
        for gdm in gold_dms:
            dm_total += 1
            key = (gdm["scope"]["scope_id"], gdm["ad_variant_id"])
            cdm = got_dm_map.get(key)
            if not cdm:
                failures.append(f"{cid} DM MISSING: {key}")
                continue
            ok = (
                cdm["primary"]["name"] == gdm["primary"]["name"]
                and cdm["primary"]["value"] == gdm["primary"]["value"]
                and cdm["primary"]["unit"] == gdm["primary"]["unit"]
                and cdm["primary"]["status"] == gdm["primary"]["status"]
                and cdm["secondary"]["name"] == gdm["secondary"]["name"]
                and cdm["secondary"]["value"] == gdm["secondary"]["value"]
                and cdm["secondary"]["status"] == gdm["secondary"]["status"]
                and cdm["secondary"]["meets_limit"] == gdm["secondary"]["meets_limit"]
            )
            if ok:
                dm_exact += 1
            else:
                failures.append(f"{cid} DM MISMATCH {key}: got={cdm} gold={gdm}")

        # 5. Verify test feasibility on gold comparisons that have estimated_cost_usd
        gold_comps = json.loads(gold["comparisons_json"])
        feas = compute_test_feasibility(ev, float(ares["unallocated_budget_usd"]))
        for gc in gold_comps:
            if "estimated_cost_usd" in gc:
                feas_checked += 1
                if (
                    feas is not None
                    and feas.get("estimated_cost_usd") == gc["estimated_cost_usd"]
                    and feas.get("available_for_test_usd") == gc["available_for_test_usd"]
                    and feas.get("fits_budget") == gc["fits_budget"]
                ):
                    feas_exact += 1
                else:
                    failures.append(f"{cid} FEAS MISMATCH: got={feas} gold={gc}")

        # 6. Smoke-test ab_analyzer & peer analyzer (no crashes)
        _ = analyze_ab_tests(store, ev, mres["rules"])
        _ = analyze_peer_references(store, ev, mres["rules"])

    print(f"=== PHASE 2 VERIFICATION GATE (37 GOLD SAMPLES) ===")
    print(f"Allocations exact match:     {alloc_exact} / {len(store.sample_requests)}")
    print(f"Unallocated exact match:     {unalloc_exact} / {len(store.sample_requests)}")
    print(f"Decision metrics exact:      {dm_exact} / {dm_total}")
    print(f"Test feasibility exact:      {feas_exact} / {feas_checked}")

    # Also smoke-test ALL 500 scored requests for zero crashes + budget reconciliation + special modes!
    mode_counts = {}
    scored_ok = 0
    for req in store.scored_requests:
        cid = req["case_id"]
        ev = store.load_case_evidence(cid)
        mres = compute_case_metrics(ev)
        ares = allocate_budget(ev, mres)
        alloc_sum = sum(float(a["allocation_usd"]) for a in ares["allocations"])
        budget = float(req["budget_usd"])
        assert abs((alloc_sum + float(ares["unallocated_budget_usd"])) - budget) < 1e-6, (
            f"SCORED {cid}: budget sum mismatch!"
        )
        _ = analyze_ab_tests(store, ev, mres["rules"])
        _ = analyze_peer_references(store, ev, mres["rules"])
        _ = compute_test_feasibility(ev, float(ares["unallocated_budget_usd"]))
        mode = ares["mode"]
        mode_counts[mode] = mode_counts.get(mode, 0) + 1
        scored_ok += 1

    print(f"\n=== SCORED 500 SMOKE TEST ===")
    print(f"Scored cases processed cleanly: {scored_ok} / {len(store.scored_requests)}")
    print(f"Allocation modes: {mode_counts}")

    if failures:
        print(f"\nFAILURES ({len(failures)}):")
        for fmsg in failures[:30]:
            print("  -", fmsg)
        return 1
    print("\nALL PHASE 2 VERIFICATION GATES PASSED 100%!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
