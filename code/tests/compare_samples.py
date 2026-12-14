"""Phase 4 Sample Benchmark Gate: Compare generated sample_predictions.csv vs dataset/sample_output.csv."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = CODE_DIR.parent
DATASET_DIR = REPO_DIR / "dataset"
PRED_CSV = CODE_DIR / "traces" / "sample_predictions.csv"


def main() -> int:
    if not PRED_CSV.exists():
        print(f"Missing predictions file: {PRED_CSV}")
        return 1

    with open(DATASET_DIR / "sample_output.csv", encoding="utf-8", newline="") as f:
        gold = {r["case_id"]: r for r in csv.DictReader(f)}
    with open(PRED_CSV, encoding="utf-8", newline="") as f:
        pred = {r["case_id"]: r for r in csv.DictReader(f)}

    n = len(gold)
    alloc_ok = 0
    unalloc_ok = 0
    dm_exact = 0
    dm_total = 0
    crec_presence_ok = 0
    comp_presence_ok = 0
    comp_ab_id_ok = 0
    comp_ab_id_total = 0
    feas_ok = 0
    feas_total = 0
    ev_nonempty = 0

    for cid, g in gold.items():
        p = pred.get(cid)
        if not p:
            print(f"MISSING prediction for {cid}")
            continue

        ga = {(a["scope"]["scope_id"], a["ad_variant_id"]): float(a["allocation_usd"]) for a in json.loads(g["allocations_json"])}
        pa = {(a["scope"]["scope_id"], a["ad_variant_id"]): float(a["allocation_usd"]) for a in json.loads(p["allocations_json"])}
        if ga == pa:
            alloc_ok += 1
        else:
            print(f"ALLOC DIFF {cid}: pred={pa} gold={ga}")

        if abs(float(p["unallocated_budget_usd"]) - float(g["unallocated_budget_usd"])) < 1e-6:
            unalloc_ok += 1

        gdms = json.loads(g["decision_metrics_json"])
        pdms = {(d["scope"]["scope_id"], d["ad_variant_id"]): d for d in json.loads(p["decision_metrics_json"])}
        for gd in gdms:
            dm_total += 1
            pd = pdms.get((gd["scope"]["scope_id"], gd["ad_variant_id"]))
            if pd and pd["primary"]["value"] == gd["primary"]["value"] and pd["secondary"]["value"] == gd["secondary"]["value"] and pd["secondary"]["meets_limit"] == gd["secondary"]["meets_limit"]:
                dm_exact += 1

        gcr = json.loads(g["creative_recommendations_json"])
        pcr = json.loads(p["creative_recommendations_json"])
        if bool(gcr) == bool(pcr):
            crec_presence_ok += 1
        else:
            print(f"CREC PRESENCE DIFF {cid}: gold={len(gcr)} pred={len(pcr)}")

        gcp = json.loads(g["comparisons_json"])
        pcp = json.loads(p["comparisons_json"])
        if bool(gcp) == bool(pcp):
            comp_presence_ok += 1
        else:
            print(f"COMP PRESENCE DIFF {cid}: gold={len(gcp)} pred={len(pcp)}")

        for gc in gcp:
            if gc.get("status") == "analyzed":
                comp_ab_id_total += 1
                if any(pc.get("status") == "analyzed" and pc.get("comparison_id") == gc["comparison_id"] for pc in pcp):
                    comp_ab_id_ok += 1
            if "estimated_cost_usd" in gc:
                feas_total += 1
                if any(
                    pc.get("estimated_cost_usd") == gc["estimated_cost_usd"]
                    and pc.get("available_for_test_usd") == gc["available_for_test_usd"]
                    and pc.get("fits_budget") == gc["fits_budget"]
                    for pc in pcp
                ):
                    feas_ok += 1

        if len(json.loads(p["evidence_refs_json"])) > 0:
            ev_nonempty += 1

    print("\n=== PHASE 4 SAMPLE BENCHMARK (37 GOLD PLANS) ===")
    print(f"Allocations exact match:           {alloc_ok} / {n}")
    print(f"Unallocated budget exact match:    {unalloc_ok} / {n}")
    print(f"Decision metrics exact match:      {dm_exact} / {dm_total}")
    print(f"Creative recs presence alignment:  {crec_presence_ok} / {n}")
    print(f"Comparisons presence alignment:    {comp_presence_ok} / {n}")
    print(f"Completed A/B ID exact match:      {comp_ab_id_ok} / {comp_ab_id_total}")
    print(f"Test feasibility exact match:      {feas_ok} / {feas_total}")
    print(f"Non-empty valid evidence_refs:     {ev_nonempty} / {n}")

    # Spot-print rich sample outputs (case_01, case_32, case_34, case_636)
    for cid in ("case_01", "case_32", "case_34", "case_636"):
        p = pred[cid]
        print(f"\n--- Sample Spot-Check {cid} ---")
        print("  crecs:", p["creative_recommendations_json"][:300])
        print("  comps:", p["comparisons_json"][:350])
        print("  rationale:", p["rationale"])

    return 0 if (alloc_ok == n and unalloc_ok == n and dm_exact == dm_total) else 1


if __name__ == "__main__":
    raise SystemExit(main())
