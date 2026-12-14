"""Deterministic data, metric, A/B analysis, and constrained allocation engine."""

from .db_loader import DatasetStore, CaseEvidence
from .metrics import compute_case_metrics, parse_request_rules
from .ab_analyzer import analyze_ab_tests, analyze_peer_references, compute_test_feasibility
from .allocator import allocate_budget

__all__ = [
    "DatasetStore",
    "CaseEvidence",
    "compute_case_metrics",
    "parse_request_rules",
    "analyze_ab_tests",
    "analyze_peer_references",
    "compute_test_feasibility",
    "allocate_budget",
]
