from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_DIR = Path(__file__).resolve().parents[1]
PKG_ROOT = PROJECT_DIR
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from maribench.scorer import load_jsonl, score_trajectory, write_jsonl

DEFAULT_CASES = [
    PKG_ROOT / "data" / "cases" / "l2_anomaly_168.jsonl",
    PKG_ROOT / "data" / "cases" / "l2_eta_112.jsonl",
    PKG_ROOT / "data" / "cases" / "l2_trajectory_100.jsonl",
]
DEFAULT_TRAJ = PKG_ROOT / "results" / "l2_trajectories.jsonl"
DEFAULT_OUT = PKG_ROOT / "results" / "l2_scored.jsonl"

def load_cases(paths: List[Path]) -> Dict[str, Dict[str, Any]]:
    cases: Dict[str, Dict[str, Any]] = {}
    for path in paths:
        for row in load_jsonl(path):
            case_id = row["case_id"]
            if case_id in cases:
                raise ValueError(f"Duplicate case_id across inputs: {case_id}")
            cases[case_id] = row
    return cases

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--trajectories", type=Path, default=DEFAULT_TRAJ)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    cases = load_cases(args.cases)
    scored = []
    missing = []
    for traj in load_jsonl(args.trajectories):
        case_id = traj["case_id"]
        case = cases.get(case_id)
        if not case:
            missing.append(case_id)
            continue
        scored.append(
            {
                "case_id": case_id,
                "task_family": case.get("task_family"),
                "task_subtype": case.get("task_subtype"),
                "metric_slice": case.get("metric_slice"),
                "score": score_trajectory(case, traj),
                "trajectory_path": str(args.trajectories),
            }
        )
    write_jsonl(args.out, scored)
    print(json.dumps({"rows": len(scored), "missing_cases": missing, "out": str(args.out)}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
