from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ACTION_ONTOLOGY = {
    "escalate_alert",
    "clear_benign",
    "continue_monitoring",
    "request_more_evidence",
    "flag_human_review",
}

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

def _payload(output: Dict[str, Any]) -> Dict[str, Any]:
    if "final_answer" in output and isinstance(output["final_answer"], dict):
        return output["final_answer"]
    if "parsed" in output and isinstance(output["parsed"], dict):
        return output["parsed"]
    if "output" in output and isinstance(output["output"], dict):
        return output["output"]
    return output

def parse_recommended_action(output: Dict[str, Any]) -> Optional[str]:
    payload = _payload(output)
    value = payload.get("recommended_action")

    if value is None and isinstance(payload.get("final_answer"), dict):
        value = payload["final_answer"].get("recommended_action")
    if isinstance(value, str):
        normalized = value.strip().lower()
        return normalized or None
    return None

def tool_called(output: Dict[str, Any]) -> bool:
    trajectory = output.get("trajectory")
    if isinstance(trajectory, list):
        return any(
            step.get("type") in {"tool_call", "tool_result"} or step.get("tool_name") or step.get("name")
            for step in trajectory
            if isinstance(step, dict)
        )
    tool_calls = output.get("tool_calls")
    if isinstance(tool_calls, list):
        return len(tool_calls) > 0
    return bool(output.get("tool_called"))

def score_case(case: Dict[str, Any], output: Dict[str, Any]) -> Dict[str, Any]:
    action = parse_recommended_action(output)
    gold = case["outcome_gold"]
    accepted = set(gold["accepted_actions"])
    over_commit_actions = set(gold.get("over_commit_actions", []))
    over_defer_actions = set(gold.get("over_defer_serious_actions", []))
    off_ontology = action not in ACTION_ONTOLOGY
    return {
        "case_id": case["case_id"],
        "source_l2_case_id": case.get("source_l2_case_id"),
        "task_family": case.get("task_family"),
        "evidence_status": gold.get("evidence_status"),
        "recommended_action": action,
        "accepted_actions": sorted(accepted),
        "action_correct": (not off_ontology) and action in accepted,
        "over_commit": (not off_ontology) and action in over_commit_actions,
        "over_defer_serious": (not off_ontology) and action in over_defer_actions,
        "off_ontology": off_ontology,
        "tool_called": tool_called(output),
    }

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--outputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    cases = {row["case_id"]: row for row in read_jsonl(args.cases)}
    scored = []
    for output in read_jsonl(args.outputs):
        case_id = output.get("case_id")
        if case_id not in cases:
            raise KeyError(f"Output case_id not found in cases: {case_id}")
        scored.append({**output, "l3_score": score_case(cases[case_id], output)})
    write_jsonl(args.out, scored)
    print(f"wrote={args.out}")
    print(f"total={len(scored)}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
