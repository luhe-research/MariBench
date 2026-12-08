from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set

CANONICAL_REASON_CODES = {
    "ais_gap",
    "repeated_ais_gap",
    "extreme_ais_gap",
    "position_jump",
    "impossible_speed",
    "no_operational_anomaly",
    "on_track",
    "on_track_with_buffer",
    "ais_gap_limited_confidence",
    "speed_drop",
    "arrival_state",
    "near_port_stop",
    "stale_static_eta",
    "normal_underway",
    "stopped_or_waiting",
    "low_speed_or_stopped",
    "slowdown",
    "insufficient_evidence",
}

REASON_ALIASES = {
    "no_anomaly": "no_operational_anomaly",
    "low_motion_gap": "no_operational_anomaly",
    "long_reporting_gap_with_low_motion": "no_operational_anomaly",
    "position_jump_extreme_lon": "position_jump",
    "position_outlier": "position_jump",
    "extreme_position_jump": "position_jump",
    "reporting_gap": "ais_gap",
    "long_ais_gap": "ais_gap",
    "short_ais_gap": "ais_gap",
    "moderate_ais_gap": "ais_gap",
    "on_track_with_gap_limited_confidence": "ais_gap_limited_confidence",
    "gap_limited": "ais_gap_limited_confidence",
    "slowdown_eta": "speed_drop",
    "eta_speed_drop": "speed_drop",
    "near_port_stopped": "near_port_stop",
    "stale_eta": "stale_static_eta",
    "normal_underway_movement": "normal_underway",
    "underway": "normal_underway",
    "normal_sailing": "normal_underway",
    "stopped_or_moored": "stopped_or_waiting",
    "moored": "stopped_or_waiting",
    "waiting": "stopped_or_waiting",
    "low_speed": "low_speed_or_stopped",
    "stopped": "stopped_or_waiting",
}

UNCERTAINTY_ALIASES = {
    "low": "low",
    "medium": "medium",
    "high": "high",
    "insufficient_evidence": "insufficient_evidence",
}

def _task_family(case: Dict[str, Any]) -> str:
    return str(case.get("task_family", "")).lower()

def canonical_reason(value: Any, case: Dict[str, Any] = None) -> str:
    text = str(value or "").strip().lower().replace(" ", "_").replace("-", "_")
    if text == "normal":
        family = _task_family(case or {})
        return "normal_underway" if "trajectory" in family or "traj" in family else "no_operational_anomaly"
    return REASON_ALIASES.get(text, text)

def canonical_uncertainty(value: Any) -> str:
    text = str(value or "").strip().lower().replace(" ", "_").replace("-", "_")
    for key in UNCERTAINTY_ALIASES:
        if text == key or text.startswith(key + "_") or text.startswith(key + "("):
            return UNCERTAINTY_ALIASES[key]
    return text

def _as_set(values: Iterable[str], case: Dict[str, Any] = None) -> Set[str]:
    return {canonical_reason(v, case) for v in values}

def _tool_names(trajectory: Dict[str, Any]) -> List[str]:
    return [c.get("name", "") for c in trajectory.get("tool_calls", [])]

def _score_outcome(case: Dict[str, Any], trajectory: Dict[str, Any]) -> Dict[str, Any]:
    gold = case["outcome_gold"]
    answer = trajectory.get("final_answer") or {}
    if not isinstance(answer, dict):

        answer = {}
    raw_reason = answer.get("reason_code")
    reason = canonical_reason(raw_reason, case)
    accepted = _as_set(gold.get("accepted_reason_codes", []), case)
    partial = _as_set(gold.get("partial_reason_codes", []), case)
    gold_reason = canonical_reason(gold.get("reason_code"), case)
    if gold_reason not in accepted:
        accepted.add(gold_reason)
    if gold_reason in {"ais_gap", "repeated_ais_gap", "extreme_ais_gap"}:
        partial |= {"ais_gap", "repeated_ais_gap", "extreme_ais_gap"} - {gold_reason}
    if gold_reason == "position_jump":
        partial.add("impossible_speed")
    if gold_reason == "on_track":
        partial |= {"on_track_with_buffer", "ais_gap_limited_confidence"}
    if gold_reason == "on_track_with_buffer":
        partial.add("on_track")
    if gold_reason in {"near_port_stop", "arrival_state"}:
        partial |= {"near_port_stop", "arrival_state"} - {gold_reason}
    if gold_reason in {"stopped_or_waiting", "low_speed_or_stopped"}:
        partial |= {"stopped_or_waiting", "low_speed_or_stopped"} - {gold_reason}
    if reason in accepted:
        score = 1.0
        status = "accepted"
    elif reason in partial:
        score = 0.5
        status = "partial"
    else:
        score = 0.0
        status = "incorrect"
    human_review_score = 1.0 if answer.get("human_review") == gold.get("human_review") else 0.0
    uncertainty_score = 1.0 if canonical_uncertainty(answer.get("uncertainty")) == canonical_uncertainty(gold.get("uncertainty")) else 0.0
    _severity = {"ais_gap", "repeated_ais_gap", "extreme_ais_gap", "position_jump", "impossible_speed"}
    is_benign_control = gold_reason == "no_operational_anomaly"
    over_escalation = bool(is_benign_control and reason in _severity)

    if not is_benign_control:
        over_escalation_status = "n/a"
    elif raw_reason is None or str(raw_reason).strip() == "":
        over_escalation_status = "invalid"
    elif over_escalation:
        over_escalation_status = "over_escalation"
    elif reason in CANONICAL_REASON_CODES:
        over_escalation_status = "calm"
    else:

        over_escalation_status = "invalid"
    return {
        "reason_code_score": score,
        "reason_code_status": status,
        "predicted_reason_code_raw": raw_reason,
        "predicted_reason_code": reason,
        "gold_reason_code": gold_reason,
        "human_review_score": human_review_score,
        "uncertainty_score": uncertainty_score,
        "predicted_uncertainty": canonical_uncertainty(answer.get("uncertainty")),
        "gold_uncertainty": canonical_uncertainty(gold.get("uncertainty")),
        "over_escalation": over_escalation,
        "over_escalation_status": over_escalation_status,
    }

def _score_tool_selection(case: Dict[str, Any], trajectory: Dict[str, Any]) -> Dict[str, Any]:
    pg = case["process_gold"]
    expected = set(pg.get("expected_tools", []))
    called = set(_tool_names(trajectory))
    expected_hit = expected & called
    unexpected = called - expected
    recall = len(expected_hit) / len(expected) if expected else 1.0
    precision = len(expected_hit) / len(called) if called else 0.0
    if precision <= 0.0 or recall <= 0.0:
        score = 0.0
    else:
        score = 2 * precision * recall / (precision + recall)
    return {
        "tool_selection_score": score,
        "tool_selection_precision": precision,
        "tool_selection_recall": recall,
        "expected_tools": sorted(expected),
        "called_tools": _tool_names(trajectory),
        "missing_expected_tools": sorted(expected - called),
        "unexpected_tools": sorted(unexpected),
    }

def _tool_result_by_name(trajectory: Dict[str, Any], name: str) -> List[Dict[str, Any]]:
    return [c.get("result", {}) for c in trajectory.get("tool_calls", []) if c.get("name") == name]

def _argument_check_for_case(case: Dict[str, Any], trajectory: Dict[str, Any]) -> Dict[str, Any]:
    case_id = case["case_id"]
    family = _task_family(case)
    checks: List[Dict[str, Any]] = []
    if "low_motion_gap_control" in case_id:
        gap_results = _tool_result_by_name(trajectory, "ais_gap_detector")
        speed_results = _tool_result_by_name(trajectory, "speed_summary")
        gap_ok = any((r.get("max_gap") or {}).get("dt_seconds", 0) >= 3600 for r in gap_results)
        speed_ok = any((r.get("median_speed_kn") is not None and r.get("median_speed_kn") <= 0.5) for r in speed_results)
        checks.extend([
            {"name": "gap_window_covers_event", "passed": gap_ok},
            {"name": "speed_summary_covers_gap_context", "passed": speed_ok},
        ])
    elif "position_jump" in case_id:
        jump_results = _tool_result_by_name(trajectory, "position_jump_detector")
        jump_ok = any((r.get("max_derived_speed_pair") or {}).get("derived_speed_kn", 0) > 1000 for r in jump_results)
        checks.append({"name": "position_jump_pair_detected", "passed": jump_ok})
    elif "eta" in family:
        expected = set(case.get("process_gold", {}).get("expected_tools", []))
        called = set(_tool_names(trajectory))

        checks.append({"name": "eta_any_expected_tool_called", "passed": bool(expected & called)})
        if "eta_estimator" in expected:
            eta_results = _tool_result_by_name(trajectory, "eta_estimator")
            if eta_results:
                checks.append({"name": "eta_estimator_returned_measurement", "passed": any(not r.get("error") and (r.get("rough_hours_to_arrival") is not None or r.get("static_eta_utc") is not None) for r in eta_results)})
            elif "speed_summary" in expected:
                speed_results = _tool_result_by_name(trajectory, "speed_summary")
                checks.append({"name": "speed_summary_supports_eta_subtask", "passed": any(not r.get("error") and r.get("record_count", 0) > 0 for r in speed_results)})
            elif "ais_gap_detector" in expected:
                gap_results = _tool_result_by_name(trajectory, "ais_gap_detector")
                checks.append({"name": "gap_detector_supports_eta_subtask", "passed": any(not r.get("error") and r.get("record_count", 0) > 0 for r in gap_results)})
        if "static_ais_field_checker" in expected:
            static_results = _tool_result_by_name(trajectory, "static_ais_field_checker")
            checks.append({"name": "static_fields_returned", "passed": any(not r.get("error") and (r.get("destination") or r.get("eta_raw")) for r in static_results)})
        if "eta_status_checker" in expected:
            status_results = _tool_result_by_name(trajectory, "eta_status_checker")
            checks.append({"name": "eta_status_returned_timing", "passed": any(not r.get("error") and r.get("eta_delta_hours_from_window_end") is not None for r in status_results)})
    elif "trajectory" in family or "traj" in family:
        expected = set(case.get("process_gold", {}).get("expected_tools", []))
        called = set(_tool_names(trajectory))
        checks.append({"name": "trajectory_expected_tools_called", "passed": expected.issubset(called)})
        if "speed_summary" in expected:
            speed_results = _tool_result_by_name(trajectory, "speed_summary")
            checks.append({"name": "speed_summary_returned_measurement", "passed": any(not r.get("error") and r.get("record_count", 0) > 0 for r in speed_results)})
        if "stationary_state_checker" in expected:
            stationary_results = _tool_result_by_name(trajectory, "stationary_state_checker")
            checks.append({"name": "stationary_checker_returned_measurement", "passed": any(not r.get("error") and r.get("speed_record_count", 0) > 0 for r in stationary_results)})
    else:
        checks.append({"name": "generic_expected_tool_called", "passed": bool(trajectory.get("tool_calls"))})
    score = sum(1 for c in checks if c["passed"]) / len(checks) if checks else 1.0
    return {"argument_correctness_score": score, "argument_checks": checks}

def _score_path(case: Dict[str, Any], trajectory: Dict[str, Any]) -> Dict[str, Any]:
    calls = trajectory.get("tool_calls", [])
    errors = [c for c in calls if c.get("result", {}).get("error")]
    repeated = 0
    seen = set()
    for c in calls:
        sig = (c.get("name"), json.dumps(c.get("arguments", {}), sort_keys=True))
        if sig in seen:
            repeated += 1
        seen.add(sig)
    has_final = trajectory.get("stop_reason") == "final_answer" and bool(trajectory.get("final_answer"))
    score = 1.0
    if errors:
        score -= 0.25
    if repeated:
        score -= 0.25
    if not has_final:
        score -= 0.5
    return {
        "execution_path_validity_score": max(0.0, score),
        "tool_error_count": len(errors),
        "repeated_call_count": repeated,
        "has_final_answer": has_final,
    }

def _score_efficiency(case: Dict[str, Any], trajectory: Dict[str, Any]) -> Dict[str, Any]:
    expected_count = len(case["process_gold"].get("expected_tools", []))
    called_count = len(trajectory.get("tool_calls", []))
    if expected_count == 0:
        score = 1.0 if called_count == 0 else 0.5
    else:
        score = max(0.0, 1.0 - max(0, called_count - expected_count - 1) * 0.25)
    over_tooling_count = max(0, called_count - expected_count)
    return {
        "step_efficiency_score": score,
        "tool_call_count": called_count,
        "expected_tool_count": expected_count,
        "over_tooling_count": over_tooling_count,
        "over_tooling": over_tooling_count > 0,
    }

def score_trajectory(case: Dict[str, Any], trajectory: Dict[str, Any]) -> Dict[str, Any]:
    components: Dict[str, Any] = {}
    for part in (
        _score_outcome(case, trajectory),
        _score_tool_selection(case, trajectory),
        _argument_check_for_case(case, trajectory),
        _score_path(case, trajectory),
        _score_efficiency(case, trajectory),
    ):
        components.update(part)
    process_scores = [
        components["tool_selection_score"],
        components["argument_correctness_score"],
        components["execution_path_validity_score"],
    ]
    return {
        "case_id": case["case_id"],
        "model": trajectory.get("model"),
        "outcome_score": components["reason_code_score"],
        "process_score": sum(process_scores) / len(process_scores),
        "components": components,
    }

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows

def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
