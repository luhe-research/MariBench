from __future__ import annotations

import argparse
import json
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

PROJECT_DIR = Path(__file__).resolve().parents[1]
PKG_ROOT = PROJECT_DIR
DEFAULT_CASES = PKG_ROOT / "data" / "cases" / "l1_grounding_380.jsonl"
DEFAULT_OUT = PKG_ROOT / "results" / "l1_scored.jsonl"

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")

def _decimal_places(value: Any) -> int:
    text = str(value)
    return len(text.split(".", 1)[1]) if "." in text else 0

def _round_like(value: Any, gold: Any) -> Any:
    if value is None or value == "":
        return None
    places = _decimal_places(gold)
    quant = Decimal("1") if places == 0 else Decimal("1").scaleb(-places)
    return str(Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP))

def _round_places(value: Any, places: int) -> Optional[str]:
    if value is None or value == "":
        return None
    quant = Decimal("1") if places == 0 else Decimal("1").scaleb(-places)
    try:
        return str(Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP))
    except Exception:
        match = re.search(r"-?\d+(?:\.\d+)?", str(value))
        return str(Decimal(match.group(0)).quantize(quant, rounding=ROUND_HALF_UP)) if match else None

def _canon_key(k: Any) -> str:
    try:
        f = float(k)
        return str(int(f)) if f == int(f) else str(f)
    except (TypeError, ValueError):
        return str(k).strip()

def _safe_int(v: Any) -> Any:
    try:
        return int(v)
    except (TypeError, ValueError):
        if isinstance(v, (dict, list)):
            return None
        m = re.search(r"-?\d+", str(v))
        return int(m.group(0)) if m else None

def _parse_dict(value: Any) -> Dict[str, int]:
    if isinstance(value, dict):
        return {_canon_key(k): _safe_int(v) for k, v in value.items() if _safe_int(v) is not None}
    if value in (None, ""):
        return {}
    if isinstance(value, str):
        try:
            return {_canon_key(k): int(v) for k, v in json.loads(value).items()}
        except Exception:
            pairs = re.findall(r"['\"]?([0-9.]+)['\"]?\s*:\s*([0-9]+)", value)
            return {_canon_key(k): int(v) for k, v in pairs}
    return {}

def _normalize(value: Any, kind: str, gold: Any = None) -> Any:
    if kind == "dict":
        return _parse_dict(value)
    if kind == "integer":
        if value in (None, ""):
            return None
        try:
            return int(float(value))
        except (TypeError, ValueError):
            match = re.search(r"-?\d+(?:\.\d+)?", str(value))
            return int(float(match.group(0))) if match else None
    if kind == "number":
        try:
            return _round_like(value, gold)
        except Exception:
            match = re.search(r"-?\d+(?:\.\d+)?", str(value))
            return _round_like(match.group(0), gold) if match else None
    if value is None:
        return ""
    return str(value).strip().lower()

def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        try:
            parsed = json.loads(fenced.group(1))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass
    loose = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if loose:
        try:
            parsed = json.loads(loose.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass
    return None

def final_answer_payload(traj: Dict[str, Any]) -> Dict[str, Any]:
    answer = traj.get("final_answer")
    if isinstance(answer, dict):
        nested = answer.get("final_answer")
        if isinstance(nested, dict):
            return nested
        if isinstance(nested, str):
            parsed = _extract_json_object(nested)
            if parsed is not None:
                return parsed
        return answer
    if isinstance(answer, str):
        return _extract_json_object(answer) or {"final_answer": answer}
    return {}

def _value_from_payload(payload: Dict[str, Any], name: str) -> Any:
    if name in payload:
        return payload[name]
    evidence = payload.get("evidence")
    if isinstance(evidence, dict) and name in evidence:
        return evidence[name]

    nested = payload.get("final_answer")
    if isinstance(nested, dict) and name in nested:
        return nested[name]
    if isinstance(nested, str):
        parsed = _extract_json_object(nested)
        if parsed and name in parsed:
            return parsed[name]
    return None

def score_case(case: Dict[str, Any], traj: Dict[str, Any]) -> Dict[str, Any]:
    payload = final_answer_payload(traj)
    comparisons = []
    all_match = True
    for field in case["outcome_gold"]["answer_fields"]:
        name = field["name"]
        kind = field["type"]
        gold = field["value"]
        pred = _value_from_payload(payload, name)
        if kind == "number":

            pred_places = _decimal_places(pred) if pred not in (None, "") else _decimal_places(gold)
            places = min(_decimal_places(gold), pred_places)
            norm_gold = _round_places(gold, places)
            norm_pred = _round_places(pred, places)
        else:
            norm_gold = _normalize(gold, kind, gold)
            norm_pred = _normalize(pred, kind, gold)
        match = (norm_pred is not None) and (norm_gold == norm_pred)
        all_match = all_match and match
        comparisons.append(
            {
                "field": name,
                "type": kind,
                "gold": gold,
                "predicted": pred,
                "normalized_gold": norm_gold,
                "normalized_predicted": norm_pred,
                "match": match,
            }
        )
    expected = set(case.get("process_gold", {}).get("expected_tools", []))
    called = {call.get("name") for call in traj.get("tool_calls", [])}
    return {
        "grounding_correct": all_match,
        "tool_called": bool(expected & called),
        "expected_tools": sorted(expected),
        "called_tools": sorted(tool for tool in called if tool),
        "field_comparisons": comparisons,
        "parsed_final_answer": payload,
    }

def load_cases(path: Path) -> Dict[str, Dict[str, Any]]:
    cases = {}
    for case in load_jsonl(path):
        cases[case["case_id"]] = case
    return cases

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--trajectories", type=Path, required=True)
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
        score = score_case(case, traj)
        scored.append(
            {
                "case_id": case_id,
                "source_l2_case_id": case.get("source_l2_case_id"),
                "source_l2_task_family": case.get("source_l2_task_family"),
                "source_l2_task_subtype": case.get("source_l2_task_subtype"),
                "task_family": case.get("task_family"),
                "task_subtype": case.get("task_subtype"),
                "metric_slice": case.get("metric_slice"),
                **score,
                "trajectory_path": str(args.trajectories),
            }
        )
    write_jsonl(args.out, scored)
    print(
        json.dumps(
            {
                "rows": len(scored),
                "missing_cases": missing,
                "grounding_correct": sum(1 for row in scored if row["grounding_correct"]),
                "tool_called": sum(1 for row in scored if row["tool_called"]),
                "out": str(args.out),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

if __name__ == "__main__":
    main()
