from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set

PROJECT_DIR = Path(__file__).resolve().parents[1]
PKG_ROOT = PROJECT_DIR
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from maribench.harness import AgentConfig, run_agent

DEFAULT_CASES = [
    PKG_ROOT / "data" / "cases" / "l2_anomaly_168.jsonl",
    PKG_ROOT / "data" / "cases" / "l2_eta_112.jsonl",
    PKG_ROOT / "data" / "cases" / "l2_trajectory_100.jsonl",
]
DEFAULT_OUT = PKG_ROOT / "results" / "l2_trajectories.jsonl"
DEFAULT_MANIFEST = PKG_ROOT / "results" / "l2_run_manifest.jsonl"
DEFAULT_ENV = Path.home() / ".config" / "maribench" / "openai.env"

def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, value = text.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows

def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()

def usage_total(trajectory: Dict[str, Any]) -> Dict[str, int]:
    usage = trajectory.get("usage_total") or {}
    return {
        "input_tokens": int(usage.get("input_tokens") or 0),
        "output_tokens": int(usage.get("output_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
    }

def add_usage(a: Dict[str, int], b: Dict[str, int]) -> None:
    a["input_tokens"] += int(b.get("input_tokens") or 0)
    a["output_tokens"] += int(b.get("output_tokens") or 0)
    a["total_tokens"] += int(b.get("total_tokens") or 0)

def safe_run_id(model: str) -> str:
    return "l2_" + "".join(ch if ch.isalnum() else "_" for ch in model.lower()).strip("_")

def completed_case_ids(out: Path, manifest: Path, include_errors: bool = False) -> Set[str]:
    done: Set[str] = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("case_id"):
                done.add(row["case_id"])
    if include_errors and manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("status") in {"done", "error", "skipped"} and row.get("case_id"):
                done.add(row["case_id"])
    return done

def existing_resolved_models(out: Path) -> Set[str]:
    resolved: Set[str] = set()
    if not out.exists():
        return resolved
    for line in out.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        model = row.get("resolved_model") or (row.get("run_metadata") or {}).get("resolved_model")
        if model:
            resolved.add(str(model))
    return resolved

def load_cases(paths: Iterable[Path]) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for path in paths:
        for case in load_jsonl(path):
            case_id = case["case_id"]
            if case_id in seen:
                raise ValueError(f"Duplicate case_id across inputs: {case_id}")
            seen.add(case_id)
            cases.append(case)
    return cases

def run_one_with_retry(case: Dict[str, Any], provider: str, config: AgentConfig, retries: int, retry_sleep: float) -> Dict[str, Any]:
    last_error = None
    for attempt in range(retries + 1):
        try:
            trajectory = run_agent(case, provider=provider, config=config)
            trajectory["run_metadata"] = {
                "run_id": safe_run_id(config.model),
                "provider": provider,
                "model": config.model,
                "resolved_model": trajectory.get("resolved_model"),
                "tools_enabled": config.tools_enabled,
                "attempt": attempt + 1,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            return {"status": "done", "trajectory": trajectory, "attempt": attempt + 1}
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(retry_sleep * (attempt + 1))
    return {
        "status": "error",
        "attempt": retries + 1,
        "error": {
            "type": type(last_error).__name__ if last_error else "UnknownError",
            "message": str(last_error) if last_error else "",
        },
    }

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--provider", choices=["dry_run_rule_agent", "openai", "anthropic"], default="openai")
    parser.add_argument("--model", default="gpt-5-mini")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0, help="Decoding temperature. Default 0.0 (canonical deterministic run); use >0 for multi-seed robustness checks.")
    parser.add_argument("--seed", type=int, default=7, help="Sampling seed. Default 7 (canonical). Vary together with --temperature>0 for run-to-run robustness checks.")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry-sleep", type=float, default=5.0)
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test limit.")
    parser.add_argument("--no-tools", action="store_true", help="Run a no-tool single-answer baseline without exposing tool schemas.")
    parser.add_argument("--no-summary", action="store_true", help="Hide record_count/time_window/static/derived_feature_summary from prompts and require tool-derived evidence.")
    parser.add_argument("--include-errors-as-complete", action="store_true", help="Skip previous error cases on resume instead of retrying them.")
    args = parser.parse_args()

    load_env_file(args.env_file)
    cases = load_cases(args.cases)
    if args.limit is not None:
        cases = cases[: args.limit]
    completed = completed_case_ids(args.out, args.manifest, include_errors=args.include_errors_as_complete)
    config = AgentConfig(model=args.model, temperature=args.temperature, seed=args.seed, max_steps=args.max_steps, tools_enabled=not args.no_tools, hide_summary=args.no_summary)

    started_at = datetime.now(timezone.utc).isoformat()
    total = len(cases)
    skipped = 0
    done = 0
    error = 0
    run_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    resolved_models: Set[str] = existing_resolved_models(args.out)
    append_jsonl(
        args.manifest,
        {
            "status": "run_start",
            "provider": args.provider,
            "model": args.model,
            "run_date_utc": started_at,
            "tools_enabled": config.tools_enabled,
            "hide_summary": config.hide_summary,
            "total_cases": total,
            "out": str(args.out),
            "manifest": str(args.manifest),
        },
    )
    for idx, case in enumerate(cases, start=1):
        case_id = case["case_id"]
        if case_id in completed:
            skipped += 1
            append_jsonl(
                args.manifest,
                {
                    "case_id": case_id,
                    "status": "skipped",
                    "reason": "checkpoint_exists",
                    "model": args.model,
                    "provider": args.provider,
                    "tools_enabled": config.tools_enabled,
                    "hide_summary": config.hide_summary,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
            continue
        result = run_one_with_retry(case, args.provider, config, args.retries, args.retry_sleep)
        trajectory = result.get("trajectory") or {}
        case_usage = usage_total(trajectory)
        resolved_model = trajectory.get("resolved_model")
        if resolved_model:
            resolved_models.add(str(resolved_model))
        manifest_row = {
            "case_id": case_id,
            "status": result["status"],
            "model": args.model,
            "resolved_model": resolved_model,
            "provider": args.provider,
            "tools_enabled": config.tools_enabled,
            "hide_summary": config.hide_summary,
            "attempts": result.get("attempt"),
            "case_index": idx,
            "total_cases": total,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "usage": case_usage,
        }
        if result["status"] == "done":
            append_jsonl(args.out, result["trajectory"])
            add_usage(run_usage, case_usage)
            done += 1
        else:
            manifest_row["error"] = result.get("error", {})
            error += 1
        append_jsonl(args.manifest, manifest_row)
        print(json.dumps({"case_id": case_id, "status": result["status"], "idx": idx, "total": total}, ensure_ascii=False), flush=True)

    finished_at = datetime.now(timezone.utc).isoformat()
    append_jsonl(
        args.manifest,
        {
            "status": "run_end",
            "provider": args.provider,
            "model": args.model,
            "resolved_model": sorted(resolved_models)[0] if len(resolved_models) == 1 else None,
            "resolved_models": sorted(resolved_models),
            "tools_enabled": config.tools_enabled,
            "hide_summary": config.hide_summary,
            "started_at_utc": started_at,
            "finished_at_utc": finished_at,
            "total_input_cases": total,
            "done_this_run": done,
            "errors_this_run": error,
            "skipped_this_run": skipped,
            "usage_total_this_run": run_usage,
            "out": str(args.out),
            "manifest": str(args.manifest),
        },
    )
    print(
        json.dumps(
            {
                "started_at_utc": started_at,
                "finished_at_utc": finished_at,
                "total_input_cases": total,
                "done_this_run": done,
                "errors_this_run": error,
                "skipped_this_run": skipped,
                "tools_enabled": config.tools_enabled,
                "hide_summary": config.hide_summary,
                "resolved_model": sorted(resolved_models)[0] if len(resolved_models) == 1 else None,
                "resolved_models": sorted(resolved_models),
                "usage_total_this_run": run_usage,
                "out": str(args.out),
                "manifest": str(args.manifest),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

if __name__ == "__main__":
    main()
