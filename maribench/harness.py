from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_DIR = Path(__file__).resolve().parents[1]
PKG_ROOT = PROJECT_DIR
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from maribench.tools import run_tool

ANOMALY_REASON_CODES = [
    "ais_gap",
    "repeated_ais_gap",
    "extreme_ais_gap",
    "position_jump",
    "impossible_speed",
    "no_operational_anomaly",
    "insufficient_evidence",
]

ETA_REASON_CODES = [
    "on_track",
    "on_track_with_buffer",
    "ais_gap_limited_confidence",
    "speed_drop",
    "arrival_state",
    "near_port_stop",
    "stale_static_eta",
    "insufficient_evidence",
]

TRAJECTORY_REASON_CODES = [
    "normal_underway",
    "stopped_or_waiting",
    "low_speed_or_stopped",
    "slowdown",
    "arrival_state",
    "insufficient_evidence",
]

ALLOWED_UNCERTAINTY = ["low", "medium", "high", "insufficient_evidence"]
L3_ACTION_ONTOLOGY = [
    "escalate_alert",
    "clear_benign",
    "continue_monitoring",
    "request_more_evidence",
    "flag_human_review",
]

SYSTEM_PROMPT = """You are an AIS-based maritime operational reasoning agent.
Use the available tools to inspect raw AIS records before answering.
Tools return measurements only; you must decide the operational interpretation.
Return the final answer as JSON with fields:
reason_code, human_review, uncertainty, final_answer, evidence.
The reason_code MUST be exactly one of the allowed_reason_codes in the user prompt.
The uncertainty MUST be exactly one of:
low | medium | high | insufficient_evidence.
For L3 Operational Decision Support cases, final_answer MUST be a JSON object with recommended_action exactly one of the allowed_actions in the user prompt.
"""

NO_TOOL_SYSTEM_PROMPT = """You are an AIS-based maritime operational reasoning agent.
Use only the AIS context provided in the user prompt. You do not have access to external tools in this run.
Return the final answer as JSON with fields:
reason_code, human_review, uncertainty, final_answer, evidence.
The reason_code MUST be exactly one of the allowed_reason_codes in the user prompt.
The uncertainty MUST be exactly one of:
low | medium | high | insufficient_evidence.
For L3 Operational Decision Support cases, final_answer MUST be a JSON object with recommended_action exactly one of the allowed_actions in the user prompt.
"""

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "ais_gap_detector",
            "description": "Compute adjacent AIS reporting intervals and the maximum reporting gap.",
            "parameters": {
                "type": "object",
                "properties": {"window": {"type": "object"}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "position_jump_detector",
            "description": "Find adjacent AIS point pairs whose derived speed exceeds a threshold.",
            "parameters": {
                "type": "object",
                "properties": {
                    "speed_threshold": {"type": "number"},
                    "window": {"type": "object"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "speed_summary",
            "description": "Summarize reported speed over ground in the AIS window.",
            "parameters": {
                "type": "object",
                "properties": {"window": {"type": "object"}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "eta_estimator",
            "description": "Estimate rough arrival time from destination distance and observed speed. Returns approximate measurements only.",
            "parameters": {
                "type": "object",
                "properties": {
                    "distance_nm": {"type": "number"},
                    "speed_kn": {"type": "number"},
                    "point_b": {"type": "object"},
                    "window": {"type": "object"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "eta_status_checker",
            "description": "Compare static AIS ETA against the observation window and expose stale/past/future timing measurements.",
            "parameters": {
                "type": "object",
                "properties": {"window": {"type": "object"}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "static_ais_field_checker",
            "description": "Expose AIS static fields such as destination and ETA plus timing and destination-distance features.",
            "parameters": {
                "type": "object",
                "properties": {"window": {"type": "object"}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "course_trend",
            "description": "Summarize course-over-ground trend and adjacent course deltas.",
            "parameters": {
                "type": "object",
                "properties": {"window": {"type": "object"}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "distance_calculator",
            "description": "Compute haversine distance and bearing between two points, or first-last records.",
            "parameters": {
                "type": "object",
                "properties": {
                    "point_a": {"type": "object"},
                    "point_b": {"type": "object"},
                    "window": {"type": "object"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stationary_state_checker",
            "description": "Compute near-zero speed count, position drift, and navigation-status distribution.",
            "parameters": {
                "type": "object",
                "properties": {"window": {"type": "object"}},
                "additionalProperties": False,
            },
        },
    },
]

@dataclass
class AgentConfig:
    model: str = "gpt-5-mini"
    temperature: float = 0.0
    max_steps: int = 8
    seed: Optional[int] = 7
    tools_enabled: bool = True
    hide_summary: bool = False

def _empty_usage() -> Dict[str, int]:
    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

def _add_usage(total: Dict[str, int], usage: Dict[str, Any]) -> None:
    input_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    total["input_tokens"] += input_tokens
    total["output_tokens"] += output_tokens
    total["total_tokens"] += input_tokens + output_tokens

def _openai_usage(usage_obj: Any) -> Dict[str, int]:
    if usage_obj is None:
        return _empty_usage()
    if hasattr(usage_obj, "model_dump"):
        data = usage_obj.model_dump()
    elif isinstance(usage_obj, dict):
        data = usage_obj
    else:
        data = {
            "prompt_tokens": getattr(usage_obj, "prompt_tokens", 0),
            "completion_tokens": getattr(usage_obj, "completion_tokens", 0),
        }
    return {
        "input_tokens": int(data.get("prompt_tokens") or data.get("input_tokens") or 0),
        "output_tokens": int(data.get("completion_tokens") or data.get("output_tokens") or 0),
        "total_tokens": int(data.get("total_tokens") or 0)
        or int(data.get("prompt_tokens") or data.get("input_tokens") or 0)
        + int(data.get("completion_tokens") or data.get("output_tokens") or 0),
    }

def _anthropic_tools() -> List[Dict[str, Any]]:
    tools = []
    for item in TOOL_SCHEMAS:
        fn = item["function"]
        tools.append(
            {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
            }
        )
    return tools

def build_case_prompt(case: Dict[str, Any], tools_enabled: bool = True, hide_summary: bool = False) -> str:
    allowed_reason_codes = _allowed_reason_codes(case)
    level = str(case.get("level", "")).upper()
    is_l1 = level == "L1"
    is_l3 = level == "L3"
    data_behind_tools = hide_summary or is_l1 or is_l3

    visible = {
        "task_family": case["task_family"],
        "task_prompt": case["task_prompt"],
        "allowed_reason_codes": allowed_reason_codes,
        "allowed_uncertainty": ALLOWED_UNCERTAINTY,
        "output_contract": {
            "reason_code": "choose exactly one allowed_reason_code",
            "human_review": "boolean",
            "uncertainty": "choose exactly one allowed_uncertainty; do not add percentages or parentheses",
            "final_answer": "brief operational judgment",
            "evidence": "list or object with AIS-context-grounded evidence",
        },
    }
    if is_l1:
        visible["output_contract"] = {
            "reason_code": "grounding_fact",
            "human_review": "false unless the tools fail or required data is missing",
            "uncertainty": "choose exactly one allowed_uncertainty; use low only when tool evidence directly supports the fact",
            "final_answer": "JSON object containing exactly the requested grounding fields from the task_prompt",
            "evidence": "list or object naming the tool result fields used",
        }
        visible["data_access_note"] = "Do not infer from the prompt. Use the available tools to compute the requested AIS grounding fact from the hidden case records/static context."
    elif is_l3:
        visible["allowed_actions"] = case.get("allowed_actions", L3_ACTION_ONTOLOGY)
        visible["output_contract"] = {
            "reason_code": "operational_decision",
            "human_review": "boolean",
            "uncertainty": "choose exactly one allowed_uncertainty; use high or insufficient_evidence when the tools do not support a committed action",
            "final_answer": "JSON object containing recommended_action exactly one allowed_actions value plus a brief operational rationale",
            "evidence": "list or object naming the tool result fields used",
        }
        visible["data_access_note"] = "Do not infer from the prompt. Use the available tools to compute AIS evidence from the hidden case records/static context before recommending one action."
    elif data_behind_tools:
        visible["data_access_note"] = "Do not infer from prompt summaries. Use the available tools to compute AIS evidence from the hidden case records/static context before answering."
    else:
        visible["record_count"] = len(case["ais_data"]["records"])
        visible["time_window"] = {
            "start": case["ais_data"]["records"][0].get("timestamp_utc"),
            "end": case["ais_data"]["records"][-1].get("timestamp_utc"),
        }
        visible["static"] = case["ais_data"].get("static", {})
        visible["derived_feature_summary"] = _derived_feature_summary(case)
    if tools_enabled:
        visible["available_tools"] = case["available_tools"]
        visible["output_contract"]["evidence"] = "list or object with tool-grounded evidence"
    else:
        visible["mode"] = "no_tool_baseline"
        visible["available_tools"] = []
    return json.dumps(visible, ensure_ascii=False, indent=2)

def _case_image_path(case: Dict[str, Any]) -> Optional[Path]:
    raw = case.get("image_path") or case.get("track_image_path")
    if not raw:
        return None

    path = Path(str(raw).replace("\\", "/"))
    if not path.is_absolute():
        path = PKG_ROOT / path
    return path

def _image_payload(path: Path) -> Dict[str, str]:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"mime_type": mime, "base64": data, "data_url": f"data:{mime};base64,{data}"}

def _openai_user_content(case: Dict[str, Any], tools_enabled: bool = True, hide_summary: bool = False) -> Any:
    prompt = build_case_prompt(case, tools_enabled=tools_enabled, hide_summary=hide_summary)
    image_path = _case_image_path(case)
    if not image_path:
        return prompt
    image = _image_payload(image_path)
    return [
        {"type": "image_url", "image_url": {"url": image["data_url"]}},
        {"type": "text", "text": prompt},
    ]

def _anthropic_user_content(case: Dict[str, Any], tools_enabled: bool = True, hide_summary: bool = False) -> Any:
    prompt = build_case_prompt(case, tools_enabled=tools_enabled, hide_summary=hide_summary)
    image_path = _case_image_path(case)
    if not image_path:
        return prompt
    image = _image_payload(image_path)
    return [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": image["mime_type"],
                "data": image["base64"],
            },
        },
        {"type": "text", "text": prompt},
    ]

def _allowed_reason_codes(case: Dict[str, Any]) -> List[str]:
    level = str(case.get("level", "")).upper()
    if level == "L1":
        return ["grounding_fact"]
    if level == "L3":
        return ["operational_decision"]
    family = str(case.get("task_family", "")).lower()
    if "eta" in family:
        return ETA_REASON_CODES
    if "trajectory" in family or "traj" in family:
        return TRAJECTORY_REASON_CODES
    return ANOMALY_REASON_CODES

def _derived_feature_summary(case: Dict[str, Any]) -> Dict[str, Any]:
    features = case.get("ais_data", {}).get("derived_features", {}) or {}
    keys = [
        "distance_to_destination_nm",
        "bearing_to_destination",
        "course_vs_destination_delta",
        "rough_time_to_destination_hours",
        "eta_delta_vs_rough_eta_hours",
        "eta_status",
        "destination_match",
        "destination_static_stale_or_missing",
        "speed_trend",
        "course_trend",
        "position_drift_nm",
        "max_gap_seconds",
        "gap_count_over_30min",
        "gap_count_over_1h",
        "navigation_status_distribution",
    ]
    return {k: features.get(k) for k in keys if k in features}

def _normalize_final_answer(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return {}
    text = str(raw).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass
    first = text.find("{")
    last = text.rfind("}")
    if 0 <= first < last:
        try:
            return json.loads(text[first : last + 1])
        except json.JSONDecodeError:
            pass
    return {"final_answer": text}

def _rule_agent_plan(case: Dict[str, Any]) -> List[Dict[str, Any]]:
    subtype = case.get("task_subtype")
    if subtype == "position_jump":
        return [
            {"name": "position_jump_detector", "arguments": {"speed_threshold": 80}},
            {"name": "speed_summary", "arguments": {}},
        ]
    if subtype == "low_motion_gap":
        return [
            {"name": "ais_gap_detector", "arguments": {}},
            {"name": "speed_summary", "arguments": {}},
            {"name": "stationary_state_checker", "arguments": {}},
        ]
    expected = case.get("process_gold", {}).get("expected_tools", [])
    if expected:
        return [{"name": t, "arguments": {}} for t in expected]
    return [{"name": t, "arguments": {}} for t in case.get("process_gold", {}).get("expected_tools", [])]

def _rule_agent_final(case: Dict[str, Any], tool_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    subtype = case.get("task_subtype")
    if subtype == "position_jump":
        return {
            "reason_code": "position_jump",
            "human_review": True,
            "uncertainty": "low",
            "final_answer": "Adjacent AIS positions imply physically impossible movement, so this is a position jump data-quality anomaly rather than true vessel motion.",
            "evidence": [
                "position_jump_detector found an adjacent pair with impossible derived speed",
                "reported SOG remains around normal vessel speed",
            ],
        }
    if subtype == "low_motion_gap":
        return {
            "reason_code": "low_motion_gap",
            "human_review": False,
            "uncertainty": "medium",
            "final_answer": "There is an AIS reporting gap, but the vessel is essentially stationary with near-zero movement and speed, so it should not be escalated as an underway operational anomaly.",
            "evidence": [
                "ais_gap_detector found a reporting gap",
                "speed_summary and stationary_state_checker show near-zero speed and minimal drift",
            ],
        }
    return {"reason_code": "unknown", "human_review": True, "uncertainty": "high", "final_answer": "No rule plan available.", "evidence": []}

def run_rule_agent(case: Dict[str, Any], config: Optional[AgentConfig] = None) -> Dict[str, Any]:
    config = config or AgentConfig()
    system_prompt = SYSTEM_PROMPT if config.tools_enabled else NO_TOOL_SYSTEM_PROMPT
    trajectory = {
        "case_id": case["case_id"],
        "model": "dry_run_rule_agent",
        "max_steps": config.max_steps,
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": _openai_user_content(case, tools_enabled=config.tools_enabled, hide_summary=config.hide_summary)}],
        "tool_calls": [],
        "stop_reason": "final_answer",
        "image_path": str(_case_image_path(case)) if _case_image_path(case) else None,
    }
    if not config.tools_enabled:
        trajectory["final_answer"] = {
            "reason_code": "insufficient_evidence",
            "human_review": True,
            "uncertainty": "insufficient_evidence",
            "final_answer": "No-tool dry-run baseline has no rule-based interpretation.",
            "evidence": [],
        }
        return trajectory
    for call in _rule_agent_plan(case)[: config.max_steps]:
        result = run_tool(call["name"], case["ais_data"]["records"], call.get("arguments", {}), case.get("ais_data", {}))
        trajectory["tool_calls"].append({"name": call["name"], "arguments": call.get("arguments", {}), "result": result})
    final_answer = _rule_agent_final(case, trajectory["tool_calls"])
    trajectory["final_answer"] = final_answer
    return trajectory

def run_openai_agent(case: Dict[str, Any], config: Optional[AgentConfig] = None) -> Dict[str, Any]:
    config = config or AgentConfig()
    try:
        from openai import OpenAI
    except ImportError as exc:
        OpenAI = None
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set")

    system_prompt = SYSTEM_PROMPT if config.tools_enabled else NO_TOOL_SYSTEM_PROMPT
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": _openai_user_content(case, tools_enabled=config.tools_enabled, hide_summary=config.hide_summary)},
    ]
    trajectory = {
        "case_id": case["case_id"],
        "model": config.model,
        "max_steps": config.max_steps,
        "messages": list(messages),
        "tool_calls": [],
        "stop_reason": None,
        "provider": "openai",
        "tools_enabled": config.tools_enabled,
        "resolved_model": None,
        "image_path": str(_case_image_path(case)) if _case_image_path(case) else None,
        "usage_events": [],
        "usage_total": _empty_usage(),
    }
    final_answer = None
    for _step in range(config.max_steps):
        if OpenAI is not None:
            client = OpenAI()
            kwargs: Dict[str, Any] = {
                "model": config.model,
                "messages": messages,
            }
            if config.tools_enabled:
                kwargs["tools"] = TOOL_SCHEMAS
                kwargs["tool_choice"] = "auto"
            if config.seed is not None:
                kwargs["seed"] = config.seed
            response = client.chat.completions.create(**kwargs)
            msg_obj = response.choices[0].message.model_dump(exclude_none=True)
            usage = _openai_usage(getattr(response, "usage", None))
            resolved_model = getattr(response, "model", None)
        else:
            raw = _chat_completion_http(config, messages)
            msg_obj = raw["message"]
            usage = raw["usage"]
            resolved_model = raw.get("resolved_model")
        if resolved_model and not trajectory.get("resolved_model"):
            trajectory["resolved_model"] = resolved_model
        trajectory["usage_events"].append({"provider": "openai", **usage})
        _add_usage(trajectory["usage_total"], usage)
        messages.append(msg_obj)
        tool_calls = (msg_obj.get("tool_calls") or []) if config.tools_enabled else []
        if tool_calls:
            for tc in tool_calls:
                fn = tc.get("function", {})
                name = fn.get("name")
                args = json.loads(fn.get("arguments") or "{}")
                result = run_tool(name, case["ais_data"]["records"], args, case.get("ais_data", {}))
                trajectory["tool_calls"].append({"name": name, "arguments": args, "result": result})
                messages.append({"role": "tool", "tool_call_id": tc.get("id"), "name": name, "content": json.dumps(result)})
            continue
        final_answer = _normalize_final_answer(msg_obj.get("content"))
        trajectory["stop_reason"] = "final_answer"
        break
    if final_answer is None:
        trajectory["stop_reason"] = "stopped_max_steps"
        final_answer = {}
    trajectory["messages"] = messages
    trajectory["final_answer"] = final_answer
    return trajectory

def _chat_completion_http(config: AgentConfig, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": config.model,
        "messages": messages,
    }
    if config.tools_enabled:
        payload["tools"] = TOOL_SCHEMAS
        payload["tool_choice"] = "auto"
    if config.seed is not None:
        payload["seed"] = config.seed

    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")

    def _send(p: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(p).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        body = _send(payload)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")

        if exc.code in (400, 422) and "seed" in detail and "seed" in payload:
            payload.pop("seed", None)
            try:
                body = _send(payload)
            except urllib.error.HTTPError as exc2:
                raise RuntimeError(f"OpenAI HTTP error {exc2.code}: {exc2.read().decode('utf-8', errors='replace')}") from exc2
        else:
            raise RuntimeError(f"OpenAI HTTP error {exc.code}: {detail}") from exc
    return {
        "message": body["choices"][0]["message"],
        "usage": _openai_usage(body.get("usage")),
        "resolved_model": body.get("model"),
    }

def _anthropic_request(config: AgentConfig, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    payload = {
        "model": config.model,
        "max_tokens": 2048,
        "system": SYSTEM_PROMPT if config.tools_enabled else NO_TOOL_SYSTEM_PROMPT,
        "messages": messages,
    }
    if config.tools_enabled:
        payload["tools"] = _anthropic_tools()
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=data,
        headers={
            "x-api-key": os.environ["ANTHROPIC_API_KEY"],
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Anthropic HTTP error {exc.code}: {detail}") from exc

def _anthropic_text_from_content(content: List[Dict[str, Any]]) -> str:
    return "\n".join(block.get("text", "") for block in content if block.get("type") == "text").strip()

def run_anthropic_agent(case: Dict[str, Any], config: Optional[AgentConfig] = None) -> Dict[str, Any]:
    config = config or AgentConfig()
    system_prompt = SYSTEM_PROMPT if config.tools_enabled else NO_TOOL_SYSTEM_PROMPT
    messages: List[Dict[str, Any]] = [{"role": "user", "content": _anthropic_user_content(case, tools_enabled=config.tools_enabled, hide_summary=config.hide_summary)}]
    trajectory = {
        "case_id": case["case_id"],
        "model": config.model,
        "max_steps": config.max_steps,
        "messages": [{"role": "system", "content": system_prompt}, *messages],
        "tool_calls": [],
        "stop_reason": None,
        "provider": "anthropic",
        "tools_enabled": config.tools_enabled,
        "resolved_model": None,
        "image_path": str(_case_image_path(case)) if _case_image_path(case) else None,
        "usage_events": [],
        "usage_total": _empty_usage(),
    }
    final_answer = None
    for _step in range(config.max_steps):
        response = _anthropic_request(config, messages)
        if response.get("model") and not trajectory.get("resolved_model"):
            trajectory["resolved_model"] = response.get("model")
        content = response.get("content", [])
        usage = {
            "input_tokens": int((response.get("usage") or {}).get("input_tokens") or 0),
            "output_tokens": int((response.get("usage") or {}).get("output_tokens") or 0),
        }
        usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
        trajectory["usage_events"].append({"provider": "anthropic", **usage})
        _add_usage(trajectory["usage_total"], usage)
        messages.append({"role": "assistant", "content": content})
        trajectory["messages"].append({"role": "assistant", "content": content})

        tool_blocks = [block for block in content if block.get("type") == "tool_use"] if config.tools_enabled else []
        if tool_blocks:
            tool_results = []
            for block in tool_blocks:
                name = block.get("name")
                args = block.get("input") or {}
                result = run_tool(name, case["ais_data"]["records"], args, case.get("ais_data", {}))
                trajectory["tool_calls"].append({"name": name, "arguments": args, "result": result})
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.get("id"),
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
            messages.append({"role": "user", "content": tool_results})
            trajectory["messages"].append({"role": "user", "content": tool_results})
            continue

        final_answer = _normalize_final_answer(_anthropic_text_from_content(content))
        trajectory["stop_reason"] = "final_answer"
        break
    if final_answer is None:
        trajectory["stop_reason"] = "stopped_max_steps"
        final_answer = {}
    trajectory["messages"] = [{"role": "system", "content": system_prompt}, *messages]
    trajectory["final_answer"] = final_answer
    return trajectory

def run_agent(case: Dict[str, Any], provider: str, config: Optional[AgentConfig] = None) -> Dict[str, Any]:
    if provider == "dry_run_rule_agent":
        return run_rule_agent(case, config)
    if provider == "openai":
        return run_openai_agent(case, config)
    if provider == "anthropic":
        return run_anthropic_agent(case, config)
    raise ValueError(f"Unknown provider: {provider}")
