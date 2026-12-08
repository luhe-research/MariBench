from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import asin, atan2, cos, degrees, radians, sin, sqrt
from statistics import median
from typing import Any, Dict, Iterable, List, Optional

EARTH_RADIUS_NM = 3440.065

def _parse_ts(value: Any) -> datetime:
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value))
    text = str(value).replace("Z", "+00:00")
    return datetime.fromisoformat(text)

def _num(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def _record_ts(record: Dict[str, Any]) -> datetime:
    return _parse_ts(record.get("timestamp_utc") or record.get("ts_utc") or record.get("timestamp"))

def _lon(record: Dict[str, Any]) -> Optional[float]:
    return _num(record.get("lon"))

def _lat(record: Dict[str, Any]) -> Optional[float]:
    return _num(record.get("lat"))

def _speed(record: Dict[str, Any]) -> Optional[float]:
    return _num(record.get("sog", record.get("speed")))

def _course(record: Dict[str, Any]) -> Optional[float]:
    return _num(record.get("cog", record.get("course")))

def _nav_status(record: Dict[str, Any]) -> str:
    value = record.get("nav_status", record.get("navigation_status"))
    return "" if value is None else str(value)

def _sorted_records(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(list(records), key=_record_ts)

def _window_records(records: Iterable[Dict[str, Any]], window: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    ordered = _sorted_records(records)
    if not window:
        return ordered
    start_raw = window.get("start") or window.get("start_utc") or window.get("start_time")
    end_raw = window.get("end") or window.get("end_utc") or window.get("end_time")
    start = _parse_ts(start_raw) if start_raw else None
    end = _parse_ts(end_raw) if end_raw else None
    return [r for r in ordered if (start is None or _record_ts(r) >= start) and (end is None or _record_ts(r) <= end)]

def haversine_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = radians(lat1), radians(lat2)
    d_phi = radians(lat2 - lat1)
    d_lam = radians(lon2 - lon1)
    a = sin(d_phi / 2) ** 2 + cos(phi1) * cos(phi2) * sin(d_lam / 2) ** 2
    return 2 * EARTH_RADIUS_NM * asin(sqrt(a))

def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = radians(lat1), radians(lat2)
    d_lam = radians(lon2 - lon1)
    y = sin(d_lam) * cos(phi2)
    x = cos(phi1) * sin(phi2) - sin(phi1) * cos(phi2) * cos(d_lam)
    return (degrees(atan2(y, x)) + 360) % 360

def ais_gap_detector(records: List[Dict[str, Any]], window: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    scoped = _window_records(records, window)
    intervals: List[Dict[str, Any]] = []
    for prev, nxt in zip(scoped, scoped[1:]):
        dt = (_record_ts(nxt) - _record_ts(prev)).total_seconds()
        distance_nm = None
        derived_speed_kn = None
        if None not in (_lat(prev), _lon(prev), _lat(nxt), _lon(nxt)):
            distance_nm = haversine_nm(_lat(prev), _lon(prev), _lat(nxt), _lon(nxt))
            derived_speed_kn = distance_nm / (dt / 3600) if dt > 0 else None
        intervals.append(
            {
                "prev_timestamp_utc": prev.get("timestamp_utc") or prev.get("ts_utc") or prev.get("timestamp"),
                "next_timestamp_utc": nxt.get("timestamp_utc") or nxt.get("ts_utc") or nxt.get("timestamp"),
                "dt_seconds": dt,
                "distance_nm": distance_nm,
                "derived_speed_kn": derived_speed_kn,
            }
        )
    max_gap = max(intervals, key=lambda x: x["dt_seconds"], default=None)
    return {
        "tool": "ais_gap_detector",
        "record_count": len(scoped),
        "interval_count": len(intervals),
        "intervals": intervals,
        "max_gap": max_gap,
    }

def position_jump_detector(
    records: List[Dict[str, Any]],
    speed_threshold: Optional[float] = None,
    window: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    threshold = 80.0 if speed_threshold is None else float(speed_threshold)
    scoped = _window_records(records, window)
    pairs: List[Dict[str, Any]] = []
    for prev, nxt in zip(scoped, scoped[1:]):
        if None in (_lat(prev), _lon(prev), _lat(nxt), _lon(nxt)):
            continue
        dt = (_record_ts(nxt) - _record_ts(prev)).total_seconds()
        distance_nm = haversine_nm(_lat(prev), _lon(prev), _lat(nxt), _lon(nxt))
        derived_speed_kn = distance_nm / (dt / 3600) if dt > 0 else None
        if derived_speed_kn is not None and derived_speed_kn >= threshold:
            pairs.append(
                {
                    "prev_timestamp_utc": prev.get("timestamp_utc") or prev.get("ts_utc") or prev.get("timestamp"),
                    "next_timestamp_utc": nxt.get("timestamp_utc") or nxt.get("ts_utc") or nxt.get("timestamp"),
                    "dt_seconds": dt,
                    "distance_nm": distance_nm,
                    "derived_speed_kn": derived_speed_kn,
                    "prev_reported_sog_kn": _speed(prev),
                    "next_reported_sog_kn": _speed(nxt),
                    "prev_course_deg": _course(prev),
                    "next_course_deg": _course(nxt),
                }
            )
    return {
        "tool": "position_jump_detector",
        "record_count": len(scoped),
        "speed_threshold_kn": threshold,
        "jump_pairs": pairs,
        "max_derived_speed_pair": max(pairs, key=lambda x: x["derived_speed_kn"], default=None),
    }

def speed_summary(records: List[Dict[str, Any]], window: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    scoped = _window_records(records, window)
    speeds = [_speed(r) for r in scoped if _speed(r) is not None]
    return {
        "tool": "speed_summary",
        "record_count": len(scoped),
        "first_speed_kn": speeds[0] if speeds else None,
        "last_speed_kn": speeds[-1] if speeds else None,
        "min_speed_kn": min(speeds) if speeds else None,
        "max_speed_kn": max(speeds) if speeds else None,
        "median_speed_kn": median(speeds) if speeds else None,
        "zero_or_near_zero_count": sum(1 for s in speeds if s <= 0.5),
    }

def _destination_point(case_context: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, float]]:
    context = case_context or {}
    derived = context.get("derived_features", {}) or {}
    lat = _num(derived.get("destination_lat") or derived.get("dest_lat"))
    lon = _num(derived.get("destination_lon") or derived.get("dest_lon"))
    if lat is not None and lon is not None:
        return {"lat": lat, "lon": lon}
    return None

def _eta_datetime_from_static(static: Dict[str, Any], reference: datetime) -> Optional[datetime]:
    raw = static.get("eta") or static.get("ETA") or static.get("eta_raw")
    if not raw:
        return None
    text = str(raw).strip()
    if not text:
        return None
    for fmt in ("%m-%d %H:%M", "%m/%d %H:%M"):
        try:
            parsed = datetime.strptime(text, fmt)
            candidate = parsed.replace(year=reference.year, tzinfo=reference.tzinfo or timezone.utc)

            options = [candidate.replace(year=candidate.year + offset) for offset in (-1, 0, 1)]
            return min(options, key=lambda dt: abs((dt - reference).total_seconds()))
        except ValueError:
            continue
    try:
        parsed = _parse_ts(text)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=reference.tzinfo or timezone.utc)
    except Exception:
        return None

def eta_estimator(
    records: List[Dict[str, Any]],
    distance_nm: Optional[float] = None,
    speed_kn: Optional[float] = None,
    point_b: Optional[Dict[str, Any]] = None,
    window: Optional[Dict[str, Any]] = None,
    case_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    scoped = _window_records(records, window)
    if not scoped:
        return {"tool": "eta_estimator", "error": "insufficient_records"}
    derived = (case_context or {}).get("derived_features", {}) or {}
    static = (case_context or {}).get("static", {}) or {}
    last = scoped[-1]
    if distance_nm is None:
        distance_nm = _num(derived.get("distance_to_destination_nm"))
    if distance_nm is None:
        dest = point_b or _destination_point(case_context)
        if dest and None not in (_lat(last), _lon(last), _num(dest.get("lat")), _num(dest.get("lon"))):
            distance_nm = haversine_nm(_lat(last), _lon(last), _num(dest.get("lat")), _num(dest.get("lon")))
    if speed_kn is None:
        speed_kn = _num(derived.get("median_speed") or derived.get("median_speed_kn"))
    if speed_kn is None:
        speeds = [_speed(r) for r in scoped if _speed(r) is not None and _speed(r) > 0]
        speed_kn = median(speeds) if speeds else None
    reference = _record_ts(last)
    hours = distance_nm / speed_kn if distance_nm is not None and speed_kn and speed_kn > 0 else None
    estimated_arrival = reference + timedelta(hours=hours) if hours is not None else None
    static_eta = _eta_datetime_from_static(static, reference)
    return {
        "tool": "eta_estimator",
        "method": "rough_distance_over_speed",
        "approximation_warning": "Straight-line distance over observed speed; not a navigational ETA.",
        "reference_timestamp_utc": reference.isoformat(),
        "distance_nm": distance_nm,
        "speed_kn": speed_kn,
        "rough_hours_to_arrival": hours,
        "rough_eta_utc": estimated_arrival.isoformat() if estimated_arrival else None,
        "static_eta_utc": static_eta.isoformat() if static_eta else None,
        "static_eta_minus_rough_eta_hours": ((static_eta - estimated_arrival).total_seconds() / 3600) if static_eta and estimated_arrival else None,
        "destination": static.get("destination"),
    }

def eta_status_checker(
    records: List[Dict[str, Any]],
    window: Optional[Dict[str, Any]] = None,
    case_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    scoped = _window_records(records, window)
    if not scoped:
        return {"tool": "eta_status_checker", "error": "insufficient_records"}
    static = (case_context or {}).get("static", {}) or {}
    derived = (case_context or {}).get("derived_features", {}) or {}
    start, end = _record_ts(scoped[0]), _record_ts(scoped[-1])
    eta_dt = _eta_datetime_from_static(static, end)
    delta_from_start = (eta_dt - start).total_seconds() / 3600 if eta_dt else None
    delta_from_end = (eta_dt - end).total_seconds() / 3600 if eta_dt else None
    return {
        "tool": "eta_status_checker",
        "window_start_utc": start.isoformat(),
        "window_end_utc": end.isoformat(),
        "static_eta_raw": static.get("eta"),
        "static_eta_utc": eta_dt.isoformat() if eta_dt else None,
        "eta_delta_hours_from_start": delta_from_start,
        "eta_delta_hours_from_window_end": delta_from_end,

    }

def static_ais_field_checker(
    records: List[Dict[str, Any]],
    window: Optional[Dict[str, Any]] = None,
    case_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    scoped = _window_records(records, window)
    static = (case_context or {}).get("static", {}) or {}
    derived = (case_context or {}).get("derived_features", {}) or {}
    reference = _record_ts(scoped[-1]) if scoped else None
    eta_dt = _eta_datetime_from_static(static, reference) if reference else None
    return {
        "tool": "static_ais_field_checker",
        "record_count": len(scoped),
        "destination": static.get("destination"),
        "eta_raw": static.get("eta"),
        "eta_utc": eta_dt.isoformat() if eta_dt else None,
        "eta_delta_hours_from_window_end": ((eta_dt - reference).total_seconds() / 3600) if eta_dt and reference else None,
        "ship_type": static.get("ship_type"),
        "length": static.get("length"),
        "draught": static.get("draught"),

        "distance_to_destination_nm_feature": _num(derived.get("distance_to_destination_nm")),
        "bearing_to_destination_feature": _num(derived.get("bearing_to_destination")),
        "course_vs_destination_delta_feature": _num(derived.get("course_vs_destination_delta")),
    }

def course_trend(records: List[Dict[str, Any]], window: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    scoped = _window_records(records, window)
    courses = [_course(r) for r in scoped if _course(r) is not None]
    deltas: List[float] = []
    for prev, nxt in zip(courses, courses[1:]):
        delta = abs(nxt - prev)
        deltas.append(min(delta, 360 - delta))
    return {
        "tool": "course_trend",
        "record_count": len(scoped),
        "first_course_deg": courses[0] if courses else None,
        "last_course_deg": courses[-1] if courses else None,
        "max_adjacent_course_delta_deg": max(deltas) if deltas else None,
        "median_adjacent_course_delta_deg": median(deltas) if deltas else None,
    }

def distance_calculator(
    records: List[Dict[str, Any]],
    point_a: Optional[Dict[str, Any]] = None,
    point_b: Optional[Dict[str, Any]] = None,
    window: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    scoped = _window_records(records, window)
    if point_a is None:
        if not scoped:
            return {"tool": "distance_calculator", "error": "insufficient_records"}
        point_a = {"lat": _lat(scoped[0]), "lon": _lon(scoped[0])}
    if point_b is None:
        if len(scoped) < 2:
            return {"tool": "distance_calculator", "error": "insufficient_records"}
        point_b = {"lat": _lat(scoped[-1]), "lon": _lon(scoped[-1])}
    lat1, lon1, lat2, lon2 = _num(point_a.get("lat")), _num(point_a.get("lon")), _num(point_b.get("lat")), _num(point_b.get("lon"))
    if None in (lat1, lon1, lat2, lon2):
        return {"tool": "distance_calculator", "error": "param_out_of_range"}
    return {
        "tool": "distance_calculator",
        "distance_nm": haversine_nm(lat1, lon1, lat2, lon2),
        "bearing_deg": bearing_deg(lat1, lon1, lat2, lon2),
        "point_a": {"lat": lat1, "lon": lon1},
        "point_b": {"lat": lat2, "lon": lon2},
    }

def stationary_state_checker(records: List[Dict[str, Any]], window: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    scoped = _window_records(records, window)
    speeds = [_speed(r) for r in scoped if _speed(r) is not None]
    nav_counts: Dict[str, int] = {}
    for r in scoped:
        nav_counts[_nav_status(r)] = nav_counts.get(_nav_status(r), 0) + 1
    drift_nm = None
    if len(scoped) >= 2 and None not in (_lat(scoped[0]), _lon(scoped[0]), _lat(scoped[-1]), _lon(scoped[-1])):
        drift_nm = haversine_nm(_lat(scoped[0]), _lon(scoped[0]), _lat(scoped[-1]), _lon(scoped[-1]))
    return {
        "tool": "stationary_state_checker",
        "record_count": len(scoped),
        "near_zero_speed_count": sum(1 for s in speeds if s <= 0.5),
        "speed_record_count": len(speeds),
        "position_drift_nm": drift_nm,
        "navigation_status_distribution": nav_counts,
    }

TOOL_REGISTRY = {
    "ais_gap_detector": ais_gap_detector,
    "position_jump_detector": position_jump_detector,
    "speed_summary": speed_summary,
    "eta_estimator": eta_estimator,
    "eta_status_checker": eta_status_checker,
    "static_ais_field_checker": static_ais_field_checker,
    "course_trend": course_trend,
    "distance_calculator": distance_calculator,
    "stationary_state_checker": stationary_state_checker,
}

def run_tool(
    name: str,
    records: List[Dict[str, Any]],
    arguments: Optional[Dict[str, Any]] = None,
    case_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if name not in TOOL_REGISTRY:
        return {"tool": name, "error": "unknown_tool"}
    try:
        kwargs = dict(arguments or {})
        if name in {"eta_estimator", "eta_status_checker", "static_ais_field_checker"}:
            kwargs["case_context"] = case_context or {}
        return TOOL_REGISTRY[name](records=records, **kwargs)
    except TypeError as exc:
        return {"tool": name, "error": "invalid_arguments", "detail": str(exc)}
    except Exception as exc:
        return {"tool": name, "error": "tool_runtime_error", "detail": str(exc)}
