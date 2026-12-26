"""Loss-aware views of inspect results. The controller keeps the original evidence."""

from copy import deepcopy
import math


def latency_trigger(traces):
    """Use paired maximum latency measurements only, never service names or alert text."""
    if traces.get("columns") != "before,during [spans, errors, error_fraction, max_ms]":
        return None
    matches = []
    for service, (before, during) in traces["data"].items():
        if not all(type(row[0]) is int and row[0] > 0 for row in (before, during)):
            continue
        a, b = before[3], during[3]
        if not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in (a, b)):
            continue
        if b >= 2 * a and b - a >= 50:
            matches.append(dict(service=service, source="traces", before_ms=a, during_ms=b))
    return max(matches, key=lambda m: m["during_ms"] - m["before_ms"], default=None)


def _leaders(values):
    """Pin the largest incident value and the largest absolute and relative rises."""
    if not values:
        return set()
    peaks = {
        max(values, key=lambda s: values[s][1]),
        max(values, key=lambda s: abs(values[s][1] - values[s][0])),
        max(values, key=lambda s: values[s][1] - values[s][0]),
    }
    rising = {s: b / a for s, (a, b) in values.items() if b > a > 0}
    if rising:
        peaks.add(max(rising, key=rising.get))
    return peaks | {s for s, (a, b) in values.items() if a == 0 and b > 0}


def _project(source, rows):
    if source == "logs":
        # In this tool the two numbers are counts of error lines, not log messages.
        keep = {s for s, pair in rows.items() if pair != [0, 0]}
        return keep, {"omitted_counts": [0, 0]}

    keep, values, idle = set(), {}, []
    for service, (before, during) in rows.items():
        if source == "metrics":
            # CPU and consumer lag have different units. Keep all non-CPU series.
            if before.keys() != {"cpu_cores"} or during.keys() != {"cpu_cores"}:
                keep.add(service)
            if "cpu_cores" in before and "cpu_cores" in during:
                values[service] = before["cpu_cores"], during["cpu_cores"]
        else:
            # [span_count, error_count, error_fraction, max_ms] in each window.
            if before[1] or during[1] or bool(before[0]) != bool(during[0]):
                keep.add(service)
            elif not before[0] and not during[0]:
                idle.append(service)
            if before[3] is not None and during[3] is not None:
                values[service] = before[3], during[3]
            elif before[0] or during[0]:
                keep.add(service)
    return keep | _leaders(values), {"no_spans": idle} if idle else {}


def compact_observation(source: str, result: dict) -> dict:
    """Select whole service rows, never clip JSON, source code, or error text."""
    view = deepcopy(result)
    if source in ("metrics", "container") and isinstance(view.get("now"), dict):
        # Preserve boot identity and health. Docker's formatted usage is redundant
        # only if both the measured number and the limit are separately available.
        now = view["now"]
        now.pop("at", None)
        if now.get("memory_mib") is not None and "limit_mib" in view:
            now.pop("stats", None)
        return view

    rows = view.get("data")
    if (
        source not in ("metrics", "traces", "logs")
        or view.get("source") != "recorded"
        or not isinstance(rows, dict)
        or not rows
    ):
        return view
    try:
        keep, meta = _project(source, rows)
        if source == "traces" and (trigger := latency_trigger(result)):
            keep.add(trigger["service"])
    except (TypeError, ValueError, IndexError, AttributeError, KeyError):
        # Unknown observation layout: return it intact to the outer budget check.
        return view
    if len(keep) < len(rows):
        view["data"] = {s: row for s, row in rows.items() if s in keep}
        view.update(omitted=len(rows) - len(keep), **meta)
    return view
