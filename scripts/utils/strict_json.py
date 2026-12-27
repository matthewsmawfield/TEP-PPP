"""Strict JSON encoding with reversible representations for non-finite numbers.

Non-finite values are written as null. The reserved top-level
_nonfinite_values list records their paths and original IEEE value.
Use restore_nonfinite after loading if numeric computation requires them.
"""
import json
import math

_KEY = "_nonfinite_values"
_VALUES = {"NaN": float("nan"), "Infinity": float("inf"), "-Infinity": -float("inf")}


def encode_nonfinite(data):
    if not isinstance(data, dict) or _KEY in data:
        raise ValueError("Expected an object without the reserved non-finite metadata key")
    entries = []

    def json_key(key):
        if isinstance(key, str):
            return key
        if key is None or isinstance(key, (bool, int, float)):
            return json.dumps(key, allow_nan=False)
        raise TypeError(f"Unsupported JSON key: {type(key).__name__}")

    def visit(value, path):
        if isinstance(value, float) and not math.isfinite(value):
            kind = "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
            entries.append({"path": path, "value": kind})
            return None
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                key = json_key(key)
                if key in result:
                    raise ValueError(f"Duplicate JSON key: {key}")
                result[key] = visit(item, path + [key])
            return result
        if isinstance(value, (list, tuple)):
            return [visit(v, path + [i]) for i, v in enumerate(value)]
        return value

    result = visit(data, [])
    if entries:
        result[_KEY] = entries
    return result


def restore_nonfinite(data):
    """Restore values in a loaded artifact, returning a new object."""
    result = json.loads(json.dumps(data, allow_nan=False))
    entries = result.pop(_KEY, [])
    for entry in entries:
        path = entry["path"]
        if not path or entry["value"] not in _VALUES:
            raise ValueError("Invalid non-finite metadata")
        parent = result
        for part in path[:-1]:
            parent = parent[part]
        if parent[path[-1]] is not None:
            raise ValueError("Non-finite metadata must point to null")
        parent[path[-1]] = _VALUES[entry["value"]]
    return result


def dump_strict(data, stream, **kwargs):
    json.dump(encode_nonfinite(data), stream, allow_nan=False, **kwargs)


def dumps_strict(data, **kwargs):
    return json.dumps(encode_nonfinite(data), allow_nan=False, **kwargs)
