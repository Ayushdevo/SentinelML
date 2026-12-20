import json
import os
import tempfile
from pathlib import Path


def _validate_report_keys(value, active=None):
    if not isinstance(value, (dict, list, tuple)):
        return
    active = set() if active is None else active
    if id(value) in active:
        raise ValueError("Circular report JSON")
    active.add(id(value))
    try:
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise ValueError("Report JSON object keys must be strings")
            children = value.values()
        else:
            children = value
        for child in children:
            _validate_report_keys(child, active)
    finally:
        active.remove(id(value))


def write_json_atomic(path, data):
    _validate_report_keys(data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            json.dump(data, file, indent=4, allow_nan=False)
            file.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def write_csv_atomic(path, dataframe):
    """Replace a CSV report only after it has been written successfully."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as file:
            temporary_path = Path(file.name)
            dataframe.to_csv(file, index=False)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def _reject_json_constant(value):
    raise ValueError(f"Nonfinite JSON number: {value}")


def _finite_json_float(value):
    import math
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Nonfinite JSON number: {value}")
    return number


def _unique_json_object(pairs):
    payload = {}
    for key, value in pairs:
        if key in payload:
            raise ValueError(f"Duplicate JSON property: {key}")
        payload[key] = value
    return payload


def read_json(path):
    """Read UTF-8 report JSON, rejecting ambiguous keys and nonfinite numbers."""
    with open(path, "r", encoding="utf-8") as file:
        try:
            return json.load(
                file,
                parse_constant=_reject_json_constant,
                parse_float=_finite_json_float,
                object_pairs_hook=_unique_json_object,
            )
        except RecursionError as exc:
            raise ValueError("Report JSON is nested too deeply") from exc
