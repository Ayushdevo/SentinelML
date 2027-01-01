"""Configuration loader supporting profiles, JSON/YAML/TOML files, env overrides, and diffs."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import yaml

try:
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]

from src.artifacts import write_json_atomic
from src.config.models import SentinelMLConfig
from src.config.profiles import get_profile_overrides

ENV_PREFIX = "SENTINELML_"


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` into a deep copy of ``base``."""
    result: Dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def parse_env_value(raw: str) -> Any:
    """Coerce an environment variable string into bool, int, float, JSON, or str."""
    stripped = raw.strip()
    lower = stripped.lower()
    if lower in {"true", "yes", "on"}:
        return True
    if lower in {"false", "no", "off"}:
        return False
    if lower in {"null", "none"}:
        return None
    if stripped.startswith(("[", "{")):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
    try:
        return int(stripped)
    except ValueError:
        pass
    try:
        return float(stripped)
    except ValueError:
        return stripped


def collect_env_overrides(
    environ: Optional[Mapping[str, str]] = None,
    prefix: str = ENV_PREFIX,
) -> Dict[str, Any]:
    """Convert ``SENTINELML_SECTION__KEY`` environment variables into nested dicts."""
    source = environ if environ is not None else os.environ
    overrides: Dict[str, Any] = {}
    for env_key, raw_value in source.items():
        if not env_key.startswith(prefix):
            continue
        suffix = env_key[len(prefix) :]
        if not suffix:
            continue
        parts = [part.lower() for part in suffix.split("__") if part]
        if not parts:
            continue
        cursor = overrides
        for part in parts[:-1]:
            existing = cursor.get(part)
            if not isinstance(existing, dict):
                existing = {}
                cursor[part] = existing
            cursor = existing
        cursor[parts[-1]] = parse_env_value(raw_value)
    return overrides


def read_config_file(path: Union[str, Path]) -> Dict[str, Any]:
    """Read a JSON, YAML, or TOML configuration file into a dictionary."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")

    suffix = file_path.suffix.lower()
    raw_text = file_path.read_text(encoding="utf-8")

    if suffix == ".json":
        payload = json.loads(raw_text)
    elif suffix in {".yaml", ".yml"}:
        payload = yaml.safe_load(raw_text)
    elif suffix == ".toml":
        payload = tomllib.loads(raw_text)
    else:
        raise ValueError(
            f"Unsupported configuration file format {suffix!r}; expected .json, .yaml, .yml, or .toml"
        )

    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError(f"Configuration file must contain a top-level mapping/object: {file_path}")
    return payload


def load_config(
    config_path: Optional[Union[str, Path]] = None,
    profile: Optional[str] = None,
    overrides: Optional[Mapping[str, Any]] = None,
    use_env: bool = True,
    environ: Optional[Mapping[str, str]] = None,
) -> SentinelMLConfig:
    """Build a validated ``SentinelMLConfig`` using standard precedence.

    Precedence (lowest to highest):
      1. Built-in model defaults
      2. Named profile overrides (argument or file's ``profile`` field)
      3. Configuration file (JSON, YAML, or TOML)
      4. ``SENTINELML_*`` environment variables (nested with ``__``)
      5. Explicit ``overrides`` dictionary
    """
    merged: Dict[str, Any] = {}

    file_data: Dict[str, Any] = {}
    if config_path is not None:
        file_data = read_config_file(config_path)

    effective_profile = profile or (
        file_data.get("profile") if isinstance(file_data.get("profile"), str) else None
    )
    if effective_profile:
        merged = deep_merge(merged, get_profile_overrides(effective_profile))

    if file_data:
        merged = deep_merge(merged, file_data)

    if use_env:
        env_data = collect_env_overrides(environ=environ)
        if env_data:
            merged = deep_merge(merged, env_data)

    if overrides:
        merged = deep_merge(merged, overrides)

    if profile is not None:
        merged["profile"] = profile

    return SentinelMLConfig.model_validate(merged)


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_format_toml_value(item) for item in value) + "]"
    raise TypeError(f"Unsupported TOML value type: {type(value).__name__}")


def _dict_to_toml(data: Mapping[str, Any], prefix: Tuple[str, ...] = ()) -> List[str]:
    scalars: List[str] = []
    tables: List[Tuple[str, Mapping[str, Any]]] = []
    for key, value in data.items():
        if value is None:
            continue
        if isinstance(value, Mapping):
            tables.append((key, value))
        else:
            scalars.append(f"{key} = {_format_toml_value(value)}")

    lines: List[str] = []
    if prefix and scalars:
        lines.append("[" + ".".join(prefix) + "]")
    lines.extend(scalars)
    if lines and tables:
        lines.append("")

    for idx, (key, sub) in enumerate(tables):
        sub_lines = _dict_to_toml(sub, prefix + (key,))
        if sub_lines:
            lines.extend(sub_lines)
            if idx < len(tables) - 1:
                lines.append("")
    return lines


def serialize_config(config: SentinelMLConfig, fmt: str = "json") -> str:
    """Serialize a ``SentinelMLConfig`` as JSON, YAML, or TOML text."""
    data = config.model_dump(mode="json")
    normalized = fmt.strip().lower()
    if normalized == "json":
        return json.dumps(data, indent=2) + "\n"
    if normalized in {"yaml", "yml"}:
        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    if normalized == "toml":
        return "\n".join(_dict_to_toml(data)).rstrip() + "\n"
    raise ValueError(f"Unsupported format {fmt!r}; expected json, yaml, or toml")


def export_config(config: SentinelMLConfig, output_path: Union[str, Path], fmt: Optional[str] = None) -> Path:
    """Write a ``SentinelMLConfig`` to disk in JSON, YAML, or TOML format."""
    path = Path(output_path)
    chosen_fmt = (fmt or path.suffix.lstrip(".") or "json").strip().lower()
    if chosen_fmt not in {"json", "yaml", "yml", "toml"}:
        raise ValueError(f"Unsupported format {chosen_fmt!r}; expected json, yaml, or toml")
    path.parent.mkdir(parents=True, exist_ok=True)
    if chosen_fmt == "json":
        write_json_atomic(path, config.model_dump(mode="json"))
    else:
        path.write_text(serialize_config(config, fmt=chosen_fmt), encoding="utf-8")
    return path


def export_json_schema(output_path: Union[str, Path]) -> Path:
    """Generate and atomically write the JSON Schema for ``SentinelMLConfig``."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = SentinelMLConfig.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "https://github.com/Ayushdevo/SentinelML/config/sentinelml.schema.json"
    write_json_atomic(path, schema)
    return path


def flatten_config(data: Mapping[str, Any], prefix: str = "") -> Dict[str, Any]:
    """Flatten nested configuration dicts into dot-separated leaf paths."""
    flat: Dict[str, Any] = {}
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping) and value:
            flat.update(flatten_config(value, prefix=path))
        else:
            flat[path] = value
    return flat


def list_config_keys(config: Optional[SentinelMLConfig] = None) -> List[str]:
    """Return sorted dot-notation leaf keys for all configuration settings."""
    obj = config or SentinelMLConfig()
    return sorted(flatten_config(obj.model_dump(mode="json")).keys())


def key_to_env_var(dotted_key: str, prefix: str = ENV_PREFIX) -> str:
    """Convert a dotted configuration key into its ``SENTINELML_*`` env var name."""
    return prefix + "__".join(part.upper() for part in dotted_key.split("."))


def diff_configs(
    baseline: SentinelMLConfig,
    candidate: SentinelMLConfig,
) -> Dict[str, Dict[str, Any]]:
    """Return a dict mapping changed dotted keys to ``{'from': ..., 'to': ...}``."""
    base_flat = flatten_config(baseline.model_dump(mode="json"))
    cand_flat = flatten_config(candidate.model_dump(mode="json"))
    all_keys = sorted(set(base_flat) | set(cand_flat))
    changes: Dict[str, Dict[str, Any]] = {}
    for key in all_keys:
        old = base_flat.get(key)
        new = cand_flat.get(key)
        if isinstance(old, bool) != isinstance(new, bool) or old != new:
            changes[key] = {"from": old, "to": new}
    return changes
