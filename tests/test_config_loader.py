"""Tests for SentinelML config loader, profiles, env overrides, serialization, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import (
    SentinelMLConfig,
    cli,
    collect_env_overrides,
    deep_merge,
    diff_configs,
    export_config,
    export_json_schema,
    key_to_env_var,
    list_profiles,
    load_config,
    parse_env_value,
)


def test_all_builtin_profiles_validate() -> None:
    profiles = list_profiles()
    assert len(profiles) == 9
    for name in profiles:
        cfg = load_config(profile=name, use_env=False)
        assert cfg.profile == name


def test_unknown_profile_raises() -> None:
    with pytest.raises(ValueError, match="Unknown configuration profile"):
        load_config(profile="nonexistent", use_env=False)


def test_deep_merge_preserves_siblings() -> None:
    merged = deep_merge({"a": {"x": 1, "y": 2}}, {"a": {"y": 20}})
    assert merged == {"a": {"x": 1, "y": 20}}


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("true", True),
        ("FALSE", False),
        ("42", 42),
        ("0.25", 0.25),
        ('["a", "b"]', ["a", "b"]),
        ("hello", "hello"),
        ("none", None),
    ],
)
def test_parse_env_value(raw: str, expected: object) -> None:
    assert parse_env_value(raw) == expected


def test_env_overrides_precedence(tmp_path: Path) -> None:
    cfg_file = tmp_path / "custom.yaml"
    cfg_file.write_text("profile: strict\ndrift:\n  psi_bins: 15\n", encoding="utf-8")
    env = {
        "SENTINELML_DRIFT__PSI_BINS": "25",
        "SENTINELML_API__PORT": "9001",
    }
    cfg = load_config(
        config_path=cfg_file,
        overrides={"api": {"workers": 6}},
        environ=env,
    )
    assert cfg.profile == "strict"
    assert cfg.drift.psi_bins == 25
    assert cfg.api.port == 9001
    assert cfg.api.workers == 6
    assert cfg.drift.psi_high_threshold == 0.15


def test_collect_env_overrides_and_key_mapping() -> None:
    parsed = collect_env_overrides({"SENTINELML_TRAINING__XGBOOST__MAX_DEPTH": "7", "OTHER": "x"})
    assert parsed == {"training": {"xgboost": {"max_depth": 7}}}
    assert key_to_env_var("training.xgboost.max_depth") == "SENTINELML_TRAINING__XGBOOST__MAX_DEPTH"


@pytest.mark.parametrize("ext", [".json", ".yaml", ".toml"])
def test_export_and_reload_roundtrip(tmp_path: Path, ext: str) -> None:
    original = load_config(profile="strict", use_env=False)
    out = export_config(original, tmp_path / f"cfg{ext}")
    reloaded = load_config(config_path=out, use_env=False)
    assert reloaded == original


def test_diff_configs_reports_changes() -> None:
    base = SentinelMLConfig()
    strict = load_config(profile="strict", use_env=False)
    changes = diff_configs(base, strict)
    assert "drift.psi_high_threshold" in changes
    assert changes["drift.psi_high_threshold"] == {"from": 0.25, "to": 0.15}


def test_diff_configs_distinguishes_bool_from_int() -> None:
    from types import SimpleNamespace

    base = SimpleNamespace(model_dump=lambda mode="json": {"flag": False, "same": 1})
    candidate = SimpleNamespace(model_dump=lambda mode="json": {"flag": 0, "same": 1})
    changes = diff_configs(base, candidate)  # type: ignore[arg-type]
    assert changes == {"flag": {"from": False, "to": 0}}


def test_export_config_rejects_bad_format_before_creating_dirs(tmp_path: Path) -> None:
    target = tmp_path / "never_created" / "cfg.ini"
    with pytest.raises(ValueError, match="Unsupported format"):
        export_config(SentinelMLConfig(), target)
    assert not target.parent.exists()


def test_export_json_schema(tmp_path: Path) -> None:
    out = export_json_schema(tmp_path / "schema.json")
    schema = json.loads(out.read_text(encoding="utf-8"))
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert "drift" in schema["properties"]


def test_config_cli_subcommands(tmp_path: Path, capsys) -> None:
    assert cli.main(["profiles"]) == 0
    assert "strict" in capsys.readouterr().out

    assert cli.main(["validate", "--profile", "production", "--no-env"]) == 0
    assert "OK:" in capsys.readouterr().out

    assert cli.main(["keys", "--section", "drift", "--env"]) == 0
    assert "SENTINELML_DRIFT__PSI_BINS" in capsys.readouterr().out

    assert cli.main(["diff", "--base-profile", "default", "--target-profile", "strict", "--format", "json"]) == 0
    diff_data = json.loads(capsys.readouterr().out)
    assert "drift.psi_high_threshold" in diff_data

    init_file = tmp_path / "init.yaml"
    assert cli.main(["init", str(init_file), "--profile", "ci-smoke"]) == 0
    assert init_file.exists()
    assert cli.main(["validate", str(init_file), "--no-env"]) == 0


def test_drift_and_pipeline_integration_with_config() -> None:
    from src import drift_detector, run_pipeline

    assert drift_detector.classify_drift(0.18, 0.5, psi_moderate_threshold=0.10, psi_high_threshold=0.15) == "HIGH"
    assert drift_detector.classify_drift(0.12, 0.02, psi_moderate_threshold=0.20, psi_high_threshold=0.30, ks_alpha=0.05) == "LOW"
    run_pipeline.main(["--profile", "ci-smoke", "--dry-run"])
