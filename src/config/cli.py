"""Command-line interface for inspecting, validating, diffing, and exporting SentinelML config."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from pydantic import ValidationError

from src.config.loader import (
    diff_configs,
    export_config,
    export_json_schema,
    key_to_env_var,
    list_config_keys,
    load_config,
    serialize_config,
)
from src.config.profiles import list_profiles


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.config",
        description="Inspect, validate, diff, and export SentinelML configurations.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_show = sub.add_parser("show", help="Print the effective configuration.")
    p_show.add_argument("--config", type=Path, help="Config file path (JSON/YAML/TOML).")
    p_show.add_argument("--profile", help="Built-in profile name.")
    p_show.add_argument("--format", choices=["json", "yaml", "toml"], default="yaml")
    p_show.add_argument("--no-env", action="store_true", help="Ignore SENTINELML_* env vars.")

    p_val = sub.add_parser("validate", help="Validate a config file or profile.")
    p_val.add_argument("config", type=Path, nargs="?", help="Config file path to validate.")
    p_val.add_argument("--profile", help="Optional built-in profile name.")
    p_val.add_argument("--no-env", action="store_true", help="Ignore SENTINELML_* env vars.")

    p_diff = sub.add_parser("diff", help="Diff two configs or profiles.")
    p_diff.add_argument("--base-config", type=Path)
    p_diff.add_argument("--base-profile", default="default")
    p_diff.add_argument("--target-config", type=Path)
    p_diff.add_argument("--target-profile")
    p_diff.add_argument("--format", choices=["table", "json"], default="table")

    p_schema = sub.add_parser("schema", help="Export JSON Schema for SentinelMLConfig.")
    p_schema.add_argument("--output", type=Path, help="Optional output file path.")

    sub.add_parser("profiles", help="List available built-in profiles.")

    p_keys = sub.add_parser("keys", help="List all leaf configuration keys and env var names.")
    p_keys.add_argument("--profile", help="Optional built-in profile name.")
    p_keys.add_argument("--section", help="Filter keys by top-level section prefix.")
    p_keys.add_argument("--env", action="store_true", help="Include SENTINELML_* env var names.")

    p_init = sub.add_parser("init", help="Write a config template file.")
    p_init.add_argument("output", type=Path, help="Destination file path (.json, .yaml, or .toml).")
    p_init.add_argument("--profile", default="default", help="Profile to initialize from.")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "profiles":
            for name in list_profiles():
                print(name)
            return 0

        if args.command == "show":
            cfg = load_config(
                config_path=args.config,
                profile=args.profile,
                use_env=not args.no_env,
            )
            print(serialize_config(cfg, fmt=args.format), end="")
            return 0

        if args.command == "validate":
            cfg = load_config(
                config_path=args.config,
                profile=args.profile,
                use_env=not args.no_env,
            )
            key_count = len(list_config_keys(cfg))
            print(f"OK: profile={cfg.profile!r}, schema_version={cfg.schema_version}, keys={key_count}")
            return 0

        if args.command == "diff":
            base_cfg = load_config(
                config_path=args.base_config,
                profile=None if args.base_config else args.base_profile,
                use_env=False,
            )
            target_cfg = load_config(
                config_path=args.target_config,
                profile=args.target_profile,
                use_env=False,
            )
            changes = diff_configs(base_cfg, target_cfg)
            if args.format == "json":
                print(json.dumps(changes, indent=2))
            elif not changes:
                print("No configuration differences.")
            else:
                print(f"{len(changes)} difference(s):")
                for key, pair in changes.items():
                    print(f"  {key}: {pair['from']!r} -> {pair['to']!r}")
            return 0

        if args.command == "schema":
            if args.output:
                out = export_json_schema(args.output)
                print(f"Schema written to {out}")
            else:
                from src.config.models import SentinelMLConfig

                schema = SentinelMLConfig.model_json_schema()
                schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
                print(json.dumps(schema, indent=2))
            return 0

        if args.command == "keys":
            cfg = load_config(profile=args.profile, use_env=False)
            keys = list_config_keys(cfg)
            if args.section:
                prefix = args.section.rstrip(".") + "."
                keys = [k for k in keys if k == args.section or k.startswith(prefix)]
            for key in keys:
                if args.env:
                    print(f"{key}  ({key_to_env_var(key)})")
                else:
                    print(key)
            print(f"\nTotal keys: {len(keys)}", file=sys.stderr)
            return 0

        if args.command == "init":
            cfg = load_config(profile=args.profile, use_env=False)
            out = export_config(cfg, args.output)
            print(f"Initialized {cfg.profile!r} configuration at {out}")
            return 0
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
