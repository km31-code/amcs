"""Run deterministic 3-month v5 diagnostic window around event_3."""

from __future__ import annotations

import argparse
import subprocess
import sys

from amcs.config.load import load_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run v5 event_3 3-month diagnostic replay")
    p.add_argument("--config", default="amcs/config/diagnostic_v5.yaml")
    p.add_argument("--output-root", default="artifacts/v5_diag_event3_3mo")
    p.add_argument("--start-ts", default="2024-08-20T00:00:00Z")
    p.add_argument("--end-ts", default="2024-10-05T00:00:00Z")
    p.add_argument("--chunk-rows", type=int, default=50000)
    p.add_argument("--top-windows", type=int, default=3)
    p.add_argument("--deterministic", action="store_true", default=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # Shared schema validation + recovery section presence check.
    load_config(args.config, require_recovery=True)
    cmd = [
        sys.executable,
        "-m",
        "amcs.cli.run_v5_life_chunks",
        "--config",
        args.config,
        "--output-root",
        args.output_root,
        "--max-rows",
        "0",
        "--chunk-rows",
        str(args.chunk_rows),
        "--top-windows",
        str(args.top_windows),
        "--start-ts",
        args.start_ts,
        "--end-ts",
        args.end_ts,
    ]
    if args.deterministic:
        cmd.append("--deterministic")
    subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
