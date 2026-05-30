"""CLI: generate v4 proof pack from run artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from amcs.common.logging import get_logger
from amcs.common.utils import ensure_dir
from amcs.learning_plane.evaluation.proof_pack import generate_proof_pack


LOGGER = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate v4 proof pack")
    p.add_argument("--runs", nargs="+", required=True, help="Run roots (first one used as primary)")
    p.add_argument("--output-dir", default="artifacts/v4_evaluation_pack")
    p.add_argument("--ablation-matrix", default="")
    p.add_argument("--windows-json", default="")
    p.add_argument("--memory-json", default="")
    p.add_argument("--self-repair-json", default="")
    p.add_argument("--metadata-json", default="")
    p.add_argument("--derisk-threshold", type=float, default=0.3)
    return p.parse_args()


def _load_json(path: str | Path | None) -> dict:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    primary = Path(args.runs[0])
    out_dir = ensure_dir(Path(args.output_dir))

    ablation_matrix = args.ablation_matrix
    windows = []
    memory = {}
    self_repair = {}
    metadata = {}

    if not ablation_matrix:
        summary = _load_json(primary / "ablation_summary.json")
        ablation_matrix = summary.get("result", {}).get("ablation_matrix_path", "")
        windows = summary.get("windows", [])
    if not ablation_matrix:
        guess = primary / "ablation_matrix.csv"
        if guess.exists():
            ablation_matrix = str(guess)

    if args.windows_json:
        windows = _load_json(args.windows_json).get("windows", windows)

    pipeline_summary = _load_json(primary / "v4_pipeline_summary.json")
    if not memory:
        memory = pipeline_summary.get("memory_results", {})
    if not self_repair:
        self_repair = pipeline_summary.get("self_repair", {})
    if not metadata:
        metadata = pipeline_summary.get("metadata", {})

    if args.memory_json:
        memory = _load_json(args.memory_json)
    if args.self_repair_json:
        self_repair = _load_json(args.self_repair_json)
    if args.metadata_json:
        metadata = _load_json(args.metadata_json)

    pack = generate_proof_pack(
        runs_root=primary,
        out_dir=out_dir,
        ablation_matrix_path=ablation_matrix,
        windows=windows,
        memory_results=memory,
        self_repair_results=self_repair,
        metadata=metadata,
        derisk_threshold=args.derisk_threshold,
    )

    out = out_dir / "proof_pack_summary.json"
    out.write_text(json.dumps(pack, indent=2, sort_keys=True), encoding="utf-8")
    LOGGER.info("Proof pack written: %s", out)


if __name__ == "__main__":
    main()
