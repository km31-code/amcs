"""Artifact plotting for evaluation runs."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from amcs.common.utils import ensure_dir
from amcs.learning_plane.evaluation.metrics import StressEvent


def plot_run(
    run_df: pd.DataFrame,
    events: list[StressEvent],
    out_path: str | Path,
    title: str,
) -> str:
    ensure_dir(Path(out_path).parent)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(run_df["timestamp"], run_df["equity"], label="equity")
    axes[0].set_ylabel("Equity")

    axes[1].plot(run_df["timestamp"], run_df["exposure"], label="exposure", color="tab:orange")
    axes[1].set_ylabel("Exposure")

    axes[2].plot(run_df["timestamp"], run_df["uncertainty"], label="uncertainty", color="tab:green")
    axes[2].set_ylabel("Uncertainty")
    axes[2].set_xlabel("Time")

    for ev in events:
        s = run_df.iloc[ev.start_idx]["timestamp"]
        e = run_df.iloc[min(ev.end_idx, len(run_df) - 1)]["timestamp"]
        for ax in axes:
            ax.axvspan(s, e, color="red", alpha=0.08)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return str(out_path)
