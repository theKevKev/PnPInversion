"""Summarize paired effects for a completed shared-inversion experiment."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

from .controlnet_reference import METRICS


CONTRASTS = (
    ("Direct Inversion vs. DDIM + P2P", "directinversion+p2p", "ddim+p2p"),
    ("Pose vs. zero residual", "controlnet-pose", "ddim-target-only"),
    ("Depth vs. zero residual", "controlnet-depth", "ddim-target-only"),
)
DIRECTIONS = (1, -1, 1)


def summarize(run):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    import numpy as np

    with (run / "metrics.csv").open(newline="") as file:
        rows = {(r["image_id"], r["method"]): r for r in csv.DictReader(file)}
    image_ids = sorted({key[0] for key in rows})
    table = []
    figure = Figure(figsize=(10, 3.2), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3)
    for metric, direction, axis, title in zip(
        METRICS, DIRECTIONS, axes, ("Outside-mask SSIM", "Outside-mask LPIPS", "Target CLIP")
    ):
        axis.axvline(0, color="#748595", linewidth=0.9)
        for index, (label, method, reference) in enumerate(CONTRASTS):
            differences = []
            for image_id in image_ids:
                a = rows[image_id, method][metric]
                b = rows[image_id, reference][metric]
                if a and b and math.isfinite(float(a)) and math.isfinite(float(b)):
                    differences.append(direction * (float(a) - float(b)))
            if not differences:
                continue
            wins = sum(value > 0 for value in differences)
            average = mean(differences)
            table.append((label, metric, len(differences), wins, average))
            jitter = np.linspace(-0.15, 0.15, len(differences))
            axis.scatter(differences, index + jitter, s=24, alpha=0.65, color="#326a9a")
            axis.scatter(average, index, s=58, marker="D", color="#ad5029", zorder=3)
        axis.set_title(title)
        axis.set_ylim(len(CONTRASTS) - 0.55, -0.55)
        axis.set_yticks(range(len(CONTRASTS)), [c[0] for c in CONTRASTS] if axis is axes[0] else [])
        axis.set_xlabel("Paired improvement →")
        axis.grid(axis="x", alpha=0.2)
    figure.savefig(run / "paired_effects.pdf")
    with (run / "paired_effects.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("comparison", "metric", "images", "wins", "mean_improvement"))
        writer.writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    summarize(parser.parse_args().run)
