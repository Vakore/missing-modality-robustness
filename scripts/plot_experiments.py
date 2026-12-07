"""
Plot the extended experiment results.

Produces two figures from experiment_results.json:

  degradation_bands.png  baseline (dropout 0.0) versus a chosen dropout value,
                         mean MAE across the seven conditions with a shaded band
                         for +/- one standard deviation across seeds.

  tradeoff_curve.png     dropout probability on the x-axis against two curves:
                         full-modality MAE and the average MAE over the six
                         degraded conditions, each with an error band. This shows
                         the robustness-versus-accuracy tradeoff of the dropout
                         rate.

Usage:
    python plot_experiments.py                 # compares 0.0 vs 0.3 by default
    python plot_experiments.py --compare 0.5
"""
import argparse
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONDITIONS = [
    "full", "text_only", "audio_only", "video_only",
    "text+audio", "text+video", "audio+video",
]
DEGRADED = [c for c in CONDITIONS if c != "full"]


def fmt_dropout(d):
    """Match the string keys used in the aggregated results."""
    return str(float(d))


def degradation_bands(agg, baseline_key, compare_key):
    x = range(len(CONDITIONS))
    fig, ax = plt.subplots(figsize=(8, 5))

    for key, label in [(baseline_key, f"baseline (p={baseline_key})"),
                       (compare_key, f"dropout (p={compare_key})")]:
        means = np.array([agg[key][c]["mae_mean"] for c in CONDITIONS])
        stds = np.array([agg[key][c]["mae_std"] for c in CONDITIONS])
        ax.plot(x, means, marker="o", label=label)
        ax.fill_between(x, means - stds, means + stds, alpha=0.2)

    ax.set_xticks(list(x))
    ax.set_xticklabels(CONDITIONS, rotation=30, ha="right")
    ax.set_ylabel("MAE (lower is better)")
    ax.set_title("Error under missing modalities (mean +/- std over seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("degradation_bands.png", dpi=150)
    print("Saved degradation_bands.png")


def tradeoff_curve(agg):
    dropouts = sorted(float(k) for k in agg.keys())
    full_mean, full_std, deg_mean, deg_std = [], [], [], []

    for d in dropouts:
        key = fmt_dropout(d)
        full_mean.append(agg[key]["full"]["mae_mean"])
        full_std.append(agg[key]["full"]["mae_std"])
        # average the degraded-condition means, and combine their stds in quadrature
        dm = np.array([agg[key][c]["mae_mean"] for c in DEGRADED])
        ds = np.array([agg[key][c]["mae_std"] for c in DEGRADED])
        deg_mean.append(dm.mean())
        deg_std.append(np.sqrt((ds ** 2).mean()))

    full_mean, full_std = np.array(full_mean), np.array(full_std)
    deg_mean, deg_std = np.array(deg_mean), np.array(deg_std)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(dropouts, full_mean, marker="o", label="full modality")
    ax.fill_between(dropouts, full_mean - full_std, full_mean + full_std, alpha=0.2)
    ax.plot(dropouts, deg_mean, marker="s", label="degraded average")
    ax.fill_between(dropouts, deg_mean - deg_std, deg_mean + deg_std, alpha=0.2)

    ax.set_xlabel("training-time modality dropout probability")
    ax.set_ylabel("MAE (lower is better)")
    ax.set_title("Robustness vs accuracy tradeoff of modality dropout")
    ax.legend()
    fig.tight_layout()
    fig.savefig("tradeoff_curve.png", dpi=150)
    print("Saved tradeoff_curve.png")


def main(compare):
    with open("experiment_results.json") as f:
        agg = json.load(f)["aggregated"]

    baseline_key = fmt_dropout(0.0)
    compare_key = fmt_dropout(compare)
    if baseline_key not in agg:
        raise SystemExit("No dropout=0.0 baseline in results; rerun the sweep including 0.0.")
    if compare_key not in agg:
        raise SystemExit(f"No dropout={compare} in results. Available: {sorted(agg.keys())}")

    degradation_bands(agg, baseline_key, compare_key)
    tradeoff_curve(agg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", type=float, default=0.3,
                        help="dropout value to compare against the baseline")
    args = parser.parse_args()
    main(args.compare)
