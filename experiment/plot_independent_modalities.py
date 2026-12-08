import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

from experiment.inspect_dataset import RESULTS


REPORT_PATH = RESULTS / "independent_encoders_evaluation.json"
FIGURE_PATH = RESULTS / "independent-modality-comparison.png"


def main():
    plt.switch_backend("Agg")
    results = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    metrics = results["either"]
    intervals = results["paired_95_percent_bootstrap_intervals"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": "#231b30",
        "axes.labelcolor": "#443651", "axes.edgecolor": "#cfc3dc", "xtick.color": "#443651",
        "ytick.color": "#443651", "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.8, 4.65), facecolor="#f8f6fb")
    fig.subplots_adjust(left=.18, right=.965, bottom=.22, top=.69, wspace=.66)
    fig.text(.04, .909, "Does a standalone encoder pair improve AI detection?", fontsize=20, fontweight="bold")
    fig.text(.041, .831, f"{metrics['pe_av_both/max']['n']} labeled Shorts · Paired predictions on the same creator-disjoint folds", color="#62546e", fontsize=11)
    rows = [
        ("PE-AV for both", "pe_av_both/max", "#745DAA"),
        ("PE-AV video + AST", "pe_av_video_ast/max", "#389B91"),
        ("VideoMAE + PE-AV audio", "videomae_pe_av_audio/max", "#8261AD"),
        ("VideoMAE + AST", "videomae_ast/max", "#145E57"),
    ]
    height = np.arange(len(rows))
    values = [metrics[key]["roc_auc"] for _, key, _ in rows]
    left.barh(height, values, height=.54, color=[color for _, _, color in rows])
    left.set_yticks(height, [label for label, _, _ in rows])
    left.set(xlim=(0, 1), xlabel="ROC-AUC", title="Encoder comparisons using max fusion")
    left.axvline(.5, linestyle="--", color="#8f809d", linewidth=1)
    left.invert_yaxis()
    for index, value in enumerate(values):
        left.text(value + .015, index, f"{value:.3f}", va="center", fontweight="bold")

    paired = [
        ("Standalone max", "independent_max_minus_pe_av_max", "videomae_ast/max", "pe_av_both/max"),
        ("Standalone noisy-OR", "independent_noisy_or_minus_pe_av_noisy_or", "videomae_ast/noisy_or", "pe_av_both/noisy_or"),
        ("Hybrid max*", "hybrid_max_minus_pe_av_max", "pe_av_video_ast/max", "pe_av_both/max"),
    ]
    for index, (_, key, first, second) in enumerate(paired):
        lo, hi = intervals[key]["roc_auc"]
        delta = metrics[first]["roc_auc"] - metrics[second]["roc_auc"]
        right.hlines(index, lo, hi, color="#3f7d75", lw=2.3)
        right.plot(delta, index, "o", color="#145E57", markersize=7)
        high = max(delta, hi)
        right.text(high + .006, index, f"{delta:+.3f}", va="center", color="#145E57", fontweight="bold")
    bounds = [value for _, key, _, _ in paired for value in intervals[key]["roc_auc"]]
    right.set_yticks(range(len(paired)), [label for label, *_ in paired])
    right.set(xlim=(min(min(bounds), 0)-.014, max(max(bounds), 0)+.045), ylim=(-.55, len(paired)-.45),
              xlabel="ROC-AUC change versus PE-AV", title="Paired differences under matched fusion")
    right.invert_yaxis()
    right.axvline(0, linestyle="--", color="#8f809d", linewidth=1)
    right.xaxis.set_major_locator(MultipleLocator(.05))
    for ax in (left, right):
        ax.set_facecolor("#f8f6fb")
        ax.grid(axis="x", color="#eae4ef", linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    fig.text(.041, .074, f"95% paired bootstrap intervals from {results['protocol']['bootstrap_creator_resamples']:,} creator-level resamples. "
             "*Hybrid interval is exploratory.", color="#62546e", fontsize=9.5)
    fig.savefig(FIGURE_PATH, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
