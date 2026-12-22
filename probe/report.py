from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPORT_FILE = "report.md"
PLOT_FILE = "auroc_by_layer.png"

SURFACE = "#ffffff"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
SERIES = {"first": "#257de0", "last": "#f47230"}
POSITION_LABELS = {"first": "before the answer", "last": "after the answer"}
FAMILY_LABELS = {
    "length": "Question and answer length",
    "entropy": "Token entropy and log-probability",
    "attention": "Attention statistics",
    "hidden": "Hidden states",
    "internal": "Hidden states and attention",
    "combined": "Hidden states, attention and token entropy",
}


def plot_layers(summary: dict, path: Path) -> None:
    curve = summary["layer_curve"]
    baseline = summary["families"]["entropy"]["mean"]
    layers = range(1, len(curve["first"]) + 1)

    figure, axes = plt.subplots(figsize=(9, 4.8), dpi=160, facecolor=SURFACE)
    axes.set_facecolor(SURFACE)
    for position, values in curve.items():
        axes.plot(layers, values, color=SERIES[position], linewidth=2, solid_capstyle="round")
        axes.plot(layers[-1], values[-1], "o", color=SERIES[position], markersize=6)

    ends = {position: values[-1] for position, values in curve.items()}
    low, high = sorted(ends, key=ends.get)
    gap = 0.02 - (ends[high] - ends[low])
    offsets = {low: -max(gap, 0) / 2, high: max(gap, 0) / 2}
    for position, value in ends.items():
        axes.text(
            layers[-1] + 0.5, value + offsets[position],
            f"{POSITION_LABELS[position]}  {value:.2f}",
            color=TEXT, fontsize=9, va="center",
        )

    axes.axhline(baseline, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
    axes.text(1, baseline + 0.006, f"token entropy  {baseline:.2f}", color=MUTED, fontsize=9)

    axes.set_xlim(0.5, layers[-1] + 0.5)
    axes.set_xticks([1, *range(4, layers[-1] + 1, 4)])
    axes.set_xlabel("Layer", color=MUTED, fontsize=9)
    axes.set_ylabel("AUROC, correct vs wrong answer", color=MUTED, fontsize=9)
    axes.tick_params(colors=MUTED, labelsize=9, length=0)
    axes.grid(axis="y", color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(GRID)

    figure.suptitle(
        "Hidden-state probe by layer", x=0.07, y=0.97, ha="left",
        color=TEXT, fontsize=12, fontweight="bold",
    )
    axes.set_title(
        f"{summary['model']}, {summary['questions']} TriviaQA questions, "
        "5-fold cross-validation, fixed regularisation",
        loc="left", color=MUTED, fontsize=9, pad=10,
    )
    figure.subplots_adjust(left=0.07, right=0.8, top=0.86, bottom=0.12)
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)


def _row(label: str, result: dict) -> str:
    folds = result["folds"]
    return f"| {label} | {result['mean']:.3f} | {min(folds):.3f} | {max(folds):.3f} |"


def render(summary: dict) -> str:
    margins = summary["margins"]
    gains = summary["combined_gains"]
    verdict = "passed" if summary["passed"] else "not passed"
    lines = [
        "# Results",
        "",
        f"Model `{summary['model']}`, {summary['questions']} questions, "
        f"{summary['correct']} answered correctly ({summary['accuracy']:.1%}).",
        "",
        "AUROC for separating correct from wrong answers on held-out folds. "
        "Layer, position and regularisation are selected inside each training fold.",
        "",
        "| Signal | Mean | Worst fold | Best fold |",
        "|---|---|---|---|",
        *(_row(FAMILY_LABELS[name], result) for name, result in summary["families"].items()),
        _row("Control: hidden states and attention, shuffled labels", summary["shuffled_control"]),
        "",
        "Single scores without a trained classifier:",
        "",
        "| Score | AUROC |",
        "|---|---|",
        *(f"| {name} | {value:.3f} |" for name, value in summary["single_scores"].items()),
        "",
        f"Criterion: hidden states and attention beat token entropy by at least "
        f"{summary['margin_required']:.2f} AUROC in every fold. Smallest margin: "
        f"{min(margins):+.3f}, largest: {max(margins):+.3f}. Result: {verdict}.",
        "",
        f"Exploratory, added after the first analysis: adding hidden states and attention to "
        f"token entropy changes AUROC by {min(gains):+.3f} to {max(gains):+.3f} per fold.",
        "",
        f"![AUROC by layer]({PLOT_FILE})",
        "",
    ]
    return "\n".join(lines)


def write(summary: dict, out_dir: Path) -> Path:
    plot_layers(summary, out_dir / PLOT_FILE)
    path = out_dir / REPORT_FILE
    path.write_text(render(summary), encoding="utf-8", newline="\n")
    return path
