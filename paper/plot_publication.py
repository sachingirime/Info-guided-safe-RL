#!/usr/bin/env python3
"""
Publication-quality figures for CDC paper.
Loads eval_results/results.json and generates 5 new figures.

Usage:
    python plot_publication.py [--results eval_results/results.json] [--out-dir eval_results]
"""
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

# ─── Style ──────────────────────────────────────────────────────────────────

COLORS = {
    "Baseline: EMGR only":           "#9E9E9E",
    "Ablation: EMGR+PF+KL":         "#E91E63",
    "Stage 1: Static (small spawn)": "#2196F3",
    "Stage 2: Static (full domain)": "#FF9800",
    "Stage 3: Mobile source":        "#4CAF50",
}
SHORT = {
    "Baseline: EMGR only":           "MLE+EMGR",
    "Ablation: EMGR+PF+KL":         "MLE+EMGR+PF+KL",
    "Stage 1: Static (small spawn)": "Stage 1",
    "Stage 2: Static (full domain)": "Stage 2",
    "Stage 3: Mobile source":        "Stage 3",
}
# Order for consistent plotting
ORDER = [
    "Baseline: EMGR only",
    "Ablation: EMGR+PF+KL",
    "Stage 1: Static (small spawn)",
    "Stage 2: Static (full domain)",
    "Stage 3: Mobile source",
]

def set_style():
    plt.rcParams.update({
        "font.family": "serif",
        "text.usetex": False,
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 7,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "lines.linewidth": 1.2,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "grid.linewidth": 0.4,
    })


def pad_and_stack(series_list, max_len=None, fill_last=True):
    """Stack variable-length series into a 2D array, padding with last value."""
    if not series_list:
        return np.array([])
    if max_len is None:
        max_len = max(len(s) for s in series_list)
    out = np.full((len(series_list), max_len), np.nan)
    for i, s in enumerate(series_list):
        n = min(len(s), max_len)
        out[i, :n] = s[:n]
        if fill_last and n < max_len and len(s) > 0:
            out[i, n:] = s[-1]
    return out


# ─── Figure 1: Cumulative Success Curve ────────────────────────────────────

def plot_cumulative_success(data, out_dir):
    """
    For each method, plot the fraction of episodes that have achieved
    dist < 5m by tracking step t. Shows both speed and reliability.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.5))

    max_steps = 800

    for name in ORDER:
        results = data.get(name, [])
        if not results:
            continue
        n = len(results)
        # For each episode, find the first step where dist < 5.0
        first_success_step = []
        for r in results:
            ts = r["ts_dist"]
            found = False
            for t, d in enumerate(ts):
                if d < 5.0:
                    first_success_step.append(t)
                    found = True
                    break
            if not found:
                first_success_step.append(np.inf)

        # Compute cumulative fraction at each step
        steps = np.arange(max_steps)
        cum_frac = np.array([np.sum(np.array(first_success_step) <= t) / n
                             for t in steps])

        color = COLORS[name]
        ax.plot(steps, cum_frac * 100, color=color, label=SHORT[name])

    ax.set_xlabel("Tracking Step")
    ax.set_ylabel("Cumulative Success Rate (%)")
    ax.set_ylim(-2, 105)
    ax.set_xlim(0, max_steps)
    ax.axhline(y=100, color="k", linestyle=":", linewidth=0.4, alpha=0.3)
    ax.legend(loc="upper left", framealpha=0.95, edgecolor="none",
              fontsize=5.5, handlelength=1.0, handletextpad=0.4,
              labelspacing=0.3, borderpad=0.3)
    ax.grid(True, alpha=0.25)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))

    fig.savefig(f"{out_dir}/fig_cumulative_success.pdf")
    fig.savefig(f"{out_dir}/fig_cumulative_success.png")
    plt.close(fig)
    print(f"  Saved: fig_cumulative_success.pdf")


# ─── Figure 2: MLE Estimation Error Evolution ─────────────────────────────

def plot_estimation_error(data, out_dir):
    """
    Median + IQR of MLE estimation error over time for all methods.
    Shows information-gain dynamics.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    max_steps = 800

    for name in ORDER:
        results = data.get(name, [])
        if not results:
            continue
        errs = [r["ts_mle_err"] for r in results]
        mat = pad_and_stack(errs, max_len=max_steps)
        median = np.nanmedian(mat, axis=0)
        p25 = np.nanpercentile(mat, 25, axis=0)
        p75 = np.nanpercentile(mat, 75, axis=0)
        steps = np.arange(max_steps)

        color = COLORS[name]
        ax.plot(steps, median, color=color, label=SHORT[name])
        ax.fill_between(steps, p25, p75, color=color, alpha=0.12)

    ax.set_xlabel("Tracking Step")
    ax.set_ylabel("Estimation Error (m)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", framealpha=0.9, edgecolor="none", fontsize=6.5)
    ax.grid(True, alpha=0.25)

    fig.savefig(f"{out_dir}/fig_estimation_error.pdf")
    fig.savefig(f"{out_dir}/fig_estimation_error.png")
    plt.close(fig)
    print(f"  Saved: fig_estimation_error.pdf")


# ─── Figure 3: Final Distance ECDF ────────────────────────────────────────

def plot_final_distance_ecdf(data, out_dir):
    """
    Empirical CDF of final distances. Shows the full distribution of
    outcomes. Steeper rise near 0 = better. Vertical line at 5m = success.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.5))

    for name in ORDER:
        results = data.get(name, [])
        if not results:
            continue
        dists = sorted([r["final_dist"] for r in results])
        n = len(dists)
        ecdf_y = np.arange(1, n + 1) / n

        color = COLORS[name]
        ax.step(dists, ecdf_y * 100, color=color, label=SHORT[name], where="post")

    ax.axvline(x=5.0, color="red", linestyle="--", linewidth=0.8, alpha=0.6,
               label="Success (5m)")
    ax.set_xlabel("Final Distance to Source (m)")
    ax.set_ylabel("Cumulative Fraction (%)")
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 105)
    ax.legend(loc="lower right", framealpha=0.9, edgecolor="none")
    ax.grid(True, alpha=0.25)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))

    fig.savefig(f"{out_dir}/fig_final_distance_ecdf.pdf")
    fig.savefig(f"{out_dir}/fig_final_distance_ecdf.png")
    plt.close(fig)
    print(f"  Saved: fig_final_distance_ecdf.pdf")


# ─── Figure 4: Outcome Breakdown ──────────────────────────────────────────

def plot_outcome_breakdown(data, out_dir):
    """
    Horizontal stacked bar: success / plume_lost / failed for each method.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.2))

    methods = []
    success_pcts = []
    plume_lost_pcts = []
    failed_pcts = []

    for name in reversed(ORDER):  # reversed so top bar = first method
        results = data.get(name, [])
        if not results:
            continue
        n = len(results)
        outcomes = [r.get("outcome", "failed") for r in results]
        n_s = sum(1 for o in outcomes if o == "success")
        n_p = sum(1 for o in outcomes if o == "plume_lost")
        n_f = n - n_s - n_p

        methods.append(SHORT[name])
        success_pcts.append(100 * n_s / n)
        plume_lost_pcts.append(100 * n_p / n)
        failed_pcts.append(100 * n_f / n)

    y = np.arange(len(methods))
    bar_h = 0.55

    ax.barh(y, success_pcts, bar_h, color="#4CAF50", label="Success", zorder=3)
    ax.barh(y, plume_lost_pcts, bar_h, left=success_pcts,
            color="#FF9800", label="Plume Lost", zorder=3)
    left2 = [s + p for s, p in zip(success_pcts, plume_lost_pcts)]
    ax.barh(y, failed_pcts, bar_h, left=left2,
            color="#F44336", label="Failed", zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlabel("Fraction of Episodes (%)")
    ax.set_xlim(0, 105)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.legend(loc="lower right", framealpha=0.9, edgecolor="none",
              ncol=3, fontsize=7)
    ax.grid(True, axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    # Add percentage labels on bars
    for i in range(len(methods)):
        if success_pcts[i] > 8:
            ax.text(success_pcts[i] / 2, i, f"{success_pcts[i]:.0f}%",
                    ha="center", va="center", fontsize=6.5, color="white",
                    fontweight="bold")
        if plume_lost_pcts[i] > 8:
            ax.text(success_pcts[i] + plume_lost_pcts[i] / 2, i,
                    f"{plume_lost_pcts[i]:.0f}%",
                    ha="center", va="center", fontsize=6.5, color="white",
                    fontweight="bold")
        if failed_pcts[i] > 8:
            ax.text(left2[i] + failed_pcts[i] / 2, i,
                    f"{failed_pcts[i]:.0f}%",
                    ha="center", va="center", fontsize=6.5, color="white",
                    fontweight="bold")

    fig.savefig(f"{out_dir}/fig_outcome_breakdown.pdf")
    fig.savefig(f"{out_dir}/fig_outcome_breakdown.png")
    plt.close(fig)
    print(f"  Saved: fig_outcome_breakdown.pdf")


# ─── Figure 5: Adaptive Mechanism Dashboard ────────────────────────────────

def plot_adaptive_dashboard(data, out_dir):
    """
    3-panel figure for Stage 3 showing the adaptive loop:
      Top:    Distance to source + MLE error (median + IQR)
      Middle: KL mismatch (median + IQR)
      Bottom: Meta-weight w_act (median + IQR)
    """
    set_style()
    name = "Stage 3: Mobile source"
    results = data.get(name, [])
    if not results:
        print("  Skipped: fig_adaptive_dashboard (no Stage 3 data)")
        return

    max_steps = 600
    steps = np.arange(max_steps)

    dist_mat = pad_and_stack([r["ts_dist"] for r in results], max_len=max_steps)
    mle_mat = pad_and_stack([r["ts_mle_err"] for r in results], max_len=max_steps)
    kl_mat = pad_and_stack([r["ts_kl"] for r in results], max_len=max_steps)
    wact_mat = pad_and_stack([r["ts_wact"] for r in results], max_len=max_steps)

    fig, axes = plt.subplots(3, 1, figsize=(3.5, 4.5), sharex=True)

    def plot_band(ax, mat, color, label):
        med = np.nanmedian(mat, axis=0)
        p25 = np.nanpercentile(mat, 25, axis=0)
        p75 = np.nanpercentile(mat, 75, axis=0)
        ax.plot(steps, med, color=color, label=label)
        ax.fill_between(steps, p25, p75, color=color, alpha=0.15)
        return med

    # Panel 1: Distance + MLE Error
    ax = axes[0]
    plot_band(ax, dist_mat, "#4CAF50", "Dist. to source")
    plot_band(ax, mle_mat, "#2196F3", "MLE error")
    ax.axhline(y=5.0, color="red", linestyle="--", linewidth=0.7, alpha=0.5)
    ax.set_ylabel("Distance (m)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", framealpha=0.9, edgecolor="none", fontsize=6.5)
    ax.grid(True, alpha=0.25)

    # Panel 2: KL Mismatch
    ax = axes[1]
    plot_band(ax, kl_mat, "#E91E63", "KL mismatch")
    ax.set_ylabel(r"$D_{\mathrm{KL}}$")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", framealpha=0.9, edgecolor="none", fontsize=6.5)
    ax.grid(True, alpha=0.25)

    # Panel 3: Meta-weight w_act
    ax = axes[2]
    plot_band(ax, wact_mat, "#FF9800", r"$w_{\mathrm{act}}$")
    ax.set_ylabel(r"$w_{\mathrm{act}}$")
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Tracking Step")
    ax.legend(loc="upper right", framealpha=0.9, edgecolor="none", fontsize=6.5)
    ax.grid(True, alpha=0.25)

    # Shared phase annotations
    # Annotate exploration vs exploitation transition
    for ax in axes:
        ax.axvspan(0, 50, color="gray", alpha=0.06)

    fig.align_ylabels(axes)
    fig.subplots_adjust(hspace=0.08)

    fig.savefig(f"{out_dir}/fig_adaptive_dashboard.pdf")
    fig.savefig(f"{out_dir}/fig_adaptive_dashboard.png")
    plt.close(fig)
    print(f"  Saved: fig_adaptive_dashboard.pdf")


# ─── Figure 6: CBF Safety Violin Plots ────────────────────────────────────

def plot_cbf_safety(data, out_dir):
    """
    Violin + box plot of minimum barrier function h(x) per method.
    Shows safety margin distribution. h(x) > 0 means no violation.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.5))

    plot_data = []
    labels = []
    colors_list = []

    for name in ORDER:
        results = data.get(name, [])
        if not results:
            continue
        # Per-episode minimum barrier
        min_barriers = [min(r["ts_min_barrier"]) for r in results
                        if r["ts_min_barrier"]]
        if min_barriers:
            plot_data.append(min_barriers)
            labels.append(SHORT[name])
            colors_list.append(COLORS[name])

    if not plot_data:
        print("  Skipped: fig_cbf_safety (no data)")
        return

    parts = ax.violinplot(plot_data, positions=range(len(plot_data)),
                          showextrema=False, showmedians=False)

    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(colors_list[i])
        pc.set_alpha(0.3)
        pc.set_edgecolor(colors_list[i])

    # Overlay box plots
    bp = ax.boxplot(plot_data, positions=range(len(plot_data)),
                    widths=0.2, patch_artist=True,
                    showfliers=False, zorder=3)
    for i, (box, median) in enumerate(zip(bp["boxes"], bp["medians"])):
        box.set_facecolor(colors_list[i])
        box.set_alpha(0.6)
        box.set_edgecolor(colors_list[i])
        median.set_color("white")
        median.set_linewidth(1.5)

    for element in ["whiskers", "caps"]:
        for i, line in enumerate(bp[element]):
            line.set_color(colors_list[i // 2])
            line.set_linewidth(0.8)

    ax.axhline(y=0, color="red", linestyle="--", linewidth=0.8, alpha=0.6,
               label="Violation boundary")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Min Barrier $h(x)$ (m)")
    ax.legend(loc="upper left", framealpha=0.9, edgecolor="none", fontsize=6.5)
    ax.grid(True, axis="y", alpha=0.25)

    fig.savefig(f"{out_dir}/fig_cbf_safety.pdf")
    fig.savefig(f"{out_dir}/fig_cbf_safety.png")
    plt.close(fig)
    print(f"  Saved: fig_cbf_safety.pdf")


# ─── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate publication figures")
    parser.add_argument("--results", default="eval_results/results.json")
    parser.add_argument("--out-dir", default="eval_results")
    args = parser.parse_args()

    with open(args.results) as f:
        data = json.load(f)

    print(f"Loaded {sum(len(v) for v in data.values())} episodes across "
          f"{len(data)} configs")

    print("\nGenerating publication figures...")
    plot_cumulative_success(data, args.out_dir)
    plot_estimation_error(data, args.out_dir)
    plot_final_distance_ecdf(data, args.out_dir)
    plot_outcome_breakdown(data, args.out_dir)
    plot_adaptive_dashboard(data, args.out_dir)
    plot_cbf_safety(data, args.out_dir)
    print("\nDone.")


if __name__ == "__main__":
    main()
