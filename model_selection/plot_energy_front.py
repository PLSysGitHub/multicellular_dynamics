"""Energy-distance complexity fronts and paired-score insets."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, MaxNLocator
import numpy as np


CELL_COLORS = {"MCF10A": "#55b93a", "HT1080": "#3ab9b5", "MDA-MB-231": "#ff5733"}


def read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def plot(results, output, *, xlim=(0, 20), ylim=(0, 10), figsize=(13, 4.8),
         cmap="RdYlGn_r", clim=(0, 5), color_by="stat-distance", fontsize=13,
         point_size=35, titles=True, inset_bounds=(0.57, 0.60, 0.37, 0.33),
         style="default", transparent=False):
    results, output = Path(results), Path(output)
    scores = read_csv(results / "scores.csv")
    comparisons = read_csv(results / "paired_comparisons.csv")
    cells = list(dict.fromkeys(row["cell_type"] for row in scores))
    if not cells:
        raise ValueError("No models to plot")
    with plt.style.context(style), plt.rc_context({"font.size": fontsize, "axes.spines.top": True,
                                                  "axes.spines.right": True, "pdf.fonttype": 42}):
        have_cbar = color_by == "stat-distance"
        fig = plt.figure(figsize=figsize, layout="constrained")
        gs = fig.add_gridspec(1, len(cells) + int(have_cbar),
                             width_ratios=[1] * len(cells) + ([0.045] if have_cbar else []))
        axes, norm = [], Normalize(*clim)
        cm = plt.get_cmap(cmap)
        for i, cell in enumerate(cells):
            ax = fig.add_subplot(gs[0, i], sharey=axes[0] if axes else None)
            axes.append(ax)
            rows = [r for r in scores if r["cell_type"] == cell]
            front = sorted([r for r in rows if r["is_front"] == "True"],
                           key=lambda r: int(r["n_basis_functions"]))
            color = lambda r: (cm(norm(float(r["distance_to_selected"]))) if have_cbar
                               else CELL_COLORS.get(cell, "#555555"))
            ax.plot([int(r["n_basis_functions"]) for r in front],
                    [float(r["energy_distance"]) for r in front], color=plt.rcParams["text.color"],
                    lw=1.3, zorder=2)
            for r in sorted(rows, key=lambda r: r["is_front"] == "True"):
                selected, best, on_front = r["is_selected"] == "True", r["is_best"] == "True", r["is_front"] == "True"
                marker = "s" if selected else "*" if best else "o"
                size = point_size * (2 if selected else 4 if best else 1.5 if on_front else 1)
                ax.scatter(int(r["n_basis_functions"]), float(r["energy_distance"]),
                           s=size, marker=marker, facecolor="#2794ff" if selected else color(r),
                           edgecolor=plt.rcParams["text.color"] if on_front else "none",
                           linewidth=1.0, zorder=4 if on_front else 3)
            ax.set(xlim=xlim, ylim=ylim, xlabel=r"Number of basis functions ($N_{\mathrm{b}}$)")
            ax.set_box_aspect(1)
            ax.xaxis.set_major_locator(MultipleLocator(5))
            ax.xaxis.set_minor_locator(MultipleLocator(1))
            if i == 0:
                ax.set_ylabel(r"Energy Distance ($D_{\mathrm{E}}$)")
            else:
                ax.tick_params(labelleft=False)
            if titles:
                ax.set_title(cell)
            ax.grid(False)
            inset = ax.inset_axes(inset_bounds)
            paired = sorted([r for r in comparisons if r["cell_type"] == cell],
                            key=lambda r: int(r["n_basis_functions"]))
            if not paired:
                raise ValueError(f"No paired comparisons for {cell}")
            selected_id = next(r["identifier"] for r in rows if r["is_selected"] == "True")
            for j, r in enumerate(paired):
                selected = r["identifier"] == selected_id
                best = r["identifier"] == r["best_identifier"]
                median, lo, hi = [float(r[k]) for k in ("median_delta_de", "lower_delta_de", "upper_delta_de")]
                marker = "s" if selected else "*" if best else "o"
                c = "#2794ff" if selected else "#858b94"
                inset.errorbar(j, median, yerr=np.array([[median - lo], [hi - median]]),
                               fmt=marker, color=c, ecolor=c, markersize=5 if not best else 7,
                               markeredgecolor=plt.rcParams["text.color"], markeredgewidth=0.5,
                               capsize=2, linewidth=1.0)
            inset.axhline(0, color=plt.rcParams["text.color"], lw=0.8)
            inset.set_xticks(range(len(paired)), [r["n_basis_functions"] for r in paired])
            inset.set_xlim(-0.6, len(paired) - 0.4)
            inset.set_ylabel(r"Paired $\Delta D_{\mathrm{E}}$", fontsize=fontsize * 0.7, labelpad=2)
            inset.set_xlabel(r"$N_{\mathrm{b}}$", fontsize=fontsize * 0.7, labelpad=0)
            inset.tick_params(labelsize=fontsize * 0.65, pad=1)
            inset.yaxis.set_major_locator(MaxNLocator(3))
            inset.grid(False)
            for spine in inset.spines.values():
                spine.set_visible(True)
        if have_cbar:
            cax = fig.add_subplot(gs[0, -1])
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cm), cax=cax)
            cb.set_label(r"$D_{\mathrm{E}}(S_{\mathrm{m}}, S_{\mathrm{selected}})$")
            cb.set_ticks(np.linspace(*clim, 6))
        handles = [Line2D([], [], marker="o", color=plt.rcParams["text.color"], markerfacecolor="none", label="complexity front"),
                   Line2D([], [], marker="*", color="none", markeredgecolor=plt.rcParams["text.color"], markerfacecolor="#858b94", markersize=10, label=r"lowest $D_{\mathrm{E}}$"),
                   Line2D([], [], marker="s", color="none", markeredgecolor=plt.rcParams["text.color"], markerfacecolor="#2794ff", label="selected simplest")]
        fig.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False, fontsize=fontsize * 0.8)
        if transparent:
            fig.patch.set_alpha(0)
            for ax in fig.axes:
                ax.patch.set_alpha(0)
                for child in ax.child_axes:
                    child.patch.set_alpha(0)
        # A square panel can be shorter than its GridSpec slot. Match the
        # colorbar to the actual panel, rather than to the larger slot.
        fig.canvas.draw()
        fig.set_layout_engine(None)
        if have_cbar:
            box, cb_box = axes[-1].get_position(), cax.get_position()
            cax.set_position([cb_box.x0, box.y0, cb_box.width, box.height])
        output.parent.mkdir(parents=True, exist_ok=True)
        for suffix in (".pdf", ".png"):
            fig.savefig(output.with_suffix(suffix), dpi=220, transparent=transparent)
        return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, default=Path("energy_front"))
    parser.add_argument("--xlim", nargs=2, type=float, default=(0, 20))
    parser.add_argument("--ylim", nargs=2, type=float, default=(0, 10))
    parser.add_argument("--figsize", nargs=2, type=float, default=(13, 4.8))
    parser.add_argument("--cmap", default="RdYlGn_r")
    parser.add_argument("--clim", nargs=2, type=float, default=(0, 5))
    parser.add_argument("--color-by", choices=("stat-distance", "cell"), default="stat-distance")
    parser.add_argument("--fontsize", type=float, default=13)
    parser.add_argument("--point-size", type=float, default=35)
    parser.add_argument("--inset-bounds", nargs=4, type=float, default=(0.57, 0.60, 0.37, 0.33))
    parser.add_argument("--no-titles", action="store_true")
    parser.add_argument("--style", default="default")
    parser.add_argument("--transparent", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    plot(args.results, args.output, xlim=args.xlim, ylim=args.ylim, figsize=args.figsize,
         cmap=args.cmap, clim=args.clim, color_by=args.color_by, fontsize=args.fontsize,
         point_size=args.point_size, titles=not args.no_titles, inset_bounds=args.inset_bounds,
         style=args.style, transparent=args.transparent)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
