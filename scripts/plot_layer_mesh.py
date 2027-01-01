"""Plot first-test-mesh stress departures from the saved trained K=8 probes."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap

RESULTS = Path(__file__).resolve().parents[1] / "output/test-time-looping/sharing/layers"
BLOCKS = [1, 2, 8]
INK = "#18374b"
MUTED = "#466376"


def read_maps(directory):
    """Use the block states, not the residual updates or the clearance target."""
    shared = ("sources", "example_xy", "fixed", "ring", "fixed_truth", "ring_truth")
    predictions = []
    for seed in range(3):
        path = directory / f"k8_s{seed}_trained.npz"
        with np.load(path, allow_pickle=False) as data:
            if (data["blocks"] != 8 or data["seed"] != seed or not data["trained"]
                    or data["sse"].shape != (17, 200, 3)
                    or data["targets"].tolist() != ["fixed_stress", "fixed_clearance", "ring_stress"]):
                raise ValueError(f"Expected full trained K=8 probe results in {path}")
            if seed == 0:
                reference = {k: data[k] for k in shared}
            elif any(not np.array_equal(data[k], reference[k]) for k in shared):
                raise ValueError(f"Inconsistent mesh, reference or probe sources in {path}")

            parts = []
            for group, column in (("fixed", 0), ("ring", 2)):
                pred = data[f"{group}_pred"][BLOCKS, :, 0]
                truth = data[f"{group}_truth"][:, 0]
                # Recover the saved first-case error for each plotted readout.
                np.testing.assert_allclose(((pred - truth) ** 2).sum(1),
                                           data["sse"][BLOCKS, 0, column])
                parts.append(pred)
            predictions.append(np.concatenate(parts, axis=1))

    xy = reference["example_xy"]
    fixed, ring = reference["fixed"], reference["ring"]
    idx = np.r_[fixed, ring]
    if (xy.shape != (972, 2) or len(fixed) != 148 or len(ring) != 72
            or np.unique(idx).size != 220 or idx.min() < 0 or idx.max() >= len(xy)):
        raise ValueError("Unexpected probe locations")
    truth = np.r_[reference["fixed_truth"][:, 0], reference["ring_truth"][:, 0]]
    maps = np.vstack([truth, np.mean(predictions, axis=0)])
    if not np.isfinite(maps).all() or not np.isfinite(xy).all():
        raise ValueError("Non-finite probe or mesh values")
    return xy, idx, maps


def plot(xy, idx, maps, path):
    # A shared smooth scale keeps the smaller fixed-site departures visible.
    scale = AsinhNorm(linear_width=35, vmin=-500, vmax=500)
    if np.abs(maps).max() > scale.vmax:
        raise ValueError("The color scale would clip a stress departure")
    colors = LinearSegmentedColormap.from_list(
        "stress", ["#103a75", "#217fae", "#91cede", "#fff4d8",
                   "#f5b86e", "#dc632e", "#961731"], N=512)
    fig = plt.figure(figsize=(12.4, 5.7), facecolor="white")
    fig.text(.035, .912, "Stress departures around the central void",
             color=INK, fontsize=18, weight="bold")
    fig.text(.035, .848, "First test mesh (row 1800)   •   Each colored point shows the stress "
             "at that site minus its mean over 1,000 training meshes.",
             color=MUTED, fontsize=10.4)

    other = np.setdiff1d(np.arange(len(xy)), idx)
    panels = fig.subplots(1, 4, gridspec_kw=dict(left=.035, right=.965, bottom=.285, top=.767, wspace=.082))
    titles = ["Reference", *(f"After block {i}" for i in BLOCKS)]
    for ax, title, field in zip(panels, titles, maps):
        ax.set_title(title, fontsize=12, weight="bold", color=INK, pad=8)
        ax.set(xlim=(-.012, 1.012), ylim=(-.012, 1.012), aspect="equal")
        ax.axis("off")
        ax.scatter(*xy[other].T, s=4.3, c="#cbd5dc", linewidths=0)
        points = ax.scatter(*xy[idx].T, s=16, c=field, cmap=colors, norm=scale,
                            edgecolors="#53646c", linewidths=.24)

    bar = fig.colorbar(points, cax=fig.add_axes([.04, .173, .44, .036]),
                       orientation="horizontal", ticks=[-500, -200, -75, -25, 0, 25, 75, 200, 500],
                       format="%d")
    bar.ax.minorticks_off()
    bar.ax.tick_params(length=3, labelsize=9.5, colors=INK)
    bar.outline.set_visible(False)
    bar.set_label("Stress departure (shared asinh scale)", fontsize=10, color=INK, labelpad=6)
    fig.text(.525, .193, "How to read the probes", color=INK, fontsize=11.5, weight="bold")
    fig.text(.525, .166, "We fit separate probes for 148 fixed sites and 72 inner ring sites.\n"
             "Each prediction averages three training seeds.\n"
             "Gray marks the 752 sites without probes.", va="top", color=MUTED, fontsize=10, linespacing=1.4)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=RESULTS, help="Directory containing probes/")
    args = parser.parse_args()
    plot(*read_maps(args.base / "probes"), args.base / "mesh.png")


if __name__ == "__main__":
    main()
