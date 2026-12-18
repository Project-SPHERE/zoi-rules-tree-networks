import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

import zoi_transfer_summary as ts
from zoi_figures import MM, label, save, style

METHODS = [("fixed", "Learned rule, fixed", "o", "black"),
           ("refit", "Same structure, refitted", "o", "white"),
           ("single", "Single search", "D", "#CC79A7"),
           ("hgb", "Gradient boosting, tuned", "^", "#56B4E9"),
           ("rf", "Random forest, tuned", "s", "#009E73"),
           ("geom", "Simple geometric model", "x", "#7F7F7F"),
           ("logistic", "Logistic regression", "v", "#E69F00")]
COLUMNS = [("single4000", "Single"), ("union400", "Union"), ("agg400", "Agg"), ("stab200", "Stab$_{200}$"),
           ("stab400", "Stab$_{400}$"), ("stab800", "Stab$_{800}$"), ("terms400", "Terms")]
RULES = [("species_dbh", "species_DBH"), ("sqrt_z", "sqrt_z"), ("pair", "pair")]
SETTINGS = [(0.0, 0.0, "noise-free"), (0.2, 0.0, r"$\sigma=0$"), (0.2, 0.3, r"$\sigma=0.3$ m"), (0.2, 1.0, r"$\sigma=1$ m")]


def transfer_table(root, tuned_files, geom):
    d = ts.load(root)
    keys = ["by", "held_out"]
    stab = d[d["mode"] == "stability"].groupby(keys).agg(
        fixed=("F1_frozen", "mean"), fixed_min=("F1_frozen", "min"), fixed_max=("F1_frozen", "max"),
        refit=("F1_form_refit", "mean"), logistic=("F1_logistic", "first"), distance=("F1_distance", "first"))
    single = d[d["mode"] == "single"].groupby(keys).agg(single=("F1_frozen", "mean"),
                                                       single_min=("F1_frozen", "min"),
                                                       single_max=("F1_frozen", "max"))
    files = [f for f in tuned_files if os.path.exists(f)]
    tuned = pd.concat([pd.read_csv(f, dtype={"held_out": str}) for f in files], ignore_index=True)
    tuned = tuned.drop_duplicates(keys + ["model"], keep="last").pivot_table(index=keys, columns="model", values="F1")
    table = stab.join(single, how="left").join(tuned, how="left")
    parts = [pd.read_csv(os.path.join(geom, f"geom_{by}.csv"), dtype={"held_out": str}).assign(by=by)
             for by in ("plot", "type") if os.path.exists(os.path.join(geom, f"geom_{by}.csv"))]
    if parts:
        table = table.join(pd.concat(parts).set_index(keys)["F1_test"].rename("geom"), how="left")
    return table.reset_index()


def recovery_matrix(path):
    rec = pd.read_csv(path)
    rows = []
    for truth, name in RULES:
        for width, sigma, setting in SETTINGS:
            part = rec[(rec["truth"] == truth) & np.isclose(rec["width"], width) & np.isclose(rec["sigma"], sigma)]
            values = {v: part.loc[part["variant"] == v, "recovered"] for v, _ in COLUMNS}
            rows.append({"rule": name, "setting": setting,
                         **{v: (float(s.iloc[0]) if len(s) else np.nan) for v, s in values.items()}})
    return pd.DataFrame(rows)


def figure_transfer(table, out):
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 72 * MM), gridspec_kw={"width_ratios": [3, 1.25]})
    for ax, by, title in ((axes[0], "plot", "Held-out plot"), (axes[1], "type", "Held-out forest type")):
        part = table[table["by"] == by].reset_index(drop=True)
        methods = [m for m in METHODS if m[0] in part and part[m[0]].notna().any()]
        width = 0.8 / len(methods)
        for k, (key, name, marker, color) in enumerate(methods):
            x = np.arange(len(part)) + (k - (len(methods) - 1) / 2) * width
            if key in ("fixed", "single"):
                ax.vlines(x, part[f"{key}_min"], part[f"{key}_max"], color=color, lw=1.0)
            face = "white" if key == "refit" else color
            ax.plot(x, part[key], ls="none", marker=marker, ms=3.6, mfc=face, mec="black" if key == "refit" else color,
                    mew=0.9 if marker == "x" else 0.7)
        ax.set_xticks(np.arange(len(part)))
        ax.set_xticklabels([h.replace("_000", "-1").replace("_050", "-2").replace("_100", "-3") for h in part["held_out"]],
                           rotation=40 if by == "plot" else 0,
                           ha="right" if by == "plot" else "center")
        ax.set_xlim(-0.6, len(part) - 0.4)
        ax.set_ylim(0.93, 1.0)
        ax.set_title(title, loc="left", fontsize=7)
        ax.grid(axis="y", color="0.9", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("F1 score on held-out networks")
    label(axes[0], "a")
    label(axes[1], "b")
    handles = [Line2D([], [], ls="none", marker=m, ms=4, mfc="white" if k == "refit" else c,
                      mec="black" if k == "refit" else c, mew=0.7, label=n) for k, n, m, c in METHODS]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.12),
               columnspacing=1.4, handletextpad=0.4)
    fig.subplots_adjust(wspace=0.22, bottom=0.22)
    save(fig, out, "fig_transfer")


def figure_recovery(matrix, out):
    values = matrix[[c for c, _ in COLUMNS]].to_numpy()
    cmap = LinearSegmentedColormap.from_list("rec", ["#FFFFFF", "#9ECAE1", "#08519C"])
    fig, ax = plt.subplots(figsize=(110 * MM, 92 * MM))
    shown = np.ma.masked_invalid(values)
    ax.imshow(shown, cmap=cmap, vmin=0, vmax=10, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        if np.isnan(v):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="0.92", edgecolor="none"))
            ax.text(j, i, "n/a", ha="center", va="center", fontsize=5.5, color="0.5")
        else:
            ax.text(j, i, f"{int(v)}", ha="center", va="center", fontsize=6.5, color="white" if v >= 7 else "black")
    ax.set_xticks(range(len(COLUMNS)))
    ax.set_xticklabels([n for _, n in COLUMNS])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(matrix)))
    ax.set_yticklabels(matrix["setting"])
    for k, (_, name) in enumerate(RULES):
        y = k * len(SETTINGS) + (len(SETTINGS) - 1) / 2
        ax.text(-0.21, y, name, transform=ax.get_yaxis_transform(), rotation=90, ha="center",
                va="center", fontsize=7)
        if k:
            ax.axhline(k * len(SETTINGS) - 0.5, color="black", lw=0.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    noisy = matrix[matrix["setting"] != "noise-free"]
    totals = [noisy[c].sum() if noisy[c].notna().all() else np.nan for c, _ in COLUMNS]
    for j, t in enumerate(totals):
        ax.text(j, len(matrix) - 0.5 + 0.55, "" if np.isnan(t) else f"{int(t)}", ha="center", va="top", fontsize=6.5,
                fontweight="bold")
    ax.text(-0.04, len(matrix) - 0.5 + 0.55, "Noisy total", transform=ax.get_yaxis_transform(), ha="right",
            va="top", fontsize=6.5, fontweight="bold")
    ax.set_ylim(len(matrix) + 0.6, -0.5)
    save(fig, out, "fig_recovery")


def main():
    ap = argparse.ArgumentParser(prog="zoi_fig_results")
    ap.add_argument("--transfer-root", default=os.path.join("results", "s3_transfer_pow"))
    ap.add_argument("--tuned", nargs="+", default=[os.path.join("results", "s3_blackbox_tuned", "tuned_transfer_sym.csv")])
    ap.add_argument("--geom", default=os.path.join("results", "s3_geom"))
    ap.add_argument("--synth", default=os.path.join("results", "s5_report", "synth_recovery.csv"))
    ap.add_argument("--out", default=os.path.join("results", "figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    style()
    table = transfer_table(a.transfer_root, a.tuned, a.geom)
    table.to_csv(os.path.join(a.out, "transfer_table.csv"), index=False)
    figure_transfer(table, a.out)
    print(table.round(4).to_string(index=False))
    if os.path.exists(a.synth):
        matrix = recovery_matrix(a.synth)
        matrix.to_csv(os.path.join(a.out, "recovery_matrix.csv"), index=False)
        figure_recovery(matrix, a.out)
        print()
        print(matrix.to_string(index=False))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
