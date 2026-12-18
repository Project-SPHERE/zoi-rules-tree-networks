import argparse
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

import zoi_core as z

MM = 1 / 25.4
COLORS = ["#0072B2", "#009E73", "#E69F00", "#7F7F7F"]
NAMES = {"110": "Norway spruce", "210": "Silver fir", "410": "European beech", "other": "Other species"}
ERROR = "#D55E00"
FINAL = "1@sp + pow(dbh)@sp"
ALTERNATIVES = {"log(dbh)@sp + p067(dbh)@sp": r"$\alpha_g\log\mathrm{DBH}$" + "\n" + r"$+\beta_g\,\mathrm{DBH}^{EXP}$",
                "log(dbh)@sp + pow(dbh)@sp": r"$\alpha_g\log\mathrm{DBH}$" + "\n" + r"$+\beta_g\,\mathrm{DBH}^{EXP}$",
                "dbh@sp + pow(dbh)@sp": r"$\alpha_g\,\mathrm{DBH}$" + "\n" + r"$+\beta_g\,\mathrm{DBH}^{EXP}$"}
LIBRARY_EXPONENTS = [0.33, 0.5, 0.67, 0.75, 1.0]


def style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
        "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold", "mathtext.cal": "sans",
    })


def label(ax, text):
    ax.text(-0.14, 1.02, text, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def radius_function(model, labels):
    terms = []
    for c in model.coefficients():
        m = re.fullmatch(r"(\w+)\((\w+)\)", c["term"])
        tr = None if c["term"] == "1" else (m.group(1) if m else "id")
        terms.append((tr, c["group"], c["value"]))

    def f(g, d):
        out = np.zeros_like(np.asarray(d, dtype=float))
        for tr, group, value in terms:
            if group in ("all", labels[g]):
                out = out + value * (1.0 if tr is None else z.TRANSFORMS[tr](np.asarray(d, dtype=float)))
        return out
    return f


def power_exponent(form):
    return next((z.exponent(t) for a, t, _ in form.node if a == "dbh" and z.exponent(t) not in (None, 1.0, 2.0)), None)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def figure_map(p, model, form, scales, G, labels, out):
    pred = model.predict(p)
    radii = z.node_radii(model, p)
    cs = z.conflict_set(form, [p], scales, G)
    index = {name: k for k, name in enumerate(p.names.astype(str))}
    iis = [(index[r["tree_i"]], index[r["tree_j"]], r["edge"]) for r in (cs["pairs"] if cs else [])]
    iis_keys = {(min(a, b), max(a, b)) for a, b, _ in iis}
    keys = list(zip(np.minimum(p.i, p.j), np.maximum(p.i, p.j)))
    in_iis = np.array([k in iis_keys for k in keys])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(180 * MM, 90 * MM))

    def segments(mask):
        return np.stack([p.xy[p.i[mask]], p.xy[p.j[mask]]], axis=1)

    ax.add_collection(LineCollection(segments(p.y & pred & ~in_iis), colors="0.82", linewidths=0.25, zorder=1))
    ax.add_collection(LineCollection(segments(p.y & ~pred & ~in_iis), colors=ERROR, linewidths=0.9, zorder=2))
    ax.add_collection(LineCollection(segments(~p.y & pred & ~in_iis), colors=ERROR, linewidths=0.9,
                                     linestyles=(0, (3, 2)), zorder=2))
    for a, b, edge in iis:
        ax.plot(*zip(p.xy[a], p.xy[b]), color="black", lw=1.4, ls="-" if edge else (0, (3, 2)), zorder=3)
    ax.scatter(p.xy[:, 0], p.xy[:, 1], s=np.clip(p.attrs["dbh"], 5, None) / 4, c=[COLORS[g] for g in p.group],
               edgecolors="white", linewidths=0.3, zorder=4)
    ax.add_patch(plt.Circle((0, 0), 35.7, fill=False, color="0.45", lw=0.6))
    ax.set_aspect("equal")
    ax.set_xlim(-37.5, 37.5)
    ax.set_ylim(-37.5, 37.5)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    label(ax, "a")

    reach = radii[p.i] + radii[p.j]
    keep = p.d <= 45
    for mask, color, size, z_order in ((keep & ~p.y, "0.80", 1.2, 1), (keep & p.y, "#56B4E9", 1.2, 2)):
        bx.scatter(reach[mask & ~in_iis], p.d[mask & ~in_iis], s=size, c=color, edgecolors="none", zorder=z_order,
                   rasterized=True)
    wrong = (pred != p.y) & ~in_iis
    bx.scatter(reach[wrong & p.y], p.d[wrong & p.y], s=9, marker="o", facecolors="none", edgecolors=ERROR, lw=0.8,
               zorder=3)
    bx.scatter(reach[wrong & ~p.y], p.d[wrong & ~p.y], s=9, marker="x", c=ERROR, lw=0.8, zorder=3)
    for a, b, edge in iis:
        k = int(np.flatnonzero((np.minimum(p.i, p.j) == min(a, b)) & (np.maximum(p.i, p.j) == max(a, b)))[0])
        if edge:
            bx.scatter(reach[k], p.d[k], s=16, facecolors="none", edgecolors="black", lw=1.0, zorder=4)
        else:
            bx.scatter(reach[k], p.d[k], s=16, marker="x", c="black", lw=1.0, zorder=4)
    bx.plot((0, 45), (0, 45), color="black", lw=0.6, zorder=2)
    bx.set_xlim(0, 45)
    bx.set_ylim(0, 45)
    bx.set_aspect("equal")
    bx.set_xlabel(r"Sum of radii $\rho_i+\rho_j$ (m)")
    bx.set_ylabel(r"Distance $d_{ij}$ (m)")
    label(bx, "b")

    species = [Line2D([], [], ls="none", marker="o", ms=4, mfc=COLORS[g], mec="white", mew=0.3,
                      label=NAMES.get(labels[g], labels[g])) for g in range(len(labels)) if np.any(p.group == g)]
    lines = [Line2D([], [], color="0.75", lw=0.8, label="Edge, correctly predicted"),
             Line2D([], [], color=ERROR, lw=0.9, label="Edge, missed"),
             Line2D([], [], color=ERROR, lw=0.9, ls=(0, (3, 2)), label="Non-edge, predicted as edge"),
             Line2D([], [], color="black", lw=1.4, label="Pair in the conflict set")]
    points = [Line2D([], [], ls="none", marker="o", ms=3, mfc="#56B4E9", mec="none", label="Edge"),
              Line2D([], [], ls="none", marker="o", ms=3, mfc="0.80", mec="none", label="Non-edge"),
              Line2D([], [], ls="none", marker="o", ms=4, mfc="none", mec=ERROR, label="Missed edge"),
              Line2D([], [], ls="none", marker="x", ms=4, mec=ERROR, label="False edge")]
    fig.legend(handles=species + lines, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.05),
               handlelength=2.2, columnspacing=1.2)
    bx.legend(handles=points, loc="lower right", frameon=False, handlelength=1.0)
    fig.subplots_adjust(wspace=0.3)
    save(fig, out, "fig_map")
    errors = int((pred != p.y).sum())
    return errors, len(iis)


def figure_radii(plots, labels, models, errors_by_rule, profile, out):
    f0 = radius_function(models[FINAL], labels)
    dbh = np.concatenate([p.attrs["dbh"] for p in plots])
    group = np.concatenate([p.group for p in plots])
    fig, axes = plt.subplots(1, 3, figsize=(180 * MM, 60 * MM))
    ax, bx, cx = axes
    for g in range(len(labels)):
        d = dbh[group == g]
        grid = np.linspace(d.min(), d.max(), 300)
        ls = "-" if g < 3 else (0, (3, 2))
        ax.plot(grid, f0(g, grid), color=COLORS[g], lw=1.2, ls=ls, label=NAMES.get(labels[g], labels[g]))
        ax.plot(d, np.full(len(d), -0.6 - 0.45 * g), ls="none", marker="|", ms=2.5, mew=0.3, color=COLORS[g],
                alpha=0.5)
    ax.set_xlabel("Stem diameter DBH (cm)")
    ax.set_ylabel(r"Radius $\rho_g$ (m)")
    ax.set_ylim(-2.4, None)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.legend(frameon=False, loc="upper left", handlelength=1.8)
    label(ax, "a")

    rules = [k for k in models if k != FINAL]
    names = [ALTERNATIVES[k].replace("EXP", f"{power_exponent(models[k].form):.2f}") for k in rules]
    for r, key in enumerate(rules):
        f = radius_function(models[key], labels)
        for g in range(3):
            d = dbh[group == g]
            diff = (f(g, d) - f0(g, d)) * 100
            lo, mid, hi = np.percentile(diff, [5, 50, 95])
            x = r + (g - 1) * 0.22
            bx.plot([x, x], [lo, hi], color=COLORS[g], lw=1.2, solid_capstyle="butt")
            bx.plot(x, mid, "o", ms=3.5, mfc=COLORS[g], mec="white", mew=0.4)
    bx.axhline(0, color="black", lw=0.6)
    bx.set_xticks(range(len(rules)))
    bx.set_xticklabels(names, fontsize=5.8)
    bx.set_xlim(-0.5, len(rules) - 0.5)
    bx.set_ylabel("Radius difference to the final rule (cm)")
    label(bx, "b")

    gammas = np.array(sorted(profile))
    errors = np.array([profile[g] for g in gammas])
    cx.plot(gammas, errors, color="black", lw=1.0)
    for g in LIBRARY_EXPONENTS:
        if g in profile:
            cx.plot(g, profile[g], "o", ms=3.5, mfc="white", mec="black", mew=0.8, zorder=3)
    chosen = round(power_exponent(models[FINAL].form), 2)
    cx.plot(chosen, errors_by_rule[FINAL], "o", ms=4, color=ERROR, zorder=4)
    cx.annotate(rf"final rule, $\gamma={chosen:.2f}$" + f"\n{errors_by_rule[FINAL]} errors",
                (chosen, errors_by_rule[FINAL]), xytext=(0.62, 0.36), textcoords="axes fraction", ha="left",
                va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3"))
    cx.set_xlabel(r"Exponent $\gamma$ in $c_g+\beta_g\,\mathrm{DBH}^{\gamma}$")
    cx.set_ylabel("Misclassified pairs")
    cx.set_yscale("log")
    cx.set_yticks([100, 200, 500, 1000, 2000])
    cx.set_yticklabels(["100", "200", "500", "1000", "2000"])
    cx.set_ylim(90, 2200)
    label(cx, "c")
    fig.subplots_adjust(wspace=0.42)
    save(fig, out, "fig_radii")


def main():
    ap = argparse.ArgumentParser(prog="zoi_figures")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=os.path.join("results", "figures"))
    ap.add_argument("--plot", default="ABIES_000")
    ap.add_argument("--step", type=float, default=0.01)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    style()
    plots, labels = z.load_folder(a.data)
    G = len(labels)
    library = z.make_library(plots, attrs=["dbh", "soc", "z"],
                             transforms="id,sq,sqrt,log,p033,p067,p075,pow".split(","))
    scales = z.make_scales(plots, library)
    models, errors = {}, {}
    for key in [FINAL] + list(ALTERNATIVES):
        models[key], met = z.fit(z.parse_form(key), plots, scales, G, labels, margin=True)
        errors[key] = met["errors"]
        print(f"{models[key].form.key():30s} errors={met['errors']} F1={met['F1']:.4f}", flush=True)
    power, gamma, profile = z.fit_power(plots, G, labels, lo=0.25, hi=1.5, step=a.step)
    print(f"fewest errors at exponent {gamma:.2f}: {profile[gamma]}", flush=True)
    plot = next(p for p in plots if p.name == a.plot)
    e, n = figure_map(plot, models[FINAL], models[FINAL].form, scales, G, labels, a.out)
    print(f"{a.plot}: {e} misclassified pairs, conflict set of {n} pairs", flush=True)
    figure_radii(plots, labels, models, errors, profile, a.out)
    with open(os.path.join(a.out, "profile.csv"), "w", encoding="utf-8") as fh:
        fh.write("gamma,errors\n")
        fh.writelines(f"{g:.2f},{profile[g]}\n" for g in sorted(profile))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
