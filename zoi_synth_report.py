import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

import zoi_synth_stats as ss

NAME = re.compile(r"synth_([a-z_]+?)_s([\d.]+)_w([\d.]+)_f([\d.]+)_m(\d+)(_ms)?(?:_(.+))?\.csv$")
SHORT = {"stability": "stab", "stability_terms": "terms", "multi_agg": "agg", "multi_union": "union"}
FORMS = ("stab", "terms", "agg", "union", "single", "geom")
ORDER = ["stab200", "stab400", "stab800", "terms400", "agg400", "union400", "single2000", "single4000", "geom",
         "logistic", "distance"]
STRUCT = ["struct_precision", "struct_recall", "struct_F1", "false_terms", "missed_terms", "radius_rmse",
          "F1_vs_truth"]


def variant(method, M, runs):
    if method in SHORT:
        return f"{SHORT[method]}{M}"
    if method == "single":
        return f"single{2 * runs * M}"
    return method


def load(root, runs):
    frames = []
    for path in glob.glob(os.path.join(root, "*", "*", "synth_*.csv")):
        m = NAME.search(os.path.basename(path))
        if path.endswith("_summary.csv") or not m:
            continue
        d = pd.read_csv(path)
        d["part"] = os.path.basename(os.path.dirname(os.path.dirname(path)))
        d["truth"], d["sigma"], d["width"], d["M"] = m.group(1), float(m.group(2)), float(m.group(3)), int(m.group(5))
        d["label"] = m.group(7) or ""
        d["variant"] = [variant(x, M, runs) for x, M in zip(d["method"], d["M"])]
        frames.append(d)
    if not frames:
        raise SystemExit(f"no semi-synthetic results in {root}")
    d = pd.concat(frames, ignore_index=True)
    has = d["variant"].str.startswith(FORMS)
    d["ok"] = np.where(has, (d["exact_form"].astype(str) == "True").astype(float), np.nan)
    return d


def recovered(v):
    v = v.dropna()
    return f"{int(v.sum())}/{len(v)}" if len(v) else ""


def show(title, df, out=None, name=None):
    print(f"\n{title}")
    print(df.to_string() if len(df) else "(none)", flush=True)
    if out and name:
        df.to_csv(os.path.join(out, name))


def gammas(s):
    vals = [float(x.split("=")[1]) for x in s.dropna().astype(str) for x in x.split(";") if "=" in x]
    return f"{np.median(vals):.2f} [{min(vals):.2f}, {max(vals):.2f}]" if vals else ""


def main():
    ap = argparse.ArgumentParser(prog="zoi_synth_report")
    ap.add_argument("--root", default=os.path.join("results", "s5"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--noisy", type=float, default=0.2)
    a = ap.parse_args()
    out = a.out or os.path.join(a.root, "report")
    os.makedirs(out, exist_ok=True)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    d = load(a.root, a.runs)
    core = d[d["part"].str.startswith("core")].copy()
    keys = ["width", "truth", "sigma"]
    if len(core):
        core = core.drop_duplicates(keys + ["rep", "variant"])
        f = core[core["ok"].notna()]
        rec = f.groupby(keys + ["variant"]).agg(n=("ok", "size"), recovered=("ok", "sum"), rate=("ok", "mean"),
                                               replaced=("safeguard", ss.share_true)).reset_index()
        rec.to_csv(os.path.join(out, "synth_recovery.csv"), index=False)
        cols = [v for v in ORDER if v in set(rec["variant"])]
        show("Exact recovery of the planted structure, replicates", rec.pivot_table(index=keys, columns="variant",
             values="recovered", aggfunc="first").reindex(columns=cols).astype("Int64"))
        noisy = rec[rec["width"] > 0].groupby("variant")[["recovered", "n"]].sum().reindex(cols)
        show("Totals over the settings with noise", noisy.T.astype("Int64"))
        tests = ss.tests(core, a.noisy)
        tests.to_csv(os.path.join(out, "synth_tests.csv"), index=False)
        show("Exact McNemar tests with Holm correction", tests.set_index(["A", "B"]))
        st = core[core["variant"].isin(cols)].assign(any_false=lambda x: (x["false_terms"] > 0).astype(float),
                                                     setting=lambda x: np.where(x["width"] > 0, "noisy", "clean"))
        summary = st.groupby(["setting", "variant"])[STRUCT + ["any_false"]].mean().round(4)
        summary = summary.reindex([(s, v) for s in ("noisy", "clean") for v in cols if (s, v) in summary.index])
        show("Structural precision, recall and F1 of the selected terms, errors of the node radii (m) and F1 against "
             "the true edges, means over replicates", summary, out, "synth_structural.csv")
        g = st[st["variant"].isin(["stab400", "agg400", "single4000", "geom", "logistic"])]
        show("Simple geometric models against the search, F1 against the true edges",
             g.pivot_table(index=keys, columns="variant", values="F1_vs_truth", aggfunc="mean").round(4), out,
             "synth_geom.csv")
        show("Simple geometric models against the search, exact recovery",
             g[g["ok"].notna()].pivot_table(index=keys, columns="variant", values="ok", aggfunc="sum").astype("Int64"))
    of = d[d["part"] == "ofat"].copy()
    if len(of):
        base = core[(core["part"] == "core400") & (core["truth"] == "sqrt_z") & np.isclose(core["width"], 0.2)
                    & np.isclose(core["sigma"], 0.3)].assign(label="baseline")
        of = pd.concat([base, of], ignore_index=True)
        rows = []
        for label, part in of.groupby("label", sort=False):
            row = {"setting": label, "density": part["density"].mean()}
            for v in ("stab400", "terms400", "agg400"):
                p = part[part["variant"] == v]
                row[f"{v}_recovered"] = recovered(p["ok"])
                row[f"{v}_struct_F1"] = p["struct_F1"].mean()
            p = part[part["variant"] == "stab400"]
            row.update({"stab400_F1_vs_truth": p["F1_vs_truth"].mean(), "stab400_radius_rmse": p["radius_rmse"].mean(),
                        "stab400_false_terms": p["false_terms"].mean(), "stab400_missed_terms": p["missed_terms"].mean()})
            rows.append(row)
        show("One factor at a time around sqrt_z with label noise 0.2 m and position errors 0.3 m",
             pd.DataFrame(rows).set_index("setting").round(4), out, "synth_factors.csv")
    pw = d[d["part"] == "pow"].copy()
    if len(pw):
        rows = []
        for (truth, w, s), part in pw.groupby(["truth", "width", "sigma"]):
            for v in ("stab400", "terms400"):
                p = part[part["variant"] == v]
                rows.append({"truth": truth, "width": w, "sigma": s, "variant": v, "recovered": recovered(p["ok"]),
                             "struct_F1": p["struct_F1"].mean(), "F1_vs_truth": p["F1_vs_truth"].mean(),
                             "radius_rmse": p["radius_rmse"].mean(), "exponent": gammas(p["exponents"])})
        show("Library with a continuous exponent (recovery allows an exponent within 0.05 of the planted one)",
             pd.DataFrame(rows).set_index(["truth", "width", "sigma", "variant"]).round(4), out, "synth_pow.csv")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
