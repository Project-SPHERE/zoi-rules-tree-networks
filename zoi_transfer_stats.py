import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

import zoi_core as z
import zoi_run as zr

ARRAYS = ("plot", "i", "j", "y")
POINT = ("F1", "MCC", "precision", "recall", "specificity", "balanced_accuracy", "ROC_AUC", "PR_AUC",
         "near_F1", "near_MCC", "near_ROC_AUC", "near_PR_AUC")
SHOW = ("method", "folds", "seeds", "F1", "F1_low", "F1_high", "MCC", "MCC_low", "MCC_high", "precision", "recall",
        "specificity", "balanced_accuracy", "ROC_AUC", "PR_AUC", "near_F1", "near_ROC_AUC", "near_PR_AUC")


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def labelled(items):
    out = []
    for s in items or []:
        name, _, path = s.partition("=")
        out.append((name, path))
    return out


class Scores:
    def __init__(self):
        self.base, self.scores = {}, {}

    def add(self, method, held, data, key):
        b = self.base.get(held)
        if b is None:
            self.base[held] = {k: data[k] for k in ARRAYS + ("d",)}
        elif not all(np.array_equal(b[k], data[k]) for k in ARRAYS):
            raise SystemExit(f"the pairs of {held} differ between sources ({method})")
        self.scores.setdefault(method, {}).setdefault(held, []).append(np.asarray(data[key], float))


def collect(a, by):
    s = Scores()
    for label, root in labelled(a.rule):
        for mode in ("stability", "single"):
            for path in sorted(glob.glob(os.path.join(root, f"{by}_{mode}_seed*", f"scores_{by}_*.npz"))):
                held = re.search(rf"scores_{by}_(.+)\.npz$", os.path.basename(path)).group(1)
                d = load(path)
                s.add(f"{label} {mode}", held, d, "rule")
                if mode == "stability":
                    s.add(f"{label} refit", held, d, "refit")
                    for key in ("logistic", "distance"):
                        if held not in s.scores.get(key, {}):
                            s.add(key, held, d, key)
    for label, root in labelled(a.blackbox):
        for path in sorted(glob.glob(os.path.join(root, f"scores_*_{by}_*.npz"))):
            m = re.match(rf"scores_([a-z]+)_{by}_(.+)\.npz$", os.path.basename(path))
            if m and m.group(1) != "geom":
                s.add(f"{m.group(1)} {label}", m.group(2), load(path), m.group(1))
    if a.geom:
        for path in sorted(glob.glob(os.path.join(a.geom, f"scores_geom_{by}_*.npz"))):
            held = re.search(rf"scores_geom_{by}_(.+)\.npz$", os.path.basename(path)).group(1)
            s.add("geom", held, load(path), "geom")
    return s


def f1_mcc(tp, fp, fn, tn):
    f1 = np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0.0)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return f1, np.where(den > 0, (tp * tn - fp * fn) / np.maximum(den, 1e-12), 0.0)


def bootstrap(base, P, B, rng, chunk=100):
    y = base["y"].astype(bool)[:, None]
    plot, i, j = base["plot"], base["i"], base["j"]
    groups = []
    for k in np.unique(plot):
        idx = np.flatnonzero(plot == k)
        groups.append((idx, int(max(i[idx].max(), j[idx].max())) + 1))
    mats = [(P & y).astype(float), (P & ~y).astype(float), (~P & y).astype(float), (~P & ~y).astype(float)]
    f1s, mccs = [], []
    for start in range(0, B, chunk):
        b = min(chunk, B - start)
        W = np.empty((b, P.shape[0]))
        for idx, n in groups:
            c = rng.multinomial(n, np.full(n, 1.0 / n), size=b).astype(float)
            W[:, idx] = c[:, i[idx]] * c[:, j[idx]]
        f1, mcc = f1_mcc(*(W @ m for m in mats))
        f1s.append(f1)
        mccs.append(mcc)
    return np.vstack(f1s), np.vstack(mccs)


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.full(len(p), np.nan), 0.0
    ok = np.flatnonzero(~np.isnan(p))
    for k, i in enumerate(ok[np.argsort(p[ok])]):
        run = max(run, min(1.0, (len(ok) - k) * p[i]))
        adj[i] = run
    return adj


def order(method):
    keys = ["stability", "single", "refit", "geom", "tuned", "default", "logistic", "distance"]
    return next((k for k, w in enumerate(keys) if w in method), len(keys)), method


def ci(v):
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def analyse(a, by, plots):
    s = collect(a, by)
    if not s.base:
        print(f"\nno scores for held-out {by}s")
        return
    near = {name: z.longest_edge(train) for name, train, _ in zr.folds(plots, by)}
    helds = sorted(s.base)
    methods = sorted(s.scores, key=order)
    rng = np.random.default_rng(a.seed)
    rows, boot = [], {}
    for held in helds:
        base = s.base[held]
        cols, P = {}, []
        for m in methods:
            for v in s.scores[m].get(held, []):
                cols.setdefault(m, []).append(len(P))
                P.append(v >= 0)
        F1b, MCCb = bootstrap(base, np.column_stack(P), a.boot, rng)
        y, d = base["y"].astype(bool), base["d"]
        for m, idx in cols.items():
            vals = [z.assess(y, v, d, near[held]) for v in s.scores[m][held]]
            rows.append({"held_out": held, "method": m, "seeds": len(vals),
                         **{k: float(np.nanmean([v[k] for v in vals])) for k in POINT},
                         "F1_min_seed": min(v["F1"] for v in vals), "F1_max_seed": max(v["F1"] for v in vals)})
            boot.setdefault(m, {})[held] = (F1b[:, idx].mean(1), MCCb[:, idx].mean(1))
    per = pd.DataFrame(rows)
    summary = []
    for m in methods:
        part = per[per["method"] == m]
        hs = sorted(boot[m])
        row = {"method": m, "folds": len(hs), "seeds": int(part["seeds"].max()),
               **{k: float(part[k].mean()) for k in POINT}}
        if len(hs) == len(helds):
            f1 = np.mean([boot[m][h][0] for h in hs], axis=0)
            mcc = np.mean([boot[m][h][1] for h in hs], axis=0)
            row["F1_low"], row["F1_high"] = ci(f1)
            row["MCC_low"], row["MCC_high"] = ci(mcc)
        summary.append(row)
    summary = pd.DataFrame(summary)
    ref = a.reference
    diffs = []
    if ref in boot:
        rp = per[per["method"] == ref].set_index("held_out")
        for m in methods:
            if m == ref or m.endswith("refit"):
                continue
            hs = sorted(set(boot[m]) & set(boot[ref]))
            op = per[per["method"] == m].set_index("held_out")
            dv = np.array([rp.loc[h, "F1"] - op.loc[h, "F1"] for h in hs])
            db = np.mean([boot[ref][h][0] - boot[m][h][0] for h in hs], axis=0)
            dm = np.mean([boot[ref][h][1] - boot[m][h][1] for h in hs], axis=0)
            wins, losses = int((dv > 0).sum()), int((dv < 0).sum())
            try:
                pw = float(wilcoxon(dv).pvalue) if np.any(dv != 0) else 1.0
            except ValueError:
                pw = float("nan")
            diffs.append({"reference": ref, "other": m, "folds": len(hs), "F1_diff": float(dv.mean()),
                          "F1_diff_low": ci(db)[0], "F1_diff_high": ci(db)[1], "share_diff_le_0": float(np.mean(db <= 0)),
                          "MCC_diff": float(np.mean([rp.loc[h, "MCC"] - op.loc[h, "MCC"] for h in hs])),
                          "MCC_diff_low": ci(dm)[0], "MCC_diff_high": ci(dm)[1], "wins": wins, "losses": losses,
                          "worst_seed_wins": int(sum(rp.loc[h, "F1_min_seed"] > op.loc[h, "F1"] for h in hs)),
                          "p_sign": float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0,
                          "p_wilcoxon": pw})
    diffs = pd.DataFrame(diffs)
    if len(diffs):
        diffs["p_sign_holm"] = holm(diffs["p_sign"])
        diffs["p_wilcoxon_holm"] = holm(diffs["p_wilcoxon"])
    os.makedirs(a.out, exist_ok=True)
    per.to_csv(os.path.join(a.out, f"stats_{by}_per_fold.csv"), index=False)
    summary.to_csv(os.path.join(a.out, f"stats_{by}_summary.csv"), index=False)
    diffs.to_csv(os.path.join(a.out, f"stats_{by}_differences.csv"), index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    print(f"\nHeld-out {by}s ({len(helds)}): mean over held-out sets, 95% intervals from {a.boot} bootstrap samples of "
          f"trees within the held-out plots")
    print(summary[[c for c in SHOW if c in summary.columns]].round(4).to_string(index=False))
    print(f"\nPer held-out {by}, F1 (rules: mean over seeds)")
    print(per.pivot_table(index="held_out", columns="method", values="F1").reindex(columns=methods).round(4).to_string())
    if len(diffs):
        print(f"\nDifferences to {ref} (F1 of {ref} minus F1 of the other method), paired over held-out {by}s")
        show = diffs.drop(columns="reference").copy()
        for c in ("p_sign", "p_sign_holm", "p_wilcoxon", "p_wilcoxon_holm"):
            show[c] = [f"{v:.3g}" for v in show[c]]
        print(show.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(prog="zoi_transfer_stats")
    ap.add_argument("--data", default="data")
    ap.add_argument("--rule", action="append", default=None)
    ap.add_argument("--blackbox", action="append", default=None)
    ap.add_argument("--geom", default=None)
    ap.add_argument("--reference", default=None)
    ap.add_argument("--by", choices=["plot", "type", "both"], default="both")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join("results", "transfer_stats"))
    a = ap.parse_args()
    if a.reference is None and a.rule:
        a.reference = f"{labelled(a.rule)[0][0]} stability"
    plots, _ = z.load_folder(a.data)
    for by in (["plot", "type"] if a.by == "both" else [a.by]):
        analyse(a, by, plots)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
