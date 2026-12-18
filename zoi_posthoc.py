import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

import zoi_core as z
import zoi_run as zr


def number(path):
    return int(re.search(r"search_r(\d+)_runs\.csv$", path.replace("\\", "/")).group(1))


def load(folder):
    reps = []
    for path in sorted(glob.glob(os.path.join(folder, "search_r*_runs.csv")), key=number):
        base = os.path.join(folder, f"search_r{number(path)}")
        with open(base + ".json", encoding="utf-8") as f:
            js = json.load(f)
        arch = base + "_archive.csv.gz"
        runs = pd.read_csv(path)
        reps.append({"r": number(path), "runs": runs, "json": js,
                     "chosen": [z.parse_form(k) for k in runs["selected"]],
                     "archive": pd.read_csv(arch) if os.path.exists(arch) else None})
    if not reps:
        raise SystemExit(f"no search results in {folder}")
    return reps


def abstract(key):
    return re.sub(r"g\d{3}\(", "pow(", key)


def table(title, rows, out=None, name=None, cols=None):
    df = pd.DataFrame(rows)
    if cols is not None and len(df):
        df = df[[c for c in cols if c in df.columns]]
    print(f"\n{title}")
    print(df.to_string(index=False) if len(df) else "(none)")
    if out and name:
        df.to_csv(os.path.join(out, name), index=False)
    return df


class Fits:
    def __init__(self, plots, scales, G, labels, eps):
        self.plots, self.scales, self.G, self.labels, self.eps = plots, scales, G, labels, eps
        self.cache, self.jac = {}, {}

    def get(self, form):
        k = form.key()
        if k not in self.cache:
            try:
                model, m = z.fit(form, self.plots, self.scales, self.G, self.labels, margin=True, eps=self.eps)
                self.cache[k] = {"form": form, "model": model, "F1": m["F1"], "errors": m["errors"],
                                 "pred": np.concatenate([model.predict(p) for p in self.plots]),
                                 "radii": np.concatenate([z.node_radii(model, p) for p in self.plots]),
                                 "fitted": model.form.key()}
            except RuntimeError:
                n = sum(p.m for p in self.plots)
                self.cache[k] = {"form": form, "model": None, "F1": float("nan"), "errors": -1,
                                 "pred": np.zeros(n, bool), "radii": np.full(sum(p.n for p in self.plots), np.nan),
                                 "fitted": ""}
        return self.cache[k]

    def J(self, f, g):
        key = tuple(sorted((f.key(), g.key())))
        if key not in self.jac:
            self.jac[key] = z.jaccard(self.get(f)["pred"], self.get(g)["pred"])
        return self.jac[key]


def order_key(G):
    return lambda f: (f.n_coef(G), f.n_terms(), f.key())


def greedy(forms, fits, tau, G):
    classes = []
    for f in sorted(set(forms), key=order_key(G)):
        for cl in classes:
            if fits.J(f, cl[0]) >= tau:
                cl.append(f)
                break
        else:
            classes.append([f])
    return classes


def class_rows(classes, chosen, fits, G):
    R = len(chosen)
    rows = []
    for cl in classes:
        k = sum(chosen.count(f) for f in cl)
        if k:
            rows.append({"forms": cl, "rep": cl[0], "count": k, "freq": k / R, "coef": cl[0].n_coef(G),
                         "F1": fits.get(cl[0])["F1"]})
    rows.sort(key=lambda r: (-r["count"], r["coef"]))
    return rows


def stable_terms(chosen, pi):
    R = len(chosen)
    node_scopes, pair_count, icpt = {}, {}, []
    for f in chosen:
        for a, t, s in f.node:
            (icpt.append(s) if a == "1" else node_scopes.setdefault((a, t), []).append(s))
        for g in f.pair:
            pair_count[g] = pair_count.get(g, 0) + 1
    node = [(a, t, max(sorted(set(v)), key=v.count)) for (a, t), v in node_scopes.items() if len(v) / R >= pi]
    pair = [g for g, k in pair_count.items() if k / R >= pi]
    return node, pair, icpt


def terms_structure(node, pair, icpt, mode, fits, delta, G):
    if mode == "count":
        scope = max(sorted(set(icpt)), key=icpt.count) if icpt else "all"
        form = z.Form.make([("1", "id", scope)] + node, pair)
        return form, fits.get(form)["F1"]
    cands = [z.Form.make([("1", "id", s)] + node, pair) for s in ("all", "sp")]
    scores = {f: fits.get(f)["F1"] for f in cands}
    best = max(v for v in scores.values() if v == v)
    form = min((f for f, v in scores.items() if v >= best - delta), key=lambda f: (f.n_coef(G), -scores[f]))
    return form, scores[form]


def decide(rows, chosen, pi, delta, mode, fits, G):
    stable = [r for r in rows if r["freq"] >= pi]
    winner = min(stable, key=lambda r: r["coef"]) if stable else rows[0]
    node, pair, icpt = stable_terms(chosen, pi)
    if not node and not pair:
        return {"winner": winner["rep"].key(), "winner_F1": winner["F1"], "terms_form": "", "terms_F1": float("nan"),
                "accepted": False, "final": winner["rep"].key(), "stable_class": bool(stable)}
    form, f1 = terms_structure(node, pair, icpt, mode, fits, delta, G)
    ok = f1 >= winner["F1"] - delta
    return {"winner": winner["rep"].key(), "winner_F1": winner["F1"], "terms_form": form.key(), "terms_F1": f1,
            "accepted": bool(ok), "final": form.key() if ok else winner["rep"].key(), "stable_class": bool(stable)}


def freq_of(rows, ref, fits=None, tau=None):
    for r in rows:
        if ref in r["forms"]:
            return r["freq"]
    if fits is not None and tau is not None and rows:
        best = max(rows, key=lambda r: fits.J(ref, r["rep"]))
        if fits.J(ref, best["rep"]) >= tau:
            return best["freq"]
    return 0.0


def near_share(chosen, ref, fits, tau):
    return sum(fits.J(f, ref) >= tau for f in chosen) / len(chosen)


def dispersion(name, values, R):
    v = np.asarray(values, float)
    m = float(v.mean())
    var = float(v.var(ddof=1)) if len(v) > 1 else float("nan")
    binom = m * (1 - m) / R
    return {"quantity": name, "mean": m, "min": float(v.min()), "max": float(v.max()), "sd": var ** 0.5,
            "binomial_sd": binom ** 0.5, "variance_ratio": var / binom if binom > 0 else float("nan")}


def screening(reps, delta):
    rows = []
    for rep in reps:
        a = rep["archive"]
        if a is None:
            continue
        best = a.groupby("search")["F1"].max()
        scr = a[a["screened"] == True]
        aud = scr[scr["audit_F1"].notna()]
        gap = aud["audit_F1"].to_numpy() - best.loc[aud["search"]].to_numpy()
        under = aud["audit_F1"].to_numpy() - aud["F1_eval"].to_numpy()
        rows.append({"repeat": rep["r"], "evaluated": len(a), "screened": len(scr),
                     "screened_share": len(scr) / len(a) if len(a) else float("nan"),
                     "refitted_on_front": int((scr["approx"] == False).sum()), "audited": len(aud),
                     "audited_within_delta": int((gap >= -delta).sum()), "audited_within_0.005": int((gap >= -0.005).sum()),
                     "audited_within_0.01": int((gap >= -0.01).sum()),
                     "max_audit_minus_best": float(gap.max()) if len(gap) else float("nan"),
                     "median_exact_minus_approx": float(np.median(under)) if len(under) else float("nan")})
    if rows:
        df = pd.DataFrame(rows)
        tot = {"repeat": "all", **{c: int(df[c].sum()) for c in ("evaluated", "screened", "refitted_on_front", "audited",
                                                                  "audited_within_delta", "audited_within_0.005",
                                                                  "audited_within_0.01")}}
        tot["screened_share"] = tot["screened"] / tot["evaluated"]
        for c, f in (("max_audit_minus_best", "max"), ("median_exact_minus_approx", "median")):
            v = df[c].dropna()
            tot[c] = float(getattr(v, f)()) if len(v) else float("nan")
        rows.append(tot)
    return rows


def convergence(reps, delta, penalty):
    traces, fit_traces, first, reach, finals = [], [], [], [], []
    for rep in reps:
        a = rep["archive"]
        if a is None:
            continue
        sel = dict(zip(rep["runs"]["search"], rep["runs"]["selected"]))
        for s, part in a.groupby("search"):
            part = part.sort_values("order")
            f1 = part["F1_eval"].to_numpy(float)
            fit = f1 - penalty * part["coef"].to_numpy(float)
            traces.append(np.maximum.accumulate(f1))
            fit_traces.append(np.maximum.accumulate(fit))
            final = float(part["F1"].max())
            finals.append(final)
            hit = np.flatnonzero(traces[-1] >= final - delta)
            reach.append(int(hit[0]) + 1 if hit.size else len(f1))
            k = part.index[part["key"] == sel.get(s)]
            first.append(int(part.loc[k[0], "order"]) + 1 if len(k) else np.nan)
    if not traces:
        return None
    K = max(len(t) for t in traces)
    pad = lambda ts: np.vstack([np.r_[t, np.full(K - len(t), t[-1])] for t in ts])
    T, F = pad(traces), pad(fit_traces)
    curve = pd.DataFrame({"evaluations": np.arange(1, K + 1),
                          "F1_median": np.median(T, 0), "F1_q05": np.quantile(T, 0.05, 0), "F1_q95": np.quantile(T, 0.95, 0),
                          "fitness_median": np.median(F, 0), "fitness_q05": np.quantile(F, 0.05, 0),
                          "fitness_q95": np.quantile(F, 0.95, 0)})
    per = pd.DataFrame({"first_eval_of_selected": first, "evals_to_within_delta": reach, "final_best_F1": finals})
    return curve, per


def figure(curve, per, out):
    import matplotlib.pyplot as plt
    from zoi_figures import MM, label, save, style
    style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(180 * MM, 62 * MM))
    x = curve["evaluations"].to_numpy()
    ax.fill_between(x, 1 - curve["F1_q95"], 1 - curve["F1_q05"], color="#9ECAE1", lw=0, label="5th to 95th percentile")
    ax.plot(x, 1 - curve["F1_median"], color="#08519C", lw=1.2, label="Median")
    ax.set_yscale("log")
    ax.set_xlabel("Evaluated structures")
    ax.set_ylabel("1 − best F1 score so far")
    ax.set_xlim(1, x.max())
    ax.legend(frameon=False, loc="upper right")
    label(ax, "a")
    xmax = float(x.max())
    for col, name, color, q in (("evals_to_within_delta", "Best F1 score within\n" + r"$\Delta$ of the final best",
                                 "#08519C", 0.7), ("first_eval_of_selected", "Selected structure\nfirst evaluated",
                                                   "#D55E00", 0.25)):
        v = np.sort(per[col].dropna().to_numpy(float))
        if len(v):
            bx.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=color, lw=1.2)
            bx.text(min(float(np.quantile(v, q)) + 0.03 * xmax, 0.62 * xmax), q - 0.03, name, color=color,
                    ha="left", va="top")
    bx.set_xlabel("Evaluated structures")
    bx.set_ylabel("Share of searches")
    bx.set_xlim(1, x.max())
    bx.set_ylim(0, 1.02)
    label(bx, "b")
    fig.subplots_adjust(wspace=0.32)
    save(fig, out, "fig_convergence")


def main():
    ap = argparse.ArgumentParser(prog="zoi_posthoc")
    zr.add_common(ap)
    ap.add_argument("--search", default=os.path.join("results", "search"))
    ap.add_argument("--delta", type=float, default=0.001)
    ap.add_argument("--pi", type=float, default=0.6)
    ap.add_argument("--penalty", type=float, default=0.002)
    ap.add_argument("--pis", default="0.55,0.6,0.7,0.8,0.9")
    ap.add_argument("--taus", default="0.99,0.995,0.996,0.997,0.998")
    ap.add_argument("--tau-quantiles", default="0.01,0.05,0.1,0.25")
    ap.add_argument("--reference", default=None)
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    if a.figure_only:
        figure(pd.read_csv(os.path.join(a.out, "posthoc_convergence.csv")),
               pd.read_csv(os.path.join(a.out, "posthoc_convergence_per_search.csv")), a.out)
        print(f"wrote {os.path.join(a.out, 'fig_convergence.pdf')}")
        return
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    plots, labels, lib, sc, G = zr.setup(a)
    out = a.out
    reps = load(a.search)
    fits = Fits(plots, sc, G, labels, a.eps)
    R = len(reps[0]["chosen"])
    p_lib = len(lib.node) + len(lib.pair)
    finals = [r["json"]["selected"] for r in reps]
    ref = z.parse_form(abstract(a.reference or max(set(finals), key=finals.count)))
    print(f"{len(reps)} repetitions with {R} searches each from {a.search}")
    print(f"reference structure: {ref.key()}   library size p={p_lib}")

    allforms = sorted({f for r in reps for f in r["chosen"]} | {ref}, key=order_key(G))
    for f in allforms:
        fits.get(f)
    print(f"fitted {len(allforms)} distinct structures on all pairs")
    rf = fits.get(ref)

    rows, checks = [], 0
    for r in reps:
        ch = r["chosen"]
        cnt = {f: ch.count(f) for f in set(ch)}
        top = max(cnt, key=lambda f: (cnt[f], -f.n_coef(G)))
        tf = r["json"]["term_freq"]
        orig = class_rows(greedy(ch, fits, r["json"]["tau"], G), ch, fits, G)
        logged = [c["freq"] for c in r["json"]["classes"]]
        checks += int(np.allclose(sorted([c["freq"] for c in orig]), sorted(logged)))
        rows.append({"repeat": r["r"], "distinct": len(cnt), "top_structure": top.key(), "top_freq": cnt[top] / R,
                     "reference_freq": cnt.get(ref, 0) / R, "top_term": max(tf, key=tf.get), "top_term_freq": max(tf.values()),
                     "tau": r["json"]["tau"], "classes": len(orig), "final": r["json"]["selected"]})
    table("Selections per repetition", rows, out, "posthoc_repeats.csv")
    print(f"recomputed class frequencies agree with the search log in {checks} of {len(reps)} repetitions")

    terms = sorted({t for r in reps for f in r["chosen"] for t in f.terms()})
    tfreq = {t: [sum(t in f.terms() for f in r["chosen"]) / R for r in reps] for t in terms}
    table("Level 1, terms: selection frequency over repetitions",
          sorted([{"term": t, "mean": np.mean(v), "min": np.min(v), "max": np.max(v)} for t, v in tfreq.items()],
                 key=lambda d: -d["mean"]), out, "posthoc_terms.csv")

    tau_mean = float(np.mean([r["json"]["tau"] for r in reps]))
    srows = []
    for f in allforms:
        v = [r["chosen"].count(f) / R for r in reps]
        if f != ref and not any(v):
            continue
        fi = fits.get(f)
        diff = np.abs(fi["radii"] - rf["radii"]) * 100
        srows.append({"structure": f.key(), "selections": int(round(sum(v) * R)), "mean_freq": np.mean(v),
                      "min_freq": np.min(v), "max_freq": np.max(v), "parameters": f.n_coef(G), "F1_all_pairs": fi["F1"],
                      "errors": fi["errors"], "jaccard_to_reference": fits.J(f, ref),
                      "radius_diff_median_cm": float(np.nanmedian(diff)),
                      "radius_diff_p95_cm": float(np.nanpercentile(diff, 95)), "pair_terms": bool(f.pair),
                      "fitted_as": fi["fitted"]})
    sdf = table("Level 2, structures: selection frequency, fit and agreement with the reference",
                sorted(srows, key=lambda d: -d["selections"]), out, "posthoc_structures.csv")
    w = sdf["selections"].to_numpy(float)
    if w.sum():
        J = sdf["jaccard_to_reference"].to_numpy(float)
        med = sdf["radius_diff_median_cm"].to_numpy(float)
        o = np.argsort(med)
        cw = np.cumsum(w[o]) / w.sum()
        print(f"\nLevel 3, predictions: share of all selections with Jaccard >= mean tau ({tau_mean:.4f}) to the "
              f"reference = {w[J >= tau_mean].sum() / w.sum():.3f}   selection-weighted mean Jaccard = "
              f"{np.average(J, weights=w):.4f}   weighted median of the median radius difference = "
              f"{med[o][np.searchsorted(cw, 0.5)]:.2f} cm")

    pooled = greedy(allforms, fits, tau_mean, G)
    disp = [dispersion("class of the reference, per repetition (original method)",
                       [freq_of(class_rows(greedy(r["chosen"], fits, r["json"]["tau"], G), r["chosen"], fits, G), ref,
                                fits, r["json"]["tau"]) for r in reps], R),
            dispersion(f"class of the reference, classes formed once from all repetitions (tau={tau_mean:.4f})",
                       [freq_of(class_rows(pooled, r["chosen"], fits, G), ref, fits, tau_mean) for r in reps], R),
            dispersion(f"selections with Jaccard >= {tau_mean:.4f} to the reference",
                       [near_share(r["chosen"], ref, fits, tau_mean) for r in reps], R),
            dispersion("reference structure itself", [r["chosen"].count(ref) / R for r in reps], R)]
    top_term = max(tfreq, key=lambda t: np.mean(tfreq[t]))
    disp.append(dispersion(f"term {top_term}", tfreq[top_term], R))
    table("Dispersion over repetitions (variance ratio 1 = binomial, independent searches)", disp, out,
          "posthoc_dispersion.csv")
    print("Pooled classes: " + "   ".join(f"[{cl[0].key()}: {len(cl)} structures]" for cl in pooled[:6]))

    settings = [("quantile", float(q)) for q in a.tau_quantiles.split(",")] + [("fixed", float(t)) for t in a.taus.split(",")]
    trows, tsum = [], []
    for kind, val in settings:
        for mode in ("per repetition", "pooled"):
            freqs, ncls, fin = [], [], []
            for r in reps:
                ch = r["chosen"]
                tau = float(np.quantile(r["json"]["calib_jaccard"], val)) if kind == "quantile" else val
                cls = greedy(allforms if mode == "pooled" else ch, fits, tau, G)
                rowsr = class_rows(cls, ch, fits, G)
                dec = decide(rowsr, ch, a.pi, a.delta, "count", fits, G)
                freqs.append(freq_of(rowsr, ref, fits, tau))
                ncls.append(len(rowsr))
                fin.append(dec["final"])
                trows.append({"tau_setting": f"{kind} {val}", "classes_formed": mode, "repeat": r["r"], "tau": tau,
                              "classes": len(rowsr), "reference_class_freq": freqs[-1], "final": dec["final"]})
            d = dispersion("", freqs, R)
            tsum.append({"tau_setting": f"{kind} {val}", "classes_formed": mode, "mean_classes": np.mean(ncls),
                         "ref_class_freq_mean": d["mean"], "min": d["min"], "max": d["max"],
                         "variance_ratio": d["variance_ratio"],
                         "finals": "; ".join(f"{k} x{v}" for k, v in pd.Series(fin).value_counts().items())})
    pd.DataFrame(trows).to_csv(os.path.join(out, "posthoc_tau_per_repeat.csv"), index=False)
    table(f"Sensitivity to tau (pi={a.pi}, delta={a.delta}, intercept scope by count)", tsum, out, "posthoc_tau.csv")

    prows, psum = [], []
    for pi in (float(v) for v in a.pis.split(",")):
        for mode in ("count", "fit"):
            fin, acc, nst = [], 0, []
            for r in reps:
                ch = r["chosen"]
                rowsr = class_rows(greedy(ch, fits, r["json"]["tau"], G), ch, fits, G)
                node, pair, _ = stable_terms(ch, pi)
                dec = decide(rowsr, ch, pi, a.delta, mode, fits, G)
                q = float(np.mean([len(f.terms()) for f in ch]))
                fin.append(dec["final"])
                acc += dec["accepted"]
                nst.append(len(node) + len(pair))
                prows.append({"pi": pi, "intercept_scope": mode, "repeat": r["r"], "stable_terms": len(node) + len(pair),
                              "bound": q * q / ((2 * pi - 1) * p_lib), **dec})
            psum.append({"pi": pi, "intercept_scope": mode, "mean_stable_terms": np.mean(nst),
                         "mean_bound": float(np.mean([x["bound"] for x in prows if x["pi"] == pi and x["intercept_scope"] == mode])),
                         "stable_terms_accepted": acc,
                         "finals": "; ".join(f"{k} x{v}" for k, v in pd.Series(fin).value_counts().items())})
    pd.DataFrame(prows).to_csv(os.path.join(out, "posthoc_pi_per_repeat.csv"), index=False)
    table(f"Sensitivity to pi (original tau per repetition, delta={a.delta})", psum, out, "posthoc_pi.csv")

    irows = []
    for r in reps:
        ch = r["chosen"]
        node, pair, icpt = stable_terms(ch, a.pi)
        if not node and not pair:
            irows.append({"repeat": r["r"], "stable_terms": "none"})
            continue
        rowsr = class_rows(greedy(ch, fits, r["json"]["tau"], G), ch, fits, G)
        stable = [x for x in rowsr if x["freq"] >= a.pi]
        winner = min(stable, key=lambda x: x["coef"]) if stable else rowsr[0]
        row = {"repeat": r["r"], "stable_terms": " + ".join(z.node_label(g) for g in node) +
               (" | " + " + ".join(f"{op}({at})" for at, op in pair) if pair else ""),
               "winner_F1": winner["F1"]}
        for s in ("none", "all", "sp"):
            f = z.Form.make(([] if s == "none" else [("1", "id", s)]) + node, pair)
            row[f"F1_intercept_{s}"] = fits.get(f)["F1"]
        for mode in ("count", "fit"):
            form, f1 = terms_structure(node, pair, icpt, mode, fits, a.delta, G)
            row[f"by_{mode}"] = form.key()
            row[f"accepted_by_{mode}"] = bool(f1 >= winner["F1"] - a.delta)
        irows.append(row)
    table(f"Intercept scope of the stable-term structure (pi={a.pi}, delta={a.delta})", irows, out,
          "posthoc_intercept.csv")

    srow = screening(reps, a.delta)
    if srow:
        table("Screening audit (gap = exact F1 of an audited screened structure minus the best F1 of its search)", srow,
              out, "posthoc_screening.csv")

    trow = []
    for r in reps:
        runs = r["runs"]
        trow.append({"repeat": r["r"], "searches": len(runs), "cpu_per_search_median_s": runs["cpu_s"].median(),
                     "cpu_per_search_max_s": runs["cpu_s"].max(), "cpu_total_s": r["json"].get("cpu", runs["cpu_s"].sum()),
                     "wall_total_s": r["json"].get("wall", float("nan"))})
    df = pd.DataFrame(trow)
    trow.append({"repeat": "all", "searches": int(df["searches"].sum()),
                 "cpu_per_search_median_s": float(pd.concat([r["runs"]["cpu_s"] for r in reps]).median()),
                 "cpu_per_search_max_s": float(df["cpu_per_search_max_s"].max()),
                 "cpu_total_s": float(df["cpu_total_s"].sum()), "wall_total_s": float(df["wall_total_s"].sum())})
    table("Computing time (cpu = summed processor time of the searches, wall = elapsed time)", trow, out,
          "posthoc_timing.csv")
    conv = convergence(reps, a.delta, a.penalty)
    if conv is not None:
        curve, per = conv
        curve.to_csv(os.path.join(out, "posthoc_convergence.csv"), index=False)
        per.to_csv(os.path.join(out, "posthoc_convergence_per_search.csv"), index=False)
        marks = [k for k in (25, 50, 100, 150, 200, 250, 300) if k <= len(curve)]
        print(f"\nConvergence over {len(per)} searches")
        print("evaluations          " + "  ".join(f"{k:>7d}" for k in marks))
        print("median best F1       " + "  ".join(f"{curve['F1_median'].iloc[k - 1]:.5f}" for k in marks))
        print("share within delta   " + "  ".join(f"{np.mean(per['evals_to_within_delta'] <= k):7.3f}" for k in marks))
        print("share selected found " + "  ".join(f"{np.mean(per['first_eval_of_selected'] <= k):7.3f}" for k in marks))
        print(f"evaluations until within delta of the final best: median={per['evals_to_within_delta'].median():.0f}  "
              f"90%={per['evals_to_within_delta'].quantile(0.9):.0f}  max={per['evals_to_within_delta'].max():.0f}")
        print(f"first evaluation of the selected structure: median={per['first_eval_of_selected'].median():.0f}  "
              f"90%={per['first_eval_of_selected'].quantile(0.9):.0f}  max={per['first_eval_of_selected'].max():.0f}")
        if not a.no_figure:
            try:
                figure(curve, per, out)
                print(f"wrote {os.path.join(out, 'fig_convergence.pdf')}")
            except ImportError as e:
                print(f"figure skipped ({e}), the curves are in posthoc_convergence.csv")

    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
