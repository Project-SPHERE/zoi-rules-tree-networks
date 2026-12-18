import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd

import zoi_core as z


def add_common(ap):
    ap.add_argument("--data", default="data")
    ap.add_argument("--plots", default=None)
    ap.add_argument("--attrs", default="dbh,h,v,soc,z")
    ap.add_argument("--transforms", default="id,sq,sqrt,log")
    ap.add_argument("--no-pair", action="store_true")
    ap.add_argument("--no-species", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pos-errors", default="0.25,0.5,1.0")
    ap.add_argument("--attr-errors", default="dbh=1,h=1")
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--soc-cat", action="store_true")
    ap.add_argument("--pow-attrs", default="dbh")


def add_search(ap):
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--evals", type=int, default=200)
    ap.add_argument("--max-terms", type=int, default=4)
    ap.add_argument("--max-coef", type=int, default=16)
    ap.add_argument("--delta", type=float, default=0.005)
    ap.add_argument("--penalty", type=float, default=0.002)
    ap.add_argument("--tau", default="auto")
    ap.add_argument("--pi", type=float, default=0.6)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--single-evals", type=int, default=0)
    ap.add_argument("--final", choices=["terms", "class"], default="terms")
    ap.add_argument("--calib-complete", action="store_true")
    ap.add_argument("--calib", type=int, default=0)
    ap.add_argument("--tau-quantile", type=float, default=0.05)
    ap.add_argument("--screen", type=float, default=0.05)
    ap.add_argument("--audit", type=float, default=0.0)
    ap.add_argument("--icpt", choices=["fit", "count"], default="fit")


def tau_of(a):
    return None if a.tau == "auto" else float(a.tau)


def categorical(plots, attrs, name="soc"):
    if name not in attrs:
        return attrs
    levels = sorted(set(np.concatenate([p.attrs[name] for p in plots]).tolist()))
    for p in plots:
        for v in levels:
            p.attrs[f"{name}{int(v)}"] = (p.attrs[name] == v).astype(float)
    k = attrs.index(name)
    return attrs[:k] + [f"{name}{int(v)}" for v in levels] + attrs[k + 1:]


def setup(a):
    plots, labels = z.load_folder(a.data, select=a.plots)
    attrs = [s for s in a.attrs.split(",") if s]
    if getattr(a, "soc_cat", False):
        attrs = categorical(plots, attrs)
    if getattr(a, "decoy", 0.0):
        rng = np.random.default_rng(12345)
        allv = np.concatenate([p.attrs["dbh"] for p in plots])
        mu, sd = allv.mean(), allv.std()
        for p in plots:
            v = a.decoy * (p.attrs["dbh"] - mu) / sd + np.sqrt(1 - a.decoy ** 2) * rng.normal(size=p.n)
            p.attrs["dec"] = np.maximum(mu + sd * v, 1.0)
        attrs.append("dec")
    rng = np.random.default_rng(54321)
    for k in range(getattr(a, "noise_attrs", 0)):
        for p in plots:
            p.attrs[f"n{k + 1}"] = rng.uniform(1.0, 100.0, p.n)
        attrs.append(f"n{k + 1}")
    lib = z.make_library(plots, attrs=attrs, transforms=a.transforms.split(","),
                         pair_ops=() if a.no_pair else ("absdiff", "prod"), same_species=not a.no_pair,
                         species=not a.no_species, pow_attrs=tuple(a.pow_attrs.split(",")))
    os.makedirs(a.out, exist_ok=True)
    return plots, labels, lib, z.make_scales(plots, lib), len(labels)


def config(a):
    return z.SearchConfig(pop=a.pop, evals=a.evals, max_terms=a.max_terms, max_coef=a.max_coef,
                          delta=a.delta, penalty=a.penalty, eps=a.eps, screen=a.screen, audit=a.audit)


def stability_args(a):
    return {"tau": tau_of(a), "pi": a.pi, "final": a.final, "calib": a.calib, "tau_q": a.tau_quantile,
            "calib_complete": a.calib_complete, "icpt_mode": a.icpt}


def show(title, rows):
    print(f"\n{title}")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def dump(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def select_rule(train, labels, lib, sc, G, a, single, seed):
    if single:
        cfg = config(a)
        cfg.evals = a.single_evals or 2 * a.runs * a.evals
        res = z.single_search(train, lib, sc, G, labels, cfg, seed=seed)
        model, _ = z.fit(res["selected"], train, sc, G, labels, margin=True, eps=a.eps)
        return model, {"mode": "single", "selected": model.form.key(), "structure": res["selected"].key(),
                       "runs": [res], "cpu": res["cpu"]}
    rep = z.stability(train, lib, sc, G, labels, config(a), B=a.runs, jobs=a.jobs, seed=seed, **stability_args(a))
    w = rep["winner"]
    return rep["model"], {"mode": "stability", "selected": rep["model"].form.key(), "freq": w["freq"],
                          "lcb": w["lcb"], "stable": rep["stable"], "report": rep,
                          "structure": rep["final_form"].key(), "cpu": rep["cpu"], "final_mode": rep["final_mode"]}


def stability_rows(rep):
    return [{"freq": c["freq"], "lcb95": c["lcb"], "coef": c["coef"], "F1_full": c["F1"], "jac_top": c["jac_top"],
             "members": len(c["forms"]), "representative": c["representative"].key()} for c in rep["classes"]]


def cmd_info(a):
    plots, labels = z.load_folder(a.data, select=a.plots)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for p in plots:
        dbh, zz = p.attrs["dbh"], p.attrs["z"]
        u = np.unique(dbh)
        c = p.xy.mean(0)
        r0 = np.sqrt((p.xy ** 2).sum(1))
        rows.append({"plot": p.name, "trees": p.n, "edges": int(p.y.sum()), "pairs": p.m, "x_mean": c[0],
                     "y_mean": c[1], "r_max_from_origin": r0.max(), "dbh_min": dbh.min(), "dbh_max": dbh.max(),
                     "dbh_values": len(u), "dbh_step": float(np.min(np.diff(u))) if len(u) > 1 else float("nan"),
                     "dbh_integer_share": float(np.mean(np.isclose(dbh, np.round(dbh)))),
                     "dbh_multiple5_share": float(np.mean(np.isclose(dbh / 5, np.round(dbh / 5)))),
                     "z_min": zz.min(), "z_max": zz.max(), "longest_edge": float(p.d[p.y].max()),
                     "shortest_non_edge": float(p.d[~p.y].min()),
                     **{f"n_{lab}": int((p.group == k).sum()) for k, lab in enumerate(labels)}})
    show("Plots", rows)
    print(f"\nspecies groups: {labels}   longest edge over all plots: {z.longest_edge(plots):.2f} m")
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "info.csv"), index=False)


def flipped(plot, share, rng):
    y = plot.y.copy()
    k = rng.choice(plot.m, int(round(share * plot.m)), replace=False)
    y[k] = ~y[k]
    return z.replace(plot, y=y)


def cmd_diag(a):
    plots, labels, lib, sc, G = setup(a)
    attrs = [s for s in a.attrs.split(",") if s]
    rng = np.random.default_rng(a.seed)
    rows, controls = [], []
    for p in plots:
        thr = z.distance_threshold([p])
        _, s, viol = z.free_radii(p, eps=a.eps)
        lg = z.fit_logistic([p], attrs, G)
        rows.append({"plot": p.name, "trees": p.n, "edges": int(p.y.sum()), "pairs": p.m,
                     "density": p.y.mean(), "F1_distance": z.metrics(p.y, p.d <= thr)["F1"],
                     "errors_free_radii": int(((s >= 0) != p.y).sum()),
                     "delta_free_mm": 1000 * z.free_separation(p),
                     "F1_logistic": z.evaluate(lg.predict, [p])["F1"],
                     "F1_bitterlich": z.metrics(p.y, z.bitterlich(p, a.fa))["F1"]})
        for r in range(a.controls):
            for kind, q in (("permuted", z.moved(p, p.xy[rng.permutation(p.n)])), ("flipped", flipped(p, 0.01, rng))):
                _, sq, _ = z.free_radii(q, eps=a.eps)
                controls.append({"plot": p.name, "control": kind, "replicate": r + 1,
                                 "errors_free_radii": int(((sq >= 0) != q.y).sum()),
                                 "delta_free_mm": 1000 * z.free_separation(q)})
        print(f"{p.name} done", flush=True)
    show("In-sample diagnostics per plot", rows)
    show("Free radii on control networks", controls)
    y = np.concatenate([p.y for p in plots])
    grid = np.round(np.arange(0.5, 30.0001, 0.1), 2)
    f1 = [z.metrics(y, np.concatenate([z.bitterlich(p, fa) for p in plots]))["F1"] for fa in grid]
    best = int(np.argmax(f1))
    at = z.metrics(y, np.concatenate([z.bitterlich(p, a.fa) for p in plots]))
    print(f"\nSymmetric Bitterlich rule over all pairs: F1={at['F1']:.4f} at F_A={a.fa}   "
          f"best F1={f1[best]:.4f} at F_A={grid[best]}")
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "diag.csv"), index=False)
    pd.DataFrame(controls).to_csv(os.path.join(a.out, "diag_controls.csv"), index=False)
    pd.DataFrame({"F_A": grid, "F1": f1}).to_csv(os.path.join(a.out, "diag_bitterlich.csv"), index=False)


def parse_errors(a):
    pos = tuple(float(v) for v in a.pos_errors.split(",") if v)
    attr = {k: float(v) for k, v in (kv.split("=") for kv in a.attr_errors.split(",") if kv)}
    return pos, attr


def certificate_rows(rows):
    keys = ("observed_edges", "predicted_edges", "correct_edges", "near_non_edges", "errors")
    return [{"position_error_m": r["position_error_m"],
             **{k: f"{r[k + '_certified']}/{r[k]} ({100 * r[k + '_share']:.1f}%)" for k in keys}} for r in rows]


def report_model(model, plots, out, tag, a, conflicts=True):
    pos, attr = parse_errors(a)
    near = z.longest_edge(plots)
    score = np.concatenate([model.score(p) for p in plots])
    y = np.concatenate([p.y for p in plots])
    d = np.concatenate([p.d for p in plots])
    m = z.assess(y, score, d, near)
    print(f"\nRule: {model.form.key()}   parameters={model.form.n_coef(model.G)}   margin_t={model.t:.4f} m")
    print(model.describe())
    print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()
                   if not k.startswith("near_")))
    print(f"Pairs up to the longest observed edge ({near:.2f} m): " +
          " ".join(f"{k[5:]}={v:.4f}" if isinstance(v, float) else f"{k[5:]}={v}" for k, v in m.items()
                   if k.startswith("near_")))
    radii = np.concatenate([z.node_radii(model, p) for p in plots])
    print(f"Node radius over observed trees: min={radii.min():.3f} m  max={radii.max():.3f} m"
          + ("  (node part only, the form has pair terms)" if model.form.pair else ""))
    per_plot = [{"plot": p.name, **z.assess(p.y, model.score(p), p.d, near)} for p in plots]
    show("Per plot", [{k: r[k] for k in ("plot", "TP", "FP", "FN", "TN", "precision", "recall", "F1", "MCC",
                                         "specificity", "balanced_accuracy", "ROC_AUC", "PR_AUC", "near_ROC_AUC",
                                         "near_PR_AUC")} for r in per_plot])
    wrong = (score >= 0) != y
    gap = np.abs(score[wrong])
    if gap.size:
        q = np.percentile(gap, [50, 90, 100])
        print(f"\nDistance of misclassified pairs from the threshold: median={100 * q[0]:.1f} cm  "
              f"90%={100 * q[1]:.1f} cm  max={100 * q[2]:.1f} cm  total={gap.sum():.3f} m")
    cert = z.certificate_table(model, plots, pos, near=near)
    cert_err = z.certificate_table(model, plots, pos, errors=attr, near=near)
    show("Certified predictions (position error only), certified/all", certificate_rows(cert))
    show(f"Certified predictions (position error and attribute errors {attr}), certified/all",
         certificate_rows(cert_err))
    pd.DataFrame(model.coefficients()).to_csv(os.path.join(out, f"{tag}_coefficients.csv"), index=False)
    pd.DataFrame(per_plot).to_csv(os.path.join(out, f"{tag}_per_plot.csv"), index=False)
    pd.DataFrame(cert + cert_err).assign(attribute_errors=[""] * len(cert) + [str(attr)] * len(cert_err)).to_csv(
        os.path.join(out, f"{tag}_certificates.csv"), index=False)
    err_rows = []
    for p in plots:
        s = model.score(p)
        rho = z.node_radii(model, p)
        r0 = np.sqrt((p.xy ** 2).sum(1))
        for k in np.flatnonzero((s >= 0) != p.y):
            i, j = p.i[k], p.j[k]
            err_rows.append({"plot": p.name, "tree_i": str(p.names[i]), "tree_j": str(p.names[j]),
                             "edge": bool(p.y[k]), "d": p.d[k], "s": s[k], "rho_i": rho[i], "rho_j": rho[j],
                             **{f"{at}_{w}": p.attrs[at][v] for at in p.attrs for w, v in (("i", i), ("j", j))},
                             "group_i": model.labels[p.group[i]], "group_j": model.labels[p.group[j]],
                             "r0_i": r0[i], "r0_j": r0[j]})
    pd.DataFrame(err_rows).to_csv(os.path.join(out, f"{tag}_errors.csv"), index=False)
    result = {"form": model.form.key(), "metrics": m, "certificates": cert, "certificates_attr": cert_err,
              "coefficients": model.coefficients(), "describe": model.describe(), "per_plot": per_plot,
              "radius_min": float(radii.min()), "radius_max": float(radii.max())}
    if conflicts:
        sets = []
        for p in plots:
            cs = z.conflict_set(model.form, [p], model.scales, model.G)
            sets.append({"plot": p.name, **({"size": 0, "pairs": [], "reproduced": True} if cs is None else
                                            {**cs, "reproduced": False})})
        show("Conflict sets per plot at zero margin, delta = largest margin in mm (negative = no coefficients "
             "classify the pairs correctly), verified = exact Farkas certificate",
             [{"plot": s["plot"], "size": s["size"], "minimal": s.get("minimal"),
               "helly_bound": s.get("helly_bound", ""),
               "delta_set_mm": f"{1000 * s['delta_set']:.2f}" if "delta_set" in s else "",
               "delta_all_mm": f"{1000 * s['delta_all']:.2f}" if "delta_all" in s else "",
               "verified": s.get("verified", "")} for s in sets])
        pd.DataFrame([dict(r, plot=s["plot"]) for s in sets for r in s["pairs"]]).to_csv(
            os.path.join(out, f"{tag}_conflicts.csv"), index=False)
        result["conflicts"] = sets
    return result


def cmd_search(a):
    plots, labels, lib, sc, G = setup(a)
    summary = []
    for r in range(a.repeat):
        t0 = time.time()
        rep = z.stability(plots, lib, sc, G, labels, config(a), B=a.runs, jobs=a.jobs, seed=a.seed + 1000 * r,
                          **stability_args(a))
        jac = np.array(rep["calib_jaccard"])
        print(f"\nRepeat {r + 1}/{a.repeat}   searches={rep['R']}   tau={rep['tau']:.4f}   "
              f"(calibration on {len(jac)} halves, min={jac.min():.4f}, median={np.median(jac):.4f})   "
              f"wall={rep['wall']:.0f} s   cpu={rep['cpu']:.0f} s   time={time.time() - t0:.0f} s")
        show("Predictive equivalence classes", stability_rows(rep))
        show("Term selection frequency", [{"term": k, "freq": v} for k, v in rep["term_freq"].items()])
        print(f"\nMB/CPSS bound on expected falsely selected terms at pi={a.pi}: "
              f"q^2/((2pi-1)p) = {rep['q']:.2f}^2/((2*{a.pi}-1)*{rep['p']}) = {rep['bound']:.3f}")
        print("Stable class found" if rep["stable"] else "No class reached the stability threshold")
        show(f"Stable terms (freq >= {a.pi})", [{"term": t["term"], "freq": t["freq"], "scope_share": t["scope_share"]}
                                                for t in rep["stable_terms"]] or [{"term": "none"}])
        print(f"Final rule ({'stable terms + intercept' if rep['final_mode'] == 'terms' else 'most frequent class'}): "
              f"{rep['model'].form.key()}")
        if rep["terms_form"] is not None:
            print(f"Stable-term structure before the safeguard: {rep['terms_form'].key()}   F1={rep['terms_F1']:.4f}   "
                  f"most frequent class F1={rep['class_F1']:.4f}   accepted={rep['final_mode'] == 'terms'}")
        tag = f"search_r{r + 1}"
        runs = rep["runs"]
        pd.DataFrame([{"search": k, "split": k // 2, "half": k % 2, "seed": run["seed"], "selected": run["selected"].key(),
                       "F1": run["F1"], "coef": run["selected"].n_coef(G), "evals": run["evals"], "cpu_s": run["cpu"],
                       "wall_s": run["wall"]} for k, run in enumerate(runs)]).to_csv(
            os.path.join(a.out, f"{tag}_runs.csv"), index=False)
        pd.DataFrame([{"search": k, **{f: r.get(f) for f in z.ARCHIVE_FIELDS if f != "form"}}
                      for k, run in enumerate(runs) for r in run["archive"]]).to_csv(
            os.path.join(a.out, f"{tag}_archive.csv.gz"), index=False)
        screened = [r for run in runs for r in run["archive"] if r.get("screened")]
        audited = [r for r in screened if r.get("audit_F1") is not None]
        if screened:
            missed = sum(r["audit_F1"] >= max(x["F1"] for x in run["archive"]) - a.delta
                         for run in runs for r in run["archive"] if r.get("audit_F1") is not None)
            print(f"Screening: {len(screened)} of {sum(len(run['archive']) for run in runs)} evaluated structures "
                  f"screened, {len(audited)} audited, {missed} audited structures within delta of the best")
        res = report_model(rep["model"], plots, a.out, tag, a)
        fronts = [{"search": k, "coef": c, "F1": f1, "form": f.key()} for k, run in enumerate(rep["runs"])
                  for f, f1, c in run["front"]]
        pd.DataFrame(fronts).to_csv(os.path.join(a.out, f"{tag}_fronts.csv"), index=False)
        pd.DataFrame(stability_rows(rep)).to_csv(os.path.join(a.out, f"{tag}_classes.csv"), index=False)
        dump(os.path.join(a.out, f"{tag}.json"), {"classes": stability_rows(rep), "term_freq": rep["term_freq"],
                                                    "structural": rep["structural"], "bound": rep["bound"], "tau": rep["tau"],
                                                    "selected": rep["model"].form.key(), "final_mode": rep["final_mode"],
                                                    "terms_form": None if rep["terms_form"] is None else rep["terms_form"].key(),
                                                    "terms_F1": rep["terms_F1"], "class_F1": rep["class_F1"],
                                                    "tau_auto": rep["tau_auto"], "tau_q": rep["tau_q"],
                                                    "calib_jaccard": rep["calib_jaccard"], "top": rep["top"],
                                                    "cpu": rep["cpu"], "wall": rep["wall"],
                                                    "stable_terms": [{k: v for k, v in t.items() if k != "gene"}
                                                                     for t in rep["stable_terms"]], **res})
        top_term = max(rep["term_freq"], key=rep["term_freq"].get)
        summary.append({"repeat": r + 1, "final_rule": rep["model"].form.key(), "mode": rep["final_mode"],
                        "top_class": rep["winner"]["representative"].key(), "class_freq": rep["winner"]["freq"],
                        "class_F1": rep["class_F1"], "top_term": top_term, "term_freq": rep["term_freq"][top_term],
                        "terms_form": "" if rep["terms_form"] is None else rep["terms_form"].key(),
                        "terms_F1": float("nan") if rep["terms_F1"] is None else rep["terms_F1"],
                        "tau": rep["tau"], "wall_s": rep["wall"], "cpu_s": rep["cpu"]})
    if a.repeat > 1:
        show("Selected rule per independent repeat", summary)
        df = pd.DataFrame(summary)
        df.to_csv(os.path.join(a.out, "repeats_summary.csv"), index=False)
        for col, val in (("top_class", "class_freq"), ("top_term", "term_freq")):
            top = df[col].mode()[0]
            f = df.loc[df[col] == top, val]
            print(f"{col}: {top}   most frequent in {len(f)} of {len(df)} repeats   "
                  f"{val} median={f.median():.2f} min={f.min():.2f} max={f.max():.2f}")
        print(f"final rules: {df['final_rule'].value_counts().to_dict()}")


def cmd_explain(a):
    plots, labels, lib, sc, G = setup(a)
    form = z.parse_form(a.form)
    extra = z.Library([(g[0], g[1]) for g in form.node if g[0] != "1"], list(form.pair))
    for key, v in z.make_scales(plots, extra).items():
        sc.setdefault(key, v)
    model, _ = z.fit(form, plots, sc, G, labels, margin=True, eps=a.eps)
    dump(os.path.join(a.out, "explain.json"), report_model(model, plots, a.out, "explain", a))


def folds(plots, by):
    if by == "type":
        keys = sorted({z.plot_type(p) for p in plots})
        return [(k, [p for p in plots if z.plot_type(p) != k], [p for p in plots if z.plot_type(p) == k]) for k in keys]
    return [(p.name, [q for q in plots if q is not p], [p]) for p in plots]


def pair_ids(test):
    return (np.concatenate([np.full(p.m, k) for k, p in enumerate(test)]), np.concatenate([p.i for p in test]),
            np.concatenate([p.j for p in test]))


def scores(fn, plots):
    return np.concatenate([np.asarray(fn(p), float) for p in plots])


def cmd_transfer(a):
    plots, labels, lib, sc, G = setup(a)
    attrs = [s for s in a.attrs.split(",") if s]
    rows = []
    for k, (name, train, test) in enumerate(folds(plots, a.by)):
        t0 = time.time()
        model, info = select_rule(train, labels, lib, sc, G, a, a.single, a.seed + k)
        refit, _ = z.fit(z.parse_form(info["structure"]), test, sc, G, labels, margin=True, eps=a.eps)
        thr = z.distance_threshold(train)
        lg = z.fit_logistic(train, attrs, G)
        free = [z.free_radii(p, eps=a.eps) for p in test]
        near = z.longest_edge(train)
        y = np.concatenate([p.y for p in test])
        d = np.concatenate([p.d for p in test])
        sc_rule, sc_refit = scores(model.score, test), scores(refit.score, test)
        sc_log, sc_dist = scores(lg.score, test), scores(lambda p: thr - p.d, test)
        frozen = z.assess(y, sc_rule, d, near)
        logit = z.assess(y, sc_log, d, near)
        row = {"held_out": name, "rule": info["selected"], "structure": info["structure"],
               "F1_frozen": frozen["F1"], "MCC_frozen": frozen["MCC"],
               "F1_form_refit": z.metrics(y, sc_refit >= 0)["F1"],
               "F1_distance": z.metrics(y, sc_dist >= 0)["F1"],
               "F1_logistic": logit["F1"], "MCC_logistic": logit["MCC"],
               "errors_free_radii_insample": int(sum(((s >= 0) != p.y).sum() for p, (_, s, _) in zip(test, free))),
               **{f"{key}_frozen": frozen[key] for key in ("precision", "recall", "specificity", "balanced_accuracy",
                                                            "ROC_AUC", "PR_AUC", "errors", "TP", "FP", "FN", "TN",
                                                            "near_F1", "near_MCC", "near_ROC_AUC", "near_PR_AUC")},
               "ROC_AUC_logistic": logit["ROC_AUC"], "PR_AUC_logistic": logit["PR_AUC"],
               "cpu_searches_s": round(float(info.get("cpu", float("nan"))), 1),
               "seconds": round(time.time() - t0, 1)}
        if not a.single:
            row["freq"] = info["freq"]
            row["final_mode"] = info["final_mode"]
        plot_k, i, j = pair_ids(test)
        np.savez_compressed(os.path.join(a.out, f"scores_{a.by}_{name}.npz"), plots=np.array([p.name for p in test]),
                            plot=plot_k, i=i, j=j, y=y, d=d, rule=sc_rule, refit=sc_refit, logistic=sc_log,
                            distance=sc_dist)
        rows.append(row)
        print(f"{name}: {row['rule']}  F1_frozen={row['F1_frozen']:.4f}  ({row['seconds']} s)")
    show(f"Transfer by {a.by} ({'single search' if a.single else 'stability selection'})", rows)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, f"transfer_{a.by}_{'single' if a.single else 'stability'}.csv"),
                              index=False)


GEOM_FAMILY = ["1@all", "1@all + dbh@all", "1@sp + dbh@sp", "1@sp + log(dbh)@sp", "1@all + pow(dbh)@all",
               "pow(dbh)@sp", "1@sp + pow(dbh)@sp"]


def geom_scales(plots):
    lib = z.make_library(plots, attrs=["dbh"], transforms=["id", "log", "pow"], pair_ops=(), same_species=False)
    return z.make_scales(plots, lib)


def geom_select(train, sc, labels, G, eps, jobs):
    family = [z.parse_form(k) for k in GEOM_FAMILY]
    inner = [([q for q in train if q is not v], v) for v in train] if len(train) > 1 else [(train, train[0])]
    forms, sets = [], []
    for f in family:
        for tr, _ in inner:
            forms.append(f)
            sets.append(tr)
    forms += family
    sets += [train] * len(family)
    fitted = z.fit_many(forms, sets, sc, G, labels, 1000.0, eps, jobs)
    n_in = len(family) * len(inner)
    cand = []
    for c, f in enumerate(family):
        y_in = np.concatenate([v.y for _, v in inner])
        p_in = np.concatenate([fitted[c * len(inner) + r][0].predict(v) for r, (_, v) in enumerate(inner)])
        model = fitted[n_in + c][0]
        cand.append({"candidate": f.key(), "model": model, "parameters": model.form.n_coef(G),
                     "inner_F1": z.metrics(y_in, p_in)["F1"]})
    best = max(cand, key=lambda r: (r["inner_F1"], -r["parameters"]))
    return best["model"], cand


def cmd_geom(a):
    plots, labels = z.load_folder(a.data, select=a.plots)
    G = len(labels)
    os.makedirs(a.out, exist_ok=True)
    sc = geom_scales(plots)
    rows, chosen_rows = [], []
    for name, train, test in folds(plots, a.by):
        t0 = time.time()
        best, cand = geom_select(train, sc, labels, G, a.eps, a.jobs)
        y = np.concatenate([p.y for p in test])
        d = np.concatenate([p.d for p in test])
        out = []
        for r in cand:
            s = scores(r["model"].score, test)
            m = z.assess(y, s, d, z.longest_edge(train))
            out.append({"held_out": name, "candidate": r["candidate"], "fitted": r["model"].form.key(),
                         "parameters": r["parameters"], "inner_F1": r["inner_F1"], "F1_test": m["F1"],
                         "MCC_test": m["MCC"], "errors_test": m["errors"], "ROC_AUC_test": m["ROC_AUC"],
                         "PR_AUC_test": m["PR_AUC"], "chosen": r["model"] is best, "_score": s})
        chosen = next(r for r in out if r["chosen"])
        plot_k, i, j = pair_ids(test)
        np.savez_compressed(os.path.join(a.out, f"scores_geom_{a.by}_{name}.npz"),
                            plots=np.array([p.name for p in test]), plot=plot_k, i=i, j=j, y=y, d=d,
                            geom=chosen["_score"])
        rows += [{k: v for k, v in r.items() if not k.startswith("_")} for r in out]
        chosen_rows.append({"held_out": name, "chosen": chosen["fitted"], "parameters": chosen["parameters"],
                            "inner_F1": chosen["inner_F1"], "F1_test": chosen["F1_test"],
                            "MCC_test": chosen["MCC_test"], "seconds": round(time.time() - t0, 1)})
        print(f"{name}: {chosen['fitted']}  F1_test={chosen['F1_test']:.4f}  ({chosen_rows[-1]['seconds']} s)",
              flush=True)
    show(f"Simple geometric models by {a.by}, all candidates", rows)
    show(f"Simple geometric models by {a.by}, chosen by leave-one-plot-out F1 on the training plots", chosen_rows)
    df = pd.DataFrame(chosen_rows)
    print(f"\nmean F1 of the chosen model={df['F1_test'].mean():.4f}  min={df['F1_test'].min():.4f}  "
          f"max={df['F1_test'].max():.4f}")
    pd.DataFrame(rows).to_csv(os.path.join(a.out, f"geom_{a.by}_candidates.csv"), index=False)
    df.to_csv(os.path.join(a.out, f"geom_{a.by}.csv"), index=False)


def radius_error(model, truth, plots):
    if model is None:
        return float("nan"), float("nan")
    e = np.concatenate([z.node_radii(model, p) - z.node_radii(truth, p) for p in plots])
    return float(np.sqrt(np.mean(e ** 2))), float(np.max(np.abs(e)))


def exponents(form):
    return ";".join(f"{a}={z.exponent(t):.2f}" for a, t, _ in form.node if z.free_exponent(t)) if form else ""


def cmd_synth(a):
    plots, labels, lib, sc, G = setup(a)
    attrs = [s for s in a.attrs.split(",") if s]
    truth = z.truth_model(a.truth, labels)
    if a.radius_scale != 1.0:
        truth = z.replace(truth, theta=truth.theta * a.radius_scale)
    has_pow = any(t == "pow" for _, t in lib.node)
    missing = [g for g in truth.form.node if g[0] != "1" and (g[0], g[1]) not in lib.node
               and not (has_pow and z.exponent(g[1]) is not None)] + [g for g in truth.form.pair if g not in lib.pair]
    if missing:
        print(f"warning: library cannot express the planted terms {missing}, exact recovery is impossible")
    print(f"Planted rule: {truth.form.key()}")
    print(truth.describe())
    test_mask = [bool(re.search(a.test, p.name)) for p in plots]
    gsc = geom_scales(plots) if a.geom else None
    rows = []
    for rep in range(a.rep_start, a.rep_start + a.reps):
        rng = np.random.default_rng(a.seed + 7919 * rep)
        base = plots
        if a.subsample < 1.0:
            base = [z.subset_plot(p, rng.choice(p.n, max(2, int(round(a.subsample * p.n))), replace=False))
                    for p in plots]
        obs, clean = z.plant(base, truth, rng, sigma=a.sigma, width=a.width, flip=a.flip)
        train = [o for o, t in zip(obs, test_mask) if not t]
        test_clean = [c for c, t in zip(clean, test_mask) if t]
        truth_pred = np.concatenate([truth.predict(p) for p in test_clean])
        dens = float(np.mean(np.concatenate([p.y for p in clean])))
        key = truth.form.key()
        seen = lambda runs: any(r["key"] == key for run in runs for r in run["archive"])
        methods = {}
        for single in [x for x in ([False, True] if not a.skip_stability else [True]) if not (x and a.skip_single)]:
            t0 = time.time()
            model, info = select_rule(train, labels, lib, sc, G, a, single, a.seed + rep)
            secs = time.time() - t0
            if single:
                methods["single"] = (model, None, seen(info["runs"]), secs)
            else:
                r = info["report"]
                methods["stability"] = (model, r["final_mode"] == "class", seen(r["runs"]), secs)
                methods["stability_terms"] = (r["terms_model"], None, None, secs)
        if a.multistart:
            t0 = time.time()
            r = z.stability(train, lib, sc, G, labels, config(a), B=a.runs, jobs=a.jobs, seed=a.seed + rep,
                            subsample=False, **stability_args(a))
            secs = time.time() - t0
            methods["multi_agg"] = (r["model"], r["final_mode"] == "class", seen(r["runs"]), secs)
            methods["multi_union"] = (r["union_model"], None, seen(r["runs"]), secs)
        if a.geom:
            t0 = time.time()
            methods["geom"] = (geom_select(train, gsc, labels, G, a.eps, a.jobs)[0], None, None, time.time() - t0)
        lg = z.fit_logistic(train, attrs, G)
        methods["logistic"] = (lg, None, None, 0.0)
        thr = z.distance_threshold(train)
        methods["distance"] = (None, None, None, 0.0)
        for name, (model, guard, evaluated, secs) in methods.items():
            form = model.form if isinstance(model, z.Model) else None
            if name == "distance":
                pred = np.concatenate([p.d <= thr for p in test_clean])
            elif model is None:
                pred = None
            else:
                pred = np.concatenate([model.predict(p) for p in test_clean])
            f1, jac = (np.nan, np.nan) if pred is None else (z.metrics(truth_pred, pred)["F1"],
                                                             z.jaccard(pred, truth_pred))
            st = z.structural(form, truth.form, a.exp_tol) if form is not None else {}
            rmse, rmax = radius_error(model if form is not None else None, truth, test_clean)
            rows.append({"rep": rep + 1, "method": name, "density": dens, "F1_vs_truth": f1, "jaccard_vs_truth": jac,
                         "exact_form": None if form is None else z.same_structure(form, truth.form, a.exp_tol),
                         "safeguard": guard, "truth_evaluated": evaluated,
                         "coef": None if form is None else form.n_coef(G), "form": "" if form is None else form.key(),
                         "exponents": exponents(form), **st, "radius_rmse": rmse, "radius_max": rmax,
                         "seconds": round(secs, 1)})
        print(f"rep {rep + 1}: " + "  ".join(f"{r['method']}={r['F1_vs_truth']:.4f}" for r in rows[-len(methods):]),
              flush=True)
    df = pd.DataFrame(rows)
    show("Per replicate", [{k: v for k, v in r.items() if k not in ("form",)} for r in rows])
    agg = df.groupby("method").agg(F1_mean=("F1_vs_truth", "mean"), F1_sd=("F1_vs_truth", "std"),
                                   jaccard_mean=("jaccard_vs_truth", "mean"),
                                   exact=("exact_form", lambda v: float(np.mean([x is True for x in v]))
                                          if v.notna().any() else np.nan),
                                   struct_F1=("struct_F1", "mean") if "struct_F1" in df else ("F1_vs_truth", "size"),
                                   radius_rmse=("radius_rmse", "mean"),
                                   safeguard=("safeguard", lambda v: float(np.mean([x is True for x in v]))
                                              if v.notna().any() else np.nan)).reset_index()
    missed = df[df["exact_form"].eq(False) & df["truth_evaluated"].eq(True)].groupby("method").size()
    agg["failed_but_evaluated"] = agg["method"].map(missed).fillna(0).astype(int)
    show("Summary", agg.to_dict("records"))
    tag = f"synth_{a.truth}_s{a.sigma}_w{a.width}_f{a.flip}_m{a.evals}" + ("_ms" if a.multistart else "") + \
        (f"_{a.label}" if a.label else "")
    df.to_csv(os.path.join(a.out, f"{tag}.csv"), index=False)
    agg.to_csv(os.path.join(a.out, f"{tag}_summary.csv"), index=False)


def cmd_power(a):
    plots, labels, lib, sc, G = setup(a)
    _, g, prof = z.fit_power(plots, G, labels)
    print(f"In-sample on all plots: best gamma={g:.2f}  errors={prof[g]}")
    print("  ".join(f"{k:.2f}:{v}" for k, v in prof.items()))
    for by in (["plot", "type"] if a.by == "both" else [a.by]):
        rows = []
        for name, train, test in folds(plots, by):
            model, g, _ = z.fit_power(train, G, labels)
            m = z.evaluate(model.predict, test)
            rows.append({"held_out": name, "gamma": g, "F1_power": m["F1"], "MCC_power": m["MCC"], "errors": m["errors"]})
            print(f"{name}: gamma={g:.2f}  F1={m['F1']:.4f}  MCC={m['MCC']:.4f}", flush=True)
        show(f"Transfer of the power rule c_g + b_g dbh^gamma by {by}", rows)
        df = pd.DataFrame(rows)
        print(f"mean F1={df.F1_power.mean():.4f}  min F1={df.F1_power.min():.4f}  max F1={df.F1_power.max():.4f}  "
              f"mean MCC={df.MCC_power.mean():.4f}  gamma {df.gamma.min():.2f} to {df.gamma.max():.2f}")
        df.to_csv(os.path.join(a.out, f"power_{by}.csv"), index=False)


def cmd_export(a):
    plots, labels, lib, sc, G = setup(a)
    path = os.path.join(a.out, a.file)
    z.export_pairs(plots, path, [s for s in a.attrs.split(",") if s])
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(prog="zoi_run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("info")
    add_common(p)
    p = sub.add_parser("diag")
    add_common(p)
    p.add_argument("--controls", type=int, default=1)
    p.add_argument("--fa", type=float, default=5.0)
    p = sub.add_parser("search")
    add_common(p)
    add_search(p)
    p.add_argument("--repeat", type=int, default=1)
    p = sub.add_parser("explain")
    add_common(p)
    p.add_argument("--form", required=True)
    p = sub.add_parser("transfer")
    add_common(p)
    add_search(p)
    p.add_argument("--by", choices=["plot", "type"], default="plot")
    p.add_argument("--single", action="store_true")
    p = sub.add_parser("geom")
    add_common(p)
    p.add_argument("--by", choices=["plot", "type"], default="plot")
    p.add_argument("--jobs", type=int, default=1)
    p = sub.add_parser("synth")
    add_common(p)
    add_search(p)
    p.add_argument("--truth", choices=sorted(z.TRUTHS), default="species_dbh")
    p.add_argument("--sigma", type=float, default=0.0)
    p.add_argument("--width", type=float, default=0.0)
    p.add_argument("--flip", type=float, default=0.0)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--test", default="_100$")
    p.add_argument("--skip-stability", action="store_true")
    p.add_argument("--skip-single", action="store_true")
    p.add_argument("--multistart", action="store_true")
    p.add_argument("--geom", action="store_true")
    p.add_argument("--subsample", type=float, default=1.0)
    p.add_argument("--radius-scale", type=float, default=1.0)
    p.add_argument("--decoy", type=float, default=0.0)
    p.add_argument("--noise-attrs", type=int, default=0)
    p.add_argument("--exp-tol", type=float, default=0.05)
    p.add_argument("--label", default="")
    p.add_argument("--rep-start", type=int, default=0)
    p = sub.add_parser("power")
    add_common(p)
    p.add_argument("--by", choices=["plot", "type", "both"], default="both")
    p = sub.add_parser("export")
    add_common(p)
    p.add_argument("--file", default="pairs.csv")
    a = ap.parse_args()
    {"info": cmd_info, "diag": cmd_diag, "search": cmd_search, "geom": cmd_geom, "explain": cmd_explain, "transfer": cmd_transfer,
     "synth": cmd_synth, "power": cmd_power, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
