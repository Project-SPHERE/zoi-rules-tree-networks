import argparse
import os
import time

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix, hstack, identity, vstack
from scipy.spatial import Delaunay
from scipy.stats import mannwhitneyu

import zoi_core as z
import zoi_run as zr

FORM = "1@sp + pow(dbh)@sp"
RADIUS = 35.7


def show(title, rows, out=None, name=None):
    df = pd.DataFrame(rows)
    print(f"\n{title}")
    print(df.to_string(index=False) if len(df) else "(none)", flush=True)
    if out and name:
        df.to_csv(os.path.join(out, name), index=False)
    return df


def scales_for(plots):
    lib = z.make_library(plots, attrs=["dbh"], transforms=["id", "log", "pow"], pair_ops=(), same_species=False)
    return z.make_scales(plots, lib)


def gamma_form(k):
    return z.Form.make([("1", "id", "sp"), ("dbh", f"g{k:03d}", "sp")], [])


def fitted(form, plots, sc, G, labels, eps):
    X, d, y = z.stack(plots, form, sc, G)
    theta, t, s, _, viol = z.solve(X, d, y, margin=False, eps=eps)
    return z.Model(form, theta, t, viol, sc, G, labels, eps), X, d, y, s, viol


def coef_range(X, d, y, k, vmax, eps, sense):
    m, p = X.shape
    sign = np.where(y, -1.0, 1.0)
    A = hstack([csr_matrix(X * sign[:, None]), -identity(m, format="csr")], format="csr")
    b = np.where(y, -d, d) - 0.5 * eps
    A = vstack([A, csr_matrix(np.r_[np.zeros(p), np.ones(m)][None, :])], format="csr")
    b = np.r_[b, vmax]
    c = np.zeros(p + m)
    c[k] = sense
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * p + [(0, None)] * m, method="highs")
    return res.x[:p] if res.status == 0 else None


def spruce(a, plots, labels, G, out):
    folds = {name: (train, test) for name, train, test in zr.folds(plots, "type")}
    train, test = folds["PICEA"]
    g = labels.index("110")
    count = lambda ps: sum(int((p.group == g).sum()) for p in ps)
    print(f"\nSpruce trees in the training plots {count(train)}, in the held-out PICEA plots {count(test)}")
    sc = scales_for(plots)
    rows = []
    for k in range(a.gamma_lo, a.gamma_hi + 1):
        model, X, d, y, s, viol = fitted(gamma_form(k), train, sc, G, labels, a.eps)
        coefs = {(c["term"], c["group"]): c["value"] for c in model.coefficients()}
        rows.append({"gamma": k / 100, "train_violation_m": viol, "train_errors": int(((s >= 0) != y).sum()),
                     "test_F1": z.evaluate(model.predict, test)["F1"],
                     "c_spruce": coefs[("1", "110")], "b_spruce": coefs[(f"g{k:03d}(dbh)", "110")]})
    show("PICEA held out, rule c_g + b_g DBH^gamma fitted on ABIES and FAGUS plots", rows, out, "spruce_gamma.csv")
    rows = []
    for k in range(a.gamma_lo, a.gamma_hi + 1):
        sct = z.make_scales(train, z.Library([("dbh", f"g{k:03d}")], []))
        model, mt = z.fit(gamma_form(k), train, sct, G, labels, margin=True, eps=a.eps)
        coefs = {(c["term"], c["group"]): c["value"] for c in model.coefficients()}
        rows.append({"gamma": k / 100, "train_errors": mt["errors"], "test_F1": z.evaluate(model.predict, test)["F1"],
                     "c_spruce": coefs[("1", "110")], "b_spruce": coefs[(f"g{k:03d}(dbh)", "110")]})
    show("The same rule fitted as in the power command, with scales from the training plots and the margin term", rows,
         out, "spruce_gamma_power.csv")
    rng_rows = []
    for k in a.range_gammas:
        model, X, d, y, s, viol = fitted(gamma_form(k), train, sc, G, labels, a.eps)
        idx = [n for n, c in enumerate(model.coefficients()) if c["group"] == "110"]
        for tol in a.tolerances:
            for n in idx:
                term = model.coefficients()[n]["term"]
                for sense, label in ((1.0, "min"), (-1.0, "max")):
                    th = coef_range(X, d, y, n, viol + tol, a.eps, sense)
                    if th is None:
                        continue
                    m2 = z.Model(model.form, th, 0.0, viol, sc, G, labels, a.eps)
                    rng_rows.append({"gamma": k / 100, "tolerance_m": tol, "coefficient": f"{term} spruce",
                                     "extreme": label, "value": m2.coefficients()[n]["value"],
                                     "train_errors": int(((X @ th - d >= 0) != y).sum()),
                                     "test_F1": z.evaluate(m2.predict, test)["F1"]})
    show("Range of the spruce coefficients over solutions whose training violation exceeds the optimum by at most the "
         "tolerance", rng_rows, out, "spruce_ranges.csv")


def pair_index(p):
    idx = np.full((p.n, p.n), -1)
    idx[p.i, p.j] = np.arange(p.m)
    idx[p.j, p.i] = np.arange(p.m)
    return idx


def constructions(p, observed_density):
    idx = pair_index(p)
    nets = {"observed": p.y}
    mask = np.zeros(p.m, bool)
    for simplex in Delaunay(p.xy).simplices:
        for u in range(3):
            for v in range(u + 1, 3):
                mask[idx[simplex[u], simplex[v]]] = True
    nets["Delaunay"] = mask
    D = np.sqrt(((p.xy[:, None, :] - p.xy[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    order = np.argsort(D, axis=1)
    for k in (4, 6, 8):
        mask = np.zeros(p.m, bool)
        for u in range(p.n):
            mask[idx[u, order[u, :k]]] = True
        nets[f"{k} nearest neighbours"] = mask
    k = max(1, int(round(observed_density * (p.n - 1))))
    mask = np.zeros(p.m, bool)
    for u in range(p.n):
        mask[idx[u, order[u, :k]]] = True
    nets[f"nearest neighbours, k={k} as observed density"] = mask
    for fa in (5.0, 1.5):
        nets[f"Bitterlich F_A={fa:g}"] = z.bitterlich(p, fa)
    dbh = p.attrs["dbh"]
    ratio = p.d / np.maximum(dbh[p.i], dbh[p.j])
    nets["Bitterlich, observed density"] = ratio <= np.quantile(ratio, observed_density)
    score = np.log(dbh[p.i]) + np.log(dbh[p.j]) - 2 * np.log(np.maximum(p.d, 0.01))
    nets["gravity DBH_i DBH_j / d^2"] = score >= np.quantile(score, 1 - observed_density)
    return nets


def alternative(a, plots, out):
    rows = []
    for p in plots:
        for name, yy in constructions(p, p.y.mean()).items():
            q = z.replace(p, y=yy)
            _, s, _ = z.free_radii(q, eps=a.eps)
            rows.append({"plot": p.name, "construction": name, "edges": int(yy.sum()),
                         "F1_to_observed": z.metrics(p.y, yy)["F1"], "free_radii_errors": int(((s >= 0) != yy).sum()),
                         "delta_free_mm": 1000 * z.free_separation(q)})
        print(f"{p.name} done", flush=True)
    df = show("Free radii on networks built by other rules on the same trees (delta > 0 = disc intersection graph)",
              rows, out, "constructions.csv")
    print("\nShare of plots on which each construction is a disc intersection graph")
    df["construction"] = df["construction"].str.replace(r"k=\d+ as", "k as", regex=True)
    print(df.groupby("construction").agg(disc_graph=("delta_free_mm", lambda v: float((v > 0).mean())),
                                         F1_to_observed=("F1_to_observed", "mean"),
                                         free_radii_errors=("free_radii_errors", "median")).round(4).to_string())


def refit(form_key, plots, labels, G, eps):
    sc = scales_for(plots)
    model, m = z.fit(z.parse_form(form_key), plots, sc, G, labels, margin=True, eps=eps)
    return model, m


def distances(a, plots, labels, G, out):
    rows = []
    base, m = refit(FORM, plots, labels, G, a.eps)
    rows.append({"variant": "horizontal distance (reference)", "rule": base.form.key(), "errors": m["errors"], "F1": m["F1"]})
    slope = [z.replace(p, d=np.sqrt(p.d ** 2 + (p.attrs["z"][p.i] - p.attrs["z"][p.j]) ** 2)) for p in plots]
    model, m = refit(FORM, slope, labels, G, a.eps)
    rows.append({"variant": "slope distance", "rule": model.form.key(), "errors": m["errors"], "F1": m["F1"]})
    logd = [z.replace(p, d=np.log(np.maximum(p.d, 0.01))) for p in plots]
    for key in ("1@sp + log(dbh)@sp", FORM):
        model, m = refit(key, logd, labels, G, a.eps)
        rows.append({"variant": "gravity type, log distance", "rule": model.form.key(), "errors": m["errors"],
                     "F1": m["F1"]})
    for r in a.dbh_classes:
        for how, f in (("nearest", lambda v: np.round(v / r) * r), ("class midpoint", lambda v: np.floor(v / r) * r + r / 2)):
            cls = [z.replace(p, attrs={**p.attrs, "dbh": f(p.attrs["dbh"])}) for p in plots]
            model, m = refit(FORM, cls, labels, G, a.eps)
            rows.append({"variant": f"DBH rounded to {r:g} cm, {how}", "rule": model.form.key(), "errors": m["errors"],
                         "F1": m["F1"]})
    show(f"Rule {FORM} with other distances and rounded stem diameters", rows, out, "variants.csv")


def freeradii(a, plots, out):
    per = []
    for p in plots:
        q = z.replace(p, d=np.sqrt(p.d ** 2 + (p.attrs["z"][p.i] - p.attrs["z"][p.j]) ** 2))
        w = z.replace(p, d=np.log(np.maximum(p.d, 0.01)))
        close = p.d < 0.01
        per.append({"plot": p.name, "pairs_closer_than_1cm": int(close.sum()), "of_them_edges": int(p.y[close].sum()),
                    "delta_horizontal_mm": 1000 * z.free_separation(p), "delta_slope_mm": 1000 * z.free_separation(q),
                    "delta_log_distance": z.max_separation(z.free_design(w), w.d, w.y)})
        print(f"{p.name} done", flush=True)
    show("Free radii with horizontal and slope distances (mm) and with log distances (log units, multiplicative zones)",
         per, out, "free_radii_distances.csv")


def boundary(a, plots, labels, G, out):
    model, m = refit(FORM, plots, labels, G, a.eps)
    near_b, wrong_b, rows = [], [], []
    for p in plots:
        s = model.score(p)
        r0 = np.sqrt((p.xy ** 2).sum(1))
        b = RADIUS - np.maximum(r0[p.i], r0[p.j])
        wrong = (s >= 0) != p.y
        close = (np.abs(s) < a.band) & ~wrong
        wrong_b.append(b[wrong])
        near_b.append(b[close])
    wb, nb = np.concatenate(wrong_b), np.concatenate(near_b)
    for lim in (1.0, 2.0, 5.0):
        rows.append({"within_m_of_boundary": lim, "misclassified_share": float(np.mean(wb < lim)),
                     "correct_near_threshold_share": float(np.mean(nb < lim))})
    show(f"Distance of the outer tree of a pair from the plot boundary, misclassified pairs ({len(wb)}) against "
         f"correctly classified pairs within {a.band} m of the threshold ({len(nb)})", rows, out, "boundary.csv")
    print(f"median distance misclassified={np.median(wb):.2f} m  correct near threshold={np.median(nb):.2f} m  "
          f"Mann-Whitney p={mannwhitneyu(wb, nb).pvalue:.3g}")


def zero_one(a, plots, labels, G, out):
    sc = scales_for(plots)
    lp_model, _ = z.fit(z.parse_form(FORM), plots, sc, G, labels, margin=True, eps=a.eps)
    form = lp_model.form
    X, d, y = z.stack(plots, form, sc, G)
    th0 = lp_model.theta
    s0 = X @ th0 - d
    delta = a.box * np.maximum(np.abs(th0), 0.1)
    reach = np.abs(X) @ delta
    wrong = (s0 >= 0) != y
    inside = (np.abs(s0) <= a.milp_band) | wrong
    band = np.flatnonzero(inside)
    hard = np.flatnonzero(~inside & (np.abs(s0) < reach + a.eps))
    p, n = X.shape[1], len(band)
    rows = []
    for label, use_hard in (("band only, lower bound", False), ("band, other pairs kept correct", True)):
        t0 = time.time()
        sign = np.where(y[band], -1.0, 1.0)
        M = np.abs(s0[band]) + reach[band] + a.eps
        blocks = [hstack([csr_matrix(X[band] * sign[:, None]),
                          csr_matrix((-M, (np.arange(n), np.arange(n))), shape=(n, n))], format="csr")]
        ub = [np.where(y[band], -d[band], d[band]) - 0.5 * a.eps]
        if use_hard:
            sh = np.where(y[hard], -1.0, 1.0)
            blocks.append(hstack([csr_matrix(X[hard] * sh[:, None]), csr_matrix((len(hard), n))], format="csr"))
            ub.append(np.where(y[hard], -d[hard], d[hard]) - 0.5 * a.eps)
        res = milp(np.r_[np.zeros(p), np.ones(n)], integrality=np.r_[np.zeros(p), np.ones(n)],
                   bounds=Bounds(np.r_[th0 - delta, np.zeros(n)], np.r_[th0 + delta, np.ones(n)]),
                   constraints=LinearConstraint(vstack(blocks, format="csr"), -np.inf, np.concatenate(ub)),
                   options={"time_limit": a.milp_time, "disp": False})
        row = {"problem": label, "rule": form.key(), "LP_errors": int(((s0 >= 0) != y).sum()), "band_m": a.milp_band,
               "band_pairs": n, "other_constrained_pairs": len(hard) if use_hard else 0, "box": a.box,
               "status": res.status, "seconds": round(time.time() - t0, 1)}
        if res.x is not None:
            th = res.x[:p]
            row.update({"errors_all_pairs": int(((X @ th - d >= 0) != y).sum()), "errors_band": float(round(res.fun)),
                        "bound_band": float(getattr(res, "mip_dual_bound", np.nan)),
                        "box_used": float(np.max(np.abs(th - th0) / delta))})
        rows.append(row)
    show("Fewest misclassified pairs found by MILP for the same rule, against the linear program (LP)", rows, out,
         "milp.csv")


def main():
    ap = argparse.ArgumentParser(prog="zoi_diag")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=os.path.join("results", "diagnostics"))
    ap.add_argument("--what", default="spruce,constructions,distances,freeradii,boundary,milp")
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--gamma-lo", type=int, default=55)
    ap.add_argument("--gamma-hi", type=int, default=65)
    ap.add_argument("--range-gammas", default="58,59,60")
    ap.add_argument("--tolerances", default="0.000001,0.01")
    ap.add_argument("--dbh-classes", default="1,2,5")
    ap.add_argument("--band", type=float, default=0.5)
    ap.add_argument("--milp-band", type=float, default=0.3)
    ap.add_argument("--box", type=float, default=0.3)
    ap.add_argument("--milp-time", type=float, default=600)
    a = ap.parse_args()
    a.range_gammas = [int(v) for v in a.range_gammas.split(",")]
    a.tolerances = [float(v) for v in a.tolerances.split(",")]
    a.dbh_classes = [float(v) for v in a.dbh_classes.split(",")]
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    plots, labels = z.load_folder(a.data)
    G = len(labels)
    what = a.what.split(",")
    if "spruce" in what:
        spruce(a, plots, labels, G, a.out)
    if "constructions" in what:
        alternative(a, plots, a.out)
    if "distances" in what:
        distances(a, plots, labels, G, a.out)
    if "freeradii" in what:
        freeradii(a, plots, a.out)
    if "boundary" in what:
        boundary(a, plots, labels, G, a.out)
    if "milp" in what:
        zero_one(a, plots, labels, G, a.out)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
