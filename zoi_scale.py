import argparse
import os
import time

import numpy as np
import pandas as pd

import zoi_core as z

SPECIES = ["110", "210", "410", "420", "230"]
SHARES = [0.30, 0.25, 0.40, 0.03, 0.02]
DENSITY = 394.7


def write_stand(path, name, rng, n):
    R = np.sqrt(n / DENSITY * 10000 / np.pi)
    r = R * np.sqrt(rng.random(n))
    ang = 2 * np.pi * rng.random(n)
    x, yy = r * np.cos(ang), r * np.sin(ang)
    sp = rng.choice(SPECIES, n, p=SHARES)
    dbh = np.round(np.clip(rng.weibull(1.6, n) * 26 + 10, 10, 120), 2)
    h = np.round(1.3 + 33 * (1 - np.exp(-0.035 * dbh)), 1)
    v = np.round(0.00004 * dbh ** 2 * h, 3)
    soc = np.clip(1 + np.floor(np.argsort(np.argsort(-dbh)) / n * 5), 1, 5).astype(int)
    zz = np.round(10 * ((x / R) ** 2 + (yy / R) ** 2) + rng.normal(0, 0.2, n), 2)
    names = [f"T{k + 1:05d}" for k in range(n)]
    lines = ["$vertices", "name x y dv dbh h v soc z"]
    lines += [f"{names[k]} {x[k]:.2f} {yy[k]:.2f} {sp[k]} {dbh[k]:.2f} {h[k]:.1f} {v[k]:.3f} {soc[k]} {zz[k]:.2f}"
              for k in range(n)]
    lines += ["$edges", "from to"]
    with open(os.path.join(path, f"{name}.txt"), "w", encoding="latin-1") as f:
        f.write("\n".join(lines) + "\n")


def write_edges(path, plot):
    with open(os.path.join(path, f"{plot.name}.txt"), encoding="latin-1") as f:
        head = f.read().split("$edges")[0]
    pairs = [f"{plot.names[a]} {plot.names[b]}" for a, b in zip(plot.i[plot.y], plot.j[plot.y])]
    with open(os.path.join(path, f"{plot.name}.txt"), "w", encoding="latin-1") as f:
        f.write(head + "$edges\nfrom to\n" + "\n".join(pairs) + "\n")


def main():
    ap = argparse.ArgumentParser(prog="zoi_scale")
    ap.add_argument("--out", default=os.path.join("results", "scale"))
    ap.add_argument("--sizes", default="100,200,400,800,1600,3200")
    ap.add_argument("--truth", default="species_dbh")
    ap.add_argument("--width", type=float, default=0.2)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--evals", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--transforms", default="id,sq,sqrt,log,p033,p067,p075")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for n in [int(v) for v in a.sizes.split(",")]:
        rng = np.random.default_rng(a.seed + n)
        folder = os.path.join(a.out, f"data_n{n}")
        os.makedirs(folder, exist_ok=True)
        write_stand(folder, f"STAND_{n}", rng, n)
        plots, labels = z.load_folder(folder)
        G = len(labels)
        truth = z.truth_model(a.truth, labels)
        obs, clean = z.plant(plots, truth, rng, width=a.width)
        write_edges(folder, clean[0])
        lib = z.make_library(obs, attrs=["dbh", "soc", "z"], transforms=a.transforms.split(","))
        sc = z.make_scales(obs, lib)
        info = {}
        t0 = time.perf_counter()
        X, d, y = z.stack(obs, truth.form, sc, G)
        z.solve(X, d, y, margin=False, info=info)
        fit_s = time.perf_counter() - t0
        cfg = z.SearchConfig(evals=a.evals, delta=0.001)
        t0 = time.perf_counter()
        rep = z.stability(obs, lib, sc, G, labels, cfg, B=a.runs, jobs=a.jobs, seed=a.seed)
        wall = time.perf_counter() - t0
        f = rep["model"].form
        pred = rep["model"].predict(clean[0])
        rows.append({"trees": n, "pairs": int(obs[0].m), "edges": int(clean[0].y.sum()), "groups": G,
                     "fit_seconds": round(fit_s, 2), "lp_rows": info.get("rows"), "lp_iterations": info.get("iterations"),
                     "searches": rep["R"], "evaluations": int(sum(r["evals"] for r in rep["runs"])),
                     "search_cpu_s": round(rep["cpu"], 1), "wall_s": round(wall, 1),
                     "cpu_per_evaluation_ms": round(1000 * rep["cpu"] / max(1, sum(r["evals"] for r in rep["runs"])), 1),
                     "final_rule": f.key(), "exact": z.same_structure(f, truth.form),
                     "F1_vs_truth": z.metrics(clean[0].y, pred)["F1"]})
        print(pd.DataFrame(rows[-1:]).to_string(index=False), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "scale.csv"), index=False)
    pd.set_option("display.width", 250)
    print("\nScalability with network size")
    print(df.to_string(index=False))
    if len(df) > 1:
        k = np.polyfit(np.log(df["pairs"]), np.log(df["search_cpu_s"]), 1)[0]
        print(f"\nlog-log slope of the processor time against the number of pairs = {k:.2f}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
