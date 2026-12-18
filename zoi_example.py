import argparse
import os

import numpy as np

RULE = {"110": (-0.526, 0.903), "210": (0.716, 0.783), "410": (-0.095, 1.339), "other": (0.034, 1.147)}
GAMMA = 0.60
SHARES = {"ABIES": {"210": 0.45, "410": 0.38, "110": 0.16},
          "FAGUS": {"410": 0.70, "210": 0.15, "110": 0.14},
          "PICEA": {"110": 0.50, "410": 0.30, "210": 0.19}}
TREES = {"ABIES": (132, 153, 159), "FAGUS": (130, 162, 91), "PICEA": (225, 193, 176)}
OTHER = ["230", "420", "510"]
RADIUS = 35.7


def stand(rng, kind, n, noise):
    r = RADIUS * np.sqrt(rng.random(n))
    a = 2 * np.pi * rng.random(n)
    x, y = r * np.cos(a), r * np.sin(a)
    codes = list(SHARES[kind]) + ["other"]
    p = np.array(list(SHARES[kind].values()) + [0.01])
    group = rng.choice(codes, n, p=p / p.sum())
    dv = np.array([rng.choice(OTHER) if g == "other" else g for g in group])
    circ = np.round(np.pi * np.clip(rng.weibull(1.6, n) * 30 + 10, 10, 100))
    dbh = np.round(circ / np.pi, 2)
    h = np.round(1.3 + 33 * (1 - np.exp(-0.035 * dbh)), 1)
    v = np.round(0.00004 * dbh ** 2 * h, 3)
    soc = np.clip(1 + np.floor(np.argsort(np.argsort(-dbh)) / n * 5), 1, 5).astype(int)
    z = np.round(4 * (r / RADIUS) ** 2 + rng.normal(0, 0.15, n), 2)
    z = np.round(z - z.min() - 0.1, 2)
    c = np.array([RULE[g][0] for g in group])
    b = np.array([RULE[g][1] for g in group])
    rho = (c + b * dbh ** GAMMA) * (1 + noise * rng.standard_normal(n))
    i, j = np.triu_indices(n, 1)
    d = np.hypot(x[i] - x[j], y[i] - y[j])
    edge = rho[i] + rho[j] >= d
    names = [f"T{k + 1:03d}" for k in range(n)]
    lines = ["$vertices", "name x y dv dbh h v soc z"]
    lines += [f"{names[k]} {x[k]:.2f} {y[k]:.2f} {dv[k]} {dbh[k]:.2f} {h[k]:.1f} {v[k]:.3f} {soc[k]} {z[k]:.2f}"
              for k in range(n)]
    lines += ["$edges", "from to"] + [f"{names[a]} {names[b]}" for a, b in zip(i[edge], j[edge])]
    return "\n".join(lines) + "\n", int(edge.sum())


def main():
    ap = argparse.ArgumentParser(prog="zoi_example")
    ap.add_argument("--out", default="example_data")
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    for kind, sizes in TREES.items():
        for code, n in zip(("000", "050", "100"), sizes):
            text, edges = stand(rng, kind, n, a.noise)
            with open(os.path.join(a.out, f"{kind}_{code}.txt"), "w", encoding="latin-1") as f:
                f.write(text)
            print(f"{kind}_{code}: {n} trees, {edges} edges")
    print(f"wrote nine synthetic plots to {a.out}")


if __name__ == "__main__":
    main()
