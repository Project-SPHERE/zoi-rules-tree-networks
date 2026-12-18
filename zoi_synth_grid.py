import argparse
import glob
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

TRUTHS = ["species_dbh", "sqrt_z", "pair"]
SETTINGS = [(0.0, 0.0), (0.2, 0.0), (0.2, 0.3), (0.2, 1.0)]
L3 = "id,sq,sqrt,log,p033,p067,p075"
LP = "id,sq,log,pow"
OFAT = [("trees50", "sqrt_z", 0.2, 0.3, ["--subsample", "0.5"]),
        ("trees25", "sqrt_z", 0.2, 0.3, ["--subsample", "0.25"]),
        ("radius070", "sqrt_z", 0.2, 0.3, ["--radius-scale", "0.7"]),
        ("radius140", "sqrt_z", 0.2, 0.3, ["--radius-scale", "1.4"]),
        ("width010", "sqrt_z", 0.1, 0.3, []),
        ("width050", "sqrt_z", 0.5, 0.3, []),
        ("sigma060", "sqrt_z", 0.2, 0.6, []),
        ("decoy080", "sqrt_z", 0.2, 0.3, ["--decoy", "0.8"]),
        ("decoy095", "sqrt_z", 0.2, 0.3, ["--decoy", "0.95"]),
        ("noise2", "sqrt_z", 0.2, 0.3, ["--noise-attrs", "2"]),
        ("noise5", "sqrt_z", 0.2, 0.3, ["--noise-attrs", "5"]),
        ("terms1", "dbh", 0.2, 0.3, []),
        ("terms3", "three_terms", 0.2, 0.3, [])]


def plan(a):
    reps, runs = str(a.reps), str(a.runs)
    items = []
    for truth in TRUTHS:
        for w, s in SETTINGS:
            name = f"{truth}_w{w}_s{s}"
            base = ["--truth", truth, "--width", str(w), "--sigma", str(s), "--reps", reps, "--runs", runs,
                    "--transforms", L3]
            items.append(("core400", name, base + ["--evals", str(a.m400), "--multistart", "--geom", "--skip-single"],
                          False))
            items.append(("core400_single", name, base + ["--evals", str(a.m400), "--skip-stability"], True))
            if w > 0:
                items.append(("core200", name, base + ["--evals", str(a.m200), "--skip-single"], False))
                items.append(("core200_single", name, base + ["--evals", str(a.m200), "--skip-stability"], True))
            items.append(("core800", name, base + ["--evals", str(a.m800), "--skip-single"], False))
    for label, truth, w, s, extra in OFAT:
        items.append(("ofat", label, ["--truth", truth, "--width", str(w), "--sigma", str(s), "--reps", reps,
                                      "--runs", runs, "--transforms", L3, "--evals", str(a.m400), "--multistart",
                                      "--skip-single", "--label", label] + extra, False))
    for truth in TRUTHS:
        for w, s in SETTINGS[1:]:
            items.append(("pow", f"{truth}_w{w}_s{s}", ["--truth", truth, "--width", str(w), "--sigma", str(s),
                                                       "--reps", str(a.pow_reps), "--runs", runs, "--transforms", LP,
                                                       "--evals", str(a.m400), "--skip-single"], False))
    parts = a.parts.split(",")
    return [it for it in items if it[0] in parts or it[0].replace("_single", "") in parts]


def done(out, label=None):
    files = [f for f in glob.glob(os.path.join(out, "synth_*.csv")) if not f.endswith("_summary.csv")]
    if any(not re.search(r"_r\d+\.csv$", f) for f in files):
        return True
    return label is not None and any(f.endswith(f"_{label}.csv") for f in files)


def execute(a, part, name, args, jobs, label=None):
    out = os.path.join(a.out, part, name)
    if done(out, label):
        return part, name + (f" {label}" if label else ""), "already done", 0.0
    os.makedirs(out, exist_ok=True)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "zoi_run.py")
    cmd = [sys.executable, script, "synth", "--data", a.data, "--out", out, "--attrs", "dbh,soc,z",
           "--delta", str(a.delta), "--pi", str(a.pi), "--jobs", str(jobs), "--seed", str(a.seed)] + args
    t0 = time.time()
    log = f"log_{label}.txt" if label else "log.txt"
    with open(os.path.join(out, log), "w", encoding="utf-8") as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    return part, name + (f" {label}" if label else ""), "ok" if code == 0 else f"ERROR {code}, see {log}", \
        time.time() - t0


def report(res):
    part, name, status, seconds = res
    print(f"{part:15s} {name:28s} {status}  {seconds / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser(prog="zoi_synth_grid")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=os.path.join("results", "s5"))
    ap.add_argument("--parts", default="core400,core200,core800,ofat,pow")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--parallel", type=int, default=10)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--pow-reps", type=int, default=5)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--m200", type=int, default=200)
    ap.add_argument("--m400", type=int, default=400)
    ap.add_argument("--m800", type=int, default=800)
    ap.add_argument("--delta", type=float, default=0.001)
    ap.add_argument("--pi", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--split-reps", action="store_true")
    a = ap.parse_args()
    items = plan(a)
    seq = [it for it in items if not it[3]]
    par = [it for it in items if it[3]]
    print(f"{len(seq)} runs in sequence, {len(par)} single-search runs with {a.parallel} in parallel", flush=True)
    t0 = time.time()
    for part, name, args, _ in [it for it in seq if it[0] == "core400"]:
        report(execute(a, part, name, args, a.jobs))
    if par:
        with ThreadPoolExecutor(max_workers=a.parallel) as ex:
            tasks = []
            for part, name, args, _ in par:
                if a.split_reps and not done(os.path.join(a.out, part, name)):
                    tasks += [(part, name, args + ["--rep-start", str(r), "--reps", "1", "--label", f"r{r + 1}"],
                               f"r{r + 1}") for r in range(a.reps)]
                else:
                    tasks.append((part, name, args, None))
            futures = [ex.submit(execute, a, part, name, args, 1, label) for part, name, args, label in tasks]
            for f in as_completed(futures):
                report(f.result())
    for part, name, args, _ in [it for it in seq if it[0] != "core400"]:
        report(execute(a, part, name, args, a.jobs))
    print(f"total {(time.time() - t0) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
