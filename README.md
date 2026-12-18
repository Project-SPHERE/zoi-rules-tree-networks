# Interpretable zone-of-influence rules learned from tree networks

This repository contains the code for the article *Learning interpretable and transferable zone-of-influence rules from networks of interacting trees* by David Jesenko, Jihui Yuan and Marko Bizjak.

Release v1.1 contains the code of the revised article. The tag v1.0-submitted marks the code of the originally submitted version.

## Files

- `zoi_core.py` contains the shared methods. It loads the networks, fits zone-of-influence rules by linear programming, including powers with a free exponent, and runs the two-level search and stability selection. It also forms the predictive equivalence classes, computes the certificates and the conflict sets with their exact Farkas certificates, and contains the baselines and the planted rules of the semi-synthetic study.
- `zoi_run.py` is the command-line program for the forest networks. Its commands are `info`, `diag`, `search`, `explain`, `transfer`, `geom`, `synth`, `power` and `export`.
- `zoi_repeat.py` repeats the transfer experiments with ten seeds.
- `zoi_blackbox.py` evaluates random forests and gradient boosting without tuning in the transfer experiments.
- `zoi_blackbox_tuned.py` evaluates the same classifiers with hyperparameters and decision thresholds chosen by nested cross-validation over the training plots.
- `zoi_transfer_summary.py` summarises the repeated transfer experiments over the seeds.
- `zoi_transfer_stats.py` computes all classification measures of the transfer experiments, the bootstrap intervals over trees and the paired tests with the Holm correction.
- `zoi_posthoc.py` recomputes the final rule for other values of the thresholds π and τ from the stored searches, analyses the variation of the selection frequencies and draws the convergence of the searches.
- `zoi_diag.py` contains further diagnostics of the final rule. These are the identifiability of the spruce coefficients, the networks built by other rules, other distances and rounded stem diameters, the margins of the free radii, the plot boundary and the mixed-integer program.
- `zoi_synth_grid.py` runs all settings of the semi-synthetic study.
- `zoi_synth_report.py` summarises the semi-synthetic study in the tables of the article.
- `zoi_synth_stats.py` provides the statistics of the semi-synthetic study, including the exact McNemar tests with the Holm correction.
- `zoi_scale.py` measures the computing time on generated stands of 100 to 3,200 trees.
- `zoi_rate.py` simulates how fast the set of rules that reproduce a network shrinks as the number of nodes grows.
- `zoi_figures.py` draws Figures 2 and 3 of the article.
- `zoi_fig_results.py` draws Figures 4 and 5 of the article.
- `zoi_example.py` writes nine synthetic plots in the format of the forest data.

## Installation

The analyses were run with Python 3.11.9 and the package versions given in `requirements.txt`. Install the packages with the command below.

```
pip install -r requirements.txt
```

## Data

The forest networks belong to the Slovenian Forestry Institute. They are not included, because the provider does not permit their redistribution. They are available from the corresponding author on reasonable request with the permission of the Slovenian Forestry Institute, and reviewers can obtain them confidentially in the same way.

The scripts read the networks from the folder `data`, and another folder can be given with `--data`. Each plot is a text file named after its forest type and plot, for example `ABIES_000.txt`. The part of the name before the underscore is the forest type. The file starts with the line `$vertices`, followed by a whitespace-separated table with a header row and one row per tree. The table has the columns `name`, `x` and `y` with the position in metres, `dv` with the species code and the attributes `dbh` in centimetres, `h`, `v`, `soc` and `z`. The line `$edges` is followed by a table with the header `from to` and one edge per row, given by the names of its two trees. Species with fewer than 20 trees over all plots are merged into one group.

## Synthetic example

The command below writes nine synthetic plots to the folder `example_data`. They have the names, numbers of trees and file format of the forest plots. Their edges follow the rule c_g + β_g DBH^0.60 with the coefficients of the article, but the radius of every tree is perturbed by 1%. As in the forest data, free radii therefore reproduce every network exactly, whereas the rule misclassifies some pairs.

```
python zoi_example.py --out example_data
```

Every command in the next section runs on these plots when `--data data` is replaced by `--data example_data`. The short search below takes a few minutes and should return the final rule `1@sp + g060(dbh)@sp`.

```
python zoi_run.py search --data example_data --out results/example_search --attrs dbh,soc,z --transforms id,sq,log,pow --runs 4 --evals 60 --delta 0.001 --jobs 4
```

## Reproducing the analyses

Run the commands from the repository folder in the order given below. They work in Windows cmd and in Unix shells. Each command writes its results to a subfolder of `results`, and the folder names are those used for the article. The option `--jobs` sets the number of parallel processes. The times refer to a workstation with 16 cores.

All scripts use the seed 1 by default, and the article used these defaults. Repetition r of a search started with `--repeat` uses the seed 1 + 1000 r, and `zoi_repeat.py` uses the seeds 1, 1001, ..., 9001. Repetitions, replicates and bootstrap samples derive their own seeds from these values.

The candidate libraries are set by `--attrs` and `--transforms`.

- Final library, with a free exponent for DBH, `--attrs dbh,soc,z --transforms id,sq,log,pow`
- Library L3, with fixed exponents, `--attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075`
- Library L4, `--attrs dbh,soc,z --transforms id,sq,cube,sqrt,log,inv,tlog,p033,p067,p075,p125,p150`
- Library L1, `--attrs dbh,h,v,soc,z --transforms id,sq,sqrt,log`
- Library L2, `--attrs dbh,h,v,soc,z --transforms id,sq,sqrt,log,p033,p067,p075`

### Identification rate

Supplementary Note S3, Supplementary Table S1 and Supplementary Fig. S1. The simulation needs no data.

```
python zoi_rate.py --out results/rate
```

### Forest networks and control networks

The first subsection of the Results and Table 2.

```
python zoi_run.py info --data data --out results/info --attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075
python zoi_run.py diag --data data --out results/diag --attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075
```

### Selection of the rule

The final analysis with the free exponent and the analysis with library L3 are repeated ten times. Each repetition takes about 18 minutes with the free exponent and about 1.5 minutes with library L3. `zoi_posthoc.py` gives Supplementary Tables S15 to S17 and Supplementary Fig. S2.

```
python zoi_run.py search --data data --out results/s2_pow --attrs dbh,soc,z --transforms id,sq,log,pow --runs 25 --evals 300 --delta 0.001 --repeat 10 --jobs 16
python zoi_run.py search --data data --out results/search --attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075 --runs 25 --evals 300 --delta 0.001 --repeat 10 --audit 0.1 --jobs 16
python zoi_posthoc.py --data data --out results/posthoc_pow --attrs dbh,soc,z --transforms id,sq,log,pow --search results/s2_pow
python zoi_posthoc.py --data data --out results/posthoc --attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075 --search results/search
```

The sensitivity analyses of Supplementary Table S2 repeat the selection with other libraries and settings.

```
python zoi_run.py search --data data --out results/s2_l4 --attrs dbh,soc,z --transforms id,sq,cube,sqrt,log,inv,tlog,p033,p067,p075,p125,p150 --runs 25 --evals 300 --delta 0.001 --repeat 5 --jobs 16
python zoi_run.py search --data data --out results/s2_l1 --attrs dbh,h,v,soc,z --transforms id,sq,sqrt,log --runs 25 --evals 300 --delta 0.001 --repeat 3 --jobs 16
python zoi_run.py search --data data --out results/s2_l2 --attrs dbh,h,v,soc,z --transforms id,sq,sqrt,log,p033,p067,p075 --runs 25 --evals 300 --delta 0.001 --repeat 3 --jobs 16
python zoi_run.py search --data data --out results/s2_d002 --attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075 --runs 25 --evals 300 --delta 0.002 --repeat 3 --jobs 16
python zoi_run.py search --data data --out results/s2_d005 --attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075 --runs 25 --evals 300 --delta 0.005 --repeat 3 --jobs 16
python zoi_run.py search --data data --out results/s2_k2 --attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075 --runs 25 --evals 300 --delta 0.001 --repeat 3 --max-terms 2 --max-coef 8 --jobs 16
python zoi_run.py search --data data --out results/s2_k3 --attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075 --runs 25 --evals 300 --delta 0.001 --repeat 3 --max-terms 3 --max-coef 12 --jobs 16
python zoi_run.py search --data data --out results/s2_k6 --attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075 --runs 25 --evals 300 --delta 0.001 --repeat 3 --max-terms 6 --max-coef 24 --jobs 16
python zoi_run.py search --data data --out results/s2_w001 --attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075 --runs 25 --evals 300 --delta 0.001 --repeat 3 --penalty 0.001 --jobs 16
python zoi_run.py search --data data --out results/s2_w005 --attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075 --runs 25 --evals 300 --delta 0.001 --repeat 3 --penalty 0.005 --jobs 16
python zoi_run.py search --data data --out results/s2_scr0 --attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075 --runs 25 --evals 300 --delta 0.001 --repeat 3 --screen 0 --jobs 16
python zoi_run.py search --data data --out results/s2_scr002 --attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075 --runs 25 --evals 300 --delta 0.001 --repeat 3 --screen 0.02 --audit 0.1 --jobs 16
python zoi_run.py search --data data --out results/s2_scr01 --attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075 --runs 25 --evals 300 --delta 0.001 --repeat 3 --screen 0.1 --audit 0.1 --jobs 16
python zoi_run.py search --data data --out results/s2_soccat --attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075 --soc-cat --runs 25 --evals 300 --delta 0.001 --repeat 3 --jobs 16
python zoi_run.py search --data data --out results/s2_m600 --attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075 --runs 25 --evals 600 --delta 0.001 --repeat 3 --jobs 16
python zoi_posthoc.py --data data --out results/posthoc_m600 --attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075 --search results/s2_m600
```

### Final rule

Table 3, the errors per plot in Table 2, the certificates of Supplementary Table S3, the measures of Supplementary Table S8 and the conflict sets of Supplementary Table S9. The full-precision coefficients are written to `explain_coefficients.csv`.

```
python zoi_run.py explain --data data --out results/s3_explain --attrs dbh,soc,z --transforms id,sq,log,pow --form "1@sp + pow(dbh)@sp"
```

Sensitivity to the separation ε in Supplementary Table S10, here for 0.01, 0.1 and 10 mm.

```
python zoi_run.py explain --data data --out results/s4_eps5 --attrs dbh,soc,z --transforms id,sq,log,pow --form "1@sp + pow(dbh)@sp" --eps 0.00001
python zoi_run.py explain --data data --out results/s4_eps4 --attrs dbh,soc,z --transforms id,sq,log,pow --form "1@sp + pow(dbh)@sp" --eps 0.0001
python zoi_run.py explain --data data --out results/s4_eps2 --attrs dbh,soc,z --transforms id,sq,log,pow --form "1@sp + pow(dbh)@sp" --eps 0.01
```

Further diagnostics in Supplementary Tables S11 to S14, the margins in Table 2 and the analysis of the plot boundary. The two mixed-integer programs stop after ten minutes each.

```
python zoi_diag.py --data data --out results/s4_diag
```

### Transfer to held-out plots and forest types

Table 4, Fig. 4 and Supplementary Tables S4, S5 and S22. The repeated transfer experiments take several hours with the free exponent and less with library L3. `zoi_repeat.py` and `zoi_blackbox_tuned.py` skip finished parts when they are restarted.

```
python zoi_repeat.py --data data --out results/s3_transfer_pow --attrs dbh,soc,z --transforms id,sq,log,pow --seeds 10 --jobs 16
python zoi_repeat.py --data data --out results/s3_transfer_l3 --attrs dbh,soc,z --transforms id,sq,sqrt,log,p033,p067,p075 --seeds 10 --jobs 16
python zoi_run.py geom --data data --out results/s3_geom --by plot --jobs 16
python zoi_run.py geom --data data --out results/s3_geom --by type --jobs 16
python zoi_blackbox.py --data data --out results/s3_blackbox --features sym --jobs 16
python zoi_blackbox_tuned.py --data data --out results/s3_blackbox_tuned --features sym --jobs 16 --compare results/s3_blackbox/blackbox_transfer_sym.csv
python zoi_transfer_summary.py --root results/s3_transfer_pow --blackbox results/s3_blackbox_tuned/tuned_transfer_sym.csv
python zoi_transfer_stats.py --data data --rule pow=results/s3_transfer_pow --rule l3=results/s3_transfer_l3 --blackbox tuned=results/s3_blackbox_tuned --blackbox default=results/s3_blackbox --geom results/s3_geom --boot 1000 --out results/s3_stats
```

The grid for gradient boosting in `zoi_blackbox_tuned.py` is the last of the three grids described in Supplementary Note S7. Every setting selected over the combined grid lies in this grid, so a single run gives the reported values.

### Semi-synthetic networks

Fig. 5 and Supplementary Tables S6, S7 and S19 to S21. The full grid takes about 18 hours. With `--split-reps`, the replicates of the slowest settings run as separate processes. The grid skips finished parts when it is restarted.

```
python zoi_synth_grid.py --data data --out results/s5 --jobs 16 --parallel 10 --split-reps
python zoi_synth_report.py --root results/s5 --out results/s5_report
```

### Computing time

Supplementary Table S18. The generated stands need no data.

```
python zoi_scale.py --out results/s5_scale --jobs 16
```

### Figures

Figures 2 and 3 need the data. Figures 4 and 5 are drawn from the results of the transfer experiments and of the semi-synthetic study. Supplementary Fig. S2 is drawn by `zoi_posthoc.py` above.

```
python zoi_figures.py --data data --out results/figures
python zoi_fig_results.py --out results/figures
```

## Results in this repository

The folder `results` contains summaries of the runs reported in the article. They contain no tree data, so they can be compared with the article without the forest networks.

- `results/rate` holds the simulation of the identification rate.
- `results/final_rule/coefficients.csv` gives the coefficients of the final rule with full precision. The term `g060(dbh)` is DBH^0.60 with DBH in centimetres, and the coefficients are in metres.
- `results/transfer_stats` holds the measures, bootstrap intervals and paired tests of the transfer experiments.
- `results/synth_report` holds the tables of the semi-synthetic study.
- `results/scale` holds the computing times on the generated stands.

## Versions

- v1.0-submitted is the code of the originally submitted article.
- v1.1 is the code of the revised article. It adds powers with a free exponent, places edges and non-edges symmetrically around the threshold 0, proves the conflict sets with exact Farkas certificates and always includes an intercept in the structure of the stable terms. It also adds the simple geometric models, the bootstrap intervals and paired tests, the further diagnostics, the extended semi-synthetic study, the measurement of the computing time and the synthetic example.

## License

The code is available under the MIT License given in `LICENSE`.
