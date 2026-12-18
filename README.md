# Disparity displacement and compensation in TSK and mixture-of-experts classifiers: fuzzy demographic parity and rule-level decomposition (FairTSK)

Code and complete per-split results for the article

> R. Imamguluyev, N. Abbasov, M. Abbasova, *Disparity displacement and compensation: when within-component fairness constraints fail in Takagi–Sugeno–Kang and mixture-of-experts classifiers* (submitted).

The model called **FairTSK** in the article is the class `ZadehNet` in the code. Versions 1.1–1.7 add the experiments of the current article: recent in-processing baselines, a grid-extension sensitivity analysis, the share and split-share penalties and mixture-of-experts controls (scripts listed below).

The repository contains:

- **ZadehNet** (FairTSK in the article), a fairness-aware first-order (and zero-order) Takagi–Sugeno–Kang classifier;
- the **fuzzy demographic parity** (FDP) penalty;
- the exact **routing / within-rule decomposition** of the parity gap (Theorem 1);
- every experiment, table and figure reported in the paper.

## Layout

```
code/
  data.py          dataset loaders, fuzzy group "young", 60/20/20 splits, encoding
  models.py        ZadehNet, DNN, adversarial debiasing, FDP penalty (Prop. 2), Theorem-1 terms
  run.py           main comparison: 13 method families x configurations, one CSV per (dataset, split)
  extra.py         threshold stability, ablation, rule-base compactness, rule audit, scaling
  analyze.py       operating-point selection, hypervolume, Friedman/Nemenyi, Wilcoxon+Holm, Nadeau-Bengio
  tables_md.py     tables of the paper (Markdown) -> results/tables_md/
  figs.py          figures of the paper -> figures/
  check_theory.py  numerical check of Prop. 2-3, Theorem 1 and Corollary 1
results/           outputs used in the paper: main_all, threshold_all, ablation_all, interp_all (one row per
                   method/configuration and split), audit_*, scaling
results/tables/    aggregated tables and statistical tests (summary.json)
figures/           figures as in the paper
data/              download instructions (raw data are not redistributed)
```

## Reproducing the results

```bash
pip install -r requirements.txt
# 1. put the raw data in data/raw/ as described in data/README.md
# 2. main comparison (CPU; about 5 h on 2 cores for everything)
for D in German Student COMPAS Default Bank Adult; do for s in 0 1 2 3 4 5 6 7 8 9; do python code/run.py $D $s; done; done
for D in Diabetes CensusKDD; do for s in 0 1 2 3 4; do python code/run.py $D $s; done; done
# 3. secondary experiments
for D in Adult Bank German; do for s in 0 1 2 3 4; do python code/extra.py threshold $D $s; done; done
for D in Adult COMPAS Bank; do for s in 0 1 2; do python code/extra.py ablation $D $s; done; done
for D in German Student COMPAS Default Bank Adult Diabetes CensusKDD; do for s in 0 1 2; do python code/extra.py interp $D $s; done; done
python code/extra.py audit Adult 0 0; python code/extra.py audit Adult 0 10; python code/extra.py audit COMPAS 0 0
python code/extra.py scaling
# 4. statistics, tables, figures
python code/analyze.py && python code/tables_md.py && python code/figs.py
python code/check_theory.py
```

`run.py` and `extra.py` write one file per (dataset, split), e.g. `results/main_Adult_3.csv`, and skip runs whose file already exists. The shipped `*_all.csv` files concatenate those per-split files; the analysis scripts read both forms. To recompute from scratch, move the `*_all.csv` files out of `results/`. Steps 4 and `check_theory.py` regenerate every table and figure from the CSV files shipped here, without retraining. They still need `data/raw/` for the dataset statistics in Table 2 and the hypervolume reference points.

Seeds 0–9 fix splits, initialisation and mini-batch order. Runs used one CPU thread each (`torch.set_num_threads(1)`). Small floating-point differences across platforms and library versions are possible.

## Experiments of the article (v1.1–v1.7)

All tables of the article and of Online Resource 1 are generated from result files by `code/tables_v3.py` and then `code/tables_v4.py` (no number is typed by hand); figures by `code/figs_v4.py`. The manuscript is assembled from `paper_v4/q*.md` and `paper_v4/s_supp.md` by `paper_v4/assemble_v4.py` and typeset with the Springer Nature LaTeX template by `paper_v4/build_latex.py TEMPLATE_DIR`.

```
code/synth.py            synthetic study with known Bayes score (Theorem 2; Section 6.4)
code/synth_gap.py        additional synthetic configurations: frozen antecedents with L up to 128, centres frozen, trainable L = 3
code/align.py            alignment of Theorem 2 / Corollary 3 with training (plain and regularised protocols)
code/cov_baselines.py    covariance and HGR penalties on age versus FDP (German, Bank)
code/interp_baselines.py fair decision tree and FairCORELS baselines
code/rev2.py, rev3.py    compact rule bases, attribution stability, rule audit, proxy removal
code/rev4.py             calibration and bootstrap variability, mixture of experts with a softmax gate
code/round5.py           score/decision correlation, HV reference sensitivity, age-axis analysis
code/round6.py           log-loss and consequent norms of first-order, rule-local and zero-order models; Oaxaca-Blinder reference weights
code/egb.py              Exponentiated Gradient with a LightGBM base learner
code/round7.py           Adult with the fuzzy group young (dataset AdultAge in data.py; run first: python code/run.py AdultAge 0 ... 9)
code/stats_revision.py, stats_round3.py, analysis_round4.py, analyze_revision.py   dataset-level statistics and their sensitivity analyses
code/check_theory2.py    numerical check of Lemma 1, Proposition 3 and Corollary 2
code/recent.py           five recent in-processing penalties on the DNN backbone: fairret l1 / KL (soft group mu), GDP, DiffDP, HSIC (Section 6.1, Table 4)
code/extend.py           pre-declared symmetric grid extension (validation only) for every family with a trade-off parameter; --old for Exp. Gradient and adversarial debiasing (Table S14)
code/recent_tables.py    tables recent.md, recent_op.md and gridext.md (Table 4, Tables S13-S14)
code/rand_fix.py         v1.3: re-evaluates Exponentiated Gradient and Threshold Optimizer as randomized classifiers
                         (expected decisions) and patches main_all.csv, main_AdultAge_*.csv, egb_*.csv (--patch);
                         the earlier derandomized rows are kept in results/derand_backup/
code/ext2_fix.py         v1.3: re-applies the pre-declared grid-extension rule to Exp. Gradient after that correction
code/round8.py           v1.3: share penalty (Section 4.4) vs total penalty on FairTSK; two mixtures of experts
                         (linear gate; MLP experts with top-2 gating) on all datasets -> results/r8_*.csv
code/r8_tables.py        v1.3: Table 10, Fig. 4, mixture-of-experts table, compensation by lambda
code/egb_table.py        per-split summary of Exp. Gradient with LightGBM (results/tables/r6_egb_perseed.csv)
code/shift_test.py       paired Nadeau-Bengio tests of the displacement across splits
code/synth_rho.py, plain_table.py   synthetic rho table; plain protocol on real data
code/r8_cmin.py          centring-free compensation C_min (Adult, Adult-young; `python code/r8_cmin.py table`)
code/round9.py           split-share penalty (routing and within-component shares penalised separately); `--split-only` trains only those models
code/r9_tables.py        Table 9, Fig. 4 and the supplementary tables on total, share and split-share penalties
code/round10.py          agreement with the unconstrained model, k-means subgroup disparity, max-share penalty, load-balancing ablation (Adult, Adult-young, COMPAS)
code/r10_tables.py       supplementary tables of round10
code/tost.py             equivalence (TOST) analysis of the gap with and without the rule-local penalty
code/synth_counts.py     run counts of the synthetic study
code/synth_bound_iv.py   lower bound of Theorem 2(iv) on the routing term in the synthetic study
code/moe_shift.py        paired tests of the routing shift for the mixtures of experts
code/round11.py          replication on Folktables ACSIncome (California 2018; sex and fuzzy young)
code/r11_tables.py       supplementary tables of the ACSIncome replication
code/round12.py          robustness: k-means partitions (8-64 cells), intersectional subgroups, thresholds, softmax temperature, rule coverage
code/r12_tables.py       supplementary tables of round12
code/round13.py          Folktables ACSIncome NY/TX and ACSEmployment CA, and a linear-gate mixture of experts on all Folktables settings
code/r13_tables.py       supplementary tables of round13
code/dec_bound.py        decision-level bound (Proposition 6) on the synthetic alignment runs
code/complete_sens.py    sensitivity of the complete/partial displacement classification
code/holm_grid.py        Holm correction of the grid comparisons and dataset-level intervals
code/fnlwgt_check.py     Adult without the sampling weight fnlwgt (robustness)
code/rev3.py noproxy3val proxy analysis with the gap-carrying rules selected on validation data
code/layout_v5.py        rearranges the wide tables (stats, recent, recent_val, share) to fit the page; run last
```

Order (after the per-split runs): `python code/rand_fix.py --patch`, `python code/ext2_fix.py`, `python code/analyze.py`, `python code/stats_revision.py`, `python code/stats_round3.py`, `python code/round5.py stats`, `python code/analyze_revision.py`, `python code/fig_synth.py`, `python code/egb_table.py`, `python code/tables_v3.py` (copy `paper_v3/tables/{stats,synthetic,audit,proxy}.md` to `paper_v4/tables/`), `python code/tables_v4.py`, `python code/recent_tables.py`, `python code/round7.py`, `python code/figs_v4.py`, `python code/r8_tables.py`, `python code/r8_cmin.py table`, `python code/r9_tables.py`, `python code/shift_test.py`, `python code/synth_rho.py`, `python code/plain_table.py`, `python code/fnlwgt_check.py table`, `python code/layout_v5.py`, `python code/tost.py`, `python code/synth_counts.py`, `python code/r10_tables.py`, `python code/moe_shift.py`, `python code/synth_bound_iv.py`, `python code/r11_tables.py`, `python code/r12_tables.py`, `python code/r13_tables.py`, `python code/dec_bound.py`, `python code/complete_sens.py`, `python code/holm_grid.py`. Per-split runs added in v1.3–v1.4: `python code/round8.py DATASET SEEDS`, `python code/round9.py --split-only DATASET SEEDS`, `python code/r8_cmin.py Adult 0 ... 9` (and AdultAge), `python code/rev2.py audit2share Adult 0`, `python code/rev3.py noproxy3val 0 ... 9`, `python code/fnlwgt_check.py 0 ... 9`; added in v1.5: `python code/round10.py DATASET 0 ... 9` for Adult, AdultAge and COMPAS, and `python code/round11.py DATASET 0 ... 9` for ACSIncome and ACSIncomeAge (data: see data/README.md); added in v1.6: `python code/round12.py DATASET 0 ... 9` for Adult, AdultAge and COMPAS, `python code/round13.py DATASET 0 ... 9` for ACSIncomeNY, ACSIncomeTX and ACSEmployment, and `python code/round13.py ACSIncome|ACSIncomeAge 0 ... 9 --moe-only`. Added in v1.7: `python code/round9.py DATASET SEEDS` (all methods, not `--split-only`) for every dataset, so that the total compensation $C_{RW}$ is stored for every model; `r9_tables.py` checks that these runs reproduce `results/r8_*.csv` and `results/r9s_*.csv` exactly and reports $C_{RW}$ instead of its lower bound $\max(C, E)$; `r10_tables.py`, `r11_tables.py` and `r13_tables.py` report $C_{RW}$ as well. Synthetic seeds: 0-6 (`python code/synth.py 0 1 2 3 4 5 6`, likewise `extra` and `nonlinear`).

Example: `python code/recent.py Adult 0 1 2 3 4 5 6 7 8 9`, then `python code/extend.py` and `python code/extend.py --old`, then `python code/recent_tables.py`; `python code/round6.py COMPAS 0 1 2 3 4 5 6 7 8 9`, `python code/egb.py Adult 0 1 2 3 4 5 6 7 8 9`, `python code/synth_gap.py nonlinear 0 1 2 3 4`.

## Using ZadehNet (FairTSK) and the decomposition on your own data

```python
import torch
from models import ZadehNet, train_torch, predict, rule_terms
m = ZadehNet(d=X_train.shape[1], L=16, Xinit=X_train[:5000])
train_torch(m, X_train, y_train, mu_train, X_val, y_val, mu_val, lam_f=10, lam_g=0.01, lam_a=1e-2, lr=1e-2)
with torch.no_grad():
    p, W, G = m(torch.as_tensor(X_test), return_parts=True)
    routing, within, *_ = rule_terms(torch.as_tensor(mu_test, dtype=torch.float32), W, G)
print('gap =', float(routing.sum() + within.sum()))   # equals the FDP gap of the scores (Theorem 1)
```

Here `mu_*` is the membership of each individual in the protected group: 0/1 for a crisp group, or a membership function such as `data.young(age)`.

## Note on AI assistance

The code was written with the assistance of an AI coding tool (Claude, Anthropic) under the author's direction and review, as stated in the article's declaration. All results were produced by running this code.

## Licence

Code: MIT (see `LICENSE`). The datasets keep their original licences and are not part of this repository.
