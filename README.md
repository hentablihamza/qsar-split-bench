# qsar-split-bench

**Benchmark random, scaffold, Butina cluster, and time splits side by side to detect data leakage in QSAR and ML drug discovery.**

[![CI](https://github.com/hentablihamza/qsar-split-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/hentablihamza/qsar-split-bench/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org)

A random 80/20 split is the default in too many QSAR papers, and it is often the most optimistic one. Close analogues of test compounds leak into the training set, test-set scaffolds are not actually unseen, and reported R² or ROC-AUC overstates how the model will do on a new chemotype. `qsar-split-bench` runs the same fingerprints and the same models across **random**, **Bemis–Murcko scaffold**, **Taylor–Butina cluster**, and (when a date column is available) **chronological time** splits, then reports the **optimism gap** together with test-to-train nearest-neighbour Tanimoto similarity and scaffold overlap.

It is aimed at drug-discovery researchers and Ph.D. students who want a careful, citable evaluation protocol rather than a leaderboard score from a leaked test set.

## Why the choice of split matters

- Random splits put lookalike molecules on both sides of the train/test cut. A model can appear accurate by memorizing a series rather than learning a general SAR (see Wu et al., *Chem. Sci.* 2018, MoleculeNet).
- Bemis–Murcko scaffold splits keep every scaffold entirely in train or entirely in test, which is a stricter check of performance on unseen chemotypes (Bemis & Murcko, *J. Med. Chem.* 1996).
- Taylor–Butina clustering on Tanimoto distance keeps an entire analogue series together (Butina, *J. Chem. Inf. Comput. Sci.* 1999).
- Time splits ask a model to predict later measurements from earlier ones, closer to a real prospective screen (Sheridan, *J. Chem. Inf. Model.* 2013).

If the random-split score is much higher than the scaffold or cluster score, the random number is the one to distrust.

## What you get

| Output | What it tells you |
| --- | --- |
| Performance table | R², RMSE, MAE, and Spearman ρ (regression) or ROC-AUC, PR-AUC, F1, and balanced accuracy (classification), for each splitter and model |
| Optimism gap | Random-split performance minus scaffold / Butina / time-split performance (a positive gap means the random split looked better) |
| NN Tanimoto diagnostics | Mean and median test-to-train nearest-neighbour Morgan similarity, plus the fraction of test molecules at ≥ 0.70 and ≥ 0.85 |
| Scaffold overlap | Fraction of unique test Bemis–Murcko scaffolds that also appear in train (0 by construction for a scaffold split) |
| Target shift | Train/test mean and standard deviation, plus a two-sample Kolmogorov–Smirnov statistic |
| Comparison figure | Side-by-side bars of model performance and violin plots of analogue leakage |

Default models are a random forest and a linear model (Ridge or logistic regression) on 2048-bit Morgan fingerprints (radius 2, ECFP4-like). Histogram gradient boosting is optional (`hgb`).

## Installation

**From GitHub (recommended):**

```bash
pip install git+https://github.com/hentablihamza/qsar-split-bench.git
```

**For development:**

```bash
git clone https://github.com/hentablihamza/qsar-split-bench.git
cd qsar-split-bench
pip install -e ".[dev]"
```

**With conda:**

```bash
conda env create -f environment.yml
conda activate qsar-split-bench
```

Requires Python 3.10+ and a working RDKit installation (`rdkit` on PyPI or `conda-forge`).

## Quick start

### Command line

```bash
qsar-split-bench examples/esol_delaney.csv \
    --smiles-col smiles \
    --target-col logS \
    --task regression \
    --out-dir results/
```

This writes `results/split_comparison.png`, `results/report.md`, and `results/report.json`. `qsar-split-bench --help` lists all options (models, splitters, seeds, fingerprint settings, a date column for a time split, and more).

### Python API

```python
from qsar_split_bench import BenchmarkConfig, run_benchmark, plot_split_comparison, write_report

result = run_benchmark(
    "examples/esol_delaney.csv",
    config=BenchmarkConfig(
        smiles_col="smiles",
        target_col="logS",
        task="regression",
        splitters=["random", "scaffold", "butina"],
        models=["rf", "linear"],
        seeds=[0, 1, 2],
    ),
)

print(result.metrics_frame())
print(result.diagnostics_frame())
print(result.optimism_frame())

plot_split_comparison(result, "results/split_comparison.png")
write_report(result, markdown_path="results/report.md", json_path="results/report.json")
```

A beginner-friendly walkthrough is in [`examples/quickstart.ipynb`](examples/quickstart.ipynb).

## Example: Delaney ESOL aqueous solubility

The bundled file [`examples/esol_delaney.csv`](examples/esol_delaney.csv) is the 1,128-compound Delaney ESOL set (Delaney, *J. Chem. Inf. Comput. Sci.* 2004, 44, 1000–1005), taken from the DeepChem / MoleculeNet distribution. Column `logS` is the experimental aqueous solubility as log10(mol/L). Values were not altered; see [`examples/DATA.md`](examples/DATA.md) for the exact source URL and column mapping. The set has no date column, so the example run uses random, scaffold, and Butina-cluster splits.

Running the command above (Morgan radius 2, 2048 bits, Random Forest and Ridge, three random seeds, Butina distance cutoff 0.4) produces:

![Split comparison on Delaney ESOL: random splits post higher R² and higher test-to-train nearest-neighbour Tanimoto similarity than scaffold or Butina splits](docs/split_comparison.png)

**Predictive performance** (random-split scores are mean ± standard deviation across seeds 0, 1, and 2):

| Split | Model | N train | N test | R² | RMSE | MAE | Spearman ρ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | rf | 902 | 226 | 0.669 ± 0.031 | 1.234 ± 0.064 | 0.934 ± 0.048 | 0.817 ± 0.025 |
| Random | linear | 902 | 226 | 0.645 ± 0.034 | 1.278 ± 0.054 | 0.953 ± 0.013 | 0.796 ± 0.018 |
| Bemis–Murcko scaffold | rf | 902 | 226 | 0.532 | 1.683 | 1.263 | 0.821 |
| Bemis–Murcko scaffold | linear | 902 | 226 | 0.538 | 1.672 | 1.178 | 0.739 |
| Butina cluster | rf | 902 | 226 | 0.586 | 1.282 | 0.975 | 0.793 |
| Butina cluster | linear | 902 | 226 | 0.456 | 1.468 | 1.106 | 0.727 |

**Leakage diagnostics:**

| Split | NN Tanimoto mean | NN Tanimoto median | % NN ≥ 0.70 | % NN ≥ 0.85 | Scaffold overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 0.566 ± 0.012 | 0.553 ± 0.013 | 21.1% | 7.7% | 26.5% |
| Bemis–Murcko scaffold | 0.451 | 0.429 | 11.1% | 2.7% | 0.0% |
| Butina cluster | 0.439 | 0.457 | 1.8% | 0.0% | 23.2% |

**Takeaway.** A random split overestimated Random Forest R² by **0.137** relative to the scaffold split (0.669 vs 0.532) and by **0.083** relative to the Butina cluster split (0.669 vs 0.586). Under a random split, the median test molecule had a nearest training neighbour at Tanimoto 0.55, and 21% of test molecules had a neighbour at ≥ 0.70. The scaffold split brings the scaffold overlap down to zero, and the cluster split leaves only 1.8% of test molecules with a ≥ 0.70 neighbour. If your paper reports only a random-split R² on a set like this, that is the kind of optimistic bias to look for.

## Splitters, in brief

**Random.** `sklearn.model_selection.train_test_split` with a fixed seed. Classification runs are stratified when every class has at least two members. Several seeds are averaged so the optimism gap is not an accident of one draw.

**Scaffold.** Molecules are grouped by Bemis–Murcko scaffold SMILES (`rdkit.Chem.Scaffolds.MurckoScaffold`). Acyclic molecules, which would otherwise share an empty scaffold, are each treated as their own group. Groups are assigned largest-first so that a scaffold never appears on both sides of the split. Optional `--generic-scaffolds` strips atom types before grouping.

**Butina cluster.** Taylor–Butina clustering on Morgan Tanimoto *distance* (default cutoff 0.4, i.e. compounds with Tanimoto ≥ 0.6 are clustered together). Entire clusters stay in train or in test, so a close analogue series cannot leak across the cut.

**Time.** When you pass `--date-col` (a date, timestamp, or year), earlier measurements form the training set and the most recent fraction is held out. Tied dates at the cutoff stay in train so that every training date is ≤ every test date.

All four splitters are deterministic for a given configuration.

## Project layout

```
qsar-split-bench/
├── src/qsar_split_bench/
│   ├── fingerprints.py   # Morgan fingerprints and Tanimoto similarity
│   ├── splitters.py      # random, scaffold, Butina, and time splits
│   ├── diagnostics.py    # NN Tanimoto, scaffold overlap, target-shift KS
│   ├── benchmark.py      # models, optimism gap
│   ├── plotting.py       # two-panel comparison figure
│   ├── report.py         # Markdown + JSON
│   └── cli.py            # qsar-split-bench command
├── examples/
│   ├── esol_delaney.csv  # Delaney ESOL (1,128 compounds)
│   ├── DATA.md           # dataset provenance
│   └── quickstart.ipynb
├── docs/split_comparison.png
└── tests/
```

## Citing this software

If `qsar-split-bench` is useful in your work, please cite this repository (see `CITATION.cff`) and the original methods and dataset papers:

1. Delaney, J. S. ESOL: Estimating Aqueous Solubility Directly from Molecular Structure. *J. Chem. Inf. Comput. Sci.* **2004**, *44*, 1000–1005. https://doi.org/10.1021/ci034243x
2. Bemis, G. W.; Murcko, M. A. The Properties of Known Drugs. 1. Molecular Frameworks. *J. Med. Chem.* **1996**, *39*, 2887–2893. https://doi.org/10.1021/jm9602928
3. Butina, D. Unsupervised Data Base Clustering Based on Daylight’s Fingerprint and Tanimoto Similarity. *J. Chem. Inf. Comput. Sci.* **1999**, *39*, 747–750. https://doi.org/10.1021/ci9803381
4. Sheridan, R. P. Time-Split Cross-Validation as a Method for Estimating the Goodness of Prospective Prediction. *J. Chem. Inf. Model.* **2013**, *53*, 783–790. https://doi.org/10.1021/ci400084k
5. Wu, Z. et al. MoleculeNet: A Benchmark for Molecular Machine Learning. *Chem. Sci.* **2018**, *9*, 513–530. https://doi.org/10.1039/C7SC02664A
