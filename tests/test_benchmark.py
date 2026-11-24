from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qsar_split_bench.benchmark import BenchmarkConfig, run_benchmark


def _fast_config(**kwargs) -> BenchmarkConfig:
    defaults = dict(
        smiles_col="smiles",
        target_col="logp",
        task="regression",
        test_size=0.3,
        models=["rf", "linear"],
        splitters=["random", "scaffold", "butina"],
        seeds=[0, 1],
        n_bits=256,
        n_estimators=10,
        n_jobs=1,
    )
    defaults.update(kwargs)
    return BenchmarkConfig(**defaults)


def test_regression_benchmark_runs(toy_frame):
    result = run_benchmark(toy_frame, _fast_config())
    assert result.n_valid == len(toy_frame)
    assert result.n_invalid == 0
    assert result.primary_metric == "r2"
    frame = result.metrics_frame()
    assert set(frame["splitter"]) >= {"random", "scaffold", "butina"}
    assert set(frame["model"]) == {"rf", "linear"}
    for col in ("r2", "rmse", "mae", "spearman"):
        assert col in frame.columns
    # Two random seeds × two models, plus scaffold and butina × two models.
    assert len(frame) == 2 * 2 + 2 * 2
    # Optimism gaps exist for both comparators and both models.
    comps = {(g["model"], g["compared_to"]) for g in result.optimism_gaps}
    assert ("rf", "scaffold") in comps
    assert ("rf", "butina") in comps
    for g in result.optimism_gaps:
        assert "gap" in g
        assert "gap_r2" in g


def test_classification_benchmark_runs(toy_frame):
    cfg = _fast_config(target_col="aromatic", task="classification", models=["rf", "linear"])
    result = run_benchmark(toy_frame, cfg)
    assert result.primary_metric == "roc_auc"
    frame = result.metrics_frame()
    for col in ("roc_auc", "pr_auc", "f1", "balanced_accuracy"):
        assert col in frame.columns
    # Scores must be in a valid range when finite.
    auc = frame["roc_auc"].dropna()
    assert ((auc >= 0.0) & (auc <= 1.0)).all()


def test_time_split_included_when_date_col_present(toy_frame):
    cfg = _fast_config(date_col="year", splitters=["random", "scaffold"])
    result = run_benchmark(toy_frame, cfg)
    names = {s.name for s in result.splits}
    assert "time" in names
    time_split = next(s for s in result.splits if s.name == "time")
    years = toy_frame["year"].to_numpy()
    assert years[time_split.train_idx].max() <= years[time_split.test_idx].min()


def test_invalid_smiles_and_missing_targets_are_dropped():
    frame = pd.DataFrame(
        {
            "smiles": ["CCO", "not-valid", "c1ccccc1", "CCN", "CCC", "CCCC", "c1ccncc1", None],
            "target": [1.0, 2.0, np.nan, 0.5, -1.0, 0.2, 0.8, 1.2],
        }
    )
    cfg = _fast_config(target_col="target", seeds=[0], models=["linear"], splitters=["random", "scaffold"])
    result = run_benchmark(frame, cfg)
    # Valid: CCO, CCN, CCC, CCCC, c1ccncc1  (not-valid / None / NaN target dropped)
    assert result.n_input == 8
    assert result.n_valid == 5
    assert result.n_invalid == 3


def test_benchmark_accepts_csv_path(toy_csv):
    result = run_benchmark(toy_csv, _fast_config(seeds=[0], models=["linear"]))
    assert result.n_valid > 0
    assert not result.metrics_frame().empty


def test_unknown_splitter_raises(toy_frame):
    with pytest.raises(ValueError, match="Unknown splitter"):
        run_benchmark(toy_frame, _fast_config(splitters=["random", "magic"]))


def test_summary_and_frames(toy_frame):
    result = run_benchmark(toy_frame, _fast_config(seeds=[0, 1]))
    diag = result.diagnostics_frame()
    assert "nn_tanimoto_mean" in diag.columns
    assert "scaffold_overlap_frac" in diag.columns
    gaps = result.optimism_frame()
    assert "gap" in gaps.columns
    summary = result.summary_metrics()
    assert not summary.empty
