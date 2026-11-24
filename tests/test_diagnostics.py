from __future__ import annotations

import numpy as np
import pytest

from qsar_split_bench.diagnostics import diagnose_split, ks_statistic
from qsar_split_bench.fingerprints import morgan_fingerprints, nearest_neighbor_tanimoto
from qsar_split_bench.splitters import random_split, scaffold_split, SplitResult


def test_ks_statistic_identical_is_zero():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    assert ks_statistic(x, x) == pytest.approx(0.0)


def test_ks_statistic_shifted_distributions():
    rng = np.random.default_rng(1)
    x = rng.normal(loc=0.0, size=400)
    y = rng.normal(loc=3.0, size=400)
    # Clearly different; KS should be large (theoretical max is 1).
    assert ks_statistic(x, y) > 0.5
    assert ks_statistic(x, y) == ks_statistic(y, x)


def test_ks_handles_empty():
    assert ks_statistic(np.array([]), np.array([1.0])) == 0.0


def test_scaffold_split_has_zero_scaffold_overlap(mols, logp):
    split = scaffold_split(mols, test_size=0.3)
    diag = diagnose_split(split, mols, y=logp, n_bits=256)
    assert diag.scaffold_overlap_frac == 0.0
    assert diag.scaffold_mol_overlap_frac == 0.0
    assert diag.n_overlapping_scaffolds == 0
    assert diag.n_test == split.n_test
    assert diag.nn_tanimoto.shape == (split.n_test,)


def test_random_split_typically_has_scaffold_overlap(mols, logp):
    # With several repeated scaffolds and a 40% test set, a random split
    # almost always leaks at least one scaffold. Try a few seeds.
    overlaps = []
    for seed in range(10):
        split = random_split(n_samples=len(mols), test_size=0.4, seed=seed)
        diag = diagnose_split(split, mols, y=logp, n_bits=256)
        overlaps.append(diag.scaffold_overlap_frac)
    assert max(overlaps) > 0.0


def test_nn_tanimoto_matches_direct_computation(mols, logp):
    split = random_split(n_samples=len(mols), test_size=0.3, seed=0)
    fps = morgan_fingerprints(mols, n_bits=256)
    diag = diagnose_split(split, mols, y=logp, fingerprints=fps, n_bits=256)
    expected = nearest_neighbor_tanimoto(fps[split.test_idx], fps[split.train_idx])
    np.testing.assert_allclose(diag.nn_tanimoto, expected)
    assert diag.nn_tanimoto_mean == pytest.approx(float(expected.mean()))
    assert diag.nn_tanimoto_median == pytest.approx(float(np.median(expected)))
    assert diag.frac_nn_ge_07 == pytest.approx(float(np.mean(expected >= 0.7)))
    assert diag.frac_nn_ge_085 == pytest.approx(float(np.mean(expected >= 0.85)))


def test_target_shift_fields(mols, logp):
    split = random_split(n_samples=len(mols), test_size=0.3, seed=0)
    diag = diagnose_split(split, mols, y=logp, n_bits=256)
    y = np.asarray(logp)
    assert diag.train_target_mean == pytest.approx(float(y[split.train_idx].mean()))
    assert diag.test_target_mean == pytest.approx(float(y[split.test_idx].mean()))
    assert diag.ks_statistic is not None and 0.0 <= diag.ks_statistic <= 1.0


def test_diagnostics_to_dict_optional_vector(mols, logp):
    split = scaffold_split(mols, test_size=0.3)
    diag = diagnose_split(split, mols, y=logp, n_bits=256)
    compact = diag.to_dict(include_vector=False)
    assert "nn_tanimoto" not in compact
    full = diag.to_dict(include_vector=True)
    assert len(full["nn_tanimoto"]) == split.n_test
