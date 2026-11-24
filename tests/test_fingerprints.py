from __future__ import annotations

import warnings

import numpy as np
import pytest
from rdkit import Chem

from qsar_split_bench.fingerprints import (
    condensed_tanimoto_distances,
    morgan_fingerprints,
    nearest_neighbor_tanimoto,
    pairwise_tanimoto,
    smiles_to_mols,
)


def test_smiles_to_mols_preserves_order_and_invalids():
    mols = smiles_to_mols(["CCO", "not-a-smiles", "", None, "c1ccccc1"])
    assert len(mols) == 5
    assert mols[0] is not None and mols[0].GetNumAtoms() == 3
    assert mols[1] is None
    assert mols[2] is None
    assert mols[3] is None
    assert mols[4] is not None and mols[4].GetNumAtoms() == 6


def test_morgan_shape_and_dtype(smiles):
    fps = morgan_fingerprints(smiles, radius=2, n_bits=256)
    assert fps.shape == (len(smiles), 256)
    assert fps.dtype == np.uint8
    assert set(np.unique(fps)).issubset({0, 1})


def test_morgan_accepts_mols_and_smiles(smiles, mols):
    a = morgan_fingerprints(smiles, radius=2, n_bits=512)
    b = morgan_fingerprints(mols, radius=2, n_bits=512)
    np.testing.assert_array_equal(a, b)


def test_configurable_radius_and_n_bits(smiles):
    small = morgan_fingerprints(smiles, radius=1, n_bits=128)
    large = morgan_fingerprints(smiles, radius=3, n_bits=1024)
    assert small.shape == (len(smiles), 128)
    assert large.shape == (len(smiles), 1024)
    # Different radii should not be identical for this chemically mixed set.
    a = morgan_fingerprints(smiles, radius=1, n_bits=256)
    b = morgan_fingerprints(smiles, radius=3, n_bits=256)
    assert not np.array_equal(a, b)


def test_no_deprecation_warnings(smiles):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        morgan_fingerprints(smiles, radius=2, n_bits=256)


def test_invalid_smiles_are_zero_vectors():
    fps = morgan_fingerprints(["CCO", "%%%invalid%%%"], radius=2, n_bits=64)
    assert fps[0].sum() > 0
    assert fps[1].sum() == 0


def test_identical_molecules_have_tanimoto_one():
    fps = morgan_fingerprints(["c1ccccc1", "c1ccccc1", "CCO"], n_bits=2048)
    sim = pairwise_tanimoto(fps)
    assert sim.shape == (3, 3)
    np.testing.assert_allclose(np.diag(sim), [1.0, 1.0, 1.0])
    np.testing.assert_allclose(sim, sim.T)
    assert sim[0, 1] == pytest.approx(1.0)
    assert sim[0, 2] < 1.0


def test_zero_fingerprint_tanimoto_is_zero():
    fps = np.zeros((2, 16), dtype=np.uint8)
    sim = pairwise_tanimoto(fps)
    np.testing.assert_array_equal(sim, np.zeros((2, 2)))


def test_nearest_neighbor_self_is_one_and_empty_ref_is_zero():
    fps = morgan_fingerprints(["CCO", "c1ccccc1", "CCN"], n_bits=256)
    nn = nearest_neighbor_tanimoto(fps, fps)
    np.testing.assert_allclose(nn, np.ones(3))
    empty = nearest_neighbor_tanimoto(fps, fps[:0])
    np.testing.assert_array_equal(empty, np.zeros(3))


def test_nearest_neighbor_picks_the_most_similar():
    query = morgan_fingerprints(["Cc1ccccc1"], n_bits=1024)  # toluene
    refs = morgan_fingerprints(["CCO", "c1ccccc1", "CCCCCC"], n_bits=1024)
    nn = nearest_neighbor_tanimoto(query, refs)
    # Closest should be benzene, not ethanol or hexane.
    sim = pairwise_tanimoto(query, refs)[0]
    assert int(np.argmax(sim)) == 1
    assert nn[0] == pytest.approx(sim[1])
    assert nn[0] > sim[0] and nn[0] > sim[2]


def test_condensed_distance_length_and_range(smiles):
    fps = morgan_fingerprints(smiles, n_bits=256)
    n = fps.shape[0]
    dists = condensed_tanimoto_distances(fps)
    assert dists.shape == (n * (n - 1) // 2,)
    assert np.all(dists >= -1e-12) and np.all(dists <= 1.0 + 1e-12)


def test_pairwise_rejects_length_mismatch():
    a = np.ones((2, 8), dtype=np.uint8)
    b = np.ones((2, 16), dtype=np.uint8)
    with pytest.raises(ValueError, match="length mismatch"):
        pairwise_tanimoto(a, b)


def test_empty_input():
    fps = morgan_fingerprints([], n_bits=128)
    assert fps.shape == (0, 128)
    assert pairwise_tanimoto(fps).shape == (0, 0)
