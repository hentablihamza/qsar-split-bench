"""Quantitative leakage and domain-shift diagnostics for a molecular split."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from rdkit import Chem

from qsar_split_bench.fingerprints import (
    DEFAULT_N_BITS,
    DEFAULT_RADIUS,
    morgan_fingerprints,
    nearest_neighbor_tanimoto,
    smiles_to_mols,
)
from qsar_split_bench.splitters import SplitResult, murcko_scaffold_smiles


def ks_statistic(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sample Kolmogorov–Smirnov statistic (max CDF gap).

    Pure NumPy implementation, so SciPy is not required. Returns ``0.0`` if
    either sample is empty.
    """
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return 0.0
    a.sort()
    b.sort()
    values = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, values, side="right") / a.size
    cdf_b = np.searchsorted(b, values, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


@dataclass
class SplitDiagnostics:
    """Leakage / shift summary for one train/test split."""

    split_name: str
    n_train: int
    n_test: int
    nn_tanimoto: np.ndarray
    nn_tanimoto_mean: float
    nn_tanimoto_median: float
    frac_nn_ge_07: float
    frac_nn_ge_085: float
    scaffold_overlap_frac: float
    scaffold_mol_overlap_frac: float
    n_train_scaffolds: int
    n_test_scaffolds: int
    n_overlapping_scaffolds: int
    train_target_mean: float | None
    train_target_std: float | None
    test_target_mean: float | None
    test_target_std: float | None
    ks_statistic: float | None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_vector: bool = False) -> dict[str, Any]:
        payload = {
            "split_name": self.split_name,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "nn_tanimoto_mean": self.nn_tanimoto_mean,
            "nn_tanimoto_median": self.nn_tanimoto_median,
            "frac_nn_ge_07": self.frac_nn_ge_07,
            "frac_nn_ge_085": self.frac_nn_ge_085,
            "scaffold_overlap_frac": self.scaffold_overlap_frac,
            "scaffold_mol_overlap_frac": self.scaffold_mol_overlap_frac,
            "n_train_scaffolds": self.n_train_scaffolds,
            "n_test_scaffolds": self.n_test_scaffolds,
            "n_overlapping_scaffolds": self.n_overlapping_scaffolds,
            "train_target_mean": self.train_target_mean,
            "train_target_std": self.train_target_std,
            "test_target_mean": self.test_target_mean,
            "test_target_std": self.test_target_std,
            "ks_statistic": self.ks_statistic,
            "metadata": self.metadata,
        }
        if include_vector:
            payload["nn_tanimoto"] = [float(v) for v in self.nn_tanimoto]
        return payload


def _as_mols(molecules: Sequence[Chem.Mol | None] | Sequence[str]) -> list[Chem.Mol | None]:
    if all(m is None or isinstance(m, Chem.Mol) for m in molecules):
        return list(molecules)  # type: ignore[arg-type]
    return smiles_to_mols(molecules)  # type: ignore[arg-type]


def diagnose_split(
    split: SplitResult,
    molecules: Sequence[Chem.Mol | None] | Sequence[str],
    *,
    y: Sequence[float] | np.ndarray | None = None,
    fingerprints: np.ndarray | None = None,
    radius: int = DEFAULT_RADIUS,
    n_bits: int = DEFAULT_N_BITS,
    generic_scaffolds: bool = False,
) -> SplitDiagnostics:
    """Compute nearest-neighbor, scaffold-overlap, and target-shift diagnostics.

    * ``nn_tanimoto_*`` — for every test molecule, the maximum Morgan Tanimoto
      similarity to any training molecule (the usual analogue-leakage probe).
    * ``frac_nn_ge_07`` / ``frac_nn_ge_085`` — fraction of the test set whose
      nearest training neighbour is at least that similar.
    * ``scaffold_overlap_frac`` — fraction of *unique* test Bemis–Murcko
      scaffolds that also appear in train (0 by construction for
      ``scaffold_split``).
    * ``scaffold_mol_overlap_frac`` — fraction of *test molecules* whose
      scaffold appears in train.
    * Target mean/std on each side plus a two-sample KS statistic.
    """
    mols = _as_mols(molecules)
    fps = (
        fingerprints
        if fingerprints is not None
        else morgan_fingerprints(mols, radius=radius, n_bits=n_bits)
    )
    train_idx = np.asarray(split.train_idx, dtype=int)
    test_idx = np.asarray(split.test_idx, dtype=int)
    nn = nearest_neighbor_tanimoto(fps[test_idx], fps[train_idx])

    train_scaffolds = [murcko_scaffold_smiles(mols[i], generic=generic_scaffolds) for i in train_idx]
    test_scaffolds = [murcko_scaffold_smiles(mols[i], generic=generic_scaffolds) for i in test_idx]
    train_set = set(train_scaffolds)
    test_set = set(test_scaffolds)
    overlap = train_set & test_set
    n_test_scaffolds = len(test_set)
    n_overlap = len(overlap)
    scaffold_overlap_frac = (n_overlap / n_test_scaffolds) if n_test_scaffolds else 0.0
    mol_overlap = sum(1 for s in test_scaffolds if s in train_set)
    scaffold_mol_overlap_frac = (mol_overlap / len(test_scaffolds)) if test_scaffolds else 0.0

    train_mean = train_std = test_mean = test_std = ks = None
    if y is not None:
        y_arr = np.asarray(y, dtype=np.float64)
        y_train = y_arr[train_idx]
        y_test = y_arr[test_idx]
        y_train_f = y_train[np.isfinite(y_train)]
        y_test_f = y_test[np.isfinite(y_test)]
        if y_train_f.size:
            train_mean = float(y_train_f.mean())
            train_std = float(y_train_f.std(ddof=1)) if y_train_f.size > 1 else 0.0
        if y_test_f.size:
            test_mean = float(y_test_f.mean())
            test_std = float(y_test_f.std(ddof=1)) if y_test_f.size > 1 else 0.0
        ks = ks_statistic(y_train_f, y_test_f)

    nn = np.asarray(nn, dtype=np.float64)
    return SplitDiagnostics(
        split_name=split.name,
        n_train=int(train_idx.size),
        n_test=int(test_idx.size),
        nn_tanimoto=nn,
        nn_tanimoto_mean=float(nn.mean()) if nn.size else 0.0,
        nn_tanimoto_median=float(np.median(nn)) if nn.size else 0.0,
        frac_nn_ge_07=float(np.mean(nn >= 0.7)) if nn.size else 0.0,
        frac_nn_ge_085=float(np.mean(nn >= 0.85)) if nn.size else 0.0,
        scaffold_overlap_frac=float(scaffold_overlap_frac),
        scaffold_mol_overlap_frac=float(scaffold_mol_overlap_frac),
        n_train_scaffolds=len(train_set),
        n_test_scaffolds=n_test_scaffolds,
        n_overlapping_scaffolds=n_overlap,
        train_target_mean=train_mean,
        train_target_std=train_std,
        test_target_mean=test_mean,
        test_target_std=test_std,
        ks_statistic=ks,
        metadata={
            "seed": split.metadata.get("seed"),
            "radius": radius,
            "n_bits": n_bits,
        },
    )
