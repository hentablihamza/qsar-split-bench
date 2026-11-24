"""Deterministic molecular train/test splitters for QSAR evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from sklearn.model_selection import train_test_split

from qsar_split_bench.fingerprints import (
    DEFAULT_N_BITS,
    DEFAULT_RADIUS,
    condensed_tanimoto_distances,
    morgan_fingerprints,
    smiles_to_mols,
)

TaskType = Literal["regression", "classification"]


@dataclass
class SplitResult:
    """A single train/test partition.

    Attributes
    ----------
    name
        Split strategy name (``random``, ``scaffold``, ``butina``, ``time``).
    train_idx
        Sorted integer indices into the original (valid) molecule array.
    test_idx
        Sorted integer indices into the original (valid) molecule array.
    metadata
        Extra information (seed, scaffold counts, cluster counts, cutoffs, …).
    """

    name: str
    train_idx: np.ndarray
    test_idx: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.train_idx = np.asarray(self.train_idx, dtype=int)
        self.test_idx = np.asarray(self.test_idx, dtype=int)

    @property
    def n_train(self) -> int:
        return int(self.train_idx.size)

    @property
    def n_test(self) -> int:
        return int(self.test_idx.size)


def murcko_scaffold_smiles(
    mol: Chem.Mol | None,
    *,
    generic: bool = False,
) -> str:
    """Return a Bemis–Murcko scaffold SMILES, or a unique acyclic token.

    Ring-containing molecules use :func:`MurckoScaffold.GetScaffoldForMol`
    (optionally :func:`MurckoScaffold.MakeScaffoldGeneric`). Molecules with no
    ring system would otherwise all share an empty scaffold and be forced into
    the same split group; they are instead keyed as ``acyclic:<canonical SMILES>``
    so each acyclic structure is its own group.
    """
    if mol is None:
        return ""
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        if generic and scaffold is not None and scaffold.GetNumAtoms() > 0:
            scaffold = MurckoScaffold.MakeScaffoldGeneric(scaffold)
    except Exception:
        return "error:" + (Chem.MolToSmiles(mol) or "")
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return "acyclic:" + (Chem.MolToSmiles(mol) or "")
    return Chem.MolToSmiles(scaffold) or ("acyclic:" + (Chem.MolToSmiles(mol) or ""))


def _as_index_array(n: int, indices: Sequence[int] | np.ndarray | None = None) -> np.ndarray:
    if indices is None:
        return np.arange(n, dtype=int)
    return np.asarray(indices, dtype=int)


def _validate_test_size(test_size: float) -> float:
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")
    return float(test_size)


def _greedy_group_split(
    groups: dict[str, list[int]],
    *,
    test_size: float,
    n_total: int,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Assign whole groups to train or test without splitting a group.

    Groups are considered in descending size, then by key, for determinism.
    The largest groups fill the training set first until the train cutoff is
    reached; remaining groups go to the test set. A group that would overflow
    the train cutoff is never split — it is placed in test.
    """
    test_size = _validate_test_size(test_size)
    train_cutoff = int(np.floor((1.0 - test_size) * n_total))
    # Guarantee at least one train and one test slot when n_total >= 2.
    train_cutoff = min(max(train_cutoff, 1), n_total - 1)

    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    train: list[int] = []
    test: list[int] = []
    train_keys: list[str] = []
    test_keys: list[str] = []
    for key, members in ordered:
        members_sorted = sorted(members)
        if len(train) + len(members_sorted) <= train_cutoff:
            train.extend(members_sorted)
            train_keys.append(key)
        else:
            test.extend(members_sorted)
            test_keys.append(key)

    # If greedy placement left one side empty (e.g. a single giant group),
    # fall back to moving the smallest opposite group so both sides are non-empty
    # only when that would not break the "whole group" contract — i.e. we never
    # split a group. If every molecule shares one group, the test set may end
    # up containing that whole group; callers should inspect metadata.
    if not test and train:
        # Move the smallest train group to test.
        smallest_key = min(train_keys, key=lambda k: (len(groups[k]), k))
        move = set(groups[smallest_key])
        train = [i for i in train if i not in move]
        test = sorted(move)
        train_keys = [k for k in train_keys if k != smallest_key]
        test_keys = [smallest_key]
    if not train and test:
        smallest_key = min(test_keys, key=lambda k: (len(groups[k]), k))
        move = set(groups[smallest_key])
        test = [i for i in test if i not in move]
        train = sorted(move)
        test_keys = [k for k in test_keys if k != smallest_key]
        train_keys = [smallest_key]

    return np.array(sorted(train), dtype=int), np.array(sorted(test), dtype=int), train_keys, test_keys


def random_split(
    n_samples: int | None = None,
    *,
    y: Sequence[Any] | np.ndarray | None = None,
    test_size: float = 0.2,
    seed: int = 0,
    task: TaskType = "regression",
    indices: Sequence[int] | np.ndarray | None = None,
) -> SplitResult:
    """Random train/test split, optionally stratified for classification.

    Deterministic for a given ``seed``. ``indices`` selects a subset of rows
    (e.g. after dropping invalid SMILES) and is the coordinate system of the
    returned index arrays.
    """
    test_size = _validate_test_size(test_size)
    if indices is not None:
        idx = _as_index_array(len(indices), indices)
    elif n_samples is not None:
        idx = np.arange(int(n_samples), dtype=int)
    elif y is not None:
        idx = np.arange(len(y), dtype=int)
    else:
        raise ValueError("Provide n_samples, y, or indices")

    n = idx.size
    if n < 2:
        raise ValueError("Need at least 2 samples to split")

    stratify = None
    if task == "classification":
        if y is None:
            raise ValueError("classification random_split requires y for stratification")
        y_arr = np.asarray(y)
        if y_arr.shape[0] != n:
            # y may be aligned to a larger parent array; take the given indices.
            if indices is not None and y_arr.shape[0] > n:
                y_use = y_arr[idx]
            else:
                raise ValueError("y length does not match the number of samples")
        else:
            y_use = y_arr
        # Stratify only when every class has at least 2 members.
        _, counts = np.unique(y_use, return_counts=True)
        if counts.size >= 2 and counts.min() >= 2:
            stratify = y_use
    else:
        y_use = np.zeros(n) if y is None else np.asarray(y)
        if y_use.shape[0] != n and indices is not None and y_use.shape[0] > n:
            y_use = y_use[idx]

    train_pos, test_pos = train_test_split(
        np.arange(n),
        test_size=test_size,
        random_state=int(seed),
        shuffle=True,
        stratify=stratify,
    )
    train_idx = np.sort(idx[np.asarray(train_pos, dtype=int)])
    test_idx = np.sort(idx[np.asarray(test_pos, dtype=int)])
    return SplitResult(
        name="random",
        train_idx=train_idx,
        test_idx=test_idx,
        metadata={
            "seed": int(seed),
            "test_size": test_size,
            "stratified": stratify is not None,
            "task": task,
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
        },
    )


def scaffold_split(
    molecules: Sequence[Chem.Mol | None] | Sequence[str],
    *,
    test_size: float = 0.2,
    generic: bool = False,
    indices: Sequence[int] | np.ndarray | None = None,
) -> SplitResult:
    """Bemis–Murcko scaffold split: no scaffold is shared by train and test.

    Groups molecules by Murcko scaffold SMILES, then greedily assigns whole
    groups (largest first) so that a scaffold never appears on both sides of
    the split. The assignment is deterministic (no RNG).
    """
    test_size = _validate_test_size(test_size)
    if all(m is None or isinstance(m, Chem.Mol) for m in molecules):
        mols = list(molecules)  # type: ignore[arg-type]
    else:
        mols = smiles_to_mols(molecules)  # type: ignore[arg-type]

    idx = _as_index_array(len(mols), indices)
    if len(idx) < 2:
        raise ValueError("Need at least 2 samples to split")

    groups: dict[str, list[int]] = {}
    for i in idx:
        key = murcko_scaffold_smiles(mols[int(i)], generic=generic)
        groups.setdefault(key, []).append(int(i))

    train_idx, test_idx, train_keys, test_keys = _greedy_group_split(
        groups, test_size=test_size, n_total=len(idx)
    )
    overlap = set(train_keys) & set(test_keys)
    if overlap:
        raise RuntimeError(f"scaffold leakage in assignment: {sorted(overlap)[:5]}")

    return SplitResult(
        name="scaffold",
        train_idx=train_idx,
        test_idx=test_idx,
        metadata={
            "test_size": test_size,
            "generic": generic,
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "n_scaffolds": len(groups),
            "n_train_scaffolds": len(train_keys),
            "n_test_scaffolds": len(test_keys),
            "train_frac": float(train_idx.size) / float(len(idx)),
        },
    )


def butina_cluster_split(
    molecules: Sequence[Chem.Mol | None] | Sequence[str],
    *,
    test_size: float = 0.2,
    cutoff: float = 0.4,
    radius: int = DEFAULT_RADIUS,
    n_bits: int = DEFAULT_N_BITS,
    fingerprints: np.ndarray | None = None,
    indices: Sequence[int] | np.ndarray | None = None,
) -> SplitResult:
    """Taylor–Butina cluster split on Tanimoto distance.

    Compounds in the same Butina cluster (default cutoff 0.4, i.e. Tanimoto
    ≥ 0.6) stay together in either train or test, so a close analogue series
    cannot leak across the split. Assignment is deterministic.
    """
    test_size = _validate_test_size(test_size)
    if 0.0 >= cutoff or cutoff >= 1.0:
        # Allow 0 and values up to 1? Distance cutoff 0 means only identical
        # fingerprints cluster; cutoff must be in [0, 1].
        if cutoff < 0.0 or cutoff > 1.0:
            raise ValueError(f"Butina cutoff must be in [0, 1], got {cutoff}")

    if fingerprints is None:
        fps_all = morgan_fingerprints(molecules, radius=radius, n_bits=n_bits)
    else:
        fps_all = np.asarray(fingerprints)

    n_all = fps_all.shape[0]
    idx = _as_index_array(n_all, indices)
    if len(idx) < 2:
        raise ValueError("Need at least 2 samples to split")
    fps = fps_all[idx]

    dists = condensed_tanimoto_distances(fps)
    clusters = Butina.ClusterData(
        dists.tolist(),
        len(idx),
        float(cutoff),
        isDistData=True,
        reordering=True,
    )

    groups: dict[str, list[int]] = {}
    cluster_of: dict[int, int] = {}
    for c_id, members_local in enumerate(clusters):
        key = f"cluster_{c_id:05d}"
        groups[key] = [int(idx[int(local)]) for local in members_local]
        for local in members_local:
            cluster_of[int(idx[int(local)])] = c_id

    # Singleton molecules not returned by ClusterData shouldn't happen, but
    # guard anyway so every index is assigned.
    assigned = {i for members in groups.values() for i in members}
    next_id = len(groups)
    for i in idx:
        if int(i) not in assigned:
            key = f"cluster_{next_id:05d}"
            groups[key] = [int(i)]
            next_id += 1

    train_idx, test_idx, train_keys, test_keys = _greedy_group_split(
        groups, test_size=test_size, n_total=len(idx)
    )
    overlap = set(train_keys) & set(test_keys)
    if overlap:
        raise RuntimeError(f"cluster leakage in assignment: {sorted(overlap)[:5]}")

    return SplitResult(
        name="butina",
        train_idx=train_idx,
        test_idx=test_idx,
        metadata={
            "test_size": test_size,
            "cutoff": float(cutoff),
            "radius": int(radius),
            "n_bits": int(n_bits),
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "n_clusters": len(groups),
            "n_train_clusters": len(train_keys),
            "n_test_clusters": len(test_keys),
            "train_frac": float(train_idx.size) / float(len(idx)),
        },
    )


def time_split(
    dates: Sequence[Any] | np.ndarray | pd.Series,
    *,
    test_size: float = 0.2,
    indices: Sequence[int] | np.ndarray | None = None,
) -> SplitResult:
    """Chronological split on a date or year column.

    Rows are ordered by parsed datetime (or numeric year). The earliest
    ``1 - test_size`` fraction forms the training set; the most recent fraction
    is held out as the test set. Ties at the cutoff stay in train so that
    every training date is ≤ every test date. Rows with unparseable dates are
    dropped and listed in ``metadata["dropped_idx"]``.
    """
    test_size = _validate_test_size(test_size)
    values = pd.Series(dates)
    n_all = len(values)
    idx_all = _as_index_array(n_all, indices)
    subset = values.iloc[idx_all] if indices is not None else values

    parsed = _parse_dates(subset)

    valid_mask = parsed.notna().to_numpy()
    if valid_mask.sum() < 2:
        raise ValueError("time_split requires at least 2 rows with parseable dates")

    valid_idx = idx_all[valid_mask]
    valid_dates = pd.Series(parsed.to_numpy()[valid_mask], index=np.arange(valid_idx.size))
    order = np.argsort(valid_dates.to_numpy(), kind="mergesort")  # stable
    ordered_idx = valid_idx[order]
    ordered_dates = valid_dates.to_numpy()[order]

    n = ordered_idx.size
    train_cutoff = int(np.floor((1.0 - test_size) * n))
    train_cutoff = min(max(train_cutoff, 1), n - 1)

    # Keep tied timestamps that sit on the cutoff in train so that
    # max(train dates) <= min(test dates).
    cutoff_date = ordered_dates[train_cutoff - 1]
    train_mask = ordered_dates <= cutoff_date
    # If that would swallow the whole set (all dates identical), fall back to
    # a hard positional cut, and record the tie in metadata.
    tied_all = bool(ordered_dates[0] == ordered_dates[-1])
    if tied_all or int(train_mask.sum()) == n:
        train_local = ordered_idx[:train_cutoff]
        test_local = ordered_idx[train_cutoff:]
        chronological = not tied_all
    else:
        train_local = ordered_idx[train_mask]
        test_local = ordered_idx[~train_mask]
        chronological = True

    dropped = idx_all[~valid_mask]
    train_idx = np.asarray(train_local, dtype=int)
    test_idx = np.asarray(test_local, dtype=int)
    # Map original indices back to ordered_dates for metadata.
    date_by_idx = {int(i): d for i, d in zip(ordered_idx, ordered_dates)}
    train_dates = [date_by_idx[int(i)] for i in train_idx]
    test_dates = [date_by_idx[int(i)] for i in test_idx]
    return SplitResult(
        name="time",
        train_idx=np.sort(train_idx),
        test_idx=np.sort(test_idx),
        metadata={
            "test_size": test_size,
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "n_dropped_unparseable": int(dropped.size),
            "dropped_idx": [int(i) for i in dropped],
            "train_date_min": _iso(min(train_dates) if train_dates else None),
            "train_date_max": _iso(max(train_dates) if train_dates else None),
            "test_date_min": _iso(min(test_dates) if test_dates else None),
            "test_date_max": _iso(max(test_dates) if test_dates else None),
            "all_dates_tied": tied_all,
            "chronological": chronological,
        },
    )



def _parse_dates(subset: pd.Series) -> pd.Series:
    """Parse a date/year column, preferring numeric years when appropriate."""
    numeric = pd.to_numeric(subset, errors="coerce")
    looks_like_year = (
        numeric.notna().any()
        and numeric.notna().mean() >= 0.8
        and bool(numeric.dropna().between(1000, 3000).all())
    )
    if looks_like_year:
        years = numeric.round().astype("Int64").astype(str)
        return pd.to_datetime(years + "-01-01", errors="coerce")
    return pd.to_datetime(subset, errors="coerce", utc=False)


def _iso(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        return None
    # Years parsed as YYYY-01-01 are still valid timestamps.
    return ts.isoformat()
