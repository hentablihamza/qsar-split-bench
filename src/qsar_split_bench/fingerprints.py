"""Morgan fingerprints and fast Tanimoto similarity for QSAR split diagnostics."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator

# Default ECFP4-like settings used throughout the package.
DEFAULT_RADIUS = 2
DEFAULT_N_BITS = 2048


def smiles_to_mols(
    smiles: Sequence[str],
    *,
    sanitize: bool = True,
) -> list[Chem.Mol | None]:
    """Parse SMILES into RDKit molecules, preserving input order.

    Invalid or empty SMILES become ``None`` (never silently skipped), so
    callers can align fingerprints and labels with the original rows.
    """
    mols: list[Chem.Mol | None] = []
    for smi in smiles:
        if smi is None or (isinstance(smi, float) and np.isnan(smi)):
            mols.append(None)
            continue
        text = str(smi).strip()
        if not text:
            mols.append(None)
            continue
        # RDKit logs parse failures at error level; we return None instead.
        rdBase.DisableLog("rdApp.error")
        try:
            mol = Chem.MolFromSmiles(text, sanitize=sanitize)
        finally:
            rdBase.EnableLog("rdApp.error")
        mols.append(mol)
    return mols


def _morgan_generator(radius: int, n_bits: int):
    return rdFingerprintGenerator.GetMorganGenerator(radius=int(radius), fpSize=int(n_bits))


def morgan_fingerprints(
    molecules: Sequence[Chem.Mol | None] | Sequence[str],
    *,
    radius: int = DEFAULT_RADIUS,
    n_bits: int = DEFAULT_N_BITS,
) -> np.ndarray:
    """Compute binary Morgan (ECFP-like) fingerprints as a dense ``uint8`` matrix.

    Uses :func:`rdFingerprintGenerator.GetMorganGenerator` (no deprecated
    ``GetMorganFingerprintAsBitVect`` API). Invalid molecules get an all-zero
    row; ``np.isnan`` is never used as a fingerprint value.

    Parameters
    ----------
    molecules
        RDKit molecules or SMILES strings. ``None`` / invalid SMILES yield a
        zero vector.
    radius
        Morgan radius. ``2`` corresponds to ECFP4-style environments.
    n_bits
        Folded fingerprint length.

    Returns
    -------
    np.ndarray
        Array of shape ``(n_molecules, n_bits)`` and dtype ``uint8``.
    """
    if len(molecules) == 0:
        return np.zeros((0, int(n_bits)), dtype=np.uint8)

    if all(m is None or isinstance(m, Chem.Mol) for m in molecules):
        mols = list(molecules)  # type: ignore[arg-type]
    else:
        mols = smiles_to_mols(molecules)  # type: ignore[arg-type]

    generator = _morgan_generator(radius, n_bits)
    fps = np.zeros((len(mols), int(n_bits)), dtype=np.uint8)
    for i, mol in enumerate(mols):
        if mol is None:
            continue
        fps[i] = generator.GetFingerprintAsNumPy(mol)
    return fps


def pairwise_tanimoto(fps_a: np.ndarray, fps_b: np.ndarray | None = None) -> np.ndarray:
    """Vectorized pairwise Tanimoto similarity between two fingerprint matrices.

    Tanimoto is :math:`|A \\cap B| / |A \\cup B|`. All-zero fingerprints (no
    bits in the union) are defined as similarity ``0.0``.
    """
    a = np.asarray(fps_a, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"fps_a must be 2-D, got shape {a.shape}")
    b = a if fps_b is None else np.asarray(fps_b, dtype=np.float64)
    if b.ndim != 2:
        raise ValueError(f"fps_b must be 2-D, got shape {b.shape}")
    if a.shape[1] != b.shape[1]:
        raise ValueError(
            f"fingerprint length mismatch: {a.shape[1]} vs {b.shape[1]}"
        )
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)

    intersection = a @ b.T
    denom = a.sum(axis=1, keepdims=True) + b.sum(axis=1, keepdims=True).T - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.divide(intersection, denom, out=np.zeros_like(intersection), where=denom > 0)
    return sim


def nearest_neighbor_tanimoto(
    query_fps: np.ndarray,
    reference_fps: np.ndarray,
) -> np.ndarray:
    """Maximum Tanimoto similarity of each query fingerprint to a reference set.

    Used as the test-to-train nearest-neighbor similarity diagnostic. Returns
    an array of shape ``(n_query,)``. An empty reference set yields zeros.
    """
    if query_fps.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    if reference_fps.shape[0] == 0:
        return np.zeros(query_fps.shape[0], dtype=np.float64)
    sim = pairwise_tanimoto(query_fps, reference_fps)
    return sim.max(axis=1)


def condensed_tanimoto_distances(fps: np.ndarray) -> np.ndarray:
    """Upper-triangle Tanimoto distances (1 − similarity) for Butina clustering.

    Order matches RDKit :func:`rdkit.ML.Cluster.Butina.ClusterData`:
    ``(1,0), (2,0), (2,1), …``.
    """
    n = fps.shape[0]
    if n < 2:
        return np.zeros(0, dtype=np.float64)
    sim = pairwise_tanimoto(fps)
    # i > j
    i, j = np.triu_indices(n, k=1)
    # Butina expects row-wise i=1..n-1, j=0..i-1, which is the lower triangle
    # in row-major order — equivalent to iterating i then j < i.
    dists = []
    for row in range(1, n):
        dists.append(1.0 - sim[row, :row])
    return np.concatenate(dists) if dists else np.zeros(0, dtype=np.float64)


def valid_mask(mols: Iterable[Chem.Mol | None]) -> np.ndarray:
    """Boolean mask of non-``None`` molecules."""
    return np.array([m is not None for m in mols], dtype=bool)
