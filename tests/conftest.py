"""Shared fixtures: a small, chemically diverse molecule set with known scaffolds."""

from __future__ import annotations

import pandas as pd
import pytest
from rdkit import Chem

# Bemis–Murcko scaffold of all of these is c1ccccc1.
BENZENES = [
    "c1ccccc1",
    "Cc1ccccc1",
    "Oc1ccccc1",
    "Nc1ccccc1",
    "Clc1ccccc1",
    "COc1ccccc1",
]

# Scaffold c1ccc2ccccc2c1
NAPHTHALENES = [
    "c1ccc2ccccc2c1",
    "Cc1cccc2ccccc12",
    "Oc1cccc2ccccc12",
    "Nc1ccc2ccccc2c1",
]

# Scaffold c1ccncc1
PYRIDINES = [
    "c1ccncc1",
    "Cc1ccncc1",
    "Oc1ccncc1",
    "Clc1ccncc1",
]

# Scaffold c1ccc2[nH]ccc2c1
INDOLES = [
    "c1ccc2[nH]ccc2c1",
    "Cc1ccc2[nH]ccc2c1",
    "Clc1ccc2[nH]ccc2c1",
]

# Acyclic molecules (each is its own "scaffold" group in this package).
ACYCLICS = [
    "CCO",
    "CCCCO",
    "CCCCCC",
    "CC(C)O",
]


def _all_smiles() -> list[str]:
    return BENZENES + NAPHTHALENES + PYRIDINES + INDOLES + ACYCLICS


@pytest.fixture
def smiles() -> list[str]:
    return _all_smiles()


@pytest.fixture
def mols(smiles: list[str]) -> list[Chem.Mol]:
    return [Chem.MolFromSmiles(s) for s in smiles]


@pytest.fixture
def logp(mols: list[Chem.Mol]) -> list[float]:
    from rdkit.Chem import Crippen

    return [Crippen.MolLogP(m) for m in mols]


@pytest.fixture
def aromatic_label(mols: list[Chem.Mol]) -> list[int]:
    """1 if the molecule has at least one aromatic atom, else 0."""
    return [1 if any(a.GetIsAromatic() for a in m.GetAtoms()) else 0 for m in mols]


@pytest.fixture
def years(smiles: list[str]) -> list[int]:
    """Monotonic fake years used only to test chronological splitting."""
    return [2000 + i for i in range(len(smiles))]


@pytest.fixture
def toy_frame(smiles, logp, aromatic_label, years) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "smiles": smiles,
            "logp": logp,
            "aromatic": aromatic_label,
            "year": years,
        }
    )


@pytest.fixture
def toy_csv(tmp_path, toy_frame) -> str:
    path = tmp_path / "toy.csv"
    toy_frame.to_csv(path, index=False)
    return str(path)
