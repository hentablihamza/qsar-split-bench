from __future__ import annotations

from pathlib import Path

import pandas as pd
from rdkit import Chem

DATA = Path(__file__).resolve().parents[1] / "examples" / "esol_delaney.csv"


def test_esol_example_is_complete_and_parseable():
    """The bundled Delaney set must be the genuine 1,128-compound extract."""
    assert DATA.is_file()
    frame = pd.read_csv(DATA)
    assert list(frame.columns) == ["compound_id", "smiles", "logS"]
    assert len(frame) == 1128
    assert frame["smiles"].notna().all()
    assert pd.to_numeric(frame["logS"], errors="coerce").notna().all()
    mols = [Chem.MolFromSmiles(s) for s in frame["smiles"]]
    assert sum(m is not None for m in mols) == 1128
    # Nitriles/alkynes are present; '#' must survive CSV loading.
    assert frame["smiles"].str.contains("#", regex=False).sum() >= 1
    # logS is experimental log10(mol/L); Delaney's published range is about -11.6 to 1.58.
    assert frame["logS"].min() < -10
    assert frame["logS"].max() > 1
