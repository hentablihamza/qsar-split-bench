# Example dataset: Delaney ESOL

`esol_delaney.csv` is a column-preserving extract of the DeepChem / MoleculeNet
distribution of the Delaney ESOL aqueous solubility set:

- 1,128 compounds
- `compound_id`, source `Compound ID`
- `smiles`, source `smiles` (values unchanged)
- `logS`, source `measured log solubility in mols per litre`,
  experimental aqueous solubility as log10(mol/L) (values unchanged)

The solubility values were copied from the source file without averaging or other changes.

**Source file:**
https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv

**Original publication:**
Delaney, J. S. ESOL: Estimating Aqueous Solubility Directly from Molecular
Structure. *J. Chem. Inf. Comput. Sci.* **2004**, *44*, 1000–1005.
https://doi.org/10.1021/ci034243x

The ESOL set has no publication-date column, so the example benchmark runs
random, scaffold, and Butina-cluster splits. A chronological time split is
supported by the library whenever you pass `--date-col`.
