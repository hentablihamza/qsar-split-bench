"""qsar-split-bench: honest train/test splits and leakage diagnostics for QSAR."""

from qsar_split_bench.version import __version__
from rdkit import rdBase

rdBase.DisableLog("rdApp.info")
rdBase.DisableLog("rdApp.warning")

from qsar_split_bench.benchmark import BenchmarkConfig, BenchmarkResult, run_benchmark
from qsar_split_bench.diagnostics import SplitDiagnostics, diagnose_split
from qsar_split_bench.fingerprints import (
    morgan_fingerprints,
    nearest_neighbor_tanimoto,
    pairwise_tanimoto,
    smiles_to_mols,
)
from qsar_split_bench.plotting import plot_split_comparison
from qsar_split_bench.report import write_report
from qsar_split_bench.splitters import (
    SplitResult,
    butina_cluster_split,
    random_split,
    scaffold_split,
    time_split,
)

__all__ = [
    "BenchmarkConfig",
    "BenchmarkResult",
    "SplitDiagnostics",
    "SplitResult",
    "butina_cluster_split",
    "diagnose_split",
    "morgan_fingerprints",
    "nearest_neighbor_tanimoto",
    "pairwise_tanimoto",
    "plot_split_comparison",
    "random_split",
    "run_benchmark",
    "scaffold_split",
    "smiles_to_mols",
    "time_split",
    "write_report",
    "__version__",
]
