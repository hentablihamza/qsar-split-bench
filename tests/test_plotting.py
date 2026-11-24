from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from qsar_split_bench.benchmark import BenchmarkConfig, run_benchmark
from qsar_split_bench.plotting import plot_split_comparison


def test_plot_split_comparison_writes_png(toy_frame, tmp_path):
    result = run_benchmark(
        toy_frame,
        BenchmarkConfig(
            smiles_col="smiles",
            target_col="logp",
            task="regression",
            test_size=0.3,
            models=["rf", "linear"],
            splitters=["random", "scaffold", "butina"],
            seeds=[0],
            n_bits=128,
            n_estimators=8,
        ),
    )
    out = tmp_path / "split_comparison.png"
    path = plot_split_comparison(result, out)
    assert path == out
    assert out.is_file()
    assert out.stat().st_size > 1000
    # PNG magic number
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
