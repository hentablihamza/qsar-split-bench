from __future__ import annotations

import json

from qsar_split_bench.benchmark import BenchmarkConfig, run_benchmark
from qsar_split_bench.report import render_markdown, result_to_json, write_report


def _run(toy_frame):
    return run_benchmark(
        toy_frame,
        BenchmarkConfig(
            smiles_col="smiles",
            target_col="logp",
            task="regression",
            test_size=0.3,
            models=["rf", "linear"],
            splitters=["random", "scaffold", "butina"],
            seeds=[0, 1],
            n_bits=128,
            n_estimators=8,
        ),
    )


def test_markdown_contains_tables_and_takeaway(toy_frame):
    result = _run(toy_frame)
    md = render_markdown(result)
    assert "# qsar-split-bench report" in md
    assert "## Predictive performance" in md
    assert "## Leakage and domain-shift diagnostics" in md
    assert "## Optimism gap" in md
    assert "R²" in md
    assert "NN Tanimoto" in md
    assert "Random" in md
    assert "Bemis" in md or "scaffold" in md.lower()


def test_json_is_serializable_and_complete(toy_frame):
    result = _run(toy_frame)
    payload = result_to_json(result)
    # Must be JSON-safe (no numpy types).
    dumped = json.dumps(payload)
    loaded = json.loads(dumped)
    assert loaded["n_valid"] == result.n_valid
    assert loaded["primary_metric"] == "r2"
    assert loaded["metrics"]
    assert loaded["diagnostics"]
    assert loaded["optimism_gaps"]
    assert "takeaway" in loaded
    # NN vectors are included for plotting/reanalysis.
    assert "nn_tanimoto" in loaded["diagnostics"][0]


def test_write_report_creates_files(toy_frame, tmp_path):
    result = _run(toy_frame)
    written = write_report(
        result,
        markdown_path=tmp_path / "report.md",
        json_path=tmp_path / "report.json",
    )
    assert written["markdown"].is_file()
    assert written["json"].is_file()
    md = written["markdown"].read_text()
    data = json.loads(written["json"].read_text())
    assert "Optimism gap" in md
    assert data["package"] == "qsar-split-bench"
