from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from qsar_split_bench.cli import main


def test_cli_end_to_end_regression(toy_csv, tmp_path, capsys):
    out = tmp_path / "results"
    code = main(
        [
            toy_csv,
            "--smiles-col",
            "smiles",
            "--target-col",
            "logp",
            "--task",
            "regression",
            "--out-dir",
            str(out),
            "--models",
            "linear,rf",
            "--splitters",
            "random,scaffold,butina",
            "--seeds",
            "0,1",
            "--fp-bits",
            "128",
            "--n-estimators",
            "8",
        ]
    )
    assert code == 0
    stdout = capsys.readouterr().out
    assert "qsar-split-bench" in stdout
    assert "r2=" in stdout
    assert (out / "report.md").is_file()
    assert (out / "report.json").is_file()
    assert (out / "split_comparison.png").is_file()
    payload = json.loads((out / "report.json").read_text())
    assert payload["n_valid"] > 0
    assert payload["primary_metric"] == "r2"


def test_cli_classification_and_time_split(toy_frame, tmp_path, capsys):
    csv = tmp_path / "clf.csv"
    toy_frame.to_csv(csv, index=False)
    out = tmp_path / "clf-results"
    code = main(
        [
            str(csv),
            "--smiles-col",
            "smiles",
            "--target-col",
            "aromatic",
            "--task",
            "classification",
            "--date-col",
            "year",
            "--out-dir",
            str(out),
            "--models",
            "linear",
            "--splitters",
            "random,scaffold,time",
            "--seeds",
            "0",
            "--fp-bits",
            "128",
            "--n-estimators",
            "8",
            "--no-plot",
        ]
    )
    assert code == 0
    payload = json.loads((out / "report.json").read_text())
    splitters = {row["splitter"] for row in payload["metrics"]}
    assert "time" in splitters
    assert payload["primary_metric"] == "roc_auc"
    assert not (out / "split_comparison.png").exists()


def test_cli_missing_input_returns_error(tmp_path):
    with pytest.raises(SystemExit):
        main([str(tmp_path / "nope.csv"), "--out-dir", str(tmp_path / "out")])


def test_cli_reads_smiles_containing_hash(tmp_path, capsys):
    """Nitrile / alkyne '#' must not be treated as a CSV comment."""
    frame = pd.DataFrame(
        {
            "smiles": [
                "CC#N",
                "c1ccccc1",
                "CCO",
                "CCC#N",
                "CCCC",
                "c1ccncc1",
                "CCN",
                "CCCCO",
            ],
            "target": [1.0, 2.0, 0.1, 0.8, -0.4, 0.3, 0.0, 0.5],
        }
    )
    csv = tmp_path / "nitriles.csv"
    frame.to_csv(csv, index=False)
    out = tmp_path / "nitrile-results"
    code = main(
        [
            str(csv),
            "--smiles-col",
            "smiles",
            "--target-col",
            "target",
            "--out-dir",
            str(out),
            "--models",
            "linear",
            "--splitters",
            "random,scaffold",
            "--seeds",
            "0",
            "--fp-bits",
            "64",
            "--n-estimators",
            "5",
            "--no-plot",
        ]
    )
    assert code == 0
    payload = json.loads((out / "report.json").read_text())
    assert payload["n_valid"] == 8
    assert payload["n_invalid"] == 0


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "qsar-split-bench" in capsys.readouterr().out
