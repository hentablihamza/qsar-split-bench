"""Command-line interface for qsar-split-bench."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from qsar_split_bench.benchmark import BenchmarkConfig, run_benchmark
from qsar_split_bench.version import __version__
from qsar_split_bench.plotting import plot_split_comparison
from qsar_split_bench.report import write_report


def _csv_list(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def _int_list(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qsar-split-bench",
        description=(
            "Benchmark random, Bemis–Murcko scaffold, Butina cluster, and time "
            "splits side by side to measure how much naive random splits inflate "
            "QSAR performance (the optimism gap) and how much analogue leakage "
            "remains in the test set."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Example: qsar-split-bench data.csv --smiles-col smiles "
            "--target-col target --task regression --out-dir results/"
        ),
    )
    parser.add_argument("input", help="Input CSV of molecules and a target column")
    parser.add_argument(
        "--smiles-col",
        default="smiles",
        help="SMILES column name",
    )
    parser.add_argument(
        "--target-col",
        default="target",
        help="Target / activity column name",
    )
    parser.add_argument(
        "--task",
        choices=["regression", "classification"],
        default="regression",
        help="Modeling task",
    )
    parser.add_argument(
        "--out-dir",
        default="results",
        help="Directory for the figure, Markdown report, and JSON report",
    )
    parser.add_argument(
        "--date-col",
        default=None,
        help="Optional date or year column; enables a chronological time split",
    )
    parser.add_argument(
        "--splitters",
        default="random,scaffold,butina",
        help="Comma-separated splitters: random, scaffold, butina, time",
    )
    parser.add_argument(
        "--models",
        default="rf,linear",
        help="Comma-separated models: rf, linear, hgb",
    )
    parser.add_argument(
        "--seeds",
        default="0,1,2",
        help="Comma-separated random seeds used only by the random splitter",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Held-out test fraction")
    parser.add_argument("--fp-radius", type=int, default=2, help="Morgan fingerprint radius")
    parser.add_argument("--fp-bits", type=int, default=2048, help="Morgan fingerprint size")
    parser.add_argument(
        "--butina-cutoff",
        type=float,
        default=0.4,
        help="Butina Tanimoto distance cutoff (0.4 ≈ cluster at Tanimoto ≥ 0.6)",
    )
    parser.add_argument(
        "--generic-scaffolds",
        action="store_true",
        help="Use generic (atom-type-stripped) Bemis–Murcko scaffolds",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Trees / boosting iterations for rf and hgb",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="scikit-learn n_jobs for Random Forest (1 is deterministic / CI-friendly)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip writing the comparison figure",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"qsar-split-bench {__version__}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    if not input_path.exists():
        parser.error(f"input file not found: {input_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splitters = _csv_list(args.splitters)
    if args.date_col and "time" not in [s.lower() for s in splitters]:
        splitters.append("time")

    config = BenchmarkConfig(
        smiles_col=args.smiles_col,
        target_col=args.target_col,
        task=args.task,
        test_size=args.test_size,
        models=_csv_list(args.models),
        splitters=splitters,
        seeds=_int_list(args.seeds),
        radius=args.fp_radius,
        n_bits=args.fp_bits,
        butina_cutoff=args.butina_cutoff,
        generic_scaffolds=args.generic_scaffolds,
        date_col=args.date_col,
        n_estimators=args.n_estimators,
        n_jobs=args.n_jobs,
    )

    result = run_benchmark(input_path, config=config)

    figure_path = out_dir / "split_comparison.png"
    report_md = out_dir / "report.md"
    report_json = out_dir / "report.json"

    written = write_report(result, markdown_path=report_md, json_path=report_json)
    if not args.no_plot:
        plot_split_comparison(result, figure_path)
        written["figure"] = figure_path

    # Compact stdout summary
    sys.stdout.write(
        f"qsar-split-bench {__version__}: {result.n_valid} valid molecules "
        f"({result.n_invalid} dropped) | task={config.task} | "
        f"primary metric={result.primary_metric}\n"
    )
    # One-line per splitter (primary metric, RF preferred).
    frame = result.metrics_frame()
    if not frame.empty:
        model = "rf" if "rf" in set(frame["model"]) else frame["model"].iloc[0]
        metric = result.primary_metric
        for splitter, sub in frame[frame["model"] == model].groupby("splitter", sort=False):
            mean = float(sub[metric].mean())
            extra = ""
            if len(sub) > 1:
                extra = f" ± {float(sub[metric].std(ddof=1)):.3f}"
            sys.stdout.write(f"  {splitter:10s}  {model} {metric}={mean:.3f}{extra}\n")
    for gap in result.optimism_gaps:
        if gap["model"] != ( "rf" if any(g["model"] == "rf" for g in result.optimism_gaps) else gap["model"]):
            continue
        gval = gap.get("gap")
        if gval is None:
            continue
        sys.stdout.write(
            f"  optimism gap ({gap['model']} vs {gap['compared_to']}): {float(gval):+.3f}\n"
        )
        # Only print rf (or first model) gaps; the filter above already restricts.
    # Deduplicate the "first model only" print: already handled.

    for label, path in written.items():
        sys.stdout.write(f"  wrote {label}: {path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
