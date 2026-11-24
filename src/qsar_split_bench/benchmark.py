"""Side-by-side QSAR benchmarking across split strategies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

from qsar_split_bench.diagnostics import SplitDiagnostics, diagnose_split
from qsar_split_bench.fingerprints import (
    DEFAULT_N_BITS,
    DEFAULT_RADIUS,
    morgan_fingerprints,
    smiles_to_mols,
)
from qsar_split_bench.splitters import (
    SplitResult,
    butina_cluster_split,
    random_split,
    scaffold_split,
    time_split,
)

TaskType = Literal["regression", "classification"]
PRIMARY_METRIC = {"regression": "r2", "classification": "roc_auc"}


@dataclass
class BenchmarkConfig:
    """Settings for :func:`run_benchmark`."""

    smiles_col: str = "smiles"
    target_col: str = "target"
    task: TaskType = "regression"
    test_size: float = 0.2
    models: list[str] = field(default_factory=lambda: ["rf", "linear"])
    splitters: list[str] = field(default_factory=lambda: ["random", "scaffold", "butina"])
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    radius: int = DEFAULT_RADIUS
    n_bits: int = DEFAULT_N_BITS
    butina_cutoff: float = 0.4
    generic_scaffolds: bool = False
    date_col: str | None = None
    n_estimators: int = 100
    n_jobs: int = 1
    ridge_alpha: float = 1.0


@dataclass
class BenchmarkResult:
    """Collected metrics, diagnostics, and optimism gaps for one run."""

    config: BenchmarkConfig
    metrics: list[dict[str, Any]]
    diagnostics: list[SplitDiagnostics]
    splits: list[SplitResult]
    optimism_gaps: list[dict[str, Any]]
    n_input: int
    n_valid: int
    n_invalid: int
    primary_metric: str

    def metrics_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.metrics)

    def diagnostics_frame(self) -> pd.DataFrame:
        rows = [d.to_dict(include_vector=False) for d in self.diagnostics]
        return pd.DataFrame(rows)

    def optimism_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.optimism_gaps)

    def summary_metrics(self) -> pd.DataFrame:
        """Mean ± std of each metric, grouped by splitter and model."""
        frame = self.metrics_frame()
        if frame.empty:
            return frame
        metric_cols = [
            c
            for c in frame.columns
            if c not in {"splitter", "model", "seed", "n_train", "n_test", "note"}
        ]
        grouped = (
            frame.groupby(["splitter", "model"], dropna=False)[metric_cols]
            .agg(["mean", "std", "count"])
        )
        return grouped


def _as_mols(values: Sequence) -> list:
    if len(values) and all(m is None or hasattr(m, "GetNumAtoms") for m in values):
        return list(values)
    return smiles_to_mols(values)


def _spearman_rho(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Spearman rank correlation (average-ranks, Pearson on the ranks)."""
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size < 2:
        return float("nan")
    ra = _rankdata(a)
    rb = _rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks, 1-based, matching the usual Spearman convention."""
    sorter = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    ranks[sorter] = np.arange(1, x.size + 1, dtype=np.float64)
    # Average ties
    unique, starts, counts = np.unique(x, return_index=True, return_counts=True)
    if np.any(counts > 1):
        order = np.argsort(x, kind="mergesort")
        sorted_x = x[order]
        i = 0
        while i < x.size:
            j = i + 1
            while j < x.size and sorted_x[j] == sorted_x[i]:
                j += 1
            if j - i > 1:
                avg = 0.5 * ((i + 1) + j)
                ranks[order[i:j]] = avg
            i = j
    return ranks


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "spearman": _spearman_rho(y_true, y_pred),
    }


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None) -> dict[str, float]:
    # When the test fold contains a single class, discrimination metrics
    # are undefined; report NaN instead of a misleading 0/1 or a warning.
    if len(np.unique(y_true)) < 2:
        return {
            "balanced_accuracy": float("nan"),
            "f1": float("nan"),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "roc_auc": float("nan"),
            "pr_auc": float("nan"),
        }
    metrics: dict[str, float] = {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="binary" if _is_binary(y_true) else "macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    if y_proba is None or y_true.size == 0:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")
        return metrics
    try:
        if _is_binary(y_true):
            if y_proba.ndim == 2:
                if y_proba.shape[1] >= 2:
                    scores = y_proba[:, 1]
                else:
                    scores = y_proba[:, 0]
            else:
                scores = y_proba
            # roc_auc requires both classes in y_true
            if len(np.unique(y_true)) < 2:
                metrics["roc_auc"] = float("nan")
                metrics["pr_auc"] = float("nan")
            else:
                metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
                metrics["pr_auc"] = float(average_precision_score(y_true, scores))
        else:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
            metrics["pr_auc"] = float("nan")
    except ValueError:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")
    return metrics


def _is_binary(y: np.ndarray) -> bool:
    return int(np.unique(y).size) <= 2


def _make_model(name: str, task: TaskType, config: BenchmarkConfig, seed: int):
    key = name.lower().strip()
    if key not in {"rf", "linear", "hgb"}:
        raise ValueError(f"Unknown model '{name}'. Choose from: rf, linear, hgb")
    if task == "regression":
        if key == "rf":
            return RandomForestRegressor(
                n_estimators=int(config.n_estimators),
                max_features="sqrt",
                min_samples_leaf=1,
                n_jobs=int(config.n_jobs),
                random_state=int(seed),
            )
        if key == "linear":
            return Ridge(alpha=float(config.ridge_alpha), random_state=None)
        return HistGradientBoostingRegressor(
            max_iter=int(config.n_estimators),
            random_state=int(seed),
        )
    # classification
    if key == "rf":
        return RandomForestClassifier(
            n_estimators=int(config.n_estimators),
            max_features="sqrt",
            min_samples_leaf=1,
            n_jobs=int(config.n_jobs),
            random_state=int(seed),
            class_weight="balanced",
        )
    if key == "linear":
        return LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            random_state=int(seed),
            class_weight="balanced",
        )
    return HistGradientBoostingClassifier(
        max_iter=int(config.n_estimators),
        random_state=int(seed),
    )


def _build_splits(
    names: Iterable[str],
    *,
    mols: list,
    y: np.ndarray,
    valid_idx: np.ndarray,
    fps: np.ndarray,
    dates: pd.Series | None,
    config: BenchmarkConfig,
) -> list[SplitResult]:
    splits: list[SplitResult] = []
    for raw in names:
        name = raw.lower().strip()
        if name == "random":
            for seed in config.seeds:
                splits.append(
                    random_split(
                        y=y,
                        test_size=config.test_size,
                        seed=int(seed),
                        task=config.task,
                        indices=valid_idx,
                    )
                )
        elif name == "scaffold":
            splits.append(
                scaffold_split(
                    mols,
                    test_size=config.test_size,
                    generic=config.generic_scaffolds,
                    indices=valid_idx,
                )
            )
        elif name in {"butina", "butina_cluster", "cluster"}:
            splits.append(
                butina_cluster_split(
                    mols,
                    test_size=config.test_size,
                    cutoff=config.butina_cutoff,
                    radius=config.radius,
                    n_bits=config.n_bits,
                    fingerprints=fps,
                    indices=valid_idx,
                )
            )
        elif name == "time":
            if dates is None:
                raise ValueError("time splitter requested but no date_col / dates were provided")
            splits.append(
                time_split(
                    dates,
                    test_size=config.test_size,
                    indices=valid_idx,
                )
            )
        else:
            raise ValueError(
                f"Unknown splitter '{raw}'. Choose from: random, scaffold, butina, time"
            )
    return splits


def _evaluate_split(
    split: SplitResult,
    fps: np.ndarray,
    y: np.ndarray,
    config: BenchmarkConfig,
) -> list[dict[str, Any]]:
    X_train = fps[split.train_idx]
    X_test = fps[split.test_idx]
    y_train = y[split.train_idx]
    y_test = y[split.test_idx]
    seed = int(split.metadata.get("seed", 0))
    rows: list[dict[str, Any]] = []
    for model_name in config.models:
        model = _make_model(model_name, config.task, config, seed=seed)
        Xtr = np.ascontiguousarray(X_train, dtype=np.float64)
        Xte = np.ascontiguousarray(X_test, dtype=np.float64)
        if config.task == "classification" and len(np.unique(y_train)) < 2:
            # A structure-aware split can isolate one class on one side;
            # report NaNs rather than crashing.
            scores = {
                "balanced_accuracy": float("nan"),
                "f1": float("nan"),
                "accuracy": float("nan"),
                "roc_auc": float("nan"),
                "pr_auc": float("nan"),
            }
            row = {
                "splitter": split.name,
                "model": model_name.lower().strip(),
                "seed": split.metadata.get("seed"),
                "n_train": split.n_train,
                "n_test": split.n_test,
                "note": "train set contains a single class",
                **scores,
            }
            rows.append(row)
            continue
        model.fit(Xtr, y_train)
        y_pred = model.predict(Xte)
        y_proba = None
        if config.task == "classification" and hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(Xte)
        if config.task == "regression":
            scores = _regression_metrics(y_test, y_pred)
        else:
            scores = _classification_metrics(y_test, y_pred, y_proba)
        row = {
            "splitter": split.name,
            "model": model_name.lower().strip(),
            "seed": split.metadata.get("seed"),
            "n_train": split.n_train,
            "n_test": split.n_test,
            **scores,
        }
        rows.append(row)
    return rows


def _optimism_gaps(metrics: list[dict[str, Any]], primary: str) -> list[dict[str, Any]]:
    frame = pd.DataFrame(metrics)
    if frame.empty or "splitter" not in frame.columns:
        return []
    metric_cols = [
        c
        for c in frame.columns
        if c not in {"splitter", "model", "seed", "n_train", "n_test", "note"}
    ]
    means = (
        frame.groupby(["splitter", "model"], dropna=False)[metric_cols]
        .mean()
        .reset_index()
    )
    if "random" not in set(means["splitter"]):
        return []
    gaps: list[dict[str, Any]] = []
    comparators = [s for s in means["splitter"].unique() if s != "random"]
    for model in means["model"].unique():
        rand = means[(means["splitter"] == "random") & (means["model"] == model)]
        if rand.empty:
            continue
        rand_row = rand.iloc[0]
        for other in comparators:
            other_row = means[(means["splitter"] == other) & (means["model"] == model)]
            if other_row.empty:
                continue
            o = other_row.iloc[0]
            entry: dict[str, Any] = {
                "model": model,
                "compared_to": other,
                "primary_metric": primary,
            }
            for col in metric_cols:
                r_val = rand_row[col]
                o_val = o[col]
                entry[f"random_{col}"] = float(r_val) if pd.notna(r_val) else None
                entry[f"{other}_{col}"] = float(o_val) if pd.notna(o_val) else None
                if pd.notna(r_val) and pd.notna(o_val):
                    # For error metrics, a "optimistic random split" means a
                    # *lower* error; flip the sign so a positive gap always
                    # means random looked better than the comparator.
                    if col in {"rmse", "mae"}:
                        entry[f"gap_{col}"] = float(o_val) - float(r_val)
                    else:
                        entry[f"gap_{col}"] = float(r_val) - float(o_val)
                else:
                    entry[f"gap_{col}"] = None
            entry["gap"] = entry.get(f"gap_{primary}")
            gaps.append(entry)
    return gaps


def run_benchmark(
    data: pd.DataFrame | str,
    config: BenchmarkConfig | None = None,
    *,
    dates: Sequence[Any] | np.ndarray | pd.Series | None = None,
) -> BenchmarkResult:
    """Run models across splitters and compute optimism gaps.

    ``data`` is a DataFrame or a path to a CSV. Invalid SMILES and missing
    targets are dropped before splitting. ``#`` is not treated as a comment
    character, because SMILES often contain it (nitriles, alkynes).
    """
    config = config or BenchmarkConfig()
    if isinstance(data, (str, )) or hasattr(data, "__fspath__"):
        frame = pd.read_csv(data)
    else:
        frame = data.copy()

    if config.smiles_col not in frame.columns:
        raise ValueError(f"SMILES column '{config.smiles_col}' not in data")
    if config.target_col not in frame.columns:
        raise ValueError(f"target column '{config.target_col}' not in data")

    n_input = len(frame)
    smiles = frame[config.smiles_col].tolist()
    mols = smiles_to_mols(smiles)
    y_raw = frame[config.target_col].to_numpy()

    if config.task == "classification":
        # Allow string labels; keep as-is for sklearn. Drop missing.
        valid_target = pd.notna(frame[config.target_col]).to_numpy()
        y = y_raw
    else:
        y = pd.to_numeric(frame[config.target_col], errors="coerce").to_numpy(dtype=np.float64)
        valid_target = np.isfinite(y)

    valid_mol = np.array([m is not None for m in mols], dtype=bool)
    valid = valid_mol & valid_target
    valid_idx = np.flatnonzero(valid)
    if valid_idx.size < 5:
        raise ValueError(
            f"Need at least 5 valid molecules with targets, found {valid_idx.size} "
            f"(from {n_input} input rows)"
        )

    date_series: pd.Series | None = None
    if dates is not None:
        date_series = pd.Series(dates, index=frame.index)
    elif config.date_col:
        if config.date_col not in frame.columns:
            raise ValueError(f"date column '{config.date_col}' not in data")
        date_series = frame[config.date_col]

    fps = morgan_fingerprints(mols, radius=config.radius, n_bits=config.n_bits)

    splitter_names = list(config.splitters)
    if config.date_col or dates is not None:
        if "time" not in [s.lower() for s in splitter_names]:
            splitter_names = [*splitter_names, "time"]

    splits = _build_splits(
        splitter_names,
        mols=mols,
        y=y,
        valid_idx=valid_idx,
        fps=fps,
        dates=date_series,
        config=config,
    )

    metrics: list[dict[str, Any]] = []
    diagnostics: list[SplitDiagnostics] = []
    # Diagnose each unique split (including every random seed).
    seen_diag = []
    for split in splits:
        metrics.extend(_evaluate_split(split, fps, y, config))
        diagnostics.append(
            diagnose_split(
                split,
                mols,
                y=y if config.task == "regression" else None,
                fingerprints=fps,
                radius=config.radius,
                n_bits=config.n_bits,
                generic_scaffolds=config.generic_scaffolds,
            )
        )
        seen_diag.append(split.name)

    primary = PRIMARY_METRIC[config.task]
    gaps = _optimism_gaps(metrics, primary)
    return BenchmarkResult(
        config=config,
        metrics=metrics,
        diagnostics=diagnostics,
        splits=splits,
        optimism_gaps=gaps,
        n_input=int(n_input),
        n_valid=int(valid_idx.size),
        n_invalid=int(n_input - valid_idx.size),
        primary_metric=primary,
    )
