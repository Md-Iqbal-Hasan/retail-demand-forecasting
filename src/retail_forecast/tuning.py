"""Hyperparameter tuning with Optuna.

The search runs on its own set of folds (tuning folds) that end before the
first evaluation fold, so the 2025 results used to compare models are not
used to choose settings. The tuning folds cover 2024-03-28 to 2025-01-29, which
includes both Eid periods of 2024.

The objective is the WAPE pooled over the folds that are used.
"""

from __future__ import annotations

import numpy as np
import optuna
import pandas as pd

from .evaluation import Fold, make_folds, run_backtest
from .metrics import wape
from .ml_models import make_forecaster

# trial 0 of every study is the default setting, so the tuned result can be
# compared with the default on the same folds
DEFAULTS = {
    "lightgbm": dict(
        num_leaves=63, learning_rate=0.05, n_estimators=600, min_child_samples=50,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=1e-3,
    ),
    "xgboost": dict(
        max_depth=8, learning_rate=0.05, n_estimators=600, min_child_weight=20,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=1e-3, gamma=0.0,
    ),
}


def tuning_folds(first_test_start, n_folds: int = 11, horizon: int = 28, use=(0, 2, 5, 9)) -> list[Fold]:
    """Folds before the evaluation period.

    n_folds back-to-back windows end the day before first_test_start; `use`
    picks the ones that are evaluated in each trial (the first holds the
    Eid-ul-Fitr 2024 period, the third Eid-ul-Adha 2024).
    """
    last = pd.Timestamp(first_test_start) - pd.Timedelta(days=1)
    folds = make_folds(last, n_folds, horizon)
    return [folds[i] for i in use]


def suggest_params(trial: optuna.Trial, kind: str) -> dict:
    if kind == "lightgbm":
        return dict(
            num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            n_estimators=trial.suggest_int("n_estimators", 200, 900),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 200, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        )
    if kind == "xgboost":
        return dict(
            max_depth=trial.suggest_int("max_depth", 3, 10),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            n_estimators=trial.suggest_int("n_estimators", 200, 900),
            min_child_weight=trial.suggest_float("min_child_weight", 1, 100, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            gamma=trial.suggest_float("gamma", 0.0, 5.0),
        )
    raise ValueError(f"unknown model {kind!r}")


def make_objective(df: pd.DataFrame, folds: list[Fold], kind: str, target: str = "ratio"):
    def objective(trial: optuna.Trial) -> float:
        forecaster = make_forecaster(kind, target, suggest_params(trial, kind))
        parts = []
        for step, fold in enumerate(folds):
            parts.append(run_backtest(df, forecaster, [fold], "trial"))
            res = pd.concat(parts)
            score = wape(res["actual"], res["forecast"])
            trial.report(score, step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return score

    return objective


def open_study(kind: str, storage: str, seed: int = 42) -> optuna.Study:
    """Create the study, or load it if it exists. The first trial is the default setting."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=f"{kind}_ratio",
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=8),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1),
    )
    if len(study.trials) == 0:
        study.enqueue_trial(DEFAULTS[kind])
    return study


def finished_trials(study: optuna.Study) -> int:
    done = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    return sum(t.state in done for t in study.trials)
