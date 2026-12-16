import optuna
import pandas as pd
import pytest

from retail_forecast import tuning
from retail_forecast.evaluation import make_folds


def test_tuning_folds_end_before_the_evaluation_period():
    folds = tuning.tuning_folds("2025-01-30")
    assert len(folds) == 4
    assert all(f.test_end < pd.Timestamp("2025-01-30") for f in folds)
    assert folds[0].test_start == pd.Timestamp("2024-03-28")     # holds Eid-ul-Fitr 2024
    assert folds[0].test_start <= pd.Timestamp("2024-04-11") <= folds[0].test_end
    assert folds[1].test_start <= pd.Timestamp("2024-06-17") <= folds[1].test_end     # Eid-ul-Adha 2024


@pytest.mark.parametrize("kind", ["lightgbm", "xgboost"])
def test_search_space_matches_the_default_setting(kind):
    study = optuna.create_study()
    params = tuning.suggest_params(study.ask(), kind)
    assert set(params) == set(tuning.DEFAULTS[kind])


def test_search_space_ranges():
    trial = optuna.create_study().ask()
    p = tuning.suggest_params(trial, "lightgbm")
    assert 15 <= p["num_leaves"] <= 255 and 0.02 <= p["learning_rate"] <= 0.15
    assert 200 <= p["n_estimators"] <= 900 and 0.5 <= p["subsample"] <= 1.0


def test_unknown_model_is_refused():
    with pytest.raises(ValueError):
        tuning.suggest_params(optuna.create_study().ask(), "catboost")


def test_first_trial_is_the_default_setting(tmp_path):
    study = tuning.open_study("lightgbm", f"sqlite:///{tmp_path / 'study.db'}")
    assert tuning.finished_trials(study) == 0
    study.optimize(lambda t: tuning.suggest_params(t, "lightgbm")["num_leaves"] * 1.0, n_trials=2)
    assert tuning.finished_trials(study) == 2
    assert study.trials[0].params == tuning.DEFAULTS["lightgbm"]
    assert study.trials[1].params != tuning.DEFAULTS["lightgbm"]


def test_study_is_resumed_from_storage(tmp_path):
    storage = f"sqlite:///{tmp_path / 'study.db'}"
    study = tuning.open_study("xgboost", storage)
    study.optimize(lambda t: 1.0, n_trials=1)
    again = tuning.open_study("xgboost", storage)
    assert tuning.finished_trials(again) == 1


def test_objective_returns_a_wape(feats):
    folds = make_folds("2023-09-30", n_folds=1, horizon=28)
    objective = tuning.make_objective(feats, folds, "lightgbm")
    trial = optuna.trial.FixedTrial({**tuning.DEFAULTS["lightgbm"], "n_estimators": 30, "learning_rate": 0.15})
    value = objective(trial)
    assert 0.05 < value < 0.4
