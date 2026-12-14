"""Tune LightGBM / XGBoost with Optuna.

The search uses folds before the evaluation period (see tuning.py). Trials are
stored in data/processed/optuna.db, so the script can be stopped and started
again and it continues with the next trial. The best settings are written to
configs/tuned_params.yaml.

Usage:
    python scripts/tune_models.py --model lightgbm --n-trials 30
    python scripts/tune_models.py --model xgboost --n-trials 20 --max-minutes 3
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import optuna
import pandas as pd
import yaml

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retail_forecast.evaluation import make_folds  # noqa: E402
from retail_forecast.tuning import finished_trials, make_objective, open_study, tuning_folds  # noqa: E402


def save_best(study, kind, n_target, path):
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    default = study.trials[0].value if study.trials[0].state == optuna.trial.TrialState.COMPLETE else None
    best = study.best_trial
    out = yaml.safe_load(path.read_text()) if path.exists() else {}
    out[kind] = {
        "target": "ratio",
        "tuning_wape_pct": round(best.value * 100, 3),
        "default_wape_pct_on_tuning_folds": round(default * 100, 3) if default is not None else None,
        "trials_finished": finished_trials(study),
        "trials_requested": n_target,
        "params": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in best.params.items()},
    }
    path.write_text(yaml.safe_dump(out, sort_keys=False))


def main():
    parser = argparse.ArgumentParser(description="Tune a boosting model with Optuna")
    parser.add_argument("--model", choices=["lightgbm", "xgboost"], required=True)
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--max-minutes", type=float, default=None)
    args = parser.parse_args()

    with open(ROOT / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    processed = ROOT / cfg["paths"]["processed_data"]
    horizon = cfg["forecast"]["horizon_days"]

    df = pd.read_csv(processed / "features.csv", parse_dates=["date"])
    eval_folds = make_folds(df["date"].max(), cfg["evaluation"]["n_folds"], horizon)
    folds = tuning_folds(eval_folds[0].test_start, horizon=horizon)

    study = open_study(args.model, f"sqlite:///{processed / 'optuna.db'}", cfg["project"]["random_seed"])
    remaining = args.n_trials - finished_trials(study)
    if remaining > 0:
        def report(study, trial):
            print(f"trial {trial.number:2d} {trial.state.name:8s} WAPE {100 * trial.value:6.3f}%")

        timeout = args.max_minutes * 60 if args.max_minutes else None
        t = time.time()
        study.optimize(make_objective(df, folds, args.model), n_trials=remaining, timeout=timeout, callbacks=[report])
        print(f"{finished_trials(study)}/{args.n_trials} trials finished ({time.time() - t:.0f}s this run)")

    save_best(study, args.model, args.n_trials, ROOT / "configs" / "tuned_params.yaml")
    best = study.best_trial
    print(f"best so far: trial {best.number}, WAPE {best.value * 100:.3f}%; default setting: {study.trials[0].value * 100:.3f}%")


if __name__ == "__main__":
    main()
