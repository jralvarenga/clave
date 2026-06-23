from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from futbol_model.config import EnsembleWeights, load_config
from futbol_model.data import (
    clean_matches,
    ingest_source,
    load_aliases,
    load_raw_results,
    load_raw_shootouts,
    read_matches,
    write_matches,
)
from futbol_model.evaluation import evaluate_predictions, fixed_split_backtest, world_cup_holdout
from futbol_model.models.bayesian import BayesianScoreModel
from futbol_model.models.dixon_coles import DixonColesModel
from futbol_model.models.elo import EloFormModel
from futbol_model.models.ensemble import EnsembleModel
from futbol_model.models.poisson import BaselinePoissonModel
from futbol_model.models.xgboost_model import XGBoostResultModel
from futbol_model.reporting import write_holdout_report, write_prediction_report

app = typer.Typer(help="Clave: international football score prediction CLI.")
console = Console()


def model_path(models_dir: Path) -> Path:
    return models_dir / "ensemble.pkl"


def parse_bool(value: bool | str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise typer.BadParameter(f"Expected a boolean value, got {value!r}.")


def json_print(payload: object) -> None:
    console.print_json(json.dumps(payload, default=str))


@app.command()
def ingest(
    source: Annotated[
        str,
        typer.Option(help="Local CSV directory or martj42/international_results."),
    ] = "martj42/international_results",
    destination: Annotated[
        Path,
        typer.Option(help="Destination raw data directory."),
    ] = Path("data/raw/international_results"),
) -> None:
    copied = ingest_source(source, destination)
    json_print({"copied": [str(path) for path in copied]})


@app.command()
def clean(
    start: Annotated[str, typer.Option(help="Analysis start date, YYYY-MM-DD.")] = "2010-01-01",
    end: Annotated[str, typer.Option(help="Analysis end date, YYYY-MM-DD.")] = "2026-06-21",
    raw_dir: Annotated[Path, typer.Option()] = Path("data/raw/international_results"),
    output: Annotated[Path, typer.Option()] = Path("data/processed/matches.parquet"),
    aliases: Annotated[Path, typer.Option()] = Path("data/aliases/teams.yaml"),
) -> None:
    matches = clean_matches(
        load_raw_results(raw_dir),
        load_raw_shootouts(raw_dir),
        load_aliases(aliases),
        analysis_start=start,
        analysis_end=end,
    )
    write_matches(matches, output)
    json_print(
        {
            "output": str(output),
            "matches": int(len(matches)),
            "date_min": str(matches["date"].min()) if len(matches) else None,
            "date_max": str(matches["date"].max()) if len(matches) else None,
            "teams": int(len(set(matches["home_team"]).union(matches["away_team"]))),
        }
    )


@app.command()
def train(
    config: Annotated[Path, typer.Option(help="YAML config path.")] = Path("configs/full.yaml"),
) -> None:
    cfg = load_config(config)
    matches = read_matches(cfg.data.processed_path)
    weights = cfg.ensemble.normalized()
    model = EnsembleModel(weights=weights, max_goals=cfg.models.max_goals)
    model.fit(
        matches,
        config={
            **cfg.models.model_dump(),
            "models_dir": cfg.data.models_dir,
        },
    )
    cfg.data.models_dir.mkdir(parents=True, exist_ok=True)
    with model_path(cfg.data.models_dir).open("wb") as fh:
        pickle.dump(model, fh)
    json_print({"model": str(model_path(cfg.data.models_dir)), "matches": int(len(matches))})


@app.command()
def predict(
    home: Annotated[str, typer.Option(help="Home team name.")],
    away: Annotated[str, typer.Option(help="Away team name.")],
    date: Annotated[str, typer.Option(help="Match date, YYYY-MM-DD.")],
    neutral: Annotated[
        str,
        typer.Option(help="Whether the match is at a neutral venue: true or false."),
    ] = "false",
    tournament: Annotated[str | None, typer.Option()] = None,
    config: Annotated[Path, typer.Option()] = Path("configs/full.yaml"),
    report: Annotated[
        bool,
        typer.Option("--report/--no-report", help="Write an HTML prediction report with charts."),
    ] = True,
    report_path: Annotated[Path | None, typer.Option(help="Optional HTML report output path.")] = None,
    allow_unknown: Annotated[
        bool,
        typer.Option(
            "--allow-unknown",
            help="Allow unknown team names by using average team strength.",
        ),
    ] = False,
) -> None:
    cfg = load_config(config)
    with model_path(cfg.data.models_dir).open("rb") as fh:
        model: EnsembleModel = pickle.load(fh)
    try:
        prediction = model.predict_match(
            home,
            away,
            date,
            {
                "neutral": parse_bool(neutral),
                "tournament": tournament,
                "allow_unknown": allow_unknown,
            },
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if report:
        prediction["report_path"] = str(write_prediction_report(prediction, report_path))
    json_print(prediction)


@app.command()
def backtest(
    start: Annotated[str, typer.Option(help="Backtest start date, YYYY-MM-DD.")],
    end: Annotated[str, typer.Option(help="Backtest end date, YYYY-MM-DD.")],
    config: Annotated[Path, typer.Option()] = Path("configs/full.yaml"),
) -> None:
    cfg = load_config(config)
    matches = read_matches(cfg.data.processed_path)
    start_date = pd.to_datetime(start).date()
    end_date = pd.to_datetime(end).date()
    train_matches = matches[matches["date"] < start_date]
    test_matches = matches[(matches["date"] >= start_date) & (matches["date"] <= end_date)]

    model_config = {
        **cfg.models.model_dump(),
        "models_dir": cfg.data.models_dir,
    }
    dc_model = DixonColesModel(max_goals=cfg.models.max_goals).fit(train_matches, config=model_config)
    models = {
        "poisson": BaselinePoissonModel(max_goals=cfg.models.max_goals).fit(
            train_matches, config=model_config
        ),
        "dixon_coles": dc_model,
        "xgboost": XGBoostResultModel().fit(
            train_matches,
            config={**model_config, "dixon_coles_model": dc_model},
        ),
        "bayesian": BayesianScoreModel(
            max_goals=cfg.models.max_goals,
            draws=cfg.models.bayesian_draws,
            seed=cfg.models.bayesian_seed,
        ).fit(train_matches, config=model_config),
        "elo": EloFormModel(k=cfg.models.elo_k).fit(train_matches, config=model_config),
    }

    def factory() -> EnsembleModel:
        return EnsembleModel(
            weights=EnsembleWeights(**cfg.ensemble.model_dump()),
            max_goals=cfg.models.max_goals,
        )

    ensemble_report = fixed_split_backtest(
        factory,
        matches,
        start,
        end,
        config=model_config,
    )
    component_reports = {}
    for name, model in models.items():
        predictions = model.predict_batch(test_matches)
        component_reports[name] = evaluate_predictions(test_matches, predictions)
    component_reports["ensemble"] = ensemble_report["metrics"]
    json_print(
        {
            "backtest_metrics": {
                "mode": "fixed_split",
                "train_matches": int(len(train_matches)),
                "test_matches": int(len(test_matches)),
                "models": component_reports,
            }
        }
    )


@app.command("world-cup-holdout")
def world_cup_holdout_command(
    cutoff: Annotated[
        str,
        typer.Option(help="Last date allowed in training data, YYYY-MM-DD."),
    ] = "2026-06-11",
    tournament: Annotated[str, typer.Option(help="Tournament name to evaluate.")] = "FIFA World Cup",
    config: Annotated[Path, typer.Option(help="YAML config path.")] = Path("configs/full.yaml"),
    report: Annotated[
        bool,
        typer.Option("--report/--no-report", help="Write an HTML holdout report."),
    ] = True,
    report_path: Annotated[Path | None, typer.Option(help="Optional HTML report output path.")] = None,
) -> None:
    cfg = load_config(config)
    matches = read_matches(cfg.data.processed_path)

    def factory() -> EnsembleModel:
        return EnsembleModel(weights=cfg.ensemble.normalized(), max_goals=cfg.models.max_goals)

    holdout_report = world_cup_holdout(
        factory,
        matches,
        cutoff=cutoff,
        tournament=tournament,
        config={
            **cfg.models.model_dump(),
            "models_dir": cfg.data.models_dir,
        },
    )
    if report:
        holdout_report["report_path"] = str(write_holdout_report(holdout_report, report_path))
    json_print({"holdout_metrics": holdout_report})


@app.command()
def teams(
    config: Annotated[Path, typer.Option(help="YAML config path.")] = Path("configs/full.yaml"),
    search: Annotated[str | None, typer.Option(help="Case-insensitive team filter.")] = None,
    limit: Annotated[int, typer.Option(help="Maximum number of teams to show.")] = 100,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON instead of a table.")] = False,
) -> None:
    cfg = load_config(config)
    matches = read_matches(cfg.data.processed_path)
    team_names = sorted(set(matches["home_team"]).union(matches["away_team"]))
    if search:
        needle = search.lower()
        team_names = [team for team in team_names if needle in team.lower()]
    team_names = team_names[:limit]
    if json_output:
        json_print({"teams": team_names, "count": len(team_names)})
        return
    table = Table(title="Teams")
    table.add_column("Team")
    for team in team_names:
        table.add_row(team)
    console.print(table)


@app.command("models")
def models_command() -> None:
    json_print(
        {
            "models": {
                "poisson": "Baseline independent Poisson score matrix.",
                "dixon_coles": "Low-score corrected Poisson scoreline model.",
                "elo": "Sequential Elo and rolling-form 1X2 probabilities.",
                "xgboost": "Optional XGBoost 1X2 model, with sklearn/heuristic fallback.",
                "bayesian": "Empirical posterior uncertainty model with cached trace summary.",
                "ensemble": "Default blended prediction model.",
            }
        }
    )


@app.command()
def doctor(
    config: Annotated[Path, typer.Option(help="YAML config path.")] = Path("configs/full.yaml"),
) -> None:
    cfg = load_config(config)
    checks = {
        "config": config.exists(),
        "raw_results": (cfg.data.raw_dir / "results.csv").exists(),
        "raw_shootouts": (cfg.data.raw_dir / "shootouts.csv").exists(),
        "processed_matches": cfg.data.processed_path.exists(),
        "trained_model": model_path(cfg.data.models_dir).exists(),
    }
    json_print({"ok": all(checks.values()), "checks": checks})


@app.command()
def pipeline(
    source: Annotated[
        str,
        typer.Option(help="Local CSV directory or martj42/international_results."),
    ] = "martj42/international_results",
    start: Annotated[str, typer.Option(help="Analysis start date, YYYY-MM-DD.")] = "2010-01-01",
    end: Annotated[str, typer.Option(help="Analysis end date, YYYY-MM-DD.")] = "2026-06-21",
    config: Annotated[Path, typer.Option(help="YAML config path.")] = Path("configs/full.yaml"),
    predict_home: Annotated[str | None, typer.Option(help="Optional home team to predict.")] = None,
    predict_away: Annotated[str | None, typer.Option(help="Optional away team to predict.")] = None,
    predict_date: Annotated[str | None, typer.Option(help="Optional prediction date.")] = None,
    neutral: Annotated[str, typer.Option(help="Neutral venue for optional prediction.")] = "false",
    report: Annotated[
        bool,
        typer.Option("--report/--no-report", help="Write an HTML prediction report when predicting."),
    ] = True,
) -> None:
    cfg = load_config(config)
    copied = ingest_source(source, cfg.data.raw_dir)
    matches = clean_matches(
        load_raw_results(cfg.data.raw_dir),
        load_raw_shootouts(cfg.data.raw_dir),
        load_aliases(cfg.data.aliases_path),
        analysis_start=start,
        analysis_end=end,
    )
    write_matches(matches, cfg.data.processed_path)
    model = EnsembleModel(weights=cfg.ensemble.normalized(), max_goals=cfg.models.max_goals)
    model.fit(
        matches,
        config={
            **cfg.models.model_dump(),
            "models_dir": cfg.data.models_dir,
        },
    )
    cfg.data.models_dir.mkdir(parents=True, exist_ok=True)
    with model_path(cfg.data.models_dir).open("wb") as fh:
        pickle.dump(model, fh)
    payload: dict[str, object] = {
        "copied": [str(path) for path in copied],
        "processed": str(cfg.data.processed_path),
        "matches": int(len(matches)),
        "model": str(model_path(cfg.data.models_dir)),
    }
    if predict_home and predict_away and predict_date:
        prediction = model.predict_match(
            predict_home,
            predict_away,
            predict_date,
            {"neutral": parse_bool(neutral)},
        )
        if report:
            prediction["report_path"] = str(write_prediction_report(prediction))
        payload["prediction"] = prediction
    json_print(payload)


if __name__ == "__main__":
    app()
