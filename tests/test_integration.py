from __future__ import annotations

import json

import pandas as pd
from typer.testing import CliRunner

from futbol_model.cli import app
from futbol_model.data import clean_matches, write_matches
from futbol_model.evaluation import fixed_split_backtest
from futbol_model.models.ensemble import EnsembleModel


def fixture_matches():
    rows = [
        ("2018-01-01", "Argentina", "France", 2, 1, "Friendly", "Buenos Aires", "Argentina", False),
        ("2018-02-01", "Brazil", "Germany", 1, 1, "Friendly", "Rio de Janeiro", "Brazil", False),
        ("2018-03-01", "France", "Brazil", 0, 2, "Friendly", "Paris", "France", False),
        ("2018-04-01", "Germany", "Argentina", 3, 1, "Friendly", "Berlin", "Germany", False),
        ("2018-05-01", "Argentina", "Brazil", 1, 1, "Copa America", "Santiago", "Chile", True),
        ("2018-06-01", "France", "Germany", 2, 0, "FIFA World Cup", "Moscow", "Russia", True),
        ("2018-07-01", "Brazil", "Argentina", 2, 0, "FIFA World Cup", "Moscow", "Russia", True),
        ("2018-08-01", "Germany", "France", 1, 2, "Friendly", "Munich", "Germany", False),
        ("2018-09-01", "Argentina", "Germany", 2, 2, "Friendly", "Cordoba", "Argentina", False),
        ("2018-10-01", "Brazil", "France", 3, 1, "Friendly", "Sao Paulo", "Brazil", False),
        ("2018-11-01", "France", "Argentina", 1, 0, "Friendly", "Lyon", "France", False),
        ("2018-12-01", "Germany", "Brazil", 0, 1, "Friendly", "Hamburg", "Germany", False),
        ("2019-01-01", "Argentina", "France", 1, 1, "Friendly", "Buenos Aires", "Argentina", False),
        ("2019-02-01", "Brazil", "Germany", 2, 1, "Friendly", "Rio de Janeiro", "Brazil", False),
        ("2019-03-01", "France", "Brazil", 2, 2, "Friendly", "Paris", "France", False),
        ("2019-04-01", "Germany", "Argentina", 1, 0, "Friendly", "Berlin", "Germany", False),
    ]
    results = pd.DataFrame(
        rows,
        columns=[
            "date",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
            "tournament",
            "city",
            "country",
            "neutral",
        ],
    )
    shootouts = pd.DataFrame(
        [{"date": "2018-05-01", "home_team": "Argentina", "away_team": "Brazil", "winner": "Brazil"}]
    )
    return clean_matches(results, shootouts)


def test_full_fixture_train_predict_backtest() -> None:
    matches = fixture_matches()
    model = EnsembleModel(max_goals=6).fit(matches, config={"bayesian_draws": 30})
    prediction = model.predict_match("Argentina", "France", "2019-06-01", {"neutral": True})
    report = fixed_split_backtest(
        lambda: EnsembleModel(max_goals=6),
        matches,
        "2018-11-01",
        "2019-04-01",
        config={"bayesian_draws": 20},
    )

    assert prediction["home_team"] == "Argentina"
    assert "metrics" in report
    assert "multiclass_log_loss" in report["metrics"]


def test_cli_prediction_returns_stable_json_schema(tmp_path) -> None:
    matches_path = tmp_path / "matches.parquet"
    models_dir = tmp_path / "models"
    config_path = tmp_path / "config.yaml"
    write_matches(fixture_matches(), matches_path)
    config_path.write_text(
        f"""
data:
  processed_path: {matches_path}
  models_dir: {models_dir}
models:
  max_goals: 6
  bayesian_draws: 20
ensemble:
  dixon_coles: 0.4
  xgboost: 0.3
  bayesian: 0.2
  elo: 0.1
""",
        encoding="utf-8",
    )

    runner = CliRunner()
    train_result = runner.invoke(app, ["train", "--config", str(config_path)])
    assert train_result.exit_code == 0, train_result.output

    predict_result = runner.invoke(
        app,
        [
            "predict",
            "--home",
            "Argentina",
            "--away",
            "France",
            "--date",
            "2019-06-01",
            "--neutral",
            "true",
            "--config",
            str(config_path),
            "--no-report",
        ],
    )
    assert predict_result.exit_code == 0, predict_result.output
    payload = json.loads(predict_result.output)
    assert payload["home_team"] == "Argentina"
    assert set(payload["probabilities"]) == {"home_win", "draw", "away_win"}
    assert "expected_total_goals" in payload
    assert set(payload["top_scores_by_outcome"]) == {"home_win", "draw", "away_win"}
    assert "report_path" not in payload


def test_cli_prediction_can_write_html_report(tmp_path) -> None:
    matches_path = tmp_path / "matches.parquet"
    models_dir = tmp_path / "models"
    report_path = tmp_path / "prediction.html"
    config_path = tmp_path / "config.yaml"
    write_matches(fixture_matches(), matches_path)
    config_path.write_text(
        f"""
data:
  processed_path: {matches_path}
  models_dir: {models_dir}
models:
  max_goals: 6
  bayesian_draws: 20
ensemble:
  dixon_coles: 0.4
  xgboost: 0.3
  bayesian: 0.2
  elo: 0.1
""",
        encoding="utf-8",
    )

    runner = CliRunner()
    train_result = runner.invoke(app, ["train", "--config", str(config_path)])
    assert train_result.exit_code == 0, train_result.output

    predict_result = runner.invoke(
        app,
        [
            "predict",
            "--home",
            "Argentina",
            "--away",
            "France",
            "--date",
            "2019-06-01",
            "--neutral",
            "true",
            "--config",
            str(config_path),
            "--report-path",
            str(report_path),
        ],
    )
    assert predict_result.exit_code == 0, predict_result.output
    payload = json.loads(predict_result.output)
    assert payload["report_path"] == str(report_path.resolve())
    assert report_path.exists()
    html = report_path.read_text(encoding="utf-8")
    assert "Score Matrix Heatmap" in html
    assert "1X2 Probabilities" in html
    assert "Total xG" in html
    assert "Outcome Score Scenarios" in html


def test_cli_train_through_then_learn_appends_new_matches(tmp_path) -> None:
    matches_path = tmp_path / "matches.parquet"
    models_dir = tmp_path / "models"
    config_path = tmp_path / "config.yaml"
    write_matches(fixture_matches(), matches_path)
    config_path.write_text(
        f"""
data:
  processed_path: {matches_path}
  models_dir: {models_dir}
models:
  max_goals: 6
  bayesian_draws: 20
ensemble:
  dixon_coles: 0.4
  xgboost: 0.0
  bayesian: 0.5
  elo: 0.1
""",
        encoding="utf-8",
    )

    runner = CliRunner()
    train_result = runner.invoke(
        app,
        ["train", "--config", str(config_path), "--through", "2018-06-01"],
    )
    assert train_result.exit_code == 0, train_result.output
    train_payload = json.loads(train_result.output)
    assert train_payload["analysis_end"] == "2018-06-01"

    learn_result = runner.invoke(
        app,
        [
            "learn",
            "--start",
            "2018-07-01",
            "--end",
            "2018-08-01",
            "--config",
            str(config_path),
        ],
    )
    assert learn_result.exit_code == 0, learn_result.output
    learn_payload = json.loads(learn_result.output)["learn_metrics"]
    assert learn_payload["previous_matches"] == 6
    assert learn_payload["new_matches"] == 2
    assert learn_payload["total_matches"] == 8


def test_cli_learn_feedback_missing_file_is_helpful() -> None:
    result = CliRunner().invoke(
        app,
        [
            "learn-feedback",
            "--feedback",
            "data/reports/does-not-exist.json",
        ],
    )

    assert result.exit_code != 0
    assert "Feedback file not found" in result.output
