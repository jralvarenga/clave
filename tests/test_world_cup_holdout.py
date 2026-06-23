from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from futbol_model.config import EnsembleWeights
from futbol_model.cli import app
from futbol_model.data import clean_matches, load_raw_results, load_raw_shootouts, read_matches, write_matches
from futbol_model.evaluation import world_cup_holdout
from futbol_model.models.ensemble import EnsembleModel
from futbol_model.reporting import render_holdout_report


def fixture_holdout_matches() -> pd.DataFrame:
    rows = [
        ("2026-06-10", "Argentina", "France", 2, 1, "Friendly", "Buenos Aires", "Argentina", False),
        ("2026-06-11", "Brazil", "Germany", 1, 0, "Friendly", "Rio de Janeiro", "Brazil", False),
        ("2026-06-12", "Argentina", "Brazil", 1, 1, "FIFA World Cup", "Toronto", "Canada", True),
        ("2026-06-13", "France", "Germany", 0, 2, "FIFA World Cup", "Vancouver", "Canada", True),
        ("2026-06-14", "Brazil", "France", 3, 0, "Friendly", "Sao Paulo", "Brazil", False),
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
    return clean_matches(results)


def test_world_cup_holdout_trains_only_through_cutoff() -> None:
    matches = fixture_holdout_matches()
    report = world_cup_holdout(
        lambda: EnsembleModel(weights=EnsembleWeights(xgboost=0.0), max_goals=6),
        matches,
        cutoff="2026-06-11",
        config={"bayesian_draws": 20},
    )

    assert report["train_matches"] == 2
    assert report["test_matches"] == 2
    assert all(row["date"] > "2026-06-11" for row in report["matches"])
    assert all(row["actual_score"] for row in report["matches"])
    assert "result_accuracy" in report["metrics"]


def test_holdout_report_renders_big_accuracy_and_match_rows() -> None:
    report = world_cup_holdout(
        lambda: EnsembleModel(weights=EnsembleWeights(xgboost=0.0), max_goals=6),
        fixture_holdout_matches(),
        cutoff="2026-06-11",
        config={"bayesian_draws": 20},
    )
    html = render_holdout_report(report)

    assert "General 1X2 Accuracy" in html
    assert "Accuracy By Match" in html
    assert "Argentina vs Brazil" in html
    assert "Holdout JSON" in html


def test_world_cup_holdout_cli_writes_html_report(tmp_path) -> None:
    matches_path = tmp_path / "matches.parquet"
    models_dir = tmp_path / "models"
    config_path = tmp_path / "config.yaml"
    report_path = tmp_path / "holdout.html"
    write_matches(fixture_holdout_matches(), matches_path)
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

    result = CliRunner().invoke(
        app,
        [
            "world-cup-holdout",
            "--cutoff",
            "2026-06-11",
            "--config",
            str(config_path),
            "--report-path",
            str(report_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert report_path.exists()
    assert str(report_path.resolve()) in result.output
    assert "General 1X2 Accuracy" in report_path.read_text(encoding="utf-8")


def test_world_cup_holdout_local_martj42_data_if_available() -> None:
    processed_path = Path("data/processed/matches.parquet")
    raw_path = Path("data/raw/international_results/results.csv")
    if not processed_path.exists() or not raw_path.exists():
        pytest.skip("martj42 local data has not been ingested/cleaned")

    matches = read_matches(processed_path)
    report = world_cup_holdout(
        lambda: EnsembleModel(max_goals=6),
        matches,
        cutoff="2026-06-11",
        config={"bayesian_draws": 40},
    )

    raw = load_raw_results(raw_path.parent)
    raw_shootouts = load_raw_shootouts(raw_path.parent)
    raw_cleaned = clean_matches(raw, raw_shootouts, analysis_start="2010-01-01", analysis_end="2026-06-21")
    expected = raw_cleaned[
        (raw_cleaned["date"] > pd.to_datetime("2026-06-11").date())
        & (raw_cleaned["tournament"] == "FIFA World Cup")
    ]

    assert report["train_matches"] > 0
    assert report["test_matches"] == len(expected)
    assert report["test_matches"] > 0
    assert 0 <= report["metrics"]["result_accuracy"] <= 1
