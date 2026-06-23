from __future__ import annotations

import numpy as np
import pandas as pd

from futbol_model.data import clean_matches
from futbol_model.models.bayesian import BayesianScoreModel
from futbol_model.models.dixon_coles import DixonColesModel
from futbol_model.models.elo import EloFormModel
from futbol_model.models.ensemble import EnsembleModel
from futbol_model.models.xgboost_model import XGBoostResultModel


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


def assert_valid_probs(probabilities: dict[str, float]) -> None:
    assert set(probabilities) == {"home_win", "draw", "away_win"}
    assert all(0 <= value <= 1 for value in probabilities.values())
    assert np.isclose(sum(probabilities.values()), 1.0)


def test_elo_updates_use_only_previous_matches() -> None:
    matches = fixture_matches()
    elo = EloFormModel()
    first = matches.iloc[0]

    before = elo.predict_match(
        first.home_team,
        first.away_team,
        str(first.date),
        {"neutral": bool(first.neutral), "tournament": first.tournament},
    )
    elo.fit(matches.head(1))
    after = elo.predict_match(
        first.home_team,
        first.away_team,
        str(first.date),
        {"neutral": bool(first.neutral), "tournament": first.tournament},
    )

    assert before["probabilities"] != after["probabilities"]


def test_dixon_coles_optimizer_returns_finite_parameters() -> None:
    model = DixonColesModel(max_goals=6).fit(fixture_matches())
    prediction = model.predict_match("Argentina", "France", "2019-06-01", {"neutral": True})

    assert np.isfinite(model.rho)
    assert np.isclose(prediction["score_matrix"].sum(), 1.0)
    assert_valid_probs(prediction["probabilities"])


def test_xgboost_predict_returns_valid_distribution() -> None:
    matches = fixture_matches()
    dc = DixonColesModel().fit(matches)
    model = XGBoostResultModel().fit(matches, config={"dixon_coles_model": dc})
    prediction = model.predict_match("Argentina", "France", "2019-06-01", {"neutral": True})

    assert_valid_probs(prediction["probabilities"])


def test_bayesian_tiny_sample_returns_intervals() -> None:
    model = BayesianScoreModel(draws=30, seed=7).fit(fixture_matches(), config={"bayesian_draws": 30})
    prediction = model.predict_match("Argentina", "France", "2019-06-01", {"neutral": True})

    assert np.isclose(prediction["score_matrix"].sum(), 1.0)
    assert "bayesian_intervals" in prediction
    assert_valid_probs(prediction["probabilities"])


def test_ensemble_prediction_schema_and_probabilities() -> None:
    model = EnsembleModel(max_goals=6).fit(fixture_matches(), config={"bayesian_draws": 30})
    prediction = model.predict_match("Argentina", "France", "2019-06-01", {"neutral": True})

    assert prediction["most_probable_score"]
    assert np.isclose(np.array(prediction["score_matrix"]).sum(), 1.0)
    assert np.isclose(
        prediction["expected_total_goals"],
        prediction["expected_home_goals"] + prediction["expected_away_goals"],
    )
    assert set(prediction["top_scores_by_outcome"]) == {"home_win", "draw", "away_win"}
    assert_valid_probs(prediction["probabilities"])
    assert "backtest_metrics" not in prediction
    assert "model_metrics" in prediction


def test_ensemble_rejects_unknown_team_names_with_suggestions() -> None:
    model = EnsembleModel(max_goals=6).fit(fixture_matches(), config={"bayesian_draws": 30})

    try:
        model.predict_match("Argntina", "France", "2019-06-01", {"neutral": True})
    except ValueError as exc:
        assert "Argntina" in str(exc)
        assert "Argentina" in str(exc)
    else:
        raise AssertionError("Expected unknown team validation to fail.")


def test_ensemble_result_calibration_can_boost_draw_probability() -> None:
    model = EnsembleModel(max_goals=6).fit(
        fixture_matches(),
        config={
            "bayesian_draws": 30,
            "calibration": {
                "enabled": True,
                "result_temperature": 1.0,
                "home_multiplier": 1.0,
                "draw_multiplier": 2.0,
                "away_multiplier": 1.0,
            },
        },
    )

    raw = {"home_win": 0.45, "draw": 0.25, "away_win": 0.30}
    calibrated = model._calibrate_probabilities(raw)

    assert calibrated["draw"] > raw["draw"]
    assert np.isclose(sum(calibrated.values()), 1.0)


def test_ensemble_incremental_update_appends_only_unseen_matches() -> None:
    matches = fixture_matches()
    model = EnsembleModel(max_goals=6).fit(matches.head(10), config={"bayesian_draws": 20})
    report = model.update(matches.iloc[8:12], config={"bayesian_draws": 20})

    assert report["updated"] is True
    assert report["previous_matches"] == 10
    assert report["new_matches"] == 2
    assert report["skipped_existing_matches"] == 2
    assert len(model.training_matches) == 12
    assert model.analysis_window["end"] == str(matches.iloc[11]["date"])
