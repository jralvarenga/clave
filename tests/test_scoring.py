from __future__ import annotations

import numpy as np

from futbol_model.config import EnsembleWeights
from futbol_model.scoring import independent_poisson_matrix, result_probabilities, top_scores_by_outcome


def test_score_matrix_sums_to_one() -> None:
    matrix = independent_poisson_matrix(1.4, 1.1, max_goals=6)

    assert np.isclose(matrix.sum(), 1.0)


def test_result_probabilities_derive_from_matrix() -> None:
    matrix = independent_poisson_matrix(1.4, 1.1, max_goals=6)
    probs = result_probabilities(matrix)

    assert np.isclose(probs.home_win + probs.draw + probs.away_win, 1.0)
    assert np.isclose(probs.draw, np.trace(matrix))


def test_ensemble_weights_normalize() -> None:
    weights = EnsembleWeights(dixon_coles=4, xgboost=3, bayesian=2, elo=1).normalized()

    assert np.isclose(weights.dixon_coles + weights.xgboost + weights.bayesian + weights.elo, 1.0)


def test_top_scores_by_outcome_returns_conditional_paths() -> None:
    matrix = independent_poisson_matrix(1.4, 1.1, max_goals=6)
    scenarios = top_scores_by_outcome(matrix, n=3)

    assert set(scenarios) == {"home_win", "draw", "away_win"}
    assert scenarios["home_win"][0]["score"].split("-")[0] > scenarios["home_win"][0]["score"].split("-")[1]
    assert scenarios["draw"][0]["score"].split("-")[0] == scenarios["draw"][0]["score"].split("-")[1]
    assert scenarios["away_win"][0]["score"].split("-")[0] < scenarios["away_win"][0]["score"].split("-")[1]
    assert 0 <= scenarios["away_win"][0]["conditional_probability"] <= 1
