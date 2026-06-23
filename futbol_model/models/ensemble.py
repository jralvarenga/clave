from __future__ import annotations

from difflib import get_close_matches
from typing import Any

import numpy as np
import pandas as pd

from futbol_model.config import EnsembleWeights
from futbol_model.models.base import MatchModel
from futbol_model.models.bayesian import BayesianScoreModel
from futbol_model.models.dixon_coles import DixonColesModel
from futbol_model.models.elo import EloFormModel
from futbol_model.models.xgboost_model import XGBoostResultModel
from futbol_model.scoring import (
    matrix_to_jsonable,
    normalize_matrix,
    result_probabilities,
    top_scores,
    top_scores_by_outcome,
)


class EnsembleModel(MatchModel):
    name = "ensemble"

    def __init__(self, weights: EnsembleWeights | None = None, max_goals: int = 6) -> None:
        self.weights = (weights or EnsembleWeights()).normalized()
        self.max_goals = max_goals
        self.dixon_coles = DixonColesModel(max_goals=max_goals)
        self.elo = EloFormModel()
        self.xgboost = XGBoostResultModel()
        self.bayesian = BayesianScoreModel(max_goals=max_goals)
        self.backtest_metrics: dict[str, Any] = {}
        self.analysis_window: dict[str, str] = {}
        self.known_teams: list[str] = []

    def fit(
        self,
        matches: pd.DataFrame,
        features: pd.DataFrame | None = None,
        config: dict[str, Any] | None = None,
    ) -> "EnsembleModel":
        config = config or {}
        self.max_goals = int(config.get("max_goals", self.max_goals))
        self.analysis_window = {
            "start": str(matches["date"].min()) if not matches.empty else "",
            "end": str(matches["date"].max()) if not matches.empty else "",
        }
        self.known_teams = sorted(set(matches["home_team"]).union(matches["away_team"]))
        self.dixon_coles.fit(matches, config=config)
        self.elo.fit(matches, config=config)
        self.bayesian.fit(matches, config=config)
        self.xgboost.fit(matches, config={**config, "dixon_coles_model": self.dixon_coles})
        return self

    def predict_match(
        self,
        home_team: str,
        away_team: str,
        match_date: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        context = context or {}
        if not context.get("allow_unknown", False):
            self.validate_teams(home_team, away_team)
        dc = self.dixon_coles.predict_match(home_team, away_team, match_date, context)
        bayes = self.bayesian.predict_match(home_team, away_team, match_date, context)
        xgb = self.xgboost.predict_match(home_team, away_team, match_date, context)
        elo = self.elo.predict_match(home_team, away_team, match_date, context)

        base_score_matrix = normalize_matrix(
            self.weights.dixon_coles * dc["score_matrix"]
            + self.weights.bayesian * bayes["score_matrix"]
        )

        blended_probs = {
            key: (
                self.weights.dixon_coles * dc["probabilities"][key]
                + self.weights.xgboost * xgb["probabilities"][key]
                + self.weights.bayesian * bayes["probabilities"][key]
                + self.weights.elo * elo["probabilities"][key]
            )
            for key in ("home_win", "draw", "away_win")
        }
        total = sum(blended_probs.values())
        blended_probs = {key: float(value / total) for key, value in blended_probs.items()}
        score_matrix = self._reconcile_matrix_to_probabilities(base_score_matrix, blended_probs)
        matrix_probs = result_probabilities(score_matrix).as_dict()
        expected_home_goals = float(
            self.weights.dixon_coles * dc["expected_home_goals"]
            + self.weights.bayesian * bayes["expected_home_goals"]
        ) / max(self.weights.dixon_coles + self.weights.bayesian, 1e-9)
        expected_away_goals = float(
            self.weights.dixon_coles * dc["expected_away_goals"]
            + self.weights.bayesian * bayes["expected_away_goals"]
        ) / max(self.weights.dixon_coles + self.weights.bayesian, 1e-9)

        return {
            "home_team": home_team,
            "away_team": away_team,
            "match_date": match_date,
            "analysis_window": self.analysis_window,
            "expected_home_goals": expected_home_goals,
            "expected_away_goals": expected_away_goals,
            "expected_total_goals": expected_home_goals + expected_away_goals,
            "most_probable_score": top_scores(score_matrix, 1)[0]["score"],
            "top_scores": top_scores(score_matrix),
            "top_scores_by_outcome": top_scores_by_outcome(score_matrix),
            "score_matrix": matrix_to_jsonable(score_matrix),
            "probabilities": matrix_probs,
            "matrix_probabilities": matrix_probs,
            "raw_blended_probabilities": blended_probs,
            "bayesian_intervals": bayes["bayesian_intervals"],
            "model_metrics": self.backtest_metrics,
            "model_versions": {
                "dixon_coles": {"rho": dc["rho"]},
                "xgboost": {"backend": xgb.get("backend", "heuristic")},
                "bayesian": bayes["trace_summary"],
                "elo": {"k": self.elo.k},
            },
        }

    def component_models(self) -> dict[str, MatchModel]:
        return {
            "poisson_like_dixon_coles": self.dixon_coles,
            "dixon_coles": self.dixon_coles,
            "xgboost": self.xgboost,
            "bayesian": self.bayesian,
            "elo": self.elo,
            "ensemble": self,
        }

    def _reconcile_matrix_to_probabilities(
        self,
        matrix: np.ndarray,
        probabilities: dict[str, float],
    ) -> np.ndarray:
        matrix = normalize_matrix(matrix)
        adjusted = matrix.copy()
        masks = {
            "home_win": np.tril(np.ones_like(matrix, dtype=bool), k=-1),
            "draw": np.eye(matrix.shape[0], dtype=bool),
            "away_win": np.triu(np.ones_like(matrix, dtype=bool), k=1),
        }
        for key, mask in masks.items():
            current = float(adjusted[mask].sum())
            target = float(probabilities[key])
            if current > 0:
                adjusted[mask] *= target / current
        return normalize_matrix(adjusted)

    def validate_teams(self, home_team: str, away_team: str) -> None:
        known_teams = getattr(self, "known_teams", [])
        if not known_teams:
            return
        missing = [team for team in (home_team, away_team) if team not in known_teams]
        if not missing:
            return
        details = []
        for team in missing:
            suggestions = get_close_matches(team, known_teams, n=5, cutoff=0.45)
            suffix = f" Suggestions: {', '.join(suggestions)}." if suggestions else ""
            details.append(f"{team!r} is not in the trained team list.{suffix}")
        raise ValueError(" ".join(details))
