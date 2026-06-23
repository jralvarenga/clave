from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from futbol_model.models.base import MatchModel
from futbol_model.scoring import independent_poisson_matrix, result_probabilities, top_scores


class BaselinePoissonModel(MatchModel):
    name = "poisson"

    def __init__(self, max_goals: int = 6) -> None:
        self.max_goals = max_goals
        self.global_home_goals = 1.35
        self.global_away_goals = 1.10
        self.home_advantage = 1.0
        self.neutral_adjustment = 0.92
        self.attack: dict[str, float] = {}
        self.defense: dict[str, float] = {}

    def fit(
        self,
        matches: pd.DataFrame,
        features: pd.DataFrame | None = None,
        config: dict[str, Any] | None = None,
    ) -> "BaselinePoissonModel":
        if config:
            self.max_goals = int(config.get("max_goals", self.max_goals))
        if matches.empty:
            return self

        matches = matches.copy()
        self.global_home_goals = float(matches["home_score"].mean())
        self.global_away_goals = float(matches["away_score"].mean())
        global_goals = max(float(pd.concat([matches["home_score"], matches["away_score"]]).mean()), 0.2)
        self.home_advantage = max(self.global_home_goals / max(self.global_away_goals, 0.2), 0.2)

        teams = sorted(set(matches["home_team"]).union(matches["away_team"]))
        for team in teams:
            home_rows = matches[matches["home_team"] == team]
            away_rows = matches[matches["away_team"] == team]
            scored = pd.concat([home_rows["home_score"], away_rows["away_score"]])
            conceded = pd.concat([home_rows["away_score"], away_rows["home_score"]])
            self.attack[team] = float((scored.sum() + global_goals) / (len(scored) + 1) / global_goals)
            self.defense[team] = float((conceded.sum() + global_goals) / (len(conceded) + 1) / global_goals)
        return self

    def expected_goals(
        self,
        home_team: str,
        away_team: str,
        neutral: bool = False,
    ) -> tuple[float, float]:
        base_home = max((self.global_home_goals + self.global_away_goals) / 2, 0.2)
        base_away = max(self.global_away_goals, 0.2)
        home_attack = self.attack.get(home_team, 1.0)
        away_attack = self.attack.get(away_team, 1.0)
        home_defense = self.defense.get(home_team, 1.0)
        away_defense = self.defense.get(away_team, 1.0)
        home_factor = 1.0 if neutral else self.home_advantage
        if neutral:
            home_factor *= self.neutral_adjustment
        home_mu = base_home * home_attack * away_defense * home_factor
        away_mu = base_away * away_attack * home_defense
        return float(np.clip(home_mu, 0.05, 6.0)), float(np.clip(away_mu, 0.05, 6.0))

    def predict_match(
        self,
        home_team: str,
        away_team: str,
        match_date: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        context = context or {}
        home_mu, away_mu = self.expected_goals(home_team, away_team, bool(context.get("neutral", False)))
        matrix = independent_poisson_matrix(home_mu, away_mu, self.max_goals)
        probs = result_probabilities(matrix)
        return {
            "model": self.name,
            "home_team": home_team,
            "away_team": away_team,
            "match_date": match_date,
            "expected_home_goals": home_mu,
            "expected_away_goals": away_mu,
            "score_matrix": matrix,
            "probabilities": probs.as_dict(),
            "top_scores": top_scores(matrix),
        }
