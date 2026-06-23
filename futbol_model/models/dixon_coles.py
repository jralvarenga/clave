from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from futbol_model.models.poisson import BaselinePoissonModel
from futbol_model.scoring import independent_poisson_matrix, normalize_matrix, result_probabilities, top_scores


class DixonColesModel(BaselinePoissonModel):
    name = "dixon_coles"

    def __init__(self, max_goals: int = 6) -> None:
        super().__init__(max_goals=max_goals)
        self.rho = -0.05
        self.time_decay_half_life_days = 1095.0

    def fit(
        self,
        matches: pd.DataFrame,
        features: pd.DataFrame | None = None,
        config: dict[str, Any] | None = None,
    ) -> "DixonColesModel":
        super().fit(matches, features, config)
        if config:
            self.time_decay_half_life_days = float(
                config.get("time_decay_half_life_days", self.time_decay_half_life_days)
            )
        if matches.empty:
            return self

        try:
            from scipy.optimize import minimize_scalar

            fitted = self
            latest = pd.to_datetime(matches["date"]).max()
            dates = pd.to_datetime(matches["date"])
            ages = (latest - dates).dt.days.clip(lower=0)
            weights = np.exp(-np.log(2) * ages / max(self.time_decay_half_life_days, 1.0))

            def objective(rho: float) -> float:
                loss = 0.0
                for row, weight in zip(matches.itertuples(index=False), weights, strict=True):
                    home_mu, away_mu = fitted.expected_goals(
                        row.home_team, row.away_team, bool(row.neutral)
                    )
                    matrix = fitted._adjusted_matrix(home_mu, away_mu, rho)
                    prob = matrix[int(row.home_score), int(row.away_score)]
                    loss -= float(weight) * np.log(max(prob, 1e-12))
                return loss

            result = minimize_scalar(objective, bounds=(-0.25, 0.25), method="bounded")
            if result.success and np.isfinite(result.x):
                self.rho = float(result.x)
        except Exception:
            self.rho = -0.05

        attack_mean = float(np.mean(list(self.attack.values()))) if self.attack else 1.0
        if attack_mean:
            self.attack = {team: value / attack_mean for team, value in self.attack.items()}
        return self

    def _tau(self, home_goals: int, away_goals: int, home_mu: float, away_mu: float, rho: float) -> float:
        if home_goals == 0 and away_goals == 0:
            return 1 - (home_mu * away_mu * rho)
        if home_goals == 0 and away_goals == 1:
            return 1 + (home_mu * rho)
        if home_goals == 1 and away_goals == 0:
            return 1 + (away_mu * rho)
        if home_goals == 1 and away_goals == 1:
            return 1 - rho
        return 1.0

    def _adjusted_matrix(self, home_mu: float, away_mu: float, rho: float | None = None) -> np.ndarray:
        rho = self.rho if rho is None else rho
        matrix = independent_poisson_matrix(home_mu, away_mu, self.max_goals)
        adjusted = matrix.copy()
        for home_goals in (0, 1):
            for away_goals in (0, 1):
                adjusted[home_goals, away_goals] *= max(
                    self._tau(home_goals, away_goals, home_mu, away_mu, rho), 0.01
                )
        return normalize_matrix(adjusted)

    def predict_match(
        self,
        home_team: str,
        away_team: str,
        match_date: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        context = context or {}
        home_mu, away_mu = self.expected_goals(home_team, away_team, bool(context.get("neutral", False)))
        matrix = self._adjusted_matrix(home_mu, away_mu)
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
            "rho": self.rho,
        }
