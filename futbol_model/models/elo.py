from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

import numpy as np
import pandas as pd

from futbol_model.models.base import MatchModel


TOURNAMENT_WEIGHTS = {
    "FIFA World Cup": 1.8,
    "UEFA Euro": 1.5,
    "Copa América": 1.5,
    "Copa America": 1.5,
    "African Cup of Nations": 1.4,
    "AFC Asian Cup": 1.4,
    "CONCACAF Championship": 1.3,
    "CONCACAF Gold Cup": 1.3,
    "Friendly": 0.8,
}


class EloFormModel(MatchModel):
    name = "elo"

    def __init__(self, k: float = 24.0) -> None:
        self.k = k
        self.ratings: dict[str, float] = {}
        self.form: dict[str, deque[tuple[int, int, float]]] = {}
        self.head_to_head: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)

    def fit(
        self,
        matches: pd.DataFrame,
        features: pd.DataFrame | None = None,
        config: dict[str, Any] | None = None,
    ) -> "EloFormModel":
        if config:
            self.k = float(config.get("elo_k", self.k))
        self.ratings = {}
        self.form = {}
        self.head_to_head = defaultdict(list)
        for row in matches.sort_values("date").itertuples(index=False):
            self.update(row.home_team, row.away_team, int(row.home_score), int(row.away_score), row.tournament)
        return self

    def expected_home_score(self, home_team: str, away_team: str, neutral: bool = False) -> float:
        home_bonus = 0.0 if neutral else 55.0
        diff = self.ratings.get(home_team, 1500.0) + home_bonus - self.ratings.get(away_team, 1500.0)
        return 1.0 / (1.0 + 10 ** (-diff / 400.0))

    def update(
        self,
        home_team: str,
        away_team: str,
        home_score: int,
        away_score: int,
        tournament: str,
    ) -> None:
        actual = 1.0 if home_score > away_score else 0.5 if home_score == away_score else 0.0
        expected = self.expected_home_score(home_team, away_team)
        margin = max(abs(home_score - away_score), 1)
        weight = TOURNAMENT_WEIGHTS.get(str(tournament), 1.0)
        delta = self.k * weight * np.log1p(margin) * (actual - expected)
        self.ratings[home_team] = self.ratings.get(home_team, 1500.0) + float(delta)
        self.ratings[away_team] = self.ratings.get(away_team, 1500.0) - float(delta)
        home_points = 3.0 if actual == 1.0 else 1.0 if actual == 0.5 else 0.0
        away_points = 3.0 if actual == 0.0 else 1.0 if actual == 0.5 else 0.0
        self.form.setdefault(home_team, deque(maxlen=8)).append((home_score, away_score, home_points))
        self.form.setdefault(away_team, deque(maxlen=8)).append((away_score, home_score, away_points))
        self.head_to_head[tuple(sorted((home_team, away_team)))].append((home_score, away_score))

    def team_form(self, team: str) -> dict[str, float]:
        rows = list(self.form.get(team, []))
        if not rows:
            return {
                "rolling_goals_scored": 1.2,
                "rolling_goals_conceded": 1.2,
                "rolling_points": 1.0,
                "recent_win_rate": 0.33,
            }
        return {
            "rolling_goals_scored": float(np.mean([row[0] for row in rows])),
            "rolling_goals_conceded": float(np.mean([row[1] for row in rows])),
            "rolling_points": float(np.mean([row[2] for row in rows])),
            "recent_win_rate": float(np.mean([1.0 if row[2] == 3 else 0.0 for row in rows])),
        }

    def features_for_match(
        self,
        home_team: str,
        away_team: str,
        neutral: bool,
        tournament: str | None = None,
    ) -> dict[str, float]:
        home_form = self.team_form(home_team)
        away_form = self.team_form(away_team)
        pair = tuple(sorted((home_team, away_team)))
        h2h = self.head_to_head[pair][-5:]
        h2h_home_goal_diff = 0.0
        if h2h:
            h2h_home_goal_diff = float(np.mean([home - away for home, away in h2h]))
        return {
            "elo_diff": float(
                self.ratings.get(home_team, 1500.0)
                - self.ratings.get(away_team, 1500.0)
                + (0 if neutral else 55)
            ),
            "neutral": float(neutral),
            "tournament_weight": TOURNAMENT_WEIGHTS.get(str(tournament), 1.0),
            "home_rolling_goals_scored": home_form["rolling_goals_scored"],
            "home_rolling_goals_conceded": home_form["rolling_goals_conceded"],
            "home_rolling_points": home_form["rolling_points"],
            "home_recent_win_rate": home_form["recent_win_rate"],
            "away_rolling_goals_scored": away_form["rolling_goals_scored"],
            "away_rolling_goals_conceded": away_form["rolling_goals_conceded"],
            "away_rolling_points": away_form["rolling_points"],
            "away_recent_win_rate": away_form["recent_win_rate"],
            "head_to_head_goal_diff": h2h_home_goal_diff,
        }

    def predict_match(
        self,
        home_team: str,
        away_team: str,
        match_date: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        context = context or {}
        neutral = bool(context.get("neutral", False))
        expected = self.expected_home_score(home_team, away_team, neutral)
        draw = float(np.clip(0.28 - abs(expected - 0.5) * 0.18, 0.16, 0.30))
        remaining = 1.0 - draw
        home_win = float(remaining * expected)
        away_win = float(remaining * (1.0 - expected))
        total = home_win + draw + away_win
        return {
            "model": self.name,
            "probabilities": {
                "home_win": home_win / total,
                "draw": draw / total,
                "away_win": away_win / total,
            },
            "features": self.features_for_match(
                home_team,
                away_team,
                neutral,
                context.get("tournament"),
            ),
        }
