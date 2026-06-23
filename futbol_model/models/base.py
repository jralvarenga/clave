from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


class MatchModel(ABC):
    name: str

    @abstractmethod
    def fit(
        self,
        matches: pd.DataFrame,
        features: pd.DataFrame | None = None,
        config: dict[str, Any] | None = None,
    ) -> "MatchModel":
        raise NotImplementedError

    @abstractmethod
    def predict_match(
        self,
        home_team: str,
        away_team: str,
        match_date: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def predict_batch(self, matches: pd.DataFrame) -> list[dict[str, Any]]:
        predictions: list[dict[str, Any]] = []
        for row in matches.itertuples(index=False):
            predictions.append(
                self.predict_match(
                    row.home_team,
                    row.away_team,
                    str(row.date),
                    {"neutral": bool(getattr(row, "neutral", False)), "tournament": row.tournament},
                )
            )
        return predictions

    def evaluate(self, test_matches: pd.DataFrame) -> dict[str, float]:
        from futbol_model.evaluation import evaluate_predictions

        return evaluate_predictions(test_matches, self.predict_batch(test_matches))
