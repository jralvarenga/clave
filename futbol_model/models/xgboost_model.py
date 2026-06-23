from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from futbol_model.models.base import MatchModel
from futbol_model.models.elo import EloFormModel


FEATURE_COLUMNS = [
    "elo_diff",
    "neutral",
    "tournament_weight",
    "home_rolling_goals_scored",
    "home_rolling_goals_conceded",
    "home_rolling_points",
    "home_recent_win_rate",
    "away_rolling_goals_scored",
    "away_rolling_goals_conceded",
    "away_rolling_points",
    "away_recent_win_rate",
    "head_to_head_goal_diff",
    "dc_expected_home_goals",
    "dc_expected_away_goals",
    "dc_home_win",
    "dc_draw",
    "dc_away_win",
    "dc_top_score_probability",
]


class XGBoostResultModel(MatchModel):
    name = "xgboost"

    def __init__(self) -> None:
        self.model: Any | None = None
        self.classes_: np.ndarray = np.array([0, 1, 2])
        self.elo = EloFormModel()
        self.dc_model: Any | None = None
        self.backend = "heuristic"

    def fit(
        self,
        matches: pd.DataFrame,
        features: pd.DataFrame | None = None,
        config: dict[str, Any] | None = None,
    ) -> "XGBoostResultModel":
        self.dc_model = (config or {}).get("dixon_coles_model") if config else None
        rows: list[dict[str, float]] = []
        labels: list[int] = []
        sequential_elo = EloFormModel(k=float((config or {}).get("elo_k", 24.0)))
        for row in matches.sort_values("date").itertuples(index=False):
            context = {"neutral": bool(row.neutral), "tournament": row.tournament}
            rows.append(self._feature_row(row.home_team, row.away_team, str(row.date), context, sequential_elo))
            labels.append(0 if row.home_score > row.away_score else 1 if row.home_score == row.away_score else 2)
            sequential_elo.update(row.home_team, row.away_team, int(row.home_score), int(row.away_score), row.tournament)

        self.elo.fit(matches, config=config)
        if len(set(labels)) < 2 or len(rows) < 8:
            self.backend = "heuristic"
            return self

        x = pd.DataFrame(rows, columns=FEATURE_COLUMNS).fillna(0.0)
        y = np.array(labels)
        try:
            from xgboost import XGBClassifier

            self.model = XGBClassifier(
                objective="multi:softprob",
                num_class=3,
                n_estimators=80,
                max_depth=3,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="mlogloss",
                random_state=42,
            )
            self.model.fit(x, y)
            self.backend = "xgboost"
        except Exception:
            try:
                from sklearn.ensemble import GradientBoostingClassifier

                self.model = GradientBoostingClassifier(random_state=42)
                self.model.fit(x, y)
                self.backend = "sklearn_gradient_boosting"
            except Exception:
                self.model = None
                self.backend = "heuristic"
        return self

    def _feature_row(
        self,
        home_team: str,
        away_team: str,
        match_date: str,
        context: dict[str, Any],
        elo_model: EloFormModel | None = None,
    ) -> dict[str, float]:
        elo_model = elo_model or self.elo
        row = elo_model.features_for_match(
            home_team,
            away_team,
            bool(context.get("neutral", False)),
            context.get("tournament"),
        )
        if self.dc_model is not None:
            dc_prediction = self.dc_model.predict_match(home_team, away_team, match_date, context)
            dc_probs = dc_prediction["probabilities"]
            row.update(
                {
                    "dc_expected_home_goals": float(dc_prediction["expected_home_goals"]),
                    "dc_expected_away_goals": float(dc_prediction["expected_away_goals"]),
                    "dc_home_win": float(dc_probs["home_win"]),
                    "dc_draw": float(dc_probs["draw"]),
                    "dc_away_win": float(dc_probs["away_win"]),
                    "dc_top_score_probability": float(dc_prediction["top_scores"][0]["probability"]),
                }
            )
        else:
            row.update(
                {
                    "dc_expected_home_goals": 1.2,
                    "dc_expected_away_goals": 1.0,
                    "dc_home_win": 0.36,
                    "dc_draw": 0.28,
                    "dc_away_win": 0.36,
                    "dc_top_score_probability": 0.10,
                }
            )
        return {column: float(row.get(column, 0.0)) for column in FEATURE_COLUMNS}

    def predict_match(
        self,
        home_team: str,
        away_team: str,
        match_date: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        context = context or {}
        feature_row = self._feature_row(home_team, away_team, match_date, context)
        if self.model is None:
            return {"model": self.name, **self.elo.predict_match(home_team, away_team, match_date, context)}
        x = pd.DataFrame([feature_row], columns=FEATURE_COLUMNS).fillna(0.0)
        raw_probs = self.model.predict_proba(x)[0]
        probs = np.zeros(3)
        for cls, prob in zip(self.model.classes_, raw_probs, strict=True):
            probs[int(cls)] = prob
        probs = probs / probs.sum()
        return {
            "model": self.name,
            "backend": self.backend,
            "probabilities": {
                "home_win": float(probs[0]),
                "draw": float(probs[1]),
                "away_win": float(probs[2]),
            },
            "features": feature_row,
        }
