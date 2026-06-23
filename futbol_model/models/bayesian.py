from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from futbol_model.models.poisson import BaselinePoissonModel
from futbol_model.scoring import independent_poisson_matrix, normalize_matrix, result_probabilities, top_scores


class BayesianScoreModel(BaselinePoissonModel):
    name = "bayesian"

    def __init__(self, max_goals: int = 6, draws: int = 500, seed: int = 42) -> None:
        super().__init__(max_goals=max_goals)
        self.draws = draws
        self.seed = seed
        self.trace_summary: dict[str, Any] = {}
        self.models_dir: Path | None = None

    def fit(
        self,
        matches: pd.DataFrame,
        features: pd.DataFrame | None = None,
        config: dict[str, Any] | None = None,
    ) -> "BayesianScoreModel":
        super().fit(matches, features, config)
        if config:
            self.draws = int(config.get("bayesian_draws", self.draws))
            self.seed = int(config.get("bayesian_seed", self.seed))
            models_dir = config.get("models_dir")
            self.models_dir = Path(models_dir) if models_dir else None
        self.trace_summary = {
            "backend": "empirical_posterior",
            "draws": self.draws,
            "teams": len(self.attack),
        }
        if self.models_dir:
            self.models_dir.mkdir(parents=True, exist_ok=True)
            (self.models_dir / "bayesian_trace_summary.json").write_text(
                pd.Series(self.trace_summary).to_json(),
                encoding="utf-8",
            )
        return self

    def posterior_expected_goals(
        self,
        home_team: str,
        away_team: str,
        neutral: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        digest = hashlib.sha256(f"{home_team}|{away_team}|{neutral}".encode("utf-8")).hexdigest()
        offset = int(digest[:8], 16) % 10_000
        rng = np.random.default_rng(self.seed + offset)
        home_mu, away_mu = self.expected_goals(home_team, away_team, neutral)
        sigma = 0.18
        home_draws = rng.lognormal(mean=np.log(home_mu), sigma=sigma, size=max(self.draws, 20))
        away_draws = rng.lognormal(mean=np.log(away_mu), sigma=sigma, size=max(self.draws, 20))
        return np.clip(home_draws, 0.05, 7.0), np.clip(away_draws, 0.05, 7.0)

    def predict_match(
        self,
        home_team: str,
        away_team: str,
        match_date: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        context = context or {}
        neutral = bool(context.get("neutral", False))
        home_draws, away_draws = self.posterior_expected_goals(home_team, away_team, neutral)
        matrices = [
            independent_poisson_matrix(home_mu, away_mu, self.max_goals)
            for home_mu, away_mu in zip(home_draws, away_draws, strict=True)
        ]
        matrix = normalize_matrix(np.mean(matrices, axis=0))
        probs = result_probabilities(matrix)
        probability_draws = np.array([list(result_probabilities(m).as_dict().values()) for m in matrices])
        intervals = {
            "expected_home_goals": {
                "p05": float(np.quantile(home_draws, 0.05)),
                "p50": float(np.quantile(home_draws, 0.50)),
                "p95": float(np.quantile(home_draws, 0.95)),
            },
            "expected_away_goals": {
                "p05": float(np.quantile(away_draws, 0.05)),
                "p50": float(np.quantile(away_draws, 0.50)),
                "p95": float(np.quantile(away_draws, 0.95)),
            },
            "probabilities": {
                "home_win": {
                    "p05": float(np.quantile(probability_draws[:, 0], 0.05)),
                    "p50": float(np.quantile(probability_draws[:, 0], 0.50)),
                    "p95": float(np.quantile(probability_draws[:, 0], 0.95)),
                },
                "draw": {
                    "p05": float(np.quantile(probability_draws[:, 1], 0.05)),
                    "p50": float(np.quantile(probability_draws[:, 1], 0.50)),
                    "p95": float(np.quantile(probability_draws[:, 1], 0.95)),
                },
                "away_win": {
                    "p05": float(np.quantile(probability_draws[:, 2], 0.05)),
                    "p50": float(np.quantile(probability_draws[:, 2], 0.50)),
                    "p95": float(np.quantile(probability_draws[:, 2], 0.95)),
                },
            },
        }
        return {
            "model": self.name,
            "home_team": home_team,
            "away_team": away_team,
            "match_date": match_date,
            "expected_home_goals": float(np.mean(home_draws)),
            "expected_away_goals": float(np.mean(away_draws)),
            "score_matrix": matrix,
            "probabilities": probs.as_dict(),
            "top_scores": top_scores(matrix),
            "bayesian_intervals": intervals,
            "trace_summary": self.trace_summary,
        }
