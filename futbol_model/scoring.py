from __future__ import annotations

from dataclasses import dataclass
from math import exp, factorial

import numpy as np


@dataclass(frozen=True)
class ResultProbabilities:
    home_win: float
    draw: float
    away_win: float

    def as_dict(self) -> dict[str, float]:
        return {
            "home_win": float(self.home_win),
            "draw": float(self.draw),
            "away_win": float(self.away_win),
        }


def poisson_pmf(mu: float, max_goals: int) -> np.ndarray:
    mu = max(float(mu), 1e-6)
    values = np.array([exp(-mu) * mu**k / factorial(k) for k in range(max_goals + 1)])
    return values


def independent_poisson_matrix(home_mu: float, away_mu: float, max_goals: int = 6) -> np.ndarray:
    home = poisson_pmf(home_mu, max_goals)
    away = poisson_pmf(away_mu, max_goals)
    matrix = np.outer(home, away)
    total = matrix.sum()
    if total <= 0 or not np.isfinite(total):
        raise ValueError("Score matrix has invalid probability mass.")
    return matrix / total


def normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    matrix = np.clip(matrix, 0.0, None)
    total = matrix.sum()
    if total <= 0 or not np.isfinite(total):
        raise ValueError("Score matrix has invalid probability mass.")
    return matrix / total


def result_probabilities(matrix: np.ndarray) -> ResultProbabilities:
    matrix = normalize_matrix(matrix)
    home_win = float(np.tril(matrix, k=-1).sum())
    draw = float(np.trace(matrix))
    away_win = float(np.triu(matrix, k=1).sum())
    total = home_win + draw + away_win
    return ResultProbabilities(home_win / total, draw / total, away_win / total)


def top_scores(matrix: np.ndarray, n: int = 5) -> list[dict[str, float | str]]:
    matrix = normalize_matrix(matrix)
    flat_indexes = np.argsort(matrix.ravel())[::-1][:n]
    rows, cols = np.unravel_index(flat_indexes, matrix.shape)
    return [
        {"score": f"{int(home)}-{int(away)}", "probability": float(matrix[home, away])}
        for home, away in zip(rows, cols, strict=True)
    ]


def top_scores_by_outcome(matrix: np.ndarray, n: int = 5) -> dict[str, list[dict[str, float | str]]]:
    matrix = normalize_matrix(matrix)
    masks = {
        "home_win": np.tril(np.ones_like(matrix, dtype=bool), k=-1),
        "draw": np.eye(matrix.shape[0], dtype=bool),
        "away_win": np.triu(np.ones_like(matrix, dtype=bool), k=1),
    }
    scenarios: dict[str, list[dict[str, float | str]]] = {}
    for outcome, mask in masks.items():
        outcome_mass = float(matrix[mask].sum())
        masked = np.where(mask, matrix, -1.0)
        flat_indexes = np.argsort(masked.ravel())[::-1][:n]
        rows, cols = np.unravel_index(flat_indexes, matrix.shape)
        items = []
        for home, away in zip(rows, cols, strict=True):
            absolute = float(matrix[home, away])
            if absolute < 0:
                continue
            items.append(
                {
                    "score": f"{int(home)}-{int(away)}",
                    "probability": absolute,
                    "conditional_probability": (
                        float(absolute / outcome_mass) if outcome_mass > 0 else 0.0
                    ),
                }
            )
        scenarios[outcome] = items
    return scenarios


def matrix_to_jsonable(matrix: np.ndarray) -> list[list[float]]:
    return [[float(value) for value in row] for row in normalize_matrix(matrix)]
