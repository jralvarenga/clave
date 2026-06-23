from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def actual_label(home_score: int, away_score: int) -> int:
    return 0 if home_score > away_score else 1 if home_score == away_score else 2


def prediction_probs(prediction: dict[str, Any]) -> np.ndarray:
    probs = prediction["probabilities"]
    return np.array([probs["home_win"], probs["draw"], probs["away_win"]], dtype=float)


def brier_score(y_true: list[int], probabilities: np.ndarray) -> float:
    one_hot = np.eye(3)[np.array(y_true)]
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def calibration_by_bucket(y_true: list[int], probabilities: np.ndarray) -> dict[str, dict[str, float]]:
    buckets: dict[str, dict[str, float]] = {}
    confidences = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    for start in np.arange(0.0, 1.0, 0.2):
        end = start + 0.2
        mask = (confidences >= start) & (confidences < end if end < 1 else confidences <= end)
        if mask.any():
            buckets[f"{start:.1f}-{end:.1f}"] = {
                "count": int(mask.sum()),
                "average_confidence": float(confidences[mask].mean()),
                "accuracy": float(np.mean(predicted[mask] == np.array(y_true)[mask])),
            }
    return buckets


def evaluate_predictions(
    matches: pd.DataFrame,
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    if len(matches) == 0:
        return {}
    y_true = [actual_label(int(row.home_score), int(row.away_score)) for row in matches.itertuples()]
    probs = np.vstack([prediction_probs(prediction) for prediction in predictions])
    predicted = probs.argmax(axis=1)
    actual_scores = [f"{int(row.home_score)}-{int(row.away_score)}" for row in matches.itertuples()]

    exact_hits = []
    top3_hits = []
    for actual, prediction in zip(actual_scores, predictions, strict=True):
        top = prediction.get("top_scores", [])
        exact_hits.append(bool(top and top[0]["score"] == actual))
        top3_hits.append(actual in {item["score"] for item in top[:3]})

    clipped = np.clip(probs, 1e-12, 1.0)
    log_loss = -float(np.mean(np.log(clipped[np.arange(len(y_true)), y_true])))
    return {
        "exact_score_accuracy": float(np.mean(exact_hits)),
        "top3_score_hit_rate": float(np.mean(top3_hits)),
        "result_accuracy": float(np.mean(predicted == np.array(y_true))),
        "multiclass_log_loss": log_loss,
        "brier_score": brier_score(y_true, probs),
        "calibration": calibration_by_bucket(y_true, probs),
    }


def label_name(label: int) -> str:
    return {0: "home_win", 1: "draw", 2: "away_win"}[label]


def world_cup_holdout(
    model_factory: Any,
    matches: pd.DataFrame,
    cutoff: str = "2026-06-11",
    tournament: str = "FIFA World Cup",
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cutoff_date = pd.to_datetime(cutoff).date()
    train = matches[matches["date"] <= cutoff_date].sort_values("date")
    test = matches[
        (matches["date"] > cutoff_date)
        & (matches["tournament"] == tournament)
        & matches["home_score"].notna()
        & matches["away_score"].notna()
    ].sort_values("date")

    model = model_factory()
    model.fit(train, config=config or {})
    predictions = model.predict_batch(test)
    metrics = evaluate_predictions(test, predictions)
    rows = []
    for row, prediction in zip(test.itertuples(index=False), predictions, strict=True):
        actual = actual_label(int(row.home_score), int(row.away_score))
        probs = prediction_probs(prediction)
        predicted = int(probs.argmax())
        actual_score = f"{int(row.home_score)}-{int(row.away_score)}"
        top_scores = prediction.get("top_scores", [])
        rows.append(
            {
                "date": str(row.date),
                "home_team": row.home_team,
                "away_team": row.away_team,
                "actual_score": actual_score,
                "actual_result": label_name(actual),
                "predicted_result": label_name(predicted),
                "result_hit": bool(predicted == actual),
                "most_probable_score": prediction.get("most_probable_score")
                or (top_scores[0]["score"] if top_scores else None),
                "exact_score_hit": bool(top_scores and top_scores[0]["score"] == actual_score),
                "top3_score_hit": actual_score in {item["score"] for item in top_scores[:3]},
                "expected_home_goals": prediction.get("expected_home_goals"),
                "expected_away_goals": prediction.get("expected_away_goals"),
                "expected_total_goals": prediction.get("expected_total_goals"),
                "probabilities": prediction["probabilities"],
                "top_scores": top_scores[:3],
            }
        )
    return {
        "mode": "world_cup_holdout",
        "cutoff": str(cutoff_date),
        "tournament": tournament,
        "train_matches": int(len(train)),
        "test_matches": int(len(test)),
        "test_date_min": str(test["date"].min()) if len(test) else None,
        "test_date_max": str(test["date"].max()) if len(test) else None,
        "metrics": metrics,
        "matches": rows,
    }


def fixed_split_backtest(
    model_factory: Any,
    matches: pd.DataFrame,
    start: str,
    end: str,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    start_date = pd.to_datetime(start).date()
    end_date = pd.to_datetime(end).date()
    train = matches[matches["date"] < start_date]
    test = matches[(matches["date"] >= start_date) & (matches["date"] <= end_date)]
    model = model_factory()
    model.fit(train, config=config or {})
    predictions = model.predict_batch(test)
    return {
        "mode": "fixed_split",
        "train_matches": int(len(train)),
        "test_matches": int(len(test)),
        "metrics": evaluate_predictions(test, predictions),
    }


def rolling_backtest(
    model_factory: Any,
    matches: pd.DataFrame,
    start: str,
    end: str,
    config: dict[str, Any] | None = None,
    max_predictions: int | None = None,
) -> dict[str, Any]:
    start_date = pd.to_datetime(start).date()
    end_date = pd.to_datetime(end).date()
    test = matches[(matches["date"] >= start_date) & (matches["date"] <= end_date)].sort_values("date")
    if max_predictions:
        test = test.head(max_predictions)
    predictions: list[dict[str, Any]] = []
    rows = []
    for row in test.itertuples(index=False):
        train = matches[matches["date"] < row.date]
        model = model_factory()
        model.fit(train, config=config or {})
        predictions.append(
            model.predict_match(
                row.home_team,
                row.away_team,
                str(row.date),
                {"neutral": bool(row.neutral), "tournament": row.tournament},
            )
        )
        rows.append(row._asdict())
    return {
        "mode": "rolling",
        "test_matches": int(len(rows)),
        "metrics": evaluate_predictions(pd.DataFrame(rows), predictions) if rows else {},
    }
