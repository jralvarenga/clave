from __future__ import annotations

import pandas as pd

from futbol_model.data import clean_matches, normalize_team


def sample_results() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": "2018-01-01",
                "home_team": "Argentina",
                "away_team": "France",
                "home_score": 2,
                "away_score": 1,
                "tournament": "Friendly",
                "city": "Buenos Aires",
                "country": "Argentina",
                "neutral": False,
            },
            {
                "date": "2018-05-01",
                "home_team": "Argentina",
                "away_team": "Brazil",
                "home_score": 1,
                "away_score": 1,
                "tournament": "Copa America",
                "city": "Santiago",
                "country": "Chile",
                "neutral": True,
            },
            {
                "date": "2018-07-01",
                "home_team": "Brazil",
                "away_team": "Argentina",
                "home_score": 2,
                "away_score": 0,
                "tournament": "FIFA World Cup",
                "city": "Moscow",
                "country": "Russia",
                "neutral": True,
            },
        ]
    )


def sample_shootouts() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": "2018-05-01",
                "home_team": "Argentina",
                "away_team": "Brazil",
                "winner": "Brazil",
            }
        ]
    )


def test_date_filtering_excludes_future_matches() -> None:
    cleaned = clean_matches(
        sample_results(),
        sample_shootouts(),
        analysis_start="2018-01-01",
        analysis_end="2019-12-31",
        prediction_date="2018-06-01",
    )

    assert cleaned["date"].max() < pd.to_datetime("2018-06-01").date()


def test_alias_normalization_is_deterministic() -> None:
    aliases = {"USA": "United States", "U.S.A.": "United States"}

    assert normalize_team("USA", aliases) == "United States"
    assert normalize_team("U.S.A.", aliases) == "United States"
    assert normalize_team(" France ", aliases) == "France"


def test_shootouts_do_not_alter_scores() -> None:
    cleaned = clean_matches(sample_results(), sample_shootouts())
    shootout_row = cleaned[cleaned["has_shootout"]].iloc[0]

    assert shootout_row["home_score"] == 1
    assert shootout_row["away_score"] == 1
    assert shootout_row["shootout_winner"] == "Brazil"
