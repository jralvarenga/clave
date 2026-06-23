from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

import pandas as pd
import yaml


REQUIRED_RESULTS_COLUMNS = {
    "date",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
    "tournament",
    "city",
    "country",
    "neutral",
}

MARTJ42_REPO = "martj42/international_results"
MARTJ42_RAW_BASE = "https://raw.githubusercontent.com/martj42/international_results/master"
MARTJ42_FILES = ("results.csv", "goalscorers.csv", "shootouts.csv", "former_names.csv")


def ingest_source(source: str | Path, destination: str | Path) -> list[Path]:
    source_text = str(source)
    destination_path = Path(destination)
    destination_path.mkdir(parents=True, exist_ok=True)
    if _is_martj42_source(source_text):
        return download_martj42_dataset(destination_path)

    source_path = Path(source)
    copied: list[Path] = []
    for name in ("results.csv", "goalscorers.csv", "shootouts.csv"):
        src = source_path / name
        if src.exists():
            dst = destination_path / name
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            copied.append(dst)
    if not copied:
        raise FileNotFoundError(f"No expected CSV inputs found in {source_path}")
    return copied


def _is_martj42_source(source: str) -> bool:
    normalized = source.strip().removesuffix(".git")
    return normalized in {
        MARTJ42_REPO,
        f"https://github.com/{MARTJ42_REPO}",
        f"git@github.com:{MARTJ42_REPO}",
    }


def download_martj42_dataset(destination: str | Path) -> list[Path]:
    destination_path = Path(destination)
    destination_path.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for name in MARTJ42_FILES:
        url = f"{MARTJ42_RAW_BASE}/{name}"
        output = destination_path / name
        with urllib.request.urlopen(url, timeout=60) as response:
            output.write_bytes(response.read())
        downloaded.append(output)
    return downloaded


def load_aliases(path: str | Path | None) -> dict[str, str]:
    if path is None:
        return {}
    alias_path = Path(path)
    if not alias_path.exists():
        return {}
    with alias_path.open("r", encoding="utf-8") as fh:
        payload = yaml.safe_load(fh) or {}
    if "aliases" in payload:
        payload = payload["aliases"]
    return {str(key).strip(): str(value).strip() for key, value in payload.items()}


def normalize_team(value: str, aliases: dict[str, str]) -> str:
    cleaned = str(value).strip()
    return aliases.get(cleaned, cleaned)


def load_raw_results(raw_dir: str | Path) -> pd.DataFrame:
    path = Path(raw_dir) / "results.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing results.csv at {path}")
    results = pd.read_csv(path)
    missing = REQUIRED_RESULTS_COLUMNS - set(results.columns)
    if missing:
        raise ValueError(f"results.csv missing columns: {sorted(missing)}")
    return results


def load_raw_shootouts(raw_dir: str | Path) -> pd.DataFrame:
    path = Path(raw_dir) / "shootouts.csv"
    if not path.exists():
        return pd.DataFrame(columns=["date", "home_team", "away_team", "winner"])
    shootouts = pd.read_csv(path)
    expected = {"date", "home_team", "away_team", "winner"}
    missing = expected - set(shootouts.columns)
    if missing:
        raise ValueError(f"shootouts.csv missing columns: {sorted(missing)}")
    return shootouts


def load_raw_goalscorers(raw_dir: str | Path) -> pd.DataFrame:
    path = Path(raw_dir) / "goalscorers.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def clean_matches(
    results: pd.DataFrame,
    shootouts: pd.DataFrame | None = None,
    aliases: dict[str, str] | None = None,
    analysis_start: str | None = None,
    analysis_end: str | None = None,
    prediction_date: str | None = None,
) -> pd.DataFrame:
    aliases = aliases or {}
    matches = results.copy()
    matches["date"] = pd.to_datetime(matches["date"], errors="raise").dt.date
    matches["home_team"] = matches["home_team"].map(lambda value: normalize_team(value, aliases))
    matches["away_team"] = matches["away_team"].map(lambda value: normalize_team(value, aliases))

    if analysis_start:
        start = pd.to_datetime(analysis_start).date()
        matches = matches[matches["date"] >= start]
    if analysis_end:
        end = pd.to_datetime(analysis_end).date()
        matches = matches[matches["date"] <= end]
    if prediction_date:
        cutoff = pd.to_datetime(prediction_date).date()
        matches = matches[matches["date"] < cutoff]

    matches["home_score"] = matches["home_score"].astype("Int64")
    matches["away_score"] = matches["away_score"].astype("Int64")

    invalid_scores = (
        matches["home_score"].isna()
        | matches["away_score"].isna()
        | (matches["home_score"] < 0)
        | (matches["away_score"] < 0)
    )
    if invalid_scores.any():
        raise ValueError("Scores must be non-negative integers after date filtering.")

    matches["neutral"] = matches["neutral"].astype(bool)

    if shootouts is None or shootouts.empty:
        matches["has_shootout"] = False
        matches["shootout_winner"] = pd.NA
    else:
        shootout_meta = shootouts.copy()
        shootout_meta["date"] = pd.to_datetime(shootout_meta["date"], errors="raise").dt.date
        shootout_meta["home_team"] = shootout_meta["home_team"].map(
            lambda value: normalize_team(value, aliases)
        )
        shootout_meta["away_team"] = shootout_meta["away_team"].map(
            lambda value: normalize_team(value, aliases)
        )
        shootout_meta["winner"] = shootout_meta["winner"].map(lambda value: normalize_team(value, aliases))
        shootout_meta = shootout_meta.rename(columns={"winner": "shootout_winner"})
        shootout_meta["has_shootout"] = True
        matches = matches.merge(
            shootout_meta[["date", "home_team", "away_team", "has_shootout", "shootout_winner"]],
            on=["date", "home_team", "away_team"],
            how="left",
        )
        matches["has_shootout"] = matches["has_shootout"].fillna(False).astype(bool)

    matches["home_result"] = "draw"
    matches.loc[matches["home_score"] > matches["away_score"], "home_result"] = "win"
    matches.loc[matches["home_score"] < matches["away_score"], "home_result"] = "loss"
    matches = matches.sort_values(["date", "home_team", "away_team"]).reset_index(drop=True)
    return matches[
        [
            "date",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
            "tournament",
            "neutral",
            "country",
            "city",
            "has_shootout",
            "shootout_winner",
            "home_result",
        ]
    ]


def write_matches(matches: pd.DataFrame, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(output, index=False)
    return output


def read_matches(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(Path(path))
