from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    raw_dir: Path = Path("data/raw/international_results")
    processed_path: Path = Path("data/processed/matches.parquet")
    aliases_path: Path = Path("data/aliases/teams.yaml")
    models_dir: Path = Path("data/models")
    analysis_start: str = "2010-01-01"
    analysis_end: str = "2026-06-21"


class ModelsConfig(BaseModel):
    max_goals: int = 6
    time_decay_half_life_days: float = 1095.0
    elo_k: float = 24.0
    bayesian_draws: int = 500
    bayesian_seed: int = 42


class CalibrationConfig(BaseModel):
    enabled: bool = True
    result_temperature: float = 1.40
    home_multiplier: float = 0.95
    draw_multiplier: float = 1.60
    away_multiplier: float = 0.85


class EnsembleWeights(BaseModel):
    dixon_coles: float = 0.40
    xgboost: float = 0.30
    bayesian: float = 0.20
    elo: float = 0.10

    def normalized(self) -> "EnsembleWeights":
        total = self.dixon_coles + self.xgboost + self.bayesian + self.elo
        if total <= 0:
            raise ValueError("At least one ensemble weight must be positive.")
        return EnsembleWeights(
            dixon_coles=self.dixon_coles / total,
            xgboost=self.xgboost / total,
            bayesian=self.bayesian / total,
            elo=self.elo / total,
        )


class AppConfig(BaseModel):
    data: DataConfig = Field(default_factory=DataConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    ensemble: EnsembleWeights = Field(default_factory=EnsembleWeights)


def load_config(path: str | Path | None = None) -> AppConfig:
    if path is None:
        return AppConfig()
    with Path(path).open("r", encoding="utf-8") as fh:
        payload: dict[str, Any] = yaml.safe_load(fh) or {}
    return AppConfig.model_validate(payload)
