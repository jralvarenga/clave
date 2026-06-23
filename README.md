# Futbol Score Model

CLI-first international football score prediction package using the martj42
international results data shape.

## Quick Start

```bash
clave ingest --source martj42/international_results
clave clean --start 2010-01-01 --end 2026-06-21
clave train --config configs/full.yaml
clave predict --home Argentina --away France --date 2026-07-19 --neutral true
clave backtest --start 2018-01-01 --end 2024-12-31
```

The first implementation downloads or copies CSV inputs into
`data/raw/international_results`. It stores shootout metadata separately and
never replaces the match score with penalty shootout outcomes.

`clave predict` prints JSON and writes an HTML report by default. The JSON
includes `report_path`, which points to a chart view with a score matrix
heatmap, 1X2 probabilities, top scorelines, expected goals, and Bayesian
uncertainty intervals.

Team names must match the martj42 data. Use quotes for names with spaces:

```bash
clave teams --search "United"
clave predict --home Spain --away "San Marino" --date 2026-07-19 --neutral true
```

Unknown names fail with suggestions instead of returning a generic average-team
prediction.

## Incremental Learning

To train to a cutoff, evaluate later matches, and then learn from those results
without discarding the saved model history:

```bash
clave train --config configs/full.yaml --through 2026-06-11
clave world-cup-holdout --cutoff 2026-06-11 > data/reports/world_cup_holdout_2026-06-11.json
clave learn-feedback --feedback data/reports/world_cup_holdout_2026-06-11.json
```

For ordinary newly ingested matches:

```bash
clave learn --start 2026-06-22 --end 2026-06-27 --tournament "FIFA World Cup"
```

The model stores its accumulated `training_matches`, appends only unseen
completed matches, skips duplicates, and records each update in `update_history`.
