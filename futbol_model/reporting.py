from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path
from typing import Any


RESULT_COLORS = {
    "home_win": "#2563eb",
    "draw": "#6b7280",
    "away_win": "#dc2626",
}


def default_prediction_report_path(prediction: dict[str, Any]) -> Path:
    home = _slug(prediction["home_team"])
    away = _slug(prediction["away_team"])
    date = _slug(prediction["match_date"])
    return Path("data/reports/predictions") / f"{date}_{home}_vs_{away}.html"


def write_prediction_report(prediction: dict[str, Any], path: str | Path | None = None) -> Path:
    output = Path(path) if path else default_prediction_report_path(prediction)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_prediction_report(prediction), encoding="utf-8")
    return output.resolve()


def default_holdout_report_path(report: dict[str, Any]) -> Path:
    cutoff = _slug(report.get("cutoff", "holdout"))
    tournament = _slug(report.get("tournament", "tournament"))
    return Path("data/reports/holdouts") / f"{tournament}_{cutoff}.html"


def write_holdout_report(report: dict[str, Any], path: str | Path | None = None) -> Path:
    output = Path(path) if path else default_holdout_report_path(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_holdout_report(report), encoding="utf-8")
    return output.resolve()


def render_holdout_report(report: dict[str, Any]) -> str:
    metrics = report.get("metrics", {})
    result_accuracy = float(metrics.get("result_accuracy", 0.0))
    exact_accuracy = float(metrics.get("exact_score_accuracy", 0.0))
    top3_accuracy = float(metrics.get("top3_score_hit_rate", 0.0))
    matches = report.get("matches", [])
    hits = sum(1 for row in matches if row.get("result_hit"))
    exact_hits = sum(1 for row in matches if row.get("exact_score_hit"))
    top3_hits = sum(1 for row in matches if row.get("top3_score_hit"))
    title = f"{escape(str(report.get('tournament', 'Holdout')))} Holdout"
    payload = escape(json.dumps(report, indent=2, default=str))
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <style>
    :root {{
      --bg: #f7f8fa;
      --ink: #111827;
      --muted: #5b6472;
      --line: #d8dde5;
      --panel: #ffffff;
      --good: #15803d;
      --bad: #b91c1c;
      --accent: #2563eb;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      line-height: 1.45;
    }}
    header {{
      padding: 30px clamp(18px, 4vw, 48px) 20px;
      border-bottom: 1px solid var(--line);
      background: #ffffff;
    }}
    h1, h2 {{ margin: 0; letter-spacing: 0; }}
    h1 {{ font-size: clamp(30px, 5vw, 52px); }}
    h2 {{ font-size: 20px; margin-bottom: 14px; }}
    .meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px 18px;
      margin-top: 10px;
      color: var(--muted);
      font-size: 14px;
    }}
    main {{
      width: min(1280px, calc(100vw - 32px));
      margin: 24px auto 40px;
      display: grid;
      gap: 18px;
    }}
    section {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 18px;
      overflow: hidden;
    }}
    .hero-metric {{
      display: grid;
      grid-template-columns: minmax(220px, 360px) 1fr;
      gap: 18px;
      align-items: stretch;
    }}
    .big-accuracy {{
      border: 1px solid #bbf7d0;
      border-radius: 8px;
      padding: 18px;
      background: #f0fdf4;
    }}
    .big-accuracy span {{
      color: var(--muted);
      display: block;
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }}
    .big-accuracy strong {{
      display: block;
      margin-top: 10px;
      font-size: clamp(48px, 10vw, 96px);
      line-height: 0.95;
      color: var(--good);
    }}
    .big-accuracy small {{
      display: block;
      margin-top: 12px;
      color: var(--muted);
      font-size: 15px;
    }}
    .summary {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }}
    .stat {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      min-height: 92px;
    }}
    .stat span {{
      color: var(--muted);
      display: block;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }}
    .stat strong {{
      display: block;
      margin-top: 8px;
      font-size: 24px;
    }}
    .table-wrap {{ overflow-x: auto; }}
    table {{
      border-collapse: collapse;
      width: 100%;
      min-width: 1040px;
      font-size: 13px;
    }}
    th, td {{
      border-bottom: 1px solid var(--line);
      padding: 9px 10px;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background: #eef2f7;
      color: #334155;
      font-weight: 700;
      position: sticky;
      top: 0;
    }}
    tr.hit {{ background: #f0fdf4; }}
    tr.miss {{ background: #fff7f7; }}
    .pill {{
      display: inline-block;
      border-radius: 999px;
      padding: 3px 9px;
      font-weight: 700;
      white-space: nowrap;
    }}
    .pill.hit {{ color: #14532d; background: #bbf7d0; }}
    .pill.miss {{ color: #7f1d1d; background: #fecaca; }}
    .scores {{
      color: var(--muted);
      max-width: 260px;
    }}
    details {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      background: #fbfcfe;
    }}
    summary {{ cursor: pointer; font-weight: 700; }}
    pre {{
      white-space: pre-wrap;
      word-break: break-word;
      margin: 12px 0 0;
      font-size: 12px;
      color: #1f2937;
    }}
    @media (max-width: 900px) {{
      .hero-metric {{ grid-template-columns: 1fr; }}
      .summary {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>{title}</h1>
    <div class="meta">
      <span>Cutoff: {escape(str(report.get("cutoff")))}</span>
      <span>Test window: {escape(str(report.get("test_date_min")))} to {escape(str(report.get("test_date_max")))}</span>
      <span>Train matches: {int(report.get("train_matches", 0)):,}</span>
      <span>Test matches: {int(report.get("test_matches", 0)):,}</span>
    </div>
  </header>
  <main>
    <section class="hero-metric">
      <div class="big-accuracy">
        <span>General 1X2 Accuracy</span>
        <strong>{_percent(result_accuracy)}</strong>
        <small>{hits} correct result predictions out of {len(matches)} matches</small>
      </div>
      <div class="summary">
        {_summary_stat("Exact Score", f"{_percent(exact_accuracy)} ({exact_hits}/{len(matches)})")}
        {_summary_stat("Top-3 Score", f"{_percent(top3_accuracy)} ({top3_hits}/{len(matches)})")}
        {_summary_stat("Log Loss", _number(metrics.get("multiclass_log_loss", 0.0)))}
        {_summary_stat("Brier Score", _number(metrics.get("brier_score", 0.0)))}
      </div>
    </section>
    <section>
      <h2>Accuracy By Match</h2>
      {_holdout_match_table(matches)}
    </section>
    <section>
      <details>
        <summary>Holdout JSON</summary>
        <pre>{payload}</pre>
      </details>
    </section>
  </main>
</body>
</html>
"""


def render_prediction_report(prediction: dict[str, Any]) -> str:
    title = (
        f"{escape(str(prediction['home_team']))} vs "
        f"{escape(str(prediction['away_team']))}"
    )
    payload = escape(json.dumps(prediction, indent=2, default=str))
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title} Prediction</title>
  <style>
    :root {{
      --bg: #f7f8fa;
      --ink: #111827;
      --muted: #5b6472;
      --line: #d8dde5;
      --panel: #ffffff;
      --accent: #2563eb;
      --home: {RESULT_COLORS["home_win"]};
      --draw: {RESULT_COLORS["draw"]};
      --away: {RESULT_COLORS["away_win"]};
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      line-height: 1.45;
    }}
    header {{
      padding: 28px clamp(18px, 4vw, 48px) 18px;
      border-bottom: 1px solid var(--line);
      background: #ffffff;
    }}
    h1, h2, h3 {{ margin: 0; letter-spacing: 0; }}
    h1 {{ font-size: clamp(28px, 5vw, 48px); }}
    h2 {{ font-size: 20px; margin-bottom: 14px; }}
    h3 {{ font-size: 15px; margin-bottom: 8px; }}
    .meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px 18px;
      margin-top: 10px;
      color: var(--muted);
      font-size: 14px;
    }}
    main {{
      width: min(1180px, calc(100vw - 32px));
      margin: 24px auto 40px;
      display: grid;
      gap: 18px;
    }}
    section {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 18px;
      overflow: hidden;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(12, 1fr);
      gap: 18px;
    }}
    .span-4 {{ grid-column: span 4; }}
    .span-5 {{ grid-column: span 5; }}
    .span-7 {{ grid-column: span 7; }}
    .span-8 {{ grid-column: span 8; }}
    .span-12 {{ grid-column: span 12; }}
    .summary {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }}
    .stat {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      min-height: 86px;
    }}
    .stat span {{
      color: var(--muted);
      display: block;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }}
    .stat strong {{
      display: block;
      margin-top: 8px;
      font-size: 24px;
      line-height: 1.1;
    }}
    .bars {{ display: grid; gap: 12px; }}
    .bar-row {{
      display: grid;
      grid-template-columns: minmax(90px, 140px) 1fr minmax(72px, 126px);
      align-items: center;
      gap: 10px;
      font-size: 14px;
    }}
    .bar-row strong {{ text-align: right; }}
    .track {{
      height: 18px;
      border-radius: 5px;
      background: #edf0f5;
      overflow: hidden;
      border: 1px solid #dfe4ec;
    }}
    .fill {{ height: 100%; border-radius: 4px; min-width: 2px; }}
    .heatmap-wrap {{ overflow-x: auto; }}
    table {{ border-collapse: collapse; width: 100%; }}
    .heatmap th, .heatmap td {{
      border: 1px solid #ffffff;
      text-align: center;
      min-width: 76px;
      height: 56px;
      padding: 6px;
      font-size: 13px;
    }}
    .heatmap th {{
      background: #eef2f7;
      color: #334155;
      font-weight: 700;
    }}
    .heatmap td strong {{
      display: block;
      font-size: 15px;
    }}
    .heatmap td span {{
      display: block;
      font-size: 12px;
      color: #26313f;
    }}
    .intervals {{ display: grid; gap: 12px; }}
    .scenario-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 18px;
    }}
    .scenario-block {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      min-width: 0;
    }}
    .interval-row {{
      display: grid;
      grid-template-columns: 86px 1fr 150px;
      gap: 10px;
      align-items: center;
      font-size: 14px;
    }}
    .range-track {{
      position: relative;
      height: 20px;
      border-radius: 5px;
      background: #edf0f5;
      border: 1px solid #dfe4ec;
    }}
    .range-band {{
      position: absolute;
      top: 4px;
      height: 10px;
      border-radius: 4px;
      background: rgba(37, 99, 235, 0.25);
    }}
    .range-mid {{
      position: absolute;
      top: 1px;
      width: 4px;
      height: 16px;
      border-radius: 2px;
      background: var(--accent);
    }}
    details {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      background: #fbfcfe;
    }}
    summary {{ cursor: pointer; font-weight: 700; }}
    pre {{
      white-space: pre-wrap;
      word-break: break-word;
      margin: 12px 0 0;
      font-size: 12px;
      color: #1f2937;
    }}
    @media (max-width: 860px) {{
      .grid {{ grid-template-columns: 1fr; }}
      .span-4, .span-5, .span-7, .span-8, .span-12 {{ grid-column: span 1; }}
      .summary {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .scenario-grid {{ grid-template-columns: 1fr; }}
      .bar-row, .interval-row {{ grid-template-columns: 1fr; }}
      .bar-row strong {{ text-align: left; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>{title}</h1>
    <div class="meta">
      <span>Match date: {escape(str(prediction["match_date"]))}</span>
      <span>Analysis window: {_analysis_window(prediction)}</span>
      <span>Most probable score: {escape(str(prediction["most_probable_score"]))}</span>
    </div>
  </header>
  <main>
    <section>
      <div class="summary">
        {_summary_stat("Home xG", _number(prediction["expected_home_goals"]))}
        {_summary_stat("Away xG", _number(prediction["expected_away_goals"]))}
        {_summary_stat("Total xG", _number(_expected_total_goals(prediction)))}
        {_summary_stat("Top score", escape(str(prediction["most_probable_score"])))}
        {_summary_stat("Top score prob", _percent(prediction["top_scores"][0]["probability"]))}
      </div>
    </section>
    <div class="grid">
      <section class="span-5">
        <h2>1X2 Probabilities</h2>
        {_probability_bars(prediction["probabilities"])}
      </section>
      <section class="span-7">
        <h2>Top Scorelines</h2>
        {_top_score_bars(prediction["top_scores"])}
      </section>
      <section class="span-12">
        <h2>Outcome Score Scenarios</h2>
        {_outcome_scenarios(prediction)}
      </section>
      <section class="span-12">
        <h2>Score Matrix Heatmap</h2>
        {_score_matrix_heatmap(prediction["score_matrix"])}
      </section>
      <section class="span-4">
        <h2>Expected Goals</h2>
        {_expected_goals_bars(prediction)}
      </section>
      <section class="span-8">
        <h2>Bayesian Uncertainty</h2>
        {_interval_chart(prediction["bayesian_intervals"])}
      </section>
      <section class="span-12">
        <details>
          <summary>Prediction JSON</summary>
          <pre>{payload}</pre>
        </details>
      </section>
    </div>
  </main>
</body>
</html>
"""


def _summary_stat(label: str, value: str) -> str:
    return f'<div class="stat"><span>{escape(label)}</span><strong>{value}</strong></div>'


def _probability_bars(probabilities: dict[str, float]) -> str:
    labels = {
        "home_win": "Home win",
        "draw": "Draw",
        "away_win": "Away win",
    }
    rows = []
    for key in ("home_win", "draw", "away_win"):
        value = float(probabilities[key])
        rows.append(
            _bar_row(
                labels[key],
                value,
                RESULT_COLORS[key],
                _percent(value),
            )
        )
    return f'<div class="bars">{"".join(rows)}</div>'


def _top_score_bars(top_scores: list[dict[str, Any]]) -> str:
    max_value = max(float(item["probability"]) for item in top_scores) if top_scores else 1.0
    rows = []
    for item in top_scores:
        value = float(item["probability"])
        rows.append(
            _bar_row(
                str(item["score"]),
                value / max_value if max_value else 0.0,
                "#0f766e",
                _percent(value),
            )
        )
    return f'<div class="bars">{"".join(rows)}</div>'


def _outcome_scenarios(prediction: dict[str, Any]) -> str:
    scenarios = prediction.get("top_scores_by_outcome", {})
    labels = {
        "home_win": f"{prediction['home_team']} win",
        "draw": "Draw",
        "away_win": f"{prediction['away_team']} win",
    }
    blocks = []
    for key in ("home_win", "draw", "away_win"):
        rows = []
        items = scenarios.get(key, [])
        max_value = max((float(item["probability"]) for item in items), default=1.0)
        for item in items[:4]:
            value = float(item["probability"])
            conditional = float(item.get("conditional_probability", 0.0))
            rows.append(
                _bar_row(
                    str(item["score"]),
                    value / max_value if max_value else 0.0,
                    RESULT_COLORS[key],
                    f"{_percent(value)} / {_percent(conditional)}",
                )
            )
        blocks.append(
            '<div class="scenario-block">'
            f"<h3>{escape(str(labels[key]))}</h3>"
            f'<div class="bars">{"".join(rows)}</div>'
            "</div>"
        )
    return f'<div class="scenario-grid">{"".join(blocks)}</div>'


def _expected_goals_bars(prediction: dict[str, Any]) -> str:
    home = float(prediction["expected_home_goals"])
    away = float(prediction["expected_away_goals"])
    total = _expected_total_goals(prediction)
    scale = max(home, away, total, 0.01)
    rows = [
        _bar_row("Home xG", home / scale, RESULT_COLORS["home_win"], _number(home)),
        _bar_row("Away xG", away / scale, RESULT_COLORS["away_win"], _number(away)),
        _bar_row("Total xG", total / scale, "#0f766e", _number(total)),
    ]
    return f'<div class="bars">{"".join(rows)}</div>'


def _holdout_match_table(matches: list[dict[str, Any]]) -> str:
    rows = []
    for row in matches:
        hit = bool(row.get("result_hit"))
        exact = bool(row.get("exact_score_hit"))
        top3 = bool(row.get("top3_score_hit"))
        probs = row.get("probabilities", {})
        top_scores = row.get("top_scores", [])
        top_scores_text = ", ".join(
            f"{item.get('score')} {_percent(float(item.get('probability', 0.0)))}"
            for item in top_scores
        )
        rows.append(
            f'<tr class="{"hit" if hit else "miss"}">'
            f"<td>{escape(str(row.get('date', '')))}</td>"
            f"<td>{escape(str(row.get('home_team', '')))} vs {escape(str(row.get('away_team', '')))}</td>"
            f"<td><strong>{escape(str(row.get('actual_score', '')))}</strong><br>{escape(str(row.get('actual_result', '')))}</td>"
            f"<td>{escape(str(row.get('predicted_result', '')))}</td>"
            f"<td>{escape(str(row.get('most_probable_score', '')))}</td>"
            f"<td>{_percent(float(probs.get('home_win', 0.0)))} / {_percent(float(probs.get('draw', 0.0)))} / {_percent(float(probs.get('away_win', 0.0)))}</td>"
            f"<td>{_number(float(row.get('expected_home_goals') or 0.0))} - {_number(float(row.get('expected_away_goals') or 0.0))}</td>"
            f'<td><span class="pill {"hit" if hit else "miss"}">{"HIT" if hit else "MISS"}</span></td>'
            f'<td><span class="pill {"hit" if exact else "miss"}">{"HIT" if exact else "MISS"}</span></td>'
            f'<td><span class="pill {"hit" if top3 else "miss"}">{"HIT" if top3 else "MISS"}</span></td>'
            f'<td class="scores">{escape(top_scores_text)}</td>'
            "</tr>"
        )
    header = (
        "<tr>"
        "<th>Date</th>"
        "<th>Match</th>"
        "<th>Actual</th>"
        "<th>Predicted Result</th>"
        "<th>Top Score</th>"
        "<th>H/D/A Prob.</th>"
        "<th>xG</th>"
        "<th>1X2</th>"
        "<th>Exact</th>"
        "<th>Top-3</th>"
        "<th>Top Score Candidates</th>"
        "</tr>"
    )
    return f'<div class="table-wrap"><table>{header}{"".join(rows)}</table></div>'


def _bar_row(label: str, ratio: float, color: str, value: str) -> str:
    width = max(0.0, min(float(ratio), 1.0)) * 100
    return (
        '<div class="bar-row">'
        f"<span>{escape(label)}</span>"
        '<div class="track">'
        f'<div class="fill" style="width:{width:.2f}%;background:{color};"></div>'
        "</div>"
        f"<strong>{value}</strong>"
        "</div>"
    )


def _score_matrix_heatmap(matrix: list[list[float]]) -> str:
    max_value = max(max(float(value) for value in row) for row in matrix)
    header = "<tr><th>Home/Away</th>"
    header += "".join(f"<th>{away}</th>" for away in range(len(matrix[0])))
    header += "</tr>"
    rows = []
    for home, row in enumerate(matrix):
        cells = [f"<th>{home}</th>"]
        for away, value in enumerate(row):
            value = float(value)
            cells.append(
                '<td style="'
                f"background:{_heat_color(value, max_value)};"
                '">'
                f"<strong>{home}-{away}</strong>"
                f"<span>{_percent(value)}</span>"
                "</td>"
            )
        rows.append(f"<tr>{''.join(cells)}</tr>")
    return f'<div class="heatmap-wrap"><table class="heatmap">{header}{"".join(rows)}</table></div>'


def _interval_chart(intervals: dict[str, Any]) -> str:
    probability_intervals = intervals.get("probabilities", {})
    rows = []
    labels = {
        "home_win": "Home",
        "draw": "Draw",
        "away_win": "Away",
    }
    for key in ("home_win", "draw", "away_win"):
        interval = probability_intervals.get(key, {})
        rows.append(
            _range_row(
                labels[key],
                float(interval.get("p05", 0.0)),
                float(interval.get("p50", 0.0)),
                float(interval.get("p95", 0.0)),
                scale=1.0,
                percent=True,
            )
        )
    expected = intervals.get("expected_home_goals", {})
    rows.append(
        _range_row(
            "Home xG",
            float(expected.get("p05", 0.0)),
            float(expected.get("p50", 0.0)),
            float(expected.get("p95", 0.0)),
            scale=max(float(expected.get("p95", 1.0)), 1.0),
        )
    )
    expected = intervals.get("expected_away_goals", {})
    rows.append(
        _range_row(
            "Away xG",
            float(expected.get("p05", 0.0)),
            float(expected.get("p50", 0.0)),
            float(expected.get("p95", 0.0)),
            scale=max(float(expected.get("p95", 1.0)), 1.0),
        )
    )
    return f'<div class="intervals">{"".join(rows)}</div>'


def _range_row(
    label: str,
    low: float,
    mid: float,
    high: float,
    scale: float,
    percent: bool = False,
) -> str:
    scale = max(scale, high, 1e-9)
    left = max(0.0, min(low / scale, 1.0)) * 100
    right = max(0.0, min(high / scale, 1.0)) * 100
    marker = max(0.0, min(mid / scale, 1.0)) * 100
    value = (
        f"{_percent(low)} / {_percent(mid)} / {_percent(high)}"
        if percent
        else f"{_number(low)} / {_number(mid)} / {_number(high)}"
    )
    return (
        '<div class="interval-row">'
        f"<span>{escape(label)}</span>"
        '<div class="range-track">'
        f'<div class="range-band" style="left:{left:.2f}%;width:{max(right-left, 0):.2f}%;"></div>'
        f'<div class="range-mid" style="left:{marker:.2f}%;"></div>'
        "</div>"
        f"<strong>{value}</strong>"
        "</div>"
    )


def _heat_color(value: float, max_value: float) -> str:
    ratio = 0.0 if max_value <= 0 else max(0.0, min(value / max_value, 1.0))
    red = int(255 - (ratio * 55))
    green = int(247 - (ratio * 110))
    blue = int(237 - (ratio * 145))
    return f"rgb({red},{green},{blue})"


def _analysis_window(prediction: dict[str, Any]) -> str:
    window = prediction.get("analysis_window", {})
    start = escape(str(window.get("start", "")))
    end = escape(str(window.get("end", "")))
    return f"{start} to {end}" if start or end else "not available"


def _number(value: float) -> str:
    return f"{float(value):.2f}"


def _percent(value: float) -> str:
    return f"{float(value) * 100:.1f}%"


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", str(value).strip().lower()).strip("-")
    return slug or "prediction"


def _expected_total_goals(prediction: dict[str, Any]) -> float:
    if "expected_total_goals" in prediction:
        return float(prediction["expected_total_goals"])
    return float(prediction["expected_home_goals"]) + float(prediction["expected_away_goals"])
