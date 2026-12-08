"""Pregame NFL matchup models. No season-end adjusted stats or market lines.

Features are frozen at the start of each NFL week. All teams in that week use
the same information cutoff, including games played later in the week.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALIASES = {"ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "JAC": "JAX",
           "LAR": "LA", "STL": "LA", "SD": "LAC", "OAK": "LV", "WSH": "WAS"}
FORM = ["scored", "allowed", "off_epa", "def_epa", "success", "turnovers"]
MODEL_VERSION = "matchup-no-rest-v2"
DIFF = ["elo", "scored", "allowed", "off_epa", "def_epa", "success", "turnovers",
        "season_scored", "season_allowed", "recent_games", "epa_coverage", "home_field"]
TOTAL = ["scored", "allowed", "off_epa", "def_epa", "success", "turnovers",
         "season_scored", "season_allowed", "elo_gap", "home_field"]
MARGIN_COLUMNS = ["diff_" + x for x in DIFF]
TOTAL_COLUMNS = ["total_" + x for x in TOTAL]
VALIDATION_YEARS = (2022, 2023, 2024)
CANDIDATES = ("Ridge 10", "Ridge 100", "Ridge 1000", "Gradient boosting")


def normalize_team(value):
    value = str(value).strip().upper()
    return ALIASES.get(value, value)


def prepare_schedule(*frames):
    """Later sources take precedence; a missing live score retains a known result."""
    frames = [f.copy() for f in frames if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame()
    schedule = pd.concat(frames, ignore_index=True).drop(columns=["home_rest", "away_rest"], errors="ignore")
    required = ["game_id", "season", "week", "home_team", "away_team", "gameday"]
    if not set(required).issubset(schedule):
        raise ValueError("Matchups require game ID, season, week, teams and game date.")
    if "game_type" in schedule:
        schedule = schedule[schedule.game_type.eq("REG")].copy()
    for col in ["season", "week", "home_score", "away_score"]:
        if col not in schedule:
            schedule[col] = np.nan
        schedule[col] = pd.to_numeric(schedule[col], errors="coerce")
    schedule = schedule.dropna(subset=required)
    schedule["gameday"] = pd.to_datetime(schedule.gameday, errors="coerce")
    schedule = schedule.dropna(subset=["gameday"])
    for col in ["home_team", "away_team"]:
        schedule[col] = schedule[col].map(normalize_team)
    # Do not forward-fill unrelated fields across game IDs.
    schedule = schedule.groupby("game_id", sort=False).last().reset_index()
    schedule[["season", "week"]] = schedule[["season", "week"]].astype(int)
    return schedule.sort_values(["season", "week", "gameday", "game_id"]).reset_index(drop=True)


def _profile(history, prior, week, elo):
    recent = [r for r in history if week - 7 <= r["week"] < week]
    weights = np.array([2 ** (-(week - 1 - r["week"]) / 3.5) for r in recent])
    result = {"elo": elo, "recent_games": len(recent),
              "epa_coverage": sum(r["epa_known"] for r in recent) / max(1, len(recent))}
    for col in FORM:
        # Three prior-equivalent games stabilize the opening weeks. Raw EPA only:
        # off_adj_epa/def_adj_epa in the source use full-season opponent means.
        base = prior.get(col, 22.0 if col in {"scored", "allowed"} else 0.0)
        values = np.array([r[col] if np.isfinite(r[col]) else base for r in recent])
        result[col] = float((np.dot(weights, values) + 3 * base) / (weights.sum() + 3))
    for col in ["scored", "allowed"]:
        result["season_" + col] = (sum(r[col] for r in history) + 3 * prior.get(col, 22.0)) / (len(history) + 3)
    return result


def matchup_features(home, away, *, neutral=False):
    h, a = dict(home), dict(away)
    h["home_field"], a["home_field"] = (0, 0) if neutral else (1, 0)
    result = {"diff_" + col: h[col] - a[col] for col in DIFF}
    for col in TOTAL:
        if col == "elo_gap":
            result["total_" + col] = abs(h["elo"] - a["elo"])
        elif col == "home_field":
            result["total_" + col] = abs(h[col] - a[col])
        else:
            result["total_" + col] = (h[col] + a[col]) / 2
    return result


def build_features(schedule, team_games):
    """Return game features and team profiles by (season, week, team)."""
    if schedule.empty:
        return pd.DataFrame(), {}
    raw = team_games.copy()
    raw["team"] = raw.team.map(normalize_team)
    if raw.duplicated(["game_id", "team"]).any():
        raise ValueError("Duplicate team-game rows would bias matchup features.")
    raw_lookup = raw.set_index(["game_id", "team"]).to_dict("index")
    profiles, rows, previous, ratings = {}, [], {}, {}
    for season, season_schedule in schedule.groupby("season", sort=True):
        teams = sorted(set(season_schedule.home_team) | set(season_schedule.away_team))
        ratings = {team: 1500 + .67 * (ratings.get(team, 1500) - 1500) for team in teams}
        history = {team: [] for team in teams}
        priors = {}
        for team in teams:
            prev = previous.get(team, [])
            priors[team] = {}
            for col in FORM:
                default = 22.0 if col in {"scored", "allowed"} else 0.0
                values = [r[col] for r in prev if np.isfinite(r[col])]
                priors[team][col] = .5 * np.mean(values) + .5 * default if values else default
        for week, games in season_schedule.groupby("week", sort=True):
            for team in teams:
                profiles[season, week, team] = _profile(history[team], priors[team], week, ratings[team])
            updates = {team: 0.0 for team in teams}
            for game in games.to_dict("records"):
                home, away = game["home_team"], game["away_team"]
                neutral = str(game.get("location", "Home")).lower() == "neutral"
                feature = matchup_features(profiles[season, week, home], profiles[season, week, away], neutral=neutral)
                row = {**game, **feature}
                row["margin"] = game["home_score"] - game["away_score"]
                row["points_total"] = game["home_score"] + game["away_score"]
                rows.append(row)
                if pd.isna(row["margin"]):
                    continue
                expected = 1 / (1 + 10 ** (-(ratings[home] - ratings[away] + (0 if neutral else 55)) / 400))
                change = 20 * ((1 if row["margin"] > 0 else 0 if row["margin"] < 0 else .5) - expected)
                updates[home] += change
                updates[away] -= change
                for team, opponent, scored, allowed in [(home, away, game["home_score"], game["away_score"]),
                                                        (away, home, game["away_score"], game["home_score"])]:
                    stats = raw_lookup.get((game["game_id"], team), {})
                    history[team].append({"week": week, "scored": scored, "allowed": allowed,
                        "off_epa": stats.get("off_epa_per_play", np.nan),
                        "def_epa": stats.get("def_epa_allowed_per_play", np.nan),
                        "success": stats.get("success_margin", np.nan),
                        "turnovers": stats.get("turnover_margin", np.nan),
                        "epa_known": pd.notna(stats.get("off_epa_per_play", np.nan))})
            for team in teams:
                ratings[team] += updates[team]
        previous = history
    return pd.DataFrame(rows), profiles


def _estimator(name):
    if name.startswith("Ridge"):
        return make_pipeline(StandardScaler(), Ridge(alpha=float(name.split()[-1]), fit_intercept=False))
    return GradientBoostingRegressor(n_estimators=140, max_depth=2, min_samples_leaf=35,
                                    learning_rate=.035, random_state=615)


@dataclass
class MatchupModel:
    name: str
    margin_model: object
    total_model: object
    calibration: object = None
    margin_radius: float = 21.0

    def predict(self, rows):
        x = rows[MARGIN_COLUMNS].to_numpy(float)
        # Enforce home/away symmetry, including a neutral field.
        margin = (self.margin_model.predict(x) - self.margin_model.predict(-x)) / 2
        total = self.total_model.predict(rows[TOTAL_COLUMNS].to_numpy(float))
        total = np.maximum(total, np.abs(margin))
        probability = self.probability(margin)
        return pd.DataFrame({"home_points": (total + margin) / 2,
                             "away_points": (total - margin) / 2,
                             "home_margin": margin, "home_win_probability": probability}, index=rows.index)

    def probability(self, margin):
        margin = np.asarray(margin).reshape(-1, 1)
        if self.calibration is None:
            return 1 / (1 + np.exp(-margin.ravel() / 8))
        return self.calibration.predict_proba(margin)[:, 1]


def fit_model(train, name):
    train = train.dropna(subset=["margin", "points_total"])
    if len(train) < 200:
        raise ValueError("At least 200 completed games are required for matchup training.")
    x = train[MARGIN_COLUMNS].to_numpy(float)
    y = train.margin.to_numpy(float)
    margin_model = _estimator(name).fit(np.concatenate([x, -x]), np.concatenate([y, -y]))
    total_model = make_pipeline(StandardScaler(), Ridge(alpha=100))
    total_model.fit(train[TOTAL_COLUMNS].to_numpy(float), train.points_total)
    return MatchupModel(name, margin_model, total_model)


def evaluate(actual, prediction):
    actual = actual.loc[prediction.index]
    decisive = actual.margin.ne(0)
    y = actual.loc[decisive, "margin"].gt(0).astype(int).to_numpy()
    prob = np.clip(prediction.loc[decisive, "home_win_probability"].to_numpy(), 1e-6, 1 - 1e-6)
    errors = actual.margin.to_numpy() - prediction.home_margin.to_numpy()
    score_errors = np.r_[actual.home_score - prediction.home_points, actual.away_score - prediction.away_points]
    return {"games": len(actual), "decisive_games": int(decisive.sum()),
            "winner_accuracy": float(np.mean((prob > .5) == y)),
            "brier": float(np.mean((prob - y) ** 2)),
            "log_loss": float(-np.mean(y * np.log(prob) + (1-y) * np.log(1-prob))),
            "margin_mae": float(np.mean(abs(errors))), "margin_rmse": float(np.sqrt(np.mean(errors ** 2))),
            "team_score_mae": float(np.mean(abs(score_errors)))}


def select_model(features):
    """Only 2022-24 outcomes select the algorithm/calibration, never the final test."""
    completed = features.dropna(subset=["margin", "points_total"])
    completed = completed[completed.season.gt(completed.season.min())]
    scores, predictions = [], {}
    for name in CANDIDATES:
        folds = []
        for year in VALIDATION_YEARS:
            train = completed[completed.season.lt(year)]
            test = completed[completed.season.eq(year)]
            if test.empty:
                continue
            folds.append(fit_model(train, name).predict(test))
        if not folds:
            raise ValueError("Historical validation seasons 2022-2024 are unavailable.")
        prediction = pd.concat(folds).sort_index()
        scores.append({"model": name, **evaluate(completed, prediction)})
        predictions[name] = prediction
    scores = pd.DataFrame(scores).sort_values("margin_rmse").reset_index(drop=True)
    best = scores.iloc[0]["model"]
    oof = predictions[best]
    actual = completed.loc[oof.index]
    decisive = actual.margin.ne(0)
    x = oof.loc[decisive, ["home_margin"]].to_numpy()
    y = actual.loc[decisive, "margin"].gt(0).astype(int).to_numpy()
    # Mirrored observations enforce p(-margin) = 1-p(margin).
    calibration = LogisticRegression(C=1, fit_intercept=False).fit(np.r_[x, -x], np.r_[y, 1-y])
    radius = float(np.quantile(abs(actual.margin.to_numpy() - oof.home_margin.to_numpy()), .8))
    return {"name": best, "calibration": calibration, "margin_radius": radius,
            "validation": scores, "validation_predictions": oof}


def fitted_for_week(features, selection, season, week):
    mask = features.season.lt(season) | (features.season.eq(season) & features.week.lt(week))
    train = features[mask & features.margin.notna() & features.season.gt(features.season.min())]
    model = fit_model(train, selection["name"])
    model.calibration, model.margin_radius = selection["calibration"], selection["margin_radius"]
    return model


def backtest(features, selection, final_year=2025, monitor_year=2026):
    final = features[features.season.eq(final_year) & features.margin.notna()]
    report, predictions = [], []
    if not final.empty:
        model = fitted_for_week(features, selection, final_year, 1)
        pred = model.predict(final)
        report.append({"period": f"{final_year} frozen final test", "model": selection["name"], **evaluate(final, pred)})
        train = features[features.season.lt(final_year) & features.margin.notna()]
        home_rate = float(train.loc[train.margin.ne(0), "margin"].gt(0).mean())
        baseline = pd.DataFrame({"home_points": train.home_score.mean(), "away_points": train.away_score.mean(),
            "home_margin": train.margin.mean(), "home_win_probability": home_rate}, index=final.index)
        report.append({"period": f"{final_year} frozen final test", "model": "Home-team baseline", **evaluate(final, baseline)})
        simple_margin = .5 * (final.diff_scored - final.diff_allowed) + 2 * final.diff_home_field
        simple_total = final.total_scored + final.total_allowed
        simple = pd.DataFrame({"home_points": (simple_total + simple_margin)/2,
            "away_points": (simple_total-simple_margin)/2, "home_margin": simple_margin,
            "home_win_probability": model.probability(simple_margin)}, index=final.index)
        report.append({"period": f"{final_year} frozen final test", "model": "Recent scoring baseline", **evaluate(final, simple)})
        joined = final[["game_id", "season", "week", "home_team", "away_team", "home_score", "away_score", "margin"]].join(pred)
        predictions.append(joined)
    monitor = features[features.season.eq(monitor_year) & features.margin.notna()]
    for week, games in monitor.groupby("week"):
        pred = fitted_for_week(features, selection, monitor_year, week).predict(games)
        joined = games[["game_id", "season", "week", "home_team", "away_team", "home_score", "away_score", "margin"]].join(pred)
        predictions.append(joined)
        report.append({"period": f"{monitor_year} Week {week}", "model": selection["name"], **evaluate(games, pred)})
    if not monitor.empty:
        pred = pd.concat(predictions).loc[monitor.index, ["home_points", "away_points", "home_margin", "home_win_probability"]]
        report.append({"period": f"{monitor_year} through Week {int(monitor.week.max())}",
                       "model": selection["name"], **evaluate(monitor, pred)})
        simple_margin = .5 * (monitor.diff_scored - monitor.diff_allowed) + 2 * monitor.diff_home_field
        simple_total = monitor.total_scored + monitor.total_allowed
        simple = pd.DataFrame({"home_points": (simple_total+simple_margin)/2,
            "away_points": (simple_total-simple_margin)/2, "home_margin": simple_margin,
            "home_win_probability": selection["calibration"].predict_proba(simple_margin.to_numpy().reshape(-1, 1))[:, 1]}, index=monitor.index)
        report.append({"period": f"{monitor_year} through Week {int(monitor.week.max())}",
                       "model": "Recent scoring baseline", **evaluate(monitor, simple)})
    return pd.DataFrame(report), pd.concat(predictions) if predictions else pd.DataFrame()
