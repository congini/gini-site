"""Build the weekly serving release from the offline refresh's validated inputs."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import pandas as pd

from analysis.fast_h2h.serve import METRICS, TEAMS, utc
from analysis.possession_features import team_game_statistics
from analysis.possession_reconstruction import reconstruct
from fast_matchup_serving import PUBLISHED_BUNDLE, load_bundle
from h2h_profile_features import increment_core
from matchup_model import prepare_schedule

EASTERN = ZoneInfo("America/New_York")


def kickoff(row):
    return datetime.fromisoformat(f"{row.gameday.date()}T{row.gametime}").replace(tzinfo=EASTERN)


def digest(frame):
    return hashlib.sha256(frame.to_json(orient="records", date_format="iso").encode()).hexdigest()


def publish_profiles(pbp, schedule, season, *, bundle=PUBLISHED_BUNDLE, now=None):
    """Publish the next full regular-season week if its entire prefix is final."""
    observed = now or datetime.now(timezone.utc)
    bundle = Path(bundle)
    manifest, _, profiles, _, _ = load_bundle(bundle)
    if season != manifest["serving_season"]:
        return {"status": "unsupported season", "season": season}
    games = schedule.loc[schedule.season.eq(season) & schedule.game_type.eq("REG")]
    if games.game_id.duplicated().any() or set(games.week) != set(range(1, 19)):
        raise ValueError("Incomplete or duplicate regular-season schedule")
    prepared = prepare_schedule(games)
    if len(prepared) != len(games):
        raise ValueError("Regular-season schedule has incomplete game identifiers or dates")
    games = prepared
    if set(games.home_team) | set(games.away_team) != TEAMS:
        raise ValueError("Serving schedule must contain all 32 teams")
    published = {row["week"] for row in manifest["profile_calendar"]}
    opening_days = games.groupby("week", sort=True).gameday.min()
    upcoming = None
    for week, day in opening_days.items():
        if day.date() < observed.astimezone(EASTERN).date():
            continue
        openers = games.loc[games.week.eq(week) & games.gameday.eq(day)]
        try:
            starts = min(kickoff(row) for row in openers.itertuples())
        except (AttributeError, ValueError) as exc:
            raise ValueError(f"Week {week} opening kickoff time is unverified") from exc
        if starts > observed:
            upcoming = int(week), starts
            break
    if upcoming is None:
        return {"status": "no upcoming regular-season week"}
    week, starts = upcoming
    if week in published:
        return {"status": "already published", "week": week}
    prior = games.loc[games.week.lt(week)]
    target = games.loc[games.week.eq(week)]
    if set(pbp.loc[pbp.season.eq(season) & pbp.season_type.eq("REG"), "game_id"]) - set(games.game_id):
        raise ValueError("PBP and schedule do not agree on game IDs")
    if target[["home_score", "away_score"]].notna().any().any() or pbp.game_id.isin(target.game_id).any():
        raise ValueError("Target week already has game results or play-by-play")
    if prior[["home_score", "away_score"]].isna().any().any():
        raise ValueError("A prior week still has a missing final score")
    if not prior.gameday.dt.date.le(starts.date() - timedelta(days=2)).all():
        raise ValueError("Prior games violate the established pregame cutoff")
    prior_pbp = pbp.loc[pbp.game_id.isin(prior.game_id)].copy()
    ends = prior_pbp.sort_values(["game_id", "play_id"]).groupby("game_id").tail(1)
    if set(ends.game_id) != set(prior.game_id) or not ends.desc.fillna("").str.strip().eq("END GAME").all():
        raise ValueError("Prior play-by-play is missing explicit end-of-game evidence")
    if prior.empty:
        raise ValueError("The approved Week 1 seed is required")
    rebuilt = reconstruct(prior_pbp, prior, season)
    if set(rebuilt.reconciliation.game_id) != set(prior.game_id) or not rebuilt.reconciliation.scores_match.all():
        raise ValueError("Prior play-by-play scores do not reconcile")
    statistics = team_game_statistics(prior_pbp, prior, rebuilt.turnovers)
    seed = {team: {metric: profiles[f"{season}:1:{team}"][metric] for metric in METRICS}
            for team in TEAMS}
    updated = increment_core(seed, prior, statistics, week)
    # Check at release, too. Long running jobs must still finish before kickoff.
    released = now or datetime.now(timezone.utc)
    if released >= starts:
        raise ValueError("Profile build finished after the opening kickoff")
    last_day = target.gameday.max().date()
    boundary = opening_days[week + 1].date() if week < 18 else last_day + timedelta(days=2)
    expires = datetime.combine(boundary, datetime.min.time(), EASTERN).astimezone(timezone.utc)
    if released >= expires:
        raise ValueError("Invalid validity window for upcoming profiles")
    interval = dict(season=season, week=week, available_at=released.isoformat(),
                    valid_until=expires.isoformat())
    profiles = dict(profiles)
    for team, features in updated.items():
        profiles[f"{season}:{week}:{team}"] = dict(
            team=team, **interval, source_max_available_at=observed.isoformat(), **features
        )
    keys = ["game_id", "season", "week", "home_team", "away_team", "gameday", "gametime", "location"]
    outputs = {
        "profiles.json": json.dumps(profiles, indent=2, allow_nan=False).encode(),
        "schedule.json": games[keys].to_json(orient="records", date_format="iso").encode(),
    }
    manifest = dict(manifest)
    manifest["created_at"] = released.isoformat()
    manifest["profile_calendar"] = [*manifest["profile_calendar"], interval]
    manifest["latest_refresh"] = {
        "captured_at": observed.isoformat(), "opening_kickoff_at": starts.isoformat(),
        "prior_games": len(prior), "teams": len(updated), "week": week,
        "prior_pbp_sha256": digest(prior_pbp), "schedule_sha256": digest(games[keys]),
    }
    manifest["sha256"] = {**manifest["sha256"],
                          **{name: hashlib.sha256(body).hexdigest() for name, body in outputs.items()}}
    # Validate the complete release before replacing files. GitHub publishes
    # all three files in the same commit as the existing generated data.
    with TemporaryDirectory(dir=bundle.parent) as temp:
        staged = Path(temp)
        for name, body in outputs.items():
            (staged / name).write_bytes(body)
        for name in ("model.json", "feature_definitions.json"):
            (staged / name).write_bytes((bundle / name).read_bytes())
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        load_bundle(staged)
        names = [*outputs, "manifest.json"]
        originals = {name: (bundle / name).read_bytes() for name in names}
        replaced = []
        try:
            for name in names:
                (staged / name).replace(bundle / name)
                replaced.append(name)
        except OSError:
            for name in reversed(replaced):
                backup = staged / name
                backup.write_bytes(originals[name])
                backup.replace(bundle / name)
            raise
    return {"status": "published", "week": week, "teams": len(updated), "prior_games": len(prior)}
