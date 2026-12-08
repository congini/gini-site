"""Experimental historical features only. No estimator fitting or simulation.

Reuse production team normalization, schedule handling, weekly Elo and scoring
profiles. Additional rates and opponent residuals are isolated here. Published
EPA/success candidates are separated from the default training allowlist because
the frozen PBP does not identify its exact upstream model artifact.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from matchup_model import normalize_team, prepare_schedule, build_features

VERSION = "possession-features-v1"
UNITS = ["off_epa_per_play", "def_epa_allowed", "off_success_rate", "def_success_allowed",
         "turnover_rate", "takeaway_rate", "turnovers_per_game", "takeaways_per_game"]
RESIDUALS = ["off_epa_opponent_residual", "def_epa_opponent_residual", "opponent_pregame_elo"]
EPA_METRICS = {"off_epa_per_play", "def_epa_allowed", "off_success_rate", "def_success_allowed",
               "off_epa_opponent_residual", "def_epa_opponent_residual"}
IDENTITY = ["possession_id", "season", "week", "game_id", "offense", "defense"]


def canonical_schedule(frames):
    schedule = prepare_schedule(*frames)
    return schedule[schedule.season.le(2024) & schedule.home_score.notna() & schedule.away_score.notna()].copy()


def team_game_statistics(pbp, schedule, turnovers):
    """One row per team/game. Missing EPA is excluded, never changed to zero.

    Efficiency includes run/pass/no_play penalty context, excluding kneels,
    spikes, deleted rows and all conversion attempts. Turnover rates count losses
    on live run/pass plays by the possessing team, divided by live offensive
    plays; game-level turnover/takeaway counts include all units.
    """
    if pbp.duplicated(["game_id", "play_id"]).any():
        raise ValueError("Duplicate PBP game/play IDs")
    p = pbp[pbp.season_type.eq("REG") & pbp.game_id.isin(schedule.game_id)].copy()
    for col in ["posteam", "defteam"]:
        p[col] = p[col].where(p[col].notna(), "").map(lambda x:normalize_team(x) if x else "")
    for col in ["play_deleted", "two_point_attempt", "extra_point_attempt", "qb_kneel", "qb_spike"]:
        if col not in p:
            p[col] = 0
    mask = (p.play_type.isin(["pass", "run", "no_play"]) & p.posteam.ne("") & p.defteam.ne("")
            & p.play_deleted.fillna(0).ne(1) & p.two_point_attempt.fillna(0).ne(1)
            & p.extra_point_attempt.fillna(0).ne(1) & p.qb_kneel.fillna(0).ne(1) & p.qb_spike.fillna(0).ne(1))
    eligible = p[mask].copy()
    eligible["live_offensive_play"] = eligible.play_type.isin(["pass", "run"]).astype(int)
    offense = eligible.groupby(["game_id", "posteam", "defteam"], as_index=False).agg(
        off_epa_per_play=("epa", "mean"), off_success_rate=("success", "mean"),
        efficiency_context_rows=("play_id", "size"), epa_known_plays=("epa", "count"),
        success_known_plays=("success", "count"), live_offensive_plays=("live_offensive_play", "sum"))
    offense = offense.rename(columns={"posteam":"team", "defteam":"opponent"})
    if offense.duplicated(["game_id", "team"]).any():
        raise ValueError("Ambiguous team/opponent in PBP")
    if turnovers.empty:
        losses, gains = {}, {}
        live_losses = pd.Series(dtype=float)
    else:
        t = turnovers.copy()
        for col in ["lost_team", "recovered_team"]:
            t[col] = t[col].map(normalize_team)
        losses = t.groupby(["game_id", "lost_team"]).size().to_dict()
        gains = t.groupby(["game_id", "recovered_team"]).size().to_dict()
        live_ids = eligible[eligible.live_offensive_play.eq(1)][["game_id", "play_id", "posteam"]]
        tagged = t.merge(live_ids, on=["game_id", "play_id"], how="inner", validate="many_to_one")
        live_losses = tagged[tagged.lost_team.eq(tagged.posteam)].groupby(["game_id", "lost_team"]).size()
    own = offense.copy()
    own["turnovers_per_game"] = [losses.get((g,t),0) for g,t in zip(own.game_id,own.team)]
    own["takeaways_per_game"] = [gains.get((g,t),0) for g,t in zip(own.game_id,own.team)]
    own["live_turnover_losses"] = [live_losses.get((g,t),0) for g,t in zip(own.game_id,own.team)]
    own["turnover_rate"] = own.live_turnover_losses/own.live_offensive_plays.replace(0,np.nan)
    opposing = own[["game_id", "team", "off_epa_per_play", "off_success_rate", "turnover_rate"]].rename(
        columns={"team":"opponent", "off_epa_per_play":"def_epa_allowed", "off_success_rate":"def_success_allowed", "turnover_rate":"takeaway_rate"})
    own = own.merge(opposing,on=["game_id","opponent"],validate="one_to_one")
    team_rows = []
    for r in schedule[schedule.game_id.isin(own.game_id)].to_dict("records"):
        for team,opponent,scored,allowed in [(r["home_team"],r["away_team"],r["home_score"],r["away_score"]),
                                            (r["away_team"],r["home_team"],r["away_score"],r["home_score"])]:
            team_rows.append(dict(game_id=r["game_id"],season=r["season"],week=r["week"],gameday=r["gameday"],team=team,opponent=opponent,scored=scored,allowed=allowed))
    result = pd.DataFrame(team_rows).merge(own,on=["game_id","team","opponent"],validate="one_to_one")
    result["epa_coverage"] = result.epa_known_plays/result.efficiency_context_rows
    result["success_margin"] = result.off_success_rate-result.def_success_allowed
    result["turnover_margin"] = result.takeaways_per_game-result.turnovers_per_game
    return result.sort_values(["season","week","gameday","game_id","team"]).reset_index(drop=True)


def eligible_history(frame, season, week, cutoff_day):
    """Exclude current/future weeks AND the cutoff date and immediately prior day.

    A two-calendar-day buffer prevents using a previous evening's unfinished
    game when exact completion timestamps are unavailable. No same-day history.
    """
    prior_week = frame.season.lt(season) | (frame.season.eq(season) & frame.week.lt(week))
    return frame[prior_week & pd.to_datetime(frame.gameday).le(pd.Timestamp(cutoff_day)-pd.Timedelta(days=2))]


def _mean(rows, metric):
    vals = np.array([r.get(metric,np.nan) for r in rows],dtype=float)
    return float(np.mean(vals[np.isfinite(vals)])) if np.isfinite(vals).any() else np.nan


def _smooth(rows, metric, prior, weights=None):
    vals = np.array([r.get(metric,np.nan) for r in rows],dtype=float)
    weights = np.ones(len(vals)) if weights is None else np.asarray(weights)
    known = np.isfinite(vals)
    numerator, denominator = np.dot(vals[known],weights[known]),weights[known].sum()
    if np.isfinite(prior):
        numerator += 3*prior
        denominator += 3
    return float(numerator/denominator) if denominator else np.nan


def build_team_profiles(schedule, stats, target_years=(2020,2021,2022,2023,2024)):
    """Return team/game profiles, source lineage, and frozen opponent residuals."""
    if stats.duplicated(["game_id","team"]).any():
        raise ValueError("Duplicate team-game statistics")
    lookup_stats = stats.rename(columns={"def_epa_allowed":"def_epa_allowed_per_play"})
    # This existing pure function updates Elo/scoring profiles; no model is fit.
    _, legacy = build_features(schedule, lookup_stats)
    profiles, lineage, residual_rows = [], [], []
    previous = {}
    metrics = UNITS+RESIDUALS
    previous_year = None
    for year in sorted(stats.season.unique()):
        if previous_year is not None and year != previous_year+1:
            previous = {}
        year_stats = stats[stats.season.eq(year)]
        teams = sorted(set(year_stats.team))
        histories = {t:[] for t in teams}
        league_previous = [r for rows in previous.values() for r in rows]
        priors = {}
        for team in teams:
            priors[team] = {}
            for metric in metrics:
                neutral = 0.0 if "epa" in metric else 1500.0 if metric == "opponent_pregame_elo" else np.nan
                league = _mean(league_previous,metric)
                league = league if np.isfinite(league) else neutral
                own = _mean(previous.get(team,[]),metric)
                priors[team][metric] = .5*own+.5*league if np.isfinite(own) and np.isfinite(league) else own if np.isfinite(own) else league
        for week, week_stats in year_stats.groupby("week",sort=True):
            games = schedule[schedule.season.eq(year) & schedule.week.eq(week)]
            cutoff_day = games.gameday.min().normalize()
            # Production Elo/scoring uses all earlier NFL weeks. Fail closed if
            # that assumption disagrees with the conservative date eligibility.
            prior_schedule = schedule[schedule.season.lt(year) | (schedule.season.eq(year)&schedule.week.lt(week))]
            if len(eligible_history(prior_schedule,year,week,cutoff_day)) != len(prior_schedule):
                raise ValueError(f"Unsafe week boundary {year}/{week}: production profile contains ineligible game")
            frozen = {}
            for team in teams:
                hist = histories[team]
                recent = [r for r in hist if week-7 <= r["week"] < week]
                weights = [2**(-(week-1-r["week"])/3.5) for r in recent]
                p = {"pregame_elo":legacy[year,week,team]["elo"],
                     "points_scored_recent":legacy[year,week,team]["scored"],
                     "points_allowed_recent":legacy[year,week,team]["allowed"],
                     "points_scored_season":legacy[year,week,team]["season_scored"],
                     "points_allowed_season":legacy[year,week,team]["season_allowed"],
                     "current_games":len(hist), "recent_games":len(recent), "prior_games":len(previous.get(team,[])),
                     "recent_epa_coverage":_smooth(recent,"epa_coverage",_mean(previous.get(team,[]),"epa_coverage"),weights)}
                for metric in metrics:
                    p[metric+"_recent"] = _smooth(recent,metric,priors[team][metric],weights)
                    p[metric+"_season"] = _smooth(hist,metric,priors[team][metric])
                frozen[team] = p
            pending_updates = []
            for r in week_stats.to_dict("records"):
                game = games[games.game_id.eq(r["game_id"])].iloc[0]
                team,opponent = r["team"],r["opponent"]
                p = frozen[team]
                if year in target_years:
                    profiles.append(dict(game_id=r["game_id"],season=year,week=week,team=team,opponent=opponent,
                                         cutoff_day=cutoff_day,**p))
                    for role, records in [("prior",previous.get(team,[])),("current",histories[team]),
                                          ("recent",[v for v in histories[team] if week-7<=v["week"]<week])]:
                        for source in records:
                            lineage.append(dict(game_id=r["game_id"],team=team,season=year,week=week,cutoff_day=cutoff_day,role=role,
                                                source_game_id=source["game_id"],source_season=source["season"],source_week=source["week"],source_gameday=source["gameday"]))
                # Historical adjustment benchmark is frozen BEFORE this source
                # game, never the opponent's full-season or later performance.
                opponent_profile = frozen[opponent]
                r["off_epa_opponent_residual"] = r["off_epa_per_play"]-opponent_profile["def_epa_allowed_recent"]
                r["def_epa_opponent_residual"] = opponent_profile["off_epa_per_play_recent"]-r["def_epa_allowed"]
                r["opponent_pregame_elo"] = opponent_profile["pregame_elo"]
                residual_rows.append(dict(game_id=r["game_id"],team=team,opponent=opponent,season=year,week=week,cutoff_day=cutoff_day,
                                          off_epa_opponent_residual=r["off_epa_opponent_residual"],def_epa_opponent_residual=r["def_epa_opponent_residual"],
                                          opponent_pregame_elo=r["opponent_pregame_elo"]))
                # Append after frozen profiles for EVERY team have been computed.
                pending_updates.append((team,r))
            for team,row in pending_updates:
                histories[team].append(row)
        previous = histories
        previous_year = year
    return pd.DataFrame(profiles),pd.DataFrame(lineage),pd.DataFrame(residual_rows)


def join_possessions(possessions, profiles, games):
    if possessions.possession_id.duplicated().any() or profiles.duplicated(["game_id","team"]).any():
        raise ValueError("Duplicate possession or pregame team keys")
    numeric = [c for c in profiles if c not in {"game_id","season","week","team","opponent","cutoff_day"}]
    out = possessions[IDENTITY].copy()
    for role,team_col,other_col in [("offense","offense","defense"),("defense","defense","offense")]:
        side = profiles[["game_id","team","opponent",*numeric]].rename(columns={"team":team_col,"opponent":f"_{role}_expected_opponent",**{c:f"{role}_{c}" for c in numeric}})
        out = out.merge(side,on=["game_id",team_col],how="left",validate="many_to_one")
        if not out[f"_{role}_expected_opponent"].eq(out[other_col]).all():
            raise ValueError("Missing or incorrect possession-to-game team/opponent join")
        out = out.drop(columns=f"_{role}_expected_opponent")
    context = games[["game_id","season","week","home_team","away_team","location"]].rename(columns={"season":"_official_season","week":"_official_week"})
    out = out.merge(context,on="game_id",how="left",validate="many_to_one")
    if not out.season.eq(out._official_season).all() or not out.week.eq(out._official_week).all():
        raise ValueError("Possession season/week differs from official game")
    if not ((out.offense.eq(out.home_team)&out.defense.eq(out.away_team)) | (out.offense.eq(out.away_team)&out.defense.eq(out.home_team))).all():
        raise ValueError("Possession teams differ from official game teams")
    neutral = out.location.str.lower().eq("neutral")
    out["offense_home_field"] = np.where(neutral,0,np.where(out.offense.eq(out.home_team),1,-1))
    out["neutral_site"] = neutral.astype(int)
    out = out.drop(columns=["home_team","away_team","location","_official_season","_official_week"])
    assert len(out)==len(possessions)
    return out


def feature_groups(columns):
    candidates = [c for c in columns if c not in IDENTITY and any(metric in c for metric in EPA_METRICS)]
    core = [c for c in columns if c not in IDENTITY and c not in candidates and "epa_coverage" not in c]
    audit = [c for c in columns if c not in IDENTITY and c not in candidates and c not in core]
    return core,candidates,audit
