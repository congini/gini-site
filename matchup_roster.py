"""Explicit, experimental lineup scenarios relative to recent on-field usage.

These point values are assumptions, not fitted player values. They must never
be included in historical model accuracy. Missing reports mean unknown health.
"""
import re
import numpy as np
import pandas as pd
from matchup_model import normalize_team

POSITION_POINTS = {"QB": 4.0, "WR": .8, "RB": .5, "FB": .2, "TE": .5,
                   "T": .5, "OT": .5, "G": .4, "C": .4, "OL": .4,
                   "DE": .55, "EDGE": .55, "DT": .4, "DL": .4,
                   "LB": .4, "CB": .55, "S": .4, "DB": .45}
OFFENSE = {"QB", "WR", "RB", "FB", "TE", "T", "OT", "G", "C", "OL"}
UNAVAILABLE = {"RES", "IR", "PUP", "INA", "SUS", "CUT", "TRD", "RET"}
REPORT_RISK = {"OUT": 1.0, "DOUBTFUL": .75, "QUESTIONABLE": .25}


def _name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def roster_scenarios(sources, schedule, season, week, as_of):
    teams = sorted(set(schedule.home_team) | set(schedule.away_team))
    effects = {team: {"offense": 0., "defense": 0.} for team in teams}
    notes, events = [], []
    roster = sources.get("weekly_rosters", pd.DataFrame()).copy()
    snaps = sources.get("player_snap_counts", pd.DataFrame()).copy()
    injuries = sources.get("injuries", pd.DataFrame()).copy()
    depth = sources.get("depth_charts", pd.DataFrame()).copy()
    if roster.empty or snaps.empty:
        return effects, pd.DataFrame(), ["Roster scenarios unavailable: roster or snap-count feed is missing."]
    roster = roster[pd.to_numeric(roster.season, errors="coerce").eq(season)
                    & pd.to_numeric(roster.week, errors="coerce").le(week)]
    if roster.empty:
        return effects, pd.DataFrame(), ["No roster snapshot for this season; player health is unknown."]
    roster_week = int(pd.to_numeric(roster.week).max())
    notes.append(f"Roster snapshot: Week {roster_week}. Scenario point weights are assumptions; they have not been backtested.")
    if week - roster_week > 1:
        return effects, pd.DataFrame(), notes + ["Roster snapshot is more than one week old; automatic adjustments disabled."]
    roster = roster[pd.to_numeric(roster.week).eq(roster_week)].copy()
    roster["team"] = roster.team.map(normalize_team)
    roster["key"] = roster.full_name.map(_name)
    if "gsis_id" in roster:
        ambiguous_names = roster.groupby("key").gsis_id.nunique()
        roster = roster[~roster.key.isin(ambiguous_names[ambiguous_names.gt(1)].index)].copy()
    roster["active"] = roster.status.eq("ACT").astype(int)
    # Never infer a destination from a player with conflicting active clubs.
    conflicting = roster[roster.active.eq(1)].groupby("key").team.nunique()
    roster = roster[~roster.key.isin(conflicting[conflicting.gt(1)].index)]
    roster = roster.sort_values("active").drop_duplicates("key", keep="last")
    lookup = roster.set_index("key").to_dict("index")
    current_injuries = {}
    if not injuries.empty:
        injuries = injuries[pd.to_numeric(injuries.season).eq(season) & pd.to_numeric(injuries.week).eq(week)].copy()
        injuries["team"] = injuries.team.map(normalize_team)
        # Only an explicit current-week game status can change the scenario.
        current_injuries = {(r["team"], _name(r["full_name"])): str(r["report_status"]).upper()
                            for r in injuries.to_dict("records") if pd.notna(r.get("report_status"))}
    covered = sorted({team for team, key in current_injuries})
    notes.append(f"Current-week injury statuses available for {len(covered)} of {len(teams)} teams. Missing reports mean unknown health, not a healthy roster.")
    starters = set()
    if not depth.empty and "dt" in depth:
        depth["timestamp"] = pd.to_datetime(depth.dt, utc=True, errors="coerce")
        cutoff = pd.Timestamp(as_of)
        cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
        depth = depth[(depth.timestamp.le(cutoff)) & (depth.timestamp.ge(cutoff - pd.Timedelta(days=14)))].copy()
        if not depth.empty:
            depth["team"] = depth.team.map(normalize_team)
            # Latest snapshot for each club, not a stale union of all starters.
            depth = depth[depth.timestamp.eq(depth.groupby("team").timestamp.transform("max"))]
            depth = depth[pd.to_numeric(depth.pos_rank, errors="coerce").eq(1)]
            starters = {(r.team, _name(r.player_name)) for r in depth.itertuples()}
    snaps = snaps[pd.to_numeric(snaps.season).eq(season) & pd.to_numeric(snaps.week).between(max(1, week-7), week-1)].copy()
    if snaps.empty:
        return effects, pd.DataFrame(), notes + ["No prior seven-week snap usage; no automatic player point changes."]
    if "game_type" in snaps:
        snaps = snaps[snaps.game_type.eq("REG")].copy()
    snaps["team"] = snaps.team.map(normalize_team)
    snaps["key"] = snaps.player.map(_name)
    snaps = snaps.drop_duplicates(["game_id", "team", "key"])
    notes.append(f"Snap usage available through Week {int(snaps.week.max())}; trades are inferred from changed roster membership, not a verified transaction feed.")
    # Denominator includes weeks missed by the player. This reduces double counting
    # losses already reflected in team form. Only games represented in snaps count.
    counts = snaps.groupby("team").game_id.nunique().to_dict()
    for (team, key), usage in snaps.groupby(["team", "key"]):
        current = lookup.get(key)
        if current is None:
            continue  # Absence from a partial feed is not a confirmed departure.
        pos = str(usage.iloc[-1].position).upper()
        side = "offense" if pos in OFFENSE else "defense"
        pct = "offense_pct" if side == "offense" else "defense_pct"
        share = float(pd.to_numeric(usage[pct], errors="coerce").fillna(0).sum() / max(1, counts.get(team, 1)))
        value = POSITION_POINTS.get(pos, 0) * np.clip(share, 0, 1)
        risk, reason = 0., ""
        destination = current["team"]
        if destination != team and current["status"] == "ACT":
            risk, reason = 1., f"Roster moved to {destination}"
            if (destination, key) in starters and destination in effects:
                gain = value * .5
                effects[destination][side] += gain
                events.append({"Team": destination, "Player": current["full_name"], "Position": pos,
                               "Reason": f"New starter from {team}; assumed gain", "Unit": side, "Point change": gain})
        elif destination == team:
            status = current_injuries.get((team, key), "")
            if status in REPORT_RISK:
                risk, reason = REPORT_RISK[status], status.title()
            elif str(current["status"]).upper() in UNAVAILABLE:
                risk, reason = 1., f"Roster status {current['status']} (Week {roster_week})"
        if risk and value > .01:
            change = -value * risk
            effects[team][side] += change
            events.append({"Team": team, "Player": current["full_name"], "Position": pos,
                           "Reason": reason, "Unit": side, "Point change": change})
    for units in effects.values():
        for side in units:
            units[side] = float(np.clip(units[side], -8, 4))
    return effects, pd.DataFrame(events), notes


def apply_scenario(prediction, model, home, away, effects, home_adjustment=0., away_adjustment=0.):
    output = prediction.copy()
    h, a = effects.get(home, {}), effects.get(away, {})
    # Losing a defender raises the opponent's score; an offensive loss lowers own score.
    output["home_points"] = max(0., float(output["home_points"]) + h.get("offense", 0) - a.get("defense", 0) + home_adjustment)
    output["away_points"] = max(0., float(output["away_points"]) + a.get("offense", 0) - h.get("defense", 0) + away_adjustment)
    output["home_margin"] = output["home_points"] - output["away_points"]
    output["home_win_probability"] = float(model.probability([output["home_margin"]])[0])
    return output
