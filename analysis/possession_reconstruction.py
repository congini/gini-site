"""Experimental NFL possession reconstruction; no production imports or model fitting.

Boundaries follow ordered live plays, possession-team changes, kickoffs and half
boundaries. Source drive identifiers/results are audit evidence only. Scores are
constructed from event flags, never filled from final scores or score deltas.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
import pandas as pd

VERSION = "possession-reconstruction-v1.3"
SCRIMMAGE = {"pass", "run", "qb_kneel", "qb_spike"}
LIVE = SCRIMMAGE | {"punt", "field_goal"}
ALIASES = {"LAR": "LA", "STL": "LA", "SD": "LAC", "OAK": "LV", "JAC": "JAX", "WSH": "WAS"}


def text(value):
    return "" if pd.isna(value) else str(value)


def team(value):
    value = text(value).upper()
    return ALIASES.get(value, value)


def flag(row, name):
    return row.get(name, 0) == 1


def clock_seconds(value):
    match = re.fullmatch(r"(\d{1,2}):(\d{2})", text(value))
    return int(match[1]) * 60 + int(match[2]) if match else np.nan


def elapsed(row):
    q = row.get("qtr", np.nan)
    seconds = row.get("quarter_seconds_remaining", np.nan)
    if pd.isna(seconds):
        seconds = clock_seconds(row.get("time"))
    if pd.isna(q) or pd.isna(seconds):
        return np.nan
    # Regular-season overtime has been ten minutes since 2017.
    period = 600 if row.get("season", 2024) >= 2017 else 900
    return (int(q)-1)*900 + 900-seconds if q <= 4 else 3600+(int(q)-5)*period+period-seconds


def phase(row):
    q = row.get("qtr", 1)
    return 1 if q <= 2 else 2 if q <= 4 else int(q)-2


@dataclass
class Reconstruction:
    possessions: pd.DataFrame
    events: pd.DataFrame
    plays: pd.DataFrame
    issues: pd.DataFrame
    reconciliation: pd.DataFrame
    drive_audit: pd.DataFrame
    turnovers: pd.DataFrame


def reconstruct(pbp: pd.DataFrame, schedules: pd.DataFrame, season=2024):
    """Return inspectable possession/event tables and independent score checks.

    Return-only control segments are included, explicitly marked, and can have
    zero offensive plays. Null starting spots are preserved rather than guessed.
    Inputs are copied; no file writes or network operations occur here.
    """
    p = pbp.copy()
    s = schedules.copy()
    required = {"season", "season_type", "week", "game_id", "play_id", "home_team", "away_team", "posteam", "defteam", "play_type", "qtr"}
    if not required.issubset(p):
        raise ValueError(f"Missing PBP fields: {sorted(required-set(p))}")
    p = p[p.season.eq(season) & p.season_type.eq("REG")].copy()
    game_type = s["game_type"] if "game_type" in s else s["season_type"]
    s = s[s.season.eq(season) & game_type.eq("REG")].copy()
    if s.game_id.duplicated().any():
        raise ValueError("Duplicate official schedule game IDs")
    if set(p.game_id)-set(s.game_id):
        raise ValueError("PBP games are absent from the official schedule; reconcile input coverage")
    missing_games = set(s.game_id)-set(p.game_id)
    p = p[p.game_id.isin(s.game_id)].copy()
    for col in ["home_team", "away_team", "posteam", "defteam", "td_team"]:
        if col in p:
            p[col] = p[col].map(team)
    for col in ["home_team", "away_team"]:
        s[col] = s[col].map(team)
    issue_rows, possessions, events, assignments = [], [], [], []

    def issue(game, play, code, detail, severity="warning", possession=""):
        issue_rows.append(dict(game_id=game, play_id=play, possession_id=possession,
                               code=code, severity=severity, detail=detail))

    for gid in sorted(missing_games):
        issue(gid, np.nan, "missing_game_pbp", "Official game has no PBP rows", "error")

    deleted = p.get("play_deleted", pd.Series(0, index=p.index)).eq(1)
    for r in p[deleted].to_dict("records"):
        issue(r["game_id"], r["play_id"], "deleted_play_excluded", "Excluded source play_deleted=1", "info")
    p = p[~deleted].copy()
    if p.duplicated(["game_id", "play_id"]).any():
        raise ValueError("Duplicate nondeleted game_id/play_id; resolve source versions explicitly")
    p["_source_order"] = np.arange(len(p))
    p["_order"] = pd.to_numeric(p.get("order_sequence", p.play_id), errors="coerce").fillna(p.play_id)
    p = p.sort_values(["game_id", "_order", "_source_order"], kind="stable")
    for gid, frame in p.groupby("game_id", sort=True):
        rows = frame.to_dict("records")
        current, pending_try = None, None
        game_possessions = []
        teams = {rows[0]["home_team"], rows[0]["away_team"]}

        def start(r, kind="offensive"):
            nonlocal current
            number = len(game_possessions)+1
            current = dict(possession_id=f"{gid}_P{number:02d}", season=season, week=int(r["week"]),
                           game_id=gid, possession_number=number, offense=r["posteam"],
                           defense=r["defteam"], possession_type=kind, _rows=[], _live=[],
                           _phase=phase(r), _terminal="", _end=np.nan)
            game_possessions.append(current)

        def finish(boundary=None, reason=""):
            nonlocal current
            if current is None:
                return
            live = current["_live"]
            last = live[-1] if live else current["_rows"][-1]
            terminal = current["_terminal"]
            if not terminal:
                if reason == "half":
                    terminal = "end_of_half" if current["_phase"] == 1 else "end_of_regulation"
                elif reason == "game":
                    terminal = "end_of_game"
                elif last.get("down") == 4 and not flag(last, "first_down") and not flag(last, "first_down_penalty"):
                    terminal = "turnover_on_downs"
                else:
                    terminal = "other_unresolved"
                    issue(gid, last["play_id"], "unresolved_boundary", "Team changed without a recognized terminal event", possession=current["possession_id"])
            current["outcome"] = terminal
            current["_boundary"] = boundary
            current = None

        def assign(r):
            current["_rows"].append(r)
            if r["play_type"] in LIVE:
                current["_live"].append(r)
            assignments.append(dict(game_id=gid, play_id=r["play_id"],
                                    possession_id=current["possession_id"],
                                    source_fixed_drive=r.get("fixed_drive", np.nan),
                                    source_drive=r.get("drive", np.nan), play_type=r["play_type"]))

        def event(r, scorer, points, kind, result="", owner=None):
            if scorer not in teams or points not in {0, 1, 2, 3, 6}:
                issue(gid, r["play_id"], "invalid_scoring_event", f"{kind}: scorer={scorer}, points={points}", "error")
                return
            owner = owner or current
            if owner is None:
                issue(gid, r["play_id"], "unassigned_scoring_event", kind, "error")
            events.append(dict(event_id=f"{gid}_{r['play_id']:g}_{kind}", game_id=gid,
                               play_id=r["play_id"], possession_id=owner["possession_id"] if owner else "",
                               scoring_team=scorer, points=points, event_type=kind, result=result,
                               description=text(r.get("desc"))))

        for r in rows:
            typ = text(r.get("play_type"))
            description = text(r.get("desc"))
            # Descriptions preserve the original ruling before the final replay
            # ruling. Only the final ruling decides whether the play was void.
            final_description = re.split(r"play was REVERSED\.?", description, flags=re.IGNORECASE)[-1]
            nullified = typ == "no_play" or bool(re.search(r"\bNo Play\b", final_description, re.IGNORECASE))
            if nullified and typ == "kickoff":
                issue(gid, r["play_id"], "nullified_kickoff_excluded", "Replay/accepted penalty negates the return; no possession boundary", "info")
                continue
            if nullified and typ in LIVE and not flag(r, "safety"):
                typ = "no_play"
            r["play_type"] = typ
            is_try = typ == "extra_point" or flag(r, "two_point_attempt") or flag(r, "extra_point_attempt")
            if is_try:
                # A retry/no-play attempt must not award points or close a drive.
                between_downs_try = (typ == "no_play" and "enforced between downs" in final_description.lower()
                                    and not re.search(r"\bNo Play\b", final_description, re.IGNORECASE)
                                    and (text(r.get("two_point_conv_result")) in {"success", "failure"}
                                         or text(r.get("extra_point_result")) in {"good", "failed", "blocked", "aborted"}))
                if nullified and not between_downs_try:
                    continue
                if between_downs_try:
                    issue(gid, r["play_id"], "completed_try_between_downs_penalty", "Recorded try result stands; penalty enforced between downs", "info")
                owner = pending_try
                if owner is None:
                    issue(gid, r["play_id"], "orphan_conversion", "No preceding touchdown possession", "error")
                    continue
                if owner is not None:
                    assignments.append(dict(game_id=gid, play_id=r["play_id"], possession_id=owner["possession_id"],
                                            source_fixed_drive=r.get("fixed_drive", np.nan), source_drive=r.get("drive", np.nan), play_type=typ))
                scorer = r["posteam"]
                if flag(r, "defensive_two_point_conv") or flag(r, "defensive_extra_point_conv"):
                    event(r, r["defteam"], 2, "defensive_conversion", "return", owner)
                elif text(r.get("extra_point_result")) == "safety" or text(r.get("two_point_conv_result")) == "safety":
                    issue(gid, r["play_id"], "rare_try_safety", "One-point try safety requires explicit scoring-team confirmation", "error")
                elif flag(r, "two_point_attempt"):
                    result = text(r.get("two_point_conv_result"))
                    if result not in {"success", "failure"}:
                        issue(gid, r["play_id"], "unknown_two_point_result", result, "error")
                    event(r, scorer, 2 if result == "success" else 0, "two_point_conversion", result, owner)
                else:
                    result = text(r.get("extra_point_result"))
                    if result not in {"good", "failed", "blocked", "aborted"}:
                        issue(gid, r["play_id"], "unknown_extra_point_result", result, "error")
                    event(r, scorer, 1 if result == "good" else 0, "extra_point", result, owner)
                pending_try = None
                continue

            if current is not None and phase(r) != current["_phase"]:
                finish(r, "half")
            desc = text(r.get("desc")).upper()
            if typ == "kickoff":
                finish(r, "kickoff")
                pending_try = None
                # Normal kickoff returns are transitions into the next offense.
                # A score/lost return has control but no offensive snap.
                if flag(r, "touchdown") or flag(r, "fumble_lost") or flag(r, "safety"):
                    start(r, "return_only")
                    assign(r)
                elif not flag(r, "own_kickoff_recovery"):
                    # A genuine return with no following snap (e.g. time expires)
                    # is retained, unlike a bare source end-of-game marker.
                    start(r, "return_only")
                    assign(r)
                    continue
                else:
                    continue
            elif typ in LIVE or (typ == "no_play" and flag(r, "penalty") and pd.notna(r.get("down"))):
                if r["posteam"] not in teams or r["defteam"] not in teams or r["posteam"] == r["defteam"]:
                    issue(gid, r["play_id"], "missing_team_context", "Cannot assign live play to offense/defense", "error")
                    continue
                if current is not None and current["offense"] != r["posteam"]:
                    finish(r, "team_change")
                if current is None:
                    start(r)
                elif current["_terminal"]:
                    last = current["_live"][-1] if current["_live"] else current["_rows"][-1]
                    # A muffed punt or interception followed by a return fumble
                    # can give the same team another offensive series. Mere
                    # team continuity must not merge those possessions.
                    retained_block = flag(last, "punt_blocked") and not flag(last, "fumble_lost") and not flag(last, "touchdown")
                    if retained_block:
                        issue(gid, r["play_id"], "retained_blocked_punt", "Same offense continues after its recovered blocked punt", "info", current["possession_id"])
                        current["_terminal"] = ""
                    else:
                        issue(gid, r["play_id"], "same_team_new_possession", current["_terminal"], "info", current["possession_id"])
                        finish(r, "terminal_then_same_team")
                        start(r)
                current["possession_type"] = "offensive"
                assign(r)
                pending_try = None
            else:
                if current is not None and ("END HALF" in desc or "END QUARTER 2" in desc):
                    finish(r, "half")
                elif current is not None and ("END GAME" in desc or "END OF GAME" in desc):
                    finish(r, "game")
                continue

            if typ == "no_play" and not flag(r, "safety"):
                continue
            if flag(r, "touchdown"):
                scorer = r["td_team"]
                offensive_td = scorer == current["offense"] and typ in SCRIMMAGE and not flag(r, "return_touchdown")
                event(r, scorer, 6, "touchdown", "offensive" if offensive_td else "return")
                current["_terminal"] = "touchdown" if scorer == current["offense"] else "defensive_touchdown_other"
                if scorer != current["offense"]:
                    if flag(r, "interception"):
                        current["_terminal"] = "interception"
                    elif flag(r, "fumble_lost"):
                        current["_terminal"] = "fumble_lost"
                    elif typ == "punt":
                        current["_terminal"] = "punt"
                    elif typ == "field_goal":
                        current["_terminal"] = "field_goal_blocked"
                if typ == "kickoff":
                    current["_terminal"] = "kickoff_return_touchdown"
                elif typ == "punt":
                    current["_terminal"] = "punt"
                pending_try = current
            if typ == "field_goal" or flag(r, "field_goal_attempt"):
                result = text(r.get("field_goal_result"))
                event(r, r["posteam"], 3 if result == "made" else 0, "field_goal", result)
                if not current["_terminal"]:
                    current["_terminal"] = "field_goal_made" if result == "made" else "field_goal_blocked" if result == "blocked" else "field_goal_missed"
                if result not in {"made", "missed", "blocked"}:
                    issue(gid, r["play_id"], "unknown_field_goal_result", result, "error")
            if flag(r, "safety"):
                return_fumbler = team(r.get("fumbled_2_team")) or team(r.get("fumbled_1_team"))
                return_safety = typ == "punt" and return_fumbler == r["defteam"]
                event(r, r["posteam"] if return_safety else r["defteam"], 2, "safety", "return_conceded" if return_safety else "conceded")
                current["_terminal"] = "punt" if return_safety else "safety"
                if return_safety:
                    issue(gid, r["play_id"], "punt_return_fumble_safety", "Return team fumbled out of its own end zone; kicking team receives safety points", "info", current["possession_id"])
            if not current["_terminal"]:
                if flag(r, "interception"):
                    current["_terminal"] = "interception"
                elif typ == "punt" or flag(r, "punt_attempt"):
                    current["_terminal"] = "punt"
                elif flag(r, "fumble_lost"):
                    current["_terminal"] = "fumble_lost"
        finish(None, "game")

        for possession in game_possessions:
            assigned = possession.pop("_rows")
            live = possession.pop("_live")
            start_row = next((r for r in assigned if r["play_type"] in LIVE or r["play_type"] == "no_play"), assigned[0])
            last_row = live[-1] if live else assigned[-1]
            start_elapsed = elapsed(start_row)
            last_elapsed = elapsed(last_row)
            boundary = possession.pop("_boundary", None)
            end_elapsed = elapsed(boundary) if boundary is not None else last_elapsed
            end_source = "next_boundary_approximation" if boundary is not None else "last_play_start_lower_bound"
            # Clock metadata may refine duration, but never determines ownership.
            end_clock = clock_seconds(last_row.get("drive_game_clock_end"))
            end_quarter = last_row.get("drive_quarter_end", np.nan)
            if pd.notna(end_clock) and pd.notna(end_quarter):
                candidate = elapsed(dict(qtr=end_quarter, quarter_seconds_remaining=end_clock, season=season))
                if candidate >= last_elapsed and (pd.isna(end_elapsed) or candidate <= end_elapsed):
                    end_elapsed, end_source = candidate, "bounded_source_drive_clock"
                else:
                    issue(gid, last_row["play_id"], "drive_end_clock_rejected", f"Source elapsed {candidate}; last play {last_elapsed}; boundary {end_elapsed}", "warning", possession["possession_id"])
            duration = end_elapsed-start_elapsed
            if not np.isfinite(duration) or duration < 0:
                issue(gid, last_row["play_id"], "invalid_duration", str(duration), "error", possession["possession_id"])
                duration = np.nan
            yardline = start_row.get("yardline_100", np.nan) if possession["possession_type"] == "offensive" else np.nan
            if pd.isna(yardline) or not 0 <= yardline <= 100:
                issue(gid, start_row["play_id"], "unknown_start_field_position", "Return-only segments have no offensive line of scrimmage" if possession["possession_type"] == "return_only" else "Missing/invalid source yardline_100", "warning", possession["possession_id"])
                yardline = np.nan
            possession.update(start_play_id=start_row["play_id"], end_play_id=last_row["play_id"],
                              start_yardline_100=yardline, start_quarter=int(start_row["qtr"]),
                              start_clock=text(start_row.get("time")), start_elapsed_seconds=start_elapsed,
                              end_elapsed_seconds=end_elapsed, approximate_duration_seconds=duration,
                              end_clock_source=end_source, offensive_plays=sum(r["play_type"] in SCRIMMAGE for r in assigned),
                              overtime=bool(start_row["qtr"] > 4))
            if np.isfinite(end_elapsed):
                if end_elapsed <= 3600:
                    end_q = max(1, int(np.ceil(end_elapsed/900)))
                    end_seconds = end_q*900-end_elapsed
                else:
                    ot_length = 600 if season >= 2017 else 900
                    ot_period = max(1, int(np.ceil((end_elapsed-3600)/ot_length)))
                    end_q = 4+ot_period
                    end_seconds = 3600+ot_period*ot_length-end_elapsed
                possession["end_quarter"] = end_q
                possession["end_clock"] = f"{int(end_seconds)//60:02}:{int(end_seconds)%60:02}"
            else:
                possession["end_quarter"], possession["end_clock"] = np.nan, ""
            for key in ["_phase", "_terminal", "_end"]:
                possession.pop(key, None)
            possessions.append(possession)

    pos = pd.DataFrame(possessions)
    ev = pd.DataFrame(events, columns=["event_id", "game_id", "play_id", "possession_id", "scoring_team", "points", "event_type", "result", "description"])
    assigned = pd.DataFrame(assignments)
    turnover_rows = []
    ownership = assigned.set_index(["game_id", "play_id"]).possession_id.to_dict() if not assigned.empty else {}
    resolved_types = assigned.set_index(["game_id", "play_id"]).play_type.to_dict() if not assigned.empty else {}
    for r in p.to_dict("records"):
        typ = resolved_types.get((r["game_id"], r["play_id"]), "")
        if typ not in LIVE | {"kickoff"} or flag(r, "two_point_attempt"):
            continue
        pid = ownership.get((r["game_id"], r["play_id"]), "")
        if flag(r, "interception"):
            turnover_rows.append(dict(game_id=r["game_id"], play_id=r["play_id"], possession_id=pid,
                                      turnover_type="interception", lost_team=r["posteam"], recovered_team=r["defteam"], play_type=typ))
        if flag(r, "fumble_lost"):
            found = False
            for number in [1, 2]:
                lost = team(r.get(f"fumbled_{number}_team"))
                recovered = team(r.get(f"fumble_recovery_{number}_team"))
                if number == 2 and not lost and recovered:
                    # A recorded first recovery establishes which team controlled
                    # the ball before the second fumble; no final score is used.
                    lost = team(r.get("fumble_recovery_1_team"))
                    if lost and recovered != lost:
                        issue(r["game_id"], r["play_id"], "second_fumbler_from_prior_recovery", f"Missing fumbled_2_team; prior recovery establishes {lost} control", "info", pid)
                if lost and recovered and recovered != lost:
                    turnover_rows.append(dict(game_id=r["game_id"], play_id=r["play_id"], possession_id=pid,
                                              turnover_type="fumble_lost", lost_team=lost, recovered_team=recovered, play_type=typ))
                    found = True
            if not found:
                # Lateral chains can contain more fumbles than the two structured
                # recovery slots. Use only an explicit final recovery team from
                # the final ruling, never a final-score residual or team guess.
                final_ruling = re.split(r"play was REVERSED\.?", text(r.get("desc")), flags=re.IGNORECASE)[-1]
                named_recoveries = re.findall(r"\bRECOVERED\s+by\s+([A-Z]{2,3})-", final_ruling, flags=re.IGNORECASE)
                lost = team(r.get("fumbled_2_team")) or team(r.get("fumbled_1_team"))
                recovered = team(named_recoveries[-1]) if named_recoveries else ""
                if lost and recovered in {r["posteam"], r["defteam"]} and recovered != lost:
                    turnover_rows.append(dict(game_id=r["game_id"], play_id=r["play_id"], possession_id=pid,
                                              turnover_type="fumble_lost", lost_team=lost, recovered_team=recovered, play_type=typ))
                    issue(r["game_id"], r["play_id"], "final_fumble_recovery_from_description", f"Structured recovery slots omit final loss; explicit final ruling names {recovered} recovery", "info", pid)
                    found = True
            if not found:
                # Through the opponent end zone can be a turnover without a
                # named recovery. Keep attribution only when the fumbler is known.
                lost = team(r.get("fumbled_1_team"))
                if lost:
                    recovered = r["defteam"] if lost == r["posteam"] else r["posteam"]
                    turnover_rows.append(dict(game_id=r["game_id"], play_id=r["play_id"], possession_id=pid,
                                              turnover_type="fumble_lost", lost_team=lost, recovered_team=recovered, play_type=typ))
                    desc = text(r.get("desc")).lower()
                    is_touchback = "end zone" in desc and "touchback" in desc
                    issue(r["game_id"], r["play_id"], "end_zone_touchback_no_recovery" if is_touchback else "fumble_without_named_recovery", "Loss flag plus known fumbler; opponent receives end-zone touchback" if is_touchback else "Recovery team not independently established", "info" if is_touchback else "error", pid)
                else:
                    issue(r["game_id"], r["play_id"], "unresolved_fumble_attribution", "No fumbler/recovery pair", "error", pid)
    turnovers = pd.DataFrame(turnover_rows, columns=["game_id", "play_id", "possession_id", "turnover_type", "lost_team", "recovered_team", "play_type"])
    if not pos.empty:
        for label in ["offensive_points", "return_points_scored", "points_for", "defensive_return_points_conceded", "touchdowns_scored", "touchdowns_conceded", "field_goal_attempts", "field_goals_made", "interceptions", "fumbles_lost"]:
            pos[label] = 0
        lookup = pos.set_index("possession_id").offense.to_dict()
        indices = dict(zip(pos.possession_id, pos.index))
        own_return_tds = ev[ev.event_type.eq("touchdown") & ev.result.eq("return") & ev.scoring_team.eq(ev.possession_id.map(lookup))].possession_id.tolist()
        for r in ev.to_dict("records"):
            idx = indices.get(r["possession_id"])
            if idx is None:
                continue
            own = r["scoring_team"] == lookup.get(r["possession_id"])
            if own:
                return_score = pos.at[idx, "possession_type"] == "return_only" or r["possession_id"] in own_return_tds or r["event_type"] in {"defensive_conversion", "safety"}
                label = "return_points_scored" if return_score else "offensive_points"
                pos.at[idx, label] += r["points"]
                pos.at[idx, "points_for"] += r["points"]
            else:
                pos.at[idx, "defensive_return_points_conceded"] += r["points"]
            if r["event_type"] == "touchdown":
                pos.at[idx, "touchdowns_scored" if own else "touchdowns_conceded"] += 1
            if r["event_type"] == "field_goal":
                pos.at[idx, "field_goal_attempts"] += 1
                pos.at[idx, "field_goals_made"] += int(r["result"] == "made")
        for kind, label in [("interception", "interceptions"), ("fumble_lost", "fumbles_lost")]:
            own_losses = turnovers[turnovers.turnover_type.eq(kind) & turnovers.lost_team.eq(turnovers.possession_id.map(lookup))]
            counts = own_losses.groupby("possession_id").size()
            pos[label] = pos.possession_id.map(counts).fillna(0).astype(int)
    audit_rows = []
    if not assigned.empty:
        for pid, group in assigned.groupby("possession_id"):
            ids = sorted(group.source_fixed_drive.dropna().unique().tolist())
            raw_ids = sorted(group.source_drive.dropna().unique().tolist())
            audit_rows.append(dict(possession_id=pid, source_fixed_drive_ids="|".join(f"{x:g}" for x in ids), source_fixed_drive_count=len(ids),
                                   source_drive_ids="|".join(f"{x:g}" for x in raw_ids), source_drive_count=len(raw_ids)))
            if len(ids) != 1:
                issue(group.game_id.iloc[0], np.nan, "source_drive_split_or_merge", f"Source fixed IDs: {ids}", "warning", pid)
        for (gid, drive), group in assigned.dropna(subset=["source_fixed_drive"]).groupby(["game_id", "source_fixed_drive"]):
            if group.possession_id.nunique() > 1:
                issue(gid, np.nan, "source_drive_multiple_possessions", f"Source fixed_drive {drive} maps to {group.possession_id.nunique()} reconstructed possessions", "warning")
    reconciliation = []
    totals = ev.groupby(["game_id", "scoring_team"]).points.sum().to_dict() if not ev.empty else {}
    for r in s.to_dict("records"):
        h, a = totals.get((r["game_id"], r["home_team"]), 0), totals.get((r["game_id"], r["away_team"]), 0)
        match = pd.notna(r["home_score"]) and pd.notna(r["away_score"]) and h == r["home_score"] and a == r["away_score"]
        reconciliation.append(dict(game_id=r["game_id"], week=r["week"], home_team=r["home_team"], away_team=r["away_team"],
                                   official_home_score=r["home_score"], official_away_score=r["away_score"],
                                   reconstructed_home_score=h, reconstructed_away_score=a, scores_match=bool(match)))
        if not match:
            issue(r["game_id"], np.nan, "score_mismatch", f"Reconstructed {a}-{h}; official {r['away_score']}-{r['home_score']}", "error")
    return Reconstruction(pos, ev, assigned, pd.DataFrame(issue_rows, columns=["game_id", "play_id", "possession_id", "code", "severity", "detail"]), pd.DataFrame(reconciliation), pd.DataFrame(audit_rows), turnovers)
