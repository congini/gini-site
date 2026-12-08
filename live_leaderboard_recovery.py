"""Rank comparisons for reviewed historical leaderboard reconstructions."""

import pandas as pd

from live_leaderboard_history import parse_week_key
from live_leaderboard_weekly import (
    calculate_weekly_rank_movement,
    finalized_week_snapshot,
    valid_rank_population,
    week_finalization_cutoff,
)


def reviewed_reconstruction(reconstructed, captured, key, schedule):
    """Accept only a complete replay explicitly reviewed for rank comparisons."""
    parsed = parse_week_key(key)
    if not parsed or reconstructed.empty or not {
        "snapshot_week", "snapshot_kind", "snapshot_status",
        "data_through_week", "live_market_score",
    }.issubset(reconstructed):
        return pd.DataFrame()
    if "snapshot_week" in captured and captured["snapshot_week"].eq(key).any():
        return pd.DataFrame()
    rows = reconstructed.loc[reconstructed["snapshot_week"].eq(key)]
    if not valid_rank_population(rows, parsed[0]) or week_finalization_cutoff(schedule, key) is None:
        return pd.DataFrame()
    if not (
        rows["snapshot_kind"].eq("reconstructed").all()
        and rows["snapshot_status"].eq("reviewed_reconstruction").all()
        and pd.to_numeric(rows["data_through_week"], errors="coerce").eq(parsed[1]).all()
        and pd.to_numeric(rows["live_market_score"], errors="coerce").between(45, 120).all()
    ):
        return pd.DataFrame()
    return rows


def movement_with_reconstruction(leaderboard, captured, reconstructed, key, schedule, *, historical):
    """Use finalized captures first and disclose comparisons involving a replay."""
    output = calculate_weekly_rank_movement(leaderboard, captured, key, schedule, historical=historical)
    parsed = parse_week_key(key)
    if not parsed or parsed[1] <= 1 or not valid_rank_population(output, parsed[0]):
        return output
    previous_key = f"{parsed[0]}-Week-{parsed[1] - 1:02d}"
    current_frozen = finalized_week_snapshot(captured, key, schedule) if historical else output
    current_replay = (
        reviewed_reconstruction(reconstructed, captured, key, schedule)
        if historical and current_frozen.empty else pd.DataFrame()
    )
    if historical and current_frozen.empty and current_replay.empty:
        return output
    if not current_replay.empty:
        displayed_ranks = output.set_index("team")["live_rank"].astype(int).sort_index()
        if not displayed_ranks.equals(current_replay.set_index("team")["live_rank"].astype(int).sort_index()):
            return output
    previous = finalized_week_snapshot(captured, previous_key, schedule)
    previous_replay = previous.empty
    if previous_replay:
        previous = reviewed_reconstruction(reconstructed, captured, previous_key, schedule)
    if previous.empty or (current_replay.empty and not previous_replay):
        return output
    ranks = pd.to_numeric(previous.set_index("team")["live_rank"])
    output["previous_week_rank"] = output["team"].map(ranks).astype("Int64")
    output["weekly_rank_change"] = output["previous_week_rank"] - pd.to_numeric(output["live_rank"]).astype("Int64")
    output["weekly_movement_available"] = True
    output["weekly_comparison_reconstructed"] = previous_replay
    return output
