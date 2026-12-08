from pathlib import Path

import pandas as pd

from live_leaderboard_recovery import movement_with_reconstruction
from live_leaderboard_weekly import NFL_TEAMS


ROOT = Path(__file__).resolve().parents[1]


def test_restored_week_uses_adjacent_week_ranks_in_both_directions():
    recorded = pd.read_csv(ROOT / "data/live_leaderboard_weekly_history.csv")
    reconstructed = pd.read_csv(ROOT / "data/live_leaderboard_reconstructed_history.csv")
    schedule = pd.read_csv(ROOT / "data/games_2005_onward.csv", low_memory=False)
    week11 = recorded.loc[recorded["snapshot_week"].eq("2026-Week-11")]
    week12 = reconstructed.loc[reconstructed["snapshot_week"].eq("2026-Week-12")]
    week13 = recorded.loc[recorded["snapshot_week"].eq("2026-Week-13")]
    captured_sample = pd.concat([week11, week13])

    assert set(week12["team"]) == NFL_TEAMS
    assert week12.sort_values("live_rank")["live_market_score"].is_monotonic_decreasing
    for current, previous, key, prior_is_reconstructed in [
        (week12, week11, "2026-Week-12", False),
        (week13, week12, "2026-Week-13", True),
    ]:
        result = movement_with_reconstruction(
            current, captured_sample, reconstructed, key, schedule, historical=True
        )
        expected = current["team"].map(previous.set_index("team")["live_rank"]).astype(int)
        assert result["weekly_movement_available"].all()
        assert result["weekly_comparison_reconstructed"].eq(prior_is_reconstructed).all()
        assert result["weekly_rank_change"].astype(int).equals(expected - current["live_rank"])
        assert result["weekly_rank_change"].sum() == 0
        assert result["live_market_score"].equals(current["live_market_score"])

    for unreviewed in [
        reconstructed.assign(snapshot_status=""),
        reconstructed.drop(index=week12.index[0]),
    ]:
        result = movement_with_reconstruction(
            week13, captured_sample, unreviewed, "2026-Week-13", schedule, historical=True
        )
        assert not result["weekly_movement_available"].any()
