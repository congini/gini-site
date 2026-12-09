"""Offline only. Rebuild missed weekly snapshots without using target-week results."""

import argparse
from datetime import datetime, time, timedelta, timezone
import json
from pathlib import Path

import pandas as pd

from analysis.possession_features import team_game_statistics
from analysis.possession_reconstruction import reconstruct
from fast_matchup_serving import METRICS, TEAMS, load_bundle, utc
from h2h_profile_features import increment_core
from h2h_profile_refresh import digest
from h2h_weekly_replay import EASTERN, REPLAY_FILE, kickoff_at, seed_hash
from matchup_model import prepare_schedule


def build_replay_archive(bundle, schedule, pbp, now):
    manifest, _, profiles, fixtures, _ = bundle
    season = manifest['serving_season']
    calendar = {row['week']: utc(row['available_at']) for row in manifest['profile_calendar']}
    seed = {team: {metric: profiles[f'{season}:1:{team}'][metric] for metric in METRICS} for team in TEAMS}
    raw_games = schedule.loc[schedule.season.eq(season) & schedule.game_type.eq('REG')]
    if raw_games.game_id.duplicated().any():
        raise ValueError('Duplicate regular-season game IDs in source schedule')
    games = prepare_schedule(raw_games)
    if set(games.game_id) != {game['game_id'] for game in fixtures}:
        raise ValueError('Source and serving schedule game IDs do not match')

    replay = {}
    for week in sorted(set(games.week)):
        slate = [game for game in fixtures if game['week'] == week]
        # Future flex games can be listed without kickoff times.
        if min(game['gameday'][:10] for game in slate) > now.astimezone(EASTERN).date().isoformat():
            continue
        if not all(kickoff_at(game) < now for game in slate):
            continue
        opens = min(kickoff_at(game) for game in slate)
        if week in calendar and calendar[week] < opens:
            continue
        if week == 1:
            raise ValueError('The approved Week 1 preseason snapshot is required')
        cutoff = opens - timedelta(seconds=1)
        prior = games.loc[games.week.lt(week)]
        prior_bound = datetime.combine(prior.gameday.max().date() + timedelta(days=2), time.min, EASTERN)
        if prior_bound > cutoff or prior[['away_score', 'home_score']].isna().any().any():
            raise ValueError(f'Prior games fail the Week {week} pregame cutoff or final-score checks')
        prior_pbp = (pbp.loc[pbp.season.eq(season) & pbp.season_type.eq('REG') & pbp.game_id.isin(prior.game_id)]
                     .sort_values(['game_id', 'play_id']))
        ends = prior_pbp.groupby('game_id').tail(1)
        if set(ends.game_id) != set(prior.game_id) or not ends.desc.fillna('').str.strip().eq('END GAME').all():
            raise ValueError(f'Prior play-by-play is missing final evidence for Week {week}')
        rebuilt = reconstruct(prior_pbp, prior, season)
        if set(rebuilt.reconciliation.game_id) != set(prior.game_id) or not rebuilt.reconciliation.scores_match.all():
            raise ValueError(f'Prior play-by-play scores do not reconcile for Week {week}')
        statistics = team_game_statistics(prior_pbp, prior, rebuilt.turnovers)
        replay[str(week)] = dict(opening_kickoff=opens.isoformat(), cutoff=cutoff.isoformat(),
                                prior_data_bound=prior_bound.isoformat(), prior_games=len(prior),
                                prior_game_ids=sorted(prior.game_id), prior_pbp_sha256=digest(prior_pbp),
                                teams=increment_core(seed, prior, statistics, week))
    return dict(season=season, model_sha256=manifest['sha256']['model.json'],
                feature_sha256=manifest['sha256']['feature_definitions.json'], seed_sha256=seed_hash(manifest, profiles),
                availability_basis='Retrospective reconstruction from final earlier-week games; cutoff is not a publication timestamp',
                weeks=replay)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pbp', required=True, type=Path, help='Downloaded nflverse play-by-play parquet')
    parser.add_argument('--schedule', type=Path, default=REPLAY_FILE.parents[1] / 'games_2005_onward.csv')
    parser.add_argument('--output', type=Path, default=REPLAY_FILE)
    args = parser.parse_args()
    result = build_replay_archive(load_bundle(), pd.read_csv(args.schedule, low_memory=False),
                                  pd.read_parquet(args.pbp), datetime.now(timezone.utc))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print({week: row['prior_games'] for week, row in result['weeks'].items()})
