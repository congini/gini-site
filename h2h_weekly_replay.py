"""Time-safe weekly replay profiles and final-score grading for Head-to-Head."""

import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from fast_matchup_serving import METRICS, TEAMS, predict_matchup, utc

EASTERN = ZoneInfo('America/New_York')
REPLAY_FILE = Path(__file__).resolve().parent / 'data/h2h_serving/replay_profiles.json'


def kickoff_at(game):
    return datetime.fromisoformat(f"{game['gameday'][:10]}T{game['gametime']}").replace(tzinfo=EASTERN)


def seed_hash(manifest, profiles):
    season = manifest['serving_season']
    features = {team: {metric: profiles[f'{season}:1:{team}'][metric] for metric in METRICS}
                for team in sorted(TEAMS)}
    return hashlib.sha256(json.dumps(features, sort_keys=True).encode()).hexdigest()


def load_replays(path):
    with Path(path).open(encoding='utf-8') as source:
        return json.load(source)


def predict_week(bundle, week, games, archive, now):
    manifest, model, profiles, schedule, loading = bundle
    season = manifest['serving_season']
    opens = min(kickoff_at(game) for game in games)
    interval = next((row for row in manifest['profile_calendar'] if row['week'] == week), None)
    if not interval or not utc(interval['available_at']) < opens:
        replay = archive.get('weeks', {}).get(str(week))
        if not replay or now < opens:
            raise ValueError('No verified pregame inputs are available for this week.')
        if (archive['season'], archive['model_sha256'], archive['feature_sha256'], archive['seed_sha256']) != (
            season, manifest['sha256']['model.json'], manifest['sha256']['feature_definitions.json'],
            seed_hash(manifest, profiles),
        ):
            raise ValueError('The reconstructed profiles do not match this model and preseason seed.')
        if utc(replay['opening_kickoff']) != opens or set(replay['teams']) != TEAMS:
            raise ValueError('The reconstructed profiles do not match this week’s schedule.')
        cutoff = replay['cutoff']
        replay_profiles = {f'{season}:{week}:{team}': dict(
            values, team=team, available_at=cutoff, source_max_available_at=replay['prior_data_bound'],
            valid_until=opens.isoformat(),
        ) for team, values in replay['teams'].items()}
        bundle = manifest, model, replay_profiles, schedule, loading
    else:
        cutoff = interval['available_at']
    if utc(cutoff) > now:
        raise ValueError('Pregame profiles are not yet available.')

    predictions, errors = {}, []
    for game in games:
        away, home = game['away_team'], game['home_team']
        try:
            predictions[game['game_id']] = predict_matchup(
                away, home, home_team=None if str(game['location']).lower() == 'neutral' else home,
                week=week, season=season, as_of=cutoff, kickoff=kickoff_at(game),
                replay=True, prepared_bundle=bundle,
            )
        except ValueError as exc:
            errors.append(f'{away} @ {home}: {exc}')
    return predictions, errors


def read_final_rows(path, season):
    with Path(path).open(encoding='utf-8-sig', newline='') as source:
        rows = [row for row in csv.DictReader(source)
                if row['season'] == str(season) and row['game_type'] == 'REG']
    unique = Counter(row['game_id'] for row in rows)
    return {row['game_id']: row for row in rows if unique[row['game_id']] == 1}


def final_score(game, row, now):
    if not row:
        return None
    try:
        away, home = (float(row[key]) for key in ('away_score', 'home_score'))
        if (row['away_team'], row['home_team'], row['gameday'][:10], int(row['week'])) != (
            game['away_team'], game['home_team'], game['gameday'][:10], game['week'],
        ) or now <= kickoff_at(game):
            return None
        if (all(math.isfinite(score) and score >= 0 and score.is_integer() for score in (away, home))
                and float(row['result']) == home - away and float(row['total']) == away + home):
            return int(away), int(home)
    except (KeyError, TypeError, ValueError):
        pass
    return None


def grade_prediction(prediction, score):
    """Pick the highest-probability final result. Equal top probabilities abstain."""
    away, home = prediction['team_a'], prediction['team_b']
    probabilities = {**prediction['win_probabilities'], 'Tie': prediction['tie_probability']}
    highest = max(probabilities.values())
    picks = [outcome for outcome, probability in probabilities.items() if probability == highest]
    winner = away if score[0] > score[1] else home if score[1] > score[0] else 'Tie'
    return (picks[0], picks[0] == winner) if len(picks) == 1 else (None, None)
