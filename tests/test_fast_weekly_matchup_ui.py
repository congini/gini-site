from datetime import datetime, timedelta
from pathlib import Path

from streamlit.testing.v1 import AppTest

import h2h_results_ui
from fast_matchup_serving import load_bundle, predict_matchup, utc
from h2h_weekly_replay import final_score, grade_prediction, kickoff_at, load_replays, predict_week, REPLAY_FILE


def test_head_to_head_opens_with_scheduled_games_only(monkeypatch):
    monkeypatch.delenv('GINI_H2H_PUBLISHED_REF', raising=False)
    bundle = load_bundle()
    manifest, _, _, schedule, _ = bundle
    current = max(manifest['profile_calendar'], key=lambda row: row['week'])
    week = current['week']

    class FrozenClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return (utc(current['available_at']) + timedelta(minutes=1)).astimezone(tz)

    monkeypatch.setattr(h2h_results_ui, 'datetime', FrozenClock)
    page = Path(__file__).resolve().parents[1] / 'pages' / 'Predictive_Model.py'
    app = AppTest.from_file(str(page), default_timeout=30)
    app.query_params['predictor_tool'] = 'Head-to-Head Matchups'
    app.run()

    assert not app.exception
    assert [item.label for item in app.selectbox] == ['Prediction week', 'Game']
    assert app.selectbox(key='fast_week_2026').options == [f'Week {number}' for number in range(1, week + 1)]
    assert not any('Build a matchup' in tab.label for tab in app.tabs)
    assert not any(button.label in {'Predict', 'Swap'} for button in app.button)

    week_games = [game for game in schedule if game['week'] == week]
    results, errors = app.session_state['fast_weekly_replays'][week]
    assert not errors
    assert list(results) == [game['game_id'] for game in week_games]
    changed = week_games[1]
    away, home = changed['away_team'], changed['home_team']
    expected = predict_matchup(away, home, home_team=None if changed['location'] == 'Neutral' else home,
                               week=week, as_of=current['available_at'], replay=True, prepared_bundle=bundle)
    assert results[changed['game_id']]['expected_scores'] == expected['expected_scores']
    assert results[changed['game_id']]['win_probabilities'] == expected['win_probabilities']

    app.selectbox(key=f'fast_game_{week}').set_value(changed['game_id']).run()
    markup = [item.value for item in app.markdown]
    assert not app.exception
    assert any(f'm-match m-featured" data-home="{home}" data-away="{away}"' in value for value in markup)
    assert sum(value.startswith('<section class="m-match ') for value in markup) == len(week_games)
    assert not any('class="m-history-scores"' in value for value in markup)
    assert any(f'Week {week} accuracy' in value and 'Awaiting final scores' in value for value in markup)
    assert markup[-1].startswith('<section class="m-week-history"')
    assert all(f'>W{number}</span>' in markup[-1] for number in range(1, week))
    assert f'>W{week}</span>' not in markup[-1]
    assert not app.dataframe

    for earlier in (1, 11, 12, 13):
        app.selectbox(key='fast_week_2026').set_value(earlier).run()
        assert not app.exception
        assert not any('Historical pregame replay' in item.value for item in app.info)
        markup = [item.value for item in app.markdown]
        summary, = [value for value in markup if value.startswith('<section class="m-week-accuracy"')]
        assert f'Week {earlier} accuracy' in summary
        games_count = sum(game['week'] == earlier for game in schedule)
        assert f'of {games_count} replay picks correct' in summary
        comparisons = [value for value in markup if 'class="m-history-scores"' in value]
        assert len(comparisons) == games_count
        assert all('role="group" aria-label="Projected"' in value
                   and 'role="group" aria-label="Final score"' in value for value in comparisons)
        assert all('class="m-pick m-pick-' in value for value in comparisons)
        assert markup.index(summary) < markup.index(comparisons[0])
        assert markup[-1].startswith('<section class="m-week-history"')
        assert f'aria-current="true" title="Week {earlier}:' in markup[-1]
        assert f'Overall accuracy through Week {earlier}</span>' in markup[-1]
        assert f'>W{earlier + 1}</span>' not in markup[-1]
        assert not app.dataframe

    app.selectbox(key='fast_week_2026').set_value(12).run()
    markup = [item.value for item in app.markdown]
    assert any('9 of 16 replay picks correct' in value and '56.2%' in value for value in markup)

    app.selectbox(key='fast_week_2026').set_value(8).run()
    history = app.markdown[-1].value
    assert history.count('<li') == 8
    assert 'Overall accuracy through Week 8</span>' in history
    assert '<strong>57.0%</strong><span>69 of 121 picks correct</span>' in history
    assert '>W9</span>' not in history


def test_archival_replays_use_only_earlier_weeks_and_reject_after_kickoff_snapshot():
    bundle = load_bundle()
    manifest, _, _, schedule, _ = bundle
    archive = load_replays(REPLAY_FILE)
    now = utc(manifest['created_at'])
    assert set(archive['weeks']) == {'11', '12', '13'}
    for key, replay in archive['weeks'].items():
        week = int(key)
        assert set(replay['prior_game_ids']) == {game['game_id'] for game in schedule if game['week'] < week}
        games = [game for game in schedule if game['week'] == week]
        assert utc(replay['prior_data_bound']) <= utc(replay['cutoff']) < min(map(kickoff_at, games))
        scores, errors = predict_week(bundle, week, games, archive, now)
        assert not errors
        assert set(scores) == {game['game_id'] for game in games}
        assert {result['as_of'] for result in scores.values()} == {utc(replay['cutoff']).isoformat()}


def test_final_scores_and_grading_use_correct_teams_and_do_not_grade_future_games():
    game = load_bundle()[3][0]
    kickoff = kickoff_at(game)
    row = dict(game, week=str(game['week']), away_score='21.0', home_score='27.0', result='6.0', total='48.0')
    assert final_score(game, row, kickoff - timedelta(seconds=1)) is None
    now = kickoff + timedelta(days=1)
    assert final_score(game, dict(row, away_team=game['home_team']), now) is None
    assert final_score(game, dict(row, result='-6.0'), now) is None
    assert final_score(game, row, now) == (21, 27)
    away, home = game['away_team'], game['home_team']
    pick = {'team_a': away, 'team_b': home, 'win_probabilities': {away: .3, home: .69}, 'tie_probability': .01}
    assert grade_prediction(pick, (21, 27)) == (home, True)
    assert grade_prediction(pick, (27, 21)) == (home, False)
    assert grade_prediction(pick, (21, 21)) == (home, False)
