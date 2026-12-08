from datetime import datetime, timedelta
from pathlib import Path

from streamlit.testing.v1 import AppTest

import fast_weekly_matchup_ui
from fast_matchup_serving import load_bundle, predict_matchup, utc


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

    monkeypatch.setattr(fast_weekly_matchup_ui, 'datetime', FrozenClock)
    page = Path(__file__).resolve().parents[1] / 'pages' / 'Predictive_Model.py'
    app = AppTest.from_file(str(page), default_timeout=30)
    app.query_params['predictor_tool'] = 'Head-to-Head Matchups'
    app.run()

    assert not app.exception
    assert [item.label for item in app.selectbox] == ['Prediction week', 'Game']
    assert not any('Build a matchup' in tab.label for tab in app.tabs)
    assert not any(button.label in {'Predict', 'Swap'} for button in app.button)

    week_games = [game for game in schedule if game['week'] == week]
    _, results, errors = app.session_state['fast_weekly_slate']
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

    earlier = min(manifest['profile_calendar'], key=lambda row: row['week'])['week']
    app.selectbox(key='fast_week_2026').set_value(earlier).run()
    assert not app.exception
    assert any('Historical pregame replay' in item.value for item in app.info)
