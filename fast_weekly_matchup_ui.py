"""Serve Head-to-Head predictions for scheduled NFL games."""
from datetime import datetime, timezone
from html import escape
import os
import time
from zoneinfo import ZoneInfo

import streamlit as st

from fast_matchup_serving import load_bundle, load_published_profiles, predict_matchup, utc, verify_freshness
from matchup_cards import STYLES, scoreboard


@st.cache_data(ttl=120, max_entries=4, show_spinner=False)
def synced_profiles(ref, release_timestamp, _local):
    try:
        return load_published_profiles(ref, _local)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def render_weekly_matchups(data_dir, signature):
    from matchup_ui import MODEL_VERSION

    st.markdown(STYLES, unsafe_allow_html=True)
    with st.container(key='matchup-panel'):
        render_fast_matchups(data_dir, (MODEL_VERSION, signature))


def show_result(result, assets, meta, featured=True):
    away, home = result['team_a'], result['team_b']
    prediction = {
        'home_points': result['expected_scores'][home],
        'away_points': result['expected_scores'][away],
        'home_margin': result['expected_scores'][home] - result['expected_scores'][away],
        'home_win_probability': result['win_probabilities'][home],
        'tie_probability': result['tie_probability'],
        'score_label': 'Expected score',
    }
    if result['home_team'] is None:
        meta += ' · Neutral site'
    st.markdown(scoreboard(home, away, prediction, assets, meta, featured=featured), unsafe_allow_html=True)
    if featured:
        st.markdown(f'''<div class="m-fast-summary" style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;text-align:center;margin:8px 0 14px;color:#334155;font-size:13px">
<div>Spread<br><strong>{escape(away)} {result['spread_team_a']:+.2f}</strong></div>
<div>Total<br><strong>{result['total']:.2f}</strong></div>
<div>Tie chance<br><strong>{result['tie_probability']:.2%}</strong></div></div>''', unsafe_allow_html=True)
        st.caption('Scores show rounded expected points. Spread and total use unrounded values; win chances account for ties.')


def render_fast_matchups(data_dir, signature):
    from matchup_ui import visual_assets

    started = time.perf_counter()
    st.subheader('Matchup predictor')
    try:
        local = load_bundle()
        ref = os.getenv('GINI_H2H_PUBLISHED_REF')
        serving = synced_profiles(ref, local[0]['created_at'], local) if ref else None
        if serving is not None:
            st.session_state['fast_last_published_bundle'] = serving
        available = [local, st.session_state.get('fast_last_published_bundle', local)]
        serving = max(available, key=lambda candidate: utc(candidate[0]['created_at']))
        manifest, _, _, schedule, _ = serving
        verify_freshness(manifest)
    except (ValueError, OSError, KeyError) as exc:
        st.warning(str(exc))
        st.info('Predictions will resume after the saved team data is updated.')
        return

    now = datetime.now(timezone.utc)
    calendar = {row['week']: row for row in manifest['profile_calendar']}
    latest_week = max(calendar)
    current_week = max((week for week, row in calendar.items()
                        if utc(row['available_at']) <= now < utc(row['valid_until'])), default=None)
    if st.session_state.get('fast_profile_release') != manifest['created_at']:
        st.session_state['fast_week_2026'] = current_week or min(latest_week + 1, 18)
        st.session_state['fast_profile_release'] = manifest['created_at']

    week_col, game_col = st.columns([1, 2], vertical_alignment='bottom')
    week = week_col.selectbox('Prediction week', list(range(1, 19)), format_func=lambda w: f'Week {w}',
                              key='fast_week_2026')
    if week not in calendar:
        st.warning(f'Predictions for Week {week} are not available yet. The latest available profiles are for Week {latest_week}.')
        return

    games = [game for game in schedule if game['week'] == week]
    if not games:
        st.info(f'No scheduled games are available for Week {week}.')
        return
    labels = {game['game_id']: f"{game['away_team']} @ {game['home_team']}" for game in games}
    selected = game_col.selectbox('Game', list(labels), format_func=labels.get, key=f'fast_game_{week}')

    available_at = calendar[week]['available_at']
    if current_week is None:
        st.warning('Current pregame profiles are unavailable. Saved weeks can be viewed as historical replays.')
    if week != current_week:
        cutoff = utc(available_at).astimezone(ZoneInfo('America/New_York'))
        st.info(f"Historical pregame replay using information saved {cutoff.strftime('%b %d, %Y at %I:%M %p')} Eastern.")
    st.caption(f'2026 NFL season · Week {week}')

    slate_key = (week, manifest['created_at'])
    if st.session_state.get('fast_weekly_slate', (None,))[0] != slate_key:
        predictions = {}
        errors = []
        for game in games:
            game_id = game['game_id']
            venue = None if str(game.get('location')).lower() == 'neutral' else game['home_team']
            try:
                predictions[game_id] = predict_matchup(
                    game['away_team'], game['home_team'], home_team=venue, week=week,
                    as_of=available_at, replay=True, prepared_bundle=serving,
                )
            except ValueError as exc:
                errors.append(f'{labels[game_id]}: {exc}')
        st.session_state['fast_weekly_slate'] = (slate_key, predictions, errors)

    _, predictions, errors = st.session_state['fast_weekly_slate']
    for error in errors:
        st.warning(error)
    assets = visual_assets(str(data_dir), signature)
    meta = f'Week {week} matchup'
    if selected in predictions:
        show_result(predictions[selected], assets, meta)
    others = [result for game_id, result in predictions.items() if game_id != selected]
    for offset in range(0, len(others), 2):
        for col, result in zip(st.columns(2), others[offset:offset + 2]):
            with col:
                show_result(result, assets, meta, featured=False)
    st.session_state['fast_page_server_ms'] = (time.perf_counter() - started) * 1000
