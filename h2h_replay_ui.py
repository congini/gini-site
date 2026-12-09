"""Render the Head-to-Head schedule, final scores and weekly accuracy."""
from datetime import datetime, timezone
from html import escape
import os
from pathlib import Path
import time

import streamlit as st

from fast_matchup_serving import load_bundle, load_published_profiles, signature as file_signature, utc, verify_freshness
from h2h_weekly_replay import REPLAY_FILE, final_score, grade_prediction, load_replays, predict_week, read_final_rows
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


@st.cache_data(max_entries=4, show_spinner=False)
def saved_final_rows(file, season):
    return read_final_rows(file[0], season)


@st.cache_data(max_entries=4, show_spinner=False)
def saved_replays(file):
    return load_replays(file[0])


def show_result(result, assets, meta, score=None, featured=True):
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
    actual = ''
    if score is not None:
        pick, correct = grade_prediction(result, score)
        verdict = f"Pick: {pick} · {'Correct' if correct else 'Incorrect'}" if pick else 'No pick'
        actual = f'Final: {away} {score[0]} – {home} {score[1]} · {verdict}'
    st.markdown(scoreboard(home, away, prediction, assets, meta, featured=featured, actual=actual),
                unsafe_allow_html=True)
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
    season = manifest['serving_season']
    calendar = {row['week']: row for row in manifest['profile_calendar'] if utc(row['available_at']) <= now}
    if not calendar:
        st.info('Pregame profiles are not available yet.')
        return
    current_week = max((week for week, row in calendar.items()
                        if now < utc(row['valid_until'])), default=None)
    replay_path = file_signature(REPLAY_FILE) if REPLAY_FILE.exists() else None
    try:
        archive = saved_replays(replay_path) if replay_path else {}
    except (ValueError, OSError):
        archive = {}
    try:
        final_rows = saved_final_rows(file_signature(Path(data_dir) / 'games_2005_onward.csv'), season)
    except (KeyError, OSError):
        final_rows = {}
        st.warning('Final scores are temporarily unavailable.')

    games_by_week = {}
    finals_by_week = {}
    for game in schedule:
        week = game['week']
        games_by_week.setdefault(week, []).append(game)
        score = final_score(game, final_rows.get(game['game_id']), now)
        if score is not None:
            finals_by_week.setdefault(week, {})[game['game_id']] = score

    latest_week = max(max(calendar), max(finals_by_week, default=0))
    week_options = list(range(1, latest_week + 1))
    slate_key = (manifest['created_at'], replay_path)
    if st.session_state.get('fast_profile_release') != slate_key:
        st.session_state['fast_week_2026'] = current_week or latest_week
        st.session_state['fast_profile_release'] = slate_key
        st.session_state['fast_weekly_replays'] = {}

    week_col, game_col = st.columns([1, 2], vertical_alignment='bottom')
    week = week_col.selectbox('Prediction week', week_options, format_func=lambda w: f'Week {w}',
                              key='fast_week_2026')
    games = games_by_week.get(week, [])
    if not games:
        st.info(f'No scheduled games are available for Week {week}.')
        return
    labels = {game['game_id']: f"{game['away_team']} @ {game['home_team']}" for game in games}
    selected = game_col.selectbox('Game', list(labels), format_func=labels.get, key=f'fast_game_{week}')

    slates = st.session_state['fast_weekly_replays']
    for number in sorted({week, *finals_by_week}):
        if number not in slates:
            try:
                slates[number] = predict_week(serving, number, games_by_week[number], archive, now)
            except (ValueError, KeyError, TypeError) as exc:
                if number == week:
                    st.warning(str(exc))

    predictions, errors = slates.get(week, ({}, []))
    for error in errors:
        st.warning(error)

    summaries = []
    for number, finals in sorted(finals_by_week.items()):
        projected, _ = slates.get(number, ({}, []))
        grades = [grade_prediction(projected[game_id], score)[1] for game_id, score in finals.items()
                  if game_id in projected]
        graded = [grade for grade in grades if grade is not None]
        correct = sum(graded)
        accuracy = f'{correct / len(graded):.1%}' if graded else '—'
        summaries.append({'Week': number, 'Correct': correct, 'Picks graded': len(graded),
                          'Final games': len(finals), 'Accuracy': accuracy})
        if number == week and graded:
            st.markdown(f'**Week {week} accuracy · {correct} of {len(graded)} correct ({accuracy})**')

    if summaries:
        with st.expander('Accuracy by week'):
            st.dataframe(summaries, hide_index=True, width='stretch')
            st.caption('The current model is replayed with pregame inputs. Accuracy counts graded picks once games are final.')

    assets = visual_assets(str(data_dir), signature)
    meta = f'Week {week} matchup'
    finals = finals_by_week.get(week, {})
    if selected in predictions:
        show_result(predictions[selected], assets, meta, finals.get(selected))
    elif selected in finals:
        away_score, home_score = finals[selected]
        st.write(f'Final: {labels[selected]} · {away_score}–{home_score} · Pick unavailable')
    others = [(game_id, result) for game_id, result in predictions.items() if game_id != selected]
    for offset in range(0, len(others), 2):
        for col, (game_id, result) in zip(st.columns(2), others[offset:offset + 2]):
            with col:
                show_result(result, assets, meta, finals.get(game_id), featured=False)
    st.session_state['fast_page_server_ms'] = (time.perf_counter() - started) * 1000
