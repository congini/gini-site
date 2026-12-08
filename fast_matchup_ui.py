"""Existing matchup visuals with an explicitly experimental fast serving path."""
from datetime import datetime,timezone
from html import escape
import json
import os
import time
from zoneinfo import ZoneInfo
import streamlit as st
from fast_matchup_serving import load_bundle,load_published_profiles,predict_matchup,verify_freshness,utc
from matchup_cards import scoreboard,section_navigation_styles

VENUES = ["Away team's stadium", "Home team's stadium", "Neutral site"]


@st.cache_data(ttl=120, max_entries=4, show_spinner=False)
def synced_profiles(ref, release_timestamp, _local):
    try:
        return load_published_profiles(ref, _local)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def scheduled_venue(schedule, week, selected, opponent, fallback):
    """Default only: the existing venue values and inference mapping are retained."""
    games=[g for g in schedule if g['week']==week and
           {g['home_team'],g['away_team']}=={selected,opponent}]
    if len(games)!=1:
        return fallback
    game=games[0]
    if str(game.get('location','')).lower()=='neutral':
        return 'Neutral site'
    return "Away team's stadium" if game['home_team']==selected else "Home team's stadium"


def venue_labels(selected, opponent, assets):
    def place(team):
        asset=assets.get(team,{})
        name=asset.get('name',team)
        nick=asset.get('nick','')
        return name[:-len(nick)].strip() if nick and name.endswith(nick) else name
    a,b=place(selected),place(opponent)
    if a==b:
        a=assets.get(selected,{}).get('nick',selected)
        b=assets.get(opponent,{}).get('nick',opponent)
    return dict(zip(VENUES,[f'{a} Home',f'{b} Home','Neutral Site']))


def zero_adjustments():
    st.session_state['matchup_manual_away']=0.
    st.session_state['matchup_manual_home']=0.


def show_result(result,assets,meta,featured=True):
    a,b=result['team_a'],result['team_b'];home=result['home_team'] or b;away=b if home==a else a
    prediction=dict(home_points=result['expected_scores'][home],away_points=result['expected_scores'][away],
        home_margin=result['expected_scores'][home]-result['expected_scores'][away],
        home_win_probability=result['win_probabilities'][home],tie_probability=result['tie_probability'],score_label='Expected score')
    if result['home_team'] is None:meta+=' · Neutral site'
    card=scoreboard(home,away,prediction,assets,meta,scenario=result['scenario'],display_order=(a,b),featured=featured)
    if 'request_id' in result:card=card.replace('<section ',f'<section data-fast-request="{int(result["request_id"])}" ',1)
    st.markdown(card,unsafe_allow_html=True)
    if not featured:return
    st.markdown(f'''<div class="m-fast-summary" style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;text-align:center;margin:8px 0 14px;color:#334155;font-size:13px">
<div>Spread<br><strong>{escape(a)} {result['spread_team_a']:+.2f}</strong></div>
<div>Total<br><strong>{result['total']:.2f}</strong></div>
<div>Tie chance<br><strong>{result['tie_probability']:.2%}</strong></div></div>''',unsafe_allow_html=True)
    if result['scenario']:st.caption('Manual point scenario; these adjustments are not validated player or roster values.')
    st.caption('Scores show rounded expected points. Spread and total use unrounded values; win chances account for ties.')


def render_fast_matchups(data_dir,signature):
    from matchup_ui import visual_assets,swap_matchup_teams,reset_matchup_defaults
    started=time.perf_counter();st.subheader('Matchup predictor')
    st.markdown('''<style>
    .st-key-fast_predict button {background:#F15A24 !important;border-color:#F15A24 !important;color:#fff !important;}
    .st-key-fast_predict button p {color:#fff !important;}
    .st-key-matchup-settings [data-testid="stVerticalBlock"] {gap:.65rem;}
    .st-key-matchup-settings [data-testid="stButtonGroup"] {width:100%;}
    .st-key-matchup-settings [data-testid="stButtonGroup"] > div {width:100%;}
    .st-key-matchup-settings [data-testid="stButtonGroup"] button[role="radio"] {flex:1 1 0;min-width:0;min-height:40px;height:auto !important;padding:6px 8px !important;white-space:normal;border-radius:10px;background:#fff !important;border:1px solid #dbe3ed !important;color:#0f172a !important;font-size:.92rem !important;font-weight:900 !important;line-height:1.15;}
    .st-key-matchup-settings [data-testid="stWidgetLabel"] p {font-weight:600;}
    .st-key-matchup-settings [data-testid="stButtonGroup"] button[role="radio"] p {font-size:inherit !important;font-weight:inherit !important;white-space:normal;overflow-wrap:anywhere;color:inherit !important;}
    .st-key-matchup-settings [data-testid="stButtonGroup"] button[role="radio"][aria-checked="true"] {background:linear-gradient(110deg,#F15A24,#0073B7) !important;color:#fff !important;border-color:transparent !important;}
    .st-key-matchup-settings [data-testid="stButtonGroup"] button[role="radio"][aria-checked="true"] p {color:#fff !important;}
    .st-key-matchup-settings [data-testid="stNumberInput"] input {background:#fff !important;color:#0f172a !important;}
    .st-key-matchup-settings [data-testid="stNumberInput"] button {background:#f5f7fa !important;color:#334155 !important;}
    .st-key-matchup-advanced summary {border:1px solid #e2e8f0;}
    @media (max-width:700px) {
      .st-key-matchup-settings [data-testid="stButtonGroup"] button[role="radio"] {font-size:.82rem !important;line-height:1.15;min-height:44px;}
      .st-key-matchup-settings [data-testid="stHorizontalBlock"] {gap:.6rem;}
    }
    </style>''',unsafe_allow_html=True)
    st.markdown(section_navigation_styles('fast_matchup_mode'),unsafe_allow_html=True)
    st.markdown('<div class="m-intro">Weekly predictions and custom matchups.</div>',unsafe_allow_html=True)
    try:
        local = load_bundle()
        ref = os.getenv('GINI_H2H_PUBLISHED_REF')
        serving = synced_profiles(ref, local[0]['created_at'], local) if ref else None
        if serving is not None:
            st.session_state['fast_last_published_bundle'] = serving
        available = [local, st.session_state.get('fast_last_published_bundle', local)]
        serving = max(available, key=lambda candidate: utc(candidate[0]['created_at']))
        manifest,_,profiles,schedule,_ = serving
        verify_freshness(manifest)
    except (ValueError,OSError,KeyError) as exc:
        st.warning(str(exc));st.info('Predictions will resume after the saved team data is updated.');return
    assets=visual_assets(str(data_dir),signature);now=datetime.now(timezone.utc)
    valid=[r for r in manifest['profile_calendar'] if utc(r['available_at'])<=now<utc(r['valid_until'])]
    current_week=max((r['week'] for r in valid), default=None)
    latest_week=max(c['week'] for c in manifest['profile_calendar'])
    default_week=current_week or min(latest_week+1,18)
    if st.session_state.get('fast_profile_release')!=manifest['created_at']:
        st.session_state['fast_week_2026']=default_week
        st.session_state['fast_profile_release']=manifest['created_at']
        st.session_state.pop('fast_custom_result',None)
        st.session_state.pop('fast_slate',None)
    weeks=list(range(1,19))
    week=int(st.session_state.get('fast_week_2026',default_week))
    calendar=next((c for c in manifest['profile_calendar'] if c['week']==week),None)
    if not calendar:
        st.warning(f'Predictions for Week {week} are not available yet. The latest available profiles are for Week {current_week or max(c["week"] for c in manifest["profile_calendar"])}.')
        st.selectbox('Prediction week',weeks,index=week-1,format_func=lambda w:f'Week {w}',key='fast_week_2026');return
    replay=week!=current_week
    if current_week is None:
        st.warning('Current pregame profiles are unavailable. Saved weeks can be viewed as historical replays.')
    as_of=calendar['available_at'] if replay else now.isoformat()
    if replay:st.info(f"Historical pregame replay using only information frozen at {calendar['available_at']}.")
    st.caption(f'2026 NFL season · Week {week}')
    weekly,custom=st.tabs(["This week's games","Build a matchup"],default='Build a matchup',key='fast_matchup_mode',on_change='rerun')
    # Preserve the selected slate game while its widget is not rendered.
    game_key=f'fast_game_{week}'
    if game_key in st.session_state:
        st.session_state[game_key]=st.session_state[game_key]
    # A custom Predict click does not need to render the entire hidden slate.
    # The existing tab callback reruns the page when the weekly tab is opened.
    if weekly.open:
        with weekly:
            week_games=[g for g in schedule if g['week']==week]
            game_ids=[g['game_id'] for g in week_games]
            selected=st.selectbox('Game',game_ids,format_func=lambda gid:gid.split('_',2)[-1].replace('_',' @ '),key=game_key)
            if st.session_state.get('fast_slate',(None,))[0]!=(week,manifest['created_at']):
                rows=[]
                for game in schedule:
                    if game['week']!=week:continue
                    try:
                        # Preserve exactly the existing pregame replay inputs.
                        r=predict_matchup(game['away_team'],game['home_team'],home_team=None if str(game.get('location')).lower()=='neutral' else game['home_team'],
                            week=week,as_of=calendar['available_at'],replay=True,prepared_bundle=serving)
                        rows.append(r)
                    except ValueError as exc:st.warning(str(exc))
                st.session_state['fast_slate']=((week,manifest['created_at']),rows)
            if st.session_state.get('fast_slate',(None,))[0]==(week,manifest['created_at']):
                rows=st.session_state['fast_slate'][1]
                chosen=next((r for r in rows if f"2026_{week:02}_{r['team_a']}_{r['team_b']}"==selected),rows[0] if rows else None)
                if chosen:show_result(chosen,assets,f'Week {week} matchup')
                others=[r for r in rows if r is not chosen]
                for offset in range(0,len(others),2):
                    columns=st.columns(2)
                    for col,r in zip(columns,others[offset:offset+2]):
                        with col:show_result(r,assets,f'Week {week} matchup',featured=False)
    with custom:
        teams=sorted({p['team'] for p in profiles.values() if p['week']==week})
        label=lambda team:f"{assets.get(team,{}).get('nick',team)} ({team})"
        with st.container(key='matchup-selector'):
            ac,sc,hc=st.columns([1,.3,1],gap='xxsmall',vertical_alignment='bottom')
            home=hc.selectbox('Select opponent',teams,index=teams.index('DEN'),format_func=label,key='matchup_custom_home')
            away=ac.selectbox('Select team',[t for t in teams if t!=home],format_func=label,key='matchup_custom_away')
            with sc:
                with st.container(key='matchup-swap'):
                    st.button('Swap',icon=':material/swap_horiz:',key='matchup_swap_teams',on_click=swap_matchup_teams)
        venue_context=(week,tuple(sorted([away,home])),manifest['created_at'])
        fallback=st.session_state.get('matchup_custom_venue',"Home team's stadium")
        if fallback not in VENUES:
            fallback="Home team's stadium"
        if st.session_state.get('fast_venue_context')!=venue_context:
            st.session_state['matchup_custom_venue']=scheduled_venue(schedule,week,away,home,fallback)
            st.session_state['fast_venue_context']=venue_context
        labels=venue_labels(away,home,assets)
        with st.container(key='matchup-settings'):
            with st.expander('Matchup Settings',expanded=False):
                cutoff=utc(calendar['available_at']).astimezone(ZoneInfo('America/New_York'))
                wc,vc=st.columns([1,2.2],gap='small',vertical_alignment='bottom')
                wc.selectbox('Prediction week',weeks,format_func=lambda w:f'Week {w}',key='fast_week_2026',
                    help=f"Week {week} profiles captured {cutoff.strftime('%b %d, %Y at %I:%M %p')} Eastern.")
                with vc:
                    venue=st.segmented_control('Game location',VENUES,format_func=labels.get,
                        key='matchup_custom_venue',required=True,width='stretch',wrap=True,
                        help='The existing model includes venue effects. No team-specific home-field adjustment is applied.')
                with st.container(key='matchup-advanced'):
                    with st.expander('Advanced Adjustments',expanded=False):
                        st.caption('Manual what-if point adjustments.')
                        ac,hc=st.columns(2,gap='small')
                        ma=ac.number_input(f"{assets.get(away,{}).get('name',away)} points",min_value=-14.,max_value=14.,value=0.,step=.5,format='%.2f',key='matchup_manual_away')
                        mh=hc.number_input(f"{assets.get(home,{}).get('name',home)} points",min_value=-14.,max_value=14.,value=0.,step=.5,format='%.2f',key='matchup_manual_home')
                        zc,rc=st.columns(2,gap='small')
                        zc.button('Zero adjustments',type='tertiary',key='matchup_zero_adjustments',on_click=zero_adjustments)
                        rc.button('Reset to Defaults',type='tertiary',key='matchup_reset_defaults',on_click=reset_matchup_defaults,args=(teams,f'matchup_roster_2026_{week}'))
        actual_home=None if venue=='Neutral site' else away if venue=="Away team's stadium" else home
        identity=(week,away,home,actual_home,ma,mh,manifest['created_at'])
        if st.button('Predict',type='primary',key='fast_predict',width='stretch'):
            try:
                result=predict_matchup(away,home,home_team=actual_home,week=week,as_of=as_of,replay=replay,manual_a=ma,manual_b=mh,prepared_bundle=serving)
                st.session_state['fast_prediction_count']=st.session_state.get('fast_prediction_count',0)+1
                result['request_id']=st.session_state['fast_prediction_count']
                st.session_state['fast_custom_result']=(identity,result)
            except (ValueError,OSError,KeyError) as exc:
                st.session_state.pop('fast_custom_result',None);st.warning(str(exc))
        if st.session_state.get('fast_custom_result',(None,))[0]==identity:
            # Recheck expiry on every rerun so cached results cannot survive a
            # weekly cutoff or source refresh without a visible warning.
            result=st.session_state['fast_custom_result'][1]
            if not replay and now>=utc(result['profile_valid_until']):st.warning('Saved result uses an expired profile. Refresh offline before predicting.')
            else:show_result(result,assets,'Custom matchup · '+('Pregame replay' if replay else f"{assets.get(actual_home,{}).get('name',actual_home)} home" if actual_home else 'Neutral site'))
    st.session_state['fast_page_server_ms']=(time.perf_counter()-started)*1000
