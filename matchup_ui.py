"""Weekly slate, custom matchup and inspectable matchup-model validation."""
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

from analysis.fast_h2h.serve import ALIASES

# Cache identity only; parity tests keep it aligned with the legacy module.
# Import training dependencies only when the legacy fallback is actually used.
MODEL_VERSION = "matchup-no-rest-v2"


def normalize_team(value):
    value = str(value).strip().upper()
    return ALIASES.get(value, value)


def _legacy(name, *args, **kwargs):
    import matchup_model
    return getattr(matchup_model, name)(*args, **kwargs)


def build_features(*args, **kwargs):
    return _legacy('build_features', *args, **kwargs)


def prepare_schedule(*args, **kwargs):
    return _legacy('prepare_schedule', *args, **kwargs)


def select_model(*args, **kwargs):
    return _legacy('select_model', *args, **kwargs)


def fitted_for_week(*args, **kwargs):
    return _legacy('fitted_for_week', *args, **kwargs)


def backtest(*args, **kwargs):
    return _legacy('backtest', *args, **kwargs)


def matchup_features(*args, **kwargs):
    return _legacy('matchup_features', *args, **kwargs)


def roster_scenarios(*args, **kwargs):
    from matchup_roster import roster_scenarios as original
    return original(*args, **kwargs)


def apply_scenario(*args, **kwargs):
    from matchup_roster import apply_scenario as original
    return original(*args, **kwargs)


def prediction_tabs():
    from matchup_cards import section_navigation_styles
    st.markdown(section_navigation_styles('predictor_tool'), unsafe_allow_html=True)
    return st.tabs(["Regular Season Predictor Tool", "Playoffs Predictor Tool", "Head-to-Head Matchups"],
                   key="predictor_tool", bind="query-params", on_change="rerun")


@st.cache_data(show_spinner=False)
def matchup_source_context(data_dir, signature):
    from pathlib import Path
    root = Path(data_dir)
    sources = {}
    for key, name in [("weekly_rosters", "weekly_rosters"), ("player_snap_counts", "snap_counts"),
                      ("injuries", "injuries"), ("depth_charts", "depth_charts")]:
        path = root / "live_sources" / f"{name}.csv"
        if path.exists():
            sources[key] = pd.read_csv(path, low_memory=False)
    path = root / "teams_colors_logos.csv"
    assets = pd.read_csv(path) if path.exists() else pd.DataFrame()
    names = dict(zip(assets.team_abbr, assets.team_name)) if {"team_abbr", "team_name"}.issubset(assets) else {}
    return sources, names


def render_matchups_from_files(data_dir, signature, refresh_status):
    # The fast option does not consume roster CSVs. Load that context only if
    # the user selects the existing prediction path.
    render_matchup_tab(data_dir, signature, None, refresh_status, {}, default_engine="Experimental fast")


@st.cache_resource(show_spinner=False)
def matchup_context(data_dir, signature):
    from pathlib import Path
    root = Path(data_dir)
    frames = [pd.read_csv(root / "games_2005_onward.csv", low_memory=False)]
    live = root / "live_sources" / "schedules.csv"
    if live.exists():
        frames.append(pd.read_csv(live, low_memory=False))
    schedule = prepare_schedule(*frames)
    team_games = pd.read_csv(root / "team_game_estat.csv", low_memory=False)
    features, profiles = build_features(schedule, team_games)
    selection = select_model(features)
    metrics, predictions = backtest(features, selection, monitor_year=int(schedule.season.max()))
    return schedule, features, profiles, selection, metrics, predictions


@st.cache_resource(show_spinner=False)
def weekly_model(data_dir, signature, season, week):
    _, features, _, selection, _, _ = matchup_context(data_dir, signature)
    # Replays of the final test must match its estimator, frozen before 2025.
    return fitted_for_week(features, selection, season, 1 if season == 2025 else week)


def _next_week(schedule, season, today):
    rows = schedule[schedule.season.eq(season)]
    future = rows[rows.gameday.ge(pd.Timestamp(today)) & rows.home_score.isna()]
    if not future.empty:
        return int(future.week.min())
    pending = rows[rows.home_score.isna()]
    return int(pending.week.max() if not pending.empty else rows.week.max())


def _metrics_table(metrics):
    output = metrics.rename(columns={"period": "Evaluation", "model": "Model", "games": "Games",
        "winner_accuracy": "Winner accuracy", "brier": "Brier score", "margin_mae": "Margin error",
        "team_score_mae": "Team score error"})
    return output[["Evaluation", "Model", "Games", "Winner accuracy", "Brier score", "Margin error", "Team score error"]]


@st.cache_data(show_spinner=False)
def visual_assets(data_dir, signature):
    from pathlib import Path
    import base64
    root = Path(data_dir)
    path = root / "teams_colors_logos.csv"
    if not path.exists():
        return {}
    assets = {}
    rows = pd.read_csv(path).to_dict("records")
    canonical = {str(row["team_abbr"]) for row in rows}
    for row in rows:
        team = normalize_team(row["team_abbr"])
        if row["team_abbr"] != team and team in canonical:
            continue  # Legacy Oakland / St. Louis artwork must not replace current clubs.
        assets[team] = {"name": str(row.get("team_name", team)), "nick": str(row.get("team_nick", team)),
                        "color": str(row.get("team_color", "#334155")), "logo": str(row.get("team_logo_espn", ""))}
    broncos = root.parent / "assets" / "broncos_logo_centered.png"
    if "DEN" in assets and broncos.exists():
        assets["DEN"]["logo"] = "data:image/png;base64," + base64.b64encode(broncos.read_bytes()).decode("ascii")
    return assets


def render_matchup_tab(data_dir, signature, future_data, refresh_status, team_names, default_engine="Existing predictor"):
    from matchup_cards import STYLES
    # Include the feature schema in every cache key, including after a hot update.
    signature = (MODEL_VERSION, signature)
    st.markdown(STYLES, unsafe_allow_html=True)
    with st.container(key="matchup-panel"):
        if default_engine == "Experimental fast":
            from fast_weekly_matchup_ui import render_fast_matchups
            render_fast_matchups(data_dir, signature)
        else:
            if future_data is None:
                future_data, team_names = matchup_source_context(str(data_dir), signature)
            _render_matchup_tab(data_dir, signature, future_data, refresh_status, team_names)


def _game_meta(game):
    date = game.gameday.strftime("%a, %b %d")
    location = "Neutral site" if str(game.get("location", "")).lower() == "neutral" else f"{game.home_team} home"
    stadium = game.get("stadium", "")
    return f"{date} · {stadium if pd.notna(stadium) and stadium else location}" + (" · Neutral site" if location == "Neutral site" else "")


def reset_matchup_defaults(teams, roster_key):
    """Reset the custom matchup; retain the chosen season and week."""
    home = "DEN" if "DEN" in teams else teams[0]
    away = next(team for team in teams if team != home)
    st.session_state.update({
        "matchup_custom_home": home,
        "matchup_custom_away": away,
        "matchup_custom_venue": "Home team's stadium",
        "matchup_manual_home": 0.,
        "matchup_manual_away": 0.,
        roster_key: False,
    })


def swap_matchup_teams():
    """Swap the selected sides, keeping manual adjustments with their teams."""
    home, away = st.session_state["matchup_custom_home"], st.session_state["matchup_custom_away"]
    home_adjustment = st.session_state.get("matchup_manual_home", 0.)
    away_adjustment = st.session_state.get("matchup_manual_away", 0.)
    st.session_state.update({
        "matchup_custom_home": away,
        "matchup_custom_away": home,
        "matchup_manual_home": away_adjustment,
        "matchup_manual_away": home_adjustment,
    })


def _render_matchup_tab(data_dir, signature, future_data, refresh_status, team_names):
    from html import escape
    from matchup_cards import scoreboard
    st.subheader("Matchup predictor")
    st.markdown('<div class="m-intro">Weekly picks and custom matchups.</div>', unsafe_allow_html=True)
    with st.spinner("Getting your matchups ready…"):
        try:
            schedule, features, profiles, selection, metrics, predictions = matchup_context(str(data_dir), signature)
        except (ValueError, OSError, KeyError) as exc:
            st.error(f"Matchup predictions are unavailable: {exc}")
            return
    assets = visual_assets(str(data_dir), signature)
    today = datetime.now(ZoneInfo("America/New_York")).date()
    live_season = int(schedule.season.max())
    seasons = sorted([int(y) for y in schedule.season.unique() if y >= 2025], reverse=True)
    season_col, week_col = st.columns([1, 2])
    season = season_col.selectbox("Season", seasons, key="matchup_season")
    weeks = sorted(schedule.loc[schedule.season.eq(season), "week"].unique().tolist())
    default_week = _next_week(schedule, season, today)
    week = week_col.selectbox("Week", weeks, index=weeks.index(default_week),
                              format_func=lambda w: f"Week {w}", key=f"matchup_week_{season}")
    model = weekly_model(str(data_dir), signature, season, int(week))
    live_context = season == live_season and week == _next_week(schedule, live_season, today)
    effects, events, roster_notes = {}, pd.DataFrame(), []
    if live_context:
        effects, events, roster_notes = roster_scenarios(future_data, schedule[schedule.season.eq(season)],
                                                        season, int(week), datetime.now(ZoneInfo("America/New_York")))
    missing = schedule[schedule.season.eq(season) & schedule.gameday.lt(pd.Timestamp(today)) & schedule.home_score.isna()]
    status = []
    if refresh_status and not refresh_status.get("ok", False):
        status.append("Using saved data")
    if not missing.empty:
        status.append(f"{len(missing)} result missing")
    if live_context and any("injury statuses" in n and not n.startswith("Current-week injury statuses available for 32 of 32") for n in roster_notes):
        status.append("Injury reports incomplete")
    if status:
        st.markdown(f'<div class="m-data-note">{escape(" · ".join(status))}. Details below.</div>', unsafe_allow_html=True)
    with st.expander("Prediction options"):
        use_roster = st.toggle("Include roster / injury scenario", value=False, disabled=not live_context,
                               key=f"matchup_roster_{season}_{week}")
        st.caption("Optional assumed player impacts. These adjustments have not been backtested. Missing injury reports do not mean healthy players.")
        if not live_context:
            st.caption("Roster scenarios are available for the current upcoming week only.")
        elif use_roster:
            st.info("Predictions now include experimental roster assumptions. Current injury reports may be incomplete.")
    slate_tab, custom_tab = st.tabs(["This week's games", "Build a matchup"])
    with slate_tab:
        slate = features[features.season.eq(season) & features.week.eq(week)].copy()
        predicted = model.predict(slate)
        table_rows, game_predictions = [], {}
        for idx, game in slate.iterrows():
            pred = predicted.loc[idx]
            final = pd.notna(game.home_score) and pd.notna(game.away_score)
            scenario = use_roster and not final and game.gameday.date() >= today
            if scenario:
                pred = apply_scenario(pred, model, game.home_team, game.away_team, effects)
            game_predictions[game.game_id] = (game, pred, scenario)
            prob = float(pred.home_win_probability)
            table_rows.append({"Game": f"{game.away_team} at {game.home_team}", "Date": game.gameday.strftime("%b %d"),
                "Venue": game.get("location", "Home"), "Pick": game.home_team if prob >= .5 else game.away_team,
                "Pick win chance": max(prob, 1-prob), "Projected score (away–home)": f"{pred.away_points:.1f} – {pred.home_points:.1f}",
                "Home margin": pred.home_margin, "Actual (away–home)": f"{int(game.away_score)} – {int(game.home_score)}" if final else "Pending",
                "Status": "Final / replay" if final else "Result missing" if game.gameday.date() < today else "Upcoming"})
        table = pd.DataFrame(table_rows)
        ids = slate.game_id.tolist()
        default = next((i for i, (_, game) in enumerate(slate.iterrows()) if "DEN" in [game.home_team, game.away_team]), 0)
        labels = {row.game_id: f"{row.away_team} at {row.home_team}" for row in slate.itertuples()}
        selected = st.selectbox("Featured game", ids, index=default, format_func=labels.get, key=f"matchup_featured_{season}_{week}")
        if selected is not None:
            game, pred, scenario = game_predictions[selected]
            actual = f"Final: {game.away_team} {int(game.away_score)} – {game.home_team} {int(game.home_score)}" if pd.notna(game.home_score) and pd.notna(game.away_score) else ""
            st.markdown(scoreboard(game.home_team, game.away_team, pred, assets, _game_meta(game), actual=actual, scenario=scenario), unsafe_allow_html=True)
        st.markdown('<div class="m-section-label">Around the league</div>', unsafe_allow_html=True)
        other_games = [gid for gid in ids if gid != selected]
        for start in range(0, len(other_games), 2):
            columns = st.columns(2)
            for column, game_id in zip(columns, other_games[start:start+2]):
                game, pred, scenario = game_predictions[game_id]
                actual = f"Final: {game.away_team} {int(game.away_score)} – {game.home_team} {int(game.home_score)}" if pd.notna(game.home_score) and pd.notna(game.away_score) else ""
                with column:
                    st.markdown(scoreboard(game.home_team, game.away_team, pred, assets, _game_meta(game), featured=False, actual=actual, scenario=scenario), unsafe_allow_html=True)
        st.download_button("Download this week's picks", table.to_csv(index=False),
                           file_name=f"matchups_{season}_week_{week}.csv", mime="text/csv")
    with custom_tab:
        teams = sorted(set(schedule.loc[schedule.season.eq(season), "home_team"]) | set(schedule.loc[schedule.season.eq(season), "away_team"]))
        label = lambda team: f"{assets.get(team, {}).get('nick', team_names.get(team, team))} ({team})"
        with st.container(key="matchup-selector"):
            away_col, swap_col, home_col = st.columns([1, .3, 1], gap="xxsmall", vertical_alignment="bottom")
            home = home_col.selectbox("Select opponent", teams, index=teams.index("DEN") if "DEN" in teams else 0,
                                      format_func=label, key="matchup_custom_home")
            opponents = [team for team in teams if team != home]
            away = away_col.selectbox("Select team", opponents, format_func=label, key="matchup_custom_away")
            with swap_col:
                with st.container(key="matchup-swap"):
                    st.button("Swap", icon=":material/swap_horiz:", key="matchup_swap_teams",
                              help="Swap selected teams", on_click=swap_matchup_teams)
        with st.expander("Matchup Settings", expanded=False):
            with st.container(key="matchup-settings"):
                venue = st.selectbox("Game location", ["Home team's stadium", "Away team's stadium", "Neutral site"],
                    format_func=lambda v: {"Home team's stadium": "Opponent's stadium", "Away team's stadium": "Selected team's stadium", "Neutral site": "Neutral site"}[v], key="matchup_custom_venue")
                st.caption("Optional lineup assumptions for a QB change, trade, or different roster. These point changes are not validated player values.")
                hc, ac = st.columns(2)
                # Keep the visible left-to-right team order in the manual controls.
                manual_a = hc.number_input(f"{away} net points adjustment", min_value=-14., max_value=14., value=0., step=.5, key="matchup_manual_away")
                manual_h = ac.number_input(f"{home} net points adjustment", min_value=-14., max_value=14., value=0., step=.5, key="matchup_manual_home")
                st.button("Reset to Defaults", type="tertiary", key="matchup_reset_defaults",
                    on_click=reset_matchup_defaults, args=(teams, f"matchup_roster_{season}_{week}"),
                    help="Restore the original teams, home venue, zero manual adjustments, and roster scenario off. Keeps season and week.")
        actual_home, actual_away = (away, home) if venue == "Away team's stadium" else (home, away)
        x = pd.DataFrame([matchup_features(profiles[season, week, actual_home], profiles[season, week, actual_away],
                                          neutral=venue == "Neutral site")])
        base = model.predict(x).iloc[0]
        pred = apply_scenario(base, model, actual_home, actual_away, effects if use_roster else {},
                              manual_h if actual_home == home else manual_a, manual_a if actual_away == away else manual_h)
        location = "Neutral site" if venue == "Neutral site" else f"{team_names.get(actual_home, actual_home)} home"
        st.markdown(scoreboard(actual_home, actual_away, pred, assets, f"Custom matchup · {location}",
                                scenario=bool(use_roster or manual_h or manual_a), display_order=(away, home)), unsafe_allow_html=True)
    st.caption("Estimated scores, rounded for display. Win chances use the full prediction and exclude ties.")
    with st.expander("Model details & data status"):
        st.write("Recent form uses the previous seven NFL weeks, plus earlier team performance, opponent strength, and home-field advantage. Every prediction uses results available before the selected week.")
        st.write(f"A typical 80% margin range is the projected margin ±{model.margin_radius:.1f} points. Lineup assumptions add uncertainty beyond this range.")
        if refresh_status and not refresh_status.get("ok", False):
            st.write("The latest refresh did not complete. Saved files are being used.")
        if not missing.empty:
            st.write(f"{len(missing)} past scheduled game(s) have no final score and are excluded from results.")
        for note in roster_notes:
            st.write(note)
        if not events.empty:
            st.dataframe(events, hide_index=True, width="stretch")
        st.markdown("**Historical checks**")
        st.dataframe(_metrics_table(metrics), hide_index=True, width="stretch", column_config={
            "Winner accuracy": st.column_config.NumberColumn(format="percent"),
            "Brier score": st.column_config.NumberColumn(format="%.3f"),
            "Margin error": st.column_config.NumberColumn(format="%.2f"),
            "Team score error": st.column_config.NumberColumn(format="%.2f")})
        st.caption("2025 is a frozen final test. The model reduced margin RMSE versus recent scoring but did not improve winner accuracy over that baseline. 2026 results are retrospective weekly refits, not published pregame picks. Winner accuracy excludes ties; score errors include them. Roster scenarios are not included in these results.")
        st.download_button("Download historical predictions", predictions.to_csv(index=False), "matchup_backtest_predictions.csv", "text/csv")
        st.markdown("[Data definitions](https://nflreadr.nflverse.com/articles/dictionary_schedules.html) · [Roster and injury sources](https://nflreadr.nflverse.com/articles/nflverse_data_schedule.html)")
