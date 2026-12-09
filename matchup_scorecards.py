"""Matchup scoreboards and weekly accuracy visuals using Gini site styling."""
from html import escape
import re


def _color(value):
    return value if re.fullmatch(r"#[0-9a-fA-F]{6}", str(value)) else "#334155"


def _team(team, assets):
    return assets.get(team, {"name": team, "nick": team, "logo": "", "color": "#334155"})


def _logo(team, assets):
    data = _team(team, assets)
    url = str(data.get("logo", ""))
    if not url.startswith(("https://", "data:image/")):
        return ""
    return f'<img class="m-logo" src="{escape(url, quote=True)}" alt="{escape(data["name"])} logo" loading="lazy">'


def section_navigation_styles(key):
    """Dashboard section format, scoped to one predictor tab group.

    Mirrors site_nav's glass border, bold section buttons and selected team
    gradient, with role selectors for the current Streamlit tab markup.
    """
    root=f'.st-key-{key}'
    css='''<style>
    ROOT [role="tablist"] {
        display:flex;flex-wrap:wrap;gap:.42rem;align-items:center;width:100%;padding:.34rem;
        border-radius:16px;border:1px solid rgba(15,23,42,.12);
        background:linear-gradient(135deg,rgba(255,255,255,.94),rgba(255,255,255,.76));
        box-shadow:inset 0 1px 0 rgba(255,255,255,.72),0 12px 26px rgba(15,23,42,.075);
        backdrop-filter:blur(14px) saturate(1.12);
    }
    ROOT [role="tab"] {
        min-height:42px;flex:1 1 160px;justify-content:center;white-space:normal;text-align:center;
        border-radius:12px;border:1px solid rgba(15,23,42,.10);background:rgba(255,255,255,.76) !important;
        color:#0f172a !important;font-size:.92rem;font-weight:900;line-height:1.15;padding:.62rem .82rem;
        box-shadow:inset 0 1px 0 rgba(255,255,255,.70);
    }
    ROOT [role="tab"] p {color:inherit !important;font-weight:inherit !important;font-size:inherit !important;}
    ROOT [role="tab"][aria-selected="true"] {
        border-color:transparent !important;background:linear-gradient(135deg,#F15A24,#0073B7) !important;
        color:#fff !important;box-shadow:inset 0 1px 0 rgba(255,255,255,.24),0 12px 24px #F15A2436;
    }
    ROOT [role="tab"][aria-selected="true"] p {color:#fff !important;}
    ROOT [role="tablist"]::after {display:none !important;}
    ROOT [data-baseweb="tab-highlight"],ROOT .react-aria-SelectionIndicator {display:none !important;}
    @media(max-width:700px) {
        ROOT [role="tablist"] {gap:.34rem;padding:.28rem;border-radius:14px;}
        ROOT [role="tab"] {min-height:38px;flex-basis:calc(50% - .34rem);padding:.52rem .56rem;font-size:.82rem;}
    }
    </style>'''
    return css.replace('ROOT',root)


def probability_bar(home, away, probability, assets, display_order=None, tie_probability=0.):
    home_pct = min(100., max(0., float(probability) * 100))
    tie_pct = min(100-home_pct, max(0., float(tie_probability)*100))
    away_pct = 100 - home_pct - tie_pct
    left, right = display_order or (away, home)
    percentages = {home: home_pct, away: away_pct}
    digits = 1 if tie_pct else 0
    tie_segment = f'<span style="width:{tie_pct:.3f}%;background:#e2e8f0" title="Final tie"></span>' if tie_pct else ''
    return f'''<div class="m-chances"><span>{escape(left)} <b>{percentages[left]:.{digits}f}%</b></span><span><b>{percentages[right]:.{digits}f}%</b> {escape(right)}</span></div>
<div class="m-probability" role="img" aria-label="Win chance: {escape(left)} {percentages[left]:.0f} percent, {escape(right)} {percentages[right]:.0f} percent">
<span style="width:{percentages[left]:.3f}%;background:{_color(_team(left, assets).get('color'))}"></span><span style="width:{percentages[right]:.3f}%;background:{_color(_team(right, assets).get('color'))}"></span>{tie_segment}</div>'''


def _scored_matchup(teams, projected, final, assets):
    clubs = ''.join(f'''<div class="m-history-team">{_logo(team, assets)}<span>{escape(_team(team, assets)['name'])}</span></div>'''
                    for team in teams)
    score_panels = []
    for label, scores in (('Projected', projected), ('Final score', final)):
        columns = ''.join(f'''<div class="m-history-points"><strong>{scores[team]:.0f}</strong><span>{escape(team)}</span></div>'''
                          for team in teams)
        score_panels.append(f'''<div class="m-history-panel" role="group" aria-label="{label}">
<div class="m-history-label">{label}</div><div class="m-history-line">{columns}</div></div>''')
    return f'''<div class="m-history-clubs">{clubs}</div>
<div class="m-history-scores" aria-label="Projected and final scores">{''.join(score_panels)}</div>'''


def scoreboard(home, away, prediction, assets, meta="", featured=True, actual="", scenario=False, display_order=None,
               *, final_scores=None, pick=None, correct=None):
    probability = float(prediction["home_win_probability"])
    favorite = home if probability >= 1-probability-float(prediction.get("tie_probability", 0)) else away
    chance = max(probability, 1-probability-float(prediction.get("tie_probability", 0)))
    verdict = "Toss-up" if chance < .55 else f'{_team(favorite, assets)["nick"]} favored'
    home_score, away_score = float(prediction["home_points"]), float(prediction["away_points"])
    badge = "Lineup scenario" if scenario else escape(str(prediction.get("score_label", "Projected score")))
    neutral = "Neutral site" in meta
    left, right = display_order or (away, home)
    if {left, right} != {home, away}:
        raise ValueError("Display order must contain both matchup teams.")
    scores = {home: home_score, away: away_score}
    attrs = f'data-home="{escape(home)}" data-away="{escape(away)}" data-home-margin="{float(prediction["home_margin"]):.5f}" data-left="{escape(left)}" data-right="{escape(right)}"'
    style = (f'--m-away:{_color(_team(away, assets).get("color"))};--m-home:{_color(_team(home, assets).get("color"))}'
             if featured else '')
    if final_scores is not None:
        body = _scored_matchup((left, right), scores, final_scores, assets)
    elif featured:
        body = f'''<div class="m-hero-teams">
<div class="m-club">{_logo(left, assets)}<div class="m-club-name">{escape(_team(left, assets)['name'])}</div><span class="m-side">{'Neutral' if neutral else 'Home' if left == home else 'Away'}</span></div>
<div class="m-score"><span>{scores[left]:.0f}</span><span class="m-score-separator">–</span><span>{scores[right]:.0f}</span><div class="m-score-label">{badge}</div></div>
<div class="m-club">{_logo(right, assets)}<div class="m-club-name">{escape(_team(right, assets)['name'])}</div><span class="m-side">{'Neutral' if neutral else 'Home' if right == home else 'Away'}</span></div></div>'''
    else:
        body = ''.join(f'''<div class="m-team-row">{_logo(team, assets)}<span class="m-row-name">{escape(_team(team, assets)['name'])}<small>{'Neutral' if neutral else 'Home' if team == home else 'Away'}</small></span><strong>{score:.0f}</strong></div>'''
                       for team, score in [(left, scores[left]), (right, scores[right])])
    footer = f'<div class="m-actual">{escape(actual)}</div>' if actual else ""
    if final_scores is not None:
        status = 'ungraded' if correct is None else 'correct' if correct else 'incorrect'
        label = 'No pick' if pick is None else f'Pick: {escape(pick)} · {status.title()}'
        pick_label = f'<span class="m-pick m-pick-{status}">{label}</span>'
    else:
        pick_label = f'<span class="m-verdict">{escape(verdict)}</span>'
    if final_scores is not None:
        header = f'<div class="m-history-header"><span>{escape(meta)}</span>{pick_label}</div>'
        win_label = ''
    else:
        header = f'<div class="m-match-meta">{escape(meta)}</div>'
        win_label = pick_label
    return f'''<section class="m-match {'m-featured' if featured else 'm-compact'}" {attrs} style="{style}">
{header}{body}
<div class="m-match-bottom">{win_label}<span class="m-chance-label">Win chance</span></div>
{probability_bar(home, away, probability, assets, (left, right), prediction.get("tie_probability", 0))}{footer}</section>'''


STYLES = """<style>
.st-key-matchup-panel {color:#0f172a; background:rgba(255,255,255,.94); border:1px solid #e2e8f0; border-radius:20px; padding:22px;}
.st-key-matchup-panel p,.st-key-matchup-panel h3 {color:#0f172a;}
.st-key-matchup-panel [data-testid="stCaptionContainer"] {opacity:1 !important;}
.st-key-matchup-panel [data-testid="stCaptionContainer"] p {color:#64748b;}
.st-key-matchup-panel summary {background:#f5f7fa !important; color:#334155 !important; border-radius:10px;}
.st-key-matchup-panel summary p {color:#334155 !important;}
.st-key-matchup-panel [role="tablist"] {background:#f1f5f9; border:0; border-radius:12px; padding:4px; gap:4px;}
.st-key-matchup-panel [role="tab"] {color:#475569 !important; background:transparent !important; border-radius:9px; padding:9px 18px; font-weight:650;}
.st-key-matchup-panel [role="tab"] p {color:inherit !important;}
.st-key-matchup-panel [role="tab"][aria-selected="true"] {color:#c44110 !important; background:#fff !important; box-shadow:0 2px 6px #0f172a0d;}
.st-key-matchup-panel [role="group"]:has(input[role="combobox"]) {background:#fff !important; border:1px solid #dbe3ec; border-radius:10px;}
.st-key-matchup-panel input[role="combobox"],.st-key-matchup-panel input[role="combobox"] + button {color:#0f172a !important;}
.st-key-matchup-panel [data-testid="stAlert"] {background:#fff8e5 !important;}
.st-key-matchup-panel [data-testid="stAlert"] p {color:#785210 !important;}
.st-key-matchup-selector [data-testid="stVerticalBlock"] {gap:.45rem;}
.st-key-matchup-swap [data-testid="stButton"] {display:flex; justify-content:center;}
.st-key-matchup-swap [data-testid="stElementContainer"],.st-key-matchup-swap [data-testid="stTooltipIcon"] {width:100% !important;}
.st-key-matchup-swap [data-testid="stTooltipHoverTarget"] {justify-content:center !important;}
.st-key-matchup-swap button {min-height:40px; padding:0 10px !important; border:1px solid #dbe3ec !important; border-radius:10px !important; background:#fff !important; color:#475569 !important; box-shadow:none !important;}
.st-key-matchup-swap button p {color:#475569 !important; font-size:13px;}
.st-key-matchup-swap button:hover {border-color:#F15A24 !important;}
.st-key-matchup-settings [data-testid="stVerticalBlock"] {gap:.6rem;}
.st-key-matchup-settings [data-testid="stCaptionContainer"] p {font-size:12px; line-height:1.5;}
.st-key-matchup-settings [data-testid="stNumberInputContainer"] {background:#fff !important; border:1px solid #dbe3ec; border-radius:10px;}
.st-key-matchup-settings [data-testid="stNumberInputField"] {background:transparent !important; color:#0f172a !important;}
.st-key-matchup-settings [data-testid="stNumberInputStepDown"],.st-key-matchup-settings [data-testid="stNumberInputStepUp"] {background:transparent !important; color:#64748b !important;}
.m-intro {font-size:15px; color:#64748b; margin:-7px 0 15px;}
.m-data-note {font-size:12px; line-height:1.6; padding:8px 12px; border-radius:9px; background:#fff8e5; color:#785210; margin:0 0 14px;}
.m-match {border:1px solid #e2e8f0; border-radius:18px; background:#fff; padding:20px; margin:0 0 14px; box-shadow:0 4px 20px #0f172a05; color:#0f172a;}
.m-featured {padding:18px 22px; background:linear-gradient(115deg,#fff8f4 0%,#fff 45%,#f3f8fc 100%);}
.m-match-meta {font-size:12px; color:#64748b; line-height:1.5; margin-bottom:15px;}
.m-featured .m-match-meta {text-align:center;}
.m-hero-teams {display:grid; grid-template-columns:minmax(0,1fr) auto minmax(0,1fr); align-items:center; gap:14px; margin:12px 0 16px;}
.m-club {text-align:center; min-width:0; align-self:stretch; display:flex; flex-direction:column; align-items:center;}
.m-club .m-logo {width:80px; height:80px; object-fit:contain; display:block; margin:0 auto 8px; flex-shrink:0;}
.m-club-name {font-size:17px; font-weight:750; line-height:1.3; min-height:2.6em; display:flex; align-items:center; justify-content:center; overflow-wrap:break-word; max-width:100%;}
.m-side {font-size:11px; color:#64748b; text-transform:uppercase; letter-spacing:.1em;}
.m-score {position:relative; display:flex; align-items:center; gap:17px; font-size:62px; line-height:1; font-weight:850; letter-spacing:-.055em; padding-bottom:27px;}
.m-score-separator {font-size:28px; color:#94a3b8; font-weight:400;}
.m-score-label {position:absolute; bottom:0; left:0; right:0; text-align:center; font-size:11px; color:#64748b; letter-spacing:.06em; text-transform:uppercase; font-weight:600; white-space:nowrap;}
.m-match-bottom {display:flex; justify-content:space-between; align-items:center; gap:10px; margin-top:10px;}
.m-verdict {background:#edf2f7; color:#334155; font-size:12px; font-weight:700; border-radius:20px; padding:5px 10px;}
.m-chance-label {color:#64748b; font-size:11px;}
.m-chances {display:flex; justify-content:space-between; font-size:12px; color:#475569; margin:12px 0 7px;}
.m-chances b {color:#0f172a; font-size:14px;}
.m-probability {display:flex; height:9px; gap:3px; border-radius:8px; overflow:hidden; background:#e2e8f0;}
.m-probability span {display:block; min-width:0;}
.m-team-row {display:flex; align-items:center; gap:12px; margin:12px 0;}
.m-team-row .m-logo {width:43px; height:43px; object-fit:contain; flex-shrink:0;}
.m-row-name {font-size:14px; font-weight:650; flex:1; line-height:1.3;}
.m-row-name small {display:block; font-size:11px; color:#64748b; font-weight:400; margin-top:3px;}
.m-team-row strong {font-size:28px; font-weight:800; letter-spacing:-.04em;}
.m-actual {border-top:1px solid #e2e8f0; margin-top:14px; padding-top:10px; font-size:12px; color:#64748b; text-align:center;}
.m-week-accuracy {
  box-sizing:border-box; width:min(100%,400px); margin:2px auto 18px; padding:13px 18px;
  display:flex; justify-content:center; align-items:center; gap:clamp(12px,4vw,24px);
  border:1px solid #dbe6ef; border-radius:16px; background:linear-gradient(115deg,#fff8f2,#fff 52%,#edf7fc); color:#0f172a;
}
.m-week-history h4 {font-size:19px; font-weight:780; line-height:1.25; padding:0; margin:0 0 4px;}
.m-week-copy {min-width:0;}
.m-week-accuracy h4 {font-size:clamp(.95rem,3.8vw,1.2rem); font-weight:800; line-height:1.2; padding:0; margin:0 0 8px;}
.m-week-accuracy h4 [data-testid="stHeaderActionElements"] {display:none;}
.m-week-pending {font-size:14px; line-height:1.25; color:#475569;}
.m-week-accuracy:not(:has(.m-week-gauge)) {text-align:center;}
.m-week-gauge {
  --m-dial-size:clamp(68px,20vw,84px); width:var(--m-dial-size); height:var(--m-dial-size);
  display:grid; place-items:center; border-radius:50%; flex:none;
  background:conic-gradient(
    #217a58 0%, #55a587 max(0%, calc(var(--m-week-fill) - 1.5%)),
    #db9263 var(--m-week-fill), #e78976 min(100%, calc(var(--m-week-fill) + 1.5%)), #bd5449 100%
  );
}
.m-week-gauge strong {
  display:grid; place-items:center; width:calc(100% - 12px); height:calc(100% - 12px); border-radius:50%;
  background:#fff; color:#174b6f; font-size:clamp(1.05rem,4.7vw,1.45rem); font-variant-numeric:tabular-nums; line-height:1;
}
.m-week-pick-split {display:flex; flex-wrap:wrap; gap:5px 8px; font-size:13px; line-height:1.2; color:#334155;}
.m-week-pick-split span {border-radius:6px; padding:4px 6px; background:#edf4f9;}
.m-week-pick-split span:first-child {background:#e6f5ec; color:#15613e;}
.m-history-header {display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:7px; margin-bottom:12px; font-size:12px; color:#475569;}
.m-history-clubs,.m-history-scores {display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px;}
.m-history-clubs {margin:0 0 12px;}
.m-history-team {display:flex; align-items:center; gap:8px; min-width:0; overflow-wrap:anywhere; font-size:14px; font-weight:725; line-height:1.2;}
.m-history-team .m-logo {width:36px; height:36px; object-fit:contain; flex-shrink:0;}
.m-featured .m-history-team .m-logo {width:48px; height:48px;}
.m-history-panel {background:#f3f5f8; padding:10px 9px 12px; border-radius:12px; text-align:center; color:#0f172a;}
.m-history-panel:last-child {background:#eaf4fb; color:#174b6f;}
.m-history-label {font-size:12px; font-weight:700; color:#475569;}
.m-history-line {display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:4px; margin-top:6px;}
.m-history-points {display:grid; justify-items:center; font-variant-numeric:tabular-nums;}
.m-history-points + .m-history-points {border-left:1px solid #d8e2eb;}
.m-history-points strong {font-size:clamp(1.4rem,4.5vw,1.9rem); font-weight:850; line-height:1.08;}
.m-featured .m-history-points strong {font-size:clamp(1.55rem,5vw,2.5rem);}
.m-history-points span {font-size:11px; font-weight:700; margin-top:4px; color:#475569;}
.m-week-history {margin:8px 0 0; padding:14px 16px 12px; border:1px solid #dbe6ef; border-radius:16px; background:rgba(255,255,255,.65);}
.m-week-history ul {display:grid; grid-template-columns:repeat(auto-fit,minmax(40px,1fr)); gap:8px; padding:0; margin:12px 0 0; list-style:none;}
.m-week-history ul li {display:grid; grid-template-rows:auto 62px auto; gap:4px; justify-items:center; min-width:0; margin:0; padding:4px 2px; border-radius:9px; font-size:12px; color:#475569;}
.m-week-history li[aria-current="true"] {background:#eaf4fb; color:#174b6f; font-weight:750;}
.m-week-history li strong {font-variant-numeric:tabular-nums; line-height:1; color:#0f172a;}
.m-week-history li div {
  display:flex; align-items:flex-end; height:100%; width:min(28px,75%); border-radius:5px; overflow:hidden;
  background:linear-gradient(to top,#e78976,#f3cfc6);
}
.m-week-history li div span {width:100%; background:linear-gradient(to top,#217a58,#55a587);}
.m-history-total {display:grid; justify-items:center; gap:4px; padding-top:12px; margin-top:12px; border-top:1px solid #dbe6ef; text-align:center; font-size:13px; color:#475569;}
.m-history-total strong {font-size:clamp(1.35rem,4.5vw,1.75rem); font-variant-numeric:tabular-nums; line-height:1.15; color:#174b6f;}
.m-pick {display:inline-block; border-radius:20px; padding:4px 9px; font-size:12px; font-weight:700;}
.m-pick-correct {background:#e6f5ec; color:#15613e;}
.m-pick-incorrect {background:#faece9; color:#963526;}
.m-pick-ungraded {background:#edf2f7; color:#334155;}
.m-section-label {font-size:18px; font-weight:750; color:#0f172a; margin:14px 0 14px;}
@media(max-width:700px) {
.m-week-history {padding-inline:10px;}
.m-week-history ul {grid-template-columns:repeat(7,minmax(0,1fr)); gap:4px; row-gap:10px;}
.st-key-matchup-panel {padding:14px; border-radius:15px;}
.m-featured {padding:16px 14px;}
.m-hero-teams {gap:8px;}
.m-club .m-logo {width:60px; height:60px;}
.m-club-name {font-size:13px;}
.m-score {font-size:43px; gap:9px;}
.m-score-separator {font-size:21px;}
.m-match {padding:16px;}
.st-key-matchup-selector [data-testid="stHorizontalBlock"] {row-gap:.4rem;}
}
@media(max-width:400px) {
.m-score {font-size:34px; gap:6px;}
.m-score-label {font-size:9px; letter-spacing:.02em; white-space:normal;}
.m-club .m-logo {width:48px; height:48px;}
.m-club-name {font-size:12px;}
.st-key-matchup-panel [role="tab"] {padding:8px 9px;}
.st-key-matchup-panel [role="tab"] p {font-size:12px !important;}
}
@media(max-width:360px) {
.m-week-history ul {grid-template-columns:repeat(5,minmax(0,1fr));}
.m-history-team .m-logo,.m-featured .m-history-team .m-logo {width:30px; height:30px;}
.m-hero-teams {gap:4px;}
.m-club-name {font-size:11px;}
}
</style>"""
